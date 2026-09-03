from __future__ import annotations

import hashlib
import json
import logging
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fitz

from app.config import Settings
from app.services.embedding import EmbeddingService
from app.services.storage import SupabaseStorage
from app.services.text_utils import chunk_page_text

logger = logging.getLogger(__name__)
SUPPORTED_DOC_EXTENSIONS = {".pdf", ".txt", ".md"}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _json_value(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(str(value))
    except (TypeError, ValueError, json.JSONDecodeError):
        return default


def _initial_progress() -> dict[str, Any]:
    return {
        "files_total": 0,
        "files_done": 0,
        "pages_done": 0,
        "chunks_done": 0,
        "skipped": 0,
        "updated": 0,
        "removed": 0,
    }


class IngestionService:
    """Indexes local folders or resumes Storage-backed jobs one file at a time."""

    def __init__(
        self,
        db: Any,
        settings: Settings,
        embedding_service: EmbeddingService,
        vector_store: Any,
        storage: SupabaseStorage | None = None,
    ):
        self.db = db
        self.settings = settings
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.storage = storage
        self._ingest_lock = threading.Lock()

    def start_ingest(self, docs_path: str | None = None) -> str:
        if self.settings.is_cloud:
            raise RuntimeError("Cloud ingestion must start from a Storage upload.")
        path = Path(docs_path or self.settings.docs_dir).resolve()
        path.mkdir(parents=True, exist_ok=True)
        job_id = f"ing_{uuid.uuid4().hex[:12]}"
        self.db.upsert_ingest_job(
            job_id=job_id,
            status="queued",
            docs_path=str(path),
            progress=_initial_progress(),
            errors=[],
        )
        threading.Thread(
            target=self._run_local_ingest,
            args=(job_id, path),
            daemon=True,
        ).start()
        return job_id

    def start_storage_ingest(
        self, object_path: str, file_name: str, *, requested_by: str | None
    ) -> str:
        if not self.settings.is_cloud or self.storage is None:
            raise RuntimeError("Storage ingestion is available only in cloud mode.")
        job_id = f"ing_{uuid.uuid4().hex[:12]}"
        progress = _initial_progress()
        progress.update(
            {
                "files_total": 1,
                "next_file_index": 0,
                "storage_objects": [
                    {"object_path": object_path.strip("/"), "file_name": file_name}
                ],
            }
        )
        self.db.upsert_ingest_job(
            job_id=job_id,
            status="queued",
            docs_path=f"storage://{self.settings.supabase_storage_bucket}",
            progress=progress,
            errors=[],
            requested_by=requested_by,
        )
        return job_id

    def continue_storage_ingest(self, job_id: str) -> dict[str, Any]:
        """Process at most one object so the endpoint remains serverless-safe."""
        if not self.settings.is_cloud or self.storage is None:
            raise RuntimeError("Resumable Storage ingestion requires cloud mode.")
        claimed = self.db.claim_ingest_job(job_id)
        if claimed is None:
            current = self.get_job_status(job_id)
            if current is None:
                raise KeyError(job_id)
            return current

        progress = _json_value(claimed.get("progress_json"), _initial_progress())
        errors = _json_value(claimed.get("errors_json"), [])
        objects = progress.get("storage_objects") or []
        index = int(progress.get("next_file_index") or 0)
        started_at = claimed.get("started_at") or _utc_now_iso()
        requested_by = claimed.get("requested_by")

        if index >= len(objects):
            self._finish_job(job_id, claimed, progress, errors, started_at)
            return self.get_job_status(job_id) or {}

        item = objects[index]
        object_path = str(item["object_path"])
        file_name = Path(str(item.get("file_name") or object_path)).name
        try:
            if not progress.get("current_doc_id"):
                suffix = Path(file_name).suffix.lower()
                temp_path = self.settings.docs_dir / f"{uuid.uuid4().hex}{suffix}"
                try:
                    self.storage.download_to_path(object_path, temp_path)
                    result = self._process_file(
                        temp_path,
                        logical_path=object_path,
                        logical_name=file_name,
                        uploaded_by=str(requested_by) if requested_by else None,
                        create_embeddings=False,
                    )
                finally:
                    temp_path.unlink(missing_ok=True)
                progress["pages_done"] = int(progress.get("pages_done", 0)) + result["pages"]
                progress["chunks_done"] = int(progress.get("chunks_done", 0)) + result["chunks"]
                if result.get("embedded"):
                    progress["skipped"] = int(progress.get("skipped", 0)) + 1
                    self._advance_file(progress, index)
                else:
                    progress["current_doc_id"] = result["doc_id"]
                    progress["embedding_offset"] = 0
                    progress["phase"] = "embeddings"
                    self.db.clear_embeddings_for_doc(str(result["doc_id"]))
            else:
                doc_id = str(progress["current_doc_id"])
                offset = int(progress.get("embedding_offset") or 0)
                embedded, total = self._embed_chunk_batch(doc_id, offset)
                progress["embedding_offset"] = offset + embedded
                progress["embedding_total"] = total
                if offset + embedded >= total:
                    progress["updated"] = int(progress.get("updated", 0)) + 1
                    self._advance_file(progress, index)
        except Exception as exc:
            logger.exception("Failed to ingest Storage object %s", object_path)
            errors.append(f"{object_path}: {type(exc).__name__}: {exc}")
            progress["last_error"] = str(exc)[:500]
            progress["phase"] = "retry"

        if int(progress.get("next_file_index", 0)) >= len(objects):
            self._finish_job(job_id, claimed, progress, errors, started_at)
        else:
            self._queue_job(job_id, claimed, progress, errors, started_at, requested_by)
        return self.get_job_status(job_id) or {}

    @staticmethod
    def _advance_file(progress: dict[str, Any], index: int) -> None:
        progress["files_done"] = int(progress.get("files_done", 0)) + 1
        progress["next_file_index"] = index + 1
        progress.pop("current_doc_id", None)
        progress.pop("embedding_offset", None)
        progress.pop("embedding_total", None)
        progress.pop("last_error", None)
        progress["phase"] = "complete"

    def _queue_job(
        self,
        job_id: str,
        row: Any,
        progress: dict[str, Any],
        errors: list[str],
        started_at: Any,
        requested_by: Any,
    ) -> None:
        self.db.upsert_ingest_job(
            job_id=job_id,
            status="queued",
            docs_path=str(row["docs_path"]),
            progress=progress,
            errors=errors,
            started_at=str(started_at),
            requested_by=str(requested_by) if requested_by else None,
        )
        self.db.release_ingest_job(job_id)

    def retry_storage_ingest(self, job_id: str) -> dict[str, Any]:
        row = self.db.fetchone("SELECT * FROM ingest_jobs WHERE id = ?", [job_id])
        if row is None:
            raise KeyError(job_id)
        progress = _json_value(row["progress_json"], _initial_progress())
        if progress.get("phase") != "retry":
            return self._row_to_job_status(row)
        progress.pop("last_error", None)
        progress["phase"] = "embeddings" if progress.get("current_doc_id") else "parse"
        self.db.upsert_ingest_job(
            job_id=job_id,
            status="queued",
            docs_path=str(row["docs_path"]),
            progress=progress,
            errors=[],
            started_at=str(row["started_at"]) if row["started_at"] else None,
            requested_by=str(row["requested_by"]) if row["requested_by"] else None,
        )
        self.db.release_ingest_job(job_id)
        return self.get_job_status(job_id) or {}

    def _finish_job(
        self,
        job_id: str,
        row: Any,
        progress: dict[str, Any],
        errors: list[str],
        started_at: Any,
    ) -> None:
        requested_by = row.get("requested_by") if hasattr(row, "get") else row["requested_by"]
        self.db.upsert_ingest_job(
            job_id=job_id,
            status="completed_with_errors" if errors else "completed",
            docs_path=str(row["docs_path"]),
            progress=progress,
            errors=errors,
            started_at=str(started_at),
            finished_at=_utc_now_iso(),
            requested_by=str(requested_by) if requested_by else None,
        )
        self.db.release_ingest_job(job_id)

    def start_ingest_if_idle(
        self, docs_path: str | None = None
    ) -> tuple[str | None, bool]:
        active = self.get_active_job_status()
        if active is not None:
            return active["job_id"], False
        return self.start_ingest(docs_path), True

    def get_job_status(self, job_id: str) -> dict[str, Any] | None:
        row = self.db.fetchone("SELECT * FROM ingest_jobs WHERE id = ?", [job_id])
        return self._row_to_job_status(row) if row is not None else None

    def get_latest_job_status(self) -> dict[str, Any] | None:
        row = self.db.fetchone(
            "SELECT * FROM ingest_jobs ORDER BY created_at DESC LIMIT 1"
        )
        return self._row_to_job_status(row) if row is not None else None

    def get_active_job_status(self) -> dict[str, Any] | None:
        row = self.db.fetchone(
            """
            SELECT * FROM ingest_jobs
            WHERE status IN ('queued', 'running')
            ORDER BY created_at DESC LIMIT 1
            """
        )
        return self._row_to_job_status(row) if row is not None else None

    @staticmethod
    def _row_to_job_status(row: Any) -> dict[str, Any]:
        return {
            "job_id": str(row["id"]),
            "status": str(row["status"]),
            "docs_path": str(row["docs_path"]),
            "progress": _json_value(row["progress_json"], {}),
            "errors": _json_value(row["errors_json"], []),
            "created_at": str(row["created_at"]) if row["created_at"] else None,
            "started_at": str(row["started_at"]) if row["started_at"] else None,
            "finished_at": str(row["finished_at"]) if row["finished_at"] else None,
        }

    def _run_local_ingest(self, job_id: str, docs_path: Path) -> None:
        if not self._ingest_lock.acquire(blocking=False):
            self.db.upsert_ingest_job(
                job_id, "failed", str(docs_path), _initial_progress(),
                ["Another ingestion job is already running."],
                _utc_now_iso(), _utc_now_iso(),
            )
            return
        started_at = _utc_now_iso()
        errors: list[str] = []
        progress = _initial_progress()
        try:
            files = self._discover_supported_files(docs_path)
            progress["removed"] = self._remove_deleted_docs(docs_path, files)
            progress["files_total"] = len(files)
            self.db.upsert_ingest_job(
                job_id, "running", str(docs_path), progress, errors, started_at
            )
            for file_path in files:
                try:
                    result = self._process_file(file_path)
                    progress["pages_done"] += result["pages"]
                    progress["chunks_done"] += result["chunks"]
                    progress["skipped" if result["skipped"] else "updated"] += 1
                except Exception as exc:
                    logger.exception("Failed to ingest file %s", file_path)
                    errors.append(f"{file_path}: {exc}")
                progress["files_done"] += 1
                self.db.upsert_ingest_job(
                    job_id, "running", str(docs_path), progress, errors, started_at
                )
            self.vector_store.rebuild_from_db(self.db)
            self.db.upsert_ingest_job(
                job_id, "completed_with_errors" if errors else "completed",
                str(docs_path), progress, errors, started_at, _utc_now_iso(),
            )
        except Exception as exc:
            logger.exception("Ingestion job failed")
            errors.append(str(exc))
            self.db.upsert_ingest_job(
                job_id, "failed", str(docs_path), progress, errors,
                started_at, _utc_now_iso(),
            )
        finally:
            self._ingest_lock.release()

    @staticmethod
    def _discover_supported_files(docs_path: Path) -> list[Path]:
        return sorted(
            (
                path for path in docs_path.rglob("*")
                if path.is_file() and path.suffix.lower() in SUPPORTED_DOC_EXTENSIONS
            ),
            key=lambda path: str(path).lower(),
        )

    def _remove_deleted_docs(self, docs_path: Path, files: list[Path]) -> int:
        if self.settings.is_cloud:
            return 0
        existing_paths = {str(path.resolve()) for path in files}
        removed = 0
        for row in self.db.fetchall("SELECT id, file_path FROM docs"):
            file_path = Path(str(row["file_path"])).resolve()
            try:
                file_path.relative_to(docs_path)
            except ValueError:
                continue
            if str(file_path) in existing_paths:
                continue
            self._delete_doc_and_related(str(row["id"]))
            removed += 1
        return removed

    def _process_file(
        self,
        file_path: Path,
        *,
        logical_path: str | None = None,
        logical_name: str | None = None,
        uploaded_by: str | None = None,
        create_embeddings: bool = True,
    ) -> dict[str, Any]:
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            return self._process_pdf(
                file_path, logical_path, logical_name, uploaded_by, create_embeddings
            )
        if suffix in {".txt", ".md"}:
            return self._process_text_file(
                file_path, logical_path, logical_name, uploaded_by, create_embeddings
            )
        return {"skipped": True, "pages": 0, "chunks": 0}

    def _process_pdf(
        self,
        pdf_path: Path,
        logical_path: str | None,
        logical_name: str | None,
        uploaded_by: str | None,
        create_embeddings: bool,
    ) -> dict[str, Any]:
        pages: list[str] = []
        with fitz.open(pdf_path) as pdf:
            for page in pdf:
                text = page.get_text("text")
                pages.append(text if text.strip() else "[Imagem sem texto detectavel]")
        return self._store_document(
            pdf_path, pages, logical_path, logical_name, uploaded_by, create_embeddings
        )

    def _process_text_file(
        self,
        text_path: Path,
        logical_path: str | None,
        logical_name: str | None,
        uploaded_by: str | None,
        create_embeddings: bool,
    ) -> dict[str, Any]:
        return self._store_document(
            text_path, [self._read_text_file(text_path)], logical_path,
            logical_name, uploaded_by, create_embeddings,
        )

    def _store_document(
        self,
        source_path: Path,
        page_texts: list[str],
        logical_path: str | None,
        logical_name: str | None,
        uploaded_by: str | None,
        create_embeddings: bool,
    ) -> dict[str, Any]:
        file_path = logical_path or str(source_path.resolve())
        file_name = logical_name or source_path.name
        sha256 = _sha256_file(source_path)
        existing = self.db.fetchone("SELECT * FROM docs WHERE file_path = ?", [file_path])
        if existing and existing["sha256"] == sha256:
            embedded = self._doc_has_complete_embeddings(str(existing["id"]))
            if not embedded and create_embeddings:
                self._create_embeddings_for_doc(str(existing["id"]))
                embedded = True
            return {
                "skipped": embedded,
                "embedded": embedded,
                "doc_id": str(existing["id"]),
                "pages": 0,
                "chunks": 0,
            }
        if existing:
            self._delete_doc_and_related(str(existing["id"]))

        doc_id = f"doc_{uuid.uuid4().hex}"
        pages_to_insert: list[tuple[Any, ...]] = []
        chunks_to_insert: list[tuple[Any, ...]] = []
        fts_to_insert: list[tuple[str, str, str]] = []
        for page_number, page_text in enumerate(page_texts, start=1):
            pages_to_insert.append(
                (f"page_{uuid.uuid4().hex}", doc_id, page_number, page_text)
            )
            slices = chunk_page_text(
                page_text=page_text,
                page_number=page_number,
                chunk_size=self.settings.chunk_size,
                overlap=self.settings.chunk_overlap,
            )
            for index, item in enumerate(slices):
                chunk_id = f"{doc_id}_p{page_number}_c{index}"
                offsets = {
                    "page_number": page_number,
                    "char_start_in_page": item.char_start_in_page,
                    "char_end_in_page": item.char_end_in_page,
                    "snippet": item.text[:300],
                }
                chunks_to_insert.append(
                    (
                        f"chk_{uuid.uuid4().hex}", doc_id, chunk_id,
                        page_number, page_number, item.text, item.token_count,
                        json.dumps(offsets, ensure_ascii=False),
                    )
                )
                fts_to_insert.append((item.text, chunk_id, doc_id))

        with self.db.transaction() as cursor:
            cursor.execute(
                """
                INSERT INTO docs(
                    id, file_path, file_name, sha256, page_count, uploaded_by,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                """,
                [doc_id, file_path, file_name, sha256, len(page_texts), uploaded_by],
            )
            cursor.executemany(
                "INSERT INTO pages(id, doc_id, page_number, text) VALUES (?, ?, ?, ?)",
                pages_to_insert,
            )
            if chunks_to_insert:
                cursor.executemany(
                    """
                    INSERT INTO chunks(
                        id, doc_id, chunk_id, page_start, page_end, text,
                        token_count, offsets_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    chunks_to_insert,
                )
                if not self.settings.is_cloud:
                    cursor.executemany(
                        "INSERT INTO chunks_fts(text, chunk_id, doc_id) VALUES (?, ?, ?)",
                        fts_to_insert,
                    )
        if create_embeddings:
            try:
                self._create_embeddings_for_doc(doc_id)
            except Exception:
                self._delete_doc_and_related(doc_id)
                raise
        return {
            "skipped": False,
            "embedded": create_embeddings,
            "doc_id": doc_id,
            "pages": len(page_texts),
            "chunks": len(chunks_to_insert),
        }

    @staticmethod
    def _read_text_file(path: Path) -> str:
        raw = path.read_bytes()
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
            try:
                return raw.decode(encoding)
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", errors="replace")

    def _create_embeddings_for_doc(self, doc_id: str) -> None:
        rows = self.db.fetchall(
            "SELECT chunk_id, text FROM chunks WHERE doc_id = ? ORDER BY chunk_id",
            [doc_id],
        )
        embedding_rows: list[tuple[str, Any]] = []
        batch_size = max(1, self.settings.embedding_batch_size)
        for index in range(0, len(rows), batch_size):
            batch = rows[index : index + batch_size]
            matrix = self.embedding_service.embed_texts(
                [str(row["text"]) for row in batch],
                expected_dim=self.embedding_service.profile.dimensions,
            )
            embedding_rows.extend(
                (str(row["chunk_id"]), vector) for row, vector in zip(batch, matrix)
            )
        self.db.replace_embeddings_for_doc(doc_id, self.embedding_service.profile, embedding_rows)

    def _embed_chunk_batch(self, doc_id: str, offset: int) -> tuple[int, int]:
        total_row = self.db.fetchone(
            "SELECT count(*) AS n FROM chunks WHERE doc_id = ?", [doc_id]
        )
        total = int(total_row["n"] or 0) if total_row else 0
        rows = self.db.fetchall(
            """
            SELECT chunk_id, text FROM chunks
            WHERE doc_id = ? ORDER BY chunk_id LIMIT ? OFFSET ?
            """,
            [doc_id, max(1, self.settings.embedding_batch_size), offset],
        )
        if not rows:
            return 0, total
        matrix = self.embedding_service.embed_texts([str(row["text"]) for row in rows])
        self.db.upsert_embeddings(
            self.embedding_service.profile,
            [(str(row["chunk_id"]), vector) for row, vector in zip(rows, matrix)],
        )
        return len(rows), total

    def _doc_has_complete_embeddings(self, doc_id: str) -> bool:
        row = self.db.fetchone(
            """
            SELECT
                (SELECT count(*) FROM chunks WHERE doc_id = ?) AS chunks_count,
                (SELECT count(*) FROM embeddings e JOIN chunks c ON c.chunk_id = e.chunk_id
                 WHERE c.doc_id = ? AND e.profile_id = ?) AS emb_count
            """,
            [doc_id, doc_id, self.embedding_service.profile.id],
        )
        if row is None:
            return False
        chunks_count = int(row["chunks_count"] or 0)
        return chunks_count > 0 and chunks_count == int(row["emb_count"] or 0)

    def _delete_doc_and_related(self, doc_id: str) -> None:
        with self.db.transaction() as cursor:
            if not self.settings.is_cloud:
                cursor.execute("DELETE FROM chunks_fts WHERE doc_id = ?", [doc_id])
            cursor.execute("DELETE FROM docs WHERE id = ?", [doc_id])
