from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any

from app.config import Settings
from app.services.storage import SupabaseStorage
from app.services.upload import ALLOWED_EXTENSIONS, ALLOWED_MIME_BY_EXTENSION, UploadService, UploadValidationError

logger = logging.getLogger(__name__)


class DirectUploadService:
    """Issue user-bound upload tickets and register verified Storage objects."""

    def __init__(self, settings: Settings, db: Any, storage: SupabaseStorage):
        self.settings = settings
        self.db = db
        self.storage = storage
        self.max_bytes = max(1, settings.upload_max_mb) * 1024 * 1024

    def prepare(
        self, user_id: str, file_name: str, content_type: str, size_bytes: int
    ) -> dict[str, Any]:
        name = UploadService._sanitize_filename(file_name)
        self._validate_metadata(name, content_type, size_bytes)
        # Browsers often send an empty/octet-stream type for Markdown. The
        # private bucket permits these canonical types, not octet-stream.
        upload_mime = {
            ".pdf": "application/pdf", ".txt": "text/plain", ".md": "text/markdown"
        }[Path(name).suffix.lower()]
        upload_id = uuid.uuid4().hex
        object_path = f"documents/{user_id}/{upload_id}/{name}"
        payload = {
            "user_id": user_id,
            "object_path": object_path,
            "file_name": name,
            "size_bytes": size_bytes,
            "upload_id": upload_id,
            "expires_at": int(time.time()) + 7200,
        }
        encoded = base64.urlsafe_b64encode(
            json.dumps(payload, separators=(",", ":")).encode()
        ).decode()
        signature = self._signature(encoded)
        return {
            "upload_url": self.storage.create_signed_upload_url(object_path),
            "upload_token": f"{encoded}.{signature}",
            "method": "PUT",
            "headers": {
                "Content-Type": upload_mime,
                "x-upsert": "false",
            },
        }

    def complete(self, user_id: str, upload_token: str) -> dict[str, Any]:
        payload = self._decode_ticket(upload_token, user_id)
        job_id = f"ing_{payload['upload_id']}"
        object_path = str(payload["object_path"])
        file_name = str(payload["file_name"])
        existing = self.db.fetchone(
            "SELECT id FROM ingest_jobs WHERE id = ? AND requested_by = ?",
            [job_id, user_id],
        )
        if existing is None:
            size, content_type, sample = self.storage.inspect_object(object_path)
            try:
                self._validate_metadata(file_name, content_type, size)
                if size != payload["size_bytes"]:
                    raise UploadValidationError("O tamanho enviado difere do arquivo informado.", 400)
                if Path(file_name).suffix.lower() == ".pdf" and not sample.lstrip().startswith(b"%PDF"):
                    raise UploadValidationError("Arquivo PDF invalido.", 415)
            except UploadValidationError:
                # This signed ticket owns only this new object. Keep objects on
                # transient Storage/DB errors so the client can retry completion.
                try:
                    self.storage.remove(object_path)
                except Exception:
                    logger.warning("Could not remove invalid upload %s", object_path)
                raise
            progress = {
                "files_total": 1, "files_done": 0, "pages_done": 0,
                "chunks_done": 0, "skipped": 0, "updated": 0, "removed": 0,
                "next_file_index": 0,
                "storage_objects": [{"object_path": object_path, "file_name": file_name}],
            }
            # A repeated completion must never reset a running/completed job.
            self.db.execute(
                """
                INSERT INTO ingest_jobs(id, status, docs_path, progress_json, errors_json, requested_by)
                VALUES (?, 'queued', ?, ?, '[]', ?)
                ON CONFLICT(id) DO NOTHING
                """,
                [job_id, f"storage://{self.settings.supabase_storage_bucket}",
                 json.dumps(progress), user_id],
            )
        return {
            "ok": True, "saved_as": file_name,
            "docs_dir": f"{self.settings.supabase_storage_bucket}/documents",
            "triggered_ingest": True, "job_id": job_id,
        }

    def _signature(self, encoded: str) -> str:
        return hmac.new(
            self.settings.supabase_secret_key.encode(),
            f"biblioai-direct-upload:{encoded}".encode(),
            hashlib.sha256,
        ).hexdigest()

    def _decode_ticket(self, token: str, user_id: str) -> dict[str, Any]:
        try:
            encoded, signature = token.rsplit(".", 1)
            if not hmac.compare_digest(signature, self._signature(encoded)):
                raise ValueError("invalid signature")
            payload = json.loads(base64.urlsafe_b64decode(encoded))
            if payload["user_id"] != user_id or payload["expires_at"] <= time.time():
                raise ValueError("expired or foreign ticket")
            return payload
        except (ValueError, KeyError, TypeError) as exc:
            raise UploadValidationError("Autorizacao de upload invalida ou expirada.", 403) from exc

    def _validate_metadata(self, name: str, content_type: str, size: int) -> None:
        extension = Path(name).suffix.lower()
        if extension not in ALLOWED_EXTENSIONS:
            raise UploadValidationError("Tipo nao suportado. Envie apenas .pdf, .txt ou .md.", 415)
        mime = content_type.split(";", 1)[0].strip().lower()
        if mime and mime not in ALLOWED_MIME_BY_EXTENSION[extension]:
            raise UploadValidationError("Tipo MIME nao suportado para este documento.", 415)
        if size <= 0:
            raise UploadValidationError("Arquivo vazio.", 400)
        if size > self.max_bytes:
            raise UploadValidationError(
                f"Arquivo grande demais. Limite: {self.settings.upload_max_mb} MB.", 413
            )
