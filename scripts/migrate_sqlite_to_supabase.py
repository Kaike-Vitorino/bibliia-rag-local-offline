from __future__ import annotations

import argparse
import shutil
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

from app.config import Settings
from app.db.postgres import PostgresDatabase
from app.services.storage import SupabaseStorage


def _batches(rows: list[Any], size: int = 500) -> Iterable[list[Any]]:
    for index in range(0, len(rows), size):
        yield rows[index : index + size]


def _existing_file(row: sqlite3.Row, docs_dir: Path) -> Path:
    configured = Path(str(row["file_path"]))
    if configured.exists():
        return configured
    candidate = docs_dir / str(row["file_name"])
    if candidate.exists():
        return candidate
    raise FileNotFoundError(str(row["file_name"]))


def _backup(source: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = Path("backups") / f"rag-{stamp}.db"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return target


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Idempotently migrate BiblioAI SQLite data.")
    parser.add_argument("--sqlite", type=Path, default=Path("data/rag.db"))
    parser.add_argument("--docs", type=Path, default=Path("docs"))
    parser.add_argument("--user-id", required=True, help="Owner UUID for migrated conversations.")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    source = args.sqlite.resolve()
    if not source.exists():
        raise SystemExit(f"SQLite not found: {source}")

    local = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    local.row_factory = sqlite3.Row
    counts = {
        table: int(local.execute(f"SELECT count(*) FROM {table}").fetchone()[0])
        for table in ("docs", "pages", "chunks", "conversations", "messages", "retrieval_logs")
    }
    print(f"Source counts: {counts}")
    if not args.execute:
        print("Dry run complete. Add --execute to migrate.")
        return

    backup = _backup(source)
    settings = Settings.from_env()
    cloud = PostgresDatabase(settings.database_url, embedding_dimensions=2048)
    storage = SupabaseStorage(settings)
    docs_dir = args.docs.resolve()
    storage_paths: dict[str, str] = {}

    for doc in local.execute("SELECT * FROM docs ORDER BY file_name"):
        local_path = _existing_file(doc, docs_dir)
        suffix = Path(str(doc["file_name"])).suffix.lower()
        object_path = (
            f"documents/migrated/{str(doc['sha256'])[:16]}/{doc['id']}{suffix}"
        )
        storage.upload_path(local_path, object_path, upsert=True)
        storage_paths[str(doc["id"])] = object_path
        cloud.execute(
            """
            INSERT INTO docs(
                id, file_path, file_name, sha256, page_count, is_enabled,
                storage_bucket, uploaded_by, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                file_path=excluded.file_path, file_name=excluded.file_name,
                sha256=excluded.sha256, page_count=excluded.page_count,
                is_enabled=excluded.is_enabled, uploaded_by=excluded.uploaded_by,
                updated_at=excluded.updated_at
            """,
            [
                doc["id"], object_path, doc["file_name"], doc["sha256"],
                doc["page_count"], bool(doc["is_enabled"]), settings.supabase_storage_bucket,
                args.user_id, doc["created_at"], doc["updated_at"],
            ],
        )

    for table, columns, conflict in (
        ("pages", ("id", "doc_id", "page_number", "text", "created_at"), "id"),
        (
            "chunks",
            ("id", "doc_id", "chunk_id", "page_start", "page_end", "text", "token_count", "offsets_json", "created_at"),
            "id",
        ),
    ):
        rows = list(local.execute(f"SELECT {', '.join(columns)} FROM {table}"))
        placeholders = ", ".join("?" for _ in columns)
        updates = ", ".join(f"{name}=excluded.{name}" for name in columns if name != conflict)
        sql = (
            f"INSERT INTO {table}({', '.join(columns)}) VALUES ({placeholders}) "
            f"ON CONFLICT({conflict}) DO UPDATE SET {updates}"
        )
        for batch in _batches(rows):
            cloud.executemany(sql, [tuple(row[name] for name in columns) for row in batch])

    conversations = list(local.execute("SELECT id, title, created_at, updated_at FROM conversations"))
    cloud.executemany(
        """
        INSERT INTO conversations(id, user_id, title, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET user_id=excluded.user_id, title=excluded.title,
          updated_at=excluded.updated_at
        """,
        [(row["id"], args.user_id, row["title"], row["created_at"], row["updated_at"]) for row in conversations],
    )
    messages = list(local.execute("SELECT id, conversation_id, role, content_json, created_at FROM messages"))
    for batch in _batches(messages):
        cloud.executemany(
            """
            INSERT INTO messages(id, conversation_id, role, content_json, created_at)
            VALUES (?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET content_json=excluded.content_json
            """,
            [tuple(row[name] for name in ("id", "conversation_id", "role", "content_json", "created_at")) for row in batch],
        )
    logs = list(local.execute("SELECT id, conversation_id, question, searched_terms_json, selected_evidence_json, created_at FROM retrieval_logs"))
    conversation_ids = {str(row["id"]) for row in conversations}
    cloud.executemany(
        """
        INSERT INTO retrieval_logs(id, conversation_id, question, searched_terms_json, selected_evidence_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO NOTHING
        """,
        [
            (
                row["id"],
                row["conversation_id"] if str(row["conversation_id"]) in conversation_ids else None,
                row["question"],
                row["searched_terms_json"],
                row["selected_evidence_json"],
                row["created_at"],
            )
            for row in logs
        ],
    )
    local.close()
    print(f"Backup created: {backup}")
    print("Migration complete. Existing embeddings were intentionally skipped; run reindex_cloud.py.")


if __name__ == "__main__":
    main()
