from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

from app.config import Settings
from app.db.postgres import PostgresDatabase
from app.services.embedding import EmbeddingService


def _load_checkpoint(path: Path, profile_hash: str, database_hash: str) -> dict[str, str]:
    if not path.exists():
        return {}
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("profile_hash") != profile_hash or state.get("database_hash") != database_hash:
        return {}
    completed = state.get("completed", {})
    return completed if isinstance(completed, dict) else {}


def _save_checkpoint(
    path: Path, profile_hash: str, database_hash: str, completed: dict[str, str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps({"profile_hash": profile_hash, "database_hash": database_hash, "completed": completed}),
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> None:
    load_dotenv()
    os.environ["APP_MODE"] = "cloud"
    os.environ.setdefault("EMBEDDING_PROVIDER", "openrouter")
    os.environ.setdefault("EMBEDDING_MODEL", "nvidia/nemotron-3-embed-1b:free")
    os.environ.setdefault("EMBEDDING_DIMENSIONS", "2048")
    parser = argparse.ArgumentParser(description="Resume a full cloud embedding reindex.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--state", type=Path, default=Path(".cloud_reindex_state.json"))
    parser.add_argument(
        "--replace-profile",
        action="store_true",
        help="Allow replacing a different active profile and deleting its old vectors before reindexing.",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    settings = Settings.from_env()
    db = PostgresDatabase(settings.database_url, settings.embedding_dimensions)
    service = EmbeddingService(settings)
    active_profile = db.get_active_embedding_profile()
    profile_changed = active_profile is not None and active_profile["config_hash"] != service.profile.config_hash
    database_hash = hashlib.sha256(settings.database_url.encode("utf-8")).hexdigest()
    completed = {} if active_profile is None or profile_changed else _load_checkpoint(
        args.state, service.profile.config_hash, database_hash
    )
    if active_profile is None or profile_changed:
        # Invalidate old progress before replacing vectors, even if this run
        # fails before it can finish its first document.
        _save_checkpoint(args.state, service.profile.config_hash, database_hash, {})
    db.configure_embedding_profile(service.profile, allow_reindex=args.replace_profile)

    docs = db.fetchall("SELECT id, file_name, sha256, updated_at FROM docs ORDER BY file_name")
    fingerprints = {str(doc["id"]): f"{doc['sha256']}:{doc['updated_at']}" for doc in docs}
    completed = {
        doc_id: fingerprint for doc_id, fingerprint in completed.items()
        if fingerprints.get(doc_id) == fingerprint
    }
    processed = 0
    for doc in docs:
        doc_id = str(doc["id"])
        fingerprint = fingerprints[doc_id]
        if completed.get(doc_id) == fingerprint:
            continue
        chunks = db.fetchall(
            "SELECT chunk_id, text FROM chunks WHERE doc_id = ? ORDER BY chunk_id", [doc_id]
        )
        vectors = []
        batch_size = max(1, settings.embedding_batch_size)
        for index in range(0, len(chunks), batch_size):
            batch = chunks[index : index + batch_size]
            matrix = service.embed_texts([str(row["text"]) for row in batch])
            vectors.extend((str(row["chunk_id"]), vector) for row, vector in zip(batch, matrix))
        db.replace_embeddings_for_doc(doc_id, service.profile, vectors)
        completed[doc_id] = fingerprint
        _save_checkpoint(args.state, service.profile.config_hash, database_hash, completed)
        processed += 1
        print(f"Indexed {doc['file_name']}: {len(chunks)} chunks", flush=True)
        if args.limit and processed >= args.limit:
            break
    remaining = len(docs) - len(completed)
    print(
        f"Reindex checkpoint: completed={len(completed)} remaining={max(0, remaining)}",
        flush=True,
    )
    if remaining <= 0:
        args.state.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
