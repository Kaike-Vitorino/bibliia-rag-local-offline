from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

from app.config import Settings
from app.db.postgres import PostgresDatabase
from app.services.embedding import EmbeddingService


def main() -> None:
    load_dotenv()
    os.environ["APP_MODE"] = "cloud"
    os.environ.setdefault("EMBEDDING_PROVIDER", "openrouter")
    os.environ.setdefault("EMBEDDING_MODEL", "nvidia/nemotron-3-embed-1b:free")
    os.environ.setdefault("EMBEDDING_DIMENSIONS", "2048")
    parser = argparse.ArgumentParser(description="Resume a full cloud embedding reindex.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--state", type=Path, default=Path(".cloud_reindex_state.json"))
    args = parser.parse_args()

    settings = Settings.from_env()
    db = PostgresDatabase(settings.database_url, settings.embedding_dimensions)
    service = EmbeddingService(settings)
    db.configure_embedding_profile(service.profile)
    completed: set[str] = set()
    if args.state.exists():
        completed = set(json.loads(args.state.read_text(encoding="utf-8")).get("completed", []))

    docs = db.fetchall("SELECT id, file_name FROM docs ORDER BY file_name")
    processed = 0
    for doc in docs:
        doc_id = str(doc["id"])
        if doc_id in completed:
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
        completed.add(doc_id)
        args.state.write_text(json.dumps({"completed": sorted(completed)}), encoding="utf-8")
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
