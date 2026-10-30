from __future__ import annotations

import asyncio
import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import numpy as np
from starlette.datastructures import Headers, UploadFile

from app.config import settings
from app.db.database import Database
from app.services.chat import ChatService
from app.services.highlights import HighlightService
from app.services.ingestion import IngestionService
from app.services.retrieval import RetrievalService
from app.services.upload import UploadService
from app.services.validation import ResponseValidator


def test_highlight_preserves_original_bounds_across_whitespace() -> None:
    page = "A palavra repetida.\n\nA   palavra\n correta [teste]."
    start, end = HighlightService._find_snippet_bounds(page, "A palavra correta [teste].")
    assert page[start:end] == "A   palavra\n correta [teste]."
    assert start == page.rindex("A")


def test_history_keeps_insertion_order_with_equal_timestamps(tmp_path: Path) -> None:
    db = Database(tmp_path / "chat.db")
    db.execute("INSERT INTO conversations(id, user_id) VALUES ('chat', 'local')")
    db.executemany(
        "INSERT INTO messages(id, conversation_id, role, content_json, created_at) VALUES (?, 'chat', ?, ?, '2026-01-01 00:00:00')",
        [
            ("z", "user", json.dumps({"question": "primeira"})),
            ("b", "assistant", json.dumps({"answer": "resposta"})),
            ("a", "user", json.dumps({"question": "segunda"})),
        ],
    )
    service = ChatService(db, None, None, ResponseValidator())
    assert service._load_conversation_history("chat", "segunda") == [
        {"role": "user", "content": "primeira"},
        {"role": "assistant", "content": "resposta"},
    ]


def test_lexical_search_joins_chunk_identity_not_independent_rowids(tmp_path: Path) -> None:
    db = Database(tmp_path / "fts.db")
    db.execute("INSERT INTO docs(id, file_path, file_name, sha256) VALUES ('doc', 'a.txt', 'a.txt', 'hash')")
    db.execute("INSERT INTO chunks(id, doc_id, chunk_id, page_start, page_end, text, token_count) VALUES ('c', 'doc', 'chunk', 1, 1, 'educacao', 1)")
    db.execute("INSERT INTO chunks_fts(rowid, text, chunk_id, doc_id) VALUES (20, 'educacao', 'chunk', 'doc')")
    retrieval = RetrievalService(db, settings, None, None)
    assert [row["chunk_id"] for row in retrieval._lexical_search('"educacao"', 10)] == ["chunk"]


def test_concurrent_uploads_publish_unique_complete_files(tmp_path: Path) -> None:
    calls: list[str] = []
    ingestion = SimpleNamespace(start_ingest=lambda path: calls.append(path) or "job")
    service = UploadService(replace(settings, app_mode="local", docs_dir=tmp_path), ingestion)
    barrier = threading.Barrier(2)

    class PausedUpload(UploadFile):
        async def read(self, size: int = -1) -> bytes:
            if self.file.tell() == 0:
                assert IngestionService._discover_supported_files(tmp_path) == []
                barrier.wait(timeout=3)
            return await super().read(size)

    def save(payload: bytes):
        upload = PausedUpload(file=io.BytesIO(payload), filename="book.txt", headers=Headers({"content-type": "text/plain"}))
        return asyncio.run(service.save_and_trigger_ingest(upload))

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(save, [b"first content", b"second content"]))
    assert {result.saved_as for result in results} == {"book.txt", "book (1).txt"}
    assert {path.read_bytes() for path in tmp_path.iterdir()} == {b"first content", b"second content"}
    assert len(calls) == 2


def test_local_ingestion_waits_for_previous_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = Database(tmp_path / "jobs.db")
    service = IngestionService(db, replace(settings, app_mode="local"), None, SimpleNamespace(rebuild_from_db=lambda db: None))
    processed = threading.Event()
    monkeypatch.setattr(service, "_discover_supported_files", lambda path: processed.set() or [])
    service._ingest_lock.acquire()
    worker = threading.Thread(target=service._run_local_ingest, args=("queued", tmp_path))
    worker.start()
    assert not processed.wait(0.05)
    service._ingest_lock.release()
    worker.join(timeout=3)
    assert not worker.is_alive()
    assert db.fetchone("SELECT status FROM ingest_jobs WHERE id = 'queued'")["status"] == "completed"


def test_retrieval_cache_tracks_shared_corpus_changes(tmp_path: Path) -> None:
    db = Database(tmp_path / "cache.db")
    retrieval = RetrievalService(
        db, settings,
        SimpleNamespace(embed_query=lambda *args: np.zeros(3, dtype=np.float32)),
        SimpleNamespace(search=lambda *args: []),
    )
    assert retrieval.retrieve("educacao")["evidences"] == []
    db.execute("INSERT INTO docs(id, file_path, file_name, sha256) VALUES ('doc', 'a.txt', 'a.txt', 'hash')")
    db.execute("INSERT INTO chunks(id, doc_id, chunk_id, page_start, page_end, text, token_count) VALUES ('c', 'doc', 'chunk', 1, 1, 'educacao para todos e fundamental', 5)")
    db.execute("INSERT INTO chunks_fts(text, chunk_id, doc_id) VALUES ('educacao para todos e fundamental', 'chunk', 'doc')")
    first = retrieval.retrieve("educacao")
    assert first["evidences"][0]["doc_id"] == "doc"
    first["evidences"].clear()
    assert retrieval.retrieve("educacao")["evidences"]
    db.execute("UPDATE docs SET is_enabled = 0 WHERE id = 'doc'")
    assert retrieval.retrieve("educacao")["evidences"] == []
    db.execute("UPDATE docs SET is_enabled = 1 WHERE id = 'doc'")
    assert retrieval.retrieve("educacao")["evidences"]
    db.execute("DELETE FROM docs WHERE id = 'doc'")
    assert retrieval.retrieve("educacao")["evidences"] == []
