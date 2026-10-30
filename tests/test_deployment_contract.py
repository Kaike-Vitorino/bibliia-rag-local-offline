from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.providers.embeddings.base import EmbeddingProfile
from scripts.migrate_sqlite_to_supabase import _backup, _migrate_messages
from scripts import reindex_cloud


def test_migration_backup_includes_committed_wal_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "live.db"
    connection = sqlite3.connect(source)
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA wal_autocheckpoint=0")
        connection.execute("CREATE TABLE books (title TEXT)")
        connection.execute("INSERT INTO books VALUES ('Committed in the WAL')")
        connection.commit()
        assert source.with_name("live.db-wal").stat().st_size > 0
        snapshot_path = _backup(source)
        connection.execute("INSERT INTO books VALUES ('Written after the backup')")
        connection.commit()
        snapshot = sqlite3.connect(snapshot_path)
        try:
            assert snapshot.execute("SELECT title FROM books").fetchall() == [("Committed in the WAL",)]
            assert snapshot.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        finally:
            snapshot.close()
    finally:
        connection.close()


def test_message_migration_preserves_insertion_order_and_repairs_existing_imports() -> None:
    local = sqlite3.connect(":memory:")
    cloud = sqlite3.connect(":memory:")
    local.row_factory = sqlite3.Row
    schema = """
        CREATE TABLE messages (
            id TEXT PRIMARY KEY, conversation_id TEXT, role TEXT,
            content_json TEXT, created_at TEXT
        )
    """
    try:
        local.execute(schema)
        cloud.execute(schema)
        rows = [
            ("z-user", "chat-1", "user", "{}", "2026-10-30 12:00:00"),
            ("a-other", "chat-2", "user", "{}", "2026-10-30 12:00:00"),
            ("a-answer", "chat-1", "assistant", "{}", "2026-10-30 12:00:00"),
            ("m-fraction", "chat-1", "user", "{}", "2026-10-30 12:00:00.000001"),
            ("b-clock-regression", "chat-1", "assistant", "{}", "2026-10-30 11:59:59"),
            ("c-next-second", "chat-1", "user", "{}", "2026-10-30 12:00:01"),
        ]
        local.executemany("INSERT INTO messages VALUES (?, ?, ?, ?, ?)", rows)
        # Simulate an earlier import that copied timestamps without rowid order.
        cloud.executemany("INSERT INTO messages VALUES (?, ?, ?, ?, ?)", rows)
        assert [row[0] for row in cloud.execute(
            "SELECT id FROM messages WHERE conversation_id='chat-1' ORDER BY created_at, id"
        )] != ["z-user", "a-answer", "m-fraction", "b-clock-regression", "c-next-second"]

        _migrate_messages(local, cloud)
        first_run = cloud.execute(
            "SELECT id, created_at FROM messages WHERE conversation_id='chat-1' ORDER BY created_at, id"
        ).fetchall()
        assert first_run == [
            ("z-user", "2026-10-30T12:00:00.000000+00:00"),
            ("a-answer", "2026-10-30T12:00:00.000001+00:00"),
            ("m-fraction", "2026-10-30T12:00:00.000002+00:00"),
            ("b-clock-regression", "2026-10-30T12:00:00.000003+00:00"),
            ("c-next-second", "2026-10-30T12:00:01.000000+00:00"),
        ]
        assert cloud.execute("SELECT created_at FROM messages WHERE id='a-other'").fetchone() == (
            "2026-10-30T12:00:00.000000+00:00",
        )
        _migrate_messages(local, cloud)
        assert cloud.execute(
            "SELECT id, created_at FROM messages WHERE conversation_id='chat-1' ORDER BY created_at, id"
        ).fetchall() == first_run
        assert cloud.execute("SELECT count(*) FROM messages").fetchone() == (len(rows),)
    finally:
        local.close()
        cloud.close()


def test_checkpoints_are_scoped_to_database_and_embedding_profile(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "state.json"
    reindex_cloud._save_checkpoint(path, "profile-one", "database-one", {"doc": "checksum:version"})
    assert reindex_cloud._load_checkpoint(path, "profile-one", "database-one") == {"doc": "checksum:version"}
    assert reindex_cloud._load_checkpoint(path, "profile-two", "database-one") == {}
    assert reindex_cloud._load_checkpoint(path, "profile-one", "database-two") == {}
    assert not path.with_name("state.json.tmp").exists()
    path.write_text(json.dumps({"completed": ["doc"]}), encoding="utf-8")
    assert reindex_cloud._load_checkpoint(path, "profile-one", "database-one") == {}


def test_reindex_reprocesses_changed_documents_and_keeps_remaining_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    profile = EmbeddingProfile(provider="test", model="test", dimensions=2)
    state = tmp_path / "state.json"
    database_url = "postgresql://test.invalid/database"
    database_hash = hashlib.sha256(database_url.encode("utf-8")).hexdigest()
    reindex_cloud._save_checkpoint(state, profile.config_hash, database_hash, {
        "changed": "old-checksum:before",
        "later": "old-checksum:before",
        "deleted": "old-checksum:before",
    })
    replaced: list[str] = []
    configured: list[bool] = []

    class Database:
        def get_active_embedding_profile(self):
            return {"config_hash": profile.config_hash}

        def configure_embedding_profile(self, value, *, allow_reindex=False):
            configured.append(allow_reindex)

        def fetchall(self, sql, params=None):
            if "FROM docs" in sql:
                return [
                    {"id": name, "file_name": f"{name}.pdf", "sha256": "new-checksum", "updated_at": "now"}
                    for name in ("changed", "later")
                ]
            return [{"chunk_id": "chunk", "text": "A page of content"}]

        def replace_embeddings_for_doc(self, doc_id, value, vectors):
            assert len(vectors) == 1
            replaced.append(doc_id)

    monkeypatch.setenv("APP_MODE", "local")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "test")
    monkeypatch.setenv("EMBEDDING_MODEL", "test")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "2")
    monkeypatch.setattr(reindex_cloud, "load_dotenv", lambda: None)
    monkeypatch.setattr(reindex_cloud.Settings, "from_env", lambda: SimpleNamespace(
        database_url=database_url, embedding_dimensions=2, embedding_batch_size=2
    ))
    monkeypatch.setattr(reindex_cloud, "PostgresDatabase", lambda *args: Database())
    monkeypatch.setattr(reindex_cloud, "EmbeddingService", lambda settings: SimpleNamespace(
        profile=profile, embed_texts=lambda texts: np.ones((len(texts), 2))
    ))
    monkeypatch.setattr("sys.argv", ["reindex_cloud.py", "--limit", "1", "--state", str(state)])
    reindex_cloud.main()
    assert replaced == ["changed"]
    assert configured == [False]
    assert reindex_cloud._load_checkpoint(state, profile.config_hash, database_hash) == {
        "changed": "new-checksum:now"
    }
    assert "remaining=1" in capsys.readouterr().out

    monkeypatch.setattr("sys.argv", ["reindex_cloud.py", "--state", str(state), "--replace-profile"])
    reindex_cloud.main()
    assert replaced == ["changed", "later"]
    assert configured == [False, True]
    assert not state.exists()


def test_profile_replacement_invalidates_checkpoint_before_clearing_vectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = EmbeddingProfile(provider="test", model="next-model", dimensions=2)
    state = tmp_path / "state.json"
    database_url = "postgresql://test.invalid/database"
    database_hash = hashlib.sha256(database_url.encode("utf-8")).hexdigest()
    # Progress from an earlier attempt with this profile must not survive a
    # new replacement that clears vectors and then loses its DB connection.
    reindex_cloud._save_checkpoint(state, profile.config_hash, database_hash, {"doc": "checksum:now"})

    class Database:
        def get_active_embedding_profile(self):
            return {"config_hash": "different-active-profile"}

        def configure_embedding_profile(self, value, *, allow_reindex=False):
            assert allow_reindex is True
            assert reindex_cloud._load_checkpoint(state, profile.config_hash, database_hash) == {}
            raise RuntimeError("connection lost after clearing vectors")

    monkeypatch.setenv("APP_MODE", "local")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "test")
    monkeypatch.setenv("EMBEDDING_MODEL", "test")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "2")
    monkeypatch.setattr(reindex_cloud, "load_dotenv", lambda: None)
    monkeypatch.setattr(reindex_cloud.Settings, "from_env", lambda: SimpleNamespace(
        database_url=database_url, embedding_dimensions=2
    ))
    monkeypatch.setattr(reindex_cloud, "PostgresDatabase", lambda *args: Database())
    monkeypatch.setattr(reindex_cloud, "EmbeddingService", lambda settings: SimpleNamespace(profile=profile))
    monkeypatch.setattr("sys.argv", ["reindex_cloud.py", "--state", str(state), "--replace-profile"])
    with pytest.raises(RuntimeError, match="connection lost"):
        reindex_cloud.main()
