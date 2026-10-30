from __future__ import annotations

import json
import threading

import pytest

from app.db.database import Database
from app.services.cancellation import GenerationCancelled, GenerationManager
from app.services.chat import ChatService
from app.services.validation import ResponseValidator


def _conversation(db: Database, chat_id: str = "conv_test") -> None:
    db.execute(
        "INSERT INTO conversations(id, user_id, title) VALUES (?, ?, ?)",
        [chat_id, "local", "Teste"],
    )


def test_generation_cancel_invokes_active_backend_closers(tmp_path) -> None:
    db = Database(tmp_path / "cancel.db")
    _conversation(db)
    manager = GenerationManager(db, poll_interval_seconds=0.01)
    token = manager.start("gen_test", "conv_test", "local")
    closed = threading.Event()
    token.add_callback(closed.set)

    assert manager.cancel("gen_test", "conv_test", "local") is True
    assert token.cancelled is True
    assert closed.wait(0.2)

    manager.finish(token)
    row = db.fetchone("SELECT status FROM chat_generations WHERE id = ?", ["gen_test"])
    assert row is not None
    assert row["status"] == "cancelled"


def test_edit_replaces_user_message_and_truncates_following_turns(tmp_path) -> None:
    db = Database(tmp_path / "edit.db")
    _conversation(db)
    rows = [
        ("msg_user_1", "user", {"question": "Pergunta antiga"}, "2026-01-01 00:00:01"),
        ("msg_assistant_1", "assistant", {"answer": "Resposta antiga"}, "2026-01-01 00:00:02"),
        ("msg_user_2", "user", {"question": "Continuacao"}, "2026-01-01 00:00:03"),
    ]
    db.executemany(
        """
        INSERT INTO messages(id, conversation_id, role, content_json, created_at)
        VALUES (?, 'conv_test', ?, ?, ?)
        """,
        [
            (message_id, role, json.dumps(content), created_at)
            for message_id, role, content, created_at in rows
        ],
    )
    service = ChatService(db, None, None, ResponseValidator())  # type: ignore[arg-type]

    service.edit_user_message_and_truncate(
        "conv_test",
        "msg_user_1",
        "Pergunta editada",
        "chat",
        "gen_edit",
    )

    stored = db.fetchall(
        "SELECT id, content_json FROM messages WHERE conversation_id = ?",
        ["conv_test"],
    )
    assert [row["id"] for row in stored] == ["msg_user_1"]
    content = json.loads(stored[0]["content_json"])
    assert content["question"] == "Pergunta editada"
    assert content["generation_id"] == "gen_edit"


def test_generation_ids_cannot_cancel_or_replace_another_chat(tmp_path) -> None:
    db = Database(tmp_path / "ownership.db")
    _conversation(db, "first")
    _conversation(db, "second")
    manager = GenerationManager(db, poll_interval_seconds=0.01)
    token = manager.start("same-id", "first", "local")
    try:
        assert manager.cancel("same-id", "second", "another-user") is False
        assert not token.cancelled
        with pytest.raises(GenerationCancelled):
            manager.start("same-id", "second", "another-user")
        assert not token.cancelled
        assert manager._tokens["same-id"] is token
    finally:
        manager.finish(token)
