from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)


class GenerationCancelled(RuntimeError):
    """Raised when a user explicitly stops an in-flight generation."""


class CancellationToken:
    def __init__(self, generation_id: str, conversation_id: str, user_id: str):
        self.generation_id = generation_id
        self.conversation_id = conversation_id
        self.user_id = user_id
        self._cancelled = threading.Event()
        self._finished = threading.Event()
        self._lock = threading.RLock()
        self._callbacks: dict[int, Callable[[], None]] = {}
        self._next_callback_id = 0

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    @property
    def finished(self) -> bool:
        return self._finished.is_set()

    def cancel(self) -> None:
        if self._cancelled.is_set():
            return
        self._cancelled.set()
        with self._lock:
            callbacks = list(self._callbacks.values())
        for callback in callbacks:
            try:
                callback()
            except Exception:
                logger.debug("Cancellation callback failed", exc_info=True)

    def finish(self) -> None:
        self._finished.set()
        with self._lock:
            self._callbacks.clear()

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise GenerationCancelled("Geracao interrompida pelo usuario.")

    def add_callback(self, callback: Callable[[], None]) -> Callable[[], None]:
        with self._lock:
            callback_id = self._next_callback_id
            self._next_callback_id += 1
            self._callbacks[callback_id] = callback
        if self.cancelled:
            try:
                callback()
            finally:
                self.remove_callback(callback_id)

        def unregister() -> None:
            self.remove_callback(callback_id)

        return unregister

    def remove_callback(self, callback_id: int) -> None:
        with self._lock:
            self._callbacks.pop(callback_id, None)


class GenerationManager:
    """Coordinates cancellation locally and through the shared database."""

    def __init__(self, db: Any, poll_interval_seconds: float = 0.35):
        self.db = db
        self.poll_interval_seconds = poll_interval_seconds
        self._lock = threading.RLock()
        self._tokens: dict[str, CancellationToken] = {}

    def start(
        self, generation_id: str, conversation_id: str, user_id: str
    ) -> CancellationToken:
        existing = self.db.fetchone(
            "SELECT id FROM chat_generations WHERE id = ?", [generation_id]
        )
        if existing is not None:
            # IDs are single-use. In particular, a client must not replace the
            # in-memory token belonging to another user's generation.
            raise GenerationCancelled("Esta geracao ja foi iniciada ou interrompida.")
        with self._lock:
            for token in list(self._tokens.values()):
                if token.conversation_id == conversation_id and not token.finished:
                    token.cancel()

        self.db.execute(
            """
            UPDATE chat_generations
            SET status = 'cancelled', updated_at = CURRENT_TIMESTAMP
            WHERE conversation_id = ? AND user_id = ? AND status = 'running'
            """,
            [conversation_id, user_id],
        )
        self.db.execute(
            """
            INSERT INTO chat_generations(
                id, conversation_id, user_id, status, updated_at
            ) VALUES (?, ?, ?, 'running', CURRENT_TIMESTAMP)
            ON CONFLICT(id) DO NOTHING
            """,
            [generation_id, conversation_id, user_id],
        )
        row = self.db.fetchone(
            """
            SELECT status FROM chat_generations
            WHERE id = ? AND conversation_id = ? AND user_id = ?
            """,
            [generation_id, conversation_id, user_id],
        )
        token = CancellationToken(generation_id, conversation_id, user_id)
        if row is not None and str(row["status"]) == "cancelled":
            token.cancel()
        with self._lock:
            self._tokens[generation_id] = token
        threading.Thread(
            target=self._watch_persistent_status,
            args=(token,),
            daemon=True,
            name=f"generation-watch-{generation_id[-10:]}",
        ).start()
        return token

    def cancel(self, generation_id: str, conversation_id: str, user_id: str) -> bool:
        self.db.execute(
            """
            INSERT INTO chat_generations(
                id, conversation_id, user_id, status, updated_at
            ) VALUES (?, ?, ?, 'cancelled', CURRENT_TIMESTAMP)
            ON CONFLICT(id) DO UPDATE SET
                status = 'cancelled', updated_at = CURRENT_TIMESTAMP
            WHERE chat_generations.conversation_id = excluded.conversation_id
              AND chat_generations.user_id = excluded.user_id
            """,
            [generation_id, conversation_id, user_id],
        )
        with self._lock:
            token = self._tokens.get(generation_id)
        if token is not None and (
            token.conversation_id != conversation_id or token.user_id != user_id
        ):
            token = None
        if token is not None:
            token.cancel()
        return token is not None

    def cancel_chat(self, conversation_id: str, user_id: str) -> None:
        self.db.execute(
            """
            UPDATE chat_generations
            SET status = 'cancelled', updated_at = CURRENT_TIMESTAMP
            WHERE conversation_id = ? AND user_id = ? AND status = 'running'
            """,
            [conversation_id, user_id],
        )
        with self._lock:
            tokens = [
                token
                for token in self._tokens.values()
                if token.conversation_id == conversation_id
                and token.user_id == user_id
                and not token.finished
            ]
        for token in tokens:
            token.cancel()

    def finish(self, token: CancellationToken) -> None:
        status = "cancelled" if token.cancelled else "completed"
        try:
            self.db.execute(
                """
                UPDATE chat_generations
                SET status = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ? AND status != 'cancelled'
                """,
                [status, token.generation_id],
            )
        finally:
            token.finish()
            with self._lock:
                if self._tokens.get(token.generation_id) is token:
                    self._tokens.pop(token.generation_id, None)

    def _watch_persistent_status(self, token: CancellationToken) -> None:
        while not token.finished and not token.cancelled:
            time.sleep(self.poll_interval_seconds)
            if token.finished or token.cancelled:
                return
            try:
                row = self.db.fetchone(
                    "SELECT status FROM chat_generations WHERE id = ?",
                    [token.generation_id],
                )
            except Exception:
                logger.debug("Could not poll generation status", exc_info=True)
                continue
            if row is not None and str(row["status"]) == "cancelled":
                token.cancel()
                return
