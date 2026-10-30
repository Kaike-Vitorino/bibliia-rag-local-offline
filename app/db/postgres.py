from __future__ import annotations

import json
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

from app.providers.embeddings.base import EmbeddingProfile, EmbeddingProfileMismatch


def _postgres_sql(sql: str) -> str:
    return sql.replace("?", "%s")


class _CursorAdapter:
    def __init__(self, cursor: Any):
        self.cursor = cursor

    def execute(self, sql: str, params: Sequence[Any] | None = None) -> Any:
        return self.cursor.execute(_postgres_sql(sql), params or [])

    def executemany(self, sql: str, params: Iterable[Sequence[Any]]) -> Any:
        return self.cursor.executemany(_postgres_sql(sql), params)


class PostgresDatabase:
    """Small psycopg adapter designed for Supavisor transaction pooling."""

    def __init__(self, database_url: str, embedding_dimensions: int = 2048):
        if not database_url:
            raise RuntimeError("DATABASE_URL is required in APP_MODE=cloud.")
        self.database_url = database_url
        self.embedding_dimensions = embedding_dimensions

    @property
    def is_cloud(self) -> bool:
        return True

    def _connect(self, *, autocommit: bool = False) -> Any:
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise RuntimeError(
                "psycopg is required for APP_MODE=cloud. Install requirements.txt."
            ) from exc
        return psycopg.connect(
            self.database_url,
            autocommit=autocommit,
            prepare_threshold=None,
            row_factory=dict_row,
            connect_timeout=15,
        )

    @contextmanager
    def transaction(self) -> Iterator[_CursorAdapter]:
        with self._connect() as connection:
            with connection.cursor() as cursor:
                try:
                    yield _CursorAdapter(cursor)
                    connection.commit()
                except Exception:
                    connection.rollback()
                    raise

    def execute(self, sql: str, params: Sequence[Any] | None = None) -> None:
        with self._connect() as connection:
            connection.execute(_postgres_sql(sql), params or [])
            connection.commit()

    def executemany(self, sql: str, params: Iterable[Sequence[Any]]) -> None:
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.executemany(_postgres_sql(sql), params)
            connection.commit()

    def fetchone(
        self, sql: str, params: Sequence[Any] | None = None
    ) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(_postgres_sql(sql), params or []).fetchone()
            return dict(row) if row else None

    def fetchall(
        self, sql: str, params: Sequence[Any] | None = None
    ) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(_postgres_sql(sql), params or []).fetchall()
            return [dict(row) for row in rows]

    def upsert_ingest_job(
        self,
        job_id: str,
        status: str,
        docs_path: str,
        progress: dict[str, Any] | None = None,
        errors: list[str] | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
        requested_by: str | None = None,
    ) -> None:
        self.execute(
            """
            INSERT INTO ingest_jobs(
                id, status, docs_path, progress_json, errors_json,
                started_at, finished_at, requested_by
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                status=excluded.status,
                docs_path=excluded.docs_path,
                progress_json=excluded.progress_json,
                errors_json=excluded.errors_json,
                started_at=COALESCE(excluded.started_at, ingest_jobs.started_at),
                finished_at=excluded.finished_at,
                requested_by=COALESCE(excluded.requested_by, ingest_jobs.requested_by)
            """,
            [
                job_id,
                status,
                docs_path,
                json.dumps(progress or {}, ensure_ascii=False),
                json.dumps(errors or [], ensure_ascii=False),
                started_at,
                finished_at,
                requested_by,
            ],
        )

    def claim_ingest_job(
        self, job_id: str, *, lease_seconds: int = 240
    ) -> dict[str, Any] | None:
        with self.transaction() as cursor:
            cursor.execute(
                """
                SELECT * FROM ingest_jobs
                WHERE id = ?
                  AND status IN ('queued', 'running')
                  AND (lease_expires_at IS NULL OR lease_expires_at < now())
                FOR UPDATE SKIP LOCKED
                """,
                [job_id],
            )
            row = cursor.cursor.fetchone()
            if not row:
                return None
            cursor.execute(
                """
                UPDATE ingest_jobs
                SET status = 'running',
                    started_at = COALESCE(started_at, now()),
                    lease_expires_at = now() + (? * interval '1 second')
                WHERE id = ?
                """,
                [lease_seconds, job_id],
            )
            return dict(row)

    def release_ingest_job(self, job_id: str) -> None:
        self.execute(
            "UPDATE ingest_jobs SET lease_expires_at = NULL WHERE id = ?",
            [job_id],
        )

    def configure_embedding_profile(
        self, profile: EmbeddingProfile, *, allow_reindex: bool = False
    ) -> None:
        active = self.fetchone(
            "SELECT id, config_hash FROM embedding_profiles WHERE active = true LIMIT 1"
        )
        if active and str(active["config_hash"]) != profile.config_hash:
            count_row = self.fetchone("SELECT count(*) AS n FROM embeddings")
            embeddings_count = int(count_row["n"] or 0) if count_row else 0
            if embeddings_count and not allow_reindex:
                raise EmbeddingProfileMismatch(
                    "The configured embedding profile differs from the cloud index. Run a full reindex; vectors will never be truncated or padded."
                )
            with self.transaction() as cursor:
                if allow_reindex:
                    cursor.execute("DELETE FROM embeddings")
                cursor.execute("UPDATE embedding_profiles SET active = false")

        self.execute(
            """
            INSERT INTO embedding_profiles(
                id, provider, model, dimensions, document_instruction,
                query_instruction, config_hash, active
            ) VALUES (?, ?, ?, ?, ?, ?, ?, true)
            ON CONFLICT(id) DO UPDATE SET active = true
            """,
            [
                profile.id,
                profile.provider,
                profile.model,
                profile.dimensions,
                profile.document_instruction,
                profile.query_instruction,
                profile.config_hash,
            ],
        )

    def get_active_embedding_profile(self) -> dict[str, Any] | None:
        return self.fetchone(
            """
            SELECT id, provider, model, dimensions, document_instruction,
                   query_instruction, config_hash, active, created_at
            FROM embedding_profiles WHERE active = true LIMIT 1
            """
        )

    @staticmethod
    def _vector_literal(vector: np.ndarray) -> str:
        values = np.asarray(vector, dtype=np.float32).reshape(-1)
        return "[" + ",".join(f"{float(value):.9g}" for value in values) + "]"

    def replace_embeddings_for_doc(
        self,
        doc_id: str,
        profile: EmbeddingProfile,
        rows: list[tuple[str, np.ndarray]],
    ) -> None:
        with self.transaction() as cursor:
            cursor.execute(
                "DELETE FROM embeddings WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE doc_id = ?)",
                [doc_id],
            )
            self._upsert_embeddings(cursor, profile, rows)

    def clear_embeddings_for_doc(self, doc_id: str) -> None:
        self.execute(
            "DELETE FROM embeddings WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE doc_id = ?)",
            [doc_id],
        )

    def upsert_embeddings(
        self,
        profile: EmbeddingProfile,
        rows: list[tuple[str, np.ndarray]],
    ) -> None:
        if not rows:
            return
        with self.transaction() as cursor:
            self._upsert_embeddings(cursor, profile, rows)

    def _upsert_embeddings(
        self, cursor: _CursorAdapter, profile: EmbeddingProfile,
        rows: list[tuple[str, np.ndarray]],
    ) -> None:
        if rows:
            cursor.executemany(
                """
                INSERT INTO embeddings(chunk_id, profile_id, dim, vector)
                VALUES (?, ?, ?, ?::extensions.vector)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    profile_id=excluded.profile_id,
                    dim=excluded.dim,
                    vector=excluded.vector,
                    created_at=now()
                """,
                [
                    (
                        chunk_id,
                        profile.id,
                        profile.dimensions,
                        self._vector_literal(vector),
                    )
                    for chunk_id, vector in rows
                ],
            )

    def vector_search(
        self, query_vector: np.ndarray, top_n: int, profile_id: str
    ) -> list[tuple[str, float]]:
        rows = self.fetchall(
            f"""
            SELECT e.chunk_id,
                   1 - (e.vector::extensions.halfvec({self.embedding_dimensions}) <=> ?::extensions.halfvec({self.embedding_dimensions})) AS score
            FROM embeddings e
            JOIN chunks c ON c.chunk_id = e.chunk_id
            JOIN docs d ON d.id = c.doc_id
            WHERE e.profile_id = ? AND d.is_enabled = true
            ORDER BY e.vector::extensions.halfvec({self.embedding_dimensions}) <=> ?::extensions.halfvec({self.embedding_dimensions})
            LIMIT ?
            """,
            [
                self._vector_literal(query_vector),
                profile_id,
                self._vector_literal(query_vector),
                top_n,
            ],
        )
        return [(str(row["chunk_id"]), float(row["score"])) for row in rows]

    def lexical_search(self, query_text: str, top_n: int) -> list[dict[str, Any]]:
        return self.fetchall(
            """
            WITH query AS (
                SELECT websearch_to_tsquery('simple', ?) AS value
            )
            SELECT
                c.chunk_id, c.doc_id, c.page_start, c.page_end, c.text,
                c.offsets_json, d.file_name, d.file_path,
                ts_rank_cd(c.search_vector, query.value) AS lexical_rank
            FROM chunks c
            JOIN docs d ON d.id = c.doc_id
            CROSS JOIN query
            WHERE c.search_vector @@ query.value AND d.is_enabled = true
            ORDER BY lexical_rank DESC
            LIMIT ?
            """,
            [query_text, top_n],
        )

    def lexical_search_focused(
        self, anchor: str, companion_query: str, top_n: int
    ) -> list[dict[str, Any]]:
        """Find chunks containing the rare anchor and one semantic companion."""
        return self.fetchall(
            """
            WITH query AS (
                SELECT
                    plainto_tsquery('simple', ?) AS anchor,
                    websearch_to_tsquery('simple', ?) AS companion
            )
            SELECT
                c.chunk_id, c.doc_id, c.page_start, c.page_end, c.text,
                c.offsets_json, d.file_name, d.file_path,
                ts_rank_cd(c.search_vector, query.anchor)
                  + ts_rank_cd(c.search_vector, query.companion) AS lexical_rank
            FROM chunks c
            JOIN docs d ON d.id = c.doc_id
            CROSS JOIN query
            WHERE c.search_vector @@ query.anchor
              AND c.search_vector @@ query.companion
              AND d.is_enabled = true
            ORDER BY lexical_rank DESC
            LIMIT ?
            """,
            [anchor, companion_query, top_n],
        )

    def term_doc_freq(self, term: str) -> int:
        row = self.fetchone(
            """
            SELECT count(*) AS n
            FROM chunks
            WHERE search_vector @@ plainto_tsquery('simple', ?)
            """,
            [term],
        )
        return int(row["n"] or 0) if row else 0

    def check_rate_limit(
        self, user_id: str, action: str, *, per_minute: int | None, per_day: int
    ) -> tuple[bool, str | None]:
        with self.transaction() as cursor:
            # Serialize check+insert across serverless instances for this user
            # and action; transaction-scoped locks work with Supavisor pooling.
            cursor.execute(
                "SELECT pg_advisory_xact_lock(hashtext(?), hashtext(?))",
                [user_id, action],
            )
            cursor.execute(
                "DELETE FROM rate_limit_events WHERE created_at < now() - interval '2 days'"
            )
            if per_minute is not None:
                cursor.execute(
                    """
                    SELECT count(*) AS n FROM rate_limit_events
                    WHERE user_id = ? AND action = ?
                      AND created_at >= now() - interval '1 minute'
                    """,
                    [user_id, action],
                )
                minute_row = cursor.cursor.fetchone()
                if minute_row and int(minute_row["n"]) >= per_minute:
                    return False, "minute"
            cursor.execute(
                """
                SELECT count(*) AS n FROM rate_limit_events
                WHERE user_id = ? AND action = ?
                  AND created_at >= now() - interval '1 day'
                """,
                [user_id, action],
            )
            day_row = cursor.cursor.fetchone()
            if day_row and int(day_row["n"]) >= per_day:
                return False, "day"
            cursor.execute(
                "INSERT INTO rate_limit_events(id, user_id, action) VALUES (?, ?, ?)",
                [f"rate_{uuid.uuid4().hex}", user_id, action],
            )
        return True, None

    def record_usage(
        self,
        *,
        provider: str,
        model: str,
        operation: str,
        input_units: int = 0,
        output_units: int = 0,
        estimated_cost_usd: float = 0.0,
        user_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.execute(
            """
            INSERT INTO usage_metrics(
                id, user_id, provider, model, operation, input_units,
                output_units, estimated_cost_usd, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                f"usage_{uuid.uuid4().hex}",
                user_id,
                provider,
                model,
                operation,
                input_units,
                output_units,
                estimated_cost_usd,
                json.dumps(metadata or {}, ensure_ascii=False),
            ],
        )

    def health(self) -> dict[str, Any]:
        started = datetime.now(timezone.utc)
        row = self.fetchone("SELECT 1 AS ok")
        elapsed_ms = (datetime.now(timezone.utc) - started).total_seconds() * 1000
        return {
            "ok": bool(row and row["ok"] == 1),
            "backend": "supabase-postgres",
            "latency_ms": round(elapsed_ms, 2),
        }
