from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastapi import HTTPException

from app.config import settings
from app.services.auth import AuthService
from app.services.ingestion import IngestionService


class _AuthDb:
    def fetchone(self, sql: str, params: list[str]) -> dict[str, str]:
        return {"username": "kaike", "role": "admin"}


class _AuthResponse:
    status_code = 200

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return {
            "id": "user-1",
            "email": "kaike@biblioai.local",
            "user_metadata": {"username": "kaike"},
            "app_metadata": {"role": "admin"},
        }


def test_cloud_auth_requires_bearer_and_loads_role(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud_settings = replace(
        settings,
        auth_required=True,
        supabase_url="https://example.invalid",
        supabase_publishable_key="publishable",
    )
    service = AuthService(cloud_settings, _AuthDb())
    with pytest.raises(HTTPException) as missing:
        service.authenticate(None)
    assert missing.value.status_code == 401
    monkeypatch.setattr("app.services.auth.requests.get", lambda *args, **kwargs: _AuthResponse())
    user = service.authenticate("Bearer test-token")
    assert user.id == "user-1"
    assert user.is_admin


class _JobDb:
    is_cloud = True

    def __init__(self) -> None:
        self.jobs: dict[str, dict[str, Any]] = {}

    def upsert_ingest_job(
        self,
        job_id: str,
        status: str,
        docs_path: str,
        progress: dict | None = None,
        errors: list | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
        requested_by: str | None = None,
    ) -> None:
        old = self.jobs.get(job_id, {})
        self.jobs[job_id] = {
            "id": job_id,
            "status": status,
            "docs_path": docs_path,
            "progress_json": progress or {},
            "errors_json": errors or [],
            "created_at": old.get("created_at", "now"),
            "started_at": started_at or old.get("started_at"),
            "finished_at": finished_at,
            "requested_by": requested_by or old.get("requested_by"),
        }

    def claim_ingest_job(self, job_id: str) -> dict | None:
        row = self.jobs.get(job_id)
        return dict(row) if row and row["status"] in {"queued", "running"} else None

    def release_ingest_job(self, job_id: str) -> None:
        return None

    def clear_embeddings_for_doc(self, doc_id: str) -> None:
        return None

    def fetchone(self, sql: str, params: list[str]) -> dict | None:
        return self.jobs.get(params[0])


class _Storage:
    def download_to_path(self, object_path: str, target_path: Path) -> None:
        target_path.write_text("content", encoding="utf-8")


def test_resumable_ingestion_persists_cursor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_db = _JobDb()
    cloud_settings = replace(
        settings,
        app_mode="cloud",
        docs_dir=tmp_path,
        supabase_storage_bucket="library",
    )
    service = IngestionService(
        job_db, cloud_settings, object(), object(), storage=_Storage()  # type: ignore[arg-type]
    )
    monkeypatch.setattr(
        service,
        "_process_file",
        lambda *args, **kwargs: {
            "skipped": False,
            "embedded": False,
            "doc_id": "doc-1",
            "pages": 2,
            "chunks": 3,
        },
    )
    job_id = service.start_storage_ingest(
        "documents/example.pdf", "example.pdf", requested_by="user-1"
    )
    first = service.continue_storage_ingest(job_id)
    assert first["status"] == "queued"
    assert first["progress"]["phase"] == "embeddings"
    monkeypatch.setattr(service, "_embed_chunk_batch", lambda *args: (3, 3))
    result = service.continue_storage_ingest(job_id)
    assert result["status"] == "completed"
    assert result["progress"]["next_file_index"] == 1
    assert result["progress"]["chunks_done"] == 3
