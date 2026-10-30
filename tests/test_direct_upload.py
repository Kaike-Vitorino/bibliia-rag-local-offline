from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from app.config import settings
from app.db.database import Database
from app.services.direct_upload import DirectUploadService
from app.services.storage import SupabaseStorage
from app.services.upload import UploadValidationError


class Storage:
    size = 12
    content_type = "application/pdf"
    sample = b"%PDF-1.7 data"
    removed: str | None = None

    def create_signed_upload_url(self, object_path: str) -> str:
        self.object_path = object_path
        return "https://example.invalid/signed-upload"

    def inspect_object(self, object_path: str):
        assert object_path == self.object_path
        return self.size, self.content_type, self.sample

    def remove(self, object_path: str) -> None:
        self.removed = object_path


@pytest.fixture
def service(tmp_path: Path):
    return DirectUploadService(
        replace(settings, app_mode="cloud", supabase_secret_key="test-only-secret"),
        Database(tmp_path / "uploads.db"),
        Storage(),
    )


def test_direct_upload_validates_and_registers_idempotently(service) -> None:
    prepared = service.prepare("user-1", "Livro.pdf", "application/pdf", 12)
    assert prepared["method"] == "PUT"
    assert prepared["headers"]["x-upsert"] == "false"
    assert service.storage.object_path.startswith("documents/user-1/")
    completed = service.complete("user-1", prepared["upload_token"])
    service.db.execute("UPDATE ingest_jobs SET status = 'running' WHERE id = ?", [completed["job_id"]])
    assert service.complete("user-1", prepared["upload_token"]) == completed
    assert service.db.fetchone("SELECT status FROM ingest_jobs")["status"] == "running"


def test_direct_upload_rejects_foreign_tampered_and_expired_tickets(service, monkeypatch) -> None:
    prepared = service.prepare("user-1", "Livro.pdf", "application/pdf", 12)
    for user_id, token in [("user-2", prepared["upload_token"]), ("user-1", prepared["upload_token"] + "x")]:
        with pytest.raises(UploadValidationError) as error:
            service.complete(user_id, token)
        assert error.value.status_code == 403
    monkeypatch.setattr("app.services.direct_upload.time.time", lambda: 10**15)
    with pytest.raises(UploadValidationError) as error:
        service.complete("user-1", prepared["upload_token"])
    assert error.value.status_code == 403


@pytest.mark.parametrize("size,mime,sample,status", [
    (0, "application/pdf", b"%PDF", 400),
    (13, "application/pdf", b"%PDF", 400),
    (12, "text/html", b"%PDF", 415),
    (12, "application/pdf", b"not a pdf", 415),
    (1024**3, "application/pdf", b"%PDF", 413),
])
def test_direct_upload_rechecks_actual_storage_object(service, size, mime, sample, status) -> None:
    prepared = service.prepare("user-1", "Livro.pdf", "application/pdf", 12)
    service.storage.size, service.storage.content_type, service.storage.sample = size, mime, sample
    with pytest.raises(UploadValidationError) as error:
        service.complete("user-1", prepared["upload_token"])
    assert error.value.status_code == status
    assert service.storage.removed == service.storage.object_path
    assert service.db.fetchone("SELECT count(*) AS n FROM ingest_jobs")["n"] == 0


def test_direct_upload_rejects_oversized_before_signing(service) -> None:
    with pytest.raises(UploadValidationError) as error:
        service.prepare("user-1", "Livro.pdf", "application/pdf", 1024**3)
    assert error.value.status_code == 413


def test_direct_upload_infers_bucket_allowed_mime_for_markdown(service) -> None:
    prepared = service.prepare("user-1", "notes.md", "", 12)
    assert prepared["headers"]["Content-Type"] == "text/markdown"


def test_direct_upload_keeps_object_when_registration_fails(service, monkeypatch) -> None:
    prepared = service.prepare("user-1", "Livro.pdf", "application/pdf", 12)
    def unavailable(*args, **kwargs):
        raise RuntimeError("database offline")
    monkeypatch.setattr(service.db, "execute", unavailable)
    with pytest.raises(RuntimeError, match="database offline"):
        service.complete("user-1", prepared["upload_token"])
    assert service.storage.removed is None


def test_storage_direct_upload_uses_relative_signed_url_and_bounded_sample(monkeypatch) -> None:
    storage = SupabaseStorage(replace(
        settings, supabase_url="https://storage.invalid", supabase_secret_key="test-only",
        supabase_storage_bucket="library",
    ))
    calls = []

    class Response:
        headers = {"Content-Length": "9000000", "Content-Type": "application/pdf"}
        closed = False

        def raise_for_status(self):
            pass

        def json(self):
            return {"url": "/object/upload/sign/library/book.pdf?token=test"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

        def iter_content(self, size):
            assert size == 4096
            yield b"%PDF-1.7"
            raise AssertionError("Only the leading sample may be read")

    sample = Response()

    def post(url, **kwargs):
        calls.append(("POST", url, kwargs))
        return Response()

    def head(url, **kwargs):
        calls.append(("HEAD", url, kwargs))
        assert kwargs["headers"]["Accept-Encoding"] == "identity"
        return Response()

    def get(url, **kwargs):
        assert kwargs["headers"]["Range"] == "bytes=0-4095"
        assert kwargs["headers"]["Accept-Encoding"] == "identity"
        assert kwargs["stream"] is True
        return sample

    monkeypatch.setattr("app.services.storage.requests.post", post)
    monkeypatch.setattr("app.services.storage.requests.head", head)
    monkeypatch.setattr("app.services.storage.requests.get", get)
    assert storage.create_signed_upload_url("book.pdf") == "https://storage.invalid/storage/v1/object/upload/sign/library/book.pdf?token=test"
    assert storage.inspect_object("book.pdf") == (9000000, "application/pdf", b"%PDF-1.7")
    assert sample.closed
    assert calls[0][1].endswith("/storage/v1/object/upload/sign/library/book.pdf")
