from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from app.config import settings
from app.providers.embeddings.base import EmbeddingDimensionError, EmbeddingProfile
from app.providers.llm.zen import FREE_EXACT_MODELS, ZenLLMProvider, ZenModelRegistry
from app.services.embedding import EmbeddingService


class _Response:
    def __init__(self, body: dict, status_code: int = 200):
        self.body = body
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict:
        return self.body


def test_zen_registry_never_selects_paid_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "app.providers.llm.zen.requests.get",
        lambda *args, **kwargs: _Response(
            {
                "data": [
                    {"id": "deepseek-v4-flash-free"},
                    {"id": "big-pickle"},
                    {"id": "paid-model"},
                ]
            }
        ),
    )
    registry = ZenModelRegistry(
        base_url="https://example.invalid/v1",
        api_key="test",
        priority=["paid-model", "deepseek-v4-flash-free", "big-pickle"],
    )
    assert [item.model_id for item in registry.candidates()] == [
        "deepseek-v4-flash-free",
        "big-pickle",
    ]
    assert FREE_EXACT_MODELS == {"big-pickle"}


def test_zen_falls_back_only_to_another_free_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.providers.llm.zen.requests.get",
        lambda *args, **kwargs: _Response(
            {
                "data": [
                    {"id": "deepseek-v4-flash-free"},
                    {"id": "paid-model"},
                    {"id": "nemotron-3-ultra-free"},
                ]
            }
        ),
    )
    called: list[str] = []

    def fake_post(*args, **kwargs):
        model = kwargs["json"]["model"]
        called.append(model)
        if model == "deepseek-v4-flash-free":
            return _Response({}, status_code=503)
        return _Response(
            {"choices": [{"message": {"content": '{"ok":true}'}}]}
        )

    monkeypatch.setattr("app.providers.llm.zen.requests.post", fake_post)
    provider = ZenLLMProvider(
        base_url="https://example.invalid/v1",
        api_key="test",
        priority=[
            "deepseek-v4-flash-free",
            "paid-model",
            "nemotron-3-ultra-free",
        ],
    )
    result = provider.generate(
        system="test", prompt="test", temperature=0, max_context_tokens=100
    )
    assert result.model == "nemotron-3-ultra-free"
    assert result.fallback_count == 1
    assert called == ["deepseek-v4-flash-free", "nemotron-3-ultra-free"]


class _WrongDimensionProvider:
    name = "fake"
    profile = EmbeddingProfile("fake", "fake-model", 2048, "passage", "query")

    def embed_query(self, text: str) -> np.ndarray:
        return np.zeros(1024, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.zeros((len(texts), 1024), dtype=np.float32)

    def health(self) -> dict:
        return {"ok": True}


def test_embedding_dimension_mismatch_is_rejected_not_padded() -> None:
    service = EmbeddingService(
        replace(settings, embedding_dimensions=2048),
        provider=_WrongDimensionProvider(),
    )
    with pytest.raises(EmbeddingDimensionError):
        service.embed_query("test")
    with pytest.raises(EmbeddingDimensionError):
        service.embed_texts(["test"])


def test_embedding_profile_changes_with_instructions() -> None:
    first = EmbeddingProfile("openrouter", "model", 2048, "passage", "query")
    second = EmbeddingProfile("openrouter", "model", 2048, "document", "query")
    assert first.id != second.id
    assert first.config_hash != second.config_hash
