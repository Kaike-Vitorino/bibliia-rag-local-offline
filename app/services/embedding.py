from __future__ import annotations

from typing import Any

import numpy as np

from app.config import Settings
from app.providers.embeddings import EmbeddingProfile, create_embedding_provider
from app.providers.embeddings.base import (
    EmbeddingDimensionError,
    EmbeddingProvider,
    validate_matrix,
)
from app.services.cache import TTLCache
from app.services.cancellation import CancellationToken


class EmbeddingService:
    """Business-facing embedding facade backed by a configured provider."""

    def __init__(
        self, settings: Settings, provider: EmbeddingProvider | None = None
    ):
        self.settings = settings
        self.provider = provider or create_embedding_provider(settings)
        self._query_cache: TTLCache[np.ndarray] = TTLCache(
            max_items=settings.cache_max_items,
            ttl_seconds=settings.cache_ttl_seconds,
        )

    @property
    def profile(self) -> EmbeddingProfile:
        return self.provider.profile

    @property
    def model(self) -> str:
        return self.profile.model

    def embed_query(
        self, text: str, cancellation_token: CancellationToken | None = None
    ) -> np.ndarray:
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        cache_key = f"{self.profile.id}::q::{text.strip().lower()}"
        cached = self._query_cache.get(cache_key)
        if cached is not None:
            return cached
        raw_vector = (
            self.provider.embed_query(text, cancellation_token)
            if cancellation_token is not None
            else self.provider.embed_query(text)
        )
        vector = np.asarray(raw_vector, dtype=np.float32)
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        if vector.ndim != 1 or vector.shape[0] != self.profile.dimensions:
            raise EmbeddingDimensionError(
                f"Query embedding has shape {vector.shape}; profile requires {self.profile.dimensions} dimensions."
            )
        self._query_cache.set(cache_key, vector)
        return vector

    def embed_texts(
        self,
        texts: list[str],
        expected_dim: int | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> np.ndarray:
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        clean_texts = [text.strip() for text in texts]
        if not clean_texts:
            return np.zeros((0, self.profile.dimensions), dtype=np.float32)
        if expected_dim is not None and expected_dim != self.profile.dimensions:
            raise EmbeddingDimensionError(
                f"Existing index uses {expected_dim} dimensions but active profile requires {self.profile.dimensions}. Reindex instead of coercing vectors."
            )
        raw_matrix = (
            self.provider.embed_documents(clean_texts, cancellation_token)
            if cancellation_token is not None
            else self.provider.embed_documents(clean_texts)
        )
        return validate_matrix(
            np.asarray(raw_matrix, dtype=np.float32),
            len(clean_texts),
            self.profile.dimensions,
        )

    def health(self) -> dict[str, Any]:
        result = dict(self.provider.health())
        result["profile_id"] = self.profile.id
        result["config_hash"] = self.profile.config_hash
        return result
