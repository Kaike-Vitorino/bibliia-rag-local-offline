from __future__ import annotations

import hashlib
import logging
from typing import Any

import numpy as np
import requests

from app.providers.embeddings.base import EmbeddingProfile, validate_matrix

logger = logging.getLogger(__name__)


class OllamaEmbeddingProvider:
    name = "ollama"

    def __init__(self, *, base_url: str, model: str, dimensions: int):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.profile = EmbeddingProfile(
            provider=self.name,
            model=model,
            dimensions=dimensions,
        )

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        response = requests.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": texts},
            timeout=90,
        )
        if response.ok:
            embeddings = response.json().get("embeddings")
            if isinstance(embeddings, list) and embeddings:
                return validate_matrix(
                    np.asarray(embeddings, dtype=np.float32),
                    len(texts),
                    self.profile.dimensions,
                )

        vectors: list[list[float]] = []
        for text in texts:
            fallback = requests.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.model, "prompt": text},
                timeout=90,
            )
            fallback.raise_for_status()
            vector = fallback.json().get("embedding")
            if not isinstance(vector, list) or not vector:
                raise RuntimeError("Ollama returned an empty embedding.")
            vectors.append(vector)
        return validate_matrix(
            np.asarray(vectors, dtype=np.float32),
            len(texts),
            self.profile.dimensions,
        )

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]

    def health(self) -> dict[str, object]:
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return {"provider": self.name, "ok": response.ok, "model": self.model}
        except requests.RequestException:
            return {"provider": self.name, "ok": False, "model": self.model}


class SentenceTransformersEmbeddingProvider:
    name = "sentence_transformers"

    def __init__(self, *, model: str, model_path: str, dimensions: int):
        self.model = model_path or model
        self.profile = EmbeddingProfile(
            provider=self.name,
            model=self.model,
            dimensions=dimensions,
        )
        self._instance: Any | None = None

    def _load(self) -> Any:
        if self._instance is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is not installed. Install it or switch EMBEDDING_PROVIDER."
                ) from exc
            self._instance = SentenceTransformer(self.model)
        return self._instance

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        matrix = self._load().encode(
            texts, normalize_embeddings=False, show_progress_bar=False
        )
        return validate_matrix(matrix, len(texts), self.profile.dimensions)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]

    def health(self) -> dict[str, object]:
        return {"provider": self.name, "ok": True, "model": self.model}


class HashEmbeddingProvider:
    """Explicit deterministic development profile; never used as a fallback."""

    name = "hash"

    def __init__(self, *, dimensions: int):
        self.profile = EmbeddingProfile(
            provider=self.name,
            model="sha256-token-hash-v1",
            dimensions=dimensions,
        )

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.profile.dimensions, dtype=np.float32)
        for word in text.lower().split():
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], byteorder="little") % self.profile.dimensions
            vector[index] += 1.0
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector /= norm
        return vector

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vector(text) for text in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)

    def health(self) -> dict[str, object]:
        return {"provider": self.name, "ok": True, "model": self.profile.model}
