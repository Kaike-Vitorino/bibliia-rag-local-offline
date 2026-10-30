from __future__ import annotations

import hashlib
import logging
from typing import Any

import numpy as np
import requests

from app.providers.embeddings.base import EmbeddingProfile, validate_matrix
from app.services.cancellation import CancellationToken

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

    def embed_documents(
        self,
        texts: list[str],
        cancellation_token: CancellationToken | None = None,
    ) -> np.ndarray:
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        session = requests.Session()
        unregister_session = (
            cancellation_token.add_callback(session.close)
            if cancellation_token is not None
            else lambda: None
        )
        try:
            request_post = (
                session.post if cancellation_token is not None else requests.post
            )
            response = request_post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": texts},
                stream=True,
                timeout=90,
            )
            close_response = getattr(response, "close", lambda: None)
            unregister_response = (
                cancellation_token.add_callback(close_response)
                if cancellation_token is not None
                else lambda: None
            )
            try:
                if response.ok:
                    embeddings = response.json().get("embeddings")
                    if isinstance(embeddings, list) and embeddings:
                        if cancellation_token is not None:
                            cancellation_token.raise_if_cancelled()
                        return validate_matrix(
                            np.asarray(embeddings, dtype=np.float32),
                            len(texts),
                            self.profile.dimensions,
                        )
            finally:
                unregister_response()
                close_response()

            vectors: list[list[float]] = []
            for text in texts:
                if cancellation_token is not None:
                    cancellation_token.raise_if_cancelled()
                request_post = (
                    session.post if cancellation_token is not None else requests.post
                )
                fallback = request_post(
                    f"{self.base_url}/api/embeddings",
                    json={"model": self.model, "prompt": text},
                    stream=True,
                    timeout=90,
                )
                close_fallback = getattr(fallback, "close", lambda: None)
                unregister_fallback = (
                    cancellation_token.add_callback(close_fallback)
                    if cancellation_token is not None
                    else lambda: None
                )
                try:
                    fallback.raise_for_status()
                    vector = fallback.json().get("embedding")
                finally:
                    unregister_fallback()
                    close_fallback()
                if not isinstance(vector, list) or not vector:
                    raise RuntimeError("Ollama returned an empty embedding.")
                vectors.append(vector)
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            return validate_matrix(
                np.asarray(vectors, dtype=np.float32),
                len(texts),
                self.profile.dimensions,
            )
        finally:
            unregister_session()
            session.close()

    def embed_query(
        self,
        text: str,
        cancellation_token: CancellationToken | None = None,
    ) -> np.ndarray:
        return self.embed_documents([text], cancellation_token)[0]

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

    def embed_documents(
        self,
        texts: list[str],
        cancellation_token: CancellationToken | None = None,
    ) -> np.ndarray:
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        matrix = self._load().encode(
            texts, normalize_embeddings=False, show_progress_bar=False
        )
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        return validate_matrix(matrix, len(texts), self.profile.dimensions)

    def embed_query(
        self,
        text: str,
        cancellation_token: CancellationToken | None = None,
    ) -> np.ndarray:
        return self.embed_documents([text], cancellation_token)[0]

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

    def embed_documents(
        self,
        texts: list[str],
        cancellation_token: CancellationToken | None = None,
    ) -> np.ndarray:
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        return np.vstack([self._vector(text) for text in texts]).astype(np.float32)

    def embed_query(
        self,
        text: str,
        cancellation_token: CancellationToken | None = None,
    ) -> np.ndarray:
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        return self._vector(text)

    def health(self) -> dict[str, object]:
        return {"provider": self.name, "ok": True, "model": self.profile.model}
