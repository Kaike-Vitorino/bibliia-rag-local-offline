from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from app.services.cancellation import CancellationToken


class EmbeddingDimensionError(RuntimeError):
    pass


class EmbeddingProfileMismatch(RuntimeError):
    pass


@dataclass(frozen=True)
class EmbeddingProfile:
    provider: str
    model: str
    dimensions: int
    document_instruction: str = ""
    query_instruction: str = ""

    @property
    def config_hash(self) -> str:
        canonical = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @property
    def id(self) -> str:
        return f"emb_{self.config_hash[:24]}"


class EmbeddingProvider(Protocol):
    name: str
    profile: EmbeddingProfile

    def embed_documents(
        self,
        texts: list[str],
        cancellation_token: CancellationToken | None = None,
    ) -> np.ndarray: ...

    def embed_query(
        self,
        text: str,
        cancellation_token: CancellationToken | None = None,
    ) -> np.ndarray: ...

    def health(self) -> dict[str, object]: ...


def validate_matrix(matrix: np.ndarray, expected_rows: int, dimensions: int) -> np.ndarray:
    result = np.asarray(matrix, dtype=np.float32)
    if result.ndim != 2 or result.shape[0] != expected_rows:
        raise EmbeddingDimensionError(
            f"Embedding provider returned shape {result.shape}; expected ({expected_rows}, {dimensions})."
        )
    if result.shape[1] != dimensions:
        raise EmbeddingDimensionError(
            f"Embedding provider returned {result.shape[1]} dimensions; profile requires {dimensions}. Reindex with a matching profile."
        )
    return result
