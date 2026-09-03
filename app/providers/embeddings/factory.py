from __future__ import annotations

from app.config import Settings
from app.providers.embeddings.base import EmbeddingProvider
from app.providers.embeddings.local import (
    HashEmbeddingProvider,
    OllamaEmbeddingProvider,
    SentenceTransformersEmbeddingProvider,
)
from app.providers.embeddings.openrouter import OpenRouterEmbeddingProvider


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider == "ollama":
        return OllamaEmbeddingProvider(
            base_url=settings.ollama_base_url,
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
        )
    if settings.embedding_provider == "sentence_transformers":
        return SentenceTransformersEmbeddingProvider(
            model=settings.embedding_model,
            model_path=settings.embedding_model_path,
            dimensions=settings.embedding_dimensions,
        )
    if settings.embedding_provider == "hash":
        return HashEmbeddingProvider(dimensions=settings.embedding_dimensions)
    if settings.embedding_provider == "openrouter":
        return OpenRouterEmbeddingProvider(
            base_url=settings.openrouter_base_url,
            api_key=settings.openrouter_api_key,
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            document_instruction=settings.embedding_document_instruction,
            query_instruction=settings.embedding_query_instruction,
            paid_fallback_model=settings.openrouter_paid_embedding_fallback,
            paid_budget_usd=settings.openrouter_paid_embedding_budget_usd,
        )
    raise RuntimeError(
        f"Unsupported EMBEDDING_PROVIDER '{settings.embedding_provider}'."
    )
