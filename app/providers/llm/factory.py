from __future__ import annotations

from app.config import Settings
from app.providers.llm.base import LLMProvider
from app.providers.llm.ollama import OllamaLLMProvider
from app.providers.llm.zen import ZenLLMProvider


def create_llm_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "ollama":
        return OllamaLLMProvider(
            base_url=settings.ollama_base_url,
            default_model=settings.model,
        )
    if settings.llm_provider == "zen":
        return ZenLLMProvider(
            base_url=settings.zen_base_url,
            api_key=settings.opencode_zen_api_key,
            priority=settings.zen_model_priority,
            catalog_ttl_seconds=settings.zen_catalog_ttl_seconds,
            free_only=settings.llm_free_only,
            timeout=settings.llm_timeout_seconds,
            max_fallback_models=settings.llm_max_fallback_models,
        )
    raise RuntimeError(
        f"Unsupported LLM_PROVIDER '{settings.llm_provider}'. Use ollama or zen."
    )
