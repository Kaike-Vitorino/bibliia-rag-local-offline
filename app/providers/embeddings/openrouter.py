from __future__ import annotations

import logging
from typing import Any

import numpy as np
import requests

from app.providers.embeddings.base import EmbeddingProfile, validate_matrix
from app.services.cancellation import CancellationToken

logger = logging.getLogger(__name__)


class PaidEmbeddingBudgetExceeded(RuntimeError):
    pass


class OpenRouterEmbeddingProvider:
    name = "openrouter"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        dimensions: int,
        document_instruction: str = "passage",
        query_instruction: str = "query",
        paid_fallback_model: str = "qwen/qwen3-embedding-8b",
        paid_budget_usd: float = 1.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.paid_fallback_model = paid_fallback_model
        self.paid_budget_usd = paid_budget_usd
        self.estimated_paid_spend_usd = 0.0
        self.profile = EmbeddingProfile(
            provider=self.name,
            model=model,
            dimensions=dimensions,
            document_instruction=document_instruction,
            query_instruction=query_instruction,
        )
        if model == paid_fallback_model and paid_budget_usd <= 0:
            raise PaidEmbeddingBudgetExceeded(
                "The paid embedding profile is disabled by its zero-dollar budget."
            )

    @property
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/Kaike-Vitorino/biblioAI-rag-local-offline",
            "X-Title": "BiblioAI",
        }

    @property
    def is_paid_profile(self) -> bool:
        return self.model == self.paid_fallback_model and ":free" not in self.model

    def _embed(
        self,
        texts: list[str],
        input_type: str,
        cancellation_token: CancellationToken | None = None,
    ) -> np.ndarray:
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is required for cloud embeddings.")
        if self.is_paid_profile and self.estimated_paid_spend_usd >= self.paid_budget_usd:
            raise PaidEmbeddingBudgetExceeded(
                "The configured paid embedding budget has been reached."
            )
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
                f"{self.base_url}/embeddings",
                headers=self._headers,
                json={
                    "model": self.model,
                    "input": texts,
                    "dimensions": self.profile.dimensions,
                    "input_type": input_type,
                },
                stream=True,
                timeout=120,
            )
            close_response = getattr(response, "close", lambda: None)
            unregister_response = (
                cancellation_token.add_callback(close_response)
                if cancellation_token is not None
                else lambda: None
            )
            try:
                response.raise_for_status()
                body = response.json()
            finally:
                unregister_response()
                close_response()
        finally:
            unregister_session()
            session.close()
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        data = sorted(body.get("data") or [], key=lambda item: int(item.get("index", 0)))
        matrix = validate_matrix(
            np.asarray([item.get("embedding") for item in data], dtype=np.float32),
            len(texts),
            self.profile.dimensions,
        )
        usage: dict[str, Any] = body.get("usage") or {}
        tokens = int(usage.get("prompt_tokens") or usage.get("total_tokens") or 0)
        if self.is_paid_profile:
            # qwen/qwen3-embedding-8b live price: $0.01 / 1M input tokens.
            estimated = tokens * 0.00000001
            if self.estimated_paid_spend_usd + estimated > self.paid_budget_usd:
                raise PaidEmbeddingBudgetExceeded(
                    "This embedding batch would exceed the configured paid budget."
                )
            self.estimated_paid_spend_usd += estimated
        logger.info(
            "Embedding request provider=openrouter model=%s texts=%s tokens=%s paid=%s estimated_paid_spend_usd=%.8f",
            self.model,
            len(texts),
            tokens,
            self.is_paid_profile,
            self.estimated_paid_spend_usd,
        )
        return matrix

    def embed_documents(
        self,
        texts: list[str],
        cancellation_token: CancellationToken | None = None,
    ) -> np.ndarray:
        return self._embed(
            texts,
            self.profile.document_instruction or "passage",
            cancellation_token,
        )

    def embed_query(
        self,
        text: str,
        cancellation_token: CancellationToken | None = None,
    ) -> np.ndarray:
        return self._embed(
            [text], self.profile.query_instruction or "query", cancellation_token
        )[0]

    def health(self) -> dict[str, object]:
        try:
            response = requests.get(
                f"{self.base_url}/embeddings/models",
                headers=self._headers,
                timeout=10,
            )
            models = {
                str(item.get("id", ""))
                for item in (response.json().get("data", []) if response.ok else [])
            }
            return {
                "provider": self.name,
                "ok": response.ok and self.model in models,
                "model": self.model,
                "dimensions": self.profile.dimensions,
                "paid_profile": self.is_paid_profile,
                "estimated_paid_spend_usd": self.estimated_paid_spend_usd,
            }
        except requests.RequestException:
            return {"provider": self.name, "ok": False, "model": self.model}
