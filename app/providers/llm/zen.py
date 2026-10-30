from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Iterator

import requests

from app.providers.llm.base import LLMResult
from app.services.cancellation import CancellationToken

logger = logging.getLogger(__name__)

TEMPORARY_STATUS_CODES = {404, 408, 409, 429, 500, 502, 503, 504, 524, 529}
FREE_EXACT_MODELS = {"big-pickle"}


class ZenUnavailableError(RuntimeError):
    pass


@dataclass
class ZenModelStatus:
    model_id: str
    protocol: str
    free: bool
    contributor: bool
    available: bool = True
    last_error: str | None = None


class ZenModelRegistry:
    """Caches the live catalog and exposes only models proven free by ID/docs."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        priority: list[str],
        ttl_seconds: int = 3600,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.priority = list(dict.fromkeys(priority))
        self.ttl_seconds = ttl_seconds
        self._models: dict[str, ZenModelStatus] = {}
        self._expires_at = 0.0
        self._lock = threading.RLock()

    @staticmethod
    def is_free_model(model_id: str) -> bool:
        value = model_id.strip().lower()
        return value.endswith("-free") or value in FREE_EXACT_MODELS

    @staticmethod
    def protocol_for(model_id: str) -> str:
        if "contributor-free" in model_id:
            return "responses"
        return "chat_completions"

    def refresh(self, force: bool = False) -> list[ZenModelStatus]:
        with self._lock:
            now = time.monotonic()
            if not force and self._models and now < self._expires_at:
                return list(self._models.values())
            if not self.api_key:
                raise RuntimeError("OPENCODE_ZEN_API_KEY is required for the Zen provider.")
            response = requests.get(
                f"{self.base_url}/models",
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=30,
            )
            response.raise_for_status()
            items = response.json().get("data", [])
            live_ids = {
                str(item.get("id", "")).strip()
                for item in items
                if str(item.get("id", "")).strip()
            }
            old = self._models
            models: dict[str, ZenModelStatus] = {}
            for model_id in live_ids:
                if not self.is_free_model(model_id):
                    continue
                previous = old.get(model_id)
                models[model_id] = ZenModelStatus(
                    model_id=model_id,
                    protocol=self.protocol_for(model_id),
                    free=True,
                    contributor="contributor-free" in model_id,
                    # A catalog refresh is also the cooldown boundary: models
                    # that failed transiently become eligible again.
                    available=True,
                    last_error=previous.last_error if previous else None,
                )
            self._models = models
            self._expires_at = now + self.ttl_seconds
            return list(models.values())

    def candidates(self, preferred_model: str | None = None) -> list[ZenModelStatus]:
        self.refresh()
        ordered: list[str] = []
        if preferred_model:
            ordered.append(preferred_model)
        ordered.extend(self.priority)
        ordered.extend(sorted(self._models))
        result: list[ZenModelStatus] = []
        seen: set[str] = set()
        for model_id in ordered:
            if model_id in seen:
                continue
            seen.add(model_id)
            status = self._models.get(model_id)
            if status is not None and status.available:
                result.append(status)
        return result

    def mark_unavailable(self, model_id: str, error: str) -> None:
        with self._lock:
            status = self._models.get(model_id)
            if status:
                status.available = False
                status.last_error = error[:240]

    def snapshot(self) -> list[dict[str, Any]]:
        self.refresh()
        return [asdict(item) for item in self.candidates()]


class ZenLLMProvider:
    name = "zen"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        priority: list[str],
        catalog_ttl_seconds: int = 3600,
        timeout: int = 120,
        max_fallback_models: int = 4,
        free_only: bool = True,
    ):
        if not free_only:
            raise ValueError("ZenLLMProvider intentionally supports free-only routing.")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.max_fallback_models = max(1, max_fallback_models)
        self.registry = ZenModelRegistry(
            base_url=self.base_url,
            api_key=api_key,
            priority=priority,
            ttl_seconds=catalog_ttl_seconds,
        )
        self.last_result: LLMResult | None = None

    @property
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _request_payload(
        self,
        status: ZenModelStatus,
        *,
        system: str,
        prompt: str,
        temperature: float,
        json_mode: bool,
        stream: bool,
    ) -> tuple[str, dict[str, Any]]:
        if status.protocol == "responses":
            payload: dict[str, Any] = {
                "model": status.model_id,
                "instructions": system,
                "input": prompt,
                "temperature": temperature,
                "stream": stream,
            }
            return f"{self.base_url}/responses", payload
        payload = {
            "model": status.model_id,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "stream": stream,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        return f"{self.base_url}/chat/completions", payload

    @staticmethod
    def _response_text(body: dict[str, Any], protocol: str) -> str:
        if protocol == "responses":
            if body.get("output_text"):
                return str(body["output_text"])
            parts: list[str] = []
            for item in body.get("output", []):
                for content in item.get("content", []):
                    text = content.get("text")
                    if text:
                        parts.append(str(text))
            return "".join(parts)
        choices = body.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        return str(message.get("content") or "")

    def generate(
        self,
        *,
        system: str,
        prompt: str,
        temperature: float,
        max_context_tokens: int,
        json_mode: bool = False,
        model: str | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> LLMResult:
        # Requests initiated by the chat UI always carry a cancellation token.
        # Collect a streamed provider response so response.close() can interrupt
        # generation immediately instead of waiting for a non-streaming body.
        if cancellation_token is not None:
            text = "".join(
                self.stream(
                    system=system,
                    prompt=prompt,
                    temperature=temperature,
                    max_context_tokens=max_context_tokens,
                    json_mode=json_mode,
                    model=model,
                    cancellation_token=cancellation_token,
                )
            )
            cancellation_token.raise_if_cancelled()
            previous = self.last_result
            result = LLMResult(
                text=text,
                model=previous.model if previous else (model or "unknown"),
                provider=self.name,
                usage=previous.usage if previous else {},
                fallback_count=previous.fallback_count if previous else 0,
            )
            self.last_result = result
            return result
        del max_context_tokens
        candidates = self.registry.candidates(model)[: self.max_fallback_models]
        if not candidates:
            raise ZenUnavailableError(
                "Os modelos gratuitos de IA estao temporariamente indisponiveis. Tente novamente em alguns minutos."
            )
        errors: list[str] = []
        for fallback_count, status in enumerate(candidates):
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            url, payload = self._request_payload(
                status,
                system=system,
                prompt=prompt,
                temperature=temperature,
                json_mode=json_mode,
                stream=False,
            )
            session = requests.Session()
            unregister_session = (
                cancellation_token.add_callback(session.close)
                if cancellation_token is not None
                else lambda: None
            )
            unregister_response = lambda: None
            try:
                request_post = (
                    session.post if cancellation_token is not None else requests.post
                )
                response = request_post(
                    url,
                    headers=self._headers,
                    json=payload,
                    stream=True,
                    timeout=self.timeout,
                )
                close_response = getattr(response, "close", lambda: None)
                unregister_response = (
                    cancellation_token.add_callback(close_response)
                    if cancellation_token is not None
                    else lambda: None
                )
                try:
                    if response.status_code in {401, 403}:
                        response.raise_for_status()
                    if response.status_code >= 400:
                        message = f"HTTP {response.status_code}"
                        self.registry.mark_unavailable(status.model_id, message)
                        errors.append(f"{status.model_id}: {message}")
                        continue
                    body = response.json()
                finally:
                    unregister_response()
                    close_response()
                if cancellation_token is not None:
                    cancellation_token.raise_if_cancelled()
                text = self._response_text(body, status.protocol)
                if not text:
                    self.registry.mark_unavailable(status.model_id, "empty response")
                    errors.append(f"{status.model_id}: empty response")
                    continue
                result = LLMResult(
                    text=text,
                    model=status.model_id,
                    provider=self.name,
                    usage=body.get("usage") or {},
                    fallback_count=fallback_count,
                )
                self.last_result = result
                return result
            except (requests.Timeout, requests.ConnectionError) as exc:
                if cancellation_token is not None:
                    cancellation_token.raise_if_cancelled()
                reason = type(exc).__name__
                self.registry.mark_unavailable(status.model_id, reason)
                errors.append(f"{status.model_id}: {reason}")
                continue
            finally:
                unregister_session()
                session.close()
        logger.warning("All free Zen models failed: %s", "; ".join(errors))
        raise ZenUnavailableError(
            "Os modelos gratuitos de IA estao temporariamente indisponiveis. Tente novamente em alguns minutos."
        )

    def stream(
        self,
        *,
        system: str,
        prompt: str,
        temperature: float,
        max_context_tokens: int,
        json_mode: bool = False,
        model: str | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> Iterator[str]:
        del max_context_tokens
        candidates = self.registry.candidates(model)[: self.max_fallback_models]
        for fallback_count, status in enumerate(candidates):
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            url, payload = self._request_payload(
                status,
                system=system,
                prompt=prompt,
                temperature=temperature,
                json_mode=json_mode,
                stream=True,
            )
            yielded = False
            session = requests.Session()
            unregister_session = (
                cancellation_token.add_callback(session.close)
                if cancellation_token is not None
                else lambda: None
            )
            unregister_response = lambda: None
            try:
                request_post = (
                    session.post if cancellation_token is not None else requests.post
                )
                with request_post(
                    url,
                    headers=self._headers,
                    json=payload,
                    stream=True,
                    timeout=self.timeout,
                ) as response:
                    close_response = getattr(response, "close", lambda: None)
                    unregister_response = (
                        cancellation_token.add_callback(close_response)
                        if cancellation_token is not None
                        else lambda: None
                    )
                    if response.status_code in {401, 403}:
                        response.raise_for_status()
                    if response.status_code >= 400:
                        self.registry.mark_unavailable(
                            status.model_id, f"HTTP {response.status_code}"
                        )
                        continue
                    for line in response.iter_lines(decode_unicode=True):
                        if cancellation_token is not None:
                            cancellation_token.raise_if_cancelled()
                        if not line or not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == "[DONE]":
                            break
                        try:
                            event = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        chunk = ""
                        if status.protocol == "responses":
                            if event.get("type") == "response.output_text.delta":
                                chunk = str(event.get("delta") or "")
                        else:
                            choices = event.get("choices") or []
                            if choices:
                                chunk = str((choices[0].get("delta") or {}).get("content") or "")
                        if chunk:
                            yielded = True
                            yield chunk
                    self.last_result = LLMResult(
                        text="",
                        model=status.model_id,
                        provider=self.name,
                        fallback_count=fallback_count,
                    )
                    return
            except requests.RequestException as exc:
                if cancellation_token is not None:
                    cancellation_token.raise_if_cancelled()
                if yielded:
                    raise
                self.registry.mark_unavailable(status.model_id, type(exc).__name__)
                continue
            finally:
                unregister_response()
                unregister_session()
                session.close()
        raise ZenUnavailableError(
            "Os modelos gratuitos de IA estao temporariamente indisponiveis. Tente novamente em alguns minutos."
        )

    def health(self) -> dict[str, Any]:
        try:
            models = self.registry.snapshot()
            return {
                "provider": self.name,
                "ok": bool(models),
                "free_models": models,
                "last_model": self.last_result.model if self.last_result else None,
            }
        except requests.RequestException as exc:
            return {"provider": self.name, "ok": False, "error": type(exc).__name__}
