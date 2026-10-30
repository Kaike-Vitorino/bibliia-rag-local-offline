from __future__ import annotations

import json
from typing import Any, Iterator

import requests

from app.providers.llm.base import LLMResult
from app.services.cancellation import CancellationToken


class OllamaLLMProvider:
    name = "ollama"

    def __init__(self, base_url: str, default_model: str, timeout: int = 120):
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.timeout = timeout
        self.last_result: LLMResult | None = None

    def _payload(
        self,
        *,
        system: str,
        prompt: str,
        temperature: float,
        max_context_tokens: int,
        json_mode: bool,
        model: str | None,
        stream: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model or self.default_model,
            "system": system,
            "prompt": prompt,
            "stream": stream,
            "options": {
                "temperature": temperature,
                "num_ctx": max_context_tokens,
            },
        }
        if json_mode:
            payload["format"] = "json"
        return payload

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
                model=previous.model if previous else (model or self.default_model),
                provider=self.name,
                usage=previous.usage if previous else {},
            )
            self.last_result = result
            return result
        payload = self._payload(
            system=system,
            prompt=prompt,
            temperature=temperature,
            max_context_tokens=max_context_tokens,
            json_mode=json_mode,
            model=model,
            stream=False,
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
                f"{self.base_url}/api/generate",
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
        result = LLMResult(
            text=str(body.get("response", "")),
            model=str(body.get("model") or payload["model"]),
            provider=self.name,
            usage={
                "prompt_tokens": body.get("prompt_eval_count"),
                "completion_tokens": body.get("eval_count"),
            },
        )
        self.last_result = result
        return result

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
        payload = self._payload(
            system=system,
            prompt=prompt,
            temperature=temperature,
            max_context_tokens=max_context_tokens,
            json_mode=json_mode,
            model=model,
            stream=True,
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
            with request_post(
                f"{self.base_url}/api/generate",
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
                try:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if cancellation_token is not None:
                            cancellation_token.raise_if_cancelled()
                        if not line:
                            continue
                        try:
                            body = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        chunk = body.get("response")
                        if chunk:
                            yield str(chunk)
                        if body.get("done"):
                            self.last_result = LLMResult(
                                text="",
                                model=str(body.get("model") or payload["model"]),
                                provider=self.name,
                                usage={
                                    "prompt_tokens": body.get("prompt_eval_count"),
                                    "completion_tokens": body.get("eval_count"),
                                },
                            )
                finally:
                    unregister_response()
        except requests.RequestException:
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            raise
        finally:
            unregister_session()
            session.close()

    def health(self) -> dict[str, Any]:
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return {"provider": self.name, "ok": response.ok}
        except requests.RequestException:
            return {"provider": self.name, "ok": False}
