from __future__ import annotations

import json
from typing import Any, Iterator

import requests

from app.providers.llm.base import LLMResult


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
    ) -> LLMResult:
        payload = self._payload(
            system=system,
            prompt=prompt,
            temperature=temperature,
            max_context_tokens=max_context_tokens,
            json_mode=json_mode,
            model=model,
            stream=False,
        )
        response = requests.post(
            f"{self.base_url}/api/generate", json=payload, timeout=self.timeout
        )
        response.raise_for_status()
        body = response.json()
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
        with requests.post(
            f"{self.base_url}/api/generate",
            json=payload,
            stream=True,
            timeout=self.timeout,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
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

    def health(self) -> dict[str, Any]:
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return {"provider": self.name, "ok": response.ok}
        except requests.RequestException:
            return {"provider": self.name, "ok": False}
