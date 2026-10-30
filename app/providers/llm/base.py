from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Iterator, Protocol

if TYPE_CHECKING:
    from app.services.cancellation import CancellationToken


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    provider: str
    usage: dict[str, Any] = field(default_factory=dict)
    fallback_count: int = 0


class LLMProvider(Protocol):
    name: str
    last_result: LLMResult | None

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
    ) -> LLMResult: ...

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
    ) -> Iterator[str]: ...

    def health(self) -> dict[str, Any]: ...
