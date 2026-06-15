import time
from typing import Any
 
import anthropic
 
from .base import BaseProvider, ChatMessage, CompletionResult
 
 
class AnthropicProvider(BaseProvider):
    name = "anthropic"
 
    def __init__(self, api_key: str) -> None:
        self._client = anthropic.AsyncAnthropic(api_key=api_key)
 
    async def complete(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> CompletionResult:
        system = next((m.content for m in messages if m.role == "system"), None)
        chat = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
 
        t0 = time.monotonic()
        resp = await self._client.messages.create(
            model=model,
            system=system or anthropic.NOT_GIVEN,
            messages=chat,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency = (time.monotonic() - t0) * 1000
 
        return CompletionResult(
            content=resp.content[0].text,
            model=resp.model,
            provider=self.name,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            latency_ms=latency,
        )
 
    async def list_models(self) -> list[str]:
        return [
            "claude-sonnet-4-6",
            "claude-haiku-4-5-20251001",
            "claude-opus-4-8",
        ]