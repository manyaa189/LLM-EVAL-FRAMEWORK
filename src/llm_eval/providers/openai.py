import time
from typing import Any
 
from openai import AsyncOpenAI
 
from .base import BaseProvider, ChatMessage, CompletionResult
 
 
class OpenAIProvider(BaseProvider):
    name = "openai"
 
    def __init__(self, api_key: str, base_url: str | None = None) -> None:
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        if base_url:
            self.name = "openai_compat"
 
    async def complete(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> CompletionResult:
        oai_msgs = [{"role": m.role, "content": m.content} for m in messages]
 
        t0 = time.monotonic()
        resp = await self._client.chat.completions.create(
            model=model,
            messages=oai_msgs,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency = (time.monotonic() - t0) * 1000
 
        choice = resp.choices[0]
        usage = resp.usage or type("U", (), {"prompt_tokens": 0, "completion_tokens": 0})()
        return CompletionResult(
            content=choice.message.content or "",
            model=resp.model,
            provider=self.name,
            input_tokens=getattr(usage, "prompt_tokens", 0),
            output_tokens=getattr(usage, "completion_tokens", 0),
            latency_ms=latency,
        )
 
    async def list_models(self) -> list[str]:
        models = await self._client.models.list()
        return [m.id for m in models.data]
 
 