import time
from typing import Any
 
import httpx
 
from .base import BaseProvider, ChatMessage, CompletionResult
 
 
class OllamaProvider(BaseProvider):
    name = "ollama"
 
    def __init__(self, base_url: str = "http://localhost:11434") -> None:
        self._base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(base_url=self._base_url, timeout=120.0)
 
    async def complete(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> CompletionResult:
        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
 
        t0 = time.monotonic()
        resp = await self._client.post("/api/chat", json=payload)
        resp.raise_for_status()
        latency = (time.monotonic() - t0) * 1000
 
        data = resp.json()
        return CompletionResult(
            content=data["message"]["content"],
            model=model,
            provider=self.name,
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            latency_ms=latency,
        )
 
    async def list_models(self) -> list[str]:
        resp = await self._client.get("/api/tags")
        resp.raise_for_status()
        return [m["name"] for m in resp.json().get("models", [])]