from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any
 
 
@dataclass
class ChatMessage:
    role: str  # "user" | "assistant" | "system"
    content: str
 
 
@dataclass
class CompletionResult:
    content: str
    model: str
    provider: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
 
 
class BaseProvider(ABC):
    name: str
 
    @abstractmethod
    async def complete(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> CompletionResult:
        ...
 
    @abstractmethod
    async def list_models(self) -> list[str]:
        ...
 