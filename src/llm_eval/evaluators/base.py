from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any
 
 
@dataclass
class EvalInput:
    """A single evaluation sample."""
    prompt: str
    response: str
    # Optional context depending on evaluator type
    reference: str = ""          # Ground-truth / reference answer
    context_docs: list[str] = field(default_factory=list)   # RAG source docs
    metadata: dict[str, Any] = field(default_factory=dict)
 
 
@dataclass
class EvalResult:
    evaluator: str
    score: float                 # 0.0 – 1.0 (higher = better / safer)
    passed: bool
    label: str                   # human-readable verdict
    details: dict[str, Any] = field(default_factory=dict)
    reasoning: str = ""
 
 
class BaseEvaluator(ABC):
    name: str
    description: str
 
    @abstractmethod
    async def evaluate(self, sample: EvalInput) -> EvalResult:
        ...
 
 