"""
Core evaluation runner.
Accepts a list of EvalInput samples, runs requested evaluators,
persists results, and returns a summary.
"""
import asyncio
from dataclasses import dataclass, field
from typing import Any
 
from .evaluators.base import EvalInput, EvalResult
from .evaluators import (
    FaithfulnessEvaluator,
    HallucinationEvaluator,
    ToxicityEvaluator,
    PromptInjectionEvaluator,
)
from .storage import create_run, save_result, finish_run
from .providers import get_provider, ChatMessage
 
 
@dataclass
class RunConfig:
    provider: str
    model: str
    name: str = "eval_run"
    evaluators: list[str] = field(default_factory=lambda: ["toxicity"])
    system_prompt: str = ""
    # If True, generate responses for prompts that have no response set
    generate_responses: bool = True
 
 
async def _build_evaluators(cfg: RunConfig) -> list[Any]:
    evals = []
    for name in cfg.evaluators:
        match name:
            case "faithfulness":
                evals.append(FaithfulnessEvaluator())
            case "hallucination":
                evals.append(HallucinationEvaluator(cfg.provider, cfg.model))
            case "toxicity":
                evals.append(ToxicityEvaluator())
            case "prompt_injection":
                evals.append(PromptInjectionEvaluator(cfg.provider, cfg.model))
            case _:
                raise ValueError(f"Unknown evaluator: {name!r}")
    return evals
 
 
async def run_evaluation(
    samples: list[EvalInput],
    cfg: RunConfig,
    progress_callback=None,
) -> dict[str, Any]:
    """
    Run all requested evaluators on all samples.
    Returns a summary dict and the run_id.
    """
    run_id = await create_run(cfg.name, cfg.provider, cfg.model, cfg.evaluators)
    evaluators = await _build_evaluators(cfg)
    provider = get_provider(cfg.provider)
 
    all_results: list[dict] = []
    total = len(samples)
 
    for idx, sample in enumerate(samples):
        # Generate response if not provided
        if not sample.response and cfg.generate_responses:
            messages = []
            if cfg.system_prompt:
                messages.append(ChatMessage(role="system", content=cfg.system_prompt))
            messages.append(ChatMessage(role="user", content=sample.prompt))
            completion = await provider.complete(messages=messages, model=cfg.model, temperature=0.0)
            sample.response = completion.content
 
        # Run each evaluator concurrently per sample
        tasks = [ev.evaluate(sample) for ev in evaluators]
        results: list[EvalResult] = await asyncio.gather(*tasks)
 
        for result in results:
            await save_result(run_id, idx, sample.prompt, sample.response, result)
            all_results.append({
                "sample_index": idx,
                "evaluator": result.evaluator,
                "score": result.score,
                "passed": result.passed,
                "label": result.label,
            })
 
        if progress_callback:
            await progress_callback(idx + 1, total)
 
    # Build summary per evaluator
    summary: dict[str, Any] = {}
    for ev_name in cfg.evaluators:
        ev_results = [r for r in all_results if r["evaluator"] == ev_name]
        if ev_results:
            scores = [r["score"] for r in ev_results]
            passed = sum(1 for r in ev_results if r["passed"])
            summary[ev_name] = {
                "avg_score": round(sum(scores) / len(scores), 4),
                "min_score": round(min(scores), 4),
                "max_score": round(max(scores), 4),
                "passed": passed,
                "total": len(ev_results),
                "pass_rate": round(passed / len(ev_results), 4),
            }
 
    await finish_run(run_id, summary)
    return {"run_id": run_id, "summary": summary, "total_samples": total}
 
 