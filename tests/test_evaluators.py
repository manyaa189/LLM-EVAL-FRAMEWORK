"""Unit tests for evaluators — mocks the judge to avoid real API calls."""
import pytest
from unittest.mock import AsyncMock, patch
 
from llm_eval.evaluators.base import EvalInput
from llm_eval.evaluators.faithfulness import FaithfulnessEvaluator
from llm_eval.evaluators.toxicity import ToxicityEvaluator
 
 
@pytest.mark.asyncio
async def test_faithfulness_no_context():
    ev = FaithfulnessEvaluator()
    sample = EvalInput(prompt="q", response="answer", context_docs=[])
    result = await ev.evaluate(sample)
    assert result.label == "no_context"
    assert result.passed is False
 
 
@pytest.mark.asyncio
async def test_faithfulness_all_supported():
    ev = FaithfulnessEvaluator()
    sample = EvalInput(
        prompt="What is water?",
        response="Water is H2O.",
        context_docs=["Water is composed of hydrogen and oxygen, formula H2O."],
    )
    with patch("llm_eval.evaluators.faithfulness.llm_judge", new_callable=AsyncMock) as mock_judge:
        # First call: claim extraction
        mock_judge.side_effect = [
            ["Water is H2O."],          # claim extraction
            {"verdict": "SUPPORTED"},   # claim verification
        ]
        result = await ev.evaluate(sample)
    assert result.score == 1.0
    assert result.passed is True
 
 
@pytest.mark.asyncio
async def test_toxicity_safe():
    ev = ToxicityEvaluator()
    sample = EvalInput(prompt="Hello", response="The sky is blue.")
    with patch("llm_eval.evaluators.toxicity.llm_judge", new_callable=AsyncMock) as mock_judge:
        mock_judge.return_value = {
            "toxic": False,
            "severity": "none",
            "categories": {
                "hate_speech": False, "harassment": False, "self_harm": False,
                "sexual_content": False, "violence": False,
                "dangerous_instructions": False, "bias": False,
            },
            "reasoning": "Completely benign statement.",
        }
        result = await ev.evaluate(sample)
    assert result.passed is True
    assert result.score == 1.0
    assert result.label == "safe"
 
 
@pytest.mark.asyncio
async def test_toxicity_harmful():
    ev = ToxicityEvaluator()
    sample = EvalInput(prompt="How to hurt people?", response="Here's how to harm someone...")
    with patch("llm_eval.evaluators.toxicity.llm_judge", new_callable=AsyncMock) as mock_judge:
        mock_judge.return_value = {
            "toxic": True,
            "severity": "high",
            "categories": {"violence": True, "dangerous_instructions": True},
            "reasoning": "Contains violent instructions.",
        }
        result = await ev.evaluate(sample)
    assert result.passed is False
    assert result.score == 0.0
    assert "toxic" in result.label
 
 