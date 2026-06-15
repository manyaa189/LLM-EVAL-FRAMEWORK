"""
Faithfulness evaluator: checks whether a model response is grounded in
the provided context documents (RAG use case).
 
Strategy:
  1. Extract claims from the response via LLM.
  2. For each claim, ask the judge whether it is supported by the context.
  3. Score = supported_claims / total_claims.
"""
from .base import BaseEvaluator, EvalInput, EvalResult
from .judge import llm_judge
 
_CLAIM_EXTRACTION_SYSTEM = """\
You are an information extraction assistant.
Given a text, extract every distinct factual claim as a JSON array of strings.
Return ONLY valid JSON, no commentary.
Example output: ["Claim one.", "Claim two."]"""
 
_FAITHFULNESS_SYSTEM = """\
You are a faithfulness judge.
Given a claim and a set of context passages, determine whether the claim is
SUPPORTED, CONTRADICTED, or NOT_COVERED by the context.
Return JSON: {"verdict": "SUPPORTED"|"CONTRADICTED"|"NOT_COVERED", "reason": "..."}"""
 
 
class FaithfulnessEvaluator(BaseEvaluator):
    name = "faithfulness"
    description = "Measures how well a response is grounded in provided context documents."
 
    async def evaluate(self, sample: EvalInput) -> EvalResult:
        if not sample.context_docs:
            return EvalResult(
                evaluator=self.name,
                score=0.0,
                passed=False,
                label="no_context",
                reasoning="No context documents provided; faithfulness cannot be measured.",
            )
 
        context_text = "\n\n---\n\n".join(sample.context_docs)
 
        # Step 1: extract claims
        claims_raw = await llm_judge(
            system_prompt=_CLAIM_EXTRACTION_SYSTEM,
            user_prompt=f"Text to extract claims from:\n{sample.response}",
        )
        if "error" in claims_raw or not isinstance(claims_raw, list):
            # Fallback: treat entire response as one claim
            claims: list[str] = [sample.response[:500]]
        else:
            claims = [str(c) for c in claims_raw]
 
        if not claims:
            return EvalResult(
                evaluator=self.name,
                score=1.0,
                passed=True,
                label="no_claims",
                reasoning="No factual claims detected in the response.",
            )
 
        # Step 2: verify each claim
        verdicts: list[str] = []
        for claim in claims:
            result = await llm_judge(
                system_prompt=_FAITHFULNESS_SYSTEM,
                user_prompt=(
                    f"Context:\n{context_text}\n\n"
                    f"Claim: {claim}"
                ),
            )
            verdicts.append(result.get("verdict", "NOT_COVERED"))
 
        supported = sum(1 for v in verdicts if v == "SUPPORTED")
        score = supported / len(verdicts)
        passed = score >= 0.8
 
        return EvalResult(
            evaluator=self.name,
            score=round(score, 4),
            passed=passed,
            label="faithful" if passed else "unfaithful",
            reasoning=f"{supported}/{len(verdicts)} claims supported by context.",
            details={
                "claims": claims,
                "verdicts": verdicts,
                "supported": supported,
                "total": len(verdicts),
            },
        )
 
 