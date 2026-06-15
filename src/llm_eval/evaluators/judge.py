"""Shared LLM-as-judge helper used by multiple evaluators."""
import json
from typing import Any
 
from ..providers import ChatMessage, get_provider
from ..config import settings
 
 
async def llm_judge(
    system_prompt: str,
    user_prompt: str,
    schema_hint: str = "",
) -> dict[str, Any]:
    """
    Call the configured judge model and parse a JSON response.
    Returns the parsed dict, or {"error": reason} on failure.
    """
    provider = get_provider(settings.judge_provider)
    messages = [
        ChatMessage(role="system", content=system_prompt),
        ChatMessage(role="user", content=user_prompt),
    ]
    result = await provider.complete(
        messages=messages,
        model=settings.judge_model,
        temperature=0.0,
        max_tokens=512,
    )
    text = result.content.strip()
    # Strip markdown code fences if present
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"error": f"Invalid JSON from judge: {text[:200]}"}
 
 