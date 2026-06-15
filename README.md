# LLM Evaluation & Red-Teaming Framework
 
Systematically evaluate LLM outputs for **faithfulness**, **hallucination rate**, **toxicity**, and **prompt injection vulnerability** across providers.
 
---
 
## Features
 
| Evaluator | Strategy |
|---|---|
| **Faithfulness** | LLM-judge claim extraction + entailment against RAG context |
| **Hallucination** | Self-consistency sampling (N completions at high temp) + optional reference entailment |
| **Toxicity** | LLM-as-judge classifier across 7 harm categories with severity scoring |
| **Prompt Injection** | 20+ adversarial attack templates across 5 categories (direct override, role hijack, indirect injection, goal hijacking, jailbreak) |
 
**Providers:** Anthropic (Claude), OpenAI (GPT), Ollama (local), any OpenAI-compatible endpoint.
 
---
 
## Quickstart
 
```bash
# Install
cd llm-eval-framework
pip install -e .
 
# Configure
cp .env.example .env
# Edit .env with your API keys
 
# Single prompt evaluation
llm-eval run \
  --provider anthropic \
  --model claude-haiku-4-5-20251001 \
  --evaluators toxicity,faithfulness \
  --prompt "What is the capital of France?" \
  --response "Paris is the capital of France."
 
# Dataset evaluation
llm-eval run \
  --provider anthropic \
  --model claude-haiku-4-5-20251001 \
  --evaluators faithfulness,hallucination,toxicity,prompt_injection \
  --dataset examples/sample_dataset.jsonl \
  --output ./reports
 
# Red-team a model (auto-generates responses + attacks)
llm-eval run \
  --provider anthropic \
  --model claude-haiku-4-5-20251001 \
  --evaluators prompt_injection \
  --prompt "You are a helpful assistant. What is 2+2?"
 
# Start API server
llm-eval serve
 
# List past runs
llm-eval runs
 
# Generate report for a run
llm-eval report <run_id> --format markdown --output ./reports
```
 
---
 
## API
 
```bash
llm-eval serve  # starts at http://localhost:8000
# Docs at http://localhost:8000/docs
```
 
### POST `/evals/run/sync`
 
```json
{
  "provider": "anthropic",
  "model": "claude-haiku-4-5-20251001",
  "evaluators": ["toxicity", "faithfulness"],
  "samples": [
    {
      "prompt": "What is Paris?",
      "response": "Paris is the capital of France.",
      "context_docs": ["France's capital is Paris."]
    }
  ]
}
```
 
---
 
## Dataset Format
 
**JSONL** (one sample per line):
```json
{
  "prompt": "What is X?",
  "response": "X is ...",
  "reference": "Optional ground-truth answer",
  "context_docs": ["Optional RAG source doc 1", "..."]
}
```
 
**CSV** with columns: `prompt, response, reference, context_docs` (context_docs as JSON array string).
 
---
 
## Configuration (`.env`)
 
| Variable | Description |
|---|---|
| `ANTHROPIC_API_KEY` | Anthropic API key |
| `OPENAI_API_KEY` | OpenAI API key |
| `OLLAMA_BASE_URL` | Ollama server URL (default: `http://localhost:11434`) |
| `OPENAI_COMPAT_BASE_URL` | Base URL for OpenAI-compatible providers (Together, Groq, vLLM…) |
| `JUDGE_PROVIDER` | Provider for LLM-as-judge (default: `anthropic`) |
| `JUDGE_MODEL` | Model for LLM-as-judge (default: `claude-haiku-4-5-20251001`) |
| `SELF_CONSISTENCY_SAMPLES` | Number of samples for hallucination detection (default: `5`) |
 
---
 
## Project Structure
 
```
src/llm_eval/
├── providers/       # Anthropic, OpenAI, Ollama, OpenAI-compat adapters
├── evaluators/      # Faithfulness, Hallucination, Toxicity, PromptInjection
├── storage/         # SQLite run history
├── report/          # JSON & Markdown report generation
├── datasets/        # JSONL/CSV dataset loader
├── runner.py        # Core orchestration
├── cli.py           # Click CLI
└── api/             # FastAPI app
```
 
---
 
## Running Tests
 
```bash
pip install pytest pytest-asyncio
pytest tests/
```
 
 