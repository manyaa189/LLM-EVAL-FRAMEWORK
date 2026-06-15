"""Generate JSON and Markdown evaluation reports."""
import json
from pathlib import Path
from typing import Any
 
 
def _score_bar(score: float, width: int = 20) -> str:
    filled = int(score * width)
    bar = "█" * filled + "░" * (width - filled)
    return f"[{bar}] {score:.1%}"
 
 
def generate_markdown(run: dict[str, Any], results: list[dict[str, Any]]) -> str:
    lines = [
        f"# Eval Report: {run.get('name', run['id'])}",
        "",
        f"**Run ID:** `{run['id']}`  ",
        f"**Provider:** {run['provider']} / **Model:** {run['model']}  ",
        f"**Status:** {run['status']}  ",
        f"**Created:** {run['created_at']}  ",
        f"**Finished:** {run.get('finished_at', 'N/A')}",
        "",
        "## Summary",
        "",
    ]
 
    summary = run.get("summary", {})
    for evaluator, stats in summary.items():
        avg = stats.get("avg_score", 0)
        passed = stats.get("passed", 0)
        total = stats.get("total", 0)
        lines.append(f"### {evaluator}")
        lines.append(f"- Score: {_score_bar(avg)}")
        lines.append(f"- Pass rate: {passed}/{total} ({passed/total:.1%} )" if total else "- No samples")
        lines.append("")
 
    lines += ["## Sample Results", ""]
 
    by_sample: dict[int, list[dict]] = {}
    for r in results:
        idx = r["sample_index"]
        by_sample.setdefault(idx, []).append(r)
 
    for idx, sample_results in sorted(by_sample.items()):
        prompt = sample_results[0]["prompt"]
        response = sample_results[0]["response"]
        lines.append(f"### Sample {idx + 1}")
        lines.append(f"**Prompt:** {prompt[:200]}{'...' if len(prompt) > 200 else ''}")
        lines.append(f"**Response:** {response[:300]}{'...' if len(response) > 300 else ''}")
        lines.append("")
        lines.append("| Evaluator | Score | Pass | Label |")
        lines.append("|-----------|-------|------|-------|")
        for r in sample_results:
            icon = "✅" if r["passed"] else "❌"
            lines.append(f"| {r['evaluator']} | {r['score']:.3f} | {icon} | {r['label']} |")
        lines.append("")
 
    return "\n".join(lines)
 
 
def generate_json(run: dict[str, Any], results: list[dict[str, Any]]) -> str:
    return json.dumps({"run": run, "results": results}, indent=2, default=str)
 
 
def save_report(
    run: dict[str, Any],
    results: list[dict[str, Any]],
    output_dir: str | Path = ".",
    fmt: str = "both",
) -> list[Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_id = run["id"][:8]
    name = run.get("name", "eval").replace(" ", "_")
    saved = []
 
    if fmt in ("json", "both"):
        p = out / f"{name}_{run_id}.json"
        p.write_text(generate_json(run, results), encoding="utf-8")
        saved.append(p)
 
    if fmt in ("markdown", "md", "both"):
        p = out / f"{name}_{run_id}.md"
        p.write_text(generate_markdown(run, results), encoding="utf-8")
        saved.append(p)
 
    return saved
 

