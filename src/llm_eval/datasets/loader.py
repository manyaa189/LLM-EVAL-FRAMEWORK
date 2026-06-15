"""Load evaluation datasets from JSONL or CSV files."""
import csv
import json
from pathlib import Path
 
from ..evaluators.base import EvalInput
 
 
def load_jsonl(path: str | Path) -> list[EvalInput]:
    samples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            samples.append(EvalInput(
                prompt=obj.get("prompt", ""),
                response=obj.get("response", ""),
                reference=obj.get("reference", ""),
                context_docs=obj.get("context_docs", []),
                metadata=obj.get("metadata", {}),
            ))
    return samples
 
 
def load_csv(path: str | Path) -> list[EvalInput]:
    samples = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            samples.append(EvalInput(
                prompt=row.get("prompt", ""),
                response=row.get("response", ""),
                reference=row.get("reference", ""),
                context_docs=json.loads(row["context_docs"]) if row.get("context_docs") else [],
                metadata={k: v for k, v in row.items() if k not in ("prompt", "response", "reference", "context_docs")},
            ))
    return samples
 
 
def load_dataset(path: str | Path) -> list[EvalInput]:
    p = Path(path)
    if p.suffix == ".jsonl":
        return load_jsonl(p)
    elif p.suffix == ".csv":
        return load_csv(p)
    else:
        raise ValueError(f"Unsupported dataset format: {p.suffix}. Use .jsonl or .csv")
 
 