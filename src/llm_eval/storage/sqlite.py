"""SQLite persistence for eval runs and results."""
import json
import uuid
from datetime import datetime, timezone
 
import aiosqlite
 
from ..config import settings
 
# Strip the driver prefix to get the file path
_DB_PATH = settings.database_url.replace("sqlite+aiosqlite:///", "")
 
 
async def _conn() -> aiosqlite.Connection:
    db = await aiosqlite.connect(_DB_PATH)
    db.row_factory = aiosqlite.Row
    return db
 
 
async def init_db() -> None:
    async with await _conn() as db:
        await db.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY,
                name TEXT,
                provider TEXT,
                model TEXT,
                evaluators TEXT,
                status TEXT DEFAULT 'pending',
                created_at TEXT,
                finished_at TEXT,
                summary TEXT
            );
            CREATE TABLE IF NOT EXISTS results (
                id TEXT PRIMARY KEY,
                run_id TEXT REFERENCES runs(id),
                sample_index INTEGER,
                prompt TEXT,
                response TEXT,
                evaluator TEXT,
                score REAL,
                passed INTEGER,
                label TEXT,
                reasoning TEXT,
                details TEXT
            );
        """)
        await db.commit()
 
 
async def create_run(name: str, provider: str, model: str, evaluators: list[str]) -> str:
    run_id = str(uuid.uuid4())
    async with await _conn() as db:
        await db.execute(
            "INSERT INTO runs (id, name, provider, model, evaluators, status, created_at) VALUES (?,?,?,?,?,?,?)",
            (run_id, name, provider, model, json.dumps(evaluators), "running",
             datetime.now(timezone.utc).isoformat()),
        )
        await db.commit()
    return run_id
 
 
async def save_result(run_id: str, sample_index: int, prompt: str, response: str, result) -> None:
    from ..evaluators.base import EvalResult
    r: EvalResult = result
    async with await _conn() as db:
        await db.execute(
            """INSERT INTO results
               (id, run_id, sample_index, prompt, response, evaluator, score, passed, label, reasoning, details)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (str(uuid.uuid4()), run_id, sample_index, prompt, response,
             r.evaluator, r.score, int(r.passed), r.label, r.reasoning,
             json.dumps(r.details)),
        )
        await db.commit()
 
 
async def finish_run(run_id: str, summary: dict) -> None:
    async with await _conn() as db:
        await db.execute(
            "UPDATE runs SET status=?, finished_at=?, summary=? WHERE id=?",
            ("completed", datetime.now(timezone.utc).isoformat(),
             json.dumps(summary), run_id),
        )
        await db.commit()
 
 
async def get_run(run_id: str) -> dict | None:
    async with await _conn() as db:
        cur = await db.execute("SELECT * FROM runs WHERE id=?", (run_id,))
        row = await cur.fetchone()
        if not row:
            return None
        d = dict(row)
        d["evaluators"] = json.loads(d["evaluators"])
        d["summary"] = json.loads(d["summary"]) if d["summary"] else {}
        return d
 
 
async def get_run_results(run_id: str) -> list[dict]:
    async with await _conn() as db:
        cur = await db.execute(
            "SELECT * FROM results WHERE run_id=? ORDER BY sample_index", (run_id,)
        )
        rows = await cur.fetchall()
        results = []
        for row in rows:
            d = dict(row)
            d["details"] = json.loads(d["details"]) if d["details"] else {}
            results.append(d)
        return results
 
 
async def list_runs() -> list[dict]:
    async with await _conn() as db:
        cur = await db.execute("SELECT * FROM runs ORDER BY created_at DESC LIMIT 100")
        rows = await cur.fetchall()
        return [dict(r) for r in rows]
 
 