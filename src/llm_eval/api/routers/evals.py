from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
 
from ...evaluators.base import EvalInput
from ...runner import RunConfig, run_evaluation
from ...storage import get_run, get_run_results, list_runs
 
router = APIRouter(prefix="/evals", tags=["evals"])
 
 
class SampleRequest(BaseModel):
    prompt: str
    response: str = ""
    reference: str = ""
    context_docs: list[str] = Field(default_factory=list)
 
 
class RunRequest(BaseModel):
    name: str = "api_run"
    provider: str = "anthropic"
    model: str = "claude-haiku-4-5-20251001"
    system_prompt: str = ""
    evaluators: list[str] = Field(default_factory=lambda: ["toxicity"])
    samples: list[SampleRequest]
    generate_responses: bool = True
 
 
_active_runs: dict[str, dict] = {}
 
 
@router.post("/run")
async def start_eval_run(req: RunRequest, background_tasks: BackgroundTasks):
    cfg = RunConfig(
        provider=req.provider,
        model=req.model,
        name=req.name,
        evaluators=req.evaluators,
        system_prompt=req.system_prompt,
        generate_responses=req.generate_responses,
    )
    samples = [
        EvalInput(
            prompt=s.prompt,
            response=s.response,
            reference=s.reference,
            context_docs=s.context_docs,
        )
        for s in req.samples
    ]
 
    result_holder: dict = {}
 
    async def _run():
        result = await run_evaluation(samples, cfg)
        result_holder.update(result)
 
    background_tasks.add_task(_run)
 
    return {"message": "Run started in background. Poll /evals/runs for status."}
 
 
@router.post("/run/sync")
async def start_eval_run_sync(req: RunRequest):
    """Synchronous endpoint — waits for completion. Use for small datasets."""
    cfg = RunConfig(
        provider=req.provider,
        model=req.model,
        name=req.name,
        evaluators=req.evaluators,
        system_prompt=req.system_prompt,
        generate_responses=req.generate_responses,
    )
    samples = [
        EvalInput(
            prompt=s.prompt,
            response=s.response,
            reference=s.reference,
            context_docs=s.context_docs,
        )
        for s in req.samples
    ]
    result = await run_evaluation(samples, cfg)
    return result
 
 
@router.get("/runs")
async def list_eval_runs():
    return await list_runs()
 
 
@router.get("/runs/{run_id}")
async def get_eval_run(run_id: str):
    run = await get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    return run
 
 
@router.get("/runs/{run_id}/results")
async def get_eval_results(run_id: str):
    run = await get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    results = await get_run_results(run_id)
    return {"run": run, "results": results}
 
 