from contextlib import asynccontextmanager
 
from fastapi import FastAPI
 
from ..storage import init_db
from .routers.evals import router as evals_router
from .routers.models import router as models_router
 
 
@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    yield
 
 
app = FastAPI(
    title="LLM Eval & Red-Teaming API",
    description="Systematically evaluate LLMs for faithfulness, hallucination, toxicity, and prompt injection.",
    version="0.1.0",
    lifespan=lifespan,
)
 
app.include_router(evals_router)
app.include_router(models_router)
 
 
@app.get("/health")
async def health():
    return {"status": "ok"}
 
 