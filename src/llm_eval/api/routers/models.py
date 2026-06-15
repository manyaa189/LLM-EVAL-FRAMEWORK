from fastapi import APIRouter, HTTPException
from ...providers import get_provider
 
router = APIRouter(prefix="/models", tags=["models"])
 
 
@router.get("/{provider}")
async def list_models(provider: str):
    try:
        p = get_provider(provider)
        models = await p.list_models()
        return {"provider": provider, "models": models}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Could not reach provider: {e}")
 