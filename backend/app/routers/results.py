from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from app.context import AppContext, get_context

router = APIRouter(prefix="/api/v1", tags=["results"])


@router.get("/results")
def results(ctx: AppContext = Depends(get_context)) -> dict[str, Any]:
    """Saved evaluation results (summaries only, without per-step comparisons)."""
    if ctx.results is None:
        raise HTTPException(status_code=503, detail="Saved results are not loaded. " + " ".join(ctx.errors))
    return ctx.results_summary or {}


@router.get("/demo")
def demo(ctx: AppContext = Depends(get_context)) -> dict[str, Any]:
    """Saved results including the per-step Rule vs RL comparisons used by demo mode."""
    if ctx.results is None:
        raise HTTPException(status_code=503, detail="Saved results are not loaded. " + " ".join(ctx.errors))
    return ctx.results
