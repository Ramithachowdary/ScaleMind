from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from app.context import AppContext, get_context

router = APIRouter(prefix="/api/v1", tags=["results"])


@router.get("/results")
def saved_results(ctx: AppContext = Depends(get_context)) -> dict[str, Any]:
    """Saved training curve and benchmark results (without per-step traces)."""
    summary = ctx.results_summary
    if summary is None:
        raise HTTPException(status_code=404, detail="No saved results on the server.")
    return summary
