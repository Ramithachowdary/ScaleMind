from fastapi import APIRouter, Depends

from app.context import AppContext, get_context
from app.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(ctx: AppContext = Depends(get_context)) -> HealthResponse:
    """Cheap liveness probe; the frontend polls it to detect a cold start."""
    return HealthResponse(
        status="ok",
        model_loaded=ctx.active_agent is not None,
        results_loaded=ctx.results is not None,
    )
