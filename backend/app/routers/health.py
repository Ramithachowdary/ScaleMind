from fastapi import APIRouter, Depends

from app.context import AppContext, get_context
from app.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(ctx: AppContext = Depends(get_context)) -> HealthResponse:
    """Liveness probe. `status` is "degraded" if the model or results failed to load."""
    healthy = ctx.agent is not None and ctx.results is not None
    return HealthResponse(
        status="ok" if healthy else "degraded",
        model_loaded=ctx.agent is not None,
        results_loaded=ctx.results is not None,
        errors=list(ctx.errors),
    )
