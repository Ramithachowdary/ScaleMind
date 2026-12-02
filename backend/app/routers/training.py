from fastapi import APIRouter, Depends, HTTPException

from app.context import AppContext, get_context
from app.schemas import TrainingRequest, TrainingResponse
from app.services.training import run_training

router = APIRouter(prefix="/api/v1", tags=["training"])


@router.post("/training", response_model=TrainingResponse)
def train(request: TrainingRequest, ctx: AppContext = Depends(get_context)) -> TrainingResponse:
    """Train a fresh Q-learning agent live and benchmark it.

    Runs in FastAPI's threadpool (sync endpoint). One run at a time; the saved
    model on disk is not modified.
    """
    limit = ctx.settings.max_training_episodes
    if request.episodes > limit:
        raise HTTPException(status_code=422, detail=f"episodes must be <= {limit} on this server.")
    if not ctx.training_lock.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="A training run is already in progress.")
    try:
        return run_training(ctx, request)
    finally:
        ctx.training_lock.release()
