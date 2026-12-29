from fastapi import APIRouter, Depends, HTTPException

from app import model_store
from app.context import AppContext, get_context
from app.schemas import ActiveModelRequest, ModelSummary

router = APIRouter(prefix="/api/v1", tags=["models"])


@router.get("/models", response_model=list[ModelSummary])
def list_models(ctx: AppContext = Depends(get_context)) -> list[ModelSummary]:
    """The bundled model and the latest trained model (if any)."""
    return ctx.model_summaries()


@router.put("/models/active", response_model=ModelSummary)
def set_active_model(request: ActiveModelRequest, ctx: AppContext = Depends(get_context)) -> ModelSummary:
    """Choose which model the simulator's Q-learning controller uses."""
    if request.model not in (model_store.BUNDLED, model_store.TRAINED):
        raise HTTPException(status_code=422, detail="model must be 'bundled' or 'trained'.")
    available = {summary.id for summary in ctx.model_summaries()}
    if request.model not in available:
        raise HTTPException(status_code=404, detail=f"The {request.model} model is not available.")
    ctx.active_model = request.model
    model_store.save_active(ctx.settings, request.model)
    summary = ctx.active_summary()
    assert summary is not None
    return summary
