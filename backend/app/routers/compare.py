from fastapi import APIRouter, Depends

from app.context import AppContext, get_context
from app.schemas import CompareRequest, CompareResponse
from app.services.compare import compare

router = APIRouter(prefix="/api/v1", tags=["compare"])


@router.post("/compare", response_model=CompareResponse)
def compare_policies(request: CompareRequest, ctx: AppContext = Depends(get_context)) -> CompareResponse:
    """Run the selected policies on the same traffic pattern and return per-step traces.

    The Q-learning trace includes a plain-language explanation for every step.
    """
    return compare(ctx, request)
