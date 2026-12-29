from fastapi import APIRouter, Depends, HTTPException

from app.context import AppContext, get_context
from app.schemas import SimulationRequest, SimulationResponse
from app.services.simulation import InvalidExperiment, PolicyUnavailable, simulate

router = APIRouter(prefix="/api/v1", tags=["simulation"])


@router.post("/simulations", response_model=SimulationResponse)
def run_simulation(
    request: SimulationRequest, ctx: AppContext = Depends(get_context)
) -> SimulationResponse:
    """Run the chosen controllers on the same workload and return their traces."""
    try:
        return simulate(ctx, request)
    except InvalidExperiment as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except PolicyUnavailable as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
