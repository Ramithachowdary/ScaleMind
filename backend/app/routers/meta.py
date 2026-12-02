from fastapi import APIRouter, Depends

from app.context import AppContext, get_context
from app.schemas import DEFAULT_POLICIES, MetaResponse, ModelInfo
from scalemind.environment import SCENARIOS

router = APIRouter(prefix="/api/v1", tags=["meta"])


@router.get("/meta", response_model=MetaResponse)
def meta(ctx: AppContext = Depends(get_context)) -> MetaResponse:
    """Everything the UI needs to build its controls and explain the setup."""
    if ctx.agent is None:
        model = ModelInfo(loaded=False)
    else:
        trained = ctx.results["training"]["episodes"] if ctx.results else None
        model = ModelInfo(
            loaded=True,
            state_shape=list(ctx.agent.state_shape),
            n_states=int(ctx.agent.q_table[..., 0].size),
            n_actions=ctx.agent.n_actions,
            trained_episodes=trained,
        )
    return MetaResponse(
        scenarios=list(SCENARIOS),
        default_policies=DEFAULT_POLICIES,
        config=ctx.sim_config.to_dict(),
        model=model,
        max_training_episodes=ctx.settings.max_training_episodes,
    )
