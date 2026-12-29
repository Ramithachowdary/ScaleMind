from fastapi import APIRouter, Depends

from app.context import AppContext, get_context
from app.schemas import (
    DEFAULT_POLICIES,
    DURATION_MAX,
    DURATION_MIN,
    INTENSITY_MAX,
    INTENSITY_MIN,
    MetaResponse,
    ModelInfo,
    SimulationLimits,
)
from scalemind.environment import SCENARIOS

router = APIRouter(prefix="/api/v1", tags=["meta"])


@router.get("/meta", response_model=MetaResponse)
def meta(ctx: AppContext = Depends(get_context)) -> MetaResponse:
    """Everything the UI needs to build its controls and explain the setup."""
    agent, active = ctx.active_agent, ctx.active_summary()
    if agent is None or active is None:
        model = ModelInfo(loaded=False)
    else:
        model = ModelInfo(
            loaded=True,
            id=active.id,
            state_shape=list(agent.state_shape),
            n_states=int(agent.q_table[..., 0].size),
            n_actions=agent.n_actions,
            trained_episodes=active.trained_episodes,
        )
    return MetaResponse(
        scenarios=list(SCENARIOS),
        default_policies=DEFAULT_POLICIES,
        config=ctx.sim_config.to_dict(),
        model=model,
        models=ctx.model_summaries(),
        active_model=ctx.active_model,
        limits=SimulationLimits(
            intensity_min=INTENSITY_MIN,
            intensity_max=INTENSITY_MAX,
            duration_min=DURATION_MIN,
            duration_max=DURATION_MAX,
            duration_default=ctx.sim_config.episode_length,
        ),
        max_training_episodes=ctx.settings.max_training_episodes,
    )
