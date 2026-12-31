from fastapi import APIRouter, Depends

from app.context import AppContext, get_context
from app.schemas import MetaResponse, ModelInfo, PatternInfo
from scalemind.training.evaluate_worldcup import patterns_with_worldcup

router = APIRouter(prefix="/api/v1", tags=["meta"])


@router.get("/meta", response_model=MetaResponse)
def meta(ctx: AppContext = Depends(get_context)) -> MetaResponse:
    """Traffic patterns, simulator settings and model information for the UI."""
    agent = ctx.agent
    training = (ctx.results or {}).get("training", {})
    if agent is None:
        model = ModelInfo(loaded=False)
    else:
        model = ModelInfo(
            loaded=True,
            state_shape=list(agent.state_shape),
            n_states=int(agent.q_table[..., 0].size),
            n_actions=agent.n_actions,
            shipped_seed=training.get("shipped_seed"),
            trained_episodes=training.get("episodes"),
        )
    return MetaResponse(
        patterns=[PatternInfo(id=p["id"], label=p["label"], description=p["description"]) for p in patterns_with_worldcup()],
        policies=["threshold", "q_learning", "fixed_4", "fixed_8"],
        config=ctx.sim_config.to_dict(),
        model=model,
        wikipedia=(ctx.results or {}).get("wikipedia"),
        errors=list(ctx.errors),
    )
