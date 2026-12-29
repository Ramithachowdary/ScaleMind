"""Live training: train a fresh agent and compare it with the baselines.

The trained Q-table is saved as the "latest trained model" next to (never over)
the bundled one. It is used by the simulator only once activated.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from datetime import datetime, timezone

import pandas as pd

from app import model_store
from app.context import AppContext
from app.schemas import ModelSummary, TrainingRequest, TrainingResponse
from app.services.simulation import build_policy
from scalemind.agent import QLearningConfig, QLearningPolicy
from scalemind.environment import SCENARIOS
from scalemind.training import evaluate, train_agent
from scalemind.training.train_agent import TRAIN_BACKLOG_PROBABILITY, TRAIN_INTENSITY_RANGE
from scalemind.utils.serialization import training_curve

_BASELINES = ("fixed_4", "fixed_8", "threshold")
_TARGET_CURVE_POINTS = 120


def run_training(ctx: AppContext, request: TrainingRequest) -> TrainingResponse:
    started = time.perf_counter()
    agent_config = QLearningConfig(seed=request.seed)
    agent, history_rows = train_agent(
        ctx.sim_config,
        agent_config,
        episodes=request.episodes,
        seed=request.seed,
    )
    history = pd.DataFrame(history_rows)
    stride = max(1, request.episodes // _TARGET_CURVE_POINTS)
    curve = training_curve(history, window=max(1, min(50, request.episodes // 10)), stride=stride)

    policies = [build_policy(name, ctx.sim_config, None) for name in _BASELINES]
    policies.append(QLearningPolicy(agent))
    result = evaluate(policies, ctx.sim_config, SCENARIOS, request.eval_seeds)
    overall = (
        result.episodes.drop(columns=["seed", "scenario"])
        .groupby("policy", sort=False)
        .mean()
        .round(4)
        .reset_index()
        .to_dict(orient="records")
    )
    summary = ModelSummary(
        id=model_store.TRAINED,
        label="Trained agent",
        trained_episodes=request.episodes,
        seed=request.seed,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        hyperparameters=asdict(agent_config),
        benchmark=overall,
    )
    info = {
        "summary": summary.model_dump(),
        "environment": ctx.sim_config.to_dict(),
        "training_intensity_range": list(TRAIN_INTENSITY_RANGE),
        "training_backlog_probability": TRAIN_BACKLOG_PROBABILITY,
    }
    model_store.save_trained(ctx.settings, agent, info)
    ctx.trained_agent, ctx.trained_info = agent, info

    return TrainingResponse(
        episodes=request.episodes,
        seed=request.seed,
        eval_seeds=request.eval_seeds,
        duration_s=round(time.perf_counter() - started, 2),
        curve=curve,
        overall=overall,
        model=summary,
    )
