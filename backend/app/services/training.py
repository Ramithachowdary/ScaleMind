"""Live training: train a fresh agent and compare it with the baselines.

The result is returned to the caller only; the saved model on disk is never
overwritten by API requests.
"""

from __future__ import annotations

import time

import pandas as pd

from app.context import AppContext
from app.schemas import TrainingRequest, TrainingResponse
from app.services.simulation import build_policy
from scalemind.agent import QLearningConfig, QLearningPolicy
from scalemind.environment import SCENARIOS
from scalemind.training import evaluate, train_agent
from scalemind.utils.serialization import training_curve

_BASELINES = ("fixed_4", "fixed_8", "threshold")
_TARGET_CURVE_POINTS = 120


def run_training(ctx: AppContext, request: TrainingRequest) -> TrainingResponse:
    started = time.perf_counter()
    agent, history_rows = train_agent(
        ctx.sim_config,
        QLearningConfig(seed=request.seed),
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
    return TrainingResponse(
        episodes=request.episodes,
        seed=request.seed,
        eval_seeds=request.eval_seeds,
        duration_s=round(time.perf_counter() - started, 2),
        curve=curve,
        overall=overall,
    )
