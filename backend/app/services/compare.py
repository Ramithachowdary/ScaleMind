"""Run the rule-based autoscaler and the learned agent on the same traffic."""

from __future__ import annotations

from typing import Any

import numpy as np
from fastapi import HTTPException

from app.context import AppContext
from app.schemas import CompareRequest, CompareResponse, PolicyRun
from scalemind.agent import QLearningPolicy
from scalemind.baselines import FixedAutoscaler, ThresholdAutoscaler
from scalemind.data.wikipedia import TRACE_NAME, wikipedia_workload
from scalemind.data.worldcup import DEMO_DAY, TRACE_NAME as WORLDCUP_NAME, worldcup_workload
from scalemind.environment import CloudAutoscalingEnv
from scalemind.training.evaluate_agent import run_episode
from scalemind.training.evaluate_worldcup import patterns_with_worldcup
from scalemind.utils.serialization import compact_trace

PATTERN_INFO = {p["id"]: p for p in patterns_with_worldcup()}
PATTERN_INFO["custom"] = {
    "id": "custom",
    "label": "Custom traffic",
    "description": "Traffic you typed in, stretched over the episode. Never seen in training.",
    "scenario": "custom",
}
CUSTOM_MAX = 2000.0


def custom_workload(values: list[float], length: int) -> np.ndarray:
    """Hold each typed value for an equal share of the episode."""
    arr = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0) or np.any(arr > CUSTOM_MAX):
        raise HTTPException(status_code=422, detail=f"Traffic values must be between 0 and {CUSTOM_MAX:.0f}.")
    idx = np.minimum((np.arange(length) * len(arr)) // length, len(arr) - 1)
    return arr[idx]


def build_policy(name: str, ctx: AppContext) -> Any:
    if name == "threshold":
        return ThresholdAutoscaler()
    if name.startswith("fixed_"):
        return FixedAutoscaler(int(name.split("_")[1]))
    if ctx.agent is None:
        raise HTTPException(status_code=503, detail="The trained model is not loaded. " + " ".join(ctx.errors))
    return QLearningPolicy(ctx.agent)


def compare(ctx: AppContext, request: CompareRequest) -> CompareResponse:
    if len(set(request.policies)) != len(request.policies):
        raise HTTPException(status_code=422, detail="Duplicate policies requested.")
    cfg = ctx.sim_config
    env = CloudAutoscalingEnv(cfg)
    pattern = PATTERN_INFO[request.pattern]
    custom = None
    if request.pattern == "custom":
        if not request.traffic:
            raise HTTPException(status_code=422, detail="Custom pattern needs a traffic list.")
        custom = custom_workload(request.traffic, cfg.episode_length)
    runs = []
    for name in request.policies:
        policy = build_policy(name, ctx)
        if request.pattern == TRACE_NAME:
            workload = wikipedia_workload(cfg.episode_length, cfg.peak_demand)
            result = run_episode(env, policy, TRACE_NAME, 0, workload=workload)
        elif request.pattern == WORLDCUP_NAME:
            workload = worldcup_workload(DEMO_DAY, cfg.episode_length, cfg.peak_demand)
            result = run_episode(env, policy, WORLDCUP_NAME, 0, workload=workload)
        elif custom is not None:
            result = run_episode(env, policy, "custom", 0, workload=custom)
        else:
            result = run_episode(env, policy, pattern["scenario"], request.seed)
        runs.append(
            PolicyRun(
                name=policy.name,
                summary={k: round(float(v), 4) for k, v in result.summary.items()},
                trace=compact_trace(result.trace),
            )
        )
    return CompareResponse(
        pattern=request.pattern,
        label=pattern["label"],
        description=pattern["description"],
        seed=None if request.pattern in (TRACE_NAME, WORLDCUP_NAME, "custom") else request.seed,
        duration=cfg.episode_length,
        sla_latency_ms=cfg.sla_latency_ms,
        startup_delay=cfg.startup_delay,
        policies=runs,
    )
