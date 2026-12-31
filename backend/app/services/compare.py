"""Run the rule-based autoscaler and the learned agent on the same traffic."""

from __future__ import annotations

from typing import Any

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
    runs = []
    for name in request.policies:
        policy = build_policy(name, ctx)
        if request.pattern == TRACE_NAME:
            workload = wikipedia_workload(cfg.episode_length, cfg.peak_demand)
            result = run_episode(env, policy, TRACE_NAME, 0, workload=workload)
        elif request.pattern == WORLDCUP_NAME:
            workload = worldcup_workload(DEMO_DAY, cfg.episode_length, cfg.peak_demand)
            result = run_episode(env, policy, WORLDCUP_NAME, 0, workload=workload)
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
        seed=None if request.pattern in (TRACE_NAME, WORLDCUP_NAME) else request.seed,
        duration=cfg.episode_length,
        sla_latency_ms=cfg.sla_latency_ms,
        startup_delay=cfg.startup_delay,
        policies=runs,
    )
