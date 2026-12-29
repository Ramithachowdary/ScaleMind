"""Evaluate controllers on identical, unseen workloads."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from scalemind.explain import explain_decision
from scalemind.environment import SCENARIOS, CloudAutoscalingEnv, SimConfig
from scalemind.policy import Policy
from scalemind.utils import summarize_episode

EVAL_SEED_START = 1_000_000


@dataclass
class EpisodeResult:
    summary: dict[str, float]
    trace: list[dict[str, Any]]


@dataclass
class EvaluationResult:
    episodes: pd.DataFrame  # one row per (policy, scenario, seed)
    summary: pd.DataFrame  # mean over seeds per (policy, scenario)
    traces: dict[str, dict[str, list[dict[str, Any]]]]  # scenario -> policy -> steps


def run_episode(
    env: CloudAutoscalingEnv,
    policy: Policy,
    scenario: str,
    seed: int,
    *,
    intensity: float = 1.0,
    duration: int | None = None,
    initial_queue: float = 0.0,
    start_instances: int | None = None,
    workload: np.ndarray | None = None,
) -> EpisodeResult:
    """Run one episode.

    The workload depends only on ``(scenario, seed, intensity, duration)``, so
    every policy given the same arguments faces identical traffic and the same
    initial backlog. A policy that pins its fleet size (fixed-N) keeps it;
    otherwise the episode starts with ``start_instances`` (or the config
    default).

    Each trace row also holds the discretised ``state`` observed before the
    action and, for policies exposing ``q_values(obs)``, the learned Q-values
    used for that decision.
    """
    policy.reset()
    options: dict[str, Any] = {
        "scenario": scenario,
        "workload_seed": seed,
        "intensity": intensity,
        "initial_queue": initial_queue,
    }
    if duration is not None:
        options["duration"] = duration
    initial = policy.initial_instances if policy.initial_instances is not None else start_instances
    if initial is not None:
        options["initial_instances"] = initial

    if workload is not None:
        options["workload"] = workload
        options["scenario_name"] = scenario

    explain = getattr(policy, "explain", False)
    q_values = getattr(policy, "q_values", None)
    obs, info = env.reset(options=options)
    steps, trace = [], []
    done = False
    while not done:
        before = info["metrics"]
        state = [int(level) for level in obs]
        values = q_values(obs) if q_values else None
        action = policy.select_action(obs, before)
        obs, _, terminated, truncated, info = env.step(action)
        metrics = info["metrics"]
        steps.append(metrics)
        row = {**asdict(metrics), "action": action, "state": state, "q_values": values}
        if explain:
            row["explanation"] = explain_decision(env.config, before, action)
        trace.append(row)
        done = terminated or truncated
    return EpisodeResult(summarize_episode(steps), trace)


def evaluate(
    policies: Sequence[Policy],
    sim_config: SimConfig | None = None,
    scenarios: Sequence[str] = SCENARIOS,
    n_seeds: int = 20,
) -> EvaluationResult:
    """Compare policies on ``n_seeds`` unseen workloads per scenario.

    Each policy sees exactly the same workloads. Traces are kept for the first
    seed of each scenario so the dashboard can plot a representative episode.
    """
    env = CloudAutoscalingEnv(sim_config)
    rows: list[dict[str, Any]] = []
    traces: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for scenario in scenarios:
        for offset in range(n_seeds):
            seed = EVAL_SEED_START + offset
            for policy in policies:
                result = run_episode(env, policy, scenario, seed)
                rows.append(
                    {
                        "policy": policy.name,
                        "scenario": scenario,
                        "seed": seed,
                        **result.summary,
                    }
                )
                if offset == 0:
                    traces.setdefault(scenario, {})[policy.name] = result.trace

    episodes = pd.DataFrame(rows)
    summary = (
        episodes.drop(columns="seed")
        .groupby(["policy", "scenario"], sort=False)
        .mean()
        .reset_index()
    )
    return EvaluationResult(episodes=episodes, summary=summary, traces=traces)
