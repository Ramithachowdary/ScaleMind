"""Evaluate controllers on identical, unseen workloads."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from scalemind.environment import SCENARIOS, CloudAutoscalingEnv, SimConfig
from scalemind.policy import Policy
from scalemind.training.train_agent import TRAIN_SEED_LIMIT
from scalemind.utils import summarize_episode

EVAL_SEED_START = TRAIN_SEED_LIMIT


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
    env: CloudAutoscalingEnv, policy: Policy, scenario: str, seed: int
) -> EpisodeResult:
    """Run one episode; the workload depends only on ``(scenario, seed)``."""
    policy.reset()
    options: dict[str, Any] = {"scenario": scenario, "workload_seed": seed}
    if policy.initial_instances is not None:
        options["initial_instances"] = policy.initial_instances

    obs, info = env.reset(options=options)
    steps, trace = [], []
    done = False
    while not done:
        action = policy.select_action(obs, info["metrics"])
        obs, _, terminated, truncated, info = env.step(action)
        metrics = info["metrics"]
        steps.append(metrics)
        trace.append({**asdict(metrics), "action": action})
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
