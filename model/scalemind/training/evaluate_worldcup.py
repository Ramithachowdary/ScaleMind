"""Evaluate the shipped model on real WorldCup98 match days (no retraining).

    python -m scalemind.training.evaluate_worldcup

Runs fixed 4, fixed 8, the threshold rule and the shipped Q-learning model on
each saved match day, writes ``results/worldcup_evaluation.csv`` and adds the
"World Cup match day" pattern, its comparison and the per-day results to
``results/demo_results.json``. Training is not repeated and the model file is
not changed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from scalemind.agent import QLearningAgent, QLearningPolicy
from scalemind.data.worldcup import DEMO_DAY, MATCH_DAYS, TRACE_NAME, load_match_days, trace_info, worldcup_workload
from scalemind.environment import CloudAutoscalingEnv, SimConfig
from scalemind.training.evaluate_agent import run_episode
from scalemind.training.run_experiment import ARTIFACTS_DIR, PATTERNS, baselines
from scalemind.utils.serialization import compact_trace

WORLDCUP_PATTERN = {
    "id": TRACE_NAME,
    "scenario": TRACE_NAME,
    "label": "World Cup match day",
    "description": (
        "Real requests to the FIFA World Cup 1998 website on 30 June 1998 "
        "(round of 16, Argentina vs England)."
    ),
}


def patterns_with_worldcup() -> list[dict[str, str]]:
    patterns = [dict(p) for p in PATTERNS if p["id"] != TRACE_NAME]
    index = next((i for i, p in enumerate(patterns) if p["id"] == "wikipedia"), len(patterns) - 1)
    patterns.insert(index + 1, dict(WORLDCUP_PATTERN))
    return patterns


def evaluate_days(model_path: Path, cfg: SimConfig) -> pd.DataFrame:
    env = CloudAutoscalingEnv(cfg)
    agent = QLearningAgent.load(model_path)
    policies = [*baselines([4, 8]), QLearningPolicy(agent)]
    rows: list[dict[str, Any]] = []
    for day in load_match_days():
        workload = worldcup_workload(day, cfg.episode_length, cfg.peak_demand)
        for policy in policies:
            result = run_episode(env, policy, TRACE_NAME, 0, workload=workload)
            rows.append({"day": day, "match": MATCH_DAYS.get(day, ""), "policy": policy.name, **result.summary})
    return pd.DataFrame(rows)


def demo_comparison(model_path: Path, cfg: SimConfig) -> dict[str, Any]:
    env = CloudAutoscalingEnv(cfg)
    policies = [*baselines([4, 8]), QLearningPolicy(QLearningAgent.load(model_path))]
    workload = worldcup_workload(DEMO_DAY, cfg.episode_length, cfg.peak_demand)
    runs = []
    for policy in policies:
        result = run_episode(env, policy, TRACE_NAME, 0, workload=workload)
        runs.append({
            "name": policy.name,
            "summary": {k: round(float(v), 4) for k, v in result.summary.items()},
            "trace": compact_trace(result.trace),
        })
    return {**WORLDCUP_PATTERN, "seed": None, "duration": cfg.episode_length, "policies": runs}


def worldcup_mean(table: pd.DataFrame) -> list[dict[str, Any]]:
    """Mean of each policy over the saved match days (one row per policy)."""
    mean = table.groupby("policy", sort=False).mean(numeric_only=True).reset_index()
    return json.loads(mean.round(4).to_json(orient="records"))


def main() -> None:
    cfg = SimConfig()
    model_path = ARTIFACTS_DIR / "q_table.npz"
    results_dir = ARTIFACTS_DIR / "results"
    table = evaluate_days(model_path, cfg)
    table.round(4).to_csv(results_dir / "worldcup_evaluation.csv", index=False)

    demo_path = results_dir / "demo_results.json"
    demo = json.loads(demo_path.read_text(encoding="utf-8"))
    demo["patterns"] = patterns_with_worldcup()
    demo["comparisons"][TRACE_NAME] = demo_comparison(model_path, cfg)
    demo["worldcup"] = trace_info()
    demo["evaluation"]["shipped"]["worldcup"] = json.loads(table.round(4).to_json(orient="records"))
    demo["evaluation"]["shipped"]["worldcup_mean"] = worldcup_mean(table)
    demo_path.write_text(json.dumps(demo, separators=(",", ":")), encoding="utf-8")

    cols = ["total_reward", "avg_latency_ms", "p95_latency_ms", "sla_violation_rate", "total_cost", "total_dropped"]
    print(table.set_index(["day", "policy"])[cols].round(2).to_string())
    mean = table.groupby("policy", sort=False)[cols].mean()
    print("\nMean over the match days:")
    print(mean.round(2).to_string())


if __name__ == "__main__":
    main()
