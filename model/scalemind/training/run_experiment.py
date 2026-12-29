"""Train, evaluate and export results.

Usage::

    python -m scalemind.training.run_experiment --episodes 3000

Outputs (under ``model/artifacts/``):
    q_table.npz                        trained agent
    results/training_history.csv       per-episode training metrics
    results/evaluation_episodes.csv, evaluation_summary.csv
    results/demo_results.json          everything the dashboard's demo mode needs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from scalemind.agent import QLearningConfig, QLearningPolicy
from scalemind.baselines import FixedAutoscaler, ThresholdAutoscaler
from scalemind.environment import SCENARIOS, SimConfig
from scalemind.training.evaluate_agent import EVAL_SEED_START, evaluate
from scalemind.training.train_agent import (
    TRAIN_BACKLOG_PROBABILITY,
    TRAIN_INTENSITY_RANGE,
    train_agent,
)
from scalemind.utils.serialization import compact_trace, training_curve

ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "artifacts"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-seeds", type=int, default=20)
    parser.add_argument(
        "--fixed-instances",
        type=int,
        nargs="+",
        default=[4, 8],
        help="Static-provisioning baselines (default: mid-size and peak-sized).",
    )
    parser.add_argument("--model-path", type=Path, default=ARTIFACTS_DIR / "q_table.npz")
    parser.add_argument("--results-dir", type=Path, default=ARTIFACTS_DIR / "results")
    args = parser.parse_args()

    sim_config = SimConfig()
    agent_config = QLearningConfig(seed=args.seed)

    print(f"Training Q-learning for {args.episodes} episodes...")
    agent, history_rows = train_agent(sim_config, agent_config, args.episodes, args.seed)
    agent.save(args.model_path)
    history = pd.DataFrame(history_rows)

    print("Evaluating on unseen workloads...")
    policies = [
        *(FixedAutoscaler(n) for n in args.fixed_instances),
        ThresholdAutoscaler(),
        QLearningPolicy(agent),
    ]
    result = evaluate(policies, sim_config, SCENARIOS, args.eval_seeds)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    history.to_csv(args.results_dir / "training_history.csv", index=False)
    result.episodes.to_csv(args.results_dir / "evaluation_episodes.csv", index=False)
    result.summary.round(4).to_csv(args.results_dir / "evaluation_summary.csv", index=False)

    overall = (
        result.episodes.drop(columns=["seed", "scenario"])
        .groupby("policy", sort=False)
        .mean()
        .round(4)
    )
    demo = {
        "config": sim_config.to_dict(),
        "training": {
            "episodes": args.episodes,
            "seed": args.seed,
            "agent": agent_config.__dict__,
            "intensity_range": list(TRAIN_INTENSITY_RANGE),
            "backlog_probability": TRAIN_BACKLOG_PROBABILITY,
            "curve": training_curve(history),
        },
        "evaluation": {
            "scenarios": list(SCENARIOS),
            "policies": [policy.name for policy in policies],
            "seeds_per_scenario": args.eval_seeds,
            "trace_seed": EVAL_SEED_START,
            "overall": overall.reset_index().to_dict(orient="records"),
            "by_scenario": result.summary.round(4).to_dict(orient="records"),
            "traces": {
                scenario: {name: compact_trace(trace) for name, trace in by_policy.items()}
                for scenario, by_policy in result.traces.items()
            },
        },
    }
    with open(args.results_dir / "demo_results.json", "w", encoding="utf-8") as f:
        json.dump(demo, f, separators=(",", ":"))

    print("\nOverall (mean over all scenarios and seeds):")
    print(
        overall[
            [
                "total_reward",
                "avg_latency_ms",
                "p95_latency_ms",
                "sla_violation_rate",
                "total_cost",
                "total_dropped",
                "scaling_events",
            ]
        ].to_string()
    )


if __name__ == "__main__":
    main()
