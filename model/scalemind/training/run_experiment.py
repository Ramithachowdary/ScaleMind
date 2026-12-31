"""Train, select, evaluate and export results.

One command reproduces every number in the README and the dashboard::

    python -m scalemind.training.run_experiment

Steps:
1. Train one tabular Q-learning agent per training seed (default 0-4).
2. Score each agent on the validation workloads (seeds 500,000-500,019,
   never used in training). The agent with the best mean validation reward
   becomes the shipped model.
3. Evaluate the shipped model, and every training seed's model, on the
   held-out test workloads (seeds 1,000,000-1,000,019 per scenario) and on
   one real Wikipedia day that no agent was trained on.
4. Write the model, CSV tables and the JSON used by the dashboard.

Outputs (under ``model/artifacts/``):
    q_table.npz                        shipped agent
    results/training_history.csv       per-episode training metrics of the shipped agent
    results/evaluation_episodes.csv    one row per (training seed, policy, scenario, test seed)
    results/evaluation_summary.csv     shipped model, mean per scenario and overall
    results/seed_summary.csv           mean and std across training seeds
    results/demo_results.json          everything the dashboard's demo mode needs
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scalemind.agent import QLearningAgent, QLearningConfig, QLearningPolicy
from scalemind.baselines import FixedAutoscaler, ThresholdAutoscaler
from scalemind.data.wikipedia import TRACE_NAME, trace_info, wikipedia_workload
from scalemind.environment import SCENARIOS, CloudAutoscalingEnv, SimConfig
from scalemind.training.evaluate_agent import EVAL_SEED_START, evaluate, run_episode
from scalemind.training.train_agent import (
    TRAIN_BACKLOG_PROBABILITY,
    TRAIN_INTENSITY_RANGE,
    TRAIN_SEED_LIMIT,
    VALIDATION_SEED_START,
    train_agent,
)
from scalemind.utils import summarize_episode
from scalemind.utils.serialization import compact_trace, training_curve

ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "artifacts"

DEFAULT_EPISODES = 30000
DEFAULT_EPSILON_DECAY = 0.9997
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
VALIDATION_SEEDS = 20

METRICS = (
    "total_reward",
    "avg_latency_ms",
    "p95_latency_ms",
    "sla_violation_rate",
    "total_cost",
    "total_dropped",
    "scaling_events",
)

# Traffic patterns offered by the dashboard. Each uses the first held-out test
# seed, except the real trace, which is a single recorded day.
PATTERNS: tuple[dict[str, str], ...] = (
    {"id": "spike", "scenario": "spike", "label": "Traffic spike",
     "description": "Quiet traffic, then a sudden rush."},
    {"id": "periodic", "scenario": "periodic", "label": "Daily wave",
     "description": "Traffic rises and falls in waves, like a normal day."},
    {"id": "ramp_up", "scenario": "ramp_up", "label": "Gradual rise",
     "description": "Traffic climbs steadily over the whole period."},
    {"id": "ramp_down", "scenario": "ramp_down", "label": "Gradual fall",
     "description": "Traffic starts high and falls steadily."},
    {"id": "stable", "scenario": "stable", "label": "Flat traffic",
     "description": "Traffic stays roughly constant."},
    {"id": "random", "scenario": "random", "label": "Unpredictable",
     "description": "Traffic drifts up and down without a pattern."},
    {"id": TRACE_NAME, "scenario": TRACE_NAME, "label": "Real Wikipedia day",
     "description": "Hourly page views of English Wikipedia on 1 December 2026."},
)


def baselines(fixed_instances: list[int]) -> list[Any]:
    return [*(FixedAutoscaler(n) for n in fixed_instances), ThresholdAutoscaler()]


def validation_score(agent: QLearningAgent, cfg: SimConfig, n_seeds: int = VALIDATION_SEEDS) -> float:
    """Mean reward of the greedy agent on the validation workloads."""
    env = CloudAutoscalingEnv(cfg)
    policy = QLearningPolicy(agent)
    rewards = [
        run_episode(env, policy, scenario, VALIDATION_SEED_START + offset).summary["total_reward"]
        for scenario in SCENARIOS
        for offset in range(n_seeds)
    ]
    return float(np.mean(rewards))


def wikipedia_runs(policies: list[Any], cfg: SimConfig) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Run every policy on the real Wikipedia day."""
    env = CloudAutoscalingEnv(cfg)
    workload = wikipedia_workload(cfg.episode_length, cfg.peak_demand)
    rows, traces = [], {}
    for policy in policies:
        result = run_episode(env, policy, TRACE_NAME, 0, workload=workload)
        rows.append({"policy": policy.name, "scenario": TRACE_NAME, "seed": -1, **result.summary})
        traces[policy.name] = result.trace
    return rows, traces


def pattern_comparison(
    pattern: dict[str, str], policies: list[Any], cfg: SimConfig
) -> dict[str, Any]:
    """Rule vs RL (plus fixed baselines) on one dashboard pattern."""
    env = CloudAutoscalingEnv(cfg)
    seed = EVAL_SEED_START
    runs = []
    for policy in policies:
        if pattern["scenario"] == TRACE_NAME:
            workload = wikipedia_workload(cfg.episode_length, cfg.peak_demand)
            result = run_episode(env, policy, TRACE_NAME, 0, workload=workload)
        else:
            result = run_episode(env, policy, pattern["scenario"], seed)
        runs.append({
            "name": policy.name,
            "summary": {k: round(float(v), 4) for k, v in result.summary.items()},
            "trace": compact_trace(result.trace),
        })
    return {
        **pattern,
        "seed": None if pattern["scenario"] == TRACE_NAME else seed,
        "duration": cfg.episode_length,
        "policies": runs,
    }


def mean_std(frame: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    grouped = frame.groupby(by, sort=False)[list(METRICS)]
    out = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=1).add_suffix("_std"))
    return out.reset_index()


def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(frame.round(4).to_json(orient="records"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS),
                        help="Training seeds; one agent is trained per seed.")
    parser.add_argument("--epsilon-decay", type=float, default=DEFAULT_EPSILON_DECAY)
    parser.add_argument("--eval-seeds", type=int, default=20)
    parser.add_argument("--fixed-instances", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--model-path", type=Path, default=ARTIFACTS_DIR / "q_table.npz")
    parser.add_argument("--results-dir", type=Path, default=ARTIFACTS_DIR / "results")
    args = parser.parse_args()

    cfg = SimConfig()
    started = time.perf_counter()

    # 1 + 2. Train every seed, score on validation workloads.
    trained: dict[int, tuple[QLearningAgent, list[dict[str, Any]]]] = {}
    validation: dict[int, float] = {}
    for seed in args.seeds:
        print(f"Training seed {seed} for {args.episodes} episodes...", flush=True)
        agent, history = train_agent(
            cfg, QLearningConfig(seed=seed, epsilon_decay=args.epsilon_decay), args.episodes, seed
        )
        trained[seed] = (agent, history)
        validation[seed] = validation_score(agent, cfg)
        print(f"  validation reward {validation[seed]:.2f}", flush=True)
    shipped_seed = max(args.seeds, key=lambda s: (validation[s], -s))
    agent, history_rows = trained[shipped_seed]
    print(f"Shipped model: training seed {shipped_seed} (best validation reward).")
    agent.save(args.model_path)

    # 3. Held-out test evaluation for every training seed's model.
    print("Evaluating on held-out test workloads...", flush=True)
    all_rows, wiki_rows = [], []
    for seed in args.seeds:
        model = trained[seed][0]
        policies = [*baselines(args.fixed_instances), QLearningPolicy(model)]
        result = evaluate(policies, cfg, SCENARIOS, args.eval_seeds)
        rows = result.episodes.assign(train_seed=seed)
        all_rows.append(rows)
        w_rows, _ = wikipedia_runs(policies, cfg)
        wiki_rows.extend({**row, "train_seed": seed} for row in w_rows)
    episodes = pd.concat(all_rows, ignore_index=True)
    wiki = pd.DataFrame(wiki_rows)

    shipped = episodes[episodes.train_seed == shipped_seed]
    shipped_summary = (
        shipped.drop(columns=["seed", "train_seed"]).groupby(["policy", "scenario"], sort=False).mean().reset_index()
    )
    shipped_overall = shipped.drop(columns=["seed", "scenario", "train_seed"]).groupby("policy", sort=False).mean().reset_index()

    # Per training seed: mean over all test episodes, then mean/std over seeds.
    per_seed = episodes.drop(columns=["seed", "scenario"]).groupby(["train_seed", "policy"], sort=False).mean().reset_index()
    across = mean_std(per_seed[per_seed.policy == "q_learning"], ["policy"])
    baseline_overall = (
        per_seed[per_seed.policy != "q_learning"].drop(columns="train_seed").groupby("policy", sort=False).mean().reset_index()
    )
    per_seed_scenario = (
        episodes.drop(columns="seed").groupby(["train_seed", "policy", "scenario"], sort=False).mean().reset_index()
    )
    across_scenario = mean_std(per_seed_scenario[per_seed_scenario.policy == "q_learning"], ["policy", "scenario"])
    baseline_scenario = (
        per_seed_scenario[per_seed_scenario.policy != "q_learning"]
        .drop(columns="train_seed").groupby(["policy", "scenario"], sort=False).mean().reset_index()
    )
    wiki_across = mean_std(wiki[wiki.policy == "q_learning"], ["policy"])
    wiki_baselines = wiki[wiki.policy != "q_learning"].drop(columns=["train_seed", "seed", "scenario"]).groupby("policy", sort=False).mean().reset_index()
    wiki_shipped = wiki[wiki.train_seed == shipped_seed].drop(columns=["train_seed", "seed"])

    # Head-to-head wins of the shipped model against the threshold rule.
    pivot = shipped.pivot_table(index=["scenario", "seed"], columns="policy", values="total_reward")
    wins = (pivot["q_learning"] > pivot["threshold"]).groupby("scenario").sum()
    wins_overall = int((pivot["q_learning"] > pivot["threshold"]).sum())

    args.results_dir.mkdir(parents=True, exist_ok=True)
    history = pd.DataFrame(history_rows)
    history.to_csv(args.results_dir / "training_history.csv", index=False)
    pd.concat([episodes, wiki], ignore_index=True).to_csv(args.results_dir / "evaluation_episodes.csv", index=False)
    pd.concat([shipped_summary, wiki_shipped.assign(scenario=TRACE_NAME)], ignore_index=True).round(4).to_csv(
        args.results_dir / "evaluation_summary.csv", index=False
    )
    seed_summary = pd.concat([
        across.assign(scenario="all"),
        across_scenario,
        wiki_across.assign(scenario=TRACE_NAME),
    ], ignore_index=True)
    seed_summary.round(4).to_csv(args.results_dir / "seed_summary.csv", index=False)

    shipped_policies = [*baselines(args.fixed_instances), QLearningPolicy(agent)]
    comparisons = {p["id"]: pattern_comparison(p, shipped_policies, cfg) for p in PATTERNS}

    demo = {
        "config": cfg.to_dict(),
        "training": {
            "episodes": args.episodes,
            "seeds": list(args.seeds),
            "shipped_seed": shipped_seed,
            "epsilon_decay": args.epsilon_decay,
            "agent": {**QLearningConfig(seed=shipped_seed, epsilon_decay=args.epsilon_decay).__dict__},
            "intensity_range": list(TRAIN_INTENSITY_RANGE),
            "backlog_probability": TRAIN_BACKLOG_PROBABILITY,
            "seed_ranges": {
                "training": [0, TRAIN_SEED_LIMIT - 1],
                "validation": [VALIDATION_SEED_START, VALIDATION_SEED_START + VALIDATION_SEEDS - 1],
                "test": [EVAL_SEED_START, EVAL_SEED_START + args.eval_seeds - 1],
            },
            "validation_reward": {str(k): round(v, 4) for k, v in validation.items()},
            "curve": training_curve(history),
        },
        "patterns": list(PATTERNS),
        "comparisons": comparisons,
        "wikipedia": trace_info(),
        "evaluation": {
            "scenarios": list(SCENARIOS),
            "policies": [p.name for p in shipped_policies],
            "seeds_per_scenario": args.eval_seeds,
            "shipped": {
                "overall": records(shipped_overall),
                "by_scenario": records(shipped_summary),
                "wikipedia": records(wiki_shipped),
                "wins_vs_threshold": {**{k: int(v) for k, v in wins.items()}, "overall": wins_overall,
                                      "episodes": int(len(pivot))},
            },
            "across_seeds": {
                "q_learning_overall": records(across),
                "baselines_overall": records(baseline_overall),
                "q_learning_by_scenario": records(across_scenario),
                "baselines_by_scenario": records(baseline_scenario),
                "q_learning_wikipedia": records(wiki_across),
                "baselines_wikipedia": records(wiki_baselines),
                "per_seed_overall": records(per_seed),
            },
        },
    }
    with open(args.results_dir / "demo_results.json", "w", encoding="utf-8") as f:
        json.dump(demo, f, separators=(",", ":"))
    # Adds the real WorldCup98 match-day evaluation of the shipped model.
    from scalemind.training.evaluate_worldcup import main as add_worldcup

    add_worldcup()

    print(f"\nDone in {time.perf_counter() - started:.1f} s. Shipped seed {shipped_seed}.")
    print("\nShipped model, overall test mean:")
    print(shipped_overall.set_index("policy")[list(METRICS)].round(2).to_string())
    print("\nAcross training seeds (Q-learning mean / std):")
    print(across.round(2).to_string(index=False))
    print("\nWikipedia day, shipped model:")
    print(wiki_shipped.set_index("policy")[list(METRICS)].round(2).to_string())
    print("\nWins vs threshold by scenario:", {k: int(v) for k, v in wins.items()}, "overall", wins_overall, "/", len(pivot))


if __name__ == "__main__":
    main()
