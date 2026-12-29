"""End-to-end pipeline: train several seeds, select on validation, export results."""

import json
import sys

import pandas as pd

from scalemind.training import run_experiment


def test_pipeline_writes_model_tables_and_demo(tmp_path, monkeypatch):
    model_path = tmp_path / "q_table.npz"
    results = tmp_path / "results"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment",
            "--episodes", "60",
            "--seeds", "0", "1",
            "--eval-seeds", "3",
            "--model-path", str(model_path),
            "--results-dir", str(results),
        ],
    )
    run_experiment.main()

    assert model_path.exists()
    for name in ("training_history.csv", "evaluation_episodes.csv", "evaluation_summary.csv", "seed_summary.csv", "demo_results.json"):
        assert (results / name).exists(), name

    demo = json.loads((results / "demo_results.json").read_text())
    assert set(demo["comparisons"]) == {"spike", "periodic", "ramp_up", "ramp_down", "stable", "random", "wikipedia"}
    assert demo["training"]["shipped_seed"] in (0, 1)
    validation = demo["training"]["validation_reward"]
    assert validation[str(demo["training"]["shipped_seed"])] == max(validation.values())
    rl = next(p for p in demo["comparisons"]["wikipedia"]["policies"] if p["name"] == "q_learning")
    assert all("explanation" in step for step in rl["trace"])
    assert demo["comparisons"]["spike"]["seed"] == 1_000_000

    episodes = pd.read_csv(results / "evaluation_episodes.csv")
    synthetic = episodes[episodes.scenario != "wikipedia"]
    assert synthetic.seed.min() >= 1_000_000  # test seeds only
    assert set(episodes.train_seed) == {0, 1}


def test_seed_ranges_are_disjoint():
    from scalemind.training.evaluate_agent import EVAL_SEED_START
    from scalemind.training.train_agent import TRAIN_SEED_LIMIT, VALIDATION_SEED_START

    assert TRAIN_SEED_LIMIT <= VALIDATION_SEED_START
    assert VALIDATION_SEED_START + run_experiment.VALIDATION_SEEDS <= EVAL_SEED_START
