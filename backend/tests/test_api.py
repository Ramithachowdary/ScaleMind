"""API tests for the ScaleMind backend."""

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

ARTIFACTS = Path(__file__).resolve().parents[2] / "model" / "artifacts"
EVAL_SEED = 1_000_000


def test_health_reports_loaded_artifacts(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "model_loaded": True, "results_loaded": True, "errors": []}


def test_meta_describes_patterns_and_model(client):
    body = client.get("/api/v1/meta").json()
    assert [p["id"] for p in body["patterns"]] == [
        "spike", "periodic", "ramp_up", "ramp_down", "stable", "random", "wikipedia", "worldcup"
    ]
    assert body["config"]["startup_delay"] == 2
    assert body["model"]["loaded"] is True
    assert body["model"]["n_states"] == 5760
    assert body["wikipedia"]["date"] == "2026-12-01"


def test_results_exclude_comparisons(client):
    body = client.get("/api/v1/results").json()
    assert "comparisons" not in body
    assert "evaluation" in body and "training" in body


def test_demo_includes_comparisons_with_explanations(client):
    body = client.get("/api/v1/demo").json()
    spike = body["comparisons"]["spike"]
    rl = next(p for p in spike["policies"] if p["name"] == "q_learning")
    assert all("explanation" in step for step in rl["trace"])
    rule = next(p for p in spike["policies"] if p["name"] == "threshold")
    assert "explanation" not in rule["trace"][0]


@pytest.mark.parametrize("pattern", ["spike", "periodic", "ramp_up", "ramp_down", "stable", "random", "wikipedia", "worldcup"])
def test_compare_runs_rule_and_rl_on_same_traffic(client, pattern):
    response = client.post("/api/v1/compare", json={"pattern": pattern})
    assert response.status_code == 200
    body = response.json()
    assert [p["name"] for p in body["policies"]] == ["threshold", "q_learning"]
    demands = [[s["demand"] for s in p["trace"]] for p in body["policies"]]
    assert demands[0] == demands[1] and len(demands[0]) == 200
    assert body["startup_delay"] == 2
    rl = body["policies"][1]
    assert all(isinstance(s["explanation"], str) and s["explanation"] for s in rl["trace"])


def test_live_compare_matches_bundled_demo(client):
    saved = client.get("/api/v1/demo").json()["comparisons"]
    for pattern in ["spike", "wikipedia", "worldcup"]:
        live = client.post("/api/v1/compare", json={"pattern": pattern}).json()
        for run in live["policies"]:
            assert run["trace"] == saved[pattern][  "policies"][
                [p["name"] for p in saved[pattern]["policies"]].index(run["name"])
            ]["trace"]


def test_compare_accepts_other_seed_and_fixed_baselines(client):
    body = client.post(
        "/api/v1/compare",
        json={"pattern": "periodic", "seed": 1_000_005, "policies": ["fixed_4", "fixed_8", "threshold", "q_learning"]},
    ).json()
    assert body["seed"] == 1_000_005
    fixed = next(p for p in body["policies"] if p["name"] == "fixed_4")
    assert {s["instances"] for s in fixed["trace"]} == {4}


@pytest.mark.parametrize(
    "payload",
    [
        {"pattern": "unknown"},
        {"pattern": "spike", "seed": -1},
        {"pattern": "spike", "seed": 2**31},
        {"pattern": "spike", "seed": 1.5},
        {"pattern": "spike", "policies": []},
        {"pattern": "spike", "policies": ["nope"]},
        {"pattern": "spike", "policies": ["fixed_3"]},
        {"pattern": "spike", "policies": ["threshold"] * 5},
    ],
)
def test_compare_rejects_invalid_input(client, payload):
    assert client.post("/api/v1/compare", json=payload).status_code == 422


def test_compare_rejects_duplicate_policies(client):
    response = client.post("/api/v1/compare", json={"policies": ["threshold", "threshold"]})
    assert response.status_code == 422


def test_unknown_path_is_404(client):
    assert client.get("/api/v1/nothing").status_code == 404


def test_removed_training_endpoints_are_gone(client):
    assert client.post("/api/v1/training", json={}).status_code == 404
    assert client.get("/api/v1/models").status_code == 404


def test_empty_artifacts_start_degraded(empty_client):
    body = empty_client.get("/health").json()
    assert body["status"] == "degraded"
    assert body["model_loaded"] is False and body["results_loaded"] is False
    assert len(body["errors"]) == 2
    assert empty_client.get("/api/v1/results").status_code == 503
    assert empty_client.post("/api/v1/compare", json={"policies": ["threshold"]}).status_code == 200
    assert empty_client.post("/api/v1/compare", json={}).status_code == 503


def _copy_artifacts(tmp_path: Path) -> Path:
    target = tmp_path / "artifacts"
    shutil.copytree(ARTIFACTS, target)
    return target


def test_corrupt_model_does_not_crash_startup(tmp_path):
    artifacts = _copy_artifacts(tmp_path)
    (artifacts / "q_table.npz").write_bytes(b"not a zip file")
    with TestClient(create_app(Settings(artifacts_dir=artifacts))) as c:
        body = c.get("/health").json()
        assert body["status"] == "degraded" and body["model_loaded"] is False
        assert any("Could not read the trained model" in e for e in body["errors"])
        assert c.get("/api/v1/results").status_code == 200
        assert c.post("/api/v1/compare", json={"policies": ["threshold"]}).status_code == 200


def test_corrupt_results_do_not_crash_startup(tmp_path):
    artifacts = _copy_artifacts(tmp_path)
    (artifacts / "results" / "demo_results.json").write_text("{not json")
    with TestClient(create_app(Settings(artifacts_dir=artifacts))) as c:
        body = c.get("/health").json()
        assert body["status"] == "degraded" and body["results_loaded"] is False
        assert c.get("/api/v1/demo").status_code == 503
        assert c.post("/api/v1/compare", json={}).status_code == 200


def test_model_with_old_state_shape_is_rejected(tmp_path):
    import numpy as np

    artifacts = _copy_artifacts(tmp_path)
    np.savez_compressed(
        artifacts / "q_table.npz",
        q_table=np.zeros((4, 5, 4, 8, 3)),
        meta=json.dumps({"config": {"seed": 0}, "epsilon": 0.05}),
    )
    with TestClient(create_app(Settings(artifacts_dir=artifacts))) as c:
        body = c.get("/health").json()
        assert body["model_loaded"] is False
        assert any("state shape" in e for e in body["errors"])


@pytest.mark.parametrize("origin", ["http://localhost:5173", "http://localhost:4173", "http://127.0.0.1:4173"])
def test_cors_allows_dev_and_preview_ports(client, origin):
    response = client.options(
        "/api/v1/compare",
        headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin


def test_cors_rejects_unknown_origin(client):
    response = client.options(
        "/api/v1/compare",
        headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert response.status_code == 400


def test_compare_runs_on_custom_traffic(client):
    r = client.post(
        "/api/v1/compare",
        json={"pattern": "custom", "traffic": [100, 100, 650, 650, 200], "policies": ["threshold", "q_learning"]},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["seed"] is None
    assert body["label"] == "Custom traffic"
    assert {p["name"] for p in body["policies"]} == {"threshold", "q_learning"}


def test_custom_traffic_validation(client):
    assert client.post("/api/v1/compare", json={"pattern": "custom"}).status_code == 422
    assert client.post("/api/v1/compare", json={"pattern": "custom", "traffic": [1, -5]}).status_code == 422
    assert client.post("/api/v1/compare", json={"pattern": "custom", "traffic": [1, 99999]}).status_code == 422


def test_compare_accepts_random_unseen_seed(client):
    r = client.post("/api/v1/compare", json={"pattern": "spike", "seed": 1_234_567_890})
    assert r.status_code == 200
    assert r.json()["seed"] == 1_234_567_890


def test_results_include_shipped_and_worldcup_means(client):
    import csv
    from pathlib import Path

    csv_path = Path(__file__).resolve().parents[2] / "model" / "artifacts" / "results" / "worldcup_evaluation.csv"
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    for path in ("/api/v1/results", "/api/v1/demo"):
        shipped = client.get(path).json()["evaluation"]["shipped"]
        means = {r["policy"]: r["total_reward"] for r in shipped["worldcup_mean"]}
        for policy, value in means.items():
            vals = [float(r["total_reward"]) for r in rows if r["policy"] == policy]
            assert abs(value - sum(vals) / len(vals)) < 1e-3
        assert means["q_learning"] > means["threshold"]
        wiki = {r["policy"]: r["total_reward"] for r in shipped["wikipedia"]}
        assert wiki["q_learning"] > wiki["threshold"]
