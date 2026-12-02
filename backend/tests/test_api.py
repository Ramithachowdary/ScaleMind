from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

EVAL_SEED = 1_000_000


def test_health_reports_loaded_artifacts(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "model_loaded": True, "results_loaded": True}


def test_meta_describes_setup(client):
    body = client.get("/api/v1/meta").json()
    assert body["scenarios"] == ["stable", "spike", "ramp_up", "ramp_down", "periodic", "random"]
    assert body["default_policies"] == ["fixed_4", "fixed_8", "threshold", "q_learning"]
    assert body["config"]["max_instances"] == 8
    assert body["model"]["loaded"] is True
    assert body["model"]["n_states"] == 640
    assert body["model"]["n_actions"] == 3
    assert body["model"]["trained_episodes"] == 3000


def test_results_exclude_traces_but_include_benchmarks(client):
    body = client.get("/api/v1/results").json()
    assert "traces" not in body["evaluation"]
    assert {row["policy"] for row in body["evaluation"]["overall"]} == {
        "fixed_4", "fixed_8", "threshold", "q_learning"
    }
    assert len(body["training"]["curve"]) > 10


def test_simulation_runs_all_policies_on_identical_workload(client):
    response = client.post("/api/v1/simulations", json={"scenario": "spike", "seed": EVAL_SEED})
    assert response.status_code == 200
    body = response.json()
    assert [run["name"] for run in body["policies"]] == ["fixed_4", "fixed_8", "threshold", "q_learning"]
    assert body["sla_latency_ms"] == 250.0
    demands = [[step["demand"] for step in run["trace"]] for run in body["policies"]]
    assert all(len(d) == 200 for d in demands)
    assert all(d == demands[0] for d in demands)
    assert "avg_latency_ms" in body["policies"][0]["summary"]


def test_live_simulation_reproduces_saved_demo_trace(client):
    """Demo mode (saved traces) and live mode must show the same numbers."""
    saved = client.app.state.ctx.results["evaluation"]["traces"]["spike"]
    live = client.post(
        "/api/v1/simulations",
        json={"scenario": "spike", "seed": EVAL_SEED, "policies": ["threshold", "q_learning"]},
    ).json()
    for run in live["policies"]:
        assert run["trace"] == saved[run["name"]]


def test_simulation_custom_policy_selection(client):
    body = client.post(
        "/api/v1/simulations",
        json={"scenario": "ramp_up", "seed": 5, "policies": ["fixed_3", "q_learning"]},
    ).json()
    assert [run["name"] for run in body["policies"]] == ["fixed_3", "q_learning"]
    assert {step["instances"] for step in body["policies"][0]["trace"]} == {3}


def test_simulation_validation_errors(client):
    for payload in (
        {"scenario": "tsunami"},
        {"policies": ["magic"]},
        {"policies": ["fixed_2", "fixed_2"]},
        {"policies": []},
        {"seed": -1},
        {"policies": ["fixed_99"]},
    ):
        assert client.post("/api/v1/simulations", json=payload).status_code == 422, payload


def test_missing_model_and_results_degrade_gracefully(empty_client):
    health = empty_client.get("/health").json()
    assert health["model_loaded"] is False and health["results_loaded"] is False
    assert empty_client.get("/api/v1/meta").json()["model"] == {
        "loaded": False, "state_shape": None, "n_states": None, "n_actions": None, "trained_episodes": None,
    }
    assert empty_client.get("/api/v1/results").status_code == 404
    unavailable = empty_client.post("/api/v1/simulations", json={"policies": ["q_learning"]})
    assert unavailable.status_code == 503
    ok = empty_client.post("/api/v1/simulations", json={"policies": ["threshold"]})
    assert ok.status_code == 200


def test_training_returns_curve_and_benchmark(client):
    response = client.post("/api/v1/training", json={"episodes": 50, "seed": 1, "eval_seeds": 1})
    assert response.status_code == 200
    body = response.json()
    assert body["episodes"] == 50 and body["duration_s"] >= 0
    assert body["curve"] and "total_reward" in body["curve"][0] and "epsilon" in body["curve"][0]
    assert [row["policy"] for row in body["overall"]] == ["fixed_4", "fixed_8", "threshold", "q_learning"]


def test_training_respects_server_limit_and_single_run_lock(tmp_path):
    settings = Settings(artifacts_dir=tmp_path, max_training_episodes=100)
    with TestClient(create_app(settings)) as limited:
        too_many = limited.post("/api/v1/training", json={"episodes": 150})
        assert too_many.status_code == 422
        ctx = limited.app.state.ctx
        assert ctx.training_lock.acquire(blocking=False)
        try:
            busy = limited.post("/api/v1/training", json={"episodes": 50})
            assert busy.status_code == 429
        finally:
            ctx.training_lock.release()


def test_cors_allows_configured_origin_only(client):
    allowed = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"
    blocked = client.get("/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in blocked.headers
