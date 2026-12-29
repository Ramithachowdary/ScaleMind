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
    assert body["model"]["id"] == "bundled" and body["active_model"] == "bundled"
    assert [m["id"] for m in body["models"]] == ["bundled"]
    assert body["limits"]["intensity_min"] == 0.5 and body["limits"]["duration_max"] == 500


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
        "loaded": False, "id": None, "state_shape": None, "n_states": None, "n_actions": None,
        "trained_episodes": None,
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


# ----------------------------------------------------------- experiment lab


def _simulate(client, **payload):
    return client.post("/api/v1/simulations", json={"seed": EVAL_SEED, **payload})


def test_experiment_parameters_reach_the_environment_for_every_policy(client):
    plain = _simulate(client, scenario="periodic", policies=["fixed_4", "threshold"], duration=80).json()
    loud = _simulate(
        client, scenario="periodic", policies=["fixed_4", "threshold"],
        intensity=1.5, duration=80, initial_instances=6, initial_queue=400,
    ).json()
    assert (loud["intensity"], loud["duration"], loud["initial_instances"], loud["initial_queue"]) == (1.5, 80, 6, 400)
    for run in loud["policies"]:
        assert len(run["trace"]) == 80
    demand = lambda body: [s["demand"] for s in body["policies"][0]["trace"]]  # noqa: E731
    assert all(abs(b - a * 1.5) < 0.2 for a, b in zip(demand(plain), demand(loud)))
    assert demand(loud) == [s["demand"] for s in loud["policies"][1]["trace"]]
    fixed, threshold = loud["policies"]
    assert fixed["trace"][0]["instances"] == 4  # fixed-N keeps its own size
    assert threshold["trace"][0]["instances"] in (5, 6, 7)  # starts from the selected size
    # 400 backlog is processed by the environment: fixed_4 (400/step) clears it with 1.5x traffic queued.
    assert fixed["trace"][0]["queue"] > 0


def test_trace_exposes_q_values_state_and_reward_breakdown(client):
    body = _simulate(client, scenario="spike", policies=["threshold", "q_learning"]).json()
    rule, learned = body["policies"]
    assert all(step["q_values"] is None for step in rule["trace"])
    agent = client.app.state.ctx.active_agent
    for step in learned["trace"][:20]:
        assert len(step["q_values"]) == 3 and len(step["state"]) == 4
        assert step["q_values"] == [round(float(v), 3) for v in agent.q_table[tuple(step["state"])]]
        parts = step["latency_penalty"] + step["dropped_penalty"] + step["cost_penalty"] + step["scaling_penalty"]
        assert abs(step["reward"] + parts) < 0.005
    assert body["model"]["id"] == "bundled"


def test_experiment_validation_errors(client):
    for payload in (
        {"intensity": 0.1}, {"intensity": 2.0}, {"duration": 5}, {"duration": 5000},
        {"initial_instances": 0}, {"initial_instances": 9},
        {"initial_queue": -1}, {"initial_queue": 1001},
    ):
        assert _simulate(client, **payload).status_code == 422, payload
    assert _simulate(client, initial_queue=1000, initial_instances=8, duration=20, intensity=0.5).status_code == 200


def test_training_saves_separate_model_and_activation_switches_simulator(client):
    ctx = client.app.state.ctx
    bundled_q = ctx.agent.q_table.copy()
    trained = client.post("/api/v1/training", json={"episodes": 60, "seed": 3, "eval_seeds": 1}).json()
    assert trained["model"]["id"] == "trained" and trained["model"]["trained_episodes"] == 60
    assert trained["model"]["seed"] == 3 and trained["model"]["hyperparameters"]["alpha"] == 0.1
    store = ctx.settings.trained_models_dir
    assert (store / "trained_model.npz").exists() and (store / "trained_model.json").exists()
    assert (ctx.agent.q_table == bundled_q).all()  # bundled model untouched
    assert not (ctx.settings.trained_models_dir == ctx.settings.artifacts_dir)

    # Saved but not active until the user activates it.
    assert client.get("/api/v1/meta").json()["active_model"] == "bundled"
    before = _simulate(client, scenario="spike", policies=["q_learning"]).json()
    assert before["model"]["id"] == "bundled"

    assert client.put("/api/v1/models/active", json={"model": "trained"}).json()["id"] == "trained"
    meta = client.get("/api/v1/meta").json()
    assert meta["active_model"] == "trained" and [m["id"] for m in meta["models"]] == ["bundled", "trained"]
    after = _simulate(client, scenario="spike", policies=["q_learning"]).json()
    assert after["model"]["id"] == "trained" and after["model"]["trained_episodes"] == 60
    assert after["policies"][0]["trace"] != before["policies"][0]["trace"]

    # A restarted backend reloads the trained model and the active choice.
    with TestClient(create_app(ctx.settings)) as restarted:
        reloaded = restarted.get("/api/v1/meta").json()
        assert reloaded["active_model"] == "trained"
        assert restarted.app.state.ctx.trained_agent is not None
        assert (restarted.app.state.ctx.trained_agent.q_table == ctx.trained_agent.q_table).all()

    assert client.put("/api/v1/models/active", json={"model": "bundled"}).json()["id"] == "bundled"
    assert client.put("/api/v1/models/active", json={"model": "nope"}).status_code == 422


def test_activating_missing_trained_model_is_404(tmp_path):
    with TestClient(create_app(Settings(models_dir=tmp_path))) as fresh:
        assert fresh.put("/api/v1/models/active", json={"model": "trained"}).status_code == 404


def test_trained_model_from_a_different_environment_is_ignored(tmp_path):
    import json

    with TestClient(create_app(Settings(models_dir=tmp_path))) as first:
        first.post("/api/v1/training", json={"episodes": 50, "eval_seeds": 1})
    info_path = tmp_path / "trained_model.json"
    info = json.loads(info_path.read_text())
    info["environment"]["capacity_per_instance"] = 55.0
    info_path.write_text(json.dumps(info))
    with TestClient(create_app(Settings(models_dir=tmp_path))) as second:
        assert second.app.state.ctx.trained_agent is None
