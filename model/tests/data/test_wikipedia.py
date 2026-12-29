"""Real Wikipedia traffic trace loader."""

import json

import numpy as np
import pytest

from scalemind.data.wikipedia import (
    DATA_FILE,
    SOURCE_URL,
    load_hourly_views,
    trace_info,
    wikipedia_workload,
)
from scalemind.environment import CloudAutoscalingEnv, SimConfig
from scalemind.explain import explain_decision


def test_saved_response_has_24_hours():
    timestamps, views = load_hourly_views()
    assert len(timestamps) == 24
    assert timestamps[0] == "2026120100" and timestamps[-1] == "2026120123"
    assert np.all(views > 0)
    assert "wikimedia.org" in SOURCE_URL


def test_workload_is_rescaled_to_peak_demand():
    cfg = SimConfig()
    workload = wikipedia_workload(cfg.episode_length, cfg.peak_demand)
    assert workload.shape == (cfg.episode_length,)
    assert 0.97 * cfg.peak_demand <= workload.max() <= cfg.peak_demand + 0.1
    _, views = load_hourly_views()
    # Shape is preserved: the ratio of min to max matches the raw data.
    assert workload.min() / workload.max() == pytest.approx(views.min() / views.max(), rel=0.02)


def test_trace_runs_in_environment():
    env = CloudAutoscalingEnv()
    workload = wikipedia_workload()
    obs, info = env.reset(options={"workload": workload, "scenario_name": "wikipedia"})
    assert info["scenario"] == "wikipedia"
    assert len(obs) == 6
    _, _, _, truncated, _ = env.step(1)
    assert not truncated


def test_invalid_files_are_rejected(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"items": []}))
    with pytest.raises(ValueError):
        load_hourly_views(bad)
    with pytest.raises(ValueError):
        wikipedia_workload(duration=1)
    with pytest.raises(ValueError):
        wikipedia_workload(peak=0)


def test_trace_info_cites_source():
    info = trace_info()
    assert info["date"] == "2026-12-01"
    assert info["source_url"] == SOURCE_URL
    assert DATA_FILE.exists()


def test_explanations_are_plain_sentences():
    env = CloudAutoscalingEnv()
    _, info = env.reset(options={"scenario": "spike", "workload_seed": 1_000_000})
    before = info["metrics"]
    _, _, _, _, info = env.step(2)
    text = explain_decision(env.config, before, 2)
    assert text.startswith("Traffic ") and "ScaleMind" in text
    assert chr(0x2014) not in text
