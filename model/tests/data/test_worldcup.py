"""Real WorldCup98 match-day trace loader."""

import numpy as np
import pytest

from scalemind.data.worldcup import (
    DEMO_DAY,
    INTERVALS_PER_DAY,
    MATCH_DAYS,
    SOURCE_URL,
    load_match_days,
    trace_info,
    worldcup_workload,
)
from scalemind.environment import SimConfig
from scalemind.training.evaluate_worldcup import WORLDCUP_PATTERN, patterns_with_worldcup


def test_saved_file_has_three_full_match_days():
    days = load_match_days()
    assert sorted(days) == ["1998-06-10", "1998-06-30", "1998-07-07"]
    assert set(days) == set(MATCH_DAYS)
    for counts in days.values():
        assert counts.shape == (INTERVALS_PER_DAY,)
        assert np.all(counts >= 0)
    assert "ita.ee.lbl.gov" in SOURCE_URL


def test_workload_is_rescaled_to_peak_demand():
    cfg = SimConfig()
    for day in load_match_days():
        workload = worldcup_workload(day, cfg.episode_length, cfg.peak_demand)
        assert workload.shape == (cfg.episode_length,)
        # Linear interpolation between 5-minute samples can miss the single busiest
        # sample, so the episode peak is at most the simulator peak demand.
        assert 0.9 * cfg.peak_demand <= workload.max() <= cfg.peak_demand
        assert np.all(workload >= 0)


def test_unknown_day_and_bad_arguments_are_rejected():
    with pytest.raises(ValueError):
        worldcup_workload("1998-01-01")
    with pytest.raises(ValueError):
        worldcup_workload(DEMO_DAY, duration=1)
    with pytest.raises(ValueError):
        worldcup_workload(DEMO_DAY, peak=0)


def test_trace_is_marked_as_not_trained_on():
    info = trace_info()
    assert info["trained_on"] is False
    assert info["demo_day"] == DEMO_DAY
    assert len(info["days"]) == 3


def test_worldcup_pattern_is_offered_once_after_wikipedia():
    ids = [p["id"] for p in patterns_with_worldcup()]
    assert ids.count("worldcup") == 1
    assert ids.index("worldcup") == ids.index("wikipedia") + 1
    assert WORLDCUP_PATTERN["label"] == "World Cup match day"
