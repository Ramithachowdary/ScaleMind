"""Startup delay, traffic trend signal and booting-instance state."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from scalemind.environment import Action, CloudAutoscalingEnv, SimConfig
from scalemind.environment.cloud_environment import (
    TREND_FALLING,
    TREND_FLAT,
    TREND_RISING,
    classify_trend,
)


def make_env(workload, **overrides):
    env = CloudAutoscalingEnv(SimConfig(episode_length=len(workload), **overrides))
    return env, {"workload": workload}


def test_state_space_includes_trend_and_booting():
    cfg = SimConfig()
    assert cfg.state_shape == (4, 5, 4, 8, 3, 3)
    assert int(np.prod(cfg.state_shape)) == 5760
    check_env(CloudAutoscalingEnv(), skip_render_check=True)


def test_scaled_up_instance_serves_only_after_startup_delay():
    env, options = make_env([100.0] * 6, initial_instances=2, startup_delay=2)
    env.reset(options=options)
    _, _, _, _, info = env.step(Action.SCALE_UP)
    m = info["metrics"]
    assert (m.instances, m.pending, m.scaled) == (2, 1, True)
    assert m.cost == pytest.approx(3.0)  # booting instance is billed
    _, _, _, _, info = env.step(Action.MAINTAIN)
    m = info["metrics"]
    assert (m.instances, m.pending) == (2, 1)  # still booting after one step
    _, _, _, _, info = env.step(Action.MAINTAIN)
    m = info["metrics"]
    assert (m.instances, m.pending) == (3, 0)  # online two steps after the request
    assert m.capacity == pytest.approx(300.0)


def test_zero_delay_scales_immediately():
    env, options = make_env([100.0] * 3, initial_instances=2, startup_delay=0)
    env.reset(options=options)
    _, _, _, _, info = env.step(Action.SCALE_UP)
    assert info["metrics"].instances == 3 and info["metrics"].pending == 0


def test_scale_down_is_immediate_and_cancels_booting_first():
    env, options = make_env([100.0] * 6, initial_instances=3, startup_delay=2)
    env.reset(options=options)
    env.step(Action.SCALE_UP)
    _, _, _, _, info = env.step(Action.SCALE_DOWN)
    m = info["metrics"]
    assert (m.instances, m.pending, m.scaled) == (3, 0, True)  # boot cancelled
    _, _, _, _, info = env.step(Action.SCALE_DOWN)
    assert info["metrics"].instances == 2


def test_fleet_limit_counts_booting_instances():
    env, options = make_env([100.0] * 6, initial_instances=7, startup_delay=2)
    env.reset(options=options)
    env.step(Action.SCALE_UP)  # 7 running + 1 booting = 8
    _, _, _, _, info = env.step(Action.SCALE_UP)
    m = info["metrics"]
    assert m.instances + m.pending == 8
    assert not m.scaled


def test_trend_signal_detects_rising_and_falling_traffic():
    env, options = make_env([100.0, 100.0, 200.0, 200.0, 100.0], initial_instances=4)
    obs, _ = env.reset(options=options)
    assert obs[4] == TREND_FLAT  # nothing earlier to compare with
    trends = []
    for _ in range(5):
        obs, _, _, _, info = env.step(Action.MAINTAIN)
        trends.append(info["metrics"].trend)
    assert trends == [TREND_FLAT, TREND_FLAT, TREND_RISING, TREND_FLAT, TREND_FALLING]
    assert obs[4] == TREND_FALLING


def test_classify_trend_handles_zero_previous_demand():
    cfg = SimConfig()
    assert classify_trend(cfg, 50.0, 0.0) == TREND_RISING
    assert classify_trend(cfg, 0.0, 0.0) == TREND_FLAT
    assert classify_trend(cfg, 104.0, 100.0) == TREND_FLAT  # within 8%


def test_booting_count_is_part_of_observation():
    env, options = make_env([100.0] * 4, initial_instances=2, startup_delay=3)
    env.reset(options=options)
    obs, _, _, _, _ = env.step(Action.SCALE_UP)
    assert obs[5] == 1
    obs, _, _, _, _ = env.step(Action.SCALE_UP)
    assert obs[5] == 2


def test_custom_workload_must_be_valid():
    env = CloudAutoscalingEnv()
    with pytest.raises(ValueError):
        env.reset(options={"workload": [1.0, -2.0]})


def test_negative_startup_delay_is_rejected():
    with pytest.raises(ValueError):
        SimConfig(startup_delay=-1)
