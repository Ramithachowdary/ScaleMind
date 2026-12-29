import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from scalemind.environment import Action, CloudAutoscalingEnv, SimConfig


def make_env(workload, **overrides):
    config = SimConfig(episode_length=len(workload), **overrides)
    env = CloudAutoscalingEnv(config)
    return env, {"workload": workload}


def test_passes_gymnasium_env_checker():
    check_env(CloudAutoscalingEnv(), skip_render_check=True)


def test_reset_is_reproducible_with_seed():
    env = CloudAutoscalingEnv()
    obs_a, info_a = env.reset(seed=11)
    workload_a = env.workload.copy()
    obs_b, info_b = env.reset(seed=11)
    np.testing.assert_array_equal(obs_a, obs_b)
    np.testing.assert_array_equal(workload_a, env.workload)
    assert info_a["scenario"] == info_b["scenario"]


def test_scaling_actions_change_instances_and_respect_bounds():
    env, options = make_env([100.0] * 20, initial_instances=2, startup_delay=0)
    env.reset(options=options)
    _, _, _, _, info = env.step(Action.SCALE_UP)
    assert info["metrics"].instances == 3 and info["metrics"].scaled
    _, _, _, _, info = env.step(Action.MAINTAIN)
    assert info["metrics"].instances == 3 and not info["metrics"].scaled

    for _ in range(10):
        _, _, _, _, info = env.step(Action.SCALE_UP)
    assert info["metrics"].instances == env.config.max_instances
    assert not info["metrics"].scaled  # already at the ceiling

    env_min, options_min = make_env([10.0] * 20, initial_instances=1, startup_delay=0)
    env_min.reset(options=options_min)
    _, _, _, _, info = env_min.step(Action.SCALE_DOWN)
    assert info["metrics"].instances == env_min.config.min_instances
    assert not info["metrics"].scaled


def test_queue_accumulates_when_overloaded_and_drains_after():
    # 1 instance = 100 req/step. 250 arriving -> queue grows by 150.
    env, options = make_env([250.0, 250.0, 0.0, 0.0, 0.0], initial_instances=1)
    env.reset(options=options)
    _, _, _, _, info = env.step(Action.MAINTAIN)
    assert info["metrics"].queue == pytest.approx(150.0)
    assert info["metrics"].cpu == pytest.approx(1.0)
    _, _, _, _, info = env.step(Action.MAINTAIN)
    assert info["metrics"].queue == pytest.approx(300.0)
    for _ in range(3):
        _, _, _, _, info = env.step(Action.MAINTAIN)
    assert info["metrics"].queue == pytest.approx(0.0)


def test_requests_beyond_queue_capacity_are_dropped():
    env, options = make_env([2000.0] * 3, initial_instances=1, queue_capacity=500.0)
    env.reset(options=options)
    _, _, _, _, info = env.step(Action.MAINTAIN)
    m = info["metrics"]
    assert m.queue == pytest.approx(500.0)
    assert m.dropped == pytest.approx(2000.0 - 100.0 - 500.0)
    assert m.sla_violated


def test_cpu_and_cost_follow_capacity():
    env, options = make_env([150.0] * 5, initial_instances=3)
    env.reset(options=options)
    _, _, _, _, info = env.step(Action.MAINTAIN)
    assert info["metrics"].cpu == pytest.approx(0.5)
    assert info["metrics"].cost == pytest.approx(3.0)
    assert info["metrics"].capacity == pytest.approx(300.0)


def test_reward_is_negative_sum_of_components():
    env, options = make_env([500.0] * 5, initial_instances=1)
    env.reset(options=options)
    _, reward, _, _, info = env.step(Action.SCALE_UP)
    m = info["metrics"]
    expected = -(m.latency_penalty + m.dropped_penalty + m.cost_penalty + m.scaling_penalty)
    assert reward == pytest.approx(expected)
    assert m.scaling_penalty > 0


def test_good_provisioning_beats_under_and_over_provisioning():
    def step_reward(instances):
        env, options = make_env([300.0] * 5, initial_instances=instances)
        env.reset(options=options)
        return env.step(Action.MAINTAIN)[1]

    assert step_reward(4) > step_reward(1)  # under-provisioned: latency
    assert step_reward(4) > step_reward(8)  # over-provisioned: cost


def test_episode_truncates_at_workload_end_and_never_terminates():
    env, options = make_env([100.0] * 4)
    env.reset(options=options)
    for i in range(4):
        _, _, terminated, truncated, _ = env.step(Action.MAINTAIN)
        assert not terminated
        assert truncated == (i == 3)


def test_observation_is_discretised_state_inside_space():
    env = CloudAutoscalingEnv()
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    for _ in range(50):
        obs, *_ = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)


def test_invalid_usage_raises():
    env = CloudAutoscalingEnv()
    with pytest.raises(RuntimeError):
        env.step(Action.MAINTAIN)
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(7)
    with pytest.raises(ValueError):
        env.reset(options={"initial_instances": 99})
    with pytest.raises(ValueError):
        CloudAutoscalingEnv(scenario="nope")
