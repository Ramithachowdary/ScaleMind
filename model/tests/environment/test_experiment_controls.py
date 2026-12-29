import numpy as np
import pytest

from scalemind.agent import QLearningAgent, QLearningPolicy
from scalemind.baselines import FixedAutoscaler, ThresholdAutoscaler
from scalemind.environment import SCENARIOS, Action, CloudAutoscalingEnv, SimConfig, generate_workload
from scalemind.training import run_episode


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_intensity_scales_the_same_seeded_shape(scenario):
    base = generate_workload(scenario, 100, seed=3)
    doubled = generate_workload(scenario, 100, seed=3, intensity=1.5)
    np.testing.assert_allclose(doubled, base * 1.5, atol=0.1)
    # Default intensity leaves existing seeded workloads unchanged.
    np.testing.assert_array_equal(base, generate_workload(scenario, 100, seed=3, intensity=1.0))


def test_intensity_must_be_positive():
    with pytest.raises(ValueError):
        generate_workload("stable", 10, seed=1, intensity=0)


def test_initial_backlog_is_queued_then_processed():
    env = CloudAutoscalingEnv(SimConfig())
    obs, info = env.reset(options={"workload": [0.0, 0.0, 0.0], "initial_instances": 2, "initial_queue": 350.0})
    assert info["metrics"].queue == 350.0
    queues = []
    for _ in range(3):
        _, _, _, _, info = env.step(Action.MAINTAIN)
        queues.append(info["metrics"].queue)
    # 2 instances process 200 requests per step.
    assert queues == [150.0, 0.0, 0.0]


def test_initial_backlog_can_overflow_into_drops():
    cfg = SimConfig(queue_capacity=100.0)
    env = CloudAutoscalingEnv(cfg)
    env.reset(options={"workload": [500.0], "initial_instances": 1, "initial_queue": 100.0})
    _, _, _, _, info = env.step(Action.MAINTAIN)
    assert info["metrics"].dropped == 500.0 + 100.0 - 100.0 - 100.0  # processed 100, queue holds 100


def test_initial_queue_is_validated():
    env = CloudAutoscalingEnv(SimConfig())
    for bad in (-1.0, SimConfig().queue_capacity + 1):
        with pytest.raises(ValueError):
            env.reset(options={"scenario": "stable", "initial_queue": bad})


def test_custom_duration_sets_episode_length():
    env = CloudAutoscalingEnv(SimConfig())
    env.reset(options={"scenario": "periodic", "workload_seed": 1, "duration": 37})
    assert len(env.workload) == 37
    truncated, steps = False, 0
    while not truncated:
        _, _, _, truncated, _ = env.step(Action.MAINTAIN)
        steps += 1
    assert steps == 37


def test_policies_share_workload_and_start_conditions():
    env = CloudAutoscalingEnv(SimConfig())
    agent = QLearningAgent(SimConfig().state_shape)
    policies = [FixedAutoscaler(3), ThresholdAutoscaler(), QLearningPolicy(agent)]
    runs = {
        policy.name: run_episode(
            env, policy, "spike", 11, intensity=1.2, duration=60, initial_queue=250.0, start_instances=5
        ).trace
        for policy in policies
    }
    demands = [[row["demand"] for row in trace] for trace in runs.values()]
    assert all(len(d) == 60 and d == demands[0] for d in demands)
    # Fixed-N keeps its own size; threshold and Q-learning use the selected start.
    assert runs["fixed_3"][0]["instances"] == 3
    assert runs["threshold"][0]["instances"] in (4, 5, 6)
    assert runs["q_learning"][0]["instances"] in (4, 5, 6)


def test_trace_rows_carry_state_q_values_and_reward_components():
    env = CloudAutoscalingEnv(SimConfig())
    agent = QLearningAgent(SimConfig().state_shape)
    agent.q_table[...] = np.array([-3.0, -1.0, -2.0])
    rule = run_episode(env, ThresholdAutoscaler(), "stable", 1, duration=5).trace
    learned = run_episode(env, QLearningPolicy(agent), "stable", 1, duration=5).trace
    assert all(row["q_values"] is None for row in rule)
    row = learned[0]
    assert row["q_values"] == [-3.0, -1.0, -2.0]
    assert row["action"] == Action.MAINTAIN
    assert len(row["state"]) == 6  # cpu, demand, queue, instances, trend, booting
    parts = row["latency_penalty"] + row["dropped_penalty"] + row["cost_penalty"] + row["scaling_penalty"]
    assert row["reward"] == pytest.approx(-parts)
