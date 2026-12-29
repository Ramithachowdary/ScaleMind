import numpy as np
import pytest

from scalemind.agent import QLearningAgent, QLearningConfig, QLearningPolicy
from scalemind.environment import Action

STATE = np.array([0, 0, 0, 0])
NEXT_STATE = np.array([1, 1, 1, 1])


def make_agent(**config):
    return QLearningAgent((2, 2, 2, 2), config=QLearningConfig(seed=0, **config))


def test_update_matches_q_learning_equation():
    agent = make_agent(alpha=0.5, gamma=0.9)
    agent.q_table[(*NEXT_STATE, 0)] = 10.0
    td_error = agent.update(STATE, 2, reward=1.0, next_state=NEXT_STATE)
    # target = 1 + 0.9 * 10 = 10; Q was 0 -> TD error 10, Q becomes 5
    assert td_error == pytest.approx(10.0)
    assert agent.q_table[(*STATE, 2)] == pytest.approx(5.0)


def test_terminal_update_does_not_bootstrap():
    agent = make_agent(alpha=1.0)
    agent.q_table[(*NEXT_STATE, 0)] = 100.0
    agent.update(STATE, 0, reward=2.0, next_state=NEXT_STATE, terminated=True)
    assert agent.q_table[(*STATE, 0)] == pytest.approx(2.0)


def test_greedy_picks_best_and_ties_default_to_maintain():
    agent = make_agent()
    assert agent.select_action(STATE, greedy=True) == Action.MAINTAIN
    agent.q_table[(*STATE, Action.SCALE_UP)] = 1.0
    assert agent.select_action(STATE, greedy=True) == Action.SCALE_UP


def test_epsilon_one_explores_and_zero_exploits():
    agent = make_agent()
    agent.q_table[(*STATE, Action.SCALE_DOWN)] = 5.0
    agent.epsilon = 1.0
    assert {agent.select_action(STATE) for _ in range(200)} == {0, 1, 2}
    agent.epsilon = 0.0
    assert {agent.select_action(STATE) for _ in range(50)} == {Action.SCALE_DOWN}


def test_epsilon_decays_to_floor():
    agent = make_agent(epsilon_decay=0.5, epsilon_min=0.1)
    for _ in range(10):
        agent.decay_epsilon()
    assert agent.epsilon == pytest.approx(0.1)


def test_save_and_load_roundtrip(tmp_path):
    agent = make_agent(alpha=0.3)
    agent.update(STATE, 1, 1.0, NEXT_STATE)
    agent.decay_epsilon()
    path = tmp_path / "model" / "q.npz"
    agent.save(path)
    loaded = QLearningAgent.load(path)
    np.testing.assert_array_equal(loaded.q_table, agent.q_table)
    assert loaded.epsilon == pytest.approx(agent.epsilon)
    assert loaded.config == agent.config


def test_policy_adapter_is_greedy(make_metrics):
    agent = make_agent()
    agent.epsilon = 1.0
    agent.q_table[(*STATE, Action.SCALE_UP)] = 1.0
    policy = QLearningPolicy(agent)
    chosen = {policy.select_action(STATE, make_metrics()) for _ in range(30)}
    assert chosen == {Action.SCALE_UP}
