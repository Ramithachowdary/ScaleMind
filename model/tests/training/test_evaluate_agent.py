import pandas as pd

from scalemind.agent import QLearningPolicy
from scalemind.baselines import FixedAutoscaler, ThresholdAutoscaler
from scalemind.environment import CloudAutoscalingEnv, SimConfig
from scalemind.training import evaluate, run_episode, train_agent
from scalemind.training.train_agent import TRAIN_SEED_LIMIT

SMALL = SimConfig(episode_length=40)


def test_run_episode_gives_policies_the_same_workload():
    env = CloudAutoscalingEnv(SMALL)
    demands = {}
    for policy in (FixedAutoscaler(3), ThresholdAutoscaler()):
        result = run_episode(env, policy, "spike", seed=TRAIN_SEED_LIMIT)
        demands[policy.name] = [row["demand"] for row in result.trace]
        assert len(result.trace) == SMALL.episode_length
    assert demands["fixed_3"] == demands["threshold"]


def test_fixed_policy_starts_with_its_instance_count():
    env = CloudAutoscalingEnv(SMALL)
    result = run_episode(env, FixedAutoscaler(6), "stable", seed=TRAIN_SEED_LIMIT)
    assert {row["instances"] for row in result.trace} == {6}
    assert result.summary["scaling_events"] == 0


def test_evaluate_returns_tables_and_traces():
    agent, _ = train_agent(SMALL, episodes=10, seed=0)
    policies = [FixedAutoscaler(4), ThresholdAutoscaler(), QLearningPolicy(agent)]
    result = evaluate(policies, SMALL, scenarios=("stable", "spike"), n_seeds=2)

    assert isinstance(result.episodes, pd.DataFrame)
    assert len(result.episodes) == 3 * 2 * 2
    assert len(result.summary) == 3 * 2
    assert result.episodes["seed"].min() >= TRAIN_SEED_LIMIT  # unseen workloads
    assert set(result.traces) == {"stable", "spike"}
    assert set(result.traces["spike"]) == {"fixed_4", "threshold", "q_learning"}
