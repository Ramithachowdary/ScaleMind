from scalemind.environment import Action, CloudAutoscalingEnv, SimConfig
from scalemind.training import train_agent

SMALL = SimConfig(episode_length=40)


def test_training_is_reproducible_and_logs_history():
    agent_a, hist_a = train_agent(SMALL, episodes=20, seed=5)
    agent_b, hist_b = train_agent(SMALL, episodes=20, seed=5)
    assert (agent_a.q_table == agent_b.q_table).all()
    assert hist_a == hist_b
    assert [h["episode"] for h in hist_a] == list(range(1, 21))
    assert hist_a[-1]["epsilon"] < hist_a[0]["epsilon"]
    assert (agent_a.q_table != 0).any()


def test_agent_learns_to_scale_up_when_overloaded():
    """Sanity check on the real environment: one instance facing heavy, steady
    load should learn that scaling up beats maintaining."""
    # The larger state space (trend and booting servers) needs more episodes than the old 400.
    agent, history = train_agent(SimConfig(episode_length=60), episodes=3000, seed=1)
    env = CloudAutoscalingEnv(SimConfig(episode_length=30))
    obs, _ = env.reset(options={"workload": [600.0] * 30, "initial_instances": 1})
    assert agent.select_action(obs, greedy=True) == Action.SCALE_UP
    assert len(history) == 3000
