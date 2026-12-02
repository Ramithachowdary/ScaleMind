"""Train the tabular Q-learning agent on randomly drawn workloads."""

from __future__ import annotations

from typing import Any

import numpy as np

from scalemind.agent import QLearningAgent, QLearningConfig
from scalemind.environment import SCENARIOS, CloudAutoscalingEnv, SimConfig
from scalemind.utils import summarize_episode

# Training workloads use seeds below this bound; evaluation starts at it, so
# the evaluation workloads are never seen during training.
TRAIN_SEED_LIMIT = 1_000_000


def train_agent(
    sim_config: SimConfig | None = None,
    agent_config: QLearningConfig | None = None,
    episodes: int = 3000,
    seed: int = 0,
) -> tuple[QLearningAgent, list[dict[str, Any]]]:
    """Run ``episodes`` training episodes; return the agent and per-episode history."""
    sim_config = sim_config or SimConfig()
    env = CloudAutoscalingEnv(sim_config)
    agent = QLearningAgent(
        env.config.state_shape,
        config=agent_config or QLearningConfig(seed=seed),
    )
    rng = np.random.default_rng(seed)
    history: list[dict[str, Any]] = []

    for episode in range(episodes):
        scenario = SCENARIOS[int(rng.integers(len(SCENARIOS)))]
        obs, info = env.reset(
            options={
                "scenario": scenario,
                "workload_seed": int(rng.integers(TRAIN_SEED_LIMIT)),
                # Random starts expose the agent to every instance count.
                "initial_instances": int(
                    rng.integers(sim_config.min_instances, sim_config.max_instances + 1)
                ),
            }
        )
        steps = []
        done = False
        while not done:
            action = agent.select_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            agent.update(obs, action, reward, next_obs, terminated)
            steps.append(info["metrics"])
            obs = next_obs
            done = terminated or truncated

        history.append(
            {
                "episode": episode + 1,
                "scenario": scenario,
                "epsilon": agent.epsilon,
                **summarize_episode(steps),
            }
        )
        agent.decay_epsilon()

    return agent, history
