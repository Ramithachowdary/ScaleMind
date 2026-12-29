"""Train the tabular Q-learning agent on randomly drawn workloads."""

from __future__ import annotations

from typing import Any

import numpy as np

from scalemind.agent import QLearningAgent, QLearningConfig
from scalemind.environment import SCENARIOS, CloudAutoscalingEnv, SimConfig
from scalemind.utils import summarize_episode

# Workload seeds are split into three disjoint ranges so that nothing used to
# train or to choose a model is reused for the final test:
#   training    0          .. 399,999
#   validation  500,000    .. 599,999  (chooses the shipped model and settings)
#   test        1,000,000  ..          (reported results only)
TRAIN_SEED_LIMIT = 400_000
VALIDATION_SEED_START = 500_000

# Training covers a range of traffic scales and some episodes start with a
# backlog, so the policy is not tuned to a single demand level.
TRAIN_INTENSITY_RANGE = (0.5, 1.5)
TRAIN_BACKLOG_PROBABILITY = 0.25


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
                "intensity": float(rng.uniform(*TRAIN_INTENSITY_RANGE)),
                "initial_queue": (
                    float(rng.uniform(0, sim_config.queue_capacity))
                    if rng.random() < TRAIN_BACKLOG_PROBABILITY
                    else 0.0
                ),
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
