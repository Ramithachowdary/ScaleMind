"""Handwritten tabular Q-learning with epsilon-greedy exploration.

Update rule::

    Q(s, a) <- Q(s, a) + alpha * (r + gamma * max_a' Q(s', a') - Q(s, a))
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from scalemind.environment import Action, StepMetrics


@dataclass(frozen=True)
class QLearningConfig:
    alpha: float = 0.1  # learning rate
    gamma: float = 0.95  # discount factor
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995  # multiplied in once per episode
    seed: int | None = None


class QLearningAgent:
    def __init__(
        self,
        state_shape: tuple[int, ...],
        n_actions: int = len(Action),
        config: QLearningConfig | None = None,
    ):
        self.config = config or QLearningConfig()
        self.state_shape = tuple(int(n) for n in state_shape)
        self.n_actions = n_actions
        self.q_table = np.zeros((*self.state_shape, n_actions))
        self.epsilon = self.config.epsilon_start
        self._rng = np.random.default_rng(self.config.seed)

    # -------------------------------------------------------------- acting

    def select_action(self, state: np.ndarray, greedy: bool = False) -> int:
        """Epsilon-greedy action; ``greedy=True`` disables exploration."""
        if not greedy and self._rng.random() < self.epsilon:
            return int(self._rng.integers(self.n_actions))
        return self._best_action(state)

    def _best_action(self, state: np.ndarray) -> int:
        values = self.q_table[tuple(state)]
        best = np.flatnonzero(values == values.max())
        # Ties (e.g. a never-visited state) default to the safe choice: maintain.
        if int(Action.MAINTAIN) in best:
            return int(Action.MAINTAIN)
        return int(best[0])

    # ------------------------------------------------------------ learning

    def update(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        terminated: bool = False,
    ) -> float:
        """Apply one Q-learning update and return the TD error."""
        index = (*tuple(state), action)
        future = 0.0 if terminated else float(self.q_table[tuple(next_state)].max())
        td_error = reward + self.config.gamma * future - self.q_table[index]
        self.q_table[index] += self.config.alpha * td_error
        return float(td_error)

    def decay_epsilon(self) -> None:
        self.epsilon = max(
            self.config.epsilon_min, self.epsilon * self.config.epsilon_decay
        )

    # --------------------------------------------------------- persistence

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"config": asdict(self.config), "epsilon": self.epsilon}
        np.savez_compressed(path, q_table=self.q_table, meta=json.dumps(meta))

    @classmethod
    def load(cls, path: str | Path) -> QLearningAgent:
        with np.load(Path(path), allow_pickle=False) as data:
            q_table = data["q_table"]
            meta = json.loads(str(data["meta"]))
        agent = cls(
            state_shape=q_table.shape[:-1],
            n_actions=q_table.shape[-1],
            config=QLearningConfig(**meta["config"]),
        )
        agent.q_table = q_table
        agent.epsilon = meta["epsilon"]
        return agent


class QLearningPolicy:
    """Adapts a trained agent to the evaluation :class:`~scalemind.policy.Policy` API."""

    def __init__(self, agent: QLearningAgent, name: str = "q_learning"):
        self.name = name
        self.initial_instances = None
        self.explain = True  # evaluation records a plain-language reason per step
        self._agent = agent

    def reset(self) -> None:
        """Stateless: the greedy policy only depends on the observation."""

    def select_action(self, obs: np.ndarray, metrics: StepMetrics) -> int:
        return self._agent.select_action(obs, greedy=True)

    def q_values(self, obs: np.ndarray) -> list[float]:
        """Learned Q-values of (scale down, maintain, scale up) for ``obs``."""
        return [float(value) for value in self._agent.q_table[tuple(obs)]]
