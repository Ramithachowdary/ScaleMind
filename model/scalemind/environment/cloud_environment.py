"""Gymnasium environment simulating a horizontally scaled cloud application.

One step = one decision interval:

1. The agent picks an action (scale down / maintain / scale up).
2. The instance count changes immediately (no provisioning delay in the MVP).
3. Requests that arrived this step join the queue and the instances process as
   many as their combined capacity allows. Anything beyond the queue capacity
   is dropped.
4. CPU, latency and cost are computed and turned into a reward.

The observation is the *discretised* state ``(cpu, demand, queue, instances)``
so a Q-table can index it directly. Raw metrics are returned in
``info["metrics"]`` for baselines, logging and the dashboard. The agent only
sees traffic that has already arrived (no look-ahead).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from scalemind.environment.config import SimConfig
from scalemind.environment.workload_generator import SCENARIOS, generate_workload


class Action(IntEnum):
    """Scaling decisions. The value minus one is the change in instance count."""

    SCALE_DOWN = 0
    MAINTAIN = 1
    SCALE_UP = 2

    @property
    def delta(self) -> int:
        return int(self) - 1


@dataclass(frozen=True)
class StepMetrics:
    """Raw metrics of one simulation step (the state *after* the action)."""

    step: int
    demand: float
    instances: int
    capacity: float
    cpu: float
    queue: float
    latency_ms: float
    dropped: float
    cost: float
    sla_violated: bool
    scaled: bool
    reward: float = 0.0
    latency_penalty: float = 0.0
    dropped_penalty: float = 0.0
    cost_penalty: float = 0.0
    scaling_penalty: float = 0.0


class CloudAutoscalingEnv(gym.Env):
    """Autoscaling MDP with a Discrete(3) action space and a tabular observation."""

    metadata = {"render_modes": []}

    def __init__(self, config: SimConfig | None = None, scenario: str | None = None):
        super().__init__()
        if scenario is not None and scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario '{scenario}'. Choose from {SCENARIOS}.")
        self.config = config or SimConfig()
        self.scenario = scenario
        self.action_space = spaces.Discrete(len(Action))
        self.observation_space = spaces.MultiDiscrete(self.config.state_shape)

        self._workload = np.zeros(0)
        self._scenario_name = ""
        self._t = 0
        self._instances = self.config.initial_instances
        self._queue = 0.0
        self._metrics: StepMetrics | None = None

    # ------------------------------------------------------------------ API

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start an episode.

        Supported ``options``: ``scenario`` (name), ``workload`` (explicit
        array, overrides scenario), ``workload_seed``, ``intensity`` (traffic
        multiplier), ``duration`` (steps), ``initial_instances`` and
        ``initial_queue`` (requests already waiting at step 0). Without a
        scenario one is drawn at random.
        """
        super().reset(seed=seed)
        cfg = self.config
        options = options or {}

        workload = options.get("workload")
        if workload is None:
            scenario = options.get("scenario", self.scenario)
            if scenario is None:
                scenario = SCENARIOS[int(self.np_random.integers(len(SCENARIOS)))]
            workload_seed = options.get("workload_seed")
            if workload_seed is None:
                workload_seed = int(self.np_random.integers(2**31 - 1))
            workload = generate_workload(
                scenario,
                int(options.get("duration", cfg.episode_length)),
                seed=workload_seed,
                peak=cfg.peak_demand,
                intensity=float(options.get("intensity", 1.0)),
            )
            self._scenario_name = scenario
        else:
            workload = np.asarray(workload, dtype=float)
            if workload.ndim != 1 or len(workload) < 1:
                raise ValueError("workload must be a non-empty 1-D array.")
            self._scenario_name = "custom"
        self._workload = workload

        instances = int(options.get("initial_instances", cfg.initial_instances))
        if not cfg.min_instances <= instances <= cfg.max_instances:
            raise ValueError("initial_instances must lie within [min, max].")
        initial_queue = float(options.get("initial_queue", 0.0))
        if not 0.0 <= initial_queue <= cfg.queue_capacity:
            raise ValueError("initial_queue must lie within [0, queue_capacity].")

        self._t = 0
        self._instances = instances
        self._queue = initial_queue

        # Warm start: assume the first interval's traffic has just been observed.
        capacity = instances * cfg.capacity_per_instance
        demand = float(workload[0])
        self._metrics = StepMetrics(
            step=0,
            demand=demand,
            instances=instances,
            capacity=capacity,
            cpu=min(1.0, demand / capacity),
            queue=initial_queue,
            latency_ms=cfg.base_latency_ms,
            dropped=0.0,
            cost=0.0,
            sla_violated=False,
            scaled=False,
        )
        return self._observe(self._metrics), self._info(self._metrics)

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._metrics is None:
            raise RuntimeError("Call reset() before step().")
        cfg = self.config
        action = Action(int(action))

        demand = float(self._workload[self._t])
        previous = self._instances
        self._instances = int(
            np.clip(previous + action.delta, cfg.min_instances, cfg.max_instances)
        )
        scaled = self._instances != previous
        capacity = self._instances * cfg.capacity_per_instance

        backlog = self._queue + demand
        processed = min(backlog, capacity)
        remaining = backlog - processed
        dropped = max(0.0, remaining - cfg.queue_capacity)
        self._queue = remaining - dropped

        cpu = processed / capacity
        service_ms = cfg.base_latency_ms / (1.0 - min(cpu, cfg.max_cpu_for_latency))
        wait_ms = (self._queue / capacity) * cfg.backlog_delay_ms
        latency_ms = service_ms + wait_ms

        weights = cfg.reward
        latency_penalty = weights.latency * min(
            weights.max_latency_penalty,
            max(0.0, (latency_ms - cfg.sla_latency_ms) / cfg.sla_latency_ms),
        )
        dropped_penalty = weights.dropped * dropped / max(1.0, demand)
        cost_penalty = weights.cost * self._instances / cfg.max_instances
        scaling_penalty = weights.scaling * float(scaled)
        reward = -(latency_penalty + dropped_penalty + cost_penalty + scaling_penalty)

        self._t += 1
        self._metrics = StepMetrics(
            step=self._t,
            demand=demand,
            instances=self._instances,
            capacity=capacity,
            cpu=cpu,
            queue=self._queue,
            latency_ms=latency_ms,
            dropped=dropped,
            cost=self._instances * cfg.instance_cost_per_step,
            sla_violated=latency_ms > cfg.sla_latency_ms or dropped > 0,
            scaled=scaled,
            reward=reward,
            latency_penalty=latency_penalty,
            dropped_penalty=dropped_penalty,
            cost_penalty=cost_penalty,
            scaling_penalty=scaling_penalty,
        )

        # A cloud service never "terminates"; the episode is cut at the end of
        # the workload, so learners should still bootstrap from the last state.
        truncated = self._t >= len(self._workload)
        return (
            self._observe(self._metrics),
            reward,
            False,
            truncated,
            self._info(self._metrics),
        )

    # ------------------------------------------------------------- helpers

    @property
    def workload(self) -> np.ndarray:
        return self._workload

    @property
    def scenario_name(self) -> str:
        return self._scenario_name

    def _observe(self, metrics: StepMetrics) -> np.ndarray:
        return discretize(self.config, metrics)

    def _info(self, metrics: StepMetrics) -> dict[str, Any]:
        return {"metrics": metrics, "scenario": self._scenario_name}


def discretize(config: SimConfig, metrics: StepMetrics) -> np.ndarray:
    """Map raw metrics to the integer state ``(cpu, demand, queue, instances)``."""
    cpu_level = np.searchsorted(config.cpu_bins, metrics.cpu, side="right")
    demand_level = np.searchsorted(
        config.demand_bins, metrics.demand / config.max_capacity, side="right"
    )
    queue_level = np.searchsorted(
        config.queue_bins, metrics.queue / metrics.capacity, side="right"
    )
    instance_index = metrics.instances - config.min_instances
    return np.array(
        [cpu_level, demand_level, queue_level, instance_index], dtype=np.int64
    )
