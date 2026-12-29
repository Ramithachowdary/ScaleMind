"""Gymnasium environment simulating a horizontally scaled cloud application.

One step = one decision interval:

1. Instances that finished booting since the last step join the fleet.
2. The agent picks an action (scale down / maintain / scale up).
3. Scale up requests a new instance. It serves only after
   `startup_delay` further steps (cloud VMs and pods need time to boot).
   Scale down is immediate: it cancels a booting instance if there is one,
   otherwise it removes a running instance.
4. Requests that arrived this step join the queue and the running instances
   process as many as their combined capacity allows. Anything beyond the
   queue capacity is dropped.
5. CPU, latency and cost are computed and turned into a reward.

The observation is the discretised state
`(cpu, demand, queue, instances, trend, booting)` so a Q-table can index it
directly. `trend` says whether traffic is falling, flat or rising compared
with the previous step, which lets the agent scale ahead of a rush. Raw
metrics are returned in `info["metrics"]` for baselines, logging and the
dashboard. The agent only sees traffic that has already arrived (no
look-ahead).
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

TREND_FALLING, TREND_FLAT, TREND_RISING = 0, 1, 2
TREND_NAMES = ("falling", "flat", "rising")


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
    instances: int  # running (serving) instances
    capacity: float
    cpu: float
    queue: float
    latency_ms: float
    dropped: float
    cost: float
    sla_violated: bool
    scaled: bool  # the action changed the fleet (requested, cancelled or removed)
    reward: float = 0.0
    latency_penalty: float = 0.0
    dropped_penalty: float = 0.0
    cost_penalty: float = 0.0
    scaling_penalty: float = 0.0
    pending: int = 0  # instances still booting
    trend: int = TREND_FLAT  # falling / flat / rising versus the previous step
    previous_demand: float = 0.0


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
        self._booting: list[int] = []  # steps left until each booting instance is ready
        self._queue = 0.0
        self._previous_demand = 0.0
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
            if not np.all(np.isfinite(workload)) or np.any(workload < 0):
                raise ValueError("workload must contain finite, non-negative values.")
            self._scenario_name = str(options.get("scenario_name", "custom"))
        self._workload = workload

        instances = int(options.get("initial_instances", cfg.initial_instances))
        if not cfg.min_instances <= instances <= cfg.max_instances:
            raise ValueError("initial_instances must lie within [min, max].")
        initial_queue = float(options.get("initial_queue", 0.0))
        if not 0.0 <= initial_queue <= cfg.queue_capacity:
            raise ValueError("initial_queue must lie within [0, queue_capacity].")

        self._t = 0
        self._instances = instances
        self._booting = []
        self._queue = initial_queue

        # Warm start: assume the first interval's traffic has just been observed.
        # With no earlier step to compare with, the trend starts out flat.
        capacity = instances * cfg.capacity_per_instance
        demand = float(workload[0])
        self._previous_demand = demand
        self._metrics = StepMetrics(
            step=0,
            demand=demand,
            instances=instances,
            capacity=capacity,
            cpu=min(1.0, (demand + initial_queue) / capacity),
            queue=initial_queue,
            latency_ms=cfg.base_latency_ms,
            dropped=0.0,
            cost=0.0,
            sla_violated=False,
            scaled=False,
            pending=0,
            trend=TREND_FLAT,
            previous_demand=demand,
        )
        return self._observe(self._metrics), self._info(self._metrics)

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._metrics is None:
            raise RuntimeError("Call reset() before step().")
        cfg = self.config
        action = Action(int(action))

        # 1. Booting instances that are done come online before this decision.
        still_booting = []
        for remaining in self._booting:
            if remaining <= 1:
                self._instances += 1
            else:
                still_booting.append(remaining - 1)
        self._booting = still_booting

        demand = float(self._workload[self._t])
        previous_demand = self._previous_demand
        before_running, before_pending = self._instances, len(self._booting)
        fleet_before = before_running + before_pending

        # 2. Apply the decision.
        if action == Action.SCALE_UP:
            if fleet_before < cfg.max_instances:
                if cfg.startup_delay == 0:
                    self._instances += 1
                else:
                    self._booting.append(cfg.startup_delay)
        elif action == Action.SCALE_DOWN:
            if self._booting:
                self._booting.pop()  # cancel the most recent boot
            elif self._instances > cfg.min_instances:
                self._instances -= 1
        scaled = (self._instances + len(self._booting)) != fleet_before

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

        billed = self._instances + len(self._booting)
        weights = cfg.reward
        latency_penalty = weights.latency * min(
            weights.max_latency_penalty,
            max(0.0, (latency_ms - cfg.sla_latency_ms) / cfg.sla_latency_ms),
        )
        dropped_penalty = weights.dropped * dropped / max(1.0, demand)
        cost_penalty = weights.cost * billed / cfg.max_instances
        scaling_penalty = weights.scaling * float(scaled)
        reward = -(latency_penalty + dropped_penalty + cost_penalty + scaling_penalty)

        trend = classify_trend(cfg, demand, previous_demand)
        self._previous_demand = demand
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
            cost=billed * cfg.instance_cost_per_step,
            sla_violated=latency_ms > cfg.sla_latency_ms or dropped > 0,
            scaled=scaled,
            reward=reward,
            latency_penalty=latency_penalty,
            dropped_penalty=dropped_penalty,
            cost_penalty=cost_penalty,
            scaling_penalty=scaling_penalty,
            pending=len(self._booting),
            trend=trend,
            previous_demand=previous_demand,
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


def classify_trend(config: SimConfig, demand: float, previous_demand: float) -> int:
    """Falling / flat / rising from the relative demand change since the last step."""
    if previous_demand <= 0:
        return TREND_RISING if demand > 0 else TREND_FLAT
    change = (demand - previous_demand) / previous_demand
    if change > config.trend_threshold:
        return TREND_RISING
    if change < -config.trend_threshold:
        return TREND_FALLING
    return TREND_FLAT


def discretize(config: SimConfig, metrics: StepMetrics) -> np.ndarray:
    """Map raw metrics to the integer state ``(cpu, demand, queue, instances, trend, booting)``."""
    cpu_level = np.searchsorted(config.cpu_bins, metrics.cpu, side="right")
    demand_level = np.searchsorted(
        config.demand_bins, metrics.demand / config.max_capacity, side="right"
    )
    queue_level = np.searchsorted(
        config.queue_bins, metrics.queue / metrics.capacity, side="right"
    )
    instance_index = metrics.instances - config.min_instances
    booting_level = min(metrics.pending, 2)
    return np.array(
        [cpu_level, demand_level, queue_level, instance_index, metrics.trend, booting_level],
        dtype=np.int64,
    )
