"""Configuration for the simulated cloud environment.

All numbers here are simulation assumptions, not measurements of a real cloud
provider. They are collected in one place so experiments are reproducible and
the API/dashboard can display exactly what was simulated.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class RewardWeights:
    """Weights of the penalty terms in the reward ``R = -(sum of weighted terms)``."""

    latency: float = 1.0
    dropped: float = 10.0
    cost: float = 1.0
    # Penalty per step in which the controller changes the fleet. It discourages
    # flapping (adding and removing servers repeatedly). It is small compared
    # with the latency and drop penalties, so the learned policy still changes
    # the fleet more often than the threshold rule; see README, Limitations.
    scaling: float = 0.6
    # Latency can explode when the queue grows; clip so one bad step cannot
    # dominate learning.
    max_latency_penalty: float = 5.0


@dataclass(frozen=True)
class SimConfig:
    """Parameters of the simulated application and of the RL state encoding."""

    # --- Episode -------------------------------------------------------
    episode_length: int = 200

    # --- Infrastructure ------------------------------------------------
    min_instances: int = 1
    max_instances: int = 8
    initial_instances: int = 2
    capacity_per_instance: float = 100.0  # requests processed per step
    queue_capacity: float = 1000.0  # requests beyond this are dropped
    instance_cost_per_step: float = 1.0
    # Steps a newly requested instance spends booting before it serves traffic.
    # Scale-down is immediate. 0 restores instant scaling. Booting instances
    # are billed like running ones (a VM is charged from launch).
    startup_delay: int = 2

    # --- Latency model -------------------------------------------------
    base_latency_ms: float = 50.0  # service time on an idle instance
    max_cpu_for_latency: float = 0.95  # keeps the 1/(1-cpu) term finite
    backlog_delay_ms: float = 500.0  # delay added per step-worth of backlog
    sla_latency_ms: float = 250.0  # SLA / SLO target

    # --- Reward --------------------------------------------------------
    reward: RewardWeights = field(default_factory=RewardWeights)

    # --- State discretisation (for tabular Q-learning) -------------------
    # Upper edges between levels. N edges produce N + 1 levels.
    cpu_bins: tuple[float, ...] = (0.4, 0.7, 0.9)
    # Demand as a fraction of the *maximum* cluster capacity.
    demand_bins: tuple[float, ...] = (0.15, 0.3, 0.5, 0.7)
    # Backlog expressed in steps needed to drain it at current capacity.
    queue_bins: tuple[float, ...] = (0.05, 0.5, 2.0)
    # Traffic trend: relative change of demand versus the previous step.
    # Below -trend_threshold is "falling", above +trend_threshold is "rising".
    trend_threshold: float = 0.08

    def __post_init__(self) -> None:
        if not 1 <= self.min_instances <= self.max_instances:
            raise ValueError("Require 1 <= min_instances <= max_instances.")
        if not self.min_instances <= self.initial_instances <= self.max_instances:
            raise ValueError("initial_instances must lie within [min, max].")
        if self.episode_length < 1:
            raise ValueError("episode_length must be positive.")
        if self.startup_delay < 0:
            raise ValueError("startup_delay must be >= 0.")
        if self.trend_threshold < 0:
            raise ValueError("trend_threshold must be >= 0.")
        for name in ("cpu_bins", "demand_bins", "queue_bins"):
            edges = getattr(self, name)
            if list(edges) != sorted(edges):
                raise ValueError(f"{name} must be sorted ascending.")

    @property
    def max_capacity(self) -> float:
        return self.max_instances * self.capacity_per_instance

    @property
    def peak_demand(self) -> float:
        """Peak workload used by the generator: 85% of maximum capacity."""
        return 0.85 * self.max_capacity

    @property
    def state_shape(self) -> tuple[int, ...]:
        """Discrete levels of (cpu, demand, queue, instances, trend, booting).

        Trend has 3 levels (falling, flat, rising). Booting instances are
        counted as 0, 1 or 2+ (3 levels). With the defaults that is
        4 x 5 x 4 x 8 x 3 x 3 = 5,760 states, small enough for a table.
        """
        return (
            len(self.cpu_bins) + 1,
            len(self.demand_bins) + 1,
            len(self.queue_bins) + 1,
            self.max_instances - self.min_instances + 1,
            3,
            3,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
