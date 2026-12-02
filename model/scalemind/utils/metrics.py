"""Episode-level metrics computed from per-step simulation records."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from scalemind.environment import StepMetrics


def summarize_episode(steps: Sequence[StepMetrics]) -> dict[str, float]:
    """Aggregate one episode's steps into the evaluation metrics."""
    if not steps:
        raise ValueError("Cannot summarise an empty episode.")
    latency = np.array([s.latency_ms for s in steps])
    demand = float(sum(s.demand for s in steps))
    dropped = float(sum(s.dropped for s in steps))
    return {
        "total_reward": float(sum(s.reward for s in steps)),
        "avg_latency_ms": float(latency.mean()),
        "p95_latency_ms": float(np.percentile(latency, 95)),
        "sla_violation_rate": 100.0 * float(np.mean([s.sla_violated for s in steps])),
        "total_cost": float(sum(s.cost for s in steps)),
        "avg_cpu": 100.0 * float(np.mean([s.cpu for s in steps])),
        "avg_instances": float(np.mean([s.instances for s in steps])),
        "total_dropped": dropped,
        "dropped_pct": 100.0 * dropped / max(1.0, demand),
        "scaling_events": float(sum(s.scaled for s in steps)),
    }
