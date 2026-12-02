"""Shared test helpers."""

from __future__ import annotations

import pytest

from scalemind.environment import StepMetrics


@pytest.fixture
def make_metrics():
    """Factory for :class:`StepMetrics` with sensible defaults."""

    def _make(**overrides) -> StepMetrics:
        values = dict(
            step=1,
            demand=100.0,
            instances=2,
            capacity=200.0,
            cpu=0.5,
            queue=0.0,
            latency_ms=100.0,
            dropped=0.0,
            cost=2.0,
            sla_violated=False,
            scaled=False,
            reward=-1.0,
        )
        return StepMetrics(**{**values, **overrides})

    return _make
