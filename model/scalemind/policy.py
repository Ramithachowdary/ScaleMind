"""Common interface for anything that can control the autoscaler."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from scalemind.environment import StepMetrics


class Policy(Protocol):
    """A controller evaluated on the environment.

    ``select_action`` receives both the discretised observation (used by the
    learned agent) and the raw metrics (used by rule-based controllers).
    """

    name: str
    # If set, the evaluator starts episodes with this many instances.
    initial_instances: int | None

    def reset(self) -> None: ...

    def select_action(self, obs: np.ndarray, metrics: StepMetrics) -> int: ...
