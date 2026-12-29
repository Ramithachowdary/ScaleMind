"""Static provisioning: always run the same number of instances."""

from __future__ import annotations

import numpy as np

from scalemind.environment import Action, StepMetrics


class FixedAutoscaler:
    def __init__(self, instances: int = 4):
        if instances < 1:
            raise ValueError("instances must be >= 1.")
        self.name = f"fixed_{instances}"
        self.instances = instances
        self.initial_instances = instances

    def reset(self) -> None:
        """Stateless."""

    def select_action(self, obs: np.ndarray, metrics: StepMetrics) -> int:
        return int(Action.MAINTAIN)
