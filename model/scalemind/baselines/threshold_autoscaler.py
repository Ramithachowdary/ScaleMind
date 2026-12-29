"""Rule-based autoscaler: the conventional baseline ScaleMind is compared with.

Mirrors common cloud autoscaling policies: add an instance when CPU is above
an upper threshold, remove one when it is below a lower threshold, and wait a
cooldown period after every change to avoid flapping.
"""

from __future__ import annotations

import numpy as np

from scalemind.environment import Action, StepMetrics


class ThresholdAutoscaler:
    def __init__(
        self,
        scale_up_cpu: float = 0.7,
        scale_down_cpu: float = 0.3,
        cooldown_steps: int = 3,
    ):
        if not 0.0 < scale_down_cpu < scale_up_cpu <= 1.0:
            raise ValueError("Require 0 < scale_down_cpu < scale_up_cpu <= 1.")
        if cooldown_steps < 0:
            raise ValueError("cooldown_steps must be >= 0.")
        self.name = "threshold"
        self.initial_instances = None
        self.scale_up_cpu = scale_up_cpu
        self.scale_down_cpu = scale_down_cpu
        self.cooldown_steps = cooldown_steps
        self._steps_since_change = cooldown_steps

    def reset(self) -> None:
        self._steps_since_change = self.cooldown_steps

    def select_action(self, obs: np.ndarray, metrics: StepMetrics) -> int:
        self._steps_since_change += 1
        if self._steps_since_change <= self.cooldown_steps:
            return int(Action.MAINTAIN)

        if metrics.cpu > self.scale_up_cpu:
            action = Action.SCALE_UP
        elif metrics.cpu < self.scale_down_cpu:
            action = Action.SCALE_DOWN
        else:
            return int(Action.MAINTAIN)

        self._steps_since_change = 0
        return int(action)
