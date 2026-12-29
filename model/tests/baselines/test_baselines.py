import numpy as np
import pytest

from scalemind.baselines import FixedAutoscaler, ThresholdAutoscaler
from scalemind.environment import Action

OBS = np.array([0, 0, 0, 0])


def test_fixed_always_maintains(make_metrics):
    policy = FixedAutoscaler(5)
    assert policy.initial_instances == 5 and policy.name == "fixed_5"
    assert policy.select_action(OBS, make_metrics(cpu=1.0)) == Action.MAINTAIN


def test_fixed_rejects_invalid_size():
    with pytest.raises(ValueError):
        FixedAutoscaler(0)


def test_threshold_scales_on_cpu_with_cooldown(make_metrics):
    policy = ThresholdAutoscaler(scale_up_cpu=0.7, scale_down_cpu=0.3, cooldown_steps=2)
    assert policy.select_action(OBS, make_metrics(cpu=0.5)) == Action.MAINTAIN
    assert policy.select_action(OBS, make_metrics(cpu=0.9)) == Action.SCALE_UP
    # cooldown blocks the next two decisions
    assert policy.select_action(OBS, make_metrics(cpu=0.9)) == Action.MAINTAIN
    assert policy.select_action(OBS, make_metrics(cpu=0.9)) == Action.MAINTAIN
    assert policy.select_action(OBS, make_metrics(cpu=0.1)) == Action.SCALE_DOWN
    policy.reset()
    assert policy.select_action(OBS, make_metrics(cpu=0.9)) == Action.SCALE_UP


def test_threshold_rejects_invalid_thresholds():
    with pytest.raises(ValueError):
        ThresholdAutoscaler(scale_up_cpu=0.3, scale_down_cpu=0.7)
