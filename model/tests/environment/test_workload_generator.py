import numpy as np
import pytest

from scalemind.environment import SCENARIOS, generate_workload


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_shape_and_non_negative(scenario):
    workload = generate_workload(scenario, duration=120, seed=1)
    assert workload.shape == (120,)
    assert (workload >= 0).all()


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_same_seed_is_reproducible_and_different_seed_differs(scenario):
    a = generate_workload(scenario, 100, seed=7)
    b = generate_workload(scenario, 100, seed=7)
    c = generate_workload(scenario, 100, seed=8)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_spike_has_a_clear_peak():
    workload = generate_workload("spike", 200, seed=3, peak=600)
    assert workload.max() > 2 * np.median(workload)


def test_ramps_are_monotone_in_trend_and_mirrored():
    up = generate_workload("ramp_up", 200, seed=3)
    down = generate_workload("ramp_down", 200, seed=3)
    assert up[-20:].mean() > 2 * up[:10].mean()
    assert down[:10].mean() > 2 * down[-20:].mean()


def test_periodic_oscillates():
    workload = generate_workload("periodic", 200, seed=3)
    assert workload.max() - workload.min() > 0.2 * workload.mean()


def test_unknown_scenario_and_bad_duration_rejected():
    with pytest.raises(ValueError):
        generate_workload("tsunami", 10)
    with pytest.raises(ValueError):
        generate_workload("stable", 0)
