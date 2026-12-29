"""Synthetic workload generator.

A workload is a 1-D array: the number of requests arriving at each simulation
step. Every scenario draws its shape parameters (levels, timing, period) from
the seeded RNG, so one seed gives one reproducible workload while different
seeds give different variations of the same scenario. That lets training and
evaluation use disjoint seeds ("unseen workloads").
"""

from __future__ import annotations

import numpy as np

SCENARIOS: tuple[str, ...] = (
    "stable",
    "spike",
    "ramp_up",
    "ramp_down",
    "periodic",
    "random",
)

_NOISE_STD = 0.05  # multiplicative Gaussian noise on every scenario


def _stable(rng: np.random.Generator, t: np.ndarray, peak: float) -> np.ndarray:
    return np.full(t.shape, peak * rng.uniform(0.3, 0.5))


def _spike(rng: np.random.Generator, t: np.ndarray, peak: float) -> np.ndarray:
    n = len(t)
    base = peak * rng.uniform(0.2, 0.3)
    height = peak * rng.uniform(0.8, 1.0)
    start = rng.uniform(0.25, 0.55) * n
    width = rng.uniform(0.08, 0.2) * n
    # Sudden rise (3 steps), plateau, then a quicker-than-rise decay.
    knots_t = [0, start, start + 3, start + width, start + width + 8, n]
    knots_y = [base, base, height, height, base, base]
    return np.interp(t, knots_t, knots_y)


def _ramp_up(rng: np.random.Generator, t: np.ndarray, peak: float) -> np.ndarray:
    low = peak * rng.uniform(0.15, 0.25)
    high = peak * rng.uniform(0.8, 1.0)
    return np.interp(t, [0, 0.1 * len(t), len(t) - 1], [low, low, high])


def _ramp_down(rng: np.random.Generator, t: np.ndarray, peak: float) -> np.ndarray:
    return _ramp_up(rng, t, peak)[::-1]


def _periodic(rng: np.random.Generator, t: np.ndarray, peak: float) -> np.ndarray:
    mid = peak * rng.uniform(0.4, 0.55)
    amplitude = min(mid * 0.9, peak - mid) * rng.uniform(0.7, 1.0)
    period = len(t) / rng.uniform(2.0, 3.5)
    phase = rng.uniform(0, 2 * np.pi)
    return mid + amplitude * np.sin(2 * np.pi * t / period + phase)


def _random(rng: np.random.Generator, t: np.ndarray, peak: float) -> np.ndarray:
    """Mean-reverting random walk (AR(1)) around a moderate level."""
    mean = peak * rng.uniform(0.35, 0.55)
    sigma = peak * rng.uniform(0.04, 0.08)
    series = np.empty(len(t))
    series[0] = mean
    for i in range(1, len(t)):
        series[i] = series[i - 1] + 0.1 * (mean - series[i - 1]) + rng.normal(0, sigma)
    return np.clip(series, peak * 0.1, peak)


_BUILDERS = {
    "stable": _stable,
    "spike": _spike,
    "ramp_up": _ramp_up,
    "ramp_down": _ramp_down,
    "periodic": _periodic,
    "random": _random,
}


def generate_workload(
    scenario: str,
    duration: int = 200,
    seed: int | None = None,
    peak: float = 680.0,
    intensity: float = 1.0,
) -> np.ndarray:
    """Return ``duration`` request counts for the named scenario.

    Args:
        scenario: One of :data:`SCENARIOS`.
        duration: Number of simulation steps.
        seed: Seed for reproducibility. ``None`` draws fresh entropy.
        peak: Highest request count the scenario aims for (requests per step).
        intensity: Traffic multiplier applied after the shape is drawn, so a
            seed always produces the same *shape*, merely scaled up or down.
    """
    if scenario not in _BUILDERS:
        raise ValueError(f"Unknown scenario '{scenario}'. Choose from {SCENARIOS}.")
    if duration < 1:
        raise ValueError("duration must be positive.")
    if intensity <= 0:
        raise ValueError("intensity must be positive.")

    rng = np.random.default_rng(seed)
    t = np.arange(duration, dtype=float)
    shape = _BUILDERS[scenario](rng, t, peak)
    noisy = shape * (1.0 + rng.normal(0.0, _NOISE_STD, size=duration))
    return np.maximum(noisy * intensity, 0.0).round(1)
