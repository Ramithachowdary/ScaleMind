"""Real traffic trace: one day of English Wikipedia hourly page views.

Source: Wikimedia REST API, page views aggregate, English Wikipedia,
all access methods, user agents (bots excluded), hourly granularity,
1 December 2026, 00:00 to 23:00 UTC.
https://wikimedia.org/api/rest_v1/metrics/pageviews/aggregate/en.wikipedia/all-access/user/hourly/2026120100/2026120123

The raw response is saved next to this file as
``wikipedia_pageviews_2026-12-01.json``. The trace is only used for
evaluation, never for training.

Scaling to the simulator (documented, deterministic):

* The 24 hourly counts are linearly interpolated to the episode length
  (200 steps by default), so one step is 24 / 200 = 0.12 hours, about 7 minutes.
* The busiest hour is mapped to the simulator's peak demand
  (85% of maximum cluster capacity, 680 requests per step by default) and
  every other hour is scaled by the same factor. Relative shape is preserved.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DATA_FILE = Path(__file__).with_name("wikipedia_pageviews_2026-12-01.json")
SOURCE_URL = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/aggregate/"
    "en.wikipedia/all-access/user/hourly/2026120100/2026120123"
)
SOURCE_DATE = "2026-12-01"
TRACE_NAME = "wikipedia"


def load_hourly_views(path: str | Path = DATA_FILE) -> tuple[list[str], np.ndarray]:
    """Return the timestamps and hourly view counts from the saved API response."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    items = payload.get("items")
    if not isinstance(items, list) or len(items) < 2:
        raise ValueError("Wikipedia pageviews file must contain at least two hourly items.")
    timestamps = [str(item["timestamp"]) for item in items]
    views = np.array([float(item["views"]) for item in items])
    if np.any(views < 0) or not np.all(np.isfinite(views)):
        raise ValueError("Wikipedia pageviews must be finite and non-negative.")
    return timestamps, views


def wikipedia_workload(
    duration: int = 200,
    peak: float = 680.0,
    path: str | Path = DATA_FILE,
) -> np.ndarray:
    """Rescale the saved Wikipedia day to ``duration`` simulator steps."""
    if duration < 2:
        raise ValueError("duration must be at least 2.")
    if peak <= 0:
        raise ValueError("peak must be positive.")
    _, views = load_hourly_views(path)
    hours = np.linspace(0.0, len(views) - 1, duration)
    interpolated = np.interp(hours, np.arange(len(views)), views)
    return (interpolated / views.max() * peak).round(1)


def trace_info(path: str | Path = DATA_FILE) -> dict[str, object]:
    """Metadata shown in the UI and README."""
    timestamps, views = load_hourly_views(path)
    return {
        "name": TRACE_NAME,
        "label": "Real Wikipedia day",
        "source_url": SOURCE_URL,
        "date": SOURCE_DATE,
        "hours": len(views),
        "min_views": int(views.min()),
        "max_views": int(views.max()),
        "first_timestamp": timestamps[0],
        "last_timestamp": timestamps[-1],
        "scaling": (
            "24 hourly counts linearly interpolated to the episode length; "
            "the busiest hour is mapped to the simulator peak demand and all "
            "hours are scaled by the same factor."
        ),
    }
