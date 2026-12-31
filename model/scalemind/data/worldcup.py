"""Real website traffic: match days of the FIFA World Cup 1998 website.

Source: the 1998 World Cup Web Site Access Logs, Internet Traffic Archive
(https://ita.ee.lbl.gov/html/contrib/WorldCup.html), contributed by Martin
Arlitt and HP Labs. The logs may be used and redistributed freely as long as
the ITA copyright and disclaimer is distributed unmodified.

The per-minute request counts come from the preprocessed version at
https://github.com/nimamahmoudi/worldcup98-dataset (invocation_count.csv,
SHA-256 d05038f98af96f6fab054f90445e02a68f37fd00a79c23f45b9b48e5ec91fb8e).
Those counts were summed into 5-minute intervals, and three match days were
kept in ``worldcup98_match_days_5min.csv`` next to this file:

* 1998-06-10: opening day (Brazil vs Scotland)
* 1998-06-30: round of 16 (including Argentina vs England)
* 1998-07-07: semi-final (Brazil vs Netherlands)

Timestamps are the log timestamps as published (no time zone conversion).

The traces are only used for evaluation. The shipped model was trained on
synthetic traffic only and never saw these days.

Scaling to the simulator (documented, deterministic, same rule as the
Wikipedia day):

* Each day's 288 five-minute counts are linearly interpolated to the episode
  length (200 steps by default), so one step is 24 h / 200 = 7.2 minutes.
* For each day separately, the busiest interval is mapped to the simulator's
  peak demand (85% of maximum cluster capacity, 680 requests per step by
  default) and every other interval of that day is scaled by the same factor.
  Relative shape is preserved.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_FILE = Path(__file__).with_name("worldcup98_match_days_5min.csv")
SOURCE_URL = "https://ita.ee.lbl.gov/html/contrib/WorldCup.html"
PREPROCESSED_URL = "https://github.com/nimamahmoudi/worldcup98-dataset"
TRACE_NAME = "worldcup"
INTERVALS_PER_DAY = 288

MATCH_DAYS: dict[str, str] = {
    "1998-06-10": "Opening day, Brazil vs Scotland",
    "1998-06-30": "Round of 16, Argentina vs England",
    "1998-07-07": "Semi-final, Brazil vs Netherlands",
}
# The day shown by the "World Cup match day" chip in the app.
DEMO_DAY = "1998-06-30"


def load_match_days(path: str | Path = DATA_FILE) -> dict[str, np.ndarray]:
    """Return {day: 288 five-minute request counts} from the saved CSV."""
    frame = pd.read_csv(path, parse_dates=["period_start"])
    if not {"period_start", "requests"}.issubset(frame.columns):
        raise ValueError("WorldCup98 file must have 'period_start' and 'requests' columns.")
    values = frame["requests"].to_numpy(dtype=float)
    if np.any(values < 0) or not np.all(np.isfinite(values)):
        raise ValueError("WorldCup98 request counts must be finite and non-negative.")
    days: dict[str, np.ndarray] = {}
    for day, group in frame.groupby(frame["period_start"].dt.strftime("%Y-%m-%d"), sort=True):
        if len(group) != INTERVALS_PER_DAY:
            raise ValueError(f"WorldCup98 day {day} must have {INTERVALS_PER_DAY} five-minute intervals.")
        days[str(day)] = group["requests"].to_numpy(dtype=float)
    if not days:
        raise ValueError("WorldCup98 file contains no days.")
    return days


def worldcup_workload(
    day: str = DEMO_DAY,
    duration: int = 200,
    peak: float = 680.0,
    path: str | Path = DATA_FILE,
) -> np.ndarray:
    """Rescale one saved WorldCup98 match day to ``duration`` simulator steps."""
    if duration < 2:
        raise ValueError("duration must be at least 2.")
    if peak <= 0:
        raise ValueError("peak must be positive.")
    days = load_match_days(path)
    if day not in days:
        raise ValueError(f"Unknown WorldCup98 day '{day}'. Available: {sorted(days)}.")
    counts = days[day]
    steps = np.linspace(0.0, len(counts) - 1, duration)
    interpolated = np.interp(steps, np.arange(len(counts)), counts)
    return (interpolated / counts.max() * peak).round(1)


def trace_info(path: str | Path = DATA_FILE) -> dict[str, object]:
    """Metadata shown in the UI and README."""
    days = load_match_days(path)
    return {
        "name": TRACE_NAME,
        "label": "World Cup match day",
        "source_url": SOURCE_URL,
        "preprocessed_url": PREPROCESSED_URL,
        "demo_day": DEMO_DAY,
        "days": [
            {
                "date": day,
                "match": MATCH_DAYS.get(day, ""),
                "intervals": int(len(counts)),
                "min_requests_5min": int(counts.min()),
                "max_requests_5min": int(counts.max()),
            }
            for day, counts in days.items()
        ],
        "scaling": (
            "Each day's 288 five-minute request counts are linearly interpolated to the "
            "episode length; the busiest interval of the day is mapped to the simulator "
            "peak demand and all intervals of that day are scaled by the same factor."
        ),
        "trained_on": False,
    }
