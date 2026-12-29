"""Compact, JSON-friendly representation of simulation traces.

Shared by the experiment exporter (demo data) and the backend API so the
frontend sees exactly one trace format.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd

TRACE_FIELDS: tuple[tuple[str, int], ...] = (
    # (field, decimals). Integers use 0 and are kept as ints.
    ("step", 0),
    ("demand", 1),
    ("instances", 0),
    ("capacity", 0),
    ("cpu", 3),
    ("queue", 1),
    ("latency_ms", 1),
    ("dropped", 1),
    ("cost", 1),
    ("reward", 3),
    ("latency_penalty", 3),
    ("dropped_penalty", 3),
    ("cost_penalty", 3),
    ("scaling_penalty", 3),
    ("action", 0),
    ("pending", 0),
    ("trend", 0),
)
_BOOL_FIELDS = ("sla_violated", "scaled")


def compact_trace(trace: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only the fields the dashboard plots, rounded to sensible precision."""
    records = []
    for row in trace:
        record: dict[str, Any] = {}
        for name, decimals in TRACE_FIELDS:
            value = row[name]
            record[name] = int(value) if decimals == 0 else round(float(value), decimals)
        for name in _BOOL_FIELDS:
            record[name] = bool(row[name])
        record["state"] = [int(level) for level in row["state"]]
        q_values = row["q_values"]
        record["q_values"] = None if q_values is None else [round(float(v), 3) for v in q_values]
        if "explanation" in row:
            record["explanation"] = row["explanation"]
        records.append(record)
    return records


def training_curve(history: pd.DataFrame, window: int = 50, stride: int = 10) -> list[dict[str, Any]]:
    """Smoothed (rolling mean) and downsampled training curve."""
    smoothed = history.drop(columns="scenario").rolling(window, min_periods=1).mean()
    smoothed["episode"] = history["episode"]
    return smoothed.iloc[::stride].round(4).to_dict(orient="records")
