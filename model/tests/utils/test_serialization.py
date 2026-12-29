import json

from scalemind.utils.serialization import compact_trace


def _row(**extra):
    return {
        "step": 3, "demand": 123.456, "instances": 4, "capacity": 400.0, "cpu": 0.123456,
        "queue": 0.04, "latency_ms": 55.5555, "dropped": 0.0, "cost": 4.0, "reward": -1.23456,
        "latency_penalty": 0.0, "dropped_penalty": 0.0, "cost_penalty": 0.5, "scaling_penalty": 0.6,
        "action": 2, "sla_violated": False, "scaled": True, "state": [1, 2, 0, 3],
        "q_values": None, "pending": 1, "trend": 2, "ignored": 9.9, **extra,
    }


def test_compact_trace_rounds_selects_and_is_json_serialisable():
    (record,) = compact_trace([_row()])
    assert "ignored" not in record
    assert record["demand"] == 123.5
    assert record["cpu"] == 0.123
    assert record["instances"] == 4 and isinstance(record["instances"], int)
    assert record["scaled"] is True
    assert record["state"] == [1, 2, 0, 3] and record["q_values"] is None
    assert record["cost_penalty"] == 0.5 and record["scaling_penalty"] == 0.6
    assert record["pending"] == 1 and record["trend"] == 2
    json.dumps(record)


def test_compact_trace_rounds_q_values():
    (record,) = compact_trace([_row(q_values=[-1.23456, -0.5, -2.0])])
    assert record["q_values"] == [-1.235, -0.5, -2.0]
