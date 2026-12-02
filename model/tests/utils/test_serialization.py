import json

from scalemind.utils.serialization import compact_trace


def test_compact_trace_rounds_selects_and_is_json_serialisable():
    row = {
        "step": 3, "demand": 123.456, "instances": 4, "capacity": 400.0, "cpu": 0.123456,
        "queue": 0.04, "latency_ms": 55.5555, "dropped": 0.0, "cost": 4.0, "reward": -1.23456,
        "action": 2, "sla_violated": False, "scaled": True, "latency_penalty": 9.9,
    }
    (record,) = compact_trace([row])
    assert "latency_penalty" not in record
    assert record["demand"] == 123.5
    assert record["cpu"] == 0.123
    assert record["instances"] == 4 and isinstance(record["instances"], int)
    assert record["scaled"] is True
    json.dumps(record)
