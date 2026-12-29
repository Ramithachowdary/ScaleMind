import pytest

from scalemind.utils import summarize_episode


def test_summarize_episode_values(make_metrics):
    steps = [
        make_metrics(),
        make_metrics(latency_ms=300.0, sla_violated=True, scaled=True, dropped=10.0),
    ]
    summary = summarize_episode(steps)
    assert summary["avg_latency_ms"] == pytest.approx(200.0)
    assert summary["sla_violation_rate"] == pytest.approx(50.0)
    assert summary["total_cost"] == pytest.approx(4.0)
    assert summary["scaling_events"] == 1
    assert summary["total_dropped"] == pytest.approx(10.0)
    assert summary["dropped_pct"] == pytest.approx(5.0)
    assert summary["total_reward"] == pytest.approx(-2.0)


def test_empty_episode_rejected():
    with pytest.raises(ValueError):
        summarize_episode([])
