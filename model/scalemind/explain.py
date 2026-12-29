"""Plain-language explanations of the learned agent's scaling decisions.

The explanation only uses what the agent saw before it acted (the metrics of
the previous step) and the action it chose. It never looks at future traffic,
so it describes the decision the same way the agent made it.
"""

from __future__ import annotations

from scalemind.environment import TREND_NAMES, Action, SimConfig, StepMetrics

def _servers(n: int) -> str:
    return "1 server" if n == 1 else f"{n} servers"


def explain_decision(
    config: SimConfig,
    before: StepMetrics,
    action: int,
) -> str:
    """One or two sentences explaining why the agent chose ``action``."""
    trend = TREND_NAMES[before.trend]
    cpu = round(before.cpu * 100)
    running = before.instances
    booting = before.pending
    delay = config.startup_delay
    situation = f"Traffic {trend}, CPU {cpu}% on {_servers(running)}"
    if booting:
        situation += f" ({_servers(booting)} still starting)"
    if before.queue > 0:
        situation += f", {round(before.queue)} requests waiting"

    fleet_before = running + booting

    if action == Action.SCALE_UP:
        if fleet_before >= config.max_instances:
            return f"{situation}. ScaleMind wanted another server, but all {config.max_instances} are already running or starting."
        if delay == 0:
            return f"{situation}. ScaleMind added a server."
        if trend == "rising":
            reason = f"requested a server early, because a new server takes {delay} steps to start"
        elif before.queue > 0 or before.cpu > 0.9:
            reason = f"requested a server to clear the load; it will be ready in {delay} steps"
        else:
            reason = f"requested a server, which will be ready in {delay} steps"
        return f"{situation}. ScaleMind {reason}."

    if action == Action.SCALE_DOWN:
        if booting:
            return f"{situation}. ScaleMind cancelled a server that was still starting."
        if running <= config.min_instances:
            return f"{situation}. ScaleMind kept the last server running."
        if trend == "falling":
            return f"{situation}. ScaleMind removed a server to save cost as traffic drops."
        if before.cpu < 0.4:
            return f"{situation}. ScaleMind removed an idle server to save cost."
        return f"{situation}. ScaleMind removed a server."

    # maintain
    if booting:
        return f"{situation}. ScaleMind waited for the starting servers instead of adding more."
    if trend == "rising" and before.cpu < 0.7:
        return f"{situation}. ScaleMind held: capacity is still enough for the rising traffic."
    if trend == "falling":
        return f"{situation}. ScaleMind held the current servers while traffic falls."
    return f"{situation}. ScaleMind kept {_servers(running)}."
