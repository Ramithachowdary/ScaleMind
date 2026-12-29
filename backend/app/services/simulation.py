"""Run controllers on identical workloads and package the results."""

from __future__ import annotations

import re

from app.context import AppContext
from app.schemas import PolicyRun, SimulationRequest, SimulationResponse
from scalemind.agent import QLearningAgent, QLearningPolicy
from scalemind.baselines import FixedAutoscaler, ThresholdAutoscaler
from scalemind.environment import CloudAutoscalingEnv, SimConfig
from scalemind.policy import Policy
from scalemind.training.evaluate_agent import run_episode
from scalemind.utils.serialization import compact_trace

_FIXED = re.compile(r"^fixed_(\d+)$")


class InvalidExperiment(ValueError):
    """The requested experiment parameters are not valid for this simulator."""


class InvalidPolicy(InvalidExperiment):
    """The requested policy name is not valid for this simulator."""


class PolicyUnavailable(RuntimeError):
    """A valid policy cannot run (e.g. the trained model is missing)."""


def build_policy(name: str, config: SimConfig, agent: QLearningAgent | None) -> Policy:
    """Create a fresh policy instance (rule-based policies keep per-episode state)."""
    if name == "threshold":
        return ThresholdAutoscaler()
    if name == "q_learning":
        if agent is None:
            raise PolicyUnavailable("No trained model is loaded on the server.")
        return QLearningPolicy(agent)
    match = _FIXED.match(name)
    if match:
        instances = int(match.group(1))
        if not config.min_instances <= instances <= config.max_instances:
            raise InvalidPolicy(
                f"fixed_{instances} is outside {config.min_instances}-{config.max_instances} instances."
            )
        return FixedAutoscaler(instances)
    raise InvalidPolicy(f"Unknown policy '{name}'.")


def _validate(config: SimConfig, request: SimulationRequest) -> None:
    """Re-check ranges against the live simulator config (schema limits are static)."""
    start = request.initial_instances
    if start is not None and not config.min_instances <= start <= config.max_instances:
        raise InvalidExperiment(
            f"initial_instances must be {config.min_instances}-{config.max_instances}."
        )
    if not 0 <= request.initial_queue <= config.queue_capacity:
        raise InvalidExperiment(f"initial_queue must be 0-{config.queue_capacity:g}.")


def simulate(ctx: AppContext, request: SimulationRequest) -> SimulationResponse:
    """Run every requested policy on the same workload and initial conditions."""
    _validate(ctx.sim_config, request)
    policies = [build_policy(name, ctx.sim_config, ctx.active_agent) for name in request.policies]
    env = CloudAutoscalingEnv(ctx.sim_config)
    runs = []
    for policy in policies:
        result = run_episode(
            env,
            policy,
            request.scenario,
            request.seed,
            intensity=request.intensity,
            duration=request.duration,
            initial_queue=request.initial_queue,
            start_instances=request.initial_instances,
        )
        runs.append(
            PolicyRun(
                name=policy.name,
                summary=result.summary,
                trace=compact_trace(result.trace),
            )
        )
    return SimulationResponse(
        scenario=request.scenario,
        seed=request.seed,
        sla_latency_ms=ctx.sim_config.sla_latency_ms,
        intensity=request.intensity,
        duration=request.duration,
        initial_instances=request.initial_instances,
        initial_queue=request.initial_queue,
        model=ctx.active_summary() if "q_learning" in request.policies else None,
        policies=runs,
    )