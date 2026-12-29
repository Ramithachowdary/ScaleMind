"""Shared application state, loaded once at startup (no per-request disk I/O).

A missing or unreadable model or results file never stops the server: the
problem is recorded in ``errors`` and reported by /health and /api/v1/meta,
and endpoints that need the file answer 503 with a clear message.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from fastapi import Request

from app.config import Settings
from scalemind.agent import QLearningAgent
from scalemind.environment import SimConfig

logger = logging.getLogger("scalemind.api")


@dataclass
class AppContext:
    settings: Settings
    sim_config: SimConfig
    agent: QLearningAgent | None = None
    results: dict[str, Any] | None = None
    errors: list[str] = field(default_factory=list)

    @property
    def results_summary(self) -> dict[str, Any] | None:
        """Saved results without the (large) per-step comparisons."""
        if self.results is None:
            return None
        return {k: v for k, v in self.results.items() if k != "comparisons"}


def _load_agent(settings: Settings, sim_config: SimConfig, errors: list[str]) -> QLearningAgent | None:
    path = settings.model_path
    if not path.exists():
        errors.append(f"No trained model at {path.name}. Run the training command.")
        return None
    try:
        agent = QLearningAgent.load(path)
    except Exception as error:  # corrupt zip, missing arrays, bad metadata
        errors.append(f"Could not read the trained model {path.name}: {type(error).__name__}.")
        logger.warning(errors[-1])
        return None
    if agent.state_shape != sim_config.state_shape:
        errors.append(
            f"The trained model {path.name} has state shape {tuple(agent.state_shape)}, "
            f"but the simulator uses {tuple(sim_config.state_shape)}. Retrain it."
        )
        logger.warning(errors[-1])
        return None
    return agent


def _load_results(settings: Settings, errors: list[str]) -> dict[str, Any] | None:
    path = settings.results_path
    if not path.exists():
        errors.append(f"No saved results at {path.name}. Run the training command.")
        return None
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(results, dict) or "comparisons" not in results or "evaluation" not in results:
            raise ValueError("missing 'comparisons' or 'evaluation'")
    except (OSError, ValueError) as error:
        errors.append(f"Could not read saved results {path.name}: {error}.")
        logger.warning(errors[-1])
        return None
    return results


def load_context(settings: Settings) -> AppContext:
    ctx = AppContext(settings=settings, sim_config=SimConfig())
    ctx.agent = _load_agent(settings, ctx.sim_config, ctx.errors)
    ctx.results = _load_results(settings, ctx.errors)
    return ctx


def get_context(request: Request) -> AppContext:
    return request.app.state.ctx
