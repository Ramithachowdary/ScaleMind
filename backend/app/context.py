"""Shared application state, loaded once at startup (no per-request disk I/O)."""

from __future__ import annotations

import json
import logging
import threading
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
    # Live training is CPU-heavy; allow one run at a time.
    training_lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def results_summary(self) -> dict[str, Any] | None:
        """Saved results without the (large) per-step traces."""
        if self.results is None:
            return None
        evaluation = {k: v for k, v in self.results["evaluation"].items() if k != "traces"}
        return {**self.results, "evaluation": evaluation}


def load_context(settings: Settings) -> AppContext:
    ctx = AppContext(settings=settings, sim_config=SimConfig())

    if settings.model_path.exists():
        agent = QLearningAgent.load(settings.model_path)
        if agent.state_shape == ctx.sim_config.state_shape:
            ctx.agent = agent
        else:
            logger.warning("Saved Q-table shape %s does not match the simulator.", agent.state_shape)
    else:
        logger.warning("No trained model at %s; q_learning is unavailable.", settings.model_path)

    if settings.results_path.exists():
        ctx.results = json.loads(settings.results_path.read_text(encoding="utf-8"))
    else:
        logger.warning("No saved results at %s.", settings.results_path)
    return ctx


def get_context(request: Request) -> AppContext:
    return request.app.state.ctx
