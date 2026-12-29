"""Shared application state, loaded once at startup (no per-request disk I/O)."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from typing import Any

from fastapi import Request

from app import model_store
from app.config import Settings
from app.schemas import ModelSummary
from scalemind.agent import QLearningAgent
from scalemind.environment import SimConfig

logger = logging.getLogger("scalemind.api")


@dataclass
class AppContext:
    settings: Settings
    sim_config: SimConfig
    agent: QLearningAgent | None = None  # bundled model (never overwritten)
    trained_agent: QLearningAgent | None = None  # latest model trained through the API
    trained_info: dict[str, Any] | None = None
    active_model: str = model_store.BUNDLED
    results: dict[str, Any] | None = None
    # Live training is CPU-heavy; allow one run at a time.
    training_lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def active_agent(self) -> QLearningAgent | None:
        return self.trained_agent if self.active_model == model_store.TRAINED else self.agent

    def model_summaries(self) -> list[ModelSummary]:
        """Available models: the bundled one and the latest trained one, if any."""
        summaries = []
        if self.agent is not None:
            training = (self.results or {}).get("training", {})
            summaries.append(
                ModelSummary(
                    id=model_store.BUNDLED,
                    label="Bundled model",
                    trained_episodes=training.get("episodes"),
                    seed=training.get("seed"),
                    hyperparameters=training.get("agent"),
                    benchmark=(self.results or {}).get("evaluation", {}).get("overall"),
                )
            )
        if self.trained_agent is not None and self.trained_info is not None:
            summaries.append(ModelSummary(**self.trained_info["summary"]))
        return summaries

    def active_summary(self) -> ModelSummary | None:
        return next((m for m in self.model_summaries() if m.id == self.active_model), None)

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

    trained = model_store.load_trained(settings, ctx.sim_config)
    if trained is not None:
        ctx.trained_agent, ctx.trained_info = trained
        wants_trained = model_store.load_active(settings) == model_store.TRAINED
        if wants_trained or ctx.agent is None:
            ctx.active_model = model_store.TRAINED
    return ctx


def get_context(request: Request) -> AppContext:
    return request.app.state.ctx
