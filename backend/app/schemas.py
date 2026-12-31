"""Request and response models (also drive the OpenAPI docs)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from scalemind.training.evaluate_agent import EVAL_SEED_START

PatternId = Literal["spike", "periodic", "ramp_up", "ramp_down", "stable", "random", "wikipedia", "worldcup", "custom"]
PolicyName = Literal["threshold", "q_learning", "fixed_4", "fixed_8"]


class HealthResponse(BaseModel):
    status: str  # "ok" or "degraded" (server runs, but model or results failed to load)
    model_loaded: bool
    results_loaded: bool
    errors: list[str]


class ModelInfo(BaseModel):
    loaded: bool
    state_shape: list[int] | None = None
    n_states: int | None = None
    n_actions: int | None = None
    shipped_seed: int | None = None
    trained_episodes: int | None = None


class PatternInfo(BaseModel):
    id: str
    label: str
    description: str


class MetaResponse(BaseModel):
    patterns: list[PatternInfo]
    policies: list[str]
    config: dict[str, Any]
    model: ModelInfo
    wikipedia: dict[str, Any] | None
    errors: list[str]


class CompareRequest(BaseModel):
    pattern: PatternId = "spike"
    seed: int = Field(default=EVAL_SEED_START, ge=0, le=2**31 - 1)
    policies: list[PolicyName] = Field(
        default_factory=lambda: ["threshold", "q_learning"], min_length=1, max_length=4
    )
    # Only for pattern "custom": requests per step, stretched to the episode length.
    traffic: list[float] | None = Field(default=None, min_length=2, max_length=200)


class PolicyRun(BaseModel):
    name: str
    summary: dict[str, float]
    trace: list[dict[str, Any]]


class CompareResponse(BaseModel):
    pattern: str
    label: str
    description: str
    seed: int | None
    duration: int
    sla_latency_ms: float
    startup_delay: int
    policies: list[PolicyRun]
