"""Request and response models (also drive the OpenAPI docs)."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

from scalemind.environment import SCENARIOS, SimConfig
from scalemind.training.evaluate_agent import EVAL_SEED_START

DEFAULT_POLICIES = ["fixed_4", "fixed_8", "threshold", "q_learning"]
_POLICY_PATTERN = re.compile(r"^(fixed_\d+|threshold|q_learning)$")

# Experiment limits come from the default simulator config and are exposed via /meta.
_CFG = SimConfig()
INTENSITY_MIN, INTENSITY_MAX = 0.5, 1.5
DURATION_MIN, DURATION_MAX = 20, 500


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    results_loaded: bool


class ModelSummary(BaseModel):
    id: str  # "bundled" or "trained"
    label: str
    trained_episodes: int | None = None
    seed: int | None = None
    created_at: str | None = None
    hyperparameters: dict[str, Any] | None = None
    benchmark: list[dict[str, Any]] | None = None


class ModelInfo(BaseModel):
    loaded: bool
    id: str | None = None
    state_shape: list[int] | None = None
    n_states: int | None = None
    n_actions: int | None = None
    trained_episodes: int | None = None


class SimulationLimits(BaseModel):
    intensity_min: float
    intensity_max: float
    duration_min: int
    duration_max: int
    duration_default: int


class MetaResponse(BaseModel):
    scenarios: list[str]
    default_policies: list[str]
    config: dict[str, Any]
    model: ModelInfo
    models: list[ModelSummary]
    active_model: str
    limits: SimulationLimits
    max_training_episodes: int


class ActiveModelRequest(BaseModel):
    model: str


class SimulationRequest(BaseModel):
    scenario: str = "spike"
    seed: int = Field(default=EVAL_SEED_START, ge=0, le=2**31 - 1)
    policies: list[str] = Field(default_factory=lambda: list(DEFAULT_POLICIES), min_length=1, max_length=8)
    intensity: float = Field(default=1.0, ge=INTENSITY_MIN, le=INTENSITY_MAX)
    duration: int = Field(default=_CFG.episode_length, ge=DURATION_MIN, le=DURATION_MAX)
    # None = simulator default. Fixed-N controllers ignore it.
    initial_instances: int | None = Field(default=None, ge=_CFG.min_instances, le=_CFG.max_instances)
    initial_queue: float = Field(default=0.0, ge=0.0, le=_CFG.queue_capacity)

    @field_validator("scenario")
    @classmethod
    def _known_scenario(cls, value: str) -> str:
        if value not in SCENARIOS:
            raise ValueError(f"Unknown scenario '{value}'. Choose from {list(SCENARIOS)}.")
        return value

    @field_validator("policies")
    @classmethod
    def _valid_policy_names(cls, value: list[str]) -> list[str]:
        for name in value:
            if not _POLICY_PATTERN.match(name):
                raise ValueError(f"Unknown policy '{name}'. Use fixed_<n>, threshold or q_learning.")
        if len(set(value)) != len(value):
            raise ValueError("Duplicate policies requested.")
        return value


class TraceStep(BaseModel):
    step: int
    demand: float
    instances: int
    capacity: float
    cpu: float
    queue: float
    latency_ms: float
    dropped: float
    cost: float
    reward: float
    latency_penalty: float
    dropped_penalty: float
    cost_penalty: float
    scaling_penalty: float
    action: int
    sla_violated: bool
    scaled: bool
    state: list[int]  # discretised (cpu, demand, queue, instances) observed before the action
    q_values: list[float] | None = None  # [scale down, maintain, scale up]; None for rule-based policies


class PolicyRun(BaseModel):
    name: str
    summary: dict[str, float]
    trace: list[TraceStep]


class SimulationResponse(BaseModel):
    scenario: str
    seed: int
    sla_latency_ms: float
    intensity: float
    duration: int
    initial_instances: int | None
    initial_queue: float
    model: ModelSummary | None  # the model used for q_learning
    policies: list[PolicyRun]


class TrainingRequest(BaseModel):
    episodes: int = Field(default=500, ge=50, le=5000)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    eval_seeds: int = Field(default=5, ge=1, le=20)


class TrainingResponse(BaseModel):
    episodes: int
    seed: int
    eval_seeds: int
    duration_s: float
    curve: list[dict[str, Any]]
    overall: list[dict[str, Any]]
    model: ModelSummary  # saved as the latest trained model; activate it to use it in the simulator
