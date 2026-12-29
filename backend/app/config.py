"""Runtime settings, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# backend/app/config.py -> repository root is three levels up.
_DEFAULT_ARTIFACTS = Path(__file__).resolve().parents[2] / "model" / "artifacts"
_DEFAULT_CORS = "http://localhost:5173,http://127.0.0.1:5173"


@dataclass(frozen=True)
class Settings:
    artifacts_dir: Path = _DEFAULT_ARTIFACTS
    cors_origins: tuple[str, ...] = tuple(_DEFAULT_CORS.split(","))
    max_training_episodes: int = 1500
    # Where the latest trained model is stored; defaults to <artifacts_dir>/trained.
    models_dir: Path | None = None

    @property
    def trained_models_dir(self) -> Path:
        return self.models_dir or self.artifacts_dir / "trained"

    @property
    def model_path(self) -> Path:
        return self.artifacts_dir / "q_table.npz"

    @property
    def results_path(self) -> Path:
        return self.artifacts_dir / "results" / "demo_results.json"

    @classmethod
    def from_env(cls) -> Settings:
        origins = os.environ.get("SCALEMIND_CORS_ORIGINS", _DEFAULT_CORS)
        models_dir = os.environ.get("SCALEMIND_MODELS_DIR")
        return cls(
            artifacts_dir=Path(os.environ.get("SCALEMIND_ARTIFACTS_DIR", _DEFAULT_ARTIFACTS)),
            models_dir=Path(models_dir) if models_dir else None,
            cors_origins=tuple(o.strip() for o in origins.split(",") if o.strip()),
            max_training_episodes=int(os.environ.get("SCALEMIND_MAX_TRAINING_EPISODES", 1500)),
        )
