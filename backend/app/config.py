"""Runtime settings, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# backend/app/config.py -> repository root is three levels up.
_DEFAULT_ARTIFACTS = Path(__file__).resolve().parents[2] / "model" / "artifacts"
# Vite dev server (5173) and Vite preview (4173), on localhost and 127.0.0.1.
_DEFAULT_CORS = (
    "http://localhost:5173,http://127.0.0.1:5173,"
    "http://localhost:4173,http://127.0.0.1:4173"
)


@dataclass(frozen=True)
class Settings:
    artifacts_dir: Path = _DEFAULT_ARTIFACTS
    cors_origins: tuple[str, ...] = tuple(_DEFAULT_CORS.split(","))

    @property
    def model_path(self) -> Path:
        return self.artifacts_dir / "q_table.npz"

    @property
    def results_path(self) -> Path:
        return self.artifacts_dir / "results" / "demo_results.json"

    @classmethod
    def from_env(cls) -> Settings:
        origins = os.environ.get("SCALEMIND_CORS_ORIGINS", _DEFAULT_CORS)
        return cls(
            artifacts_dir=Path(os.environ.get("SCALEMIND_ARTIFACTS_DIR", _DEFAULT_ARTIFACTS)),
            cors_origins=tuple(o.strip() for o in origins.split(",") if o.strip()),
        )
