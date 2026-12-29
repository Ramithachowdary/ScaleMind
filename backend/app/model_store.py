"""File-based storage for the latest trained model (no database).

Layout under ``Settings.trained_models_dir``::

    trained_model.npz    Q-table (QLearningAgent.save format)
    trained_model.json   metadata: episodes, seed, hyperparameters, environment, benchmark
    active.json          which model the simulator uses: "bundled" or "trained"

The bundled model (``model/artifacts/q_table.npz``) is never written here.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from app.config import Settings
from scalemind.agent import QLearningAgent
from scalemind.environment import SimConfig

logger = logging.getLogger("scalemind.api")

BUNDLED = "bundled"
TRAINED = "trained"


def save_trained(settings: Settings, agent: QLearningAgent, info: dict[str, Any]) -> None:
    directory = settings.trained_models_dir
    directory.mkdir(parents=True, exist_ok=True)
    agent.save(directory / "trained_model.npz")
    (directory / "trained_model.json").write_text(json.dumps(info), encoding="utf-8")


def load_trained(settings: Settings, sim_config: SimConfig) -> tuple[QLearningAgent, dict[str, Any]] | None:
    """Load the saved trained model, or ``None`` if absent or incompatible.

    A model is only usable if it was trained under the simulator configuration
    the server runs now; otherwise results would silently mix environments.
    """
    directory = settings.trained_models_dir
    model_path, info_path = directory / "trained_model.npz", directory / "trained_model.json"
    if not (model_path.exists() and info_path.exists()):
        return None
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        agent = QLearningAgent.load(model_path)
    except (OSError, ValueError, KeyError) as error:
        logger.warning("Ignoring unreadable trained model in %s: %s", directory, error)
        return None
    if agent.state_shape != sim_config.state_shape or info.get("environment") != json.loads(json.dumps(sim_config.to_dict())):
        logger.warning("Ignoring trained model in %s: trained under a different simulator config.", directory)
        return None
    return agent, info


def save_active(settings: Settings, model_id: str) -> None:
    directory = settings.trained_models_dir
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "active.json").write_text(json.dumps({"active": model_id}), encoding="utf-8")


def load_active(settings: Settings) -> str | None:
    path = settings.trained_models_dir / "active.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("active")
    except (OSError, ValueError):
        return None
