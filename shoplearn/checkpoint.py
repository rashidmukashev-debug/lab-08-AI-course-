from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask

FORMAT_VERSION = 1


class CheckpointError(Exception):
    """Raised when a checkpoint file is missing, unreadable, damaged, or incompatible."""


@dataclass
class TrainingState:
    fee: int
    seed: int
    alpha: float
    half_life: float
    epsilon: float
    days_trained: int
    current_state: int
    q: np.ndarray
    visits: np.ndarray
    env_state: dict[str, Any]
    agent_rng_state: dict[str, Any]


def _encode_q(q: np.ndarray, mask: np.ndarray) -> list[list[float | None]]:
    rows: list[list[float | None]] = []
    for s in range(q.shape[0]):
        row: list[float | None] = []
        for a in range(q.shape[1]):
            if not mask[s, a]:
                row.append(None)
            else:
                val = float(q[s, a])
                if not math.isfinite(val):
                    raise CheckpointError(f"Non-finite Q value at ({s}, {a})")
                row.append(val)
        rows.append(row)
    return rows


def _decode_q(raw_q: Any, mask: np.ndarray) -> np.ndarray:
    if not isinstance(raw_q, list) or len(raw_q) != mask.shape[0]:
        raise CheckpointError("Checkpoint Q-table has invalid shape")
    q = np.full(mask.shape, -np.inf, dtype="<f8")
    for s in range(mask.shape[0]):
        row = raw_q[s]
        if not isinstance(row, list) or len(row) != mask.shape[1]:
            raise CheckpointError(f"Checkpoint Q-table row {s} has invalid length")
        for a in range(mask.shape[1]):
            val = row[a]
            if mask[s, a]:
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    raise CheckpointError(f"Checkpoint Q-table has invalid value at ({s}, {a})")
                q[s, a] = float(val)
            else:
                if val is not None:
                    raise CheckpointError(f"Checkpoint Q-table has non-null illegal entry at ({s}, {a})")
    return q


def _decode_visits(raw_visits: Any, mask: np.ndarray) -> np.ndarray:
    if not isinstance(raw_visits, list) or len(raw_visits) != mask.shape[0]:
        raise CheckpointError("Checkpoint visits table has invalid shape")
    visits = np.zeros(mask.shape, dtype="<f8")
    for s in range(mask.shape[0]):
        row = raw_visits[s]
        if not isinstance(row, list) or len(row) != mask.shape[1]:
            raise CheckpointError(f"Checkpoint visits row {s} has invalid length")
        for a in range(mask.shape[1]):
            val = row[a]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or val < 0 or not math.isfinite(float(val)):
                raise CheckpointError(f"Checkpoint visits table has invalid value at ({s}, {a})")
            visits[s, a] = float(val)
    return visits


def _require_int(data: dict[str, Any], key: str, min_val: int | None = None) -> int:
    val = data.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        raise CheckpointError(f"Checkpoint field {key!r} must be an integer")
    if min_val is not None and val < min_val:
        raise CheckpointError(f"Checkpoint field {key!r} must be >= {min_val}")
    return val


def _require_float(data: dict[str, Any], key: str) -> float:
    val = data.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise CheckpointError(f"Checkpoint field {key!r} must be a number")
    return float(val)


def save_checkpoint(path: str | Path, state: TrainingState) -> None:
    params = ShopParams(order_fixed_cost=state.fee)
    mask = legal_mask(params)
    payload: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "fee": state.fee,
        "seed": state.seed,
        "alpha": state.alpha,
        "half_life": "inf" if math.isinf(state.half_life) else state.half_life,
        "epsilon": state.epsilon,
        "days_trained": state.days_trained,
        "current_state": state.current_state,
        "q": _encode_q(state.q, mask),
        "visits": state.visits.tolist(),
        "env_state": state.env_state,
        "agent_rng_state": state.agent_rng_state,
    }
    target = Path(path)
    if target.parent and str(target.parent) != "":
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_checkpoint(path: str | Path) -> TrainingState:
    target = Path(path)
    if not target.exists():
        raise CheckpointError(f"Checkpoint file not found: {target}")
    if not target.is_file():
        raise CheckpointError(f"Checkpoint path is not a file: {target}")
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"Damaged or unreadable checkpoint file {str(target)!r}: {exc}") from exc
    if not isinstance(data, dict):
        raise CheckpointError("Checkpoint root must be a JSON object")
    version = data.get("format_version")
    if isinstance(version, bool) or version != FORMAT_VERSION:
        raise CheckpointError(f"Unsupported checkpoint format_version: {version!r}")
    fee = _require_int(data, "fee", min_val=0)
    seed = _require_int(data, "seed", min_val=0)
    alpha = _require_float(data, "alpha")
    if not (0.0 < alpha <= 1.0) or math.isnan(alpha):
        raise CheckpointError(f"Invalid alpha in checkpoint: {alpha!r}")
    raw_hl = data.get("half_life")
    if raw_hl == "inf":
        half_life = float("inf")
    elif isinstance(raw_hl, (int, float)) and not isinstance(raw_hl, bool) and raw_hl > 0 and not math.isnan(float(raw_hl)):
        half_life = float(raw_hl)
    else:
        raise CheckpointError(f"Invalid half_life in checkpoint: {raw_hl!r}")
    epsilon = _require_float(data, "epsilon")
    if not (0.0 <= epsilon <= 1.0) or math.isnan(epsilon):
        raise CheckpointError(f"Invalid epsilon in checkpoint: {epsilon!r}")
    days_trained = _require_int(data, "days_trained", min_val=1)
    params = ShopParams(order_fixed_cost=fee)
    current_state = _require_int(data, "current_state", min_val=0)
    if current_state > params.capacity:
        raise CheckpointError(f"Invalid current_state in checkpoint: {current_state}")
    mask = legal_mask(params)
    q = _decode_q(data.get("q"), mask)
    visits = _decode_visits(data.get("visits"), mask)
    env_state = data.get("env_state")
    if not isinstance(env_state, dict):
        raise CheckpointError("Checkpoint missing valid env_state")
    probe_env = InventoryEnv(params)
    try:
        probe_env.set_state(env_state)
    except ValueError as exc:
        raise CheckpointError(f"Corrupted environment state in checkpoint: {exc}") from exc
    if env_state.get("stock") != current_state:
        raise CheckpointError("Checkpoint current_state does not match env_state stock")
    agent_rng_state = data.get("agent_rng_state")
    if not isinstance(agent_rng_state, dict):
        raise CheckpointError("Checkpoint missing valid agent_rng_state")
    try:
        probe_rng = np.random.default_rng(0)
        probe_rng.bit_generator.state = agent_rng_state
    except (TypeError, ValueError) as exc:
        raise CheckpointError(f"Corrupted agent RNG state in checkpoint: {exc}") from exc
    return TrainingState(fee=fee, seed=seed, alpha=alpha, half_life=half_life, epsilon=epsilon, days_trained=days_trained, current_state=current_state, q=q, visits=visits, env_state=env_state, agent_rng_state=agent_rng_state)
