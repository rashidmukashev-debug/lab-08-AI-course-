from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import (
    InventoryEnv,
    ShopParams,
    compare_strategies,
    greedy_policy,
    legal_mask,
    run_value_iteration,
    score_policy,
)
from shoplearn.checkpoint import CheckpointError, TrainingState, load_checkpoint, save_checkpoint
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update

GAMMA = 0.95


@dataclass
class TrainSummary:
    days_trained: int
    fee: int
    seed: int
    alpha: float
    half_life: float
    epsilon: float
    out_path: Path


def _validate_train_args(
    fee: int, days: int, seed: int, alpha: float, half_life: float, epsilon: float
) -> None:
    if fee < 0:
        raise ValueError("--fee must be >= 0")
    if days < 1:
        raise ValueError("--days must be >= 1")
    if seed < 0:
        raise ValueError("--seed must be >= 0")
    if math.isnan(alpha) or not (0.0 < alpha <= 1.0):
        raise ValueError("--alpha must be in (0, 1]")
    if math.isnan(half_life) or half_life <= 0.0:
        raise ValueError("--half-life must be > 0 (or inf)")
    if math.isnan(epsilon) or not (0.0 <= epsilon <= 1.0):
        raise ValueError("--epsilon must be in [0, 1]")


def run_train(
    fee: int,
    days: int,
    seed: int,
    out_path: str | Path,
    resume_path: str | Path | None = None,
    alpha: float | None = None,
    half_life: float | None = None,
    epsilon: float | None = None,
) -> TrainSummary:
    eff_alpha = 0.5 if alpha is None else alpha
    eff_half_life = 50.0 if half_life is None else half_life
    eff_epsilon = 0.2 if epsilon is None else epsilon
    _validate_train_args(fee, days, seed, eff_alpha, eff_half_life, eff_epsilon)

    if resume_path is not None:
        ckpt = load_checkpoint(resume_path)
        if ckpt.fee != fee:
            raise CheckpointError(f"Resume mismatch: checkpoint has fee={ckpt.fee}, got --fee {fee}")
        if ckpt.seed != seed:
            raise CheckpointError(f"Resume mismatch: checkpoint has seed={ckpt.seed}, got --seed {seed}")
        if alpha is not None and not math.isclose(ckpt.alpha, alpha, rel_tol=0.0, abs_tol=1e-12):
            raise CheckpointError(
                f"Resume mismatch: checkpoint has alpha={ckpt.alpha}, got --alpha {alpha}"
            )
        if half_life is not None:
            same_hl = (math.isinf(ckpt.half_life) and math.isinf(half_life)) or math.isclose(
                ckpt.half_life, half_life, rel_tol=0.0, abs_tol=1e-12
            )
            if not same_hl:
                raise CheckpointError(
                    f"Resume mismatch: checkpoint has half_life={ckpt.half_life}, got --half-life {half_life}"
                )
        if epsilon is not None and not math.isclose(
            ckpt.epsilon, epsilon, rel_tol=0.0, abs_tol=1e-12
        ):
            raise CheckpointError(
                f"Resume mismatch: checkpoint has epsilon={ckpt.epsilon}, got --epsilon {epsilon}"
            )

        eff_alpha = ckpt.alpha
        eff_half_life = ckpt.half_life
        eff_epsilon = ckpt.epsilon
        params = ShopParams(order_fixed_cost=fee)
        mask = legal_mask(params)
        env = InventoryEnv(params)
        env.set_state(ckpt.env_state)
        agent_rng = np.random.default_rng(0)
        agent_rng.bit_generator.state = ckpt.agent_rng_state
        q = ckpt.q.copy()
        visits = ckpt.visits.copy()
        state = ckpt.current_state
        days_trained = ckpt.days_trained
    else:
        params = ShopParams(order_fixed_cost=fee)
        mask = legal_mask(params)
        env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
        agent_rng = np.random.default_rng(agent_seed)
        env = InventoryEnv(params)
        q = np.zeros(mask.shape, dtype="<f8")
        q[~mask] = -np.inf
        visits = np.zeros(mask.shape, dtype="<f8")
        state, _ = env.reset(seed=env_seed)
        days_trained = 0

    for _ in range(days):
        action = int(epsilon_greedy(q, state, eff_epsilon, mask, agent_rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step = eff_alpha / (1.0 + visits[state, action] / eff_half_life)
        visits[state, action] += 1.0
        q_update(q, state, action, float(reward), int(next_state), step, GAMMA, mask)
        state = int(next_state)
        days_trained += 1
        if terminated or truncated:
            state, _ = env.reset()

    out_file = Path(out_path)
    save_checkpoint(
        out_file,
        TrainingState(
            fee=fee,
            seed=seed,
            alpha=eff_alpha,
            half_life=eff_half_life,
            epsilon=eff_epsilon,
            days_trained=days_trained,
            current_state=state,
            q=q,
            visits=visits,
            env_state=env.get_state(),
            agent_rng_state=agent_rng.bit_generator.state,
        ),
    )
    return TrainSummary(
        days_trained=days_trained,
        fee=fee,
        seed=seed,
        alpha=eff_alpha,
        half_life=eff_half_life,
        epsilon=eff_epsilon,
        out_path=out_file,
    )


def run_evaluate(checkpoint_path: str | Path) -> dict[str, Any]:
    ckpt = load_checkpoint(checkpoint_path)
    params = ShopParams(order_fixed_cost=ckpt.fee)
    mask = legal_mask(params)
    q = np.where(mask, ckpt.q, -np.inf)
    policy = greedy_policy(q, mask)
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    policy_orders = [int(x) for x in policy.probs.argmax(axis=1)]
    q_sha256 = hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
    return {
        "days_trained": int(ckpt.days_trained),
        "fee": int(ckpt.fee),
        "seed": int(ckpt.seed),
        "score": float(score),
        "optimum": float(optimum),
        "regret": float(optimum - score),
        "policy": policy_orders,
        "q_sha256": q_sha256,
    }


def run_compare(fee: int, days: int, n_seeds: int) -> dict[str, Any]:
    if fee < 0:
        raise ValueError("--fee must be >= 0")
    if days < 1:
        raise ValueError("--days must be >= 1")
    if n_seeds < 2:
        raise ValueError("--n-seeds must be >= 2")
    params = ShopParams(order_fixed_cost=fee)
    cmp = compare_strategies(
        params,
        GAMMA,
        backup=bellman_backup,
        choose_action=epsilon_greedy,
        update=q_update,
        q_steps=days,
        seeds=tuple(range(n_seeds)),
    )
    return {
        "fee": int(fee),
        "days": int(days),
        "n_seeds": int(n_seeds),
        "optimum": float(cmp.optimum),
        "routes": cmp.rows(),
    }
