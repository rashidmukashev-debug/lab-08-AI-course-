from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lab08_core import InventoryEnv, ShopParams, TablePolicy, greedy_policy, legal_mask, order_up_to_policy, run_value_iteration
from shoplearn.checkpoint import TrainingState, load_checkpoint, save_checkpoint
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update

DEFAULT_GAMMA = 0.95


@dataclass
class TrainSummary:
    days_trained: int
    epsilon: float
    mean_reward: float
    total_reward: float
    unvisited_legal_pairs: int
    total_legal_pairs: int
    out_path: Path


@dataclass
class EvalSummary:
    days: int
    seed: int
    epsilon: float
    fee: int
    days_trained: int
    learned_mean: float
    optimal_mean: float
    gap: float


@dataclass
class CompareSummary:
    days: int
    seed: int
    epsilon: float
    fee: int
    days_trained: int
    learned_mean: float
    optimal_mean: float
    heuristic_mean: float
    gap_to_optimal: float
    gain_over_heuristic: float
    heuristic_name: str


def compute_epsilon(days_trained: int, half_life: float) -> float:
    if math.isinf(half_life):
        return 1.0
    return float(2.0 ** (-days_trained / half_life))


def _rollout_table_policy(params: ShopParams, policy: TablePolicy, days: int, seed: int, epsilon: float) -> float:
    env = InventoryEnv(params)
    rng = np.random.default_rng(seed + 10_000)
    mask = legal_mask(params)
    n_actions = mask.shape[1]
    state, _ = env.reset(seed=seed)
    total = 0.0
    for _ in range(days):
        if epsilon > 0.0 and rng.random() < epsilon:
            legal = np.flatnonzero(mask[state])
            action = int(rng.choice(legal))
        else:
            action = int(rng.choice(n_actions, p=policy.probs[state]))
        next_state, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        if terminated or truncated:
            state, _ = env.reset()
        else:
            state = int(next_state)
    return total / days


def run_train(days: int, out_path: str | Path, resume_path: str | Path | None = None, fee: int | None = None, seed: int = 0, alpha: float = 0.1, half_life: float = 5000.0, gamma: float = DEFAULT_GAMMA) -> TrainSummary:
    if resume_path is not None:
        ckpt = load_checkpoint(resume_path)
        effective_fee = ckpt.fee
        effective_seed = ckpt.seed
        effective_alpha = ckpt.alpha
        effective_half_life = ckpt.half_life
        params = ShopParams(order_fixed_cost=effective_fee)
        mask = legal_mask(params)
        env = InventoryEnv(params)
        env.set_state(ckpt.env_state)
        agent_rng = np.random.default_rng(effective_seed)
        agent_rng.bit_generator.state = ckpt.agent_rng_state
        q = ckpt.q.copy()
        visits = ckpt.visits.copy()
        state = ckpt.current_state
        days_trained = ckpt.days_trained
    else:
        effective_fee = 2 if fee is None else fee
        effective_seed = seed
        effective_alpha = alpha
        effective_half_life = half_life
        params = ShopParams(order_fixed_cost=effective_fee)
        mask = legal_mask(params)
        env = InventoryEnv(params)
        agent_rng = np.random.default_rng(effective_seed)
        q = np.where(mask, 0.0, -np.inf)
        visits = np.zeros(mask.shape, dtype="<f8")
        state, _ = env.reset(seed=effective_seed)
        days_trained = 0

    total_reward = 0.0
    for _ in range(days):
        eps = compute_epsilon(days_trained, effective_half_life)
        action = epsilon_greedy(q, state, eps, mask, agent_rng)
        next_state, reward, terminated, truncated, _ = env.step(action)
        q_update(q, state, action, float(reward), int(next_state), effective_alpha, gamma, mask)
        visits[state, action] += 1.0
        total_reward += float(reward)
        days_trained += 1
        if terminated or truncated:
            state, _ = env.reset()
        else:
            state = int(next_state)

    final_epsilon = compute_epsilon(days_trained, effective_half_life)
    out_file = Path(out_path)
    save_checkpoint(out_file, TrainingState(fee=effective_fee, seed=effective_seed, alpha=effective_alpha, half_life=effective_half_life, epsilon=final_epsilon, days_trained=days_trained, current_state=state, q=q, visits=visits, env_state=env.get_state(), agent_rng_state=agent_rng.bit_generator.state))
    legal_visits = visits[mask]
    return TrainSummary(days_trained=days_trained, epsilon=final_epsilon, mean_reward=total_reward / days, total_reward=total_reward, unvisited_legal_pairs=int(np.sum(legal_visits == 0)), total_legal_pairs=int(np.sum(mask)), out_path=out_file)


def run_evaluate(checkpoint_path: str | Path, days: int, seed: int = 0, epsilon: float = 0.0, gamma: float = DEFAULT_GAMMA) -> EvalSummary:
    ckpt = load_checkpoint(checkpoint_path)
    params = ShopParams(order_fixed_cost=ckpt.fee)
    mask = legal_mask(params)
    opt_res = run_value_iteration(params, gamma, bellman_backup)
    learned_policy = greedy_policy(ckpt.q, mask)
    learned_mean = _rollout_table_policy(params, learned_policy, days, seed, epsilon)
    optimal_mean = _rollout_table_policy(params, opt_res.policy, days, seed, epsilon)
    return EvalSummary(days=days, seed=seed, epsilon=epsilon, fee=ckpt.fee, days_trained=ckpt.days_trained, learned_mean=learned_mean, optimal_mean=optimal_mean, gap=optimal_mean - learned_mean)


def run_compare(checkpoint_path: str | Path, days: int, seed: int = 0, epsilon: float = 0.0, gamma: float = DEFAULT_GAMMA) -> CompareSummary:
    ckpt = load_checkpoint(checkpoint_path)
    params = ShopParams(order_fixed_cost=ckpt.fee)
    mask = legal_mask(params)
    opt_res = run_value_iteration(params, gamma, bellman_backup)
    learned_policy = greedy_policy(ckpt.q, mask)
    heuristic_policy = order_up_to_policy(params, level=8)
    learned_mean = _rollout_table_policy(params, learned_policy, days, seed, epsilon)
    optimal_mean = _rollout_table_policy(params, opt_res.policy, days, seed, epsilon)
    heuristic_mean = _rollout_table_policy(params, heuristic_policy, days, seed, epsilon)
    return CompareSummary(days=days, seed=seed, epsilon=epsilon, fee=ckpt.fee, days_trained=ckpt.days_trained, learned_mean=learned_mean, optimal_mean=optimal_mean, heuristic_mean=heuristic_mean, gap_to_optimal=optimal_mean - learned_mean, gain_over_heuristic=learned_mean - heuristic_mean, heuristic_name="order-up-to-8")
