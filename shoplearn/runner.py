from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lab08_core import InventoryEnv, ShopParams, exact_optimal_policy, legal_mask, make_tabular_mdp
from shoplearn.checkpoint import TrainingState, load_checkpoint, save_checkpoint
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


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


def _heuristic_action(state: int, mask: np.ndarray) -> int:
    # Order-up-to (s, S) heuristic: reorder up to 8 units when stock falls to <= 3
    target = 8 if state <= 3 else 0
    if mask[state, target]:
        return target
    legal = np.flatnonzero(mask[state])
    return int(legal[0])


def _rollout_fixed_policy(params: ShopParams, policy: np.ndarray, days: int, seed: int, epsilon: float) -> float:
    env = InventoryEnv(params, seed=seed)
    rng = np.random.default_rng(seed + 10_000)
    mask = legal_mask(params)
    state = env.reset()
    total = 0.0
    for _ in range(days):
        if epsilon > 0.0 and rng.random() < epsilon:
            legal = np.flatnonzero(mask[state])
            action = int(rng.choice(legal))
        else:
            action = int(policy[state])
        step = env.step(action)
        total += step.reward
        state = step.next_state
    return total / days


def run_train(days: int, out_path: str | Path, resume_path: str | Path | None = None, fee: int | None = None, seed: int = 0, alpha: float = 0.1, half_life: float = 5000.0) -> TrainSummary:
    if resume_path is not None:
        ckpt = load_checkpoint(resume_path)
        effective_fee = ckpt.fee
        effective_seed = ckpt.seed
        effective_alpha = ckpt.alpha
        effective_half_life = ckpt.half_life
        params = ShopParams(order_fixed_cost=effective_fee)
        mask = legal_mask(params)
        env = InventoryEnv(params, seed=effective_seed)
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
        env = InventoryEnv(params, seed=effective_seed)
        agent_rng = np.random.default_rng(effective_seed)
        q = np.where(mask, 0.0, -np.inf)
        visits = np.zeros(mask.shape, dtype="<f8")
        state = env.reset()
        days_trained = 0

    total_reward = 0.0
    for _ in range(days):
        eps = compute_epsilon(days_trained, effective_half_life)
        action = epsilon_greedy(q, state, eps, mask, agent_rng)
        step = env.step(action)
        q_update(q, state, action, step.reward, step.next_state, effective_alpha, params.gamma, mask)
        visits[state, action] += 1.0
        total_reward += step.reward
        state = step.next_state
        days_trained += 1

    final_epsilon = compute_epsilon(days_trained, effective_half_life)
    out_file = Path(out_path)
    save_checkpoint(out_file, TrainingState(fee=effective_fee, seed=effective_seed, alpha=effective_alpha, half_life=effective_half_life, epsilon=final_epsilon, days_trained=days_trained, current_state=state, q=q, visits=visits, env_state=env.get_state(), agent_rng_state=agent_rng.bit_generator.state))
    legal_visits = visits[mask]
    return TrainSummary(days_trained=days_trained, epsilon=final_epsilon, mean_reward=total_reward / days, total_reward=total_reward, unvisited_legal_pairs=int(np.sum(legal_visits == 0)), total_legal_pairs=int(np.sum(mask)), out_path=out_file)


def _greedy_policy_from_q(q: np.ndarray, mask: np.ndarray) -> np.ndarray:
    policy = np.zeros(q.shape[0], dtype="<i8")
    for s in range(q.shape[0]):
        legal = np.flatnonzero(mask[s])
        policy[s] = int(legal[int(np.argmax(q[s, legal]))])
    return policy


def run_evaluate(checkpoint_path: str | Path, days: int, seed: int = 0, epsilon: float = 0.0) -> EvalSummary:
    ckpt = load_checkpoint(checkpoint_path)
    params = ShopParams(order_fixed_cost=ckpt.fee)
    mask = legal_mask(params)
    p_next, reward, _ = make_tabular_mdp(params)
    opt_policy, _ = exact_optimal_policy(p_next, reward, mask, params.gamma, bellman_backup)
    learned_policy = _greedy_policy_from_q(ckpt.q, mask)
    learned_mean = _rollout_fixed_policy(params, learned_policy, days, seed, epsilon)
    optimal_mean = _rollout_fixed_policy(params, opt_policy, days, seed, epsilon)
    return EvalSummary(days=days, seed=seed, epsilon=epsilon, fee=ckpt.fee, days_trained=ckpt.days_trained, learned_mean=learned_mean, optimal_mean=optimal_mean, gap=optimal_mean - learned_mean)


def run_compare(checkpoint_path: str | Path, days: int, seed: int = 0, epsilon: float = 0.0) -> CompareSummary:
    ckpt = load_checkpoint(checkpoint_path)
    params = ShopParams(order_fixed_cost=ckpt.fee)
    mask = legal_mask(params)
    p_next, reward, _ = make_tabular_mdp(params)
    opt_policy, _ = exact_optimal_policy(p_next, reward, mask, params.gamma, bellman_backup)
    learned_policy = _greedy_policy_from_q(ckpt.q, mask)
    heuristic_policy = np.array([_heuristic_action(s, mask) for s in range(mask.shape[0])], dtype="<i8")
    learned_mean = _rollout_fixed_policy(params, learned_policy, days, seed, epsilon)
    optimal_mean = _rollout_fixed_policy(params, opt_policy, days, seed, epsilon)
    heuristic_mean = _rollout_fixed_policy(params, heuristic_policy, days, seed, epsilon)
    return CompareSummary(days=days, seed=seed, epsilon=epsilon, fee=ckpt.fee, days_trained=ckpt.days_trained, learned_mean=learned_mean, optimal_mean=optimal_mean, heuristic_mean=heuristic_mean, gap_to_optimal=optimal_mean - learned_mean, gain_over_heuristic=learned_mean - heuristic_mean, heuristic_name="(s=3, S=8) order-up-to")
