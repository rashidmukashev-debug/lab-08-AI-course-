from __future__ import annotations
import numpy as np

def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray, v: np.ndarray, gamma: float) -> np.ndarray:
    expected_future = np.einsum("ast,t->sa", p_next, v)
    q = reward + gamma * expected_future
    return np.where(mask, q, -np.inf)

def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray, rng: np.random.Generator) -> int:
    legal_actions = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal_actions))
    best_idx = int(np.argmax(q[state, legal_actions]))
    return int(legal_actions[best_idx])

def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int, alpha: float, gamma: float, mask: np.ndarray) -> None:
    next_legal = q[next_state, mask[next_state]]
    best_next = float(np.max(next_legal))
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
