from __future__ import annotations

import argparse
import math
import sys

from shoplearn.checkpoint import CheckpointError
from shoplearn.runner import run_compare, run_evaluate, run_train


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected integer, got {raw!r}") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value}")
    return value


def _non_negative_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected integer, got {raw!r}") from exc
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be a non-negative integer, got {value}")
    return value


def _alpha_type(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected float, got {raw!r}") from exc
    if math.isnan(value) or not (0.0 < value <= 1.0):
        raise argparse.ArgumentTypeError(f"alpha must be in (0, 1], got {raw!r}")
    return value


def _half_life_type(raw: str) -> float:
    if raw.strip().lower() == "inf":
        return float("inf")
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected positive number or 'inf', got {raw!r}") from exc
    if math.isnan(value) or value <= 0.0:
        raise argparse.ArgumentTypeError(f"half-life must be positive or 'inf', got {raw!r}")
    return value


def _epsilon_type(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected float, got {raw!r}") from exc
    if math.isnan(value) or not (0.0 <= value <= 1.0):
        raise argparse.ArgumentTypeError(f"epsilon must be in [0, 1], got {raw!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m shoplearn", description="Persistent tabular Q-learning and policy evaluation for inventory control.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train a tabular Q-learning agent and save a checkpoint.")
    p_train.add_argument("--days", type=_positive_int, required=True, help="Number of simulated days to train.")
    p_train.add_argument("--out", required=True, help="Destination checkpoint JSON path.")
    p_train.add_argument("--resume", default=None, help="Existing checkpoint JSON path to resume from.")
    p_train.add_argument("--fee", type=_non_negative_int, default=None, help="Fixed order fee (default: 2 for fresh runs).")
    p_train.add_argument("--seed", type=_non_negative_int, default=0, help="Random seed for fresh runs (default: 0).")
    p_train.add_argument("--alpha", type=_alpha_type, default=0.1, help="Learning rate in (0, 1] (default: 0.1).")
    p_train.add_argument("--half-life", type=_half_life_type, default=5000.0, help="Exploration half-life in days, or 'inf' (default: 5000).")

    p_eval = sub.add_parser("evaluate", help="Evaluate a saved checkpoint against the exact DP optimal policy.")
    p_eval.add_argument("--checkpoint", required=True, help="Path to saved checkpoint JSON.")
    p_eval.add_argument("--days", type=_positive_int, required=True, help="Number of evaluation days.")
    p_eval.add_argument("--seed", type=_non_negative_int, default=0, help="Evaluation RNG seed (default: 0).")
    p_eval.add_argument("--epsilon", type=_epsilon_type, default=0.0, help="Evaluation exploration rate in [0, 1] (default: 0.0).")

    p_cmp = sub.add_parser("compare", help="Compare learned, optimal DP, and heuristic policies.")
    p_cmp.add_argument("--checkpoint", required=True, help="Path to saved checkpoint JSON.")
    p_cmp.add_argument("--days", type=_positive_int, required=True, help="Number of evaluation days.")
    p_cmp.add_argument("--seed", type=_non_negative_int, default=0, help="Evaluation RNG seed (default: 0).")
    p_cmp.add_argument("--epsilon", type=_epsilon_type, default=0.0, help="Evaluation exploration rate in [0, 1] (default: 0.0).")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            if args.resume is not None and args.fee is not None:
                print("error: --fee cannot be combined with --resume; checkpoint preserves its own fee", file=sys.stderr)
                return 2
            res = run_train(days=args.days, out_path=args.out, resume_path=args.resume, fee=args.fee, seed=args.seed, alpha=args.alpha, half_life=args.half_life)
            print(f"days_trained: {res.days_trained}")
            print(f"epsilon: {res.epsilon:.6f}")
            print(f"mean_reward: {res.mean_reward:.4f}")
            print(f"total_reward: {res.total_reward:.2f}")
            print(f"unvisited_legal_pairs: {res.unvisited_legal_pairs}/{res.total_legal_pairs}")
            print(f"saved: {res.out_path}")
            return 0

        if args.command == "evaluate":
            res = run_evaluate(checkpoint_path=args.checkpoint, days=args.days, seed=args.seed, epsilon=args.epsilon)
            print(f"fee: {res.fee}")
            print(f"days_trained: {res.days_trained}")
            print(f"eval_days: {res.days}")
            print(f"seed: {res.seed}")
            print(f"epsilon: {res.epsilon:.6f}")
            print(f"learned_mean_reward: {res.learned_mean:.4f}")
            print(f"optimal_mean_reward: {res.optimal_mean:.4f}")
            print(f"gap_to_optimal: {res.gap:.4f}")
            return 0

        if args.command == "compare":
            res = run_compare(checkpoint_path=args.checkpoint, days=args.days, seed=args.seed, epsilon=args.epsilon)
            print(f"fee: {res.fee}")
            print(f"days_trained: {res.days_trained}")
            print(f"eval_days: {res.days}")
            print(f"seed: {res.seed}")
            print(f"epsilon: {res.epsilon:.6f}")
            print(f"heuristic: {res.heuristic_name}")
            print(f"learned_mean_reward: {res.learned_mean:.4f}")
            print(f"optimal_mean_reward: {res.optimal_mean:.4f}")
            print(f"heuristic_mean_reward: {res.heuristic_mean:.4f}")
            print(f"gap_to_optimal: {res.gap_to_optimal:.4f}")
            print(f"gain_over_heuristic: {res.gain_over_heuristic:.4f}")
            return 0
    except CheckpointError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
