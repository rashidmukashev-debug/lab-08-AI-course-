from __future__ import annotations

import argparse
import json
import math
import sys
from typing import NoReturn, Sequence

from shoplearn.checkpoint import CheckpointError
from shoplearn.runner import run_compare, run_evaluate, run_train


class QuietArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        sys.stderr.write(f"error: {message}\n")
        raise SystemExit(2)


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


def _n_seeds_type(raw: str) -> int:
    value = _non_negative_int(raw)
    if value < 2:
        raise argparse.ArgumentTypeError(f"--n-seeds must be >= 2, got {value}")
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
    parser = QuietArgumentParser(
        prog="python -m shoplearn",
        description="Persistent tabular Q-learning and policy evaluation for inventory control.",
    )
    sub = parser.add_subparsers(dest="command", required=True, parser_class=QuietArgumentParser)

    p_train = sub.add_parser("train", help="Train a tabular Q-learning agent and save a checkpoint.")
    p_train.add_argument("--fee", type=_non_negative_int, required=True, help="Delivery fee (>= 0).")
    p_train.add_argument("--days", type=_positive_int, required=True, help="Days to train in this run (>= 1).")
    p_train.add_argument("--seed", type=_non_negative_int, required=True, help="Seed of the run (>= 0).")
    p_train.add_argument("--out", required=True, help="Destination checkpoint JSON path.")
    p_train.add_argument("--resume", default=None, help="Existing checkpoint JSON path to resume from.")
    p_train.add_argument("--alpha", type=_alpha_type, default=None, help="First step size in (0, 1], default 0.5.")
    p_train.add_argument("--half-life", dest="half_life", type=_half_life_type, default=None, help="Visit half-life > 0 or 'inf', default 50.")
    p_train.add_argument("--epsilon", type=_epsilon_type, default=None, help="Exploration rate in [0, 1], default 0.2.")

    p_eval = sub.add_parser("evaluate", help="Evaluate a saved checkpoint and print one JSON object.")
    p_eval.add_argument("file", help="Path to saved checkpoint JSON.")

    p_cmp = sub.add_parser("compare", help="Compare sweep, value iteration, and Q-learning and print one JSON object.")
    p_cmp.add_argument("--fee", type=_non_negative_int, required=True, help="Delivery fee (>= 0).")
    p_cmp.add_argument("--days", type=_positive_int, required=True, help="Training days for Q-learning (>= 1).")
    p_cmp.add_argument("--n-seeds", dest="n_seeds", type=_n_seeds_type, required=True, help="Number of seeds 0..K-1 (K >= 2).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            res = run_train(
                fee=args.fee,
                days=args.days,
                seed=args.seed,
                out_path=args.out,
                resume_path=args.resume,
                alpha=args.alpha,
                half_life=args.half_life,
                epsilon=args.epsilon,
            )
            print(f"days_trained={res.days_trained} fee={res.fee} seed={res.seed} saved={res.out_path}")
            return 0
        if args.command == "evaluate":
            print(json.dumps(run_evaluate(args.file)))
            return 0
        if args.command == "compare":
            print(json.dumps(run_compare(fee=args.fee, days=args.days, n_seeds=args.n_seeds)))
            return 0
    except (CheckpointError, ValueError, OSError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
