from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lab08_core import check_bellman_backup, check_q_learning
from shoplearn.__main__ import main
from shoplearn.checkpoint import CheckpointError, load_checkpoint
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.runner import run_compare, run_evaluate, run_train


def test_core_self_checks() -> None:
    check_bellman_backup(bellman_backup)
    check_q_learning(epsilon_greedy, q_update)


def test_resume_matches_uninterrupted_training(tmp_path: Path) -> None:
    full_ckpt = tmp_path / "full.json"
    split_ckpt = tmp_path / "split.json"

    run_train(days=600, out_path=full_ckpt, fee=2, seed=42, alpha=0.1, half_life=500.0)
    run_train(days=250, out_path=split_ckpt, fee=2, seed=42, alpha=0.1, half_life=500.0)
    run_train(days=350, out_path=split_ckpt, resume_path=split_ckpt)

    full = load_checkpoint(full_ckpt)
    split = load_checkpoint(split_ckpt)
    assert full.days_trained == split.days_trained == 600
    assert full.current_state == split.current_state
    assert np.isclose(full.epsilon, split.epsilon)
    assert np.allclose(full.q, split.q, equal_nan=False)
    assert np.array_equal(full.visits, split.visits)


def test_checkpoint_validation_errors(tmp_path: Path) -> None:
    missing = tmp_path / "nope.json"
    with pytest.raises(CheckpointError):
        load_checkpoint(missing)

    broken = tmp_path / "broken.json"
    broken.write_text("{not-json", encoding="utf-8")
    with pytest.raises(CheckpointError):
        load_checkpoint(broken)

    valid = tmp_path / "valid.json"
    run_train(days=100, out_path=valid, fee=2, seed=7)
    data = json.loads(valid.read_text(encoding="utf-8"))
    data["format_version"] = 999
    bad_ver = tmp_path / "bad_ver.json"
    bad_ver.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CheckpointError):
        load_checkpoint(bad_ver)


def test_cli_end_to_end_and_error_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ckpt = tmp_path / "agent.json"
    assert main(["train", "--days", "2000", "--out", str(ckpt), "--fee", "2", "--seed", "1"]) == 0
    assert main(["train", "--days", "1000", "--resume", str(ckpt), "--out", str(ckpt)]) == 0
    assert main(["evaluate", "--checkpoint", str(ckpt), "--days", "500", "--seed", "1"]) == 0
    assert main(["compare", "--checkpoint", str(ckpt), "--days", "500", "--seed", "1"]) == 0

    # Combining --resume and --fee must return exit code 2
    assert main(["train", "--days", "100", "--resume", str(ckpt), "--out", str(ckpt), "--fee", "5"]) == 2
    # Missing checkpoint must return exit code 1
    assert main(["evaluate", "--checkpoint", str(tmp_path / "missing.json"), "--days", "100"]) == 1

    ev = run_evaluate(ckpt, days=500, seed=1)
    cmp = run_compare(ckpt, days=500, seed=1)
    assert ev.days_trained == 3000
    assert cmp.learned_mean > cmp.heuristic_mean
