from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lab08_core import (
    ShopParams,
    check_bellman_backup,
    check_q_learning,
    greedy_policy,
    legal_mask,
    run_q_learning,
)
from shoplearn.__main__ import main
from shoplearn.checkpoint import CheckpointError, load_checkpoint
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.runner import GAMMA, run_train


def test_learners_self_checks() -> None:
    check_bellman_backup(bellman_backup)
    check_q_learning(epsilon_greedy, q_update)


def test_fresh_train_matches_run_q_learning(tmp_path: Path) -> None:
    out = tmp_path / "fresh.json"
    run_train(fee=200, days=700, seed=5, out_path=out, alpha=0.4, half_life=40.0, epsilon=0.15)
    ckpt = load_checkpoint(out)
    params = ShopParams(order_fixed_cost=200)
    mask = legal_mask(params)
    ref = run_q_learning(
        params, GAMMA, 700, 5, epsilon_greedy, q_update, alpha=0.4, alpha_half_life=40.0, epsilon=0.15
    )
    assert np.array_equal(greedy_policy(ckpt.q, mask).probs, ref.policy.probs)


def test_resume_equals_unbroken_run(tmp_path: Path) -> None:
    unbroken = tmp_path / "unbroken.json"
    split = tmp_path / "split.json"
    run_train(fee=200, days=600, seed=42, out_path=unbroken)
    run_train(fee=200, days=250, seed=42, out_path=split)
    run_train(fee=200, days=350, seed=42, out_path=split, resume_path=split)
    c1 = load_checkpoint(unbroken)
    c2 = load_checkpoint(split)
    assert c1.days_trained == c2.days_trained == 600
    assert c1.current_state == c2.current_state
    assert np.array_equal(c1.q, c2.q)
    assert np.array_equal(c1.visits, c2.visits)


def test_damaged_truncated_and_wrong_version_checkpoints(tmp_path: Path) -> None:
    with pytest.raises(CheckpointError):
        load_checkpoint(tmp_path / "missing.json")

    valid = tmp_path / "valid.json"
    run_train(fee=200, days=100, seed=1, out_path=valid)
    raw = valid.read_text(encoding="utf-8")

    truncated = tmp_path / "truncated.json"
    truncated.write_text(raw[: len(raw) // 2], encoding="utf-8")
    with pytest.raises(CheckpointError):
        load_checkpoint(truncated)

    data = json.loads(raw)
    data["format_version"] = 99
    wrong_ver = tmp_path / "wrong_ver.json"
    wrong_ver.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CheckpointError):
        load_checkpoint(wrong_ver)


def test_resume_setting_mismatches_fail_without_writing_out(tmp_path: Path) -> None:
    base = tmp_path / "base.json"
    run_train(fee=200, days=100, seed=7, out_path=base, alpha=0.5, half_life=50.0, epsilon=0.2)
    out = tmp_path / "should_not_exist.json"

    bad_calls = [
        ["train", "--fee", "100", "--days", "50", "--seed", "7", "--resume", str(base), "--out", str(out)],
        ["train", "--fee", "200", "--days", "50", "--seed", "8", "--resume", str(base), "--out", str(out)],
        ["train", "--fee", "200", "--days", "50", "--seed", "7", "--alpha", "0.3", "--resume", str(base), "--out", str(out)],
        ["train", "--fee", "200", "--days", "50", "--seed", "7", "--half-life", "25", "--resume", str(base), "--out", str(out)],
        ["train", "--fee", "200", "--days", "50", "--seed", "7", "--epsilon", "0.1", "--resume", str(base), "--out", str(out)],
    ]
    for argv in bad_calls:
        assert main(argv) != 0
        assert not out.exists()


def test_cli_evaluate_and_compare_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ckpt = tmp_path / "ckpt.json"
    assert main(["train", "--fee", "200", "--days", "1500", "--seed", "0", "--out", str(ckpt)]) == 0
    capsys.readouterr()

    assert main(["evaluate", str(ckpt)]) == 0
    ev = json.loads(capsys.readouterr().out)
    assert set(ev.keys()) >= {"days_trained", "fee", "seed", "score", "optimum", "regret", "policy", "q_sha256"}
    assert ev["days_trained"] == 1500
    assert len(ev["policy"]) == 11
    assert len(ev["q_sha256"]) == 64

    assert main(["compare", "--fee", "200", "--days", "1000", "--n-seeds", "2"]) == 0
    cm = json.loads(capsys.readouterr().out)
    assert cm["fee"] == 200
    assert cm["days"] == 1000
    assert cm["n_seeds"] == 2
    assert {r["route"] for r in cm["routes"]} == {"order-up-to sweep", "value iteration", "Q-learning"}
