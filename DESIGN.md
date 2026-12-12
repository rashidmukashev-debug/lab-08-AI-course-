# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| `Q` table (`11 x 11` float64) | Saved in checkpoint | Stores learned action values across all sessions; needed directly for `greedy_policy`, `q_sha256`, and continuing TD updates on `--resume`. |
| `visits` table (`11 x 11` float64) | Saved in checkpoint | Determines the per-pair decaying step size `alpha / (1 + visits[s, a] / half_life)` so resumed updates match an unbroken run bit for bit. |
| `days_trained` and `current_state` | Saved in checkpoint | Tracks total experience across sessions for `evaluate` and provides the morning stock for the next `step` on `--resume`. |
| Hyperparameters (`fee`, `seed`, `alpha`, `half_life`, `epsilon`) | Saved in checkpoint | Reconstructs the shop (`order_fixed_cost=fee`) and validates that `--resume` flags match the saved session. |
| Environment state (`env.get_state()`) | Saved in checkpoint | Preserves current episode day (`0..99`), shelf stock, and the demand stream `BitGenerator` state so truncated 100-day episodes and future demand draws continue identically. |
| Agent RNG state (`agent_rng.bit_generator.state`) | Saved in checkpoint | Preserves the exact exploration random stream for `epsilon_greedy` across session boundaries. |
| `ShopParams` and `legal_mask` | Recomputed | Deterministic functions of `fee` and fixed shelf capacity (`10`), cheap to rebuild on startup. |
| Greedy policy, `score`, `optimum` (`run_value_iteration`), `regret`, and `q_sha256` | Recomputed in `evaluate` | Fast deterministic calculations (`optimum = 6065.48` tenge in ~0.01 s for `fee=200`) derived from `Q` and `ShopParams`, keeping the checkpoint minimal. |

**Why not save only `(fee, seed, days)` and replay earlier days?**
Replaying earlier days violates the core requirement of persistence (`--resume` must continue from saved state rather than re-simulating history). Replaying turns every resumed session of $B$ days after $A$ prior days into $O(A + B)$ work instead of $O(B)$, making long multi-session runs progressively slower. Replaying would also break if checkpoint state needed to be inspected or transferred independently of full trajectory re-execution, or if a user resumed from a checkpoint file without re-running prior command sequences.

## 2. Tools and storage

- **Checkpoint format:** I chose a versioned JSON file (`format_version: 1`) with `None` for illegal actions and `"inf"` for infinite half-life, rather than Python's `pickle`. JSON is human-readable, safe against arbitrary code execution when loading untrusted files, portable across Python minor versions, and easy to validate field-by-field before mutating state.
- **Command line library:** I chose Python's built-in `argparse` with custom validator types (`_positive_int`, `_non_negative_int`, `_alpha_type`, `_half_life_type`, `_epsilon_type`) and a `QuietArgumentParser` subclass instead of third-party libraries like `click` or `typer`. Using `argparse` adds zero runtime dependencies and gives direct control over exiting with non-zero status and printing clean single-line errors to `stderr` without a traceback.
- **Test tool:** I chose `pytest` instead of `unittest`. `pytest` provides concise `assert` introspection and built-in fixtures (`tmp_path` for isolated checkpoint files and `capsys` for verifying strict JSON `stdout` contracts).
- **Dependency pinning:** I chose `requirements.txt` with exact `==` pins (`numpy==2.1.3`, `pytest==8.3.4`) alongside `pyproject.toml` (`pip install -r requirements.txt` with `-e .`) rather than unpinned ranges or a heavier lock manager. Exact pins ensure reproducible installs on Python 3.12+ in clean virtual environments.
- **CI:** I chose GitHub Actions (`.github/workflows/ci.yml`) triggered on every `push` and `pull_request` rather than relying only on local test runs. It verifies on a fresh runner that dependencies install cleanly, `pytest -v` passes, and CLI commands (`train`, `resume`, `evaluate`, `compare`) succeed.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Missing checkpoint file | `load_checkpoint` raises `CheckpointError`; CLI prints `error: ...` to `stderr`, exits with code `1`, and writes no `--out` file. | `test_damaged_truncated_and_wrong_version_checkpoints` |
| Damaged or truncated JSON file | `json.loads` failure is caught and converted into `CheckpointError`; CLI prints a short error to `stderr` without traceback and exits with code `1`. | `test_damaged_truncated_and_wrong_version_checkpoints` |
| Unsupported `format_version` | `load_checkpoint` rejects `format_version != 1` with `CheckpointError` and exits with code `1`. | `test_damaged_truncated_and_wrong_version_checkpoints` |
| Invalid CLI arguments (e.g., negative `--fee`, `--days 0`, `--alpha 0`, `--n-seeds 1`) | Custom `argparse` validators and `QuietArgumentParser` print `error: ...` to `stderr` and exit with code `2` before running or writing `--out`. | `QuietArgumentParser` / `test_resume_setting_mismatches_fail_without_writing_out` |
| Mismatched settings on `--resume` (`--fee`, `--seed`, `--alpha`, `--half-life`, `--epsilon`) | `run_train` compares CLI values against checkpoint metadata, raises `CheckpointError` before touching `--out`, prints `error: ...` to `stderr`, and exits with code `1`. | `test_resume_setting_mismatches_fail_without_writing_out` |

**One failure not handled and how to handle it:**
The program does not currently use atomic write-and-rename (writing to a temporary file in the same directory and calling `os.replace`) when saving `--out`. If the process were killed mid-write (e.g., power loss or `SIGKILL`), `--out` could be left half-written. Handling this would require writing JSON to a temporary sibling file, flushing it to disk, and atomically replacing the destination path.

## 4. AI-use declaration

I used an AI coding assistant (Gemini) during development to help structure the CLI argument validators, JSON checkpoint serialization/validation logic, `pytest` test cases for edge cases (truncated checkpoints and `--resume` mismatches), and documentation drafts (`README.md` and `DESIGN.md`). All core RL functions (`bellman_backup`, `epsilon_greedy`, `q_update`) were verified against `lab08_core` self-checks, and every numeric result reported here (`optimum = 6065.478214693592`, 3000-day `score = 5432.083278649932`, `regret = 633.39493604366`) was produced directly by running `python -m shoplearn` locally.
