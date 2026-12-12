# Batched pipeline M0a: trainer extraction, grouped recompute, env-backend hook

M0a changes the training loop's structure only. With default flags `ppo.py` trains bitwise identically to the
pre-extraction commit `c200dd6c` (CHANGELOG 123).

## What moved where

| Piece | File |
|---|---|
| The PPO update (formerly the `_run_ppo_update` closure in `main()`) | `py_rl/cleanrl/cleanrl/ppo_update.py::run_ppo_update` |
| `_legal_batch`, `legal_widths_per_row`, `round_legal_width` | `ppo_update.py` (`legal_batch`; both helpers are still importable from `ppo.py`) |
| Old-logprob recompute in the rollout's shapes | `ppo_update.py::recompute_old_logprobs`, `check_old_logprobs`, `rollout_forward_groups` |
| `no_tf32()` | `py_rl/cleanrl/cleanrl/precision.py` |
| Training vector env (`--env-backend`, default `async`) | `py_rl/cleanrl/cleanrl/vector_env_factory.py` |

## New flags (all opt-in)

- `--old-logprob-recompute-mode legacy|grouped`. The default is `legacy`, which is the old check: one forward
  over the whole batch at the widest legal width, failing if max |diff| > tol.
  - `grouped` recomputes each forward group with exactly its rows, in rollout order, at the width the rollout used,
    with TF32 off. A forward group is one rollout step, or one `--overlap-rollout` half.
  - In `grouped` mode the rollout forwards also run with TF32 off. This makes no difference on CPU or MPS.
  - `grouped` fails when p99.9 |diff| > tol or max > 10 x tol, and logs `losses/old_logprob_recompute_{max,p999}`.
  - In both modes the PPO ratio uses the stored logprobs.
- `--recompute-sample-every k` checks only every k-th forward group in `grouped` mode. The offset rotates with the
  iteration.
- `--env-backend async`. Later backends register with `vector_env_factory.register_backend(name, builder)`.

## Gates and how to rerun them

The coach polybots environment comes first. It is the coach recipe without the league or champion, using the rush
opponent and JDK 11 on `PATH`:

```
POLYVISION_ENGINE=polybots POLYVISION_PHASE=2 POLYVISION_COMBAT_MODE=1 POLYVISION_POLYBOTS_EXTRA=1 ...
```

The fast tests always run (CPU, no env workers, under 1 s). T0-extract is opt-in and starts env workers:

```
python -m pytest tools/tests/test_ppo_update_extraction.py
POLYVISION_RUN_BATCHED_EQUIV=1 python -m pytest tools/tests/test_ppo_update_extraction.py -k t0
```

You can also run the harness directly. It runs reference ppo.py from git against the working tree, then compares
every checkpoint and scalar:

```
python tools/batched/train_equivalence.py [--reference-ref c200dd6c] [--candidate-args "..."] -- <ppo.py args>
```

Results on 2026-12-12, all on the real polybots env:
- Configuration: CPU, `--torch-threads 1`, N=4, T=32, 3 iterations.
- Model: init from allfeat 1M, privileged critic, gamma per turn, 8 epochs, target_kl 0.02.
- Each comparison covers 4 checkpoints plus about 205 scalar tags (292-295 items). Only wall-clock tags are
  skipped.

| Run | Result |
|---|---|
| T0 `--trim-legal-padding` | PASS, bitwise |
| T0 `--trim-legal-padding --async-update` | PASS, bitwise |
| T0 full width | PASS, bitwise |
| T0 `--overlap-rollout` | PASS, bitwise |
| Negative control: candidate `--ent-coef 0.02` | FAIL, as it should |
| Candidate `--old-logprob-recompute-mode grouped`, trim | Recompute diff **0.0** in every iteration. Legacy diff was 1.6e-5 / 2.4e-5 / 1.5e-5, above the 1e-5 default tol. Weights, Adam state and all other scalars are identical. |
| The same, with `--async-update` | 0.0. Legacy diff was 1.6e-5 / 2.1e-5 / 2.0e-5. Otherwise identical. |
| The same, with `--overlap-rollout` | 0.0. Legacy diff was 8.8e-6 / 3.3e-5 / 3.4e-5. Otherwise identical. |

The full-width legacy check is not exact even on the CPU. Run at batch-max width over the whole batch, its
difference is already above the 1e-5 default. This is the crash class the coach config hid behind
`RECOMPUTE_TOL=0.02`.

Not yet run: `test_recompute_shapes` on CUDA, which needs a Modal L4 and should give at most 1e-6 with TF32 off.
