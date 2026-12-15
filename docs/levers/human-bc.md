# Lever: human behaviour cloning in the shared PPO update (CHANGELOG 162)

The entry below is written in CHANGELOG.md's style, to be merged into CHANGELOG.md by hand (it is kept out of
CHANGELOG.md here to avoid merge conflicts between the overnight lever branches).

## [Phase2-Human_BC_Shared_Update-162] - (2026-12-14)

Kevin's human behaviour-cloning auxiliary loss (winter CHANGELOG 128, commit 3c459c80 on the winter branch, which only
wired it into ppo.py's own update loop) ported into the update both trainers share, `ppo_update.run_ppo_update`, so
`ppo_batched.py --scheduler ragged` (ppo_ragged.py) can use it in its fast configuration: shards > 1, vec kernels,
`--async-update` (learner thread; DeviceTurn on MPS), `--adv-filter-quantile/--adv-filter-min`, `--learner-uploads`
and `--resume`. Opt-in and off by default (`--human-bc-data` unset): nothing changes. A training loss only: what a
checkpoint sees and does is unchanged, so there is no contract bump (the sidecar gains the informational
`training_human_bc` only when on).

- Ported from 3c459c80 unchanged except where noted: `tools/human_recover.py` (one-command, idempotent recovery of
  the human moves from the bot's saved states), `tools/human_replay.py`, `tools/human_bc.py` (shard loader, Elo
  weights, held-out split, `bc_loss_torch`, the supervised fine-tune), `py_rl/cleanrl/cleanrl/human_bc_aux.py`, their
  tests `tools/tests/test_human_bc.py` and `tools/tests/test_human_recover.py`, and the ppo.py Args
  `--human-bc-data DIR[,DIR]`, `--human-bc-coef` (0.05), `--human-bc-decay-steps` (0 = constant; linear to 0 over
  that many env steps), `--human-bc-batch` (256 positions per minibatch), `--human-bc-weighting`
  (sigmoid | elo_odds | softmax | replay | none), `--human-bc-held-out` (0.2 of the games never trained on). They pass
  through ppo_batched.py like every ppo.py flag.
- `ppo_update`: `UpdateState.human_bc` (a `HumanBCAux`, None = off). Outside the critic warm-up every minibatch adds
  `coef(rollout_step) * weighted CE(pi(.|s_h), a_h)` on its own batch of human positions, under the update's autocast.
  The batch is separate from the PPO rows, so `--adv-filter-*` filters only the PPO rows. It is drawn from a generator
  seeded by (`--seed`, iteration) (`HumanBCAux.update_rng`), never from numpy's or torch's global generators: the PPO
  shuffle and the rollout sampler are untouched, and a resumed run draws the same human batches for the same
  iterations. The coefficient follows the rollout's global step, so it keeps decaying across `--resume`. It runs in
  the learner thread under `--async-update`, inside the learner's DeviceTurn on MPS. Logged with the update's scalars:
  `charts/human_bc_coef` (every update while on) and `losses/human_bc` (mean over the update's minibatches).
- ppo.py and ppo_ragged.py build it with `human_bc_aux.from_args` after the interface is known and refuse shards of
  another interface (environment version without the engine marker, observation size, legal-feature size, legal
  count). Both print `[HUMAN_BC] N positions (M trained on) coef= decay_steps= batch= weighting= (storage: X MiB)`;
  the ragged `[RAGGED] it=` line gains `human_bc=<loss> human_bc_coef=<coef>` only when on.
- Memory: `human_bc.load_shards(..., compact=True)` (the auxiliary loss only) holds observations and legal-slot
  features as CSR rows (`SparseRows`, built per shard), exactly the dense float32 rows when indexed: 137 MiB for
  the 6,000 B_250k positions instead of about 740 MiB dense (per training process). `padded_batch` now gathers a batch's legal rows in one indexed
  copy instead of a per-row loop (same arrays; checked against the loop). `batch_tensors` casts obs to float32.
- Data for B_250k (+monuments_v1): s11's shards (winter runs/human_bc/s11_recovered) are refused against B_250k's
  interface. Rebuilt with `tools/human_recover.py --model <B_250k>` into
  `runs/human_bc/b250k_recovered/` of the ataraxos worktree (private: mode 600 files in a mode 700 folder, git-ignored,
  never uploaded; games named by index and hash only). The encoder reports exactly B_250k's environment version.
  73 games, 66 with positions, 6,000 of 6,236 human decisions labelled (0.962; s11's set: 5,604 of 5,894; monument
  builds are now labelled: not_translated:Build 137 -> 79); 3,987 positions in the trained (not held-out) games.
  Rebuild after new games with the same command (idempotent; only new or changed games are replayed):
  `POLYVISION_ENGINE=polybots ... tools/human_recover.py --out <ataraxos>/runs/human_bc/b250k_recovered --model <B_250k>`.
- The sidecar's `training_human_bc` records the folder, counts and settings (`shard_files` is a count: shard names,
  which are game-id hashes, are no longer listed as 128 did).
- Gates: `tools/tests/test_human_bc_update.py` (new): off and coefficient 0 (decayed, or critic warm-up) are bitwise
  the update of a state without the field (parameters, losses, numpy's global RNG state); on, the loss and the decayed
  coefficient are logged, numpy's global generator ends where it does without the term, the first minibatch sees the
  same PPO rows, the same iteration gives bitwise the same update (resume) and another iteration another one; it
  composes with the advantage filter; sparse storage equals dense; the ragged trainer wires it and refuses s11-style
  shards. With it off, three ragged-input updates (plain, advantage filter, norm_obs) give the same parameter and
  scalar digests on this branch and on 000f1611.
- Smoke (diagnostic, Kevin's Mac, MPS): ragged 64 slots / 2 shards / 512 rows, all=vec kernels, `--async-update`
  (DeviceTurn), `--adv-filter-quantile 0.75 --adv-filter-min 0.01 --learner-uploads --torch-threads 2`, from B_250k
  with `POLYVISION_POLYBOTS_MONUMENTS=1`, `--human-bc-coef 0.05 --human-bc-decay-steps 2048 --human-bc-batch 64`:
  losses/human_bc 6.02 / 5.66 / 5.82 at coef 0.0361 / 0.0222 / 0.0083; `--resume` continued the decay (coef 0 past
  step 2048, the term skipped), and a second resume with `--human-bc-decay-steps 8192` logged 6.69 / 6.31 / 6.55 at
  0.0292 / 0.0258 / 0.0224 on all 6,000 positions. (For scale: s11 scored 7.29 weighted BC loss on its held-out games.)
- Not measured: whether the term helps (no learning A/B, no evaluation). Cost: one extra forward and backward of the
  `--human-bc-batch` positions per minibatch on the learner.
