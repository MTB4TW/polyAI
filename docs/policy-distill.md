# Distilling one of our checkpoints into another network (`tools/policy_distill`)

`docs/distillation.md` distils kevinz917's champion (their engine, their policy). This page distils one of **our**
checkpoints, for example the coach-v1 policy s11 1.5M, into any network that `agent_factory.make_agent` builds: a
fresh `spatial_resnet_composed` today, the transformer `spatial_transformer_kq` once that architecture lands.
The data comes from games on polybots-engine against the coach opponent mix. The fit reuses
`tools/kevinz_distill/train.py`. Every number on this page is a **diagnostic**.

## Pipeline

1. **Data**: `tools/policy_distill/generate.py`, run in parallel by `tools/policy_distill/run_generate.sh`. It plays games
   on polybots-engine with the same setup as `tools/evaluate_polybots.py`: the teacher's interface, rules and
   20-turn horizon, with the league and every training-only setting off. It records every decision of the learner
   seat with:
   - the observation and legal slots, exactly as that seat encoded them;
   - the teacher's **full distribution over the valid slots** (they sum to 1, because every legal action can be
     expressed);
   - the teacher's **privileged-critic value** of the merged (unfogged) view, in return units. This is the
     privileged observation of `polybots_env._info`, with the extra inputs left at zero;
   - the teacher's own actor value, for reference only. Under `--privileged-critic`, PPO never trains it;
   - the privileged observation, the slot played, the opponent code and the outcome.
2. **Fit**: `tools/kevinz_distill/train.py --network-arch NAME`. It fits a weighted cross-entropy against the
   teacher's distribution over the legal slots, which is KL(teacher ‖ student) plus the teacher's entropy. It adds
   `--value-coef` times a value MSE. It reports held-out `kl`, held-out `top1` (agreement with the teacher's argmax)
   and top-1 per opponent and per role.
3. **DAgger**: `generate.py --mode student --student X.cleanrl_model`. The student plays the learner seat (argmax,
   or sampled with `--student-sampled`; with probability `--beta` a decision plays the teacher's sample instead), and
   the teacher still labels every position. Then train on all the rounds with `--init-from`.

### Who plays

- **Learner seat.** It alternates between seat 1 and seat 2 and plays `--learner-tribe`, **Oumaji** by default.
  coach-v1 trained as Oumaji (`POLYVISION_POLYBOTS_LEARNER_TRIBES=10` in `tools/batched/record_traces.COACH_ENV`)
  and was evaluated as Oumaji: the reference folder
  `polybots_diag_coach_devin_coach_v1_modal_s11_1500000_dev_dev2_20261204` records `learner_tribe: oumaji`.
  Played as Bardur, s11 gives different games.
- **Opponent.** Each game draws one from `--opponent-weights`. The default is the coach mix
  `champion_polybots=0.25, champion_polybots:sample=0.25, rush=0.175, snapshot=0.325`. `snapshot` is the league
  snapshot (`--league`, default allfeat 1M) and it samples. The opponent's tribe follows
  `evaluate_polybots.schedule`: Bardur against the champion, otherwise Imperius, Xin-xi and Oumaji, cycling with
  the seed.
- **Teacher mode.** For each game, with probability `--teacher-greedy-prob` (0.5) the teacher plays its argmax.
  Otherwise it samples from its distribution at `--temperature` (1).

### Seeds

Game `g` of worker `W` plays map seed `--seed-base + W * 100,000 + g`. The generator refuses any seed below
1,000,000 (`polybots_env.TRAINING_SEED_BASE`), and so refuses the evaluation seeds 1-100 and 5001-5100 and the
held-out seeds 20000-29999. Use one seed base per round, for example 3,000,000 for round 0 and 4,000,000 and up for
DAgger. The shard's `game` field is the map seed, so game ids stay unique across rounds.

`train.py` holds out games by a hash of their id (`stable_held_out`, about 5%) for this data, which it recognises
by `interface_env: checkpoint` in the shard meta. When a later round adds data, a game trained on in an earlier
round never becomes held out. kevinz data keeps its rng split.

### Shards

The shards use the format of `tools/kevinz_distill/generate.py` (`SHARD_FIELDS`), plus the per-position fields
`actor_value`, `opponent` and `teacher_top_prob`. `ShardWriter(extra_fields=...)` is opt-in and the kevinz shards
are unchanged. The meta records:
- the teacher's path, sha256, credit and network_arch;
- the environment version, which the generator asserts equals the teacher's sidecar version;
- the action catalog fingerprint;
- the mode, beta, opponent weights and codes, and the seeds.

Data lives under `runs/` and never goes in git.

## train.py flags for this data

All of these flags are opt-in. With the defaults, the kevinz recipe is unchanged.

Value target guard (this data only, `resolve_value_args`): the teacher value is in return units (about -50 to +90)
and outcomes are ±1, so `--value-mix` defaults to 1.0 here and any other value is refused; with a value loss
(`--value-coef` > 0) `--value-norm-from` is required (otherwise the MSE, ~10^2, swamps the policy CE of ~2). The
privileged critic's loss is standardised the same way.

Data checks (this data only): all shards must name the same `teacher_sha256`; the shards of one worker in one folder
must come from one generator run (`run_id` in the meta; stale shards of an earlier run are refused); a game id (map
seed) must come from one run only (catches reruns and overlapping seed ranges of two rounds). The generator refuses
an `--out` that already holds its worker's files unless `--overwrite`; `run_generate.sh` refuses a round folder
with shards unless `OVERWRITE=1` (which deletes them first). Seeds must fit int32 (the shards' `game` field).

Held-out split (this data only): a game is held out when the hash of its id falls in the 5% band, with no fallback,
so it is held out in every data set that contains it or in none. A small round can therefore contribute no
held-out positions: train.py warns (`held_out_missing`, also in X.train.json) when a role or opponent present in
training has none held out.

| flag | effect |
|---|---|
| `--network-arch NAME` | any name `make_agent` builds; an unknown name is refused there (no fixed list) |
| `--interface-env` | sets the interface checkpoint's wrapper settings (unit status, polybots extra, extra action families, `POLYVISION_COMBAT_MODE=1`) before building the network; automatic for this data |
| `--value-norm-from P` | value loss `MSE((v - target) / std)` with the PopArt mean/std in the privileged-critic file P (std floored at 1); use with `--value-mix 1.0` so the target is the teacher's privileged-critic value |
| `--copy-privileged-critic P` | with `--no-priv-critic`: copies P byte for byte as `X.cleanrl_model.privileged_critic.pt`; the sidecar says `privileged_critic_init: copied:<sha256>` |
| `--ema-decay F` | keeps an EMA of the weights, with warm-up decay `min(F, (1+t)/(10+t))`; at each checkpoint the EMA weights are written when their held-out KL is lower (`distillation.weights` says which; `distillation.held_out` holds the written weights' metrics, the raw ones under `raw`; the choice is made on the same held-out set, so those metrics read slightly optimistic) |
| `--feats-dtype float32` | keeps the legal-action features in float32 in memory (default float16 rounds them by up to ~5e-4) |

The loss calls the trainers' own interface, `get_action_and_value(..., selected_slot, return_distribution=True)`, so
it works for any architecture that implements it and `get_action_distribution` (checked when the network is
built: `check_agent_interface`). For the spatial ResNets this is exactly the arithmetic the loss used before
(`tools/tests/test_policy_distill.py` checks `torch.equal`). For this data the sidecar drops the teacher's own
training records (`resumed_from`, `training_async_update`, `training_legal_padding`) and credits the teacher named
in the data.

## Reproduce (Mac)

```
export PATH=/Users/devin/repos/polyAI/.runtime/jdk-11.0.32.1+1/Contents/Home/bin:$PATH
export KEVINZ_CHAMPION_WEIGHTS=$HOME/repos/kevinz-bot/src/weights/champion/final.npz   # never copy or commit
S11=...model_checkpoint_1500000.cleanrl_model     # default of run_generate.sh: tools/batched/record_traces.S11_DEFAULT
# round 0: 4 workers x 500 games (background; logs in runs/policy_distill/logs/gen_r0_w*.log)
tools/policy_distill/run_generate.sh r0 500 3000000
# fit (any --network-arch; spatial_transformer_kq once it exists)
.venv/bin/python tools/kevinz_distill/train.py --data runs/policy_distill/data/r0 --out runs/policy_distill/models/r0 \
  --interface $S11 --network-arch spatial_resnet_composed --epochs 4 --batch-size 256 --lr 5e-4 --weight-decay 1e-4 \
  --value-coef 0.25 --value-mix 1.0 --value-norm-from $S11.privileged_critic.pt --min-expressed 0.0 \
  --no-priv-critic --copy-privileged-critic $S11.privileged_critic.pt --ema-decay 0.999 --device mps --eval-every 0.5
# DAgger round 1: the student plays (sampled), s11 labels; then train on both rounds from r0
tools/policy_distill/run_generate.sh r1 150 4000000 --mode student --student runs/policy_distill/models/r0.cleanrl_model --student-sampled
.venv/bin/python tools/kevinz_distill/train.py --data runs/policy_distill/data/r0 runs/policy_distill/data/r1 \
  --out runs/policy_distill/models/r1 --init-from runs/policy_distill/models/r0.cleanrl_model --epochs 1.5 --lr 2e-4 ...
```

The student checkpoint loads everywhere a checkpoint does: the evaluator, the league, and `ppo.py` /
`ppo_batched.py --init-from`. Evaluate it with the coach protocol, which plays the learner as Oumaji:
`tools/evaluate_polybots.py --learner-tribe oumaji ...`.

## Measured (Mac, 2026-12-13, diagnostic)

- **Reproduction.** Played through the generator's recording seat, s11 (argmax, Oumaji) reproduces the reference
  evaluation's 12 rows (rush and champion, DEV seeds 1-3, both seats) with identical outcome and decision count.
  `tools/evaluate_polybots.py` on this branch reproduces them too. Played as Bardur (the evaluator's default
  tribe), the same 12 games all differ.
- **Throughput.** 4 workers × 60 games against the coach mix took 2 min 43 s. They recorded 25,356 positions, about
  106 per game, with 28.8 legal slots on average.
- **Labels.** The teacher's mean entropy is 1.47 nats, and its top slot carries 0.56 of the mass on average.
- **Smoke fit.** s11 distilled into a fresh `spatial_resnet_composed` for 374 steps (4 epochs at batch 256, 29 s on
  MPS). Held-out KL went from 1.26 to 0.47, held-out top-1 from 0.14 to 0.53, and the standardised value MSE from
  0.59 to 0.43. These figures come from far too little data to judge the method; they only show that the pipeline
  runs.
