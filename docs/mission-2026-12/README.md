# Mission: strongest Oumaji agent on Tiny Drylands by 2026-12-03 20:28 UTC

This folder is the team's shared state. It lives outside git (`.git/info/exclude`), so every session can read and
write it by absolute path: `/Users/devin/repos/polyAI/mission/`. The coordinator commits a copy at the end.
After a context reset, read this file, `registry.jsonl` (the tail) and `leaderboard.md`, then carry on.

## Files

| File | Who writes | What |
|---|---|---|
| `README.md` | coordinator | mission, rules, benchmark, compute map |
| `registry.jsonl` | everyone (append one JSON line per event, never rewrite) | experiments, candidates, results, decisions |
| `leaderboard.md` | evaluator only | ranked agents on the fixed benchmark |
| `log.md` | coordinator (others may append a dated line) | research log: decisions and why |
| `compute.md` | infra | machines, IPs, owners, cost, status |
| `audit.md` | audit workflow | map of the current system |

Registry line: `{"ts": "<UTC ISO>", "id": "<owner>-<nn>", "owner": "<role>", "kind": "experiment|candidate|result|decision|note", "hypothesis": "...", "compute": "<machine>", "status": "planned|running|done|abandoned", "artifact": "<path on which machine>", "result": "<one line>", "eval": "<folder>"}`

## Team

| Role | Hypothesis it owns | Machine |
|---|---|---|
| coordinator (main session) | picks experiments, moves compute, integrates | Mac (1 process) |
| imitation | H1 dropped (champion as Oumaji weaker than B0). H5: champion value head or proposals inside the search. H6: learned belief model for the world sampler | `polyai-imit` |
| rl | H3: PPO with a beatable-but-strong curriculum (champion:sample, league, a little argmax champion) raises the win rate against the champion without regressing against rush | `polyai-rl2`, then `polyai-train` after its run ends (~01:00 UTC) |
| search | H2: a better fair search (sampled worlds: better sampler, cautious aggregation, more worlds, faster forks) adds 10+ points over the plain policy | Mac (5 processes) + `polyai-search` |
| value | H4: the search is limited by its value function; a better fog critic (more and more varied data, post-reply positions, maybe a bigger trunk) raises search strength | `polyai-value` |
| evaluator | owns the benchmark, leaderboard, Elo and loss analysis; grades every candidate independently | `polyai-eval` |
| infra | provisions and keeps every VM busy, profiles simulation speed | all VMs |

Researchers pursue their own hypothesis, not each other's. Hand results across through the registry, and message
the coordinator (main session) when blocked or when a result changes the plan. Keep messages short: the result first.

## Rules (on top of CLAUDE.md)

- **Benchmark seeds.** Development uses map seeds 1-50 (search agents) or 1-100 (plain policies), both seats.
  **Seeds 20000-29999 are the held-out final set: only the evaluator uses them, only for the final candidates.**
  Data collection uses seeds 30000-999999. Training uses 1,000,000 and up (the trainer's default).
- **DEV-2 replication seeds 5001-5200 (certified by the evaluator, 2026-12-03 ~04:20 UTC).** No training or
  data-collection set touches them. Checked: every seed range in `registry.jsonl`, `log.md` and all mission files;
  the seed field of every evaluation config on all 133 local branches and remotes, and every seed argument in their scripts;
  data file names (seed in the name) under `~` on all six VMs and in the Mac scratchpads; seeds stored inside the
  belief and expert-iteration data; the search-data launch commands. Used for training/data: fog critic
  `fog_critic_oumaji_s1` 101-600; shaped and v3 critics 101-600 + 30000-30499 (v3: + 30000-30049 search positions);
  search data / `searchimit_r1` / rl-00 init 1001-1360; champion-value probe 30000-30099; expert iteration
  30000-30629 (data files up to 37224); belief model 31000-39099 (held out 39000-39099); PPO 1,000,000+.
  So: **seeds 1-100 and 5001-5200 are clean for every agent; 101-600 are critic-training seeds (diagnostic only
  for any arm with a fog critic); 1001-1360 are search-data seeds.** Not recorded anywhere: world_sampler's
  capital prior "200 map seeds" (three coarse numbers; negligible). Use 5001-5100 as stage 1 and 5101-5200 as
  stage 2; nothing may train or collect on 5001-5200.
- **Label everything** "polybots diagnostic (not canonical)". Say ORACLE / PARTLY ORACLE whenever a search reads
  hidden state. The deliverable must be fair: it plays from our own view only.
- **Leakage.** The search's reply model is the champion network, the same weights as the `champion_polybots`
  opponent. A search agent's win rate against that opponent is inflated; judge search agents also on
  `champion_polybots:sample`, snapshots and rush.
- **kevinz917's weights and code** (Apache-2.0) stay on our own machines (Mac and our VMs): never commit or upload
  them, and credit their strength to them. Midjiwan game data stays on the Mac.
- **No credentials.** Never copy or type API keys, tokens or passwords (W&B login stays on `polyai-train` only).
  Move checkpoints with scp through the Mac.
- **Checkpoints are two files** (`X.cleanrl_model` + `.action_interface.json`, plus critic sidecars). Keep them together.
- **Git**: each session on its own branch; commit evaluation folders and code; do not push (the coordinator asks the user).
- **Compute**: run long jobs detached (tmux/nohup) and never in the foreground; kill unproductive runs early and
  record why. A VM with nothing to do is reported to infra and the coordinator at once.
- **SSH to the VMs** always with `ssh -o ConnectionAttempts=3 -o ConnectTimeout=15` (same for `scp`): internet login bots make
  sshd drop ~half of new connections (MaxStartups throttling); retries succeed. SSH is now restricted to the Mac (compute.md), so drops should stop.
- **Tokens are scarce**: no polling loops, no long explanations; wait on background jobs, report the numbers.

## Fixed benchmark (DEV)

`tools/evaluate_polybots.py --learner-tribe oumaji --map 1 --size 11 --max-turns 20 --policy argmax --seats 1 2`
(search agents: `tools/search_polybots.py` with the same settings), with `ENGINE_FAST_RULES=$PWD/local/polybots/rules.json`,
`KEVINZ_BOT_SRC=<their src>`, `OMP_NUM_THREADS=1`.

Opponents: `champion_polybots` (argmax), `champion_polybots:sample`, `rush`,
`snapshot:<oumaji_s1 final>` (B0). Paired with `--baseline` against B0 (and B1 for search agents) on the same games.

Primary score: mean win rate against `champion_polybots` and `champion_polybots:sample`. Guards: rush >= 95%,
win rate against B0 >= 50%.

Baselines:
- **B0** plain `oumaji_s1` final: `runs/PolybotsCombat-v0__polybots_az_cpu_oumaji_s1__1__1796109974/model_checkpoint_6832896.cleanrl_model`
  (Mac copy: `/private/tmp/claude-501/-Users-devin-repos-polyAI/6d63d41b-cb1f-42e3-b802-08315d1e116a/scratchpad/evalckpt/`).
  champion 7%, champion:sample 18%, rush 97-98%.
- **B1** B0 + fair search on sampled worlds, K=32, 4 worlds, champion reply model, fog critic: champion 13%
  (`polybots_diag_worlds4_reply_k32_vs_champion_20261202`, branch `claude/world-search-467a10`).
- Oracle references (not deployable): true-state forks K=32 29%, full oracle K=64 40%.

## Code

- Base branch for new work: `claude/world-search-467a10` (search on true and sampled worlds, fog critic,
  search-data writer, engine export/import patch in `tools/engine_patches/`).
- Trainer: `py_rl/cleanrl/cleanrl/ppo.py`; polybots env: `pol_env/Tribes/py/polybots_env.py`; cloud scripts:
  `cluster/cloud/` (bootstrap, launch, run_once, recipes); imitation trainer: `tools/kevinz_distill/train.py`;
  champion port: `tools/kevinz_bot/champion.py`.

## Session addresses (for SendMessage `to`)

| Role | Session id |
|---|---|
| coordinator (main) | `local_6d63d41b-cb1f-42e3-b802-08315d1e116a` |
| infra | `local_4550ed6a-a4ae-4d93-9235-24c09e148ca9` |
| rl | `local_fdca68b9-c495-4b10-8341-98f76db6048e` |
| imitation | `local_c2e1e2d9-ef96-4fdc-84df-609763b35e8a` |
| search | `local_5a7a45af-4794-43e6-ba7b-83cde8eb02fc` |
| value | `local_1b009696-67bb-48bf-ab77-09c0c7d9a591` |
| evaluator | `local_77761c22-ec3f-4b9b-82f2-e4ec556094c5` |

## Deliverable

**Safe deliverable (from 12:15 UTC Dec 3): timed f3 with fast paths**, tag `mission-safe-f3` = `1b4651d` (branch
`claude/mission-fastpaths`, local: search tip `2628ccd` + Kevin's bit-exact fast paths `eedb1bd` + value's bench;
search code includes the `91497dd` budget check). Same requirements as f2 below. Fair search, own view only.

```bash
PYTHONPATH=<patched engine_fast> KEVINZ_BOT_SRC=<their src> OMP_NUM_THREADS=1 \
POLYVISION_FAST_CHAMPION=1 POLYVISION_FAST_ENCODER=1 \
.venv/bin/python tools/search_champion_candidates.py \
    --model-path runs/PolybotsCombat-v0__polybots_az_cpu_oumaji_s1__1__1796109974/model_checkpoint_6832896.cleanrl_model \
    --learner-tribe oumaji --k 32 --worlds 4 --reply --reply-model champion \
    --terminal critic --replay-missing stop --replan-on decisions \
    --fog-critic fog_critic_oumaji_s1.pt --champion-value mix --two-ply \
    --turn-deadline 24 --max-replans 8 --cap-fallback plan \
    --opponents <opponents> --seeds <n> [--first-seed <s>] --seats 1 2 --map 1 --eval-id <id> --output-root <dir>
```

7 processes per 8-vCPU VM. `--turn-deadline 24` is the internal deadline for the external 30 s/turn limit, with a
pre-replan budget check (a replan starts only if the time left exceeds 1.2 x the game's slowest plan so far).
Diagnostics vs the argmax champion, seeds 1-100 both seats (200 games): 26.0%, 8.1 s/turn, slowest turn 23.0 s,
0 turns over 30 s (`polybots_diag_worlds4_f3_dl24budget_fastpaths_vs_champion_20261203`); without fast paths 27.5%;
untimed f3 29%. Smoke of the exact command: 0 deadline turns, slowest 17.8 s. Fallback: f2 below.

**Previous safe deliverable: f2**, tag `mission-safe-f2` = commit `35b4bc9` (branch `claude/world-search-467a10`, pushed; `search_champion_candidates.py` is on `claude/mission-imitation-154c17`, pushed). B0 on W&B: `polyai-stanford/polyAI/polybots_az_cpu_oumaji_s1_final:v0` (sha256 842b3493...; `polybots_az_cpu_oumaji_s1:v0` is the 6.45M checkpoint, not B0). It is a fair
search: it plays from our own view only. Requirements: the polybots-engine export/import patch
(`tools/engine_patches/README.md`), kevinz917's champion weights (local only), the fog critic
`fog_critic_oumaji_s1.pt` and B0.

```bash
PYTHONPATH=<patched engine_fast> KEVINZ_BOT_SRC=<their src> OMP_NUM_THREADS=1 \
.venv/bin/python tools/search_champion_candidates.py \
    --model-path runs/PolybotsCombat-v0__polybots_az_cpu_oumaji_s1__1__1796109974/model_checkpoint_6832896.cleanrl_model \
    --learner-tribe oumaji --k 32 --worlds 4 --reply --reply-model champion \
    --terminal critic --replay-missing stop --replan-on decisions \
    --fog-critic fog_critic_oumaji_s1.pt --champion-value mix \
    --opponents <opponents> --seeds <n> [--first-seed <s>] --seats 1 2 --map 1
```

DEV (seeds 1-50, both seats): champion 18%, champion:sample 29% (`polybots_diag_worlds4_f1_champvalue_mix_vs_*_20261202`).

## Resume notes (coordinator, updated 17:55 UTC Dec 3)

- **Phase 4** (deadline 02:30 UTC Dec 4): mission/plan-phase4.md. Safe deliverable f3 = tag `mission-safe-f3` (`1b4651d`, pushed with branch `claude/mission-fastpaths`; finals branch `claude/mission-eval-76a9dd` pushed).
- Tracks: H0 evaluator, H1 search, H2 value, H3 rl, S imitation (Kevin merge), infra. Freeze 23:15; finals 23:15-01:30; deallocate by 02:15.

## Resume notes (coordinator, updated 07:30 UTC Dec 3)

- **Safe deliverable:** f3 = f2 + `--two-ply` (search branch tip; flags in "Deliverable" above plus `--two-ply`).
  Confirmed: vs the argmax champion, DEV-2 23.5% vs f2 15.5% (+8.0 +-3.6); seeds 1-50 29%; sample DEV-2 39%;
  vs B0 74%; rush 100%. f2 (tag `mission-safe-f2`) is the fallback.
- **In flight:** #1 halving-deep vs the champion (polyai-train, search); fair deep K=32 (rl2); #2 macro candidates
  (Mac + x5, imitation); #3 loss replays (polyai-eval, evaluator) and two-ply teacher recording (imit, x4, x6, rl)
  -> macro-only fine-tune -> 200-game gate.
- **Decision rules:** adopt with >= +5 vs f3 vs the argmax champion at 100 games, the same sign on a second seed
  range, rush >= 95%, vs B0 >= f3 - 5. Freeze 16:30 UTC; finals 17:00-20:00 on all 12 VMs, held-out seeds
  20001-20100 (+ 20101-20200 if time), wall-clock `--turn-deadline` 30 s, violations counted.
- **Budget:** $100 total; ~$84 projected with 12 VMs. User asleep from ~07:30 UTC; act autonomously (plan-phase3.md).
