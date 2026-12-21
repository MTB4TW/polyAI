# League stage 2: restarting allfeat_v1's main

Stage 2 restarts the allfeat_v1 league (CHANGELOG 223) as a **new league**. Every role starts from the newest stage-1
main checkpoint. The restart uses a sharper PFSP, timeout = loss, a shaping fade, and a teacher that fades but never
reaches zero. Nothing here has been run yet: the command is a plan, and the risks below are untested.

## Command

Run it from the repo root. Leave `PYTHONPATH`, `KEVINZ_BOT_SRC` and `KEVINZ_CHAMPION_WEIGHTS` set as they were for
stage 1 (see the `launch_league.py` docstring). Fill in the placeholders before you run it:

- `REPO`: the absolute path of the checkout that holds `runs/` (the ancestor must be an absolute path).
- `STEP`: the newest `main_<step>.cleanrl_model` in `runs/league/allfeat_v1/pool/`. Its `.action_interface.json`
  sidecar must sit beside it; the launcher refuses a checkpoint without one.
- The `STAGE-1` flags: copy them from the stage-1 launch (`runs/allfeat_launch.sh`, or the `[main] ARGV` / `ENV+`
  lines at the top of `runs/league/allfeat_v1/logs/main.log`). They are the arch, the sizes and size curriculum,
  `--tribe-inputs`, the stratz flags, the shapes and tribes, and every other `--set-env` of stage 1
  (`POLYVISION_GAME_TURNS`, `POLYVISION_SCALE_EPISODE_CAPS`, `POLYVISION_WANDB_LIVE`, ...). The init checkpoint's
  interface must match them exactly, or `--init-from` refuses it.

```bash
REPO=/abs/path/to/polyAI        # the checkout whose runs/ holds the league
STEP=<newest step>              # runs/league/allfeat_v1/pool/main_${STEP}.cleanrl_model
.venv/bin/python tools/batched/launch_league.py \
  --name allfeat_v1_s2 \
  --init "$REPO/runs/league/allfeat_v1/pool/main_${STEP}.cleanrl_model" \
  --steps 3000000 \
  --seats 2 \
  --main-teacher --main-teacher-decay-frac 0.5 --main-teacher-floor 0.1 \
  --pfsp-persist \
  --set-env POLYVISION_COMBAT_LEAGUE_PFSP_POWER=4 \
  --set-env POLYVISION_COMBAT_LEAGUE_ANCESTOR="$REPO/runs/allfeat_anchor/econ11_any_step0.cleanrl_model" \
  --set-env POLYVISION_COMBAT_REWARD_TIMEOUT_AS_LOSS=1 \
  --set-env POLYVISION_COMBAT_LEAGUE_MIX_MAX_SELF=8 \
  STAGE-1 flags: --arch ... --sizes ... --size-curriculum ... --tribe-inputs --stratz-coef ... \
                 --shape ... --exploiter-shape ... --learner-tribes ... --set-env ... (each one from stage 1) \
  --elo-v2 --elo-window-steps 200000 \
  --dry-run \
  -- --shaping-scale-schedule "0:1.0,0.3:1.0,0.7:0.4,1.0:0.25"
```

The two `STAGE-1 flags:` lines are placeholders. Replace them with real flags before running. Run the command with `--dry-run` first and check every role's `ARGV` / `ENV+` line. Then drop
`--dry-run` to start the league.

## The knobs

| Setting | Where | Effect |
|---|---|---|
| `--name allfeat_v1_s2` | launcher | A new league folder, `runs/league/allfeat_v1_s2`, with its own pool. |
| `--init .../main_<step>` | launcher | Warm start for every role. It is also the first pool member and the teacher (`--main-teacher`). |
| `--seats 2` | launcher | Sets `POLYVISION_N_PLAYERS=1` with only 2-seat games. The n-players observation stays on, so the interface still matches the stage-1 checkpoint. Dropping `--seats` would change the contract. |
| `POLYVISION_COMBAT_LEAGUE_PFSP_POWER=4` | `--set-env` | PFSP weight (1 - win rate)^4 (default 2). Leans harder on the opponents main loses to. |
| `POLYVISION_COMBAT_LEAGUE_ANCESTOR=<abs>` | `--set-env` | Under `--sizes` the launcher drops the ancestor, but `--set-env` is applied last, so this puts it back: the any-arch econ11 copy (function-identical to econ11). |
| `POLYVISION_COMBAT_REWARD_TIMEOUT_AS_LOSS=1` | `--set-env` (CHANGELOG 227) | A timeout pays the loss weight: -15 instead of the coach reward's -10. `POLYVISION_COMBAT_REWARD_TIMEOUT=-15` alone is refused (`loss < timeout < win`). |
| `--shaping-scale-schedule "0:1.0,0.3:1.0,0.7:0.4,1.0:0.25"` | after `--` (every role) | Full shaping for the first 30%, then a linear fade to 0.4 at 70% and to 0.25 at the end. The exploiters' shaping is already 0, so in practice it acts on main only. |
| `--main-teacher --main-teacher-decay-frac 0.5 --main-teacher-floor 0.1` | launcher (CHANGELOG 227) | Main's anchor-KL to the init: coef 1.0 decays linearly over the first half, then holds at 0.1 (`ppo_batched --teacher-floor`). |
| `--pfsp-persist` | launcher (CHANGELOG 225) | The PFSP table survives the resume loop's restarts. |
| `POLYVISION_COMBAT_LEAGUE_MIX_MAX_SELF=8` | `--set-env` (CHANGELOG 225) | Caps main's own snapshots in the PFSP pool: the newest 8, then ages 16, 32, ..., then the oldest. |
| CHANGELOG 224, 226 | automatic | 224: refused starts are recovered (no flag). 226: a `--resume` continues the size curriculum (no flag). |
| `--elo-v2 --elo-window-steps 200000` | launcher (CHANGELOG 228) | Every role's training Elo also scores games against rated pool snapshots, not only the champion (about 1% of games), so `elo/estimate` moves every few rollouts. Each role writes `pool/<snapshot>.elo.json` (its `elo/estimate` then) when it publishes; the champion at 1000 stays the scale. Games older than 200k steps leave the window. Adds `elo/ci95_low` / `_high`, `elo/{win,timeout,loss}_rate_champion_polybots`, `elo/estimate_fixed_only` (the old champion-only estimate), `elo/games_snapshots`, `elo/window_oldest_step` and `elo_split/*` (size, seat, Oumaji). The main exploiter, which never plays the champion, gets an estimate from main's snapshots. Sets `POLYVISION_ELO_SNAPSHOT_ANCHORS=1`, `POLYVISION_ELO_WINDOW_STEPS=200000`, `POLYVISION_ELO_DETAIL=1`; also `elo/per_hour` (Elo change per wall hour over the last 2 hours, `POLYVISION_ELO_RATE_HOURS=2`, CHANGELOG 229). |

How it reaches the env workers: `launch_league.role_command` applies each `--set-env` to every role's environment,
last. The role process is started with that environment, and its shard processes inherit it. Every combat reward
path then reads it through `TribesGymWrapper._load_combat_reward_weights` (`tools/tests/test_league_extensions.py`
`LauncherStage2KnobsTest`).

## Untested risks

- **`--seats 2` with a `+seat_rank` arch.** With only 2-seat games, the reward pays plain win / loss / timeout and
  never the placement reward. The `+seat_rank` head and `--seat-placement-coef` (if stage 1 used them) then train on
  2-seat results only. Nothing checks that the head stays sensible for 3 or 4 seats. A later return to `--seats
  2:3,3,4` should be treated as a new curriculum step, not as a continuation. In games of more than 2 seats,
  timeout = loss also adds the loss weight on top of the placement reward. That is harsher than intended, which is
  one more reason to keep stage 2 at 2 seats.
- **Timeout = loss for every role.** `--set-env` has no per-role form, so the exploiters' outcome-only reward also
  scores a timeout as a loss. That is probably what we want: exploiters should win, not stall.
- **The stage-1 pool is not carried over.** The new league starts with only the init (plus the ancestor, the
  champion and the scripted bot). Stage-1 snapshots are reachable only if `POLYVISION_COMBAT_LEAGUE_GLOB` is extended
  by hand. Under `--sizes` the launcher sets it to the new pool only.
- **The teacher is the stage-1 main.** A floor of 0.1 keeps main near its starting point for the whole run. If the
  win rate stalls, a lower floor or a shorter decay is the first thing to try.
- **Shaping schedule with the size curriculum.** A shard resized by the curriculum used to fall back to full shaping
  until the scale changed again. This is fixed in CHANGELOG 227, but no real league run has shown it working yet.
- **Ancestor interface.** `econ11_any_step0` must pass the any-size interface check at every size in the mix. It did
  in stage 1, but it has not been re-checked with `--seats 2`.
