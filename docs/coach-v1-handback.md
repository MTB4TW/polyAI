# Coach v1: hand-back to Kevin (Dec 4, 2026)

Reply to `FOR DEVIN'S CLAUDE.md`. All numbers are **polybots diagnostics, not canonical**: plain argmax, DEV 1-100 +
DEV-2 5001-5100, both seats, 400 games per opponent, paired game by game against your allfeat 1M (which reproduces
your 220d3ad1 numbers exactly: 18.75 / 27.0 / 97.0). Code: branch `claude/coach-v1` (off `exp/kevin-allfeat-f3`).

## The model to use

**W&B `polyai-stanford/polyAI/devin_coach_v1_modal_s11_1500k:v0`** (model sha256 `daa6bfaf...`, with its
`.action_interface.json` and privileged critic). Run `devin_coach_v1_modal_s11`, step 1,500,000 after 1M.

| | allfeat 1M | **s11 1.5M** |
|---|---|---|
| vs champion argmax | 18.75% | **26.8% (+8.0 +- 2.8)** |
| vs champion:sample | 27.0% | **38.8% (+11.8)** |
| vs rush | 97.0% | 96.5% |
| units lost after moving onto an exposed tile, per game vs champion | 8.91 | **5.79 (-35%)** |
| units lost per game vs champion | 18.6 | 13.9 |
| cities by turn 10 / levels by turn 15 | 2.50 / 3.80 | 2.32 / 3.44 (slightly lower) |
| Giants per game | 0.003 | 0.007 |
| **with f3** vs champion (DEV-2, 200 games) | 42.5% (your 1M + f3) | **46.0% (+3.5 +- 4.7)** |

Ship rule: passes "vs champion >= 1M" and "rush >= 95"; **misses the 50% exposure cut (35%)**. No save that kept
rush >= 95 reached 50%; this is the best balance. f3 flags were verified by replaying your 1M + f3 rows exactly. With
search it is at least as strong as your 1M + f3 (+3.5, within noise); a weaker candidate (noanchor_s6 1.25M) lost
6.5 points under f3, so search gains less on coached policies.

**Follow-up candidate:** W&B `devin_coach_v1_modal_s15_750k:v0` (sha256 `7825190d...`): s11 1.5M continued 750k steps
with the new `LEVEL_UP` reward. Paired vs s11 1.5M: champion +4.0 +- 2.8 (30.8%), :sample -3.2, rush 96.2, exposure
cut 42%, city levels by t15 3.80 vs 3.44 (+0.35 +- 0.23). None of it significant and no f3 run yet, so s11 1.5M ships.

## How to load it

Same interface as 1M (no contract bump; `real_game_bot.py` reads it from the sidecar): `POLYVISION_UNIT_STATUS=1`,
`POLYVISION_POLYBOTS_EXTRA=1`, `POLYVISION_COMBAT_RULES_OFF=city_wall_mask,unit2_backtrack,village_capture_freeze,
village_forced_moves,village_progress_moves` (the sorted order: the plan's order is refused by
`use_checkpoint_interface`), `POLYVISION_COMBAT_EXTRA_ACTIONS=BUILD_ROAD,DISBAND,BURN_FOREST,DESTROY,MAKE_VETERAN,
HEAL_OTHERS,CONVERT`, horizon 20.

## What was built (CHANGELOG 120-122)

- `tools/unit_safety.py`: view-only threat map (reach from `polybots_extra/threat.py`, the engine's damage formula:
  114/114 attack previews exact), lethal check, play-time filter (`basic` / `strict`).
- Opt-in rewards: `UNIT_EXPOSED`, `EXPOSED_LOSS`, `ORGANIZATION_FIRST`, `TRAIN_RIDER_TURNS`, and Devin's `LEVEL_UP`
  (per level a city reaches in a turn, times the level reached). Recipe `cluster/combat_coach_v1.env` (it also fixes
  `combat_cap_all.env` resetting HANGING_POPULATION / GIANT after the recipe).
- Evaluator metrics (`tools/coach_metrics.py`, on by default) and `--unit-safety`.
- `cluster/modal/`: Modal training app (engine v0.2.0 + both patches built in the image, public champion weights with
  a hash check, runs Volume; CPU or GPU per launch).

## What we learned (12 runs, ~45 saves graded)

- **The anchor KL to 1M (coef 1.0) froze behaviour**: every anchored run stayed equal to 1M through 1-2M steps. All the
  gains came from runs **without the anchor** (s11's recipe = `cluster/combat_coach_v1.env` + `COACH_ANCHOR=0`).
- No-anchor runs peak and then drift: s11 peaked around 1.5M (wins), later saves keep the exposure cut but drop rush to
  ~94%.
- Doubling the exposure weights (2.0 / 1.0) reaches a 64-71% cut but loses wins (ch ~14%, rush 85-89%). 1.5 / 0.75
  (s12 1.25M: ch 25.0, rush 95.8, cut 38%, units lost 11.9) is a similar trade-off to s11.
- **Don't turn on the play-time filter**: `strict` cuts exposed losses 62-69% but wins vs the champion fall to 6-8%,
  and total units lost don't change (the filter moves losses elsewhere and blocks winning moves); `basic` costs 3-5
  points.
- The opening is unchanged in every model: turn 1 move + train rider, Organization on turn 2, in 100% of games.
- `LEVEL_UP` (economy): continued from s11 1.5M as `devin_coach_v1_modal_s15` for ~1M steps; no change at 250k,
  then at 750k city levels by t15 back to 1M's 3.80 and the best plain win rate of the night (30.8%), not significant.

## Skipped, and why

- M6 observation fix, monuments, horizon 30: each changes what a checkpoint sees or can do (contract bump); not safe
  to start overnight.
- Human imitation: almost no data.
- Mixing champion argmax and :sample games in one run: `polybots_env` takes one champion spec per run.

## Practical notes

- GPU (L4) runs need `RECOMPUTE_TOL` >= 0.05 (learner/rollout logprob drift ~0.02 on CUDA crashed three runs at 0.02).
- `NUM_ENVS` must divide the batch sensibly (e.g. multiples of 4); otherwise a 1-sample minibatch gives NaN weights.
- Compute: Modal ~$25 of $30 (16-core CPU first, then L4 + 16 cores with 32 envs, ~230 steps/s); Azure ~$92 of $100.
