# Learning from human games, weighted by Elo

Status, 11 Dec 2026. **Built:** the replay tool (`tools/human_replay.py`, copied from the other branch) and a new
dataset and scoring tool (`tools/human_bc.py`, tested on synthetic data only). **Designed only:** the training
loss in `ppo.py`. No human-game shard exists on this machine yet, so there is no result of any kind here.

## Why imitation can help PPO here

PPO learns only from what its own rollouts try. Our combat policy plays a champion and itself, so a plan that
neither of them ever tries is never rewarded, and so never learned. Examples: a Giant rush, holding a city with a
unit parked on it, focus fire on one defender, taking a village before pushing on.
Strong humans do these things all the time. Each human move is a cheap hint: in this position, a good player
picked this action. A behaviour-cloning (BC) term pulls the policy towards those moves. PPO then judges them by
win rate. In effect BC is a smarter exploration prior, not a replacement for the reward.

**What it can fix**
- Habits that are plainly wrong and that a human never shows, such as the sideways shuffling and the failure to
  focus fire seen in `docs/human-games.md`.
- Openings, which are easy to imitate: they are short, similar from game to game, and every game has one.

**What it cannot fix**
- Plans longer than our observation can show. The policy sees less than the human did (no non-city buildings,
  no unit effects, no special tribes), so some human moves will look random to it.
- Mistakes humans make too. Weighting by Elo reduces that problem but does not remove it.
- Moves we cannot express: about 10% of human commands in the Kenzim data (roads, farms, mines and so on). They
  get no label.
- Anything else, if there is too little data. A few thousand positions can nudge a pretrained policy. They cannot
  teach it to play.

## Which human data exists, and its Elo

| Source | Where | Format | Elo per player | Usable tonight |
|---|---|---|---|---|
| Kevin's real games against the live bot | `~/.local/state/polyai-bot/states/` and `unreadable/` (private) | backend state bytes | **yes:** the opponent's rating from the bot's `games.jsonl` (`opponent_rating_before`) | the replay works; as of 4 Dec there were 0 labelled positions, see below |
| Play-page games (`tools/play_polybots.py`) | `outputs/human_games_polybots/` (not on this branch) | `human_game_polybots_v1` JSON | no (default 1500) | 1 game, and it only ended turns |
| Kenzim/polytopia-matches (12,567 games) | Devin's machine only, not here | `init.bin` + `cur.bin` command stack | **none documented** (`docs/human-games-dataset.md` lists no rating field) | no: no licence, unclear terms, and the replay needs polytopia-sim bindings (Rust) |
| Tribes `play_vs_agent` games | `runs/human_games/` | Tribes records | no | wrong engine (Tribes, not polybots) |

So the only source that has Elo and that our engine can replay is **real games from the live bot**. The human
there is always the bot's opponent, so the opponent's rating is the human's own rating. The Kenzim set is far
bigger (about 186k labelled positions at 11x11), but it has no rating, and its terms of use block it. If it is ever
cleared, a proxy for strength would be needed, for example the winner and the number of turns to a capital capture.

**The data bottleneck.** `tools/human_replay.py` can only replay forward from the first saved snapshot of a game.
On 4 Dec the real games had one snapshot each, taken after every human move, so they gave nothing. The bot must save
**every state it receives**, including the human-to-move states and the final one. The `real_game_bot.py` on this
branch saves only states it cannot read (`_save_unreadable`). Whether the live bot, which runs from another
checkout, now saves every state needs checking before any of this plan can produce data. At about 8 games a day and
100-150 labelled positions a game, expect about 1,000 positions a day.

## The plan

### 1. Replay into samples (built: `tools/human_replay.py`)

For each real game, replay forward on engine_fast from the earliest snapshot it can load. Each recorded command is
matched to the unique legal engine move whose `Batch.command` bytes are the same. Nature's commands are skipped.
Each later snapshot is checked against the replay, and a mismatch restarts from the next snapshot.

At each human-to-move position, encode the **human's own view**. The encoding is the policy's own:
`arena_bot.translate`, then the checkpoint's wrapper encoder, then the extra inputs with the human seat's own
memory. The sample is:

- `obs`: the observation vector;
- `ids`, `feats`: the legal action ids and feature rows (the legal-action mask is implicit: the list holds legal
  actions only);
- `teacher` / `chosen`: one-hot on the policy slot of the human's move;
- `elo`, `won`, `weight`, `game`, `source`, `cmd`.

Shards go to `runs/human_bc/<name>/` (git-ignored, mode 600).

**Mapping human moves to our action ids.** Engine move row → translated arena action `j` (`arena_index`) → the
policy slot whose global id maps back to `j`. This is the inverse of `PolicySeat._move`, so the label is exactly
the action the policy would have to output to play the human's move. Moves with no slot are applied but not
labelled, and counted by reason: `not_translated:<kind>`, `not_in_policy_actions:<kind>` and
`deferred_village_capture`. Games in which the human only ended turns are skipped.

Run it with **this branch's checkpoint**, so that the shard's environment version matches (the default `--model`
is the allfeat 1M one):

```bash
PYTHONPATH=/Users/kevinlai/engine-fast-patched KEVINZ_BOT_SRC=/Users/kevinlai/repos/kevinz-bot/src \
POLYVISION_ENGINE=polybots POLYVISION_UNIT_STATUS=1 POLYVISION_POLYBOTS_EXTRA=1 \
POLYVISION_COMBAT_RULES_OFF=city_wall_mask,unit2_backtrack,village_capture_freeze,village_forced_moves,village_progress_moves \
POLYVISION_COMBAT_EXTRA_ACTIONS=BUILD_ROAD,DISBAND,BURN_FOREST,DESTROY,MAKE_VETERAN,HEAL_OTHERS,CONVERT \
.venv/bin/python tools/human_replay.py --model runs/init/coach_s11_1500k/model_checkpoint_1500000.cleanrl_model \
    --out runs/human_bc/coach_s11
```

`tools/human_bc.py` refuses shards whose environment version differs from the checkpoint's. That catches a
missing interface flag above.

### 2. Elo weighting (built: `tools/human_bc.py --weighting`)

Weights are recomputed from `elo` and `won` at load time, so trying another scheme needs no rebuild. A player who
did not win is multiplied by `--loss-factor` (default 0.5). A loser's moves are still mostly sound, and dropping
them would halve a small dataset.

| Scheme | Formula | Spread | Comment |
|---|---|---|---|
| `sigmoid` (**default**) | `1 / (1 + exp(-(elo - 1200) / 200))` | 1200 → 0.5, 1600 → 0.88, 800 → 0.12 | bounded: weak players fade out, and strong players saturate, so no single game dominates |
| `elo_odds` | `clip(10 ** ((elo - 1500) / 400), 0.25, 4)` | 16x | the Elo win odds against a 1500 player; what `human_replay.py` stores as `weight` |
| `softmax` | `exp((elo - max) / T)`, mean 1, T = 200 | unbounded | depends on the dataset's top player; one strong game can take most of the weight |
| `replay` / `none` | stored weight / 1 | | |

**Why sigmoid by default.** With hundreds of games, not millions, what matters is the effective sample size
(`(Σw)² / Σw²`, which the tool prints). The Elo-odds and softmax schemes buy a little purity and cost a lot of
effective data. The sigmoid keeps every player above about 1400 at almost full weight and turns down weak
players. Weak players matter most to turn down here, because they are where the habits we do not want come from.
Center and scale are flags. Set the center near the 25th percentile of the opponents' ratings once there is data,
and soften the scheme if the effective size drops below about half the position count.

### 3. How to use it in training (designed, not built)

| Option | How | For | Against |
|---|---|---|---|
| A. BC pretrain of the actor | a few epochs of weighted cross-entropy from coach_s11, then PPO | simple; `tools/kevinz_distill/train.py` already does this for a teacher | a small, narrow dataset overwrites RL skill; the critic no longer matches the actor |
| **B. Auxiliary BC loss in PPO (recommended)** | `loss = ppo_loss + c(t) * bc_loss_torch(...)` on a minibatch of human positions at each update, with `c(t)` decaying linearly to 0 | PPO keeps optimising win rate; BC acts as a prior that fades; cheap (one extra forward pass on about 256 positions) | needs a hook in `ppo.py`'s update loop |
| C. KL to a BC policy | train a BC policy first, then add `β · KL(π ‖ π_BC)` on rollout states | regularises states the humans never reached | a BC policy fitted to a few thousand positions is weak, and an extra network costs compute; worth it only with Kenzim-scale data |

Proposed flags for B, all off by default: `--human-bc-data DIR` (unset: no change), `--human-bc-coef 0.0`,
`--human-bc-decay-steps`, `--human-bc-weighting sigmoid` and `--human-bc-batch 256`. Start with `coef` about 0.05
to 0.1, against a policy loss of order 0.01 to 0.1 and an entropy bonus of 0.01, decaying over the first 30-50% of
the run.
- The loss itself is `tools.human_bc.bc_loss_torch(logits, valid, teacher, weight)`: weighted cross-entropy over
  legal slots. Its logits come from `agent.get_action_and_value(..., return_distribution=True)`, as in
  `policy_logits`.
- Load the human shards once at startup with `load_shards` and train on the non-held-out games only.
- Any change to the training loop needs a CHANGELOG entry and a run-record field. It needs no contract bump,
  because what the checkpoint sees and does is unchanged.

### 4. How to evaluate

1. **Imitation, on held-out human games** (built). `tools/human_bc.py --data DIR --model CKPT` holds out 20% of
   games by game id. The split is stable: adding games never moves old ones to the other side. It reports, overall
   and per Elo bucket (<1000, 1000-1200, ..., ≥1800):
   - weighted BC loss;
   - top-1 agreement, weighted and unweighted;
   - top-3 agreement;
   - the top-1 rate of a uniform random policy, as the floor.

   First score coach_s11 as the baseline, then a run with the BC term. The thing to look for is agreement rising
   most in the strong buckets. If it rises evenly across buckets, the policy is copying generic habits, not strong
   play.
2. **Win rate, the only thing that counts** (CLAUDE.md: combat is judged by win rate). Paired games against the
   champion on dev seeds **1-100 and 5001-5200 only**, both seats, f3 on or off as the reference, compared with
   `tools/compare_evals.py`. Never use seeds 101-600, 1001-1360 or 20000-29999, which are held out. These are
   polybots diagnostics, not canonical results, and must be labelled so.
3. Behaviour checks from `docs/human-games.md`: focus fire, and riders staying on captured cities.

## Risks

- **Too little data** is the main risk. 0 labelled positions on 4 Dec. Worth trying at about 5,000 weighted
  positions (about 40 fully saved games); below that, expect noise.
- **Selection bias.** All real games are against our own bot, so the humans' moves are answers to its quirks.
- **Privacy and terms.** States hold the whole game and player names. Keep shards and reports under `runs/`, mode
  600; never commit or upload them. Kenzim data stays off this machine until its terms are cleared.
- **Encoding drift.** Shards encoded for one environment version are useless for another. Rebuild them whenever
  the interface changes (`human_bc.py` refuses a mismatch).
- **Label noise.** Moves that two slots stand for share their mass. Village captures that the wrapper defers to
  END_TURN get no label.
- **Over-imitation.** Too large or too slow a decay of `c(t)` would pull the policy towards average human play,
  which may be worse than its own. Watch the win rate, not the agreement.

## Effort

| Step | Effort | State |
|---|---|---|
| Bot saves every state | small, in the live bot's checkout | **to check** |
| Replay into shards | none | built (other branch, copied here) |
| Weighting, split and scoring (`tools/human_bc.py`) | none | built, 9 tests on synthetic data |
| First baseline: coach_s11 top-1 agreement by bucket | 10 minutes once shards exist | waiting for data |
| Auxiliary BC loss in `ppo.py` behind flags, with tests | about half a day | designed |
| One run B with BC on, then a paired win-rate evaluation | overnight, plus about 1 hour of evaluation | waiting for data |
| Kenzim route (Rust bindings, translator, terms) | several days, plus the legal question | blocked |
