### Strategy-target z conditioning (stratz_v1)

AlphaStar-style strategy targets, built only from our own games (no human data). Everything is opt-in. With
`POLYVISION_STRATZ` unset, every stream, info dict, fingerprint file, update input and checkpoint is as before.

**What z is.** Each game gets a statistic z:
- the first 3 techs researched, in order;
- our roads (in territory), giants and cities when the learner's turn N starts. N comes from
  `POLYVISION_STRATZ_TURN`, which the env reads. Without it, the game's end counts are used.

**How z is sampled.** Each game draws its z when its first decision is taken, using the trainer's own RNG (the global
streams are untouched):
- with probability `POLYVISION_STRATZ_FREE_PROB` (0.25), the free z (all zeros);
- otherwise a uniform draw from a bank of games scored >= `POLYVISION_STRATZ_BANK_MIN_SCORE` (0.5).

**Where the bank comes from.** Games are read from:
- league fingerprint files (the default when a league role is set: `<root>/fingerprints/*.jsonl`; old rows are
  decoded from their fingerprint vector);
- hand-written bank rows (`{"techs": [...], "roads", "giants", "cities"}`);
- this run's own finished games (`<run>/stratz/games.jsonl`).

`POLYVISION_STRATZ_SOURCES` overrides the globs. The bank reloads every `POLYVISION_STRATZ_RELOAD` (10) rollouts.

**The vector (79 values).** `[active | 3 x 25 tech one-hots (league_roles.FP_TECHS) | roads/10 | giants/2 | cities/5]`.
A tech outside FP_TECHS (a raw id) has no column.

**The network.** `spatial_resnet_any+stratz_v1` (canonical order `spatial_resnet_any[+nseat_value]+stratz_v1+tribe_guess`)
adds a zero-initialised `Linear(79 -> 64, bias=False)`, `stratz_input`, to the scalar branch's first layer. ppo_ragged
appends z after each observation row in three places:
- rollout forwards (`StratZRowPolicy`);
- update inputs and bootstrap rows (`ragged_update_host`);
- `UpdateState.obs_shape`, which grows to match.

The env observation, `observation_dim` and the environment contract are unchanged. The agent recognises the z
columns by the observation width. So evaluators, the arena bot and league opponents, which feed the env observation
alone, play the free z, and that adds exactly 0. A `--teacher` anchor gets the rows without z
(`strategy_z.stripped_anchor`, which keeps its boost groups).

**Pseudo-reward.** `POLYVISION_STRATZ_COEF` (default 0: conditioning only) times match(game, z) is added to the
game's last learner row before GAE. It is paid only for an active z, and only when the game's score >=
`POLYVISION_STRATZ_GATE` (0.5: not lost), mirroring the novelty gate. match is in [0, 1]:
- 0.5 x (1 - Levenshtein(our first 3 techs, z's) / len(z's techs));
- plus 0.5 x the mean over roads / giants / cities of max(0, 1 - |diff| / tol), with tol = 5 / 2 / 3.

TensorBoard logs `stratz/games_paid`, `bonus_sum`, `match_mean` (over active-z games), `active_games` and
`bank_size`.

**Contract.** The arch suffix `+stratz_v1` (sidecar `strategy_z`: version, dim, coef, gate, free share, sources).
Code without this change rejects the checkpoint as an unknown `spatial_resnet_any` suffix rather than
mis-evaluating it. `--init-from` may add `+stratz_v1` (the z layer stays at zero, listed as fresh, so it joins
`--new-param-lr-mult`'s group) but never drop it.

**Env and league.**
- New info-only fields `league_fp_byturn_{roads,giants,cities,turn}` appear only with `POLYVISION_STRATZ_TURN > 0`
  and the league fingerprint on. They are written from `_fingerprint_action` / `_fingerprint_info`, which are not
  pinned SlotEnv oracle methods; the pins are unchanged.
- `league_roles.append_fingerprints` adds a `stratz` key only when those fields are present, so the file is
  byte-identical otherwise.

**Launcher.** `launch_league.py --stratz-coef C [--stratz-turn N]` (needs `--arch ...+stratz_v1`):
- every role gets `POLYVISION_STRATZ=1`, `POLYVISION_STRATZ_TURN=N` (default 10) and the fingerprint;
- main gets coef C and the 0.25 free share;
- the exploiters get coef 0 and free share 1, so they always play the free z, as AlphaStar's exploiters are not
  conditioned.

Without the flag the commands are unchanged.

**Checks.** `POLYVISION_STRATZ=1` and `+stratz_v1` must go together. It requires spatial_resnet_any, refuses
`--norm-obs`, and needs `POLYVISION_LEAGUE_FINGERPRINT=1` or a league role (for the tech order).

**Limits.**
- The privileged critic does not see z, so the critic estimates the value of a z-dependent reward without knowing
  z.
- No training run or evaluation has been made with it.

**Tests.** `tools/tests/test_strategy_z.py` (23) covers:
- warm-start equality bit for bit (atol 0) from `spatial_resnet_any+nseat_value` by `--init-from`, with no z, zero z,
  random z and a real z;
- with a trained z layer: no z or zero z still equals the plain network, a real z changes it, and the gradient
  reaches the z layer;
- any-size width detection at 11 and 16;
- the statistic, vector, Levenshtein, match and gate (a loss and the free z pay 0);
- the bank formats and score filter, and the fingerprint file byte-identical without the turn setting;
- the runtime (one z per game, free share, global RNGs untouched, update / bootstrap rows, prune, the reward on each
  game's last row, the slot skipped on mismatched counts);
- `ragged_update_host` gaining z only with the runtime (every other input equal);
- the env hooks recording only with the turn set;
- the trainer checks, the anchor strip and the launcher flags.

Existing suites give the same pass/fail set as the base commit 6272e6de: 17 related files, with the compiled Tribes
classes linked in; the one remaining failure, `test_league_snapshot_plays_the_opponent_seat`, also fails on the base.

**Smoke (CPU, diagnostic).** ppo_batched `--scheduler ragged`, 8 slots, 4 iterations, 4-turn games, from scratch,
seed 1000001:
- With `spatial_resnet_any+stratz_v1`, a 2-row hand bank and coef 1, it ran end to end with `recompute_max=0` on
  every update, which shows the rollout and the update fed the same z.
- 5-12 active-z games were paid per rollout, with mean match about 0.53. The bank grew from this run's own games.
- The sidecar carries `strategy_z`, `observation_dim` stays 22423, and `stratz_input` moved off zero.
- With the flags off, the same run on this branch and on 6272e6de gave bit-identical checkpoints, and sidecars equal
  except the wall-clock fields.
