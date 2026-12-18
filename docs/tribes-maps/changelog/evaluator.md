### Polybots evaluator: 12-tribe sweep, interface from the sidecar (any size), other board sizes and N seats

`tools/evaluate_polybots.py` can now evaluate what the 12-tribe architecture trains. Everything new is opt-in. With the
default options, the schedule, every episode row (except its wall-clock duration), the summary and the pairing are
exactly what the evaluator gave before (checked against the pre-port module at 6272e6de).

- **12 tribes** (ported from `exp/kevin-allfeat-f3`, plus the uncommitted `LEARNER_TRIBES` edit in `polyAI-wt-f3`).
  `--learner-tribe` takes any of the 12 standard tribes (game ids 2, 4, 6-15, named from
  `environment_contract.GAME_TRIBE_NAMES`, e.g. `aimo`, `xinxi`). It also takes several tribes, or `all`, which runs
  the 12-tribe sweep in one folder; `summary.json` then adds `by_learner_tribe` (per tribe: games, win rate, per-opponent
  summary). Each tribe's games keep the indices a single-tribe run gives them, so sweep rows pair game by game with the
  36 single-tribe `tribesweep_*` folders. The special tribes (3, 5, 16, 17) are not offered.
- **Interface from the checkpoint's sidecar.** Tribe inputs, full game and N-player inputs were already set from the
  environment version (`polybots_env.use_checkpoint_interface`). Now `POLYVISION_ANY_SIZE` is set too:
  - an `+any_size_v1` checkpoint is encoded with `any_size.AnySizeEncoder`. P is the larger of `--size` and the
    sidecar's `any_size_padded_size`, and the context gives the any-size scalars the eval's seat count and map preset;
  - `checkpoint_settings` checks everything before the engine or JVM starts, and refuses a hand-set
    `POLYVISION_ANY_SIZE`, `POLYVISION_TRIBE_INPUTS`, `POLYVISION_N_PLAYERS` etc. that differs from the sidecar.
  `polybots_env.checkpoint_interface` itself is unchanged, so league snapshots and training behave as before; the
  CHANGELOG 184 known gap ("ANY_SIZE must be set by hand to evaluate") is closed for this evaluator only.
- **Other board sizes.** `--size N` (8 or 11-30) is for any-size checkpoints. An 11x11 checkpoint is refused off
  11x11, from its sidecar. Off 11x11 the per-turn decision cap follows the area (`any_size.decisions_per_turn`), as in
  training. `config.json` records `any_size` (padded size, the training mix and whether `--size` is in it).
- **N seats.** `--n-seats N` (2-4) plays N-seat games on the polybots engine:
  - the learner plays each of `--seats` (default: every seat), and the opponent spec plays every other seat, each seat
    with its own policy object;
  - opponent k's tribe is the (seed - 1 + k)-th entry of `--opponent-tribes` (k = 0 is the 1v1 opponent's tribe);
  - the game stops when the learner is eliminated (outcome `loss`);
  - rows add `n_seats`, `extra_opponent_tribes`, `placement` (`n_players.placements`: eliminated seats last, the
    winner first, survivors of a timeout share the places left), `placement_reward` (+1 first, -1 last),
    `eliminated_seats` and `learner_eliminated`;
  - summaries add mean placement, first- and last-place rates, mean placement reward and per-seat win rate/placement.
    `paired.json` adds the paired placement difference.
  The champion and kevinz bots are 1v1 only and are refused there. A checkpoint without N-player inputs may play N
  seats (it sees every other seat as "the enemy"); `config.json` records `n_player_inputs`.
- **Pairing.** `paired` keys games on opponent, seed, seat, map, learner tribe and seat count (`pair_key`; rows
  without the last two are Bardur 1v1 rows). `--baseline` refuses a folder whose `config.json` played another board
  size or seat count.

Flags: `--learner-tribe T [T ...] | all`, `--size N`, `--n-seats N`, `--seats` (now 1-4). There is no contract or
version change: the evaluator changes neither what a checkpoint sees nor what it does. Each checkpoint is encoded with
its own recorded interface, and a mismatch is refused.

Tests: `tools/tests/test_evaluate_polybots_tribes_sizes.py` covers the tribe table (equal to the f3 table), the sweep
schedule, sidecar settings and refusals, N-seat schedule/placement/summary/pairing on a duck-typed N-seat game, and
`FlagsOffBitIdenticalTest` (schedule, rows, summary, pairing and CLI defaults against the 6272e6de module, through
`git show`). The existing `test_evaluate_polybots.py` is unchanged and passes.

Smokes (polybots diagnostic, CPU, not canonical, run outside `outputs/evaluations/`):
- the 12-tribe main run's 400k checkpoint (`model_checkpoint_400625`, tribe inputs set from its sidecar) vs
  `champion_polybots`, dev seeds 5001-5004, seat 1: 0 wins in 4 games;
- a 2-tribe sweep (aimo, vengir) vs rush;
- 3-seat games vs rush and heuristic, with eliminations seen and placements written;
- random-weight any-size checkpoints made for the smoke (never a result) at 14x14, and with N-player inputs at 16x16
  with 3 seats, without hand-set env;
- the refusals (`POLYVISION_ANY_SIZE=0` on an any-size checkpoint, and `--size 14` on the 11x11 checkpoint).
