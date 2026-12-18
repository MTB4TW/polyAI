### Review fixes: ML correctness of the tribes12 merge (factored scorer gradients, strategy-z bank, curriculum logging)

**What.** Three fixes from an adversarial review of everything merged after 6272e6de (CHANGELOG 197-220):

- `+factored_scorer` (212): in the PPO update the head scores only the selected action's source group with
  autograd, which gives `log_prob(selected)` its exact gradient and nothing more. The anchor KL (`--teacher
  checkpoint:`) and the kickstart cross-entropy take the whole distribution (`return_distribution=True`) and
  differentiate every slot's log p, so they silently lost the within-group terms of every other source group: their
  values were exact, their gradients biased. `SpatialAnyAgent.get_action_and_value` now takes the exact path (every
  slot scored with autograd) whenever the distribution is returned. Cost: with a teacher or anchor loss the
  factored head's training memory grows with K again, as the plain scorer's does.
- Strategy z (215): under `POLYVISION_STRATZ_TURN=N` a game's statistic holds its counts at turn N, but the bank also
  took end-of-game counts (fingerprint vectors of any league file, this run's games without by-turn fields), so
  many targets asked for end-of-game roads / cities at turn N: the count half of `match` was about 0 for them and the
  z input mixed two scales. `load_bank(..., by_turn=)` keeps only targets of the run's kind (turn N with the setting,
  the game's end without it; hand-written statistics either way), `append_games` records `by_turn`, and
  `StratZRuntime` reads the kind from `POLYVISION_STRATZ_TURN`.
- Size curriculum (213): `initial()` counted the first split in `slot_rollouts` and the trainer's `plan()` before
  the first rollout counted it again, so `size_curriculum/realised_share/*` included a period that was never played.
  Logging only.

**Flags.** None new; every fix is inside an opt-in path (`+factored_scorer` with `--teacher`, `POLYVISION_STRATZ=1`,
`POLYVISION_SIZE_CURRICULUM`). With those off nothing changes.

**Contract.** Unchanged: no checkpoint sees or does anything different (the first fix changes gradients only).

**Tests.** `test_netobs.FactoredScorerTest.test_whole_distribution_losses_get_exact_gradients` (fails before the fix),
`test_strategy_z.BankTests.test_bank_keeps_only_targets_of_the_runs_count_kind`,
`test_size_curriculum.SchedulerTest.test_realised_counts_are_the_rollouts_played`.
