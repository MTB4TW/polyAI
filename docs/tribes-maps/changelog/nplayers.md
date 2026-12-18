### Placement cross-entropy for the per-seat heads (`--seat-placement-coef`, arch suffix `+seat_rank`)
- **What.** The per-seat heads of `spatial_resnet_any` now get their own supervised target: the game's final ranking
  (vector-valued multiplayer AlphaZero, Petosa & Balch 2019). New `py_rl/cleanrl/cleanrl/seat_placement.py`.
  - `+nseat_value` (win head, one logit per seat): cross-entropy to the first-place marginal (one-hot on the winner;
    uniform over the seats tied for first, e.g. every survivor of a timeout).
  - New `+seat_rank` (ranking head, `seat_rank_head`, 4 seats x 4 places, softmax over places, last layer std 0.01):
    per present seat, cross-entropy to its final place; m seats tied at mean place q share places
    q-(m-1)/2 .. q+(m-1)/2 at 1/m each. With more than two seats the baseline becomes our seat's expected placement
    reward `sum_p P_0(p) r_n(p)` (exact for the linear placement reward; `2 p_0 - 1` ignored 2nd vs 3rd);
    two seats keep econ11's critic bit for bit. `seat_expected_rewards()` gives the whole vector value.
  - Labels: the env writes every seat's place by offset into the end info (`polybots_place_off0..3`, with
    `POLYVISION_N_PLAYERS=1`; info only). `ragged_update_host` gives each rollout row its own game's places (the k-th
    game-ending row of a slot takes that slot's k-th final info, earlier rows of the game too); rows of games still
    running at the rollout's end, padding rows and a slot whose counts disagree stay unlabelled (NaN) and are left out.
    A Monte-Carlo target: nothing is bootstrapped. Without the N-player keys a final info is read as a 2-seat game
    from `combat_outcome`.
  - The loss is added as `C * (CE_win + CE_rank)`, read right after the minibatch forward, skipped in the critic
    warm-up. Logged: `seat_placement/ce_win`, `ce_rank`, `win_acc`, `rank0_acc`, `brier_win0`, `exp_reward0_err`,
    `rows_labelled_frac` (the accuracies are trivially 1 when every seat ties, as in short timeout games).
- **Why.** The head learned only through the PPO value loss on V = 2p_0 - 1 (bounded, regressed onto returns in
  reward units) and not at all under `--privileged-critic` (REPORT §4.10 item 4).
- **Flags.** `--seat-placement-coef C` (default 0: off, nothing runs; ragged trainer only, ppo.py refuses it; needs
  `+nseat_value` and/or `+seat_rank`). `+seat_rank` is opt-in; it is built after every other parameter, so the rest
  of the network draws the same initial values as without it. `init_from`: may be added (fresh head), never dropped.
- **Contract.** `+seat_rank` is a network_arch suffix recorded in the sidecar (a checkpoint with it is rejected by a
  network without it). No environment-version change: the actor's observation is unchanged.
- **Scale caveat (unchanged).** Without the privileged critic, a seat-head baseline in [-1, 1] still regresses onto
  returns in reward units; use the privileged critic (usual) or `--norm-returns`.
- **Tests.** `tools/tests/test_nplayers_seat_heads.py`: labels and tie targets, row labelling (several games per
  slot, open game, mismatch), the ragged host's labels and padding, end-info places by offset, `+seat_rank`
  parameters equal to `+nseat_value`'s for the same seed and 2-seat values bit-identical, the expected-reward value,
  factory / init_from, coefficient 0 bit-identical with or without labels, coefficient > 0 trains the heads.
  Smoke (diagnostic): ragged CPU run, 3-4 seats, 4-turn games, 669 steps, privileged critic + all-opponent views +
  all-slot tribe guess: losses finite, 59-80% rows labelled per rollout.

### Seat heads trained under the privileged critic
- **What.** With `--privileged-critic`, the privileged critic's value replaces the policy's in GAE and the value loss,
  so the seat heads were neither used nor trained (REPORT §4.10 4b). The placement loss above does not go through the
  value loss: the heads train with any critic, and their predictions (win / ranking probabilities, expected placement
  reward) are logged. Under the privileged critic they remain auxiliary (representation learning + diagnostics); the
  baseline is the privileged critic, which now sees every opponent (below).
- **Flags / contract.** None beyond `--seat-placement-coef`.
- **Tests.** `SeatPlacementUpdateTest.test_privileged_critic_heads_frozen_without_and_trained_with_the_loss`: with a
  privileged critic the seat heads stay bit-identical at coefficient 0 and move at coefficient > 0.

### Opponent-tribe guess on every opponent slot (`--opponent-tribe-aux-all-slots`)
- **What.** The guess head already ran per slot (`last_tribe_guess_slot_logits`) but only slot 0 was trained. With the
  flag, slots 1.. join the balanced pre/post-contact cross-entropy: label = the slot's tribe one-hot in the privileged
  observation's N-player slots, present where the policy observation has the slot, met from that slot's met flag.
  Without `POLYVISION_ALL_OPPONENT_VIEWS=1` only met seats have labels (post-contact only); with it every seat's
  tribe is revealed in the privileged slots (below), so pre-contact guesses train too. Slot 0's feedback into the
  trunk is unchanged. New logs `tribe_guess/acc_slots12_{pre,post}contact`, `steps_slots12_*`; slot 0's existing
  logs are unchanged.
- **Flags.** `--opponent-tribe-aux-all-slots` (default off: the slot-0 loss exactly as before), needs
  `--opponent-tribe-aux-coef > 0` and the N-player observation.
- **Contract.** None (training-only loss).
- **Tests.** `TribeGuessAllSlotsTest`: off equals the slot-0 loss bit for bit (slot logits ignored), on labels the
  right slots and sends gradient to slots 1..; refused without the N-player layout. Smoke: slot 1-2 accuracies logged.

### Every opponent on the training side (`POLYVISION_ALL_OPPONENT_VIEWS=1`)
- **What.** The engine's `Batch.other_views()` returns only the seat after the mover, so with 3-4 seats the reward's
  per-side state and the privileged critic's merged view described one opponent (REPORT §4.10 item 1).
  - `EngineGame` keeps each seat's last fetched own view (only with the flag and more than two seats);
    `other_turn()` attaches `extra_views` (every live seat other than the mover and the next seat, in turn order) and
    `seat_tribes`. A further view is **live** from `Batch.seat_views` when the engine has it, else **stale** (the
    seat's view at its last decision), and a stale view is patched with the learner's current view on every tile the
    learner has explored (`patch_stale_view`; explored tiles stay visible in Polytopia).
  - `merge_views` merges each further view after the next seat's and sets `reveal_seat_tribes`;
    `n_players.observation_block` then names every opponent slot's tribe in the privileged observation (met flags
    untouched). Nothing here reaches the actor's observation.
  - Reward state (`_combat_states` → `combat_states_from_seat_views`): the enemy side (tribe 1) is every opponent:
    units, cities and territory of all, kills summed, best opponent score. One opponent view: exactly
    `combat_states_from_views`. No hashed oracle method (`slot_machine.ORACLE_SOURCE_SHA256`) was changed.
  - Engine: polybots-engine 0.2.0 has no call for an arbitrary seat's view and its installed package was not
    modified. `docs/tribes-maps/engine-seat-views.md` specifies `Batch.seat_views(seats)` and gives the Rust patch
    (`view::write` for any seat, the function `other_view` already uses; no rule change, untested without a Rust
    build); the Python side uses it automatically when present (`EngineGame._live_seat_view`,
    `engine_batch._CachedBatch.seat_views`).
- **Flags.** `POLYVISION_ALL_OPPONENT_VIEWS=1` (default off; needs `POLYVISION_N_PLAYERS=1`). Two-seat games are
  unchanged with it on (no extra views, nothing kept), except that the privileged observation's slot 0 names the
  opponent's tribe (the tribe block already did).
- **Contract.** The privileged critic's version gains `+all_opp_views_v1`; a critic saved with it is refused by a run
  without the flag (`check_all_opponent_views_source`); a one-opponent critic may warm-start an all-opponent run.
  The actor's observation and the environment version are unchanged. The reward change is training-only.
- **Known limits.** Stale views are stale on tiles the learner never explored; kills of one opponent on another count
  as enemy kills (as before with the next seat); hidden units the learner's view does not show on explored tiles are
  dropped from a patched view.
- **Tests.** `AllOpponentViewsPureTest` (flag requirements and critic suffix, merge_views unchanged without the new
  attributes and filling from every opponent, reward state with a stale patched view, kills summed, best score,
  reveal only with the attribute) and `AllOpponentViewsEngineTest` (engine_fast, dev seeds 3-6: 3- and 4-seat games
  carry further views never naming the mover or the next seat; flag off and 2 seats keep nothing).
