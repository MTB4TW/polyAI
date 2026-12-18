### League pairing table: persisted, merged over shards, handed back to main with each exploiter snapshot

Before this, every shard process kept its own in-memory `PairingTable`. Nothing saved it, a restart lost it, and
main never learned at the matchup level where an exploiter had won (REPORT §A3 "Hand the pairing table back to main
with each snapshot ❌", Part 1b §4). Everything below is opt-in. With the variables unset, sampling is bit for bit
as before (golden draws recorded on 6272e6de are tested).

- `PairingTable` (`pol_env/Tribes/py/combat_selfplay.py`) gains `to_dict` / `from_dict` (JSON format
  `pairing_table_v1`), `merge`, `copy`, `opponent_view` (cell (b, a) holds cell (a, b)'s games with their score
  complement), and `rebase` with an optional `delta` table. `rebase` replaces the contents in place, because every
  slot league in a process holds the same object. Module helpers: `save_pairing_table` (temporary file then
  `os.replace`), `load_pairing_table` (returns None for a missing, unreadable or other-version file),
  `merge_pairing_tables`, and `pair_record_from_info`. The last one is the tracker's old `_add_pair` parsing, moved
  out unchanged so the hand-back reuses it.
- **Merged over shards and kept across restarts:** `POLYVISION_LEAGUE_PAIRING_SHARED=<file>`. The trainer's
  `LeagueStatsTracker.pairs` already sees every shard's finished games, so it is the merged table.
  `PairingPersistence` loads it at start: from the resumed checkpoint's `<model>.pairing.json` if there is one,
  otherwise from the shared file. It writes the shared file after every rollout and `<model>.pairing.json` beside
  every checkpoint. On the shard side, `PairingSync` checks the file every `POLYVISION_LEAGUE_PAIRING_RELOAD_EVERY`
  samples (default 20). When the file has changed, the shard's table becomes the file plus the shard's own games
  since its last rebase. A game finished between the trainer's write and the shard's reload is missing from that
  shard's view until the next write, never counted twice. `share_stats` shares one `PairingSync` per process.
- **Hand-back:** an exploiter keeps a per-cycle table of its games against main and writes it to
  `pool/<name>.cleanrl_model.pairing.json` (`kind: vs_main`) when it publishes. Its games against main are the
  `target` / `target_history` branches for the main exploiter, and opponents labelled `pool/main_<step>` or
  `main/latest` for the league exploiter (`league_roles.observe_handback` / `is_main_opponent`). The per-cycle table
  is saved in the resume bundle (`extras.league_pairing_handback`). Main's shards read the newest
  `POLYVISION_LEAGUE_PAIRING_HANDBACK_MAX` (4) files matching `POLYVISION_LEAGUE_PAIRING_HANDBACK` (globs separated
  by ':'), seen from main's side (`opponent_view`) and multiplied by `POLYVISION_LEAGUE_PAIRING_HANDBACK_WEIGHT`
  (0.5). The sampler adds them to each cell's own games and scores as pseudo-games. Example (tested): main has won
  every cell 10/10, but an exploiter beat it 40/40 at (Oumaji vs Bardur). That cell's smoothed rate drops from 0.92
  to 0.34, and it takes more than 90% of the draws. Main's own pool snapshots also get a pairing file
  (`kind: main`), as a record.
- In "weak" mode an unvisited cell already has weight 1, the maximum. A hand-back therefore only matters for cells
  main has played and won, which is the case it is meant for.
- Launcher: `--pairing-persist` sets `POLYVISION_LEAGUE_PAIRING_PERSIST=1` (`RoleConfig.pairing_persist`). Each
  role's table goes to `<root>/pairing/<role>.json`, and main gets the hand-back globs `pool/mexp_c*.pairing.json`
  and `pool/lexp_c*.pairing.json`.
- Limits: hand-back files never expire (main's own newer games in the cell outweigh them over time; `_MAX` caps
  how many are read). A league exploiter's games against an *old* main snapshot count as games against main. For
  N-player games, the complement `1 - placement score` is an approximation. A fresh start in an existing league
  root continues from that root's saved tables, by design.
- Contract: none. This changes which tribes are drawn, not what a checkpoint sees or does.
  `training_league_role.extensions` records the option in the sidecar (only when it is on).
- Tests: `tools/tests/test_league_extensions.py` (`PairingTableIOTests`, `PairingSyncTests`,
  `PairingPersistenceTests`, `DefaultsUnchangedTests`). CPU smoke (diagnostic): a league-exploiter run wrote the
  shared table and `pairing.json` files beside its checkpoints and its 3 pool snapshots, and a `--resume` loaded 24
  games from the checkpoint's file. A main run with a hand-back file present ran to the end.

### League pairing grouped by starting tech

`POLYVISION_LEAGUE_PAIRING_GROUPS=branch|start_tech` (launcher `--pairing-groups`). `PairingSampler(groups=...)`
first draws a cell of tribe *groups*, then a tribe uniformly inside each group. The group cell's games and scores
are summed over the allowed tribes in both groups, so a 5-game floor is reached sooner than on 256 single cells
(REPORT §A3 "Pairing grouped by starting tech ❌"). Extra seats in N-player games pick a group the same way, given
our group. The table itself stays per tribe, so saved tables do not depend on the grouping.

- `tribe_groups(mode)` takes the groups from our own tables in `polybots_extra/opponent.py` (`TRIBE_START_TECH`,
  `TECH_PARENT`; arena tech ids checked against the engine by `test_polybots_extra_opponent.py`), not from rules data.
  - `start_tech` groups tribes by their exact starting tech.
  - `branch` groups them by the root of that tech's branch: climbing {Ai-Mo, Vengir, Xin-xi}, organization
    {Imperius, Quetzali, Zebasi, Cymanti}, hunting {Bardur, Hoodrick}, riding {Oumaji, Yadakk}, fishing {Kickoo},
    none {Luxidoor}.
  - The special tribes' own starting techs (raw ids 45, 28, 30) stay raw ids and form their own groups.
  - That gives 9 groups over the 16 tribes (the "~8x8" of the plan) and 6 over the 12 standard tribes.
- Draws include `learner_group` / `opponent_group`. Without the variable, nothing changes.
- Contract: none. Tests: `TribeGroupTests`. The CPU smoke ran with `branch`.

### Exploiter reset also resets the critic

`POLYVISION_LEAGUE_RESET_CRITIC=1` (exploiters; launcher `--reset-critic`). Before, a reset took the whole network
from its source. For the main exploiter that source is main's latest weights, so the value head came from main,
which is fit to main's *shaped* return. The privileged critic kept its weights from the previous cycle. Only Adam's
state was cleared (REPORT §A3 "Exploiter reset also resets the critic ❌"). With the option on:

- the network's value heads (`critic.*`, `seat_value_head.*`; `league_roles.is_value_head_key`) come from the
  exploiter's own start weights (`league_reset_state.pt`) instead of from the reset source
  (`with_start_value_heads`; the actor still comes from main);
- the privileged critic is reloaded from `<run dir>/league_critic_reset_state.pt`, saved at the first start (so a
  `--resume` resets to the same critic), and the flat-critic guard's counter restarts;
- Adam's state is cleared for every parameter, as before.

So every cycle starts its critic the way cycle 0 did. The log line says how many value-head tensors were replaced.

- Contract: none (training only). Tests: `CriticResetTests`. CPU smoke (diagnostic): 3 resets, each "critic reset to
  the start (6 value-head tensors, privileged critic)".

### New-parameter LR window restarted per exploiter cycle

`POLYVISION_LEAGUE_NEW_PARAM_LR_PER_CYCLE=cycle|reset` (exploiters; launcher `--new-param-lr-per-cycle`). It needs
`--new-param-lr-updates` (`league_role_setup` refuses it otherwise). The group's window used to count global updates,
so it ran only in the first cycle (REPORT §A3, CHANGELOG 191).

- `param_groups.restart_window(optimizer, update_index)` stores the window's start as a group key, `lr_mult_start`.
  `set_learning_rate` counts the window from that key. A group key travels with `optimizer.state_dict()`, so a
  resumed run keeps it. Without the key the window starts at update 0, exactly as before (tested).
- `role_step` restarts the window at the next update: at every new cycle with `cycle`, or only after a reset with
  `reset`.
- Caveat (REPORT §8): mult 3 gave approx_kl 1.1 on the first update. After a main-exploiter reset the "new"
  parameters are main's trained weights, not zeros, so use mult ≤ 1 here as well.
- Contract: none. Tests: `NewParamWindowTests`.

### Population diversity over the fingerprint archive (league/diversity/*)

`POLYVISION_LEAGUE_DIVERSITY_EVERY=N` (rollouts; launcher `--diversity-every N` sets it on main) logs a population
diversity measure to TensorBoard. `POLYVISION_LEAGUE_DIVERSITY_BANDWIDTH` sets the RBF length scale (default 1.0).
`league_roles.diversity_metrics` / `league_diversity` read every `<root>/fingerprints/*.jsonl` (one league member per
file: main, mexp_c0, lexp_c1, …; the newest 500 games of each). They standardise all the games together, in the
novelty archive's space (per-feature z-score, std floored at 1, divided by √D), and take each member's mean
fingerprint as its embedding. Following DvD (Parker-Holder et al. 2020), they log:

- `population_logdet`: log det of the RBF kernel exp(−d²/2l²) over the member embeddings. It is ≤ 0: 0 means the
  members are mutually far apart, very negative means near-duplicates. Needs ≥ 2 members.
- `population_mean_distance`.
- `games_logdet_per_game` and `games_mean_distance`: the same over up to 256 games (a fixed-seed sample), with the
  log det divided by the number of games. It is comparable only at a fixed sample size, i.e. once the archive holds
  256 games or more.
- `games`, `population_members`.

Offline: `tools/batched/league_diversity.py <root>` prints the same values as JSON, labelled diagnostic.

- In the smoke, RMS distances between members were about 0.1 to 0.4. At l = 1 the kernel is then close to all ones,
  so try `BANDWIDTH` 0.1 to 0.3 before reading much into the absolute level. The trend over time is what to watch.
- Contract: none (logging only). Tests: `DiversityTests`. CPU smoke (diagnostic): `population_logdet` −4.7 → −9.6 as
  members accumulated over 3 exploiter cycles.
