"""The per-slot state machine on one shared engine Batch (batched-pipeline plan, milestone M2).

Every slot of an `EngineBatch` runs one game of the **legacy** `PolybotsCombatEnv` logic. The legacy env plays one
engine decision at a time (`EngineGame.play` steps its own 1-slot Batch); here each slot's step is a resumable
coroutine that *yields* every engine decision it wants to play, and the machine plays the pending decisions of all
slots with one `EngineBatch.step(rows)` (SKIP for slots that wait). Between yields each slot runs the legacy code
unchanged (all kernels are "legacy": translate + polybots_extra + the Tribes wrapper's encoder, merge_views +
array, `CombatReward`, `PolicySeat`, `rush_move`, the champion's `move_game`), so a slot's game, observations,
rewards and infos are exactly those of a legacy env with the same seed and actions (gate L1).

How a slot maps onto the legacy env
- `SlotEnv` *is* a `PolybotsCombatEnv` (subclass, built with the oracle's own `__init__`): `_observe`, `_info`,
  `_end_info`, `_combat_states`, `_outcome`, the reward object, the league, the champion seat and the snapshot
  `PolicySeat` are the oracle's. Only `reset`, `_start_game`, `step` and `_play_opponent` are re-expressed as
  generators (`reset_gen`, `step_gen`, ...), line for line, with every `self.game.play(i)` replaced by
  `yield from self._play(i)`. No oracle file is edited. One module global is swapped for the duration of a
  slot's `__init__` (`polybots_env.make_kevinz_seat`, to share one champion parameter load; see make_slot_env),
  under a lock and restored afterwards. `ORACLE_SOURCE_SHA256` pins the source of the four re-expressed methods:
  if the oracle changes, the pin test fails (the recorded L1 traces alone would not notice), and SlotEnv must
  be re-derived and the traces re-recorded.
- `self.game` is a `MachineGame`: `EngineGame` on slot i of the shared batch (`engine_batch.SlotGame`), with
  `play` split into `begin_play` (checks, kills from the attack preview) and `finish_play` (the applied check,
  turns ended, decisions, unit-id carry) around the batched step.
- Opponent decisions: rush per slot (legacy, its own `default_rng(map_seed)`); champion `move_game` per slot
  (`champion_mode="exact"`, the parity mode) or a "decide" request batched across slots (`opponents/
  champion_slots.py`, M2 step 3); snapshot `PolicySeat.move` per slot with a batch-1 forward (`snapshot_mode=
  "batch1"`, parity) or a "decide" request grouped by snapshot (`opponents/snapshot_pool.py`).

The coroutine protocol (what a slot yields to the machine)
  ("play", row)                 an engine move-row index of this slot; the machine sends back APPLIED (int)
  ("decide", kind, payload)     an opponent decision the machine answers in a batch; it sends back the row

`SlotMachine.run({slot: generator})` drives generators until each returns, one batched engine step per round:
every round first answers all "decide" requests (grouped by kind), then plays all "play" requests at once.

Slot state as structure-of-arrays (`slot_state.SlotState`) mirrors the per-slot counters (phase, learner seat,
decisions, per-turn counters with the E8 semantics, turns ended, kills, episode) after every round, for routing,
logging and the later array kernels; the legacy objects remain the source of truth in M2.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Callable, Dict, Generator, Iterable, List, Optional, Tuple

import numpy as np

from pol_env.Tribes.py.batched import engine_batch as EB
from pol_env.Tribes.py.batched import slot_state as SS

Request = Tuple[Any, ...]
SlotGen = Generator[Request, Any, Any]

_CLASSES: Dict[str, type] = {}

# sha256 of inspect.getsource(PolybotsCombatEnv.<method>) for the methods SlotEnv re-expresses as generators.
# Pinned against the oracle the L1 traces were recorded from; test_batched_slot_machine.py checks it.
ORACLE_SOURCE_SHA256: Dict[str, str] = {
    "reset": "84dd1b9aeb2aeb16d4a81fe620bd99d6ab87228708571a0003f5d4563db41335",  # CHANGELOG 161 (league mix)
    # + 224 (a refused start warns once per reason via _note_refused_start, mirrored in SlotEnv.reset_gen)
    # CHANGELOG 186 (seat hooks, learner out) + 190 (league pairing, fingerprints) + 191 (pairing picks the seat
    # count) + 205 (per-game engine action limit, mirrored in SlotEnv): every addition is off by default (unchanged
    # streams)
    "_start_game": "031cac8be69f270e60bd87670b44fe80289036610ae32a634531289d8169e728",
    "step": "87c85e40f4538684c31224e3fe073e7e07dca6ae406f8f2961eb2118782f4d4c",
    # CHANGELOG 186: per seat; 208: turn_limit (= max_turns unless POLYVISION_GAME_TURNS), mirrored in SlotEnv
    "_play_opponent": "a64520bd3b2dfce88766c509030af6bc3caf3d4151deb6368e5bb18c05c9f6f0",
    # re-expressed by the kernel wiring (SlotEnv._observe_gen, SlotEnv._info; batched/wiring.py)
    "_observe": "a06882950cbc593ff793e0de078e45d99789d86930a0f2613752b7187714d9f6",  # CHANGELOG 182: game_tribes
    "_info": "ae7e254d092798e10d6f355aeffeee87515cf80ae52cab18c54c36de0e6341e1",  # CHANGELOG 182: revealOpponentTribe
}
ORACLE_METHODS = ("reset", "_start_game", "step", "_play_opponent", "_observe", "_info")


def oracle_source_hashes() -> Dict[str, str]:
    """The current sha256 of each re-expressed oracle method's source (compare with ORACLE_SOURCE_SHA256)."""
    import hashlib
    import inspect

    cls = _pe().PolybotsCombatEnv
    return {m: hashlib.sha256(inspect.getsource(getattr(cls, m)).encode()).hexdigest() for m in ORACLE_METHODS}


def _pe():
    from pol_env.Tribes.py import polybots_env as pe
    return pe


# --- the game adapter -----------------------------------------------------------------------------------------------

def machine_game_class():
    """MachineGame: EngineGame on one slot of an EngineBatch with `play` split around the batched step."""
    if "game" not in _CLASSES:
        pe = _pe()
        ab = pe.ab
        base = EB._slot_game_class()

        class MachineGame(base):
            def begin_play(self, index: int):
                """EngineGame.play up to the engine step: the same checks and the kill count from the preview."""
                t = self.turn()
                if not 0 <= int(index) < len(t.moves):
                    raise RuntimeError(f"move {index} is not among the {len(t.moves)} legal moves")
                mover = self.mover()
                kind = pe.move_kind(t, index)
                if kind == "Attack" and len(t.previews) > index and int(t.previews[index][3]) & pe.PREVIEW_KILLS:
                    self.kills[mover] = self.kills.get(mover, 0) + 1
                return (t, mover, kind, int(index))

            def finish_play(self, pre, applied) -> str:
                """EngineGame.play after the engine step (the same bookkeeping, in the same order)."""
                t, mover, kind, index = pre
                if int(applied) != pe.APPLIED_TAKEN:
                    raise RuntimeError(f"engine rejected move {index} ({kind}) of {len(t.moves)}")
                if kind == "EndTurn":
                    self.turns_ended[mover] = self.turns_ended.get(mover, 0) + 1
                self.decisions += 1
                self._turn = self._other = None
                src, dst = int(t.moves[index][1]), int(t.moves[index][2])
                if kind == "Move" and src >= 0 and dst >= 0:
                    self._carry_id(src, dst)
                elif kind == "Attack" and src >= 0 and dst >= 0 and self.playing() and self.mover() == mover:
                    p = ab.planes(self.turn())  # did the attacker step into the target's tile?
                    sx, sy, dx, dy = src % self.size, src // self.size, dst % self.size, dst // self.size
                    if int(p["unit_owner"][dx, dy]) == mover and int(p["unit_owner"][sx, sy]) != mover:
                        self._carry_id(src, dst)
                if kind == "EndTurn" and len(self.seats) > 2:
                    self.note_turn_passed(mover)  # N players (CHANGELOG 186)
                return kind

            def play(self, index: int) -> str:  # pragma: no cover - only if legacy code plays outside the machine
                raise RuntimeError("MachineGame.play: slot games play through the machine (yield ('play', row))")

        _CLASSES["game"] = MachineGame
    return _CLASSES["game"]


def MachineGame(eb: EB.EngineBatch, slot: int):
    game = machine_game_class()(eb.proxy, eb.ef, slot)
    game.engine_batch = eb
    return game


# --- the per-slot env ------------------------------------------------------------------------------------------------

def slot_env_class():
    """SlotEnv: PolybotsCombatEnv whose reset/step are coroutines over a shared EngineBatch (built lazily, so this
    module imports without the legacy env)."""
    if "env" not in _CLASSES:
        pe = _pe()

        class SlotEnv(pe.PolybotsCombatEnv):
            """One slot. Build with `make_slot_env`; drive `reset_gen` / `step_gen` through `SlotMachine.run`."""

            # set by make_slot_env
            slot: int = 0
            machine_modes: Dict[str, str] = {}
            observe_hook: Optional[Callable] = None  # tests (fault injection); called after every _observe
            observer_on: bool = False                # kernel wiring (batched/wiring.py): observations batched
            move_log: Optional[list] = None          # tests: (seat, row, source) of every engine decision

            # -- engine moves --------------------------------------------------------------------------------------
            def _play(self, index, source: str = ""):
                pre = self.game.begin_play(int(index))
                applied = yield ("play", int(index))
                kind = self.game.finish_play(pre, applied)
                if self.move_log is not None:
                    self.move_log.append((int(pre[1]), int(index), source))
                return kind

            # -- observation (the oracle's, plus a test hook) -------------------------------------------------------
            def _observe(self):
                super()._observe()
                if self.observe_hook is not None:
                    self.observe_hook(self)

            def _observe_gen(self):
                """`_observe`. With kernel wiring on (`observer_on`, batched/wiring.py) the translate + extras +
                encode of this observation point is answered by the machine's ObservePipeline over every waiting
                slot (yield ("observe", ObsRequest)); the fields set are the oracle `_observe`'s, in its order."""
                if not self.observer_on:
                    self._observe()
                    return
                from pol_env.Tribes.py.batched.wiring import ObsRequest
                turns = self.game.turns_ended[self.learner_seat]
                turn = self.game.turn()
                tr, enc, priv = yield ("observe", ObsRequest(turn, int(turns), self.encoder, self._pbx_memory,
                                                             self.game, bool(self.privileged_obs),
                                                             game_tribes=self.game.tribe_pair(self.learner_seat)))
                if getattr(self.encoder, "is_any_size", False):
                    # POLYVISION_ANY_SIZE=1 (CHANGELOG 184): the pipeline encodes this size's wrapper format; the any-size
                    # finish (padding, mask plane, size scalars, integer legal columns) is the legacy encoder's own.
                    # The privileged vector's size scalars are read from the learner's obs (its own tribe's totals).
                    enc = self.encoder.finish(tr.obs, enc, int(turns))
                    if priv is not None:
                        priv = self.encoder.finish_vec(priv, tr.obs, int(turns))
                self._turn = turn
                self._tr = tr
                for k, v in self._tr.unmapped.items():
                    self.unmapped[k] = self.unmapped.get(k, 0) + v
                self._enc = enc
                self._obs_vec = self._enc.vec
                if self._first_contact < 0 and any(u["tribeId"] == 1 for u in self._tr.obs["unit"].values()):
                    self._first_contact = turns
                self._priv_pre = (turn, priv) if priv is not None else None
                if self.observe_hook is not None:
                    self.observe_hook(self)

            def _info(self, reset: bool = False) -> dict:
                """The oracle `_info`; with kernel wiring, the privileged vector the pipeline computed at the last
                observation point is used when the oracle would compute it at that same state (learner to move,
                nothing played since), instead of merge_views + translate + array again. Same keys, same order."""
                pre = self.__dict__.pop("_priv_pre", None)
                if pre is None or not self.privileged_obs:
                    return super()._info(reset)
                if self.game.playing() and self.game.mover() == self.learner_seat:
                    if pre[0] is not self._turn:
                        return super()._info(reset)
                    self._priv_vec = pre[1]
                from pol_env.Tribes.py.environment_contract import PRIVILEGED_OBS_INFO_KEY
                self.privileged_obs = False
                try:
                    info = super()._info(False)
                finally:
                    self.privileged_obs = True
                info[PRIVILEGED_OBS_INFO_KEY] = getattr(self, "_priv_vec", self._obs_vec)
                if reset:
                    info.update(self.episode_info)
                return info

            # -- reset ----------------------------------------------------------------------------------------------
            def reset(self, seed=None, options=None):  # pragma: no cover
                raise RuntimeError("SlotEnv.reset: use reset_gen through SlotMachine.run")

            def step(self, action):  # pragma: no cover
                raise RuntimeError("SlotEnv.step: use step_gen through SlotMachine.run")

            def reset_gen(self, seed=None, options=None):
                """PolybotsCombatEnv.reset, line for line (polybots_env.py: reset)."""
                if seed is not None:
                    self._rng = np.random.default_rng(int(seed))
                options = dict(options or {})
                cfg = self.config
                self._episode += 1
                self.snapshot = None
                self.kevinz_game = self.kevinz_spec is not None and self.league is None
                if self.league is not None:
                    pick = self.league.choose(getattr(self.encoder, "wrapper", None))
                    if getattr(pick, "is_champion", False) and self.kevinz_spec is not None:  # league mix: champion
                        self.snapshot, self.kevinz_game = None, True
                    else:
                        self.snapshot = pick
                    learner_seat = 1 + int(self.league.choose_seat())
                    if self.league_scripted_prob > 0 and self._rng.random() < self.league_scripted_prob:  # 0: mix
                        self.snapshot, self.kevinz_game = None, True
                    self.league_branch = getattr(self.league, "last_branch", None)  # reported with a mix only
                else:
                    learner_seat = 2 if self._rng.random() < cfg.swap_prob else 1
                learner_seat = int(options.get("learner_seat", learner_seat))
                for attempt in range(1 if "map_seed" in options else self.RESET_ATTEMPTS):
                    map_seed = int(options.get("map_seed", pe.TRAINING_SEED_BASE + int(self._rng.integers(0, 2**30))))
                    started = yield from self._start_game_gen(map_seed, learner_seat, options)
                    if started:
                        break
                    self._note_refused_start(map_seed, attempt)  # CHANGELOG 224
                else:
                    raise RuntimeError(f"polybots game did not start for the learner: {self.stop_reason} "
                                       f"({self.episode_info})")
                self.episode_info["polybots_reset_attempts"] = attempt + 1
                yield from self._observe_gen()
                self.game.snapshot_ids()
                self._state = self._combat_state()
                self.reward.reset(self._state)
                return self._obs_vec, self._info(reset=True)

            def _start_game_gen(self, map_seed: int, learner_seat: int, options: dict):
                """PolybotsCombatEnv._start_game, line for line."""
                cfg = self.config
                map_preset = int(options.get("map", cfg.maps[int(self._rng.integers(0, len(cfg.maps)))]))
                pick = self._pairing_pick(options)
                if pick is not None:
                    mine, theirs, options = pick
                else:
                    mine = int(options.get("learner_tribe",
                                           cfg.learner_tribes[int(self._rng.integers(0, len(cfg.learner_tribes)))]))
                    theirs = int(options.get("opponent_tribe",
                                             cfg.opponent_tribes[int(self._rng.integers(0, len(cfg.opponent_tribes)))]))
                if self.kevinz_game and pe.is_champion_spec(self.kevinz_spec) and "opponent_tribe" not in options:
                    theirs = pe.TRIBE_BARDUR
                tribes = self._setup_seats(learner_seat, mine, theirs, map_seed, options)
                self.episode_info = {"polybots_map_seed": map_seed, "polybots_map": map_preset,
                                     "polybots_learner_tribe": mine, "polybots_opponent_tribe": theirs,
                                     "polybots_learner_seat": self.learner_seat}
                self.game.reset(map_seed, tribes, map_preset, cfg.mode, self._game_action_limit(tribes))
                if self.snapshot is not None:
                    self.snapshot.reseed(map_seed * 31 + 7)
                    self.opponent_seat_policy = pe.PolicySeat(self.opponent_encoder, self.snapshot.act,
                                                              needs_extra=pe.snapshot_reads_extra(self.snapshot))
                elif self.kevinz_game:
                    if self._kevinz is None:
                        self._kevinz = pe.make_kevinz_seat(self.kevinz_spec, self.ef, cfg.size,
                                                           int(getattr(self.batch, "max_turns", 200)))
                    self._kevinz.reset(map_seed)
                    self.opponent_seat_policy = self._kevinz
                else:
                    self.opponent_seat_policy = None
                self._setup_seat_policies(map_seed)
                if self.kevinz_game:
                    self.episode_info["polybots_opponent"] = self.kevinz_spec
                self._opp_rng = np.random.default_rng(map_seed)
                self.decisions = 0
                self.decisions_this_turn = 0
                self.counts = {"auto_end_turn": 0, "deferred_capture": 0, "opponent_moves": 0}
                self.unmapped = {}
                self.stop_reason = ""
                self._first_contact = -1
                self._fp = ({"trained": {}, "first_attack": -1, "tech_turn": {}, "tech_order": []}
                            if self.league_fingerprint else None)
                self._pbx_memory = {}
                yield from self._play_opponent_gen()
                if not self.game.playing():
                    self.stop_reason = self.game.reason() or f"status {self.game.status}"
                    return False
                return True

            # -- one learner decision -----------------------------------------------------------------------------
            def step_gen(self, action):
                """PolybotsCombatEnv.step, line for line."""
                gid = int(action)
                raw = self._enc.id_to_raw.get(gid)
                if raw is None:
                    raise RuntimeError(f"global action id {gid} is not legal in this state")
                chosen = dict(self._tr.legal[raw])
                index = int(self._tr.arena_index[raw])
                start_obs, legal = self._tr.obs, self._tr.legal
                view = self._turn
                learner_turns = self.game.turns_ended[self.learner_seat]
                if self._fp is not None:
                    self._fingerprint_action(chosen, learner_turns)
                if chosen["type"] == "END_TURN" and self._enc.queued:
                    pending = set(self._enc.queued)
                    while self.game.playing() and self.game.mover() == self.learner_seat:
                        i = pe.deferred_capture_index(self.game.turn(), learner_turns, pending)
                        if i is None:
                            break
                        yield from self._play(i, "learner_deferred_capture")
                        self.counts["deferred_capture"] += 1
                    index = pe.end_turn_index(self.game.turn()) if self.game.playing() else None
                if index is not None and self.game.playing():
                    yield from self._play(index, "learner_policy")
                self.decisions += 1
                self.decisions_this_turn = 0 if chosen["type"] == "END_TURN" else self.decisions_this_turn + 1
                if (self.game.playing() and self.game.mover() == self.learner_seat
                        and self.decisions_this_turn >= self.config.max_decisions_per_turn):
                    yield from self._play(pe.end_turn_index(self.game.turn()), "learner_cap_end_turn")
                    self.counts["auto_end_turn"] += 1
                    self.decisions_this_turn = 0
                yield from self._play_opponent_gen()
                while self.game.playing() and self.game.mover() == self.learner_seat:
                    yield from self._observe_gen()
                    if self._enc.valid.any() or self._turn_limit_reached():
                        break
                    yield from self._play(pe.end_turn_index(self.game.turn()), "learner_auto_end_turn")
                    self.counts["auto_end_turn"] += 1
                    yield from self._play_opponent_gen()

                status = self.game.status
                terminated = status == pe.STATUS_ENDED or self._learner_out()
                truncated = not terminated and (status != pe.STATUS_PLAYING or self._turn_limit_reached()
                                                or self.decisions >= self.config.max_decisions)
                if status in (pe.STATUS_REFUSED, pe.STATUS_FAILED):
                    self.stop_reason = self.game.reason() or f"status {status}"
                outcome = self._outcome(terminated)
                post = self._state
                if self.game.playing():
                    post, self._state = self._combat_states(self.game.unit_id, None)
                    self.game.snapshot_ids()
                # the learner's own view after the action, for winter_rewards.py (monument; CHANGELOG 158)
                self.reward.host._combat_learner_post_view = (
                    self._turn if self.game.playing() and self.game.mover() == self.learner_seat else None)
                r = self.reward.step(post, chosen, legal, start_obs, outcome, terminated, truncated,
                                     self.game.turns_ended[self.learner_seat], next_pre=self._state, view=view)
                info = self._info()
                info.update({"combat_event_reward": r["events"], "combat_outcome_reward": r["outcome_reward"],
                             "combat_shaping_reward": r["shaping"], "combat_potential": r["potential"],
                             "combat_outcome": outcome if terminated else ("timeout" if truncated else "ongoing"),
                             "combat_win": int(outcome == "win"), "combat_loss": int(outcome == "loss")})
                if terminated or truncated:
                    info.update(self._end_info(outcome))
                return self._obs_vec, float(r["reward"]), bool(terminated), bool(truncated), info

            # -- the opponent --------------------------------------------------------------------------------------
            def _play_opponent_gen(self):
                """PolybotsCombatEnv._play_opponent, line for line; the decision itself may be batched."""
                decisions_this_turn = 0
                self.opp_dtt = 0
                while self.game.playing() and self.game.mover() != self.learner_seat and not self._learner_out():
                    seat = self.game.mover()
                    if self.game.turns_ended.get(seat, 0) >= self.config.turn_limit:
                        return
                    turn = self.game.turn()
                    policy = self._seat_policy(seat)
                    if decisions_this_turn >= self.config.max_decisions_per_turn:
                        index, source = pe.end_turn_index(turn), "opp_cap_end_turn"
                    elif hasattr(policy, "move_game"):
                        index = yield from self._champion_move()
                        source = "opp_champion"
                    elif policy is not None:
                        index = yield from self._snapshot_move(turn, self.game.turns_ended.get(seat, 0),
                                                               self.game.tribe_pair(seat), policy)
                        source = "opp_snapshot"
                    else:
                        index, source = pe.SCRIPTED[self.config.opponent](turn, self._opp_rng), "opp_rush"
                    kind = yield from self._play(index, source)
                    self.counts["opponent_moves"] += 1
                    decisions_this_turn = 0 if kind == "EndTurn" else decisions_this_turn + 1
                    self.opp_dtt = decisions_this_turn

            def _champion_move(self):
                mode = self.machine_modes.get("champion", "exact")
                if mode == "exact":
                    return self.opponent_seat_policy.move_game(self.game)
                return (yield ("decide", "champion", self))

            def _snapshot_move(self, turn, turns_ended: int, game_tribes=None, policy=None):
                """The oracle's `seat_move(policy, turn, turns_ended, game.tribe_pair(seat))` (CHANGELOG 182);
                `policy`: the seat's (N players, CHANGELOG 186), default the opponent's."""
                policy = self.opponent_seat_policy if policy is None else policy
                mode = self.machine_modes.get("snapshot", "batch1")
                if self.observer_on:  # kernel wiring: the seat's encode joins the machine's observation batch
                    from pol_env.Tribes.py.batched.wiring import policy_seat_move_gen as wired_gen
                    return (yield from wired_gen(policy, turn, turns_ended,
                                                 decide_snapshot=mode != "batch1", game_tribes=game_tribes))
                if mode == "batch1":
                    return pe.seat_move(policy, turn, turns_ended, game_tribes)
                from pol_env.Tribes.py.batched.opponents.snapshot_pool import policy_seat_move_gen
                return (yield from policy_seat_move_gen(policy, turn, turns_ended, game_tribes=game_tribes))

        _CLASSES["env"] = SlotEnv
    return _CLASSES["env"]


class SharedChampion:
    """make_kevinz_seat for many slots: one parameter load (hash-checked by champion.load_params), one
    ChampionPolicy (own rng) and ChampionSeat (own memory) per slot. A Network is a pure function of its
    parameters, so sharing the loaded arrays changes no output."""

    def __init__(self):
        self._params = None

    def seat(self, spec: str):
        from tools.kevinz_bot.champion import ChampionPolicy, ChampionSeat, load_params, parse_spec

        if self._params is None:
            self._params = load_params()
        sample = parse_spec(str(spec).strip().lower())["sample"]
        return ChampionSeat(policy=ChampionPolicy(params=self._params, sample=sample))


def make_slot_env(eb: EB.EngineBatch, slot: int, encoder, config=None, league=None, reward_weights=None,
                  privileged_obs=None, champion: Optional[SharedChampion] = None, modes: Optional[dict] = None,
                  snapshot_pool=None):
    """A SlotEnv on slot `slot` of `eb`. `encoder`: this slot's own WrapperEncoder (a copy of the shard's base
    encoder). `league`: a legacy CombatLeague for this slot (parity: one per slot, plan M2), or None."""
    pe = _pe()
    cls = slot_env_class()
    env = cls.__new__(cls)
    if isinstance(league, str) or (isinstance(league, tuple) and league and league[0] == "auto"):
        # what the legacy env's __init__ builds when POLYVISION_COMBAT_LEAGUE=1 (and engine is None): a
        # CombatLeague whose loader reads snapshots with this slot's encoder. ("auto", rng) seeds its stream (the
        # legacy league is unseeded; LegacyRng.league_rng gives parity runs a seeded one on both sides).
        league = _auto_league(env, None if isinstance(league, str) else league[1], snapshot_pool)
    with _KEVINZ_PATCH_LOCK:
        _init_slot_env(pe, env, eb, champion, encoder, config, league, reward_weights, privileged_obs)
    env.game = MachineGame(eb, slot)
    env.slot = int(slot)
    env.machine_modes = dict(modes or {})
    env.opp_dtt = 0
    return env


_KEVINZ_PATCH_LOCK = __import__("threading").Lock()


def _init_slot_env(pe, env, eb, champion, encoder, config, league, reward_weights, privileged_obs):
    """PolybotsCombatEnv.__init__ on `env`, with make_kevinz_seat swapped for the shared champion while it runs
    (the caller holds _KEVINZ_PATCH_LOCK, so concurrent shard builds in threads cannot see each other's swap)."""
    saved_kevinz = None
    if champion is not None:
        # PolybotsCombatEnv.__init__ loads the champion with make_kevinz_seat; share one parameter load instead
        saved_kevinz = pe.make_kevinz_seat

        def _shared(spec, ef, size, max_rounds=200):
            if pe.is_champion_spec(spec):
                return champion.seat(spec)
            return saved_kevinz(spec, ef, size, max_rounds)

        pe.make_kevinz_seat = _shared
    try:
        pe.PolybotsCombatEnv.__init__(env, engine=eb.ef, batch=eb.proxy, encoder=encoder, config=config,
                                      league=league, reward_weights=reward_weights, privileged_obs=privileged_obs)
    finally:
        if saved_kevinz is not None:
            pe.make_kevinz_seat = saved_kevinz


def league_enabled(environ=None) -> bool:
    e = os.environ if environ is None else environ
    return str(e.get("POLYVISION_COMBAT_LEAGUE", "0")).strip() in ("1", "true")


def _auto_league(env, rng=None, pool=None):
    if not league_enabled():
        return None
    pe = _pe()
    from pol_env.Tribes.py.combat_selfplay import CombatLeague

    loader = pool.loader if pool is not None else (lambda path, _w: pe.load_snapshot(path, env.encoder, memo=False))
    return CombatLeague(environ=pe.league_environ(), rng=rng, loader=torch_rng_isolated_loader(loader))


# Held by torch_rng_isolated for the whole save / load / restore. Any other thread that draws from torch's global
# generator while a rollout may be loading a snapshot in this process (the --async-update learner's privileged-critic
# re-init: UpdateState.torch_rng_lock) takes it too, so the restore can never rewind that thread's draws.
TORCH_RNG_LOCK = threading.RLock()


class torch_rng_isolated:
    """Save and restore torch's default (CPU) generator around a block. A snapshot load builds an nn.Module, whose
    random init draws from that generator; with AsyncVectorEnv those loads run in worker processes, so in-process
    slots must not let them reach the trainer's stream (ppo.py samples learner actions from it). Torch only: the
    --async-update learner thread draws its minibatch permutations from np.random, which this leaves alone; its one
    torch draw (a rare privileged-critic re-init) takes TORCH_RNG_LOCK, which this block holds, so the two never
    interleave."""

    def __enter__(self):
        import torch
        TORCH_RNG_LOCK.acquire()
        try:
            self._state = torch.random.get_rng_state()
        except BaseException:
            TORCH_RNG_LOCK.release()
            raise
        return self

    def __exit__(self, *exc):
        import torch
        try:
            torch.random.set_rng_state(self._state)
        finally:
            TORCH_RNG_LOCK.release()
        return False


def torch_rng_isolated_loader(loader):
    """A league loader whose snapshot loads (at reset and at league refreshes) leave the torch stream untouched."""

    def load(path, wrapper=None):
        with torch_rng_isolated():
            return loader(path, wrapper)

    load.__wrapped__ = loader
    return load


# --- the machine -----------------------------------------------------------------------------------------------------

class SlotMachine:
    """Drives slot coroutines over one EngineBatch. `deciders[kind](items) -> rows` answers batched "decide"
    requests (items: list of (slot, payload)); the default deciders run each request alone."""

    def __init__(self, eb: EB.EngineBatch, slots: List[Any], deciders: Optional[Dict[str, Callable]] = None):
        self.eb = eb
        self.slots = slots
        self.G = len(slots)
        self.state = SS.SlotState(self.G)
        self.deciders = dict(deciders or {})
        self.observer: Optional[Callable] = None   # batched/wiring.ObservePipeline when vec kernels are on
        self.stats = {"rounds": 0, "engine_steps": 0, "plays": 0, "decide_calls": 0, "decides": 0,
                      "seconds_engine": 0.0, "seconds_total": 0.0, "observe_calls": 0, "observes": 0,
                      "seconds_observe": 0.0}

    def run(self, gens: Dict[int, SlotGen]) -> Dict[int, Any]:
        """Run every generator to its return value; one batched engine step per round."""
        t0 = time.perf_counter()
        pending: Dict[int, Request] = {}
        results: Dict[int, Any] = {}

        def advance(i: int, value):
            try:
                pending[i] = gens[i].send(value)
            except StopIteration as stop:
                pending.pop(i, None)
                results[i] = stop.value

        for i in list(gens):
            advance(i, None)
        while pending:
            self.stats["rounds"] += 1
            decide = [i for i, r in pending.items() if r[0] == "decide"]
            if decide:
                by_kind: Dict[str, List[int]] = {}
                for i in decide:
                    by_kind.setdefault(pending[i][1], []).append(i)
                for kind, idx in by_kind.items():
                    rows = self._decide(kind, [(i, pending[i][2]) for i in idx])
                    for i, row in zip(idx, rows):
                        advance(i, int(row))
                continue
            plays = [i for i, r in pending.items() if r[0] == "play"]
            if not plays:
                # only observation requests are left: answer them all with one pipeline call (kernel wiring). They
                # wait while any slot still has an engine move to play, so the vec kernels see the widest batch.
                waiting = [i for i, r in pending.items() if r[0] == "observe"]
                if len(waiting) != len(pending) or self.observer is None:
                    bad = next(r[0] for r in pending.values() if r[0] != "observe") if len(waiting) != len(pending) \
                        else "observe (no observer)"
                    raise RuntimeError(f"unknown request {bad!r}")
                to = time.perf_counter()
                answers = self.observer([(i, pending[i][1]) for i in waiting])
                self.stats["seconds_observe"] += time.perf_counter() - to
                self.stats["observe_calls"] += 1
                self.stats["observes"] += len(waiting)
                self.stats["kernels"] = self.observer.report()
                for i, ans in zip(waiting, answers):
                    advance(i, ans)
                continue
            rows = np.full(self.G, EB.SKIP, dtype=np.int64)
            for i in plays:
                rows[i] = int(pending[i][1])
            for i, r in pending.items():
                if r[0] not in ("play", "observe"):
                    raise RuntimeError(f"slot {i}: unknown request {r[0]!r}")
            te = time.perf_counter()
            applied = self.eb.step(rows)
            self.stats["seconds_engine"] += time.perf_counter() - te
            self.stats["engine_steps"] += 1
            self.stats["plays"] += len(plays)
            for i in plays:
                advance(i, int(applied[i]))
        self.sync_state(results.keys())
        self.stats["seconds_total"] += time.perf_counter() - t0
        return results

    def _decide(self, kind: str, items: List[Tuple[int, Any]]) -> List[int]:
        self.stats["decide_calls"] += 1
        self.stats["decides"] += len(items)
        fn = self.deciders.get(kind)
        if fn is None:
            raise RuntimeError(f"no decider for {kind!r} requests (set SlotMachine.deciders[{kind!r}])")
        rows = list(fn(items))
        if len(rows) != len(items):
            raise RuntimeError(f"decider {kind} returned {len(rows)} rows for {len(items)} requests")
        return rows

    def sync_state(self, which: Iterable[int]) -> None:
        """Mirror the legacy per-slot counters into the SoA SlotState."""
        st = self.state
        for i in which:
            env = self.slots[i]
            g = env.game
            st.learner_seat[i] = int(getattr(env, "learner_seat", 0) or 0)
            st.decisions[i] = int(getattr(env, "decisions", 0))
            st.learner_dtt[i] = int(getattr(env, "decisions_this_turn", 0))
            st.opp_dtt[i] = int(getattr(env, "opp_dtt", 0))
            st.map_seed[i] = int((getattr(env, "episode_info", {}) or {}).get("polybots_map_seed", 0))
            st.episode[i] = int(getattr(env, "_episode", 0))
            for s in (1, 2):
                st.turns_ended[i, s] = int(g.turns_ended.get(s, 0))
                st.kills[i, s] = int(g.kills.get(s, 0))
            st.fresh[i] = int(g._fresh)
            playing = g.status == _pe().STATUS_PLAYING
            st.phase[i] = SS.PHASE_LEARNER_READY if playing and g.mover() == st.learner_seat[i] else SS.PHASE_DONE


# --- shard construction --------------------------------------------------------------------------------------------

def base_encoder(max_turns: Optional[int] = None):
    """The shard's one Tribes wrapper (one JVM) as a WrapperEncoder; slots take `.copy()`s of it."""
    pe = _pe()
    cfg = pe.PolybotsConfig.from_environ()
    return pe.WrapperEncoder(pe.start_tribes_wrapper(max_turns=max_turns or cfg.max_turns))


def build_shard(G: int, workers: int = 1, encoder=None, leagues=None, privileged_obs=None, modes=None,
                config_factory=None, reward_weights=None, share_champion: bool = True, deciders=None,
                share_encoder: bool = False, snapshot_pool: bool = False, kernels: Optional[str] = None,
                board_size: Optional[int] = None):
    """An in-process shard: one EngineBatch(G), one base encoder, G SlotEnvs (each with its own encoder copy and,
    optionally, its own league), and the SlotMachine over them. `leagues`: None, "auto" (what the legacy env
    builds from POLYVISION_COMBAT_LEAGUE), a list or a callable(i). `share_encoder=True` gives every slot the same
    learner encoder object (only for test_batched_encoder_interleaving; the default keeps one copy per slot).
    `board_size` (POLYVISION_ANY_SIZE=1, CHANGELOG 184): this shard's board side (one engine Batch holds one size);
    every slot's config takes it, with the per-turn decision cap of that size. None: the configured size."""
    pe = _pe()
    cfg0 = pe.PolybotsConfig.from_environ()
    if board_size is not None:
        from pol_env.Tribes.py import any_size as AS
        cfg0 = AS.config_for_size(cfg0, int(board_size))
        if config_factory is None:
            config_factory = lambda _i: AS.config_for_size(pe.PolybotsConfig.from_environ(), int(board_size))  # noqa: E731
        print(f"[ANY] shard board size {int(board_size)} ({G} slots)", flush=True)
    if cfg0.ids == "rules":
        pe.use_rule_ids(cfg0.rules_path)   # what the legacy env's __init__ does once per process
    eb = EB.EngineBatch(G, workers, size=cfg0.size, rules=cfg0.rules_path)
    if encoder is None:
        encoder = base_encoder(cfg0.max_turns)
    champion = SharedChampion() if share_champion else None
    pool = None
    if snapshot_pool:  # one model per checkpoint for every slot, a Generator per slot (opponents/snapshot_pool.py)
        from pol_env.Tribes.py.batched.opponents.snapshot_pool import SnapshotPool
        pool_encoder = encoder
        if board_size is not None:  # POLYVISION_ANY_SIZE=1 (CHANGELOG 191): snapshots checked as any-size
            from pol_env.Tribes.py import any_size as AS
            pool_encoder = AS.wrap_encoder(encoder.copy(), int(board_size))
        pool = SnapshotPool(pool_encoder)
    shared = encoder.copy() if share_encoder else None  # one learner encoder for every slot (interleaving test)
    slots = []
    for i in range(G):
        if leagues == "auto":
            league = "auto"
        else:
            league = leagues(i) if callable(leagues) else (leagues[i] if leagues is not None else None)
        cfg = config_factory(i) if config_factory is not None else pe.PolybotsConfig.from_environ()
        slots.append(make_slot_env(eb, i, shared if shared is not None else encoder.copy(), config=cfg, league=league, reward_weights=reward_weights,
                                   privileged_obs=privileged_obs, champion=champion, modes=modes,
                                   snapshot_pool=pool))
    share_league_stats(slots)
    machine = SlotMachine(eb, slots, deciders=deciders)
    machine.snapshot_pool = pool
    attach_kernels(machine, kernels)
    return machine, encoder


LEAGUE_SHARED_STATS_ENV_VAR = "POLYVISION_COMBAT_LEAGUE_SHARED_STATS"


def share_league_stats(slots, environ=None) -> int:
    """POLYVISION_COMBAT_LEAGUE_MIX (CHANGELOG 161): every slot league of this shard samples PFSP from one win-rate
    table and one window of results against 'latest' (CombatLeague.share_stats), as the legacy trainer keeps one per
    env worker; a single slot plays too few games for its own table to move. POLYVISION_COMBAT_LEAGUE_SHARED_STATS=
    slot keeps one table per slot. Without a mix nothing changes. Returns the number of leagues sharing a table."""
    e = os.environ if environ is None else environ
    leagues = [getattr(env, "league", None) for env in slots]
    # a mix, a league role or POLYVISION_COMBAT_LEAGUE_SHARE=process (the plain PFSP path, CHANGELOG 190)
    leagues = [lg for lg in leagues if lg is not None and (getattr(lg, "mix", None) is not None
                                                          or getattr(lg, "role", None) is not None
                                                          or getattr(lg, "share_mode", "") == "process")]
    how = str(e.get(LEAGUE_SHARED_STATS_ENV_VAR, "shard") or "shard").strip().lower()
    if how not in ("shard", "slot"):
        raise ValueError(f"{LEAGUE_SHARED_STATS_ENV_VAR}={how!r}: expected shard or slot")
    if len(leagues) < 2 or how == "slot":
        return 0
    for lg in leagues[1:]:
        lg.share_stats(leagues[0])
    what = "league mix" if getattr(leagues[0], "mix", None) is not None else "league"
    print(f"[LEAGUE] {what}: {len(leagues)} slot leagues share one PFSP win-rate table in this shard", flush=True)
    return len(leagues)


def attach_kernels(machine: SlotMachine, kernels: Optional[str] = None):
    """Kernel wiring (batched/wiring.py): with any vec encode kernel in `kernels` (default: the
    POLYVISION_BATCHED_KERNELS environment variable, else all=legacy), the slots' observations are computed by an
    ObservePipeline over the shard. Slots whose encoder the pipeline does not cover keep the oracle path. Returns
    the pipeline, or None (all legacy: nothing changes)."""
    from pol_env.Tribes.py.batched import wiring

    flag = kernels if kernels is not None else wiring.flag_from_env()
    pipe = wiring.ObservePipeline.from_flag(machine.eb, flag)
    machine.observer = pipe
    machine.kernels = pipe.resolved if pipe is not None else wiring.resolve("all=legacy")
    if pipe is not None:
        for env in machine.slots:
            env.observer_on = wiring.wrapper_eligible(env.encoder.wrapper)
        fallback = sum(1 for env in machine.slots if getattr(env.encoder, "is_any_size", False) and not env.observer_on)
        if fallback:  # CHANGELOG 184: another board size runs the legacy path unless POLYVISION_BATCHED_ANY_SIZE_VEC=1
            sizes = sorted({int(env.encoder.size) for env in machine.slots if not env.observer_on})
            print(f"[ANY] kernel pipeline: {fallback}/{len(machine.slots)} any-size slot(s) of board size(s) {sizes} "
                  f"take the legacy path (vec kernels at other sizes: {wiring.ANY_SIZE_VEC_ENV_VAR}=1)", flush=True)
        on = sum(1 for env in machine.slots if env.observer_on)
        if not on:
            print(f"[BATCHED] --kernels {flag}: no slot encoder has the coach-v1 layout; legacy path", flush=True)
        else:   # one line per shard; tests (T0/T1 vec) check that the pipeline really ran
            print(f"[BATCHED] kernel pipeline: flag={flag} observer_on={on}/{len(machine.slots)} "
                  f"vec={','.join(pipe.resolved.vec_components())}", flush=True)
    return pipe
