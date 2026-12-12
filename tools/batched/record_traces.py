"""Record golden traces of the legacy polybots env (batched-pipeline plan, milestone M0b).

The **legacy** PolybotsCombatEnv runs in this process with the coach-v1 interface and reward settings. Seeds,
seats and opponents are forced per game through `reset(options=...)` and a fixed league stub; the learner is a
scripted or checkpoint policy. Every engine decision of both seats, every learner observation point, every
polybots_extra attach (with the seat memory's digest), every snapshot-opponent forward, every champion decision
and every learner row (reward and each reward term) is written to one npz per game (format: tools/batched/traces.py).

The env and its oracle files are not edited: the recorder taps them by runtime wrapping in this process only
(EngineGame.play / _observe / _play_opponent / step / CombatReward.step on the instances, polybots_extra.attach,
PolicySeat and SCRIPTED in the module namespace). Wrapping does not change what the env computes: every wrapper
calls the original with the same arguments and returns its result.

Trace sets (data seeds >= 30000 only; 20000-29999 and the test pool are never used):
  smoke  8 games (rush, champion, champion:sample, snapshot x both seats; random / attack / economy / allfeat
         argmax / s11 sampled learners), about 3-5k decisions
  full   200 games: learners s11 sampled, allfeat 1M argmax, random, attack-biased; opponents rush, champion,
         champion:sample, snapshot (generated on demand; about an hour on one core)
  edge   targeted games: the per-turn decision cap (a learner that avoids END_TURN, cap lowered to 3 and 7 so it
         fires), decisions-limit and turn-limit truncation for both seats, economy-biased learner (resource-gather
         filter), games the opponent ends. Not reachable with these policies (left to live fuzzing): 512-row legal
         lists and refused resets.

Output: runs/positions/batched/<set>/<set>_<index>_<seed>.npz (never committed). Champion games need
KEVINZ_CHAMPION_WEIGHTS (hash-checked by champion.load_params; the weights never enter a trace); without it they
are skipped. Start-up needs the JDK 11 on PATH (the Tribes wrapper's catalog).

    PATH=<jdk11>/bin:$PATH POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots \\
        .venv/bin/python tools/batched/record_traces.py --set smoke
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.batched import traces as T  # noqa: E402

ALLFEAT_1M = REPO_ROOT / "runs/init/allfeat_1m/model_checkpoint_1000000.cleanrl_model"
S11_DEFAULT = Path("/Users/devin/repos/polyAI-coach/runs/modal/devin_coach_v1_modal_s11/"
                   "PolybotsCombat-v0__devin_coach_v1_modal_s11__11__1796389101/model_checkpoint_1500000.cleanrl_model")

# The coach-v1 run's settings (cluster/combat_coach_v1.env and the files it sources), minus the league's pool
# (the recorder forces each game's opponent itself).
COACH_ENV = {
    "POLYVISION_COMBAT_MODE": "1", "POLYVISION_PHASE": "2", "POLYVISION_ENGINE": "polybots",
    "POLYVISION_COMBAT_EXTRA_ACTIONS": "BUILD_ROAD,DISBAND,BURN_FOREST,DESTROY,MAKE_VETERAN,HEAL_OTHERS,CONVERT",
    "POLYVISION_COMBAT_RULES_OFF": "city_wall_mask,unit2_backtrack,village_capture_freeze,village_forced_moves,"
                                   "village_progress_moves",
    "POLYVISION_COMBAT_LEAGUE": "1", "POLYVISION_COMBAT_LEAGUE_SCRIPTED": "champion_polybots",
    "POLYVISION_COMBAT_LEAGUE_SCRIPTED_PROB": "0.5", "POLYVISION_COMBAT_LEAGUE_SWAP_PROB": "0.5",
    "POLYVISION_COMBAT_REWARD_AVOID_FISHING": "5", "POLYVISION_COMBAT_REWARD_AVOID_PHILOSOPHY_MEDITATION": "2",
    "POLYVISION_COMBAT_REWARD_AVOID_WHALING": "2", "POLYVISION_COMBAT_REWARD_CAPITAL_HOLD": "1",
    "POLYVISION_COMBAT_REWARD_CAPITAL_PROXIMITY": "0.3", "POLYVISION_COMBAT_REWARD_CAPITAL_PROXIMITY_LATE": "0.6",
    "POLYVISION_COMBAT_REWARD_CAPITAL_REGION_KILL": "0.5", "POLYVISION_COMBAT_REWARD_CITY": "1",
    "POLYVISION_COMBAT_REWARD_DAMAGE_TRADE": "0.02", "POLYVISION_COMBAT_REWARD_EARLY_WIN": "60",
    "POLYVISION_COMBAT_REWARD_EMBASSY": "5", "POLYVISION_COMBAT_REWARD_EXPOSED_LOSS": "0.5",
    "POLYVISION_COMBAT_REWARD_GIANT": "3", "POLYVISION_COMBAT_REWARD_HANGING_POPULATION": "1.0",
    "POLYVISION_COMBAT_REWARD_KILL": "0.25", "POLYVISION_COMBAT_REWARD_LOSS": "-15",
    "POLYVISION_COMBAT_REWARD_ORGANIZATION_FIRST": "1.0", "POLYVISION_COMBAT_REWARD_POP_TECH": "0.2",
    "POLYVISION_COMBAT_REWARD_REGIONAL_ATTACK": "0.3", "POLYVISION_COMBAT_REWARD_RIDER": "0.3",
    "POLYVISION_COMBAT_REWARD_RIDER_ATTACK": "0.1", "POLYVISION_COMBAT_REWARD_ROAD": "0.05",
    "POLYVISION_COMBAT_REWARD_ROLE_POSITIONING": "0.05", "POLYVISION_COMBAT_REWARD_TECH_COST": "0.05",
    "POLYVISION_COMBAT_REWARD_TECH_ORDER": "0.1", "POLYVISION_COMBAT_REWARD_TERMINAL_POTENTIAL": "0.5",
    "POLYVISION_COMBAT_REWARD_TILE": "0.05", "POLYVISION_COMBAT_REWARD_TIMEOUT": "-10",
    "POLYVISION_COMBAT_REWARD_TRAIN_RIDER": "0.5", "POLYVISION_COMBAT_REWARD_TRAIN_RIDER_TURNS": "4",
    "POLYVISION_COMBAT_REWARD_TURN_PENALTY": "0.25", "POLYVISION_COMBAT_REWARD_UNIT": "0.1",
    "POLYVISION_COMBAT_REWARD_UNIT_EXPOSED": "1.0", "POLYVISION_COMBAT_REWARD_UNIT_VALUE": "0.05",
    "POLYVISION_COMBAT_REWARD_UNUSED_TECH": "0.5", "POLYVISION_COMBAT_REWARD_WIN": "60",
    "POLYVISION_COMBAT_REWARD_ZONE_OF_CONTROL": "0.05",
    "POLYVISION_INFO_MODE": "fast", "POLYVISION_LEVEL_POOL_GLOB": "levels/phase2_pool_1v1/train/*.csv",
    "POLYVISION_LEVEL_SELECTION_MODE": "seeded_random", "POLYVISION_MAX_TURNS": "20",
    "POLYVISION_POLYBOTS_EXTRA": "1", "POLYVISION_POLYBOTS_LEARNER_TRIBES": "10", "POLYVISION_POLYBOTS_MAP": "1",
    "POLYVISION_POLYBOTS_OPPONENT": "rush", "POLYVISION_POLYBOTS_SWAP_PROB": "0.5",
    "POLYVISION_RULES": "polytopia_2_15", "POLYVISION_SOLO_NO_OPPONENT_MODE": "0", "POLYVISION_UNIT_STATUS": "1",
    "POLYVISION_PRIVILEGED_OBS": "1", "POLYVISION_MAX_LEGAL_ACTIONS": "512",
}
OPPONENT_TRIBES = (7, 13, 10)
LEARNER_TRIBE = 10


@dataclass
class GameSpec:
    seed: int
    learner_seat: int
    opponent: str          # rush | champion | champion:sample | snapshot
    learner: str           # random | attack | economy | noend | argmax:<path> | sample:<path>
    snapshot: str = ""     # checkpoint path for opponent == snapshot
    max_turns: Optional[int] = None       # env.config overrides (truncation edge cases; the interface is unchanged)
    max_decisions: Optional[int] = None
    max_decisions_per_turn: Optional[int] = None
    tag: str = ""


def smoke_specs(s11: str, allfeat: str) -> List[GameSpec]:
    b = 30000
    return [
        GameSpec(b + 0, 1, "rush", "random"),
        GameSpec(b + 1, 2, "rush", "attack"),
        GameSpec(b + 2, 1, "champion", f"argmax:{allfeat}"),
        GameSpec(b + 3, 2, "champion:sample", "random"),
        GameSpec(b + 4, 1, "snapshot", f"sample:{s11}", snapshot=allfeat),
        GameSpec(b + 5, 2, "snapshot", f"argmax:{allfeat}", snapshot=allfeat),
        GameSpec(b + 6, 1, "rush", "economy"),
        GameSpec(b + 7, 2, "champion", f"sample:{s11}"),
    ]


def full_specs(s11: str, allfeat: str, n: int = 200) -> List[GameSpec]:
    learners = [f"sample:{s11}", f"argmax:{allfeat}", "random", "attack"]
    opponents = ["rush", "champion", "champion:sample", "snapshot"]
    out = []
    for i in range(n):
        out.append(GameSpec(30100 + i, 1 + (i % 2), opponents[(i // 2) % 4], learners[(i // 8) % 4],
                            snapshot=allfeat if opponents[(i // 2) % 4] == "snapshot" else ""))
    return out


def edge_specs(s11: str, allfeat: str) -> List[GameSpec]:
    b = 30500
    return [
        GameSpec(b + 0, 1, "rush", "noend", max_decisions_per_turn=3, tag="decision_cap_seat1"),
        GameSpec(b + 1, 2, "rush", "noend", max_decisions_per_turn=3, tag="decision_cap_seat2"),
        GameSpec(b + 2, 1, "rush", f"argmax:{allfeat}", max_decisions=40, tag="decisions_limit_seat1"),
        GameSpec(b + 3, 2, "champion", f"argmax:{allfeat}", max_decisions=40, tag="decisions_limit_seat2"),
        GameSpec(b + 4, 1, "rush", "random", max_turns=3, tag="turn_limit_seat1"),
        GameSpec(b + 5, 2, "rush", "random", max_turns=3, tag="turn_limit_seat2"),
        GameSpec(b + 6, 1, "snapshot", "attack", max_turns=4, snapshot=allfeat, tag="turn_limit_snapshot_seat1"),
        GameSpec(b + 7, 2, "snapshot", "attack", max_turns=4, snapshot=allfeat, tag="turn_limit_snapshot_seat2"),
        GameSpec(b + 8, 1, "rush", "economy", tag="economy_seat1"),
        GameSpec(b + 9, 2, "champion", "economy", tag="economy_seat2"),
        GameSpec(b + 10, 1, "champion", "random", tag="opponent_ends_seat1"),
        GameSpec(b + 11, 2, "champion:sample", "attack", tag="opponent_ends_seat2"),
        GameSpec(b + 12, 1, "rush", "noend", max_decisions_per_turn=7, tag="small_cap_carry_seat1"),
        GameSpec(b + 13, 2, "snapshot", "noend", max_decisions_per_turn=7, snapshot=allfeat,
                 tag="small_cap_carry_seat2"),
    ]


# --- learner policies ---------------------------------------------------------------------------------------------

ECONOMY_TYPES = ("BUILD", "RESOURCE_GATHERING", "LEVEL_UP", "TRAIN", "RESEARCH_TECH", "CLEAR_FOREST", "GROW_FOREST",
                 "BUILD_ROAD")
ATTACK_TYPES = ("ATTACK", "CAPTURE", "CONVERT", "INFILTRATE")


class LearnerPolicy:
    """`choose(env, obs, info) -> (gid, slot)`; scripted policies read env._tr.legal (the recorder's own process)."""

    def __init__(self, spec: str, env, seed: int):
        self.spec = spec
        kind, _, path = spec.partition(":")
        self.kind = kind
        self.rng = np.random.default_rng([int(seed), 7])
        self.agent = None
        if kind in ("argmax", "sample"):
            import torch

            from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
            from py_rl.cleanrl.cleanrl.agent_factory import make_agent
            from py_rl.cleanrl.cleanrl.obs_normalization import observation_normalization_from_metadata
            from types import SimpleNamespace

            meta = read_checkpoint_metadata(path)
            adapter = SimpleNamespace(single_observation_space=env.observation_space,
                                      single_action_space=env.action_space)
            self.agent = make_agent(adapter, network_arch=meta.get("network_arch", "mlp"),
                                    actor_mode=meta["actor_mode"], max_legal_actions=meta["max_legal_actions"],
                                    legal_action_feature_dim=meta["legal_action_feature_dim"],
                                    observation_normalization=observation_normalization_from_metadata(meta))
            self.agent.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            self.agent.eval()
            self.gen = torch.Generator().manual_seed(int(seed))
            self.torch = torch
        elif kind not in ("random", "attack", "economy", "noend"):
            raise ValueError(f"learner policy {spec!r}")

    def choose(self, env, obs, info):
        ids, valid = info["legal_global_ids_padded"], info["legal_action_valid_mask"]
        n = int(valid.sum())
        if self.agent is not None:
            torch = self.torch
            with torch.inference_mode():
                dist = self.agent.get_action_distribution(
                    torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1),
                    legal_global_ids=torch.as_tensor(ids).reshape(1, -1),
                    legal_action_valid_mask=torch.as_tensor(valid).reshape(1, -1),
                    legal_action_features=torch.as_tensor(info["legal_action_features_padded"]).unsqueeze(0))
                if self.kind == "argmax":
                    slot = int(torch.argmax(dist.logits[0]).item())
                else:
                    slot = int(torch.multinomial(dist.probs[0], 1, generator=self.gen).item())
            return int(ids[slot]), slot
        types = [env._tr.legal[env._enc.id_to_raw[int(g)]]["type"] for g in ids[:n]]
        slots = np.arange(n)
        if self.kind == "attack":
            pref = [i for i, t in enumerate(types) if t in ATTACK_TYPES]
            if pref and self.rng.random() < 0.7:
                slots = np.array(pref)
        elif self.kind == "economy":
            pref = [i for i, t in enumerate(types) if t in ECONOMY_TYPES]
            if pref and self.rng.random() < 0.8:
                slots = np.array(pref)
        elif self.kind == "noend":
            pref = [i for i, t in enumerate(types) if t != "END_TURN"]
            if pref:
                slots = np.array(pref)
        slot = int(self.rng.choice(slots))
        return int(ids[slot]), slot


# --- the league stub ----------------------------------------------------------------------------------------------

class ForcedLeague:
    """Stands in for combat_selfplay.CombatLeague: the recorder picks each game's opponent itself."""
    scripted = None

    def __init__(self):
        self.next_snapshot = None
        self.next_seat = 1
        self.pool: list = []

    def choose(self, wrapper=None):
        return self.next_snapshot

    def choose_seat(self):
        return self.next_seat - 1

    def record(self, path, won):
        pass

    def label(self, path):
        return Path(path).name if path else "simple"


# --- the recorder -------------------------------------------------------------------------------------------------

class Recorder:
    def __init__(self, env, pe):
        self.env, self.pe = env, pe
        self.game = None
        self.active = False  # the module-level taps record only while a game is being recorded
        self.new_game()
        self._install()

    # -- buffers -------------------------------------------------------------------------------------------------
    def new_game(self):
        self.states: List[dict] = []
        self.plays: List[dict] = []
        self.obs: List[dict] = []
        self.attaches: List[dict] = []
        self.opp_rows: List[dict] = []
        self.champ: List[dict] = []
        self.rows: List[dict] = []
        self.opp_source: Optional[str] = None
        self.opp_extra: dict = {}
        self.in_step = False
        self.policy_play_pending = False
        self.last_reward_parts: Optional[dict] = None
        self.reward_check_failures = 0
        self._state_gen = None
        self.priv_rereturn_mismatch = 0

    def capture_state(self) -> int:
        g = self.env.game
        status = int(g.status)
        t = g.turn()
        try:
            o = g.other_turn()
            other = (o.tiles, o.scalars, o.players, o.tech)
        except Exception:
            other = None
        b = g.batch
        prog = np.asarray(b.progression())[g.slot]
        work = np.asarray(b.city_work())[g.slot]
        self.states.append(dict(tiles=np.array(t.tiles), scalars=np.array(t.scalars), players=np.array(t.players),
                                tech=np.array(t.tech), moves=np.array(t.moves), previews=np.array(t.previews),
                                other=None if other is None else tuple(np.array(a) for a in other),
                                progression=np.array(prog), city_work=np.array(work), status=status,
                                winner=int(g.winner()),
                                turns_ended=[int(g.turns_ended.get(s, 0)) for s in (0, 1, 2)],
                                kills=[int(g.kills.get(s, 0)) for s in (0, 1, 2)]))
        return len(self.states) - 1

    def state_index(self) -> int:
        """The current game state's index (captured on first use)."""
        if getattr(self, "_state_gen", None) != self._gen:
            self._state_idx = self.capture_state()
            self._state_gen = self._gen
        return self._state_idx

    # -- taps ----------------------------------------------------------------------------------------------------
    def _install(self):
        env, pe, rec = self.env, self.pe, self
        self._gen = 0
        game = env.game
        orig_play, orig_reset = game.play, game.reset

        def play(index):
            s = rec.state_index()
            mover = game.mover()
            row = int(index)
            kind_id = int(game.turn().moves[row][0])
            if mover == env.learner_seat:
                if rec.in_step and rec.policy_play_pending:
                    src = "learner_policy"
                    rec.policy_play_pending = False
                else:
                    src = "learner_cap_end_turn" if rec.in_step and not rec.after_opponent else "learner_auto_end_turn"
            else:
                src = rec.opp_source or "opp_cap_end_turn"
            rec.opp_source = None
            kind = orig_play(index)
            rec._gen += 1
            rec.plays.append(dict(seat=mover, row=row, kind=kind_id, source=T.SOURCE[src], state=s))
            return kind

        def reset(*a, **k):
            out = orig_reset(*a, **k)
            rec._gen += 1
            return out

        game.play, game.reset = play, reset

        orig_observe = env._observe

        def observe():
            orig_observe()
            s = rec.state_index()
            enc, tr = env._enc, env._tr
            n = int(enc.valid.sum())
            rec.obs.append(dict(state=s, turns=int(env.game.turns_ended[env.learner_seat]),
                                attach=len(rec.attaches) - 1, valid_any=bool(enc.valid.any()), returned=False,
                                vec=np.array(enc.vec), ids=np.array(enc.ids[:n]), feats=np.array(enc.feats[:n]),
                                i2r=list(enc.id_to_raw.items()), arena_index=list(tr.arena_index), priv=None,
                                priv_fresh=False))

        env._observe = observe

        orig_play_opp = env._play_opponent

        def play_opponent():
            rec.after_opponent = True
            return orig_play_opp()

        env._play_opponent = play_opponent

        # opponents: rush (module SCRIPTED), champion (seat.move_game / finish), snapshot (PolicySeat)
        scripted = dict(pe.SCRIPTED)

        def tag_scripted(name, fn):
            def wrapped(turn, rng):
                rec.opp_source = {"rush": "opp_rush", "heuristic": "opp_heuristic"}.get(name, "opp_other")
                return fn(turn, rng)
            return wrapped

        pe.SCRIPTED = {k: tag_scripted(k, v) for k, v in scripted.items()}
        base_seat = pe.PolicySeat

        class RecordingPolicySeat(base_seat):
            def __init__(self, encoder, act, *a, **k):
                def act_rec(vec, ids, valid, feats):
                    gid = act(vec, ids, valid, feats)
                    if not rec.active:
                        return gid
                    n = int(np.asarray(valid).sum())
                    rec.opp_rows.append(dict(state=rec.state_index(), gid=int(gid), vec=np.array(vec),
                                             ids=np.array(ids[:n]), feats=np.array(feats[:n]),
                                             probs=rec.opp_extra.pop("probs", np.zeros(0, np.float32))[:n]))
                    return gid
                super().__init__(encoder, act_rec, *a, **k)

            def move(self, turn, turns_ended):
                index = super().move(turn, turns_ended)
                if rec.active:
                    rec.opp_source = "opp_snapshot"
                return index

        pe.PolicySeat = RecordingPolicySeat
        self.original_policy_seat = base_seat

        from pol_env.Tribes.py import polybots_extra

        orig_attach = polybots_extra.attach

        def attach(tr, turn, turns_ended, memory):
            orig_attach(tr, turn, turns_ended, memory)
            if not rec.active:
                return
            out = tr.obs[polybots_extra.PBX_OBS_KEY]
            role = 0 if memory is getattr(env, "_pbx_memory", None) else 1
            dg, groups = T.memory_digest(memory)
            rec.attaches.append(dict(state=rec.state_index(), role=role, turns=int(turns_ended),
                                     planes=np.array(out["planes"]), scalars=np.array(out["scalars"]),
                                     legal=np.array(out["legal"]), digest=dg, groups=groups))

        polybots_extra.attach = attach

        # reward: capture each step's phi terms and events, rebuild the parts exactly as CombatReward.step does
        reward = env.reward
        host = reward.host
        orig_phi, orig_events = host._combat_phi_terms, host._combat_event_rewards
        cap = {}

        def phi(state):
            out = orig_phi(state)
            if cap.get("on") and "terms" not in cap:
                cap["terms"] = dict(out)
            return out

        def events(*a, **k):
            out = orig_events(*a, **k)
            if cap.get("on") and "events" not in cap:
                cap["events"] = dict(out)
            return out

        host._combat_phi_terms, host._combat_event_rewards = phi, events
        orig_rstep = reward.step

        def rstep(post, action, legal, start_obs, outcome, terminated, truncated, turns_ended, next_pre=None,
                  view=None):
            prev = dict(reward.prev_terms)
            cap.clear()
            cap["on"] = True
            try:
                r = orig_rstep(post, action, legal, start_obs, outcome, terminated, truncated, turns_ended,
                               next_pre=next_pre, view=view)
            finally:
                cap["on"] = False
            w = reward.weights
            game_over = bool(terminated or truncated)
            tp = w["terminal_potential"] if game_over else 1.0
            shaping = {k: tp * v - prev.get(k, 0.0) for k, v in cap["terms"].items()}
            ev = cap["events"]
            early = w["early_win"] * max(0.0, 1.0 - float(turns_ended) / float(host.MAX_TURNS)) \
                if outcome == "win" else 0.0
            total = float(r["outcome_reward"] + early + sum(shaping.values()) + sum(ev.values()))
            if total != r["reward"]:
                rec.reward_check_failures += 1
            parts = {"outcome": float(r["outcome_reward"]), "early_win": float(early)}
            parts.update({f"phi_{k}": float(v) for k, v in shaping.items()})
            parts.update({k: float(v) for k, v in ev.items()})
            rec.last_reward_parts = dict(parts=parts, ret=dict(r))
            return r

        reward.step = rstep

    def wrap_champion(self, seat):
        rec = self
        if getattr(seat, "_rec_wrapped", False):
            return
        orig_move_game, orig_finish = seat.move_game, seat.finish

        def move_game(game):
            rec.state_index()
            index = orig_move_game(game)
            rec.opp_source = "opp_champion"
            return index

        def finish(turn, v, cat, triple):
            rec.champ.append(dict(play=len(rec.plays), triple=[int(x) for x in triple]))
            return orig_finish(turn, v, cat, triple)

        seat.move_game, seat.finish, seat._rec_wrapped = move_game, finish, True

    def wrap_snapshot(self, snapshot):
        rec = self
        if getattr(snapshot, "_rec_wrapped", False):
            return
        agent = snapshot.agent
        orig = agent.get_action_distribution

        def gad(*a, **k):
            dist = orig(*a, **k)
            rec.opp_extra["probs"] = dist.probs[0].detach().cpu().numpy().astype(np.float32)
            return dist

        agent.get_action_distribution = gad
        snapshot._rec_wrapped = True

    def mark_returned(self, info):
        """The last observation point is what reset/step returned. Its privileged obs is recomputed only while the
        learner is to move in a playing game (polybots_env._info); otherwise the env returns the previous one."""
        g, env = self.env.game, self.env
        o = self.obs[-1]
        priv = np.array(info["privileged_obs"])
        fresh = bool(g.playing() and g.mover() == env.learner_seat)
        if o["returned"]:  # returned again by the step that ended the game: same obs, the previous priv again
            if fresh or not np.array_equal(o["priv"].view(np.uint32), priv.view(np.uint32)):
                self.priv_rereturn_mismatch += 1
            return
        o["returned"], o["priv"], o["priv_fresh"] = True, priv, fresh

    # -- one game ------------------------------------------------------------------------------------------------
    def play_game(self, spec: GameSpec, learner: LearnerPolicy, max_steps: int = 5000) -> dict:
        env = self.env
        self.new_game()
        self.after_opponent = False
        options = {"map_seed": T.check_seed(spec.seed), "learner_seat": spec.learner_seat, "map": 1,
                   "learner_tribe": LEARNER_TRIBE}
        if not spec.opponent.startswith("champion"):
            options["opponent_tribe"] = OPPONENT_TRIBES[spec.seed % len(OPPONENT_TRIBES)]
        refused = ""
        try:
            obs, info = env.reset(seed=spec.seed, options=options)
        except RuntimeError as exc:
            refused = str(exc)
            obs = info = None
        if obs is not None:
            self.mark_returned(info)
        steps, end_info, term = 0, {}, False
        while obs is not None and steps < max_steps:
            o_idx = len(self.obs) - 1
            gid, slot = learner.choose(env, obs, info)
            raw = env._enc.id_to_raw[int(gid)]
            row = int(env._tr.arena_index[raw])
            counts0 = len(self.plays)
            self.in_step, self.policy_play_pending, self.after_opponent = True, True, False
            self.last_reward_parts = None
            obs, r, term, trunc, info = env.step(gid)
            self.in_step = False
            self.mark_returned(info)
            rp = self.last_reward_parts
            self.rows.append(dict(obs=o_idx, gid=int(gid), slot=int(slot), row=row,
                                  play_range=(counts0, len(self.plays)), reward=float(r), terminated=bool(term),
                                  truncated=bool(trunc),
                                  outcome=T.OUTCOMES.index(info["combat_outcome"]) if info["combat_outcome"]
                                  in T.OUTCOMES else 0, turn_count=int(info["turn_count"]),
                                  dtt=int(env.decisions_this_turn),
                                  counts=[int(env.counts[k]) for k in T.COUNT_KEYS],
                                  parts=rp["parts"], ret=rp["ret"]))
            steps += 1
            if term or trunc:
                end_info = {k: v for k, v in info.items() if k.startswith(("combat_end_", "polybots_", "combat_outcome",
                                                                             "combat_league"))
                            and isinstance(v, (int, float, str, bool))}
                break
        self.state_index()  # the final state (after the last decision), unless an observation captured it already
        return dict(steps=steps, end_info=end_info, refused=refused)

    def pack(self) -> Dict[str, np.ndarray]:
        A: Dict[str, np.ndarray] = {}
        S = self.states
        if len(S) != len(self.plays) + 1 or [p["state"] for p in self.plays] != list(range(len(self.plays))):
            raise RuntimeError(f"trace invariant broken: {len(S)} states for {len(self.plays)} plays")
        A["s_tiles"] = np.stack([s["tiles"] for s in S]).astype(np.int16)
        A["s_scalars"] = np.stack([s["scalars"] for s in S]).astype(np.int32)
        A["s_players"] = np.stack([s["players"] for s in S]).astype(np.int64)
        A["s_tech"] = np.stack([s["tech"] for s in S]).astype(np.int16)
        A["s_moves_off"], A["s_moves"] = T.pack_csr([s["moves"] for s in S], np.int32, 6)
        _, A["s_previews"] = T.pack_csr([s["previews"] for s in S], np.int16, 4)
        blank = (np.full((29, 121), -1, np.int16), np.full(3, -1, np.int32), np.full((4, 4), -1, np.int64),
                 np.full(51, -1, np.int16))
        for j, k in enumerate(("tiles", "scalars", "players", "tech")):
            A[f"s_other_{k}"] = np.stack([(s["other"] or blank)[j] for s in S]).astype(blank[j].dtype)
        A["s_other_present"] = np.array([s["other"] is not None for s in S])
        A["s_progression"] = np.stack([s["progression"] for s in S]).astype(np.int32)
        A["s_city_work"] = np.stack([s["city_work"] for s in S]).astype(np.int16)
        A["s_status"] = np.array([s["status"] for s in S], np.uint8)
        A["s_winner"] = np.array([s["winner"] for s in S], np.int32)
        A["s_turns_ended"] = np.array([s["turns_ended"] for s in S], np.int16)
        A["s_kills"] = np.array([s["kills"] for s in S], np.int16)
        P = self.plays
        A["d_seat"] = np.array([p["seat"] for p in P], np.int8)
        A["d_row"] = np.array([p["row"] for p in P], np.int32)
        A["d_kind"] = np.array([p["kind"] for p in P], np.int16)
        A["d_source"] = np.array([p["source"] for p in P], np.int8)
        A["d_state"] = np.array([p["state"] for p in P], np.int32)
        O = self.obs
        A["o_state"] = np.array([o["state"] for o in O], np.int32)
        A["o_turns"] = np.array([o["turns"] for o in O], np.int16)
        A["o_attach"] = np.array([o["attach"] for o in O], np.int32)
        A["o_valid_any"] = np.array([o["valid_any"] for o in O], bool)
        A["o_returned"] = np.array([o["returned"] for o in O], bool)
        A["o_priv_fresh"] = np.array([o["priv_fresh"] for o in O], bool)
        A["o_obs_off"], A["o_obs_idx"], A["o_obs_val"] = T.pack_sparse([o["vec"] for o in O])
        A["o_ids_off"], A["o_ids"] = T.pack_csr([o["ids"] for o in O], np.int64)
        _, A["o_feats"] = T.pack_csr([o["feats"] for o in O], np.float32, 161)
        A["o_i2r_off"], A["o_i2r_gid"] = T.pack_csr([[g for g, _ in o["i2r"]] for o in O], np.int64)
        _, A["o_i2r_raw"] = T.pack_csr([[r for _, r in o["i2r"]] for o in O], np.int32)
        A["o_ai_off"], A["o_arena_index"] = T.pack_csr([o["arena_index"] for o in O], np.int32)
        A["o_priv_off"], A["o_priv_idx"], A["o_priv_val"] = T.pack_sparse([o["priv"] for o in O])
        AT = self.attaches
        A["a_state"] = np.array([a["state"] for a in AT], np.int32)
        A["a_role"] = np.array([a["role"] for a in AT], np.int8)
        A["a_turns"] = np.array([a["turns"] for a in AT], np.int16)
        A["a_planes_off"], A["a_planes_idx"], A["a_planes_val"] = T.pack_sparse([a["planes"] for a in AT])
        A["a_scalars"] = (np.stack([a["scalars"] for a in AT]) if AT else np.zeros((0, 240))).astype(np.float32)
        A["a_legal_off"], A["a_legal"] = T.pack_csr([a["legal"] for a in AT], np.float32, 110)
        A["a_digest"] = np.array([np.frombuffer(a["digest"], np.uint8) for a in AT], np.uint8).reshape(-1, 16)
        A["a_group_digest"] = np.array([[np.frombuffer(g, np.uint8) for g in a["groups"]] for a in AT],
                                       np.uint8).reshape(-1, len(T.MEMORY_GROUPS), 16)
        Q = self.opp_rows
        A["q_state"] = np.array([q["state"] for q in Q], np.int32)
        A["q_gid"] = np.array([q["gid"] for q in Q], np.int64)
        A["q_obs_off"], A["q_obs_idx"], A["q_obs_val"] = T.pack_sparse([q["vec"] for q in Q])
        A["q_ids_off"], A["q_ids"] = T.pack_csr([q["ids"] for q in Q], np.int64)
        _, A["q_feats"] = T.pack_csr([q["feats"] for q in Q], np.float32, 161)
        _, A["q_probs"] = T.pack_csr([q["probs"] for q in Q], np.float32)
        A["c_play"] = np.array([c["play"] for c in self.champ], np.int32)
        A["c_triple"] = np.array([c["triple"] for c in self.champ], np.int32).reshape(-1, 3)
        R = self.rows
        A["k_obs"] = np.array([r["obs"] for r in R], np.int32)
        A["k_gid"] = np.array([r["gid"] for r in R], np.int64)
        A["k_slot"] = np.array([r["slot"] for r in R], np.int16)
        A["k_row"] = np.array([r["row"] for r in R], np.int32)
        A["k_play_range"] = np.array([r["play_range"] for r in R], np.int32).reshape(-1, 2)
        A["k_reward"] = np.array([r["reward"] for r in R], np.float64)
        A["k_terminated"] = np.array([r["terminated"] for r in R], bool)
        A["k_truncated"] = np.array([r["truncated"] for r in R], bool)
        A["k_outcome"] = np.array([r["outcome"] for r in R], np.int8)
        A["k_turn_count"] = np.array([r["turn_count"] for r in R], np.int16)
        A["k_dtt"] = np.array([r["dtt"] for r in R], np.int16)
        A["k_counts"] = np.array([r["counts"] for r in R], np.int32).reshape(-1, len(T.COUNT_KEYS))
        for k in ("outcome_reward", "shaping", "events", "potential"):
            A[f"k_{k}"] = np.array([r["ret"][k] for r in R], np.float64)
        names = sorted({k for r in R for k in r["parts"]})
        self.term_names = names
        A["k_terms"] = np.array([[r["parts"].get(k, 0.0) for k in names] for r in R], np.float64).reshape(len(R), -1)
        A["k_term_present"] = np.array([[k in r["parts"] for k in names] for r in R], bool).reshape(len(R), -1)
        return A


def _tribes(env) -> list:
    info = getattr(env, "episode_info", {}) or {}
    mine, theirs = info.get("polybots_learner_tribe"), info.get("polybots_opponent_tribe")
    if mine is None or theirs is None:
        return []
    return [int(mine), int(theirs)] if int(env.learner_seat) == 1 else [int(theirs), int(mine)]


def setup_env():
    """The coach-v1 env with the recorder's league stub (call once per process)."""
    for k in ("ENGINE_FAST_RULES", "POLYVISION_POLYBOTS_RULES_JSON"):
        if os.environ.get(k):
            raise SystemExit(f"{k} is set: the recorder never reads rule files (unset it; engine_fast 0.2.0 carries "
                             "its rules and the adapter's ids match them)")
    for k, v in COACH_ENV.items():
        os.environ[k] = v
    os.chdir(REPO_ROOT)
    from pol_env.Tribes.py import polybots_env as pe
    from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata

    pe.use_checkpoint_interface(read_checkpoint_metadata(str(ALLFEAT_1M)))
    have_champion = bool(os.environ.get("KEVINZ_CHAMPION_WEIGHTS"))
    if not have_champion:
        os.environ.pop("POLYVISION_COMBAT_LEAGUE_SCRIPTED", None)
    league = ForcedLeague()
    env = pe.PolybotsCombatEnv(league=league, privileged_obs=True)
    return pe, env, league, have_champion


class Session:
    """One legacy env (one JVM) with the recorder installed; plays any number of GameSpecs."""

    def __init__(self):
        import torch

        torch.set_num_threads(1)
        self.pe, self.env, self.league, self.have_champion = setup_env()
        self.rec = Recorder(self.env, self.pe)
        self.champions: Dict[str, object] = {}
        self.snapshots: Dict[str, object] = {}
        c = self.env.config
        self.defaults = dict(max_turns=c.max_turns, max_decisions=c.max_decisions,
                             max_decisions_per_turn=c.max_decisions_per_turn)
        from pol_env.Tribes.py.batched.spec import engine_pin

        self.pin = engine_pin()

    def play(self, spec: GameSpec, learner=None, limit_steps: int = 5000):
        """(arrays, meta, result) of one game; `learner` defaults to the spec's policy."""
        pe, env, league, rec = self.pe, self.env, self.league, self.rec
        if spec.opponent.startswith("champion") and not self.have_champion:
            raise RuntimeError("champion games need KEVINZ_CHAMPION_WEIGHTS")
        for k, v in self.defaults.items():
            setattr(env.config, k, v if getattr(spec, k) is None else getattr(spec, k))
        league.next_seat = spec.learner_seat
        league.next_snapshot = None
        env.league_scripted_prob = 0.0
        if spec.opponent.startswith("champion"):
            name = "champion_polybots:sample" if spec.opponent.endswith(":sample") else "champion_polybots"
            if name not in self.champions:
                self.champions[name] = pe.make_kevinz_seat(name, env.ef, env.config.size)
            env.kevinz_spec, env._kevinz = name, self.champions[name]
            rec.wrap_champion(env._kevinz)
            env.league_scripted_prob = 1.0
        elif spec.opponent == "snapshot":
            if spec.snapshot not in self.snapshots:
                self.snapshots[spec.snapshot] = pe.load_snapshot(spec.snapshot, env.encoder, memo=False)
                rec.wrap_snapshot(self.snapshots[spec.snapshot])
            league.next_snapshot = self.snapshots[spec.snapshot]
        elif spec.opponent != "rush":
            raise ValueError(f"opponent {spec.opponent!r}")
        learner = learner or LearnerPolicy(spec.learner, env, spec.seed)
        rec.active = True
        try:
            result = rec.play_game(spec, learner, max_steps=limit_steps)
        finally:
            rec.active = False
        arrays = rec.pack()
        short = lambda p: Path(p).name if p else ""  # noqa: E731
        meta = dict(self.pin, size=int(env.config.size), map_seed=spec.seed, map=1, learner_seat=spec.learner_seat,
                    learner_tribe=LEARNER_TRIBE, opponent=spec.opponent, snapshot=short(spec.snapshot),
                    snapshot_path=_repo_relative(spec.snapshot),
                    learner=spec.learner.split(":")[0] + (":" + short(spec.learner.split(":", 1)[1])
                                                          if ":" in spec.learner else ""),
                    tag=spec.tag, tribes=_tribes(env),
                    episode_info={k: v for k, v in getattr(env, "episode_info", {}).items()
                                  if isinstance(v, (int, float, str))},
                    config={k: getattr(env.config, k) for k in ("max_turns", "max_decisions",
                                                                "max_decisions_per_turn", "action_limit", "mode")},
                    env_vars={k: os.environ.get(k) for k in COACH_ENV},
                    engine_names=pe.engine_names(env.ef), interface=env.encoder.info_metadata(),
                    reward_weights=env.reward.weights, reward_terms=rec.term_names,
                    reward_check_failures=rec.reward_check_failures,
                    priv_rereturn_mismatch=rec.priv_rereturn_mismatch, steps=result["steps"],
                    end_info=result["end_info"], refused=result["refused"], sources=list(T.SOURCES),
                    outcomes=list(T.OUTCOMES), count_keys=list(T.COUNT_KEYS), memory_groups=list(T.MEMORY_GROUPS),
                    spec=dict(asdict(spec), learner=spec.learner.split(":")[0], snapshot=short(spec.snapshot)))
        return arrays, meta, result

    def close(self):
        self.env.close()


def _repo_relative(path) -> str:
    """A checkpoint path relative to the repository when it lies inside it (traces may be committed as fixtures)."""
    if not path:
        return ""
    p = Path(os.path.abspath(path))
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def resolve_checkpoint(path: str) -> str:
    if not path:
        return ""
    p = Path(path)
    return str(p if p.is_absolute() else REPO_ROOT / p)


def spec_from_meta(meta: dict) -> GameSpec:
    """The GameSpec a trace was recorded with (the learner is replaced by the trace's own actions)."""
    sp = dict(meta["spec"])
    sp["snapshot"] = resolve_checkpoint(meta.get("snapshot_path", ""))
    sp["learner"] = "forced"
    return GameSpec(**sp)


class ForcedLearner:
    """Replays a trace's learner actions (gid, slot) in order."""

    def __init__(self, gids, slots):
        self.gids, self.slots, self.k = [int(g) for g in gids], [int(s) for s in slots], 0

    def choose(self, env, obs, info):
        if self.k >= len(self.gids):
            raise RuntimeError("the replayed game asks for more learner actions than the trace has")
        out = self.gids[self.k], self.slots[self.k]
        self.k += 1
        return out


def record(specs: List[GameSpec], out_dir: Path, prefix: str, limit_steps: int = 5000, verbose: bool = True,
           skip_existing: bool = False, first_index: int = 0) -> List[Path]:
    sess = Session()
    written = []
    for i, spec in enumerate(specs):
        path = out_dir / f"{prefix}_{first_index + i:03d}_{spec.seed}.npz"
        if skip_existing and path.exists():
            written.append(path)
            continue
        if spec.opponent.startswith("champion") and not sess.have_champion:
            print(f"[record] skip {spec}: KEVINZ_CHAMPION_WEIGHTS is not set")
            continue
        t0 = time.perf_counter()
        arrays, meta, result = sess.play(spec, limit_steps=limit_steps)
        T.save_trace(path, arrays, meta)
        written.append(path)
        rec = sess.rec
        if verbose:
            print(f"[record] {path.name}: {result['steps']} learner rows, {len(rec.plays)} decisions, "
                  f"{len(rec.attaches)} attaches, {len(rec.opp_rows)} snapshot rows, {len(rec.champ)} champion, "
                  f"outcome {result['end_info'].get('combat_outcome', '?')}, reward check failures "
                  f"{rec.reward_check_failures}, {path.stat().st_size / 1e6:.2f} MB, "
                  f"{time.perf_counter() - t0:.1f} s", flush=True)
    sess.close()
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=("smoke", "full", "edge"), required=True)
    ap.add_argument("--out", default=None, help="output directory (default runs/positions/batched/<set>)")
    ap.add_argument("--games", type=int, default=None, help="only the first N games of the set")
    ap.add_argument("--start", type=int, default=0, help="skip the first N games of the set")
    ap.add_argument("--s11", default=str(S11_DEFAULT))
    ap.add_argument("--allfeat", default=str(ALLFEAT_1M))
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args(argv)
    specs = {"smoke": smoke_specs, "full": full_specs, "edge": edge_specs}[args.set](args.s11, args.allfeat)
    specs = specs[args.start:]
    if args.games is not None:
        specs = specs[:args.games]
    out = Path(args.out) if args.out else T.TRACE_ROOT / args.set
    paths = record(specs, out, args.set, limit_steps=args.max_steps, skip_existing=args.skip_existing,
                   first_index=args.start)
    print(json.dumps({"set": args.set, "written": [str(p) for p in paths]}, indent=1))


if __name__ == "__main__":
    main()
