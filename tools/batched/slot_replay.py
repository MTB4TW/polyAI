"""Replay golden traces through the slot machine (batched-pipeline plan M2, gate L1).

Every trace game runs in its own slot of ONE shared EngineBatch, all games in lockstep (one batched engine step per
round), with the trace's learner actions forced, the trace's opponent (rush / champion / champion:sample /
league snapshot), seat, seed, config overrides and fault injection (meta["injected_obs"]). Compared per game,
exactly (bitwise for floats):

- every engine decision of both seats: (seat, engine row, source) against d_seat / d_row / d_source;
- every learner row: reward, terminated, truncated, outcome, turn_count, decisions_this_turn (E8), counters
  (auto_end_turn, deferred_capture, opponent_moves);
- every observation point (each `_observe`, auto-EndTurn states included): valid.any(), obs vector, ids[:n],
  feats[:n], id_to_raw, arena_index;
- every returned observation's privileged obs;
- end_info and the reset's episode_info.

    PATH=<jdk11>/bin:$PATH POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots \\
        .venv/bin/python tools/batched/slot_replay.py --trace-set smoke edge
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.batched import traces as T  # noqa: E402
from tools.batched.compare import diff_report  # noqa: E402


def setup_coach_process() -> bool:
    """The recorder's process settings (COACH_ENV, the allfeat 1M interface) without building a legacy env.
    Returns whether champion games can run (KEVINZ_CHAMPION_WEIGHTS set)."""
    from tools.batched import record_traces as RT

    for k in ("ENGINE_FAST_RULES", "POLYVISION_POLYBOTS_RULES_JSON"):
        if os.environ.get(k):
            raise SystemExit(f"{k} is set: parity runs never read rule files")
    for k, v in RT.COACH_ENV.items():
        os.environ[k] = v
    os.chdir(REPO_ROOT)
    from pol_env.Tribes.py import polybots_env as pe
    from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata

    pe.use_checkpoint_interface(read_checkpoint_metadata(str(RT.ALLFEAT_1M)))
    have = bool(os.environ.get("KEVINZ_CHAMPION_WEIGHTS"))
    if not have:
        os.environ.pop("POLYVISION_COMBAT_LEAGUE_SCRIPTED", None)
    return have


class SlotReplay:
    """A shard of G slots set up like record_traces.Session, one GameSpec per slot."""

    def __init__(self, G: int, workers: int = 1, modes: Optional[dict] = None, encoder=None,
                 share_encoder: bool = False, deciders=None, snapshot_pool: bool = False):
        from tools.batched import record_traces as RT
        from pol_env.Tribes.py.batched import slot_machine as SM
        from pol_env.Tribes.py.batched.scheduler import LockstepScheduler

        self.RT = RT
        self.leagues = [RT.ForcedLeague() for _ in range(G)]
        self.machine, self.encoder = SM.build_shard(G, workers=workers, encoder=encoder, leagues=self.leagues,
                                                    privileged_obs=True, modes=modes, deciders=deciders,
                                                    share_encoder=share_encoder, snapshot_pool=snapshot_pool)
        self.sched = LockstepScheduler(self.machine)
        self.G = G
        c = self.machine.slots[0].config
        self.defaults = dict(max_turns=c.max_turns, max_decisions=c.max_decisions,
                             max_decisions_per_turn=c.max_decisions_per_turn)
        self.snapshots: Dict[tuple, object] = {}
        self.champion = SM.SharedChampion()

    def configure(self, i: int, spec, injected: Sequence[int] = ()):
        from pol_env.Tribes.py import polybots_env as pe

        env = self.machine.slots[i]
        league = self.leagues[i]
        for k, v in self.defaults.items():
            setattr(env.config, k, v if getattr(spec, k) is None else getattr(spec, k))
        league.next_seat = spec.learner_seat
        league.next_snapshot = None
        env.league_scripted_prob = 0.0
        if spec.opponent.startswith("champion"):
            name = "champion_polybots:sample" if spec.opponent.endswith(":sample") else "champion_polybots"
            env.kevinz_spec, env._kevinz = name, self.champion.seat(name)
            env.league_scripted_prob = 1.0
        elif spec.opponent == "snapshot":
            key = (i, spec.snapshot)
            if key not in self.snapshots:
                pool = getattr(self.machine, "snapshot_pool", None)
                self.snapshots[key] = (pool.slot_copy(spec.snapshot) if pool is not None
                                       else pe.load_snapshot(spec.snapshot, env.encoder, memo=False))
            league.next_snapshot = self.snapshots[key]
        elif spec.opponent != "rush":
            raise ValueError(f"opponent {spec.opponent!r}")
        env.move_log = []
        env.obs_log = []
        inject = set(int(x) for x in injected)

        def hook(e, inject=inject):
            k = len(e.obs_log)
            if k in inject:
                e._enc = e._enc._replace(valid=np.zeros_like(e._enc.valid))
            enc, tr = e._enc, e._tr
            n = int(enc.valid.sum())
            e.obs_log.append(dict(valid_any=bool(enc.valid.any()), vec=np.array(enc.vec), ids=np.array(enc.ids[:n]),
                                  feats=np.array(enc.feats[:n]),
                                  i2r=np.array(list(enc.id_to_raw.items()), dtype=np.int64).reshape(-1, 2),
                                  arena_index=np.array(list(tr.arena_index), dtype=np.int32)))

        env.observe_hook = hook

    def options(self, spec) -> dict:
        RT = self.RT
        options = {"map_seed": T.check_seed(spec.seed), "learner_seat": spec.learner_seat, "map": 1,
                   "learner_tribe": RT.LEARNER_TRIBE}
        if not spec.opponent.startswith("champion"):
            options["opponent_tribe"] = RT.OPPONENT_TRIBES[spec.seed % len(RT.OPPONENT_TRIBES)]
        return options

    def play(self, specs, gid_lists, injected_lists=None) -> List[dict]:
        """Play specs[j] in slot j (len(specs) <= G) with forced learner gids; returns per-game logs."""
        n = len(specs)
        injected_lists = injected_lists or [()] * n
        for j in range(n):
            self.configure(j, specs[j], injected_lists[j])
        res = self.sched.reset_slots(range(n), [s.seed for s in specs], [self.options(s) for s in specs])
        logs = [dict(rows=[], returned=[len(self.machine.slots[j].obs_log) - 1], priv=[res[j][1]["privileged_obs"]],
                     episode_info={k: v for k, v in self.machine.slots[j].episode_info.items()
                                   if isinstance(v, (int, float, str))}, end_info={}) for j in range(n)]
        k = [0] * n
        active = [j for j in range(n)]
        while active:
            acts = []
            for j in active:
                if k[j] >= len(gid_lists[j]):
                    raise RuntimeError(f"slot {j}: the game asks for more learner actions than the trace has")
                acts.append(int(gid_lists[j][k[j]]))
                k[j] += 1
            out = self.sched.step_slots(np.array(acts, dtype=np.int64), which=active)
            nxt = []
            for j in active:
                env = self.machine.slots[j]
                obs, r, term, trunc, info = out[j]
                logs[j]["rows"].append(dict(reward=float(r), terminated=bool(term), truncated=bool(trunc),
                                            outcome=T.OUTCOMES.index(info["combat_outcome"])
                                            if info["combat_outcome"] in T.OUTCOMES else 0,
                                            turn_count=int(info["turn_count"]), dtt=int(env.decisions_this_turn),
                                            counts=[int(env.counts[c]) for c in T.COUNT_KEYS]))
                last = len(env.obs_log) - 1
                if logs[j]["returned"][-1] != last:
                    logs[j]["returned"].append(last)
                    logs[j]["priv"].append(info["privileged_obs"])
                if term or trunc:
                    logs[j]["end_info"] = {kk: v for kk, v in info.items()
                                           if kk.startswith(("combat_end_", "polybots_", "combat_outcome",
                                                             "combat_league"))
                                           and isinstance(v, (int, float, str, bool))}
                else:
                    nxt.append(j)
            active = nxt
        for j in range(n):
            env = self.machine.slots[j]
            logs[j]["moves"] = list(env.move_log)
            logs[j]["obs"] = list(env.obs_log)
            logs[j]["used"] = k[j]
        return logs


def compare_game(rep, tr, log) -> None:
    """Everything listed in the module docstring, exactly."""
    w = tr.where()
    D = tr.n_plays
    mv = log["moves"]
    seat = np.array([m[0] for m in mv], dtype=np.int8)
    row = np.array([m[1] for m in mv], dtype=np.int32)
    src = np.array([T.SOURCE[m[2]] for m in mv], dtype=np.int8)
    rep.add(diff_report("plays.seat", tr["d_seat"], seat, where=w))
    rep.add(diff_report("plays.row", tr["d_row"], row, where=w))
    # the recorder labels a snapshot's heuristic fallback "opp_snapshot" too (PolicySeat.move)
    rep.add(diff_report("plays.source", tr["d_source"], src, where=w))
    rows = log["rows"]
    K = len(tr["k_gid"])
    rep.checked += 1
    if len(rows) != K or log["used"] != K:
        rep.fail(f"{w}: {len(rows)} learner rows (used {log['used']} actions), trace has {K}")
        return
    rep.add(diff_report("k_reward", tr["k_reward"], np.array([r["reward"] for r in rows], np.float64), where=w))
    for key, dt in (("terminated", bool), ("truncated", bool), ("outcome", np.int8), ("turn_count", np.int16),
                    ("dtt", np.int16)):
        rep.add(diff_report(f"k_{key}", tr[f"k_{key}"], np.array([r[key] for r in rows], dtype=dt), where=w))
    rep.add(diff_report("k_counts", tr["k_counts"], np.array([r["counts"] for r in rows], np.int32), where=w))
    obs = log["obs"]
    O = len(tr["o_state"])
    rep.checked += 1
    if len(obs) != O:
        rep.fail(f"{w}: {len(obs)} observation points, trace has {O}")
        return
    rep.add(diff_report("o_valid_any", tr["o_valid_any"], np.array([o["valid_any"] for o in obs]), where=w))
    for o in range(O):
        ow = tr.where(obs=o)
        rep.add(diff_report("o_obs", tr.sparse_vec("o_obs", o, 22423).view(np.uint32),
                            obs[o]["vec"].view(np.uint32), where=ow))
        rep.add(diff_report("o_ids", tr.csr("o_ids", o), obs[o]["ids"], where=ow))
        a, b = int(tr["o_ids_off"][o]), int(tr["o_ids_off"][o + 1])
        rep.add(diff_report("o_feats", tr["o_feats"][a:b].view(np.uint32), obs[o]["feats"].view(np.uint32),
                            where=ow))
        a, b = int(tr["o_i2r_off"][o]), int(tr["o_i2r_off"][o + 1])
        i2r = np.stack([tr["o_i2r_gid"][a:b].astype(np.int64), tr["o_i2r_raw"][a:b].astype(np.int64)], 1)
        rep.add(diff_report("o_i2r", i2r.reshape(-1, 2), obs[o]["i2r"].reshape(-1, 2), where=ow))
        rep.add(diff_report("o_arena_index", tr.csr("o_arena_index", o, "o_ai_off"), obs[o]["arena_index"],
                            where=ow))
    returned = np.flatnonzero(tr["o_returned"])
    rep.add(diff_report("o_returned", returned.astype(np.int64), np.array(log["returned"], np.int64), where=w))
    if len(returned) == len(log["returned"]):
        for j, o in enumerate(returned):
            rep.add(diff_report("o_priv", tr.sparse_vec("o_priv", int(o), 22423).view(np.uint32),
                                np.asarray(log["priv"][j], np.float32).view(np.uint32), where=tr.where(obs=int(o))))
    for key in ("end_info", "episode_info"):
        rep.checked += 1
        a, b = tr.meta.get(key), log[key]
        if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True):
            rep.fail(f"{w}: {key} differs: {str(b)[:300]} vs trace {str(a)[:300]}")
    del D


def replay_traces(traces, G: Optional[int] = None, workers: int = 1, modes: Optional[dict] = None,
                  have_champion: Optional[bool] = None, encoder=None, rep=None, sr: Optional[SlotReplay] = None):
    """Replay `traces` through one shard (all games at once, or in waves of G). Returns the Report."""
    from tools.batched.record_traces import spec_from_meta
    from tools.batched.replay_parity import Report

    rep = rep or Report(component="slot_machine", impl="legacy")
    if have_champion is None:
        have_champion = bool(os.environ.get("KEVINZ_CHAMPION_WEIGHTS"))
    todo = []
    for tr in traces:
        spec = spec_from_meta(tr.meta)
        if spec.opponent.startswith("champion") and not have_champion:
            rep.skipped.append(f"{tr.path.name}: champion game without KEVINZ_CHAMPION_WEIGHTS")
            continue
        todo.append((tr, spec))
    if not todo:
        return rep
    t0 = time.perf_counter()
    if sr is None:
        sr = SlotReplay(int(G or len(todo)), workers=workers, modes=modes, encoder=encoder)
    G = sr.G
    replay_traces.last = sr
    for a in range(0, len(todo), G):
        wave = todo[a:a + G]
        logs = sr.play([s for _, s in wave], [tr["k_gid"] for tr, _ in wave],
                       [tr.meta.get("injected_obs", []) for tr, _ in wave])
        for (tr, _), log in zip(wave, logs):
            rep.traces += 1
            compare_game(rep, tr, log)
    rep.seconds = time.perf_counter() - t0
    rep.extra["stats"] = dict(sr.machine.stats)
    return rep


def live_specs(n: int, base_seed: int = 31000, snapshot: str = "") -> list:
    """n fresh games (data seeds >= 31000): every opponent kind x both seats x scripted learners, with some short
    games (turn / decision limits, a small per-turn cap) so truncation and the cap paths recur."""
    from tools.batched.record_traces import ALLFEAT_1M, GameSpec

    snapshot = snapshot or str(ALLFEAT_1M)
    opponents = ["rush", "champion", "champion:sample", "snapshot"]
    learners = ["random", "attack", "economy", "noend"]
    out = []
    for i in range(n):
        opp = opponents[i % 4]
        learner = learners[(i // 4) % 4]
        variant = (i // 16) % 4
        kw = {}
        if variant == 1:
            kw["max_turns"] = 4
        elif variant == 2:
            kw["max_decisions"] = 60
        elif learner == "noend" or variant == 3:
            kw["max_decisions_per_turn"] = 6
        out.append(GameSpec(T.check_seed(base_seed + i), 1 + (i // 2) % 2, opp, learner,
                            snapshot=snapshot if opp == "snapshot" else "", tag=f"live_{i}", **kw))
    return out


def record_live(specs) -> list:
    """Record specs with the legacy env (record_traces.Session, its own JVM) into in-memory Traces."""
    from tools.batched.record_traces import Session

    sess = Session()
    out = []
    try:
        for sp in specs:
            if sp.opponent.startswith("champion") and not sess.have_champion:
                continue
            arrays, meta, _ = sess.play(sp)
            meta = dict(meta, trace_version=T.TRACE_VERSION)
            out.append(T.Trace(Path(f"live_{sp.seed}.npz"), arrays, json.loads(json.dumps(meta))))
    finally:
        sess.close()
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trace-set", nargs="*", default=["smoke"])
    p.add_argument("--slots", type=int, default=0, help="slots per shard (0: one slot per trace)")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--champion-mode", default="exact")
    p.add_argument("--snapshot-mode", default="batch1")
    p.add_argument("--live", type=int, default=0, help="also record N fresh legacy games and replay them")
    p.add_argument("--live-seed", type=int, default=31000)
    a = p.parse_args(argv)
    traces = []
    if a.live:
        t0 = time.perf_counter()
        traces += record_live(live_specs(a.live, a.live_seed))
        print(f"[live] recorded {len(traces)} legacy games in {time.perf_counter() - t0:.0f} s", flush=True)
    have = setup_coach_process()
    traces += [t for s in a.trace_set for t in T.iter_traces(s)]
    if a.limit:
        traces = traces[:a.limit]
    rep = replay_traces(traces, G=a.slots or None, workers=a.workers, have_champion=have,
                        modes={"champion": a.champion_mode, "snapshot": a.snapshot_mode})
    print(rep)
    print({k: v for k, v in rep.extra.get("stats", {}).items()})
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
