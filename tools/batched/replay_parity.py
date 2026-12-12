"""Replay golden traces through a component and report the first mismatch (batched-pipeline plan, milestone M0b).

    replay(component, impl, trace_set) -> Report

Components and the implementations available now (later milestones register `vec` ones with `register`):

  engine      legacy: each game replayed alone in a 1-slot Batch; vec: replayed inside a large EngineBatch
              (G slots, random slots, random filler games, optionally step_table) -- the L0 machinery
  pbx         legacy: polybots_extra on the trace's raw arrays with per-seat memories rebuilt in order; planes,
              scalars, legal columns and the memory digest after every attach point (both roles)
  pbx.<group> the same, compared only on that group's planes / scalars / legal columns
  rush        legacy: rush_move with the game's rush rng (default_rng(map_seed)) on every rush decision
  champion    legacy: the numpy champion on every champion decision (needs KEVINZ_CHAMPION_WEIGHTS)
  encode      legacy: translate + polybots_extra + the Tribes wrapper's encoder at every learner observation
              point (obs, ids, feats, id_to_raw, arena_index) -- starts the JVM
  privileged  legacy: merge_views + encoder.array at every returned learner observation point -- starts the JVM
  snapshot    legacy: the league snapshot (PolicySeat, batch-1 forward) on every snapshot decision -- JVM
  legacy_env  legacy: the whole legacy env re-run with the trace's learner actions forced and every recorded array
              compared (the M0b gate: zero mismatches on `smoke`) -- starts the JVM

A mismatch is reported with its trace coordinates (file, seed, seat, state / decision / observation index) and,
through spec.py, the decoded observation index or legal-feature name.

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python tools/batched/replay_parity.py \\
        --component pbx --trace-set smoke
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.batched import traces as T  # noqa: E402
from tools.batched.compare import DiffReport, diff_report  # noqa: E402


@dataclass
class Report:
    component: str
    impl: str
    traces: int = 0
    checked: int = 0
    mismatches: List[str] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    seconds: float = 0.0
    extra: Dict[str, object] = field(default_factory=dict)
    max_report: int = 20
    bitwise_diffs: List[str] = field(default_factory=list)  # equal by value, not by bits (signed zeros): info only

    @property
    def ok(self) -> bool:
        return not self.mismatches

    def add(self, rep: DiffReport):
        self.checked += 1
        if rep.ok and rep.bitwise_equal is False:
            if len(self.bitwise_diffs) < self.max_report:
                self.bitwise_diffs.append(str(rep))
            self.extra["bitwise_only_diffs"] = int(self.extra.get("bitwise_only_diffs", 0)) + 1
        if not rep.ok and len(self.mismatches) < self.max_report:
            self.mismatches.append(str(rep))
        elif not rep.ok:
            self.extra["more_mismatches"] = int(self.extra.get("more_mismatches", 0)) + 1

    def fail(self, msg: str):
        if len(self.mismatches) < self.max_report:
            self.mismatches.append(msg)
        else:
            self.extra["more_mismatches"] = int(self.extra.get("more_mismatches", 0)) + 1

    def __str__(self) -> str:
        head = (f"[{self.component}/{self.impl}] {'OK' if self.ok else 'MISMATCH'}: {self.traces} traces, "
                f"{self.checked} comparisons, {len(self.mismatches)} mismatches, {self.seconds:.1f} s")
        lines = [head]
        if self.mismatches:
            lines.append("first mismatch:\n" + self.mismatches[0])
            lines.extend(self.mismatches[1:5])
        for s in self.skipped[:5]:
            lines.append(f"skipped: {s}")
        if self.bitwise_diffs:
            lines.append("equal by value but not bitwise (signed zeros; info):\n" + self.bitwise_diffs[0])
        for k, v in self.extra.items():
            lines.append(f"{k}: {v}")
        return "\n".join(lines)


_IMPLS: Dict[Tuple[str, str], Callable] = {}


def register(component: str, impl: str):
    def deco(fn):
        _IMPLS[(component, impl)] = fn
        return fn
    return deco


def replay(component: str, impl: str = "legacy", trace_set="smoke", **kw) -> Report:
    key = (component.split(".")[0] if component.startswith("pbx.") else component, impl)
    if key not in _IMPLS:
        raise KeyError(f"no replay for {component}/{impl}; known: {sorted(_IMPLS)}")
    traces = list(T.iter_traces(trace_set))
    rep = Report(component, impl, traces=len(traces))
    t0 = time.perf_counter()
    _IMPLS[key](traces, rep, component=component, **kw)
    rep.seconds = time.perf_counter() - t0
    return rep


# --- engine (L0) ----------------------------------------------------------------------------------------------

STATE_KEYS = (("s_tiles", "tiles"), ("s_scalars", "scalars"), ("s_players", "players"), ("s_tech", "tech"))


def compare_state(rep: Report, tr: T.Trace, s: int, live: dict, where: str):
    """live: tiles/scalars/players/tech/moves/previews/status/winner (+ other_*, progression, city_work)."""
    d = tr.data
    for k, name in STATE_KEYS:
        rep.add(diff_report(name, d[k][s], live[name], kind="tiles" if name == "tiles" else "generic", where=where))
    rep.add(diff_report("moves", tr.state_moves(s), live["moves"], where=where))
    rep.add(diff_report("previews", tr.state_previews(s), live["previews"], where=where))
    rep.add(diff_report("status", d["s_status"][s:s + 1], np.asarray([live["status"]], np.uint8), where=where))
    rep.add(diff_report("winner", d["s_winner"][s:s + 1], np.asarray([live["winner"]], np.int32), where=where))
    if "other_tiles" in live and bool(d["s_other_present"][s]):
        for k in ("tiles", "scalars", "players", "tech"):
            rep.add(diff_report(f"other_{k}", d[f"s_other_{k}"][s], live[f"other_{k}"],
                                kind="tiles" if k == "tiles" else "generic", where=where))
    if "progression" in live:
        rep.add(diff_report("progression", d["s_progression"][s], live["progression"], where=where))
        rep.add(diff_report("city_work", d["s_city_work"][s], live["city_work"], where=where))


def _slot_live(tick, i: int, other: bool, extras: bool) -> dict:
    a, b = int(tick.moves_off[i]), int(tick.moves_off[i + 1])
    out = dict(tiles=tick.tiles[i], scalars=tick.scalars[i], players=tick.players[i], tech=tick.tech[i],
               moves=tick.moves[a:b], previews=tick.previews[a:b], status=int(tick.status[i]),
               winner=int(tick.winner[i]))
    if other:
        o = tick.other()
        out.update(other_tiles=o.tiles[i], other_scalars=o.scalars[i], other_players=o.players[i],
                   other_tech=o.tech[i])
    if extras:
        out.update(progression=tick.progression()[i], city_work=tick.city_work()[i])
    return out


def _random_rows(tick, rng, never_kinds) -> np.ndarray:
    """A uniform legal row per slot other than Resign / EndMatch (-1 when none or not playing)."""
    G = len(tick.status)
    counts = np.diff(tick.moves_off)
    rows = np.full(G, -1, np.int64)
    if int(tick.moves_off[-1]) == 0:
        return rows
    r = rng.random(int(tick.moves_off[-1]))
    r[np.isin(tick.moves[:, 0], never_kinds)] = 2.0
    slot_of = np.repeat(np.arange(G), counts)
    order = np.lexsort((r, slot_of))
    has = (counts > 0) & (tick.status == 1)
    first = order[tick.moves_off[:-1][has]]
    ok = r[first] < 2.0
    idx = np.flatnonzero(has)
    rows[idx[ok]] = first[ok] - tick.moves_off[:-1][idx[ok]]
    return rows


def replay_in_batch(traces: Sequence[T.Trace], rep: Report, G: int = 1024, workers: int = 8, seed: int = 0,
                    use_table: bool = False, other: bool = True, extras: bool = True, fillers: bool = True,
                    digests_only: bool = False):
    """Replay every trace game inside one EngineBatch of G slots at random slots (all games at once when they fit,
    else in waves), the other slots playing random filler games. Compares every state of every trace."""
    from pol_env.Tribes.py.batched.engine_batch import EngineBatch

    if digests_only:
        other = extras = True  # the digests cover the other view and the champion outputs
    eb = EngineBatch(G, workers)
    ef = eb.ef
    never = np.array([int(dict(ef.KINDS)[k]) for k in ("Resign", "EndMatch")], np.int64)
    rng = np.random.default_rng(seed)
    pending = list(traces)
    filler_seed = 40000 + 1000 * seed
    rep.extra.setdefault("ticks", 0)
    rep.extra.setdefault("filler_games", 0)
    while pending:
        wave = pending[:max(1, G // 2)]
        pending = pending[len(wave):]
        slots = rng.choice(G, size=len(wave), replace=False)
        cursor = {int(sl): 0 for sl in slots}
        by_slot = {int(sl): tr for sl, tr in zip(slots, wave)}
        for sl, tr in by_slot.items():
            m = tr.meta
            eb.reset([sl], [m["map_seed"]], [list(m["tribes"])], map=int(m.get("map", 1)),
                     mode=int(m["config"]["mode"]), action_limit=int(m["config"]["action_limit"]))
        free = np.setdiff1d(np.arange(G), slots)

        def reset_fillers(idx):
            nonlocal filler_seed
            if not fillers or len(idx) == 0:
                return
            tribes = [list(rng.choice(np.arange(2, 18), size=2, replace=True)) for _ in idx]
            seeds = np.arange(filler_seed, filler_seed + len(idx))
            filler_seed += len(idx)
            eb.reset(idx, seeds, tribes, map=int(rng.integers(1, 7)), mode=4, action_limit=3000)
            rep.extra["filler_games"] = int(rep.extra["filler_games"]) + len(idx)

        reset_fillers(free)
        active = set(by_slot)
        while active:
            tick = eb.fetch()
            rows = _random_rows(tick, rng, never) if fillers else np.full(G, -1, np.int64)
            rows[slots] = -1
            done = []
            for sl in sorted(active):
                tr, k = by_slot[sl], cursor[sl]
                where = tr.where(slot=sl, state=k)
                live = _slot_live(tick, sl, other and bool(tr["s_other_present"][k]), extras)
                if digests_only:
                    want = bytes(tr["s_digest"][k]) if "s_digest" in tr else T.state_digest(tr, k)
                    rep.checked += 1
                    try:
                        got = T.live_digest(live)
                    except TypeError as exc:  # a dtype change: the digest refuses to cast it away
                        rep.fail(f"{exc} at {where}")
                        got = None
                    if got is not None and want != got:
                        rep.fail(f"state digest differs at {where}")
                else:
                    compare_state(rep, tr, k, live, where)
                if k >= tr.n_plays:
                    done.append(sl)
                    continue
                rows[sl] = int(tr["d_row"][k])
            for sl in done:
                active.discard(sl)
            if not active:
                break
            if use_table:
                trows = eb.table_rows()
                table = np.full(G, -1, np.int64)
                m = rows >= 0
                table[m] = trows[tick.moves_off[:-1][m] + rows[m]]
                applied = eb.step_table(table)
            else:
                applied = eb.step(rows)
            rep.extra["ticks"] = int(rep.extra["ticks"]) + 1
            for sl in active:
                if int(applied[sl]) != 1:
                    rep.fail(f"engine did not take the trace's row {rows[sl]} at {by_slot[sl].where(slot=sl, state=cursor[sl])}"
                             f" (applied {int(applied[sl])})")
                cursor[sl] += 1
            st = eb.fetch().status if fillers else None
            if fillers:
                fin = np.flatnonzero((st != 1))
                fin = np.setdiff1d(fin, slots)
                reset_fillers(fin)


@register("engine", "legacy")
def _engine_legacy(traces, rep: Report, component="engine", **kw):
    """Each game alone in a 1-slot, 1-worker batch."""
    for t in traces:
        replay_in_batch([t], rep, G=1, workers=1, fillers=False, **kw)


@register("engine", "vec")
def _engine_vec(traces, rep: Report, component="engine", G: int = 1024, workers: int = 8, **kw):
    replay_in_batch(traces, rep, G=G, workers=workers, **kw)


# --- pbx ------------------------------------------------------------------------------------------------------

def _pbx_slices(group: Optional[str]):
    from pol_env.Tribes.py import polybots_extra as pbx

    if group is None:
        return slice(None), slice(None), slice(None)
    p = s = l = 0
    for m in pbx.group_modules():
        name = m.__name__.rsplit(".", 1)[-1]
        if name == group:
            return slice(p, p + len(m.PLANES)), slice(s, s + len(m.SCALARS)), slice(l, l + len(m.LEGAL))
        p, s, l = p + len(m.PLANES), s + len(m.SCALARS), l + len(m.LEGAL)
    raise KeyError(f"no polybots_extra group {group!r}")


class TurnCache:
    """One turn object per state (the memory's identity guard must see the same object as the env did)."""

    def __init__(self, tr: T.Trace):
        self.tr, self._t, self._o = tr, {}, {}

    def turn(self, s: int):
        if s not in self._t:
            self._t[s] = self.tr.turn(s)
        return self._t[s]

    def other(self, s: int):
        if s not in self._o:
            self._o[s] = self.tr.other_turn(s)
        return self._o[s]


class LegacyPbx:
    """The oracle: polybots_extra.compute_all with one memory dict per role, in trace order."""

    def reset(self, tr: T.Trace):
        self.mem = {0: {}, 1: {}}

    def __call__(self, turn, translation, turns_ended: int, role: int) -> dict:
        from pol_env.Tribes.py import polybots_extra as pbx

        out = pbx.compute_all(pbx.Ctx(turn=turn, tr=translation, turns_ended=int(turns_ended), memory=self.mem[role]))
        out["digest"], out["groups"] = T.memory_digest(self.mem[role])
        return out


PBX_IMPLS: Dict[str, Callable[[], object]] = {"legacy": LegacyPbx}


def pbx_points(tr: T.Trace, cache: Optional[TurnCache] = None):
    """(a, state, role, turn, translation, turns_ended) for every attach point, in order."""
    from tools import arena_bot as ab

    cache = cache or TurnCache(tr)
    for a in range(len(tr["a_state"])):
        s, role, te = int(tr["a_state"][a]), int(tr["a_role"][a]), int(tr["a_turns"][a])
        turn = cache.turn(s)
        yield a, s, role, turn, ab.translate(turn, te), te


@register("pbx", "legacy")
def _pbx(traces, rep: Report, component="pbx", impl_factory=None, **kw):
    group = component.split(".", 1)[1] if "." in component else None
    ps, ss, ls = _pbx_slices(group)
    factory = impl_factory or PBX_IMPLS[rep.impl]
    import warnings

    for tr in traces:
        impl = factory()
        impl.reset(tr)
        for a, s, role, turn, translation, te in pbx_points(tr):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # threat.py / actions.py matmul warnings (gaps B5)
                out = impl(turn, translation, te, role)
            where = tr.where(attach=a, state=s, role=role)
            planes = tr.sparse_vec("a_planes", a, 123 * 121).reshape(123, 11, 11)
            rep.add(diff_report("pbx.planes", planes[ps], np.asarray(out["planes"])[ps], kind="pbx_planes",
                                where=where))
            rep.add(diff_report("pbx.scalars", tr["a_scalars"][a][ss], np.asarray(out["scalars"])[ss],
                                kind="pbx_scalars", where=where))
            rep.add(diff_report("pbx.legal", tr.csr("a_legal", a)[:, ls], np.asarray(out["legal"])[:, ls],
                                kind="pbx_legal", where=where))
            if group in (None, "memory", "territory", "opponent", "terrain"):
                rep.checked += 1
                want = bytes(tr["a_digest"][a]) if group is None else \
                    bytes(tr["a_group_digest"][a][T.MEMORY_GROUPS.index(group)])
                got = out["digest"] if group is None else out["groups"][T.MEMORY_GROUPS.index(group)]
                if want != got:
                    rep.fail(f"memory digest{'' if group is None else ' (' + group + ')'} differs at {where}")


# --- rush / champion -------------------------------------------------------------------------------------------

@register("rush", "legacy")
def _rush(traces, rep: Report, component="rush", **kw):
    from pol_env.Tribes.py import polybots_env as pe

    src = T.SOURCE["opp_rush"]
    for tr in traces:
        plays = np.flatnonzero(tr["d_source"] == src)
        if not len(plays):
            continue
        rng = np.random.default_rng(int(tr.meta["map_seed"]))
        cache = TurnCache(tr)
        for d in plays:
            s = int(tr["d_state"][d])
            got = pe.rush_move(cache.turn(s), rng)
            rep.add(diff_report("rush.row", np.int64(tr["d_row"][d]), np.int64(got), where=tr.where(play=int(d))))


@register("champion", "legacy")
def _champion(traces, rep: Report, component="champion", **kw):
    if not os.environ.get("KEVINZ_CHAMPION_WEIGHTS"):
        rep.skipped.append("KEVINZ_CHAMPION_WEIGHTS is not set")
        return
    from tools.kevinz_bot.champion import ChampionSeat

    src = T.SOURCE["opp_champion"]
    seats = {}
    for tr in traces:
        plays = np.flatnonzero(tr["d_source"] == src)
        if not len(plays):
            continue
        sample = tr.meta["opponent"].endswith(":sample")
        if sample not in seats:
            seats[sample] = ChampionSeat(sample=sample)
        seat = seats[sample]
        seat.reset(int(tr.meta["map_seed"]))
        cache = TurnCache(tr)
        triples = {int(p): tuple(int(x) for x in t) for p, t in zip(tr["c_play"], tr["c_triple"])}
        got_triples = []
        orig = seat.finish
        seat.finish = lambda turn, v, cat, triple: (got_triples.append(tuple(int(x) for x in triple)),
                                                    orig(turn, v, cat, triple))[1]
        try:
            for d in plays:
                s = int(tr["d_state"][d])
                got_triples.clear()
                got = seat.move(cache.turn(s), cache.other(s), tr["s_progression"][s], tr["s_city_work"][s])
                where = tr.where(play=int(d), state=s)
                rep.add(diff_report("champion.row", np.int64(tr["d_row"][d]), np.int64(got), where=where))
                if int(d) in triples or got_triples:
                    rep.add(diff_report("champion.triple", np.array(triples.get(int(d), ()), np.int64),
                                        np.array(got_triples[0] if got_triples else (), np.int64), where=where))
        finally:
            seat.finish = orig


# --- encoder-based components (start the JVM) ------------------------------------------------------------------

_SESSION = None


def legacy_session():
    """One recorder Session per process (the coach env, its encoder, the recorder taps); close_legacy_session()
    closes it and restores the process (environment variables, cwd, module functions)."""
    global _SESSION
    if _SESSION is None:
        from tools.batched.record_traces import Session

        _SESSION = Session()
    return _SESSION


def close_legacy_session():
    global _SESSION
    if _SESSION is not None:
        try:
            _SESSION.close()
        finally:
            _SESSION = None


@register("encode", "legacy")
def _encode(traces, rep: Report, component="encode", **kw):
    import warnings

    from pol_env.Tribes.py import polybots_extra as pbx

    sess = legacy_session()
    enc = sess.env.encoder
    for tr in traces:
        mem: dict = {}
        cache = TurnCache(tr)
        injected = set(int(i) for i in tr.meta.get("injected_obs", []))
        from tools import arena_bot as ab

        for o in range(len(tr["o_state"])):
            s, te = int(tr["o_state"][o]), int(tr["o_turns"][o])
            turn = cache.turn(s)
            translation = ab.translate(turn, te)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # what polybots_extra.attach does, unwrapped
                translation.obs[pbx.PBX_OBS_KEY] = pbx.compute_all(pbx.Ctx(turn=turn, tr=translation,
                                                                           turns_ended=te, memory=mem))
            e = enc.encode(translation.obs, translation.legal, te)
            if o in injected:  # the edge set's fault injection (record_traces docstring): nothing valid here
                e = e._replace(valid=np.zeros_like(e.valid))
            n = int(e.valid.sum())
            where = tr.where(obs=o, state=s)
            rep.add(diff_report("obs", tr.sparse_vec("o_obs", o, len(e.vec)), e.vec, kind="obs", where=where))
            rep.add(diff_report("ids", tr.csr("o_ids", o), e.ids[:n], where=where))
            rep.add(diff_report("feats", tr.csr("o_feats", o, "o_ids_off"), e.feats[:n], kind="feats", where=where))
            rep.add(diff_report("valid_any", np.bool_(tr["o_valid_any"][o]), np.bool_(e.valid.any()), where=where))
            i2r = list(e.id_to_raw.items())
            rep.add(diff_report("id_to_raw.gid", tr.csr("o_i2r_gid", o, "o_i2r_off"),
                                np.array([g for g, _ in i2r], np.int64), where=where))
            rep.add(diff_report("id_to_raw.raw", tr.csr("o_i2r_raw", o, "o_i2r_off"),
                                np.array([r for _, r in i2r], np.int32), where=where))
            rep.add(diff_report("arena_index", tr.csr("o_arena_index", o, "o_ai_off"),
                                np.array(translation.arena_index, np.int32), where=where))


@register("privileged", "legacy")
def _privileged(traces, rep: Report, component="privileged", **kw):
    from pol_env.Tribes.py import polybots_env as pe
    from tools import arena_bot as ab

    sess = legacy_session()
    enc = sess.env.encoder
    for tr in traces:
        cache = TurnCache(tr)
        last_vec = None
        for o in np.flatnonzero(tr["o_returned"]):
            s, te = int(tr["o_state"][o]), int(tr["o_turns"][o])
            if not tr["o_priv_fresh"][o]:
                # the env returned the previous privileged obs again (game over): the trace's must equal the
                # vector this replay computed at the last fresh point (none before it: nothing to compare)
                if last_vec is not None:
                    rep.add(diff_report("priv_obs(stale)", tr.sparse_vec("o_priv", int(o), len(last_vec)), last_vec,
                                        kind="obs", where=tr.where(obs=int(o))))
                continue
            merged = pe.merge_views(cache.turn(s), cache.other(s))
            full = ab.translate(merged, te, with_moves=False)
            vec = enc.array(full.obs, te)
            last_vec = vec
            rep.add(diff_report("priv_obs", tr.sparse_vec("o_priv", int(o), len(vec)), vec, kind="obs",
                                where=tr.where(obs=int(o), state=s)))


@register("snapshot", "legacy")
def _snapshot(traces, rep: Report, component="snapshot", **kw):
    """The league snapshot opponent (PolicySeat on the opponent encoder, batch-1 CPU forward, generator reseeded
    to map_seed*31+7) on every snapshot decision: inputs, probabilities, chosen id and engine row."""
    import warnings

    sess = legacy_session()
    pe, env = sess.pe, sess.env
    src = T.SOURCE["opp_snapshot"]
    for tr in traces:
        plays = np.flatnonzero(tr["d_source"] == src)
        if not len(plays):
            continue
        from tools.batched.record_traces import resolve_checkpoint

        path = resolve_checkpoint(tr.meta.get("snapshot_path", ""))
        if not path or not Path(path).exists():
            rep.skipped.append(f"{tr.path.name}: snapshot checkpoint {path!r} not found")
            continue
        if path not in sess.snapshots:
            sess.snapshots[path] = pe.load_snapshot(path, env.encoder, memo=False)
        snap = sess.snapshots[path]
        sess.rec.wrap_snapshot(snap)  # exposes each forward's probabilities in rec.opp_extra
        snap.reseed(int(tr.meta["map_seed"]) * 31 + 7)
        got = []

        def act(vec, ids, valid, feats, _snap=snap):
            gid = _snap.act(vec, ids, valid, feats)
            n = int(np.asarray(valid).sum())
            probs = sess.rec.opp_extra.pop("probs", np.zeros(0, np.float32))[:n]
            got.append((np.array(vec), np.array(ids[:n]), np.array(feats[:n]), int(gid), probs))
            return gid

        seat = sess.rec.original_policy_seat(env.opponent_encoder, act, needs_extra=pe.snapshot_reads_extra(snap))
        cache = TurnCache(tr)
        q = 0
        for d in plays:
            s, mover = int(tr["d_state"][d]), int(tr["d_seat"][d])
            got.clear()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                index = seat.move(cache.turn(s), int(tr["s_turns_ended"][s][mover]))
            where = tr.where(play=int(d), state=s)
            rep.add(diff_report("snapshot.row", np.int64(tr["d_row"][d]), np.int64(index), where=where))
            for vec, ids, feats, gid, probs in got:
                if q >= len(tr["q_state"]):
                    rep.fail(f"more snapshot forwards than recorded at {where}")
                    break
                rep.add(diff_report("snapshot.obs", tr.sparse_vec("q_obs", q, len(vec)), vec, kind="obs", where=where))
                rep.add(diff_report("snapshot.ids", tr.csr("q_ids", q), ids, where=where))
                rep.add(diff_report("snapshot.feats", tr.csr("q_feats", q, "q_ids_off"), feats, kind="feats",
                                    where=where))
                rep.add(diff_report("snapshot.gid", tr["q_gid"][q], np.int64(gid), where=where))
                rep.add(diff_report("snapshot.probs", tr.csr("q_probs", q, "q_ids_off"), probs, where=where))
                q += 1


OBS_KINDS = {"o_obs_val": "generic", "o_feats": "feats", "q_feats": "feats", "s_tiles": "tiles"}


@register("legacy_env", "legacy")
def _legacy_env(traces, rep: Report, component="legacy_env", **kw):
    from tools.batched.record_traces import ForcedLearner, spec_from_meta

    sess = legacy_session()
    for tr in traces:
        spec = spec_from_meta(tr.meta)
        if spec.opponent.startswith("champion") and not sess.have_champion:
            rep.skipped.append(f"{tr.path.name}: champion game without KEVINZ_CHAMPION_WEIGHTS")
            continue
        learner = ForcedLearner(tr["k_gid"], tr["k_slot"])
        try:
            arrays, meta, _ = sess.play(spec, learner=learner)
        except Exception as exc:  # a replay that cannot even follow the trace is a mismatch
            rep.fail(f"{tr.where()}: replay raised {type(exc).__name__}: {exc}")
            continue
        for k in sorted(set(arrays) | set(tr.data)):
            if k not in arrays or k not in tr.data:
                rep.fail(f"{tr.where()}: key {k} only in {'trace' if k in tr.data else 'replay'}")
                continue
            rep.add(diff_report(k, tr.data[k], arrays[k], kind=OBS_KINDS.get(k, "generic"), where=tr.where(),
                                check_finite=False))
        for k in ("end_info", "reward_terms", "reward_check_failures", "steps", "tribes", "episode_info"):
            rep.checked += 1
            if json.dumps(meta.get(k), sort_keys=True) != json.dumps(tr.meta.get(k), sort_keys=True):
                rep.fail(f"{tr.where()}: meta {k} differs: {str(meta.get(k))[:300]} vs {str(tr.meta.get(k))[:300]}")
        if learner.k != len(learner.gids):
            rep.fail(f"{tr.where()}: the replay used {learner.k} of {len(learner.gids)} learner actions")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--component", required=True)
    ap.add_argument("--impl", default="legacy")
    ap.add_argument("--trace-set", default="smoke")
    ap.add_argument("--G", type=int, default=1024, help="engine/vec: slots")
    ap.add_argument("--workers", type=int, default=8, help="engine/vec: engine worker threads")
    ap.add_argument("--table", action="store_true", help="engine/vec: step through the action table")
    args = ap.parse_args(argv)
    kw = {}
    if args.component == "engine" and args.impl == "vec":
        kw = dict(G=args.G, workers=args.workers, use_table=args.table)
    try:
        rep = replay(args.component, args.impl, args.trace_set, **kw)
    finally:
        close_legacy_session()
    print(rep)
    sys.exit(0 if rep.ok else 1)


if __name__ == "__main__":
    main()
