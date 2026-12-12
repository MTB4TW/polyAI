"""Parity of the vec `pbx.cities` kernel (batched/kernels/pbx/cities.py, plan M5e) with polybots_extra.cities.

Every comparison is bitwise (equal bytes, so signed zeros count) and therefore also `np.array_equal`:
- traces: every attach point of every committed golden trace (pol_env/Tribes/py/tests/data/batched/*), and of the
  recorded sets under runs/positions/batched/ when present, against both the legacy code re-run on the trace's
  arrays and the values the trace recorded;
- fuzz: every decision of both seats of live engine games (data seeds >= 31000; random, attack-biased,
  economy-biased, rush and, with KEVINZ_CHAMPION_WEIGHTS, champion players), in batches of up to 1024 slots;
  POLYVISION_PBX_CITIES_FUZZ sets the number of decisions (default 4000; the gate run used 100k+, see
  docs/batched-pipeline/m5e-cities.md);
- batch hygiene: one slot inside G=1024 equals G=1, permutations, subsets, ragged legal lists (0, 1 and every
  row), a slot with zero enemy cities, synthetic slots with 9 own cities (vec) and 10 (fallback to legacy);
- the kernel through `KernelSet.run` with a LegalCSR (raw rows in a shuffled order, like a sorted catalog):
  obs slices and legal columns equal the legacy kernel's, nothing outside the group's slices is written, the
  fallback rate is at most 0.1%, all outputs are finite.

    POLYVISION_PBX_CITIES_FUZZ=100000 .venv/bin/python -m pytest -q pol_env/Tribes/py/tests/test_batched_pbx_cities.py
"""

from __future__ import annotations

import importlib
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
BATCHED_ENV = {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}
FUZZ_DECISIONS = int(os.environ.get("POLYVISION_PBX_CITIES_FUZZ", "4000"))
FUZZ_SEED0 = 31000
CHAMPION = bool(os.environ.get("KEVINZ_CHAMPION_WEIGHTS"))


def import_batched(name: str):
    with mock.patch.dict(os.environ, BATCHED_ENV):
        return importlib.import_module(f"pol_env.Tribes.py.batched.{name}")


def engine_or_none():
    try:
        import engine_fast
        engine_fast.Batch(games=1, size=11)
    except (ImportError, ValueError, OSError):
        return None
    return engine_fast


C = import_batched("kernels.pbx.cities")
K = import_batched("kernels")


# --- helpers ----------------------------------------------------------------------------------------------------

def copy_turn(t):
    return SimpleNamespace(game=t.game, seat=t.seat, size=t.size, tiles=np.array(t.tiles), scalars=np.array(t.scalars),
                           players=np.array(t.players), tech=np.array(t.tech),
                           moves=np.array(t.moves, dtype=np.int32).reshape(-1, 6),
                           previews=np.array(t.previews, dtype=np.int16).reshape(-1, 4), names=t.names)


def stack(turns):
    """A TickArrays-like tick of the given turns (slot i = turns[i])."""
    n = [len(t.moves) for t in turns]
    off = np.zeros(len(turns) + 1, np.int64)
    np.cumsum(n, out=off[1:])
    return SimpleNamespace(
        tiles=np.stack([np.asarray(t.tiles, np.int16) for t in turns]),
        scalars=np.stack([np.asarray(t.scalars, np.int32) for t in turns]),
        players=np.stack([np.asarray(t.players, np.int64) for t in turns]),
        tech=np.stack([np.asarray(t.tech, np.int16) for t in turns]), moves_off=off,
        moves=np.concatenate([np.asarray(t.moves, np.int32).reshape(-1, 6) for t in turns] + [np.zeros((0, 6), np.int32)]),
        previews=np.concatenate([np.asarray(t.previews, np.int16).reshape(-1, 4) for t in turns]
                                + [np.zeros((0, 4), np.int16)]))


def same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes() and np.array_equal(a, b)


class Oracle:
    """Legacy results per turn, cached by id (one translate + cities.compute per turn)."""

    def __init__(self):
        self.cache = {}

    def __call__(self, turn):
        k = id(turn)
        if k not in self.cache:
            res, tr = C.legacy_slot(turn)
            self.cache[k] = (turn, {"planes": np.asarray(res["planes"], np.float32),
                                    "scalars": np.asarray(res["scalars"], np.float32),
                                    "legal": np.asarray(res["legal"], np.float32)},
                             np.asarray(tr.arena_index, np.int64))
        return self.cache[k][1], self.cache[k][2]


def vec_legal_of(res, j, arena_index):
    rows = res.legal[res.legal_off[j]:res.legal_off[j + 1]]
    return rows[arena_index] if len(arena_index) else np.zeros((0, C.N_LEGAL), np.float32)


def compare(turns, oracle, sel=None, tick=None, stats=None):
    """Mismatch messages of the vec kernel vs legacy on `turns` (all slots of the stacked tick, or `sel`)."""
    tick = tick or stack(turns)
    sel = np.arange(len(turns)) if sel is None else np.asarray(sel, np.int64)
    res = C.compute_batch(tick, sel, turns[0].names)
    bad = []
    for j, s in enumerate(sel.tolist()):
        if stats is not None:
            stats["slots"] += 1
        if not res.ok[j]:
            if stats is not None:
                stats["fallback"] += 1
            continue
        want, ai = oracle(turns[s])
        got = {"planes": res.planes[j], "scalars": res.scalars[j], "legal": vec_legal_of(res, j, ai)}
        for key in ("planes", "scalars", "legal"):
            if not same(want[key], got[key]):
                bad.append(f"slot {s} {key}: {np.argwhere(want[key] != got[key])[:3].tolist()}")
            if not np.isfinite(got[key]).all():
                bad.append(f"slot {s} {key}: non-finite")
        if stats is not None:
            stats["legal_rows"] += len(ai)
            stats["cities"] += int(got["planes"][0].sum() + got["planes"][1].sum())
            stats["nonzero_legal"] += int((got["legal"] != 0).any(axis=1).sum())
            for key, ax in (("planes", (1, 2)), ("scalars", None), ("legal", 0)):
                nz = (got[key] != 0) if ax is None else (got[key] != 0).any(axis=ax)
                stats.setdefault("nz_" + key, np.zeros(nz.shape, np.int64))
                stats["nz_" + key] += nz
    return bad, res


def trace_sets():
    from tools.batched import traces as T

    sets = sorted(p for p in T.FIXTURE_ROOT.iterdir() if p.is_dir())
    for name in ("smoke", "full", "edge"):
        p = T.TRACE_ROOT / name
        if p.is_dir() and any(p.glob("*.npz")):
            sets.append(p)
    return sets


# --- fuzz games -------------------------------------------------------------------------------------------------

def economy_move(turn, rng, pe):
    kinds = pe.move_kinds(turn)
    for pref in ("Capture", "CityReward", "Train", "Build", "Research"):
        idx = [i for i, k in enumerate(kinds) if k == pref]
        if idx and rng.random() < 0.7:
            return int(rng.choice(idx))
    return pe.random_move(turn, rng)


def attack_move(turn, rng, pe):
    kinds = pe.move_kinds(turn)
    idx = [i for i, k in enumerate(kinds) if k in ("Attack", "Capture")]
    if idx and rng.random() < 0.6:
        return int(rng.choice(idx))
    return pe.random_move(turn, rng)


PAIRINGS = (("random", "rush"), ("rush", "random"), ("economy", "rush"), ("attack", "economy"),
            ("economy", "random"), ("rush", "economy"), ("random", "random"), ("attack", "rush"))
CHAMPION_PAIRINGS = (("champion", "random"), ("rush", "champion"), ("economy", "champion"), ("champion", "attack"))


def fuzz_turns(n_decisions: int, seed0: int = FUZZ_SEED0, max_turns: int = 30, champion: bool = CHAMPION):
    """Yield (seed, seat, kinds, turn copy) for every decision of both seats until n_decisions are yielded."""
    from pol_env.Tribes.py import polybots_env as pe

    ef = pe.import_engine()
    seat_ch = None
    pairings = list(PAIRINGS)
    if champion:
        from tools.kevinz_bot.champion import ChampionSeat

        seat_ch = ChampionSeat()
        pairings += list(CHAMPION_PAIRINGS)
    batch = pe.make_batch(ef, 11)
    done, seed = 0, int(seed0)
    while done < n_decisions:
        assert seed >= 30000 and not 20000 <= seed < 30000
        kinds = pairings[seed % len(pairings)]
        tribes = [pe.TRIBE_BARDUR if k == "champion" else t
                  for k, t in zip(kinds, [pe.TRIBE_OUMAJI, pe.TRIBE_IMPERIUS] if seed % 2 else
                                  [pe.TRIBE_BARDUR, pe.TRIBE_XIN_XI])]
        game = pe.EngineGame(batch, ef)
        game.reset(seed, tribes)
        if seat_ch is not None:
            seat_ch.reset(seed)
        rng = np.random.default_rng(seed)
        while game.playing() and done < n_decisions:
            mover = game.mover()
            if game.turns_ended[mover] >= max_turns:
                break
            turn = game.turn()
            yield seed, mover, kinds, copy_turn(turn)
            done += 1
            kind = kinds[mover - 1]
            if kind == "champion":
                index = seat_ch.move_game(game)
            elif kind == "rush":
                index = pe.rush_move(turn, rng)
            elif kind == "economy":
                index = economy_move(turn, rng, pe)
            elif kind == "attack":
                index = attack_move(turn, rng, pe)
            else:
                index = pe.random_move(turn, rng)
            game.play(index)
        seed += 1


def run_fuzz(n_decisions: int, chunk: int = 1024, seed0: int = FUZZ_SEED0, champion: bool = CHAMPION, log=None):
    stats = dict(slots=0, fallback=0, legal_rows=0, cities=0, nonzero_legal=0, games=set(), by_kind={})
    bad = []
    buf = []
    for seed, seat, kinds, turn in fuzz_turns(n_decisions, seed0=seed0, champion=champion):
        stats["games"].add(seed)
        k = kinds[seat - 1]
        stats["by_kind"][k] = stats["by_kind"].get(k, 0) + 1
        buf.append(turn)
        if len(buf) == chunk:
            b, _ = compare(buf, Oracle(), stats=stats)
            bad += b
            buf = []
            if log:
                log(f"fuzz: {stats['slots']} decisions, {len(stats['games'])} games, {len(bad)} mismatches, "
                    f"{stats['fallback']} fallbacks")
    if buf:
        b, _ = compare(buf, Oracle(), stats=stats)
        bad += b
    stats["games"] = len(stats["games"])
    return bad, stats


# --- synthetic states -------------------------------------------------------------------------------------------

def with_own_cities(turn, n_total: int):
    """A copy of `turn` where the mover owns n_total explored cities (extra ones placed on free explored land)."""
    t = copy_turn(turn)
    names = list(t.names["tile_planes"])
    P = {n: names.index(n) for n in names}
    me = int(t.scalars[list(t.names["scalar_fields"]).index("viewer")])
    tiles = t.tiles
    flat = np.arange(121)
    city = ((tiles[P["explored"]] == 1) & (tiles[P["improvement"]] == 1) & (tiles[P["owner"]] > 0)
            & ((tiles[P["ruling_city"]] < 0) | (tiles[P["ruling_city"]] == flat)))
    own = city & (tiles[P["owner"]] == me)
    need = n_total - int(own.sum())
    free = np.flatnonzero((tiles[P["improvement"]] <= 0) & (tiles[P["unit_kind"]] <= 0) & ~city)
    for i, tile in enumerate(free[:max(0, need)]):
        tiles[P["explored"], tile] = 1
        tiles[P["improvement"], tile] = 1
        tiles[P["owner"], tile] = me
        tiles[P["ruling_city"], tile] = tile
        tiles[P["improvement_level"], tile] = 1 + i % 4
        tiles[P["capital_of"], tile] = 0
        tiles[P["city_progress"], tile] = i % 3
        tiles[P["city_parks"], tile] = i % 2
    return t


# --- tests ------------------------------------------------------------------------------------------------------

class TraceParity(unittest.TestCase):
    def setUp(self):
        C.register()   # other test files may clear K._REGISTRY (test_batched_spec.py does), so do not rely on import

    @classmethod
    def setUpClass(cls):
        from tools.batched import traces as T

        cls.turns, cls.recorded = [], []
        cls.n_traces = 0
        for ts in trace_sets():
            for tr in T.iter_traces(ts, check_pin=False):
                cls.n_traces += 1
                ps, ss, ls = C._P0, C._S0, C._L0
                cache = {}
                for a in range(len(tr["a_state"])):
                    s = int(tr["a_state"][a])
                    turn = cache.setdefault(s, tr.turn(s))
                    cls.turns.append(turn)
                    planes = tr.sparse_vec("a_planes", a, 123 * 121).reshape(123, 11, 11)[ps:ps + C.N_PLANES]
                    cls.recorded.append((planes, tr["a_scalars"][a][ss:ss + C.N_SCALARS],
                                         tr.csr("a_legal", a)[:, ls:ls + C.N_LEGAL]))
        cls.oracle = Oracle()

    def test_traces_vs_legacy_and_recorded(self):
        self.assertGreater(len(self.turns), 500)
        stats = dict(slots=0, fallback=0, legal_rows=0, cities=0, nonzero_legal=0)
        bad, res = compare(self.turns, self.oracle, stats=stats)
        self.assertEqual(bad, [])
        for j, (planes, scalars, legal) in enumerate(self.recorded):
            _, ai = self.oracle(self.turns[j])
            self.assertTrue(same(planes, res.planes[j]), f"attach {j}: planes differ from the trace")
            self.assertTrue(same(np.asarray(scalars, np.float32), res.scalars[j]), f"attach {j}: scalars")
            self.assertTrue(same(np.asarray(legal, np.float32), vec_legal_of(res, j, ai)), f"attach {j}: legal")
        self.assertLessEqual(stats["fallback"], 0.001 * stats["slots"])
        self.assertGreater(stats["cities"], 0)
        self.assertGreater(stats["nonzero_legal"], 0)
        print(f"\n[pbx.cities traces] {self.n_traces} traces, {stats}", file=sys.stderr)

    def test_hygiene(self):
        turns = self.turns
        tick = stack(turns)
        g = len(turns)
        full = C.compute_batch(tick, np.arange(g), turns[0].names)
        rng = np.random.default_rng(30001)
        # embedding: slot s alone (G=1) equals slot s inside the tick, and inside a G=1024 tick of other states
        big = [turns[i % g] for i in rng.permutation(max(1024, g))[:1024]]
        for s in rng.choice(g, 12, replace=False).tolist():
            one = C.compute_batch(stack([turns[s]]), np.array([0]), turns[0].names)
            pos = int(rng.integers(1024))
            emb_turns = list(big)
            emb_turns[pos] = turns[s]
            emb = C.compute_batch(stack(emb_turns), np.array([pos]), turns[0].names)
            for r in (one, emb):
                self.assertTrue(same(r.planes[0], full.planes[s]))
                self.assertTrue(same(r.scalars[0], full.scalars[s]))
                self.assertTrue(same(r.legal, full.legal[full.legal_off[s]:full.legal_off[s + 1]]))
        # permutation and subset
        for sel in (rng.permutation(g), np.sort(rng.choice(g, g // 3, replace=False)), rng.choice(g, 7)):
            r = C.compute_batch(tick, sel, turns[0].names)
            self.assertTrue(same(r.planes, full.planes[sel]))
            self.assertTrue(same(r.scalars, full.scalars[sel]))
            for j, s in enumerate(sel.tolist()):
                self.assertTrue(same(r.legal[r.legal_off[j]:r.legal_off[j + 1]],
                                     full.legal[full.legal_off[s]:full.legal_off[s + 1]]))
        # ragged legal lists through move_rows: 0 rows, 1 row, every row in reverse, mixed in one call
        sel = rng.choice(g, 64)
        per, rows = [], []
        for j, s in enumerate(sel.tolist()):
            n = int(tick.moves_off[s + 1] - tick.moves_off[s])
            pick = [np.zeros(0, np.int64), np.array([n - 1] if n else [], np.int64), np.arange(n)[::-1]][j % 3]
            per.append(len(pick))
            rows.append(pick)
        off = np.zeros(len(sel) + 1, np.int64)
        np.cumsum(per, out=off[1:])
        r = C.compute_batch(tick, sel, turns[0].names, move_rows=np.concatenate(rows), move_rows_off=off)
        for j, s in enumerate(sel.tolist()):
            want = full.legal[full.legal_off[s]:full.legal_off[s + 1]][rows[j]]
            self.assertTrue(same(r.legal[off[j]:off[j + 1]], want))
        self.assertTrue(np.isfinite(full.planes).all() and np.isfinite(full.scalars).all()
                        and np.isfinite(full.legal).all())

    def test_zero_enemies_and_city_extremes(self):
        names = self.turns[0].names
        # a state without explored enemy cities (the opening) and one without any city of ours (synthetic)
        ec = [t for t in self.turns if C.compute_batch(stack([t]), [0], names).planes[0, 1].sum() == 0]
        self.assertTrue(ec, "no trace state without explored enemy cities")
        bad, _ = compare(ec[:50], self.oracle)
        self.assertEqual(bad, [])
        # 9 own cities: vec; 10 and 12: the translation hides cities, so the slot falls back (ok=False)
        base = self.turns[len(self.turns) // 2]
        synth = [with_own_cities(t, n) for t in (base, self.turns[-1]) for n in (9, 10, 12)]
        res = C.compute_batch(stack(synth), np.arange(len(synth)), names)
        own = res.planes[:, 0].sum(axis=(1, 2))
        self.assertEqual(own.tolist(), [9, 10, 12, 9, 10, 12])
        self.assertEqual(res.ok.tolist(), [True, False, False, True, False, False])
        bad, _ = compare(synth, Oracle())
        self.assertEqual(bad, [])

    def test_perturbed_states(self):
        """Real states with city fields, owners and units scrambled (capitals swapped or lost, walls, parks,
        negative progress, units on and around cities): cases the natural games rarely or never reach
        (own_capital_lost is never set in the fuzz games)."""
        rng = np.random.default_rng(30004)
        names = self.turns[0].names
        tp = list(names["tile_planes"])
        P = {n: tp.index(n) for n in tp}
        base = [self.turns[i] for i in rng.choice(len(self.turns), 1500)]
        synth = []
        for t in base:
            t = copy_turn(t)
            tiles = t.tiles
            me = int(t.scalars[list(names["scalar_fields"]).index("viewer")])
            other = 2 if me == 1 else 1
            cities = np.flatnonzero((tiles[P["improvement"]] == 1) & (tiles[P["owner"]] > 0))
            for tile in cities:
                r = rng.random()
                if r < 0.25:   # flip the owner (a captured city; capitals stay capital_of their founder)
                    tiles[P["owner"], tile] = other if tiles[P["owner"], tile] == me else me
                tiles[P["improvement_level"], tile] = rng.integers(-1, 9)
                tiles[P["city_wall"], tile] = rng.integers(0, 3)
                tiles[P["city_progress"], tile] = rng.integers(-3, 8)
                tiles[P["city_connected"], tile] = rng.integers(-1, 2)
                tiles[P["city_parks"], tile] = rng.integers(-1, 6)
                tiles[P["city_super_units"], tile] = rng.integers(-1, 10)
                if rng.random() < 0.15:
                    tiles[P["capital_of"], tile] = rng.choice([0, me, other])
            units = np.flatnonzero(tiles[P["unit_kind"]] > 0)
            for tile in units:
                if rng.random() < 0.3:
                    tiles[P["unit_owner"], tile] = rng.choice([0, me, other])
                if rng.random() < 0.3:
                    tiles[P["unit_home"], tile] = rng.choice(cities) if len(cities) and rng.random() < 0.8 else -1
            for tile in rng.choice(121, 6, replace=False):   # extra units, some on cities
                if rng.random() < 0.5 and len(cities):
                    tile = int(rng.choice(cities))
                tiles[P["unit_kind"], tile] = rng.integers(1, 4)
                tiles[P["unit_owner"], tile] = rng.choice([me, other])
                tiles[P["unit_home"], tile] = rng.choice(cities) if len(cities) else -1
            if rng.random() < 0.2:
                tiles[P["explored"], rng.choice(121, 30)] = 0
            synth.append(t)
        stats = dict(slots=0, fallback=0, legal_rows=0, cities=0, nonzero_legal=0)
        bad, res = compare(synth, Oracle(), stats=stats)
        self.assertEqual(bad[:10], [])
        lost = list(C.legacy_cities.SCALARS).index("own_capital_lost")
        self.assertGreater(int((res.scalars[:, lost] != 0).sum()), 20)
        self.assertLessEqual(stats["fallback"], 0.01 * stats["slots"])
        print(f"\n[pbx.cities perturbed] {stats}", file=sys.stderr)

    def test_kernel_dispatch(self):
        """KernelSet.run with pbx.cities=vec vs the legacy kernel, through KernelOut / LegalCSR."""
        names = self.turns[0].names
        synth = [with_own_cities(self.turns[100], 10)]
        turns = self.turns + synth
        tick = stack(turns)
        G = len(turns) + 5                       # a few slots never selected
        rng = np.random.default_rng(30002)
        sel = rng.permutation(len(turns)).astype(np.int64)
        oracle = Oracle()
        offs, raws, gids = [0], [], []
        for s in sel.tolist():
            _, ai = oracle(turns[s])
            pick = rng.permutation(ai)            # catalog order differs from the translation's
            raws.append(pick)
            gids.append(np.arange(len(pick)))
            offs.append(offs[-1] + len(pick))
        legal = K.LegalCSR(offsets=np.array(offs, np.int64), gid=np.concatenate(gids).astype(np.int32),
                           type_idx=np.zeros(offs[-1], np.int16), raw_row=np.concatenate(raws).astype(np.int32),
                           ok=np.ones(len(sel), bool))
        ctx = K.TickContext(tick=tick, legal=legal, extras={"engine_names": names})

        def run(flag):
            out = K.KernelOut.for_selection(G, sel, obs=np.full((len(sel), 22423), 7.0, np.float32),
                                            feats=np.full((offs[-1], 161), 7.0, np.float32))
            K.reset_stats()
            ok = K.KernelSet.from_flag(flag).run(C.NAME, ctx, sel, out)
            self.assertTrue(ok.all())
            return out, dict(K.STATS[C.NAME])

        vec, st = run("pbx.cities=vec")
        leg, st_leg = run("all=legacy")
        self.assertTrue(same(vec.obs, leg.obs))
        self.assertTrue(same(vec.feats, leg.feats))
        self.assertEqual(st["fallback"], 1)       # the synthetic 10-city slot
        self.assertEqual(st_leg["fallback"], 0)
        self.assertLessEqual(st["fallback"], 0.001 * st["slots"] + 1)
        # only the group's slices were written
        untouched = np.ones(22423, bool)
        untouched[C.OBS_PLANES] = untouched[C.OBS_SCALARS] = False
        self.assertTrue((vec.obs[:, untouched] == 7.0).all())
        cols = np.ones(161, bool)
        cols[C.FEAT_COLS] = False
        self.assertTrue((vec.feats[:, cols] == 7.0).all())
        self.assertTrue(np.isfinite(vec.obs).all() and np.isfinite(vec.feats).all())
        # the obs slices are the legacy planes / scalars at the group's place in the learner interface
        for j in rng.choice(len(sel), 20, replace=False).tolist():
            want, _ = oracle(turns[int(sel[j])])
            self.assertTrue(same(vec.obs[j, C.OBS_PLANES], want["planes"].reshape(-1)))
            self.assertTrue(same(vec.obs[j, C.OBS_SCALARS], want["scalars"]))
        # the kernel on a subset of the selection writes only those rows
        sub = sel[::5]
        out = K.KernelOut.for_selection(G, sel, obs=np.zeros((len(sel), 22423), np.float32),
                                        feats=np.zeros((offs[-1], 161), np.float32))
        ok = C.CitiesVec()(ctx, sub, out)
        rows = out.rows(sub)[ok]
        other = np.setdiff1d(np.arange(len(sel)), rows)
        self.assertTrue(same(out.obs[rows][:, C.OBS_PLANES], vec.obs[rows][:, C.OBS_PLANES]))
        self.assertTrue(same(out.obs[rows][:, C.OBS_SCALARS], vec.obs[rows][:, C.OBS_SCALARS]))
        self.assertFalse(out.obs[other].any())
        fr = np.concatenate([np.arange(offs[r], offs[r + 1]) for r in rows] + [np.zeros(0, np.int64)])
        self.assertTrue(same(out.feats[fr][:, C.FEAT_COLS], vec.feats[fr][:, C.FEAT_COLS]))
        mask = np.ones(offs[-1], bool)
        mask[fr] = False
        self.assertFalse(out.feats[mask].any())


@unittest.skipIf(engine_or_none() is None, "engine_fast is not installed")
class FuzzParity(unittest.TestCase):
    def test_fuzz(self):
        bad, stats = run_fuzz(FUZZ_DECISIONS, log=lambda m: print(m, file=sys.stderr))
        print(f"\n[pbx.cities fuzz] {stats}", file=sys.stderr)
        self.assertEqual(bad[:10], [])
        self.assertGreaterEqual(stats["slots"], FUZZ_DECISIONS)
        self.assertLessEqual(stats["fallback"], 0.001 * stats["slots"])
        self.assertGreater(stats["cities"], 0)


class Registration(unittest.TestCase):
    def setUp(self):
        C.register()   # see TraceParity.setUp: registration must not depend on test-file order

    def test_registered(self):
        self.assertTrue(K.registered(C.NAME, "vec"))
        self.assertTrue(K.registered(C.NAME, "legacy"))
        ks = K.KernelSet.from_flag("pbx=vec")
        self.assertEqual(ks.get(C.NAME).impl, "vec")
        self.assertEqual(K.KernelSet.from_flag(None).get(C.NAME).impl, "legacy")

    def test_slices(self):
        from pol_env.Tribes.py.batched import spec

        self.assertEqual(spec.decode_obs_index(C.OBS_PLANES.start)[:2], ("pbx_planes", C._P0))
        self.assertEqual(spec.obs_channel_name("pbx_planes", C._P0), "pbx_planes.cities.own_city")
        self.assertEqual(spec.decode_legal_col(C.FEAT_COLS.start), "pbx.cities.tgt_own_city")
        self.assertEqual(spec.decode_legal_col(C.FEAT_COLS.stop - 1), "pbx.cities.enemy_city_delta")
        self.assertEqual(C.OBS_SCALARS.stop - C.OBS_SCALARS.start, 22)

    def test_names_fallback_does_not_grow_layout_cache(self):
        """Without engine_names / games, repeated calls must not add one _Layout._by_id entry per call."""
        from types import SimpleNamespace

        before = len(C._Layout._by_id)
        for _ in range(20):
            C._Layout.of(C.engine_names_of(K.TickContext(tick=SimpleNamespace())))
        self.assertLessEqual(len(C._Layout._by_id) - before, 1)


if __name__ == "__main__":
    unittest.main()
