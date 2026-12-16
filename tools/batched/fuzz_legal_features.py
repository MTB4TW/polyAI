"""Fuzz of the M5d legal-feature kernel (batched/kernels/legal_features.py) against the legacy code.

Modes:
- `live` (JVM): the legacy PolybotsCombatEnv (the coach-v1 interface, the recorder's setup_env) plays games with a
  random learner against random, rush and champion opponents, learner seats 1 and 2, data seeds >= 30000. Every
  engine decision of either seat (a tap on EngineGame.play) is a decision point: translate + the env encoder's
  copy (`WrapperEncoder.encode`) give the legacy ids, engine rows and legal features; the kernel computes columns
  0-50 for that legal list from the turn's arrays. Every observation the env returns to the learner is also
  re-checked against the env's own `info["legal_action_features_padded"]` (env points are re-checks of the
  learner's decisions, not extra decisions). The M5b catalog kernel's list is checked against the legacy ids too.
- `traces` (no JVM): every state of every trace in --traces (both seats, all opponents), legal list from the M5b
  catalog kernel, legacy = translate + a JVM-free TribesGymWrapper's own `_build_legal_action_features_padded`
  (`StubWrapper`, the coach-v1 feature settings).
- `synthetic` (no JVM): trace boards perturbed at random (cities, villages, owners, capitals, unknown unit kinds,
  health) with made-up move lists (every engine kind and option, -1 operands, mind benders) and random attack
  previews (every flag combination, hidden numbers); legacy as in `traces`. Where the legacy code raises, the
  kernel must report the slot not ok.

Comparisons are bitwise (np.array_equal on the float32 bytes). A slot the kernel reports not ok counts as a
fallback and is not compared. The script prints a JSON summary and exits 1 on any mismatch or a fallback rate
above 0.1% (live / traces).

    PATH=<jdk11>/bin:$PATH POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots KEVINZ_CHAMPION_WEIGHTS=... \\
        .venv/bin/python tools/batched/fuzz_legal_features.py --mode live --decision-points 52000 --seed 52000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.batched import traces as T  # noqa: E402


def _modules():
    from tools.batched.record_traces import COACH_ENV

    for k, v in COACH_ENV.items():
        os.environ.setdefault(k, v)
    from pol_env.Tribes.py.batched import kernels as K
    from pol_env.Tribes.py.batched.kernels import catalog as C
    from pol_env.Tribes.py.batched.kernels import legal_features as LF

    return K, C, LF


# --- JVM-free legacy oracle -----------------------------------------------------------------------------------------

class StubWrapper:
    """`TribesGymWrapper._build_legal_action_features_padded` on a JVM-free wrapper (made with __new__) carrying the
    coach-v1 legal-feature settings (unit status on: the 4 attack columns; the pbx columns are left out)."""

    def __init__(self, catalog, rules_version: str = "polytopia_2_15"):
        from pol_env.Tribes.py.environment_contract import UNIT_STATUS_ACTION_FEATURES
        from pol_env.Tribes.py.register_env import TribesGymWrapper

        w = TribesGymWrapper.__new__(TribesGymWrapper)
        names = tuple(TribesGymWrapper.LEGAL_ACTION_FEATURE_NAMES) + tuple(UNIT_STATUS_ACTION_FEATURES)
        w.__dict__.update(
            _catalog=catalog, RULES_VERSION=rules_version, UNIT_STATUS=True, POLYBOTS_EXTRA=False,
            LEGAL_ACTION_FEATURE_NAMES=names, ACTION_FEATURE_DIM=len(names), _max_legal_actions=512,
            _profile_sps_enabled=False, _feature_equiv_check_enabled=False, _unit_previous_tiles={},
            _feature_action_meta_cache={}, _profile_feature_build_active=False, _info_mode=None,
            _current_legal_actions=None)
        self.w = w

    def features(self, turn, gids, raws) -> np.ndarray:
        """float32[n, 51] for the legal rows (gid, engine move row) of `turn`; raises where legacy raises."""
        from tools import arena_bot as ab

        if len(gids) == 0:
            return np.zeros((0, self.w.ACTION_FEATURE_DIM), np.float32)
        tr = ab.translate(turn, 0)
        self.w._current_legal_actions = tr.legal
        inv = {int(r): i for i, r in enumerate(tr.arena_index)}
        i2r = {int(g): inv[int(r)] for g, r in zip(gids, raws)}
        n = len(gids)
        ids = np.zeros(512, np.int64)
        ids[:n] = gids
        valid = np.zeros(512, bool)
        valid[:n] = True
        return np.asarray(self.w._build_legal_action_features_padded(ids, valid, i2r, tr.legal, tr.obs)[:n],
                          np.float32)


def _tick(d):
    return SimpleNamespace(tiles=d["s_tiles"], scalars=d["s_scalars"], players=d["s_players"], tech=d["s_tech"],
                           moves_off=d["s_moves_off"], moves=d["s_moves"], previews=d["s_previews"])


def _diff_report(got, ref, LF, tb, gids):
    bad = got.view(np.uint32) != ref.view(np.uint32)
    r = int(np.flatnonzero(bad.any(axis=1))[0])
    cols = np.flatnonzero(bad[r])
    return dict(row=r, type=tb.type_names[tb.type_of[int(gids[r])]], cols=cols.tolist(),
                got=got[r, cols].tolist(), ref=ref[r, cols].tolist())


def fuzz_traces(sets, max_report: int = 10) -> dict:
    """Every state of every trace in `sets`: vec on the M5b list vs the stub legacy."""
    K, C, LF = _modules()
    spec = C.CatalogSpec.from_env()
    stub = StubWrapper(spec.catalog())
    st = dict(states=0, rows=0, mismatch=0, fallback=0, catalog_not_ok=0, traces=0, reports=[])
    for s in sets:
        for tr in T.iter_traces(s):
            d, names = tr.data, tr.meta["engine_names"]
            tb, ctb = LF.tables_for(spec, names), C.tables_for(spec, names)
            ta = _tick(d)
            sel = np.flatnonzero(np.diff(d["s_moves_off"]) > 0)
            csr = C.legal_from_moves(ta, sel, ctb)
            out = np.full((int(csr.offsets[-1]), LF.N_COLS), np.nan, np.float32)
            ok = LF.legal_base(ta, csr, out, sel, tables=tb)
            st["traces"] += 1
            for k, i in enumerate(sel.tolist()):
                a, b = int(csr.offsets[k]), int(csr.offsets[k + 1])
                if not csr.ok[k]:
                    st["catalog_not_ok"] += 1
                    continue
                if a == b:
                    continue
                st["states"] += 1
                if not ok[k]:
                    st["fallback"] += 1
                    continue
                ref = stub.features(C.turn_from_tick(ta, i, names), csr.gid[a:b], csr.raw_row[a:b])
                st["rows"] += b - a
                if out[a:b].tobytes() != ref.tobytes():
                    st["mismatch"] += 1
                    if len(st["reports"]) < max_report:
                        st["reports"].append(dict(trace=tr.path.name, state=i,
                                                  **_diff_report(out[a:b], ref, LF, tb, csr.gid[a:b])))
    st["fallback_rate"] = st["fallback"] / max(1, st["states"])
    return st


NO_ID_UNITS = (12, 37)   # Train SUPERUNIT / DAGGER: translate expresses them, the catalog has no id

# --- synthetic -----------------------------------------------------------------------------------------------------

def synthetic_state(turn, rng, n_rows: int, names: dict, perturb_board: bool):
    """(tiles, moves, previews) of a made-up state on `turn`'s board."""
    from tools import arena_bot as ab

    P = {n: i for i, n in enumerate(names["tile_planes"])}
    tiles = np.array(turn.tiles, dtype=np.int16, copy=True)
    n = tiles.shape[1]
    me = int(turn.scalars[0])
    if perturb_board:
        tiles[P["explored"]] = np.where(rng.random(n) < 0.1, 1 - (tiles[P["explored"]] == 1), tiles[P["explored"]])
        tiles[P["terrain"]] = np.where(rng.random(n) < 0.2, rng.integers(0, 10, n), tiles[P["terrain"]])
        imp = tiles[P["improvement"]]
        imp = np.where(rng.random(n) < 0.15, rng.choice(np.array([0, 1, 1, 2, 5, 12, 21, 99]), n), imp)
        tiles[P["improvement"]] = imp
        tiles[P["improvement_level"]] = np.where(rng.random(n) < 0.3, rng.integers(-1, 7, n),
                                                 tiles[P["improvement_level"]])
        tiles[P["owner"]] = np.where(rng.random(n) < 0.2, rng.integers(-1, 4, n), tiles[P["owner"]])
        tiles[P["capital_of"]] = np.where(rng.random(n) < 0.15, rng.integers(-1, 4, n), tiles[P["capital_of"]])
        rul = tiles[P["ruling_city"]].astype(np.int64)
        r = rng.random(n)
        rul = np.where(r < 0.1, np.arange(n), np.where(r < 0.2, rng.integers(-1, n, n), rul))
        if rng.random() < 0.05:
            rul = np.where(rng.random(n) < 0.02, rng.integers(n, n + 10, n), rul)   # legacy raises
        tiles[P["ruling_city"]] = rul
        tiles[P["city_population"]] = np.where(rng.random(n) < 0.3, rng.integers(-2, 9, n),
                                               tiles[P["city_population"]])
        has = rng.random(n) < 0.2
        tiles[P["unit_kind"]] = np.where(has, rng.choice(np.r_[np.arange(1, 63), [0, 200, 255, 300]], n),
                                         tiles[P["unit_kind"]])
        tiles[P["unit_owner"]] = np.where(rng.random(n) < 0.3, rng.integers(0, 4, n), tiles[P["unit_owner"]])
        tiles[P["unit_health"]] = np.where(rng.random(n) < 0.4, rng.integers(-2, 45, n), tiles[P["unit_health"]])
        if rng.random() < 0.2:   # a few more own cities (at most 9 stay ok)
            c = rng.choice(n, int(rng.integers(1, 6)), replace=False)
            tiles[P["explored"], c], tiles[P["improvement"], c] = 1, 1
            tiles[P["owner"], c], tiles[P["ruling_city"], c] = me, c
            if rng.random() < 0.5:
                tiles[P["capital_of"], c[0]] = me
    kinds = sorted(int(v) for v in names["kinds"].values())
    opts = sorted(set(ab.UNIT_TO_OURS) | set(ab.TECH_TO_OURS) | set(ab.REWARD_TO_OURS) | set(ab.HARVEST_TO_RESOURCE)
                  | set(ab.IMPROVEMENT_TO_BUILDING) | set(ab.MONUMENT_TO_BUILDING)  # CHANGELOG 155
                  | {ab.IMPROVEMENT_ROAD, ab.IMPROVEMENT_BURN_FOREST, 0, 99})
    rows, prev, seen = [], [], set()
    train = int(names["kinds"]["Train"])
    for _ in range(n_rows):
        k = kinds[rng.integers(len(kinds))]
        src = -1 if rng.random() < 0.1 else int(rng.integers(0, n))
        dst = -1 if rng.random() < 0.2 else int(rng.integers(0, n))
        o = int(opts[rng.integers(len(opts))]) if rng.random() < 0.8 else int(rng.integers(-1, 64))
        if (k == train and o in NO_ID_UNITS) or (k, src, dst, o) in seen:
            continue      # rows legacy refuses (no catalog id) or repeats: the catalog kernel would refuse the slot
        seen.add((k, src, dst, o))
        if src >= 0 and rng.random() < 0.15:
            tiles[P["unit_kind"], src] = ab.UNIT_MIND_BENDER
        rows.append([k, src, dst, o, -1, int(rng.integers(-2, 30))])
        prev.append([int(rng.choice([0, 1, 1, 1])), int(rng.integers(-1, 60)), int(rng.integers(-1, 60)),
                     int(rng.integers(0, 8))])
    return tiles, np.array(rows, np.int32).reshape(-1, 6), np.array(prev, np.int16).reshape(-1, 4)


def _drop_duplicate_ids(C, ctb, tiles, scalars, moves, previews):
    """Keep the first row of each catalog id (two rows with one id make legacy raise and the catalog refuse the
    whole slot): every row is classified alone, as its own slot of one call."""
    n = len(moves)
    if n == 0:
        return moves, previews
    ta = SimpleNamespace(tiles=np.repeat(tiles[None], n, axis=0), scalars=np.repeat(np.asarray(scalars)[None], n, 0),
                         moves_off=np.arange(n + 1, dtype=np.int64), moves=moves, previews=previews)
    csr = C.legal_from_moves(ta, np.arange(n, dtype=np.int64), ctb)
    keep, seen = [], set()
    for r in range(n):
        a, b = int(csr.offsets[r]), int(csr.offsets[r + 1])
        gid = int(csr.gid[a]) if b > a else None
        if gid is not None and gid in seen:
            continue
        if gid is not None:
            seen.add(gid)
        keep.append(r)
    return moves[keep], previews[keep]


def fuzz_synthetic(sets, n_states: int, rows_per_state: int = 40, seed: int = 33500, batch: int = 256,
                   max_report: int = 10) -> dict:
    K, C, LF = _modules()
    T.check_seed(seed)
    spec = C.CatalogSpec.from_env()
    stub = StubWrapper(spec.catalog())
    rng = np.random.default_rng(seed)
    traces = [t for s in sets for t in T.iter_traces(s)]
    names = traces[0].meta["engine_names"]
    tb, ctb = LF.tables_for(spec, names), C.tables_for(spec, names)
    st = dict(states=0, compared=0, rows=0, mismatch=0, fallback=0, legacy_raised=0, legacy_raised_vec_ok=0,
              catalog_not_ok=0, empty=0, reports=[], family_rows={f: 0 for f in LF.FAMILIES},
              attack_present=0)
    done = 0
    while done < n_states:
        g = min(batch, n_states - done)
        tiles, scal, moves, prev, off, turns = [], [], [], [], [0], []
        for _ in range(g):
            tr = traces[rng.integers(len(traces))]
            s = int(rng.integers(len(tr.data["s_status"])))
            turn = tr.turn(s)
            ti, mv, pv = synthetic_state(turn, rng, rows_per_state, names, perturb_board=rng.random() < 0.7)
            mv, pv = _drop_duplicate_ids(C, ctb, ti, turn.scalars, mv, pv)
            tiles.append(ti)
            scal.append(np.asarray(turn.scalars, np.int32))
            moves.append(mv)
            prev.append(pv)
            off.append(off[-1] + len(mv))
            turns.append(turn)
        ta = SimpleNamespace(tiles=np.stack(tiles), scalars=np.stack(scal), moves_off=np.array(off, np.int64),
                             moves=np.concatenate(moves), previews=np.concatenate(prev))
        sel = np.arange(g, dtype=np.int64)
        csr = C.legal_from_moves(ta, sel, ctb)
        out = np.full((int(csr.offsets[-1]), LF.N_COLS), np.nan, np.float32)
        ok = LF.legal_base(ta, csr, out, sel, tables=tb)
        fam = tb.fam_of_type[tb.type_of[csr.gid]]
        for f, cnt in zip(*np.unique(fam, return_counts=True)):
            if f < len(LF.FAMILIES):
                st["family_rows"][LF.FAMILIES[f]] += int(cnt)
        for k in range(g):
            st["states"] += 1
            a, b = int(csr.offsets[k]), int(csr.offsets[k + 1])
            if not csr.ok[k]:
                st["catalog_not_ok"] += 1
                continue
            if a == b:
                st["empty"] += 1
                continue
            t0 = turns[k]
            turn = SimpleNamespace(game="synthetic", seat=t0.seat, size=t0.size, tiles=tiles[k], scalars=t0.scalars,
                                   players=t0.players, tech=t0.tech, moves=moves[k], previews=prev[k], names=names)
            try:
                ref = stub.features(turn, csr.gid[a:b], csr.raw_row[a:b])
            except Exception as exc:  # noqa: BLE001 - legacy raises: the kernel must refuse the slot
                st["legacy_raised"] += 1
                if ok[k]:
                    st["legacy_raised_vec_ok"] += 1
                    if len(st["reports"]) < max_report:
                        st["reports"].append(dict(state=st["states"], legacy_raised=repr(exc)[:200]))
                continue
            if not ok[k]:
                st["fallback"] += 1
                continue
            st["compared"] += 1
            st["rows"] += b - a
            st["attack_present"] += int(((fam[a:b] == LF.F["ATTACK"]) & (ta.previews[ta.moves_off[k] + csr.raw_row[a:b], 0] == 1)).sum())
            if out[a:b].tobytes() != ref.tobytes():
                st["mismatch"] += 1
                if len(st["reports"]) < max_report:
                    st["reports"].append(dict(state=st["states"], **_diff_report(out[a:b], ref, LF, tb,
                                                                                  csr.gid[a:b])))
        done += g
    return st


# --- live (JVM) ------------------------------------------------------------------------------------------------------

class LiveFuzzer:
    def __init__(self, batch: int = 256, max_report: int = 10):
        from tools.batched.record_traces import setup_env

        self.pe, self.env, self.league, self.have_champion = setup_env()
        K, C, LF = _modules()
        self.K, self.C, self.LF = K, C, LF
        self.enc = self.env.encoder.copy()          # its own wrapper view: the env's encoder state is not touched
        self.names = self.pe.engine_names(self.env.ef)
        self.spec = C.CatalogSpec.from_wrapper(self.enc.wrapper)
        if self.spec != C.CatalogSpec.from_env():
            raise SystemExit("catalog spec of the live wrapper differs from the JVM-free one")
        self.tb = LF.tables_for(self.spec, self.names, self.enc.wrapper.RULES_VERSION)
        self.ctb = C.tables_for(self.spec, self.names)
        self.batch = int(batch)
        self.buf = []
        self.max_report = max_report
        self.stats = dict(points=0, rows=0, mismatch=0, fallback=0, catalog_mismatch=0, env_points=0,
                          decision_points=0, decision_checked=0, env_checked=0, games=0, by_opponent={},
                          by_seat={1: 0, 2: 0}, empty=0, family_rows={f: 0 for f in LF.FAMILIES},
                          attack_rows_with_outcome=0, max_rows=0)
        self.reports = []
        fuzzer = self

        def tap_factory(game):
            orig = game.play

            def play(index):
                if game.playing():
                    fuzzer.decision_point(game)
                return orig(index)
            return play
        self._tap_factory = tap_factory

    def _point(self, turn, ids, raws, feats, source):
        if len(ids) == 0:
            self.stats["empty"] += 1
            return
        self.buf.append((np.array(turn.tiles, np.int16), np.array(turn.scalars, np.int32),
                         np.array(turn.moves, np.int32), np.array(turn.previews, np.int16),
                         np.asarray(ids, np.int64), np.asarray(raws, np.int32), np.asarray(feats, np.float32), source))
        if len(self.buf) >= self.batch:
            self.flush()

    def decision_point(self, game):
        turn = game.turn()
        seat = int(turn.scalars[0])
        te = int(game.turns_ended[seat])
        ids, raws, feats = self.LF.legacy_features(self.enc, turn, te)
        self.stats["decision_points"] += 1
        self.stats["by_seat"][seat] = self.stats["by_seat"].get(seat, 0) + 1
        self._point(turn, ids, raws, feats, f"decision seat {seat}")

    def env_point(self, info):
        env = self.env
        if not (env.game.playing() and env.game.mover() == env.learner_seat) or env._enc is None:
            return
        n = int(np.asarray(info["legal_action_valid_mask"]).sum())
        ids = np.asarray(info["legal_global_ids_padded"], np.int64)[:n]
        raws = np.array([env._tr.arena_index[env._enc.id_to_raw[int(g)]] for g in ids], np.int32)
        feats = np.asarray(info["legal_action_features_padded"], np.float32)[:n, self.LF.COLS]
        self.stats["env_points"] += 1
        self._point(env._turn, ids, raws, feats, "env")

    def flush(self):
        if not self.buf:
            return
        LF, C, K = self.LF, self.C, self.K
        cols = list(zip(*self.buf))
        g = len(self.buf)
        off = np.zeros(g + 1, np.int64)
        np.cumsum([len(m) for m in cols[2]], out=off[1:])
        ta = SimpleNamespace(tiles=np.stack(cols[0]), scalars=np.stack(cols[1]), moves_off=off,
                             moves=np.concatenate(cols[2]).reshape(-1, 6), previews=np.concatenate(cols[3]).reshape(-1, 4))
        loff = np.zeros(g + 1, np.int64)
        np.cumsum([len(i) for i in cols[4]], out=loff[1:])
        gid = np.concatenate(cols[4])
        csr = K.LegalCSR(loff, gid.astype(np.int32), self.tb.type_of[gid].astype(np.int16),
                         np.concatenate(cols[5]).astype(np.int32), np.ones(g, bool))
        sel = np.arange(g, dtype=np.int64)
        out = np.full((int(loff[-1]), LF.N_COLS), np.nan, np.float32)
        ok = LF.legal_base(ta, csr, out, sel, tables=self.tb)
        cat = C.legal_from_moves(ta, sel, self.ctb)          # the M5b list must equal the legacy one too
        ref = np.concatenate(cols[6])
        fam = self.tb.fam_of_type[self.tb.type_of[gid]]
        st = self.stats
        for f, cnt in zip(*np.unique(fam, return_counts=True)):
            if f < len(LF.FAMILIES):
                st["family_rows"][LF.FAMILIES[f]] += int(cnt)
        st["attack_rows_with_outcome"] += int(((fam == LF.F["ATTACK"]) & (ref[:, 47] != 0)).sum())
        for k in range(g):
            st["points"] += 1
            a, b = int(loff[k]), int(loff[k + 1])
            st["max_rows"] = max(st["max_rows"], b - a)
            ca, cb = int(cat.offsets[k]), int(cat.offsets[k + 1])
            if not cat.ok[k] or not np.array_equal(cat.gid[ca:cb], csr.gid[a:b]) or \
                    not np.array_equal(cat.raw_row[ca:cb], csr.raw_row[a:b]):
                st["catalog_mismatch"] += 1
            if not ok[k]:
                st["fallback"] += 1
                continue
            st["decision_checked" if cols[7][k].startswith("decision") else "env_checked"] += 1
            st["rows"] += b - a
            if out[a:b].tobytes() != ref[a:b].tobytes():
                st["mismatch"] += 1
                if len(self.reports) < self.max_report:
                    self.reports.append(dict(source=cols[7][k], game=st["games"],
                                             **_diff_report(out[a:b], ref[a:b], LF, self.tb, gid[a:b])))
        self.buf = []

    def play_game(self, seed: int, seat: int, opponent: str, rng):
        env, pe = self.env, self.pe
        T.check_seed(seed)
        self.league.next_seat = seat
        self.league.next_snapshot = None
        env.league_scripted_prob = 0.0
        if opponent == "champion":
            if env._kevinz is None or env.kevinz_spec != "champion_polybots":
                env.kevinz_spec = "champion_polybots"
                env._kevinz = pe.make_kevinz_seat("champion_polybots", env.ef, env.config.size)
            env.league_scripted_prob = 1.0
        else:
            env.config.opponent = opponent
        if not getattr(env.game, "_fuzz_tap", False):
            env.game.play = self._tap_factory(env.game)
            env.game._fuzz_tap = True
        obs, info = env.reset(options=dict(map_seed=seed, learner_seat=seat))
        self.env_point(info)
        done = False
        while not done:
            valid = np.flatnonzero(info["legal_action_valid_mask"])
            if len(valid) == 0:      # nothing valid and not done (the env leaves the game to its caller): stop it
                break
            ids = info["legal_global_ids_padded"]
            gid = int(ids[rng.choice(valid)])
            if gid == 0 and len(valid) > 1 and rng.random() < 0.7:   # end the turn less often: longer games
                gid = int(ids[rng.choice(valid[1:])])
            obs, r, term, trunc, info = env.step(gid)
            done = term or trunc
            if not done:
                self.env_point(info)
        self.stats["games"] += 1
        self.stats["by_opponent"][opponent] = self.stats["by_opponent"].get(opponent, 0) + 1


def fuzz_live(decision_points: int, seed: int, opponents=("random", "rush", "champion"), batch: int = 256) -> dict:
    T.check_seed(seed)
    fz = LiveFuzzer(batch=batch)
    opps = [o for o in opponents if o and (o != "champion" or fz.have_champion)]
    rng = np.random.default_rng([seed, 7])
    t0 = time.time()
    s, k = seed, 0
    while fz.stats["decision_points"] < decision_points:
        fz.play_game(s, 1 + (k // len(opps)) % 2, opps[k % len(opps)], rng)
        s += 1
        k += 1
    fz.flush()
    st = dict(fz.stats, seconds=round(time.time() - t0, 1), first_seed=seed, last_seed=s - 1, opponents=opps,
              champion=fz.have_champion, reports=fz.reports)
    st["fallback_rate"] = st["fallback"] / max(1, st["points"])
    fz.env.close()
    return st


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("live", "traces", "synthetic"), default="live")
    ap.add_argument("--decision-points", type=int, default=50000, help="live: distinct engine decisions")
    ap.add_argument("--states", type=int, default=10000, help="synthetic: made-up states")
    ap.add_argument("--seed", type=int, default=52000, help="first data seed / rng seed (>= 30000)")
    ap.add_argument("--traces", default=str(T.FIXTURE_ROOT / "smoke"), help="traces / synthetic: comma-separated")
    ap.add_argument("--opponents", default="random,rush,champion")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    warnings.simplefilter("ignore", RuntimeWarning)
    sets = [s for s in args.traces.split(",") if s]
    if args.mode == "live":
        st = fuzz_live(args.decision_points, args.seed, tuple(args.opponents.split(",")))
        failed = st["mismatch"] or st["catalog_mismatch"] or st["fallback_rate"] > 0.001
    elif args.mode == "traces":
        st = fuzz_traces(sets)
        failed = st["mismatch"] or st["fallback_rate"] > 0.001
    else:
        st = fuzz_synthetic(sets, args.states, seed=args.seed)
        failed = st["mismatch"] or st["legacy_raised_vec_ok"]
    text = json.dumps(st, indent=1, default=str)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
