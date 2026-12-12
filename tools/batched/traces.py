"""Golden-trace format of the batched-pipeline parity harness (plan M0b).

One compressed npz per game, written by tools/batched/record_traces.py from the **legacy** env. Every array is
plain numeric or unicode (no pickles), so `np.load(..., allow_pickle=False)` reads it.

Index spaces
- states  s = 0..S-1   the game before decision s (S = D + 1: the last state is after the last decision)
- plays   d = 0..D-1   every engine decision of both seats, in order (state d -> state d+1)
- learner observation points o (every `_observe` of the env, including auto-EndTurn states with nothing valid)
- attach points a      every polybots_extra.attach call (learner role 0, snapshot opponent role 1) with the
                       memory digest after it
- opponent policy rows q (every snapshot `act` call: its inputs, probabilities and choice)
- learner rows k       one per env.step: the action, reward, reward terms, done flags, counters

Keys
  meta_json                       json: map seed, tribes, seats, opponent, learner policy, engine pin, names, ...
  s_tiles int16[S,29,121]  s_scalars int32[S,3]  s_players int64[S,4,4]  s_tech int16[S,51]
  s_moves_off int64[S+1]   s_moves int32[R,6]    s_previews int16[R,4]
  s_other_tiles/_scalars/_players/_tech           the other seat's view (other_views) at every state
  s_progression int32[S,73]  s_city_work int16[S,121]  s_status uint8[S]  s_winner int32[S]
  s_turns_ended int16[S,3]  s_kills int16[S,3]       EngineGame counters at the state (index = seat)
  d_seat int8[D]  d_row int32[D]  d_kind int16[D]  d_source int8[D] (SOURCES)  d_applied uint8[D]
  o_state int32[O]  o_turns int16[O]  o_attach int32[O]  o_valid_any bool[O]  o_returned bool[O]
  o_obs_{off,idx,val}             sparse obs (bitwise: -0.0 is kept)
  o_ids_off int64[O+1]  o_ids int64[N]  o_feats float32[N,161]       ids[:n], feats[:n]
  o_i2r_off int64[O+1]  o_i2r_gid int64[M]  o_i2r_raw int32[M]       id_to_raw in dict order
  o_ai_off int64[O+1]   o_arena_index int32[L]                         tr.arena_index (raw -> engine row)
  o_priv_{off,idx,val}            privileged obs at returned observation points (empty elsewhere)
  a_state int32[A]  a_role int8[A]  a_turns int16[A]
  a_planes_{off,idx,val}  a_scalars float32[A,240]  a_legal_off int64[A+1]  a_legal float32[L,110]
  a_digest uint8[A,16]  a_group_digest uint8[A,4,16] (memory, territory, opponent, terrain)
  q_state int32[Q]  q_gid int64[Q]  q_obs_{off,idx,val}  q_ids_off  q_ids  q_feats  q_probs float32[N]
  c_play int32[C]  c_triple int32[C,3]   champion decisions: play index and (family, source, target)
  k_obs int32[K]  k_gid int64[K]  k_slot int16[K]  k_row int32[K]  k_play_range int32[K,2]
  k_reward float64[K]  k_terminated/k_truncated bool[K]  k_outcome int8[K] (OUTCOMES)  k_turn_count int16[K]
  k_dtt int16[K]  k_counts int32[K,3] (auto_end_turn, deferred_capture, opponent_moves)
  k_outcome_reward/k_shaping/k_events/k_potential float64[K]
  k_terms float64[K,P]  k_term_present bool[K,P]   names in meta["reward_terms"]
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterator, List, Optional, Sequence

import numpy as np

TRACE_VERSION = 1
REPO_ROOT = Path(__file__).resolve().parents[2]
TRACE_ROOT = REPO_ROOT / "runs/positions/batched"     # never committed (CLAUDE.md rule 3)
FIXTURE_ROOT = REPO_ROOT / "pol_env/Tribes/py/tests/data/batched"   # small committed fixtures only

SOURCES = ("learner_policy", "learner_deferred_capture", "learner_cap_end_turn", "learner_auto_end_turn",
           "opp_rush", "opp_champion", "opp_snapshot", "opp_heuristic", "opp_cap_end_turn", "opp_other")
SOURCE = {name: i for i, name in enumerate(SOURCES)}
OUTCOMES = ("ongoing", "win", "loss", "timeout")
MEMORY_GROUPS = ("memory", "territory", "opponent", "terrain")
COUNT_KEYS = ("auto_end_turn", "deferred_capture", "opponent_moves")
MIN_DATA_SEED = 30000
FORBIDDEN_SEEDS = range(20000, 30000)


def check_seed(seed: int) -> int:
    seed = int(seed)
    if seed in FORBIDDEN_SEEDS or seed < MIN_DATA_SEED:
        raise ValueError(f"seed {seed}: parity traces use data seeds >= {MIN_DATA_SEED} only (20000-29999 are "
                         "reserved and never used)")
    return seed


# --- bitwise sparse / CSR packing ---------------------------------------------------------------------------------

def sparse(vec: np.ndarray):
    """(idx int32, val float32) of every element whose bits are not all zero (so -0.0 survives the round trip)."""
    v = np.ascontiguousarray(np.asarray(vec, dtype=np.float32).reshape(-1))
    idx = np.flatnonzero(v.view(np.uint32) != 0).astype(np.int32)
    return idx, v[idx]


def dense(idx: np.ndarray, val: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(int(n), dtype=np.float32)
    out[np.asarray(idx, dtype=np.int64)] = val
    return out


def pack_csr(rows: Sequence[np.ndarray], dtype, width: Optional[int] = None):
    """(offsets int64[n+1], values) from a list of arrays (each [k] or [k, width])."""
    off = np.zeros(len(rows) + 1, dtype=np.int64)
    for i, r in enumerate(rows):
        off[i + 1] = off[i] + len(r)
    if rows and int(off[-1]):
        vals = np.concatenate([np.asarray(r, dtype=dtype).reshape((len(r),) + (() if width is None else (width,)))
                               for r in rows])
    else:
        vals = np.zeros((0,) if width is None else (0, width), dtype=dtype)
    return off, vals


def pack_sparse(vecs: Sequence[Optional[np.ndarray]]):
    idxs, vals = [], []
    for v in vecs:
        if v is None:
            idxs.append(np.zeros(0, np.int32))
            vals.append(np.zeros(0, np.float32))
        else:
            i, x = sparse(v)
            idxs.append(i)
            vals.append(x)
    off, idx = pack_csr(idxs, np.int32)
    _, val = pack_csr(vals, np.float32)
    return off, idx, val


# --- memory digests -----------------------------------------------------------------------------------------------

def _feed(h, obj, skip=("turn_obj",)):
    if obj is None:
        h.update(b"N")
    elif isinstance(obj, dict):
        h.update(b"D%d" % len(obj))
        for k in sorted(obj, key=lambda k: (str(type(k)), str(k))):
            if k in skip:
                continue
            h.update(b"k" + str(k).encode())
            _feed(h, obj[k], skip)
    elif isinstance(obj, (list, tuple)):
        h.update((b"L" if isinstance(obj, list) else b"T") + b"%d" % len(obj))
        for x in obj:
            _feed(h, x, skip)
    elif isinstance(obj, (set, frozenset)):
        h.update(b"S%d" % len(obj))
        for x in sorted(obj, key=repr):
            _feed(h, x, skip)
    elif isinstance(obj, np.ndarray):
        a = np.ascontiguousarray(obj)
        h.update(b"A" + a.dtype.str.encode() + repr(a.shape).encode())
        h.update(a.tobytes())
    elif isinstance(obj, (bool, np.bool_)):
        h.update(b"b1" if obj else b"b0")
    elif isinstance(obj, (int, np.integer)):
        h.update(b"i" + str(int(obj)).encode())
    elif isinstance(obj, (float, np.floating)):
        h.update(b"f" + np.float64(obj).tobytes() + np.dtype(type(obj)).str.encode()
                 if isinstance(obj, np.floating) else b"f" + np.float64(obj).tobytes())
    elif isinstance(obj, str):
        h.update(b"s" + obj.encode())
    elif hasattr(obj, "__slots__"):
        h.update(b"O" + type(obj).__name__.encode())
        for k in obj.__slots__:
            h.update(b"k" + k.encode())
            _feed(h, getattr(obj, k, None), skip)
    elif hasattr(obj, "__dict__"):
        h.update(b"O" + type(obj).__name__.encode())
        _feed(h, vars(obj), skip)
    else:
        h.update(b"r" + repr(obj).encode())


def digest(obj) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    _feed(h, obj)
    return h.digest()


def memory_digest(memory: Optional[dict]):
    """(digest of the whole seat memory, [digest of each MEMORY_GROUPS entry]); `turn_obj` (an identity guard) is
    left out, everything else (arrays with dtype and shape, counters, ghosts, caches) is in."""
    memory = memory or {}
    return digest(memory), [digest(memory.get(g)) for g in MEMORY_GROUPS]


# --- reading ------------------------------------------------------------------------------------------------------

@dataclass
class Trace:
    path: Path
    data: Dict[str, np.ndarray]
    meta: dict

    def __getitem__(self, key):
        return self.data[key]

    def __contains__(self, key):
        return key in self.data

    @property
    def n_states(self) -> int:
        return int(len(self.data["s_status"]))

    @property
    def n_plays(self) -> int:
        return int(len(self.data["d_row"]))

    def csr(self, prefix: str, i: int, off_key: Optional[str] = None) -> np.ndarray:
        off = self.data[off_key or f"{prefix}_off"]
        return self.data[prefix][int(off[i]):int(off[i + 1])]

    def sparse_vec(self, prefix: str, i: int, n: int) -> np.ndarray:
        off = self.data[f"{prefix}_off"]
        a, b = int(off[i]), int(off[i + 1])
        return dense(self.data[f"{prefix}_idx"][a:b], self.data[f"{prefix}_val"][a:b], n)

    def state_moves(self, s: int) -> np.ndarray:
        return self.csr("s_moves", s, "s_moves_off")

    def state_previews(self, s: int) -> np.ndarray:
        return self.csr("s_previews", s, "s_moves_off")

    def names(self) -> dict:
        return self.meta["engine_names"]

    def turn(self, s: int) -> SimpleNamespace:
        """The mover's turn at state s, as EngineGame.turn() builds it."""
        d = self.data
        return SimpleNamespace(game="slot0", seat=int(d["s_scalars"][s][0]), size=int(self.meta["size"]),
                               tiles=d["s_tiles"][s], scalars=d["s_scalars"][s], players=d["s_players"][s],
                               tech=d["s_tech"][s], moves=self.state_moves(s), previews=self.state_previews(s),
                               names=self.names())

    def other_turn(self, s: int) -> SimpleNamespace:
        d, names = self.data, self.names()
        return SimpleNamespace(game="slot0", seat=int(d["s_other_scalars"][s][0]), size=int(self.meta["size"]),
                               tiles=d["s_other_tiles"][s], scalars=d["s_other_scalars"][s],
                               players=d["s_other_players"][s], tech=d["s_other_tech"][s],
                               moves=np.zeros((0, len(names["move_fields"])), dtype=np.int32),
                               previews=np.zeros((0, 4), dtype=np.int16), names=names)

    def where(self, **coords) -> str:
        m = self.meta
        base = f"{self.path.name} (seed {m.get('map_seed')}, learner seat {m.get('learner_seat')}, " \
               f"opponent {m.get('opponent')})"
        return base + "".join(f", {k} {v}" for k, v in coords.items())


def load_trace(path) -> Trace:
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    meta = json.loads(str(data.pop("meta_json")))
    if int(meta.get("trace_version", -1)) != TRACE_VERSION:
        raise ValueError(f"{path}: trace version {meta.get('trace_version')} (this code reads {TRACE_VERSION})")
    return Trace(path, data, meta)


def trace_files(trace_set) -> List[Path]:
    """Files of a trace set: a directory, a set name under TRACE_ROOT (smoke, full, edge), or one file."""
    p = Path(trace_set)
    if not p.exists() and (TRACE_ROOT / str(trace_set)).exists():
        p = TRACE_ROOT / str(trace_set)
    if p.is_file():
        return [p]
    if not p.is_dir():
        raise FileNotFoundError(f"trace set {trace_set!r}: no such file or directory (record it with "
                                "tools/batched/record_traces.py)")
    return sorted(p.glob("*.npz"))


def iter_traces(trace_set, check_pin: bool = True) -> Iterator[Trace]:
    for f in trace_files(trace_set):
        t = load_trace(f)
        if check_pin:
            from pol_env.Tribes.py.batched.spec import check_engine_pin

            check_engine_pin(t.meta)
        yield t


def save_trace(path, arrays: Dict[str, np.ndarray], meta: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(meta, trace_version=TRACE_VERSION)
    np.savez_compressed(path, meta_json=np.array(json.dumps(meta, sort_keys=True)), **arrays)
    return path


LIVE_FIELDS = (("tiles", np.int16), ("scalars", np.int32), ("players", np.int64), ("tech", np.int16),
               ("moves", np.int32), ("previews", np.int16), ("other_tiles", np.int16), ("other_scalars", np.int32),
               ("other_players", np.int64), ("other_tech", np.int16), ("progression", np.int32),
               ("city_work", np.int16))


def live_digest(live: dict) -> bytes:
    """Digest of one slot's raw engine arrays (a dict as replay_parity._slot_live builds it: tiles, scalars,
    players, tech, moves, previews, status, winner and, when present, other_*, progression, city_work).
    The arrays must already have the trace's dtypes (LIVE_FIELDS): a dtype change is refused, not cast away, so a
    digest-only comparison still catches it."""
    h = hashlib.blake2b(digest_size=16)
    for name, dt in LIVE_FIELDS:
        if name in live:
            arr = np.asarray(live[name])
            if arr.dtype != np.dtype(dt):
                raise TypeError(f"live_digest: {name} has dtype {arr.dtype}, the trace format has {np.dtype(dt)}")
            h.update(name.encode())
            h.update(np.ascontiguousarray(arr).tobytes())
    h.update(bytes([int(live["status"])]))
    h.update(np.int32(live["winner"]).tobytes())
    return h.digest()


def state_live(trace: Trace, s: int) -> dict:
    d = trace.data
    live = dict(tiles=d["s_tiles"][s], scalars=d["s_scalars"][s], players=d["s_players"][s], tech=d["s_tech"][s],
                moves=trace.state_moves(s), previews=trace.state_previews(s), status=int(d["s_status"][s]),
                winner=int(d["s_winner"][s]), progression=d["s_progression"][s], city_work=d["s_city_work"][s])
    if bool(d["s_other_present"][s]):
        live.update(other_tiles=d["s_other_tiles"][s], other_scalars=d["s_other_scalars"][s],
                    other_players=d["s_other_players"][s], other_tech=d["s_other_tech"][s])
    return live


def state_digest(trace: Trace, s: int) -> bytes:
    """Digest of every raw engine array of state s (what the engine-only fixture stores)."""
    return live_digest(state_live(trace, s))


# --- the engine-only fixture (committed; L0 runs on it without the JVM or checkpoints) -------------------------------

ENGINE_FIXTURE = FIXTURE_ROOT / "engine_digests.npz"
ENGINE_META_KEYS = ("map_seed", "map", "tribes", "learner_seat", "opponent", "tag", "engine_fast_version",
                    "rules_sha256", "config")


def export_engine_fixture(trace_sets: Sequence, out=ENGINE_FIXTURE) -> Path:
    """Per game: the decisions (engine rows) and a digest of every state's raw arrays, from full traces."""
    games, rows, digests, other, status = [], [], [], [], []
    for ts in trace_sets:
        for t in iter_traces(ts):
            games.append({k: t.meta.get(k) for k in ENGINE_META_KEYS} | {"file": t.path.name})
            rows.append(t["d_row"])
            digests.append(np.stack([np.frombuffer(state_digest(t, s), np.uint8) for s in range(t.n_states)]))
            other.append(t["s_other_present"])
            status.append(t["s_status"])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    row_off, row_vals = pack_csr(rows, np.int32)
    st_off, dig = pack_csr(digests, np.uint8, 16)
    _, oth = pack_csr(other, bool)
    _, sta = pack_csr(status, np.uint8)
    np.savez_compressed(out, meta_json=np.array(json.dumps({"trace_version": TRACE_VERSION, "games": games})),
                        row_off=row_off, rows=row_vals, state_off=st_off, digests=dig, other=oth, status=sta)
    return out


def load_engine_fixture(path=ENGINE_FIXTURE) -> List[Trace]:
    """The fixture's games as minimal Traces (d_row, s_digest, s_other_present, s_status and the meta) that
    replay_parity.replay_in_batch(..., digests_only=True) replays."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    meta = json.loads(str(d["meta_json"]))
    out = []
    for g, gm in enumerate(meta["games"]):
        a, b = int(d["row_off"][g]), int(d["row_off"][g + 1])
        c, e = int(d["state_off"][g]), int(d["state_off"][g + 1])
        data = {"d_row": d["rows"][a:b], "s_digest": d["digests"][c:e], "s_other_present": d["other"][c:e],
                "s_status": d["status"][c:e]}
        out.append(Trace(path.with_name(f"{path.name}:{gm['file']}"), data, dict(gm)))
    return out


if __name__ == "__main__":  # python tools/batched/traces.py export-engine-fixture smoke edge [--out PATH]
    import argparse
    import sys

    sys.path.insert(0, str(REPO_ROOT))
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("export-engine-fixture",))
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--out", default=str(ENGINE_FIXTURE))
    args = ap.parse_args()
    p = export_engine_fixture(args.sets, args.out)
    print(f"{p}: {p.stat().st_size / 1e3:.1f} kB")
