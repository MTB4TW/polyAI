#!/usr/bin/env python
"""A digest of every batched vec kernel's output on the committed golden traces (11x11, JVM-free).

`digest()` runs, on every state of every smoke trace (pol_env/Tribes/py/tests/data/batched/smoke) stacked as one
tick, the vec kernels of the observation pipeline: the catalog (legal CSR), base_obs, legal_features, the eight
polybots_extra groups (dict memory mode, one fresh memory dict per state), privileged and the tribe inputs. It hashes
their outputs (observation rows, legal columns, CSR, ok masks) with sha256, one hash per component.

The veckernel change (vec kernels at any board side) must not change a single bit at 11x11: tests/test_veckernel.py
compares this digest with the one recorded on the code before the change (commit 6272e6de, printed by running this
script there). Diagnostic tool; it reads no rule data.

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots nice -n 15 .venv/bin/python tools/batched/veckernel_digest.py
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
SMOKE = REPO / "pol_env/Tribes/py/tests/data/batched/smoke"


def _stack_traces():
    from tools.batched import traces as T

    files = sorted(glob.glob(str(SMOKE / "*.npz")))
    if not files:
        raise FileNotFoundError(f"no golden traces in {SMOKE}")
    parts, names = [], None
    for f in files:
        tr = T.load_trace(f)
        names = names or tr.names()
        parts.append(tr.data)
    off, moves, prev = [0], [], []
    for d in parts:
        base = off[-1]
        off += list(base + d["s_moves_off"][1:])
        moves.append(d["s_moves"])
        prev.append(d["s_previews"])
    cat = lambda k: np.concatenate([d[k] for d in parts])  # noqa: E731
    other = SimpleNamespace(tiles=cat("s_other_tiles"), scalars=cat("s_other_scalars"),
                            players=cat("s_other_players"), tech=cat("s_other_tech"))
    keep = np.flatnonzero(cat("s_other_present"))
    ta = SimpleNamespace(tiles=cat("s_tiles"), scalars=cat("s_scalars"), players=cat("s_players"), tech=cat("s_tech"),
                         moves_off=np.array(off, np.int64), moves=np.concatenate(moves), previews=np.concatenate(prev),
                         _other=other)
    ta.other = lambda: other
    viewer = ta.scalars[:, 0].astype(np.int64)
    turns = cat("s_turns_ended")[np.arange(len(viewer)), viewer].astype(np.int64)
    return ta, keep, turns, names


def _h(*arrays) -> str:
    m = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a))
        m.update(str((a.dtype.str, a.shape)).encode())
        m.update(a.tobytes())
    return m.hexdigest()


def digest() -> dict:
    """{component: sha256} of the vec kernels' outputs on the golden traces (see the module docstring)."""
    from tools.batched.record_traces import COACH_ENV

    env = dict(os.environ)
    env.update(COACH_ENV)
    env.pop("POLYVISION_TRIBE_INPUTS", None)
    with mock.patch.dict(os.environ, env, clear=True):
        from pol_env.Tribes.py.batched import kernels as K
        from pol_env.Tribes.py.batched import spec
        from pol_env.Tribes.py.batched import wiring as W
        from pol_env.Tribes.py.batched.kernels import base_obs as B
        from pol_env.Tribes.py.batched.kernels import catalog as C
        from pol_env.Tribes.py.batched.kernels import legal_features as LF
        from pol_env.Tribes.py.batched.kernels import privileged as PV
        from pol_env.Tribes.py.batched.kernels.tribe import tribe_block

        W.load_vec_kernels()
        ta, sel, turns, names = _stack_traces()
        G, g = len(ta.scalars), len(sel)
        out = {}
        cspec = C.CatalogSpec.from_env(environ=env)
        csr = C.legal_from_moves(ta, sel, C.tables_for(cspec, names))
        out["catalog"] = _h(csr.offsets, csr.gid, csr.type_idx, csr.raw_row, csr.ok)
        obs = np.zeros((g, spec.OBS_DIM), np.float32)
        ok = B.base_obs(ta, sel, obs, turns[sel])
        out["base_obs"] = _h(obs, ok)
        tb = LF.tables_for(cspec, names, "polytopia_2_15")
        feats, okf = LF.compute(ta, sel, csr.offsets, csr.gid, csr.raw_row, tb)
        out["legal_features"] = _h(feats, okf)
        priv = np.zeros((g, spec.OBS_DIM), np.float32)
        okp = PV.privileged(ta, ta.other(), sel, priv, turns[sel])
        out["privileged"] = _h(priv, okp)
        out["tribe"] = _h(tribe_block(ta.tiles, ta.scalars, ta.players, sel, None, False))
        tt = np.zeros(G, np.int64)
        tt[sel] = turns[sel]
        for comp in W.PBX_COMPONENTS:
            mem = [None] * G
            for s in sel.tolist():
                mem[s] = {}
            ctx = K.TickContext(tick=ta, legal=csr, extras={"engine_names": names, "names": names,
                                                            "turns_ended": tt, "turns": tt, "pbx_memory": mem})
            ko = K.KernelOut.for_selection(G, sel, obs=np.zeros((g, spec.OBS_DIM), np.float32),
                                           feats=np.zeros((int(csr.offsets[-1]), spec.LEGAL_FEAT_DIM), np.float32))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                okg = np.asarray(K._REGISTRY[(comp, "vec")]()(ctx, sel, ko), bool)
            out[comp] = _h(ko.obs, ko.feats, okg)
        out["_states"] = int(g)
        out["_legal_rows"] = int(csr.offsets[-1])
    return out


if __name__ == "__main__":
    print(json.dumps(digest(), indent=1, sort_keys=True))
