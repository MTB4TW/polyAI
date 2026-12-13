"""Element-wise comparison with decoded diff reports (batched-pipeline parity harness, plan M0b).

`assert_same(name, legacy, new)` checks dtype, shape, exact equality (`np.array_equal`, NaN never equal) and
finiteness. On a mismatch it raises with the number of differing elements, the max absolute difference, the max
float ULP distance and the first 10 differing indices decoded through `pol_env/Tribes/py/batched/spec.py`
(observation index -> block, channel, x, y; legal column -> feature name). A bitwise check (`.view(uint)`) is
reported as information only (so -0.0 vs 0.0 shows up without failing `array_equal`).

    from tools.batched.compare import assert_same, diff_report
    assert_same("obs", legacy_obs, new_obs, kind="obs", where="smoke_002 o=17")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

# kind -> how a flat or multi-dimensional index is described
KINDS = ("generic", "obs", "feats", "pbx_planes", "pbx_scalars", "pbx_legal", "tiles")


def _decode(kind: str, shape, flat: int) -> str:
    idx = np.unravel_index(int(flat), shape) if len(shape) else ()
    try:
        from pol_env.Tribes.py.batched import spec
    except ImportError:  # outside combat-on-polybots the spec refuses to import; plain indices then
        spec = None
    if spec is not None:
        if kind == "obs":
            return f"{idx} {spec.describe_obs_index(int(idx[-1]))}"
        if kind == "feats":
            return f"{idx} {spec.decode_legal_col(int(idx[-1]))}"
        if kind == "pbx_legal":
            return f"{idx} {spec.LEGAL_COLS[spec.LEGAL_PBX][int(idx[-1])]}"
        if kind == "pbx_scalars":
            return f"{idx} {spec._CHANNEL_NAMES['pbx_scalars'][int(idx[-1])]}"
        if kind == "pbx_planes" and len(idx) >= 3:
            ch, x, y = (int(v) for v in idx[-3:])
            return f"{idx} {spec._CHANNEL_NAMES['pbx_planes'][ch]} (x={x}, y={y})"
    if kind == "tiles" and len(idx) >= 2:
        plane, tile = int(idx[-2]), int(idx[-1])
        return f"{idx} plane {plane} tile {tile} (x={tile % 11}, y={tile // 11})"
    return str(tuple(int(v) for v in idx))


def _ordered(a: np.ndarray) -> np.ndarray:
    """Floats as integers ordered like the floats (adjacent floats differ by 1)."""
    if a.dtype == np.float32:
        i = a.view(np.int32).astype(np.int64)
        return np.where(i < 0, -(i & 0x7FFFFFFF), i)
    i = a.astype(np.float64).view(np.int64)
    return np.where(i < 0, -(i & 0x7FFFFFFFFFFFFFFF), i)


@dataclass
class DiffReport:
    name: str
    ok: bool
    reason: str = ""
    n_mismatch: int = 0
    n_total: int = 0
    max_abs: float = 0.0
    max_ulp: int = 0
    first: List[str] = field(default_factory=list)
    nonfinite_legacy: int = 0
    nonfinite_new: int = 0
    bitwise_equal: Optional[bool] = None
    where: str = ""

    def __str__(self) -> str:
        head = f"{self.name}{' @ ' + self.where if self.where else ''}: "
        if self.ok:
            extra = "" if self.bitwise_equal in (None, True) else " (equal by value, not bitwise: signed zeros)"
            return head + f"equal ({self.n_total} elements){extra}"
        lines = [head + self.reason]
        if self.n_mismatch:
            lines.append(f"  mismatches {self.n_mismatch}/{self.n_total}, max |diff| {self.max_abs:.9g}, "
                         f"max ULP {self.max_ulp}")
            lines.extend(f"  {s}" for s in self.first)
        if self.nonfinite_legacy or self.nonfinite_new:
            lines.append(f"  non-finite: legacy {self.nonfinite_legacy}, new {self.nonfinite_new}")
        return "\n".join(lines)


def diff_report(name: str, legacy, new, kind: str = "generic", where: str = "", check_finite: bool = True,
                limit: int = 10) -> DiffReport:
    a, b = np.asarray(legacy), np.asarray(new)
    rep = DiffReport(name=name, ok=False, n_total=int(a.size), where=where)
    if a.dtype != b.dtype:
        rep.reason = f"dtype {a.dtype} != {b.dtype}"
        return rep
    if a.shape != b.shape:
        rep.reason = f"shape {a.shape} != {b.shape}"
        return rep
    is_float = np.issubdtype(a.dtype, np.floating)
    if is_float and check_finite:
        rep.nonfinite_legacy = int(np.count_nonzero(~np.isfinite(a)))
        rep.nonfinite_new = int(np.count_nonzero(~np.isfinite(b)))
    neq = a != b
    if is_float:
        both_nan = np.isnan(a) & np.isnan(b)
        neq = neq | both_nan  # array_equal semantics: NaN is never equal
    rep.n_mismatch = int(np.count_nonzero(neq))
    if rep.n_mismatch:
        rep.reason = "values differ"
        flat = np.flatnonzero(neq.reshape(-1))
        if is_float:
            with np.errstate(invalid="ignore", over="ignore"):
                d = np.abs(a.astype(np.float64) - b.astype(np.float64)).reshape(-1)[flat]
                rep.max_abs = float(np.nanmax(d)) if np.isfinite(d).any() else float("nan")
            fin = np.isfinite(a.reshape(-1)[flat]) & np.isfinite(b.reshape(-1)[flat])
            if fin.any():
                oa, ob = _ordered(a.reshape(-1)[flat][fin]), _ordered(b.reshape(-1)[flat][fin])
                rep.max_ulp = int(np.abs(oa - ob).max())
        else:
            rep.max_abs = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).reshape(-1)[flat].max())
        for f in flat[:limit]:
            rep.first.append(f"{_decode(kind, a.shape, int(f))}: legacy {a.reshape(-1)[f]!r} new {b.reshape(-1)[f]!r}")
        return rep
    if check_finite and (rep.nonfinite_legacy or rep.nonfinite_new):
        rep.reason = "non-finite values"
        return rep
    rep.ok = True
    if is_float:
        u = {4: np.uint32, 8: np.uint64, 2: np.uint16}.get(a.dtype.itemsize)
        if u is not None:
            rep.bitwise_equal = bool(np.array_equal(np.ascontiguousarray(a).view(u), np.ascontiguousarray(b).view(u)))
    return rep


class Mismatch(AssertionError):
    def __init__(self, report: DiffReport):
        super().__init__(str(report))
        self.report = report


def assert_same(name: str, legacy, new, kind: str = "generic", where: str = "", check_finite: bool = True,
                bitwise: bool = False) -> DiffReport:
    """Raise Mismatch (an AssertionError) unless legacy and new are identical; `bitwise=True` also fails on a
    bit difference that compares equal by value (signed zeros)."""
    rep = diff_report(name, legacy, new, kind=kind, where=where, check_finite=check_finite)
    if not rep.ok:
        raise Mismatch(rep)
    if bitwise and rep.bitwise_equal is False:
        rep.ok = False
        rep.reason = "equal by value but not bitwise (signed zeros)"
        raise Mismatch(rep)
    return rep


def compare_dicts(name: str, legacy: dict, new: dict, kinds: Optional[dict] = None, where: str = "",
                  check_finite: bool = False) -> List[DiffReport]:
    """diff_report for every key of either dict (a key present on one side only is a mismatch)."""
    kinds = kinds or {}
    out = []
    for k in sorted(set(legacy) | set(new)):
        if k not in legacy or k not in new:
            out.append(DiffReport(name=f"{name}.{k}", ok=False, where=where,
                                  reason="missing in " + ("legacy" if k not in legacy else "new")))
            continue
        out.append(diff_report(f"{name}.{k}", legacy[k], new[k], kind=kinds.get(k, "generic"), where=where,
                               check_finite=check_finite))
    return out
