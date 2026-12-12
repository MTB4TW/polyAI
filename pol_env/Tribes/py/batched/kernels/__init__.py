"""The kernel contract (frozen in M0b; plan section 3.3).

A *component* (catalog, base_obs, one polybots_extra group, the reward, ...) has a `legacy` implementation (a
per-slot loop over today's functions, through `SlotGame` / a turn adapter) and, once ported, a `vec` one (array
code). Both are `Kernel`s:

    ok = kernel(ctx, sel, out)      # sel: int64 slot indices; returns ok bool[len(sel)]

- A kernel writes only its own slice of the preallocated outputs (`out.obs[rows, block]`, `out.feats[.., cols]`),
  for the rows of `sel` only (`rows = out.rows(sel)`).
- Where `ok` is False the dispatcher reruns those slots with the legacy kernel and adds them to
  `STATS[name]["fallback"]`. A legacy kernel always returns all True.
- Tests assert a fallback rate of at most 0.1% on the `full` traces (`fallback_rate`), so no test can pass by
  falling back everywhere.
- `KernelSet.from_flag("catalog=vec,base_obs=vec,pbx.units=legacy")`; the default is `all=legacy`. A group prefix
  (`pbx=vec`) sets every component under it; later entries override earlier ones.

Nothing here computes anything yet: M2 registers the legacy kernels (`kernels/legacy.py`), M5 the vec ones.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Literal, Optional, Protocol, Tuple, runtime_checkable

import numpy as np

Impl = Literal["legacy", "vec"]
IMPLS: Tuple[str, ...] = ("legacy", "vec")

PBX_GROUPS = ("units", "cities", "territory", "terrain", "threat", "memory", "opponent", "actions")
COMPONENTS: Tuple[str, ...] = (
    "catalog",            # legal list: engine rows -> sorted global ids (+ type index, raw row), 512 cap, filters
    "base_obs",           # the 182-plane base observation without the pbx block, and the 161 base scalars
    "legal_features",     # the 47 base + 4 attack-outcome legal columns
    "privileged",         # merged-view observation for the privileged critic (pbx block zero)
    *(f"pbx.{g}" for g in PBX_GROUPS),
    "reward",             # combat reward terms
    "unit_ids",           # the unit-id follow map (_carry_id)
    "rush",               # scripted rush opponent
    "champion",           # kevinz917 champion port
    "snapshot",           # league snapshot opponent
)


@dataclass
class LegalCSR:
    offsets: np.ndarray   # int64[g+1]
    gid: np.ndarray       # int32[R'] ascending within each slot
    type_idx: np.ndarray  # int16[R']
    raw_row: np.ndarray   # int32[R'] engine move row (id_to_raw, then arena_index)
    ok: np.ndarray        # bool[g]

    def __post_init__(self):
        g = len(self.offsets) - 1
        if g < 0 or len(self.ok) != g:
            raise ValueError("LegalCSR: offsets must be g+1 long and ok g long")
        r = int(self.offsets[-1]) if g >= 0 else 0
        for name in ("gid", "type_idx", "raw_row"):
            if len(getattr(self, name)) != r:
                raise ValueError(f"LegalCSR: {name} has {len(getattr(self, name))} rows, offsets say {r}")

    def counts(self) -> np.ndarray:
        return np.diff(self.offsets)


@dataclass
class TickContext:
    """What a kernel may read for one tick: the engine arrays (`engine_batch.TickArrays`), the per-slot state
    (`slot_state.SlotState`, SoA), the role of each selected slot (0 learner, 1 opponent), the legal CSR once the
    catalog ran, and the legacy adapters (`SlotGame` per slot) for legacy kernels."""
    tick: Any
    state: Any = None
    role: Optional[np.ndarray] = None
    legal: Optional[LegalCSR] = None
    games: Any = None
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class KernelOut:
    """Preallocated outputs for the g selected slots of a tick. Row r belongs to the slot with
    `row_of_slot[slot] == r` (-1: not selected this tick), so a kernel called on any subset of the selection writes
    `out.obs[out.row_of_slot[sel]]`, and the dispatcher's legacy fallback reuses the same buffers. `feats` rows of
    output row r are `legal.offsets[r]:legal.offsets[r+1]` (the tick's LegalCSR is per output row)."""
    row_of_slot: np.ndarray               # int64[G]
    obs: Optional[np.ndarray] = None      # float32[g, 22423]
    feats: Optional[np.ndarray] = None    # float32[R', 161]
    priv: Optional[np.ndarray] = None     # float32[g, 22423]
    extras: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def for_selection(cls, G: int, sel: np.ndarray, **arrays) -> "KernelOut":
        row = np.full(int(G), -1, dtype=np.int64)
        row[np.asarray(sel, dtype=np.int64)] = np.arange(len(sel), dtype=np.int64)
        return cls(row_of_slot=row, **arrays)

    def rows(self, sel: np.ndarray) -> np.ndarray:
        r = self.row_of_slot[np.asarray(sel, dtype=np.int64)]
        if (r < 0).any():
            raise IndexError("KernelOut: a selected slot has no output row")
        return r


@runtime_checkable
class Kernel(Protocol):
    name: str
    impl: Impl

    def __call__(self, ctx: TickContext, sel: np.ndarray, out: KernelOut) -> np.ndarray: ...


# name -> {"calls", "slots", "fallback"}: rows the kernel was asked for and rows the legacy kernel redid.
STATS: Dict[str, Dict[str, int]] = defaultdict(lambda: {"calls": 0, "slots": 0, "fallback": 0})


def reset_stats() -> None:
    STATS.clear()


def fallback_rate(name: str) -> float:
    s = STATS.get(name)
    return 0.0 if not s or not s["slots"] else s["fallback"] / s["slots"]


_REGISTRY: Dict[Tuple[str, str], Callable[[], Kernel]] = {}


def register(name: str, impl: str, factory: Callable[[], Kernel]) -> None:
    """Make `impl` of component `name` available (a factory, so registering imports nothing heavy)."""
    if name not in COMPONENTS:
        raise ValueError(f"unknown component {name!r}; components: {COMPONENTS}")
    if impl not in IMPLS:
        raise ValueError(f"unknown impl {impl!r}; impls: {IMPLS}")
    _REGISTRY[(name, impl)] = factory


def registered(name: str, impl: str) -> bool:
    return (name, impl) in _REGISTRY


def parse_flag(flag: Optional[str]) -> Dict[str, str]:
    """'all=legacy,pbx=vec,pbx.threat=legacy' -> {component: impl} for every component (later entries win)."""
    out = {c: "legacy" for c in COMPONENTS}
    for part in [p.strip() for p in str(flag or "all=legacy").split(",") if p.strip()]:
        if "=" not in part:
            raise ValueError(f"--kernels entry {part!r}: expected name=impl")
        key, impl = (s.strip() for s in part.split("=", 1))
        if impl not in IMPLS:
            raise ValueError(f"--kernels {part!r}: impl must be one of {IMPLS}")
        if key == "all":
            targets = list(COMPONENTS)
        elif key in COMPONENTS:
            targets = [key]
        else:
            targets = [c for c in COMPONENTS if c.startswith(key + ".")]
            if not targets:
                raise ValueError(f"--kernels {part!r}: unknown component or group {key!r}")
        for c in targets:
            out[c] = impl
    return out


class KernelSet:
    def __init__(self, choice: Dict[str, str]):
        self.choice = dict(choice)
        self._cache: Dict[Tuple[str, str], Kernel] = {}

    @classmethod
    def from_flag(cls, flag: Optional[str] = "all=legacy") -> "KernelSet":
        return cls(parse_flag(flag))

    def flag(self) -> str:
        """Canonical string (sorted, every component), for logs and the parity certificate."""
        return ",".join(f"{c}={self.choice[c]}" for c in COMPONENTS)

    def _kernel(self, name: str, impl: str) -> Kernel:
        key = (name, impl)
        if key not in self._cache:
            if key not in _REGISTRY:
                raise KeyError(f"no {impl} kernel registered for {name!r}")
            k = _REGISTRY[key]()
            if getattr(k, "name", None) != name or getattr(k, "impl", None) != impl:
                raise ValueError(f"kernel registered as {key} reports ({getattr(k, 'name', None)}, "
                                 f"{getattr(k, 'impl', None)})")
            self._cache[key] = k
        return self._cache[key]

    def get(self, name: str) -> Kernel:
        return self._kernel(name, self.choice[name])

    def run(self, name: str, ctx: TickContext, sel: np.ndarray, out: KernelOut) -> np.ndarray:
        """Run the chosen kernel on `sel`; slots where it says not ok are redone by the legacy kernel (and counted).
        Returns the final ok mask (all True unless the legacy kernel itself failed, which raises)."""
        sel = np.asarray(sel, dtype=np.int64)
        st = STATS[name]
        st["calls"] += 1
        st["slots"] += int(len(sel))
        k = self.get(name)
        ok = np.asarray(k(ctx, sel, out), dtype=bool)
        if ok.shape != sel.shape:
            raise ValueError(f"kernel {name}/{k.impl} returned ok of shape {ok.shape} for {sel.shape} slots")
        if k.impl != "legacy" and not ok.all():
            redo = np.flatnonzero(~ok)
            st["fallback"] += int(len(redo))
            legacy = self._kernel(name, "legacy")
            ok2 = np.asarray(legacy(ctx, sel[redo], out), dtype=bool)
            if not ok2.all():
                raise RuntimeError(f"legacy kernel {name} failed on slots {sel[redo][~ok2].tolist()}")
            ok = ok.copy()
            ok[redo] = True
        elif not ok.all():
            raise RuntimeError(f"legacy kernel {name} failed on slots {sel[~ok].tolist()}")
        return ok
