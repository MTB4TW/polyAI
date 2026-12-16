"""Extra polybots inputs for the combat policy (POLYVISION_POLYBOTS_EXTRA=1, polybots engine only, CHANGELOG 117).

B0 (the Oumaji polybots checkpoint) sees each unit's type and owner, territory, terrain and a few scalars. This
package adds what a human player sees on screen or remembers, and B0 cannot (b0-missing-features-handoff.md):
unit HP split by owner, kills and promotion, which own units can still act (from the legal list), the enemy
capital, city levels, walls and true growth, territory by owner, terrain and resources one-hot, a threat map,
memory across decisions (last-seen enemies, what changed since our last turn), the opponent's tribe, score and
inferred techs, our seat, and per-action context (destination danger, target value).

Every group is a module with three name tuples and one function:

    PLANES  = ("name", ...)   # per-tile planes, each [x][y] (size x size), as tools/arena_bot.Planes
    SCALARS = ("name", ...)
    LEGAL   = ("name", ...)   # per legal action (tr.legal order)
    def compute(ctx) -> dict(planes=float32[len(PLANES), size, size], scalars=float32[len(SCALARS)],
                             legal=float32[len(ctx.tr.legal), len(LEGAL)])

Rules for every group: read only `ctx.turn` (the mover's own view: tiles, scalars, players, tech, moves,
previews) and `ctx.tr` (its translation), never the other seat's view; values finite and roughly in [-1, 2];
`ctx.memory` is None when no memory is kept (the privileged critic's input): then return zeros for memory
features and do not fail. The order of GROUPS and of each tuple is the checkpoint contract: append, never reorder.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

GROUPS = ("units", "cities", "territory", "terrain", "threat", "memory", "opponent", "actions")
PBX_OBS_KEY = "_polybots_extra"


def group_modules():
    return [importlib.import_module(f"{__name__}.{g}") for g in GROUPS]


def plane_names() -> tuple:
    return tuple(f"{m.__name__.rsplit('.', 1)[-1]}.{n}" for m in group_modules() for n in m.PLANES)


def scalar_names() -> tuple:
    return tuple(f"{m.__name__.rsplit('.', 1)[-1]}.{n}" for m in group_modules() for n in m.SCALARS)


def legal_names() -> tuple:
    return tuple(f"{m.__name__.rsplit('.', 1)[-1]}.{n}" for m in group_modules() for n in m.LEGAL)


@dataclass
class Ctx:
    """One decision of one seat. `memory` persists across the decisions of that seat in one game (a dict each
    group may keep its own key in), or is None (no memory: zeros)."""
    turn: object
    tr: object
    turns_ended: int
    memory: Optional[dict] = None
    _p: object = field(default=None, repr=False)

    @property
    def p(self):
        if self._p is None:
            from tools import arena_bot as ab
            self._p = ab.planes(self.turn)
        return self._p

    @property
    def size(self) -> int:
        return int(self.turn.size)

    @property
    def me(self) -> int:
        names = list(self.turn.names["scalar_fields"])
        return int(self.turn.scalars[names.index("viewer")])

    def field(self, table: str, row, name: str):
        return row[list(self.turn.names[table]).index(name)]

    @property
    def explored(self) -> np.ndarray:
        return self.p["explored"] == 1

    @property
    def own_units(self) -> np.ndarray:
        return self.explored & (self.p["unit_kind"] > 0) & (self.p["unit_owner"] == self.me)

    @property
    def enemy_units(self) -> np.ndarray:
        return self.explored & (self.p["unit_kind"] > 0) & (self.p["unit_owner"] > 0) & (self.p["unit_owner"] != self.me)


def compute_all(ctx: Ctx) -> dict:
    """Every group's output, concatenated in contract order: planes [C, size, size], scalars [S], legal [L, F]."""
    size, n_legal = ctx.size, len(ctx.tr.legal)
    planes, scalars, legal = [], [], []
    for m in group_modules():
        out = m.compute(ctx)
        pl = np.asarray(out.get("planes", np.zeros((0, size, size))), dtype=np.float32).reshape(len(m.PLANES), size, size)
        sc = np.asarray(out.get("scalars", np.zeros(0)), dtype=np.float32).reshape(len(m.SCALARS))
        lg = np.asarray(out.get("legal", np.zeros((n_legal, 0))), dtype=np.float32).reshape(n_legal, len(m.LEGAL))
        planes.append(pl), scalars.append(sc), legal.append(lg)
    out = {"planes": np.concatenate(planes, axis=0), "scalars": np.concatenate(scalars),
           "legal": np.concatenate(legal, axis=1) if legal else np.zeros((n_legal, 0), np.float32)}
    for k, v in out.items():
        if not np.isfinite(v).all():
            raise ValueError(f"polybots_extra: non-finite values in {k}")
    return out


def copy_memory(memory: Optional[dict]) -> Optional[dict]:
    """An independent copy of a seat's memory, for an imagined continuation (a search rollout) that must never
    change the real seat's memory. The decision the memory last saw is kept by identity only (the memory group's
    `turn_obj`); the copy drops it instead of deep-copying the turn, so its next decision always counts (it is
    always a different turn object anyway)."""
    if memory is None:
        return None
    import copy

    memo = {}
    st = memory.get("memory")
    if isinstance(st, dict) and st.get("turn_obj") is not None:
        memo[id(st["turn_obj"])] = None
    return copy.deepcopy(memory, memo)


def attach(tr, turn, turns_ended: int, memory: Optional[dict]) -> None:
    """Compute the extras for a translated turn and store them in its obs dict, where register_env reads them."""
    tr.obs[PBX_OBS_KEY] = compute_all(Ctx(turn=turn, tr=tr, turns_ended=int(turns_ended), memory=memory))


# --- a test harness: real engine games, random moves, every decision of both seats as a Ctx --------------------

def iter_contexts(seeds=(30100,), max_decisions: int = 400, tribes=(10, 4), seed_policy: int = 0,
                  attack_bias: float = 0.5):
    """Yield (seed, seat, Ctx) for every decision of both seats of a few random games (attack-biased random play),
    with one memory dict per seat per game, in decision order. Seeds 30100+ are data seeds (never dev/held-out)."""
    from tools import arena_bot as ab
    from pol_env.Tribes.py import polybots_env as pe

    ef = pe.import_engine()
    rng = np.random.default_rng(seed_policy)
    batch = pe.make_batch(ef, 11)
    for seed in seeds:
        game = pe.EngineGame(batch, ef)
        game.reset(int(seed), list(tribes), 1, pe.MODE_MIGHT, 3000)
        memory = {s: {} for s in game.seats}
        for _ in range(int(max_decisions)):
            if not game.playing():
                break
            turn = game.turn()
            seat = game.mover()
            tr = ab.translate(turn, game.turns_ended[seat])
            yield seed, seat, Ctx(turn=turn, tr=tr, turns_ended=game.turns_ended[seat], memory=memory[seat])
            kinds = pe.move_kinds(turn)
            attacks = [i for i, k in enumerate(kinds) if k in ("Attack", "Capture")]
            if attacks and rng.random() < attack_bias:
                index = int(rng.choice(attacks))
            elif rng.random() < 0.08:
                index = pe.end_turn_index(turn)
            else:
                index = pe.random_move(turn, rng)
            game.play(index)
