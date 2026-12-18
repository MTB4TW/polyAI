"""One engine_fast.Batch of G slots with cached per-tick reads (frozen interface, plan section 3.2).

`EngineBatch.fetch()` returns the tick's arrays once per state (views, moves, previews, status, winner); the
optional outputs (`other_views`, `progression`, `city_work`) are read only when a consumer asks, because the engine
computes them serially at call time. Any `step` / `reset` invalidates the cache, and a stale `TickArrays` refuses
lazy reads instead of returning another tick's data.

`SlotGame` is `polybots_env.EngineGame` on one slot of the shared batch, reading through the cache, so the legacy
code (translate, polybots_extra, rush, the champion's `move_game`, the reward's combat states) runs unchanged on a
slot. Its `play` steps only its own slot (SKIP elsewhere): the legacy semantics, one decision at a time. Lockstep
schedulers (M2) step many slots at once with `EngineBatch.step(rows)` and do the per-slot bookkeeping themselves.

Never request `defence` or `max_health` (spec.ENGINE_OUTPUTS): `arena_bot.battle()` must take its None path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from pol_env.Tribes.py.batched import spec

SKIP = -1
FORBIDDEN_OUTPUTS = ("defence", "max_health")


def _ro(a) -> np.ndarray:
    a = np.asarray(a)
    a.setflags(write=False)
    return a


@dataclass
class OtherArrays:
    tiles: np.ndarray      # int16[G,29,121] the next seat's own view (critic / reward only, never the actor)
    scalars: np.ndarray    # int32[G,3]
    players: np.ndarray    # int64[G,4,4]
    tech: np.ndarray       # int16[G,51]


@dataclass
class TickArrays:
    tiles: np.ndarray        # int16[G,29,121], engine tile order (y*11+x); tiles[..., spec.TRANSPOSE] is obs order
    scalars: np.ndarray      # int32[G,3] (viewer, turn, stars)
    players: np.ndarray      # int64[G,4,4]
    tech: np.ndarray         # int16[G,51]
    moves_off: np.ndarray    # int64[G+1]
    moves: np.ndarray        # int32[R,6] kind, source, target, option, opponent, price
    previews: np.ndarray     # int16[R,4] present, damage_dealt, damage_taken, flags
    status: np.ndarray       # uint8[G]
    winner: np.ndarray       # int32[G]
    _owner: "EngineBatch" = field(default=None, repr=False)
    _gen: int = field(default=-1, repr=False)
    _other: Optional[OtherArrays] = field(default=None, repr=False)
    _progression: Optional[np.ndarray] = field(default=None, repr=False)
    _city_work: Optional[np.ndarray] = field(default=None, repr=False)

    def _check_fresh(self):
        if self._owner is None or self._owner._gen != self._gen:
            raise RuntimeError("stale TickArrays: the batch was stepped or reset since this fetch")

    def other(self) -> OtherArrays:
        if self._other is None:
            self._check_fresh()
            t, s, p, te = self._owner.batch.other_views()
            self._other = OtherArrays(_ro(t), _ro(s), _ro(p), _ro(te))
        return self._other

    def progression(self) -> np.ndarray:
        if self._progression is None:
            self._check_fresh()
            self._progression = _ro(self._owner.batch.progression())
        return self._progression

    def city_work(self) -> np.ndarray:
        if self._city_work is None:
            self._check_fresh()
            self._city_work = _ro(self._owner.batch.city_work())
        return self._city_work

    def slot_moves(self, i: int) -> np.ndarray:
        return self.moves[int(self.moves_off[i]):int(self.moves_off[i + 1])]

    def slot_previews(self, i: int) -> np.ndarray:
        return self.previews[int(self.moves_off[i]):int(self.moves_off[i + 1])]


class EngineBatch:
    def __init__(self, G: int, workers: int, outputs=spec.ENGINE_OUTPUTS, size: int = spec.BOARD, ef=None,
                 rules: Optional[str] = None):
        bad = [o for o in outputs if o in FORBIDDEN_OUTPUTS]
        if bad:
            raise ValueError(f"EngineBatch must not request {bad}: battle() would leave its None path (gaps B2)")
        if ef is None:
            import engine_fast as ef
        self.ef = ef
        self.G, self.size, self.outputs = int(G), int(size), tuple(outputs)
        self.batch = ef.Batch(games=self.G, size=self.size, workers=int(workers), outputs=self.outputs, rules=rules)
        self._gen = 0
        self._tick: Optional[TickArrays] = None
        self.proxy = _CachedBatch(self)

    def __len__(self) -> int:
        return self.G

    def _invalidate(self):
        self._gen += 1
        self._tick = None

    def fetch(self) -> TickArrays:
        if self._tick is None:
            b = self.batch
            tiles, scalars, players, tech = b.views()
            off, moves = b.moves()
            prev = b.previews() if "previews" in self.outputs else np.zeros((len(moves), 4), np.int16)
            self._tick = TickArrays(_ro(tiles), _ro(scalars), _ro(players), _ro(tech), _ro(off), _ro(moves),
                                    _ro(prev), _ro(b.status()), _ro(b.winner()), _owner=self, _gen=self._gen)
        return self._tick

    def step(self, rows: np.ndarray) -> np.ndarray:
        """rows int64[G]: an engine move-row index per slot (its index in `moves()` of that slot), or -1 = SKIP.
        Returns APPLIED uint8[G] (0 skipped, 1 taken, 2 rejected)."""
        rows = np.asarray(rows)
        if rows.shape != (self.G,):
            raise ValueError(f"rows must have shape ({self.G},), got {rows.shape}")
        applied = np.asarray(self.batch.step(rows.astype(np.int32)))
        self._invalidate()
        return applied

    def step_table(self, table_idx: np.ndarray) -> np.ndarray:
        """The same through the fixed action table (int64[G] table slot or -1); CPU backend only."""
        applied = np.asarray(self.batch.step_table(np.asarray(table_idx, dtype=np.int64)))
        self._invalidate()
        return applied

    def table_rows(self) -> np.ndarray:
        return np.asarray(self.batch.table_rows())

    def reset(self, idx: np.ndarray, seeds: np.ndarray, tribes, map: int = 1, mode: int = 4,
              action_limit: int = 3000) -> None:
        """Start games in slots `idx`. `tribes`: one tribe list for every slot, or one list per slot; slots with the
        same tribe order are reset in one engine call (at most one call per distinct order)."""
        idx = np.asarray(idx, dtype=np.int64).reshape(-1)
        seeds = np.asarray(seeds, dtype=np.int64).reshape(-1)
        if len(idx) != len(seeds):
            raise ValueError("idx and seeds differ in length")
        if len(idx) == 0:
            return
        per_slot = len(tribes) == len(idx) and all(isinstance(t, (list, tuple, np.ndarray)) for t in tribes)
        groups: Dict[tuple, List[int]] = {}
        for k in range(len(idx)):
            key = tuple(int(t) for t in (tribes[k] if per_slot else tribes))
            groups.setdefault(key, []).append(k)
        for key, ks in groups.items():
            self.batch.reset([int(idx[k]) for k in ks], seeds=[int(seeds[k]) for k in ks], tribes=list(key),
                             map=int(map), mode=int(mode), action_limit=int(action_limit))
        self._invalidate()

    def reason(self, slot: int) -> str:
        return str(self.batch.reason(int(slot)))


class _CachedBatch:
    """An engine_fast.Batch look-alike over EngineBatch's cache: what EngineGame (and the champion's _output_row)
    call. Arrays are read-only, so a consumer that tried to modify the shared cache fails loudly."""

    def __init__(self, owner: EngineBatch):
        self._o = owner

    def __len__(self):
        return self._o.G

    @property
    def size(self):
        return self._o.size

    @property
    def rules_sha256(self):
        return self._o.batch.rules_sha256

    def views(self):
        t = self._o.fetch()
        return t.tiles, t.scalars, t.players, t.tech

    def moves(self):
        t = self._o.fetch()
        return t.moves_off, t.moves

    def previews(self):
        return self._o.fetch().previews

    def status(self):
        return self._o.fetch().status

    def winner(self):
        return self._o.fetch().winner

    def other_views(self):
        o = self._o.fetch().other()
        return o.tiles, o.scalars, o.players, o.tech

    def seat_views(self, seats):
        """Any seat's own view per slot (POLYVISION_ALL_OPPONENT_VIEWS=1), when the engine has Batch.seat_views
        (docs/tribes-maps/engine-seat-views.md); uncached (asked rarely). NotImplementedError otherwise."""
        fn = getattr(self._o.batch, "seat_views", None)
        if fn is None:
            raise NotImplementedError("this engine_fast has no Batch.seat_views")
        return fn(np.asarray(seats, dtype=np.int32))

    def progression(self):
        return self._o.fetch().progression()

    def city_work(self):
        return self._o.fetch().city_work()

    def reason(self, slot):
        return self._o.reason(slot)

    def step(self, moves):
        return self._o.step(np.asarray(moves))

    def reset(self, slots, seeds, tribes, map=1, mode=4, action_limit=3000):
        self._o.reset(np.asarray(slots), np.asarray(seeds), list(tribes), map=map, mode=mode, action_limit=action_limit)


_SLOT_GAME_CLASS = None


def _slot_game_class():
    global _SLOT_GAME_CLASS
    if _SLOT_GAME_CLASS is None:
        from pol_env.Tribes.py.polybots_env import EngineGame

        class SlotGameImpl(EngineGame):
            def progression_row(self):
                return self.output_row("progression")

            def output_row(self, name: str):
                return np.asarray(getattr(self.batch, name)())[self.slot]

        _SLOT_GAME_CLASS = SlotGameImpl
    return _SLOT_GAME_CLASS


def SlotGame(eb: EngineBatch, slot: int):
    """EngineGame on slot `slot` of an EngineBatch (the class is built lazily so importing this module does not
    import the legacy env). turn(); other_turn(); play(row); progression_row(); output_row(name); turns_ended;
    kills; status; winner: the legacy EngineGame API, reading through the batch cache."""
    game = _slot_game_class()(eb.proxy, eb.ef, slot)
    game.engine_batch = eb
    return game
