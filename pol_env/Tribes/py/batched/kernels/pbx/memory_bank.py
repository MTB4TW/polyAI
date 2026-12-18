"""Memory banks of the stateful polybots_extra parts (batched-pipeline plan M5g; design_parity section 5 row 6).

`MemoryBank(G, roles=2)` holds, as arrays indexed `[role, slot, ...]`, everything the legacy code keeps in a seat's
memory dict (`polybots_extra.Ctx.memory`):

- the memory group (`memory["memory"]`, polybots_extra/memory.py): turn, decisions, version, the last-seen /
  death-turn grids, former own cities, ghosts as int16 `[16, 4]` plus a count (`MAX_GHOSTS = 16` caps the list,
  `memory.py:102, 276`; there is no overflow path), the seven "since our last turn" grids and own damage, the eleven
  counters, the previous view (`_Snap`) and the per-(turn, version) cache of planes and scalars (`static`);
- territory end-of-turn counts (`memory["territory"]`, territory.py:229-246);
- the game turn each temple was first seen (`memory["terrain"]`, terrain.py:208);
- the opponent's sticky state (`memory["opponent"]`, opponent.py:238-255).

Grids are flat `[x][y]` (index x * 11 + y, the legacy arrays' C order), except the temple map, which is keyed by
the engine tile y * 11 + x as the legacy dict is.

`observe(ctx, sel, role)` is one observation point: it runs the four groups' state updates for the selected slots,
with array code over the slots (integer-first, float64 where the legacy code computes in Python floats, float32 at
the same points), exactly as the legacy `compute` calls would update the dicts. Each (group, role, slot) is updated
at most once per tick object: the legacy memory group's `turn_obj` identity guard (`memory.py:435`); the other
groups' updates are idempotent, so the guard changes nothing for them. Like the legacy dict, which keeps the last
`turn_obj` per seat, the guard is kept per (group, role, slot): ticks of other slots or roles in between (e.g. the
opponent seat's tick) do not reset it. The vec kernels (`pbx.memory`, and
`pbx.terrain` / `pbx.territory` / `pbx.opponent`) call it for their own group and then only read the bank.

`export_group` / `import_group` convert one (role, slot) to and from the legacy dict format. They are the memory
digest (`digest`, the same `tools.batched.traces.digest` the golden traces recorded), the dict-compatible path of
the kernels (`ctx.extras["pbx_memory"]`) and the legacy fallback.

Exactness notes:
- the sum of own damage taken (float32) depends on the order numpy adds the grid's elements in, which follows
  the legacy array's memory layout (Fortran after a turn boundary, C after a within-turn move of a damaged unit).
  The bank keeps that layout bit (`m_dmg_c`) and recomputes slots with three or more damaged units with the legacy
  expression on arrays of the same layout (with at most two non-zero terms, any order gives the same float32);
- the `static` cache is kept, not recomputed: the legacy code reuses it while (turn, version) is unchanged even
  when the view changed, and the outputs read the cached arrays.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from pol_env.Tribes.py.batched import spec
from pol_env.Tribes.py.polybots_extra import memory as M
from pol_env.Tribes.py.polybots_extra import terrain as TR

SIZE = spec.BOARD
N = spec.NT
GROUPS = ("memory", "territory", "opponent", "terrain")     # = tools.batched.traces.MEMORY_GROUPS
GI = {g: i for i, g in enumerate(GROUPS)}
NEVER = M.NEVER
MAXG = M.MAX_GHOSTS
_GEOM = {}


def geom(side: int):
    """The bank's board tables for one side (veckernel), cached; the module constants are the 11x11 ones."""
    side = int(side)
    hit = _GEOM.get(side)
    if hit is None:
        from types import SimpleNamespace

        n = side * side
        x = np.arange(n, dtype=np.int64) // side                     # x of an xy-flat index
        y = np.arange(n, dtype=np.int64) % side
        cheb = np.maximum(np.abs(x[:, None] - x[None, :]), np.abs(y[:, None] - y[None, :])).astype(np.int64)
        # BOX[k, r]: xy-flat tiles of the legacy ghost box (memory._ghost_box) of radius r around xy tile k
        box = np.zeros((n, M.GHOST_MAX_RADIUS + 1, n), dtype=bool)
        for k in range(n):
            for r in range(M.GHOST_MAX_RADIUS + 1):
                box[k, r] = (np.abs(x - x[k]) <= r) & (np.abs(y - y[k]) <= r)
        hit = _GEOM[side] = SimpleNamespace(SIZE=side, N=n, XY_TO_ENGINE=np.asarray(spec.Spec(side).transpose,
                                                                                   np.int64),
                                            X=x, Y=y, CHEB=cheb, BOX=box)
    return hit


_G11 = geom(SIZE)
XY_TO_ENGINE = _G11.XY_TO_ENGINE                             # xy flat (x*11+y) -> engine tile (y*11+x)
_X, _Y, CHEB, BOX = _G11.X, _G11.Y, _G11.CHEB, _G11.BOX
_MOVE_LUT = np.ones(M._KMAX, np.int64)
for _kk, _mv in M._MOVE.items():
    if _kk < M._KMAX:
        _MOVE_LUT[_kk] = _mv

CNT = ("own_lost", "enemy_killed", "cities_lost", "cities_taken", "villages_taken", "enemy_villages",
       "max_enemy_visible", "last_enemy_seen", "last_own_loss", "last_attacked", "last_kill")
CI = {n: i for i, n in enumerate(CNT)}
_CNT_FRESH = np.array([0, 0, 0, 0, 0, 0, 0, NEVER, NEVER, NEVER, NEVER], np.int64)
SINCE = ("moved_to", "vacated", "new_in_city", "own_lost", "built", "city_lost", "took_village")
SNAP_BOOL = ("explored", "vet", "road", "city", "own", "enemy")
SNAP_INT = ("kind", "owner", "hp", "kills", "imp", "tile_owner")
N_BLOCK = len(M._CACHED)
N_SC = len(M.SCALARS)
_TOKEN = "pbx-bank"
_U64 = np.uint64
# How often each branch of the memory update ran (rows): diagnostics for the parity tests' coverage report.
COVER = {"observed": 0, "fresh": 0, "within": 0, "boundary": 0, "ghost_filter_rows": 0, "ghost_consumed": 0,
         "ghost_expired": 0, "ghosts_created": 0, "ghost_trimmed": 0, "unseen_kills": 0, "excess_fix": 0,
         "within_kills": 0, "broke_peace": 0, "within_drop": 0, "gone_assigned": 0, "damage_moved": 0,
         "boundary_damage": 0, "retaliation": 0, "city_lost": 0, "took_village": 0, "captures": 0,
         "static_refresh": 0, "territory_ref": 0, "territory_clear": 0, "temple_seen": 0, "temple_destroyed": 0,
         "temple_back": 0, "opponent_contact": 0}


# --- the selected slots' view, [x][y] flat ----------------------------------------------------------------------

class View:
    """The memory group's `_Snap` fields for the rows of a PbxInputs (xy flat), plus what the other groups' updates
    read. Cached on the inputs object (`inp.cache["bank_view"]`), so several kernels of one tick share it."""

    def __init__(self, inp):
        XY_TO_ENGINE = geom(inp.side).XY_TO_ENGINE   # the board side (veckernel)
        tb = inp.tb
        T = XY_TO_ENGINE

        def P(name):
            return inp.plane(name)[:, T]

        g = inp.g
        me = inp.me[:, None]
        raw_ex = P("explored")
        ex = self.explored = raw_ex == 1
        kind = self.kind = P("unit_kind").astype(np.int16)
        uo = self.owner = P("unit_owner").astype(np.int16)
        self.hp = P("unit_health").astype(np.int16)
        self.kills = P("unit_kills").astype(np.int16)
        self.vet = P("unit_veteran") > 0
        imp_raw, own_raw, ruling = P("improvement"), P("owner"), P("ruling_city")
        self.imp = np.where(ex, imp_raw, 0).astype(np.int16)
        self.tile_owner = np.where(ex, own_raw, 0).astype(np.int16)
        self.road = ex & (P("road") > 0)
        city_grid = (imp_raw == 1) & (own_raw > 0) & ((ruling < 0) | (ruling == T[None, :]))
        self.city = ex & city_grid
        unit = ex & (kind > 0)
        self.own = unit & (uo == me)
        self.enemy = unit & (uo > 0) & (uo != me)
        self.n_own = np.count_nonzero(self.own, axis=1).astype(np.int64)
        self.n_enemy = np.count_nonzero(self.enemy, axis=1).astype(np.int64)
        pl = np.asarray(inp.players).astype(np.int64)
        seat, rel = pl[:, :, tb.pf["seat"]], pl[:, :, tb.pf["relation"]]
        self.peace = ((seat != me) & (seat != -1) & (rel == M.ab.RELATION_PEACE)).any(axis=1)
        self.g = g


def view_of(inp) -> View:
    cache = getattr(inp, "cache", None)
    if cache is None:
        cache = inp.cache = {}
    v = cache.get("bank_view")
    if v is None:
        v = cache["bank_view"] = View(inp)
    return v


def _fortran(a: np.ndarray) -> np.ndarray:
    side = spec.side_of(a.size)
    return np.asfortranarray(a.reshape(side, side))


# --- the bank -----------------------------------------------------------------------------------------------------

class MemoryBank:
    def __init__(self, G: int, roles: int = 2, side: int = SIZE):
        self.G, self.R = G, R = int(G), int(roles)
        self.geo = geom(side)   # one board side per bank (one engine Batch holds one size; veckernel)
        N = self.geo.N
        z = lambda *s, dt=bool: np.zeros((R, G) + s, dt)  # noqa: E731
        # memory group
        self.m_has = z()
        self.m_has_turn = z()
        self.m_turn = z(dt=np.int64)
        self.m_dec = z(dt=np.int64)
        self.m_ver = z(dt=np.int64)
        self.m_seen_turn = np.full((R, G, N), NEVER, np.int64)
        self.m_seen_attack = z(N, dt=np.float32)
        self.m_own_death = np.full((R, G, N), NEVER, np.int64)
        self.m_enemy_death = np.full((R, G, N), NEVER, np.int64)
        self.m_former = z(N)
        self.m_ghosts = z(MAXG, 4, dt=np.int16)
        self.m_ghost_n = z(dt=np.int8)
        self.m_since = z(len(SINCE), N)
        self.m_dmg = z(N, dt=np.float32)
        self.m_dmg_c = np.ones((R, G), bool)
        self.m_cnt = np.tile(_CNT_FRESH, (R, G, 1))
        self.m_has_prev = z()
        self.p = {k: z(N) for k in SNAP_BOOL}
        self.p.update({k: z(N, dt=np.int16) for k in SNAP_INT})
        self.p_n_own = z(dt=np.int64)
        self.p_n_enemy = z(dt=np.int64)
        self.p_peace = z()
        self.m_has_static = z()
        self.m_static_t = z(dt=np.int64)
        self.m_static_ver = z(dt=np.int64)
        self.m_block = z(N_BLOCK, N, dt=np.float32)
        self.m_sc = z(N_SC, dt=np.float32)
        # territory
        self.t_has = z()
        self.t_has_te = z()
        self.t_te = z(dt=np.int64)
        self.t_cur = z(3, dt=np.int64)
        self.t_has_ref = z()
        self.t_ref = z(3, dt=np.int64)
        self.t_has_max = z()
        self.t_max = z(dt=np.int64)
        # terrain (engine tile keys)
        self.r_has = z()
        self.r_has_seen = z()
        self.r_seen = np.full((R, G, N), NEVER, np.int64)
        self.r_has_last = z()
        self.r_last = z(dt=np.int64)
        # opponent
        self.o_has = z()
        self.o_contact = z()
        self.o_contact_turn = z(dt=np.int64)
        self.o_tribe = z(dt=np.int64)
        self.o_evidence = z(dt=_U64)
        self.o_ours = z(N)
        self.o_road = z(N)
        # the once-per-tick guard: per (group, role, slot), the sequence number of the tick object that last
        # observed it (0 = none), as the legacy memory dict keeps the last `turn_obj` per seat
        self._seen_seq = np.zeros((len(GROUPS), R, G), np.int64)
        self._ticks = {}            # id(tick) -> (tick, seq); holds the tick so its id is not reused meanwhile
        self._next_seq = 1
        self._prune_at = 64

    # -- reset ------------------------------------------------------------------------------------------------------

    def reset(self, slots, roles=None) -> None:
        """Forget the selected slots (all roles unless given): the state of a new, empty memory dict."""
        slots = np.atleast_1d(np.asarray(slots, np.int64))
        roles = range(self.R) if roles is None else np.atleast_1d(np.asarray(roles, np.int64)).tolist()
        for r in roles:
            rr = np.full(len(slots), int(r), np.int64)
            for g in GROUPS:
                self._absent(g, rr, slots)
            self._seen_seq[:, r, slots] = 0

    def _absent(self, group: str, rr, ss) -> None:
        if group == "memory":
            self.m_has[rr, ss] = False
            self._fresh_memory(rr, ss)
            self.m_has[rr, ss] = False
        elif group == "territory":
            self.t_has[rr, ss] = self.t_has_te[rr, ss] = self.t_has_ref[rr, ss] = self.t_has_max[rr, ss] = False
            self.t_te[rr, ss] = self.t_max[rr, ss] = 0
            self.t_cur[rr, ss] = self.t_ref[rr, ss] = 0
        elif group == "terrain":
            self.r_has[rr, ss] = self.r_has_seen[rr, ss] = self.r_has_last[rr, ss] = False
            self.r_seen[rr, ss] = NEVER
            self.r_last[rr, ss] = 0
        elif group == "opponent":
            self.o_has[rr, ss] = False
            self._fresh_opponent(rr, ss)
            self.o_has[rr, ss] = False

    def _fresh_memory(self, rr, ss) -> None:
        """memory._new_state."""
        self.m_has[rr, ss] = True
        self.m_has_turn[rr, ss] = False
        self.m_turn[rr, ss] = 0
        self.m_dec[rr, ss] = 0
        self.m_ver[rr, ss] = 0
        self.m_seen_turn[rr, ss] = NEVER
        self.m_seen_attack[rr, ss] = 0
        self.m_own_death[rr, ss] = NEVER
        self.m_enemy_death[rr, ss] = NEVER
        self.m_former[rr, ss] = False
        self.m_ghosts[rr, ss] = 0
        self.m_ghost_n[rr, ss] = 0
        self.m_since[rr, ss] = False
        self.m_dmg[rr, ss] = 0
        self.m_dmg_c[rr, ss] = True
        self.m_cnt[rr, ss] = _CNT_FRESH
        self.m_has_prev[rr, ss] = False
        for a in self.p.values():
            a[rr, ss] = 0
        self.p_n_own[rr, ss] = self.p_n_enemy[rr, ss] = 0
        self.p_peace[rr, ss] = False
        self.m_has_static[rr, ss] = False
        self.m_static_t[rr, ss] = self.m_static_ver[rr, ss] = 0
        self.m_block[rr, ss] = 0
        self.m_sc[rr, ss] = 0

    def _fresh_opponent(self, rr, ss) -> None:
        self.o_has[rr, ss] = True
        self.o_contact[rr, ss] = False
        self.o_contact_turn[rr, ss] = -1
        self.o_tribe[rr, ss] = -1
        self.o_evidence[rr, ss] = 0
        self.o_ours[rr, ss] = False
        self.o_road[rr, ss] = False

    # -- the once-per-tick guard ------------------------------------------------------------------------------------

    def _seq(self, tick) -> int:
        """Sequence number of a tick object (identity); a new one for every call with tick None (never guards)."""
        if tick is not None:
            hit = self._ticks.get(id(tick))
            if hit is not None and hit[0] is tick:
                return hit[1]
        seq = self._next_seq
        self._next_seq += 1
        if tick is not None:
            self._ticks[id(tick)] = (tick, seq)
            if len(self._ticks) > self._prune_at:
                live = set(np.unique(self._seen_seq).tolist())
                self._ticks = {k: v for k, v in self._ticks.items() if v[1] in live or v[1] == seq}
                self._prune_at = max(64, 2 * len(self._ticks))
        return seq

    def observed(self, group: str, tick, roles, slots) -> np.ndarray:
        """Whether each (role, slot) of `group` was last observed by this very tick object."""
        if tick is None:
            return np.zeros(len(slots), bool)
        hit = self._ticks.get(id(tick))
        if hit is None or hit[0] is not tick:
            return np.zeros(len(slots), bool)
        return self._seen_seq[GI[group], roles, slots] == hit[1]

    def mark(self, group: str, tick, roles, slots) -> None:
        self._seen_seq[GI[group], roles, slots] = self._seq(tick)

    def unmark(self, roles, slots, groups=None) -> None:
        """Clear the once-per-tick guard of the selected (role, slot) rows (every group unless given): the next
        observation of any tick counts as new, the state itself is kept. batched/wiring.py uses it when a seat
        observes a turn object other than the one it observed last."""
        roles = np.atleast_1d(np.asarray(roles, np.int64))
        slots = np.atleast_1d(np.asarray(slots, np.int64))
        gis = [GI[g] for g in (GROUPS if groups is None else groups)]
        for gi in gis:
            self._seen_seq[gi, roles, slots] = 0

    def forget_ticks(self) -> None:
        """Drop the guard (every (group, role, slot) counts as not observed by any tick)."""
        self._seen_seq[:] = 0
        self._ticks = {}

    # -- observation points -----------------------------------------------------------------------------------------

    def observe(self, ctx, sel, role=None, groups: Sequence[str] = GROUPS) -> np.ndarray:
        """One observation point of the selected slots (role: an int, an array per selected slot, or None for
        `ctx.role[slot]` / 0). Returns the mask of slots updated (False: no memory, refused inputs, or already
        observed this tick)."""
        from pol_env.Tribes.py.batched.kernels.pbx import m5e_common as C

        sel = np.asarray(sel, np.int64)
        inp = C.inputs_without_rows(ctx, sel)
        if role is None:
            roles = C.roles_of(ctx, sel)
        else:
            roles = np.broadcast_to(np.asarray(role, np.int64), sel.shape).copy()
        return self.observe_inputs(inp, roles, sel, ctx.tick, groups)

    def observe_inputs(self, inp, roles: np.ndarray, slots: np.ndarray, tick, groups: Sequence[str] = GROUPS):
        """`observe` on already gathered inputs: rows of `inp` with role >= 0 and inp.ok, at bank (roles, slots)."""
        if int(getattr(inp, "side", self.geo.SIZE)) != self.geo.SIZE:
            raise ValueError(f"MemoryBank of a {self.geo.SIZE}x{self.geo.SIZE} board observing a "
                             f"{inp.side}x{inp.side} board")
        seq = self._seq(tick)
        roles = np.asarray(roles, np.int64)
        slots = np.asarray(slots, np.int64)
        base = (roles >= 0) & np.asarray(inp.ok, bool)
        done = np.zeros(len(slots), bool)
        for g in groups:
            gi = GI[g]
            rows = np.flatnonzero(base & (self._seen_seq[gi, np.maximum(roles, 0), slots] != seq))
            if not len(rows):
                continue
            rr, ss = roles[rows], slots[rows]
            getattr(self, f"_observe_{g}")(inp, rows, rr, ss)
            self._seen_seq[gi, rr, ss] = seq
            done[rows] = True
        return done

    # memory group ---------------------------------------------------------------------------------------------

    def _observe_memory(self, inp, rows, rr, ss) -> None:
        SIZE, N, BOX = self.geo.SIZE, self.geo.N, self.geo.BOX
        v = view_of(inp)
        t = inp.turns_ended[rows].astype(np.int64)
        me = inp.me[rows].astype(np.int64)
        fresh = ~self.m_has[rr, ss] | (self.m_has_turn[rr, ss] & (t < self.m_turn[rr, ss]))
        if fresh.any():
            self._fresh_memory(rr[fresh], ss[fresh])
        n = len(rows)
        COVER["observed"] += n
        COVER["fresh"] += int(fresh.sum())
        cur = {k: getattr(v, k)[rows] for k in SNAP_BOOL + SNAP_INT}
        cur_n_own, cur_n_enemy, cur_peace = v.n_own[rows], v.n_enemy[rows], v.peace[rows]
        has_prev = self.m_has_prev[rr, ss]
        prev = {k: self.p[k][rr, ss] for k in self.p}
        new_turn = ~self.m_has_turn[rr, ss] | (t != self.m_turn[rr, ss])
        ver = self.m_ver[rr, ss]
        cnt = self.m_cnt[rr, ss]
        seen_turn = self.m_seen_turn[rr, ss]
        enemy_death = self.m_enemy_death[rr, ss]
        own_death = self.m_own_death[rr, ss]
        former = self.m_former[rr, ss]
        dmg = self.m_dmg[rr, ss]
        dmg_c = self.m_dmg_c[rr, ss]
        since = self.m_since[rr, ss]

        # sighted enemies; a version bump when the enemy set changed
        prev_enemy = prev["enemy"] & has_prev[:, None]
        sighted = cur["enemy"] & ~prev_enemy
        ver = ver + (~has_prev | (prev_enemy != cur["enemy"]).any(axis=1))

        # ghosts from earlier turns: expire, drop when their box is all explored, retire one per sighted enemy
        gh = self.m_ghosts[rr, ss].astype(np.int64)
        gn = self.m_ghost_n[rr, ss].astype(np.int64)
        keep = np.zeros((n, MAXG), bool)
        top = int(gn.max()) if n else 0
        if top:
            unexplored = ~cur["explored"]
            ar = np.arange(n)
            for j in range(top):
                act = j < gn
                x, y, mv, t0 = gh[:, j, 0], gh[:, j, 1], gh[:, j, 2], gh[:, j, 3]
                age = t - t0
                r = np.minimum(M.GHOST_MAX_RADIUS, mv * (age + 1))
                box = BOX[np.clip(x * SIZE + y, 0, N - 1), np.clip(r, 0, M.GHOST_MAX_RADIUS)]
                drop = (age > M.GHOST_MAX_AGE) | ~(unexplored & box).any(axis=1)
                hit = sighted & box
                anyhit = hit.any(axis=1)
                consume = act & ~drop & anyhit
                if consume.any():
                    first = np.argmax(hit, axis=1)
                    sighted[ar[consume], first[consume]] = False
                keep[:, j] = act & ~drop & ~anyhit
                COVER["ghost_consumed"] += int(consume.sum())
                COVER["ghost_expired"] += int((act & drop).sum())
            COVER["ghost_filter_rows"] += int((gn > 0).sum())
            order = np.argsort(~keep, axis=1, kind="stable")
            gh = np.take_along_axis(gh, order[:, :, None], axis=1)
            gn = keep.sum(axis=1).astype(np.int64)
            gh[np.arange(MAXG)[None, :] >= gn[:, None]] = 0

        st = dict(ver=ver, cnt=cnt, seen_turn=seen_turn, enemy_death=enemy_death, own_death=own_death, former=former,
                  dmg=dmg, dmg_c=dmg_c, since=since, gh=gh, gn=gn,
                  _prev_peace=self.p_peace[rr, ss], _prev_n_own=self.p_n_own[rr, ss])
        w = np.flatnonzero(has_prev & ~new_turn)
        COVER["within"] += len(w)
        COVER["boundary"] += int((has_prev & new_turn).sum())
        if len(w):
            self._within(st, w, t, me, prev, cur, cur_n_own, cur_peace)
        b = np.flatnonzero(has_prev & new_turn)
        if len(b):
            self._boundary(st, b, t, me, prev, cur, cur_n_own)
        dec = np.where(new_turn, 0, self.m_dec[rr, ss]) + 1

        cnt, seen_turn = st["cnt"], st["seen_turn"]
        has_e = cur_n_enemy > 0
        cnt[has_e, CI["last_enemy_seen"]] = t[has_e]
        seen_turn = np.where(cur["enemy"], t[:, None], seen_turn)
        att = M._ATTACK[M._kind_index(cur["kind"].astype(np.int64))] / 5.0
        seen_attack = np.where(cur["enemy"], att, self.m_seen_attack[rr, ss])
        cnt[:, CI["max_enemy_visible"]] = np.maximum(cnt[:, CI["max_enemy_visible"]], cur_n_enemy)

        # write back
        self.m_ver[rr, ss] = st["ver"]
        self.m_cnt[rr, ss] = cnt
        self.m_seen_turn[rr, ss] = seen_turn
        self.m_seen_attack[rr, ss] = seen_attack
        self.m_enemy_death[rr, ss] = st["enemy_death"]
        self.m_own_death[rr, ss] = st["own_death"]
        self.m_former[rr, ss] = st["former"]
        self.m_dmg[rr, ss] = st["dmg"]
        self.m_dmg_c[rr, ss] = st["dmg_c"]
        self.m_since[rr, ss] = st["since"]
        self.m_ghosts[rr, ss] = st["gh"].astype(np.int16)
        self.m_ghost_n[rr, ss] = st["gn"].astype(np.int8)
        self.m_dec[rr, ss] = dec
        self.m_turn[rr, ss] = t
        self.m_has_turn[rr, ss] = True
        for k in SNAP_BOOL + SNAP_INT:
            self.p[k][rr, ss] = cur[k]
        self.p_n_own[rr, ss] = cur_n_own
        self.p_n_enemy[rr, ss] = cur_n_enemy
        self.p_peace[rr, ss] = cur_peace
        self.m_has_prev[rr, ss] = True
        self._refresh_static(rr, ss, t, me)

    @staticmethod
    def _within(st, w, t, me, prev, cur, cur_n_own, cur_peace) -> None:
        """memory._within_turn on rows w."""
        tw, mew = t[w], me[w][:, None]
        pe, po = prev["enemy"][w], prev["own"][w]
        ce, co, cx = cur["enemy"][w], cur["own"][w], cur["explored"][w]
        killed = pe & cx & ~ce
        killed &= ~(st["_prev_peace"][w] & ~cur_peace[w])[:, None]   # we broke peace: cloaks left view alive
        nk = np.count_nonzero(killed, axis=1)
        COVER["within_kills"] += int((nk > 0).sum())
        COVER["broke_peace"] += int((st["_prev_peace"][w] & ~cur_peace[w]).sum())
        cnt = st["cnt"]
        cnt[w, CI["enemy_killed"]] += nk
        st["enemy_death"][w] = np.where(killed, tw[:, None], st["enemy_death"][w])
        st["seen_turn"][w] = np.where(killed, NEVER, st["seen_turn"][w])
        k = nk > 0
        cnt[w[k], CI["last_kill"]] = tw[k]
        drop = st["_prev_n_own"][w] - cur_n_own[w]
        dp = drop > 0
        cnt[w, CI["own_lost"]] += np.where(dp, drop, 0)
        cnt[w[dp], CI["last_own_loss"]] = tw[dp]
        cnt[w[dp], CI["last_attacked"]] = tw[dp]
        gone = po & ~co
        gone_ok = dp & (np.count_nonzero(gone, axis=1) == drop)
        COVER["within_drop"] += int(dp.sum())
        COVER["gone_assigned"] += int(gone_ok.sum())
        st["own_death"][w] = np.where(gone & gone_ok[:, None], tw[:, None], st["own_death"][w])
        dmg = st["dmg"][w]
        left, arrived = po & ~co, co & ~po
        li, ai = np.argmax(left, axis=1), np.argmax(arrived, axis=1)
        ar = np.arange(len(w))
        mv = (dmg.any(axis=1) & (drop == 0) & (np.count_nonzero(left, axis=1) == 1)
              & (np.count_nonzero(arrived, axis=1) == 1) & (dmg[ar, li] > 0))
        if mv.any():
            COVER["damage_moved"] += int(mv.sum())
            q = ar[mv]
            val = dmg[q, li[q]]
            dmg[q, ai[q]] = val
            dmg[q, li[q]] = 0.0
            st["dmg"][w] = dmg
            st["dmg_c"][w[q]] = True
        pc, pto, pim = prev["city"][w], prev["tile_owner"][w], prev["imp"][w]
        cc, cto = cur["city"][w], cur["tile_owner"][w]
        gained = pc & cc & (pto > 0) & (pto != mew) & (cto == mew)
        villages = (pim == M.ab.IMPROVEMENT_CITY) & ~pc & cc & (cto == mew)
        ng, nv = np.count_nonzero(gained, axis=1), np.count_nonzero(villages, axis=1)
        cnt[w, CI["cities_taken"]] += ng
        cnt[w, CI["villages_taken"]] += nv
        COVER["captures"] += int(((ng + nv) > 0).sum())
        chg = (nk > 0) | dp | ((ng + nv) > 0)
        st["former"][w] = np.where(chg[:, None], st["former"][w] & ~(cc & (cto == mew)), st["former"][w])
        st["ver"][w] += chg

    def _boundary(self, st, b, t, me, prev, cur, cur_n_own) -> None:
        """memory._turn_boundary on rows b."""
        CHEB, _X, _Y = self.geo.CHEB, self.geo.X, self.geo.Y
        tb, meb = t[b], me[b][:, None]
        bx, bk, bo, bhp, bkl = prev["explored"][b], prev["kind"][b], prev["owner"][b], prev["hp"][b], prev["kills"][b]
        be, bown, bcity, bto, bim, broad = (prev["enemy"][b], prev["own"][b], prev["city"][b], prev["tile_owner"][b],
                                            prev["imp"][b], prev["road"][b])
        cx, ck, co_, chp, ckl = cur["explored"][b], cur["kind"][b], cur["owner"][b], cur["hp"][b], cur["kills"][b]
        ce, cown, ccity, cto, cim, croad, cvet = (cur["enemy"][b], cur["own"][b], cur["city"][b], cur["tile_owner"][b],
                                                  cur["imp"][b], cur["road"][b], cur["vet"][b])
        both = bx & cx
        same_unit = (bk == ck) & (bo == co_)
        e_base = be & both
        moved_to = ce & bx & ~(e_base & same_unit)
        vacated = e_base & ~ce
        new_in_city = moved_to & ~e_base & ccity & (cto > 0) & (cto != meb)
        own_both = bown & cown & same_unit
        own_lost = bown & both & ~cown
        arrived = cown & ~bown
        has_arr = arrived.any(axis=1)
        unseen = vacated & cown & has_arr[:, None]
        vacated = vacated & ~unseen
        if has_arr.any():
            drop = np.maximum(0, st["_prev_n_own"][b] - cur_n_own[b])
            excess = np.count_nonzero(own_lost, axis=1) - drop
            COVER["excess_fix"] += int((has_arr & (excess > 0)).sum())
            for q in np.flatnonzero(has_arr & (excess > 0)).tolist():
                lt = np.flatnonzero(own_lost[q])                 # xy order = np.nonzero order of the [x][y] grid
                at = np.flatnonzero(arrived[q])
                d = CHEB[lt][:, at].min(axis=1)
                for j in np.argsort(d, kind="stable")[:int(excess[q])]:
                    own_lost[q, lt[j]] = False
        cnt = st["cnt"]
        nu = np.count_nonzero(unseen, axis=1)
        if nu.any():
            u = nu > 0
            COVER["unseen_kills"] += int(u.sum())
            cnt[b, CI["enemy_killed"]] += nu
            st["enemy_death"][b] = np.where(unseen, (tb - 1)[:, None], st["enemy_death"][b])
            st["seen_turn"][b] = np.where(unseen, NEVER, st["seen_turn"][b])
            cnt[b[u], CI["last_kill"]] = np.maximum(cnt[b[u], CI["last_kill"]], tb[u] - 1)
        maxhp = M._MAXHP[M._kind_index(ck.astype(np.int64))] + np.where(cvet, float(M.ab.VETERAN_EXTRA_HEALTH), 0.0)
        own_damage = np.where(own_both, np.minimum(np.maximum((bhp - chp) / maxhp, 0.0), 1.0), 0.0).astype(np.float32)
        ret = np.maximum(np.where(own_both, ckl - bkl, 0.0), 0.0).sum(axis=1).astype(np.int64)
        built = both & (cto != meb) & (((cim != bim) & (cim > 0) & (cim != M.ab.IMPROVEMENT_CITY)) | (croad & ~broad))
        city_lost = both & bcity & (bto == meb) & (cto != meb)
        took_village = both & (bim == M.ab.IMPROVEMENT_CITY) & ~bcity & ccity & (cto > 0) & (cto != meb)
        n_lost = np.count_nonzero(own_lost, axis=1)
        COVER["boundary_damage"] += int(own_damage.any(axis=1).sum())
        COVER["retaliation"] += int((ret > 0).sum())
        COVER["city_lost"] += int(city_lost.any(axis=1).sum())
        COVER["took_village"] += int(took_village.any(axis=1).sum())
        cnt[b, CI["own_lost"]] += n_lost
        st["own_death"][b] = np.where(own_lost, tb[:, None], st["own_death"][b])
        L = n_lost > 0
        cnt[b[L], CI["last_own_loss"]] = tb[L]
        A = L | own_damage.any(axis=1)
        cnt[b[A], CI["last_attacked"]] = tb[A]
        cnt[b, CI["enemy_killed"]] += ret
        K = ret > 0
        cnt[b[K], CI["last_kill"]] = tb[K]
        cnt[b, CI["cities_lost"]] += np.count_nonzero(city_lost, axis=1)
        former = st["former"][b] | city_lost
        cnt[b, CI["enemy_villages"]] += np.count_nonzero(took_village, axis=1)
        ours_now = both & ccity & (cto == meb)
        cnt[b, CI["cities_taken"]] += np.count_nonzero(ours_now & bcity & (bto > 0) & (bto != meb), axis=1)
        cnt[b, CI["villages_taken"]] += np.count_nonzero(ours_now & (bim == M.ab.IMPROVEMENT_CITY) & ~bcity, axis=1)
        st["former"][b] = former & ~ours_now

        # new ghosts at the vacated tiles nearest the clouds
        n_gh = np.count_nonzero(vacated, axis=1) - np.count_nonzero(moved_to, axis=1) - ret
        for q in np.flatnonzero(n_gh > 0).tolist():
            fog = ~cx[q]
            fog_t = np.flatnonzero(fog)
            cands = []
            for k in np.flatnonzero(vacated[q]).tolist():
                kk = int(bk[q, k])
                d = int(CHEB[k, fog_t].min()) if len(fog_t) else 10 ** 6
                mv = int(_MOVE_LUT[kk]) if 0 <= kk < M._KMAX else M._move_of(kk)
                if d <= mv + 1:
                    cands.append((d, int(_X[k]), int(_Y[k]), kk))
            if not cands:
                continue
            cands.sort()
            row = b[q]
            lst = [tuple(int(v) for v in st["gh"][row, j]) for j in range(int(st["gn"][row]))]
            for _, x, y, kk in cands[:int(n_gh[q])]:
                lst.append((x, y, M._move_of(kk), int(tb[q])))
            COVER["ghosts_created"] += min(len(cands), int(n_gh[q]))
            COVER["ghost_trimmed"] += int(len(lst) > MAXG)
            lst = lst[-MAXG:]
            st["gh"][row] = 0
            if lst:
                st["gh"][row, :len(lst)] = np.array(lst, np.int64)
            st["gn"][row] = len(lst)

        sn = np.stack((moved_to, vacated, new_in_city, own_lost, built, city_lost, took_village), axis=1)
        st["since"][b] = sn
        st["dmg"][b] = own_damage
        st["dmg_c"][b] = False      # np.where on [x][y] views of the engine's tiles: Fortran order

    def _refresh_static(self, rr, ss, t, me) -> None:
        """The legacy (turn, version)-keyed cache of planes and scalars (computed right after the update)."""
        N = self.geo.N
        ver = self.m_ver[rr, ss]
        need = ~self.m_has_static[rr, ss] | (self.m_static_t[rr, ss] != t) | (self.m_static_ver[rr, ss] != ver)
        if not need.any():
            return
        q = np.flatnonzero(need)
        COVER["static_refresh"] += len(q)
        r_, s_, tq, meq = rr[q], ss[q], t[q], me[q][:, None]
        n = len(q)
        enemy, explored, tile_owner = self.p["enemy"][r_, s_], self.p["explored"][r_, s_], self.p["tile_owner"][r_, s_]
        seen = self.m_seen_turn[r_, s_]
        since = self.m_since[r_, s_]
        block = np.zeros((n, N_BLOCK, N), np.float32)
        age = tq[:, None] - seen
        gone = (seen != NEVER) & (age <= M.SEEN_MAX_AGE) & ~enemy & explored
        decay = np.where(gone, M._SEEN_LUT[np.minimum(np.maximum(age - 1, 0), M.SEEN_MAX_AGE)], 0.0)
        block[:, 0] = decay
        block[:, 1] = decay * self.m_seen_attack[r_, s_]
        block[:, 2] = since[:, 0] & enemy
        block[:, 3] = since[:, 1] & ~enemy
        block[:, 4] = since[:, 2] & enemy
        block[:, 5] = since[:, 3]
        block[:, 6] = since[:, 4]
        block[:, 7] = since[:, 5] & (tile_owner != meq)
        block[:, 8] = since[:, 6]
        for j, arr in ((9, self.m_own_death[r_, s_]), (10, self.m_enemy_death[r_, s_])):
            a = tq[:, None] - arr
            block[:, j] = np.where((arr != NEVER) & (a <= M.DEATH_MAX_AGE),
                                   M._DEATH_LUT[np.minimum(np.maximum(a, 0), M.DEATH_MAX_AGE)], 0.0)
        block[:, 11] = self.m_former[r_, s_]
        counts = np.count_nonzero(block[:, 2:9], axis=2)
        cnt = self.m_cnt[r_, s_]
        S = M._S
        sc = np.zeros((n, N_SC), np.float64)

        def since_turns(last):
            return np.where(last == NEVER, 2.0, np.minimum(2.0, np.maximum(0, tq - last) / 10.0))

        sc[:, S["has_memory"]] = 1.0
        sc[:, S["enemy_ever_seen"]] = cnt[:, CI["last_enemy_seen"]] != NEVER
        sc[:, S["turns_since_enemy_seen"]] = since_turns(cnt[:, CI["last_enemy_seen"]])
        sc[:, S["enemy_visible_max"]] = cnt[:, CI["max_enemy_visible"]] / 10.0
        sc[:, S["enemy_moved_count"]] = counts[:, 0] / 10.0
        sc[:, S["enemy_vacated_count"]] = counts[:, 1] / 10.0
        sc[:, S["enemy_new_in_city_count"]] = counts[:, 2] / 5.0
        sc[:, S["own_lost_since"]] = counts[:, 3] / 5.0
        sc[:, S["enemy_built_count"]] = counts[:, 4] / 5.0
        sc[:, S["own_cities_lost_since"]] = np.count_nonzero(since[:, 5], axis=1) / 2.0
        sc[:, S["enemy_took_villages_since"]] = counts[:, 6] / 2.0
        sc[:, S["own_units_lost_total"]] = cnt[:, CI["own_lost"]] / 10.0
        sc[:, S["enemy_killed_total"]] = cnt[:, CI["enemy_killed"]] / 10.0
        sc[:, S["kill_balance"]] = np.minimum(1.0, np.maximum(-1.0, (cnt[:, CI["enemy_killed"]]
                                                                      - cnt[:, CI["own_lost"]]) / 10.0))
        sc[:, S["own_cities_lost_total"]] = cnt[:, CI["cities_lost"]] / 4.0
        sc[:, S["enemy_cities_taken_total"]] = cnt[:, CI["cities_taken"]] / 4.0
        sc[:, S["villages_taken_total"]] = cnt[:, CI["villages_taken"]] / 5.0
        sc[:, S["enemy_villages_taken_total"]] = cnt[:, CI["enemy_villages"]] / 5.0
        sc[:, S["turns_since_own_loss"]] = since_turns(cnt[:, CI["last_own_loss"]])
        sc[:, S["turns_since_attacked"]] = since_turns(cnt[:, CI["last_attacked"]])
        sc[:, S["turns_since_kill"]] = since_turns(cnt[:, CI["last_kill"]])
        self.m_block[r_, s_] = block
        self.m_sc[r_, s_] = sc.astype(np.float32)
        self.m_has_static[r_, s_] = True
        self.m_static_t[r_, s_] = tq
        self.m_static_ver[r_, s_] = ver[q]

    # territory ------------------------------------------------------------------------------------------------

    def _observe_territory(self, inp, rows, rr, ss) -> None:
        te = inp.turns_ended[rows].astype(np.int64)
        explored = inp.plane("explored")[rows] == 1
        owner = inp.plane("owner")[rows].astype(np.int64)
        me = inp.me[rows][:, None]
        own = (owner == me) & explored
        enemy = (owner > 0) & explored & ~own
        cur = np.stack((np.count_nonzero(own, axis=1), np.count_nonzero(enemy, axis=1),
                        np.count_nonzero(explored, axis=1)), axis=1).astype(np.int64)
        self.t_has[rr, ss] = True
        has_te, old_te = self.t_has_te[rr, ss], self.t_te[rr, ss]
        clear = has_te & (te < old_te)
        COVER["territory_clear"] += int(clear.sum())
        if clear.any():
            c_r, c_s = rr[clear], ss[clear]
            self.t_has_te[c_r, c_s] = self.t_has_ref[c_r, c_s] = self.t_has_max[c_r, c_s] = False
            has_te = self.t_has_te[rr, ss]
        shift = has_te & (te != old_te)
        COVER["territory_ref"] += int(shift.sum())
        if shift.any():
            self.t_ref[rr[shift], ss[shift]] = self.t_cur[rr[shift], ss[shift]]
            self.t_has_ref[rr[shift], ss[shift]] = True
        self.t_te[rr, ss] = te
        self.t_cur[rr, ss] = cur
        self.t_has_te[rr, ss] = True
        self.t_max[rr, ss] = np.maximum(np.where(self.t_has_max[rr, ss], self.t_max[rr, ss], 0), cur[:, 1])
        self.t_has_max[rr, ss] = True

    def territory_values(self, rr, ss) -> np.ndarray:
        """float64 [n, 4]: the four memory scalars of territory.py (after the update)."""
        cur, ref = self.t_cur[rr, ss], self.t_ref[rr, ss]
        has_ref = self.t_has_ref[rr, ss]
        out = np.zeros((len(rr), 4), np.float64)
        d = (cur - ref).astype(np.float64)
        out[:, 0] = np.where(has_ref, np.maximum(-1.0, np.minimum(1.0, d[:, 0] / 10.0)), 0.0)
        out[:, 1] = np.where(has_ref, np.maximum(-1.0, np.minimum(1.0, d[:, 1] / 10.0)), 0.0)
        out[:, 2] = np.where(has_ref, np.maximum(0.0, np.minimum(2.0, d[:, 2] / 20.0)), 0.0)
        out[:, 3] = np.minimum(2.0, self.t_max[rr, ss] / 30.0)
        return out

    # terrain --------------------------------------------------------------------------------------------------

    @staticmethod
    def temple_inputs(inp):
        """(temple mask [g, N] engine order, explored [g, N], game turn int64[g]) as terrain.compute reads them."""
        cache = getattr(inp, "cache", None)
        if cache is None:
            cache = inp.cache = {}
        v = cache.get("temple_inputs")
        if v is None:
            explored = inp.plane("explored") == 1
            imp = np.where(explored, inp.plane("improvement"), 0).astype(np.int64)
            temple = TR.IMP_PLANES_T[TR._P["temple"] - TR._I0][np.clip(imp, 0, TR._LUT - 1)] > 0
            si = inp.tb.si
            gt = (inp.scalars[:, si["turn"]].astype(np.int64) if "turn" in si
                  else np.asarray(inp.turns_ended, np.int64))
            v = cache["temple_inputs"] = (temple, explored, gt)
        return v

    def _observe_terrain(self, inp, rows, rr, ss) -> None:
        temple, explored, gt = self.temple_inputs(inp)
        temple, explored, gt = temple[rows], explored[rows], gt[rows]
        new = ~self.r_has[rr, ss]
        if new.any():
            self.r_seen[rr[new], ss[new]] = NEVER
        self.r_has[rr, ss] = True
        self.r_has_seen[rr, ss] = True
        seen = self.r_seen[rr, ss]
        back = self.r_has_last[rr, ss] & (gt < self.r_last[rr, ss])
        seen[back] = NEVER
        COVER["temple_back"] += int(back.sum())
        self.r_last[rr, ss] = gt
        self.r_has_last[rr, ss] = True
        destroyed = (seen != NEVER) & ~temple & explored
        COVER["temple_destroyed"] += int(destroyed.sum())
        seen = np.where(destroyed, NEVER, seen)                                 # destroyed temples
        COVER["temple_seen"] += int(temple.any(axis=1).sum())
        seen = np.where(temple & (seen == NEVER), gt[:, None], seen)            # first seen now
        self.r_seen[rr, ss] = seen

    def temple_levels(self, rr, ss, temple, gt) -> np.ndarray:
        """float32 [n, N] engine order: terrain._temple_levels (after the update); 0 off temples."""
        ages = (gt[:, None] - self.r_seen[rr, ss]).astype(np.float32)
        level = np.clip(1 + ages // 2, 1, 5)
        return np.where(temple, level, np.float32(0.0)).astype(np.float32)

    # opponent -------------------------------------------------------------------------------------------------

    def _observe_opponent(self, inp, rows, rr, ss) -> None:
        from pol_env.Tribes.py.batched.kernels.pbx import opponent as OPK

        parts = OPK.parts(inp)
        new = ~self.o_has[rr, ss]
        if new.any():
            self._fresh_opponent(rr[new], ss[new])
        ours = self.o_ours[rr, ss] | parts.ours_now[rows]
        road = self.o_road[rr, ss] | parts.road_now[rows]
        self.o_ours[rr, ss] = ours
        self.o_road[rr, ss] = road
        ev_now = OPK.evidence(parts, rows, ours, road)
        te = inp.turns_ended[rows].astype(np.int64)
        first = parts.contact_now[rows] & ~self.o_contact[rr, ss]
        COVER["opponent_contact"] += int(first.sum())
        self.o_contact_turn[rr[first], ss[first]] = te[first]
        self.o_contact[rr[first], ss[first]] = True
        tn = parts.tribe_now[rows]
        lt = tn >= 0
        self.o_tribe[rr[lt], ss[lt]] = tn[lt]
        self.o_evidence[rr, ss] = self.o_evidence[rr, ss] | ev_now

    # -- the legacy dict format -----------------------------------------------------------------------------------

    def export_group(self, group: str, r: int, i: int, token=None):
        """The legacy `memory[group]` value of (role r, slot i): a new dict, or None if the group never ran."""
        return getattr(self, f"_export_{group}")(int(r), int(i), token)

    def export_root(self, r: int, i: int, groups: Sequence[str] = GROUPS, token=None) -> dict:
        out = {}
        for g in groups:
            d = self.export_group(g, r, i, token)
            if d is not None:
                out[g] = d
        return out

    def import_group(self, group: str, r: int, i: int, d) -> None:
        r, i = int(r), int(i)
        rr, ss = np.array([r]), np.array([i])
        self._absent(group, rr, ss)
        if d is not None:
            getattr(self, f"_import_{group}")(r, i, d)

    def import_root(self, r: int, i: int, root: Optional[dict], groups: Sequence[str] = GROUPS) -> None:
        for g in groups:
            self.import_group(g, r, i, None if root is None else root.get(g))

    def digest(self, r: int, i: int):
        """(digest of the whole seat memory, [digest per MEMORY_GROUPS entry]), as tools.batched.traces records."""
        from tools.batched import traces as T

        return T.memory_digest(self.export_root(r, i))

    def _export_memory(self, r, i, token):
        SIZE = self.geo.SIZE
        if not self.m_has[r, i]:
            return None
        snap = None
        if self.m_has_prev[r, i]:
            snap = object.__new__(M._Snap)
            for k in SNAP_BOOL + SNAP_INT:
                setattr(snap, k, _fortran(self.p[k][r, i].copy()))
            snap.n_own, snap.n_enemy = int(self.p_n_own[r, i]), int(self.p_n_enemy[r, i])
            snap.peace = bool(self.p_peace[r, i])
        dmg = self.m_dmg[r, i].reshape(SIZE, SIZE).copy()
        since = {k: self.m_since[r, i, j].reshape(SIZE, SIZE).copy() for j, k in enumerate(SINCE)}
        since["own_damage"] = dmg if self.m_dmg_c[r, i] else np.asfortranarray(dmg)
        static = None
        if self.m_has_static[r, i]:
            static = ((int(self.m_static_t[r, i]), int(self.m_static_ver[r, i])),
                      self.m_block[r, i].reshape(N_BLOCK, SIZE, SIZE).copy(), self.m_sc[r, i].copy())
        c = self.m_cnt[r, i]
        st = {"size": SIZE, "turn": int(self.m_turn[r, i]) if self.m_has_turn[r, i] else None, "prev": snap,
              "turn_obj": token, "decisions": int(self.m_dec[r, i]), "ver": int(self.m_ver[r, i]), "static": static,
              "seen_turn": self.m_seen_turn[r, i].reshape(SIZE, SIZE).copy(),
              "seen_attack": self.m_seen_attack[r, i].reshape(SIZE, SIZE).copy(),
              "own_death_turn": self.m_own_death[r, i].reshape(SIZE, SIZE).copy(),
              "enemy_death_turn": self.m_enemy_death[r, i].reshape(SIZE, SIZE).copy(),
              "former_city": self.m_former[r, i].reshape(SIZE, SIZE).copy(),
              "ghosts": [tuple(int(v) for v in self.m_ghosts[r, i, j]) for j in range(int(self.m_ghost_n[r, i]))],
              "since": since}
        for k in CNT:
            st[k] = int(c[CI[k]])
        return st

    def _import_memory(self, r, i, st):
        SIZE, N = self.geo.SIZE, self.geo.N
        if st.get("size") != SIZE:
            return  # the legacy code starts afresh on another board size: an absent group is the same
        self.m_has[r, i] = True
        self.m_has_turn[r, i] = st["turn"] is not None
        self.m_turn[r, i] = int(st["turn"]) if st["turn"] is not None else 0
        self.m_dec[r, i] = int(st["decisions"])
        self.m_ver[r, i] = int(st["ver"])
        self.m_seen_turn[r, i] = np.asarray(st["seen_turn"]).reshape(-1)
        self.m_seen_attack[r, i] = np.asarray(st["seen_attack"]).reshape(-1)
        self.m_own_death[r, i] = np.asarray(st["own_death_turn"]).reshape(-1)
        self.m_enemy_death[r, i] = np.asarray(st["enemy_death_turn"]).reshape(-1)
        self.m_former[r, i] = np.asarray(st["former_city"]).reshape(-1)
        gh = list(st["ghosts"])
        if len(gh) > MAXG:
            raise ValueError(f"memory bank: {len(gh)} ghosts (the legacy list is capped at {MAXG})")
        self.m_ghosts[r, i] = 0
        if gh:
            self.m_ghosts[r, i, :len(gh)] = np.array(gh, np.int64)
        self.m_ghost_n[r, i] = len(gh)
        since = st["since"]
        for j, k in enumerate(SINCE):
            self.m_since[r, i, j] = np.asarray(since[k]).reshape(-1)
        dmg = np.asarray(since["own_damage"])
        self.m_dmg[r, i] = dmg.reshape(-1)
        self.m_dmg_c[r, i] = bool(dmg.flags.c_contiguous)
        for k in CNT:
            self.m_cnt[r, i, CI[k]] = int(st[k])
        snap = st["prev"]
        self.m_has_prev[r, i] = snap is not None
        if snap is not None:
            for k in SNAP_BOOL + SNAP_INT:
                self.p[k][r, i] = np.asarray(getattr(snap, k)).reshape(-1)
            self.p_n_own[r, i], self.p_n_enemy[r, i] = int(snap.n_own), int(snap.n_enemy)
            self.p_peace[r, i] = bool(snap.peace)
        static = st["static"]
        self.m_has_static[r, i] = static is not None
        if static is not None:
            (t_, v_), block, sc = static
            self.m_static_t[r, i], self.m_static_ver[r, i] = int(t_), int(v_)
            self.m_block[r, i] = np.asarray(block).reshape(N_BLOCK, N)
            self.m_sc[r, i] = np.asarray(sc).reshape(-1)

    def _export_territory(self, r, i, token):
        if not self.t_has[r, i]:
            return None
        d = {}
        if self.t_has_te[r, i]:
            d["te"] = int(self.t_te[r, i])
            d["cur"] = tuple(int(v) for v in self.t_cur[r, i])
        if self.t_has_max[r, i]:
            d["max_enemy"] = int(self.t_max[r, i])
        if self.t_has_ref[r, i]:
            d["ref"] = tuple(int(v) for v in self.t_ref[r, i])
        return d

    def _import_territory(self, r, i, d):
        self.t_has[r, i] = True
        if "te" in d:
            self.t_has_te[r, i] = True
            self.t_te[r, i] = int(d["te"])
            self.t_cur[r, i] = [int(v) for v in d["cur"]]
        if "max_enemy" in d:
            self.t_has_max[r, i] = True
            self.t_max[r, i] = int(d["max_enemy"])
        if "ref" in d:
            self.t_has_ref[r, i] = True
            self.t_ref[r, i] = [int(v) for v in d["ref"]]

    def _export_terrain(self, r, i, token):
        if not self.r_has[r, i]:
            return None
        d = {}
        if self.r_has_seen[r, i]:
            s = self.r_seen[r, i]
            d["temple_seen"] = {int(k): int(s[k]) for k in np.flatnonzero(s != NEVER).tolist()}
        if self.r_has_last[r, i]:
            d["last_turn"] = int(self.r_last[r, i])
        return d

    def _import_terrain(self, r, i, d):
        self.r_has[r, i] = True
        if "temple_seen" in d:
            self.r_has_seen[r, i] = True
            for k, v in d["temple_seen"].items():
                self.r_seen[r, i, int(k)] = int(v)
        if "last_turn" in d:
            self.r_has_last[r, i] = True
            self.r_last[r, i] = int(d["last_turn"])

    def _export_opponent(self, r, i, token):
        SIZE = self.geo.SIZE
        if not self.o_has[r, i]:
            return None
        return {"contact": bool(self.o_contact[r, i]), "contact_turn": int(self.o_contact_turn[r, i]),
                "tribe": int(self.o_tribe[r, i]), "evidence": int(self.o_evidence[r, i]),
                "ours": self.o_ours[r, i].reshape(SIZE, SIZE).copy(),
                "road_other": self.o_road[r, i].reshape(SIZE, SIZE).copy()}

    def _import_opponent(self, r, i, d):
        SIZE = self.geo.SIZE
        if np.asarray(d["ours"]).shape != (SIZE, SIZE):
            return  # another board size: the legacy code clears it (absent here)
        self.o_has[r, i] = True
        self.o_contact[r, i] = bool(d["contact"])
        self.o_contact_turn[r, i] = int(d["contact_turn"])
        self.o_tribe[r, i] = int(d["tribe"])
        self.o_evidence[r, i] = _U64(int(d["evidence"]))
        self.o_ours[r, i] = np.asarray(d["ours"]).reshape(-1)
        self.o_road[r, i] = np.asarray(d["road_other"]).reshape(-1)


def token_for(tick, slot: int):
    """The memory group's `turn_obj` in the dict-compatible path: identifies (tick object, slot)."""
    return (_TOKEN, tick, int(slot))


def is_token_for(obj, tick, slot: int) -> bool:
    return isinstance(obj, tuple) and len(obj) == 3 and obj[0] == _TOKEN and obj[1] is tick and obj[2] == int(slot)
