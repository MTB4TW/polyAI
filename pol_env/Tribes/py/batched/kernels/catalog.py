"""Catalog + legal sort as array code (plan section 4, M5b): engine move rows -> sorted catalog global ids.

`legal_from_moves(ta, sel)` turns the engine's legal moves of many slots at once into the learner's legal list:
for each selected slot, the catalog global ids of the moves the coach-v1 wrapper keeps, in ascending order, with
their composed-net type index and engine move row. Per slot it equals what the legacy env computes one game at a
time (polybots_env.WrapperEncoder.encode on tools/arena_bot.translate):

- `ab.translate_moves` decides which engine moves can be expressed and as which action (the branch order matters
  where conditions overlap, and is kept below);
- the wrapper's `_build_action_mask_and_mapping` (its fast twin `polybots_fast_encoder.legal_mapping`) drops the
  types outside ALLOWED_ACTION_TYPES, CITY_WALL level-ups (rule `city_wall_mask`), FISHING research on drylands
  (`fishing_mask`), and canonicalizes the rest (`_canonicalize_action_to_global_id`);
- `polybots_env.legal_slot_tensors` sorts the ids and refuses more than `max_legal` (512).

All of it is a lookup: a [kind, option] table gives the family and the geometry condition of a row, three planes
(unit_kind at the source, improvement / owner / ruling_city at the target or source) decide CONVERT vs ATTACK,
CITY vs VILLAGE and the `ruling_city >= 0` gates, and one flat table built from the catalog's own `id_*` methods
gives the id (or -1 where the canonicalizer returns None, or -2 where the wrapper drops the row first).

`ok` is False for a slot (the dispatcher then reruns it with the legacy kernel, which reproduces legacy exactly,
including its exceptions) wherever this code does not reproduce legacy:
- the resource-gather upgrade filter (`POLYVISION_RESOURCE_GATHER_UPGRADE_FILTER_ENABLED`, off in coach v1) is on
  and the slot has a RESOURCE_GATHERING row that reaches it (no trace exercises the filter, so it is not ported);
- a village rule or `unit2_backtrack` is on (both off in coach v1; the kernel then refuses every slot);
- the slot owns more than 9 cities (translate hides the extra cities' actions; not ported);
- a kept row has no catalog id, two kept rows share an id, or more than `max_legal` rows are kept (legacy raises
  there; the legacy kernel raises the same error).

The kernel contract (kernels/__init__.py) writes into preallocated buffers, but a legal list has a data-dependent
length, so the catalog kernels append `(slots, LegalCSR)` to `out.extras["legal_parts"]` and `assemble_legal`
(or `run_catalog`, which also runs the dispatcher) merges them into one LegalCSR in output-row order, taking for
each slot the last part where it is ok (the legacy fallback's part comes after the vec part).

Everything is opt-in: nothing imports this module unless `--kernels catalog=vec` asks for it (importing it
registers the `vec` kernel, and a `legacy` one when no other module registered it).
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from types import SimpleNamespace
from typing import Dict, Optional, Tuple

import numpy as np

from pol_env.Tribes.py.batched import kernels as K

S = 11
NT = S * S

# --- the families a legal row can become (translate's action types) -----------------------------------------------
FAMILIES = ("END_TURN", "MOVE", "ATTACK", "CONVERT", "DISBAND", "HEAL_OTHERS", "BREAK_PEACE", "BUILD_ROAD",
            "BURN_FOREST", "DESTROY", "CAPTURE_CITY", "CAPTURE_VILLAGE", "SPAWN", "RESEARCH_TECH", "RECOVER",
            "MAKE_VETERAN", "EXAMINE", "LEVEL_UP", "RESOURCE_GATHERING", "BUILD")
F = {n: i for i, n in enumerate(FAMILIES)}
SKIP = len(FAMILIES)            # a row translate does not express
# wrapper type of each family (ALLOWED_ACTION_TYPES is checked on it)
WRAPPER_TYPE = {n: n for n in FAMILIES}
WRAPPER_TYPE.update(CAPTURE_CITY="CAPTURE", CAPTURE_VILLAGE="CAPTURE")

# operand layout per family: (A operand, uses B=c, uses option) with A in {"s", "c", "d", None}
#   s = source, c = target if target >= 0 else source, d = source if source >= 0 else target
_OPERANDS = {
    "END_TURN": (None, False, False), "BREAK_PEACE": (None, False, False),
    "MOVE": ("s", True, False), "ATTACK": ("s", True, False), "CONVERT": ("s", True, False),
    "CAPTURE_CITY": ("s", True, False), "CAPTURE_VILLAGE": ("s", True, False),
    "DISBAND": ("s", False, False), "HEAL_OTHERS": ("s", False, False), "RECOVER": ("s", False, False),
    "MAKE_VETERAN": ("s", False, False), "EXAMINE": ("s", False, False),
    "BUILD_ROAD": ("c", False, False), "BURN_FOREST": ("c", False, False), "DESTROY": ("c", False, False),
    "SPAWN": ("d", False, True), "RESEARCH_TECH": (None, False, True), "LEVEL_UP": ("c", False, True),
    "RESOURCE_GATHERING": ("c", False, True), "BUILD": ("c", False, True),
}
_A_SEL = {None: 0, "s": 1, "c": 2, "d": 3}

# geometry conditions of translate_moves' branches
C_NONE, C_ST, C_S, C_C_RULED, C_T, C_T_RULED, C_D, C_C = range(8)

OPT_MAX = 256                   # options outside [0, OPT_MAX) share the last ("no such option") column
KIND_MAX = 128

DROPPED, NO_ID = -2, -1         # table values: the wrapper drops the row first / the canonicalizer returns None

VILLAGE_RULES = ("village_capture_freeze", "village_forced_moves", "village_progress_moves")


# --- configuration ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CatalogSpec:
    """What the legal list depends on besides the game: the catalog's construction arguments and the wrapper's
    filter settings. `from_wrapper` (authoritative: the env's own wrapper) or `from_env` (no JVM: the catalog from
    `action_types.build_global_action_catalog` and the wrapper settings from the same environment variables the
    wrapper reads; test_batched_catalog checks both agree for coach v1)."""
    width: int
    height: int
    tech_types: Tuple[str, ...]
    train_unit_types: Tuple[str, ...]
    resource_types: Tuple[str, ...]
    building_types: Tuple[str, ...]
    levelup_choices: Tuple[str, ...]
    enable_combat: bool
    enable_diplomacy: bool
    extra_actions: Tuple[str, ...]
    allowed_types: Tuple[str, ...]
    rules_off: Tuple[str, ...]
    fishing_mask: bool
    rg_filter: bool
    max_legal: int
    action_n: int
    fingerprint: str = ""
    # POLYVISION_POLYBOTS_MONUMENTS=1 (CHANGELOG 155): monument Build options are BUILD rows (arena_bot.building_table)
    monuments: bool = False
    # POLYVISION_POLYBOTS_DIPLOMACY_TECH=1 (CHANGELOG 157): the DIPLOMACY Research row is RESEARCH_TECH
    diplomacy_tech: bool = False

    @classmethod
    def from_catalog(cls, cat, **wrapper_settings) -> "CatalogSpec":
        from tools import arena_bot as ab

        wrapper_settings.setdefault("monuments", ab.monuments_enabled())
        wrapper_settings.setdefault("diplomacy_tech", ab.diplomacy_tech_enabled())
        return cls(width=int(cat.width), height=int(cat.height), tech_types=tuple(cat.tech_types),
                   train_unit_types=tuple(cat.train_unit_types), resource_types=tuple(cat.resource_types),
                   building_types=tuple(cat.building_types), levelup_choices=tuple(cat.levelup_choices),
                   enable_combat=bool(cat.enable_combat), enable_diplomacy=bool(getattr(cat, "enable_diplomacy", False)),
                   extra_actions=tuple(getattr(cat, "extra_actions", ())), fingerprint=str(cat.fingerprint()),
                   **wrapper_settings)

    @classmethod
    def from_wrapper(cls, w) -> "CatalogSpec":
        rules_off = frozenset(getattr(w, "RULES_OFF", frozenset()))
        return cls.from_catalog(
            w._catalog, allowed_types=tuple(sorted(str(t).upper() for t in w.ALLOWED_ACTION_TYPES)),
            rules_off=tuple(sorted(rules_off)),
            fishing_mask=getattr(w, "_current_map_type", "DRYLANDS") == "DRYLANDS" and "fishing_mask" not in rules_off,
            rg_filter=bool(w._resource_gather_upgrade_filter_enabled), max_legal=int(w._max_legal_actions),
            action_n=int(w.action_space.n))

    @classmethod
    def from_env(cls, environ=None) -> "CatalogSpec":
        """The coach-v1 wrapper's settings without starting it (TribesGymWrapper.__init__'s own resolution)."""
        from pol_env.Tribes.py import environment_contract as ec
        from pol_env.Tribes.py.register_env import TribesGymWrapper
        from py_rl.cleanrl.cleanrl.action_types import build_global_action_catalog

        e = os.environ if environ is None else environ
        combat = str(e.get("POLYVISION_PHASE", "1")).strip() == "2" or \
            str(e.get("POLYVISION_COMBAT_MODE", "0")).strip() in ("1", "true")
        rules = ec.resolve_rules_version(e)
        extra = ec.resolve_combat_extra_actions(e)
        cat = build_global_action_catalog(S, S, combat, rules, extra)
        allowed = set(TribesGymWrapper.ALLOWED_ACTION_TYPES)
        if combat:
            allowed |= {"ATTACK", "RECOVER"}
        allowed |= set(extra)
        if combat and ec.rules_have_diplomacy(rules):
            allowed |= set(ec.DIPLOMACY_ACTION_TYPES)
        rules_off = ec.resolve_combat_rules_off(e)
        map_type = str(e.get("POLYVISION_MAP_TYPE") or e.get("POLYVISION_MAP_PROFILE") or "").strip().upper()
        if not map_type:  # _resolve_map_profile on the level pool (the wrapper's bootstrap level is one of it)
            lf = str(e.get("POLYVISION_LEVEL_POOL_GLOB", "")).lower()
            map_type = next((m.upper() for m in ("lakes", "continents", "pangea", "archipelago", "waterworld")
                             if m in lf and "drylands" not in lf and "phase1_pool_bardur_real" not in lf), "DRYLANDS")
        rg = str(e.get("POLYVISION_RESOURCE_GATHER_UPGRADE_FILTER_ENABLED", "")).strip().lower()
        rg_on = (rg in ("1", "true", "yes", "on")) if rg in ("1", "true", "yes", "on", "0", "false", "no", "off") \
            else bool(TribesGymWrapper.RESOURCE_GATHER_UPGRADE_FILTER_ENABLED_DEFAULT)
        try:
            max_legal = max(1, int(e.get("POLYVISION_MAX_LEGAL_ACTIONS", TribesGymWrapper.MAX_LEGAL_ACTIONS_DEFAULT)))
        except ValueError:
            max_legal = TribesGymWrapper.MAX_LEGAL_ACTIONS_DEFAULT
        return cls.from_catalog(cat, allowed_types=tuple(sorted(allowed)), rules_off=tuple(sorted(rules_off)),
                                fishing_mask=map_type == "DRYLANDS" and "fishing_mask" not in rules_off,
                                rg_filter=rg_on, max_legal=max_legal, action_n=int(cat.total_size),
                                monuments=ec.resolve_monuments(e), diplomacy_tech=ec.resolve_diplomacy_tech(e))

    def catalog(self):
        from pol_env.Tribes.py.register_env import GlobalActionCatalog

        return GlobalActionCatalog(self.width, self.height, self.tech_types, self.train_unit_types,
                                   self.resource_types, self.building_types, self.levelup_choices,
                                   enable_combat=self.enable_combat, enable_diplomacy=self.enable_diplomacy,
                                   extra_actions=self.extra_actions)

    def supported(self) -> bool:
        """Settings this kernel reproduces on every slot (coach v1). With a village rule or the unit-2 backtrack
        rule on, it is exact only per slot (see `gated`): slots where such a rule could act fall back to legacy."""
        off = set(self.rules_off)
        return self.board_supported() and all(r in off for r in VILLAGE_RULES) and "unit2_backtrack" in off

    def village_rules_on(self) -> bool:
        return any(r not in set(self.rules_off) for r in VILLAGE_RULES)

    def backtrack_on(self) -> bool:
        return "unit2_backtrack" not in set(self.rules_off)

    def board_supported(self) -> bool:
        """A square board (veckernel: any side; the tables are built for `width`). The wiring sends a side other
        than 11 here only with POLYVISION_BATCHED_ANY_SIZE_VEC=1."""
        return int(self.width) == int(self.height) and int(self.width) > 0

    def as_dict(self) -> dict:
        return asdict(self)


# --- the lookup tables --------------------------------------------------------------------------------------------

def _ct(tile: int, side: int = S) -> int:
    """engine tile y*S+x -> catalog tile x*S+y (S = the board side)"""
    return (tile % side) * side + tile // side


@dataclass
class CatalogTables:
    spec: CatalogSpec
    kind_ids: Dict[str, int]
    planes: Dict[str, int]
    ko_fam: np.ndarray       # int8[KIND_MAX, OPT_MAX+1]  family (SKIP: not expressed)
    ko_cond: np.ndarray      # int8[KIND_MAX, OPT_MAX+1]  geometry condition
    fam_base: np.ndarray     # int64[SKIP+1] start of the family's table in `lut`
    fam_ma: np.ndarray       # int64[SKIP+1] multipliers of the A operand, B (= c) and the option
    fam_mb: np.ndarray
    fam_mo: np.ndarray
    fam_asel: np.ndarray     # int8[SKIP+1]
    lut: np.ndarray          # int32[...] global id, NO_ID or DROPPED
    type_starts: np.ndarray  # int64[T] composed-net action-type block starts
    rg_family: int = F["RESOURCE_GATHERING"]
    supported: bool = True
    # per-slot gates (kernel wiring, village rules ON): the wrapper's village rules act only when the viewer owns
    # fewer than 2 cities (`_get_city_count(obs) < 2`), the unit-2 backtrack rule only when its turn count is 1 or 2.
    # Those slots are refused (legacy fallback); every other slot's list is the same as with the rules off.
    village_gate: bool = False
    backtrack_gate: bool = False
    _turn_names: Optional[dict] = field(default=None, repr=False)

    def __post_init__(self):
        # lookup index = base + mS*s + mC*c + mD*d + mO*option (B is always c, folded into mC)
        a = self.fam_asel.astype(np.int64)
        self.mS = np.where(a == 1, self.fam_ma, 0)
        self.mC = np.where(a == 2, self.fam_ma, 0) + self.fam_mb
        self.mD = np.where(a == 3, self.fam_ma, 0)
        # condition truth table over 6 bits: s>=0, t>=0, c>=0, ruling[c]>=0, ruling[t]>=0, d>=0
        bits = np.arange(64)
        sg, tg, cg, rc, rt, dg = ((bits >> i) & 1 == 1 for i in range(6))
        tab = np.zeros((8, 64), bool)
        tab[C_NONE], tab[C_ST], tab[C_S] = True, sg & tg, sg
        tab[C_C_RULED], tab[C_T], tab[C_T_RULED] = cg & rc, tg, tg & rt
        tab[C_D], tab[C_C] = dg, cg
        self.cond_ok = tab
        self.ko_cond64 = self.ko_cond.astype(np.int64) * 64
        self.ko_fam64 = self.ko_fam.astype(np.int64)
        from tools.arena_bot import UNIT_MIND_BENDER

        self.mind_bender = int(UNIT_MIND_BENDER)
        # gid -> composed-net type index (np.searchsorted(type_starts, gid, "right") - 1, as a dense table)
        self.type_of = (np.searchsorted(self.type_starts, np.arange(int(self.spec.action_n)), side="right")
                        - 1).astype(np.int16)

    @classmethod
    def build(cls, spec: CatalogSpec, names: dict) -> "CatalogTables":
        from tools import arena_bot as ab

        cat = spec.catalog()
        if spec.fingerprint and str(cat.fingerprint()) != spec.fingerprint:
            raise RuntimeError("CatalogSpec: rebuilt catalog fingerprint differs from the recorded one")
        if int(cat.total_size) != int(spec.action_n):
            raise RuntimeError(f"CatalogSpec: catalog size {cat.total_size} != action space {spec.action_n}")
        kinds = {str(k): int(v) for k, v in names["kinds"].items()}
        planes = {str(n): i for i, n in enumerate(names["tile_planes"])}
        if max(kinds.values()) >= KIND_MAX or min(kinds.values()) < 0:
            raise RuntimeError("engine kind ids outside the table")
        allowed = set(spec.allowed_types)
        off = set(spec.rules_off)
        wall_mask = "city_wall_mask" not in off
        side = int(spec.width)        # the board side (veckernel: any square board; 11 for coach v1)
        NT = side * side

        ko_fam = np.full((KIND_MAX, OPT_MAX + 1), SKIP, np.int8)
        ko_cond = np.zeros((KIND_MAX, OPT_MAX + 1), np.int8)

        def put(kind, fam, cond, opts=None):
            if kind not in kinds:
                return
            k = kinds[kind]
            cols = slice(None) if opts is None else [o for o in opts if 0 <= o < OPT_MAX]
            ko_fam[k, cols] = F[fam]
            ko_cond[k, cols] = cond

        # translate_moves' branches; for one engine kind the option sets below are disjoint, and a later branch
        # only matters where an earlier one is not taken, which the per-row condition handles (see legal_from_moves)
        put("EndTurn", "END_TURN", C_NONE)
        put("Move", "MOVE", C_ST)
        put("Attack", "ATTACK", C_ST)            # CONVERT where unit_kind[source] is the mind bender
        put("Disband", "DISBAND", C_S)
        put("HealOthers", "HEAL_OTHERS", C_S)
        put("BreakPeace", "BREAK_PEACE", C_NONE)
        put("Build", "BUILD_ROAD", C_T, [ab.IMPROVEMENT_ROAD])
        put("Build", "BURN_FOREST", C_C_RULED, [ab.IMPROVEMENT_BURN_FOREST])
        put("Destroy", "DESTROY", C_C_RULED)
        put("Capture", "CAPTURE_CITY", C_S)      # CAPTURE_VILLAGE where the captured tile is not a city
        put("Train", "SPAWN", C_D, list(ab.UNIT_TO_OURS))
        put("Research", "RESEARCH_TECH", C_NONE, list(ab.research_options(spec.diplomacy_tech)))
        put("Recover", "RECOVER", C_S)
        put("Promote", "MAKE_VETERAN", C_S)
        put("ExamineRuins", "EXAMINE", C_S)
        put("CityReward", "LEVEL_UP", C_C, list(ab.REWARD_TO_OURS))
        put("Build", "RESOURCE_GATHERING", C_T_RULED, list(ab.HARVEST_TO_RESOURCE))
        buildings = ab.building_table(spec.monuments)
        put("Build", "BUILD", C_T_RULED, list(buildings))
        if set(ab.HARVEST_TO_RESOURCE) & set(buildings) or \
                {ab.IMPROVEMENT_ROAD, ab.IMPROVEMENT_BURN_FOREST} & (set(ab.HARVEST_TO_RESOURCE) | set(buildings)):
            raise RuntimeError("Build option sets overlap: the [kind, option] table cannot express translate_moves")

        # one flat id table: per family a block indexed by (option, A, B)
        n_opt = OPT_MAX
        blocks, fam_base = [], np.zeros(SKIP + 1, np.int64)
        fam_ma, fam_mb, fam_mo = (np.zeros(SKIP + 1, np.int64) for _ in range(3))
        fam_asel = np.zeros(SKIP + 1, np.int8)
        cur = 0

        for fam in FAMILIES:
            a, use_b, use_o = _OPERANDS[fam]
            shape = ((n_opt,) if use_o else ()) + ((NT,) if a else ()) + ((NT,) if use_b else ())
            tab = np.full(shape if shape else (1,), NO_ID, np.int64)
            wtype = WRAPPER_TYPE[fam]
            if wtype not in allowed:
                tab[...] = DROPPED
            else:
                opts = [o for o in range(n_opt) if o in _family_options(fam, ab, buildings)] if use_o else [None]
                if use_o:
                    tab[...] = DROPPED  # options the [kind, option] table never sends here
                for o in opts:
                    for ea in (range(NT) if a else [None]):
                        for eb in (range(NT) if use_b else [None]):
                            ix = tuple(v for v in (o, ea, eb) if v is not None) or (0,)
                            tab[ix] = _family_id(cat, fam, o, None if ea is None else _ct(ea, side),
                                                 None if eb is None else _ct(eb, side), wall_mask, spec.fishing_mask, ab,
                                                 buildings, spec.diplomacy_tech)
            fam_base[F[fam]] = cur
            fam_asel[F[fam]] = _A_SEL[a]
            if use_b:
                fam_ma[F[fam]], fam_mb[F[fam]] = NT, 1
            elif a:
                fam_ma[F[fam]] = 1
            if use_o:
                fam_mo[F[fam]] = (NT if a else 1) * (NT if use_b else 1)
            blocks.append(tab.reshape(-1))
            cur += tab.size
        fam_base[SKIP] = cur
        blocks.append(np.array([DROPPED], np.int64))
        lut = np.concatenate(blocks)
        if lut.max() >= 2 ** 31:
            raise RuntimeError("global ids do not fit int32")

        from py_rl.cleanrl.cleanrl.action_types import action_type_table

        starts = np.array([s for _, s, _ in action_type_table(cat)], np.int64)
        return cls(spec=spec, kind_ids=kinds, planes=planes, ko_fam=ko_fam, ko_cond=ko_cond, fam_base=fam_base,
                   fam_ma=fam_ma, fam_mb=fam_mb, fam_mo=fam_mo, fam_asel=fam_asel, lut=lut.astype(np.int32),
                   type_starts=starts, supported=spec.board_supported(),
                   village_gate=spec.village_rules_on(), backtrack_gate=spec.backtrack_on(), _turn_names=names)


def _family_options(fam, ab, buildings) -> set:
    return {"SPAWN": set(ab.UNIT_TO_OURS), "RESEARCH_TECH": set(ab.TECH_TO_OURS), "LEVEL_UP": set(ab.REWARD_TO_OURS),
            "RESOURCE_GATHERING": set(ab.HARVEST_TO_RESOURCE), "BUILD": set(buildings)}[fam]


def _family_id(cat, fam, o, A, B, wall_mask, fishing_mask, ab, buildings, diplomacy_tech=False) -> int:
    """The id the legacy path gives a row of this family (A, B catalog tiles), DROPPED where the wrapper's filter
    removes it before canonicalizing, NO_ID where the canonicalizer returns None."""
    v = None
    if fam == "END_TURN":
        v = cat.id_end_turn()
    elif fam == "MOVE":
        v = cat.id_move(A, B)
    elif fam == "ATTACK":
        v = cat.id_attack(A, B)
    elif fam in ("CONVERT",):
        v = cat.id_extra("CONVERT", tile=A, target_tile=B)
    elif fam in ("DISBAND", "HEAL_OTHERS", "MAKE_VETERAN"):
        v = cat.id_extra(fam, tile=A, target_tile=A)
    elif fam in ("BUILD_ROAD", "BURN_FOREST", "DESTROY"):
        v = cat.id_extra(fam, tile=A, target_tile=A)
    elif fam == "BREAK_PEACE":
        v = cat.id_diplomacy("BREAK_PEACE", 1)
    elif fam == "CAPTURE_CITY":
        v = cat.id_capture(A, B, "CITY")
    elif fam == "CAPTURE_VILLAGE":
        v = cat.id_capture(A, B, "VILLAGE")
    elif fam == "SPAWN":
        if o not in ab.UNIT_TO_OURS:
            return DROPPED  # never reached (the [kind, option] table does not offer it); keep the table total
        v = cat.id_train(ab.UNIT_TO_OURS[o], A)
    elif fam == "RESEARCH_TECH":
        name = ab.TECH_TO_OURS.get(o)
        if name is None or (name == "DIPLOMACY" and not diplomacy_tech):
            return DROPPED
        if fishing_mask and name == "FISHING":
            return DROPPED
        v = cat.id_research(name)
    elif fam == "RECOVER":
        v = cat.id_recover(A)
    elif fam == "EXAMINE":
        v = cat.id_examine(A)
    elif fam == "LEVEL_UP":
        name = ab.REWARD_TO_OURS.get(o)
        if name is None:
            return DROPPED
        if wall_mask and name == "CITY_WALL":
            return DROPPED
        v = cat.id_levelup(name, A)
    elif fam == "RESOURCE_GATHERING":
        name = ab.HARVEST_TO_RESOURCE.get(o)
        if name is None:
            return DROPPED
        v = cat.id_resource(name, A)
    elif fam == "BUILD":
        name = buildings.get(o)
        if name is None:
            return DROPPED
        v = cat.id_build(name, A)
    return NO_ID if v is None else int(v)


_TABLES: Dict[tuple, CatalogTables] = {}


def tables_for(spec: Optional[CatalogSpec] = None, names: Optional[dict] = None) -> CatalogTables:
    """Cached tables for (spec, engine names); defaults: CatalogSpec.from_env() and the installed engine's names."""
    if spec is None:
        spec = CatalogSpec.from_env()
    if names is None:
        import engine_fast as ef

        from pol_env.Tribes.py.polybots_env import engine_names

        names = engine_names(ef)
    key = (spec, tuple(names["tile_planes"]), tuple(sorted((str(k), int(v)) for k, v in names["kinds"].items())))
    t = _TABLES.get(key)
    if t is None:
        t = _TABLES[key] = CatalogTables.build(spec, names)
    return t


# --- the vec kernel -----------------------------------------------------------------------------------------------

def _slot_rows(moves_off: np.ndarray, sel: np.ndarray):
    """(index into the concatenated moves, output row of each, local row within its slot)."""
    if len(sel) == 1:
        a, b = int(moves_off[sel[0]]), int(moves_off[sel[0] + 1])
        local = np.arange(b - a, dtype=np.int64)
        return local + a, np.zeros(b - a, np.int64), local
    starts = moves_off[sel]
    counts = moves_off[sel + 1] - starts
    out_row = np.repeat(np.arange(len(sel), dtype=np.int64), counts)
    total = len(out_row)
    if total == 0:
        z = np.zeros(0, np.int64)
        return z, out_row, z
    first = np.cumsum(counts) - counts
    local = np.arange(total, dtype=np.int64) - first[out_row]
    return starts[out_row] + local, out_row, local


def legal_from_moves(ta, sel, tables: Optional[CatalogTables] = None, turns_ended=None) -> K.LegalCSR:
    """The legal list of each slot in `sel` (int64 slot indices into `ta`), as a LegalCSR in the order of `sel`.
    Slots with ok False get no rows (their list comes from the legacy kernel). `turns_ended` (indexable by slot)
    is read only when the unit-2 backtrack rule is on (without it every slot is refused then)."""
    tb = tables if tables is not None else tables_for()
    sel = np.asarray(sel, dtype=np.int64).reshape(-1)
    g = len(sel)
    tiles = np.asarray(ta.tiles)
    G, NP_, NT_ = tiles.shape
    side = int(tb.spec.width)         # the tables' board side (veckernel: any square board)
    NT = side * side
    if NT_ != NT:
        raise ValueError(f"legal_from_moves: board of {NT_} tiles (these tables are for {side}x{side})")
    if not tb.supported:
        z = np.zeros(0, np.int32)
        return K.LegalCSR(np.zeros(g + 1, np.int64), z, np.zeros(0, np.int16), z, np.zeros(g, bool))
    P = tb.planes
    ok = np.ones(g, bool)

    # more than 9 owned cities: translate hides the extra cities' actions (not ported) -> legacy. Cheap superset
    # first (city improvements of the viewer), the exact ab.city_grid_mask & explored test only where it exceeds 9.
    viewer = np.asarray(ta.scalars)[sel, 0]
    imp_s = tiles[sel, P["improvement"]]
    own_s = tiles[sel, P["owner"]]
    many = ((imp_s == 1) & (own_s == viewer[:, None])).sum(axis=1) > 9
    if many.any():
        w = np.flatnonzero(many)
        rul = tiles[sel[w], P["ruling_city"]]
        exp = tiles[sel[w], P["explored"]]
        city = (exp == 1) & (imp_s[w] == 1) & (own_s[w] > 0) & ((rul < 0) | (rul == np.arange(NT))) & \
            (own_s[w] == viewer[w, None])
        ok[w[city.sum(axis=1) > 9]] = False
    if tb.village_gate:
        # the village rules act when the viewer owns fewer than 2 (translated) cities: ab.city_grid_mask & explored
        # & owned by the viewer, the same test as above (hiding beyond 9 cities never changes "fewer than 2")
        # ... and only when a visible uncaptured village exists: the wrapper's forced captures, forced moves and
        # progress moves all need a position in `_get_visible_uncaptured_village_positions` (translated terrain
        # OUR_VILLAGE = ab's explored & city improvement & not city_grid_mask, minus tiles with a city), so a slot
        # without any explored village tile gets the rules-off list and an empty queue. Superset: every village tile.
        rul = tiles[sel, P["ruling_city"]]
        exp = tiles[sel, P["explored"]]
        grid_city = (imp_s == 1) & (own_s > 0) & ((rul < 0) | (rul == np.arange(NT)))
        city = (exp == 1) & grid_city & (own_s == viewer[:, None])
        village = ((exp == 1) & (imp_s == 1) & ~grid_city).any(axis=1)
        ok &= (city.sum(axis=1) >= 2) | ~village
    if tb.backtrack_gate:
        if turns_ended is None:
            ok[:] = False
        else:
            te = np.array([int(turns_ended[int(s_)]) for s_ in sel], np.int64)
            ok &= (te != 1) & (te != 2)

    moves_off = np.asarray(ta.moves_off)
    idx, orow, local = _slot_rows(moves_off, sel)
    mv = np.asarray(ta.moves)[idx].astype(np.int64)
    k, s, t, o = mv[:, 0], mv[:, 1], mv[:, 2], mv[:, 3]

    kk = np.where((k >= 0) & (k < KIND_MAX), k, 0)   # kind 0 is not an engine kind: SKIP row in the table
    oo = np.where((o >= 0) & (o < OPT_MAX), o, OPT_MAX)
    sg, tg = s >= 0, t >= 0
    c = np.where(tg, t, s)            # translate's (tx, ty): target, else source
    d = np.where(sg, s, t)            # Train's city: source, else target
    s0, c0, d0, t0 = np.maximum(s, 0), np.maximum(c, 0), np.maximum(d, 0), np.maximum(t, 0)
    fl = tiles.reshape(-1)
    pb = np.full(len(orow), int(sel[0]) * NP_ * NT, np.int64) if g == 1 else (sel * (NP_ * NT))[orow]
    rul_base = pb + P["ruling_city"] * NT
    rul_c = fl[rul_base + c0]
    rul_t = fl[rul_base + t0]
    bits = sg.astype(np.int64) | (tg << 1) | ((c >= 0) << 2) | ((rul_c >= 0) << 3) | ((rul_t >= 0) << 4) | \
        ((d >= 0) << 5)
    ko = kk * (OPT_MAX + 1) + oo
    fam = np.where(tb.cond_ok.reshape(-1)[tb.ko_cond64.reshape(-1)[ko] + bits], tb.ko_fam64.reshape(-1)[ko], SKIP)
    fam[(k < 0) | (k >= KIND_MAX)] = SKIP

    # CONVERT: an attack by the mind bender; CAPTURE_VILLAGE: the captured tile is not a city (ab.is_city)
    att = fam == F["ATTACK"]
    if att.any():
        uk = fl[pb + P["unit_kind"] * NT + s0]
        fam[att & (uk == tb.mind_bender)] = F["CONVERT"]
    cap = fam == F["CAPTURE_CITY"]
    if cap.any():
        imp_c = fl[pb + P["improvement"] * NT + c0]
        own_c = fl[pb + P["owner"] * NT + c0]
        is_city = (imp_c == 1) & (own_c > 0) & ((rul_c < 0) | (rul_c == c))
        fam[cap & ~is_city] = F["CAPTURE_VILLAGE"]

    li = tb.fam_base[fam] + tb.mS[fam] * s0 + tb.mC[fam] * c0 + tb.mD[fam] * d0 + \
        tb.fam_mo[fam] * np.minimum(oo, OPT_MAX - 1)
    gid = tb.lut[li]

    kept = gid >= 0
    bad = gid == NO_ID
    if tb.spec.rg_filter:
        bad |= (gid != DROPPED) & (fam == tb.rg_family)
    if bad.any():
        ok[orow[bad]] = False
    kept &= gid < tb.spec.action_n
    ki = np.flatnonzero(kept)
    kr, kg, kl = orow[ki], gid[ki], local[ki]
    if g > 1:
        order = np.argsort((kr << 32) + kg)   # keys are unique unless a duplicate id (then the slot is not ok)
        kr = kr[order]
    else:
        order = np.argsort(kg)
    kg, kl = kg[order], kl[order]
    if len(kg) > 1:
        dup = (kr[1:] == kr[:-1]) & (kg[1:] == kg[:-1])
        if dup.any():
            ok[kr[1:][dup]] = False
    n = np.bincount(kr, minlength=g)
    ok &= n <= tb.spec.max_legal
    if not ok.all():
        keep = ok[kr]
        kr, kg, kl = kr[keep], kg[keep], kl[keep]
        n = np.where(ok, n, 0)
    offsets = np.zeros(g + 1, np.int64)
    np.cumsum(n, out=offsets[1:])
    type_idx = tb.type_of[kg]
    return K.LegalCSR(offsets=offsets, gid=kg, type_idx=type_idx, raw_row=kl.astype(np.int32), ok=ok)


# --- the legacy reference (per slot, the env's own code) ------------------------------------------------------------

def turn_from_tick(ta, i: int, names: dict, size: Optional[int] = None) -> SimpleNamespace:
    """The mover's turn of slot i, as EngineGame.turn() builds it (size: default from the tile axis)."""
    if size is None:
        size = int(round(float(np.shape(ta.tiles)[-1]) ** 0.5))
    a, b = int(ta.moves_off[i]), int(ta.moves_off[i + 1])
    return SimpleNamespace(game=f"slot{i}", seat=int(ta.scalars[i][0]), size=int(size), tiles=np.asarray(ta.tiles[i]),
                           scalars=np.asarray(ta.scalars[i]), players=np.asarray(ta.players[i]),
                           tech=np.asarray(ta.tech[i]), moves=np.asarray(ta.moves[a:b]),
                           previews=np.asarray(ta.previews[a:b]), names=names)


def legacy_mapping(encoder, translation, turns_ended: int):
    """(ids int32[n] ascending, id_to_raw dict) exactly as WrapperEncoder.encode computes them (its mapping half,
    without the features and the observation vector); raises where encode raises."""
    from pol_env.Tribes.py import polybots_fast_encoder as fast_encoder
    from pol_env.Tribes.py.polybots_env import legal_slot_tensors

    obs, legal = translation.obs, translation.legal
    w = encoder.wrapper
    w._turn_count = int(turns_ended)
    w._controlled_tribe_id = 0
    fast = fast_encoder.fast_encoder_enabled() and fast_encoder.wrapper_supported(w)
    mapping = None
    if fast:
        try:
            board = fast_encoder.Board(w, obs)
            mapping = fast_encoder.legal_mapping(w, legal, obs, board)
        except Exception:
            mapping = None
    if mapping is not None:
        id_to_raw, queued = mapping
        w._queued_village_capture_unit_ids = set(queued)
    else:
        _mask, id_to_raw, _diag = w._build_action_mask_and_mapping(legal, obs=obs)
    ids, valid = legal_slot_tensors(id_to_raw, int(w.action_space.n), int(w._max_legal_actions))
    n = int(valid.sum())
    return np.asarray(ids[:n], np.int32), {int(k): int(v) for k, v in dict(id_to_raw).items()}


def legacy_legal_one(encoder, turn, turns_ended: int, type_starts: np.ndarray):
    """(gid int32[n], type_idx int16[n], raw_row int32[n]) of one turn through the legacy code."""
    from tools import arena_bot as ab

    tr = ab.translate(turn, int(turns_ended))
    ids, i2r = legacy_mapping(encoder, tr, turns_ended)
    raw = np.array([tr.arena_index[i2r[int(g)]] for g in ids], np.int32)
    ti = (np.searchsorted(type_starts, ids.astype(np.int64), side="right") - 1).astype(np.int16)
    return ids, ti, raw


def legacy_legal(ta, sel, encoder, names: dict, turns_ended=None, type_starts=None) -> K.LegalCSR:
    """legal_from_moves through the legacy code, one slot at a time (ok is all True; legacy errors propagate)."""
    sel = np.asarray(sel, dtype=np.int64).reshape(-1)
    if type_starts is None:
        from py_rl.cleanrl.cleanrl.action_types import action_type_table

        type_starts = np.array([s for _, s, _ in action_type_table(encoder.wrapper._catalog)], np.int64)
    parts = []
    for j, i in enumerate(sel):
        te = 0 if turns_ended is None else int(np.asarray(turns_ended)[i])
        parts.append(legacy_legal_one(encoder, turn_from_tick(ta, int(i), names), te, type_starts))
    return _csr_from_parts(parts, np.ones(len(sel), bool))


def _csr_from_parts(parts, ok) -> K.LegalCSR:
    off = np.zeros(len(parts) + 1, np.int64)
    for j, p in enumerate(parts):
        off[j + 1] = off[j] + len(p[0])
    cat = (lambda j, dt: np.concatenate([p[j] for p in parts]).astype(dt) if parts else np.zeros(0, dt))
    return K.LegalCSR(off, cat(0, np.int32), cat(1, np.int16), cat(2, np.int32), np.asarray(ok, bool))


# --- kernels under the section 3.3 contract -------------------------------------------------------------------------

PARTS_KEY = "legal_parts"


def _tables_from_ctx(ctx, cached: Optional[CatalogTables]) -> CatalogTables:
    ex = getattr(ctx, "extras", None) or {}
    if "catalog_tables" in ex:
        return ex["catalog_tables"]
    spec = ex.get("catalog_spec")
    if spec is None and "encoder" in ex:
        spec = CatalogSpec.from_wrapper(ex["encoder"].wrapper)
    if spec is None and cached is not None:
        return cached
    return tables_for(spec, ex.get("engine_names"))


class VecCatalog:
    """`catalog` / `vec`: legal_from_moves on the tick's arrays. Reads ctx.tick (TickArrays) and, optionally,
    ctx.extras["catalog_tables" | "catalog_spec" | "encoder" | "engine_names"]; appends (sel, LegalCSR) to
    out.extras["legal_parts"]."""
    name = "catalog"
    impl = "vec"

    def __init__(self, tables: Optional[CatalogTables] = None):
        self.tables = tables

    def __call__(self, ctx, sel, out) -> np.ndarray:
        tb = _tables_from_ctx(ctx, self.tables)
        sel = np.asarray(sel, dtype=np.int64)
        csr = legal_from_moves(ctx.tick, sel, tb, (getattr(ctx, "extras", None) or {}).get("turns_ended"))
        out.extras.setdefault(PARTS_KEY, []).append((sel, csr))
        return csr.ok.copy()


class LegacyCatalog:
    """`catalog` / `legacy`: the env's own translate + wrapper mapping per slot. Needs ctx.extras["encoder"] (a
    WrapperEncoder with the learner's settings) and the engine names (ctx.extras["engine_names"] or the installed
    engine's); turns ended per slot from ctx.extras["turns_ended"] (only the wrapper's backtrack rule reads it)."""
    name = "catalog"
    impl = "legacy"

    def __call__(self, ctx, sel, out) -> np.ndarray:
        ex = ctx.extras
        names = ex.get("engine_names")
        if names is None:
            import engine_fast as ef

            from pol_env.Tribes.py.polybots_env import engine_names

            names = engine_names(ef)
        sel = np.asarray(sel, dtype=np.int64)
        csr = legacy_legal(ctx.tick, sel, ex["encoder"], names, ex.get("turns_ended"))
        out.extras.setdefault(PARTS_KEY, []).append((sel, csr))
        return np.ones(len(sel), bool)


def assemble_legal(out, sel) -> K.LegalCSR:
    """One LegalCSR for `sel` (in output-row order) from the parts the catalog kernels appended; per slot the last
    part where it is ok wins. Raises if a slot has no ok part."""
    sel = np.asarray(sel, dtype=np.int64)
    rows = out.rows(sel)
    g = len(sel)
    parts = out.extras.get(PARTS_KEY, [])
    if len(parts) == 1 and parts[0][1].ok.all() and np.array_equal(parts[0][0], sel) and \
            (g < 2 or (np.diff(rows) > 0).all()):
        return parts[0][1]               # the common case: one vec call, every slot ok, rows in order
    src = np.full(g, -1, np.int64)      # part index per output row position
    pos = np.full(g, -1, np.int64)      # index of the slot inside that part
    where = {int(r): j for j, r in enumerate(rows)}
    for pi, (psel, csr) in enumerate(parts):
        prow = out.rows(psel)
        for q in np.flatnonzero(csr.ok):
            j = where.get(int(prow[q]))
            if j is not None:
                src[j], pos[j] = pi, q
    if (src < 0).any():
        raise RuntimeError(f"assemble_legal: no ok legal list for slots {sel[src < 0].tolist()}")
    order = np.argsort(rows, kind="stable")
    pieces = []
    for j in order:
        csr = parts[src[j]][1]
        a, b = int(csr.offsets[pos[j]]), int(csr.offsets[pos[j] + 1])
        pieces.append((csr.gid[a:b], csr.type_idx[a:b], csr.raw_row[a:b]))
    return _csr_from_parts(pieces, np.ones(g, bool))


def run_catalog(kset, ctx, sel, out) -> K.LegalCSR:
    """Run the chosen catalog kernel through the dispatcher (legacy fallback for not-ok slots), assemble the list
    and store it as ctx.legal. The result is in output-row order (`out.rows(sel)` sorted)."""
    out.extras[PARTS_KEY] = []
    kset.run("catalog", ctx, sel, out)
    legal = assemble_legal(out, sel)
    ctx.legal = legal
    return legal


K.register("catalog", "vec", VecCatalog)
if not K.registered("catalog", "legacy"):
    K.register("catalog", "legacy", LegacyCatalog)
