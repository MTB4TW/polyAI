"""Legal-action features, 47 base + 4 attack-outcome columns, as array code (batched-pipeline plan, M5d).

`legal_base(ta, legal, out, sel=None) -> ok` computes, for every row of a `LegalCSR` (many slots at once), the
first 51 legal-feature columns the legacy env gives that row: the Tribes wrapper's
`_build_legal_action_features_padded` (or its bit-exact twin `polybots_fast_encoder.legal_features`) on the
observation and legal-action dicts of `tools/arena_bot.translate`, then `_append_attack_outcome_features`. The 110
polybots_extra columns belong to the pbx kernels.

What the legacy chain reduces to on a polybots translation (each step is checked by the tests):

- Observation-independent columns (0, 12-35; `_static_legal_action_feature_entry`) depend only on the action's
  catalog type (`TRAIN/WARRIOR`, `BUILD/FARM`, ...): a [types, 47] table is built once by running the wrapper's own
  method on a translate-shaped action of each type. Column 42 (star cost / 50) comes from the engine move's price
  for the families that carry one (SPAWN, RESEARCH_TECH, BUILD_ROAD, BURN_FOREST, RESOURCE_GATHERING, BUILD).
- MOVE columns 1-11: fog is `explored != 1`; the 3x3 / 5x5 fog counts are `fog @ BOX1/BOX2` (tables.py); a
  mountain is an explored raw mountain that is not a city or village tile; the unit type is the obs key of the
  source unit (WARRIOR for kinds translate does not know), -1 when the source is not a visible unit. Column 8
  (`is_immediate_backtrack`) is always 0: `_unit_previous_tiles` is only written by the Java wrapper's `step`,
  which the polybots env never calls. Villages are explored city improvements that are not cities and whose tile
  is not attributed to a known city; their distance is the minimum of the Manhattan table. City bounds are the
  Chebyshev-1 squares (translate gives every city bound 1) of the viewer's cities. The capital is the first
  viewer city in x-major order whose `capital_of` is its owner, else (-1, -1) (translate's capitalID -1 makes
  `_get_capital_position` return that).
- Economy columns 36-41: the action's city (SPAWN: its city tile; LEVEL_UP: the reward's city tile; BUILD /
  RESOURCE_GATHERING / BURN_FOREST / DESTROY: the ruling city of the target) has a city record iff that tile is an
  explored city; population (0 for another tribe's city), need = max(1, level) + 1; the population and production
  deltas per type come from the wrapper's own methods (table).
- Coordinates 43-46 follow `_extract_action_coordinates` per family, divided by 10.
- Attack columns 47-50: `arena_bot.attack_outcome` with `battle()` on its None path (the env's Batch never
  requests the `defence` output; spec.ENGINE_OUTPUTS): a hidden number is the target's (kill) or the attacker's
  (retaliation kill) health.

Dtype path: integers first, float64 for every division and clip (the same operations as the Python floats of
`_legal_action_feature_row`), one cast to float32 per value at the end, as legacy's `np.asarray(rows, float32)`.

`ok` is False for a slot (the dispatcher's legacy kernel redoes it) where this code does not reproduce legacy:
- the viewer owns more than 9 visible cities (translate hides some cities and their actions);
- an explored owned tile, or a row's city, has a ruling-city index off the board (legacy raises or reads off the
  board);
- a row whose catalog type translate never produces, whose engine move does not match its type, or whose move row
  is outside the slot's moves;
- the tick carries a `defence` output (battle() would leave its None path).
None of these occurred on the traces or in the fuzz (docs/batched-pipeline/m5d-legal-features.md).

Importing this module registers `legal_features` = vec (and a per-slot legacy kernel when no other module
registered one). Nothing on the default path imports it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from pol_env.Tribes.py.batched import kernels as K
from pol_env.Tribes.py.batched import spec
from pol_env.Tribes.py.batched.kernels import tables as TB

NAME = "legal_features"
NT = spec.NT
N_BASE = spec.LEGAL_BASE.stop                    # 47
N_COLS = spec.LEGAL_ATTACK.stop                  # 51
COLS = slice(0, N_COLS)
MAX_OWNED_CITIES = 9

TILE_PLANES = ("explored", "terrain", "climate", "resource", "improvement", "improvement_level", "owner",
               "capital_of", "ruling_city", "road", "route", "effects", "ruin_hint", "unit_kind", "unit_owner",
               "unit_health", "unit_veteran", "unit_effects", "unit_passenger", "unit_moved", "unit_attacked",
               "unit_kills", "unit_home", "city_population", "city_connected", "city_progress", "city_wall",
               "city_parks", "city_super_units")
MOVE_FIELDS = ("kind", "source", "target", "option", "opponent", "price")
PREVIEW_FIELDS = ("present", "damage_dealt", "damage_taken", "flags")
_P = {n: i for i, n in enumerate(TILE_PLANES)}
_READ = ("explored", "terrain", "improvement", "improvement_level", "owner", "capital_of", "ruling_city", "unit_kind",
         "unit_health", "city_population")
READ_PLANES = np.array([_P[n] for n in _READ], dtype=np.int64)
R_EXPL, R_TERR, R_IMP, R_LVL, R_OWN, R_CAP, R_RUL, R_KIND, R_HP, R_POP = range(len(_READ))

# --- the families of translate's legal actions (by catalog type) ---------------------------------------------------
FAMILIES = ("END_TURN", "MOVE", "CAPTURE", "SPAWN", "RESOURCE_GATHERING", "BUILD", "RESEARCH_TECH", "LEVEL_UP",
            "EXAMINE", "ATTACK", "RECOVER", "BREAK_PEACE", "BUILD_ROAD", "DISBAND", "BURN_FOREST", "DESTROY",
            "MAKE_VETERAN", "HEAL_OTHERS", "CONVERT")
F = {n: i for i, n in enumerate(FAMILIES)}
UNSUPPORTED = len(FAMILIES)
# engine kind of each family (a row whose move has another kind is not ok)
FAMILY_KIND = {"END_TURN": "EndTurn", "MOVE": "Move", "CAPTURE": "Capture", "SPAWN": "Train",
               "RESOURCE_GATHERING": "Build", "BUILD": "Build", "RESEARCH_TECH": "Research", "LEVEL_UP": "CityReward",
               "EXAMINE": "ExamineRuins", "ATTACK": "Attack", "RECOVER": "Recover", "BREAK_PEACE": "BreakPeace",
               "BUILD_ROAD": "Build", "DISBAND": "Disband", "BURN_FOREST": "Build", "DESTROY": "Destroy",
               "MAKE_VETERAN": "Promote", "HEAL_OTHERS": "HealOthers", "CONVERT": "Attack"}
# families whose action carries the move's price as star_cost (translate_moves)
PRICED = ("SPAWN", "RESEARCH_TECH", "BUILD_ROAD", "BURN_FOREST", "RESOURCE_GATHERING", "BUILD")
# tile operands: s = source, t = target, c = target else source, d = source else target, r = ruling city of t,
# q = ruling city of c, - = none
CITY_OF = {"SPAWN": "d", "LEVEL_UP": "c", "RESOURCE_GATHERING": "r", "BUILD": "r", "BURN_FOREST": "q", "DESTROY": "q"}
COORDS_OF = {"MOVE": ("s", "t"), "ATTACK": ("s", "t"), "CAPTURE": ("s", "c"), "RECOVER": ("s", "s"),
             "EXAMINE": ("s", "s"), "SPAWN": ("d", "d"), "LEVEL_UP": ("c", "c"), "RESOURCE_GATHERING": ("r", "t"),
             "BUILD": ("r", "t")}
# which operands must be on the board for the family (translate's branch conditions)
NEEDS = {"MOVE": "st", "ATTACK": "st", "CONVERT": "st", "CAPTURE": "s", "RECOVER": "s", "EXAMINE": "s",
         "DISBAND": "s", "HEAL_OTHERS": "s", "MAKE_VETERAN": "s", "SPAWN": "d", "LEVEL_UP": "c",
         "RESOURCE_GATHERING": "t", "BUILD": "t", "BUILD_ROAD": "t", "BURN_FOREST": "c", "DESTROY": "c"}

# the same, as arrays indexed by family (UNSUPPORTED last)
OP_NONE, OP_S, OP_T, OP_C, OP_D, OP_R, OP_Q = range(7)
_OPC = {"-": OP_NONE, "s": OP_S, "t": OP_T, "c": OP_C, "d": OP_D, "r": OP_R, "q": OP_Q}


def _fam_array(fn, dtype):
    return np.array([fn(n) for n in FAMILIES] + [fn(None)], dtype=dtype)


CITY_OP = _fam_array(lambda n: _OPC[CITY_OF.get(n, "-")], np.int64)
SRC_OP = _fam_array(lambda n: _OPC[COORDS_OF.get(n, ("-", "-"))[0]], np.int64)
TGT_OP = _fam_array(lambda n: _OPC[COORDS_OF.get(n, ("-", "-"))[1]], np.int64)
USES_RULING = _fam_array(lambda n: CITY_OF.get(n) in ("r", "q"), bool)
PRICED_F = _fam_array(lambda n: n in PRICED, bool)
NEED_S, NEED_T, NEED_C, NEED_D = (_fam_array(lambda n, o=o: o in NEEDS.get(n, ""), bool) for o in "stcd")

_UID, _VID, _CID = 1000 + 2 * 11 + 1, 1000 + 4 * 11 + 3, 1 + 2 * 11 + 1


def _family_of(type_name: str) -> Tuple[int, Optional[str]]:
    """(family, option name) of a catalog type name, UNSUPPORTED where translate never produces that type."""
    head, _, opt = type_name.partition("/")
    if head == "TRAIN":
        return F["SPAWN"], opt
    if head == "CAPTURE":
        return (F["CAPTURE"], opt) if opt in ("CITY", "VILLAGE") else (UNSUPPORTED, None)
    if head == "BREAK_PEACE":
        return (F["BREAK_PEACE"], None) if opt == "T1" else (UNSUPPORTED, None)
    if head in ("RESOURCE_GATHERING", "BUILD", "RESEARCH_TECH", "LEVEL_UP"):
        return F[head], opt
    if head in F and not opt:
        return F[head], None
    return UNSUPPORTED, None


def synth_action(type_name: str) -> Optional[dict]:
    """A legal-action dict of this catalog type in translate_moves' format (dummy tiles; the observation-independent
    columns do not depend on them), or None for a type translate never produces."""
    fam, opt = _family_of(type_name)
    if fam == UNSUPPORTED:
        return None
    name = FAMILIES[fam]
    sx, sy, tx, ty, uid, vid, cid = 1, 2, 3, 4, _UID, _VID, _CID
    city = {"city_id": cid, "city_x": sx, "city_y": sy, "city_tile": sx * 11 + sy, "src_x": sx, "src_y": sy}
    a = {
        "END_TURN": lambda: {"type": "END_TURN", "repr": "END_TURN by tribe 0"},
        "MOVE": lambda: {"type": "MOVE", "repr": f"MOVE by unit {uid} to {tx} : {ty}", "unit_id": uid, "src_x": sx,
                         "src_y": sy, "dst_x": tx, "dst_y": ty, "target_x": tx, "target_y": ty},
        "CONVERT": lambda: {"type": "CONVERT", "repr": f"CONVERT by unit {uid} to unit {vid}", "unit_id": uid,
                            "target_unit_id": vid, "src_x": sx, "src_y": sy, "target_x": tx, "target_y": ty},
        "ATTACK": lambda: {"type": "ATTACK", "repr": f"ATTACK by unit {uid} to unit {vid}", "unit_id": uid,
                           "target_unit_id": vid, "src_x": sx, "src_y": sy, "dst_x": tx, "dst_y": ty,
                           "target_x": tx, "target_y": ty},
        "DISBAND": lambda: {"type": "DISBAND", "repr": f"DISBAND of unit {uid}", "unit_id": uid, "src_x": sx,
                            "src_y": sy, "target_x": sx, "target_y": sy},
        "HEAL_OTHERS": lambda: {"type": "HEAL_OTHERS", "repr": f"HEAL by unit {uid}", "unit_id": uid, "src_x": sx,
                                "src_y": sy, "target_x": sx, "target_y": sy},
        "BREAK_PEACE": lambda: {"type": "BREAK_PEACE", "repr": "BREAK_PEACE by tribe 0 toward tribe 1",
                                "tribe_id": 0, "target_tribe_id": 1},
        "BUILD_ROAD": lambda: {"type": "BUILD_ROAD", "repr": f"BUILD_ROAD by tribe 0 at location {tx} : {ty}",
                               "star_cost": 0, "src_x": tx, "src_y": ty, "target_x": tx, "target_y": ty},
        "BURN_FOREST": lambda: {"type": "BURN_FOREST", "repr": f"BURN_FOREST by city {cid} at {tx} : {ty}",
                                "star_cost": 0, "target_x": tx, "target_y": ty, "target_tile": tx * 11 + ty, **city},
        "DESTROY": lambda: {"type": "DESTROY", "repr": f"DESTROY by city {cid} at {tx} : {ty}", "star_cost": 0,
                            "target_x": tx, "target_y": ty, "target_tile": tx * 11 + ty, **city},
        "CAPTURE": lambda: {"type": "CAPTURE",
                            "repr": f"CAPTURE by unit {uid} of target {opt}: {cid if opt == 'CITY' else -1}",
                            "unit_id": uid, "capture_type": opt, "target_city_id": cid if opt == "CITY" else -1,
                            "src_x": sx, "src_y": sy, "target_x": tx, "target_y": ty, "target_city_tile": tx * 11 + ty},
        "SPAWN": lambda: {"type": "SPAWN", "repr": f"SPAWN by city {cid} : {opt}", "unit_type": opt, "star_cost": 0,
                          "target_x": sx, "target_y": sy, **city},
        "RESEARCH_TECH": lambda: {"type": "RESEARCH_TECH", "repr": f"RESEARCH_TECH by tribe 0 : {opt}", "tribe_id": 0,
                                  "tech_type": opt, "star_cost": 0},
        "RECOVER": lambda: {"type": "RECOVER", "repr": f"RECOVER by unit {uid}", "unit_id": uid, "src_x": sx,
                            "src_y": sy, "target_x": sx, "target_y": sy},
        "MAKE_VETERAN": lambda: {"type": "MAKE_VETERAN", "repr": f"MAKE_VETERAN by unit {uid}", "unit_id": uid,
                                 "src_x": sx, "src_y": sy, "target_x": sx, "target_y": sy},
        "EXAMINE": lambda: {"type": "EXAMINE", "repr": f"EXAMINE by unit {uid} of ruins.", "unit_id": uid,
                            "src_x": sx, "src_y": sy, "target_x": sx, "target_y": sy},
        "LEVEL_UP": lambda: {"type": "LEVEL_UP", "repr": f"LEVEL_UP by city {cid} with bonus {opt}",
                             "levelup_choice": opt, "target_x": sx, "target_y": sy, "target_tile": sx * 11 + sy, **city},
        "RESOURCE_GATHERING": lambda: {"type": "RESOURCE_GATHERING",
                                       "repr": f"RESOURCE_GATHERED by city {cid} : {opt}", "resource_type": opt,
                                       "star_cost": 0, "target_x": tx, "target_y": ty, "target_tile": tx * 11 + ty,
                                       **city},
        "BUILD": lambda: {"type": "BUILD", "repr": f"BUILD by city {cid} at {tx} : {ty} : {opt}", "building_type": opt,
                          "star_cost": 0, "target_x": tx, "target_y": ty, "target_tile": tx * 11 + ty, **city},
    }[name]()
    a.setdefault("star_cost", 0)
    a["schema_version"] = 1
    a["idx"] = 0
    return a


def table_wrapper(catalog, rules_version: str):
    """A JVM-free TribesGymWrapper carrying only what the per-type table reads (the catalog's vocabularies, the rules
    version); every method used is the wrapper's own."""
    from pol_env.Tribes.py.register_env import TribesGymWrapper

    w = TribesGymWrapper.__new__(TribesGymWrapper)
    w.__dict__.update(_catalog=catalog, RULES_VERSION=str(rules_version))
    return w


# --- tables -------------------------------------------------------------------------------------------------------

@dataclass
class LegalFeatureTables:
    spec: object                 # catalog.CatalogSpec
    rules_version: str
    type_names: Tuple[str, ...]
    type_starts: np.ndarray      # int64[T]
    type_of: np.ndarray          # int16[action_n] gid -> type index
    fam_of_type: np.ndarray      # int64[T] family (UNSUPPORTED: translate never gives this type)
    static: np.ndarray           # float64[T, 47] observation-independent columns (column 42 is 0)
    static32: np.ndarray         # the same, cast to float32 (legacy casts each of these values once, the same way)
    pop_delta: np.ndarray        # float64[T] _expected_population_delta_from_action
    spt_delta: np.ndarray        # float64[T] _expected_immediate_spt_delta_from_action
    kind_ok: np.ndarray          # bool[UNSUPPORTED+1, KIND_MAX] the engine kind matches the family
    unit_key: np.ndarray         # int64[256] arena unit kind -> obs unit type key

    @classmethod
    def build(cls, cat_spec, names: dict, rules_version: Optional[str] = None) -> "LegalFeatureTables":
        from py_rl.cleanrl.cleanrl.action_types import action_type_table
        from tools import arena_bot as ab

        check_names(names)
        if rules_version is None:
            from pol_env.Tribes.py import environment_contract as ec

            rules_version = ec.resolve_rules_version()
        cat = cat_spec.catalog()
        rows = action_type_table(cat)
        type_names = tuple(str(n) for n, _, _ in rows)
        starts = np.array([s for _, s, _ in rows], np.int64)
        n = int(cat_spec.action_n)
        type_of = (np.searchsorted(starts, np.arange(n), side="right") - 1).astype(np.int16)
        w = table_wrapper(cat, rules_version)
        T = len(type_names)
        fam = np.full(T, UNSUPPORTED, np.int64)
        static = np.zeros((T, N_BASE), np.float64)
        popd = np.zeros(T, np.float64)
        sptd = np.zeros(T, np.float64)
        for i, tn in enumerate(type_names):
            a = synth_action(tn)
            if a is None:
                continue
            fam[i] = _family_of(tn)[0]
            _a_type, row = w._static_legal_action_feature_entry(int(starts[i]), a)
            row = list(row)
            if len(row) != N_BASE or row[42] != 0.0:
                raise RuntimeError(f"static row of {tn}: {len(row)} columns, star cost column {row[42]}")
            static[i] = row
            popd[i] = float(int(w._expected_population_delta_from_action(a)))
            sptd[i] = float(w._expected_immediate_spt_delta_from_action(a))
        kinds = {str(k): int(v) for k, v in names["kinds"].items()}
        kmax = max(kinds.values()) + 1
        kind_ok = np.zeros((UNSUPPORTED + 1, kmax), bool)
        for fname, kname in FAMILY_KIND.items():
            if kname in kinds:
                kind_ok[F[fname], kinds[kname]] = True
        unit_key = np.full(256, ab.OUR_UNIT_KEYS["WARRIOR"], np.int64)
        for k, nm in ab.UNIT_TO_OURS.items():
            unit_key[int(k)] = ab.OUR_UNIT_KEYS[nm]
        return cls(spec=cat_spec, rules_version=str(rules_version), type_names=type_names, type_starts=starts,
                   type_of=type_of, fam_of_type=fam, static=static, static32=static.astype(np.float32), pop_delta=popd, spt_delta=sptd, kind_ok=kind_ok,
                   unit_key=unit_key)


def check_names(names: dict) -> None:
    for key, want in (("tile_planes", TILE_PLANES), ("move_fields", MOVE_FIELDS),
                      ("preview_fields", PREVIEW_FIELDS)):
        got = tuple(str(n) for n in names[key])
        if got != want:
            raise ValueError(f"legal_features: engine {key} {got} differ from the kernel's {want}")


_TABLES: Dict[tuple, LegalFeatureTables] = {}


def default_names() -> dict:
    import engine_fast as ef

    from pol_env.Tribes.py.polybots_env import engine_names

    return engine_names(ef)


def tables_for(cat_spec=None, names: Optional[dict] = None, rules_version: Optional[str] = None) -> LegalFeatureTables:
    """Cached tables; defaults: CatalogSpec.from_env(), the installed engine's names, the rules version of the
    environment (environment_contract.resolve_rules_version)."""
    from pol_env.Tribes.py.batched.kernels import catalog as C

    if cat_spec is None:
        cat_spec = C.CatalogSpec.from_env()
    if names is None:
        names = default_names()
    if rules_version is None:
        from pol_env.Tribes.py import environment_contract as ec

        rules_version = ec.resolve_rules_version()
    key = (cat_spec, str(rules_version), tuple(names["tile_planes"]),
           tuple(sorted((str(k), int(v)) for k, v in names["kinds"].items())))
    t = _TABLES.get(key)
    if t is None:
        t = _TABLES[key] = LegalFeatureTables.build(cat_spec, names, rules_version)
    return t


# --- the array code -----------------------------------------------------------------------------------------------

def _clip(v, lo, hi):
    return np.minimum(np.maximum(v, lo), hi)


def compute(ta, sel: np.ndarray, offsets: np.ndarray, gid: np.ndarray, raw_row: np.ndarray,
            tb: LegalFeatureTables) -> Tuple[np.ndarray, np.ndarray]:
    """(feats float32[R, 51], ok bool[g]) for the legal rows of slots `sel` (row j's rows are
    `offsets[j]:offsets[j+1]`; `raw_row` is the row's index among its slot's engine moves). Rows of slots that are
    not ok hold unspecified values."""
    sel = np.asarray(sel, np.int64).reshape(-1)
    offsets = np.asarray(offsets, np.int64)
    g = len(sel)
    R = int(offsets[-1]) if g else 0
    out = np.zeros((R, N_COLS), np.float32)
    ok = np.ones(g, bool)
    if g == 0:
        return out, ok
    if getattr(ta, "defence", None) is not None:
        ok[:] = False                      # battle() would leave its None path
        return out, ok
    tiles = np.asarray(ta.tiles)
    # the board side (CHANGELOG 184): coordinates are x / (side - 1) and move distances / side, as the wrapper divides
    # by its own board; the move tables (tables.py) are 11x11, so any other side is refused here and its slots take the
    # legacy path (batched/wiring.py: an any-size slot of another size is never wired to the vec kernels)
    side = int(round(float(tiles.shape[-1]) ** 0.5))
    if side * side != tiles.shape[-1] or tiles.shape[-1] != NT:
        raise ValueError(f"legal_features: board of {tiles.shape[-1]} tiles; this kernel's tables are "
                         f"{spec.BOARD}x{spec.BOARD} (other sizes take the legacy path)")
    coord_scale = spec.Spec(side).coord_scale      # 10.0 at 11x11
    dist_norm = float(side)                        # 11.0 at 11x11
    Tp = tiles[sel[:, None], READ_PLANES[None, :]]                      # [g, 10, 121], the engine's int16
    viewer = np.asarray(ta.scalars)[sel, 0].astype(np.int64)
    idx = np.arange(NT, dtype=np.int64)

    expl = Tp[:, R_EXPL] == 1
    imp, own, rul = Tp[:, R_IMP], Tp[:, R_OWN], Tp[:, R_RUL]
    is_city_imp = imp == 1
    city = expl & is_city_imp & (own > 0) & ((rul < 0) | (rul == idx))            # translate's city records
    my_city = city & (own == viewer[:, None])
    ok &= my_city.sum(axis=1) <= MAX_OWNED_CITIES
    ruled = expl & (own > 0) & (rul >= 0)
    ok &= ~(ruled & (rul >= NT)).any(axis=1)
    rul_c = np.clip(rul, 0, NT - 1)
    attributed = ruled & np.take_along_axis(city, rul_c, axis=1)
    village = expl & is_city_imp & ~city & ~attributed
    has_village = village.any(axis=1)

    # rows
    counts = np.diff(offsets)
    j = np.repeat(np.arange(g, dtype=np.int64), counts)              # slot position of each row
    if R == 0:
        return out, ok
    moves_off = np.asarray(ta.moves_off, np.int64)
    nmov = moves_off[sel + 1] - moves_off[sel]
    rr = np.asarray(raw_row, np.int64)
    bad = (rr < 0) | (rr >= nmov[j])
    gi = moves_off[sel][j] + np.where(bad, 0, rr)
    gi = np.minimum(gi, max(len(ta.moves) - 1, 0))
    mv = np.asarray(ta.moves)[gi].astype(np.int64)
    kind, s, t, price = mv[:, 0], mv[:, 1], mv[:, 2], np.maximum(mv[:, 5], 0)
    gidl = np.asarray(gid, np.int64)
    bad |= (gidl < 0) | (gidl >= len(tb.type_of))
    ti = tb.type_of[np.clip(gidl, 0, len(tb.type_of) - 1)].astype(np.int64)
    fam = tb.fam_of_type[ti]
    bad |= fam == UNSUPPORTED
    kk = np.clip(kind, 0, tb.kind_ok.shape[1] - 1)
    bad |= ~tb.kind_ok[fam, kk] | (kind < 0) | (kind >= tb.kind_ok.shape[1])
    bad |= (s >= NT) | (t >= NT)
    c = np.where(t >= 0, t, s)
    d = np.where(s >= 0, s, t)
    s0, t0, c0 = (np.clip(v, 0, NT - 1) for v in (s, t, c))
    bad |= (NEED_S[fam] & (s < 0)) | (NEED_T[fam] & (t < 0)) | (NEED_C[fam] & (c < 0)) | (NEED_D[fam] & (d < 0))

    def at(r, tile):                                                    # plane r of row's slot at tile (int64)
        return Tp[j, r, tile].astype(np.int64)

    # operands by code (OP_*): -1, s, t, c, d, ruling city of t, ruling city of c
    rul_t, rul_cc = at(R_RUL, t0), at(R_RUL, c0)
    opnd = np.stack([np.full(R, -1, np.int64), s, t, c, d, rul_t, rul_cc])
    ar = np.arange(R)
    # the action's city (city record when that tile is an explored city)
    ct = opnd[CITY_OP[fam], ar]
    bad |= USES_RULING[fam] & ((ct < 0) | (ct >= NT))
    ct0 = np.clip(ct, 0, NT - 1)
    has_ci = (ct >= 0) & city[j, ct0]
    if bad.any():
        ok[j[bad]] = False

    out[:, :N_BASE] = tb.static32[ti]
    out[:, 42] = (np.where(PRICED_F[fam], price, 0).astype(np.float64) / 50.0).astype(np.float32)

    # MOVE columns 1-11
    mvr = np.flatnonzero(fam == F["MOVE"])
    if len(mvr):
        jm = j[mvr]
        sm, dm = s0[mvr], t0[mvr]
        first = np.empty(len(jm), bool)
        first[0] = True
        np.not_equal(jm[1:], jm[:-1], out=first[1:])                    # j is sorted: rows of a slot are together
        slots_m = jm[first]
        pos = np.cumsum(first) - 1
        fog = ~expl[slots_m]
        r12 = TB.window_counts(fog, TB.BOX12)
        r1, r2 = r12[:, :NT], r12[:, NT:]
        adj = r1 - fog
        bounds = TB.window_counts(my_city[slots_m], TB.BOX1) > 0
        terr = Tp[jm, R_TERR, dm]
        mountain = expl[jm, dm] & (terr == 4) & ~is_city_imp[jm, dm]
        ukind = Tp[jm, R_KIND, sm].astype(np.int64)
        uvis = expl[jm, sm] & (ukind > 0)
        utype = np.where(uvis, tb.unit_key[np.clip(ukind, 0, 255)], -1)
        utype = np.where(uvis & ((ukind < 0) | (ukind > 255)), tb.unit_key[2], utype)
        revealed = np.where((utype == 10) | mountain, r2[pos, dm], r1[pos, dm])
        f1 = np.minimum(12.0, np.maximum(0.0, revealed.astype(np.float64))) / 12.0
        adj_after, adj_before = adj[pos, dm], adj[pos, sm]
        f2 = np.minimum(8.0, np.maximum(0.0, adj_after.astype(np.float64))) / 8.0
        f3 = _clip((adj_after - adj_before).astype(np.float64) / 8.0, -1.0, 1.0)
        hv = has_village[jm]
        f7 = np.zeros(len(mvr), np.float64)
        if hv.any():
            vs, vt = np.nonzero(village)                                # villages per slot, as a padded list
            nv = np.bincount(vs, minlength=g)
            vl = np.full((g, max(int(nv.max()), 1)), NT, np.int64)      # NT: a pad tile, far from everything
            vl[vs, np.arange(len(vs)) - (np.cumsum(nv) - nv)[vs]] = vt
            hr = np.flatnonzero(hv)
            lst = vl[jm[hr]]
            db = TB.MANH_PAD[sm[hr][:, None], lst].min(axis=1)
            da = TB.MANH_PAD[dm[hr][:, None], lst].min(axis=1)
            f7[hr] = _clip((db.astype(np.float64) - da.astype(np.float64)) / dist_norm, -1.0, 1.0)
        # capital: the first viewer city (x-major) that is its owner's capital, else (-1, -1)
        capm = (my_city[slots_m] & (Tp[slots_m, R_CAP] == own[slots_m]))[:, TB.OBS_ORDER]
        has_cap = capm.any(axis=1)
        cap_tile = TB.OBS_ORDER[capm.argmax(axis=1)]
        cx = np.where(has_cap, TB.TILE_X[cap_tile], -1)[pos]
        cy = np.where(has_cap, TB.TILE_Y[cap_tile], -1)[pos]
        before = np.abs(TB.TILE_X[sm] - cx) + np.abs(TB.TILE_Y[sm] - cy)
        after = np.abs(TB.TILE_X[dm] - cx) + np.abs(TB.TILE_Y[dm] - cy)
        f10 = _clip((after.astype(np.float64) - before.astype(np.float64)) / dist_norm, -1.0, 1.0)
        mf = np.empty((len(mvr), 11), np.float64)
        mf[:, 0], mf[:, 1], mf[:, 2], mf[:, 3] = f1, f2, f3, revealed == 0
        mf[:, 4], mf[:, 5], mf[:, 6] = hv & village[jm, dm], hv, f7
        mf[:, 7], mf[:, 8], mf[:, 9], mf[:, 10] = 0.0, bounds[pos, dm], f10, uvis & (utype == 0)
        out[mvr, 1:12] = mf.astype(np.float32)

    # economy columns 36-41
    pop_raw = np.maximum(at(R_POP, ct0), 0)
    pop = np.where(has_ci & (at(R_OWN, ct0) == viewer[j]), pop_raw, 0)
    need = np.maximum(1, at(R_LVL, ct0)) + 1
    progress = np.where(has_ci, _clip(pop.astype(np.float64) / np.maximum(1, need).astype(np.float64), 0.0, 1.0), 0.0)
    ready = has_ci & (pop >= need)
    popd = tb.pop_delta[ti]
    claim = fam == F["LEVEL_UP"]
    makes = has_ci & ~ready & ((pop + popd.astype(np.int64)) >= need) & ~claim
    ef = np.empty((R, 11), np.float64)
    ef[:, 0] = _clip(popd / 2.0, -1.0, 1.0)
    ef[:, 1] = _clip(tb.spt_delta[ti] / 5.0, -1.0, 1.0)
    ef[:, 2], ef[:, 3], ef[:, 4], ef[:, 5] = makes, claim, _clip(progress, 0.0, 1.0), ready
    # coordinates 43-46 (column 42, the star cost, is written above)
    has_xy = SRC_OP[fam] != OP_NONE
    src0 = np.clip(opnd[SRC_OP[fam], ar], 0, NT - 1)
    tgt0 = np.clip(opnd[TGT_OP[fam], ar], 0, NT - 1)
    ef[:, 6] = out[:, 42]
    ef[:, 7] = np.where(has_xy, TB.TILE_X[src0], 0).astype(np.float64) / coord_scale
    ef[:, 8] = np.where(has_xy, TB.TILE_Y[src0], 0).astype(np.float64) / coord_scale
    ef[:, 9] = np.where(has_xy, TB.TILE_X[tgt0], 0).astype(np.float64) / coord_scale
    ef[:, 10] = np.where(has_xy, TB.TILE_Y[tgt0], 0).astype(np.float64) / coord_scale
    out[:, 36:47] = ef.astype(np.float32)

    # attack outcome 47-50 (battle() None path)
    att = np.flatnonzero(fam == F["ATTACK"])
    if len(att):
        pv = np.asarray(ta.previews)[gi[att]].astype(np.int64)
        present = pv[:, 0] == 1
        flags = pv[:, 3]
        kills = (flags & 1) != 0
        ret = ((flags & 4) != 0) & ~kills
        ja = j[att]
        target_hp = Tp[ja, R_HP, t0[att]].astype(np.int64)
        attacker_hp = Tp[ja, R_HP, s0[att]].astype(np.int64)
        dealt = np.where(kills, target_hp, pv[:, 1])
        back = np.where(~ret, 0, np.where(pv[:, 2] >= 0, pv[:, 2], attacker_hp))
        dies = ret & ((flags & 2) != 0)
        af = np.empty((len(att), 4), np.float64)
        af[:, 0] = np.where(present, dealt.astype(np.float64) / 10.0, 0.0)
        af[:, 1] = np.where(present, back.astype(np.float64) / 10.0, 0.0)
        af[:, 2], af[:, 3] = present & kills, present & dies
        out[att, 47:51] = af.astype(np.float32)
    return out, ok


def legal_base(ta, legal: K.LegalCSR, out: np.ndarray, sel: Optional[np.ndarray] = None,
               tables: Optional[LegalFeatureTables] = None) -> np.ndarray:
    """Write the 51 base + attack legal-feature columns of every row of `legal` into `out[:, :51]` (float32 [R', >=51],
    one row per CSR row), for the rows of slots where the kernel is ok. Slot j of the CSR is slot `sel[j]` of `ta`
    (default: j). Returns ok bool[g] (also False where `legal.ok` is False)."""
    g = len(legal.offsets) - 1
    sel = np.arange(g, dtype=np.int64) if sel is None else np.asarray(sel, np.int64).reshape(-1)
    if len(sel) != g:
        raise ValueError("legal_base: sel and the LegalCSR differ in length")
    tb = tables if tables is not None else tables_for()
    feats, ok = compute(ta, sel, legal.offsets, legal.gid, legal.raw_row, tb)
    ok &= np.asarray(legal.ok, bool)
    if ok.all():
        out[:, COLS] = feats
    elif ok.any():
        keep = np.repeat(ok, np.diff(np.asarray(legal.offsets, np.int64)))
        out[keep, COLS] = feats[keep]
    return ok


# --- the legacy per-slot reference --------------------------------------------------------------------------------

def legacy_features(encoder, turn, turns_ended: int):
    """(ids int64[n] ascending, raw_row int32[n] (engine move row), feats float32[n, 51]) of one turn through the
    legacy code: translate + WrapperEncoder.encode (columns 0-50 of its legal features; the pbx columns need
    polybots_extra.attach and are not part of this component)."""
    from tools import arena_bot as ab

    tr = ab.translate(turn, int(turns_ended))
    if not tr.legal:
        return np.zeros(0, np.int64), np.zeros(0, np.int32), np.zeros((0, N_COLS), np.float32)
    enc = encoder.encode(tr.obs, tr.legal, int(turns_ended))
    n = int(np.asarray(enc.valid).sum())
    ids = np.asarray(enc.ids[:n], np.int64)
    raw = np.array([tr.arena_index[enc.id_to_raw[int(g)]] for g in ids], np.int32)
    return ids, raw, np.asarray(enc.feats, np.float32)[:n, COLS]


def _ctx_tables(ctx, cached):
    ex = getattr(ctx, "extras", None) or {}
    if "legal_feature_tables" in ex:
        return ex["legal_feature_tables"]
    if cached is not None:
        return cached
    from pol_env.Tribes.py.batched.kernels import catalog as C

    cat_spec = ex.get("catalog_spec")
    rules = None
    if cat_spec is None and "encoder" in ex:
        cat_spec = C.CatalogSpec.from_wrapper(ex["encoder"].wrapper)
        rules = getattr(ex["encoder"].wrapper, "RULES_VERSION", None)
    names = ex.get("engine_names") or ex.get("names")
    return tables_for(cat_spec, names, rules)


def _row_ranges(offsets: np.ndarray, rows: np.ndarray) -> np.ndarray:
    a, b = offsets[rows], offsets[rows + 1]
    n = b - a
    if len(rows) == 0 or n.sum() == 0:
        return np.zeros(0, np.int64)
    first = np.cumsum(n) - n
    rep = np.repeat(np.arange(len(rows)), n)
    return a[rep] + (np.arange(int(n.sum())) - first[rep])


class LegalFeaturesVec:
    """Kernel("legal_features", "vec"): out.feats[rows of ctx.legal for out.rows(sel), 0:51]. Reads ctx.tick
    (TickArrays: tiles, scalars, moves_off, moves, previews) and ctx.legal (the tick's LegalCSR, per output row);
    tables from ctx.extras["legal_feature_tables"], else built from ctx.extras["catalog_spec" | "encoder" |
    "engine_names"] or the environment."""
    name = NAME
    impl = "vec"

    def __init__(self, tables: Optional[LegalFeatureTables] = None):
        self.tables = tables

    def __call__(self, ctx, sel, out) -> np.ndarray:
        sel = np.asarray(sel, np.int64)
        tb = _ctx_tables(ctx, self.tables)
        if self.tables is None:
            self.tables = tb
        legal = ctx.legal
        if legal is None or out.feats is None:
            raise ValueError("legal_features: needs ctx.legal (run the catalog first) and out.feats")
        rows = out.rows(sel)
        off = np.asarray(legal.offsets, np.int64)
        ridx = _row_ranges(off, rows)
        sub_off = np.zeros(len(sel) + 1, np.int64)
        np.cumsum(off[rows + 1] - off[rows], out=sub_off[1:])
        feats, ok = compute(ctx.tick, sel, sub_off, np.asarray(legal.gid)[ridx], np.asarray(legal.raw_row)[ridx], tb)
        ok &= np.asarray(legal.ok, bool)[rows]
        keep = np.repeat(ok, np.diff(sub_off))
        out.feats[ridx[keep], COLS] = feats[keep]
        return ok


class LegalFeaturesLegacy:
    """Kernel("legal_features", "legacy") on translate + the wrapper encoder, per slot (ctx.extras["encoder"], a
    polybots_env.WrapperEncoder with the seat's settings; engine names from ctx.extras or the installed engine). The
    rows are matched to ctx.legal by global id; a CSR id the legacy list lacks raises. M2's kernels/legacy.py may
    register its own (copying the slot env's encoding); this one is registered only when none is."""
    name = NAME
    impl = "legacy"

    def __call__(self, ctx, sel, out) -> np.ndarray:
        from pol_env.Tribes.py.batched.kernels.catalog import turn_from_tick

        sel = np.asarray(sel, np.int64)
        ex = ctx.extras
        names = ex.get("engine_names") or ex.get("names") or default_names()
        te_all = ex.get("turns_ended")
        rows = out.rows(sel)
        off = np.asarray(ctx.legal.offsets, np.int64)
        for k, i in enumerate(sel.tolist()):
            te = 0 if te_all is None else int(np.asarray(te_all)[i])
            ids, _raw, feats = legacy_features(ex["encoder"], turn_from_tick(ctx.tick, i, names), te)
            a, b = int(off[rows[k]]), int(off[rows[k] + 1])
            want = np.asarray(ctx.legal.gid[a:b], np.int64)
            pos = np.searchsorted(ids, want)
            if len(want) and ((pos >= len(ids)).any() or (ids[np.minimum(pos, len(ids) - 1)] != want).any()):
                raise RuntimeError(f"legal_features legacy: slot {i}: CSR ids not in the legacy legal list")
            out.feats[a:b, COLS] = feats[pos]
        return np.ones(len(sel), bool)


def register() -> None:
    K.register(NAME, "vec", LegalFeaturesVec)
    if not K.registered(NAME, "legacy"):
        K.register(NAME, "legacy", LegalFeaturesLegacy)


register()
