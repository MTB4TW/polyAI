"""Reader for the game server's state blobs (``init.bin`` / ``cur.bin``) of finished Polytopia games.

Layout (ported from ``src/engine/load.rs`` and ``src/engine/replay.rs`` of Kenzim/polytopia-sim, MIT OR Apache-2.0):

    blob     = i32 version (little-endian) . GameState . [command stack]   # the stack only in cur.bin
    GameState = i32 version . header . GameSettings . Map(w*h tiles, each may hold one unit) . Players
    stack    = u16 n_triggers . trigger* . u16 n_commands . command* . u16 n_pending . pending* . [bool] . [i32]

``pending`` is the server's queue of engine *actions* still to resolve when the snapshot was taken mid-command (about
5% of the live bot's saved states). Actions use their own id enum, not the command ids; see :data:`PENDING_ACTION_SIZES`.

This is the same "game state as the backend returns it" that polybots-engine's ``load(slot, state, account)`` and
polybots-client's ``decide(game_id, state)`` take: a 4-byte little-endian rules version, then the serialised state.

Only the structure is read: no rules file (unit stats, tech tree) is needed. The upstream loader accepts versions
121 to 124; the version gates it carries for older fields are kept here, and :func:`parse_game` reports any blob that
does not parse to its exact end, so older versions are tried and checked instead of trusted.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

NATURE = 255

# Tribe ids as the game numbers them (rules data v28, game versions 120 to 124).
TRIBE_NAMES = {
    0: "none", 1: "nature", 2: "aimo", 3: "aquarion", 4: "bardur", 5: "elyrion", 6: "hoodrick", 7: "imperius",
    8: "kickoo", 9: "luxidoor", 10: "oumaji", 11: "quetzali", 12: "vengir", 13: "xinxi", 14: "yadakk",
    15: "zebasi", 16: "polaris", 17: "cymanti",
}

# Serialised command type ids (polytopia-sim ``command_from_raw``).
COMMAND_NAMES = {
    1: "Build", 2: "Attack", 3: "Recover", 4: "HealOthers", 5: "Train", 6: "Move", 7: "Capture", 8: "Research",
    9: "Destroy", 10: "Disband", 11: "CityReward", 13: "Promote", 14: "ExamineRuins", 15: "EndTurn",
    16: "Upgrade", 17: "FreezeArea", 18: "BreakIce", 20: "StartMatch", 21: "Stay", 22: "EndMatch",
    24: "Explode", 25: "Boost", 26: "Decompose", 27: "PeaceTreaty", 28: "PeaceResponse", 29: "BreakPeace",
    30: "EstablishEmbassy", 32: "Unknown32", 33: "Unknown33", 35: "Resign", 36: "Disembark", 37: "Unknown37",
    38: "Swarm", 39: "ClearTileEffect",
}
# Kind 21 (Stay) is the AI-only hold: in the live bot's saved states it is only ever issued by a computer (auto-play)
# seat, as the first command of its turn, on one of its own city tiles (a garrison choice). Humans and the bot never
# send it, and engine_fast's KINDS leaves it out. Its layout (u16 kind, u8 player, wc tile; 11 bytes) is verified.
STAY = 21
# Kinds 32, 33 and 37 never occur in any saved state we have, so their layouts are unknown. The parser refuses to
# guess and raises :class:`UnobservedCommandError` naming the kind and offset (log the raw bytes when it happens).
UNOBSERVED_COMMAND_KINDS = frozenset({32, 33, 37})
END_TURN, START_MATCH, END_MATCH, RESIGN = 15, 20, 22, 35

# Pending engine-action payload sizes in bytes (after the u16 action id and u8 player), fitted to the live bot's own
# saved states (docs/tribes-maps/scout/commands.md). Names are not known; the ids are carried raw.
#   27: i32, i32, wc (16)   44: 4   45: 2   62: u16 (2)   85: none
PENDING_ACTION_SIZES = {25: 8, 26: 20, 27: 16, 28: 16, 40: 8, 44: 4, 45: 2, 48: 4, 54: 8, 62: 2, 85: 0}
# Action 30 is variable: wc, u32, wc, u32 n, then n wc (24 + 8n bytes). The values look like a unit walk (from tile,
# unit id, to tile, path tiles ending at the destination). Fitted on our own states only; n is bounded below.
PENDING_ACTION_PATH = 30
_MAX_PENDING_PATH = 4096

IMPROVEMENT_CITY = 1

GAME_STATUS = {1: "Lobby", 3: "FinalTurn", 4: "Ended"}  # anything else: Started


class FormatError(ValueError):
    pass


class UnobservedCommandError(FormatError):
    """A command kind whose layout was never observed (32, 33, 37): the parser stops rather than guess."""

    def __init__(self, kind: int, offset: int):
        super().__init__(f"unobserved command kind {kind} at offset {offset}: layout unknown, not guessed")
        self.kind, self.offset = kind, offset


class Reader:
    def __init__(self, b: bytes, p: int = 0):
        self.b, self.p = b, p

    def take(self, n: int) -> bytes:
        if self.p + n > len(self.b):
            raise FormatError(f"read past end at {self.p}")
        s = self.b[self.p:self.p + n]
        self.p += n
        return s

    def _unpack(self, fmt: str, n: int):
        return struct.unpack(fmt, self.take(n))[0]

    def u8(self) -> int:
        return self._unpack("<B", 1)

    def bool(self) -> bool:
        return self.u8() != 0

    def u16(self) -> int:
        return self._unpack("<H", 2)

    def i16(self) -> int:
        return self._unpack("<h", 2)

    def i32(self) -> int:
        return self._unpack("<i", 4)

    def u32(self) -> int:
        return self._unpack("<I", 4)

    def f32(self) -> float:
        return self._unpack("<f", 4)

    def string(self) -> str:
        n, shift = 0, 0
        while True:
            c = self.u8()
            n |= (c & 0x7F) << shift
            shift += 7
            if not c & 0x80:
                break
        return self.take(n).decode("utf-8", "replace")

    def wc(self) -> Tuple[int, int]:
        return (self.i32(), self.i32())


@dataclass
class Unit:
    id: int
    owner: int
    type_idx: int
    xy: Tuple[int, int]
    health: int
    passenger: Optional["Unit"] = None


@dataclass
class Player:
    id: int
    tribe: int
    auto_play: bool  # True: the game's AI plays this seat
    start_tile: Tuple[int, int]
    currency: int
    score: int
    cities: int
    tech: List[int]
    kills: int
    casualties: int
    killer_id: int
    killed_turn: int
    resigned_at_command: int
    wiped_at_command: int
    resigned_turn: int
    account: str = ""  # the player's account id as the server writes it ("" for Nature and computer players)

    @property
    def tribe_name(self) -> str:
        return TRIBE_NAMES.get(self.tribe, f"tribe{self.tribe}")


@dataclass
class State:
    version: int
    current_command: int
    current_turn: int
    current_player_index: int
    status: str
    seed: int
    turn_limit: int
    win_by_capital: bool
    base_game_mode: int
    rules_game_mode: int
    map_size_setting: int
    map_preset: int
    width: int
    height: int
    players: List[Player]
    units: List[Unit]
    # Per tile, in the file's order: owner, capital_of, improvement kind, resource kind, terrain (0 = none).
    tile_owner: List[int] = field(repr=False, default_factory=list)
    tile_capital_of: List[int] = field(repr=False, default_factory=list)
    tile_improvement: List[int] = field(repr=False, default_factory=list)
    tile_resource: List[int] = field(repr=False, default_factory=list)
    tile_terrain: List[int] = field(repr=False, default_factory=list)
    status_code: int = -1  # the status byte as written (status names 1, 3 and 4; anything else reads as Started)


@dataclass
class Command:
    kind: int
    player: int
    a: Tuple[int, int] = (0, 0)
    b: Tuple[int, int] = (0, 0)
    unit: int = 0
    n: int = 0
    flag: bool = False

    @property
    def name(self) -> str:
        return COMMAND_NAMES.get(self.kind, f"kind{self.kind}")


def _read_unit(r: Reader, v: int) -> Unit:
    uid, owner, type_idx = r.u32(), r.u8(), r.u16()
    r.u32()  # follower
    r.u32()  # leader
    xy = r.wc()
    r.wc()  # home
    health = r.u16()
    r.u16(), r.u16()  # promotion, xp
    r.bool(), r.bool(), r.bool()  # moved, attacked, flipped
    r.u16()  # created turn
    passenger = _read_unit(r, v) if r.bool() else None
    for _ in range(r.u16()):
        r.u16()  # unit effect
    r.i16()  # birth climate
    r.u8()  # direction
    if v > 0x56:
        r.i16()  # skin
    return Unit(uid, owner, type_idx, xy, health, passenger)


def read_game_state(r: Reader) -> State:
    version = r.i32()
    current_command = r.u16()
    current_turn = r.u32()
    current_player_index = r.u8()
    r.u32()  # current unit id
    status_code = r.u8()
    status = GAME_STATUS.get(status_code, "Started")
    seed = r.i32()
    turn_limit = r.i32()
    r.i32()  # score limit
    win_by_capital = r.bool()
    r.bool(), r.bool(), r.bool(), r.bool()  # mirror, special tribes, extermination, tech sharing
    r.u16()  # player death condition
    base_game_mode, rules_game_mode = r.u8(), r.u8()
    r.string()  # name
    map_size_setting = r.i32()
    for _ in range(r.u16()):
        r.u16()
    for _ in range(r.u16()):
        r.u16()
    r.u16()  # difficulty
    r.i32()  # opponent count
    r.u16()  # game type
    map_preset = r.u8()
    r.i32()  # time limit
    for _ in range(3):
        r.f32()
    for _ in range(4):
        r.bool()
    if version >= 0x56:
        for _ in range(r.i32()):
            r.i16(), r.i16()
    if version >= 122:
        r.string()  # online game GUID
    w, h = r.u16(), r.u16()
    units: List[Unit] = []
    owners, capitals, imps, resources, terrains = [], [], [], [], []
    for _ in range(w * h):
        r.wc()
        terrain = r.u16()
        r.i16(), r.i16()  # climate, altitude
        owner, capital_of = r.u8(), r.u8()
        r.wc()  # ruling city
        resource = r.u16() if r.bool() else 0
        imp = 0
        if r.bool():
            imp = r.u16()
            for _ in range(8):
                r.u16()  # level, founded, xp, population, production, base score, border size, upgrade
            r.u8()  # connected to capital of
            if r.bool():
                r.string()  # city name
            r.u8()  # founder
            for _ in range(r.u16()):
                r.u16()  # rewards
            for _ in range(r.u16()):
                r.u16()  # improvement effects
        if r.bool():
            units.append(_read_unit(r, version))
        for _ in range(r.u8()):
            r.u8()  # explorers
        r.bool(), r.bool()  # road, route
        r.i32()  # skin
        for _ in range(r.u8()):
            r.i32()  # tile effects
        owners.append(owner)
        capitals.append(capital_of)
        imps.append(imp)
        resources.append(resource)
        terrains.append(terrain)
    players: List[Player] = []
    for _ in range(r.u16()):
        pid = r.u8()
        r.string()  # name (not kept)
        account = r.string()
        auto_play = r.bool()
        start_tile = r.wc()
        tribe = r.u16()
        r.bool()  # chosen
        r.i32()  # handicap
        currency = r.i32()
        score = r.u32()
        r.u32()  # end score
        cities = r.u16()
        tech = [r.u16() for _ in range(r.u16())]
        for _ in range(r.u16()):
            r.u8()  # known players
        for _ in range(r.u16()):
            kind = r.u16()
            r.bool(), r.bool()
            if kind in (1, 5, 7, 9):
                r.i32()
        kills, casualties = r.u32(), r.u32()
        r.u32()  # wipe outs
        r.i32()  # colour
        r.u8()  # tribe mix
        for _ in range(r.u16()):
            r.i16()  # built unique improvements
        for _ in range(r.u16()):
            r.u8(), r.u8(), r.i32(), r.u8(), r.i32(), r.i32(), r.i32()
            if version > 0x50:
                r.i32()
        for _ in range(r.u16()):
            r.u8(), r.u8()  # diplomacy messages
        killer_id = r.u8()
        killed_turn = r.u32()
        resigned_at = r.i32()
        wiped_at = r.i32()
        r.u16()  # skin
        resigned_turn = r.i32() if version >= 0x5D else -1
        if version >= 0x79:
            r.u8()  # climate
        players.append(Player(pid, tribe, auto_play, start_tile, currency, score, cities, tech, kills, casualties,
                              killer_id, killed_turn, resigned_at, wiped_at, resigned_turn, account))
    return State(version, current_command, current_turn, current_player_index, status, seed, turn_limit,
                 win_by_capital, base_game_mode, rules_game_mode, map_size_setting, map_preset, w, h, players,
                 units, owners, capitals, imps, resources, terrains, status_code)


def _read_command(r: Reader) -> Command:
    start = r.p
    kind = r.u16()
    if kind in UNOBSERVED_COMMAND_KINDS:
        raise UnobservedCommandError(kind, start)
    c = Command(kind, r.u8())
    if kind in (1, 5, 16, 39):
        c.n = r.u16()
        c.a = r.wc()
    elif kind == 2:
        c.unit, c.a, c.b = r.u32(), r.wc(), r.wc()
    elif kind in (3, 4, 9, 10, 13, 14, 17, 18, 21, 24, 25, 26, 36, 38):  # 21: Stay, the AI-only hold
        c.a = r.wc()
    elif kind == 6:
        c.a, c.b, c.unit = r.wc(), r.wc(), r.u32()
    elif kind == 7:
        c.unit, c.a = r.u32(), r.wc()
    elif kind == 8:
        c.n = r.u16()
    elif kind == 11:
        c.a = r.wc()
        c.n = r.u16()
    elif kind in (15, 20, 22):
        pass
    elif kind in (27, 29, 30):
        c.a = r.wc()
        c.n = r.u8()
    elif kind == 28:
        c.n, c.flag = r.u8(), r.bool()
    elif kind == 35:  # resign: resigning player, kicker, kicked flag
        c.n, c.unit, c.flag = r.u8(), r.u8(), r.bool()
    else:
        raise FormatError(f"unknown command type {kind} at {r.p}")
    return c


def read_commands(r: Reader) -> List[Command]:
    for _ in range(r.u16()):
        r.u8(), r.u16(), r.wc(), r.u8()  # pending command triggers
    return [_read_command(r) for _ in range(r.u16())]


@dataclass
class PendingAction:
    """One queued engine action. ``kind`` is the raw action id (not a command id); ``payload`` its raw bytes."""

    kind: int
    player: int
    payload: bytes = b""
    offset: int = 0  # byte offset of the entry in the blob
    path: List[Tuple[int, int]] = field(default_factory=list)  # action 30 only: the listed tiles


def _read_pending(r: Reader) -> PendingAction:
    start = r.p
    kind, player = r.u16(), r.u8()
    body = r.p
    path: List[Tuple[int, int]] = []
    if kind in PENDING_ACTION_SIZES:
        r.take(PENDING_ACTION_SIZES[kind])
    elif kind == PENDING_ACTION_PATH:
        r.wc(), r.u32(), r.wc()
        n = r.u32()
        if n > _MAX_PENDING_PATH:
            raise FormatError(f"pending action 30 at offset {start} lists {n} tiles")
        path = [r.wc() for _ in range(n)]
    else:
        raise FormatError(f"unknown pending action {kind} at offset {start}: payload size unknown, not guessed")
    return PendingAction(kind, player, r.b[body:r.p], start, path)


@dataclass
class Blob:
    header_version: int
    state: State
    commands: List[Command]
    consumed: int  # bytes read
    size: int
    pending: List[PendingAction] = field(default_factory=list)  # queued engine actions (snapshot taken mid-command)

    @property
    def exact(self) -> bool:
        return self.consumed == self.size


def read_blob(data: bytes, with_commands: bool) -> Blob:
    if len(data) < 8:
        raise FormatError("blob too short")
    header_version = struct.unpack_from("<i", data, 0)[0]
    r = Reader(data, 4)
    state = read_game_state(r)
    commands: List[Command] = []
    pending: List[PendingAction] = []
    if with_commands:
        commands = read_commands(r)
        pending = [_read_pending(r) for _ in range(r.u16())]
        if state.version > 0x61:
            r.bool()
        if state.version > 0x79:
            r.i32()
    return Blob(header_version, state, commands, r.p, len(data), pending)


def read_rules_version(data: bytes) -> int:
    """The 4-byte little-endian rules version every blob starts with."""
    return struct.unpack_from("<i", data, 0)[0]
