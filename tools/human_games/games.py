"""One finished human game: tribes, map size, turns, winner and the command list with each command's player and turn.

Everything comes from the two server blobs alone (no rules file, no engine):

* Seats are the players other than Nature (id 255). A seat is human if ``init.bin`` does not mark it ``auto_play``
  (the final state marks a seat ``auto_play`` once it resigns or is kicked, so the final state cannot tell).
* Turns start at the initial state's ``current_turn`` (0) and a player's turn number goes up with each of its own
  ``EndTurn`` commands. Nature ends its turn last in every round. The last command's turn equals the final state's
  ``current_turn``; :func:`parse_game` checks that.
* The winner, in order of evidence: one seat owns every capital tile (Might's win condition, ``capitals``); every
  other seat has lost all its cities (``elimination``); every other seat resigned or was kicked (``resignation``).
  Otherwise the game has no winner (``none``). Points never decide it.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .binfmt import (
    END_MATCH,
    END_TURN,
    IMPROVEMENT_CITY,
    NATURE,
    RESIGN,
    START_MATCH,
    TRIBE_NAMES,
    Command,
    FormatError,
    read_blob,
    read_rules_version,
)

# Commands a player chooses (everything but the bookkeeping ones).
NON_DECISIONS = {START_MATCH, END_MATCH, RESIGN}


@dataclass
class GameCommand:
    index: int
    turn: int
    player: int
    kind: int
    name: str
    a: tuple
    b: tuple
    unit: int
    n: int
    flag: bool


@dataclass
class Game:
    id: str
    version: int
    ok: bool
    error: str = ""
    width: int = 0
    height: int = 0
    base_game_mode: int = 0  # 4 Might, 3 Glory, 2 Domination, 1 Perfection
    map_preset: int = 0  # 1 Dryland, 2 Lakes, 3 Continents, 4 Archipelago, 5 Water world, 6 Pangea
    win_by_capital: bool = False
    turn_limit: int = 0
    status: str = ""
    seats: List[int] = field(default_factory=list)
    tribes: List[str] = field(default_factory=list)
    human: List[bool] = field(default_factory=list)
    turns: int = 0
    winner: Optional[int] = None
    win_reason: str = "none"
    resigned: List[int] = field(default_factory=list)
    kicked: List[int] = field(default_factory=list)
    n_commands: int = 0
    n_decisions: Dict[int, int] = field(default_factory=dict)
    commands: List[GameCommand] = field(default_factory=list, repr=False)

    @property
    def is_1v1(self) -> bool:
        return len(self.seats) == 2

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("commands")
        d["winner_tribe"] = self.tribes[self.seats.index(self.winner)] if self.winner in self.seats else None
        d["n_decisions"] = {str(k): v for k, v in self.n_decisions.items()}
        return d


def _assign_turns(cmds: List[Command], start_turn: int) -> List[GameCommand]:
    ended: Counter = Counter()
    out = []
    for i, c in enumerate(cmds):
        out.append(GameCommand(i, start_turn + ended[c.player], c.player, c.kind, c.name, c.a, c.b, c.unit, c.n,
                               c.flag))
        if c.kind == END_TURN:
            ended[c.player] += 1
    return out


def _winner(state, seats: List[int], resigned: List[int]):
    capitals = [o for cap, o in zip(state.tile_capital_of, state.tile_owner) if cap]
    if capitals and len(set(capitals)) == 1 and capitals[0] in seats:
        return capitals[0], "capitals"
    with_city = {o for o, imp in zip(state.tile_owner, state.tile_improvement) if imp == IMPROVEMENT_CITY}
    alive = [s for s in seats if s in with_city]
    if len(alive) == 1:
        return alive[0], "elimination"
    standing = [s for s in seats if s not in resigned]
    if len(standing) == 1:
        return standing[0], "resignation"
    return None, "none"


def parse_blobs(game_id: str, init: bytes, cur: bytes) -> Game:
    version = read_rules_version(cur)
    try:
        ib = read_blob(init, with_commands=False)
        cb = read_blob(cur, with_commands=True)
    except FormatError as e:
        return Game(game_id, version, ok=False, error=f"parse: {e}")
    if not cb.exact:
        return Game(game_id, version, ok=False, error=f"parse: {cb.size - cb.consumed} bytes left after the stack")
    s, s0 = cb.state, ib.state
    seats = [p.id for p in s0.players if p.id != NATURE]
    init_auto = {p.id: p.auto_play for p in s0.players}
    tribe = {p.id: p.tribe for p in s.players}
    cmds = _assign_turns(cb.commands, s0.current_turn)
    resigned, kicked = [], []
    for c in cmds:
        if c.kind == RESIGN and c.n in seats and c.n not in resigned:
            resigned.append(c.n)
            if c.flag:
                kicked.append(c.n)
    winner, reason = _winner(s, seats, resigned)
    g = Game(
        game_id, version, ok=True, width=s.width, height=s.height, base_game_mode=s.base_game_mode,
        map_preset=s.map_preset, win_by_capital=s.win_by_capital, turn_limit=s.turn_limit, status=s.status,
        seats=seats,
        tribes=[TRIBE_NAMES.get(tribe[p], f"tribe{tribe[p]}") for p in seats],
        human=[not init_auto[p] for p in seats], turns=s.current_turn, winner=winner, win_reason=reason,
        resigned=resigned, kicked=kicked, n_commands=len(cmds),
        n_decisions={p: sum(1 for c in cmds if c.player == p and c.kind not in NON_DECISIONS) for p in seats},
        commands=cmds,
    )
    last_turn = max((c.turn for c in cmds), default=s0.current_turn)
    if last_turn != s.current_turn:
        g.ok, g.error = False, f"turns: last command in turn {last_turn}, final state says {s.current_turn}"
    return g


def parse_game(game_dir: Path) -> Game:
    game_dir = Path(game_dir)
    return parse_blobs(game_dir.name, (game_dir / "init.bin").read_bytes(), (game_dir / "cur.bin").read_bytes())


def iter_game_dirs(root: Path):
    """``games/<2 chars>/<id>/`` directories under the matches repository's ``games`` folder, sorted by id."""
    root = Path(root)
    return sorted((d for d in root.glob("*/*") if (d / "cur.bin").exists()), key=lambda d: d.name)


def commands_jsonl(game: Game) -> str:
    return "\n".join(json.dumps(asdict(c)) for c in game.commands)
