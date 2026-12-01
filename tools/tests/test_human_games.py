"""Tests for tools/human_games: the server-blob reader, turn numbering and winners.

The synthetic tests build tiny blobs byte by byte in the server's layout and always run. The sample tests read two
real games from a local checkout of Kenzim/polytopia-matches and skip unless ``POLYAI_HUMAN_GAMES`` points at its
``games`` folder (the game data is never committed).
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest

from tools.human_games.binfmt import read_blob, read_rules_version
from tools.human_games.games import parse_blobs, parse_game


class W:
    def __init__(self):
        self.b = bytearray()

    def put(self, fmt, *v):
        self.b += struct.pack("<" + fmt, *v)
        return self

    def string(self, s: str):
        data = s.encode()
        n = len(data)
        while True:
            c = n & 0x7F
            n >>= 7
            self.b.append(c | (0x80 if n else 0))
            if not n:
                break
        self.b += data
        return self

    def wc(self, x, y):
        return self.put("ii", x, y)


def _state(w: W, version, turn, status, tiles, players):
    """tiles: list of (owner, capital_of, is_city, unit_owner or None); players: list of (id, tribe, auto_play)."""
    w.put("i", version).put("H", 0).put("I", turn).put("B", 0).put("I", 0).put("B", status).put("i", 7)
    w.put("i", 0).put("i", 0).put("B", 1).put("4B", 0, 0, 0, 0).put("H", 0).put("B", 4).put("B", 4)
    w.string("test").put("i", 11).put("H", 0).put("H", 0).put("H", 0).put("i", 1).put("H", 0).put("B", 1)
    w.put("i", 0).put("3f", 0, 0, 0).put("4B", 0, 0, 0, 0)
    if version >= 0x56:
        w.put("i", 0)
    if version >= 122:
        w.string("")
    w.put("HH", len(tiles), 1)
    for x, (owner, cap, city, unit_owner) in enumerate(tiles):
        w.wc(x, 0).put("H", 3).put("h", 0).put("h", 0).put("B", owner).put("B", cap).wc(x, 0)
        w.put("B", 1).put("H", 6)  # a fruit resource
        w.put("B", 1 if city else 0)
        if city:
            w.put("H", 1).put("8H", 1, 0, 0, 0, 1, 0, 1, 0).put("B", 0).put("B", 1).string("City").put("B", 0)
            w.put("H", 0).put("H", 0)
        w.put("B", 1 if unit_owner is not None else 0)
        if unit_owner is not None:
            w.put("I", 100 + x).put("B", unit_owner).put("H", 2).put("I", 0).put("I", 0).wc(x, 0).wc(x, 0)
            w.put("H", 10).put("H", 0).put("H", 0).put("3B", 0, 0, 0).put("H", 0).put("B", 0).put("H", 0)
            w.put("h", 0).put("B", 0)
            if version > 0x56:
                w.put("h", 0)
        w.put("B", 0).put("B", 0).put("B", 0).put("i", 0).put("B", 0)
    w.put("H", len(players))
    for pid, tribe, auto in players:
        w.put("B", pid).string("name").string("account").put("B", int(auto)).wc(0, 0).put("H", tribe).put("B", 1)
        w.put("i", 0).put("i", 5).put("I", 100).put("I", 0).put("H", 1)
        w.put("H", 1).put("H", 0)  # tech: basic
        w.put("H", 0).put("H", 0)  # known players, tasks
        w.put("I", 0).put("I", 0).put("I", 0).put("i", 0).put("B", 0).put("H", 0).put("H", 0).put("H", 0)
        w.put("B", 0).put("I", 0).put("i", -1).put("i", -1).put("H", 0)
        if version >= 0x5D:
            w.put("i", -1)
        if version >= 0x79:
            w.put("B", 0)


def _blob(version, turn, status, tiles, players, commands=None, trailing=b""):
    w = W().put("i", version)
    _state(w, version, turn, status, tiles, players)
    if commands is not None:
        w.put("H", 0).put("H", len(commands))
        for c in commands:
            w.b += c
        w.put("H", 0).put("B", 0).put("i", 0)
    return bytes(w.b) + trailing


def cmd(kind, player, *fields):
    return struct.pack("<HB", kind, player) + b"".join(fields)


def wc(x, y):
    return struct.pack("<ii", x, y)


PLAYERS = [(1, 4, False), (2, 7, False), (255, 1, True)]
INIT_TILES = [(1, 1, True, 1), (2, 2, True, 2)]


def _game(final_tiles, commands, final_turn, version=124, trailing=b""):
    init = _blob(version, 0, 2, INIT_TILES, PLAYERS)
    cur = _blob(version, final_turn, 4, final_tiles, PLAYERS, commands, trailing)
    return parse_blobs("synthetic", init, cur)


def test_rules_version_and_exact_parse():
    init = _blob(124, 0, 2, INIT_TILES, PLAYERS)
    assert read_rules_version(init) == 124
    b = read_blob(init, with_commands=False)
    assert b.exact and b.state.width == 2 and b.state.height == 1
    assert [p.tribe_name for p in b.state.players] == ["bardur", "imperius", "nature"]
    assert [u.owner for u in b.state.units] == [1, 2]
    assert b.state.tile_resource == [6, 6]


def test_turns_and_capital_win():
    commands = [
        cmd(20, 1),                                        # start match
        cmd(6, 1, wc(0, 0), wc(1, 0), struct.pack("<I", 100)),  # move
        cmd(15, 1), cmd(15, 2), cmd(15, 255),              # everyone ends turn 0
        cmd(7, 1, struct.pack("<I", 100), wc(1, 0)),       # capture in turn 1
        cmd(22, 1),                                        # end match
    ]
    g = _game([(1, 1, True, 1), (1, 2, True, 1)], commands, final_turn=1)
    assert g.ok, g.error
    assert g.seats == [1, 2] and g.tribes == ["bardur", "imperius"] and g.human == [True, True]
    assert [c.turn for c in g.commands] == [0, 0, 0, 0, 0, 1, 1]
    assert [c.name for c in g.commands][-2:] == ["Capture", "EndMatch"]
    assert g.commands[1].unit == 100 and g.commands[1].b == (1, 0)
    assert (g.winner, g.win_reason) == (1, "capitals")
    assert g.n_decisions == {1: 3, 2: 1}  # StartMatch and EndMatch are not decisions


def test_resignation_win_and_kick():
    commands = [cmd(20, 1), cmd(15, 1), cmd(15, 2), cmd(15, 255), cmd(35, 2, struct.pack("<BBB", 2, 0, 1)),
                cmd(22, 2)]
    g = _game(INIT_TILES, commands, final_turn=1, version=122)
    assert g.ok, g.error
    assert (g.winner, g.win_reason) == (1, "resignation")
    assert g.resigned == [2] and g.kicked == [2]


def test_turn_mismatch_and_trailing_bytes_are_rejected():
    commands = [cmd(20, 1), cmd(15, 1), cmd(22, 1)]
    g = _game(INIT_TILES, commands, final_turn=5)
    assert not g.ok and g.error.startswith("turns")
    g = _game(INIT_TILES, commands, final_turn=0, trailing=b"\x00")
    assert not g.ok and "bytes left" in g.error


def test_unknown_command_is_a_parse_error():
    g = _game(INIT_TILES, [cmd(99, 1)], final_turn=0)
    assert not g.ok and "unknown command type 99" in g.error


GAMES = os.environ.get("POLYAI_HUMAN_GAMES")
needs_data = pytest.mark.skipif(not GAMES or not Path(GAMES).is_dir(),
                                reason="set POLYAI_HUMAN_GAMES to a polytopia-matches games/ folder")


def _dir(game_id):
    return Path(GAMES) / game_id[:2] / game_id


@needs_data
def test_sample_kicked_game():
    g = parse_game(_dir("002ca0f9-679c-4102-f7d4-08df17375100"))
    assert g.ok, g.error
    assert (g.version, g.width, g.turns, g.n_commands) == (123, 14, 2, 12)
    assert g.tribes == ["luxidoor", "xinxi"] and g.human == [True, True]
    assert (g.winner, g.win_reason, g.kicked) == (1, "resignation", [2])
    assert [c.name for c in g.commands[-2:]] == ["Resign", "EndMatch"]


@needs_data
def test_sample_11x11_capital_game():
    g = parse_game(_dir("8249e4b3-1a97-497c-6f90-08df3a9c96ca"))
    assert g.ok, g.error
    assert (g.version, g.width, g.height, g.map_preset, g.turns) == (124, 11, 11, 1, 7)
    assert g.tribes == ["vengir", "vengir"]
    assert (g.winner, g.win_reason) == (2, "capitals")
    assert g.n_commands == 64 and g.commands[-1].name == "EndMatch"
    assert max(c.turn for c in g.commands) == 7
