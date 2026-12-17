"""binfmt: the pending engine-action queue, Stay (21) and the unobserved command kinds (32, 33, 37).

All fixtures are synthetic bytes built here (a 0x0 map, no players); none is copied from a real game state."""
import struct

import pytest

from tools.human_games import binfmt


def _string(s: str) -> bytes:
    b = s.encode()
    assert len(b) < 0x80
    return bytes([len(b)]) + b


def _state(version: int = 124) -> bytes:
    out = struct.pack("<iHIBIBiii", version, 3, 2, 1, 0, 2, 7, 30, 0)  # ... status 2, seed, turn limit, score limit
    out += struct.pack("<?????H", True, False, False, False, False, 0)
    out += struct.pack("<BB", 0, 0) + _string("synthetic") + struct.pack("<i", 0)
    out += struct.pack("<HHHiHBi", 0, 0, 0, 0, 0, 0, 0)
    out += struct.pack("<fff????", 0, 0, 0, False, False, False, False)
    out += struct.pack("<i", 0)  # version >= 0x56: empty list
    out += _string("")           # version >= 122: GUID
    out += struct.pack("<HH", 0, 0)  # 0x0 map
    out += struct.pack("<H", 0)      # no players
    return out


def _cmd(kind: int, player: int, payload: bytes = b"") -> bytes:
    return struct.pack("<HB", kind, player) + payload


def _wc(x: int, y: int) -> bytes:
    return struct.pack("<ii", x, y)


def _blob(commands, pending=(), version=124) -> bytes:
    body = struct.pack("<i", version) + _state(version) + struct.pack("<H", 0)  # no triggers
    body += struct.pack("<H", len(commands)) + b"".join(commands)
    body += struct.pack("<H", len(pending)) + b"".join(pending)
    return body + struct.pack("<?i", True, 12345)


def _path_action(player, frm, unit, to, path) -> bytes:
    payload = _wc(*frm) + struct.pack("<I", unit) + _wc(*to) + struct.pack("<I", len(path))
    payload += b"".join(_wc(*t) for t in path)
    return _cmd(30, player, payload)


def test_synthetic_blob_without_pending_reads_exactly():
    blob = binfmt.read_blob(_blob([_cmd(15, 1), _cmd(15, 2)]), True)
    assert blob.exact and [c.kind for c in blob.commands] == [15, 15] and blob.pending == []
    assert blob.state.current_turn == 2 and blob.state.width == 0


@pytest.mark.parametrize("kind,size", sorted(binfmt.PENDING_ACTION_SIZES.items()))
def test_each_fixed_size_pending_action_reads_exactly(kind, size):
    payload = bytes(range(1, size + 1))
    blob = binfmt.read_blob(_blob([_cmd(1, 2, struct.pack("<H", 5) + _wc(3, 4))], [_cmd(kind, 2, payload)]), True)
    assert blob.exact
    (a,) = blob.pending
    assert (a.kind, a.player, a.payload, a.path) == (kind, 2, payload, [])


def test_inferred_sizes_from_the_scout_report():
    sizes = binfmt.PENDING_ACTION_SIZES
    assert (sizes[27], sizes[44], sizes[45], sizes[62], sizes[85]) == (16, 4, 2, 2, 0)


def test_typical_build_queue_with_a_variable_path_action():
    path = [(4, 8), (3, 9), (2, 8), (1, 9)]
    pending = [
        _cmd(62, 2, struct.pack("<H", 1)), _cmd(85, 2),
        _cmd(27, 2, struct.pack("<ii", 5, 0) + _wc(4, 8)), _cmd(27, 2, struct.pack("<ii", 40, 0) + _wc(4, 8)),
        _cmd(62, 2, struct.pack("<H", 11)), _cmd(85, 2),
        _path_action(2, (13, 9), 0xDEADBEEF, (1, 9), path),
        _cmd(27, 2, bytes(16)), _cmd(44, 2, struct.pack("<i", 6)),
    ]
    data = _blob([_cmd(1, 2, struct.pack("<H", 5) + _wc(4, 8))], pending)
    blob = binfmt.read_blob(data, True)
    assert blob.exact and len(blob.pending) == 9
    walk = blob.pending[6]
    assert walk.kind == 30 and walk.path == path and len(walk.payload) == 24 + 8 * len(path)
    assert data[walk.offset:walk.offset + 3] == struct.pack("<HB", 30, 2)


def test_empty_path_action_is_24_bytes():
    blob = binfmt.read_blob(_blob([], [_path_action(1, (0, 0), 7, (0, 0), [])]), True)
    assert blob.exact and len(blob.pending[0].payload) == 24 and blob.pending[0].path == []


def test_unknown_pending_action_names_kind_and_offset():
    data = _blob([_cmd(15, 1)], [_cmd(85, 1), _cmd(99, 1, b"\0\0")])
    with pytest.raises(binfmt.FormatError, match=r"unknown pending action 99 at offset \d+") as e:
        binfmt.read_blob(data, True)
    offset = int(str(e.value).split("offset ")[1].split(":")[0])
    assert data[offset:offset + 2] == struct.pack("<H", 99)


def test_absurd_path_length_is_refused():
    bad = _cmd(30, 1, _wc(0, 0) + struct.pack("<I", 1) + _wc(0, 0) + struct.pack("<I", 10 ** 6))
    with pytest.raises(binfmt.FormatError, match="pending action 30"):
        binfmt.read_blob(_blob([], [bad]), True)


def test_stay_is_an_ai_hold_on_a_tile():
    blob = binfmt.read_blob(_blob([_cmd(15, 2), _cmd(binfmt.STAY, 3, _wc(5, 6)), _cmd(15, 3)]), True)
    stay = blob.commands[1]
    assert blob.exact and stay.name == "Stay" and stay.player == 3 and stay.a == (5, 6)
    assert len(_cmd(21, 3, _wc(5, 6))) == 11


@pytest.mark.parametrize("kind", sorted(binfmt.UNOBSERVED_COMMAND_KINDS))
def test_unobserved_command_kinds_are_refused_with_kind_and_offset(kind):
    assert kind in (32, 33, 37)
    data = _blob([_cmd(15, 1), _cmd(kind, 1, _wc(1, 1) + b"\0")])
    with pytest.raises(binfmt.UnobservedCommandError) as e:
        binfmt.read_blob(data, True)
    assert e.value.kind == kind and isinstance(e.value, binfmt.FormatError)
    assert data[e.value.offset:e.value.offset + 2] == struct.pack("<H", kind)
    assert f"unobserved command kind {kind} at offset {e.value.offset}" in str(e.value)


def test_check_script_counts_synthetic_states(tmp_path):
    from tools.human_games import check_bot_states
    (tmp_path / "states" / "g").mkdir(parents=True)
    (tmp_path / "unreadable").mkdir()
    (tmp_path / "states" / "g" / "a.bin").write_bytes(_blob([_cmd(15, 1)], [_cmd(85, 1)]))
    (tmp_path / "states" / "g" / "b.bin").write_bytes(_blob([_cmd(15, 1)]))
    (tmp_path / "unreadable" / "c").write_bytes(_blob([_cmd(33, 1, _wc(0, 0))]))
    r = check_bot_states.check(tmp_path)
    assert r["states"]["exact"] == 2 and r["states"]["with_pending_exact"] == 1
    assert r["unreadable"]["error"] == 1 and "unobserved command kind 33" in r["unreadable"]["errors"]
