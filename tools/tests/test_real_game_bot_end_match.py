"""After the opponent resigns, the backend keeps a game open until the winner sends EndMatch (as the app does on
the victory screen): until then the rating does not change and the replay cannot be watched. The bot writes the
command itself, since a finished slot offers no legal moves."""
import struct
from types import SimpleNamespace

import pytest


def test_end_match_command_has_the_wire_layout_of_engine_commands():
    rgb = pytest.importorskip("tools.real_game_bot")
    pe = pytest.importorskip("pol_env.Tribes.py.polybots_env")
    ef = pe.import_engine()
    if not hasattr(ef.Batch, "command"):
        pytest.skip("engine_fast without Batch.command")
    # The layout check: EndTurn, which also carries no fields, written by the engine itself.
    batch = pe.make_batch(ef, rgb.BOARD_SIZE)
    game = pe.EngineGame(batch, ef)
    game.reset(seed=3, tribes=(pe.TRIBE_OUMAJI, pe.TRIBE_BARDUR))
    i = pe.end_turn_index(game.turn())
    assert pe.move_kind(game.turn(), i) == "EndTurn"
    kinds = [None] * i + ["EndTurn"]
    end_turn = bytes(batch.command(0, kinds.index("EndTurn")))
    version, kind, player = struct.unpack("<iHB", end_turn)
    assert len(end_turn) == 7 and version == int(ef.RULES) and kind == 15
    assert rgb.end_match_command(int(ef.RULES), player) == struct.pack("<iHB", int(ef.RULES), 22, player)


def _bot(rgb, pe, status, winner, seat=2, dry_run=False, phase=3, mover=2):
    bot = rgb.RealGameBot.__new__(rgb.RealGameBot)
    bot._phase = lambda: (phase, mover)
    bot.game = SimpleNamespace(status=status, winner=lambda: winner)
    bot.seat_id, bot.commands, bot.dry_run = seat, 41, dry_run
    bot.claimed, bot.log_path, bot.ef = set(), None, SimpleNamespace(RULES=124)
    bot.said = []
    bot.say = bot.said.append
    bot.tag = lambda gid: f"[{gid}]"
    bot.record = lambda *a, **k: None
    return bot


def test_claim_win_sends_end_match_only_for_a_win():
    rgb = pytest.importorskip("tools.real_game_bot")
    pe = pytest.importorskip("pol_env.Tribes.py.polybots_env")
    won = _bot(rgb, pe, pe.STATUS_ENDED, winner=2)
    assert won.claim_win("g") == (struct.pack("<iHB", 124, 22, 2), 41)
    assert len(won.said) == 1 and "EndMatch" in won.said[0]
    won.claim_win("g")
    assert len(won.said) == 1  # said once; the client's journal keeps the command from being sent twice
    assert _bot(rgb, pe, pe.STATUS_ENDED, winner=1).claim_win("g") is None      # a loss: the winner ends it
    assert _bot(rgb, pe, pe.STATUS_EMPTY, winner=0).claim_win("g") is None      # the opponent's turn
    assert _bot(rgb, pe, pe.STATUS_TRUNCATED, winner=0).claim_win("g") is None  # no winner
    dry = _bot(rgb, pe, pe.STATUS_ENDED, winner=2, dry_run=True)
    assert dry.claim_win("g") is None and "dry run" in dry.said[0]


def test_claim_win_only_in_the_final_turn_and_only_as_the_mover():
    rgb = pytest.importorskip("tools.real_game_bot")
    pe = pytest.importorskip("pol_env.Tribes.py.polybots_env")
    assert _bot(rgb, pe, pe.STATUS_ENDED, winner=2, phase=4).claim_win("g") is None     # already ended: never twice
    assert _bot(rgb, pe, pe.STATUS_ENDED, winner=2, phase=None).claim_win("g") is None  # state unreadable
    theirs = _bot(rgb, pe, pe.STATUS_ENDED, winner=2, mover=1)
    assert theirs.claim_win("g") is None and "opponent is to move" in theirs.said[0]
    theirs.claim_win("g")
    assert len(theirs.said) == 1
