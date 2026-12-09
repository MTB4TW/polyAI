"""Games engine_fast cannot read: one made with another rules version (polybots-client refuses the states before the
bot sees them: 1ea8f79b, a529fde4 and cbcd6257 were lost on time) or with more players than the engine reads
(2c1553cd: the host added 4 computer players). The game list shows both, so the bot says why once per run, holds no
other game back for it, and does not load a state of too many players. A game of 3 or more players also stops being
readable after a resignation (polybots-engine: "resignation outcome beyond two players not implemented"): the bot says
once that it cannot go on, without a false GAME OVER. With --f3, a game of 3 or more players is played by the plain
policy. An invitation the bot will not join (another map size, a player on an older app: b5935eeb was made with its
players' lowest version; more players than the engine reads; a lobby without the bot's tribe) is declined once."""
import base64
import multiprocessing
import struct
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ZERO = "00000000-0000-0000-0000-000000000000"
BOT = "03dbe843-0405-40f0-9e8d-39fd9630706a"
HOST = "e00d7eac-c36d-48b8-a33b-3367195ea2bf"
GAME = "2c1553cd-1111-2222-3333-444455556666"
OTHER = "16bf0a89-1111-2222-3333-444455556666"
OTHER_USER = "7a7a7a7a-1111-2222-3333-444455556666"  # another invitee
LOBBY_BIG, LOBBY_OLD, LOBBY_OK, LOBBY_TRIBE = (f"{c * 8}-1111-2222-3333-444455556666" for c in "bdce")  # uuids
TOO_MANY = "6 players (4 computer players); the engine reads at most 4"


def _summary_data(version, players):
    """gameSummaryData as the game list sends it: the rules version, the game's name and settings, then each player's
    id and length-prefixed name (computer players and Nature have the all-zero id)."""
    raw = struct.pack("<i", version) + b"\xef\x00\x00\x00\x0eXipoian Jungle\x00\x00\x00\x00\x01\x01\x00\x0b\x00\x0b"
    for uid, name in players:
        raw += b"\x01$" + uid.encode() + bytes([len(name)]) + name.encode() + b"\x00\x0a"
    return base64.b64encode(raw).decode()


def _row(version=124, computers=0, host_app=124, ended=False, game=GAME, others=(), participators=True):
    players = ([(HOST, "host"), (BOT, "polyAI")] + list(others) + [(ZERO, f"AI {i}") for i in range(computers)]
               + [(ZERO, "Nature")])
    row = {"gameId": game, "dateEnded": "2026-12-06T09:00:00" if ended else None, "timeLimit": 1440,
           "gameSummaryData": _summary_data(version, players)}
    if participators:
        row["participators"] = [{"userId": HOST, "gameVersion": [{"platform": 3, "gameVersion": host_app}]},
                                {"userId": BOT, "gameVersion": [{"platform": 2, "gameVersion": 124}]}]
    return row


def _bot(rgb):
    bot = rgb.RealGameBot.__new__(rgb.RealGameBot)
    bot.account_id, bot.ef, bot.worker = BOT, SimpleNamespace(RULES=124), False
    bot.clock, bot.listed_owner, bot.turn_owner, bot.our_turn = {}, {}, {}, {}
    bot.rating, bot._summarised, bot.seen, bot.info = None, set(), set(), {}
    bot.unplayable, bot._invitations, bot.playing = {}, set(), None
    bot._declinable, bot.declined, bot.dry_run = [], set(), False
    bot._decline_tries, bot._waiting, bot._refused_states = {}, set(), set()
    bot.reported, bot._decide_failures = set(), {}
    bot._declined_at, bot._redeclines = {}, {}
    bot.said, bot.records = [], []
    bot.say = bot.said.append
    bot.record = lambda gid, event, **row: bot.records.append((gid, event, row))
    return bot


def test_games_the_engine_reads_are_playable():
    rgb = pytest.importorskip("tools.real_game_bot")
    assert rgb.unplayable_reasons(_row(), 124) == {}  # 2 players and Nature
    assert rgb.unplayable_reasons(_row(computers=1), 124) == {}  # 3 players, as eb38730a (being played)
    assert rgb.unplayable_reasons(_row(computers=2), 124) == {}  # 5 entries: as many as the engine reads


def test_more_players_than_the_engine_reads():
    rgb = pytest.importorskip("tools.real_game_bot")
    assert rgb.unplayable_reasons(_row(computers=4), 124) == {"players": TOO_MANY}  # 2c1553cd
    assert rgb.unplayable_reasons(_row(computers=3), 124) == {
        "players": "5 players (3 computer players); the engine reads at most 4"}


def test_a_player_count_the_participants_do_not_match_is_not_trusted():
    """Other ids in a changed layout must not make games unplayable: the entries with a user id must be as many as
    the participants."""
    rgb = pytest.importorskip("tools.real_game_bot")
    others = [(f"{i:08x}-1111-2222-3333-444455556666", f"x{i}") for i in range(4)]
    assert rgb.unplayable_reasons(_row(others=others), 124) == {}  # 7 entries, 6 with an id, 2 participants
    assert rgb.unplayable_reasons(_row(computers=4, participators=False), 124) == {}


def test_a_game_made_with_another_rules_version():
    rgb = pytest.importorskip("tools.real_game_bot")
    assert rgb.unplayable_reasons(_row(version=122, host_app=122), 124) == {
        "version": "made with game version 122; the engine reads 124"}  # cbcd6257
    assert rgb.unplayable_reasons(_row(version=125, host_app=125), 124) == {
        "version": "made with game version 125; the engine reads 124"}  # a newer app: the client refuses it too
    both = rgb.unplayable_reasons(_row(version=123, host_app=123, computers=4), 124)
    assert list(both) == ["version", "players"] and "123" in both["version"] and both["players"] == TOO_MANY


def test_a_version_no_participant_has_is_not_trusted():
    """A changed layout must not make every game unplayable: the version must be some participant's app version."""
    rgb = pytest.importorskip("tools.real_game_bot")
    assert rgb.unplayable_reasons(_row(version=122, host_app=124), 124) == {}
    assert rgb.unplayable_reasons(_row(version=0x7FFF0000, host_app=124), 124) == {}


def test_an_entry_without_summary_data_says_nothing():
    rgb = pytest.importorskip("tools.real_game_bot")
    for data in (None, "", "not base64!", base64.b64encode(b"\x7c").decode()):
        assert rgb.unplayable_reasons({**_row(), "gameSummaryData": data}, 124) == {}
    assert rgb.unplayable_reasons(None, 124) == {}


def test_summary_names_are_unchanged():
    rgb = pytest.importorskip("tools.real_game_bot")
    data = _row(computers=2)["gameSummaryData"]
    assert rgb.summary_names(data) == {HOST: "host", BOT: "polyAI", ZERO: "Nature"}  # the last zero-id name
    version, players = rgb.summary_players(data)
    assert version == 124 and len(players) == 5


def test_the_game_list_flags_an_unplayable_game_once_and_decide_refuses_it():
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    playable = _row(game=OTHER)
    bot.note_summaries([_row(computers=4), playable])
    bot.note_summaries([_row(computers=4), playable])  # every pass lists it again: said once
    said = [s for s in bot.said if "cannot play" in s]
    assert len(said) == 1 and said[0].startswith("[2c1553cd vs host]") and "4 computer players" in said[0]
    assert [r for r in bot.records if r[1] == "unplayable_game"] == [
        (GAME, "unplayable_game", {"reasons": {"players": TOO_MANY}})]
    with pytest.raises(ValueError, match="cannot play: 6 players"):
        bot.refuse(GAME)
    bot.refuse(OTHER)  # a playable game goes on to decide


def test_a_restarted_bot_flags_a_game_its_log_already_lists():
    """After a restart the log has the game's entry (_summarised), and the new run must still know the game."""
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    bot._summarised = {(GAME, False)}
    bot.note_summaries([_row(computers=4)])
    assert bot.unplayable == {GAME: {"players": TOO_MANY}}
    assert len([s for s in bot.said if "cannot play" in s]) == 1


def test_a_game_of_another_version_is_said_but_not_refused():
    """The client refuses its states first, so a state of it that reaches decide is on the engine's version: played."""
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    bot.note_summaries([_row(version=122, host_app=122)])
    assert GAME in bot.unplayable and any("made with game version 122" in s for s in bot.said)
    bot.refuse(GAME)


def test_an_ended_game_is_not_flagged():
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    bot.note_summaries([_row(version=122, host_app=122, ended=True)])
    assert bot.unplayable == {} and not any("cannot play" in s for s in bot.said)


@pytest.mark.parametrize("row", [{"computers": 4}, {"version": 122, "host_app": 122}], ids=["players", "version"])
def test_an_unplayable_live_game_holds_no_other_game_back(row):
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    bot.note_summaries([_row(**row)])
    bot.clock[GAME] = (time.time() + 60, 0.0, -1)  # a live game on our turn (after note_summaries, which sets it)
    assert bot.urgent() == {}
    bot.unplayable.clear()
    assert GAME in bot.urgent()  # the flag is what keeps it out


def test_a_flag_is_kept_for_the_run():
    """A host who updates their app no longer lists the game's version, but its states stay on it (the client keeps
    refusing them): the flag stays for the run (after a restart, the game list decides again)."""
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    bot.note_summaries([_row(version=122, host_app=122)])
    bot.note_summaries([_row(version=122, host_app=124)])
    assert GAME in bot.unplayable and len([s for s in bot.said if "cannot play" in s]) == 1


@pytest.mark.parametrize("workers", ["0", "2"])
def test_the_clients_decide_refuses_a_game_of_too_many_players(monkeypatch, tmp_path, workers):
    """main() as polybots-client runs it: the game list the client fetches reaches note_summaries, the invitations it
    answers go through filter_invitations, and decide (called with each state) raises the reason of a game of too
    many players (the client shows it and goes on) before the state reaches the engine or the workers."""
    rgb = pytest.importorskip("tools.real_game_bot")
    client = pytest.importorskip("polybots_client.client")
    bot = _bot(rgb)
    bot.model_path = Path("coach.cleanrl_model")
    played, started, runs, forgotten = [], [], [], []
    bot.decide = lambda game_id, state: played.append(game_id) or ("command", 0)

    class Workers:  # ParallelPlayer's stand-in
        def __init__(self, *args):
            started.append(args)

        def decide(self, game_id, state):
            return bot.decide(game_id, state)

        def forget(self, game_id):
            forgotten.append(game_id)

        def stop(self):
            pass

    monkeypatch.setattr(rgb, "RealGameBot", lambda *args, **kw: bot)
    monkeypatch.setattr(rgb, "ParallelPlayer", Workers)
    monkeypatch.setattr(rgb, "write_dashboard", lambda *args, **kw: None)
    monkeypatch.setattr(client, "run", lambda decide, *args, **kw: runs.append(decide))
    for name in ("games", "accept_invitations"):  # main() replaces them: the client's own come back afterwards
        monkeypatch.setattr(client, name, getattr(client, name))
    monkeypatch.setattr(sys, "stdout", sys.stdout)  # main() wraps it
    rgb.main(["--name", "polyAI#7317", "--log", str(tmp_path / "games.jsonl"), "--no-capture", "--workers", workers])
    decide, = runs
    listing = _Account({"GetGameSummariesByParticipation": [_row(computers=4), _row(game=OTHER)]})
    assert client.games(listing) == ([GAME, OTHER], []) and "call" not in vars(listing)  # main()'s, then the client's
    assert bot.unplayable == {GAME: {"players": TOO_MANY}}
    with pytest.raises(ValueError, match="cannot play: 6 players"):
        decide(GAME, b"|\x00\x00\x00")
    assert played == [] and started == []
    assert decide(OTHER, b"|\x00\x00\x00") == ("command", 0) and played == [OTHER]
    assert len(started) == (0 if workers == "0" else 1)
    invited = _Account({"GetLobbiesInvitations": {"Lobbies": [
        _lobby(LOBBY_BIG, size=16), _lobby(LOBBY_OLD, host_app=122), _lobby(LOBBY_OK),
        {**_lobby(LOBBY_TRIBE), "disabledTribes": [10]}]}})
    client.accept_invitations(invited, 10)  # the client accepts what it is shown, then the bot declines the rest
    assert _answers(invited) == [(LOBBY_OK, True, 10), (LOBBY_BIG, False, 10), (LOBBY_OLD, False, 10),
                                 (LOBBY_TRIBE, False, 10)]
    assert "call" not in vars(invited)
    client.accept_invitations(invited, 10)  # the next pass (this fake reply never changes): declined once per run
    assert _answers(invited)[4:] == [(LOBBY_OK, True, 10)]
    # a game the engine gave up ends: the server lists it as ended, and its end is logged once, result unknown
    pe = pytest.importorskip("pol_env.Tribes.py.polybots_env")
    bot.game, bot.load, bot.seen = SimpleNamespace(status=pe.STATUS_REFUSED), (lambda state: None), {OTHER}
    monkeypatch.setattr(client, "state", lambda a, gid: b"final state")
    ended = _Account({"GetGameSummariesByParticipation": [_row(game=OTHER, ended=True)]})
    for _ in range(2):  # every pass lists it
        assert client.games(ended) == ([], [OTHER])
    assert [(gid, row) for gid, event, row in bot.records if event == "game_over"] == [(OTHER, {"result": "unknown"})]
    assert OTHER in bot.reported and forgotten == ([OTHER, OTHER] if workers == "2" else [])
    if workers == "0":  # a game whose decide fails again and again holds no other game back
        def failing(error, loaded):
            def fail(game_id, state):
                bot.our_turn[str(game_id)] = loaded  # True: the state loaded (ours to move); False: decide's unreadable
                raise error
            return fail

        for k, error in enumerate((KeyError("no seat"), ValueError("probabilities contain NaN"))):
            bot.decide, state = failing(error, True), b"|\x00\x00" + bytes([k])
            for n in range(1, rgb.ERROR_RETRIES + 1):
                with pytest.raises(ValueError) as caught:
                    decide(OTHER_GAME, state)
                assert caught.value is error if isinstance(error, ValueError) else "KeyError" in str(caught.value)
                assert bot.our_turn[OTHER_GAME] is (n < rgb.ERROR_RETRIES)
        bot.decide = failing(RuntimeError("queued action of kind 30"), False)  # off our turn from the first failure
        for _ in range(rgb.ERROR_RETRIES + 1):
            with pytest.raises(ValueError, match="kind 30"):
                decide(OTHER_GAME, b"unreadable")
            assert bot.our_turn[OTHER_GAME] is False


OTHER_GAME = "ffffffff-1111-2222-3333-444455556666"


def _answers(account):
    """The invitation answers an account sent: (lobby, accepted, tribe)."""
    return [(args[0]["LobbyId"], args[0]["Accepted"], args[0]["TribeId"]) for method, args in account.calls
            if method == "RespondToLobbyInvitation"]


class _Account:
    """polybots-client's Account as main()'s wrappers use it: `call` on the class (a wrapper sets a.call and deletes
    it again), the bot's id, and every call kept."""

    def __init__(self, replies):
        self.replies, self.calls, self.account_id = replies, [], BOT
        self.hub = SimpleNamespace(wait_for_activity=lambda seconds=2.0: False)  # main()'s games() wraps it

    def call(self, method, arguments=None):
        self.calls.append((method, arguments))
        return self.replies.get(method)


def _lobby(lid, size=11, host_app=124, computers=0, participators=True):
    seats = [{"userId": HOST, "invitationState": 2, "gameVersion": [{"platform": 3, "gameVersion": host_app}]},
             {"userId": BOT, "invitationState": 1, "gameVersion": [{"platform": 2, "gameVersion": 124}]}]
    seats += [{"userId": ZERO, "invitationState": 2} for _ in range(computers)]
    lobby = {"id": lid, "name": "Xipoian Jungle", "mapSize": size, "ownerId": HOST, "isPersistent": True}
    if participators:
        lobby["participators"] = seats
    return lobby


def test_invitations_the_bot_will_not_join_are_refused():
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    bots = {**_lobby("bots"), "bots": [3, 5, 7, 9]}  # how lobbies list computer players (seen in Dec 2026)
    lobbies = [_lobby("big", size=16), _lobby("old", host_app=122), _lobby("ok"), _lobby("bare", participators=False),
               _lobby("crowd", computers=4), bots]
    for _ in range(2):  # the client asks every pass: each invitation is logged once
        kept = bot.filter_invitations({"Lobbies": lobbies})
        assert [lb["id"] for lb in kept["Lobbies"]] == ["ok", "bare"]
    assert bot.said == []  # each refused one is said when it is declined (decline_invitations)
    logged = {row["lobby"]: row for _, event, row in bot.records if event == "invitation"}
    assert len([r for r in bot.records if r[1] == "invitation"]) == 6
    assert logged["old"]["refused"] == "with a player on game version 122" and logged["ok"]["refused"] is None
    assert logged["big"]["refused"] == "to a 16x16 map"
    assert logged["ok"]["participants"] == [{"who": "host", "invitation_state": 2, "versions": [124]},
                                            {"who": "us", "invitation_state": 1, "versions": [124]}]
    # computer players count: a lobby's bots list, and zero-id participators (not seen in lobbies)
    assert logged["bots"]["refused"] == logged["crowd"]["refused"] == "to a game of 6 players (4 computer players)"
    assert logged["bots"]["shape"]["bots"] == [4, "int"]
    assert [p["who"] for p in logged["crowd"]["participants"]] == ["host", "us"] + ["computer"] * 4
    assert logged["ok"]["shape"] == {"participators": [2, {"userId": "str", "invitationState": "int",
                                                           "gameVersion": [1, {"platform": "int",
                                                                               "gameVersion": "int"}]}]}
    participants = repr([r["participants"] for r in logged.values()])
    assert HOST not in participants and BOT not in participants and "polyAI" not in participants
    assert [lid for lid, _, _ in bot._declinable] == ["big", "old", "crowd", "bots"]


def _seat(uid, state, version):
    return {"userId": uid, "invitationState": state, "gameVersion": [{"platform": 1, "gameVersion": version}]}


def _user(i):
    return f"{i:08x}-1111-2222-3333-444455556666"


def test_the_host_is_the_lobby_owner_whatever_its_seat():
    """As in a real lobby: an invitee listed before the host. The host's app counts wherever its seat is; a seat in
    state 5 (declined or left) does not count."""
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    left_on_123 = _lobby("host-second")
    left_on_123["participators"].insert(0, _seat(OTHER_USER, 5, 123))
    host_on_123 = _lobby("old-host-second", host_app=123)
    host_on_123["participators"].insert(0, _seat(OTHER_USER, 5, 124))
    kept = bot.filter_invitations({"Lobbies": [left_on_123, host_on_123]})
    assert [lb["id"] for lb in kept["Lobbies"]] == ["host-second"]
    logged = {row["lobby"]: row for _, event, row in bot.records if event == "invitation"}
    assert [p["who"] for p in logged["host-second"]["participants"]] == ["other", "host", "us"]
    assert logged["old-host-second"]["refused"] == "with a player on game version 123"
    assert OTHER_USER not in repr([r["participants"] for r in logged.values()])


def test_a_player_on_an_older_app_refuses_the_invitation_whoever_hosts():
    """b5935eeb (Dec 7): the host on 124 and an accepted player on 123 made a game of version 123 (a game takes its
    players' lowest version), so every accepted player counts, the host or not; an invited player who has not answered
    makes the bot wait (lobby_wait). A newer app is fine: the bot's own seat is on 124, so the lowest is at most 124. A
    player who lists no version, or one app on 124, is not judged older."""
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    b5935eeb = _lobby("b5935eeb")
    b5935eeb["participators"][1:1] = [_seat(OTHER_USER, 2, 123), _seat(_user(2), 5, 123)]
    invited = _lobby("invited")
    invited["participators"].append(_seat(OTHER_USER, 1, 122))  # still to answer: may join
    newer = _lobby("newer", host_app=125)
    newer["participators"].append(_seat(OTHER_USER, 1, 125))
    two_apps = _lobby("two-apps")
    two_apps["participators"].append({"userId": OTHER_USER, "invitationState": 2, "gameVersion": [
        {"platform": 1, "gameVersion": 123}, {"platform": 3, "gameVersion": 124}]})
    no_version = _lobby("no-version")
    no_version["participators"].append({"userId": OTHER_USER, "invitationState": 2})
    kept = bot.filter_invitations({"Lobbies": [b5935eeb, invited, newer, two_apps, no_version]})
    assert [lb["id"] for lb in kept["Lobbies"]] == ["newer", "two-apps", "no-version"]  # "invited" waits
    logged = {row["lobby"]: row for _, event, row in bot.records if event == "invitation"}
    assert (logged["b5935eeb"]["refused"], logged["b5935eeb"]["waiting"]) == ("with a player on game version 123", None)
    assert (logged["invited"]["refused"], logged["invited"]["waiting"]) == (
        None, "with an invited player on game version 122")
    assert [lid for lid, _, _ in bot._declinable] == ["b5935eeb"]
    assert bot.said == ["invitation with an invited player on game version 122: not answered yet (waiting for their "
                        "answer: a game is made with its players' lowest version)"]
    both = _lobby("both", host_app=122)
    both["participators"].append(_seat(OTHER_USER, 2, 123))
    assert rgb.lobby_problem(both, 11, 124, BOT) == (
        "with a player on game version 122/123",
        "a game is made with its players' lowest version; the engine reads 124 only")
    ours_old = _lobby("ours-old")  # our own seat is not judged: the bot's client is on the engine's version
    ours_old["participators"][1]["gameVersion"] = [{"platform": 2, "gameVersion": 123}]
    assert rgb.lobby_problem(ours_old, 11, 124, BOT) is None


def test_a_lobby_of_more_players_than_the_engine_reads():
    """The lobby's computer players (its bots list), the humans who have accepted (the host included) and the bot:
    above 4 the engine cannot read the game (5 entries with Nature). Invitees still to answer are not counted (an
    11x11 lobby allows 8 opponents, and nearly every game started with two humans); the game list catches those."""
    rgb = pytest.importorskip("tools.real_game_bot")
    two_bots = {**_lobby("two-bots"), "bots": [3, 5]}  # host, us and 2: as many as the engine reads
    three_bots = {**_lobby("three-bots"), "bots": [3, 5, 7]}
    accepted = _lobby("accepted")
    accepted["participators"] += [_seat(_user(i), 2, 124) for i in range(3)]
    pending = _lobby("pending")
    pending["participators"] += [_seat(_user(i), 1, 124) for i in range(6)] + [_seat(_user(9), 5, 124)]
    assert rgb.lobby_problem(two_bots, 11, 124, BOT) is None
    assert rgb.lobby_problem(three_bots, 11, 124, BOT) == ("to a game of 5 players (3 computer players)",
                                                           "the engine reads at most 4")
    assert rgb.lobby_problem(accepted, 11, 124, BOT) == ("to a game of 5 players (0 computer players)",
                                                         "the engine reads at most 4")
    assert rgb.lobby_problem(pending, 11, 124, BOT) is None
    assert rgb.lobby_problem({**_lobby("odd-bots"), "bots": 4}, 11, 124, BOT) is None  # not a list: not counted
    no_seats = {**_lobby("no-seats", participators=False), "bots": [1, 2, 3]}  # no seats listed: the bot and 3 = 4
    assert rgb.lobby_problem(no_seats, 11, 124, BOT) is None


def test_a_lobby_that_disables_the_bots_tribe_is_refused():
    """The client never joins a lobby whose disabled tribes include the bot's (it used to leave it unanswered: 4
    invitations on Dec 6 allowed a single tribe); the bot now refuses it like the others, so it is declined."""
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    no_oumaji = {**_lobby("no-oumaji"), "disabledTribes": [10, 2]}
    others_off = {**_lobby("others-off"), "disabledTribes": [2, 3]}
    kept = bot.filter_invitations({"Lobbies": [no_oumaji, others_off]}, 10)
    assert [lb["id"] for lb in kept["Lobbies"]] == ["others-off"]
    assert [lid for lid, _, _ in bot._declinable] == ["no-oumaji"] and bot.said == []  # said when declined
    refused = {row["lobby"]: row["refused"] for _, event, row in bot.records if event == "invitation"}
    assert refused == {"no-oumaji": "that disables the bot's tribe", "others-off": None}
    assert rgb.tribe_problem(no_oumaji, 10)[1] == "the bot plays Oumaji only"
    assert rgb.tribe_problem(no_oumaji, None) is None and rgb.tribe_problem(_lobby("x"), 10) is None


def _decline_calls():
    calls = []
    return calls, lambda method, arguments=None: calls.append((method, arguments))


def test_refused_invitations_are_declined_once():
    """Hosts were left waiting for an answer that never came: a refused invitation now gets a plain decline (the
    game's answer has no room for the reason, which the console and the log keep), once per lobby per run."""
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    calls, call = _decline_calls()
    lobbies = [_lobby(LOBBY_BIG, size=16), _lobby(LOBBY_OLD, host_app=122), _lobby(LOBBY_OK)]
    for _ in range(3):  # the client asks every pass
        kept = bot.filter_invitations({"Lobbies": lobbies}, 10)
        bot.decline_invitations(call, 10)
    assert [lb["id"] for lb in kept["Lobbies"]] == [LOBBY_OK]
    assert calls == [("RespondToLobbyInvitation", [{"LobbyId": lid, "Accepted": False, "TribeId": 10,
                                                    "TribeSkinId": 0}]) for lid in (LOBBY_BIG, LOBBY_OLD)]
    assert bot.said == [
        "invitation to a 16x16 map: declined (the bot plays 11x11 only)",
        "invitation with a player on game version 122: declined (a game is made with its players' lowest version; "
        "the engine reads 124 only)"]
    assert [(row["lobby"], row["refused"]) for _, event, row in bot.records if event == "invitation_declined"] == [
        (LOBBY_BIG, "to a 16x16 map"), (LOBBY_OLD, "with a player on game version 122")]
    bot.decline_invitations(call, 10)  # nothing new filtered since: nothing sent
    assert len(calls) == 2


def test_only_invitations_the_client_would_answer_are_declined():
    """The client answers a private (persistent) lobby outside matchmaking and tournaments whose one seat of ours
    waits for our answer; the bot declines no other (an unreadable seat is still refused, and said as before)."""
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    calls, call = _decline_calls()
    unseen = _lobby(_user(1), size=16, participators=False)
    matchmaking = {**_lobby(_user(2), size=16), "matchmakingGameId": _user(7)}
    tournament = {**_lobby(_user(3), size=16), "gameContext": {"externalTournamentId": "t1"}}
    not_persistent = {**_lobby(_user(4), size=16), "isPersistent": False}
    accepted = _lobby(_user(5), size=16)
    accepted["participators"][1]["invitationState"] = 2  # ours, already accepted: not judged at all
    kept = bot.filter_invitations({"Lobbies": [unseen, matchmaking, tournament, not_persistent, accepted]}, 10)
    bot.decline_invitations(call, 10)
    assert calls == [] and [lb["id"] for lb in kept["Lobbies"]] == [_user(5)]
    assert bot.said == ["invitation to a 16x16 map: not accepted (the bot plays 11x11 only)"] * 4


def test_a_dry_run_declines_nothing():
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    bot.dry_run = True
    calls, call = _decline_calls()
    for _ in range(2):  # once per run, as without a dry run
        bot.filter_invitations({"Lobbies": [_lobby(LOBBY_BIG, size=16)]}, 10)
        bot.decline_invitations(call, 10)
    assert calls == [] and bot.said == ["invitation to a 16x16 map: declined (the bot plays 11x11 only)  (dry run: "
                                        "not sent)"]
    assert len([r for r in bot.records if r[1] == "invitation_declined"]) == 1


def test_a_failed_decline_is_said_and_not_sent_again():
    """decline_invitations never raises (the client would reconnect the account on every pass, and every game would
    wait): an answer the backend refuses is said and logged once, and not sent again this run."""
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    sent = []

    def call(method, arguments=None):
        sent.append(arguments[0]["LobbyId"])
        raise RuntimeError("backend operation rejected")

    lobbies = [_lobby(LOBBY_BIG, size=16), _lobby("not-a-uuid", size=16)]
    for _ in range(2):
        bot.filter_invitations({"Lobbies": lobbies}, 10)
        bot.decline_invitations(call, 10)
    assert sent == [LOBBY_BIG]  # the id that is no uuid fails before anything is sent
    assert bot.said == [
        "invitation to a 16x16 map: not accepted (the bot plays 11x11 only); declining it failed (RuntimeError: "
        "backend operation rejected)",
        "invitation to a 16x16 map: not accepted (the bot plays 11x11 only); declining it failed (ValueError: badly "
        "formed hexadecimal UUID string)"]
    errors = [row["error"] for _, event, row in bot.records if event == "invitation_declined"]
    assert errors == ["RuntimeError: backend operation rejected", "ValueError: badly formed hexadecimal UUID string"]


def test_an_unforeseen_decline_failure_does_not_raise(monkeypatch):
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    bot.filter_invitations({"Lobbies": [_lobby(LOBBY_BIG, size=16)]}, 10)
    monkeypatch.setattr(bot, "record", None)  # not callable: anything may fail
    bot.decline_invitations(lambda *a, **k: None, 10)
    assert bot.said[-1].startswith("invitations could not be declined (TypeError")
    assert bot._declinable == []


def test_an_invitation_we_already_accepted_is_not_judged_again():
    """The invitation list also holds lobbies we accepted (our state 2), which the client does not answer again: the
    bot neither filters nor announces them (one accepted before a check existed was said as refused at each start)."""
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    accepted = _lobby("accepted", host_app=123)
    accepted["participators"][1]["invitationState"] = 2
    unseen = _lobby("unseen", size=14, participators=False)  # our seat cannot be read: judged, to be safe
    kept = bot.filter_invitations({"Lobbies": [accepted, _lobby("big", size=16), unseen]})
    assert [lb["id"] for lb in kept["Lobbies"]] == ["accepted"]
    assert bot.said == ["invitation to a 14x14 map: not accepted (the bot plays 11x11 only)"]  # "big": when declined
    assert [lid for lid, _, _ in bot._declinable] == ["big"]
    row = next(row for _, event, row in bot.records if event == "invitation" and row["lobby"] == "accepted")
    assert row["refused"] is None and row["participants"][1] == {"who": "us", "invitation_state": 2, "versions": [124]}


def test_odd_lobby_layouts_do_not_make_the_filter_raise():
    """The client reconnects the account on any exception from the invitation step (every game waits, every pass):
    the filter reads odd layouts without one, and nested lists only 4 deep (no RecursionError, however deep). Some
    layouts would still stop the client's own loop (participators that are a number): none has been seen."""
    rgb = pytest.importorskip("tools.real_game_bot")
    deep = 124
    for _ in range(10):
        deep = [deep]
    assert rgb._versions(deep) == [] and rgb._versions([{"gameVersion": [[124]]}]) == [124]
    assert rgb._shape(deep) == [1, [1, [1, [1, "list"]]]]
    bot = _bot(rgb)
    odd = [{**_lobby("int-seats"), "participators": 7},
           {**_lobby("deep"), "participators": [{"userId": BOT, "gameVersion": deep}]}, "not a lobby"]
    kept = bot.filter_invitations({"Lobbies": odd})
    assert kept["Lobbies"] == odd and bot.said == []
    assert len([r for r in bot.records if r[1] == "invitation"]) == 3


def test_a_failing_invitation_filter_is_said_once_and_passes_the_list_on(monkeypatch):
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)

    class Unforeseen(Exception):
        pass

    def fail(*args):
        raise Unforeseen("participators")

    monkeypatch.setattr(rgb, "lobby_problem", fail)
    reply = {"Lobbies": [_lobby("big", size=16)]}
    assert bot.filter_invitations(reply) is reply and bot.filter_invitations(reply) is reply
    assert len(bot.said) == 1 and bot.said[0].startswith("invitations could not be checked (Unforeseen")


def test_a_reply_without_lobbies_passes_through():
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    assert bot.filter_invitations({"Lobbies": None}) == {"Lobbies": None}
    assert bot.filter_invitations([]) == []


RESIGNED = "resignation outcome beyond two players not implemented"  # polybots-engine 73c9bc30, queries::winner


def _playing_bot(rgb, pe, status, reason=RESIGNED):
    """A bot whose engine loads every state with `status` (decide's own path, without the engine)."""
    bot = _bot(rgb)
    bot.dry_run, bot._deferring, bot.games, bot.reported, bot.claimed = False, None, {}, set(), set()
    bot.game = SimpleNamespace(status=status, reason=lambda: reason)
    bot.load = lambda state: None  # not ours to move: an engine that refused the state offers no moves
    return bot


def test_a_state_the_engine_refuses_mid_game_is_not_a_game_over():
    """A resignation in a game of 3 or more players: polybots-engine refuses every later state of it. The bot logged
    "GAME OVER: no winner, the engine refused the game" (and a worker forgot the game) while the game went on without
    it. Now it says once that it cannot go on, logs no game over, refuses the game's later states before the engine,
    and holds no other game back for it."""
    rgb = pytest.importorskip("tools.real_game_bot")
    pe = pytest.importorskip("pol_env.Tribes.py.polybots_env")
    bot = _playing_bot(rgb, pe, pe.STATUS_REFUSED)
    assert bot.decide(GAME, b"state 1") is None and bot.decide(GAME, b"state 2") is None
    said = [s for s in bot.said if "cannot go on" in s]
    assert len(said) == 1 and "a player resigned or was removed, which the engine handles only in 2-player games" \
        in said[0] and "GAME OVER" not in repr(bot.said)
    why = "a player resigned or was removed, which the engine handles only in 2-player games"
    assert [r for r in bot.records if r[1] in ("unplayable_game", "game_over")] == [
        (GAME, "unplayable_game", {"reasons": {"engine": why}})]
    assert bot.unplayable == {GAME: {"engine": why}} and bot.our_turn[GAME] is False and GAME not in bot.reported
    with pytest.raises(ValueError, match="cannot play: a player resigned"):
        bot.refuse(GAME)
    bot.clock[GAME] = (time.time() + 60, 0.0, -1)  # live and on our turn: still holds no other game back
    assert bot.urgent() == {}
    assert bot.report_end(GAME) is False and GAME not in bot.reported


def test_any_other_refusal_or_failure_skips_only_that_state(monkeypatch):
    """Only the resignation refusal is known to last: a FAILED panic, or a refusal with another reason, may belong to
    one state (the client also reads the states of the opponent's turn). The bot says it once per state, makes no move
    on it, logs no game over and gives nothing up: the game's next state is loaded and played as usual."""
    rgb = pytest.importorskip("tools.real_game_bot")
    pe = pytest.importorskip("pol_env.Tribes.py.polybots_env")
    bot = _playing_bot(rgb, pe, pe.STATUS_FAILED, reason="panic: index out of bounds")
    assert bot.decide(GAME, b"state 1") is None and bot.decide(GAME, b"state 1") is None
    assert bot.said == ["[2c1553cd] the engine failed on this state (panic: index out of bounds): no move on it; the "
                        "game waits for its next state"]
    assert bot.records == [(GAME, "engine_refused_state", {"status": pe.STATUS_FAILED,
                                                           "reason": "panic: index out of bounds"})]
    assert bot.unplayable == {} and bot.our_turn[GAME] is False
    bot.refuse(GAME)  # not given up: its next state reaches the engine
    bot.game.status, bot.game.reason = pe.STATUS_REFUSED, (lambda: "None")  # the engine gave no reason
    assert bot.decide(GAME, b"state 2") is None
    assert bot.said[-1] == (f"[2c1553cd] the engine refused this state (status {pe.STATUS_REFUSED}): no move on it; "
                            "the game waits for its next state")
    turn = SimpleNamespace(scalars=[4], names={"scalar_fields": ["turn"]}, moves=[0, 1])
    bot.game, bot.load = SimpleNamespace(status=pe.STATUS_PLAYING, turn=lambda: turn), (lambda state: 9)
    bot.info[GAME], bot.listed_owner[GAME] = {"opponent": "x", "opponent_tribe": "?", "seat": 1}, "ours"
    bot.batch = SimpleNamespace(command=lambda slot, choice: b"command")
    bot.choose = lambda gid: bot.games.setdefault(gid, rgb.GameSeat(seat=None)) and 1
    monkeypatch.setattr(rgb.pe, "move_kind", lambda t, i: "Move")
    assert bot.decide(GAME, b"state 3") == (b"command", 9) and bot.our_turn[GAME] is True
    assert not any(r[1] in ("game_over", "unplayable_game") for r in bot.records)


def test_an_unreadable_state_holds_no_other_game_back():
    """A state the engine cannot read at all (load raises) cannot be moved either: like a worker's error, it is not
    our turn for urgent, so a live game stuck on it does not make the other games wait."""
    rgb = pytest.importorskip("tools.real_game_bot")
    pe = pytest.importorskip("pol_env.Tribes.py.polybots_env")
    bot = _playing_bot(rgb, pe, pe.STATUS_PLAYING)
    bot.our_turn[GAME] = True

    def unreadable(state):
        raise RuntimeError("queued action of kind 54")

    bot.load, bot._save_unreadable = unreadable, (lambda *args: None)
    with pytest.raises(RuntimeError, match="kind 54"):
        bot.decide(GAME, b"state")
    assert bot.our_turn[GAME] is False


@pytest.mark.parametrize("error", [KeyError("no seat"), ValueError("cannot reshape array")])
def test_with_no_worker_left_a_failing_game_holds_no_other_game_back(error):
    """A decision that raises in the main process (every worker gone, or --workers 0) may not fail again (a sampled
    world refused): the game keeps its turn, and its place on the clock, for ERROR_RETRIES tries of the same state,
    as a worker's error is asked again; from then on it holds no other game back. A ValueError reaches the client as
    it is, any other error as a ValueError (the client reconnects the account on anything else)."""
    rgb = pytest.importorskip("tools.real_game_bot")
    pp = rgb.ParallelPlayer.__new__(rgb.ParallelPlayer)
    bot = _bot(rgb)

    def fail(game_id, state):
        bot.our_turn[game_id] = True  # the state loaded: ours to move
        raise error

    bot.decide = fail
    pp.bot, pp.lock, pp.conns, pp.results = bot, threading.RLock(), [None], {}
    for n in range(1, rgb.ERROR_RETRIES + 1):
        with pytest.raises(ValueError) as caught:
            pp.decide(GAME, b"state")
        assert (caught.value is error) is isinstance(error, ValueError)
        assert bot.our_turn[GAME] is (n < rgb.ERROR_RETRIES)
    with pytest.raises(ValueError):
        pp.decide(GAME, b"the next state")  # tried afresh
    assert bot.our_turn[GAME] is True


def test_with_no_worker_left_an_unreadable_state_holds_no_other_game_back_from_its_first_failure():
    """decide itself takes an unreadable state off our turn (it fails the same way every time): the count of failed
    decisions must leave that alone, so a live game stuck on such a state never makes the others wait, not even for
    the first ERROR_RETRIES tries."""
    rgb = pytest.importorskip("tools.real_game_bot")
    pe = pytest.importorskip("pol_env.Tribes.py.polybots_env")
    bot = _playing_bot(rgb, pe, pe.STATUS_PLAYING)
    bot.clock, bot.our_turn[GAME] = {GAME: None}, True
    bot.seconds_left, bot.is_live = (lambda gid: 50.0), (lambda gid: True)  # a live game, on our turn
    assert bot.urgent() == {GAME: 50.0}

    def unreadable(state):
        raise RuntimeError("queued action of kind 30")

    bot.load, bot._save_unreadable = unreadable, (lambda *args: None)
    pp = rgb.ParallelPlayer.__new__(rgb.ParallelPlayer)
    pp.bot, pp.lock, pp.conns, pp.results = bot, threading.RLock(), [None], {}
    for _ in range(rgb.ERROR_RETRIES + 1):
        with pytest.raises(ValueError, match="kind 30"):
            pp.decide(GAME, b"state")
        assert bot.our_turn[GAME] is False and bot.urgent() == {}
    assert not any("other games wait" in s for s in bot.said)


def test_a_game_flagged_from_the_list_keeps_its_reason_when_the_engine_also_refuses():
    rgb = pytest.importorskip("tools.real_game_bot")
    pe = pytest.importorskip("pol_env.Tribes.py.polybots_env")
    bot = _playing_bot(rgb, pe, pe.STATUS_REFUSED)
    bot.note_summaries([_row(version=122, host_app=122)])  # said from the game list, not refused at decide
    bot.decide(GAME, b"state")
    assert set(bot.unplayable[GAME]) == {"version", "engine"}
    with pytest.raises(ValueError, match="cannot play: a player resigned"):
        bot.refuse(GAME)


def test_an_ended_or_playing_game_is_reported_as_before():
    rgb = pytest.importorskip("tools.real_game_bot")
    pe = pytest.importorskip("pol_env.Tribes.py.polybots_env")
    for status in (pe.STATUS_EMPTY, pe.STATUS_PLAYING, pe.STATUS_REFUSED, pe.STATUS_FAILED):
        bot = _playing_bot(rgb, pe, status)
        assert bot.report_end(GAME) is False and bot.said == []
    bot = _playing_bot(rgb, pe, pe.STATUS_TRUNCATED)
    bot.game.winner, bot.seat_id, bot._players = (lambda: 0), 1, (lambda: [])
    bot.info[GAME] = {"opponent": "x", "opponent_tribe": "Imperius", "our_tribe": "Oumaji", "seat": 1}
    assert bot.report_end(GAME) is True and bot.said[-1].endswith("GAME OVER: no winner, the action limit was reached")


def test_a_workers_unplayable_record_reaches_the_main_bot():
    """With workers (the default), the engine's refusal happens in a worker: its record must flag the game in the
    main process, where refuse (before the state goes to a worker) and urgent read it."""
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    bot.reported = set()  # the game list shows no turn owner (a computer player's turn, say): no turn line either
    pp = rgb.ParallelPlayer.__new__(rgb.ParallelPlayer)
    mine, theirs = multiprocessing.Pipe()
    pp.bot, pp.lock, pp.ready = bot, threading.RLock(), threading.Event()
    pp.changed = threading.Condition(pp.lock)
    pp.conns, pp.procs, pp.busy, pp.up = [mine], [None], [GAME], [True]
    pp.assigned, pp.pending, pp.results = {GAME: 0, OTHER: 0, OTHER_GAME: 0}, {GAME: ("d", b"s")}, {}
    pp.sent_at = {GAME: 0.0}
    pp.stopping, pp.announced = False, True
    why = "a player resigned or was removed, which the engine handles only in 2-player games"
    theirs.send(("done", GAME, "d", None, False, [(GAME, "unplayable_game", {"reasons": {"engine": why}})], None, None))
    once = {"status": 5, "reason": "panic: index out of bounds"}  # one state only: relayed, nothing given up
    theirs.send(("done", OTHER, "e", None, False, [(OTHER, "engine_refused_state", once)], None, None))
    # a state the worker could not read: its turn was not read either
    theirs.send(("done", OTHER_GAME, "f", None, False, [], "queued action of kind 30", "unreadable:RuntimeError"))
    reader = threading.Thread(target=pp._read, daemon=True)
    reader.start()
    deadline = time.monotonic() + 5
    while OTHER_GAME not in pp.results and time.monotonic() < deadline:
        time.sleep(0.02)
    pp.stopping = True
    reader.join(timeout=3)
    assert bot.unplayable == {GAME: {"engine": why}}
    assert pp.assigned == {GAME: 0, OTHER: 0, OTHER_GAME: 0}  # no game over: the worker keeps the games
    with pytest.raises(ValueError, match="cannot play: a player resigned"):
        bot.refuse(GAME)
    bot.refuse(OTHER)
    assert [r[1] for r in bot.records] == ["unplayable_game", "engine_refused_state"]  # and no "opponent's turn"
    assert bot.our_turn == {GAME: False, OTHER: False, OTHER_GAME: False} and bot.said == []


def test_a_workers_search_error_after_a_good_load_still_says_whose_turn_it_is():
    """Only a state the worker could not read says nothing about the turn: one that loaded and then failed in the
    search (a refused sampled world) was ours to move, and the turn line is said as decide says it in process."""
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    bot.turn_owner[GAME] = ("theirs", time.time() - 40)  # the opponent's turn was the last one said
    pp = rgb.ParallelPlayer.__new__(rgb.ParallelPlayer)
    mine, theirs = multiprocessing.Pipe()
    pp.bot, pp.lock, pp.ready = bot, threading.RLock(), threading.Event()
    pp.changed = threading.Condition(pp.lock)
    pp.conns, pp.procs, pp.busy, pp.up = [mine], [None], [GAME], [True]
    pp.assigned, pp.pending, pp.results, pp.sent_at = {GAME: 0}, {GAME: ("d", b"s")}, {}, {GAME: 0.0}
    pp.stopping, pp.announced = False, True
    theirs.send(("done", GAME, "d", None, True, [], "a sampled world was refused", "RuntimeError"))
    reader = threading.Thread(target=pp._read, daemon=True)
    reader.start()
    deadline = time.monotonic() + 5
    while GAME not in pp.results and time.monotonic() < deadline:
        time.sleep(0.02)
    pp.stopping = True
    reader.join(timeout=3)
    assert bot.turn_owner[GAME][0] == "ours"  # (our_turn is False: a game whose worker failed holds no worker back)
    assert any("our turn" in s for s in bot.said)


def _seat_bot(rgb, monkeypatch, opponents, seat, f3=True):
    bot = _bot(rgb)
    bot.use_f3, bot.unit_safety, bot.seat_id = f3, False, seat
    bot.model_path = Path("runs/play/coach_s11_1500k/model_checkpoint_1500000.cleanrl_model")
    bot.encoder, bot.snap, bot.batch = SimpleNamespace(copy=lambda: "encoder"), SimpleNamespace(act="act"), object()
    bot.searches = []
    bot.f3_seat = lambda: bot.searches.append(1) or SimpleNamespace(reset=lambda seed: None)

    def setup(batch, slot):
        if opponents is None:
            raise KeyError("export_state")
        return {"opponents": opponents}

    monkeypatch.setattr(rgb, "public_setup", setup)
    monkeypatch.setattr(rgb, "LoadedGame", lambda batch, ef: "loaded game")
    monkeypatch.setattr(rgb.pe, "PolicySeat", lambda encoder, act: SimpleNamespace(reset=lambda: None))
    return bot


def test_a_game_of_three_or_more_players_gets_the_plain_policy(monkeypatch):
    """f3's search, world sampler and reply model know one opponent: with --f3, a game of 3 or more players (or a
    seat past 2) is played by the plain policy, said and logged once, and its moves carry the plain policy's label."""
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _seat_bot(rgb, monkeypatch, opponents=2, seat=1)
    g = bot.new_seat(GAME)
    assert g.label == "coach_s11_1500k" and g.game is None and bot.searches == []
    assert bot.said == ["[2c1553cd] a game of 3 players: f3 searches 2-player games only, so the bot plays this one "
                        "with the plain policy (coach_s11_1500k)"]
    assert bot.records == [(GAME, "plain_policy", {"players": 3, "seat": 1, "label": "coach_s11_1500k"})]
    seat3 = _seat_bot(rgb, monkeypatch, opponents=None, seat=3)  # the players cannot be read, but seat 3 says enough
    assert seat3.new_seat(GAME).label == "coach_s11_1500k" and seat3.searches == []
    assert "seat 3, so a game of 3 or more players" in seat3.said[0]


@pytest.mark.parametrize("opponents,seat,f3", [(1, 2, True), (None, 1, True), (3, 3, False)],
                         ids=["2 players", "unreadable, seat 1", "no f3"])
def test_other_games_keep_their_seat(monkeypatch, opponents, seat, f3):
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _seat_bot(rgb, monkeypatch, opponents=opponents, seat=seat, f3=f3)
    g = bot.new_seat(GAME)
    assert g.label is None and bot.said == [] and bot.records == []
    assert (g.game, bot.searches) == (("loaded game", [1]) if f3 else (None, []))


def test_the_plain_policys_moves_and_turns_carry_its_label(monkeypatch):
    """The dashboard credits a game to the labels on its move and turn_done events: a game the plain policy plays
    under --f3 must not count for "coach_s11_1500k + f3"."""
    rgb = pytest.importorskip("tools.real_game_bot")
    pe = pytest.importorskip("pol_env.Tribes.py.polybots_env")
    ab = pytest.importorskip("tools.arena_bot")
    bot = _playing_bot(rgb, pe, pe.STATUS_PLAYING)
    turn = SimpleNamespace(scalars=[4, 7], names={"scalar_fields": ["turn", "stars"], "player_fields": ["seat", "score"]},
                           players=[[3, 100], [1, 90]], moves=[0, 1])
    bot.game.turn, bot.load, bot.seat_id = (lambda: turn), (lambda state: 9), 3
    bot.info[GAME], bot.listed_owner[GAME] = {"opponent": "x", "opponent_tribe": "?", "seat": 3}, "ours"
    bot.batch = SimpleNamespace(command=lambda slot, choice: b"command")
    labels = {GAME: "coach_s11_1500k", OTHER: None}
    bot.choose = lambda gid: bot.games.setdefault(gid, rgb.GameSeat(seat=None, label=labels[gid])) and 1
    kinds = iter(["Move", "EndTurn", "Move"])
    monkeypatch.setattr(rgb.pe, "move_kind", lambda t, i: next(kinds))
    monkeypatch.setattr(ab, "planes", lambda t: SimpleNamespace(size=0))
    assert bot.decide(GAME, b"a") == (b"command", 9) and bot.decide(GAME, b"b") == (b"command", 9)
    bot.info[OTHER], bot.listed_owner[OTHER] = {"opponent": "y", "opponent_tribe": "?", "seat": 1}, "ours"
    bot.decide(OTHER, b"c")
    rows = [(gid, event, row.get("model")) for gid, event, row in bot.records if event in ("move", "turn_done")]
    assert rows == [(GAME, "move", "coach_s11_1500k"), (GAME, "move", "coach_s11_1500k"),
                    (GAME, "turn_done", "coach_s11_1500k"), (OTHER, "move", None)]


def test_an_invitation_waits_while_an_invited_player_on_an_older_app_may_still_join():
    """The game takes the version of the players who join: while an invited player on an older app has not answered,
    the bot neither accepts nor declines (said once). If they accept, the bot declines; if they decline (state 5), the
    client accepts as usual."""
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    calls, call = _decline_calls()
    lobby = _lobby(LOBBY_OLD)
    lobby["participators"].append(_seat(OTHER_USER, 1, 123))
    for _ in range(2):
        assert bot.filter_invitations({"Lobbies": [lobby]}, 10)["Lobbies"] == []
        bot.decline_invitations(call, 10)
    assert calls == [] and bot.said == ["invitation with an invited player on game version 123: not answered yet "
                                        "(waiting for their answer: a game is made with its players' lowest version)"]
    lobby["participators"][2]["invitationState"] = 2  # they accept: the game would be made with 123
    bot.filter_invitations({"Lobbies": [lobby]}, 10)
    bot.decline_invitations(call, 10)
    assert calls == [("RespondToLobbyInvitation", [{"LobbyId": LOBBY_OLD, "Accepted": False, "TribeId": 10,
                                                    "TribeSkinId": 0}])]
    assert bot.said[-1] == ("invitation with a player on game version 123: declined (a game is made with its players' "
                            "lowest version; the engine reads 124 only)")
    other = _lobby(LOBBY_OK)
    other["participators"].append(_seat(OTHER_USER, 1, 123))
    bot.filter_invitations({"Lobbies": [other]}, 10)
    other["participators"][2]["invitationState"] = 5  # they decline: the game is on the engine's version
    assert bot.filter_invitations({"Lobbies": [other]}, 10)["Lobbies"] == [other]
    late = _lobby(LOBBY_BIG)  # a player invited after the bot first saw the lobby: the wait is logged on its own
    bot.filter_invitations({"Lobbies": [late]}, 10)
    late["participators"].append(_seat(OTHER_USER, 0, 122))  # a state not seen before counts as still invited
    assert bot.filter_invitations({"Lobbies": [late]}, 10)["Lobbies"] == []
    assert [r for r in bot.records if r[1] == "invitation_waiting"] == [
        (None, "invitation_waiting", {"lobby": LOBBY_BIG, "waiting": "with an invited player on game version 122"})]
    assert rgb.lobby_wait(late, 124, BOT) == ("with an invited player on game version 122",
                                              "waiting for their answer: a game is made with its players' lowest "
                                              "version")
    assert rgb.lobby_wait(_lobby("fine"), 124, BOT) is None
    assert rgb.lobby_wait(_lobby("old", host_app=122), 124, BOT) is None  # an accepted player is lobby_problem's
    mark, both = len(bot.said), _lobby(LOBBY_TRIBE, size=16)  # refused anyway: declined, never said as waiting
    both["participators"].append(_seat(OTHER_USER, 1, 122))
    bot.filter_invitations({"Lobbies": [both]}, 10)
    bot.decline_invitations(call, 10)
    assert bot.said[mark:] == ["invitation to a 16x16 map: declined (the bot plays 11x11 only)"]


def test_a_decline_lost_with_the_connection_is_sent_again_on_a_later_pass():
    """A closed or broken hub (the client reconnects after this pass) must not use up the declines, as it did: the
    first failure stops this pass's declines, and a later pass sends them, up to DECLINE_TRIES failures per lobby."""
    rgb = pytest.importorskip("tools.real_game_bot")
    signalr = pytest.importorskip("polybots_client.signalr_read")
    bot = _bot(rgb)
    sent, down = [], [True]

    def call(method, arguments=None):
        sent.append(arguments[0]["LobbyId"])
        if down[0]:
            raise signalr.ProtocolError("Hub connection closed")

    lobbies = [_lobby(LOBBY_BIG, size=16), _lobby(LOBBY_OLD, size=14)]
    bot.filter_invitations({"Lobbies": lobbies}, 10)
    bot.decline_invitations(call, 10)
    assert sent == [LOBBY_BIG]  # the other waits for a later pass
    assert bot.said == ["invitation to a 16x16 map: declining it failed (ProtocolError: Hub connection closed); trying "
                        "again on a later pass"]
    down[0] = False
    bot.filter_invitations({"Lobbies": lobbies}, 10)
    bot.decline_invitations(call, 10)
    assert sent == [LOBBY_BIG, LOBBY_BIG, LOBBY_OLD]
    assert bot.said[1:] == ["invitation to a 16x16 map: declined (the bot plays 11x11 only)",
                            "invitation to a 14x14 map: declined (the bot plays 11x11 only)"]
    websocket = pytest.importorskip("websocket")
    stuck, tries = _bot(rgb), []

    def silent(method, arguments=None):  # a half-open hub: websocket-client times out waiting for the answer
        tries.append(arguments[0]["LobbyId"])
        raise websocket.WebSocketTimeoutException("Connection timed out")

    for _ in range(rgb.DECLINE_TRIES + 2):
        stuck.filter_invitations({"Lobbies": [_lobby(LOBBY_BIG, size=16), _lobby(LOBBY_OLD, size=14)]}, 10)
        stuck.decline_invitations(silent, 10)
    # one decline per pass goes into the dead connection, on a lobby's last try too
    assert tries == [LOBBY_BIG] * rgb.DECLINE_TRIES + [LOBBY_OLD] * 2
    assert stuck.said[rgb.DECLINE_TRIES - 1] == (
        "invitation to a 16x16 map: not accepted (the bot plays 11x11 only); declining it failed "
        "(WebSocketTimeoutException: Connection timed out)")


def test_connection_failures_are_told_apart_from_refusals():
    rgb = pytest.importorskip("tools.real_game_bot")
    signalr = pytest.importorskip("polybots_client.signalr_read")
    websocket = pytest.importorskip("websocket")
    assert rgb._connection_failed(signalr.ProtocolError("Server closed hub connection"))
    assert rgb._connection_failed(signalr.HubTimeout("Hub response deadline exceeded"))
    assert rgb._connection_failed(websocket.WebSocketConnectionClosedException("socket is already closed."))
    assert rgb._connection_failed(websocket.WebSocketTimeoutException("Connection timed out"))  # a half-open hub
    assert rgb._connection_failed(ConnectionResetError()) and rgb._connection_failed(TimeoutError())
    assert not rgb._connection_failed(signalr.ProtocolError("Hub invocation failed; server detail suppressed"))
    assert not rgb._connection_failed(RuntimeError("backend operation rejected"))
    assert not rgb._connection_failed(ValueError("badly formed hexadecimal UUID string"))


NAMES = {HOST: "host", OTHER_USER: "other", BOT: "polyAI"}


def _ranking(uid, rank, score, tribe, after, change):
    return {"polytopiaUserId": uid, "rank": rank, "score": score, "tribeType": tribe,
            "resultingMultiplayerRating": after, "multiplayerRatingChange": change}


def _ended(rankings, seats=(HOST, BOT, OTHER_USER), ended=True):
    """An ended game-list entry: participators with their current Elo, the final rankings."""
    rating = {HOST: 1520, BOT: 995, OTHER_USER: 885}
    return {"gameId": GAME, "dateEnded": "2026-12-07T15:00:00" if ended else None, "gameSummaryData": "names",
            "participators": [{"userId": uid, "multiplayerRating": rating[uid], "numberOfMultiplayerGames": 40}
                              for uid in seats],
            "result": {"playerRankings": rankings} if ended else None}


HOST_1ST, BOT_2ND, OTHER_3RD = (_ranking(HOST, 1, 9000, 7, 1520, 20), _ranking(BOT, 2, 3000, 10, 995, -5),
                                _ranking(OTHER_USER, 3, 1000, 12, 885, -15))
FACTS = ("result", "their_rank", "their_score", "opponent", "opponent_id", "opponent_rating", "opponent_games",
         "opponent_rating_before", "opponent_tribe", "players_ranked")


def test_the_result_of_a_game_of_three_or_more_players_is_a_win_for_first_place_only(monkeypatch):
    """The game list ranks every player. The result compared the bot with whoever was listed last, so a 3-player game
    the bot finished 2nd could count as a win (the dashboard takes it for the games the engine gave up), and the
    opponent's name and Elo came from another player than their tribe and score. The result is now a win in 1st
    place only, computer players included, and the opponent is the best placed other human, every fact about them
    from that one player, whatever the order of the lists. Before the end, the last other human listed."""
    rgb = pytest.importorskip("tools.real_game_bot")
    monkeypatch.setattr(rgb, "summary_names", lambda data: NAMES)
    host = {"result": "loss", "their_rank": 1, "their_score": 9000, "opponent": "host", "opponent_id": HOST,
            "opponent_rating": 1520, "opponent_games": 40, "opponent_rating_before": 1500,
            "opponent_tribe": "Imperius", "players_ranked": 3}
    for rankings in ([HOST_1ST, BOT_2ND, OTHER_3RD], [OTHER_3RD, BOT_2ND, HOST_1ST]):
        for seats in ((HOST, BOT, OTHER_USER), (OTHER_USER, BOT, HOST)):
            facts = rgb.summary_facts(_ended(rankings, seats), BOT)
            assert {k: facts.get(k) for k in FACTS} == host
            assert rgb.opponent_elo(facts) == 1500
    first = rgb.summary_facts(_ended([_ranking(HOST, 2, 9000, 7, 1520, 20), _ranking(BOT, 1, 9900, 10, 1010, 10),
                                      OTHER_3RD]), BOT)
    assert (first["result"], first["opponent"], first["their_rank"]) == ("win", "host", 2)
    # a computer player in 1st: a loss, and the opponent shown is still the best placed human (a computer has no Elo)
    ai_1st = _ranking(ZERO, 1, 9500, 5, 0, 0)
    lost = rgb.summary_facts(_ended([ai_1st, _ranking(OTHER_USER, 2, 4000, 12, 885, -15), _ranking(BOT, 3, 3000, 10,
                                                                                                    995, -5)],
                                    (BOT, OTHER_USER)), BOT)
    assert {k: lost.get(k) for k in FACTS} == {
        "result": "loss", "their_rank": 2, "their_score": 4000, "opponent": "other", "opponent_id": OTHER_USER,
        "opponent_rating": 885, "opponent_games": 40, "opponent_rating_before": 900, "opponent_tribe": "Vengir",
        "players_ranked": 3}
    won = rgb.summary_facts(_ended([_ranking(BOT, 1, 9900, 10, 1010, 10), _ranking(ZERO, 2, 9500, 5, 0, 0),
                                    OTHER_3RD], (BOT, OTHER_USER)), BOT)
    assert (won["result"], won["opponent"], won["opponent_rating_before"]) == ("win", "other", 900)
    beaten = rgb.summary_facts(_ended([ai_1st, BOT_2ND, OTHER_3RD], (BOT, OTHER_USER)), BOT)  # 2nd behind a computer
    assert (beaten["result"], beaten["opponent"], beaten["their_rank"]) == ("loss", "other", 3)
    # only a computer placed above the bot: no human beat it, so the game counts in no human's Elo band
    assert beaten["lost_to"] == "computer" and rgb.opponent_elo(beaten) is None
    assert "lost_to" not in lost and "lost_to" not in first and "lost_to" not in won
    two = rgb.summary_facts(_ended([_ranking(HOST, 2, 9000, 7, 1520, 20), _ranking(BOT, 1, 9900, 10, 1010, 10)],
                                   (HOST, BOT)), BOT)
    assert (two["result"], two["their_rank"], two["opponent"]) == ("win", 2, "host") and "players_ranked" not in two
    playing = rgb.summary_facts(_ended([], ended=False), BOT)
    assert (playing["opponent"], playing["opponent_rating"]) == ("other", 885) and "result" not in playing


def test_an_ended_game_of_three_or_more_players_shows_one_opponent(monkeypatch, tmp_path):
    """The dashboard takes the result of a game the engine gave up from the game list ("unknown" in the bot's own
    game_over). For a game of 3 or more players it now names the game list's opponent, the best placed other human,
    over game_found's (the other of seats 1 and 2), so the name, tribe and Elo shown are one player's, as are the
    console's rated-result line's."""
    rgb = pytest.importorskip("tools.real_game_bot")
    monkeypatch.setattr(rgb, "summary_names", lambda data: NAMES)
    bot = _bot(rgb)
    del bot.record  # the real one: it writes the log and the dashboard next to it
    bot.log_path, bot.model_label = tmp_path / "games.jsonl", "coach_s11_1500k"
    bot.record(GAME, "game_found", opponent="other", opponent_tribe="Vengir", our_tribe="Oumaji", seat=2)
    bot.note_summaries([_ended([], (HOST, BOT, OTHER_USER), ended=False)])  # as listed on every pass while it is open
    assert bot.info[GAME]["opponent"] == "other"  # the last other human listed
    bot.note_summaries([_ended([HOST_1ST, BOT_2ND, OTHER_3RD], (OTHER_USER, BOT, HOST))])
    bot.record(GAME, "game_over", result="unknown")  # cannot_continue: the engine gave the game up
    page = (tmp_path / "dashboard.html").read_text()
    games = page.split("<th>Their Elo</th>", 1)[1].split("</table>", 1)[0]
    assert "<td>host</td><td>Imperius</td>" in games and "<td>1500</td>" in games and ">loss<" in games
    assert "from the game list" in games and "other" not in games and "Vengir" not in games
    assert bot.said[-1] == ("[2c1553cd vs host (Imperius)] rated result: LOSS, score 3000 vs 9000; "
                            "bot Elo 1000 -> 995 (-5); opponent Elo 1520")
    bot.seat_id, bot._players = 2, (lambda: [{"user_name": "other", "tribe": 12}, {"user_name": "polyAI", "tribe": 10}])
    monkeypatch.setattr(rgb, "public_setup", lambda batch, slot: {})
    bot.batch = None
    bot._meet(GAME)  # report_end reads seats 1 and 2 of a game known only from the list: the best placed one stays
    assert bot.info[GAME]["opponent"] == "host" and bot.said[-1].startswith("[2c1553cd vs host (Imperius)] game found")


def test_a_loss_to_a_computer_player_names_no_human_as_its_winner(monkeypatch, tmp_path):
    """A computer in 1st, the bot 2nd, the only other human 3rd: a loss, but not to that human, whom the bot beat. The
    console and the dashboard say so, and the game counts in no Elo band."""
    rgb = pytest.importorskip("tools.real_game_bot")
    monkeypatch.setattr(rgb, "summary_names", lambda data: NAMES)
    bot = _bot(rgb)
    del bot.record
    bot.log_path, bot.model_label = tmp_path / "games.jsonl", "coach_s11_1500k"
    bot.note_summaries([_ended([_ranking(ZERO, 1, 9500, 5, 0, 0), BOT_2ND, OTHER_3RD], (BOT, OTHER_USER))])
    assert "LOSS (a computer player placed above the bot), score 3000 vs 1000" in bot.said[-1]
    assert "opponent Elo" not in bot.said[-1] and "best placed human: rank 3" in bot.said[-1]
    page = (tmp_path / "dashboard.html").read_text()
    games = page.split("<th>Their Elo</th>", 1)[1].split("</table>", 1)[0]
    assert "a computer player placed above the bot" in games and "<td>?</td>" in games
    assert "0 wins in 1" not in page


def test_turn_done_logs_the_best_other_score(monkeypatch):
    """turn_done's opponent_score read seat 3 - ours: nothing in seat 3, an unmet row in seat 4, and never seat 3 or
    4 from seats 1 and 2. It is now the best score among the other players met (unmet rows have seat -1)."""
    rgb = pytest.importorskip("tools.real_game_bot")
    ab = pytest.importorskip("tools.arena_bot")
    monkeypatch.setattr(ab, "planes", lambda t: SimpleNamespace(size=0))
    bot = _bot(rgb)

    def done(seat, rows):
        bot.seat_id, bot.records[:] = seat, []
        turn = SimpleNamespace(scalars=[4], names={"scalar_fields": ["turn"], "player_fields": ["seat", "score"]},
                               players=rows)
        bot._turn_summary(GAME, rgb.GameSeat(seat=None), turn)
        row = next(row for _, event, row in bot.records if event == "turn_done")
        return row["score"], row["opponent_score"]

    assert done(3, [[3, 100], [1, 90], [-1, 500], [2, 120]]) == (100, 120)
    assert done(1, [[1, 50], [2, 40], [3, 70]]) == (50, 70)
    assert done(2, [[2, 50], [1, 60]]) == (50, 60)  # 2 players: the opponent's, as before
    assert done(1, [[1, 50], [-1, 0]]) == (50, None)  # not met yet


def test_the_written_log_credits_the_plain_policy_not_f3(monkeypatch, tmp_path):
    """The label reaches the dashboard only through the log: a row's "model" must override the bot's own label in the
    written event (in the main process, and for the rows a worker's records are written from), and write_dashboard
    must credit the game to it."""
    rgb = pytest.importorskip("tools.real_game_bot")
    pe = pytest.importorskip("pol_env.Tribes.py.polybots_env")
    ab = pytest.importorskip("tools.arena_bot")
    bot = _playing_bot(rgb, pe, pe.STATUS_PLAYING)
    del bot.record  # the real one: it writes the log
    bot.log_path, bot.model_label = tmp_path / "games.jsonl", "coach_s11_1500k + f3"
    turn = SimpleNamespace(scalars=[4], names={"scalar_fields": ["turn"], "player_fields": ["seat", "score"]},
                           players=[[3, 100], [1, 90]], moves=[0, 1])
    bot.game.turn, bot.load, bot.seat_id = (lambda: turn), (lambda state: 9), 3
    bot.info[GAME], bot.listed_owner[GAME] = {"opponent": "x", "opponent_tribe": "?", "seat": 3}, "ours"
    bot.batch = SimpleNamespace(command=lambda slot, choice: b"command")
    bot.choose = lambda gid: bot.games.setdefault(gid, rgb.GameSeat(seat=None, label="coach_s11_1500k")) and 1
    kinds = iter(["Move", "EndTurn"])
    monkeypatch.setattr(rgb.pe, "move_kind", lambda t, i: next(kinds))
    monkeypatch.setattr(ab, "planes", lambda t: SimpleNamespace(size=0))
    bot.decide(GAME, b"a")
    bot.decide(GAME, b"b")
    bot.record(OTHER, "move", turn=1, kind="Move", label="Move", model="coach_s11_1500k")  # as _read writes a worker's
    bot.record(OTHER, "client_status", status="waiting")
    events = [__import__("json").loads(line) for line in bot.log_path.read_text().splitlines()]
    assert [(e["game"][:8], e["event"], e["model"]) for e in events] == [
        ("2c1553cd", "move", "coach_s11_1500k"), ("2c1553cd", "move", "coach_s11_1500k"),
        ("2c1553cd", "turn_done", "coach_s11_1500k"), ("16bf0a89", "move", "coach_s11_1500k"),
        ("16bf0a89", "client_status", "coach_s11_1500k + f3")]
    out = tmp_path / "dashboard.html"
    rgb.write_dashboard(bot.log_path, out)
    record = out.read_text().split("Record by model", 1)[1].split("</table>", 1)[0]
    assert "coach_s11_1500k" in record and "coach_s11_1500k + f3" not in record


def test_a_lobby_that_invites_the_bot_again_is_answered_again():
    """A decline is sent once while the lobby still waits for our answer (the backend may take a pass to show it).
    Once the bot's seat has left that state, an invitation to the same lobby is a new one: judged and answered."""
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    calls, call = _decline_calls()
    lobby = _lobby(LOBBY_BIG, size=16)

    def answer():
        bot.filter_invitations({"Lobbies": [lobby]}, 10)
        bot.decline_invitations(call, 10)

    answer()
    answer()  # still listed as waiting for our answer: not sent twice
    assert len(calls) == 1
    lobby["participators"][1]["invitationState"] = 5  # the decline has arrived
    answer()
    assert len(calls) == 1 and bot.declined == set()
    lobby["participators"][1]["invitationState"] = 1  # the host invites the bot again
    answer()
    assert len(calls) == 2
    assert bot.said == ["invitation to a 16x16 map: declined (the bot plays 11x11 only)"] * 2
    lost = _lobby(LOBBY_OLD, size=14)  # a decline lost with the connection counts for that invitation only

    def drop(method, arguments=None):
        raise ConnectionResetError("reset by peer")

    bot.filter_invitations({"Lobbies": [lost]}, 10)
    bot.decline_invitations(drop, 10)
    assert bot._decline_tries == {LOBBY_OLD: 1}
    lost["participators"][1]["invitationState"] = 5  # answered in the app, say
    bot.filter_invitations({"Lobbies": [lost]}, 10)
    assert bot._decline_tries == {}


def test_a_declined_lobby_that_leaves_the_list_is_answered_when_it_comes_back():
    """What the live backend does after a decline: the lobby is gone from the next list (8 of the 9 declined on Dec 7).
    A lobby that is gone is forgotten (declined, failed tries), so a new invitation to it is answered again; so is a
    listed lobby whose seat of ours cannot be read."""
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    calls, call = _decline_calls()
    lobby, other = _lobby(LOBBY_BIG, size=16), _lobby(LOBBY_OK)

    def answer(*lobbies):
        bot.filter_invitations({"Lobbies": list(lobbies)}, 10)
        bot.decline_invitations(call, 10)

    answer(lobby)
    answer(lobby)
    assert len(calls) == 1 and bot.declined == {LOBBY_BIG}
    answer(other)  # gone after the decline
    assert bot.declined == set() and bot._declined_at == {}
    answer(lobby)  # invited again
    assert len(calls) == 2
    bot.declined.add(LOBBY_BIG)
    unreadable = {**lobby, "participators": [lobby["participators"][0]]}  # our seat is not listed
    bot.filter_invitations({"Lobbies": [unreadable]}, 10)
    assert bot.declined == set()

    def drop(method, arguments=None):
        raise ConnectionResetError("reset by peer")

    lost = _lobby(LOBBY_OLD, size=14)
    bot.filter_invitations({"Lobbies": [lost]}, 10)
    bot.decline_invitations(drop, 10)
    assert bot._decline_tries == {LOBBY_OLD: 1}
    bot.filter_invitations({"Lobbies": []}, 10)  # gone
    assert bot._decline_tries == {}


def test_a_lobby_still_waiting_long_after_its_decline_is_declined_again(monkeypatch):
    """A host who invites the bot again before the bot reads the list again looks like a decline that has not shown
    yet. A lobby still waiting for our answer REDECLINE_SECONDS after its decline was sent is declined again, at most
    DECLINE_TRIES times a run; a dry run sends nothing and repeats nothing."""
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    calls, call = _decline_calls()
    lobby = _lobby(LOBBY_BIG, size=16)
    now = [1000.0]
    monkeypatch.setattr(rgb.time, "time", lambda: now[0])

    def answer():
        bot.filter_invitations({"Lobbies": [lobby]}, 10)
        bot.decline_invitations(call, 10)

    answer()
    now[0] += rgb.REDECLINE_SECONDS - 1
    answer()
    assert len(calls) == 1  # a decline may take a pass to show
    for n in range(rgb.DECLINE_TRIES + 2):
        now[0] += rgb.REDECLINE_SECONDS
        answer()
        assert len(calls) == 1 + min(n + 1, rgb.DECLINE_TRIES)
    dry = _bot(rgb)
    dry.dry_run = True
    for _ in range(3):
        dry.filter_invitations({"Lobbies": [lobby]}, 10)
        dry.decline_invitations(call, 10)
        now[0] += rgb.REDECLINE_SECONDS
    assert len(dry.said) == 1


def test_the_constructor_sets_what_the_tests_set_by_hand():
    """The tests build the bot without its constructor (no engine, no checkpoint): every attribute _bot sets must
    also be set by RealGameBot.__init__, or the live bot (and every worker) would fail where the tests pass."""
    rgb = pytest.importorskip("tools.real_game_bot")
    import ast
    import inspect
    import textwrap
    tree = ast.parse(textwrap.dedent(inspect.getsource(rgb.RealGameBot.__init__)))
    targets = set()
    for node in ast.walk(tree):
        for t in (node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign)
                  else []):
            for x in (t.elts if isinstance(t, ast.Tuple) else [t]):
                if isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name) and x.value.id == "self":
                    targets.add(x.attr)
    assert set(vars(_bot(rgb))) - {"said", "records", "say", "record"} <= targets
