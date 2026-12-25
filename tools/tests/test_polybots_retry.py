"""tools/polybots_retry.py: transient server errors are retried per request, writes never are."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools import polybots_retry as R  # noqa: E402


class HTTPError(Exception):
    def __init__(self, status):
        super().__init__(f"{status} error for url https://example/?token=SECRET")
        self.response = type("Resp", (), {"status_code": status})()


class ProtocolError(RuntimeError):
    pass


class FakeSocket:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def make_classes(post_errors=(), enter_errors=(), invoke_errors=(), wait_errors=()):
    """Fresh fake Account / ReadHub classes whose methods raise the given errors in order, then succeed."""
    log = {"post": 0, "enter": 0, "hub_enter": 0, "invoke": [], "wait": 0}
    post_q, enter_q, invoke_q, wait_q = map(list, (post_errors, enter_errors, invoke_errors, wait_errors))

    class Account:
        def __enter__(self):
            log["enter"] += 1
            if enter_q:
                raise enter_q.pop(0)
            return self

        def post(self, path, payload):
            log["post"] += 1
            if post_q:
                raise post_q.pop(0)
            return {"ok": path}

    class ReadHub:
        def __init__(self):
            self.socket, self.buffer, self.activity_pending = FakeSocket(), "partial", False

        def __enter__(self):
            log["hub_enter"] += 1
            self.socket = FakeSocket()
            return self

        def invoke(self, method, arguments=None):
            log["invoke"].append(method)
            if invoke_q and method != "SubscribeToParticipatingGameSummaries":
                raise invoke_q.pop(0)
            return {"method": method}

        def wait_for_activity(self, seconds=2.0):
            log["wait"] += 1
            if wait_q:
                raise wait_q.pop(0)
            return False

    return Account, ReadHub, log


def install(*errors, **kw):
    Account, ReadHub, log = make_classes(*errors, **kw)
    said, slept = [], []
    R.install(Account, ReadHub, say=said.append, sleep=slept.append, rand=lambda: 0.0)
    return Account, ReadHub, log, said, slept


class TransientTest(unittest.TestCase):
    def test_statuses(self):
        self.assertTrue(R.transient(HTTPError(503)))
        self.assertTrue(R.transient(HTTPError(429)))
        self.assertFalse(R.transient(HTTPError(401)))
        self.assertFalse(R.transient(HTTPError(404)))
        self.assertTrue(R.transient(ProtocolError("Hub negotiation HTTP status 503")))
        self.assertFalse(R.transient(ProtocolError("Hub negotiation HTTP status 401")))

    def test_connection_errors(self):
        self.assertTrue(R.transient(ProtocolError("Hub connection closed")))
        self.assertTrue(R.transient(ConnectionResetError()))
        self.assertTrue(R.transient(TimeoutError()))
        self.assertFalse(R.transient(ProtocolError("Unapproved negotiation destination")))
        self.assertFalse(R.transient(ProtocolError("Method outside read-only allowlist")))
        self.assertFalse(R.transient(RuntimeError("backend authentication rejected")))
        self.assertFalse(R.transient(ValueError("game identity mismatch")))


class AccountRetryTest(unittest.TestCase):
    def test_read_retried_until_it_works(self):
        Account, _, log, said, slept = install(post_errors=[HTTPError(503), HTTPError(502)])
        self.assertEqual(Account().post("/p", {}), {"ok": "/p"})
        self.assertEqual(log["post"], 3)
        self.assertEqual(slept, [1.0, 2.0])
        first = json.loads(said[0])
        self.assertEqual((first["op"], first["status"], first["attempt"]), ("read game", 503, 1))
        self.assertNotIn("SECRET", " ".join(said))  # error messages (URLs, tokens) are never printed

    def test_read_gives_up_after_the_last_attempt(self):
        Account, _, log, _, _ = install(post_errors=[HTTPError(503)] * 10)
        with self.assertRaises(HTTPError):
            Account().post("/p", {})
        self.assertEqual(log["post"], R.READ_ATTEMPTS)

    def test_non_transient_raised_at_once(self):
        Account, _, log, said, _ = install(post_errors=[HTTPError(401)])
        with self.assertRaises(HTTPError):
            Account().post("/p", {})
        self.assertEqual((log["post"], said), (1, []))

    def test_login_retried(self):
        Account, _, log, _, _ = install(enter_errors=[HTTPError(503), ProtocolError("Hub negotiation HTTP status 503")])
        a = Account()
        self.assertIs(a.__enter__(), a)
        self.assertEqual(log["enter"], 3)

    def test_login_rejection_not_retried(self):
        Account, _, log, _, _ = install(enter_errors=[RuntimeError("backend authentication rejected")])
        with self.assertRaises(RuntimeError):
            Account().__enter__()
        self.assertEqual(log["enter"], 1)

    def test_install_twice_is_a_no_op(self):
        Account, ReadHub, log = make_classes(post_errors=[HTTPError(503)] * 10)
        for _ in range(2):
            R.install(Account, ReadHub, say=lambda s: None, sleep=lambda s: None)
        with self.assertRaises(HTTPError):
            Account().post("/p", {})
        self.assertEqual(log["post"], R.READ_ATTEMPTS)  # not READ_ATTEMPTS squared


class HubRetryTest(unittest.TestCase):
    def test_read_after_broken_connection_reconnects(self):
        _, ReadHub, log, said, _ = install(invoke_errors=[ProtocolError("Hub connection closed")])
        hub = ReadHub()
        old = hub.socket
        self.assertEqual(hub.invoke("GetGameSummariesByParticipation"), {"method": "GetGameSummariesByParticipation"})
        self.assertTrue(old.closed)
        self.assertEqual(log["hub_enter"], 1)
        self.assertEqual(hub.buffer, "")
        self.assertTrue(hub.activity_pending)
        self.assertEqual(log["invoke"], ["GetGameSummariesByParticipation", "SubscribeToParticipatingGameSummaries",
                                         "GetGameSummariesByParticipation"])

    def test_invocation_failure_retried_on_the_same_socket(self):
        _, ReadHub, log, _, _ = install(invoke_errors=[ProtocolError("Hub invocation failed; server detail suppressed")])
        hub = ReadHub()
        hub.invoke("GetLobbiesInvitations")
        self.assertEqual(log["hub_enter"], 0)
        self.assertEqual(log["invoke"], ["GetLobbiesInvitations", "GetLobbiesInvitations"])

    def test_writes_never_retried(self):
        for method in ("SendCommand", "AcceptFriendRequest", "RespondToLobbyInvitation"):
            _, ReadHub, log, said, _ = install(invoke_errors=[ProtocolError("Hub connection closed")])
            with self.assertRaises(ProtocolError):
                ReadHub().invoke(method, [{}])
            self.assertEqual((log["invoke"], log["hub_enter"], said), ([method], 0, []))

    def test_idle_break_reconnects_instead_of_ending_the_session(self):
        _, ReadHub, log, said, _ = install(wait_errors=[ProtocolError("Server closed hub connection")])
        hub = ReadHub()
        self.assertTrue(hub.wait_for_activity(2.0))
        self.assertEqual(log["hub_enter"], 1)
        self.assertEqual(json.loads(said[0])["op"], "hub idle")
        self.assertFalse(hub.wait_for_activity(2.0))  # the next idle wait is the plain one again

    def test_idle_non_transient_raised(self):
        _, ReadHub, _, _, _ = install(wait_errors=[ValueError("bad frame")])
        with self.assertRaises(ValueError):
            ReadHub().wait_for_activity(2.0)


if __name__ == "__main__":
    unittest.main()
