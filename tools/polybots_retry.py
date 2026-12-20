"""Retries for the live bot's server calls (tools/real_game_bot.py), so one failed request no longer ends the session.

polybots-client gives up on the whole session at the first error anywhere (client.run catches it, sleeps 30 s, logs in
again). While polytopia-prod.net answers about a third of its requests with 503 (as on 2026-12-20), nearly every
session dies before it has read all games, and the bot plays nothing. install() patches the client's classes so:

- Account.__enter__ (Steam ticket, login, hub negotiation, websocket): up to LOGIN_ATTEMPTS tries on a transient error.
- Account.post (the read-only game state read): up to READ_ATTEMPTS tries on a transient error.
- ReadHub.invoke for the read-only hub methods (READ_METHODS): retried on the same socket after a server-side
  "invocation failed", or after reconnecting the hub when the connection broke. Writes (SendCommand, accepting a
  friend or a lobby) are never retried: the client sends each command at most once (its journal), and that stays so.
- ReadHub.wait_for_activity: a broken connection while idle reconnects the hub instead of ending the session.

When the retries run out the error goes to the client as before (its 30 s restart). Transient: HTTP 429/5xx, a
dropped or timed-out connection, the hub's own connection errors. Anything else (401, "authentication rejected", a
malformed reply) is raised at once. Retry lines carry only the operation, the error type and the HTTP status:
transport errors can carry credentials, so their messages are never printed.
"""

from __future__ import annotations

import json
import random
import re
import time

TRANSIENT_STATUS = {429, 500, 502, 503, 504}
READ_METHODS = {"GetGameSummariesByParticipation", "SubscribeToParticipatingGameSummaries", "GetFriends",
                "GetLobbiesInvitations", "GetLobby"}
LOGIN_ATTEMPTS = 4
READ_ATTEMPTS = 4
HUB_ATTEMPTS = 3
BASE_DELAY = 1.0  # seconds; doubled per attempt, plus up to 50% jitter
MAX_DELAY = 8.0


def _status(error):
    """The HTTP status of a requests HTTPError or of the hub's "Hub negotiation HTTP status N", else None."""
    response = getattr(error, "response", None)
    code = getattr(response, "status_code", None)
    if isinstance(code, int):
        return code
    m = re.search(r"HTTP status (\d{3})", str(error)) if type(error).__name__ == "ProtocolError" else None
    return int(m.group(1)) if m else None


def transient(error) -> bool:
    """Whether a failed request is worth trying again: the server or the connection, not the request itself."""
    name = type(error).__name__
    status = _status(error)
    if status is not None:
        return status in TRANSIENT_STATUS
    if name == "HTTPError":
        return False  # an HTTP error without a status: unknown, do not retry
    if name == "ProtocolError" and any(w in str(error) for w in ("Unapproved", "allowlist", "redirects", "Missing")):
        return False  # the hub refusing a destination or a method: a retry gets the same answer
    if name in ("ConnectionError", "Timeout", "ConnectTimeout", "ReadTimeout", "ChunkedEncodingError",
                "ProtocolError", "HubTimeout", "TimeoutError", "SSLError"):
        return True
    return name.startswith("WebSocket") or isinstance(error, (ConnectionError, OSError))


def _delay(attempt: int, rand=random.random) -> float:
    return min(MAX_DELAY, BASE_DELAY * 2 ** (attempt - 1)) * (1.0 + 0.5 * rand())


def install(account_cls, hub_cls, say=print, sleep=time.sleep, rand=random.random):
    """Patch polybots_client.account.Account and polybots_client.signalr_read.ReadHub (or test fakes) in place. Safe to
    call twice (the second call does nothing). `say` gets one JSON line per retry: {"event": "retry", ...}."""
    if getattr(account_cls, "_polyai_retry", False):
        return

    def note(op, error, attempt, wait):
        status = _status(error)
        say(json.dumps({"event": "retry", "op": op, "error_type": type(error).__name__, "status": status,
                        "attempt": attempt, "wait_s": round(wait, 1)}))

    def retried(op, attempts, fn, should_retry=transient, between=None):
        for attempt in range(1, attempts + 1):
            try:
                return fn()
            except Exception as e:  # noqa: BLE001 - re-raised unless transient
                if attempt == attempts or not should_retry(e):
                    raise
                wait = _delay(attempt, rand)
                note(op, e, attempt, wait)
                sleep(wait)
                if between is not None:
                    between(e)

    enter, post = account_cls.__enter__, account_cls.post

    def account_enter(self):
        return retried("login", LOGIN_ATTEMPTS, lambda: enter(self))

    def account_post(self, path, payload):
        return retried("read game", READ_ATTEMPTS, lambda: post(self, path, payload))

    hub_enter, invoke, wait_for_activity = hub_cls.__enter__, hub_cls.invoke, hub_cls.wait_for_activity

    def reconnect(self):
        """A fresh negotiation and websocket on the same hub object (the bot keeps references to it)."""
        try:
            if self.socket:
                self.socket.close()
        except Exception:  # noqa: BLE001
            pass
        self.socket, self.buffer = None, ""
        retried("reconnect", LOGIN_ATTEMPTS, lambda: hub_enter(self))
        self.activity_pending = True  # look at the games at once: a notification may have been missed
        try:  # the game-summary notifications belong to the old connection; polling covers a failure here
            invoke(self, "SubscribeToParticipatingGameSummaries")
        except Exception:  # noqa: BLE001
            pass

    def hub_invoke(self, method, arguments=None):
        if method not in READ_METHODS:
            return invoke(self, method, arguments)

        def after(error):
            if "invocation failed" not in str(error):  # the connection broke (not the server refusing the call)
                reconnect(self)

        return retried(f"hub {method}", HUB_ATTEMPTS, lambda: invoke(self, method, arguments), between=after)

    def hub_wait(self, seconds=2.0):
        try:
            return wait_for_activity(self, seconds)
        except Exception as e:  # noqa: BLE001
            if not transient(e):
                raise
            wait = _delay(1, rand)
            note("hub idle", e, 1, wait)
            sleep(wait)
            reconnect(self)
            return True

    account_cls.__enter__, account_cls.post = account_enter, account_post
    hub_cls.invoke, hub_cls.wait_for_activity = hub_invoke, hub_wait
    hub_cls._polyai_reconnect = reconnect
    account_cls._polyai_retry = True


def install_client(say=print):
    """install() on the real polybots-client classes."""
    from polybots_client.account import Account
    from polybots_client.signalr_read import ReadHub

    install(Account, ReadHub, say=say)
