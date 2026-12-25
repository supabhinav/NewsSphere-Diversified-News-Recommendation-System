"""
Protection for the forms: CSRF tokens and a limit on failed logins.
"""

import hmac
import secrets
import threading
import time
from collections import defaultdict, deque

from flask import abort, request, session


# ============================================================
# CSRF
# ============================================================

# Mail programs send the one-click unsubscribe themselves, without a
# session; the signed token in its address is the permission.
CSRF_EXEMPT = {"unsubscribe"}


def csrf_token():
    """
    The token for this session, made on first use. Every form sends it
    back, so another site cannot submit a form in the user's name.
    """

    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_urlsafe(32)

    return session["csrf_token"]


def check_csrf():
    """
    Called before every request: reject a POST without the right token.
    """

    if request.method != "POST" or request.endpoint in CSRF_EXEMPT:
        return

    expected = session.get("csrf_token")
    sent = request.form.get("csrf_token", "")

    if not expected or not hmac.compare_digest(expected, sent):
        abort(400, "The form has expired. Please reload the page.")


# ============================================================
# FAILED LOGINS
# ============================================================

class LoginLimiter:
    """
    At most `attempts` failed logins per username and per address in
    `window` seconds. Kept in memory: it is reset by a restart.
    """

    def __init__(self, attempts=5, window=300, clock=time.monotonic):
        self.attempts = attempts
        self.window = window
        self.clock = clock
        self.failures = defaultdict(deque)
        self.lock = threading.Lock()

    def _recent(self, key):
        times = self.failures[key]
        limit = self.clock() - self.window

        while times and times[0] < limit:
            times.popleft()

        if not times:
            del self.failures[key]

        return times

    def blocked(self, *keys):
        with self.lock:
            return any(len(self._recent(key)) >= self.attempts for key in keys)

    def failed(self, *keys):
        with self.lock:
            for key in keys:
                self.failures[key].append(self.clock())

    def succeeded(self, *keys):
        with self.lock:
            for key in keys:
                self.failures.pop(key, None)
