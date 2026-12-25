"""
"Continue with Google": OpenID Connect, authorization code flow with PKCE.

An account is linked to Google's permanent user ID ("sub"), never matched by
email address: anyone can type any address in their profile, so matching by
address would let them into, or capture, somebody else's account.
"""

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from contextlib import closing
from urllib.parse import urlencode

import requests

from . import user_store

AUTHORIZE_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
ISSUERS = ("https://accounts.google.com", "accounts.google.com")
TIMEOUT_SECONDS = 10
# How long a reader may take at Google, and to choose a username after it.
FLOW_SECONDS = 15 * 60
CLOCK_SKEW_SECONDS = 60


class GoogleError(Exception):
    """Signing in with Google did not work."""


def configured():
    return bool(os.environ.get("GOOGLE_CLIENT_ID")
                and os.environ.get("GOOGLE_CLIENT_SECRET"))


# ============================================================
# TALKING TO GOOGLE
# ============================================================

def begin(redirect_uri, intent, user_id=None):
    """
    Returns (address at Google, flow). The flow is kept in the reader's
    session and proves that the answer belongs to this browser.
    """

    flow = {
        "state": secrets.token_urlsafe(24),
        "nonce": secrets.token_urlsafe(24),
        "verifier": secrets.token_urlsafe(48),
        "intent": intent,
        "user": user_id,
        "at": time.time(),
    }
    digest = hashlib.sha256(flow["verifier"].encode("ascii")).digest()

    return AUTHORIZE_URL + "?" + urlencode({
        "client_id": os.environ["GOOGLE_CLIENT_ID"],
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "state": flow["state"],
        "nonce": flow["nonce"],
        "code_challenge": base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii"),
        "code_challenge_method": "S256",
        "prompt": "select_account",
    }), flow


def finish(flow, state, code, redirect_uri):
    """
    Exchange the code for who signed in: {"id", "email"}, where email is ""
    unless Google verified it. Raises GoogleError.
    """

    if not flow or time.time() - flow["at"] > FLOW_SECONDS:
        raise GoogleError("The sign-in took too long.")

    if not state or not hmac.compare_digest(flow["state"].encode(), state.encode()):
        raise GoogleError("The answer does not belong to this browser.")

    if not code:
        raise GoogleError("Google sent no code.")

    try:
        response = requests.post(TOKEN_URL, timeout=TIMEOUT_SECONDS, data={
            "grant_type": "authorization_code",
            "code": code,
            "client_id": os.environ["GOOGLE_CLIENT_ID"],
            "client_secret": os.environ["GOOGLE_CLIENT_SECRET"],
            "redirect_uri": redirect_uri,
            "code_verifier": flow["verifier"],
        })
        token = response.json().get("id_token") if response.status_code == 200 else None
    except (requests.RequestException, ValueError) as error:
        raise GoogleError(f"Google could not be reached: {type(error).__name__}")

    if not token:
        raise GoogleError(f"Google refused the code (status {response.status_code}).")

    claims = read_claims(token, flow["nonce"])

    return {
        "id": str(claims["sub"]),
        "email": claims.get("email", "") if claims.get("email_verified") is True else "",
    }


def read_claims(token, nonce, now=None):
    """
    The claims of an ID token that came straight from Google's token
    address. That HTTPS connection vouches for the token (OpenID Connect
    Core 3.1.3.7), so its signature is not checked again. Never use this
    for a token received from a browser.
    """

    now = time.time() if now is None else now

    try:
        payload = token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        valid = (
            claims["iss"] in ISSUERS
            and claims["aud"] == os.environ["GOOGLE_CLIENT_ID"]
            and float(claims["exp"]) > now - CLOCK_SKEW_SECONDS
            and hmac.compare_digest(str(claims["nonce"]), nonce)
            and bool(claims["sub"])
        )
    except (IndexError, KeyError, TypeError, ValueError) as error:
        raise GoogleError(f"Google's answer could not be read: {type(error).__name__}")

    if not valid:
        raise GoogleError("Google's answer is not for this sign-in.")

    return claims


# ============================================================
# LINKED ACCOUNTS
# ============================================================

def _connect():
    connection = user_store._connect()
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS google_accounts (
            google_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL UNIQUE,
            has_password INTEGER NOT NULL,
            linked_at REAL NOT NULL
        )
        """
    )

    return connection


def user_of(google_id):
    with closing(_connect()) as connection:
        row = connection.execute(
            "SELECT user_id FROM google_accounts WHERE google_id = ?", (google_id,)
        ).fetchone()

    return row[0] if row else None


def link(user_id, google_id, has_password=True):
    """
    False if that Google account, or this reader, is already linked.
    """

    with closing(_connect()) as connection, connection:
        return connection.execute(
            "INSERT INTO google_accounts (google_id, user_id, has_password, linked_at) "
            "VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
            (google_id, user_id, int(has_password), time.time())
        ).rowcount > 0


def status(user_id):
    """
    {"linked", "has_password"}. An account made with Google has no password
    the reader knows until they set one by email.
    """

    with closing(_connect()) as connection:
        row = connection.execute(
            "SELECT has_password FROM google_accounts WHERE user_id = ?", (user_id,)
        ).fetchone()

    return {"linked": row is not None, "has_password": row is None or bool(row[0])}


def password_was_set(user_id):
    with closing(_connect()) as connection, connection:
        connection.execute(
            "UPDATE google_accounts SET has_password = 1 WHERE user_id = ?", (user_id,)
        )


def unlink(user_id):
    """
    False if nothing was unlinked: without a password the reader could
    not log in again.
    """

    with closing(_connect()) as connection, connection:
        return connection.execute(
            "DELETE FROM google_accounts WHERE user_id = ? AND has_password = 1",
            (user_id,)
        ).rowcount > 0
