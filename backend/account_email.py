"""
Emails about an account: the links in them, and verification and password
reset messages.

Links carry a signed token instead of a database row. A reset link holds a
stamp of the current password, so it stops working once it has been used.
"""

import hashlib
import hmac
import os

from flask import current_app, render_template, url_for
from itsdangerous import BadData, URLSafeSerializer, URLSafeTimedSerializer

from . import mailer, user_store

VERIFY_SECONDS = 24 * 3600
RESET_SECONDS = 30 * 60


def public_url():
    """
    The site's address for links in emails and for Google. Never taken from
    the request: its Host header can be forged, which would put another
    site's address in a password reset email.
    """

    if os.environ.get("PUBLIC_URL"):
        return os.environ["PUBLIC_URL"].rstrip("/")

    if os.environ.get("SPACE_HOST"):  # Set by Hugging Face.
        return "https://" + os.environ["SPACE_HOST"]

    return "http://127.0.0.1:5000"


def site_link(endpoint, **values):
    with current_app.test_request_context(base_url=public_url()):
        return url_for(endpoint, _external=True, **values)


def password_stamp(user_id):
    """
    Changes whenever the password does. Kept in every session, so changing
    the password logs out all other devices. None if there is no account.
    """

    stored = user_store.password_hash(user_id)

    if stored is None:
        return None

    return hmac.new(
        str(current_app.secret_key).encode(), stored.encode(), hashlib.sha256
    ).hexdigest()[:32]


# ============================================================
# TOKENS
# ============================================================

def _timed(purpose):
    return URLSafeTimedSerializer(current_app.secret_key, salt="newssphere-" + purpose)


def _read(purpose, token, seconds):
    try:
        return _timed(purpose).loads(token, max_age=seconds)
    except BadData:
        return None


def verify_token(user_id, email):
    return _timed("verify").dumps([user_id, email])


def read_verify_token(token):
    """(user_id, email) or None."""
    found = _read("verify", token, VERIFY_SECONDS)
    return tuple(found) if found else None


def reset_token(user_id, email):
    return _timed("reset").dumps([user_id, email, password_stamp(user_id)])


def read_reset_token(token):
    """
    The user_id, or None if the link is old, was used, or the address is
    no longer the reader's.
    """

    found = _read("reset", token, RESET_SECONDS)

    if not found:
        return None

    user_id, email, stamp = found

    if stamp != password_stamp(user_id) or email != user_store.verified_email(user_id):
        return None

    return user_id


def unsubscribe_token(user_id):
    return URLSafeSerializer(
        current_app.secret_key, salt="newssphere-unsubscribe"
    ).dumps(user_id)


def read_unsubscribe_token(token):
    try:
        return URLSafeSerializer(
            current_app.secret_key, salt="newssphere-unsubscribe"
        ).loads(token)
    except BadData:
        return None


# ============================================================
# MESSAGES
# ============================================================

def _send(to, subject, **content):
    mailer.send_later(mailer.build(
        to, subject,
        render_template("email/action.txt", **content),
        render_template("email/action.html", heading=subject, **content),
    ))


def send_verification(user_id, email):
    _send(
        email, "Confirm your email for NewsSphere",
        user=user_id,
        text="Confirm that this address belongs to your NewsSphere account.",
        button="Confirm my email",
        link=site_link("confirm_email", token=verify_token(user_id, email)),
        expires="24 hours",
    )


def send_reset(user_id, email):
    _send(
        email, "Choose a new NewsSphere password",
        user=user_id,
        text="Use this link to choose a new password for your NewsSphere account.",
        button="Choose a new password",
        link=site_link("reset_password", token=reset_token(user_id, email)),
        expires="30 minutes",
    )


def send_password_changed(user_id):
    email = user_store.verified_email(user_id)

    if email and mailer.configured():
        _send(
            email, "Your NewsSphere password was changed",
            user=user_id,
            text="Your password was changed and your other devices were logged out. "
                 "If this was not you, choose a new password now.",
            button="Choose a new password",
            link=site_link("forgot_password"),
            expires="",
        )
