"""
The daily digest by email, for readers who asked for it and confirmed
their address.

    python -m backend.digest_mail      # Send what is due now (for cron)

The site also checks every minute in a background thread (start). Each
reader's day is claimed in the database before sending, so several
processes never send the same digest twice.
"""

import logging
import os
import threading
import time
from contextlib import closing
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from flask import render_template

from . import account_email, mailer, user_store
from .digest import daily_digest

logger = logging.getLogger(__name__)

CHECK_SECONDS = 60
# A digest missed while the site was asleep or down is still sent this
# much later, but not after.
LATE_SECONDS = 6 * 3600
MAX_ATTEMPTS = 3
# Gmail limits a free account to about 500 emails a day; the rest is left
# for password resets and confirmations.
PER_DAY = int(os.environ.get("DIGESTS_PER_DAY", "400"))

_started = threading.Lock()


# ============================================================
# SETTINGS
# ============================================================

def _connect():
    connection = user_store._connect()
    user_store._connect_emails(connection)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS digest_settings (
            user_id TEXT PRIMARY KEY,
            hour INTEGER NOT NULL,
            timezone TEXT NOT NULL,
            updated_at REAL NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS digest_sends (
            user_id TEXT NOT NULL,
            day TEXT NOT NULL,
            status TEXT NOT NULL,
            attempts INTEGER NOT NULL,
            claimed_at REAL NOT NULL,
            PRIMARY KEY (user_id, day)
        )
        """
    )

    return connection


def clean_timezone(name):
    """A known time zone such as "Asia/Kolkata"; otherwise UTC."""

    try:
        ZoneInfo(str(name))
        return str(name)
    except Exception:  # Unknown names raise several kinds of errors.
        return "UTC"


def subscribe(user_id, hour, timezone, now=None):
    hour = int(hour)

    if not 0 <= hour <= 23:
        raise ValueError("The hour must be between 0 and 23.")

    with closing(_connect()) as connection, connection:
        connection.execute(
            "INSERT INTO digest_settings (user_id, hour, timezone, updated_at) "
            "VALUES (?, ?, ?, ?) ON CONFLICT (user_id) DO UPDATE SET "
            "hour = excluded.hour, timezone = excluded.timezone, "
            "updated_at = excluded.updated_at",
            (user_id, hour, clean_timezone(timezone), now or time.time())
        )


def unsubscribe(user_id):
    with closing(_connect()) as connection, connection:
        connection.execute("DELETE FROM digest_settings WHERE user_id = ?", (user_id,))


def settings(user_id):
    """{"hour", "timezone"} or None if the reader gets no digest."""

    with closing(_connect()) as connection:
        row = connection.execute(
            "SELECT hour, timezone FROM digest_settings WHERE user_id = ?", (user_id,)
        ).fetchone()

    return {"hour": row[0], "timezone": row[1]} if row else None


# ============================================================
# WHO IS DUE
# ============================================================

def due_day(hour, timezone, updated_at, now):
    """
    The reader's date ("2026-12-23") whose digest should be sent now, or
    None. Choosing 8:00 in the afternoon means from tomorrow on.
    """

    local = datetime.fromtimestamp(now, ZoneInfo(timezone))

    for day in (local, local - timedelta(days=1)):
        scheduled = day.replace(hour=hour, minute=0, second=0, microsecond=0).timestamp()

        if 0 <= now - scheduled < LATE_SECONDS and updated_at <= scheduled:
            return day.date().isoformat()

    return None


def _subscribers():
    with closing(_connect()) as connection:
        return connection.execute(
            "SELECT d.user_id, e.email, d.hour, d.timezone, d.updated_at "
            "FROM digest_settings d JOIN emails e ON e.user_id = d.user_id "
            "WHERE e.verified_at IS NOT NULL ORDER BY d.user_id"
        ).fetchall()


def _claim(user_id, day, now):
    """True for the one caller that may send this digest."""

    with closing(_connect()) as connection, connection:
        return connection.execute(
            "INSERT INTO digest_sends (user_id, day, status, attempts, claimed_at) "
            "VALUES (?, ?, 'sending', 1, ?) ON CONFLICT (user_id, day) DO UPDATE SET "
            "status = 'sending', attempts = digest_sends.attempts + 1, "
            "claimed_at = excluded.claimed_at "
            "WHERE digest_sends.status = 'failed' AND digest_sends.attempts < ?",
            (user_id, day, now, MAX_ATTEMPTS)
        ).rowcount > 0


def _finish(user_id, day, status):
    with closing(_connect()) as connection, connection:
        connection.execute(
            "UPDATE digest_sends SET status = ? WHERE user_id = ? AND day = ?",
            (status, user_id, day)
        )


def _sent_last_day(now):
    with closing(_connect()) as connection:
        return connection.execute(
            "SELECT COUNT(*) FROM digest_sends "
            "WHERE claimed_at > ? AND status IN ('sent', 'sending', 'unknown')",
            (now - 86400,)
        ).fetchone()[0]


# ============================================================
# SENDING
# ============================================================

def message_for(app, user_id, email):
    """The email, or None if there is nothing to tell the reader."""

    content = daily_digest(user_id)

    if not (content["top"] or content["followed"] or content["big"]):
        return None

    with app.test_request_context(base_url=account_email.public_url()):
        link = account_email.site_link(
            "unsubscribe", token=account_email.unsubscribe_token(user_id)
        )
        values = {"digest": content, "user": user_id, "unsubscribe": link}

        return mailer.build(
            email, "Your NewsSphere digest",
            render_template("email/digest.txt", **values),
            render_template("email/digest.html", **values),
            unsubscribe=link,
        )


def send_due(app, now=None):
    """Send every digest that is due. Returns how many were sent."""

    if not mailer.configured():
        return 0

    now = time.time() if now is None else now
    left = PER_DAY - _sent_last_day(now)
    sent = 0

    for user_id, email, hour, timezone, updated_at in _subscribers():
        day = due_day(hour, timezone, updated_at, now)

        if day is None:
            continue

        if left <= 0:
            logger.warning("The daily limit of %d digests is reached", PER_DAY)
            break

        if not _claim(user_id, day, now):
            continue

        try:
            message = message_for(app, user_id, email)

            if message is None:
                _finish(user_id, day, "empty")
                continue

            mailer.send(message)
        except mailer.MailError as error:
            logger.error("Digest not sent: %s", error)
            _finish(user_id, day, "failed" if error.retry else "unknown")
        except Exception:
            logger.exception("Digest failed")
            _finish(user_id, day, "failed")
        else:
            _finish(user_id, day, "sent")
            sent += 1
            left -= 1

    return sent


def start(app):
    """Check for due digests in the background, once per process."""

    if not _started.acquire(blocking=False):
        return

    def run():
        while True:
            try:
                send_due(app)
            except Exception:
                logger.exception("Checking for due digests failed")

            time.sleep(CHECK_SECONDS)

    threading.Thread(target=run, daemon=True, name="digests").start()


if __name__ == "__main__":
    from .app import app as site

    print(f"Digests sent: {send_due(site)}")
