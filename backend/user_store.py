"""
User accounts (users.json) and article clicks (SQLite).
"""

import hmac
import json
import os
import sqlite3
import threading
import time
from contextlib import closing

import numpy as np
from werkzeug.security import check_password_hash, generate_password_hash


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

USERS_PATH = os.path.join(BASE_DIR, "data", "users.json")
CLICKS_PATH = os.path.join(BASE_DIR, "data", "newsphere.db")

HASH_PREFIXES = ("pbkdf2:", "scrypt:")

_users_lock = threading.Lock()


# ============================================================
# ACCOUNTS
# ============================================================

def load_users():
    """
    Errors are raised on purpose: treating an unreadable file as
    empty would overwrite every account at the next sign-up.
    """

    if not os.path.exists(USERS_PATH):
        return {}

    with open(USERS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_users(users):
    os.makedirs(os.path.dirname(USERS_PATH), exist_ok=True)

    temporary_path = USERS_PATH + ".tmp"

    with open(temporary_path, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=4)

    os.replace(temporary_path, USERS_PATH)


def authenticate(username, password):
    """
    Return True if the password is correct. Passwords saved as plain
    text by older versions are replaced with a hash on login.
    """

    with _users_lock:
        users = load_users()
        stored = users.get(username)

        if stored is None:
            return False

        stored = str(stored)

        if stored.startswith(HASH_PREFIXES):
            return check_password_hash(stored, password)

        if not hmac.compare_digest(
            stored.encode("utf-8"),
            password.encode("utf-8")
        ):
            return False

        users[username] = generate_password_hash(password)
        save_users(users)

        return True


def register(username, password):
    """
    Create an account. Returns False if the username is taken.
    """

    with _users_lock:
        users = load_users()

        if username in users:
            return False

        users[username] = generate_password_hash(password)
        save_users(users)

        return True


# ============================================================
# CLICKS
# ============================================================

def _connect():
    os.makedirs(os.path.dirname(CLICKS_PATH), exist_ok=True)

    connection = sqlite3.connect(CLICKS_PATH, timeout=10)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS clicks (
            id INTEGER PRIMARY KEY,
            user_id TEXT NOT NULL,
            news_id TEXT NOT NULL,
            clicked_at REAL NOT NULL,
            embedding BLOB,
            UNIQUE (user_id, news_id)
        )
        """
    )

    return connection


def add_click(user_id, news_id, embedding=None):
    """
    Record that a user read an article. Returns False if it was
    already recorded. The embedding is stored with the click because
    live articles are eventually removed.
    """

    blob = (
        None
        if embedding is None
        else np.asarray(embedding, dtype=np.float32).tobytes()
    )

    with closing(_connect()) as connection, connection:
        cursor = connection.execute(
            "INSERT OR IGNORE INTO clicks "
            "(user_id, news_id, clicked_at, embedding) "
            "VALUES (?, ?, ?, ?)",
            (user_id, news_id, time.time(), blob)
        )

        return cursor.rowcount > 0


def get_clicks(user_id):
    """
    Return [(news_id, embedding or None), ...], oldest first.
    """

    with closing(_connect()) as connection:
        rows = connection.execute(
            "SELECT news_id, embedding FROM clicks "
            "WHERE user_id = ? ORDER BY id",
            (user_id,)
        ).fetchall()

    return [
        (
            news_id,
            None if blob is None else np.frombuffer(blob, dtype=np.float32)
        )
        for news_id, blob in rows
    ]


def get_click_counts():
    """
    Return news_id -> number of users who read it.
    """

    with closing(_connect()) as connection:
        return dict(
            connection.execute(
                "SELECT news_id, COUNT(*) FROM clicks GROUP BY news_id"
            ).fetchall()
        )
