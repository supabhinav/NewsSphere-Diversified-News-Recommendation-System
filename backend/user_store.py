"""
Readers' data: accounts, clicks, chosen topics, About me, email and photo, followed
stories and assistant questions.

Kept in SQLite (accounts in users.json) by default, or in Postgres when
DATABASE_URL is set (see storage.py); then accounts are a table too.
"""

import hmac
import json
import os
import re
import threading
import time
from contextlib import closing

import numpy as np
from werkzeug.security import check_password_hash, generate_password_hash

from . import storage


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


def _stored_hash(username):
    if not storage.using_postgres():
        return load_users().get(username)

    with closing(_connect()) as connection:
        row = connection.execute(
            "SELECT password_hash FROM users WHERE username = ?", (username,)
        ).fetchone()

    return row[0] if row else None


def _set_hash(username, password_hash):
    if not storage.using_postgres():
        users = load_users()
        users[username] = password_hash
        save_users(users)
        return

    with closing(_connect()) as connection, connection:
        connection.execute(
            "UPDATE users SET password_hash = ? WHERE username = ?",
            (password_hash, username)
        )


def _add_user(username, password_hash):
    """False if the username is taken."""

    if not storage.using_postgres():
        users = load_users()

        if username in users:
            return False

        users[username] = password_hash
        save_users(users)
        return True

    with closing(_connect()) as connection, connection:
        # The primary key makes this safe with several processes.
        return connection.execute(
            "INSERT INTO users (username, password_hash, created_at) "
            "VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
            (username, password_hash, time.time())
        ).rowcount > 0


def authenticate(username, password):
    """
    Return True if the password is correct. Passwords saved as plain
    text by older versions are replaced with a hash on login.
    """

    # Checking a hash is slow on purpose, so it is done outside the lock:
    # every request reads an account (password_hash) and would wait.
    stored = password_hash(username)

    if stored is None:
        return False

    if stored.startswith(HASH_PREFIXES):
        return check_password_hash(stored, password)

    if not hmac.compare_digest(
        stored.encode("utf-8"),
        password.encode("utf-8")
    ):
        return False

    set_password(username, password)

    return True


def password_hash(username):
    """The stored hash, or None if there is no such account."""

    with _users_lock:
        stored = _stored_hash(username)

    return None if stored is None else str(stored)


def set_password(username, password):
    """Replace the password without checking the old one."""

    new_hash = generate_password_hash(password)

    with _users_lock:
        _set_hash(username, new_hash)


def register(username, password):
    """
    Create an account. Returns False if the username is taken.
    """

    with _users_lock:
        return _add_user(username, generate_password_hash(password))


PASSWORD_MIN_LENGTH = 8


def change_password(username, current, new):
    """
    Replace the password, if `current` is right. Returns True if changed.
    """

    if not authenticate(username, current):
        return False

    set_password(username, new)

    return True


# ============================================================
# CLICKS
# ============================================================

def _connect():
    connection = storage.connect(CLICKS_PATH)

    if storage.using_postgres():
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                password_hash TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )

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

    # Databases made by earlier versions do not have these columns.
    for column in ("title", "category"):
        connection.add_column("clicks", column, "TEXT")

    return connection


def add_click(user_id, news_id, embedding=None, title=None, category=None):
    """
    Record that a user read an article. Returns False if it was
    already recorded. The embedding, title and category are stored with
    the click because live articles are eventually removed.
    """

    blob = (
        None
        if embedding is None
        else np.asarray(embedding, dtype=np.float32).tobytes()
    )

    with closing(_connect()) as connection, connection:
        cursor = connection.execute(
            "INSERT INTO clicks "
            "(user_id, news_id, clicked_at, embedding, title, category) "
            "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
            (user_id, news_id, time.time(), blob, title, category)
        )

        return cursor.rowcount > 0


def get_clicks(user_id):
    """
    Return [(news_id, embedding or None, article), ...], oldest first.
    The article is a dict with the title and category.
    """

    with closing(_connect()) as connection:
        rows = connection.execute(
            "SELECT news_id, embedding, title, category FROM clicks "
            "WHERE user_id = ? ORDER BY id",
            (user_id,)
        ).fetchall()

    return [
        (
            news_id,
            None if blob is None else np.frombuffer(blob, dtype=np.float32),
            {"Title": title, "Category": category}
        )
        for news_id, blob, title, category in rows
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


# ============================================================
# TOPICS CHOSEN AT SIGN-UP
# ============================================================

def _connect_topics(connection):
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS topics (
            user_id TEXT NOT NULL,
            topic TEXT NOT NULL,
            PRIMARY KEY (user_id, topic)
        )
        """
    )


def set_topics(user_id, topics):
    with closing(_connect()) as connection, connection:
        _connect_topics(connection)
        connection.execute("DELETE FROM topics WHERE user_id = ?", (user_id,))
        connection.executemany(
            "INSERT INTO topics (user_id, topic) VALUES (?, ?) ON CONFLICT DO NOTHING",
            [(user_id, topic) for topic in topics]
        )


def get_topics(user_id):
    with closing(_connect()) as connection:
        _connect_topics(connection)
        return [
            topic
            for (topic,) in connection.execute(
                "SELECT topic FROM topics WHERE user_id = ? ORDER BY rowid",
                (user_id,)
            )
        ]


def _connect_languages(connection):
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS languages (
            user_id TEXT NOT NULL,
            language TEXT NOT NULL,
            PRIMARY KEY (user_id, language)
        )
        """
    )


def set_languages(user_id, languages):
    with closing(_connect()) as connection, connection:
        _connect_languages(connection)
        connection.execute("DELETE FROM languages WHERE user_id = ?", (user_id,))
        connection.executemany(
            "INSERT INTO languages (user_id, language) VALUES (?, ?) "
            "ON CONFLICT DO NOTHING",
            [(user_id, code) for code in languages]
        )


def get_languages(user_id):
    """
    The languages a reader wants news in, as saved: [] if never chosen.
    """

    with closing(_connect()) as connection:
        _connect_languages(connection)
        return [
            code
            for (code,) in connection.execute(
                "SELECT language FROM languages WHERE user_id = ? ORDER BY rowid",
                (user_id,)
            )
        ]


# ============================================================
# ABOUT ME
# ============================================================

# Long enough for a few sentences about oneself.
ABOUT_MAX_LENGTH = 500


def _connect_profiles(connection):
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS profiles (
            user_id TEXT PRIMARY KEY,
            about TEXT NOT NULL,
            updated_at REAL NOT NULL
        )
        """
    )


def clean_about(text):
    """
    The text as saved: lines kept (they separate interests), spaces
    tidied and cut to ABOUT_MAX_LENGTH.
    """

    lines = (" ".join(line.split()) for line in str(text or "").splitlines())

    return "\n".join(line for line in lines if line)[:ABOUT_MAX_LENGTH].strip()


def set_about(user_id, text, now=None):
    text = clean_about(text)

    with closing(_connect()) as connection, connection:
        _connect_profiles(connection)

        if not text:
            connection.execute(
                "DELETE FROM profiles WHERE user_id = ?", (user_id,)
            )
            return

        connection.execute(
            "INSERT INTO profiles (user_id, about, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT (user_id) DO UPDATE SET "
            "about = excluded.about, updated_at = excluded.updated_at",
            (user_id, text, now or time.time())
        )


def get_about(user_id):
    """
    What the reader wrote about themselves, or "" if nothing.
    """

    with closing(_connect()) as connection:
        _connect_profiles(connection)
        row = connection.execute(
            "SELECT about FROM profiles WHERE user_id = ?", (user_id,)
        ).fetchone()

    return row[0] if row else ""


# ============================================================
# EMAIL AND PHOTO (OPTIONAL, SHOWN ONLY TO THE READER)
# ============================================================

EMAIL_MAX_LENGTH = 254
EMAIL_PATTERN = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s.]{2,}")

# Photos are kept as small square JPEGs, so the size stored is bounded
# whatever was uploaded.
PHOTO_SIZE = 256
PHOTO_MAX_BYTES = 5 * 1024 * 1024
PHOTO_MAX_PIXELS = 40_000_000


class PhotoError(ValueError):
    """The upload is not an image that can be used."""


def _connect_emails(connection):
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS emails (
            user_id TEXT PRIMARY KEY,
            email TEXT NOT NULL,
            updated_at REAL NOT NULL
        )
        """
    )
    # When the reader proved the address is theirs; NULL if they have not.
    connection.add_column("emails", "verified_at", "DOUBLE PRECISION")


def clean_email(text):
    """
    The address as saved, "" for none. Raises ValueError if it does not
    look like an email address.
    """

    email = str(text or "").strip()

    if not email:
        return ""

    if len(email) > EMAIL_MAX_LENGTH or not EMAIL_PATTERN.fullmatch(email):
        raise ValueError("That does not look like an email address.")

    name, domain = email.rsplit("@", 1)

    return f"{name}@{domain.lower()}"


def set_email(user_id, text, now=None):
    """
    Save the address. A new address is unverified until verify_email.
    """

    email = clean_email(text)

    with closing(_connect()) as connection, connection:
        _connect_emails(connection)

        if not email:
            connection.execute("DELETE FROM emails WHERE user_id = ?", (user_id,))
            return

        connection.execute(
            "INSERT INTO emails (user_id, email, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT (user_id) DO UPDATE SET "
            "verified_at = CASE WHEN emails.email = excluded.email "
            "THEN emails.verified_at ELSE NULL END, "
            "email = excluded.email, updated_at = excluded.updated_at",
            (user_id, email, now or time.time())
        )


def verify_email(user_id, email, now=None):
    """
    The reader opened the link sent to `email`. Returns False if that is
    no longer their address.
    """

    with closing(_connect()) as connection, connection:
        _connect_emails(connection)
        return connection.execute(
            "UPDATE emails SET verified_at = ? WHERE user_id = ? AND email = ?",
            (now or time.time(), user_id, email)
        ).rowcount > 0


def verified_email(user_id):
    """The address emails may be sent to, or ""."""

    with closing(_connect()) as connection:
        _connect_emails(connection)
        row = connection.execute(
            "SELECT email FROM emails "
            "WHERE user_id = ? AND verified_at IS NOT NULL", (user_id,)
        ).fetchone()

    return row[0] if row else ""


def accounts_with_email(email):
    """
    [(user_id, saved address)] of the accounts that verified this address.
    Emails go to the saved address, never to the one typed in a form.
    """

    with closing(_connect()) as connection:
        _connect_emails(connection)
        return [tuple(row) for row in connection.execute(
            "SELECT user_id, email FROM emails "
            "WHERE LOWER(email) = ? AND verified_at IS NOT NULL ORDER BY user_id",
            (str(email or "").strip().lower(),)
        ).fetchall()]


def get_email(user_id):
    with closing(_connect()) as connection:
        _connect_emails(connection)
        row = connection.execute(
            "SELECT email FROM emails WHERE user_id = ?", (user_id,)
        ).fetchone()

    return row[0] if row else ""


def _connect_photos(connection):
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS photos (
            user_id TEXT PRIMARY KEY,
            jpeg BLOB NOT NULL,
            updated_at REAL NOT NULL
        )
        """
    )


def square_jpeg(data):
    """
    Any image the browser sends -> PHOTO_SIZE x PHOTO_SIZE JPEG bytes,
    cropped to the centre. Re-encoding drops whatever else the file
    held (location and camera data, scripts in SVG-like payloads).
    """

    from io import BytesIO

    from PIL import Image, ImageOps, UnidentifiedImageError

    if not data:
        raise PhotoError("Choose a photo to upload.")

    if len(data) > PHOTO_MAX_BYTES:
        raise PhotoError("That photo is too large (the limit is 5 MB).")

    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in ("JPEG", "PNG", "WEBP", "GIF"):
                raise PhotoError("Use a JPEG, PNG, WebP or GIF image.")

            if image.width * image.height > PHOTO_MAX_PIXELS:
                raise PhotoError("That photo has too many pixels.")

            image = ImageOps.exif_transpose(image).convert("RGB")
            image = ImageOps.fit(
                image, (PHOTO_SIZE, PHOTO_SIZE), Image.Resampling.LANCZOS
            )
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise PhotoError("That file is not an image that can be read.")

    out = BytesIO()
    image.save(out, "JPEG", quality=85, optimize=True)

    return out.getvalue()


def set_photo(user_id, data, now=None):
    """
    Save an uploaded photo (raises PhotoError), or remove it if data is
    None.
    """

    jpeg = None if data is None else square_jpeg(data)

    with closing(_connect()) as connection, connection:
        _connect_photos(connection)

        if jpeg is None:
            connection.execute("DELETE FROM photos WHERE user_id = ?", (user_id,))
            return

        connection.execute(
            "INSERT INTO photos (user_id, jpeg, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT (user_id) DO UPDATE SET "
            "jpeg = excluded.jpeg, updated_at = excluded.updated_at",
            (user_id, jpeg, now or time.time())
        )


def get_photo(user_id):
    """
    Returns (jpeg bytes, updated_at) or None.
    """

    with closing(_connect()) as connection:
        _connect_photos(connection)
        row = connection.execute(
            "SELECT jpeg, updated_at FROM photos WHERE user_id = ?", (user_id,)
        ).fetchone()

    return (bytes(row[0]), row[1]) if row else None


def photo_version(user_id):
    """
    When the photo last changed (for the image address), or None.
    """

    with closing(_connect()) as connection:
        _connect_photos(connection)
        row = connection.execute(
            "SELECT updated_at FROM photos WHERE user_id = ?", (user_id,)
        ).fetchone()

    return row[0] if row else None


# ============================================================
# IMPRESSIONS: WHAT WAS SHOWN, AND WHY
# ============================================================

def _connect_impressions(connection):
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS impressions (
            id INTEGER PRIMARY KEY,
            user_id TEXT NOT NULL,
            news_id TEXT NOT NULL,
            shown_at REAL NOT NULL,
            position INTEGER NOT NULL,
            source TEXT NOT NULL
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS impressions_by_news "
        "ON impressions (news_id)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS impressions_by_time "
        "ON impressions (shown_at)"
    )


def log_impressions(user_id, shown, now=None):
    """
    Args:
        shown: [(news_id, source), ...] in the order displayed.
    """

    now = time.time() if now is None else now

    with closing(_connect()) as connection, connection:
        _connect_impressions(connection)
        connection.executemany(
            "INSERT INTO impressions "
            "(user_id, news_id, shown_at, position, source) "
            "VALUES (?, ?, ?, ?, ?)",
            [
                (user_id, news_id, now, position, source)
                for position, (news_id, source) in enumerate(shown)
            ]
        )


# A (user, article) pair counts once, however often it was shown. It is
# clicked if the user opened it after it was first shown.
_SHOWN = """
    SELECT i.user_id, i.news_id, MIN(i.shown_at) AS first_shown,
           {group} AS grp
    FROM impressions i
    {where}
    GROUP BY i.user_id, i.news_id{extra}
"""


def _outcomes(connection, group, where="", extra="", params=()):
    _connect_impressions(connection)

    return connection.execute(
        f"""
        SELECT s.grp, COUNT(*),
               CAST(SUM(CASE WHEN EXISTS (
                   SELECT 1 FROM clicks c
                   WHERE c.user_id = s.user_id AND c.news_id = s.news_id
                     AND c.clicked_at >= s.first_shown
               ) THEN 1 ELSE 0 END) AS BIGINT)
        FROM ({_SHOWN.format(group=group, where=where, extra=extra)}) s
        GROUP BY s.grp
        """,
        params
    ).fetchall()


def article_outcomes(news_ids):
    """
    news_id -> (users shown, users who then clicked), for the bandit.
    """

    news_ids = list(news_ids)

    if not news_ids:
        return {}

    marks = ",".join("?" * len(news_ids))

    with closing(_connect()) as connection:
        return {
            news_id: (shown, clicked)
            for news_id, shown, clicked in _outcomes(
                connection, "i.news_id",
                where=f"WHERE i.news_id IN ({marks})",
                params=news_ids
            )
        }


def recent_clicks(since):
    """
    news_id -> (readers who clicked, readers expected to) for articles
    shown since then, for the blend. Expected: each reader's clicks spread
    evenly over the articles they were shown, so an article is not
    rewarded for being shown to people who click a lot.
    """

    with closing(_connect()) as connection:
        _connect_impressions(connection)

        return {
            news_id: (int(clicked), float(expected))
            for news_id, clicked, expected in connection.execute(
                f"""
                WITH pairs AS (
                    SELECT s.user_id, s.news_id,
                           CASE WHEN EXISTS (
                               SELECT 1 FROM clicks c
                               WHERE c.user_id = s.user_id
                                 AND c.news_id = s.news_id
                                 AND c.clicked_at >= s.first_shown
                           ) THEN 1.0 ELSE 0.0 END AS clicked
                    FROM ({_SHOWN.format(
                        group="1", where="WHERE i.shown_at >= ?", extra=""
                    )}) s
                ),
                readers AS (
                    SELECT user_id, AVG(clicked) AS rate
                    FROM pairs GROUP BY user_id
                )
                SELECT p.news_id, SUM(p.clicked), SUM(r.rate)
                FROM pairs p JOIN readers r ON r.user_id = p.user_id
                GROUP BY p.news_id
                """,
                (since,)
            ).fetchall()
        }


def source_outcomes():
    """
    source -> (pairs shown, pairs clicked). A pair shown by several
    sources is counted for the first one.
    """

    with closing(_connect()) as connection:
        return {
            source: (shown, clicked)
            for source, shown, clicked in _outcomes(
                connection,
                "(SELECT source FROM impressions j "
                "WHERE j.user_id = i.user_id AND j.news_id = i.news_id "
                "ORDER BY j.id LIMIT 1)"
            )
        }


def activity():
    """
    Counts for the insights page.
    """

    with closing(_connect()) as connection:
        _connect_impressions(connection)
        _connect_topics(connection)

        def one(query):
            return connection.execute(query).fetchone()[0]

        return {
            "readers": one("SELECT COUNT(DISTINCT user_id) FROM clicks"),
            "clicks": one("SELECT COUNT(*) FROM clicks"),
            "impressions": one("SELECT COUNT(*) FROM impressions"),
            "articles_shown": one(
                "SELECT COUNT(DISTINCT news_id) FROM impressions"
            ),
            "topics": dict(connection.execute(
                "SELECT topic, COUNT(*) FROM topics GROUP BY topic "
                "ORDER BY COUNT(*) DESC"
            ).fetchall()),
        }


# ============================================================
# FOLLOWED STORIES
# ============================================================

def _connect_follows(connection):
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS follows (
            user_id TEXT NOT NULL,
            news_id TEXT NOT NULL,
            followed_at REAL NOT NULL,
            seen_reports INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (user_id, news_id)
        )
        """
    )


def follow_story(user_id, news_id, reports, now=None):
    """
    A story is remembered by one of its articles, since a story's
    articles change as it grows.
    """

    with closing(_connect()) as connection, connection:
        _connect_follows(connection)
        connection.execute(
            "INSERT INTO follows VALUES (?, ?, ?, ?) "
            "ON CONFLICT (user_id, news_id) DO UPDATE SET "
            "followed_at = excluded.followed_at, seen_reports = excluded.seen_reports",
            (user_id, news_id, now or time.time(), reports)
        )


def unfollow_story(user_id, news_ids):
    with closing(_connect()) as connection, connection:
        _connect_follows(connection)
        connection.executemany(
            "DELETE FROM follows WHERE user_id = ? AND news_id = ?",
            [(user_id, news_id) for news_id in news_ids]
        )


def followed_stories(user_id):
    """
    news_id -> number of reports the user has seen.
    """

    with closing(_connect()) as connection:
        _connect_follows(connection)
        return dict(connection.execute(
            "SELECT news_id, seen_reports FROM follows WHERE user_id = ? "
            "ORDER BY followed_at DESC",
            (user_id,)
        ))


def mark_story_seen(user_id, news_ids, reports):
    with closing(_connect()) as connection, connection:
        _connect_follows(connection)
        connection.executemany(
            "UPDATE follows SET seen_reports = ? WHERE user_id = ? AND news_id = ?",
            [(reports, user_id, news_id) for news_id in news_ids]
        )


# ============================================================
# NEWS ASSISTANT
# ============================================================

def _connect_assistant(connection):
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS assistant (
            id INTEGER PRIMARY KEY,
            user_id TEXT NOT NULL,
            asked_at REAL NOT NULL,
            question TEXT NOT NULL,
            answer TEXT,
            error TEXT,
            model TEXT,
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            cleared INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS assistant_by_time ON assistant (asked_at)"
    )


def log_question(user_id, question, answer=None, error=None, model=None,
                 input_tokens=0, output_tokens=0, now=None):
    """
    answer: JSON text with the answer and its sources.
    """

    with closing(_connect()) as connection, connection:
        _connect_assistant(connection)
        connection.execute(
            "INSERT INTO assistant (user_id, asked_at, question, answer, error, "
            "model, input_tokens, output_tokens) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (user_id, now or time.time(), question, answer, error, model,
             input_tokens, output_tokens)
        )


def questions_since(since, user_id=None):
    """
    Questions asked since a time, by one user or by everyone. Failed
    ones count too, as they may still have cost something.
    """

    with closing(_connect()) as connection:
        _connect_assistant(connection)
        query = "SELECT COUNT(*) FROM assistant WHERE asked_at >= ?"
        params = [since]

        if user_id is not None:
            query += " AND user_id = ?"
            params.append(user_id)

        return connection.execute(query, params).fetchone()[0]


def conversation(user_id, limit=10):
    """
    The user's recent questions, oldest first: dicts with question,
    answer (JSON text), error and asked_at.
    """

    with closing(_connect()) as connection:
        _connect_assistant(connection)
        rows = connection.execute(
            "SELECT question, answer, error, asked_at FROM assistant "
            "WHERE user_id = ? AND cleared = 0 ORDER BY id DESC LIMIT ?",
            (user_id, limit)
        ).fetchall()

    return [
        {"question": q, "answer": a, "error": e, "asked_at": t}
        for q, a, e, t in reversed(rows)
    ]


def clear_conversation(user_id):
    with closing(_connect()) as connection, connection:
        _connect_assistant(connection)
        connection.execute(
            "UPDATE assistant SET cleared = 1 WHERE user_id = ?", (user_id,)
        )


def assistant_usage():
    with closing(_connect()) as connection:
        _connect_assistant(connection)
        row = connection.execute(
            "SELECT COUNT(*), COUNT(answer), "
            "CAST(COALESCE(SUM(input_tokens), 0) AS BIGINT), "
            "CAST(COALESCE(SUM(output_tokens), 0) AS BIGINT) FROM assistant"
        ).fetchone()

    return dict(zip(("questions", "answered", "input_tokens", "output_tokens"), row))
