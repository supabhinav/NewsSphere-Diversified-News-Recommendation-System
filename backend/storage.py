"""
Where readers' data is kept: SQLite by default, or Postgres when
DATABASE_URL is set (e.g. a free Neon or Supabase database), so accounts
and clicks survive restarts of a hosted site.

The rest of the code writes SQL once, in the SQLite dialect with `?`
placeholders. For Postgres a few differences are translated here:
placeholders, column types, auto-increment ids and row order.
"""

import os
import re
import sqlite3
import threading

DATABASE_URL_VARIABLE = "DATABASE_URL"

_pools = {}
_pools_lock = threading.Lock()

# Schema statements already run, per database: they are run once per
# process rather than on every connection.
_schema_done = set()
_schema_lock = threading.Lock()

SCHEMA = re.compile(r"\s*CREATE (TABLE|INDEX) IF NOT EXISTS", re.IGNORECASE)

# SQLite -> Postgres, for the statements this project uses.
POSTGRES = [
    (re.compile(r"\bid INTEGER PRIMARY KEY\b"), "id BIGSERIAL PRIMARY KEY"),
    (re.compile(r"\bBLOB\b"), "BYTEA"),
    (re.compile(r"\bREAL\b"), "DOUBLE PRECISION"),
    # Rows of one reader are inserted together, so the physical order is
    # the insertion order. Only used to keep chosen topics in order.
    (re.compile(r"\bORDER BY rowid\b"), "ORDER BY ctid"),
]


def database_url():
    url = os.environ.get(DATABASE_URL_VARIABLE, "")
    return url if url.startswith(("postgres://", "postgresql://")) else None


def using_postgres():
    return database_url() is not None


def describe():
    """For logs and the health check: which database, without secrets."""
    return "postgres" if using_postgres() else "sqlite"


def connect(sqlite_path):
    """
    A Connection to Postgres if DATABASE_URL is set, otherwise to the
    SQLite file. Use as:

        with closing(connect(path)) as connection, connection:
            connection.execute("INSERT ...", (...))   # Committed at the end.
    """

    url = database_url()

    if url is not None:
        return Connection(_pool(url).getconn(), "postgres", url, _pool(url))

    os.makedirs(os.path.dirname(sqlite_path), exist_ok=True)
    return Connection(sqlite3.connect(sqlite_path, timeout=10), "sqlite", sqlite_path)


def _pool(url):
    with _pools_lock:
        if url not in _pools:
            from psycopg_pool import ConnectionPool

            # Hosted free databases allow few connections; a handful
            # shared by the site's threads is enough.
            #
            # Free databases sleep when unused (Neon after 5 minutes) and
            # close the connections kept here. So a connection is checked
            # before it is handed out and replaced if it was closed, and
            # idle ones are closed after 4 minutes, before the database
            # would. Waking takes under a second; connect_timeout and
            # timeout leave room for that.
            _pools[url] = ConnectionPool(
                url,
                min_size=1,
                max_size=int(os.environ.get("DATABASE_POOL_SIZE", 5)),
                max_idle=240,
                timeout=30,
                check=ConnectionPool.check_connection,
                open=True,
                kwargs={"connect_timeout": 15},
            )

        return _pools[url]


class _NoRows:
    rowcount = 0

    def fetchall(self):
        return []

    def fetchone(self):
        return None

    def __iter__(self):
        return iter(())


class Connection:
    """
    The part of sqlite3.Connection this project uses, for both databases.
    As a context manager it commits, or rolls back on an error.
    """

    def __init__(self, raw, dialect, target, pool=None):
        self.raw = raw
        self.dialect = dialect
        self.target = target
        self.pool = pool

    def _translate(self, sql):
        if self.dialect != "postgres":
            return sql

        for pattern, replacement in POSTGRES:
            sql = pattern.sub(replacement, sql)

        return sql.replace("%", "%%").replace("?", "%s")

    def execute(self, sql, params=()):
        if SCHEMA.match(sql):
            return self._schema(sql)

        return self.raw.execute(self._translate(sql), tuple(params))

    def executemany(self, sql, rows):
        rows = [tuple(row) for row in rows]

        if self.dialect == "sqlite":
            return self.raw.executemany(sql, rows)

        cursor = self.raw.cursor()

        if rows:
            cursor.executemany(self._translate(sql), rows)

        return cursor

    def _schema(self, sql):
        if self.dialect == "sqlite":
            # Cheap in SQLite, and its files may be replaced (tests).
            self.raw.execute(sql)
            return _NoRows()

        key = (self.target, " ".join(sql.split()))

        with _schema_lock:
            if key in _schema_done:
                return _NoRows()

        self.raw.execute(self._translate(sql))
        # Commit at once: a read that rolls back must not undo it.
        self.raw.commit()

        with _schema_lock:
            _schema_done.add(key)

        return _NoRows()

    def columns(self, table):
        """Names of a table's columns."""

        if self.dialect == "sqlite":
            return {row[1] for row in self.raw.execute(f"PRAGMA table_info({table})")}

        return {
            name for (name,) in self.raw.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = %s",
                (table,),
            )
        }

    def add_column(self, table, column, kind):
        """Add a column that databases made by earlier versions lack."""

        key = (self.target, table, column)

        with _schema_lock:
            if key in _schema_done:
                return

        if column not in self.columns(table):
            self.raw.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")

            if self.dialect == "postgres":
                self.raw.commit()

        if self.dialect == "postgres":
            with _schema_lock:
                _schema_done.add(key)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if kind is None:
            self.raw.commit()
        else:
            self.raw.rollback()

        return False

    def close(self):
        if self.pool is None:
            self.raw.close()
            return

        try:
            self.raw.rollback()  # End a read-only transaction.
        finally:
            self.pool.putconn(self.raw)


def forget_schema():
    """For tests that start from an empty database."""

    with _schema_lock:
        _schema_done.clear()
