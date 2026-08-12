"""SQLite connection management.

Two ways in:

* :func:`connect` — read/write, used only by the importer.
* :func:`readonly_connection` — opened with ``mode=ro`` so the operating system
  itself rejects writes. Everything downstream of the importer (tools, agents,
  API) uses this. Agent-generated SQL is untrusted input; a read-only handle
  means a bad ``DELETE`` fails at the driver rather than relying on us having
  parsed the statement correctly.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from app import config


class DatabaseNotInitializedError(RuntimeError):
    """Raised when the SQLite database has not been built yet."""


def _configure(conn: sqlite3.Connection) -> sqlite3.Connection:
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def connect(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open a read/write connection. Commits on success, rolls back on error."""
    path = db_path or config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = _configure(sqlite3.connect(path))
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@contextmanager
def readonly_connection(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open a read-only connection. Raises if the database does not exist."""
    path = db_path or config.DB_PATH
    if not path.exists():
        raise DatabaseNotInitializedError(
            f"No database at {path}. Run: python -m app.database.importer"
        )
    conn = _configure(sqlite3.connect(f"file:{path}?mode=ro", uri=True))
    try:
        yield conn
    finally:
        conn.close()


def fetch_all(sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    """Run a read-only query and return rows as dictionaries."""
    with readonly_connection() as conn:
        return [dict(row) for row in conn.execute(sql, params).fetchall()]


def fetch_value(sql: str, params: tuple[Any, ...] = ()) -> Any:
    """Run a read-only query and return the first column of the first row."""
    with readonly_connection() as conn:
        row = conn.execute(sql, params).fetchone()
        return row[0] if row else None


def database_exists(db_path: Path | None = None) -> bool:
    return (db_path or config.DB_PATH).exists()
