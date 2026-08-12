"""Validate and execute agent-generated SQL.

Agent-generated SQL is untrusted input. Four independent layers guard it, so no
single mistake is fatal:

1. **A read-only connection** — the OS rejects writes regardless of statement.
2. **A SQLite authorizer** — the engine permits only SELECT/READ/FUNCTION
   operations. This is stronger than pattern matching because it inspects the
   parsed statement, not the text.
3. **Textual validation** — single statement, must start SELECT/WITH, no DDL or
   DML keywords. Runs first purely to produce a *readable* error the Query Agent
   can act on when retrying.
4. **A progress handler** — aborts a query that runs past the timeout, so a
   pathological cross join cannot hang the request.

Row limits are enforced by fetching lazily rather than rewriting the SQL —
appending our own LIMIT to a query that already has one silently changes its
meaning.
"""

from __future__ import annotations

import re
import sqlite3
import time

from loguru import logger

from app import config
from app.models import QueryResult
from app.database.connection import readonly_connection
from app.tools import schema_tool


class SQLValidationError(ValueError):
    """SQL was rejected before execution. The message is written for the agent."""


class SQLExecutionError(RuntimeError):
    """SQL was valid in shape but failed in the database."""


# Statements that must never appear, even in a read-only database.
FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|GRANT|REVOKE"
    r"|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX)\b",
    re.IGNORECASE,
)

_LINE_COMMENT = re.compile(r"--[^\n]*")
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_STRING_LITERAL = re.compile(r"'(?:[^']|'')*'")

_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}


def _authorizer(action: int, arg1, arg2, db_name, trigger):  # noqa: ANN001
    """Permit read operations only. Everything else is denied by the engine."""
    if action in _ALLOWED_ACTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _strip_noise(sql: str) -> str:
    """Remove comments and string literals so keyword checks see only code."""
    without_strings = _STRING_LITERAL.sub("''", sql)
    without_block = _BLOCK_COMMENT.sub(" ", without_strings)
    return _LINE_COMMENT.sub(" ", without_block)


def validate_sql(sql: str) -> str:
    """Check a statement and return it stripped. Raises SQLValidationError."""
    if not sql or not sql.strip():
        raise SQLValidationError("Query is empty.")

    statement = sql.strip().rstrip(";").strip()
    code = _strip_noise(statement)

    if ";" in code:
        raise SQLValidationError(
            "Multiple statements are not allowed. Submit exactly one SELECT."
        )

    if not re.match(r"^\s*(SELECT|WITH)\b", code, re.IGNORECASE):
        raise SQLValidationError(
            "Only SELECT queries are allowed. The statement must begin with "
            "SELECT or WITH."
        )

    forbidden = FORBIDDEN.search(code)
    if forbidden:
        raise SQLValidationError(
            f"'{forbidden.group(1).upper()}' is not permitted. This database is "
            "read-only; use SELECT to answer the question."
        )

    _validate_identifiers(code)
    return statement


def _validate_identifiers(code: str) -> None:
    """Reject references to tables that do not exist.

    Catching a hallucinated table name here yields a far more useful retry
    message than SQLite's bare 'no such table'. Only tables are checked —
    column references are too entangled with aliases and expressions to detect
    reliably by regex, and the database reports those clearly enough.
    """
    known = set(schema_tool.get_table_names())
    referenced = {
        match.group(2).lower()
        for match in re.finditer(
            r"\b(FROM|JOIN)\s+([A-Za-z_][A-Za-z0-9_]*)", code, re.IGNORECASE
        )
    }

    # Names introduced by CTEs are legitimate but not in the catalog.
    cte_names = {
        match.group(1).lower()
        for match in re.finditer(
            r"\b([A-Za-z_][A-Za-z0-9_]*)\s+AS\s*\(", code, re.IGNORECASE
        )
    }

    unknown = referenced - known - cte_names - schema_tool.INTERNAL_TABLES
    if unknown:
        raise SQLValidationError(
            f"Unknown table(s): {', '.join(sorted(unknown))}. "
            f"Available tables are: {', '.join(sorted(known))}."
        )


def execute_query(
    sql: str, max_rows: int | None = None, timeout_seconds: int | None = None
) -> QueryResult:
    """Validate and run a read-only query.

    Raises :class:`SQLValidationError` if the statement is rejected, or
    :class:`SQLExecutionError` if the database refuses it. Both messages are
    phrased for an agent to read and retry.
    """
    limit = max_rows or config.MAX_ROWS
    timeout = timeout_seconds or config.QUERY_TIMEOUT_SECONDS

    statement = validate_sql(sql)
    started = time.perf_counter()

    with readonly_connection() as conn:
        deadline = time.monotonic() + timeout
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 5_000)
        conn.set_authorizer(_authorizer)
        try:
            cursor = conn.execute(statement)
            # One extra row tells us whether more were available.
            fetched = cursor.fetchmany(limit + 1)
            columns = [d[0] for d in cursor.description] if cursor.description else []
        except sqlite3.OperationalError as exc:
            message = str(exc)
            if "interrupted" in message.lower():
                raise SQLExecutionError(
                    f"Query exceeded the {timeout}s time limit. Narrow the date "
                    "range, add a filter, or aggregate more coarsely."
                ) from exc
            if "not authorized" in message.lower():
                raise SQLValidationError(
                    "The query attempted a non-read operation, which is not permitted."
                ) from exc
            raise SQLExecutionError(f"SQL error: {message}") from exc
        except sqlite3.DatabaseError as exc:
            raise SQLExecutionError(f"SQL error: {exc}") from exc
        finally:
            conn.set_authorizer(None)
            conn.set_progress_handler(None, 0)

    truncated = len(fetched) > limit
    rows = [dict(row) for row in fetched[:limit]]
    duration_ms = (time.perf_counter() - started) * 1000

    if truncated:
        logger.warning(f"Result truncated to {limit} rows")

    return QueryResult(
        sql=statement,
        columns=columns,
        rows=rows,
        row_count=len(rows),
        truncated=truncated,
        duration_ms=round(duration_ms, 2),
    )


def explain(sql: str) -> str:
    """Compile a statement without running it, to surface errors cheaply.

    Used by the Query Agent's retry loop: a syntax error or bad column name
    surfaces here in microseconds instead of after a full table scan.
    """
    statement = validate_sql(sql)
    with readonly_connection() as conn:
        try:
            conn.execute(f"EXPLAIN {statement}")
        except sqlite3.DatabaseError as exc:
            raise SQLExecutionError(f"SQL error: {exc}") from exc
    return statement


def query_plan(sql: str) -> list[str]:
    """Return the query plan — used to check that indexes are being hit."""
    statement = validate_sql(sql)
    with readonly_connection() as conn:
        return [
            row["detail"]
            for row in conn.execute(f"EXPLAIN QUERY PLAN {statement}")
        ]
