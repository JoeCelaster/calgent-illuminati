"""Write SQL, validate it, run it, and retry with the database's own error.

The retry loop is the point. An LLM that writes a bad column name is not a
failure mode worth escalating to the user — it is worth handing back the exact
error and asking again. Attempts are capped so a persistently wrong query fails
fast rather than burning the request.
"""

from __future__ import annotations

from loguru import logger

from app.agents.llm import ask
from app.agents import schema_agent
from app.models import Intent, QueryResult, SchemaSelection, SQLDraft
from app.tools import schema_tool, sql_tool

MAX_ATTEMPTS = 3

SYSTEM = """You write SQLite SELECT queries over a QSR dataset.

Hard rules:
- One statement. SELECT or WITH only. Never write to the database.
- Use ONLY the tables and columns given below. Do not invent names.
- orders.customer_id and orders.promo_id are NULLABLE (anonymous orders, orders \
with no promotion). Use LEFT JOIN when joining to customer_master or promotions, \
or you will silently drop rows and report wrong totals.
- Filter dates on orders.order_date (an ISO 'YYYY-MM-DD' string).
- Round money to 2 decimals and alias every expression with a clear snake_case \
name — the aliases become chart labels.
- Aggregate. Return the summary that answers the question, not raw rows, and \
keep the result under 200 rows.
- When grouping by month, also select calendar.year and calendar.month_no so the \
result can be ordered chronologically, and ORDER BY those.
- Comparing groups of different sizes (weekend vs weekday, a short period vs a \
long one)? Also return the count of days or orders per group, so the analysis \
can normalise instead of comparing raw totals.
"""


def _prompt(intent: Intent, selection: SchemaSelection, schema_text: str) -> str:
    window = ""
    if intent.time_range:
        window = (
            f"TIME RANGE: {intent.time_range.start} to {intent.time_range.end} "
            f"({intent.time_range.label})\n"
        )
    profile = schema_tool.get_profile()
    return (
        f"QUESTION: {intent.restated}\n"
        f"ANALYSIS TYPE: {intent.comparison}\n"
        f"METRICS: {', '.join(intent.metrics) or 'unspecified'}\n"
        f"DIMENSIONS: {', '.join(intent.dimensions) or 'none'}\n"
        f"FILTERS: {', '.join(intent.filters) or 'none'}\n"
        f"{window}"
        f"DATA COVERS: {profile.first_date} to {profile.last_date}\n\n"
        f"SCHEMA:\n{schema_text}\n\n"
        f"NOTES: {selection.notes}\n"
        f"EXPECTED JOINS: {'; '.join(selection.joins) or 'none'}"
    )


def run(
    intent: Intent, selection: SchemaSelection, trace: list[str] | None = None
) -> tuple[QueryResult, list[str]]:
    """Return the executed result and the attempt log."""
    schema_text = schema_agent.render(selection)
    prompt = _prompt(intent, selection, schema_text)
    attempts: list[str] = []
    last_error = ""

    for attempt in range(1, MAX_ATTEMPTS + 1):
        request = prompt
        if last_error:
            request += (
                f"\n\nYour previous query failed. Fix it.\n"
                f"PREVIOUS SQL:\n{attempts[-1]}\n\nERROR: {last_error}"
            )

        draft = ask(SYSTEM, request, SQLDraft)
        attempts.append(draft.sql)

        try:
            result = sql_tool.execute_query(draft.sql)
        except (sql_tool.SQLValidationError, sql_tool.SQLExecutionError) as exc:
            last_error = str(exc)
            logger.warning(f"SQL attempt {attempt} failed: {last_error}")
            if trace is not None:
                trace.append(f"query: attempt {attempt} failed — {last_error}")
            continue

        if trace is not None:
            trace.append(
                f"query: {result.row_count} rows in {result.duration_ms:.0f}ms "
                f"(attempt {attempt})"
            )
        return result, attempts

    raise sql_tool.SQLExecutionError(
        f"Could not produce a working query after {MAX_ATTEMPTS} attempts. "
        f"Last error: {last_error}"
    )
