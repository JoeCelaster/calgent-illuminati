"""Compute the numbers. No LLM.

The intent tells us which analysis fits; :mod:`app.tools.analytics_tool` does
the arithmetic in Python. A language model asked for a growth rate returns a
plausible number rather than the correct one, and a business user cannot tell
the difference — so it never gets the chance.
"""

from __future__ import annotations

from app.models import AnalysisResult, Intent, QueryResult
from app.tools import analytics_tool, schema_tool

_MONEY_HINT = ("revenue", "sales", "value", "amount", "spend", "bill", "cogs", "margin")


def _unit_for(column: str | None, intent: Intent) -> str:
    text = f"{column or ''} {' '.join(intent.metrics)}".lower()
    if any(word in text for word in _MONEY_HINT):
        return "inr"
    if "count" in text or "orders" in text or "qty" in text or "quantity" in text:
        return "count"
    return "none"


def run(result: QueryResult, intent: Intent) -> AnalysisResult:
    roles = analytics_tool.infer_columns(result.rows)

    # Prefer a numeric column the question actually asked about.
    value_column = None
    for metric in intent.metrics:
        token = metric.lower().replace(" ", "_")
        value_column = next(
            (c for c in roles["numeric"] if token in c.lower() or c.lower() in token),
            None,
        )
        if value_column:
            break

    date_column = roles["date"][0] if roles["date"] else None
    known_order = (
        list(schema_tool.period_order(date_column)) or None if date_column else None
    )

    return analytics_tool.analyze(
        result,
        value_column=value_column,
        unit=_unit_for(value_column or (roles["numeric"] or [None])[0], intent),
        known_order=known_order,
    )
