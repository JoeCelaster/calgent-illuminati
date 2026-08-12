"""Narrow the database to the slice that answers the question.

Narrowing before SQL generation is the biggest accuracy lever in the pipeline:
the Query Agent then sees a handful of relevant columns with their business
definitions instead of sixty columns it is free to invent joins between.
"""

from __future__ import annotations

from app.agents.llm import ask
from app.models import Intent, SchemaSelection
from app.tools import schema_tool

SYSTEM = """You select the minimal set of tables needed to answer a question \
about QSR transaction data.

- Choose the fewest tables that suffice. Every extra table is a chance for the \
SQL to go wrong.
- Always include the tables holding the measures AND any table needed to filter \
or group by the requested dimensions.
- Include `calendar` when the question involves weekends, festive periods, \
months or day-of-week.
- joins: list the join conditions you expect, e.g. "orders.store_id = \
store_master.store_id".
- notes: anything the SQL writer must know — nullable foreign keys, a column \
whose business meaning is not obvious, or the metric's real definition.
"""


def run(intent: Intent) -> SchemaSelection:
    request = (
        f"QUESTION: {intent.restated}\n"
        f"METRICS: {', '.join(intent.metrics) or 'unspecified'}\n"
        f"DIMENSIONS: {', '.join(intent.dimensions) or 'none'}\n"
        f"FILTERS: {', '.join(intent.filters) or 'none'}\n"
        f"ANALYSIS TYPE: {intent.comparison}\n\n"
        f"DATABASE:\n{schema_tool.render_overview()}"
    )
    selection = ask(SYSTEM, request, SchemaSelection)

    # Keep only tables that exist, and never hand back an empty selection.
    known = set(schema_tool.get_table_names())
    selection.tables = [t.lower() for t in selection.tables if t.lower() in known]
    if not selection.tables:
        selection.tables = ["orders"]
        selection.notes = (
            "Falling back to the orders fact table; no valid tables were selected. "
            + selection.notes
        )
    return selection


def render(selection: SchemaSelection) -> str:
    """The narrowed schema, as text for the Query Agent."""
    return schema_tool.render_schema(selection.tables)
