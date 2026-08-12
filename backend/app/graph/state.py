"""The shared state every node reads and writes.

One typed object threaded through the graph, so any stage can see everything
upstream of it — which is what makes retries, early exits and a readable trace
possible.
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from app.models import (
    AnalysisResult,
    ChartSpec,
    Insight,
    Intent,
    QueryResult,
    SchemaSelection,
)


def append(left: list[Any], right: list[Any]) -> list[Any]:
    """Reducer: nodes add to the trace rather than replacing it."""
    return (left or []) + (right or [])


class AnalyticsState(TypedDict, total=False):
    question: str

    intent: Intent | None
    selection: SchemaSelection | None
    result: QueryResult | None
    analysis: AnalysisResult | None
    insight: Insight | None
    charts: list[ChartSpec]

    sql_attempts: list[str]
    #: Set by any node that cannot continue. Its presence ends the run.
    error: str | None
    trace: Annotated[list[str], append]
