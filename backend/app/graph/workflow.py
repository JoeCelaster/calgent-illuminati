"""Wire the agents into a state graph.

Linear by design — intent, schema, query, analysis, insight — with a
conditional edge after each stage that short-circuits to the end as soon as
anything sets ``error``. The Query Agent's retry loop lives inside its node,
where it has the database error in hand.
"""

from __future__ import annotations

from functools import lru_cache
import time

from langgraph.graph import END, StateGraph
from loguru import logger

from app.graph import nodes
from app.graph.state import AnalyticsState
from app.models import AskResponse

STAGES = [
    ("intent", nodes.understand),
    ("schema", nodes.narrow_schema),
    ("query", nodes.run_query),
    ("analysis", nodes.analyse),
    ("insight", nodes.explain),
]


@lru_cache(maxsize=1)
def build_workflow():
    graph = StateGraph(AnalyticsState)
    for name, fn in STAGES:
        graph.add_node(name, fn)

    graph.set_entry_point("intent")
    for (name, _), (next_name, _) in zip(STAGES, STAGES[1:]):
        graph.add_conditional_edges(
            name, nodes.should_continue, {"continue": next_name, "stop": END}
        )
    graph.add_edge("insight", END)
    return graph.compile()


def ask(question: str) -> AskResponse:
    """Run one question through the graph and shape the answer for the API."""
    started = time.perf_counter()
    state = build_workflow().invoke({"question": question, "trace": []})
    duration = round((time.perf_counter() - started) * 1000, 1)

    result = state.get("result")
    insight = state.get("insight")
    analysis = state.get("analysis")
    error = state.get("error")
    attempts = state.get("sql_attempts") or []

    if error:
        logger.info(f"'{question}' -> {error}")

    return AskResponse(
        question=question,
        ok=not error,
        headline=insight.headline if insight else "",
        answer=insight.answer if insight else (error or ""),
        recommendations=insight.recommendations if insight else [],
        charts=state.get("charts") or [],
        findings=analysis.findings if analysis else [],
        notes=analysis.notes if analysis else [],
        # The SQL ships even on failure — it is how anyone checks our work.
        sql=result.sql if result else (attempts[-1] if attempts else ""),
        row_count=result.row_count if result else 0,
        rows=result.rows[:50] if result else [],
        trace=state.get("trace") or [],
        error=error,
        duration_ms=duration,
    )
