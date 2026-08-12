"""Node functions: one agent each, plus the failure handling around it.

Every node returns a partial state update. A node that cannot continue sets
``error`` and the graph stops there — the user gets the reason, not a stack
trace or an empty chart.
"""

from __future__ import annotations

from loguru import logger

from app.agents import analysis_agent, insight_agent, intent_agent, query_agent, schema_agent
from app.agents.llm import LLMNotConfiguredError
from app.graph.state import AnalyticsState
from app.tools import sql_tool


def _fail(stage: str, exc: Exception) -> dict:
    logger.exception(f"{stage} failed")
    if isinstance(exc, LLMNotConfiguredError):
        return {"error": str(exc), "trace": [f"{stage}: not configured"]}
    return {
        "error": f"The {stage} step failed: {exc}",
        "trace": [f"{stage}: failed — {exc}"],
    }


def understand(state: AnalyticsState) -> dict:
    try:
        intent = intent_agent.run(state["question"])
    except Exception as exc:
        return _fail("intent", exc)

    if not intent.answerable:
        return {
            "intent": intent,
            "error": intent.refusal or "That question cannot be answered from this data.",
            "trace": ["intent: out of scope — stopping early"],
        }

    window = f" over {intent.time_range.label}" if intent.time_range else ""
    return {
        "intent": intent,
        "trace": [f"intent: {intent.comparison}{window} — {intent.restated}"],
    }


def narrow_schema(state: AnalyticsState) -> dict:
    try:
        selection = schema_agent.run(state["intent"])
    except Exception as exc:
        return _fail("schema", exc)
    return {
        "selection": selection,
        "trace": [f"schema: {', '.join(selection.tables)}"],
    }


def run_query(state: AnalyticsState) -> dict:
    trace: list[str] = []
    try:
        result, attempts = query_agent.run(state["intent"], state["selection"], trace)
    except sql_tool.SQLExecutionError as exc:
        return {"error": str(exc), "trace": trace + ["query: gave up"]}
    except Exception as exc:
        return _fail("query", exc)

    if result.is_empty:
        return {
            "result": result,
            "sql_attempts": attempts,
            "error": "The query ran successfully but matched no rows. "
            "Try a wider time range or a different filter.",
            "trace": trace,
        }
    return {"result": result, "sql_attempts": attempts, "trace": trace}


def analyse(state: AnalyticsState) -> dict:
    try:
        analysis = analysis_agent.run(state["result"], state["intent"])
    except Exception as exc:
        return _fail("analysis", exc)
    return {
        "analysis": analysis,
        "trace": [f"analysis: {len(analysis.findings)} findings computed"],
    }


def explain(state: AnalyticsState) -> dict:
    try:
        insight, charts = insight_agent.run(
            state["question"], state["intent"], state["result"], state["analysis"]
        )
    except Exception as exc:
        return _fail("insight", exc)
    return {
        "insight": insight,
        "charts": charts,
        "trace": [f"insight: {', '.join(c.type for c in charts) or 'no chart'}"],
    }


def should_continue(state: AnalyticsState) -> str:
    """The single early-exit check, applied after every stage."""
    return "stop" if state.get("error") else "continue"
