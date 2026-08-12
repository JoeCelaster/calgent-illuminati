"""HTTP surface.

``/ask`` always returns 200 with a structured body — a question that cannot be
answered is a normal outcome of an analytics tool, not an HTTP error, and the
UI renders the reason the same way it renders an answer.
"""

from __future__ import annotations

from fastapi import APIRouter
from loguru import logger

from app import config
from app.database.connection import DatabaseNotInitializedError, database_exists
from app.graph import workflow
from app.models import AskRequest, AskResponse
from app.tools import schema_tool

router = APIRouter()


@router.get("/health")
def health() -> dict:
    ready = database_exists()
    llm_ready, llm_reason = config.llm_configured()
    detail: dict = {
        "status": "ok" if ready else "database missing",
        "database": ready,
        "llm": llm_ready or llm_reason,
        "deployment": config.AZURE_OPENAI_DEPLOYMENT,
    }
    if ready:
        try:
            profile = schema_tool.get_profile()
            detail |= {
                "coverage": f"{profile.first_date} → {profile.last_date}",
                "orders": profile.total_orders,
                "tables": len(schema_tool.get_tables()),
            }
        except Exception as exc:  # a half-built database should say so
            detail |= {"status": "database unreadable", "error": str(exc)}
    return detail


@router.get("/schema")
def schema() -> dict:
    """What the assistant knows about — also useful for debugging a bad answer."""
    return {
        "profile": schema_tool.get_profile().model_dump(),
        "tables": [t.model_dump() for t in schema_tool.get_tables()],
        "relationships": [r.model_dump() for r in schema_tool.get_relationships()],
    }


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    question = (request.question or "").strip()
    if not question:
        return AskResponse(
            question="", ok=False, error="Ask a question to get started."
        )

    logger.info(f"Q: {question}")
    try:
        return workflow.ask(question)
    except DatabaseNotInitializedError as exc:
        return AskResponse(question=question, ok=False, error=str(exc))
    except Exception as exc:  # the graph handles its own errors; this is the net
        logger.exception("unhandled failure")
        return AskResponse(
            question=question, ok=False, error=f"Something went wrong: {exc}"
        )
