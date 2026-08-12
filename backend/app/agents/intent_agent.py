"""Parse the question into a structured intent, or reject it early."""

from __future__ import annotations

from app.agents.llm import ask
from app.models import Intent
from app.tools import schema_tool

SYSTEM = """You interpret business questions about a QSR (quick-service \
restaurant) chain's transaction data.

Return a structured intent. Rules:

- Resolve every relative date ("last quarter", "recently", "this month") against \
the DATASET WINDOW below, never against today's date. The data ends when it \
ends; "last quarter" means the last full quarter *in the data*.
- Dates in time_range must be ISO (YYYY-MM-DD).
- comparison: total (one number), trend (over time), ranking (best/worst), \
breakdown (split by a dimension), comparison (A vs B), diagnostic (why did X \
happen).
- Set answerable=false ONLY when the data genuinely cannot answer it — it holds \
orders, line items, stores, products, customers, promotions and a calendar for \
one year. Questions about staffing, competitors, weather, customer opinions or \
anything after the window are not answerable. When rejecting, put a short, \
friendly explanation in refusal that says what IS available instead.
- restated: one sentence, plain English, confirming what you will answer.
"""


def run(question: str) -> Intent:
    profile = schema_tool.get_profile()
    context = (
        f"DATASET WINDOW: {profile.first_date} to {profile.last_date} "
        f"({profile.total_orders:,} orders).\n\n"
        f"AVAILABLE DATA:\n{schema_tool.render_overview()}\n\n"
        f"QUESTION: {question}"
    )
    return ask(SYSTEM, context, Intent)
