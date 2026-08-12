"""Turn computed findings into a business answer, and pick the chart.

The narrative is the LLM's job; the numbers in it are not. Every figure it may
quote is handed to it already computed, and the chart form is chosen by
:mod:`app.tools.chart_tool` from the shape of the data. The model may express a
preference; the tool overrides it when the data will not support it.
"""

from __future__ import annotations

from app.agents.llm import ask
from app.models import AnalysisResult, ChartSpec, Insight, Intent, QueryResult
from app.tools import chart_tool

SYSTEM = """You are an analyst briefing a regional manager of a QSR chain. They \
are not an analyst — they want to know what happened, why, and what to do.

You are given figures that have already been computed from the database. Rules:

- Use ONLY those figures. Never invent, estimate or round-trip a number that is \
not in the findings. If something is not there, do not claim it.
- headline: one sentence, the direct answer, with the key number in it.
- answer: 2-4 short sentences. What happened, then the most likely why, grounded \
in what the data shows. If a note warns about group sizes or truncation, respect \
it — do not draw the conclusion it warns against.
- recommendations: 2-3 concrete actions this manager could actually take, each \
referencing a figure from the findings. No generic advice.
- chart_preference: one of stat, kpi_row, line, area, bar, stacked_bar, \
diverging_bar, dumbbell, heatmap, table — or leave empty to let the system \
choose. chart_title: a short title for it.
"""


def run(
    question: str, intent: Intent, result: QueryResult, analysis: AnalysisResult
) -> tuple[Insight, list[ChartSpec]]:
    findings = "\n".join(f"- [{f.kind}] {f.statement}" for f in analysis.findings)
    notes = "\n".join(f"- {n}" for n in analysis.notes)
    sample = result.rows[:15]

    request = (
        f"QUESTION: {question}\n"
        f"INTERPRETED AS: {intent.restated}\n\n"
        f"COMPUTED FINDINGS:\n{findings or '- none'}\n\n"
        f"CAVEATS:\n{notes or '- none'}\n\n"
        f"DATA ({result.row_count} rows, showing {len(sample)}):\n{sample}"
    )
    insight = ask(SYSTEM, request, Insight)

    prefer = (insight.chart_preference or "").strip().lower() or None
    if prefer not in chart_tool.ChartType.__args__:  # type: ignore[attr-defined]
        prefer = None

    charts = chart_tool.suggest_charts(
        result, title=insight.chart_title or None
    )
    if prefer:
        forced = chart_tool.build_chart(
            result, title=insight.chart_title or None, prefer=prefer  # type: ignore[arg-type]
        )
        if forced is not None:
            charts = [c for c in charts if c.type == "stat"] + [forced]
    return insight, charts
