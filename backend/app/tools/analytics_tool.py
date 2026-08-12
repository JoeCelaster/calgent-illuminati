"""Deterministic analysis over query results.

Every function here is plain Python. The LLM decides *which* analysis fits a
question; this module computes it. That split is deliberate — a language model
asked to compute a growth rate will often produce a plausible number rather than
the correct one, and a business user cannot tell the difference.

All functions take ``rows`` as a list of dicts (a :class:`QueryResult.rows`) and
return :class:`Finding` objects carrying both a sentence and the underlying
number.
"""

from __future__ import annotations

import datetime as dt
import math
import re
import statistics
from typing import Any, Iterable

from app.models import AnalysisResult, Finding, QueryResult

# --- Column role inference ---------------------------------------------------

_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}(-\d{2})?")

# Anchored to the *end* of the name on purpose. A loose search for "day" also
# matches ``day_count``, which would classify a count of trading days as a time
# axis and send a group comparison down the trend path — the failure mode is
# silent and the resulting analysis is wrong, not merely odd.
_PERIOD_NAME = re.compile(
    r"^(?:[a-z0-9]+_)*(date|datetime|year|month|month_no|week|weeknum|day|quarter|period)$",
    re.IGNORECASE,
)
_NUMERIC_STRING = re.compile(r"^-?\d+(\.\d+)?$")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _first_present(rows: list[dict[str, Any]], column: str) -> Any:
    for row in rows:
        if row.get(column) is not None:
            return row[column]
    return None


def infer_columns(rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Classify result columns into date, numeric and label roles.

    Used by both the Analysis Agent (what can I compute?) and the chart tool
    (what shape is this?).
    """
    if not rows:
        return {"date": [], "numeric": [], "label": []}

    date_cols: list[str] = []
    numeric_cols: list[str] = []
    label_cols: list[str] = []

    for column in rows[0].keys():
        sample = _first_present(rows, column)
        period_name = bool(_PERIOD_NAME.match(column))

        if isinstance(sample, (dt.date, dt.datetime)) or (
            isinstance(sample, str) and _DATE_PATTERN.match(sample)
        ):
            date_cols.append(column)
        elif _is_number(sample):
            # A number named like a period (year, month_no) is an axis, not a measure.
            if period_name and _looks_like_period(rows, column):
                date_cols.append(column)
            else:
                numeric_cols.append(column)
        elif period_name:
            # A named period — "Aug", "Q3". Chronological, but not self-sorting;
            # see order_rows.
            date_cols.append(column)
        else:
            label_cols.append(column)

    return {"date": date_cols, "numeric": numeric_cols, "label": label_cols}


def _looks_like_period(rows: list[dict[str, Any]], column: str) -> bool:
    values = {row.get(column) for row in rows if row.get(column) is not None}
    return len(values) <= 366 and all(
        isinstance(v, int) and 1 <= v <= 2100 for v in values
    )


def order_rows(
    rows: list[dict[str, Any]],
    column: str,
    known_order: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Put rows in chronological order along ``column``.

    Three cases, in order of confidence:

    1. ``known_order`` — the dataset's own sequence, from
       :func:`app.tools.schema_tool.period_order`. This is the only thing that
       can order ``Aug…Jul`` correctly: the label "Aug" carries no year, and
       both alphabetical and January-first orderings put this dataset's year
       back to front.
    2. Self-sorting values — ISO dates and numbers sort correctly as they are.
    3. Neither — keep the order the query returned. The SQL's own ``ORDER BY``
       is a better guess than any ordering we could invent, and inventing one
       silently reverses trends.
    """
    if known_order:
        rank = {str(value): i for i, value in enumerate(known_order)}
        if any(str(r.get(column)) in rank for r in rows):
            fallback = len(rank)
            return sorted(rows, key=lambda r: rank.get(str(r.get(column)), fallback))

    values = [r.get(column) for r in rows if r.get(column) is not None]
    if not values:
        return list(rows)

    if all(isinstance(v, (dt.date, dt.datetime)) for v in values):
        return sorted(rows, key=lambda r: str(r.get(column) or ""))
    if all(isinstance(v, str) and _DATE_PATTERN.match(v) for v in values):
        return sorted(rows, key=lambda r: str(r.get(column) or ""))
    if all(_is_number(v) or (isinstance(v, str) and _NUMERIC_STRING.match(v)) for v in values):
        return sorted(rows, key=lambda r: float(r.get(column) or 0))

    return list(rows)


def _values(rows: Iterable[dict[str, Any]], column: str) -> list[float]:
    return [float(r[column]) for r in rows if _is_number(r.get(column))]


def _pct_change(current: float, prior: float) -> float | None:
    if prior == 0:
        return None
    return (current - prior) / abs(prior) * 100.0


def _fmt(value: float, unit: str = "none") -> str:
    if unit == "inr":
        return f"₹{value:,.0f}"
    if unit == "percent":
        return f"{value:,.1f}%"
    if unit == "count":
        return f"{value:,.0f}"
    return f"{value:,.2f}"


# --- Individual analyses -----------------------------------------------------


def total(rows: list[dict[str, Any]], column: str, unit: str = "none") -> Finding | None:
    values = _values(rows, column)
    if not values:
        return None
    amount = sum(values)
    return Finding(
        kind="total",
        statement=f"Total {column.replace('_', ' ')} is {_fmt(amount, unit)}.",
        value=round(amount, 2),
        unit=unit,  # type: ignore[arg-type]
        supporting={"rows": len(values), "mean": round(statistics.fmean(values), 2)},
    )


def rank_items(
    rows: list[dict[str, Any]],
    label_column: str,
    value_column: str,
    top_n: int = 3,
    unit: str = "none",
) -> list[Finding]:
    """Identify the strongest and weakest items."""
    usable = [r for r in rows if _is_number(r.get(value_column)) and r.get(label_column)]
    if len(usable) < 2:
        return []

    ordered = sorted(usable, key=lambda r: float(r[value_column]), reverse=True)
    findings: list[Finding] = []

    best = ordered[0]
    findings.append(
        Finding(
            kind="ranking",
            statement=(
                f"{best[label_column]} leads on {value_column.replace('_', ' ')} "
                f"at {_fmt(float(best[value_column]), unit)}."
            ),
            value=round(float(best[value_column]), 2),
            unit=unit,  # type: ignore[arg-type]
            subject=str(best[label_column]),
            supporting={
                "top": [
                    {"label": r[label_column], "value": round(float(r[value_column]), 2)}
                    for r in ordered[:top_n]
                ]
            },
        )
    )

    worst = ordered[-1]
    findings.append(
        Finding(
            kind="ranking",
            statement=(
                f"{worst[label_column]} trails on {value_column.replace('_', ' ')} "
                f"at {_fmt(float(worst[value_column]), unit)}."
            ),
            value=round(float(worst[value_column]), 2),
            unit=unit,  # type: ignore[arg-type]
            subject=str(worst[label_column]),
            supporting={
                "bottom": [
                    {"label": r[label_column], "value": round(float(r[value_column]), 2)}
                    for r in ordered[-top_n:]
                ]
            },
        )
    )

    top_value, bottom_value = float(best[value_column]), float(worst[value_column])
    if bottom_value > 0:
        findings.append(
            Finding(
                kind="comparison",
                statement=(
                    f"The best performer is {top_value / bottom_value:.1f}x the weakest "
                    f"({best[label_column]} vs {worst[label_column]})."
                ),
                value=round(top_value / bottom_value, 2),
                unit="ratio",
                supporting={"best": top_value, "worst": bottom_value},
            )
        )

    return findings


def share_of_total(
    rows: list[dict[str, Any]], label_column: str, value_column: str
) -> list[Finding]:
    """Contribution of each item to the whole."""
    usable = [r for r in rows if _is_number(r.get(value_column)) and r.get(label_column)]
    grand_total = sum(float(r[value_column]) for r in usable)
    if not usable or grand_total <= 0:
        return []

    ordered = sorted(usable, key=lambda r: float(r[value_column]), reverse=True)
    leader = ordered[0]
    share = float(leader[value_column]) / grand_total * 100

    return [
        Finding(
            kind="share",
            statement=(
                f"{leader[label_column]} accounts for {share:.1f}% of the total."
            ),
            value=round(share, 2),
            unit="percent",
            subject=str(leader[label_column]),
            supporting={
                "breakdown": [
                    {
                        "label": r[label_column],
                        "value": round(float(r[value_column]), 2),
                        "share_pct": round(float(r[value_column]) / grand_total * 100, 2),
                    }
                    for r in ordered
                ]
            },
        )
    ]


def concentration(
    rows: list[dict[str, Any]], label_column: str, value_column: str, top_n: int = 5
) -> Finding | None:
    """How much of the total sits in the top few items."""
    usable = [r for r in rows if _is_number(r.get(value_column))]
    if len(usable) <= top_n:
        return None

    ordered = sorted(usable, key=lambda r: float(r[value_column]), reverse=True)
    grand_total = sum(float(r[value_column]) for r in ordered)
    if grand_total <= 0:
        return None

    top_share = sum(float(r[value_column]) for r in ordered[:top_n]) / grand_total * 100
    return Finding(
        kind="concentration",
        statement=(
            f"The top {top_n} of {len(ordered)} account for {top_share:.1f}% "
            "of the total."
        ),
        value=round(top_share, 2),
        unit="percent",
        supporting={"top_n": top_n, "population": len(ordered)},
    )


def trend(
    rows: list[dict[str, Any]],
    date_column: str,
    value_column: str,
    unit: str = "none",
    known_order: Iterable[str] | None = None,
) -> list[Finding]:
    """Direction and size of change across an ordered series."""
    usable = [
        r
        for r in rows
        if _is_number(r.get(value_column)) and r.get(date_column) is not None
    ]
    if len(usable) < 3:
        return []

    ordered = order_rows(usable, date_column, known_order)
    series = [float(r[value_column]) for r in ordered]
    findings: list[Finding] = []

    first, last = series[0], series[-1]
    change = _pct_change(last, first)
    if change is not None:
        direction = "rose" if change > 0 else "fell" if change < 0 else "was flat"
        findings.append(
            Finding(
                kind="trend",
                statement=(
                    f"{value_column.replace('_', ' ').capitalize()} {direction} "
                    f"{abs(change):.1f}% from {ordered[0][date_column]} "
                    f"({_fmt(first, unit)}) to {ordered[-1][date_column]} "
                    f"({_fmt(last, unit)})."
                ),
                value=round(change, 2),
                unit="percent",
                supporting={"first": first, "last": last, "points": len(series)},
            )
        )

    # Compare the two halves — more robust to single-period noise than endpoints.
    midpoint = len(series) // 2
    early, late = series[:midpoint], series[midpoint:]
    if early and late:
        half_change = _pct_change(statistics.fmean(late), statistics.fmean(early))
        if half_change is not None:
            findings.append(
                Finding(
                    kind="change",
                    statement=(
                        f"The later half of the period averaged "
                        f"{abs(half_change):.1f}% "
                        f"{'above' if half_change >= 0 else 'below'} the earlier half."
                    ),
                    value=round(half_change, 2),
                    unit="percent",
                    supporting={
                        "early_mean": round(statistics.fmean(early), 2),
                        "late_mean": round(statistics.fmean(late), 2),
                    },
                )
            )

    peak = max(ordered, key=lambda r: float(r[value_column]))
    findings.append(
        Finding(
            kind="outlier",
            statement=(
                f"The peak was {_fmt(float(peak[value_column]), unit)} "
                f"at {peak[date_column]}."
            ),
            value=round(float(peak[value_column]), 2),
            unit=unit,  # type: ignore[arg-type]
            subject=str(peak[date_column]),
        )
    )
    return findings


def period_over_period(
    current: float, prior: float, label: str = "Revenue", unit: str = "inr"
) -> Finding:
    """Compare two periods explicitly."""
    change = _pct_change(current, prior)
    if change is None:
        statement = (
            f"{label} was {_fmt(current, unit)} in the current period; the prior "
            "period was zero, so no percentage change can be computed."
        )
    else:
        direction = "up" if change > 0 else "down" if change < 0 else "unchanged"
        statement = (
            f"{label} is {direction} {abs(change):.1f}% "
            f"({_fmt(prior, unit)} → {_fmt(current, unit)})."
        )

    return Finding(
        kind="change",
        statement=statement,
        value=round(change, 2) if change is not None else None,
        unit="percent",
        supporting={"current": current, "prior": prior},
    )


def detect_outliers(
    rows: list[dict[str, Any]],
    label_column: str,
    value_column: str,
    threshold: float = 2.0,
) -> list[Finding]:
    """Flag items more than ``threshold`` standard deviations from the mean."""
    usable = [r for r in rows if _is_number(r.get(value_column)) and r.get(label_column)]
    if len(usable) < 5:
        return []

    series = [float(r[value_column]) for r in usable]
    mean = statistics.fmean(series)
    try:
        deviation = statistics.stdev(series)
    except statistics.StatisticsError:
        return []
    if deviation == 0 or math.isnan(deviation):
        return []

    findings: list[Finding] = []
    for row in usable:
        value = float(row[value_column])
        z = (value - mean) / deviation
        if abs(z) >= threshold:
            findings.append(
                Finding(
                    kind="outlier",
                    statement=(
                        f"{row[label_column]} is an outlier at {value:,.2f}, "
                        f"{abs(z):.1f} standard deviations "
                        f"{'above' if z > 0 else 'below'} the average of {mean:,.2f}."
                    ),
                    value=round(value, 2),
                    subject=str(row[label_column]),
                    supporting={"z_score": round(z, 2), "mean": round(mean, 2)},
                )
            )
    return findings[:5]


def compare_groups(
    rows: list[dict[str, Any]],
    label_column: str,
    value_column: str,
    count_column: str | None = None,
) -> tuple[list[Finding], list[str]]:
    """Compare groups, warning when unequal group sizes confound the totals.

    This guard matters concretely here. Weekdays out-total weekends on revenue
    only because there are roughly 2.5x as many weekday days; per trading day,
    weekends are about 19% *ahead*. Either raw sums or average bill size alone
    would say weekends underperform, which is backwards. Comparing groups of
    different sizes without normalising is the easiest way to reach a
    confidently wrong conclusion on this dataset.
    """
    findings = rank_items(rows, label_column, value_column)
    notes: list[str] = []

    if count_column:
        counts = _values(rows, count_column)
        if len(counts) >= 2 and min(counts) > 0:
            spread = max(counts) / min(counts)
            if spread >= 1.25:
                notes.append(
                    f"Group sizes differ by {spread:.1f}x ({count_column} ranges "
                    f"{min(counts):,.0f}–{max(counts):,.0f}). Totals reflect group "
                    "size as much as performance — compare rates or per-unit "
                    "averages before concluding."
                )

    return findings, notes


# --- Automatic dispatch ------------------------------------------------------


def analyze(
    result: QueryResult,
    value_column: str | None = None,
    label_column: str | None = None,
    unit: str = "none",
    known_order: Iterable[str] | None = None,
) -> AnalysisResult:
    """Run whichever analyses the result set supports.

    The Analysis Agent can call individual functions when it knows what it
    wants; this is the sensible default when it does not.
    """
    rows = result.rows
    if not rows:
        return AnalysisResult(
            findings=[],
            row_count=0,
            notes=["The query returned no rows, so no analysis was possible."],
        )

    roles = infer_columns(rows)
    value_column = value_column or (roles["numeric"][0] if roles["numeric"] else None)
    label_column = label_column or (roles["label"][0] if roles["label"] else None)
    date_column = roles["date"][0] if roles["date"] else None

    findings: list[Finding] = []
    notes: list[str] = []

    if value_column is None:
        return AnalysisResult(
            findings=[],
            row_count=len(rows),
            notes=["No numeric column to analyse."],
        )

    # A single row is a headline number, not a comparison.
    if len(rows) == 1:
        single = total(rows, value_column, unit)
        return AnalysisResult(
            findings=[single] if single else [],
            row_count=1,
            notes=notes,
        )

    if date_column:
        findings.extend(trend(rows, date_column, value_column, unit, known_order))
    elif label_column:
        count_column = next(
            (c for c in roles["numeric"] if c != value_column and "count" in c.lower()),
            None,
        )
        group_findings, group_notes = compare_groups(
            rows, label_column, value_column, count_column
        )
        findings.extend(group_findings)
        findings.extend(share_of_total(rows, label_column, value_column))
        notes.extend(group_notes)

        spike = concentration(rows, label_column, value_column)
        if spike:
            findings.append(spike)
        findings.extend(detect_outliers(rows, label_column, value_column))

    grand = total(rows, value_column, unit)
    if grand:
        findings.insert(0, grand)

    if result.truncated:
        notes.append(
            f"Results were truncated at {result.row_count} rows, so totals here "
            "cover only the rows returned."
        )

    return AnalysisResult(findings=findings, row_count=len(rows), notes=notes)
