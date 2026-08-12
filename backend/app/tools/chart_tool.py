"""Turn a result set into a chart specification.

The backend chooses the chart *form*; the frontend owns pixels, palette and
interaction. Form is chosen from the data's job — magnitude, identity, polarity,
change over time, or a single headline — rather than defaulting to a bar chart
for everything. A one-row result becomes a stat tile, not a one-bar chart; a
result with more meaningful categories than a reader can hold becomes a table.

Data shapes by form, so the renderer knows what it is receiving:

* ``stat`` / ``kpi_row`` — ``[{"label": str, "value": float}]``
* ``line`` / ``area`` / ``bar`` / ``stacked_bar`` / ``diverging_bar`` — wide rows,
  ``[{<spec.x>: str, <series.key>: float, ...}]``
* ``dumbbell`` — ``[{<spec.x>: str, "start": float, "end": float}]``
* ``heatmap`` — long rows, ``[{"x": str, "y": str, "value": float}]``
* ``table`` — the raw result rows, capped

Axis ordering deserves a note. Named periods — ``Aug``, ``Monday`` — carry no
sortable value, and getting their order wrong reverses the trend the chart
exists to show. Order comes from :func:`app.tools.schema_tool.period_order`,
which reads the dataset's real chronology out of the calendar table; failing
that, from values that sort correctly on their own; failing that, from the order
the query returned. Pass ``axis_order`` explicitly to keep this module free of
the database.
"""

from __future__ import annotations

import re
from typing import Any

from app.models import ChartSeries, ChartSpec, ChartType, QueryResult
from app.tools import analytics_tool

#: Beyond this many categories, colour and axis labels stop being readable and a
#: table serves the reader better than a chart.
MAX_CATEGORIES = 25
#: Categorical hues are assigned from a fixed, finite set; a 9th series would
#: have to be a generated hue, which is indistinguishable under colour-vision
#: deficiency. The tail folds into "Other" instead.
MAX_SERIES = 6
#: Rows carried in a table spec — enough to scroll, not enough to ship the DB.
MAX_TABLE_ROWS = 100

_OTHER = "Other"

# Percent is checked first: "margin_pct" is a percentage, "margin" is money.
_PERCENT_HINT = re.compile(
    r"(pct|percent|share|rate|ratio|growth|change|uplift|index|_%)", re.IGNORECASE
)
_CURRENCY_HINT = re.compile(
    r"(revenue|sales|value|amount|price|cogs|bill|discount|spend|margin|profit|aov|inr)",
    re.IGNORECASE,
)
_POLARITY_HINT = re.compile(
    r"(growth|change|delta|diff|variance|vs_|_vs|uplift|gap)", re.IGNORECASE
)

# Before/after column pairs, for the dumbbell form.
_PAIR_HINTS = (
    ("prior", "current"),
    ("previous", "current"),
    ("before", "after"),
    ("last", "this"),
    ("start", "end"),
    ("baseline", "actual"),
    ("q1", "q2"),
)


# --- Naming and formatting ---------------------------------------------------


def humanize(column: str) -> str:
    """``net_revenue`` -> ``Net revenue``."""
    words = column.replace("_", " ").strip()
    return words[:1].upper() + words[1:] if words else column


def infer_format(column: str) -> str:
    """Guess how a value column should be formatted from its name."""
    if _PERCENT_HINT.search(column):
        return "percent"
    if _CURRENCY_HINT.search(column):
        return "currency"
    return "number"


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _num(value: Any) -> float | None:
    return round(float(value), 2) if _is_number(value) else None


def _label(value: Any) -> str:
    return "Unknown" if value is None else str(value)


def _distinct(rows: list[dict[str, Any]], column: str) -> list[str]:
    """Distinct values in first-appearance order."""
    seen: dict[str, None] = {}
    for row in rows:
        seen.setdefault(_label(row.get(column)), None)
    return list(seen)


def _ordered_axis(
    rows: list[dict[str, Any]], column: str, axis_order: list[str] | None = None
) -> list[str]:
    """Distinct axis values, chronologically ordered."""
    ordered = analytics_tool.order_rows(rows, column, axis_order)
    return _distinct(ordered, column)


def _lookup_order(column: str) -> list[str] | None:
    """Ask the catalog for a period order, tolerating an absent database.

    Callers can pass ``axis_order`` instead; this is the convenience path so an
    agent that forgets still gets a correctly ordered axis.
    """
    try:
        from app.tools import schema_tool

        return list(schema_tool.period_order(column)) or None
    except Exception:  # no database yet, or not a calendar column
        return None


# --- Pivoting ----------------------------------------------------------------


def _series_totals(
    rows: list[dict[str, Any]], series_column: str, value_column: str
) -> dict[str, float]:
    totals: dict[str, float] = {}
    for row in rows:
        value = row.get(value_column)
        if _is_number(value):
            key = _label(row.get(series_column))
            totals[key] = totals.get(key, 0.0) + abs(float(value))
    return totals


def _pivot(
    rows: list[dict[str, Any]],
    x_column: str,
    series_column: str,
    value_column: str,
    max_series: int = MAX_SERIES,
    axis_order: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str], bool]:
    """Long rows -> wide rows keyed by series, tail folded into "Other"."""
    totals = _series_totals(rows, series_column, value_column)
    ranked = sorted(totals, key=lambda k: totals[k], reverse=True)
    kept = ranked[:max_series]
    folded = len(ranked) > len(kept)

    axis = _ordered_axis(rows, x_column, axis_order)
    # A series value colliding with the x field name would overwrite the axis.
    def key_for(name: str) -> str:
        return f"{name} " if name == x_column else name

    wide: dict[str, dict[str, Any]] = {x: {x_column: x} for x in axis}
    for row in rows:
        value = row.get(value_column)
        if not _is_number(value):
            continue
        x = _label(row.get(x_column))
        name = _label(row.get(series_column))
        key = key_for(name if name in kept else _OTHER)
        bucket = wide.setdefault(x, {x_column: x})
        bucket[key] = round(bucket.get(key, 0.0) + float(value), 2)

    keys = [key_for(k) for k in kept] + ([key_for(_OTHER)] if folded else [])
    data = [wide[x] for x in axis]
    # Absent combinations become explicit zeros so stacks and lines stay aligned.
    for point in data:
        for key in keys:
            point.setdefault(key, 0.0)
    return data, keys, folded


# --- Individual forms --------------------------------------------------------


def stat(
    label: str, value: float, unit_column: str | None = None, subtitle: str | None = None
) -> ChartSpec:
    """One headline number. Never rendered as a single bar."""
    return ChartSpec(
        type="stat",
        title=label,
        subtitle=subtitle,
        data=[{"label": label, "value": _num(value)}],
        value_format=infer_format(unit_column or label),  # type: ignore[arg-type]
        rationale="A single value is a headline, not a comparison.",
    )


def kpi_row(row: dict[str, Any], numeric_columns: list[str], title: str) -> ChartSpec:
    return ChartSpec(
        type="kpi_row",
        title=title,
        data=[
            {"label": humanize(c), "value": _num(row[c]), "format": infer_format(c)}
            for c in numeric_columns
            if _is_number(row.get(c))
        ],
        rationale="A handful of headline numbers reads better as tiles than as bars.",
    )


def time_series(
    rows: list[dict[str, Any]],
    date_column: str,
    value_column: str,
    series_column: str | None = None,
    title: str | None = None,
    emphasis: str | None = None,
    axis_order: list[str] | None = None,
) -> ChartSpec:
    """Trend over time — area for one series, line for several."""
    heading = title or f"{humanize(value_column)} over time"
    axis_order = axis_order or _lookup_order(date_column)

    if series_column:
        data, keys, folded = _pivot(
            rows, date_column, series_column, value_column, axis_order=axis_order
        )
        return ChartSpec(
            type="line",
            title=heading,
            subtitle=(
                f"Top {MAX_SERIES} by {humanize(value_column).lower()}; the rest "
                f"grouped as {_OTHER}."
                if folded
                else None
            ),
            x=date_column,
            x_label=humanize(date_column),
            y_label=humanize(value_column),
            series=[
                ChartSeries(key=k, label=k.strip(), emphasis=(k.strip() == emphasis))
                for k in keys
            ],
            data=data,
            value_format=infer_format(value_column),  # type: ignore[arg-type]
            rationale="Several series tracked over time — a line chart keeps each "
            "readable without stacking them.",
        )

    axis = _ordered_axis(rows, date_column, axis_order)
    by_x = {_label(r.get(date_column)): r for r in rows}
    data = [
        {date_column: x, value_column: _num(by_x[x].get(value_column))}
        for x in axis
        if x in by_x
    ]
    return ChartSpec(
        type="area",
        title=heading,
        x=date_column,
        x_label=humanize(date_column),
        y_label=humanize(value_column),
        series=[ChartSeries(key=value_column, label=humanize(value_column))],
        data=data,
        value_format=infer_format(value_column),  # type: ignore[arg-type]
        rationale="A single measure over time — area gives the trend a readable "
        "silhouette.",
    )


def category_bar(
    rows: list[dict[str, Any]],
    label_column: str,
    value_column: str,
    title: str | None = None,
    emphasis: str | None = None,
    axis_order: list[str] | None = None,
) -> ChartSpec:
    """Compare magnitude across categories, largest first.

    Unless the categories have an inherent order — days of the week belong in
    week order, and re-sorting them by revenue destroys the shape the reader is
    looking for. Then the leader is carried by emphasis instead of by position.
    """
    usable = [r for r in rows if _is_number(r.get(value_column))]
    axis_order = axis_order or _lookup_order(label_column)

    if axis_order:
        usable = analytics_tool.order_rows(usable, label_column, axis_order)
    else:
        usable = sorted(usable, key=lambda r: float(r[value_column]), reverse=True)

    data = [
        {label_column: _label(r.get(label_column)), value_column: _num(r[value_column])}
        for r in usable
    ]
    labels = [str(d[label_column]) for d in data]
    # Long names and long lists both need the horizontal form to stay legible.
    horizontal = len(data) > 7 or (
        labels and sum(len(x) for x in labels) / len(labels) > 14
    )
    leader = emphasis or (
        max(data, key=lambda d: d[value_column])[label_column] if data else None
    )

    return ChartSpec(
        type="bar",
        title=title or f"{humanize(value_column)} by {humanize(label_column).lower()}",
        x=label_column,
        x_label=humanize(label_column),
        y_label=humanize(value_column),
        series=[ChartSeries(key=value_column, label=humanize(value_column))],
        data=data,
        value_format=infer_format(value_column),  # type: ignore[arg-type]
        orientation="horizontal" if horizontal else "vertical",
        highlight=[str(leader)] if leader else [],
        rationale=(
            "Categories have their own order, so the axis keeps it and the "
            "strongest is highlighted."
            if axis_order
            else "Comparing magnitude across categories; one series, so the "
            "leader is highlighted rather than every bar coloured."
        ),
    )


def diverging_bar(
    rows: list[dict[str, Any]],
    label_column: str,
    value_column: str,
    title: str | None = None,
    baseline: float = 0.0,
) -> ChartSpec:
    """Above/below a baseline — the form for growth, variance and gaps."""
    usable = sorted(
        (r for r in rows if _is_number(r.get(value_column))),
        key=lambda r: float(r[value_column]),
        reverse=True,
    )
    data = [
        {label_column: _label(r.get(label_column)), value_column: _num(r[value_column])}
        for r in usable
    ]
    return ChartSpec(
        type="diverging_bar",
        title=title or f"{humanize(value_column)} by {humanize(label_column).lower()}",
        x=label_column,
        x_label=humanize(label_column),
        y_label=humanize(value_column),
        series=[ChartSeries(key=value_column, label=humanize(value_column))],
        data=data,
        value_format=infer_format(value_column),  # type: ignore[arg-type]
        orientation="horizontal" if len(data) > 7 else "vertical",
        baseline=baseline,
        rationale=f"Values fall on both sides of {baseline:g}, so polarity is the "
        "point — a diverging bar reads direction at a glance.",
    )


def stacked_bar(
    rows: list[dict[str, Any]],
    label_column: str,
    series_column: str,
    value_column: str,
    title: str | None = None,
    axis_order: list[str] | None = None,
) -> ChartSpec:
    """Part-to-whole across categories."""
    data, keys, folded = _pivot(
        rows,
        label_column,
        series_column,
        value_column,
        axis_order=axis_order or _lookup_order(label_column),
    )
    long_names = sum(len(x) for x in _distinct(rows, label_column)) / max(
        len(_distinct(rows, label_column)), 1
    )
    return ChartSpec(
        type="stacked_bar",
        title=title
        or f"{humanize(value_column)} by {humanize(label_column).lower()} "
        f"and {humanize(series_column).lower()}",
        subtitle=f"Tail grouped as {_OTHER}." if folded else None,
        x=label_column,
        x_label=humanize(label_column),
        y_label=humanize(value_column),
        series=[ChartSeries(key=k, label=k.strip()) for k in keys],
        data=data,
        value_format=infer_format(value_column),  # type: ignore[arg-type]
        orientation="horizontal" if len(data) > 7 or long_names > 14 else "vertical",
        rationale="Each category splits into parts of its own whole, which is what "
        "stacking shows.",
    )


def dumbbell(
    rows: list[dict[str, Any]],
    label_column: str,
    start_column: str,
    end_column: str,
    title: str | None = None,
) -> ChartSpec:
    """Before -> after per item, sorted by the size of the move."""
    usable = [
        r
        for r in rows
        if _is_number(r.get(start_column)) and _is_number(r.get(end_column))
    ]
    usable.sort(key=lambda r: float(r[end_column]) - float(r[start_column]))
    data = [
        {
            label_column: _label(r.get(label_column)),
            "start": _num(r[start_column]),
            "end": _num(r[end_column]),
            "change": round(float(r[end_column]) - float(r[start_column]), 2),
        }
        for r in usable
    ]
    return ChartSpec(
        type="dumbbell",
        title=title or f"{humanize(start_column)} → {humanize(end_column)}",
        x=label_column,
        x_label=humanize(label_column),
        series=[
            ChartSeries(key="start", label=humanize(start_column)),
            ChartSeries(key="end", label=humanize(end_column), emphasis=True),
        ],
        data=data,
        value_format=infer_format(end_column),  # type: ignore[arg-type]
        orientation="horizontal",
        rationale="Two points per item — a dumbbell shows the move itself, which "
        "paired bars bury.",
    )


def heatmap(
    rows: list[dict[str, Any]],
    x_column: str,
    y_column: str,
    value_column: str,
    title: str | None = None,
) -> ChartSpec:
    """Magnitude across a two-dimensional grid."""
    data = [
        {
            "x": _label(r.get(x_column)),
            "y": _label(r.get(y_column)),
            "value": _num(r[value_column]),
        }
        for r in rows
        if _is_number(r.get(value_column))
    ]
    return ChartSpec(
        type="heatmap",
        title=title
        or f"{humanize(value_column)} by {humanize(x_column).lower()} "
        f"and {humanize(y_column).lower()}",
        x=x_column,
        x_label=humanize(x_column),
        y_label=humanize(y_column),
        series=[ChartSeries(key="value", label=humanize(value_column))],
        data=data,
        value_format=infer_format(value_column),  # type: ignore[arg-type]
        rationale="A grid of two dimensions — a heatmap shows the whole pattern "
        "where a grouped bar chart would need one bar per cell.",
    )


def data_table(
    result: QueryResult, title: str = "Query result", reason: str | None = None
) -> ChartSpec:
    """The honest fallback when there is no readable chart."""
    rows = result.rows[:MAX_TABLE_ROWS]
    return ChartSpec(
        type="table",
        title=title,
        subtitle=(
            f"Showing {len(rows)} of {result.row_count} rows."
            if result.row_count > len(rows)
            else None
        ),
        series=[ChartSeries(key=c, label=humanize(c)) for c in result.columns],
        data=rows,
        rationale=reason or "More categories than a chart can distinguish.",
    )


# --- Form selection ----------------------------------------------------------


def _find_pair(numeric_columns: list[str]) -> tuple[str, str] | None:
    """Detect a before/after column pair, e.g. prior_revenue + current_revenue."""
    lowered = {c.lower(): c for c in numeric_columns}
    for before, after in _PAIR_HINTS:
        start = next((v for k, v in lowered.items() if before in k), None)
        end = next((v for k, v in lowered.items() if after in k), None)
        if start and end and start != end:
            return start, end
    return None


def _crosses_zero(rows: list[dict[str, Any]], column: str) -> bool:
    values = [float(r[column]) for r in rows if _is_number(r.get(column))]
    return bool(values) and min(values) < 0 < max(values)


def build_chart(
    result: QueryResult,
    title: str | None = None,
    value_column: str | None = None,
    label_column: str | None = None,
    series_column: str | None = None,
    emphasis: str | None = None,
    prefer: ChartType | None = None,
    axis_order: list[str] | None = None,
) -> ChartSpec | None:
    """Choose a form for a result set and build its spec.

    Returns ``None`` for an empty result — an empty chart is worse than no
    chart, and the Insight Agent should say the query found nothing instead.

    ``prefer`` is honoured when the data supports that form and ignored
    otherwise; an agent asking for a pie chart of 40 stores gets the table it
    actually needs, with the substitution recorded in ``rationale``.
    """
    rows = result.rows
    if not rows:
        return None

    roles = analytics_tool.infer_columns(rows)
    numeric = [c for c in roles["numeric"] if c != value_column]
    numeric = ([value_column] if value_column else []) + numeric
    numeric = [c for c in dict.fromkeys(numeric) if c in rows[0]]
    labels = roles["label"]
    dates = roles["date"]

    if not numeric:
        return data_table(result, title or "Query result", "No numeric column to plot.")

    value = value_column or numeric[0]
    # With both `year` and `month` present, the finer column is the axis and the
    # coarser one becomes the series — that is a seasonality comparison, and
    # taking them in column order would instead plot 12 series across 2 points.
    date = max(dates, key=lambda c: len(_distinct(rows, c))) if dates else None

    # One row is a headline, not a comparison.
    if len(rows) == 1:
        if len(numeric) == 1:
            headline = title or humanize(value)
            return stat(headline, float(rows[0][value]), unit_column=value)
        if len(numeric) <= 4:
            return kpi_row(rows[0], numeric, title or "Summary")
        return data_table(result, title or "Summary", "More numbers than tiles fit.")

    if prefer:
        forced = _honour_preference(
            prefer,
            result,
            rows,
            value,
            labels,
            dates,
            series_column,
            title,
            emphasis,
            axis_order,
        )
        if forced is not None:
            return forced

    # Time on the x-axis wins: a trend is what the reader looks for first.
    if date:
        coarser = [c for c in dates if c != date and len(_distinct(rows, c)) <= 6]
        breakdown = series_column or next(
            (c for c in labels + coarser if c != date), None
        )
        if breakdown and len(_distinct(rows, breakdown)) > 1:
            return time_series(rows, date, value, breakdown, title, emphasis, axis_order)
        return time_series(rows, date, value, None, title, emphasis, axis_order)

    label = label_column or (labels[0] if labels else None)
    if not label:
        return data_table(result, title or "Query result", "No category to plot against.")

    second = series_column or next((c for c in labels if c != label), None)

    # Two categorical dimensions: a stack if the inner one is small, else a grid.
    if second:
        outer, inner = len(_distinct(rows, label)), len(_distinct(rows, second))
        if inner <= 5 and outer <= 12:
            return stacked_bar(rows, label, second, value, title, axis_order)
        if outer >= 3 and inner >= 3:
            return heatmap(rows, label, second, value, title)

    # Before/after pairs read as movement, not as two independent measures.
    pair = _find_pair(numeric)
    if pair and len(rows) <= 20:
        return dumbbell(rows, label, pair[0], pair[1], title)

    if _crosses_zero(rows, value) or _POLARITY_HINT.search(value):
        return diverging_bar(rows, label, value, title)

    if len(_distinct(rows, label)) > MAX_CATEGORIES:
        return data_table(
            result,
            title or "Query result",
            f"{len(_distinct(rows, label))} categories — beyond what a chart can "
            "label legibly.",
        )

    return category_bar(rows, label, value, title, emphasis, axis_order)


def _honour_preference(
    prefer: ChartType,
    result: QueryResult,
    rows: list[dict[str, Any]],
    value: str,
    labels: list[str],
    dates: list[str],
    series_column: str | None,
    title: str | None,
    emphasis: str | None,
    axis_order: list[str] | None = None,
) -> ChartSpec | None:
    """Build the requested form if the data supports it, else fall through."""
    label = labels[0] if labels else None
    date = dates[0] if dates else None
    second = series_column or (
        next((c for c in labels if c != label), None) if label else None
    )

    if prefer == "table":
        return data_table(result, title or "Query result", "Requested as a table.")
    if prefer in ("line", "area") and date:
        return time_series(
            rows,
            date,
            value,
            second if prefer == "line" else None,
            title,
            emphasis,
            axis_order,
        )
    if prefer == "bar" and label:
        return category_bar(rows, label, value, title, emphasis, axis_order)
    if prefer == "diverging_bar" and label:
        return diverging_bar(rows, label, value, title)
    if prefer == "stacked_bar" and label and second:
        return stacked_bar(rows, label, second, value, title, axis_order)
    if prefer == "heatmap" and label and second:
        return heatmap(rows, label, second, value, title)
    if prefer == "dumbbell" and label:
        pair = _find_pair([c for c in rows[0] if _is_number(rows[0].get(c))])
        if pair:
            return dumbbell(rows, label, pair[0], pair[1], title)
    return None


def suggest_charts(
    result: QueryResult,
    title: str | None = None,
    value_column: str | None = None,
    emphasis: str | None = None,
) -> list[ChartSpec]:
    """The primary chart, led by a total when one is meaningful.

    A breakdown answers "how is it distributed?" but the reader usually wants
    "how big is it?" first. Where the values sum to a meaningful whole, the
    total leads as a stat tile and the breakdown follows.
    """
    primary = build_chart(
        result, title=title, value_column=value_column, emphasis=emphasis
    )
    if primary is None:
        return []

    specs: list[ChartSpec] = []
    if primary.type in ("bar", "stacked_bar", "area"):
        column = value_column or primary.series[0].key
        values = [
            float(r[column]) for r in result.rows if _is_number(r.get(column))
        ]
        # Percentages and indices do not sum to anything a reader should see.
        if values and infer_format(column) != "percent" and not result.truncated:
            specs.append(
                stat(
                    f"Total {humanize(column).lower()}",
                    sum(values),
                    unit_column=column,
                    subtitle=f"Across {len(values):,} rows",
                )
            )

    specs.append(primary)
    return specs
