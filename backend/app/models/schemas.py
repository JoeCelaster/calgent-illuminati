"""Shared data contracts.

These types are the seams between layers: tools produce them, agents consume
them, and the API serialises them. Defining them once here keeps the tool layer
(Phase 2) usable and testable before any agent exists.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

# --- Schema catalog ----------------------------------------------------------


class ColumnInfo(BaseModel):
    """One column, with the business meaning taken from the workbook Glossary."""

    table: str
    name: str
    sql_type: str
    nullable: bool
    is_primary_key: bool
    description: str | None = None
    key_relationship: str | None = None
    #: Distinct values, for low-cardinality categorical columns only.
    values: list[str] = Field(default_factory=list)

    @property
    def qualified_name(self) -> str:
        return f"{self.table}.{self.name}"


class TableInfo(BaseModel):
    name: str
    sheet: str
    role: Literal["fact", "dimension", "date_spine"]
    description: str
    row_count: int
    columns: list[ColumnInfo] = Field(default_factory=list)

    def column(self, name: str) -> ColumnInfo | None:
        lowered = name.lower()
        return next((c for c in self.columns if c.name == lowered), None)


class Relationship(BaseModel):
    """A foreign key, read from the database rather than parsed from prose."""

    from_table: str
    from_column: str
    to_table: str
    to_column: str

    @property
    def join_clause(self) -> str:
        return (
            f"{self.from_table}.{self.from_column} = {self.to_table}.{self.to_column}"
        )


class DatasetProfile(BaseModel):
    """Facts about the dataset as a whole — notably its real date range.

    Agents must resolve "last quarter" against this window, not against today's
    date, or every time-relative question silently returns nothing.
    """

    source_workbook: str
    imported_at: str
    first_date: str
    last_date: str
    total_orders: int
    total_net_revenue: float


# --- Intent ------------------------------------------------------------------


class TimeRange(BaseModel):
    start: str
    end: str
    label: str = ""


class Intent(BaseModel):
    """What the question is actually asking for.

    ``answerable`` is the early exit: a question this dataset cannot answer
    fails here with a helpful message, rather than three stages later as
    confident nonsense.
    """

    answerable: bool = True
    refusal: str | None = None
    restated: str = ""
    metrics: list[str] = Field(default_factory=list)
    dimensions: list[str] = Field(default_factory=list)
    filters: list[str] = Field(default_factory=list)
    time_range: TimeRange | None = None
    comparison: Literal[
        "total", "trend", "ranking", "breakdown", "comparison", "diagnostic"
    ] = "total"


class SchemaSelection(BaseModel):
    """The minimal slice of the database that answers the question."""

    tables: list[str] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    joins: list[str] = Field(default_factory=list)
    notes: str = ""


class SQLDraft(BaseModel):
    sql: str
    reasoning: str = ""


# --- Insight -----------------------------------------------------------------


class Insight(BaseModel):
    headline: str
    answer: str
    recommendations: list[str] = Field(default_factory=list)
    chart_preference: str | None = None
    chart_title: str | None = None


# --- API ---------------------------------------------------------------------


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    question: str
    ok: bool = True
    headline: str = ""
    answer: str = ""
    recommendations: list[str] = Field(default_factory=list)
    charts: list["ChartSpec"] = Field(default_factory=list)
    findings: list["Finding"] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    sql: str = ""
    row_count: int = 0
    rows: list[dict[str, Any]] = Field(default_factory=list)
    trace: list[str] = Field(default_factory=list)
    error: str | None = None
    duration_ms: float = 0.0


# --- Query execution ---------------------------------------------------------


class QueryResult(BaseModel):
    sql: str
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    duration_ms: float = 0.0

    @property
    def is_empty(self) -> bool:
        return self.row_count == 0


# --- Analysis ----------------------------------------------------------------


class Finding(BaseModel):
    """One quantified observation. Every number here came out of SQL."""

    kind: Literal[
        "total",
        "change",
        "ranking",
        "share",
        "trend",
        "outlier",
        "concentration",
        "comparison",
    ]
    statement: str
    value: float | None = None
    unit: Literal["inr", "count", "percent", "ratio", "none"] = "none"
    subject: str | None = None
    supporting: dict[str, Any] = Field(default_factory=dict)


class AnalysisResult(BaseModel):
    findings: list[Finding] = Field(default_factory=list)
    row_count: int = 0
    notes: list[str] = Field(default_factory=list)


# --- Charts ------------------------------------------------------------------

ChartType = Literal[
    "stat",           # one headline number (+ optional delta) — never a one-bar chart
    "kpi_row",        # a handful of headline numbers
    "line",           # trend over time, 2+ series
    "area",           # trend over time, single series
    "bar",            # compare magnitude across categories
    "stacked_bar",    # part-to-whole
    "diverging_bar",  # above/below a baseline
    "dumbbell",       # before -> after per item
    "heatmap",        # magnitude across a two-dimensional grid
    "table",          # too many meaningful categories to colour
]


class ChartSeries(BaseModel):
    key: str
    label: str
    #: Emphasis form: highlight this series, recede the others.
    emphasis: bool = False


class ChartSpec(BaseModel):
    """A renderer-agnostic chart description.

    The backend decides the *form*; the frontend owns pixels and palette. Form
    choice follows the data's job — magnitude, identity, polarity, or a single
    headline — rather than defaulting to a bar chart for everything.
    """

    type: ChartType
    title: str
    subtitle: str | None = None
    x: str | None = None
    x_label: str | None = None
    y_label: str | None = None
    series: list[ChartSeries] = Field(default_factory=list)
    data: list[dict[str, Any]] = Field(default_factory=list)
    value_format: Literal["currency", "number", "percent"] = "number"
    orientation: Literal["vertical", "horizontal"] = "vertical"
    #: Reference line for diverging forms (e.g. 0 for growth).
    baseline: float | None = None
    #: x-values to emphasise; the renderer recedes everything else. This is the
    #: single-series counterpart to ChartSeries.emphasis — "one bar is the point".
    highlight: list[str] = Field(default_factory=list)
    #: Why this form was chosen — useful when debugging a surprising chart.
    rationale: str | None = None
