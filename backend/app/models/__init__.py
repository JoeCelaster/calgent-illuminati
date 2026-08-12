"""Shared data contracts between tools, agents and the API."""

from app.models.schemas import (
    AnalysisResult,
    AskRequest,
    AskResponse,
    ChartSeries,
    ChartSpec,
    ChartType,
    ColumnInfo,
    DatasetProfile,
    Finding,
    Insight,
    Intent,
    QueryResult,
    Relationship,
    SchemaSelection,
    SQLDraft,
    TableInfo,
    TimeRange,
)

AskResponse.model_rebuild()

__all__ = [
    "AnalysisResult",
    "AskRequest",
    "AskResponse",
    "ChartSeries",
    "ChartSpec",
    "ChartType",
    "ColumnInfo",
    "DatasetProfile",
    "Finding",
    "Insight",
    "Intent",
    "QueryResult",
    "Relationship",
    "SQLDraft",
    "SchemaSelection",
    "TableInfo",
    "TimeRange",
]
