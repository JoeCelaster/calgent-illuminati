"""Read the schema catalog and render it for an LLM.

The catalog is built once at import time and the database is static afterwards,
so everything here is cached in memory on first use.

The important function is :func:`render_schema`. Handing an LLM all 60 columns
invites it to invent joins; handing it the 6 columns that matter, with their
business definitions and their legal values, is the single biggest accuracy
lever we have. So the Schema Agent narrows first, then renders only what it
picked.
"""

from __future__ import annotations

from functools import lru_cache

from app.models import ColumnInfo, DatasetProfile, Relationship, TableInfo
from app.database.connection import readonly_connection

# Catalog tables are infrastructure, not business data — never offered to agents.
INTERNAL_TABLES = frozenset(
    {"catalog_tables", "catalog_columns", "catalog_values", "catalog_meta"}
)


@lru_cache(maxsize=1)
def get_tables() -> tuple[TableInfo, ...]:
    """Every business table, with columns, descriptions and categorical values."""
    with readonly_connection() as conn:
        values: dict[tuple[str, str], list[str]] = {}
        for row in conn.execute(
            "SELECT table_name, column_name, value FROM catalog_values "
            "ORDER BY table_name, column_name, row_count DESC"
        ):
            values.setdefault((row["table_name"], row["column_name"]), []).append(
                row["value"]
            )

        columns: dict[str, list[ColumnInfo]] = {}
        for row in conn.execute(
            "SELECT * FROM catalog_columns ORDER BY table_name, ordinal"
        ):
            columns.setdefault(row["table_name"], []).append(
                ColumnInfo(
                    table=row["table_name"],
                    name=row["column_name"],
                    sql_type=row["sql_type"],
                    nullable=bool(row["nullable"]),
                    is_primary_key=bool(row["is_primary_key"]),
                    description=row["description"],
                    key_relationship=row["key_relationship"],
                    values=values.get((row["table_name"], row["column_name"]), []),
                )
            )

        tables = [
            TableInfo(
                name=row["table_name"],
                sheet=row["sheet_name"],
                role=row["role"],
                description=row["description"],
                row_count=row["row_count"],
                columns=columns.get(row["table_name"], []),
            )
            for row in conn.execute(
                "SELECT * FROM catalog_tables ORDER BY role DESC, table_name"
            )
        ]

    return tuple(tables)


@lru_cache(maxsize=1)
def get_relationships() -> tuple[Relationship, ...]:
    """Foreign keys, read from the database rather than parsed from the Glossary."""
    relationships: list[Relationship] = []
    with readonly_connection() as conn:
        for table in get_table_names():
            for fk in conn.execute(f"PRAGMA foreign_key_list({table})"):
                relationships.append(
                    Relationship(
                        from_table=table,
                        from_column=fk["from"],
                        to_table=fk["table"],
                        to_column=fk["to"],
                    )
                )
    return tuple(relationships)


@lru_cache(maxsize=1)
def get_profile() -> DatasetProfile:
    """Dataset-level facts, including the real coverage window.

    Agents resolve relative dates ("last quarter") against this, never against
    the current date — the data ends 31-Jul-2026 regardless of today.
    """
    with readonly_connection() as conn:
        meta = {r["key"]: r["value"] for r in conn.execute("SELECT * FROM catalog_meta")}
        row = conn.execute(
            "SELECT MIN(order_date) f, MAX(order_date) l, COUNT(*) n, "
            "ROUND(SUM(net_revenue), 2) r FROM orders"
        ).fetchone()

    return DatasetProfile(
        source_workbook=meta.get("source_workbook", "unknown"),
        imported_at=meta.get("imported_at", "unknown"),
        first_date=row["f"],
        last_date=row["l"],
        total_orders=row["n"],
        total_net_revenue=row["r"],
    )


@lru_cache(maxsize=1)
def get_table_names() -> tuple[str, ...]:
    return tuple(t.name for t in get_tables())


def get_table(name: str) -> TableInfo | None:
    lowered = name.lower()
    return next((t for t in get_tables() if t.name == lowered), None)


def column_exists(table: str, column: str) -> bool:
    found = get_table(table)
    return bool(found and found.column(column))


#: A week is a cycle, not a stretch of this dataset's timeline: the data happens
#: to start on a Friday, which is no reason to draw the week starting there.
WEEKDAY_ORDER = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


@lru_cache(maxsize=16)
def period_order(column: str) -> tuple[str, ...]:
    """Chronological order of a calendar label column's values.

    ``month`` holds "Aug", "Sep" … "Jul" — labels with no year in them. Sorted
    alphabetically they start in April; sorted January-first they split this
    dataset's Aug-2025→Jul-2026 window down the middle and reverse every trend
    that crosses the new year. The calendar table knows the real answer, so we
    ask it: order the labels by the first date each one appears on.

    Returns an empty tuple for anything that is not a calendar label column.
    """
    name = column.strip().lower()
    if name == "day_name":
        return WEEKDAY_ORDER

    calendar = get_table("calendar")
    if not calendar or not calendar.column(name) or name in {"date", "year", "month_no"}:
        return ()

    # Safe to interpolate: the name was just checked against the catalog.
    with readonly_connection() as conn:
        return tuple(
            row[0]
            for row in conn.execute(
                f"SELECT {name} FROM calendar GROUP BY {name} ORDER BY MIN(date)"
            )
            if row[0] is not None
        )


def search_columns(term: str) -> list[ColumnInfo]:
    """Find columns whose name or business description mentions ``term``.

    Lets the Schema Agent map vocabulary a business user actually types
    ("margin", "discount", "footfall") onto real columns.
    """
    needle = term.strip().lower()
    if not needle:
        return []
    return [
        column
        for table in get_tables()
        for column in table.columns
        if needle in column.name or needle in (column.description or "").lower()
    ]


def find_value(value: str) -> list[tuple[str, str]]:
    """Locate which categorical column contains a literal value.

    Answers "where does 'Swiggy' live?" so a filter lands on the right column.
    """
    needle = value.strip().lower()
    return [
        (column.qualified_name, known)
        for table in get_tables()
        for column in table.columns
        for known in column.values
        if needle == known.lower()
    ]


# --- Rendering for prompts ---------------------------------------------------


def _render_column(column: ColumnInfo) -> str:
    parts = [f"  - {column.name} ({column.sql_type}"]
    if column.is_primary_key:
        parts.append(", PK")
    if column.nullable:
        parts.append(", NULLABLE")
    parts.append(")")
    line = "".join(parts)

    if column.description:
        line += f" — {column.description}"
    if column.values:
        line += f"\n      values: {', '.join(column.values)}"
    return line


def render_schema(
    tables: list[str] | None = None, include_values: bool = True
) -> str:
    """Render the schema as text for a prompt.

    Pass ``tables`` to render only the subset the Schema Agent selected.
    """
    selected = get_tables()
    if tables:
        wanted = {t.lower() for t in tables}
        selected = tuple(t for t in selected if t.name in wanted)

    blocks: list[str] = []
    for table in selected:
        header = f"TABLE {table.name} ({table.role}, {table.row_count:,} rows)"
        lines = [header, f"  {table.description}"]
        for column in table.columns:
            rendered = _render_column(column)
            if not include_values:
                rendered = rendered.split("\n      values:")[0]
            lines.append(rendered)
        blocks.append("\n".join(lines))

    names = {t.name for t in selected}
    joins = [
        f"  {r.join_clause}"
        for r in get_relationships()
        if r.from_table in names and r.to_table in names
    ]
    if joins:
        blocks.append("RELATIONSHIPS\n" + "\n".join(joins))

    return "\n\n".join(blocks)


def render_overview() -> str:
    """A compact table-level map, for the Schema Agent to choose from.

    Deliberately excludes columns — this is the "which tables?" decision, and
    showing all 60 columns here would defeat the point of narrowing.
    """
    profile = get_profile()
    lines = [
        f"Dataset covers {profile.first_date} to {profile.last_date} "
        f"({profile.total_orders:,} orders).",
        "",
    ]
    for table in get_tables():
        lines.append(
            f"- {table.name} ({table.role}, {table.row_count:,} rows): {table.description}"
        )
    lines.append("")
    lines.append("Joins:")
    lines.extend(f"- {r.join_clause}" for r in get_relationships())
    return "\n".join(lines)


def clear_cache() -> None:
    """Drop cached schema. Call after re-importing the workbook."""
    for cached in (
        get_tables,
        get_relationships,
        get_profile,
        get_table_names,
        period_order,
    ):
        cached.cache_clear()
