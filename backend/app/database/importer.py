"""Import the QSR Excel workbook into SQLite.

Run once at setup:

    python -m app.database.importer

The import is idempotent — it drops and rebuilds every table, so re-running is
always safe. Nothing downstream ever reads the Excel file; agents query SQLite
only.

Two design decisions worth stating up front:

* **Names are lowercased.** ``STORE_ID`` becomes ``store_id``. SQLite compares
  identifiers case-insensitively, so the Glossary's uppercase column names still
  match, and generated SQL reads conventionally.

* **``orders.order_date`` is derived** from ``ORDER_DATETIME``. It is not in the
  workbook. Joining to ``calendar`` otherwise requires ``date(order_datetime)``
  on every row, which no index can serve — and joining to the calendar is what
  nearly every weekend/festive/trend question needs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from loguru import logger

from app import config
from app.database.connection import connect


# --- Table definitions -------------------------------------------------------


@dataclass(frozen=True)
class DerivedColumn:
    """A column we add that the workbook does not contain.

    Computed on the dataframe before insert (rather than by a post-insert
    UPDATE) so that the column can carry a NOT NULL constraint.
    """

    name: str
    compute: Callable[[pd.DataFrame], "pd.Series[Any]"]
    description: str


@dataclass(frozen=True)
class TableSpec:
    name: str
    sheet: str
    role: str
    description: str
    ddl: str
    date_columns: tuple[str, ...] = ()
    datetime_columns: tuple[str, ...] = ()
    derived: tuple[DerivedColumn, ...] = ()
    indexes: tuple[str, ...] = ()
    expected_rows: int | None = None


# Ordered so that parents are inserted before children (foreign keys are ON).
TABLE_SPECS: tuple[TableSpec, ...] = (
    TableSpec(
        name="store_master",
        sheet="Store_Master",
        role="dimension",
        description="One row per QuickBite outlet: location, format and opening date.",
        expected_rows=50,
        date_columns=("opening_date",),
        ddl="""
            CREATE TABLE store_master (
                store_id           TEXT PRIMARY KEY,
                store_name         TEXT NOT NULL,
                city               TEXT NOT NULL,
                state              TEXT NOT NULL,
                region             TEXT NOT NULL,
                store_format       TEXT NOT NULL,
                opening_date       TEXT NOT NULL,
                city_price_index   REAL NOT NULL,
                performance_factor REAL NOT NULL,
                status             TEXT NOT NULL
            )
        """,
    ),
    TableSpec(
        name="product_master",
        sheet="Product_Master",
        role="dimension",
        description="Menu catalogue: one row per SKU with category, price and cost ratio.",
        expected_rows=30,
        ddl="""
            CREATE TABLE product_master (
                sku_id         TEXT PRIMARY KEY,
                sku_name       TEXT NOT NULL,
                category       TEXT NOT NULL,
                veg_nonveg     TEXT NOT NULL,
                base_price_inr INTEGER NOT NULL,
                est_cogs_pct   REAL NOT NULL,
                status         TEXT NOT NULL
            )
        """,
    ),
    TableSpec(
        name="customer_master",
        sheet="Customer_Master",
        role="dimension",
        description="Known customers with home city, loyalty segment and join date.",
        expected_rows=5000,
        date_columns=("join_date",),
        ddl="""
            CREATE TABLE customer_master (
                customer_id      TEXT PRIMARY KEY,
                home_city        TEXT NOT NULL,
                customer_segment TEXT NOT NULL,
                join_date        TEXT NOT NULL
            )
        """,
    ),
    TableSpec(
        name="promotions",
        sheet="Promotions",
        role="dimension",
        description="Promotional campaigns with validity window, discount rate and caps.",
        expected_rows=6,
        date_columns=("start_date", "end_date"),
        ddl="""
            CREATE TABLE promotions (
                promo_id         TEXT PRIMARY KEY,
                promo_name       TEXT NOT NULL,
                promo_type       TEXT NOT NULL,
                start_date       TEXT NOT NULL,
                end_date         TEXT NOT NULL,
                applicable_days  TEXT NOT NULL,
                applicability    TEXT NOT NULL,
                discount_pct     INTEGER NOT NULL,
                min_bill_value   INTEGER NOT NULL,
                max_discount_inr INTEGER NOT NULL
            )
        """,
    ),
    TableSpec(
        name="calendar",
        sheet="Calendar",
        role="date_spine",
        description=(
            "One row per date in the coverage window, flagging weekday/weekend "
            "and festive periods. Join via orders.order_date."
        ),
        expected_rows=365,
        date_columns=("date",),
        ddl="""
            CREATE TABLE calendar (
                date           TEXT PRIMARY KEY,
                year           INTEGER NOT NULL,
                month          TEXT NOT NULL,
                month_no       INTEGER NOT NULL,
                day_name       TEXT NOT NULL,
                day_type       TEXT NOT NULL,
                festive_period TEXT NOT NULL
            )
        """,
    ),
    TableSpec(
        name="orders",
        sheet="Orders",
        role="fact",
        description=(
            "Order header fact table — one row per order with revenue, discount, "
            "channel and applied promotion. customer_id is NULL for anonymous "
            "orders and promo_id is NULL when no promotion applied, so joins to "
            "customer_master and promotions must be LEFT joins."
        ),
        expected_rows=20000,
        datetime_columns=("order_datetime",),
        derived=(
            DerivedColumn(
                name="order_date",
                compute=lambda df: df["order_datetime"].str.slice(0, 10),
                description=(
                    "Calendar date of the order, derived from ORDER_DATETIME. "
                    "Join key to calendar.date."
                ),
            ),
        ),
        indexes=(
            "CREATE INDEX idx_orders_store ON orders(store_id)",
            "CREATE INDEX idx_orders_date ON orders(order_date)",
            "CREATE INDEX idx_orders_store_date ON orders(store_id, order_date)",
            "CREATE INDEX idx_orders_customer ON orders(customer_id)",
            "CREATE INDEX idx_orders_promo ON orders(promo_id)",
            "CREATE INDEX idx_orders_channel ON orders(channel)",
        ),
        ddl="""
            CREATE TABLE orders (
                order_id         TEXT PRIMARY KEY,
                order_datetime   TEXT NOT NULL,
                order_date       TEXT NOT NULL REFERENCES calendar(date),
                store_id         TEXT NOT NULL REFERENCES store_master(store_id),
                customer_id      TEXT REFERENCES customer_master(customer_id),
                channel          TEXT NOT NULL,
                total_qty        INTEGER NOT NULL,
                gross_bill_value REAL NOT NULL,
                discount_amount  REAL NOT NULL,
                promo_id         TEXT REFERENCES promotions(promo_id),
                net_before_tax   REAL NOT NULL,
                tax_amount       REAL NOT NULL,
                net_revenue      REAL NOT NULL
            )
        """,
    ),
    TableSpec(
        name="order_details",
        sheet="Order_Details",
        role="fact",
        description=(
            "Order line fact table — one row per SKU on an order, carrying "
            "quantity, line value and estimated cost of goods sold. Use this "
            "for any product- or margin-level question."
        ),
        expected_rows=49834,
        indexes=(
            "CREATE INDEX idx_order_details_order ON order_details(order_id)",
            "CREATE INDEX idx_order_details_sku ON order_details(sku_id)",
        ),
        ddl="""
            CREATE TABLE order_details (
                order_detail_id  TEXT PRIMARY KEY,
                order_id         TEXT NOT NULL REFERENCES orders(order_id),
                sku_id           TEXT NOT NULL REFERENCES product_master(sku_id),
                quantity         INTEGER NOT NULL,
                unit_price       INTEGER NOT NULL,
                line_gross_value INTEGER NOT NULL,
                line_discount    REAL NOT NULL,
                line_net_value   REAL NOT NULL,
                est_cogs         REAL NOT NULL
            )
        """,
    ),
)

CATALOG_DDL: tuple[str, ...] = (
    """
    CREATE TABLE catalog_tables (
        table_name  TEXT PRIMARY KEY,
        sheet_name  TEXT NOT NULL,
        role        TEXT NOT NULL,
        description TEXT NOT NULL,
        row_count   INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE catalog_columns (
        table_name       TEXT NOT NULL,
        column_name      TEXT NOT NULL,
        sql_type         TEXT NOT NULL,
        nullable         INTEGER NOT NULL,
        is_primary_key   INTEGER NOT NULL,
        ordinal          INTEGER NOT NULL,
        description      TEXT,
        source_format    TEXT,
        key_relationship TEXT,
        PRIMARY KEY (table_name, column_name)
    )
    """,
    """
    CREATE TABLE catalog_values (
        table_name  TEXT NOT NULL,
        column_name TEXT NOT NULL,
        value       TEXT NOT NULL,
        row_count   INTEGER NOT NULL,
        PRIMARY KEY (table_name, column_name, value)
    )
    """,
    """
    CREATE TABLE catalog_meta (
        key   TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
)

# Derived columns have no Glossary entry, so their documentation comes from the
# specs above.
DERIVED_COLUMN_DOCS: dict[tuple[str, str], str] = {
    (spec.name, derived.name): derived.description
    for spec in TABLE_SPECS
    for derived in spec.derived
}


# --- Value coercion ----------------------------------------------------------


def _is_missing(value: Any) -> bool:
    return value is None or (not isinstance(value, (list, tuple, dict)) and pd.isna(value))


def _to_python(value: Any) -> Any:
    """Coerce a pandas/numpy scalar into something sqlite3 accepts."""
    if _is_missing(value):
        return None
    if isinstance(value, (dt.datetime, pd.Timestamp)):
        return value.to_pydatetime() if isinstance(value, pd.Timestamp) else value
    if isinstance(value, dt.date):
        return value
    if hasattr(value, "item"):  # numpy scalar
        return value.item()
    return value


def _format_date(value: Any) -> str | None:
    value = _to_python(value)
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return value.date().isoformat()
    if isinstance(value, dt.date):
        return value.isoformat()
    return str(value)[:10]


def _format_datetime(value: Any) -> str | None:
    value = _to_python(value)
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, dt.date):
        return f"{value.isoformat()} 00:00:00"
    return str(value)


# --- Import ------------------------------------------------------------------


def _table_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [row["name"] for row in conn.execute(f"PRAGMA table_info({table})")]


def _prepare_frame(df: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    for column in spec.date_columns:
        df[column] = df[column].map(_format_date)
    for column in spec.datetime_columns:
        df[column] = df[column].map(_format_datetime)

    # Derived columns are computed last so they can build on normalized dates.
    for derived in spec.derived:
        df[derived.name] = derived.compute(df)

    return df


def _load_sheet(
    conn: sqlite3.Connection, workbook: pd.ExcelFile, spec: TableSpec
) -> int:
    df = _prepare_frame(workbook.parse(spec.sheet), spec)

    target_columns = _table_columns(conn, spec.name)
    missing = [c for c in target_columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"Sheet '{spec.sheet}' is missing expected column(s): {', '.join(missing)}"
        )

    rows = [
        tuple(_to_python(value) for value in record)
        for record in df[target_columns].itertuples(index=False, name=None)
    ]

    placeholders = ", ".join("?" for _ in target_columns)
    conn.executemany(
        f"INSERT INTO {spec.name} ({', '.join(target_columns)}) VALUES ({placeholders})",
        rows,
    )
    return len(rows)


# --- Catalog -----------------------------------------------------------------


def _glossary_lookup(workbook: pd.ExcelFile) -> dict[tuple[str, str], dict[str, Any]]:
    """Map (table, column) -> Glossary entry, keyed lowercase."""
    glossary = workbook.parse("Glossary")
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for row in glossary.to_dict("records"):
        sheet = str(row.get("SHEET", "")).strip().lower()
        column = str(row.get("COLUMN", "")).strip().lower()
        if not sheet or not column:
            continue
        lookup[(sheet, column)] = {
            "description": _clean(row.get("DESCRIPTION")),
            "source_format": _clean(row.get("DATA_TYPE / FORMAT")),
            "key_relationship": _clean(row.get("KEY / RELATIONSHIP")),
        }
    return lookup


def _clean(value: Any) -> str | None:
    if _is_missing(value):
        return None
    text = str(value).strip()
    return text or None


def _build_catalog(
    conn: sqlite3.Connection,
    workbook: pd.ExcelFile,
    row_counts: dict[str, int],
) -> None:
    glossary = _glossary_lookup(workbook)

    for spec in TABLE_SPECS:
        conn.execute(
            "INSERT INTO catalog_tables "
            "(table_name, sheet_name, role, description, row_count) "
            "VALUES (?, ?, ?, ?, ?)",
            (spec.name, spec.sheet, spec.role, spec.description.strip(), row_counts[spec.name]),
        )

        for info in conn.execute(f"PRAGMA table_info({spec.name})"):
            column = info["name"]
            entry = glossary.get((spec.sheet.lower(), column), {})
            description = entry.get("description") or DERIVED_COLUMN_DOCS.get(
                (spec.name, column)
            )
            conn.execute(
                "INSERT INTO catalog_columns (table_name, column_name, sql_type, "
                "nullable, is_primary_key, ordinal, description, source_format, "
                "key_relationship) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    spec.name,
                    column,
                    info["type"],
                    0 if info["notnull"] else 1,
                    1 if info["pk"] else 0,
                    info["cid"],
                    description,
                    entry.get("source_format"),
                    entry.get("key_relationship"),
                ),
            )

            _record_distinct_values(conn, spec, column, info["type"])


def _record_distinct_values(
    conn: sqlite3.Connection, spec: TableSpec, column: str, sql_type: str
) -> None:
    """Record the distinct values of low-cardinality categorical columns.

    This is what lets the Schema Agent tell an LLM that ``channel`` is one of
    four literal strings, so the Query Agent filters on 'Swiggy' rather than
    guessing 'swiggy' or 'SWIGGY'.

    Dates are stored as TEXT but are not categorical — enumerating them would
    just crowd the agent's context with values it should be filtering on by
    range instead.
    """
    table = spec.name
    if sql_type.upper() != "TEXT":
        return
    if column in spec.date_columns or column in spec.datetime_columns:
        return
    if any(column == derived.name for derived in spec.derived):
        return

    distinct = conn.execute(f"SELECT COUNT(DISTINCT {column}) FROM {table}").fetchone()[0]
    if not distinct or distinct > config.CATALOG_MAX_DISTINCT:
        return

    rows = conn.execute(
        f"SELECT {column} AS value, COUNT(*) AS n FROM {table} "
        f"WHERE {column} IS NOT NULL GROUP BY {column} ORDER BY n DESC"
    ).fetchall()
    conn.executemany(
        "INSERT INTO catalog_values (table_name, column_name, value, row_count) "
        "VALUES (?, ?, ?, ?)",
        [(table, column, str(row["value"]), row["n"]) for row in rows],
    )


# --- Verification ------------------------------------------------------------


def _verify(conn: sqlite3.Connection, row_counts: dict[str, int]) -> list[str]:
    """Return a list of problems; empty means the import is trustworthy."""
    problems: list[str] = []

    for spec in TABLE_SPECS:
        actual = row_counts[spec.name]
        if spec.expected_rows is not None and actual != spec.expected_rows:
            problems.append(
                f"{spec.name}: expected {spec.expected_rows} rows, imported {actual}"
            )

    violations = conn.execute("PRAGMA foreign_key_check").fetchall()
    if violations:
        problems.append(f"{len(violations)} foreign key violation(s)")

    orphan_dates = conn.execute(
        "SELECT COUNT(*) FROM orders o "
        "LEFT JOIN calendar c ON o.order_date = c.date WHERE c.date IS NULL"
    ).fetchone()[0]
    if orphan_dates:
        problems.append(f"{orphan_dates} order(s) with a date outside the calendar")

    null_dates = conn.execute(
        "SELECT COUNT(*) FROM orders WHERE order_date IS NULL"
    ).fetchone()[0]
    if null_dates:
        problems.append(f"{null_dates} order(s) with a NULL derived order_date")

    return problems


def _summarize(conn: sqlite3.Connection) -> dict[str, Any]:
    row = conn.execute(
        "SELECT ROUND(SUM(net_revenue), 2) AS revenue, COUNT(*) AS orders, "
        "MIN(order_date) AS first_date, MAX(order_date) AS last_date FROM orders"
    ).fetchone()
    anonymous = conn.execute(
        "SELECT COUNT(*) FROM orders WHERE customer_id IS NULL"
    ).fetchone()[0]
    promoted = conn.execute(
        "SELECT COUNT(*) FROM orders WHERE promo_id IS NOT NULL"
    ).fetchone()[0]
    return {
        "net_revenue": row["revenue"],
        "orders": row["orders"],
        "coverage": f"{row['first_date']} to {row['last_date']}",
        "anonymous_orders": anonymous,
        "promoted_orders": promoted,
    }


# --- Entry point -------------------------------------------------------------


def import_workbook(
    excel_path: Path | None = None, db_path: Path | None = None
) -> dict[str, Any]:
    """Build the SQLite database from the Excel workbook.

    Drops and recreates every table, so it is safe to re-run.
    """
    excel_path = excel_path or config.EXCEL_PATH
    db_path = db_path or config.DB_PATH

    if not excel_path.exists():
        raise FileNotFoundError(f"Workbook not found: {excel_path}")

    logger.info(f"Importing {excel_path.name} -> {db_path}")
    workbook = pd.ExcelFile(excel_path)

    row_counts: dict[str, int] = {}

    with connect(db_path) as conn:
        # Children must go before parents when dropping, hence the reversal.
        conn.execute("PRAGMA foreign_keys = OFF")
        for spec in reversed(TABLE_SPECS):
            conn.execute(f"DROP TABLE IF EXISTS {spec.name}")
        for table in ("catalog_values", "catalog_columns", "catalog_tables", "catalog_meta"):
            conn.execute(f"DROP TABLE IF EXISTS {table}")
        conn.execute("PRAGMA foreign_keys = ON")

        for statement in CATALOG_DDL:
            conn.execute(statement)

        for spec in TABLE_SPECS:
            conn.execute(spec.ddl)
            row_counts[spec.name] = _load_sheet(conn, workbook, spec)
            for index_sql in spec.indexes:
                conn.execute(index_sql)
            logger.info(f"  {spec.name}: {row_counts[spec.name]:,} rows")

        _build_catalog(conn, workbook, row_counts)

        problems = _verify(conn, row_counts)
        summary = _summarize(conn)

        conn.executemany(
            "INSERT INTO catalog_meta (key, value) VALUES (?, ?)",
            [
                ("source_workbook", excel_path.name),
                ("imported_at", dt.datetime.now().isoformat(timespec="seconds")),
                ("coverage", str(summary["coverage"])),
                ("total_net_revenue", str(summary["net_revenue"])),
            ],
        )

        conn.execute("ANALYZE")

    if problems:
        for problem in problems:
            logger.error(f"  VERIFY FAILED: {problem}")
        raise RuntimeError(
            "Import verification failed:\n  - " + "\n  - ".join(problems)
        )

    logger.success(
        f"Import verified — {summary['orders']:,} orders, "
        f"net revenue {summary['net_revenue']:,.2f}, {summary['coverage']}"
    )
    return {"row_counts": row_counts, "summary": summary, "db_path": str(db_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Import the QSR workbook into SQLite.")
    parser.add_argument("--excel", type=Path, default=None, help="Path to the workbook")
    parser.add_argument("--db", type=Path, default=None, help="Path to the SQLite file")
    args = parser.parse_args()
    import_workbook(excel_path=args.excel, db_path=args.db)


if __name__ == "__main__":
    main()
