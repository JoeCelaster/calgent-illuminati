"""Exercise every tool against the real database, with no LLM in the loop.

Run from ``backend/``::

    python -m tests.check_tools

Deliberately dependency-free: no pytest, so this runs anywhere the app runs.
Where a number can be checked independently it is — shares must sum to 100,
a pivot must preserve its total — because a tool that returns confident wrong
numbers is worse than one that fails.

Phase 7 covers the dataset's documented patterns end to end; this covers the
tools themselves.
"""

import json

from app.tools import analytics_tool, chart_tool, schema_tool, sql_tool
from app.tools.sql_tool import SQLExecutionError, SQLValidationError

ok = fail = 0


def check(name, condition, detail=""):
    global ok, fail
    if condition:
        ok += 1
        print(f"  PASS  {name}")
    else:
        fail += 1
        print(f"  FAIL  {name} {detail}")


print("\n== schema_tool ==")
tables = schema_tool.get_tables()
check("7 business tables", len(tables) == 7, [t.name for t in tables])
check("no catalog tables leak", not any("catalog" in t.name for t in tables))
profile = schema_tool.get_profile()
print(f"  window {profile.first_date} → {profile.last_date}, "
      f"{profile.total_orders:,} orders, ₹{profile.total_net_revenue:,.0f}")
check("coverage window", profile.first_date.startswith("2025-08")
      and profile.last_date.startswith("2026-07"))
check("relationships found", len(schema_tool.get_relationships()) >= 4,
      [r.join_clause for r in schema_tool.get_relationships()])
check("search_columns('discount')", len(schema_tool.search_columns("discount")) >= 3)
check("find_value('Swiggy')", schema_tool.find_value("Swiggy") != [])
check("column_exists", schema_tool.column_exists("orders", "net_revenue")
      and not schema_tool.column_exists("orders", "nope"))
rendered = schema_tool.render_schema(["orders"])
check("render_schema narrows", "TABLE orders" in rendered and "product_master" not in rendered)
check("render_schema carries values", "Swiggy" in rendered)

print("\n== sql_tool guardrails ==")
for bad, why in [
    ("DELETE FROM orders", "DML"),
    ("SELECT 1; DROP TABLE orders", "multi-statement"),
    ("UPDATE orders SET net_revenue = 0", "UPDATE"),
    ("PRAGMA table_info(orders)", "PRAGMA"),
    ("SELECT * FROM sales", "unknown table"),
    ("", "empty"),
]:
    try:
        sql_tool.execute_query(bad)
        check(f"reject {why}", False, "was allowed!")
    except (SQLValidationError, SQLExecutionError) as exc:
        check(f"reject {why}", True)
        print(f"        -> {exc}")

# A comment must not smuggle a keyword past the check, and a string literal
# containing 'DELETE' must not trip it.
try:
    r = sql_tool.execute_query(
        "SELECT channel AS label, 'DELETE me' AS note FROM orders LIMIT 2"
    )
    check("string literal 'DELETE' allowed", r.row_count == 2)
except Exception as exc:
    check("string literal 'DELETE' allowed", False, exc)

r = sql_tool.execute_query("SELECT order_id FROM orders", max_rows=10)
check("row cap + truncation flag", r.row_count == 10 and r.truncated)

cte = """
WITH monthly AS (
  SELECT c.month AS month, SUM(o.net_revenue) AS revenue
  FROM orders o JOIN calendar c ON o.order_date = c.date
  GROUP BY c.month
)
SELECT * FROM monthly
"""
r = sql_tool.execute_query(cte)
check("CTE accepted", r.row_count == 12, r.row_count)
check("query_plan works", len(sql_tool.query_plan("SELECT * FROM orders")) > 0)

print("\n== analytics_tool ==")
revenue_by_channel = sql_tool.execute_query(
    "SELECT channel, ROUND(SUM(net_revenue),2) AS net_revenue, COUNT(*) AS order_count "
    "FROM orders GROUP BY channel ORDER BY net_revenue DESC"
)
analysis = analytics_tool.analyze(revenue_by_channel, unit="inr")
for f in analysis.findings:
    print(f"  [{f.kind}] {f.statement}")
for n in analysis.notes:
    print(f"  note: {n}")
check("channel findings", len(analysis.findings) >= 3)

# Independent arithmetic check: shares must sum to 100.
share = next(f for f in analysis.findings if f.kind == "share")
total_share = sum(b["share_pct"] for b in share.supporting["breakdown"])
check("shares sum to 100%", abs(total_share - 100) < 0.05, total_share)

# The weekday/weekend trap from the plan.
day_type = sql_tool.execute_query(
    "SELECT c.day_type, ROUND(SUM(o.net_revenue),2) AS net_revenue, "
    "COUNT(DISTINCT c.date) AS day_count "
    "FROM orders o JOIN calendar c ON o.order_date = c.date GROUP BY c.day_type"
)
day_analysis = analytics_tool.analyze(day_type, unit="inr")
print("  day_type notes:", day_analysis.notes)
check("unequal group sizes flagged", any("Group sizes differ" in n for n in day_analysis.notes))

pop = analytics_tool.period_over_period(1_250_000, 1_400_000, "Revenue")
print(f"  [{pop.kind}] {pop.statement}")
check("period_over_period math", abs(pop.value - (-10.71)) < 0.01, pop.value)

monthly = sql_tool.execute_query(cte)
order = schema_tool.period_order("month")
print("  dataset month order:", order)
check("period_order is chronological", order[0] == "Aug" and order[-1] == "Jul", order)
check("day_name order starts Monday", schema_tool.period_order("day_name")[0] == "Monday")
check("period_order ignores non-calendar columns", schema_tool.period_order("channel") == ())

trend = analytics_tool.trend(monthly.rows, "month", "revenue", "inr", order)
check("trend findings", len(trend) >= 2)
for f in trend:
    print(f"  [{f.kind}] {f.statement}")
check("trend runs Aug -> Jul, not Apr -> Sep",
      "from Aug" in trend[0].statement and "to Jul" in trend[0].statement,
      trend[0].statement)

# The classifier bug that started this: a count of days is a measure, not an axis.
roles = analytics_tool.infer_columns(day_type.rows)
check("day_count is numeric, not a date axis",
      "day_count" in roles["numeric"] and "day_count" not in roles["date"], roles)
check("month is a period axis",
      analytics_tool.infer_columns(monthly.rows)["date"] == ["month"])

print("\n== chart_tool form selection ==")

def form(sql, **kw):
    spec = chart_tool.build_chart(sql_tool.execute_query(sql), **kw)
    return spec

cases = [
    ("single value -> stat",
     "SELECT ROUND(SUM(net_revenue),2) AS net_revenue FROM orders", "stat"),
    ("few numbers -> kpi_row",
     "SELECT COUNT(*) AS orders, ROUND(SUM(net_revenue),2) AS net_revenue, "
     "ROUND(AVG(net_revenue),2) AS avg_bill FROM orders", "kpi_row"),
    ("one series over time -> area",
     "SELECT order_date, ROUND(SUM(net_revenue),2) AS net_revenue FROM orders "
     "GROUP BY order_date ORDER BY order_date", "area"),
    ("many series over time -> line",
     "SELECT c.month, o.channel, ROUND(SUM(o.net_revenue),2) AS net_revenue "
     "FROM orders o JOIN calendar c ON o.order_date = c.date "
     "GROUP BY c.month, o.channel", "line"),
    ("categories -> bar",
     "SELECT p.category, ROUND(SUM(d.line_net_value),2) AS net_value "
     "FROM order_details d JOIN product_master p ON d.sku_id = p.sku_id "
     "GROUP BY p.category", "bar"),
    ("two dims, small inner -> stacked_bar",
     "SELECT s.region, o.channel, ROUND(SUM(o.net_revenue),2) AS net_revenue "
     "FROM orders o JOIN store_master s ON o.store_id = s.store_id "
     "GROUP BY s.region, o.channel", "stacked_bar"),
    ("big grid -> heatmap",
     "SELECT s.city, p.category, ROUND(SUM(d.line_net_value),2) AS net_value "
     "FROM order_details d JOIN orders o ON d.order_id = o.order_id "
     "JOIN store_master s ON o.store_id = s.store_id "
     "JOIN product_master p ON d.sku_id = p.sku_id GROUP BY s.city, p.category",
     "heatmap"),
    ("50 stores -> table",
     "SELECT s.store_name, ROUND(SUM(o.net_revenue),2) AS net_revenue "
     "FROM orders o JOIN store_master s ON o.store_id = s.store_id "
     "GROUP BY s.store_name", "table"),
]
for name, sql, expected in cases:
    spec = form(sql)
    check(name, spec and spec.type == expected, f"got {spec.type if spec else None}")

# Growth crossing zero -> diverging
growth = """
WITH h AS (
  SELECT s.region AS region,
         SUM(CASE WHEN o.order_date < '2026-02-01' THEN o.net_revenue ELSE 0 END) AS prior_revenue,
         SUM(CASE WHEN o.order_date >= '2026-02-01' THEN o.net_revenue ELSE 0 END) AS current_revenue
  FROM orders o JOIN store_master s ON o.store_id = s.store_id GROUP BY s.region
)
SELECT region, ROUND((current_revenue - prior_revenue) / prior_revenue * 100, 2) AS growth_pct FROM h
"""
spec = form(growth)
check("growth -> diverging_bar", spec.type == "diverging_bar", spec.type)
check("baseline is 0", spec.baseline == 0.0)
check("percent format", spec.value_format == "percent")

pair_sql = """
SELECT s.region AS region,
       ROUND(SUM(CASE WHEN o.order_date < '2026-02-01' THEN o.net_revenue ELSE 0 END),2) AS prior_revenue,
       ROUND(SUM(CASE WHEN o.order_date >= '2026-02-01' THEN o.net_revenue ELSE 0 END),2) AS current_revenue
FROM orders o JOIN store_master s ON o.store_id = s.store_id GROUP BY s.region
"""
spec = form(pair_sql)
check("before/after -> dumbbell", spec.type == "dumbbell", spec.type)

print("\n== chart_tool spec integrity ==")
line = form("SELECT c.month, o.channel, ROUND(SUM(o.net_revenue),2) AS net_revenue "
            "FROM orders o JOIN calendar c ON o.order_date = c.date "
            "GROUP BY c.month, o.channel")
months = [d["month"] for d in line.data]
check("month axis keeps query order (Aug first, not Apr)",
      months[0] == "Aug" and months[-1] == "Jul", months)
check("every point has every series",
      all(all(s.key in d for s in line.series) for d in line.data))
pivoted_total = sum(d[s.key] for d in line.data for s in line.series)
raw_total = sql_tool.execute_query(
    "SELECT ROUND(SUM(net_revenue),2) AS t FROM orders").rows[0]["t"]
check("pivot preserves the total", abs(pivoted_total - raw_total) < 1,
      f"{pivoted_total} vs {raw_total}")

bar = form("SELECT p.category, ROUND(SUM(d.line_net_value),2) AS net_value "
           "FROM order_details d JOIN product_master p ON d.sku_id = p.sku_id "
           "GROUP BY p.category")
check("bar sorted desc", [d["net_value"] for d in bar.data]
      == sorted([d["net_value"] for d in bar.data], reverse=True))

# Days of the week keep week order rather than being re-sorted by revenue.
dow = form("SELECT c.day_name, ROUND(SUM(o.net_revenue),2) AS net_revenue "
           "FROM orders o JOIN calendar c ON o.order_date = c.date GROUP BY c.day_name")
days = [d["day_name"] for d in dow.data]
check("day_name keeps week order", days == list(schema_tool.WEEKDAY_ORDER), days)
check("weekday bar still highlights the leader", len(dow.highlight) == 1, dow.highlight)
print("  day order:", days, "highlight:", dow.highlight)
check("bar highlights the leader", bar.highlight == [bar.data[0]["category"]], bar.highlight)
check("currency format inferred", bar.value_format == "currency")

check("empty result -> no chart",
      chart_tool.build_chart(sql_tool.execute_query(
          "SELECT channel, SUM(net_revenue) AS net_revenue FROM orders "
          "WHERE channel = 'Nonexistent' GROUP BY channel")) is None)

impossible = chart_tool.build_chart(
    sql_tool.execute_query(
        "SELECT s.store_name, ROUND(SUM(o.net_revenue),2) AS net_revenue "
        "FROM orders o JOIN store_master s ON o.store_id = s.store_id GROUP BY s.store_name"),
    prefer="bar")
check("preference honoured when data allows", impossible.type == "bar", impossible.type)

suggested = chart_tool.suggest_charts(sql_tool.execute_query(
    "SELECT p.category, ROUND(SUM(d.line_net_value),2) AS net_value "
    "FROM order_details d JOIN product_master p ON d.sku_id = p.sku_id "
    "GROUP BY p.category"))
check("suggest_charts leads with a stat",
      len(suggested) == 2 and suggested[0].type == "stat" and suggested[1].type == "bar",
      [s.type for s in suggested])
print("  stat:", json.dumps(suggested[0].model_dump(exclude_none=True)["data"]))

check("specs are JSON-serialisable",
      all(json.dumps(s.model_dump()) for s in suggested + [line, bar]))

print(f"\n{ok} passed, {fail} failed")
raise SystemExit(1 if fail else 0)
