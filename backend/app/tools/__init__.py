"""The capability layer the agents call.

Four tools, each usable and testable without an LLM in the loop:

* :mod:`schema_tool` — what the database contains, in business language.
* :mod:`sql_tool` — validate and run agent-written SQL, safely.
* :mod:`analytics_tool` — the arithmetic, in Python rather than in the model.
* :mod:`chart_tool` — choose a chart form and emit its spec.

Import the modules rather than the functions (``from app.tools import
sql_tool``) so call sites read as ``sql_tool.execute_query(...)`` — which tool
is doing the work stays visible in agent code.
"""

from app.tools import analytics_tool, chart_tool, schema_tool, sql_tool
from app.tools.sql_tool import SQLExecutionError, SQLValidationError

__all__ = [
    "SQLExecutionError",
    "SQLValidationError",
    "analytics_tool",
    "chart_tool",
    "schema_tool",
    "sql_tool",
]
