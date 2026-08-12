"""Application configuration.

Values are read from the environment (optionally via ``backend/.env``) with
sensible defaults so that Phase 1 — importing the workbook — runs with no
configuration at all.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# backend/app/config.py -> backend/
BACKEND_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BACKEND_DIR / ".env")


def _path(env_var: str, default: Path) -> Path:
    raw = os.getenv(env_var)
    return Path(raw).expanduser().resolve() if raw else default


def _int(env_var: str, default: int) -> int:
    try:
        return int(os.getenv(env_var, "") or default)
    except ValueError:
        return default


# --- Data locations ----------------------------------------------------------

DATASET_DIR: Path = _path("DATASET_DIR", BACKEND_DIR / "dataset")
EXCEL_PATH: Path = _path("EXCEL_PATH", DATASET_DIR / "QSR_Agentic_Insights_Dataset.xlsx")
DATA_DIR: Path = _path("DATA_DIR", BACKEND_DIR / "data")
DB_PATH: Path = _path("DB_PATH", DATA_DIR / "qsr.db")

# --- Query guardrails (used from Phase 2 onward) -----------------------------

MAX_ROWS: int = _int("MAX_ROWS", 1000)
QUERY_TIMEOUT_SECONDS: int = _int("QUERY_TIMEOUT_SECONDS", 30)

# --- Catalog tuning ----------------------------------------------------------

# A column is treated as "low cardinality" (and its distinct values recorded in
# the catalog) when it has at most this many distinct values. This is what lets
# an agent know that CHANNEL is one of Dine-in/Takeaway/Swiggy/Zomato without
# having to query the database first.
CATALOG_MAX_DISTINCT: int = _int("CATALOG_MAX_DISTINCT", 25)

# --- LLM: Azure OpenAI (Phase 3 onward) --------------------------------------

# Azure addresses a *deployment* you named in your own resource, not a public
# model id — "luna" here. The model behind it is chosen in the Azure portal, so
# there is no model name to set in code.
def _azure_endpoint() -> str | None:
    """The resource base URL, whatever the portal handed you.

    Azure's portal shows a full target URI like
    ``https://res.cognitiveservices.azure.com/openai/responses``. The SDK
    appends ``/openai/deployments/<name>/chat/completions`` itself, so pasting
    the full URI produces ``…/openai/responses/openai/deployments/…`` and a bare
    404 that says only "Resource not found". Trim back to the origin.
    """
    raw = (os.getenv("AZURE_OPENAI_ENDPOINT") or "").strip()
    if not raw:
        return None
    marker = raw.lower().find("/openai")
    return (raw[:marker] if marker > 0 else raw).rstrip("/")


AZURE_OPENAI_API_KEY: str | None = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT: str | None = _azure_endpoint()
AZURE_OPENAI_DEPLOYMENT: str = os.getenv("AZURE_OPENAI_DEPLOYMENT", "luna")
AZURE_OPENAI_API_VERSION: str = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")

# Unset means "don't send it". Newer reasoning-class deployments reject any
# temperature other than their default and fail the request outright, so this
# stays absent unless you deliberately ask for one.
_raw_temperature = os.getenv("LLM_TEMPERATURE", "").strip()
LLM_TEMPERATURE: float | None = float(_raw_temperature) if _raw_temperature else None


def llm_configured() -> tuple[bool, str]:
    """Whether the LLM can be reached, and why not when it cannot."""
    missing = [
        name
        for name, value in (
            ("AZURE_OPENAI_API_KEY", AZURE_OPENAI_API_KEY),
            ("AZURE_OPENAI_ENDPOINT", AZURE_OPENAI_ENDPOINT),
        )
        if not value
    ]
    if missing:
        return False, (
            f"{' and '.join(missing)} not set. Add to backend/.env and restart "
            "(see .env.example)."
        )
    return True, ""
