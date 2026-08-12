"""Application entry point.

Run with::

    uvicorn app.main:app --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

from app import config
from app.api.routes import router
from app.database.connection import database_exists

STATIC_DIR = Path(__file__).parent / "static"

@asynccontextmanager
async def lifespan(_: FastAPI):
    if not database_exists():
        logger.warning(
            "No database found. Build it with: python -m app.database.importer"
        )
    ready, reason = config.llm_configured()
    if not ready:
        logger.warning(f"{reason} /api/ask will return an error until then.")
    else:
        logger.info(f"Azure deployment '{config.AZURE_OPENAI_DEPLOYMENT}' configured.")
    yield


app = FastAPI(
    title="QuickBite Insights",
    description="Ask questions about QSR performance in plain English.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
