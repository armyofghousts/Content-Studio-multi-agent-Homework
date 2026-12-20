"""LangSmith tracing helpers. Tracing failures never stop local generation."""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Iterator

from config import (
    LANGSMITH_API_KEY,
    LANGSMITH_ENDPOINT,
    LANGSMITH_PROJECT,
    LANGSMITH_TRACING,
)


def configure_langsmith_environment() -> None:
    """Apply existing LangSmith settings without printing secrets."""
    os.environ["LANGSMITH_TRACING"] = "true" if LANGSMITH_TRACING else "false"
    os.environ["LANGSMITH_PROJECT"] = LANGSMITH_PROJECT
    os.environ["LANGSMITH_ENDPOINT"] = LANGSMITH_ENDPOINT
    if LANGSMITH_API_KEY:
        os.environ["LANGSMITH_API_KEY"] = LANGSMITH_API_KEY
    # Keep LangChain tracing aliases in sync.
    os.environ["LANGCHAIN_TRACING_V2"] = os.environ["LANGSMITH_TRACING"]
    os.environ["LANGCHAIN_PROJECT"] = LANGSMITH_PROJECT
    os.environ["LANGCHAIN_ENDPOINT"] = LANGSMITH_ENDPOINT
    if LANGSMITH_API_KEY:
        os.environ["LANGCHAIN_API_KEY"] = LANGSMITH_API_KEY


def tracing_configured() -> bool:
    return bool(LANGSMITH_TRACING and LANGSMITH_API_KEY)


@contextmanager
def generation_trace(generation_id: str, topic: str) -> Iterator[dict[str, str]]:
    """Create one parent trace for a generation and capture the real URL."""
    result = {"trace_id": "", "trace_url": "", "warning": ""}
    if not tracing_configured():
        result["warning"] = "LangSmith tracing is unavailable or not configured."
        yield result
        return

    try:
        configure_langsmith_environment()
        from langsmith.run_helpers import trace
    except Exception:
        result["warning"] = "LangSmith tracing is unavailable."
        yield result
        return

    yielded = False
    try:
        with trace(
            name="article_generation",
            run_type="chain",
            project_name=LANGSMITH_PROJECT,
            inputs={"generation_id": generation_id, "topic": topic},
            metadata={"generation_id": generation_id},
        ) as run:
            result["trace_id"] = str(getattr(run, "trace_id", "") or getattr(run, "id", ""))
            try:
                url = run.get_url()
                if url:
                    result["trace_url"] = url
            except Exception:
                result["warning"] = (
                    "LangSmith tracing started, but the trace URL could not be retrieved."
                )
            yielded = True
            yield result
            try:
                run.end(outputs={"generation_id": generation_id, "status": "finished"})
            except Exception:
                pass
    except Exception:
        if yielded:
            raise
        result["warning"] = (
            "LangSmith tracing is unavailable. Local generation continued without a trace."
        )
        result["trace_id"] = ""
        result["trace_url"] = ""
        yield result


def langsmith_health() -> dict[str, Any]:
    if not LANGSMITH_TRACING:
        return {"enabled": False, "status": "disabled"}
    if not LANGSMITH_API_KEY:
        return {"enabled": True, "status": "missing_api_key"}
    try:
        from langsmith import Client

        configure_langsmith_environment()
        client = Client()
        # A lightweight call; failure is reported as a warning only.
        list(client.list_projects(limit=1))
        return {"enabled": True, "status": "available", "project": LANGSMITH_PROJECT}
    except Exception:
        return {
            "enabled": True,
            "status": "unavailable",
            "warning": "LangSmith is unavailable. Local generation can still run.",
        }
