"""Background generation manager with cooperative cancellation."""

from __future__ import annotations

import threading
import traceback
import uuid
from typing import Any

from config import (
    AGENT_MODELS,
    LOGS_DIR,
    MAX_CONCURRENT_GENERATIONS,
    MAX_REVISIONS,
)
from exceptions import (
    AppError,
    GenerationCancelledError,
    GenerationConflictError,
    ValidationError,
)
from models.schemas import GenerationRequest
from pipeline.state import create_initial_state
from services.ollama_service import check_ollama_available, ensure_models_available
from services.tracing_service import generation_trace
from utils import atomic_write_json, utc_now_iso

_lock = threading.Lock()
_generations: dict[str, dict[str, Any]] = {}
_active_id: str | None = None
_cancel_events: dict[str, threading.Event] = {}


def _public_record(record: dict[str, Any]) -> dict[str, Any]:
    """Return a frontend-safe copy without secrets."""
    payload = dict(record)
    payload.pop("thread", None)
    payload["elapsed_seconds"] = _compute_elapsed_seconds(payload)
    return payload


def _write_log_file(generation_id: str, record: dict[str, Any]) -> None:
    try:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        atomic_write_json(LOGS_DIR / f"{generation_id}.json", _public_record(record))
    except Exception:
        return


def _compute_elapsed_seconds(record: dict[str, Any]) -> int:
    start = record.get("start_time")
    if not start:
        return int(record.get("elapsed_seconds") or 0)
    from datetime import datetime, timezone

    try:
        started = datetime.fromisoformat(start)
        end_raw = record.get("completion_time")
        ended = datetime.fromisoformat(end_raw) if end_raw else datetime.now(timezone.utc)
        if started.tzinfo is None:
            started = started.replace(tzinfo=timezone.utc)
        if ended.tzinfo is None:
            ended = ended.replace(tzinfo=timezone.utc)
        return max(0, int((ended - started).total_seconds()))
    except (TypeError, ValueError):
        return int(record.get("elapsed_seconds") or 0)


def get_generation(generation_id: str) -> dict[str, Any] | None:
    with _lock:
        record = _generations.get(generation_id)
        if not record:
            return None
        snapshot = _public_record(record)
    return snapshot


def get_active_generation() -> dict[str, Any] | None:
    with _lock:
        if not _active_id:
            return None
        generation_id = _active_id
    return get_generation(generation_id)


def is_cancelled(generation_id: str) -> bool:
    event = _cancel_events.get(generation_id)
    return bool(event and event.is_set())


def append_log(generation_id: str, agent: str, message: str, level: str = "info") -> None:
    with _lock:
        record = _generations.get(generation_id)
        if not record:
            return
        record.setdefault("logs", []).append(
            {
                "timestamp": utc_now_iso(),
                "agent": agent,
                "message": message,
                "level": level,
            }
        )
        snapshot = _public_record(record)
    _write_log_file(generation_id, snapshot)


def update_generation(generation_id: str, **fields: Any) -> None:
    with _lock:
        record = _generations.get(generation_id)
        if not record:
            return
        record.update(fields)
        record["elapsed_seconds"] = _compute_elapsed_seconds(record)
        snapshot = _public_record(record)
    _write_log_file(generation_id, snapshot)


def request_cancel(generation_id: str) -> dict[str, Any]:
    with _lock:
        record = _generations.get(generation_id)
        if not record:
            raise ValidationError("Generation not found.")
        if record.get("status") not in {"queued", "running", "cancelling"}:
            raise ValidationError("This generation is no longer running.")
        event = _cancel_events.get(generation_id)
        if event:
            event.set()
        record["status"] = "cancelling"
        record["pipeline_status"] = "cancelling"
        record["cancellation_status"] = True
        record.setdefault("logs", []).append(
            {
                "timestamp": utc_now_iso(),
                "agent": record.get("current_agent") or "system",
                "message": "Cancellation requested. Waiting for the current model request to finish.",
                "level": "info",
            }
        )
        snapshot = _public_record(record)
    _write_log_file(generation_id, snapshot)
    return snapshot


def _run_generation(generation_id: str, request: GenerationRequest) -> None:
    global _active_id
    start_time = utc_now_iso()
    update_generation(
        generation_id,
        status="running",
        pipeline_status="running",
        start_time=start_time,
        current_agent="researcher",
        progress=2,
    )
    append_log(generation_id, "system", "Generation started.")

    initial_state = create_initial_state(
        generation_id=generation_id,
        topic=request.topic,
        language=request.language,
        target_word_count=request.word_count,
        target_audience=request.audience,
        writing_style=request.style,
        max_revisions=MAX_REVISIONS,
        start_time=start_time,
    )

    try:
        with generation_trace(generation_id, request.topic) as trace_info:
            initial_state["langsmith_trace_id"] = trace_info.get("trace_id", "")
            initial_state["langsmith_trace_url"] = trace_info.get("trace_url", "")
            initial_state["tracing_warning"] = trace_info.get("warning", "")
            update_generation(
                generation_id,
                langsmith_trace_id=initial_state["langsmith_trace_id"],
                langsmith_trace_url=initial_state["langsmith_trace_url"],
                tracing_warning=initial_state["tracing_warning"],
            )
            if initial_state["tracing_warning"]:
                append_log(
                    generation_id,
                    "system",
                    initial_state["tracing_warning"],
                    level="warning",
                )
            from pipeline.graph import run_pipeline

            final_state = run_pipeline(initial_state)
            # Capture the real trace URL after nested operations complete.
            if not final_state.get("langsmith_trace_url") and trace_info.get("trace_url"):
                final_state["langsmith_trace_url"] = trace_info["trace_url"]
            if not final_state.get("langsmith_trace_id") and trace_info.get("trace_id"):
                final_state["langsmith_trace_id"] = trace_info["trace_id"]

        status = final_state.get("pipeline_status") or "failed"
        if is_cancelled(generation_id) or status == "cancelled":
            update_generation(
                generation_id,
                status="cancelled",
                pipeline_status="cancelled",
                cancellation_status=True,
                completion_time=utc_now_iso(),
                current_agent=final_state.get("current_agent", ""),
                progress=final_state.get("progress", 0),
                logs=final_state.get("logs") or get_generation(generation_id).get("logs", []),
                agent_outputs=final_state.get("agent_outputs", {}),
                langsmith_trace_id=final_state.get("langsmith_trace_id", ""),
                langsmith_trace_url=final_state.get("langsmith_trace_url", ""),
            )
            append_log(generation_id, "system", "Generation cancelled.")
            return

        if status == "failed" or final_state.get("error_information"):
            error = final_state.get("error_information") or {
                "message": "Generation failed.",
                "code": "generation_failed",
            }
            update_generation(
                generation_id,
                status="failed",
                pipeline_status="failed",
                completion_time=utc_now_iso(),
                current_agent=final_state.get("current_agent", ""),
                failed_agent=final_state.get("failed_agent")
                or final_state.get("current_agent", ""),
                error_information=error,
                progress=final_state.get("progress", 0),
                revision_count=final_state.get("revision_count", 0),
                agent_outputs=final_state.get("agent_outputs", {}),
                fact_check_results=final_state.get("fact_check_results")
                or final_state.get("final_verification_result")
                or {},
                completed_agents=final_state.get("completed_agents", []),
                langsmith_trace_id=final_state.get("langsmith_trace_id", ""),
                langsmith_trace_url=final_state.get("langsmith_trace_url", ""),
            )
            append_log(
                generation_id,
                final_state.get("failed_agent") or "system",
                error.get("message", "Generation failed."),
                level="error",
            )
            return

        update_generation(
            generation_id,
            status="completed",
            pipeline_status="completed",
            completion_time=utc_now_iso(),
            current_agent="",
            progress=100,
            article_id=final_state.get("article_id", ""),
            article_title=final_state.get("article_title", ""),
            revision_count=final_state.get("revision_count", 0),
            agent_outputs=final_state.get("agent_outputs", {}),
            completed_agents=final_state.get("completed_agents", []),
            seo_metadata=final_state.get("seo_metadata", {}),
            langsmith_trace_id=final_state.get("langsmith_trace_id", ""),
            langsmith_trace_url=final_state.get("langsmith_trace_url", ""),
            tracing_warning=final_state.get("tracing_warning", ""),
        )
        append_log(generation_id, "system", "Generation completed. Article is pending approval.")
    except GenerationCancelledError:
        update_generation(
            generation_id,
            status="cancelled",
            pipeline_status="cancelled",
            cancellation_status=True,
            completion_time=utc_now_iso(),
        )
        append_log(generation_id, "system", "Generation cancelled.")
    except AppError as exc:
        update_generation(
            generation_id,
            status="failed",
            pipeline_status="failed",
            failed_agent=exc.agent or "",
            error_information={"code": exc.code, "message": exc.message, "agent": exc.agent},
            completion_time=utc_now_iso(),
        )
        append_log(generation_id, exc.agent or "system", exc.message, level="error")
    except Exception as exc:
        update_generation(
            generation_id,
            status="failed",
            pipeline_status="failed",
            error_information={
                "code": "generation_failed",
                "message": "An unexpected error occurred during generation.",
            },
            completion_time=utc_now_iso(),
        )
        append_log(generation_id, "system", "Unexpected generation error.", level="error")
        _ = traceback.format_exc()
        _ = str(exc)
    finally:
        with _lock:
            if _active_id == generation_id:
                _active_id = None


def start_generation(payload: dict[str, Any]) -> dict[str, Any]:
    global _active_id
    try:
        request = GenerationRequest.model_validate(payload)
    except Exception as exc:
        raise ValidationError(str(exc)) from exc

    check_ollama_available()
    ensure_models_available(sorted(set(AGENT_MODELS.values())))

    with _lock:
        running = [
            item
            for item in _generations.values()
            if item.get("status") in {"queued", "running", "cancelling"}
        ]
        if len(running) >= MAX_CONCURRENT_GENERATIONS or _active_id:
            raise GenerationConflictError()
        generation_id = uuid.uuid4().hex
        record = {
            "generation_id": generation_id,
            "status": "queued",
            "pipeline_status": "queued",
            "topic": request.topic,
            "language": request.language,
            "target_word_count": request.word_count,
            "target_audience": request.audience,
            "writing_style": request.style,
            "current_agent": "",
            "completed_agents": [],
            "failed_agent": "",
            "progress": 0,
            "revision_count": 0,
            "max_revisions": MAX_REVISIONS,
            "elapsed_seconds": 0,
            "logs": [],
            "agent_outputs": {},
            "fact_check_results": {},
            "error_information": {},
            "cancellation_status": False,
            "langsmith_trace_id": "",
            "langsmith_trace_url": "",
            "tracing_warning": "",
            "article_id": "",
            "start_time": utc_now_iso(),
            "completion_time": "",
        }
        _generations[generation_id] = record
        _cancel_events[generation_id] = threading.Event()
        _active_id = generation_id

    thread = threading.Thread(
        target=_run_generation,
        args=(generation_id, request),
        daemon=True,
        name=f"generation-{generation_id[:8]}",
    )
    thread.start()
    return get_generation(generation_id) or record
