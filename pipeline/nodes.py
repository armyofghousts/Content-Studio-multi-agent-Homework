"""LangGraph node implementations for each pipeline step."""

from __future__ import annotations

from typing import Any

from agents.editor import run_editor
from agents.fact_checker import run_fact_checker
from agents.outliner import allocate_word_targets, normalize_outline, run_outliner
from agents.researcher import researcher_output_for_display, run_researcher
from agents.seo import run_seo
from agents.writer import generated_sections_from_markdown, run_writer
from exceptions import AppError, GenerationCancelledError, RevisionLimitError
from models.schemas import ArticleOutline
from pipeline.state import PipelineState
from services.article_service import save_verified_article
from services.generation_service import append_log, is_cancelled, update_generation
from services.ollama_service import release_current_model
from utils import utc_now_iso

AGENT_PROGRESS = {
    "researcher": 15,
    "outliner": 28,
    "writer": 48,
    "fact_checker": 62,
    "editor": 76,
    "final_fact_checker": 86,
    "seo": 94,
    "save_article": 100,
}


def _sync_runtime(state: PipelineState, **fields: Any) -> None:
    generation_id = state.get("generation_id")
    if generation_id:
        update_generation(generation_id, **fields)


def _log(state: PipelineState, agent: str, message: str, level: str = "info") -> None:
    entry = {
        "timestamp": utc_now_iso(),
        "agent": agent,
        "message": message,
        "level": level,
    }
    logs = list(state.get("logs") or [])
    logs.append(entry)
    state["logs"] = logs
    generation_id = state.get("generation_id")
    if generation_id:
        append_log(generation_id, agent, message, level=level)


def _cancelled(state: PipelineState) -> bool:
    generation_id = state.get("generation_id") or ""
    return bool(state.get("cancellation_status")) or is_cancelled(generation_id)


def _begin_agent(state: PipelineState, agent_name: str) -> dict[str, Any] | None:
    if _cancelled(state):
        return {
            "cancellation_status": True,
            "pipeline_status": "cancelled",
            "current_agent": agent_name,
        }
    completed = list(state.get("completed_agents") or [])
    _sync_runtime(
        state,
        current_agent=agent_name,
        pipeline_status="running",
        status="running",
        progress=AGENT_PROGRESS.get(agent_name, state.get("progress") or 0),
        completed_agents=completed,
        revision_count=state.get("revision_count") or 0,
    )
    _log(state, agent_name, f"{agent_name.replace('_', ' ').title()} started.")
    return None


def _fail(state: PipelineState, agent_name: str, exc: Exception) -> dict[str, Any]:
    if isinstance(exc, AppError):
        error = {"code": exc.code, "message": exc.message, "agent": exc.agent or agent_name}
    else:
        error = {
            "code": "generation_failed",
            "message": str(exc) or "Agent execution failed.",
            "agent": agent_name,
        }
    _log(state, agent_name, error["message"], level="error")
    completion_time = utc_now_iso()
    _sync_runtime(
        state,
        status="failed",
        pipeline_status="failed",
        failed_agent=agent_name,
        error_information=error,
        current_agent=agent_name,
        completion_time=completion_time,
    )
    return {
        "pipeline_status": "failed",
        "failed_agent": agent_name,
        "error_information": error,
        "current_agent": agent_name,
        "logs": state.get("logs") or [],
        "completion_time": completion_time,
    }


def _complete_agent(state: PipelineState, agent_name: str, output: Any) -> dict[str, Any]:
    completed = list(state.get("completed_agents") or [])
    display_name = "fact_checker" if agent_name == "final_fact_checker" else agent_name
    if display_name not in completed:
        completed.append(display_name)
    outputs = dict(state.get("agent_outputs") or {})
    outputs[agent_name] = output
    if agent_name == "final_fact_checker":
        outputs["fact_checker"] = output
    _sync_runtime(
        state,
        completed_agents=completed,
        agent_outputs=outputs,
        progress=AGENT_PROGRESS.get(agent_name, 0),
    )
    _log(state, agent_name, f"{agent_name.replace('_', ' ').title()} finished.")
    return {"completed_agents": completed, "agent_outputs": outputs, "logs": state.get("logs") or []}


def researcher_node(state: PipelineState) -> dict[str, Any]:
    cancelled = _begin_agent(state, "researcher")
    if cancelled:
        return cancelled
    try:
        result = run_researcher(
            topic=state["topic"],
            language=state["language"],
            log=lambda message: _log(state, "researcher", message),
            should_cancel=lambda: _cancelled(state),
        )
        output = researcher_output_for_display(result)
        updates = _complete_agent(state, "researcher", output)
        updates.update(
            {
                "search_queries": result.queries,
                "research_sources": [source.model_dump() for source in result.sources],
                "research_findings": result.findings,
                "current_agent": "researcher",
                "progress": AGENT_PROGRESS["researcher"],
                "pipeline_status": "running",
            }
        )
        return updates
    except GenerationCancelledError:
        return {"cancellation_status": True, "pipeline_status": "cancelled"}
    except Exception as exc:
        return _fail(state, "researcher", exc)
    finally:
        release_current_model()


def outliner_node(state: PipelineState) -> dict[str, Any]:
    cancelled = _begin_agent(state, "outliner")
    if cancelled:
        return cancelled
    try:
        outline = allocate_word_targets(
            normalize_outline(
                run_outliner(
                    topic=state["topic"],
                    language=state["language"],
                    word_count=state["target_word_count"],
                    audience=state["target_audience"],
                    style=state["writing_style"],
                    sources=state.get("research_sources") or [],
                    findings=state.get("research_findings") or [],
                )
            ),
            state["target_word_count"],
        )
        output = outline.model_dump()
        updates = _complete_agent(state, "outliner", output)
        updates.update(
            {
                "article_outline": output,
                "article_title": outline.title,
                "current_agent": "outliner",
                "progress": AGENT_PROGRESS["outliner"],
            }
        )
        return updates
    except GenerationCancelledError:
        return {"cancellation_status": True, "pipeline_status": "cancelled"}
    except Exception as exc:
        return _fail(state, "outliner", exc)
    finally:
        release_current_model()


def _map_revision_sections(state: PipelineState, headings: list[str]) -> list[str]:
    outline_data = state.get("article_outline") or {}
    if not outline_data:
        return []
    outline = ArticleOutline.model_validate(outline_data)
    known_ids = {section.section_id for section in outline.all_sections()}
    heading_map: dict[str, list[str]] = {}
    for section in outline.all_sections():
        heading_map.setdefault(section.heading.strip().lower(), []).append(section.section_id)
    mapped: list[str] = []
    for heading in headings:
        value = (heading or "").strip()
        if value in known_ids and value not in mapped:
            mapped.append(value)
            continue
        for section_id in heading_map.get(value.lower(), []):
            if section_id not in mapped:
                mapped.append(section_id)
    return mapped


def writer_node(state: PipelineState) -> dict[str, Any]:
    cancelled = _begin_agent(state, "writer")
    if cancelled:
        return cancelled
    try:
        revision_count = int(state.get("revision_count") or 0)
        existing = state.get("generated_sections") or []
        # current_draft is always the latest article: the Writer draft or the edited article.
        latest_article = state.get("current_draft") or state.get("edited_article") or ""
        if existing and latest_article and state.get("article_outline"):
            existing = generated_sections_from_markdown(
                latest_article,
                ArticleOutline.model_validate(state.get("article_outline") or {}),
                existing,
            )
        sections_to_revise = state.get("sections_to_revise") or []
        is_revision = bool(existing)
        if is_revision:
            revision_count += 1
        # First draft writes every section. Revisions rewrite only flagged sections.
        revise_ids = sections_to_revise if is_revision else []
        revision_source = (
            state.get("final_verification_result")
            if state.get("verification_stage") == "final"
            else state.get("fact_check_results")
        ) or {}
        generated, draft = run_writer(
            topic=state["topic"],
            language=state["language"],
            audience=state["target_audience"],
            style=state["writing_style"],
            outline_data=state.get("article_outline") or {},
            sources=state.get("research_sources") or [],
            existing_sections=existing if revision_count > 0 else None,
            sections_to_revise=revise_ids,
            revision_feedback=state.get("revision_feedback") or "",
            revision_items=revision_source.get("revision_items") or [],
            latest_article=latest_article if is_revision else "",
            target_word_count=state["target_word_count"],
            log=lambda message: _log(state, "writer", message),
            should_cancel=lambda: _cancelled(state),
        )
        output = {
            "sections": [item.model_dump() for item in generated],
            "draft": draft,
        }
        updates = _complete_agent(state, "writer", output)
        history = list(state.get("revision_history") or [])
        if is_revision:
            history.append(
                {
                    "revision": revision_count,
                    "feedback": state.get("revision_feedback") or "",
                    "sections": revise_ids,
                }
            )
        updates.update(
            {
                "generated_sections": [item.model_dump() for item in generated],
                "current_draft": draft,
                "edited_article": "",
                "revision_count": revision_count,
                "article_title": (state.get("article_outline") or {}).get("title")
                or state.get("article_title")
                or state.get("topic"),
                "revision_history": history,
                "current_agent": "writer",
                "progress": AGENT_PROGRESS["writer"],
            }
        )
        _sync_runtime(state, revision_count=revision_count)
        return updates
    except GenerationCancelledError:
        return {"cancellation_status": True, "pipeline_status": "cancelled"}
    except Exception as exc:
        return _fail(state, "writer", exc)
    finally:
        release_current_model()


def fact_checker_node(state: PipelineState) -> dict[str, Any]:
    cancelled = _begin_agent(state, "fact_checker")
    if cancelled:
        return cancelled
    try:
        result = run_fact_checker(
            topic=state["topic"],
            article_markdown=state.get("current_draft") or "",
            sources=state.get("research_sources") or [],
            log=lambda message: _log(state, "fact_checker", message),
            should_cancel=lambda: _cancelled(state),
            outline=state.get("article_outline") or {},
            generated_sections=state.get("generated_sections") or [],
            verification_cache=state.get("verification_cache") or {},
            stage="initial",
        )
        output = result.model_dump(exclude={"verification_cache"})
        updates = _complete_agent(state, "fact_checker", output)
        revision_count = int(state.get("revision_count") or 0)
        updates.update(
            {
                "fact_check_results": output,
                "revision_feedback": result.revision_feedback,
                "sections_to_revise": _map_revision_sections(
                    state, result.sections_to_revise
                ),
                "verification_cache": result.verification_cache,
                "verification_stage": "initial",
                "current_agent": "fact_checker",
                "progress": AGENT_PROGRESS["fact_checker"],
            }
        )
        if not result.passed:
            max_revisions = int(state.get("max_revisions") or 3)
            if revision_count < max_revisions:
                _log(
                    state,
                    "fact_checker",
                    "Verification failed. A revision cycle will start.",
                )
            else:
                error = RevisionLimitError(
                    "The article could not pass fact-checking within the revision limit."
                )
                updates.update(_fail(state, "fact_checker", error))
        return updates
    except GenerationCancelledError:
        return {"cancellation_status": True, "pipeline_status": "cancelled"}
    except Exception as exc:
        return _fail(state, "fact_checker", exc)
    finally:
        release_current_model()


def editor_node(state: PipelineState) -> dict[str, Any]:
    cancelled = _begin_agent(state, "editor")
    if cancelled:
        return cancelled
    try:
        edited = run_editor(
            topic=state["topic"],
            language=state["language"],
            audience=state["target_audience"],
            style=state["writing_style"],
            target_word_count=state["target_word_count"],
            article_markdown=state.get("current_draft") or "",
            log=lambda message: _log(state, "editor", message),
        )
        updated_sections = state.get("generated_sections") or []
        if state.get("article_outline"):
            updated_sections = generated_sections_from_markdown(
                edited,
                ArticleOutline.model_validate(state.get("article_outline") or {}),
                state.get("generated_sections") or [],
            )
        updates = _complete_agent(state, "editor", {"edited_article": edited})
        updates.update(
            {
                "edited_article": edited,
                "current_draft": edited,
                "generated_sections": updated_sections,
                "current_agent": "editor",
                "progress": AGENT_PROGRESS["editor"],
            }
        )
        return updates
    except GenerationCancelledError:
        return {"cancellation_status": True, "pipeline_status": "cancelled"}
    except Exception as exc:
        return _fail(state, "editor", exc)
    finally:
        release_current_model()


def final_fact_checker_node(state: PipelineState) -> dict[str, Any]:
    cancelled = _begin_agent(state, "final_fact_checker")
    if cancelled:
        return cancelled
    try:
        article = state.get("edited_article") or state.get("current_draft") or ""
        result = run_fact_checker(
            topic=state["topic"],
            article_markdown=article,
            sources=state.get("research_sources") or [],
            log=lambda message: _log(state, "final_fact_checker", message),
            should_cancel=lambda: _cancelled(state),
            outline=state.get("article_outline") or {},
            generated_sections=state.get("generated_sections") or [],
            verification_cache=state.get("verification_cache") or {},
            stage="final",
        )
        output = result.model_dump(exclude={"verification_cache"})
        updates = _complete_agent(state, "final_fact_checker", output)
        revision_count = int(state.get("revision_count") or 0)
        updates.update(
            {
                "final_verification_result": output,
                "revision_feedback": result.revision_feedback,
                "sections_to_revise": _map_revision_sections(
                    state, result.sections_to_revise
                ),
                "verification_cache": result.verification_cache,
                "verification_stage": "final",
                "current_agent": "final_fact_checker",
                "progress": AGENT_PROGRESS["final_fact_checker"],
            }
        )
        if not result.passed:
            max_revisions = int(state.get("max_revisions") or 3)
            if revision_count < max_revisions:
                _log(
                    state,
                    "final_fact_checker",
                    "Final verification failed. A revision cycle will start.",
                )
            else:
                error = RevisionLimitError(
                    "The article could not pass final verification within the revision limit."
                )
                updates.update(_fail(state, "fact_checker", error))
        return updates
    except GenerationCancelledError:
        return {"cancellation_status": True, "pipeline_status": "cancelled"}
    except Exception as exc:
        return _fail(state, "fact_checker", exc)
    finally:
        release_current_model()


def seo_node(state: PipelineState) -> dict[str, Any]:
    cancelled = _begin_agent(state, "seo")
    if cancelled:
        return cancelled
    try:
        article = state.get("edited_article") or state.get("current_draft") or ""
        metadata = run_seo(
            topic=state["topic"],
            language=state["language"],
            title=state.get("article_title") or state["topic"],
            article_markdown=article,
        )
        output = metadata.model_dump()
        updates = _complete_agent(state, "seo", output)
        updates.update(
            {
                "seo_metadata": output,
                "current_agent": "seo",
                "progress": AGENT_PROGRESS["seo"],
            }
        )
        return updates
    except GenerationCancelledError:
        return {"cancellation_status": True, "pipeline_status": "cancelled"}
    except Exception as exc:
        return _fail(state, "seo", exc)
    finally:
        release_current_model()


def save_article_node(state: PipelineState) -> dict[str, Any]:
    cancelled = _begin_agent(state, "save_article")
    if cancelled:
        return cancelled
    try:
        final_verification = state.get("final_verification_result") or {}
        if not final_verification.get("passed"):
            raise RevisionLimitError("Unverified articles cannot be saved.")
        article = state.get("edited_article") or state.get("current_draft") or ""
        metadata = save_verified_article(
            topic=state["topic"],
            title=state.get("article_title") or state["topic"],
            language=state["language"],
            writing_style=state["writing_style"],
            target_audience=state["target_audience"],
            target_word_count=state["target_word_count"],
            article_markdown=article,
            sources=state.get("research_sources") or [],
            seo=state.get("seo_metadata") or {},
            fact_check_results=state.get("fact_check_results") or {},
            final_verification_result=final_verification,
            revision_count=int(state.get("revision_count") or 0),
            revision_history=state.get("revision_history") or [],
            langsmith_trace_id=state.get("langsmith_trace_id") or "",
            langsmith_trace_url=state.get("langsmith_trace_url") or "",
        )
        _log(state, "save_article", "Article saved and marked Pending Approval.")
        _sync_runtime(
            state,
            article_id=metadata["article_id"],
            article_title=metadata["title"],
            progress=100,
        )
        return {
            "article_id": metadata["article_id"],
            "article_title": metadata["title"],
            "pipeline_status": "completed",
            "progress": 100,
            "completion_time": utc_now_iso(),
            "current_agent": "",
            "logs": state.get("logs") or [],
        }
    except GenerationCancelledError:
        return {"cancellation_status": True, "pipeline_status": "cancelled"}
    except Exception as exc:
        return _fail(state, "save_article", exc)


def mark_failed_node(state: PipelineState) -> dict[str, Any]:
    error = state.get("error_information") or {
        "code": "failed_fact_checking",
        "message": "The article failed verification.",
        "agent": "fact_checker",
    }
    return {
        "pipeline_status": "failed",
        "error_information": error,
        "failed_agent": state.get("failed_agent") or "fact_checker",
        "completion_time": utc_now_iso(),
        "current_agent": state.get("current_agent") or "fact_checker",
    }


def mark_cancelled_node(state: PipelineState) -> dict[str, Any]:
    _log(state, "system", "Pipeline stopped after cancellation.")
    return {
        "pipeline_status": "cancelled",
        "cancellation_status": True,
        "completion_time": utc_now_iso(),
        "logs": state.get("logs") or [],
    }
