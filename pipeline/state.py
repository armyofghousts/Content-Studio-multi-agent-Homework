"""Typed shared LangGraph state for article generation."""

from __future__ import annotations

from typing import Any, TypedDict


class PipelineState(TypedDict, total=False):
    generation_id: str
    topic: str
    language: str
    target_word_count: int
    target_audience: str
    writing_style: str
    search_queries: list[str]
    research_sources: list[dict[str, Any]]
    research_findings: list[str]
    article_outline: dict[str, Any]
    generated_sections: list[dict[str, Any]]
    current_draft: str
    fact_check_results: dict[str, Any]
    revision_feedback: str
    revision_count: int
    max_revisions: int
    edited_article: str
    final_verification_result: dict[str, Any]
    seo_metadata: dict[str, Any]
    current_agent: str
    pipeline_status: str
    progress: int
    error_information: dict[str, Any]
    cancellation_status: bool
    langsmith_trace_id: str
    langsmith_trace_url: str
    start_time: str
    completion_time: str
    completed_agents: list[str]
    agent_outputs: dict[str, Any]
    logs: list[dict[str, Any]]
    article_id: str
    article_title: str
    verification_stage: str
    revision_history: list[dict[str, Any]]
    sections_to_revise: list[str]
    verification_cache: dict[str, Any]
    tracing_warning: str
    failed_agent: str


def create_initial_state(
    *,
    generation_id: str,
    topic: str,
    language: str,
    target_word_count: int,
    target_audience: str,
    writing_style: str,
    max_revisions: int,
    start_time: str,
) -> PipelineState:
    """Create a serializable starting state for one generation."""
    return {
        "generation_id": generation_id,
        "topic": topic,
        "language": language,
        "target_word_count": target_word_count,
        "target_audience": target_audience,
        "writing_style": writing_style,
        "search_queries": [],
        "research_sources": [],
        "research_findings": [],
        "article_outline": {},
        "generated_sections": [],
        "current_draft": "",
        "fact_check_results": {},
        "revision_feedback": "",
        "revision_count": 0,
        "max_revisions": max_revisions,
        "edited_article": "",
        "final_verification_result": {},
        "seo_metadata": {},
        "current_agent": "",
        "pipeline_status": "queued",
        "progress": 0,
        "error_information": {},
        "cancellation_status": False,
        "langsmith_trace_id": "",
        "langsmith_trace_url": "",
        "start_time": start_time,
        "completion_time": "",
        "completed_agents": [],
        "agent_outputs": {},
        "logs": [],
        "article_id": "",
        "article_title": "",
        "verification_stage": "initial",
        "revision_history": [],
        "sections_to_revise": [],
        "verification_cache": {},
        "tracing_warning": "",
        "failed_agent": "",
    }
