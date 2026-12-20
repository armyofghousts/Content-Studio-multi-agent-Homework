"""Conditional routing for the LangGraph article pipeline."""

from __future__ import annotations

from pipeline.state import PipelineState


def _cancelled(state: PipelineState) -> bool:
    return bool(state.get("cancellation_status")) or state.get("pipeline_status") in {
        "cancelling",
        "cancelled",
    }


def _failed(state: PipelineState) -> bool:
    return state.get("pipeline_status") == "failed" or bool(state.get("error_information"))


def route_after_start_agent(state: PipelineState) -> str:
    if _cancelled(state):
        return "cancelled"
    if _failed(state):
        return "failed"
    return "continue"


def route_after_fact_check(state: PipelineState) -> str:
    if _cancelled(state):
        return "cancelled"
    if _failed(state):
        return "failed"
    results = state.get("fact_check_results") or {}
    if results.get("passed"):
        return "editor"
    revision_count = int(state.get("revision_count") or 0)
    max_revisions = int(state.get("max_revisions") or 3)
    if revision_count < max_revisions:
        return "revise"
    return "revision_limit"


def route_after_final_fact_check(state: PipelineState) -> str:
    if _cancelled(state):
        return "cancelled"
    if _failed(state):
        return "failed"
    results = state.get("final_verification_result") or {}
    if results.get("passed"):
        return "seo"
    revision_count = int(state.get("revision_count") or 0)
    max_revisions = int(state.get("max_revisions") or 3)
    if revision_count < max_revisions:
        return "revise"
    return "revision_limit"


def route_after_writer(state: PipelineState) -> str:
    return route_after_start_agent(state)


def route_after_editor(state: PipelineState) -> str:
    return route_after_start_agent(state)


def route_after_seo(state: PipelineState) -> str:
    return route_after_start_agent(state)
