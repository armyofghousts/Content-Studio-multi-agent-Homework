"""LangGraph conditional routing tests."""

from __future__ import annotations

from pipeline.conditions import (
    route_after_fact_check,
    route_after_final_fact_check,
    route_after_start_agent,
)


def test_route_continue_after_successful_agent():
    assert route_after_start_agent({"pipeline_status": "running"}) == "continue"


def test_route_cancelled():
    assert route_after_start_agent({"cancellation_status": True}) == "cancelled"


def test_successful_verification_goes_to_editor():
    state = {
        "pipeline_status": "running",
        "fact_check_results": {"passed": True},
        "revision_count": 0,
        "max_revisions": 3,
    }
    assert route_after_fact_check(state) == "editor"


def test_failed_verification_starts_revision():
    state = {
        "pipeline_status": "running",
        "fact_check_results": {"passed": False},
        "revision_count": 0,
        "max_revisions": 3,
    }
    assert route_after_fact_check(state) == "revise"


def test_maximum_revision_limit():
    state = {
        "pipeline_status": "running",
        "fact_check_results": {"passed": False},
        "revision_count": 3,
        "max_revisions": 3,
    }
    assert route_after_fact_check(state) == "revision_limit"


def test_final_verification_success_goes_to_seo():
    state = {
        "pipeline_status": "running",
        "final_verification_result": {"passed": True},
        "revision_count": 1,
        "max_revisions": 3,
    }
    assert route_after_final_fact_check(state) == "seo"


def test_final_verification_failure_returns_to_writer():
    state = {
        "pipeline_status": "running",
        "final_verification_result": {"passed": False},
        "revision_count": 1,
        "max_revisions": 3,
    }
    assert route_after_final_fact_check(state) == "revise"
