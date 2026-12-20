"""Editor failure handling and article body word-count tests."""

from __future__ import annotations

import pytest

from agents.editor import run_editor
from exceptions import EditorError, ModelRequestError
from models.schemas import EditorOutput
from pipeline.conditions import route_after_editor
from pipeline.graph import build_graph
from pipeline.state import create_initial_state
from services.article_service import save_verified_article
from utils import (
    body_word_count_in_range,
    count_article_body_words,
    reduce_repeated_citations,
    word_count_bounds,
)


def _body(word_count: int, citation: str = "[S1]") -> str:
    words = " ".join(["cycle"] * word_count)
    return f"# Title\n\n## Introduction\n\n{words} {citation}\n"


def test_word_count_tolerance_is_fifteen_percent():
    assert word_count_bounds(500) == (425, 575)
    in_range = "# Title\n\n" + " ".join(["cycle"] * 432) + " [S1]\n"
    too_short = "# Title\n\n" + " ".join(["cycle"] * 424) + " [S1]\n"
    too_long = "# Title\n\n" + " ".join(["cycle"] * 576) + " [S1]\n"
    assert count_article_body_words(in_range) == 432
    assert body_word_count_in_range(in_range, 500) is True
    assert body_word_count_in_range(too_short, 500) is False
    assert body_word_count_in_range(too_long, 500) is False


def test_article_word_count_excludes_title_citations_and_sources():
    markdown_text = (
        "# How the Water Cycle Works\n\n"
        "Water evaporates and later returns as rain.\n\n"
        "Clouds form after condensation [S1](https://example.com/water).\n\n"
        "## Sources\n\n"
        "- [S1] Example — https://example.com/water\n"
    )
    assert count_article_body_words(markdown_text) == 11


def test_saved_word_count_uses_article_body(tmp_path, monkeypatch, sample_sources):
    monkeypatch.setattr("services.article_service.ARTICLES_DIR", tmp_path)
    body = " ".join(["solar"] * 20)
    metadata = save_verified_article(
        topic="Solar panels",
        title="How Solar Panels Work",
        language="en",
        writing_style="informative",
        target_audience="general",
        target_word_count=500,
        article_markdown=f"# How Solar Panels Work\n\n{body} [S1].\n",
        sources=sample_sources,
        seo={
            "seo_title": "How Solar Panels Work: A Clear Guide",
            "meta_description": "Learn how solar panels convert sunlight into electricity and why they are used as a renewable energy source.",
            "slug": "how-solar-panels-work",
            "keywords": ["solar", "panels", "energy", "electricity", "renewable"],
            "tags": ["science", "energy", "guide"],
        },
        fact_check_results={"passed": True},
        final_verification_result={"passed": True, "claims": []},
        revision_count=0,
        revision_history=[],
        langsmith_trace_id="",
        langsmith_trace_url="",
    )
    assert metadata["actual_word_count"] == 20
    stored = (tmp_path / metadata["article_id"] / "article.md").read_text(encoding="utf-8")
    assert "## Sources" in stored
    assert "Fact-check" not in stored


def test_editor_failure_does_not_return_original(monkeypatch):
    original = _body(500)

    def fail_structured(**kwargs):
        raise ModelRequestError("structured edit failed", agent="editor")

    def fail_text(**kwargs):
        raise ModelRequestError("text edit failed", agent="editor")

    monkeypatch.setattr("agents.editor.invoke_structured", fail_structured)
    monkeypatch.setattr("agents.editor.invoke_text", fail_text)
    with pytest.raises(EditorError):
        run_editor(
            topic="Water cycle",
            language="en",
            audience="general",
            style="informative",
            target_word_count=500,
            article_markdown=original,
        )


def test_successful_editor_fallback(monkeypatch):
    original = _body(500)
    edited = _body(500).replace("cycle", "water", 1)

    def fail_structured(**kwargs):
        raise ModelRequestError("structured edit failed", agent="editor")

    monkeypatch.setattr("agents.editor.invoke_structured", fail_structured)
    monkeypatch.setattr("agents.editor.invoke_text", lambda **kwargs: edited)
    result = run_editor(
        topic="Water cycle",
        language="en",
        audience="general",
        style="informative",
        target_word_count=500,
        article_markdown=original,
    )
    assert "water" in result
    assert result.strip() != original.strip()


def test_editor_fallback_rejects_unchanged_draft(monkeypatch):
    original = _body(500)

    def fail_structured(**kwargs):
        raise ModelRequestError("structured edit failed", agent="editor")

    monkeypatch.setattr("agents.editor.invoke_structured", fail_structured)
    monkeypatch.setattr("agents.editor.invoke_text", lambda **kwargs: original)
    with pytest.raises(EditorError):
        run_editor(
            topic="Water cycle",
            language="en",
            audience="general",
            style="informative",
            target_word_count=500,
            article_markdown=original,
        )


def test_successful_structured_edit(monkeypatch):
    original = _body(500)
    edited = _body(500).replace("cycle", "water", 1)
    monkeypatch.setattr(
        "agents.editor.invoke_structured",
        lambda **kwargs: EditorOutput(markdown=edited),
    )
    result = run_editor(
        topic="Water cycle",
        language="en",
        audience="general",
        style="informative",
        target_word_count=500,
        article_markdown=original,
    )
    assert "water" in result


def test_final_fact_check_follows_successful_edit():
    assert route_after_editor({"pipeline_status": "running"}) == "continue"


def test_pipeline_runs_final_fact_check_after_editor(monkeypatch, tmp_path):
    from tests.test_pipeline import _outline, _patch_success, _research, _sections
    from models.schemas import FactCheckResult

    passed = FactCheckResult(passed=True, claims=[], issues=[])
    calls = _patch_success(monkeypatch, tmp_path, [passed, passed])
    graph = build_graph()
    state = create_initial_state(
        generation_id="editor-final-check",
        topic="How solar panels work",
        language="en",
        target_word_count=500,
        target_audience="general",
        writing_style="informative",
        max_revisions=3,
        start_time="2026-12-19T00:00:00+00:00",
    )
    result = graph.invoke(state)
    assert result["pipeline_status"] == "completed"
    assert result["final_verification_result"]["passed"] is True
    assert calls["count"] >= 2
    _ = (_outline, _research, _sections)


def test_editor_logs_word_counts_and_rejects_excessive_expansion(monkeypatch):
    original = _body(500)
    expanded = _body(700)
    calls = {"count": 0}
    logs: list[str] = []

    def fake_structured(**kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            return EditorOutput(markdown=expanded)
        prompt = kwargs["user_prompt"]
        assert "Do not add unsupported facts" in prompt
        assert "changed the article length too much" in prompt
        return EditorOutput(markdown=expanded)

    monkeypatch.setattr("agents.editor.invoke_structured", fake_structured)
    result = run_editor(
        topic="Water cycle",
        language="en",
        audience="general",
        style="informative",
        target_word_count=500,
        article_markdown=original,
        log=logs.append,
    )
    assert count_article_body_words(result) == count_article_body_words(original)
    assert any(item.startswith("Word count before editing:") for item in logs)
    assert any(item.startswith("Word count after editing:") for item in logs)
    assert any(item.startswith("Word count after length correction:") for item in logs)
    assert calls["count"] == 2


def test_editor_keeps_verified_draft_when_correction_stays_short(monkeypatch):
    original = _body(500)
    short = _body(400)

    monkeypatch.setattr(
        "agents.editor.invoke_structured",
        lambda **kwargs: EditorOutput(markdown=short),
    )
    result = run_editor(
        topic="Water cycle",
        language="en",
        audience="general",
        style="informative",
        target_word_count=500,
        article_markdown=original,
    )
    assert count_article_body_words(result) == count_article_body_words(original)
    assert "Introduction" in result


def test_editor_preserves_section_headings_and_verified_length(monkeypatch):
    original = (
        "# Title\n\n## Introduction\n\n"
        + " ".join(["cycle"] * 250)
        + " [S1]\n\n## Details\n\n"
        + " ".join(["cycle"] * 250)
        + " [S1]\n"
    )
    dropped = "# Title\n\n## Introduction\n\n" + " ".join(["cycle"] * 500) + " [S1]\n"
    monkeypatch.setattr(
        "agents.editor.invoke_structured",
        lambda **kwargs: EditorOutput(markdown=dropped),
    )
    result = run_editor(
        topic="Water cycle",
        language="en",
        audience="general",
        style="informative",
        target_word_count=500,
        article_markdown=original,
    )
    assert "## Introduction" in result
    assert "## Details" in result
    assert count_article_body_words(result) == count_article_body_words(original)


def test_repeated_adjacent_citations_are_reduced():
    text = "Water evaporates [S1]. Vapor rises [S1]. Clouds form [S1]."
    reduced = reduce_repeated_citations(text)
    assert reduced.count("[S1]") == 1
    assert reduced.endswith("[S1].")
