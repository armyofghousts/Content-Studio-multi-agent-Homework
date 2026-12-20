"""Mocked end-to-end pipeline tests."""

from __future__ import annotations

from models.schemas import (
    ArticleOutline,
    FactCheckResult,
    GeneratedSection,
    OutlineSection,
    ResearchResult,
    ResearchSource,
    SEOMetadata,
)
from pipeline.graph import build_graph
from pipeline.state import create_initial_state


def _outline():
    return ArticleOutline(
        title="How Solar Panels Work",
        introduction=OutlineSection(
            section_id="intro",
            heading="Introduction",
            target_word_count=80,
            planned_claims=["Solar panels convert sunlight into electricity."],
            source_ids=["S1"],
        ),
        sections=[
            OutlineSection(
                section_id="how",
                heading="How they work",
                target_word_count=160,
                planned_claims=["Photovoltaic cells use silicon."],
                source_ids=["S2"],
            ),
            OutlineSection(
                section_id="uses",
                heading="Common uses",
                target_word_count=160,
                planned_claims=["Solar power is renewable."],
                source_ids=["S3"],
            ),
        ],
        conclusion=OutlineSection(
            section_id="end",
            heading="Conclusion",
            target_word_count=80,
            planned_claims=["Solar panels convert sunlight into electricity."],
            source_ids=["S1"],
        ),
        total_word_count=480,
    )


def _research():
    sources = [
        ResearchSource(
            source_id="S1",
            title="Solar basics",
            url="https://example.com/solar",
            content="Solar panels convert sunlight into electricity.",
            findings=["Solar panels convert sunlight into electricity."],
        ),
        ResearchSource(
            source_id="S2",
            title="PV cells",
            url="https://example.org/pv",
            content="Photovoltaic cells use silicon.",
            findings=["Photovoltaic cells use silicon."],
        ),
        ResearchSource(
            source_id="S3",
            title="Renewable energy",
            url="https://example.net/energy",
            content="Solar power is a renewable energy source.",
            findings=["Solar power is a renewable energy source."],
        ),
    ]
    return ResearchResult(
        queries=["how solar panels work"],
        sources=sources,
        findings=["[S1] Solar panels convert sunlight into electricity."],
    )


def _sections():
    return [
        GeneratedSection(section_id="intro", heading="Introduction", markdown="Solar panels convert sunlight into electricity [S1]."),
        GeneratedSection(section_id="how", heading="How they work", markdown="Photovoltaic cells often use silicon [S2]."),
        GeneratedSection(section_id="uses", heading="Common uses", markdown="Solar power is renewable [S3]."),
        GeneratedSection(section_id="end", heading="Conclusion", markdown="Solar panels convert sunlight into electricity [S1]."),
    ]


def _patch_success(monkeypatch, tmp_path, fact_results):
    monkeypatch.setattr("pipeline.nodes.run_researcher", lambda **kwargs: _research())
    monkeypatch.setattr("pipeline.nodes.run_outliner", lambda **kwargs: _outline())
    monkeypatch.setattr(
        "pipeline.nodes.run_writer",
        lambda **kwargs: (_sections(), "# How Solar Panels Work\n\n## Introduction\n\nSolar panels convert sunlight into electricity [S1].\n"),
    )
    calls = {"count": 0}

    def fake_fact_check(**kwargs):
        result = fact_results[min(calls["count"], len(fact_results) - 1)]
        calls["count"] += 1
        return result

    monkeypatch.setattr("pipeline.nodes.run_fact_checker", fake_fact_check)
    monkeypatch.setattr(
        "pipeline.nodes.run_editor",
        lambda **kwargs: "# How Solar Panels Work\n\n## Introduction\n\nSolar panels convert sunlight into electricity [S1].\n",
    )
    monkeypatch.setattr(
        "pipeline.nodes.run_seo",
        lambda **kwargs: SEOMetadata(
            seo_title="How Solar Panels Work: A Clear Guide",
            meta_description="Learn how solar panels convert sunlight into electricity and why they are used as a renewable energy source.",
            slug="how-solar-panels-work",
            keywords=["solar", "panels", "energy", "electricity", "renewable"],
            tags=["science", "energy", "guide"],
        ),
    )
    monkeypatch.setattr("pipeline.nodes.release_current_model", lambda: None)
    monkeypatch.setattr("services.article_service.ARTICLES_DIR", tmp_path)
    monkeypatch.setattr("pipeline.nodes.save_verified_article", __import__("services.article_service", fromlist=["save_verified_article"]).save_verified_article)
    return calls


def test_mocked_end_to_end_success(monkeypatch, tmp_path):
    passed = FactCheckResult(passed=True, claims=[], issues=[])
    _patch_success(monkeypatch, tmp_path, [passed, passed])
    graph = build_graph()
    state = create_initial_state(
        generation_id="test-success",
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
    assert result["article_id"]
    assert result["final_verification_result"]["passed"] is True
    assert (tmp_path / result["article_id"] / "article.md").exists()


def test_revision_loop_then_success(monkeypatch, tmp_path):
    failed = FactCheckResult(
        passed=False,
        claims=[],
        issues=["Unsupported claim"],
        revision_feedback="Remove unsupported claim",
        sections_to_revise=["Introduction"],
    )
    passed = FactCheckResult(passed=True, claims=[], issues=[])
    calls = _patch_success(monkeypatch, tmp_path, [failed, passed, passed])
    graph = build_graph()
    state = create_initial_state(
        generation_id="test-revise",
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
    assert result["revision_count"] == 1
    assert calls["count"] >= 3


def test_revision_limit_stops_pipeline(monkeypatch, tmp_path):
    failed = FactCheckResult(
        passed=False,
        claims=[],
        issues=["Unsupported claim"],
        revision_feedback="Fix claims",
        sections_to_revise=["Introduction"],
    )
    _patch_success(monkeypatch, tmp_path, [failed])
    graph = build_graph()
    state = create_initial_state(
        generation_id="test-limit",
        topic="How solar panels work",
        language="en",
        target_word_count=500,
        target_audience="general",
        writing_style="informative",
        max_revisions=3,
        start_time="2026-12-19T00:00:00+00:00",
    )
    result = graph.invoke(state)
    assert result["pipeline_status"] == "failed"
    assert not result.get("article_id")


def test_final_verification_after_editing(monkeypatch, tmp_path):
    passed = FactCheckResult(passed=True, claims=[], issues=[])
    failed_final = FactCheckResult(
        passed=False,
        claims=[],
        issues=["Editor introduced an issue"],
        revision_feedback="Fix edited claim",
        sections_to_revise=["Introduction"],
    )
    # initial pass, final fail, then after revision: initial pass, final pass
    _patch_success(monkeypatch, tmp_path, [passed, failed_final, passed, passed])
    graph = build_graph()
    state = create_initial_state(
        generation_id="test-final",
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
    assert result["revision_count"] == 1
