"""Article storage, retrieval, approval, and deletion tests."""

from __future__ import annotations

from services.article_service import (
    approve_article,
    delete_article,
    get_article,
    list_articles,
    reject_article,
    save_verified_article,
)


def _save_sample(sample_sources):
    return save_verified_article(
        topic="Solar panels",
        title="How Solar Panels Work",
        language="en",
        writing_style="informative",
        target_audience="general",
        target_word_count=500,
        article_markdown=(
            "# How Solar Panels Work\n\n"
            "## Introduction\n\nSolar panels convert sunlight into electricity [S1].\n\n"
            "## Conclusion\n\nThey are a renewable energy source [S3].\n"
        ),
        sources=sample_sources,
        seo={
            "seo_title": "How Solar Panels Work: A Clear Guide",
            "meta_description": "Learn how solar panels convert sunlight into electricity and why they are used as a renewable energy source.",
            "slug": "how-solar-panels-work",
            "keywords": ["solar", "panels", "energy", "electricity", "renewable"],
            "tags": ["science", "energy", "guide"],
        },
        fact_check_results={"passed": True, "claims": []},
        final_verification_result={"passed": True, "claims": []},
        revision_count=0,
        revision_history=[],
        langsmith_trace_id="trace-1",
        langsmith_trace_url="https://smith.langchain.com/example",
    )


def test_article_storage_retrieval_and_listing(tmp_path, monkeypatch, sample_sources):
    monkeypatch.setattr("services.article_service.ARTICLES_DIR", tmp_path)
    metadata = _save_sample(sample_sources)
    stored = get_article(metadata["article_id"])
    assert stored["metadata"]["approval_status"] == "Pending Approval"
    assert "[S1](https://example.com/solar)" in stored["markdown"]
    assert list_articles()[0]["article_id"] == metadata["article_id"]


def test_approval_rejection_and_deletion(tmp_path, monkeypatch, sample_sources):
    monkeypatch.setattr("services.article_service.ARTICLES_DIR", tmp_path)
    metadata = _save_sample(sample_sources)
    approved = approve_article(metadata["article_id"])
    assert approved["approval_status"] == "Published"
    rejected = reject_article(metadata["article_id"])
    assert rejected["approval_status"] == "Rejected"
    delete_article(metadata["article_id"])
    assert list_articles() == []


def test_unverified_article_cannot_be_saved(tmp_path, monkeypatch, sample_sources):
    monkeypatch.setattr("services.article_service.ARTICLES_DIR", tmp_path)
    try:
        save_verified_article(
            topic="Solar panels",
            title="Draft",
            language="en",
            writing_style="informative",
            target_audience="general",
            target_word_count=500,
            article_markdown="Draft [S1]",
            sources=sample_sources,
            seo={
                "seo_title": "Draft title for solar article",
                "meta_description": "This description is long enough to resemble a meta description for testing purposes only.",
                "slug": "draft",
                "keywords": ["solar", "panels", "energy", "electricity", "renewable"],
                "tags": ["science", "energy", "guide"],
            },
            fact_check_results={"passed": False},
            final_verification_result={"passed": False},
            revision_count=3,
            revision_history=[],
            langsmith_trace_id="",
            langsmith_trace_url="",
        )
        assert False, "Unverified articles must not be saved"
    except Exception as exc:
        assert "Unverified" in str(exc)
