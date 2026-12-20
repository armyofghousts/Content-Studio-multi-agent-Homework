"""Flask API, cancellation, and concurrency tests."""

from __future__ import annotations

from services.article_service import save_verified_article
from services import generation_service


def test_health_endpoint(app_client, monkeypatch):
    monkeypatch.setattr(
        "app.health_status",
        lambda: {"ollama": "available", "models": ["qwen3:4b"]},
    )
    monkeypatch.setattr(
        "app.langsmith_health",
        lambda: {"status": "available"},
    )
    response = app_client.get("/api/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_missing_generation_returns_404(app_client):
    response = app_client.get("/api/generations/does-not-exist")
    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "generation_not_found"


def test_failed_generation_reports_elapsed_seconds(app_client):
    generation_id = "elapsed-failed-generation"
    generation_service._generations[generation_id] = {
        "generation_id": generation_id,
        "status": "failed",
        "pipeline_status": "failed",
        "start_time": "2026-12-19T15:52:09+00:00",
        "completion_time": "2026-12-19T15:52:23+00:00",
        "elapsed_seconds": 0,
        "logs": [],
    }
    response = app_client.get(f"/api/generations/{generation_id}")
    assert response.status_code == 200
    assert response.get_json()["elapsed_seconds"] == 14
    generation_service._generations.pop(generation_id, None)


def test_concurrent_generation_prevention(app_client, monkeypatch):
    monkeypatch.setattr(generation_service, "check_ollama_available", lambda: None)
    monkeypatch.setattr(generation_service, "ensure_models_available", lambda models: None)
    monkeypatch.setattr(generation_service, "_active_id", "already-running")
    response = app_client.post(
        "/api/generations",
        json={
            "topic": "How rain forms",
            "language": "en",
            "word_count": 1000,
            "audience": "general",
            "style": "informative",
        },
    )
    assert response.status_code == 409
    assert response.get_json()["error"]["code"] == "generation_conflict"


def test_generation_cancellation(app_client, monkeypatch):
    generation_id = "cancel-test-id"
    generation_service._generations[generation_id] = {
        "generation_id": generation_id,
        "status": "running",
        "pipeline_status": "running",
        "current_agent": "writer",
        "logs": [],
        "cancellation_status": False,
    }
    generation_service._cancel_events[generation_id] = __import__("threading").Event()
    response = app_client.post(f"/api/generations/{generation_id}/cancel")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "cancelling"
    assert generation_service.is_cancelled(generation_id) is True
    generation_service._generations.pop(generation_id, None)
    generation_service._cancel_events.pop(generation_id, None)


def test_article_api_flow(app_client, tmp_path, monkeypatch, sample_sources):
    monkeypatch.setattr("services.article_service.ARTICLES_DIR", tmp_path)
    metadata = save_verified_article(
        topic="Solar panels",
        title="How Solar Panels Work",
        language="en",
        writing_style="informative",
        target_audience="general",
        target_word_count=500,
        article_markdown="# How Solar Panels Work\n\nSolar panels convert sunlight [S1].\n",
        sources=sample_sources,
        seo={
            "seo_title": "How Solar Panels Work: A Clear Guide",
            "meta_description": "Learn how solar panels convert sunlight into electricity and why they are used as a renewable energy source.",
            "slug": "how-solar-panels-work",
            "keywords": ["solar", "panels", "energy", "electricity", "renewable"],
            "tags": ["science", "energy", "guide"],
        },
        fact_check_results={"passed": True},
        final_verification_result={"passed": True},
        revision_count=0,
        revision_history=[],
        langsmith_trace_id="",
        langsmith_trace_url="",
    )
    article_id = metadata["article_id"]
    listing = app_client.get("/api/articles")
    assert listing.status_code == 200
    assert listing.get_json()["articles"]
    detail = app_client.get(f"/api/articles/{article_id}")
    assert detail.status_code == 200
    approve = app_client.post(f"/api/articles/{article_id}/approve")
    assert approve.get_json()["approval_status"] == "Published"
    download = app_client.get(f"/api/articles/{article_id}/download")
    assert download.status_code == 200
    delete = app_client.delete(f"/api/articles/{article_id}")
    assert delete.status_code == 200
