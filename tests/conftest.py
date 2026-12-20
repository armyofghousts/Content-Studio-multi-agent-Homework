"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def isolate_search_cache(tmp_path, monkeypatch):
    monkeypatch.setattr("services.search_service.SEARCH_CACHE_DIR", tmp_path / "search-cache")

    def _fast_wait(seconds, should_cancel=None):
        if should_cancel and should_cancel():
            from exceptions import GenerationCancelledError

            raise GenerationCancelledError()

    monkeypatch.setattr("services.search_service.wait_with_cancel", _fast_wait)


@pytest.fixture()
def sample_sources():
    return [
        {
            "source_id": "S1",
            "title": "Solar basics",
            "url": "https://example.com/solar",
            "content": "Solar panels convert sunlight into electricity using photovoltaic cells.",
            "findings": ["Solar panels convert sunlight into electricity."],
        },
        {
            "source_id": "S2",
            "title": "Photovoltaic cells",
            "url": "https://example.org/pv",
            "content": "Photovoltaic cells are made from semiconductor materials such as silicon.",
            "findings": ["Photovoltaic cells often use silicon."],
        },
        {
            "source_id": "S3",
            "title": "Energy overview",
            "url": "https://example.net/energy",
            "content": "Solar power is a renewable energy source used in homes and businesses.",
            "findings": ["Solar power is a renewable energy source."],
        },
    ]


@pytest.fixture()
def app_client(tmp_path, monkeypatch):
    articles_dir = tmp_path / "articles"
    logs_dir = tmp_path / "logs"
    articles_dir.mkdir()
    logs_dir.mkdir()
    monkeypatch.setattr("config.ARTICLES_DIR", articles_dir)
    monkeypatch.setattr("config.LOGS_DIR", logs_dir)
    monkeypatch.setattr("services.article_service.ARTICLES_DIR", articles_dir)
    monkeypatch.setattr("services.generation_service.LOGS_DIR", logs_dir)

    from app import app

    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client
