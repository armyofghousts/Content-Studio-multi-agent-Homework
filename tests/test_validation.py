"""Input validation tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError as PydanticValidationError

from models.schemas import GenerationRequest, SEOMetadata
from services.search_service import is_safe_public_url


def test_valid_generation_request():
    request = GenerationRequest(
        topic="How rain forms",
        language="en",
        word_count=1000,
        audience="general",
        style="informative",
    )
    assert request.topic == "How rain forms"


def test_topic_too_short():
    with pytest.raises(PydanticValidationError):
        GenerationRequest(topic="Hi")


def test_invalid_word_count():
    with pytest.raises(PydanticValidationError):
        GenerationRequest(topic="Valid topic", word_count=750)


def test_invalid_language():
    with pytest.raises(PydanticValidationError):
        GenerationRequest(topic="Valid topic", language="de")


def test_seo_metadata_validation():
    metadata = SEOMetadata(
        seo_title="How Rain Forms: A Clear Guide",
        meta_description="A concise explanation of how rain forms, from evaporation to precipitation, written for a general audience.",
        slug="How Rain Forms!",
        keywords=["rain", "weather", "clouds", "precipitation", "water cycle"],
        tags=["science", "weather", "education"],
    )
    assert metadata.slug == "how-rain-forms"


def test_api_rejects_invalid_topic(app_client):
    response = app_client.post("/api/generations", json={"topic": "x"})
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["error"]["code"] == "validation_error"


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/article",
        "http://localhost/admin",
        "https://localhost/admin",
        "https://127.0.0.1/secret",
        "https://192.168.1.10/internal",
        "https://10.0.0.5/data",
        "https://[::ffff:127.0.0.1]/secret",
        "file:///etc/passwd",
        "ftp://example.com/file",
        "https://user:pass@example.com",
    ],
)
def test_invalid_source_urls(url):
    assert is_safe_public_url(url, resolve_dns=False) is False
