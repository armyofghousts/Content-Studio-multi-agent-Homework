"""Research, extraction, and source handling tests."""

from __future__ import annotations

from models.schemas import SearchHit, SourceAnalysis
from services.extraction_service import (
    extract_readable_content,
    fetch_and_extract_detailed,
    is_disambiguation_page,
    mediawiki_article_title,
)
from services.search_service import deduplicate_hits, low_value_source_reason, normalize_url
from agents.researcher import run_researcher
from exceptions import InsufficientSourcesError
from test_search_queries import FakeDDGS, _allow_https, _hit


def test_source_deduplication():
    hits = [
        SearchHit(title="A", url="https://Example.com/Page/"),
        SearchHit(title="B", url="https://example.com/Page"),
        SearchHit(title="C", url="https://example.org/other"),
    ]
    unique = deduplicate_hits(hits)
    assert len(unique) == 2
    assert normalize_url("https://Example.com/Page/") == "https://example.com/Page"


def test_source_extraction_from_html():
    html = """
    <html>
      <head><title>Ignored title</title><script>alert(1)</script></head>
      <body>
        <nav>Menu</nav>
        <article>
          <h1>Water Cycle</h1>
          <p>The water cycle describes how water evaporates, condenses, and returns as precipitation.</p>
          <p>Oceans, rivers, lakes, and the atmosphere all participate in this continuous movement of water.</p>
          <p>Sunlight provides the energy that drives evaporation from oceans and other surface waters.</p>
          <p>Condensation forms clouds, and precipitation returns water to the surface as rain or snow.</p>
        </article>
      </body>
    </html>
    """
    title, content = extract_readable_content(html, "text/html")
    assert "Water Cycle" in title
    assert "evaporates" in content
    assert "alert" not in content


def test_insufficient_research_sources(monkeypatch):
    monkeypatch.setattr(
        "agents.researcher.generate_search_queries",
        lambda topic, language: ["rain formation"],
    )
    monkeypatch.setattr(
        "agents.researcher.search_web",
        lambda queries, max_results=15, **kwargs: [
            SearchHit(title="One", url="https://example.com/one")
        ],
    )
    monkeypatch.setattr(
        "agents.researcher.fetch_and_extract_detailed",
        lambda url: (None, f"Webpage extraction failed: {url}"),
    )

    try:
        run_researcher(topic="Rain formation", language="en")
        assert False, "Expected insufficient sources error"
    except InsufficientSourcesError as exc:
        assert exc.code == "insufficient_research_sources"


def test_researcher_still_rejects_unrelated_source_content(monkeypatch):
    monkeypatch.setattr(
        "agents.researcher.generate_search_queries",
        lambda topic, language: ["how do volcanoes form and erupt"],
    )
    monkeypatch.setattr(
        "agents.researcher.search_web",
        lambda queries, max_results=15, **kwargs: [
            SearchHit(
                title="Volcano",
                url="https://en.wikipedia.org/wiki/Volcano",
                snippet="A volcano is a rupture in the crust.",
            ),
            SearchHit(
                title="USGS volcanoes",
                url="https://www.usgs.gov/faqs/how-do-volcanoes-erupt",
                snippet="Magma rises and erupts.",
            ),
            SearchHit(
                title="NPS volcanic processes",
                url="https://www.nps.gov/subjects/volcanoes/volcanic-processes.htm",
                snippet="How volcanoes form.",
            ),
            SearchHit(
                title="Pasta recipe",
                url="https://example.org/pasta",
                snippet="Boil water and add salt.",
            ),
        ],
    )
    monkeypatch.setattr(
        "agents.researcher.fetch_and_extract_detailed",
        lambda url: (
            {
                "url": url,
                "title": "Pasta recipe" if "pasta" in url else "Volcano",
                "content": (
                    "Boil water, add salt, and cook the pasta until tender. " * 20
                    if "pasta" in url
                    else "A volcano is a rupture in the crust that lets magma escape. " * 20
                ),
            },
            "",
        ),
    )

    def fake_analyze(**kwargs):
        if "pasta" in kwargs["url"]:
            return SourceAnalysis(
                relevant=False,
                reliable=True,
                title=kwargs["title"],
                findings=[],
                rejection_reason="Source content is not relevant to the topic.",
            )
        return SourceAnalysis(
            relevant=True,
            reliable=True,
            title=kwargs["title"],
            findings=["A volcano is a rupture in the crust."],
        )

    monkeypatch.setattr("agents.researcher.analyze_source", fake_analyze)
    logs: list[str] = []
    result = run_researcher(topic="how do volcanos work", language="en", log=logs.append)
    assert len(result.sources) == 3
    assert all("pasta" not in source.url for source in result.sources)
    assert any("Rejected source https://example.org/pasta" in item for item in logs)


def test_researcher_continues_after_individual_query_failure(monkeypatch):
    script = {
        "broken elves query": RuntimeError("No results found."),
        "High Elves Warhammer": [
            _hit("High Elves", "https://example.com/high-elves", "Warhammer High Elves"),
            _hit("Elves lore", "https://example.org/elves", "High Elves lore"),
            _hit("Warhammer elves", "https://example.net/warhammer", "Warhammer Fantasy elves"),
        ],
    }
    fake = FakeDDGS(script)
    monkeypatch.setattr("services.search_service.DDGS", fake)
    _allow_https(monkeypatch)
    monkeypatch.setattr(
        "agents.researcher.generate_search_queries",
        lambda topic, language: ["broken elves query", "High Elves Warhammer"],
    )
    monkeypatch.setattr(
        "agents.researcher.fetch_and_extract_detailed",
        lambda url: (
            {
                "url": url,
                "title": "High Elves",
                "content": "The High Elves of Warhammer Fantasy live in Ulthuan. " * 20,
            },
            "",
        ),
    )
    monkeypatch.setattr(
        "agents.researcher.analyze_source",
        lambda **kwargs: SourceAnalysis(
            relevant=True,
            reliable=True,
            title=kwargs["title"],
            findings=["The High Elves live in Ulthuan."],
        ),
    )
    logs: list[str] = []

    result = run_researcher(
        topic="High Elves Warhammer",
        language="en",
        log=logs.append,
    )

    assert len(result.sources) == 3
    assert any("Search query returned no results: broken elves query" in item for item in logs)
    assert any("Retrieved 3 unique search results." in item for item in logs)


def test_mediawiki_title_extraction_is_generic():
    assert mediawiki_article_title("https://en.wikipedia.org/wiki/Water_cycle") == "Water cycle"
    assert mediawiki_article_title("https://wiki.example.org/wiki/Solar_panel") == "Solar panel"
    assert (
        mediawiki_article_title("https://wiki.example.org/w/index.php?title=Rain_gauge")
        == "Rain gauge"
    )
    assert mediawiki_article_title("https://example.com/article") == ""


def test_disambiguation_pages_are_detected():
    assert is_disambiguation_page("High elf", "High elf may refer to:\nA race in several games.")
    assert is_disambiguation_page("Mercury (disambiguation)", "Short page")
    assert is_disambiguation_page("Water cycle", "The water cycle moves water through the atmosphere.") is False


def test_low_value_sources_are_identified():
    assert low_value_source_reason("https://www.youtube.com/watch?v=abc")
    assert low_value_source_reason("https://www.reddit.com/r/example/comments/1")
    assert low_value_source_reason("https://www.facebook.com/groups/1/posts/2")
    assert low_value_source_reason("https://shop.example.com/shop/item")
    assert low_value_source_reason("https://en.wikipedia.org/wiki/Water_cycle") == ""


def test_mediawiki_api_extract_is_used_for_wiki_pages(monkeypatch):
    from services import extraction_service

    extraction_service._MEDIAWIKI_API_CACHE.clear()
    html = (
        "<div class='mw-parser-output'>"
        "<p>The water cycle describes evaporation, condensation, and precipitation "
        "across oceans, rivers, lakes, and the atmosphere.</p>"
        "<p>Sunlight drives evaporation from surface waters, and condensation forms clouds "
        "that later return water as rain or snow.</p>"
        "<p>This continuous movement of water shapes climate, weather, and freshwater supplies.</p>"
        "<p>Rivers carry precipitation back toward lakes and oceans, completing the cycle that "
        "supports plants, animals, and human communities around the world.</p>"
        "</div>"
    )

    def fake_request(url, accept="text/html"):
        if "meta=siteinfo" in url:
            return {
                "status_code": 200,
                "headers": {"content-type": "application/json"},
                "body": b'{"query":{"general":{"sitename":"Example Wiki","generator":"MediaWiki 1.41"}}}',
            }
        if "action=parse" in url:
            payload = {"parse": {"title": "Water cycle", "text": html}}
            return {
                "status_code": 200,
                "headers": {"content-type": "application/json"},
                "body": __import__("json").dumps(payload).encode("utf-8"),
            }
        raise AssertionError(f"Unexpected URL {url}")

    monkeypatch.setattr("services.extraction_service.validate_research_url", lambda url: True)
    monkeypatch.setattr("services.extraction_service.https_request", fake_request)

    extracted, reason = fetch_and_extract_detailed("https://wiki.example.org/wiki/Water_cycle")
    assert reason == ""
    assert extracted is not None
    assert extracted["title"] == "Water cycle"
    assert "evaporation" in extracted["content"]
    assert extracted["url"] == "https://wiki.example.org/wiki/Water_cycle"


def test_mediawiki_json_is_rejected_when_returned_as_html(monkeypatch):
    from services import extraction_service

    extraction_service._MEDIAWIKI_API_CACHE.clear()
    monkeypatch.setattr("services.extraction_service.validate_research_url", lambda url: True)
    monkeypatch.setattr(
        "services.extraction_service.https_request",
        lambda url, accept="text/html": {
            "status_code": 200,
            "headers": {"content-type": "text/html"},
            "body": b"<html><body>Just a moment...</body></html>",
        },
    )
    extracted, reason = fetch_and_extract_detailed("https://wiki.example.org/wiki/Water_cycle")
    assert extracted is None
    assert "non-JSON" in reason or "MediaWiki" in reason or "too short" in reason or "extraction failed" in reason


def test_inaccessible_mediawiki_api_is_skipped(monkeypatch):
    from services import extraction_service

    extraction_service._MEDIAWIKI_API_CACHE.clear()

    def fake_request(url, accept="text/html"):
        return {
            "status_code": 403,
            "headers": {"content-type": "text/html"},
            "body": b"forbidden",
        }

    monkeypatch.setattr("services.extraction_service.validate_research_url", lambda url: True)
    monkeypatch.setattr("services.extraction_service.https_request", fake_request)
    extracted, reason = fetch_and_extract_detailed("https://wiki.example.org/wiki/Water_cycle")
    assert extracted is None
    assert "403" in reason or "no public MediaWiki API" in reason


def test_fetch_skips_video_sources_without_using_snippets():
    extracted, reason = fetch_and_extract_detailed("https://www.youtube.com/watch?v=abc")
    assert extracted is None
    assert "video or social media" in reason
