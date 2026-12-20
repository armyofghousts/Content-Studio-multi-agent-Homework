"""Search query failure handling, continuation, and relevance tests."""

from __future__ import annotations

from exceptions import SearchError
from models.schemas import SearchHit
from services.search_service import (
    matching_topic_terms,
    search_web,
    terms_related,
    topic_terms,
)


class FakeDDGS:
    """Stand-in for DDGS that returns scripted results per query."""

    def __init__(self, script):
        self.script = script
        self.calls: list[str] = []

    def __call__(self, *args, **kwargs):
        return self

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return None

    def text(self, query, max_results=5):
        self.calls.append(query)
        action = self.script.get(query)
        if action is None:
            raise RuntimeError(f"No results found.")
        if isinstance(action, Exception):
            raise action
        return action


def _hit(title: str, url: str, snippet: str) -> dict[str, str]:
    return {"title": title, "href": url, "body": snippet}


def _allow_https(monkeypatch) -> None:
    monkeypatch.setattr(
        "services.search_service.is_safe_public_url",
        lambda url, resolve_dns=True: str(url).startswith("https://")
        and "127.0.0.1" not in str(url),
    )


def test_search_continues_after_individual_query_exception(monkeypatch):
    script = {
        "broken elves query": RuntimeError("No results found."),
        "High Elves Warhammer": [
            _hit(
                "High Elves",
                "https://example.com/high-elves",
                "Warhammer High Elves history",
            ),
            _hit(
                "Ulthuan",
                "https://example.org/ulthuan",
                "High Elves of Warhammer Fantasy",
            ),
            _hit(
                "Asur culture",
                "https://example.net/asur",
                "Culture of the High Elves in Warhammer",
            ),
        ],
    }
    fake = FakeDDGS(script)
    monkeypatch.setattr("services.search_service.DDGS", fake)
    _allow_https(monkeypatch)
    logs: list[str] = []

    hits = search_web(
        ["broken elves query", "High Elves Warhammer"],
        max_results=15,
        topic="High Elves Warhammer",
        log=logs.append,
    )

    assert fake.calls.count("broken elves query") == 3
    assert "High Elves Warhammer" in fake.calls
    assert len(hits) == 3
    assert any("Search query returned no results: broken elves query" in item for item in logs)
    assert any("Retrying search query broken elves query" in item for item in logs)
    assert any(item.startswith("Search summary: raw=3 accepted=3") for item in logs)


def test_search_continues_after_empty_query_results(monkeypatch):
    script = {
        "empty elves query": [],
        "High Elves Warhammer": [
            _hit("High Elves", "https://example.com/high-elves", "Warhammer High Elves"),
            _hit("Elves lore", "https://example.org/elves", "High Elves lore"),
            _hit("Warhammer elves", "https://example.net/warhammer", "Warhammer Fantasy elves"),
        ],
    }
    fake = FakeDDGS(script)
    monkeypatch.setattr("services.search_service.DDGS", fake)
    _allow_https(monkeypatch)
    logs: list[str] = []

    hits = search_web(
        ["empty elves query", "High Elves Warhammer"],
        topic="High Elves Warhammer",
        log=logs.append,
    )

    assert fake.calls.count("empty elves query") == 3
    assert "High Elves Warhammer" in fake.calls
    assert len(hits) == 3
    assert any("Search query returned no results: empty elves query" in item for item in logs)


def test_search_query_exception_is_logged_separately_from_empty_results(monkeypatch):
    script = {
        "timeout elves query": TimeoutError("search backend timed out"),
        "High Elves Warhammer": [
            _hit("High Elves", "https://example.com/high-elves", "Warhammer High Elves"),
            _hit("Elves lore", "https://example.org/elves", "High Elves lore"),
            _hit("Warhammer elves", "https://example.net/warhammer", "Warhammer Fantasy elves"),
        ],
    }
    fake = FakeDDGS(script)
    monkeypatch.setattr("services.search_service.DDGS", fake)
    _allow_https(monkeypatch)
    logs: list[str] = []

    hits = search_web(
        ["timeout elves query", "High Elves Warhammer"],
        topic="High Elves Warhammer",
        log=logs.append,
    )

    assert len(hits) == 3
    assert any(
        "Search query failed: timeout elves query: search backend timed out" in item
        for item in logs
    )


def test_fallback_queries_run_when_planned_queries_fail(monkeypatch):
    script = {
        "Official lore on High Elves from Games Workshop": RuntimeError("No results found."),
        "High Elves Warhammer Fantasy": [
            _hit("High Elves", "https://example.com/high-elves", "Warhammer High Elves"),
            _hit("Elves lore", "https://example.org/elves", "High Elves lore"),
            _hit("Warhammer elves", "https://example.net/warhammer", "Warhammer Fantasy elves"),
        ],
    }
    fake = FakeDDGS(script)
    monkeypatch.setattr("services.search_service.DDGS", fake)
    _allow_https(monkeypatch)
    logs: list[str] = []

    hits = search_web(
        ["Official lore on High Elves from Games Workshop"],
        topic="High Elves Warhammer Fantasy",
        log=logs.append,
    )

    assert fake.calls.count("Official lore on High Elves from Games Workshop") == 3
    assert "High Elves Warhammer Fantasy" in fake.calls
    assert len(hits) == 3
    assert any("Using simpler fallback search queries." in item for item in logs)


def test_unrelated_and_unsafe_results_are_rejected_with_reasons(monkeypatch):
    script = {
        "High Elves Warhammer": [
            _hit("High Elves", "https://example.com/high-elves", "Warhammer High Elves"),
            _hit("Pasta recipe", "https://example.org/pasta", "Boil water and add salt"),
            _hit("Local admin", "https://127.0.0.1/admin", "High Elves Warhammer"),
            _hit("High Elves", "https://example.com/high-elves", "duplicate elves page"),
            _hit("Elves lore", "https://example.net/elves", "High Elves culture"),
        ]
    }
    fake = FakeDDGS(script)
    monkeypatch.setattr("services.search_service.DDGS", fake)
    _allow_https(monkeypatch)
    logs: list[str] = []

    hits = search_web(
        ["High Elves Warhammer"],
        topic="High Elves Warhammer",
        log=logs.append,
    )

    urls = [hit.url for hit in hits]
    assert set(urls[:2]) == {"https://example.com/high-elves", "https://example.net/elves"}
    assert urls[-1] == "https://example.org/pasta"
    assert any("Candidate https://example.org/pasta matching terms: none" in item for item in logs)
    assert any("source validation failed" in item for item in logs)
    assert any("duplicate URL" in item for item in logs)
    assert any("Search summary: raw=5 accepted=3 rejected=1 duplicates=1." in item for item in logs)


def test_fallback_queries_respect_total_query_limit(monkeypatch):
    script = {
        "High Elves history Warhammer Fantasy": [
            _hit("High Elves", "https://example.com/high-elves", "Warhammer High Elves"),
        ],
        "Warhammer Fantasy High Elf culture": RuntimeError("No results found."),
        "High Elves mythology Warhammer": RuntimeError("No results found."),
        "High Elves Warhammer Fantasy": [
            _hit("Elves lore", "https://example.org/elves", "High Elves lore"),
            _hit("Warhammer elves", "https://example.net/warhammer", "Warhammer Fantasy elves"),
        ],
    }
    fake = FakeDDGS(script)
    monkeypatch.setattr("services.search_service.DDGS", fake)
    _allow_https(monkeypatch)

    hits = search_web(
        [
            "High Elves history Warhammer Fantasy",
            "Warhammer Fantasy High Elf culture",
            "High Elves mythology Warhammer",
        ],
        topic="High Elves Warhammer Fantasy",
    )

    assert fake.calls[0] == "High Elves history Warhammer Fantasy"
    assert set(fake.calls) == {
        "High Elves history Warhammer Fantasy",
        "Warhammer Fantasy High Elf culture",
        "High Elves mythology Warhammer",
    }
    assert "High Elves Warhammer Fantasy" not in fake.calls
    assert len(hits) == 1


def test_video_social_and_shop_results_are_rejected(monkeypatch):
    script = {
        "High Elves Warhammer": [
            _hit("High Elves", "https://example.com/high-elves", "Warhammer High Elves"),
            _hit("Video", "https://www.youtube.com/watch?v=abc", "Warhammer High Elves"),
            _hit("Thread", "https://www.reddit.com/r/WarhammerFantasy/comments/1/elves", "High Elves"),
            _hit("Shop", "https://www.warhammer.com/en-WW/shop/high-elf-realms", "High Elves Warhammer"),
            _hit("Elves lore", "https://example.org/elves", "High Elves lore"),
            _hit("Warhammer elves", "https://example.net/warhammer", "Warhammer Fantasy elves"),
        ]
    }
    fake = FakeDDGS(script)
    monkeypatch.setattr("services.search_service.DDGS", fake)
    _allow_https(monkeypatch)
    logs: list[str] = []

    hits = search_web(
        ["High Elves Warhammer"],
        topic="High Elves Warhammer",
        log=logs.append,
    )

    urls = {hit.url for hit in hits}
    assert urls == {
        "https://example.com/high-elves",
        "https://example.org/elves",
        "https://example.net/warhammer",
    }
    assert any("video or social media pages" in item for item in logs)
    assert any("product listings" in item for item in logs)


def test_search_error_when_every_query_fails(monkeypatch):
    fake = FakeDDGS({})
    monkeypatch.setattr("services.search_service.DDGS", fake)
    _allow_https(monkeypatch)

    try:
        search_web(
            ["missing elves one", "missing elves two"],
            topic="High Elves Warhammer",
        )
        assert False, "Expected search failure"
    except SearchError as exc:
        assert exc.code == "web_search_failure"
        assert "No results found" in exc.message


def test_related_word_forms_match_without_exact_spelling():
    assert terms_related("volcanos", "volcano")
    assert terms_related("volcanos", "volcanoes")
    assert terms_related("volcanoes", "volcanic")
    assert terms_related("volcanoes", "volcanism")
    assert terms_related("eruption", "eruptions")
    assert not terms_related("volcanoes", "pasta")
    hit = SearchHit(
        title="Volcanism",
        url="https://en.wikipedia.org/wiki/Volcanism",
        snippet="Volcanism is the phenomenon of eruption of molten rock.",
    )
    matched = matching_topic_terms(hit, topic_terms("how do volcanos work"))
    assert "volcanos" in matched


def test_misspelled_topic_keeps_previously_rejected_volcano_results(monkeypatch):
    volcano_hits = [
        _hit("Volcano", "https://en.wikipedia.org/wiki/Volcano", "A volcano is a rupture in the crust."),
        _hit("How do volcanoes erupt?", "https://www.usgs.gov/faqs/how-do-volcanoes-erupt", "Magma rises and erupts."),
        _hit("What causes a volcano to erupt", "https://www.britannica.com/story/what-causes-a-volcano-to-erupt", "Pressure builds in magma."),
        _hit("How volcanoes form", "https://volcanodb.com/how-volcanoes-form", "Volcanoes form at plate boundaries."),
        _hit("How volcanoes form", "https://www.bgs.ac.uk/discovering-geology/earth-hazards/volcanoes/how-volcanoes-form-2/", "Plate tectonics and hotspots."),
        _hit("Volcanoes", "https://www.bbc.co.uk/bitesize/articles/zkwng2p", "How volcanoes work and erupt."),
        _hit("How do volcanoes erupt?", "https://davidson.org.il/read-experience/en/askexpert-en/how-do-volcanoes-erupt/", "Gas pressure drives eruptions."),
        _hit("Volcanic eruption", "https://en.wikipedia.org/wiki/Volcanic_eruption", "A volcanic eruption occurs when material is expelled."),
        _hit("Volcanic eruption", "https://volcanodb.com/volcanic-eruption", "Types of volcanic eruptions."),
        _hit("Volcanic eruption", "https://www.britannica.com/science/volcanic-eruption", "Volcanic eruption science."),
        _hit("Volcanic Processes", "https://www.nps.gov/subjects/volcanoes/volcanic-processes.htm", "How volcanoes form and change."),
        _hit("Volcanic Eruptions", "https://www.nps.gov/subjects/volcanoes/volcanic-eruptions.htm", "Why volcanoes erupt."),
        _hit("Volcanism", "https://en.wikipedia.org/wiki/Volcanism", "Volcanism includes eruptions and magma movement."),
        _hit("Pasta recipe", "https://example.org/pasta", "Boil water and add salt."),
        _hit("Local admin", "https://127.0.0.1/admin", "volcano notes"),
        _hit("Paper", "https://example.com/volcano-notes.pdf", "Volcano PDF notes."),
    ]
    script = {
        "how do volcanoes form and erupt": volcano_hits[:7],
        "volcano eruption process explained": volcano_hits[7:12],
        "mechanism of volcanic activity": volcano_hits[12:],
    }
    fake = FakeDDGS(script)
    monkeypatch.setattr("services.search_service.DDGS", fake)
    monkeypatch.setattr(
        "services.search_service.is_safe_public_url",
        lambda url, resolve_dns=True: str(url).startswith("https://")
        and "127.0.0.1" not in str(url)
        and not str(url).lower().endswith(".pdf"),
    )
    logs: list[str] = []

    hits = search_web(
        [
            "how do volcanoes form and erupt",
            "volcano eruption process explained",
            "mechanism of volcanic activity",
        ],
        topic="how do volcanos work",
        log=logs.append,
    )

    urls = {hit.url for hit in hits}
    assert "https://en.wikipedia.org/wiki/Volcano" in urls
    assert "https://www.usgs.gov/faqs/how-do-volcanoes-erupt" in urls
    assert "https://www.bgs.ac.uk/discovering-geology/earth-hazards/volcanoes/how-volcanoes-form-2/" in urls
    assert "https://www.nps.gov/subjects/volcanoes/volcanic-processes.htm" in urls
    assert "https://en.wikipedia.org/wiki/Volcanism" in urls
    assert "https://example.org/pasta" in urls
    assert hits[-1].url == "https://example.org/pasta"
    assert "https://127.0.0.1/admin" not in urls
    assert "https://example.com/volcano-notes.pdf" not in urls
    assert any(item.startswith("Extracted topic terms:") and "volcanos" in item for item in logs)
    assert any("wiki/Volcano matching terms:" in item and "volcanos" in item for item in logs)
    assert any("Candidate https://example.org/pasta matching terms: none" in item for item in logs)
    assert any("source validation failed" in item for item in logs)
    assert len(hits) <= 15


def test_failed_query_retries_then_succeeds(monkeypatch):
    class FlakyDDGS(FakeDDGS):
        def text(self, query, max_results=5):
            self.calls.append(query)
            if self.calls.count(query) < 3:
                raise RuntimeError("No results found.")
            return self.script[query]

    script = {
        "High Elves Warhammer": [
            _hit("High Elves", "https://example.com/high-elves", "Warhammer High Elves"),
            _hit("Elves lore", "https://example.org/elves", "High Elves lore"),
            _hit("Warhammer elves", "https://example.net/warhammer", "Warhammer Fantasy elves"),
        ]
    }
    fake = FlakyDDGS(script)
    monkeypatch.setattr("services.search_service.DDGS", fake)
    _allow_https(monkeypatch)
    logs: list[str] = []

    hits = search_web(["High Elves Warhammer"], topic="High Elves Warhammer", log=logs.append)

    assert fake.calls == ["High Elves Warhammer"] * 3
    assert len(hits) == 3
    assert any("Retrying search query High Elves Warhammer (attempt 2/3) after 2s." in item for item in logs)
    assert any("Retrying search query High Elves Warhammer (attempt 3/3) after 5s." in item for item in logs)
    assert any("Search query returned 3 raw result(s): High Elves Warhammer" in item for item in logs)


def test_successful_results_are_cached_and_revalidated(monkeypatch, tmp_path):
    script = {
        "High Elves Warhammer": [
            _hit("High Elves", "https://example.com/high-elves", "Warhammer High Elves"),
            _hit("Local admin", "https://127.0.0.1/admin", "High Elves Warhammer"),
            _hit("Elves lore", "https://example.org/elves", "High Elves lore"),
        ]
    }
    fake = FakeDDGS(script)
    monkeypatch.setattr("services.search_service.DDGS", fake)
    _allow_https(monkeypatch)
    logs: list[str] = []

    first = search_web(["High Elves Warhammer"], topic="High Elves Warhammer", log=logs.append)
    second_logs: list[str] = []
    second = search_web(["High Elves Warhammer"], topic="High Elves Warhammer", log=second_logs.append)

    assert fake.calls == ["High Elves Warhammer"]
    assert {hit.url for hit in first} == {"https://example.com/high-elves", "https://example.org/elves"}
    assert {hit.url for hit in second} == {"https://example.com/high-elves", "https://example.org/elves"}
    assert any("Search cache hit: High Elves Warhammer" in item for item in second_logs)
    assert any("source validation failed" in item for item in second_logs)


def test_empty_and_failed_searches_are_not_cached(monkeypatch):
    fake = FakeDDGS({})
    monkeypatch.setattr("services.search_service.DDGS", fake)
    _allow_https(monkeypatch)

    try:
        search_web(["missing elves one"], topic="High Elves Warhammer")
    except SearchError:
        pass

    from services.search_service import SEARCH_CACHE_DIR, load_cached_search_results

    assert load_cached_search_results("missing elves one") is None
    assert not SEARCH_CACHE_DIR.exists() or not any(SEARCH_CACHE_DIR.glob("*.json"))


def test_expired_cache_is_ignored(monkeypatch):
    import json
    import time

    from services.search_service import SEARCH_CACHE_DIR, save_cached_search_results

    save_cached_search_results(
        "High Elves Warhammer",
        [_hit("High Elves", "https://example.com/high-elves", "Warhammer High Elves")],
    )
    cache_file = next(SEARCH_CACHE_DIR.glob("*.json"))
    payload = json.loads(cache_file.read_text(encoding="utf-8"))
    payload["cached_at"] = time.time() - (25 * 60 * 60)
    cache_file.write_text(json.dumps(payload), encoding="utf-8")

    script = {
        "High Elves Warhammer": [
            _hit("Elves lore", "https://example.org/elves", "High Elves lore"),
        ]
    }
    fake = FakeDDGS(script)
    monkeypatch.setattr("services.search_service.DDGS", fake)
    _allow_https(monkeypatch)

    hits = search_web(["High Elves Warhammer"], topic="High Elves Warhammer")
    assert fake.calls == ["High Elves Warhammer"]
    assert hits[0].url == "https://example.org/elves"


def test_cancellation_during_retry_delay(monkeypatch):
    fake = FakeDDGS({})
    monkeypatch.setattr("services.search_service.DDGS", fake)
    _allow_https(monkeypatch)
    checks = {"count": 0}

    def should_cancel():
        checks["count"] += 1
        return checks["count"] > 3

    from exceptions import GenerationCancelledError

    try:
        search_web(
            ["missing elves one"],
            topic="High Elves Warhammer",
            should_cancel=should_cancel,
        )
        assert False, "Expected cancellation"
    except GenerationCancelledError:
        pass
    assert fake.calls == ["missing elves one"]


def test_generate_search_queries_starts_with_original_topic(monkeypatch):
    from agents.researcher import generate_search_queries
    from models.schemas import SearchQueryPlan

    monkeypatch.setattr(
        "agents.researcher.invoke_structured",
        lambda **kwargs: SearchQueryPlan(
            queries=["solar panel photovoltaic process", "how solar panels generate electricity"]
        ),
    )
    queries = generate_search_queries("How solar panels work", "en")
    assert queries[0] == "How solar panels work"
    assert queries[1:] == [
        "solar panel photovoltaic process",
        "how solar panels generate electricity",
    ]
    assert len(queries) == 3
    assert len(set(item.lower() for item in queries)) == 3
