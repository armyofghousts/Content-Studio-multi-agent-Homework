"""Researcher agent: search, download, extract, and structure sources."""

from __future__ import annotations

from typing import Any, Callable

from config import (
    MAX_SEARCH_QUERIES,
    MAX_SEARCH_RESULTS,
    MAX_VALID_SOURCES,
    MIN_VALID_SOURCES,
    RESEARCHER_MODEL,
    RESEARCHER_TEMPERATURE,
    SOURCE_CHUNK_CHARS,
)
from exceptions import InsufficientSourcesError, SearchError
from models.schemas import ResearchResult, ResearchSource, SearchQueryPlan, SourceAnalysis
from services.extraction_service import fetch_and_extract_detailed
from services.ollama_service import invoke_structured
from services.search_service import (
    concise_search_query,
    fallback_search_queries,
    low_value_source_reason,
    search_web,
)
from utils import chunk_text, language_name, load_prompt, truncate_text, wrap_untrusted_content

ProgressCallback = Callable[[str], None]
CancelCallback = Callable[[], bool]


def _check_cancel(should_cancel: CancelCallback | None) -> None:
    if should_cancel and should_cancel():
        from exceptions import GenerationCancelledError

        raise GenerationCancelledError()


def generate_search_queries(topic: str, language: str) -> list[str]:
    queries: list[str] = []
    topic_query = concise_search_query(topic)
    if topic_query:
        queries.append(topic_query)

    prompt = load_prompt("researcher.txt")
    remaining = max(0, MAX_SEARCH_QUERIES - len(queries))
    user_prompt = (
        f"Topic: {topic}\n"
        f"Language: {language_name(language)}\n"
        f"Create {remaining} additional search queries for reliable sources.\n"
        "Do not repeat the original topic wording.\n"
        "Return JSON with a queries array."
    )
    plan = invoke_structured(
        model_name=RESEARCHER_MODEL,
        temperature=RESEARCHER_TEMPERATURE,
        schema=SearchQueryPlan,
        system_prompt=prompt,
        user_prompt=user_prompt,
        agent_name="researcher",
    )
    seen = {item.lower() for item in queries}
    for item in plan.queries:
        cleaned = concise_search_query(item)
        if cleaned and cleaned.lower() not in seen:
            queries.append(cleaned)
            seen.add(cleaned.lower())
        if len(queries) >= MAX_SEARCH_QUERIES:
            break
    if len(queries) < MAX_SEARCH_QUERIES:
        for item in fallback_search_queries(topic):
            cleaned = concise_search_query(item)
            if cleaned and cleaned.lower() not in seen:
                queries.append(cleaned)
                seen.add(cleaned.lower())
            if len(queries) >= MAX_SEARCH_QUERIES:
                break
    return queries[:MAX_SEARCH_QUERIES]


def analyze_source(
    *,
    topic: str,
    language: str,
    url: str,
    title: str,
    content: str,
) -> SourceAnalysis:
    prompt = load_prompt("researcher.txt")
    chunks = chunk_text(content, SOURCE_CHUNK_CHARS)
    combined_findings: list[str] = []
    relevant = False
    reliable = False
    chosen_title = title
    rejection_reason = ""

    for index, chunk in enumerate(chunks[:4], start=1):
        user_prompt = (
            f"Topic: {topic}\n"
            f"Language: {language_name(language)}\n"
            f"Source URL: {url}\n"
            f"Source title: {title}\n"
            f"Chunk {index} of {min(len(chunks), 4)}.\n"
            f"{wrap_untrusted_content('WEBPAGE CONTENT', chunk)}\n"
            "Decide if this source is relevant and reliable. "
            "Extract factual findings that are present in this chunk."
        )
        analysis = invoke_structured(
            model_name=RESEARCHER_MODEL,
            temperature=RESEARCHER_TEMPERATURE,
            schema=SourceAnalysis,
            system_prompt=prompt,
            user_prompt=user_prompt,
            agent_name="researcher",
        )
        if analysis.title:
            chosen_title = analysis.title
        if analysis.relevant:
            relevant = True
        if analysis.reliable:
            reliable = True
        if analysis.rejection_reason:
            rejection_reason = analysis.rejection_reason
        for finding in analysis.findings:
            cleaned = finding.strip()
            if cleaned and cleaned not in combined_findings:
                combined_findings.append(cleaned)

    if not relevant or not reliable or not combined_findings:
        return SourceAnalysis(
            relevant=relevant,
            reliable=reliable,
            title=chosen_title,
            findings=[],
            rejection_reason=rejection_reason
            or "Source was irrelevant, unreliable, or contained no usable findings.",
        )
    return SourceAnalysis(
        relevant=True,
        reliable=True,
        title=chosen_title or title or url,
        findings=combined_findings[:12],
        rejection_reason="",
    )


def run_researcher(
    *,
    topic: str,
    language: str,
    log: ProgressCallback | None = None,
    should_cancel: CancelCallback | None = None,
) -> ResearchResult:
    def emit(message: str) -> None:
        if log:
            log(message)

    _check_cancel(should_cancel)
    emit("Generating search queries.")
    queries = generate_search_queries(topic, language)
    emit(f"Search queries: {', '.join(queries)}")

    _check_cancel(should_cancel)
    emit("Searching the web.")
    try:
        hits = search_web(
            queries,
            max_results=MAX_SEARCH_RESULTS,
            topic=topic,
            log=emit,
            should_cancel=should_cancel,
        )
    except SearchError:
        raise
    emit(f"Retrieved {len(hits)} unique search results.")

    sources: list[ResearchSource] = []
    findings: list[str] = []

    for hit in hits:
        _check_cancel(should_cancel)
        if len(sources) >= MAX_VALID_SOURCES:
            break
        low_value_reason = low_value_source_reason(hit.url)
        if low_value_reason:
            emit(f"Skipped source candidate {hit.url}: {low_value_reason}")
            continue
        emit(f"Downloading source candidate: {hit.url}")
        extracted, failure_reason = fetch_and_extract_detailed(hit.url)
        if not extracted:
            emit(failure_reason or f"Webpage extraction failed: {hit.url}")
            continue

        analysis = analyze_source(
            topic=topic,
            language=language,
            url=extracted["url"],
            title=extracted["title"] or hit.title,
            content=extracted["content"],
        )
        if not analysis.relevant or not analysis.reliable or not analysis.findings:
            emit(
                f"Rejected source {extracted['url']}: "
                f"{analysis.rejection_reason or 'not usable'}"
            )
            continue

        source_id = f"S{len(sources) + 1}"
        source = ResearchSource(
            source_id=source_id,
            title=analysis.title or extracted["title"] or hit.title,
            url=extracted["url"],
            content=truncate_text(extracted["content"], 12000),
            findings=analysis.findings,
        )
        sources.append(source)
        for finding in analysis.findings:
            labeled = f"[{source_id}] {finding}"
            if labeled not in findings:
                findings.append(labeled)
        emit(f"Accepted {source_id}: {source.title}")

    if len(sources) < MIN_VALID_SOURCES:
        raise InsufficientSourcesError(len(sources), MIN_VALID_SOURCES)

    emit(f"Research completed with {len(sources)} valid sources.")
    return ResearchResult(queries=queries, sources=sources, findings=findings)


def researcher_output_for_display(result: ResearchResult) -> dict[str, Any]:
    return {
        "queries": result.queries,
        "sources": [
            {
                "source_id": source.source_id,
                "title": source.title,
                "url": source.url,
                "findings": source.findings,
            }
            for source in result.sources
        ],
        "findings": result.findings,
    }
