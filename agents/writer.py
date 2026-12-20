"""Writer agent: generate and revise the article section by section."""

from __future__ import annotations

from typing import Any, Callable

from config import WORD_COUNT_TOLERANCE, WRITER_MODEL, WRITER_TEMPERATURE
from agents.fact_checker import format_section_feedback, resolve_verification_sections
from agents.outliner import allocate_word_targets, normalize_outline
from exceptions import WriterError
from models.schemas import ArticleOutline, GeneratedSection, WriterSectionOutput
from services.ollama_service import invoke_structured
from utils import (
    assemble_markdown,
    audience_label,
    body_word_count_in_range,
    count_article_body_words,
    count_words,
    extract_citation_ids,
    language_name,
    load_prompt,
    reduce_repeated_citations,
    truncate_text,
    word_count_bounds,
    wrap_untrusted_content,
)

CancelCallback = Callable[[], bool]
ProgressCallback = Callable[[str], None]
MAX_LENGTH_CORRECTIONS = 2


def _source_context(sources: list[dict[str, Any]], source_ids: list[str]) -> str:
    selected = [
        source for source in sources if source.get("source_id") in set(source_ids)
    ]
    if not selected:
        selected = sources
    blocks = []
    for source in selected:
        blocks.append(
            f"{source.get('source_id')}: {source.get('title')} ({source.get('url')})\n"
            f"Findings: {'; '.join(source.get('findings') or [])}\n"
            f"Excerpt:\n{truncate_text(source.get('content') or '', 1800)}"
        )
    return "\n\n".join(blocks)


def count_section_words(markdown: str) -> int:
    lines = [
        line
        for line in (markdown or "").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    return count_words(" ".join(lines))


def section_word_bounds(target_word_count: int) -> tuple[int, int]:
    minimum = max(40, int(target_word_count * 0.75))
    maximum = max(minimum, int(target_word_count * 1.35))
    return minimum, maximum


def generated_sections_from_markdown(
    markdown: str,
    outline: ArticleOutline,
    fallback_sections: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    parsed = resolve_verification_sections(
        markdown,
        outline=outline,
        generated_sections=fallback_sections,
    )
    fallback = {
        item.get("section_id"): item for item in (fallback_sections or []) if item.get("section_id")
    }
    sections: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in parsed:
        body_lines = item.text.splitlines()
        if body_lines and body_lines[0].lstrip("# ").strip().lower() == item.heading.lower():
            body = "\n".join(body_lines[1:]).strip()
        else:
            body = item.text
        sections.append(
            {
                "section_id": item.section_id,
                "heading": item.heading,
                "markdown": body,
            }
        )
        seen.add(item.section_id)
    for section in outline.all_sections():
        if section.section_id not in seen and section.section_id in fallback:
            sections.append(fallback[section.section_id])
    return sections


def write_section(
    *,
    topic: str,
    language: str,
    audience: str,
    style: str,
    outline: ArticleOutline,
    section_id: str,
    sources: list[dict[str, Any]],
    previous_sections: list[GeneratedSection],
    revision_feedback: str = "",
    existing_markdown: str = "",
    length_correction: bool = False,
) -> GeneratedSection:
    section = next(
        item for item in outline.all_sections() if item.section_id == section_id
    )
    previous_text = "\n\n".join(
        f"{item.heading}:\n{truncate_text(item.markdown, 700)}"
        for item in previous_sections
    )
    minimum, maximum = section_word_bounds(section.target_word_count)
    prompt = load_prompt("writer.txt")
    user_prompt = (
        f"Topic: {topic}\n"
        f"Article title: {outline.title}\n"
        f"Language: {language_name(language)}\n"
        f"Audience: {audience_label(audience)}\n"
        f"Writing style: {style}\n"
        f"Section ID: {section.section_id}\n"
        f"Section heading: {section.heading}\n"
        f"Section purpose: {section.purpose}\n"
        f"Target word count: {section.target_word_count}\n"
        f"Acceptable section word count: {minimum} to {maximum}\n"
        f"Planned claims: {'; '.join(section.planned_claims)}\n"
        f"Allowed source IDs: {', '.join(section.source_ids)}\n\n"
        f"{wrap_untrusted_content('RESEARCH EVIDENCE', _source_context(sources, section.source_ids))}\n\n"
        f"Previously written sections:\n{previous_text or 'None yet.'}\n\n"
        f"Write approximately {section.target_word_count} words for this section.\n"
    )
    if revision_feedback:
        user_prompt += (
            "This is a revision. Correct or remove only the failed claims listed below. "
            "Keep already verified sentences unchanged. "
            "If a claim cannot be corrected from the supplied evidence, remove it. "
            "Do not add new unsupported claims.\n"
            f"Revision feedback:\n{revision_feedback}\n\n"
            f"Current section text:\n{existing_markdown}\n\n"
        )
    if length_correction:
        current_words = count_section_words(existing_markdown)
        user_prompt += (
            "This is a length correction. "
            f"The current section is {current_words} words and must be between "
            f"{minimum} and {maximum} words, close to the target of "
            f"{section.target_word_count} words. "
            "Use only the supplied research evidence. "
            "Preserve required citations. Do not add unsupported facts.\n"
            f"Current section text:\n{existing_markdown}\n\n"
        )
    user_prompt += "Write only this section in Markdown. Cite facts with [S#] identifiers."

    output = invoke_structured(
        model_name=WRITER_MODEL,
        temperature=WRITER_TEMPERATURE,
        schema=WriterSectionOutput,
        system_prompt=prompt,
        user_prompt=user_prompt,
        agent_name="writer",
    )
    markdown = output.markdown.strip()
    if existing_markdown and extract_citation_ids(existing_markdown) and not extract_citation_ids(markdown):
        raise WriterError("The Writer removed required source citations.")
    return GeneratedSection(
        section_id=section.section_id,
        heading=section.heading,
        markdown=markdown,
    )


def _ensure_section_length(
    *,
    topic: str,
    language: str,
    audience: str,
    style: str,
    outline: ArticleOutline,
    section,
    sources: list[dict[str, Any]],
    previous_sections: list[GeneratedSection],
    written: GeneratedSection,
    revision_feedback: str,
    log: ProgressCallback | None,
) -> GeneratedSection:
    minimum, maximum = section_word_bounds(section.target_word_count)
    current = written
    for attempt in range(MAX_LENGTH_CORRECTIONS + 1):
        words = count_section_words(current.markdown)
        if minimum <= words <= maximum:
            return current
        if attempt == MAX_LENGTH_CORRECTIONS:
            break
        if log:
            log(
                f"Section {section.section_id} is {words} words; "
                f"target is {section.target_word_count}. Correcting length."
            )
        current = write_section(
            topic=topic,
            language=language,
            audience=audience,
            style=style,
            outline=outline,
            section_id=section.section_id,
            sources=sources,
            previous_sections=previous_sections,
            revision_feedback=revision_feedback,
            existing_markdown=current.markdown,
            length_correction=True,
        )
    words = count_section_words(current.markdown)
    raise WriterError(
        f"Section {section.section_id} is {words} words; "
        f"the allowed range is {minimum}-{maximum} words."
    )


def run_writer(
    *,
    topic: str,
    language: str,
    audience: str,
    style: str,
    outline_data: dict[str, Any],
    sources: list[dict[str, Any]],
    existing_sections: list[dict[str, Any]] | None = None,
    sections_to_revise: list[str] | None = None,
    revision_feedback: str = "",
    revision_items: list[dict[str, Any]] | None = None,
    latest_article: str = "",
    target_word_count: int | None = None,
    log: ProgressCallback | None = None,
    should_cancel: CancelCallback | None = None,
) -> tuple[list[GeneratedSection], str]:
    outline = allocate_word_targets(
        normalize_outline(ArticleOutline.model_validate(outline_data)),
        target_word_count or ArticleOutline.model_validate(outline_data).total_word_count,
    )
    if latest_article:
        existing_sections = generated_sections_from_markdown(
            latest_article,
            outline,
            existing_sections,
        )
    existing_map = {
        item["section_id"]: GeneratedSection.model_validate(item)
        for item in (existing_sections or [])
    }
    revise_ids = set(sections_to_revise or [])
    generated: list[GeneratedSection] = []
    seen_ids: set[str] = set()

    for section in outline.all_sections():
        if section.section_id in seen_ids:
            continue
        seen_ids.add(section.section_id)
        if should_cancel and should_cancel():
            from exceptions import GenerationCancelledError

            raise GenerationCancelledError()
        if existing_map and section.section_id not in revise_ids:
            if section.section_id in existing_map:
                generated.append(existing_map[section.section_id])
                continue
        if log:
            action = "Revising" if existing_map else "Writing"
            log(f"{action} section: {section.heading}")
        section_feedback = ""
        if existing_map:
            section_feedback = format_section_feedback(
                section.section_id, revision_items or []
            ) or revision_feedback
        written = write_section(
            topic=topic,
            language=language,
            audience=audience,
            style=style,
            outline=outline,
            section_id=section.section_id,
            sources=sources,
            previous_sections=generated,
            revision_feedback=section_feedback,
            existing_markdown=(
                existing_map[section.section_id].markdown
                if section.section_id in existing_map
                else ""
            ),
        )
        written = _ensure_section_length(
            topic=topic,
            language=language,
            audience=audience,
            style=style,
            outline=outline,
            section=section,
            sources=sources,
            previous_sections=generated,
            written=written,
            revision_feedback=section_feedback,
            log=log,
        )
        if log:
            log(
                f"Section {section.section_id} word count: "
                f"{count_section_words(written.markdown)}"
            )
        generated.append(written)

    draft = assemble_markdown(outline.title, [item.model_dump() for item in generated])
    draft = reduce_repeated_citations(draft)
    article_target = target_word_count or outline.total_word_count
    body_words = count_article_body_words(draft)
    if log:
        log(f"Writer draft body word count: {body_words}")
    if not body_word_count_in_range(draft, article_target):
        minimum, maximum = word_count_bounds(article_target, WORD_COUNT_TOLERANCE)
        raise WriterError(
            f"Writer draft body is {body_words} words; the allowed range is "
            f"{minimum}-{maximum} words."
        )
    if "[S" not in draft:
        raise WriterError("The Writer draft is missing required source citations.")
    return generated, draft
