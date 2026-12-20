"""Outliner agent: create a structured article plan from research."""

from __future__ import annotations

from typing import Any

from config import OUTLINER_MODEL, OUTLINER_TEMPERATURE
from models.schemas import ArticleOutline, OutlineSection
from services.ollama_service import invoke_structured
from utils import audience_label, language_name, load_prompt, wrap_untrusted_content


def _slug_id(value: str, fallback: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "-" for ch in (value or "").strip())
    cleaned = "-".join(part for part in cleaned.split("-") if part)
    return cleaned[:40] or fallback


def _unique_id(candidate: str, used: set[str]) -> str:
    base = candidate or "section"
    unique = base
    index = 2
    while unique in used:
        unique = f"{base}-{index}"
        index += 1
    used.add(unique)
    return unique


def normalize_outline(outline: ArticleOutline) -> ArticleOutline:
    """Ensure stable unique section IDs and headings before writing."""
    used_ids: set[str] = set()
    used_headings: set[str] = set()

    def prepare(section: OutlineSection, fallback_id: str) -> OutlineSection:
        heading = " ".join((section.heading or "").split()) or fallback_id
        heading_key = heading.lower()
        if heading_key in used_headings:
            heading = f"{heading} ({fallback_id})"
            heading_key = heading.lower()
        used_headings.add(heading_key)
        section_id = _unique_id(
            _slug_id(section.section_id, fallback_id) or fallback_id,
            used_ids,
        )
        return section.model_copy(update={"section_id": section_id, "heading": heading})

    introduction = prepare(outline.introduction, "introduction")
    conclusion_heading = " ".join((outline.conclusion.heading or "").split()).lower()
    conclusion_id = _slug_id(outline.conclusion.section_id, "conclusion")
    main_sections: list[OutlineSection] = []
    for index, section in enumerate(outline.sections, start=1):
        heading_key = " ".join((section.heading or "").split()).lower()
        section_id = _slug_id(section.section_id, f"section-{index}")
        duplicates_conclusion = heading_key == conclusion_heading or section_id == conclusion_id
        if duplicates_conclusion:
            continue
        main_sections.append(section)
    if len(main_sections) < 2:
        main_sections = list(outline.sections)
    prepared_sections = [
        prepare(section, f"section-{index}")
        for index, section in enumerate(main_sections, start=1)
    ]
    conclusion = prepare(outline.conclusion, "conclusion")
    return outline.model_copy(
        update={
            "introduction": introduction,
            "sections": prepared_sections,
            "conclusion": conclusion,
        }
    )


def allocate_word_targets(outline: ArticleOutline, target_word_count: int) -> ArticleOutline:
    """Scale section targets so they are realistic and sum to the selected length."""
    sections = outline.all_sections()
    if not sections:
        return outline
    minimum = 40
    raw = [max(minimum, int(section.target_word_count or minimum)) for section in sections]
    raw_total = sum(raw) or len(sections) * minimum
    scaled = [max(minimum, round(target_word_count * value / raw_total)) for value in raw]
    drift = target_word_count - sum(scaled)
    index = max(range(len(scaled)), key=lambda item: scaled[item])
    scaled[index] = max(minimum, scaled[index] + drift)
    # If the adjustment broke the minimum, repair from the largest section.
    while sum(scaled) != target_word_count:
        current = sum(scaled)
        if current < target_word_count:
            scaled[index] += 1
        elif scaled[index] > minimum:
            scaled[index] -= 1
        else:
            break
    updated = []
    for section, words in zip(sections, scaled):
        updated.append(section.model_copy(update={"target_word_count": words}))
    return outline.model_copy(
        update={
            "introduction": updated[0],
            "sections": updated[1:-1],
            "conclusion": updated[-1],
            "total_word_count": target_word_count,
        }
    )


def run_outliner(
    *,
    topic: str,
    language: str,
    word_count: int,
    audience: str,
    style: str,
    sources: list[dict[str, Any]],
    findings: list[str],
) -> ArticleOutline:
    prompt = load_prompt("outliner.txt")
    source_lines = []
    valid_ids = []
    for source in sources:
        source_id = source.get("source_id", "")
        valid_ids.append(source_id)
        source_lines.append(
            f"{source_id}: {source.get('title')} ({source.get('url')})\n"
            f"Findings: {'; '.join(source.get('findings') or [])}"
        )
    user_prompt = (
        f"Topic: {topic}\n"
        f"Language: {language_name(language)}\n"
        f"Target word count: {word_count}\n"
        f"Audience: {audience_label(audience)}\n"
        f"Writing style: {style}\n"
        f"Valid source IDs: {', '.join(valid_ids)}\n\n"
        + wrap_untrusted_content("RESEARCH FINDINGS", "\n".join(findings))
        + "\n\n"
        + wrap_untrusted_content("SOURCE SUMMARIES", "\n\n".join(source_lines))
        + "\n\nCreate an outline whose section word counts add up to the target length. "
        "Use only the valid source IDs. Include an introduction, at least two main "
        "sections, and a conclusion."
    )
    outline = invoke_structured(
        model_name=OUTLINER_MODEL,
        temperature=OUTLINER_TEMPERATURE,
        schema=ArticleOutline,
        system_prompt=prompt,
        user_prompt=user_prompt,
        agent_name="outliner",
    )
    allowed = set(valid_ids)
    outline = allocate_word_targets(normalize_outline(outline), word_count)
    for section in outline.all_sections():
        section.source_ids = [sid for sid in section.source_ids if sid in allowed]
    return outline
