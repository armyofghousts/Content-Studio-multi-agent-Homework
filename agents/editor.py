"""Editor agent: improve a verified article without adding new facts."""

from __future__ import annotations

from typing import Callable

from config import EDITOR_MODEL, EDITOR_TEMPERATURE, WORD_COUNT_TOLERANCE
from exceptions import AppError, EditorError
from models.schemas import EditorOutput
from services.ollama_service import invoke_structured, invoke_text
from utils import (
    audience_label,
    body_word_count_in_range,
    count_article_body_words,
    language_name,
    load_prompt,
    reduce_repeated_citations,
    word_count_bounds,
    wrap_untrusted_content,
)

ProgressCallback = Callable[[str], None]
MAX_LENGTH_DRIFT = 0.15


def _normalize(text: str) -> str:
    return " ".join((text or "").split())


def article_headings(markdown_text: str) -> list[str]:
    return [
        line[3:].strip()
        for line in (markdown_text or "").splitlines()
        if line.startswith("## ")
    ]


def validate_edited_article(original: str, edited: str, *, require_change: bool) -> str:
    cleaned = (edited or "").strip()
    if len(cleaned) < 40:
        raise EditorError("The Editor returned an empty or incomplete article.")
    if "[S" in original and "[S" not in cleaned:
        raise EditorError("The Editor removed required source citations.")
    if require_change and _normalize(cleaned) == _normalize(original):
        raise EditorError("The Editor fallback did not change the article.")
    return cleaned


def _length_drift_too_large(original: str, edited: str) -> bool:
    original_words = count_article_body_words(original)
    edited_words = count_article_body_words(edited)
    if original_words <= 0:
        return False
    return abs(edited_words - original_words) / original_words > MAX_LENGTH_DRIFT


def _edit_once(
    *,
    topic: str,
    language: str,
    audience: str,
    style: str,
    target_word_count: int,
    article_markdown: str,
    length_correction: bool = False,
) -> str:
    prompt = load_prompt("editor.txt")
    min_words, max_words = word_count_bounds(target_word_count, WORD_COUNT_TOLERANCE)
    current_words = count_article_body_words(article_markdown)
    headings = article_headings(article_markdown)
    user_prompt = (
        f"Topic: {topic}\n"
        f"Language: {language_name(language)}\n"
        f"Audience: {audience_label(audience)}\n"
        f"Writing style: {style}\n"
        f"Requested body word count: {target_word_count}\n"
        f"Acceptable body word count range: {min_words} to {max_words}\n"
        f"Current body word count: {current_words}\n"
        f"Section headings to preserve: {'; '.join(headings)}\n"
        "Count only the article body. Exclude the title, citation markers, citation URLs, "
        "and any Sources section.\n\n"
        "Edit the following verified Markdown article for readability, grammar, style, "
        "and audience. Preserve facts, citations, and section headings. "
        "Do not add new factual claims. Do not expand or shorten the article substantially. "
        "Cite a source once when adjacent statements are supported by the same source.\n\n"
        f"{wrap_untrusted_content('ARTICLE DRAFT', article_markdown)}"
    )
    if length_correction:
        user_prompt += (
            "\n\nThe previous edit changed the article length too much or dropped a section heading. "
            f"Return an edited article that keeps the same section headings and stays close to "
            f"{current_words} words. Do not add unsupported facts."
        )

    edited = ""
    structured_error: Exception | None = None
    try:
        output = invoke_structured(
            model_name=EDITOR_MODEL,
            temperature=EDITOR_TEMPERATURE,
            schema=EditorOutput,
            system_prompt=prompt,
            user_prompt=user_prompt,
            agent_name="editor",
        )
        edited = validate_edited_article(
            article_markdown, output.markdown, require_change=False
        )
    except (AppError, EditorError) as exc:
        structured_error = exc
        try:
            fallback = invoke_text(
                model_name=EDITOR_MODEL,
                temperature=EDITOR_TEMPERATURE,
                system_prompt=prompt,
                user_prompt=user_prompt + "\nReturn only the edited Markdown article.",
                agent_name="editor",
            )
            edited = validate_edited_article(
                article_markdown, fallback, require_change=True
            )
        except (AppError, EditorError) as fallback_exc:
            raise EditorError(
                "Editor failed after structured and plain-text attempts: "
                f"{fallback_exc}"
            ) from fallback_exc
    if not edited:
        raise EditorError(
            "Editor failed to produce an edited article."
            + (f" {structured_error}" if structured_error else "")
        )
    return edited


def run_editor(
    *,
    topic: str,
    language: str,
    audience: str,
    style: str,
    target_word_count: int,
    article_markdown: str,
    log: ProgressCallback | None = None,
) -> str:
    before_words = count_article_body_words(article_markdown)
    if log:
        log(f"Word count before editing: {before_words}")
    edited = _edit_once(
        topic=topic,
        language=language,
        audience=audience,
        style=style,
        target_word_count=target_word_count,
        article_markdown=article_markdown,
    )
    edited = reduce_repeated_citations(edited)
    after_edit_words = count_article_body_words(edited)
    if log:
        log(f"Word count after editing: {after_edit_words}")
    needs_correction = (
        not body_word_count_in_range(edited, target_word_count)
        or _length_drift_too_large(article_markdown, edited)
        or article_headings(edited) != article_headings(article_markdown)
    )
    if needs_correction:
        edited = _edit_once(
            topic=topic,
            language=language,
            audience=audience,
            style=style,
            target_word_count=target_word_count,
            article_markdown=article_markdown,
            length_correction=True,
        )
        edited = reduce_repeated_citations(edited)
        after_correction_words = count_article_body_words(edited)
        if log:
            log(f"Word count after length correction: {after_correction_words}")
    elif log:
        log("Word count after length correction: not needed")
    if (
        not body_word_count_in_range(edited, target_word_count)
        or _length_drift_too_large(article_markdown, edited)
        or article_headings(edited) != article_headings(article_markdown)
    ):
        if body_word_count_in_range(article_markdown, target_word_count):
            if log:
                log(
                    "Edited article changed length or headings too much. "
                    "Keeping the verified draft."
                )
            return article_markdown if article_markdown.endswith("\n") else article_markdown + "\n"
        actual = count_article_body_words(edited)
        minimum, maximum = word_count_bounds(target_word_count)
        raise EditorError(
            f"Edited article body is {actual} words; the allowed range is "
            f"{minimum}-{maximum} words."
        )
    return edited + ("\n" if not edited.endswith("\n") else "")
