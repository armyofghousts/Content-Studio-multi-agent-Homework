"""Local filesystem storage for verified articles."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Any

from config import ARTICLES_DIR
from exceptions import ApprovalError, ArticleNotFoundError, FilesystemError
from models.schemas import ArticleMetadata, ReviewRecord, SEOMetadata
from utils import (
    atomic_write_json,
    atomic_write_text,
    build_sources_section,
    convert_citations_to_links,
    count_article_body_words,
    is_safe_article_id,
    read_json,
    render_markdown_safe,
    utc_now_iso,
    validate_citations,
)


def _article_dir(article_id: str) -> Path:
    if not is_safe_article_id(article_id):
        raise ArticleNotFoundError(article_id)
    path = (ARTICLES_DIR / article_id).resolve()
    if ARTICLES_DIR.resolve() not in path.parents and path != ARTICLES_DIR.resolve():
        raise ArticleNotFoundError(article_id)
    return path


def prepare_final_markdown(
    draft: str, sources: list[dict[str, Any]]
) -> tuple[str, list[dict[str, Any]]]:
    valid_ids = {source.get("source_id") for source in sources if source.get("source_id")}
    invalid = validate_citations(draft, valid_ids)
    if invalid:
        raise FilesystemError(
            "Cannot save article because it contains invalid source identifiers: "
            + ", ".join(invalid)
        )
    sources_by_id = {source["source_id"]: source for source in sources}
    linked = convert_citations_to_links(draft, sources_by_id)
    final_markdown, used_sources = build_sources_section(linked, sources)
    return final_markdown, used_sources


def save_verified_article(
    *,
    topic: str,
    title: str,
    language: str,
    writing_style: str,
    target_audience: str,
    target_word_count: int,
    article_markdown: str,
    sources: list[dict[str, Any]],
    seo: dict[str, Any],
    fact_check_results: dict[str, Any],
    final_verification_result: dict[str, Any],
    revision_count: int,
    revision_history: list[dict[str, Any]],
    langsmith_trace_id: str,
    langsmith_trace_url: str,
) -> dict[str, Any]:
    if not final_verification_result.get("passed"):
        raise ApprovalError("Unverified articles cannot be saved as successful.")

    article_id = uuid.uuid4().hex
    directory = ARTICLES_DIR / article_id
    try:
        directory.mkdir(parents=True, exist_ok=False)
        final_markdown, used_sources = prepare_final_markdown(article_markdown, sources)
        seo_model = SEOMetadata.model_validate(seo)
        metadata = ArticleMetadata(
            article_id=article_id,
            topic=topic,
            title=title,
            language=language,
            writing_style=writing_style,
            target_audience=target_audience,
            target_word_count=target_word_count,
            actual_word_count=count_article_body_words(final_markdown),
            creation_date=utc_now_iso(),
            approval_status="Pending Approval",
            seo=seo_model,
            langsmith_trace_id=langsmith_trace_id,
            langsmith_trace_url=langsmith_trace_url,
            verified=True,
        )
        review = ReviewRecord(
            fact_check_results=fact_check_results,
            final_verification_result=final_verification_result,
            revision_count=revision_count,
            revision_history=revision_history,
            approval_information={
                "status": "Pending Approval",
                "updated_at": metadata.creation_date,
            },
        )
        atomic_write_text(directory / "article.md", final_markdown)
        atomic_write_json(directory / "metadata.json", metadata.model_dump())
        atomic_write_json(
            directory / "sources.json",
            [
                {
                    "source_id": source.get("source_id"),
                    "title": source.get("title"),
                    "url": source.get("url"),
                    "findings": source.get("findings", []),
                    "content": source.get("content", ""),
                }
                for source in used_sources
            ],
        )
        atomic_write_json(directory / "review.json", review.model_dump())
        return metadata.model_dump()
    except Exception as exc:
        if directory.exists():
            shutil.rmtree(directory, ignore_errors=True)
        if isinstance(exc, (ApprovalError, FilesystemError)):
            raise
        raise FilesystemError(f"Failed to save article: {exc}") from exc


def list_articles() -> list[dict[str, Any]]:
    if not ARTICLES_DIR.exists():
        return []
    articles: list[dict[str, Any]] = []
    for directory in ARTICLES_DIR.iterdir():
        metadata_path = directory / "metadata.json"
        if not directory.is_dir() or not metadata_path.exists():
            continue
        try:
            metadata = read_json(metadata_path)
        except Exception:
            continue
        if not metadata.get("verified", True):
            continue
        articles.append(
            {
                "article_id": metadata.get("article_id"),
                "title": metadata.get("title"),
                "topic": metadata.get("topic"),
                "language": metadata.get("language"),
                "word_count": metadata.get("actual_word_count"),
                "creation_date": metadata.get("creation_date"),
                "approval_status": metadata.get("approval_status"),
                "langsmith_trace_url": metadata.get("langsmith_trace_url") or "",
            }
        )
    articles.sort(key=lambda item: item.get("creation_date") or "", reverse=True)
    return articles


def get_article(article_id: str) -> dict[str, Any]:
    directory = _article_dir(article_id)
    metadata_path = directory / "metadata.json"
    article_path = directory / "article.md"
    sources_path = directory / "sources.json"
    review_path = directory / "review.json"
    if not metadata_path.exists() or not article_path.exists():
        raise ArticleNotFoundError(article_id)
    try:
        metadata = read_json(metadata_path)
        markdown_text = article_path.read_text(encoding="utf-8")
        sources = read_json(sources_path) if sources_path.exists() else []
        review = read_json(review_path) if review_path.exists() else {}
    except Exception as exc:
        raise FilesystemError(f"Failed to read article: {exc}") from exc
    return {
        "metadata": metadata,
        "markdown": markdown_text,
        "html": render_markdown_safe(markdown_text),
        "sources": sources,
        "review": review,
    }


def get_article_markdown(article_id: str) -> tuple[str, str]:
    article = get_article(article_id)
    title = article["metadata"].get("seo", {}).get("slug") or article_id
    return f"{title}.md", article["markdown"]


def _update_approval(article_id: str, status: str) -> dict[str, Any]:
    article = get_article(article_id)
    metadata = article["metadata"]
    if not metadata.get("verified", False):
        raise ApprovalError("Unverified articles cannot be approved or published.")
    if status == "Published" and metadata.get("approval_status") == "Rejected":
        raise ApprovalError("Rejected articles cannot be published without a new review.")
    metadata["approval_status"] = status
    review = article["review"] or {}
    review["approval_information"] = {
        "status": status,
        "updated_at": utc_now_iso(),
    }
    directory = _article_dir(article_id)
    try:
        atomic_write_json(directory / "metadata.json", metadata)
        atomic_write_json(directory / "review.json", review)
    except Exception as exc:
        raise FilesystemError(f"Failed to update approval status: {exc}") from exc
    return metadata


def approve_article(article_id: str) -> dict[str, Any]:
    return _update_approval(article_id, "Published")


def reject_article(article_id: str) -> dict[str, Any]:
    return _update_approval(article_id, "Rejected")


def delete_article(article_id: str) -> None:
    directory = _article_dir(article_id)
    if not directory.exists():
        raise ArticleNotFoundError(article_id)
    try:
        shutil.rmtree(directory)
    except Exception as exc:
        raise FilesystemError(f"Failed to delete article: {exc}") from exc
