"""SEO agent: generate metadata after successful final verification."""

from __future__ import annotations

from config import SEO_MODEL, SEO_TEMPERATURE
from models.schemas import SEOMetadata
from services.ollama_service import invoke_structured
from utils import language_name, load_prompt, slugify, truncate_text


def run_seo(
    *,
    topic: str,
    language: str,
    title: str,
    article_markdown: str,
) -> SEOMetadata:
    prompt = load_prompt("seo.txt")
    user_prompt = (
        f"Topic: {topic}\n"
        f"Language: {language_name(language)}\n"
        f"Article title: {title}\n\n"
        "Verified article:\n"
        f"{truncate_text(article_markdown, 6000)}\n\n"
        "Generate SEO metadata that matches this article. "
        "SEO title should be about 50-60 characters. "
        "Meta description should be about 140-160 characters."
    )
    metadata = invoke_structured(
        model_name=SEO_MODEL,
        temperature=SEO_TEMPERATURE,
        schema=SEOMetadata,
        system_prompt=prompt,
        user_prompt=user_prompt,
        agent_name="seo",
    )
    if not metadata.slug:
        metadata.slug = slugify(metadata.seo_title or title or topic)
    return metadata
