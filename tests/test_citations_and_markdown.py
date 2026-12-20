"""Citation validation and Markdown generation tests."""

from __future__ import annotations

from utils import (
    assemble_markdown,
    build_sources_section,
    convert_citations_to_links,
    extract_citation_ids,
    render_markdown_safe,
    validate_citations,
)


def test_citation_validation():
    markdown_text = "Solar panels convert sunlight [S1]. Unknown claim [S9]."
    invalid = validate_citations(markdown_text, {"S1", "S2"})
    assert invalid == ["S9"]
    assert extract_citation_ids(markdown_text) == ["S1", "S9"]


def test_citation_links_and_sources_section(sample_sources):
    draft = "# Title\n\nSolar panels convert sunlight [S1]. Silicon is common [S2].\n"
    linked = convert_citations_to_links(
        draft, {source["source_id"]: source for source in sample_sources}
    )
    assert "[S1](https://example.com/solar)" in linked
    final_markdown, used = build_sources_section(linked, sample_sources)
    assert "## Sources" in final_markdown
    assert "https://example.com/solar" in final_markdown
    assert {item["source_id"] for item in used} == {"S1", "S2"}


def test_markdown_generation_and_sanitization():
    markdown_text = assemble_markdown(
        "Solar Power",
        [
            {"heading": "Introduction", "markdown": "Solar panels convert sunlight [S1]."},
            {"heading": "Conclusion", "markdown": "They are a renewable option [S3]."},
        ],
    )
    assert markdown_text.startswith("# Solar Power")
    assert "## Introduction" in markdown_text
    html = render_markdown_safe(markdown_text + "\n<script>alert(1)</script>")
    assert "<h1>" in html
    assert "<script>" not in html
