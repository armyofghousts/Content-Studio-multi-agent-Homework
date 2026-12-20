"""Fact-checker parsing, caching, evidence selection, and revision tests."""

from __future__ import annotations

from agents.fact_checker import (
    claim_appears_in_section,
    evidence_for_section,
    format_section_feedback,
    parse_markdown_sections,
    resolve_verification_sections,
    run_fact_checker,
    select_section_sources,
    split_article_sections,
    uncovered_section_sentences,
)
from agents.outliner import allocate_word_targets, normalize_outline
from agents.writer import (
    count_section_words,
    generated_sections_from_markdown,
    run_writer,
    section_word_bounds,
    write_section,
)
from exceptions import WriterError
from models.schemas import (
    ArticleOutline,
    FactCheckClaim,
    GeneratedSection,
    OutlineSection,
    SectionFactCheck,
    WriterSectionOutput,
)
import pytest
from utils import assemble_markdown


def _outline(**overrides):
    data = dict(
        title="How Volcanoes Work",
        introduction=OutlineSection(
            section_id="intro",
            heading="What is a volcano?",
            target_word_count=80,
            planned_claims=["A volcano is a vent."],
            source_ids=["S1"],
        ),
        sections=[
            OutlineSection(
                section_id="formation",
                heading="Where do volcanoes form?",
                target_word_count=120,
                planned_claims=["Volcanoes form at plate boundaries."],
                source_ids=["S1"],
            ),
            OutlineSection(
                section_id="eruptions",
                heading="How do volcanic eruptions work?",
                target_word_count=120,
                planned_claims=["Magma rises to the surface."],
                source_ids=["S2"],
            ),
            OutlineSection(
                section_id="conclusion",
                heading="Why volcanoes matter",
                target_word_count=70,
                planned_claims=["Ash can enrich soil."],
                source_ids=["S3"],
            ),
        ],
        conclusion=OutlineSection(
            section_id="conclusion",
            heading="Why volcanoes matter",
            target_word_count=70,
            planned_claims=["Ash can enrich soil."],
            source_ids=["S3"],
        ),
        total_word_count=390,
    )
    data.update(overrides)
    return ArticleOutline(**data)


def _sources():
    return [
        {
            "source_id": "S1",
            "title": "Volcano",
            "url": "https://example.com/volcano",
            "content": "A volcano is a vent that allows lava to escape. Volcanoes form at plate boundaries.",
            "findings": ["A volcano is a vent.", "Volcanoes form at plate boundaries."],
        },
        {
            "source_id": "S2",
            "title": "Eruptions",
            "url": "https://example.com/eruptions",
            "content": "Magma rises to the surface during an eruption. VEI is a scale from 0 to 8.",
            "findings": ["Magma rises to the surface.", "VEI is a scale from 0 to 8."],
        },
        {
            "source_id": "S3",
            "title": "Impacts",
            "url": "https://example.com/impacts",
            "content": "Volcanic ash can enrich soil. UNIQUE_S3_MARKER geothermal energy.",
            "findings": ["Ash can enrich soil."],
        },
        {
            "source_id": "S8",
            "title": "Unrelated",
            "url": "https://example.com/other",
            "content": "UNIQUE_S8_MARKER this source should not be sent for the introduction.",
            "findings": ["Unrelated finding about coral reefs."],
        },
    ]


def _supported(claim: str, section: str, section_id: str) -> FactCheckClaim:
    return FactCheckClaim(
        claim=claim,
        section=section,
        section_id=section_id,
        status="supported",
        source_ids=["S1"],
        explanation="Supported by the cited source.",
    )


def test_duplicate_section_prevention():
    outline = normalize_outline(_outline())
    ids = [section.section_id for section in outline.all_sections()]
    headings = [section.heading for section in outline.all_sections()]
    assert ids.count("conclusion") == 1
    assert headings.count("Why volcanoes matter") == 1
    assert len(ids) == len(set(ids))
    markdown = assemble_markdown(
        outline.title,
        [
            {"section_id": "intro", "heading": "What is a volcano?", "markdown": "A volcano is a vent [S1]."},
            {"section_id": "conclusion", "heading": "Why volcanoes matter", "markdown": "Ash can enrich soil [S3]."},
            {"section_id": "conclusion", "heading": "Why volcanoes matter", "markdown": "Ash can enrich soil [S3]."},
        ],
    )
    assert markdown.count("## Why volcanoes matter") == 1


def test_markdown_section_parsing_skips_title_preamble():
    markdown = (
        "# How Volcanoes Work: A Beginner's Guide\n\n"
        "## What is a volcano?\n\n"
        "A volcano is a vent [S1].\n\n"
        "## Why volcanoes matter\n\n"
        "Ash can enrich soil [S3].\n"
    )
    sections = split_article_sections(markdown)
    headings = [heading for heading, _body in sections]
    assert "Article" not in headings
    assert headings == ["What is a volcano?", "Why volcanoes matter"]
    parsed = parse_markdown_sections(markdown)
    assert parsed[0].text.startswith("## What is a volcano?")
    assert "# How Volcanoes Work" not in parsed[0].text


def test_title_only_article_section_is_skipped_and_does_not_receive_all_sources():
    markdown = (
        "# How Volcanoes Work: A Beginner's Guide\n\n"
        "## What is a volcano?\n\n"
        "A volcano is a vent that allows lava to escape [S1].\n"
    )
    resolved = resolve_verification_sections(markdown, outline=normalize_outline(_outline()))
    assert [section.heading for section in resolved] == ["What is a volcano?"]
    evidence = evidence_for_section(resolved[0].text, _sources(), planned_source_ids=["S1"])
    assert "S1:" in evidence
    assert "UNIQUE_S8_MARKER" not in evidence
    assert evidence.count("S2:") == 0


def test_genuine_introductory_text_before_first_heading_is_verified():
    markdown = (
        "# How Volcanoes Work\n\n"
        "A volcano is a vent that allows lava to escape [S1].\n\n"
        "## Where do volcanoes form?\n\n"
        "Volcanoes form at plate boundaries [S1].\n"
    )
    headings = [heading for heading, _body in split_article_sections(markdown)]
    assert headings[0] == "Introduction"
    assert "A volcano is a vent" in split_article_sections(markdown)[0][1]


def test_paraphrased_article_claim_is_kept():
    section = (
        "A volcano is essentially an opening that allows hot lava, volcanic ash, "
        "and gases to escape from a magma chamber beneath the surface [S1]."
    )
    paraphrase = "Volcanoes are openings that let lava and ash escape from underground magma."
    assert claim_appears_in_section(paraphrase, section) is True
    invented = "The Volcanic Explosivity Index is a scale from 0 to 8."
    assert claim_appears_in_section(invented, section) is False


def test_uncovered_article_sentence_prevents_silent_pass(monkeypatch):
    outline = normalize_outline(_outline())
    intro = (
        "A volcano is a vent that allows lava to escape [S1]. "
        "These openings are common where tectonic plates interact [S1]."
    )
    responses = [
        SectionFactCheck(
            claims=[_supported("A volcano is a vent that allows lava to escape.", "What is a volcano?", "intro")]
        ),
        SectionFactCheck(claims=[_supported("Volcanoes form at plate boundaries.", "Where do volcanoes form?", "formation")]),
        SectionFactCheck(claims=[_supported("Magma rises to the surface.", "How do volcanic eruptions work?", "eruptions")]),
        SectionFactCheck(claims=[_supported("Ash can enrich soil.", "Why volcanoes matter", "conclusion")]),
    ]
    _fake_checker(monkeypatch, responses)
    result = run_fact_checker(
        topic="How volcanoes work",
        article_markdown=_article(intro),
        sources=_sources(),
        outline=outline,
    )
    assert result.passed is False
    assert any("Unverified article sentence" in item for item in result.missing_citations)
    uncovered = uncovered_section_sentences(
        intro,
        [_supported("A volcano is a vent that allows lava to escape.", "What is a volcano?", "intro")],
    )
    assert uncovered


def test_markdown_parser_does_not_treat_title_as_full_article():
    markdown = "# How Volcanoes Work\n\n## What is a volcano?\n\nA volcano is a vent [S1].\n"
    resolved = resolve_verification_sections(markdown, outline=normalize_outline(_outline()))
    assert len(resolved) == 1
    assert resolved[0].section_id == "intro"
    assert "VEI" not in resolved[0].text


def test_relevant_evidence_selection_excludes_unrelated_sources():
    section = "A volcano is a vent that allows lava to escape [S1]."
    selected = select_section_sources(section, _sources(), planned_source_ids=["S1"])
    assert [source["source_id"] for source in selected] == ["S1"]
    evidence = evidence_for_section(section, _sources(), planned_source_ids=["S1"])
    assert "S1:" in evidence
    assert "UNIQUE_S8_MARKER" not in evidence
    assert "UNIQUE_S3_MARKER" not in evidence
    assert "A volcano is a vent" in evidence


def _fake_checker(monkeypatch, responses):
    calls = {"count": 0, "prompts": []}

    def fake_invoke(**kwargs):
        calls["prompts"].append(kwargs["user_prompt"])
        index = min(calls["count"], len(responses) - 1)
        calls["count"] += 1
        return responses[index]

    monkeypatch.setattr("agents.fact_checker.invoke_structured", fake_invoke)
    return calls


def _article(intro_text: str, formation_text: str = "Volcanoes form at plate boundaries [S1]."):
    return (
        "# How Volcanoes Work\n\n"
        f"## What is a volcano?\n\n{intro_text}\n\n"
        f"## Where do volcanoes form?\n\n{formation_text}\n\n"
        "## How do volcanic eruptions work?\n\nMagma rises to the surface [S2].\n\n"
        "## Why volcanoes matter\n\nAsh can enrich soil [S3].\n"
    )


def test_incremental_verification_reuses_unchanged_sections(monkeypatch):
    outline = normalize_outline(_outline())
    responses = [
        SectionFactCheck(claims=[_supported("A volcano is a vent.", "What is a volcano?", "intro")]),
        SectionFactCheck(claims=[_supported("Volcanoes form at plate boundaries.", "Where do volcanoes form?", "formation")]),
        SectionFactCheck(claims=[_supported("Magma rises to the surface.", "How do volcanic eruptions work?", "eruptions")]),
        SectionFactCheck(claims=[_supported("Ash can enrich soil.", "Why volcanoes matter", "conclusion")]),
    ]
    calls = _fake_checker(monkeypatch, responses)
    first = run_fact_checker(
        topic="How volcanoes work",
        article_markdown=_article("A volcano is a vent [S1]."),
        sources=_sources(),
        outline=outline,
    )
    assert first.passed is True
    assert calls["count"] == 4
    assert first.verification_stats.modified_sections == 4
    second = run_fact_checker(
        topic="How volcanoes work",
        article_markdown=_article("A volcano is a vent [S1]."),
        sources=_sources(),
        outline=outline,
        verification_cache=first.verification_cache,
    )
    assert second.passed is True
    assert calls["count"] == 4
    assert second.verification_stats.reused_results == 4
    assert second.verification_stats.modified_sections == 0


def test_modified_section_is_rechecked(monkeypatch):
    outline = normalize_outline(_outline())
    responses = [
        SectionFactCheck(claims=[_supported("A volcano is a vent.", "What is a volcano?", "intro")]),
        SectionFactCheck(claims=[_supported("Volcanoes form at plate boundaries.", "Where do volcanoes form?", "formation")]),
        SectionFactCheck(claims=[_supported("Magma rises to the surface.", "How do volcanic eruptions work?", "eruptions")]),
        SectionFactCheck(claims=[_supported("Ash can enrich soil.", "Why volcanoes matter", "conclusion")]),
        SectionFactCheck(claims=[_supported("A volcano is an opening in the crust.", "What is a volcano?", "intro")]),
    ]
    calls = _fake_checker(monkeypatch, responses)
    first = run_fact_checker(
        topic="How volcanoes work",
        article_markdown=_article("A volcano is a vent [S1]."),
        sources=_sources(),
        outline=outline,
    )
    second = run_fact_checker(
        topic="How volcanoes work",
        article_markdown=_article("A volcano is an opening in the crust [S1]."),
        sources=_sources(),
        outline=outline,
        verification_cache=first.verification_cache,
    )
    assert calls["count"] == 5
    assert second.verification_stats.modified_sections == 1
    assert second.verification_stats.reused_results == 3


def test_failed_verification_is_not_reused_as_success(monkeypatch):
    outline = normalize_outline(_outline())
    failed_intro = SectionFactCheck(
        claims=[
            FactCheckClaim(
                claim="A volcano is a city on the Moon.",
                section="What is a volcano?",
                section_id="intro",
                status="unsupported",
                explanation="No source supports this claim.",
            )
        ]
    )
    responses = [
        failed_intro,
        SectionFactCheck(claims=[_supported("Volcanoes form at plate boundaries.", "Where do volcanoes form?", "formation")]),
        SectionFactCheck(claims=[_supported("Magma rises to the surface.", "How do volcanic eruptions work?", "eruptions")]),
        SectionFactCheck(claims=[_supported("Ash can enrich soil.", "Why volcanoes matter", "conclusion")]),
        failed_intro,
    ]
    calls = _fake_checker(monkeypatch, responses)
    article = _article("A volcano is a city on the Moon [S1].")
    first = run_fact_checker(
        topic="How volcanoes work",
        article_markdown=article,
        sources=_sources(),
        outline=outline,
    )
    assert first.passed is False
    second = run_fact_checker(
        topic="How volcanoes work",
        article_markdown=article,
        sources=_sources(),
        outline=outline,
        verification_cache=first.verification_cache,
    )
    assert second.passed is False
    assert calls["count"] == 5
    assert second.verification_cache["intro"]["status"] == "failed"


def test_cache_invalidates_when_evidence_changes(monkeypatch):
    outline = normalize_outline(_outline())
    responses = [
        SectionFactCheck(claims=[_supported("A volcano is a vent.", "What is a volcano?", "intro")]),
        SectionFactCheck(claims=[_supported("Volcanoes form at plate boundaries.", "Where do volcanoes form?", "formation")]),
        SectionFactCheck(claims=[_supported("Magma rises to the surface.", "How do volcanic eruptions work?", "eruptions")]),
        SectionFactCheck(claims=[_supported("Ash can enrich soil.", "Why volcanoes matter", "conclusion")]),
        SectionFactCheck(claims=[_supported("A volcano is a vent.", "What is a volcano?", "intro")]),
        SectionFactCheck(claims=[_supported("Volcanoes form at plate boundaries.", "Where do volcanoes form?", "formation")]),
    ]
    calls = _fake_checker(monkeypatch, responses)
    article = _article("A volcano is a vent [S1].")
    first = run_fact_checker(
        topic="How volcanoes work",
        article_markdown=article,
        sources=_sources(),
        outline=outline,
    )
    changed_sources = _sources()
    changed_sources[0]["content"] = "A volcano is a vent that allows lava and ash to escape."
    changed_sources[0]["findings"] = ["A volcano is a vent that allows lava and ash to escape."]
    second = run_fact_checker(
        topic="How volcanoes work",
        article_markdown=article,
        sources=changed_sources,
        outline=outline,
        verification_cache=first.verification_cache,
    )
    assert calls["count"] > 4
    assert second.verification_stats.modified_sections >= 1
    assert second.verification_cache["intro"]["evidence_hash"] != first.verification_cache["intro"]["evidence_hash"]


def test_invented_claims_from_evidence_are_ignored(monkeypatch):
    outline = normalize_outline(_outline())
    invented = SectionFactCheck(
        claims=[
            FactCheckClaim(
                claim="The Volcanic Explosivity Index (VEI) is an order-of-magnitude scale from 0 to 8.",
                section="What is a volcano?",
                status="unsupported",
                explanation="Not in the section.",
            ),
            _supported("A volcano is a vent.", "What is a volcano?", "intro"),
        ]
    )
    responses = [
        invented,
        SectionFactCheck(claims=[_supported("Volcanoes form at plate boundaries.", "Where do volcanoes form?", "formation")]),
        SectionFactCheck(claims=[_supported("Magma rises to the surface.", "How do volcanic eruptions work?", "eruptions")]),
        SectionFactCheck(claims=[_supported("Ash can enrich soil.", "Why volcanoes matter", "conclusion")]),
    ]
    _fake_checker(monkeypatch, responses)
    result = run_fact_checker(
        topic="How volcanoes work",
        article_markdown=_article("A volcano is a vent [S1]."),
        sources=_sources(),
        outline=outline,
    )
    assert result.passed is True
    assert all("Volcanic Explosivity Index" not in claim.claim for claim in result.claims)
    assert claim_appears_in_section(
        "The Volcanic Explosivity Index (VEI) is an order-of-magnitude scale from 0 to 8.",
        "A volcano is a vent [S1].",
    ) is False


def test_revision_feedback_is_structured():
    feedback = format_section_feedback(
        "intro",
        [
            {
                "section_id": "intro",
                "claim": "A volcano is a city on the Moon.",
                "status": "unsupported",
                "reason": "No source supports this claim.",
                "evidence": "S1: A volcano is a vent.",
                "suggested_correction": "",
            },
            {
                "section_id": "formation",
                "claim": "Other claim",
                "status": "unsupported",
                "reason": "Ignore",
                "evidence": "",
                "suggested_correction": "",
            },
        ],
    )
    assert "Section ID: intro" in feedback
    assert "Original claim: A volcano is a city on the Moon." in feedback
    assert "Verification status: unsupported" in feedback
    assert "Reason: No source supports this claim." in feedback
    assert "Relevant source evidence: S1: A volcano is a vent." in feedback
    assert "Remove this claim if it cannot be corrected using the existing evidence." in feedback
    assert "Other claim" not in feedback


def _section_text(word_count: int, citation: str = "[S1]") -> str:
    return " ".join(["volcano"] * word_count) + f" {citation}"


def test_outline_targets_sum_to_selected_length():
    outline = allocate_word_targets(normalize_outline(_outline()), 500)
    targets = [section.target_word_count for section in outline.all_sections()]
    assert sum(targets) == 500
    assert outline.total_word_count == 500
    assert all(target >= 40 for target in targets)


def test_writer_prompt_includes_section_target_and_corrects_short_sections(monkeypatch):
    outline = allocate_word_targets(normalize_outline(_outline()), 500)
    prompts = []

    def fake_invoke(**kwargs):
        prompts.append(kwargs["user_prompt"])
        from models.schemas import WriterSectionOutput

        if "length correction" not in kwargs["user_prompt"]:
            return WriterSectionOutput(markdown="Too short [S1].")
        section = next(
            item for item in outline.all_sections() if f"Section ID: {item.section_id}" in kwargs["user_prompt"]
        )
        return WriterSectionOutput(markdown=_section_text(section.target_word_count))

    monkeypatch.setattr("agents.writer.invoke_structured", fake_invoke)
    generated, draft = run_writer(
        topic="How volcanoes work",
        language="en",
        audience="beginners",
        style="informative",
        outline_data=outline.model_dump(),
        sources=_sources(),
        target_word_count=500,
    )
    assert "Target word count:" in prompts[0]
    assert any("length correction" in prompt for prompt in prompts)
    assert all(
        section_word_bounds(section.target_word_count)[0]
        <= count_section_words(item.markdown)
        <= section_word_bounds(section.target_word_count)[1]
        for item, section in zip(generated, outline.all_sections())
    )
    from utils import body_word_count_in_range

    assert body_word_count_in_range(draft, 500)


def test_revision_uses_latest_edited_article_not_old_writer_draft(monkeypatch):
    outline = allocate_word_targets(normalize_outline(_outline()), 500)
    edited = assemble_markdown(
        outline.title,
        [
            {
                "section_id": section.section_id,
                "heading": section.heading,
                "markdown": f"Edited latest {section.heading} {_section_text(section.target_word_count)}",
            }
            for section in outline.all_sections()
        ],
    )
    captured = {}

    def fake_write_section(**kwargs):
        captured["existing"] = kwargs["existing_markdown"]
        return GeneratedSection(
            section_id=kwargs["section_id"],
            heading=kwargs["outline"].all_sections()[0].heading,
            markdown=_section_text(kwargs["outline"].all_sections()[0].target_word_count),
        )

    monkeypatch.setattr("agents.writer.write_section", fake_write_section)
    old_sections = [
        {
            "section_id": section.section_id,
            "heading": section.heading,
            "markdown": "Old writer draft [S1].",
        }
        for section in outline.all_sections()
    ]
    run_writer(
        topic="How volcanoes work",
        language="en",
        audience="beginners",
        style="informative",
        outline_data=outline.model_dump(),
        sources=_sources(),
        existing_sections=old_sections,
        sections_to_revise=[outline.introduction.section_id],
        latest_article=edited,
        target_word_count=500,
    )
    assert "Edited latest" in captured["existing"]
    assert "Old writer draft" not in captured["existing"]


def test_fact_checker_logs_uncovered_sentence_when_claims_are_supported(monkeypatch):
    outline = normalize_outline(_outline())
    intro = (
        "A volcano is a vent that allows lava to escape [S1]. "
        "These openings are common where tectonic plates interact [S1]."
    )
    responses = [
        SectionFactCheck(
            claims=[_supported("A volcano is a vent that allows lava to escape.", "What is a volcano?", "intro")]
        ),
        SectionFactCheck(claims=[_supported("Volcanoes form at plate boundaries.", "Where do volcanoes form?", "formation")]),
        SectionFactCheck(claims=[_supported("Magma rises to the surface.", "How do volcanic eruptions work?", "eruptions")]),
        SectionFactCheck(claims=[_supported("Ash can enrich soil.", "Why volcanoes matter", "conclusion")]),
    ]
    _fake_checker(monkeypatch, responses)
    logs = []
    result = run_fact_checker(
        topic="How volcanoes work",
        article_markdown=_article(intro),
        sources=_sources(),
        outline=outline,
        log=logs.append,
    )
    assert result.passed is False
    assert result.verification_stats.unsupported_claims == 0
    assert any("uncovered sentence" in issue for issue in result.issues)
    assert any("Verification summary" in message for message in logs)
    assert any(message.startswith("Verification failure:") for message in logs)
    assert any("uncovered sentence" in message for message in logs)


def test_writer_revises_only_failed_sections_and_uses_structured_feedback(monkeypatch):
    outline = allocate_word_targets(normalize_outline(_outline()), 500)
    written = []

    def fake_write_section(**kwargs):
        written.append(kwargs)
        section = next(item for item in kwargs["outline"].all_sections() if item.section_id == kwargs["section_id"])
        return GeneratedSection(
            section_id=kwargs["section_id"],
            heading=section.heading,
            markdown=_section_text(section.target_word_count),
        )

    monkeypatch.setattr("agents.writer.write_section", fake_write_section)
    existing = [
        {
            "section_id": section.section_id,
            "heading": section.heading,
            "markdown": (
                "A volcano is a city on the Moon [S1]."
                if section.section_id == "intro"
                else _section_text(section.target_word_count)
            ),
        }
        for section in outline.all_sections()
    ]
    generated, draft = run_writer(
        topic="How volcanoes work",
        language="en",
        audience="beginners",
        style="informative",
        outline_data=outline.model_dump(),
        sources=_sources(),
        existing_sections=existing,
        sections_to_revise=["intro"],
        target_word_count=500,
        revision_items=[
            {
                "section_id": "intro",
                "claim": "A volcano is a city on the Moon.",
                "status": "unsupported",
                "reason": "No source supports this claim.",
                "evidence": "S1: A volcano is a vent.",
                "suggested_correction": "Remove this claim if it cannot be corrected using the existing evidence.",
            }
        ],
    )
    assert [item["section_id"] for item in written] == ["intro"]
    assert "Remove this claim" in written[0]["revision_feedback"]
    assert generated[1].markdown == existing[1]["markdown"]
    assert draft.count("## Why volcanoes matter") == 1


def test_writer_does_not_rewrite_everything_when_revision_ids_are_empty(monkeypatch):
    outline = allocate_word_targets(normalize_outline(_outline()), 500)
    written = []

    def fake_write_section(**kwargs):
        written.append(kwargs["section_id"])
        return GeneratedSection(
            section_id=kwargs["section_id"],
            heading="Heading",
            markdown="Should not rewrite [S1].",
        )

    monkeypatch.setattr("agents.writer.write_section", fake_write_section)
    existing = [
        {
            "section_id": section.section_id,
            "heading": section.heading,
            "markdown": _section_text(section.target_word_count),
        }
        for section in outline.all_sections()
    ]
    generated, _draft = run_writer(
        topic="How volcanoes work",
        language="en",
        audience="beginners",
        style="informative",
        outline_data=outline.model_dump(),
        sources=_sources(),
        existing_sections=existing,
        sections_to_revise=[],
        revision_feedback="Article: unsupported claim",
        target_word_count=500,
    )
    assert written == []
    assert [item.markdown for item in generated] == [item["markdown"] for item in existing]


def test_writer_blocks_persistently_short_drafts(monkeypatch):
    outline = allocate_word_targets(normalize_outline(_outline()), 500)

    monkeypatch.setattr(
        "agents.writer.invoke_structured",
        lambda **kwargs: WriterSectionOutput(markdown="Too short [S1]."),
    )
    with pytest.raises(WriterError, match="words"):
        run_writer(
            topic="How volcanoes work",
            language="en",
            audience="beginners",
            style="informative",
            outline_data=outline.model_dump(),
            sources=_sources(),
            target_word_count=500,
        )


def test_writer_rejects_length_correction_that_drops_citations(monkeypatch):
    outline = allocate_word_targets(normalize_outline(_outline()), 500)
    section = outline.introduction

    def fake_invoke(**kwargs):
        if "length correction" in kwargs["user_prompt"]:
            return WriterSectionOutput(markdown=_section_text(section.target_word_count, citation=""))
        return WriterSectionOutput(markdown="Too short [S1].")

    monkeypatch.setattr("agents.writer.invoke_structured", fake_invoke)
    with pytest.raises(WriterError, match="citations"):
        write_section(
            topic="How volcanoes work",
            language="en",
            audience="beginners",
            style="informative",
            outline=outline,
            section_id=section.section_id,
            sources=_sources(),
            previous_sections=[],
            existing_markdown="Too short [S1].",
            length_correction=True,
        )


def test_generated_sections_from_edited_article_keep_latest_text():
    outline = allocate_word_targets(normalize_outline(_outline()), 500)
    markdown = assemble_markdown(
        outline.title,
        [
            {
                "section_id": section.section_id,
                "heading": section.heading,
                "markdown": f"Edited latest {section.heading} [S1].",
            }
            for section in outline.all_sections()
        ],
    )
    sections = generated_sections_from_markdown(
        markdown,
        outline,
        [
            {
                "section_id": section.section_id,
                "heading": section.heading,
                "markdown": "Old writer draft [S1].",
            }
            for section in outline.all_sections()
        ],
    )
    assert all("Edited latest" in item["markdown"] for item in sections)
    assert all("Old writer draft" not in item["markdown"] for item in sections)


def test_writer_node_revises_latest_current_draft(monkeypatch):
    from pipeline.nodes import writer_node

    captured = {}

    def fake_writer(**kwargs):
        captured.update(kwargs)
        outline = allocate_word_targets(normalize_outline(_outline()), 500)
        sections = [
            GeneratedSection(
                section_id=section.section_id,
                heading=section.heading,
                markdown=_section_text(section.target_word_count),
            )
            for section in outline.all_sections()
        ]
        return sections, assemble_markdown(outline.title, [item.model_dump() for item in sections])

    monkeypatch.setattr("pipeline.nodes.run_writer", fake_writer)
    monkeypatch.setattr("pipeline.nodes.release_current_model", lambda: None)
    outline = allocate_word_targets(normalize_outline(_outline()), 500)
    latest = assemble_markdown(
        outline.title,
        [
            {
                "section_id": section.section_id,
                "heading": section.heading,
                "markdown": f"Latest edited {section.heading} [S1].",
            }
            for section in outline.all_sections()
        ],
    )
    stale = assemble_markdown(
        outline.title,
        [
            {
                "section_id": section.section_id,
                "heading": section.heading,
                "markdown": f"Stale edited {section.heading} [S1].",
            }
            for section in outline.all_sections()
        ],
    )
    result = writer_node(
        {
            "topic": "How volcanoes work",
            "language": "en",
            "target_audience": "beginners",
            "writing_style": "informative",
            "target_word_count": 500,
            "generated_sections": [
                {
                    "section_id": section.section_id,
                    "heading": section.heading,
                    "markdown": "Old writer draft [S1].",
                }
                for section in outline.all_sections()
            ],
            "current_draft": latest,
            "edited_article": stale,
            "article_outline": outline.model_dump(),
            "verification_stage": "final",
            "sections_to_revise": ["intro"],
            "revision_count": 1,
            "final_verification_result": {"revision_items": []},
            "logs": [],
        }
    )
    assert captured["latest_article"] == latest
    assert "Latest edited" in captured["existing_sections"][0]["markdown"]
    assert "Stale edited" not in captured["latest_article"]
    assert result["edited_article"] == ""


def test_final_verification_after_editing_rechecks_changed_sections(monkeypatch):
    outline = normalize_outline(_outline())
    responses = [
        SectionFactCheck(claims=[_supported("A volcano is a vent.", "What is a volcano?", "intro")]),
        SectionFactCheck(claims=[_supported("Volcanoes form at plate boundaries.", "Where do volcanoes form?", "formation")]),
        SectionFactCheck(claims=[_supported("Magma rises to the surface.", "How do volcanic eruptions work?", "eruptions")]),
        SectionFactCheck(claims=[_supported("Ash can enrich soil.", "Why volcanoes matter", "conclusion")]),
        SectionFactCheck(claims=[_supported("A volcano is a vent in the crust.", "What is a volcano?", "intro")]),
    ]
    calls = _fake_checker(monkeypatch, responses)
    first = run_fact_checker(
        topic="How volcanoes work",
        article_markdown=_article("A volcano is a vent [S1]."),
        sources=_sources(),
        outline=outline,
        stage="initial",
    )
    edited = _article("A volcano is a vent in the crust [S1].")
    final = run_fact_checker(
        topic="How volcanoes work",
        article_markdown=edited,
        sources=_sources(),
        outline=outline,
        verification_cache=first.verification_cache,
        stage="final",
    )
    assert first.passed is True
    assert final.passed is True
    assert calls["count"] == 5
    assert final.verification_stats.modified_sections == 1
    assert final.verification_stats.reused_results == 3
    assert len(final.claims) == 4
