"""Fact-checker agent: verify claims against research evidence."""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

from config import FACT_CHECKER_MODEL, FACT_CHECKER_TEMPERATURE
from models.schemas import (
    ArticleOutline,
    FactCheckClaim,
    FactCheckResult,
    RevisionClaimFeedback,
    SectionFactCheck,
    VerificationStats,
)
from services.ollama_service import invoke_structured
from utils import (
    extract_citation_ids,
    load_prompt,
    truncate_text,
    validate_citations,
    wrap_untrusted_content,
)

CancelCallback = Callable[[], bool]
ProgressCallback = Callable[[str], None]

WORD_PATTERN = re.compile(r"[A-Za-z0-9']+")
STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "from",
    "by", "as", "is", "are", "was", "were", "be", "this", "that", "these", "those",
    "it", "its", "their", "they", "them", "at", "into", "than", "then", "also",
    "such", "can", "may", "more", "most", "not", "no", "but", "if", "so", "do",
    "does", "did", "has", "have", "had", "will", "would", "should", "about",
    "over", "after", "before", "between", "through", "during", "without",
    "within", "while", "when", "where", "which", "who", "whom", "whose", "what",
    "how", "why",
}


@dataclass
class ParsedSection:
    section_id: str
    heading: str
    text: str


def stable_hash(text: str) -> str:
    normalized = " ".join((text or "").split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def significant_words(text: str) -> set[str]:
    return {
        word.lower()
        for word in WORD_PATTERN.findall(text or "")
        if len(word) > 2 and word.lower() not in STOPWORDS
    }


def section_sentences(section_text: str) -> list[str]:
    body_lines = [
        line.strip()
        for line in (section_text or "").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    text = " ".join(body_lines)
    sentences: list[str] = []
    for raw in re.split(r"(?<=[.!?])\s+", text):
        cleaned = raw.strip()
        if len(significant_words(cleaned)) >= 3:
            sentences.append(cleaned)
    return sentences


def _overlap_ratio(left: set[str], right: set[str]) -> float:
    if not left:
        return 0.0
    return len(left & right) / len(left)


def claim_appears_in_section(claim: str, section_text: str) -> bool:
    """Return True when a claim is present in the section, including paraphrases."""
    claim_words = significant_words(claim)
    if not claim_words:
        return False
    section_words = significant_words(section_text)
    overlap = claim_words & section_words
    if overlap and len(overlap) >= min(3, len(claim_words)) and _overlap_ratio(claim_words, section_words) >= 0.5:
        return True
    # Paraphrases often share fewer exact words with the section sentence.
    if len(overlap) >= 2 and _overlap_ratio(claim_words, section_words) >= 0.35:
        return True
    for sentence in section_sentences(section_text):
        sentence_words = significant_words(sentence)
        shared = claim_words & sentence_words
        if len(shared) >= 2 and (
            _overlap_ratio(claim_words, sentence_words) >= 0.35
            or _overlap_ratio(sentence_words, claim_words) >= 0.45
        ):
            return True
    return False


def uncovered_section_sentences(section_text: str, claims: list[FactCheckClaim]) -> list[str]:
    uncovered: list[str] = []
    for sentence in section_sentences(section_text):
        covered = False
        for claim in claims:
            if claim_appears_in_section(claim.claim, sentence) or claim_appears_in_section(sentence, claim.claim):
                covered = True
                break
            sentence_words = significant_words(sentence)
            claim_words = significant_words(claim.claim)
            shared = sentence_words & claim_words
            if len(shared) >= 2 and (
                _overlap_ratio(sentence_words, claim_words) >= 0.4
                or _overlap_ratio(claim_words, sentence_words) >= 0.35
            ):
                covered = True
                break
        if not covered:
            uncovered.append(sentence)
    return uncovered


def _heading_only(text: str) -> bool:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if not lines:
        return True
    return all(line.startswith("#") for line in lines)


def parse_markdown_sections(markdown_text: str) -> list[ParsedSection]:
    """Split an article into heading blocks, skipping a title-only preamble."""
    lines = (markdown_text or "").splitlines()
    sections: list[ParsedSection] = []
    current_heading = ""
    current_lines: list[str] = []
    started = False

    def flush() -> None:
        body = "\n".join(current_lines).strip()
        if not body:
            return
        heading = current_heading or "Introduction"
        if heading.lower() in {"sources", "article"} and _heading_only(body):
            return
        if heading.lower() == "sources":
            return
        if _heading_only(body):
            return
        if not started and _heading_only(body):
            return
        sections.append(
            ParsedSection(
                section_id="",
                heading=heading,
                text=body,
            )
        )

    for line in lines:
        if line.startswith("# ") and not started and not current_heading:
            current_lines.append(line)
            continue
        if line.startswith("## "):
            flush()
            started = True
            current_heading = line[3:].strip() or "Section"
            current_lines = [line]
            continue
        current_lines.append(line)
    flush()
    return sections


def split_article_sections(markdown_text: str) -> list[tuple[str, str]]:
    return [(section.heading, section.text) for section in parse_markdown_sections(markdown_text)]


def _slug_heading(heading: str, index: int) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "-" for ch in heading)
    cleaned = "-".join(part for part in cleaned.split("-") if part)
    return cleaned[:40] or f"section-{index}"


def assign_section_ids(
    parsed: list[ParsedSection],
    *,
    outline: dict[str, Any] | ArticleOutline | None = None,
    generated_sections: list[dict[str, Any]] | None = None,
) -> list[ParsedSection]:
    outline_sections = []
    if outline:
        model = outline if isinstance(outline, ArticleOutline) else ArticleOutline.model_validate(outline)
        outline_sections = model.all_sections()
    generated = list(generated_sections or [])
    used_ids: set[str] = set()
    assigned: list[ParsedSection] = []

    def take_id(preferred: str, heading: str, index: int) -> str:
        candidate = preferred or _slug_heading(heading, index)
        unique = candidate
        suffix = 2
        while unique in used_ids:
            unique = f"{candidate}-{suffix}"
            suffix += 1
        used_ids.add(unique)
        return unique

    for index, section in enumerate(parsed, start=1):
        heading_key = section.heading.strip().lower()
        matched_id = ""
        for item in generated:
            item_heading = str(item.get("heading") or "").strip().lower()
            item_id = str(item.get("section_id") or "")
            if item_heading == heading_key and item_id and item_id not in used_ids:
                matched_id = item_id
                break
        if not matched_id:
            for item in outline_sections:
                if item.heading.strip().lower() == heading_key and item.section_id not in used_ids:
                    matched_id = item.section_id
                    break
        assigned.append(
            ParsedSection(
                section_id=take_id(matched_id, section.heading, index),
                heading=section.heading,
                text=section.text,
            )
        )
    return assigned


def drop_duplicate_sections(sections: list[ParsedSection]) -> list[ParsedSection]:
    unique: list[ParsedSection] = []
    seen_hashes: set[str] = set()
    seen_ids: set[str] = set()
    for section in sections:
        digest = stable_hash(section.text)
        if section.section_id in seen_ids or digest in seen_hashes:
            continue
        seen_ids.add(section.section_id)
        seen_hashes.add(digest)
        unique.append(section)
    return unique


def resolve_verification_sections(
    article_markdown: str,
    *,
    outline: dict[str, Any] | ArticleOutline | None = None,
    generated_sections: list[dict[str, Any]] | None = None,
) -> list[ParsedSection]:
    parsed = []
    for section in parse_markdown_sections(article_markdown):
        if _heading_only(section.text):
            continue
        if section.heading.strip().lower() == "article" and _heading_only(section.text):
            continue
        parsed.append(section)
    assigned = assign_section_ids(
        parsed,
        outline=outline,
        generated_sections=generated_sections,
    )
    return drop_duplicate_sections(assigned)


def _relevant_excerpt(content: str, section_text: str, limit: int = 1200) -> str:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", content or "") if part.strip()]
    if not paragraphs and content:
        paragraphs = [content.strip()]
    section_words = significant_words(section_text)
    scored: list[tuple[int, str]] = []
    for paragraph in paragraphs:
        score = len(significant_words(paragraph) & section_words)
        if score:
            scored.append((score, paragraph))
    scored.sort(key=lambda item: item[0], reverse=True)
    chosen: list[str] = []
    size = 0
    for _score, paragraph in scored:
        if size >= limit:
            break
        remaining = limit - size
        excerpt = paragraph if len(paragraph) <= remaining else truncate_text(paragraph, remaining)
        chosen.append(excerpt)
        size += len(excerpt)
    if chosen:
        return "\n\n".join(chosen)
    return truncate_text(content or "", min(limit, 800))


def select_section_sources(
    section_text: str,
    sources: list[dict[str, Any]],
    planned_source_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    cited = extract_citation_ids(section_text)
    preferred_ids = cited or list(planned_source_ids or [])
    selected = [source for source in sources if source.get("source_id") in set(preferred_ids)]
    if selected:
        return selected
    section_words = significant_words(section_text)
    scored: list[tuple[int, dict[str, Any]]] = []
    for source in sources:
        blob = " ".join(source.get("findings") or []) + " " + (source.get("content") or "")[:2000]
        score = len(significant_words(blob) & section_words)
        if score:
            scored.append((score, source))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [source for _score, source in scored[:3]]


def evidence_for_section(
    section_text: str,
    sources: list[dict[str, Any]],
    planned_source_ids: list[str] | None = None,
) -> str:
    selected = select_section_sources(section_text, sources, planned_source_ids)
    if not selected:
        # Keep evidence scoped. Do not dump every complete research source.
        selected = sources[:3]
    blocks = []
    for source in selected:
        excerpt = _relevant_excerpt(source.get("content") or "", section_text)
        blocks.append(
            f"{source.get('source_id')}: {source.get('title')} ({source.get('url')})\n"
            f"Findings: {'; '.join(source.get('findings') or [])}\n"
            f"Excerpt:\n{excerpt}"
        )
    return "\n\n".join(blocks)


def _planned_source_ids(
    section_id: str,
    heading: str,
    outline: dict[str, Any] | ArticleOutline | None,
) -> list[str]:
    if not outline:
        return []
    model = outline if isinstance(outline, ArticleOutline) else ArticleOutline.model_validate(outline)
    for section in model.all_sections():
        if section.section_id == section_id or section.heading.strip().lower() == heading.strip().lower():
            return list(section.source_ids)
    return []


def _evidence_for_claim(claim: FactCheckClaim, sources: list[dict[str, Any]]) -> str:
    selected_ids = set(claim.source_ids)
    selected = [source for source in sources if source.get("source_id") in selected_ids]
    if not selected:
        selected = sources[:3]
    parts = []
    for source in selected:
        findings = "; ".join(source.get("findings") or [])
        excerpt = _relevant_excerpt(source.get("content") or "", claim.claim, limit=500)
        parts.append(f"{source.get('source_id')}: {findings} Excerpt: {excerpt}")
    return " | ".join(parts)


def format_section_feedback(
    section_id: str,
    revision_items: list[RevisionClaimFeedback] | list[dict[str, Any]],
) -> str:
    lines: list[str] = []
    for item in revision_items:
        data = item if isinstance(item, dict) else item.model_dump()
        if data.get("section_id") != section_id:
            continue
        correction = (data.get("suggested_correction") or "").strip()
        if not correction:
            correction = (
                "Remove this claim if it cannot be corrected using the existing evidence."
            )
        lines.append(
            "\n".join(
                [
                    f"Section ID: {data.get('section_id')}",
                    f"Original claim: {data.get('claim')}",
                    f"Verification status: {data.get('status')}",
                    f"Reason: {data.get('reason')}",
                    f"Relevant source evidence: {data.get('evidence') or 'None provided.'}",
                    f"Suggested correction or removal: {correction}",
                ]
            )
        )
    return "\n\n".join(lines)


def check_section(
    *,
    topic: str,
    section_id: str,
    section_heading: str,
    section_text: str,
    sources: list[dict[str, Any]],
    planned_source_ids: list[str] | None = None,
) -> SectionFactCheck:
    valid_ids = {source.get("source_id") for source in sources if source.get("source_id")}
    invalid_ids = validate_citations(section_text, valid_ids)
    evidence = evidence_for_section(section_text, sources, planned_source_ids)
    prompt = load_prompt("fact_checker.txt")
    user_prompt = (
        f"Topic: {topic}\n"
        f"Section ID: {section_id}\n"
        f"Article section: {section_heading}\n"
        f"Valid source IDs: {', '.join(sorted(valid_ids))}\n\n"
        "Section text:\n"
        f"{section_text}\n\n"
        f"{wrap_untrusted_content('RESEARCH EVIDENCE', evidence)}\n\n"
        "Verify every factual claim that appears in this section text. "
        "Do not verify statements that appear only in the research evidence. "
        "A citation is not enough; the source content must support the claim. "
        "Report missing citations and invalid source IDs. "
        "Keep explanations concise."
    )
    result = invoke_structured(
        model_name=FACT_CHECKER_MODEL,
        temperature=FACT_CHECKER_TEMPERATURE,
        schema=SectionFactCheck,
        system_prompt=prompt,
        user_prompt=user_prompt,
        agent_name="fact_checker",
    )
    kept_claims: list[FactCheckClaim] = []
    invented = 0
    for claim in result.claims:
        claim.section = section_heading
        claim.section_id = section_id
        claim.source_ids = [sid for sid in claim.source_ids if sid]
        if claim_appears_in_section(claim.claim, section_text):
            kept_claims.append(claim)
        else:
            invented += 1
    result.claims = kept_claims
    uncovered = uncovered_section_sentences(section_text, kept_claims)
    if uncovered and not _heading_only(section_text):
        result.notes = (
            (result.notes + " " if result.notes else "")
            + "Some article sentences were not covered by the verification results."
        ).strip()
        for sentence in uncovered:
            result.missing_citations.append(
                f"Unverified article sentence: {sentence}"
            )
    elif result.claims and not kept_claims and not _heading_only(section_text):
        result.notes = (
            (result.notes + " " if result.notes else "")
            + "The checker returned claims that are not present in this section."
        ).strip()
        result.missing_citations.append(
            "Section claims were not verified because the checker returned unrelated claims."
        )
    for source_id in invalid_ids:
        if source_id not in result.invalid_source_ids:
            result.invalid_source_ids.append(source_id)
    if invented and not result.claims and _heading_only(section_text):
        result.missing_citations = []
    return result


def _section_failed(section_result: SectionFactCheck) -> bool:
    failed_claims = [
        claim
        for claim in section_result.claims
        if claim.status in {"unsupported", "contradicted"}
    ]
    return bool(
        failed_claims
        or section_result.missing_citations
        or section_result.invalid_source_ids
    )


def _cache_entry_reusable(
    cached: dict[str, Any] | None,
    *,
    content_hash: str,
    evidence_hash: str,
) -> bool:
    if not cached:
        return False
    if cached.get("status") != "passed":
        return False
    return (
        cached.get("content_hash") == content_hash
        and cached.get("evidence_hash") == evidence_hash
    )


def _consistency_issues(claims: list[FactCheckClaim]) -> list[str]:
    grouped: dict[str, list[FactCheckClaim]] = {}
    for claim in claims:
        key = " ".join(sorted(significant_words(claim.claim)))
        if not key:
            continue
        grouped.setdefault(key, []).append(claim)
    issues: list[str] = []
    for group in grouped.values():
        statuses = {item.status for item in group}
        if len(statuses) > 1:
            issues.append(
                "Cross-section inconsistency: "
                f"'{group[0].claim}' was classified differently in multiple sections."
            )
    return issues


def run_fact_checker(
    *,
    topic: str,
    article_markdown: str,
    sources: list[dict[str, Any]],
    log: ProgressCallback | None = None,
    should_cancel: CancelCallback | None = None,
    outline: dict[str, Any] | ArticleOutline | None = None,
    generated_sections: list[dict[str, Any]] | None = None,
    verification_cache: dict[str, Any] | None = None,
    stage: str = "initial",
) -> FactCheckResult:
    started = time.perf_counter()
    claims: list[FactCheckClaim] = []
    missing: list[str] = []
    invalid: list[str] = []
    issues: list[str] = []
    sections_to_revise: list[str] = []
    revision_items: list[RevisionClaimFeedback] = []
    cache = dict(verification_cache or {})
    next_cache: dict[str, Any] = {}
    modified_sections = 0
    reused_results = 0

    valid_ids = {source.get("source_id") for source in sources if source.get("source_id")}
    article_invalid = validate_citations(article_markdown, valid_ids)
    invalid.extend(article_invalid)

    sections = resolve_verification_sections(
        article_markdown,
        outline=outline,
        generated_sections=generated_sections,
    )

    for section in sections:
        if should_cancel and should_cancel():
            from exceptions import GenerationCancelledError

            raise GenerationCancelledError()
        planned_ids = _planned_source_ids(section.section_id, section.heading, outline)
        evidence = evidence_for_section(section.text, sources, planned_ids)
        content_digest = stable_hash(section.text)
        evidence_digest = stable_hash(evidence)
        cached = cache.get(section.section_id)
        if _cache_entry_reusable(
            cached,
            content_hash=content_digest,
            evidence_hash=evidence_digest,
        ):
            reused_results += 1
            if log:
                log(f"Reusing verification for section: {section.heading}")
            section_claims = [
                FactCheckClaim.model_validate(item) for item in cached.get("claims") or []
            ]
            section_missing = list(cached.get("missing_citations") or [])
            section_invalid = list(cached.get("invalid_source_ids") or [])
            section_result = SectionFactCheck(
                claims=section_claims,
                missing_citations=section_missing,
                invalid_source_ids=section_invalid,
            )
            next_cache[section.section_id] = cached
        else:
            modified_sections += 1
            if log:
                log(f"Fact-checking section: {section.heading}")
            section_result = check_section(
                topic=topic,
                section_id=section.section_id,
                section_heading=section.heading,
                section_text=section.text,
                sources=sources,
                planned_source_ids=planned_ids,
            )
            failed = _section_failed(section_result)
            next_cache[section.section_id] = {
                "section_id": section.section_id,
                "content_hash": content_digest,
                "evidence_hash": evidence_digest,
                "status": "failed" if failed else "passed",
                "claims": [claim.model_dump() for claim in section_result.claims],
                "missing_citations": list(section_result.missing_citations),
                "invalid_source_ids": list(section_result.invalid_source_ids),
            }

        claims.extend(section_result.claims)
        missing.extend(section_result.missing_citations)
        for source_id in section_result.invalid_source_ids:
            if source_id not in invalid:
                invalid.append(source_id)
        failed_claims = [
            claim
            for claim in section_result.claims
            if claim.status in {"unsupported", "contradicted"}
        ]
        if failed_claims or section_result.missing_citations or section_result.invalid_source_ids:
            if section.section_id not in sections_to_revise:
                sections_to_revise.append(section.section_id)
            for claim in failed_claims:
                issues.append(
                    f"{section.section_id}: {claim.status} claim — {claim.claim}. {claim.explanation}"
                )
                revision_items.append(
                    RevisionClaimFeedback(
                        section_id=section.section_id,
                        section=section.heading,
                        claim=claim.claim,
                        status=claim.status,
                        reason=claim.explanation,
                        evidence=_evidence_for_claim(claim, sources),
                        suggested_correction=claim.suggested_correction
                        or "Remove this claim if it cannot be corrected using the existing evidence.",
                    )
                )
            for item in section_result.missing_citations:
                uncovered_sentence = item.startswith("Unverified article sentence:")
                reason = (
                    "The article sentence was not covered by a verification result."
                    if uncovered_sentence
                    else "The factual claim is missing a citation."
                )
                issues.append(
                    f"{section.section_id}: "
                    + ("uncovered sentence — " if uncovered_sentence else "missing citation — ")
                    + item
                )
                revision_items.append(
                    RevisionClaimFeedback(
                        section_id=section.section_id,
                        section=section.heading,
                        claim=item,
                        status="unsupported",
                        reason=reason,
                        evidence="",
                        suggested_correction=(
                            "Remove this sentence if it cannot be supported by existing evidence."
                            if uncovered_sentence
                            else "Add a citation only if the existing evidence supports the claim; "
                            "otherwise remove the claim."
                        ),
                    )
                )
            for source_id in section_result.invalid_source_ids:
                issues.append(f"{section.section_id}: invalid source identifier {source_id}")
                revision_items.append(
                    RevisionClaimFeedback(
                        section_id=section.section_id,
                        section=section.heading,
                        claim=f"Invalid source identifier {source_id}",
                        status="unsupported",
                        reason="The section cites a source ID that is not in the research results.",
                        evidence="",
                        suggested_correction="Replace the invalid citation or remove the claim.",
                    )
                )

    consistency = _consistency_issues(claims)
    if consistency:
        issues.extend(consistency)
        for section in sections:
            if section.section_id not in sections_to_revise:
                sections_to_revise.append(section.section_id)

    unsupported_claims = [claim for claim in claims if claim.status == "unsupported"]
    contradicted_claims = [claim for claim in claims if claim.status == "contradicted"]
    supported_claims = [claim for claim in claims if claim.status == "supported"]
    passed = (
        not unsupported_claims
        and not contradicted_claims
        and not missing
        and not invalid
        and not consistency
    )
    duration = round(time.perf_counter() - started, 2)
    stats = VerificationStats(
        supported_claims=len(supported_claims),
        unsupported_claims=len(unsupported_claims),
        contradicted_claims=len(contradicted_claims),
        modified_sections=modified_sections,
        reused_results=reused_results,
        verification_duration_seconds=duration,
    )
    if log:
        log(
            "Verification summary: "
            f"supported={stats.supported_claims}, "
            f"unsupported={stats.unsupported_claims}, "
            f"contradicted={stats.contradicted_claims}, "
            f"modified_sections={stats.modified_sections}, "
            f"reused_results={stats.reused_results}, "
            f"duration={stats.verification_duration_seconds}s"
        )
        if stage == "final":
            log("Final verification completed, including cross-section consistency.")
        if not passed:
            if issues:
                for issue in issues:
                    log(f"Verification failure: {issue}")
            else:
                log(
                    "Verification failure: the article did not pass, "
                    "but no specific issue was recorded."
                )

    feedback_lines = [
        format_section_feedback(item.section_id, [item]) for item in revision_items
    ]
    feedback_lines = [line for line in feedback_lines if line]
    if not passed:
        feedback_lines.append(
            "Correct or remove every unsupported or contradicted claim. "
            "Remove a claim when the existing evidence cannot support it. "
            "Do not rewrite already verified sections."
        )
    # Drop cache entries for sections that no longer exist.
    return FactCheckResult(
        passed=passed,
        claims=claims,
        issues=issues,
        missing_citations=missing,
        invalid_source_ids=invalid,
        revision_feedback="\n\n".join(feedback_lines),
        revision_items=revision_items,
        sections_to_revise=sections_to_revise,
        verification_stats=stats,
        verification_cache=next_cache,
    )
