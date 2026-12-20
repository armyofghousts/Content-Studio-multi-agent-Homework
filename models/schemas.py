"""Pydantic models used for validation and structured agent outputs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from config import (
    ALLOWED_AUDIENCES,
    ALLOWED_LANGUAGES,
    ALLOWED_STYLES,
    ALLOWED_WORD_COUNTS,
)


LanguageCode = Literal["en", "cs"]
AudienceType = Literal["general", "beginners", "experts"]
StyleType = Literal["informative", "professional", "casual", "storytelling"]
ClaimStatus = Literal["supported", "unsupported", "contradicted"]
ApprovalStatus = Literal["Pending Approval", "Published", "Rejected"]
PipelineStatus = Literal[
    "queued",
    "running",
    "cancelling",
    "cancelled",
    "failed",
    "completed",
]


class GenerationRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=200)
    language: LanguageCode = "en"
    word_count: int = 1000
    audience: AudienceType = "general"
    style: StyleType = "informative"

    @field_validator("topic")
    @classmethod
    def topic_must_have_text(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if len(cleaned) < 3:
            raise ValueError("Topic must contain at least 3 characters.")
        return cleaned

    @field_validator("language")
    @classmethod
    def language_allowed(cls, value: str) -> str:
        if value not in ALLOWED_LANGUAGES:
            raise ValueError("Language must be English or Czech.")
        return value

    @field_validator("word_count")
    @classmethod
    def word_count_allowed(cls, value: int) -> int:
        if value not in ALLOWED_WORD_COUNTS:
            raise ValueError("Word count must be 500, 1000, 1500, or 2000.")
        return value

    @field_validator("audience")
    @classmethod
    def audience_allowed(cls, value: str) -> str:
        if value not in ALLOWED_AUDIENCES:
            raise ValueError("Invalid target audience.")
        return value

    @field_validator("style")
    @classmethod
    def style_allowed(cls, value: str) -> str:
        if value not in ALLOWED_STYLES:
            raise ValueError("Invalid writing style.")
        return value


class SearchQueryPlan(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=3)

    @field_validator("queries")
    @classmethod
    def clean_queries(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in values:
            text = " ".join(item.split())
            if text and text not in cleaned:
                cleaned.append(text)
        if not cleaned:
            raise ValueError("At least one search query is required.")
        return cleaned[:3]


class SearchHit(BaseModel):
    title: str
    url: str
    snippet: str = ""


class SourceAnalysis(BaseModel):
    relevant: bool
    reliable: bool
    title: str = ""
    findings: list[str] = Field(default_factory=list)
    rejection_reason: str = ""


class ResearchSource(BaseModel):
    source_id: str
    title: str
    url: str
    content: str
    findings: list[str] = Field(default_factory=list)


class ResearchResult(BaseModel):
    queries: list[str]
    sources: list[ResearchSource]
    findings: list[str] = Field(default_factory=list)


class OutlineSection(BaseModel):
    section_id: str
    heading: str
    purpose: str = ""
    target_word_count: int = Field(ge=40)
    planned_claims: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)


class ArticleOutline(BaseModel):
    title: str
    introduction: OutlineSection
    sections: list[OutlineSection] = Field(min_length=2)
    conclusion: OutlineSection
    total_word_count: int = Field(ge=100)

    def all_sections(self) -> list[OutlineSection]:
        return [self.introduction, *self.sections, self.conclusion]


class GeneratedSection(BaseModel):
    section_id: str
    heading: str
    markdown: str


class WriterSectionOutput(BaseModel):
    markdown: str


class FactCheckClaim(BaseModel):
    claim: str
    section: str
    section_id: str = ""
    status: ClaimStatus
    source_ids: list[str] = Field(default_factory=list)
    explanation: str
    suggested_correction: str = ""


class SectionFactCheck(BaseModel):
    claims: list[FactCheckClaim] = Field(default_factory=list)
    missing_citations: list[str] = Field(default_factory=list)
    invalid_source_ids: list[str] = Field(default_factory=list)
    notes: str = ""


class RevisionClaimFeedback(BaseModel):
    section_id: str
    section: str = ""
    claim: str
    status: str
    reason: str
    evidence: str = ""
    suggested_correction: str = ""


class VerificationStats(BaseModel):
    supported_claims: int = 0
    unsupported_claims: int = 0
    contradicted_claims: int = 0
    modified_sections: int = 0
    reused_results: int = 0
    verification_duration_seconds: float = 0.0


class FactCheckResult(BaseModel):
    passed: bool
    claims: list[FactCheckClaim] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    missing_citations: list[str] = Field(default_factory=list)
    invalid_source_ids: list[str] = Field(default_factory=list)
    revision_feedback: str = ""
    revision_items: list[RevisionClaimFeedback] = Field(default_factory=list)
    sections_to_revise: list[str] = Field(default_factory=list)
    verification_stats: VerificationStats = Field(default_factory=VerificationStats)
    verification_cache: dict = Field(default_factory=dict)


class EditorOutput(BaseModel):
    markdown: str


class SEOMetadata(BaseModel):
    seo_title: str
    meta_description: str
    slug: str
    keywords: list[str] = Field(min_length=5, max_length=10)
    tags: list[str] = Field(min_length=3, max_length=5)

    @field_validator("slug")
    @classmethod
    def slug_format(cls, value: str) -> str:
        cleaned = value.strip().lower().replace(" ", "-")
        cleaned = "".join(ch for ch in cleaned if ch.isalnum() or ch == "-")
        while "--" in cleaned:
            cleaned = cleaned.replace("--", "-")
        cleaned = cleaned.strip("-")
        if not cleaned:
            raise ValueError("Slug must contain letters or numbers.")
        return cleaned[:80]


class ArticleMetadata(BaseModel):
    article_id: str
    topic: str
    title: str
    language: str
    writing_style: str
    target_audience: str
    target_word_count: int
    actual_word_count: int
    creation_date: str
    approval_status: ApprovalStatus
    seo: SEOMetadata
    langsmith_trace_id: str = ""
    langsmith_trace_url: str = ""
    verified: bool = True


class ReviewRecord(BaseModel):
    fact_check_results: dict = Field(default_factory=dict)
    final_verification_result: dict = Field(default_factory=dict)
    revision_count: int = 0
    revision_history: list[dict] = Field(default_factory=list)
    approval_information: dict = Field(default_factory=dict)


class AgentLogEntry(BaseModel):
    timestamp: str
    agent: str
    message: str
    level: str = "info"
