"""Core Pydantic v2 schemas for provenance, claims, retrieval, and governance."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field


class PaperMeta(BaseModel):
    paper_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    published: str = ""
    abs_url: str = ""
    html_url: str = ""
    github_urls: list[str] = Field(default_factory=list)
    source_priority: int = Field(default=1, ge=1, le=5)


class Anchor(BaseModel):
    anchor_id: str
    kind: Literal["section", "heading", "formula", "figure", "table"]
    title: str = ""
    text: str
    level: int = 0


class AnomalyWarning(BaseModel):
    code: Literal["EMPTY_SECTION", "BROKEN_FORMULA", "MISSING_FIGURE_REF"]
    anchor_id: str
    message: str


class ParsedPaper(BaseModel):
    paper_id: str
    title: str
    markdown: str
    anchors: list[Anchor]
    warnings: list[AnomalyWarning] = Field(default_factory=list)


class ClaimRecord(BaseModel):
    claim_id: str
    paper_id: str
    claim_type: Literal["principle", "mechanism", "assumption", "result", "boundary"]
    mechanism: str
    result: str
    source_anchor: str
    scale_boundary: str
    source_priority: int = Field(default=1, ge=1, le=5)
    approved: bool = False


class ValidationOutcome(BaseModel):
    claim_id: str
    accepted: bool
    rejection_reason: str = ""
    source_excerpt: str = ""
    numeric_mismatches: list[str] = Field(default_factory=list)
    formula_mismatches: list[str] = Field(default_factory=list)


class ReviewItem(BaseModel):
    claim: ClaimRecord
    validation: ValidationOutcome
    approved: bool = False
    reviewer_note: str = ""
    reviewed_at: str = ""


class ClaimExtractionBatch(BaseModel):
    claims: list[ClaimRecord] = Field(default_factory=list)


class ExtractionReport(BaseModel):
    paper_id: str
    total_extracted: int = 0
    queued_items: list[ReviewItem] = Field(default_factory=list)
    rejected_outcomes: list[ValidationOutcome] = Field(default_factory=list)
    retried_count: int = 0


class RelevantEvidence(BaseModel):
    claim_id: str
    reason: str


class HopJudgment(BaseModel):
    relevant_ids: list[RelevantEvidence] = Field(default_factory=list)
    next_queries: list[str] = Field(default_factory=list)


class MultiHopResult(BaseModel):
    query: str
    hops_executed: int
    degraded_to_hop1: bool = False
    evidence: list[ClaimRecord] = Field(default_factory=list)
    reasons: dict[str, str] = Field(default_factory=dict)
    executed_queries: list[str] = Field(default_factory=list)


class SearchHit(BaseModel):
    claim: ClaimRecord
    rank: int = 1
    bm25_rank: int | None = None
    vector_rank: int | None = None
    cosine_score: float | None = None
    rrf_score: float = 0.0
    reason: str = ""
    source_excerpt: str = ""


class SearchResponse(BaseModel):
    mode: Literal["bm25", "multihop", "hybrid"]
    query: str
    hits: list[SearchHit] = Field(default_factory=list)
    hops_executed: int = 1
    degraded_to_hop1: bool = False
    executed_queries: list[str] = Field(default_factory=list)
    used_fallback: bool = False
    cache_hits: int = 0
    cache_misses: int = 0


class ChallengeReport(BaseModel):
    feasibility: str
    conflicts: list[str] = Field(default_factory=list)
    counter_arguments: list[str] = Field(default_factory=list)
    small_scale_experiment_plan: list[str] = Field(default_factory=list)
    cited_claim_ids: list[str] = Field(default_factory=list)


class SavedChallengeReport(BaseModel):
    research_direction: str
    report: ChallengeReport
    json_path: str
    markdown_path: str
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class LedgerEvent(BaseModel):
    tx_id: str
    event_type: Literal["pre_deduct", "commit", "abort"]
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    day: str = Field(default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%d"))
    model: str
    stage: str
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    actual_cost_usd: float = 0.0
    hop_count: int = 0
    loop_count: int = 0


class ResourceSnapshot(BaseModel):
    exp_id: str
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    cpu_thread_limit: int
    rss_mb: float
    disk_free_gb: dict[str, float]


class CleanupReport(BaseModel):
    exp_id: str
    removed_links: int
    removed_temp_paths: int
    preserved_files: list[str] = Field(default_factory=list)
