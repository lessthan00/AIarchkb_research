"""Tests for claim schema validation, hard anchor checks, and review queue gating."""

from __future__ import annotations

from pathlib import Path

from ai_arch_kb.ingest.html_parser import parse_paper_html
from ai_arch_kb.ingest.validator import ClaimValidator, ReviewQueue
from ai_arch_kb.schemas import ClaimRecord


def test_validator_rejects_missing_source_anchor(sample_html: str) -> None:
    parsed = parse_paper_html(sample_html, paper_id="2502.00001")
    validator = ClaimValidator()

    bad_claim = ClaimRecord(
        claim_id="c-bad-1",
        paper_id="2502.00001",
        claim_type="result",
        mechanism="MLA latent KV compression",
        result="Reduces KV cache by 93.3%",
        source_anchor="sec-nonexistent",
        scale_boundary="7B model, 2T tokens",
    )

    outcome = validator.validate(bad_claim, parsed.anchors)
    assert outcome.accepted is False
    assert "source_anchor" in outcome.rejection_reason.lower()


def test_validator_highlights_numeric_mismatch_and_gates_review_queue(
    sample_html: str,
    temp_runtime: Path,
) -> None:
    parsed = parse_paper_html(sample_html, paper_id="2502.00001")
    validator = ClaimValidator()

    # Valid anchor, but claims 99.9% instead of 93.3% -> accepted to human review with highlight warning
    claim_with_mismatch = ClaimRecord(
        claim_id="c-warn-1",
        paper_id="2502.00001",
        claim_type="result",
        mechanism="MLA compresses KV cache",
        result="Reduces KV cache by 99.9%",
        source_anchor="sec-intro",
        scale_boundary="7B model, 128K context",
    )

    outcome = validator.validate(claim_with_mismatch, parsed.anchors)
    assert outcome.accepted is True
    assert len(outcome.numeric_mismatches) >= 1
    assert "99.9%" in outcome.numeric_mismatches[0]

    queue = ReviewQueue(temp_runtime / "staging" / "review_queue.json")
    item = queue.enqueue(claim_with_mismatch, outcome)
    assert item.approved is False
    assert len(queue.list_approved()) == 0

    queue.approve(item.claim.claim_id, reviewer_note="Verified against HTML")
    approved = queue.list_approved()
    assert len(approved) == 1
    assert approved[0].claim.claim_id == "c-warn-1"
