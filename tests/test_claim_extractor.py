"""Tests for Tier-1 automatic ClaimRecord extraction, hard validation, retry, and ledger."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ai_arch_kb.ingest.arxiv_fetcher import save_source_bundle
from ai_arch_kb.ingest.extractor import (
    ClaimExtractionPipeline,
    ClaimExtractorProtocol,
    DeepSeekClaimExtractor,
)
from ai_arch_kb.ingest.validator import ClaimValidator, ReviewQueue
from ai_arch_kb.ledger import BudgetExceededError, BudgetLedger
from ai_arch_kb.permissions import PermissionController
from ai_arch_kb.schemas import Anchor, ClaimRecord, ValidationOutcome


class _FakeCompletions:
    def __init__(self, responses: list[str], fail: bool = False) -> None:
        self._responses = list(responses)
        self._fail = fail
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self._fail:
            raise RuntimeError("Simulated upstream LLM error")
        content = self._responses.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=1200, completion_tokens=300),
        )


class _FakeOpenAIClient:
    def __init__(self, responses: list[str], fail: bool = False) -> None:
        self.completions = _FakeCompletions(responses, fail=fail)
        self.chat = SimpleNamespace(completions=self.completions)


class _ScriptedExtractor(ClaimExtractorProtocol):
    def __init__(
        self,
        initial: list[ClaimRecord],
        retry_result: list[ClaimRecord],
    ) -> None:
        self.initial = initial
        self.retry_result = retry_result
        self.extract_calls = 0
        self.retry_calls = 0

    def extract_claims(
        self,
        paper_id: str,
        title: str,
        markdown: str,
        anchors: list[Anchor],
        source_priority: int = 1,
        max_claims: int = 8,
    ) -> list[ClaimRecord]:
        self.extract_calls += 1
        return list(self.initial)

    def retry_rejected_claims(
        self,
        paper_id: str,
        title: str,
        markdown: str,
        anchors: list[Anchor],
        rejected: list[tuple[ClaimRecord, ValidationOutcome]],
        source_priority: int = 1,
    ) -> list[ClaimRecord]:
        self.retry_calls += 1
        return list(self.retry_result)


def test_tier1_extractor_rejects_thinking_models() -> None:
    with pytest.raises(ValueError, match="non-thinking"):
        DeepSeekClaimExtractor(api_key="test-key", model="deepseek-reasoner")


def test_deepseek_claim_extractor_uses_json_mode_and_ledger_pre_deduct(
    temp_runtime: Path,
) -> None:
    ledger = BudgetLedger(
        ledger_dir=temp_runtime / "ledger",
        single_call_budget_usd=0.25,
        daily_budget_usd=1.00,
    )
    payload = json.dumps(
        {
            "claims": [
                {
                    "claim_id": "2502.00001-c1",
                    "paper_id": "2502.00001",
                    "claim_type": "result",
                    "mechanism": "MLA compresses KV cache via low-rank projection",
                    "result": "93.3% KV cache reduction",
                    "source_anchor": "sec-intro",
                    "scale_boundary": "7B model, 128K context",
                    "source_priority": 1,
                }
            ]
        }
    )
    fake_client = _FakeOpenAIClient([payload])
    extractor = DeepSeekClaimExtractor(
        api_key="test-key",
        model="deepseek-chat",
        ledger=ledger,
        client=fake_client,
    )
    anchors = [
        Anchor(
            anchor_id="sec-intro",
            kind="section",
            title="1 Introduction",
            text="MLA compresses KV cache by 93.3%.",
            level=1,
        )
    ]

    claims = extractor.extract_claims(
        paper_id="2502.00001",
        title="FlashMLA",
        markdown="# 1 Introduction\nMLA compresses KV cache by 93.3%.",
        anchors=anchors,
    )
    assert len(claims) == 1
    assert claims[0].source_anchor == "sec-intro"
    assert claims[0].approved is False

    # Verify JSON mode & temperature=0.0
    call = fake_client.completions.calls[0]
    assert call["response_format"] == {"type": "json_object"}
    assert call["temperature"] == 0.0

    # Verify ledger committed usage
    snap = ledger.get_snapshot()
    assert snap["total_calls"] == 1
    assert snap["daily_reserved_usd"] == 0.0
    assert snap["daily_spent_usd"] > 0.0


def test_deepseek_claim_extractor_aborts_ledger_on_failure_and_respects_budget(
    temp_runtime: Path,
) -> None:
    ledger = BudgetLedger(
        ledger_dir=temp_runtime / "ledger",
        single_call_budget_usd=0.25,
        daily_budget_usd=1.00,
    )
    failing_client = _FakeOpenAIClient([], fail=True)
    extractor = DeepSeekClaimExtractor(
        api_key="test-key",
        model="deepseek-chat",
        ledger=ledger,
        client=failing_client,
    )
    with pytest.raises(RuntimeError, match="Simulated upstream LLM error"):
        extractor.extract_claims(
            paper_id="2502.00001",
            title="FlashMLA",
            markdown="text",
            anchors=[],
        )
    snap = ledger.get_snapshot()
    assert snap["daily_reserved_usd"] == 0.0
    assert snap["total_calls"] == 0

    # Tiny daily budget triggers BudgetExceededError before calling LLM
    tiny_ledger = BudgetLedger(
        ledger_dir=temp_runtime / "tiny_ledger",
        single_call_budget_usd=0.001,
        daily_budget_usd=0.001,
    )
    blocked_extractor = DeepSeekClaimExtractor(
        api_key="test-key",
        model="deepseek-chat",
        ledger=tiny_ledger,
        client=_FakeOpenAIClient(["{}"]),
    )
    with pytest.raises(BudgetExceededError):
        blocked_extractor.extract_claims(
            paper_id="2502.00001",
            title="FlashMLA",
            markdown="text",
            anchors=[],
        )


def test_pipeline_validates_retries_missing_anchor_once_and_enqueues_valid(
    temp_runtime: Path,
    sample_html: str,
) -> None:
    perm = PermissionController(temp_runtime / "readonly_chassis")
    sources_dir = temp_runtime / "readonly_chassis" / "sources"
    bundle_dir, _parsed = save_source_bundle(
        sources_dir=sources_dir,
        permission_controller=perm,
        paper_id="2502.00001",
        html=sample_html,
    )

    valid_claim = ClaimRecord(
        claim_id="2502.00001-c1",
        paper_id="2502.00001",
        claim_type="result",
        mechanism="MLA compresses KV cache",
        result="93.3% KV cache reduction",
        source_anchor="sec-intro",
        scale_boundary="7B model, 128K context",
    )
    bad_anchor_claim = ClaimRecord(
        claim_id="2502.00001-c2",
        paper_id="2502.00001",
        claim_type="mechanism",
        mechanism="Low-rank projection into d_c = 512",
        result="Projects hidden states to 512-dim latent vector",
        source_anchor="sec-nonexistent",
        scale_boundary="7B model",
    )
    fixed_claim = bad_anchor_claim.model_copy(update={"source_anchor": "sec-method"})
    still_bad_claim = ClaimRecord(
        claim_id="2502.00001-c3",
        paper_id="2502.00001",
        claim_type="result",
        mechanism="Hallucinated claim",
        result="2x faster",
        source_anchor="sec-still-missing",
        scale_boundary="unknown",
    )

    scripted = _ScriptedExtractor(
        initial=[valid_claim, bad_anchor_claim],
        retry_result=[fixed_claim, still_bad_claim],
    )
    queue = ReviewQueue(temp_runtime / "staging" / "review_queue.json")
    pipeline = ClaimExtractionPipeline(
        extractor=scripted,
        validator=ClaimValidator(),
        review_queue=queue,
    )

    report = pipeline.extract_from_bundle(bundle_dir)
    assert scripted.extract_calls == 1
    assert scripted.retry_calls == 1  # Retried exactly once
    assert report.retried_count == 1
    assert len(report.queued_items) == 2
    assert {i.claim.claim_id for i in report.queued_items} == {
        "2502.00001-c1",
        "2502.00001-c2",
    }
    assert len(report.rejected_outcomes) == 1
    assert report.rejected_outcomes[0].claim_id == "2502.00001-c3"

    # Enqueued in review queue as unapproved (human review gate preserved)
    queued = queue.list_all()
    assert len(queued) == 2
    assert all(not item.approved for item in queued)
