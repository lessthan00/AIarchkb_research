"""TDD tests for full-paper validation, batch heterogeneous AI audit, and one-click pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ai_arch_kb.config import SystemConfig, build_provider_preset_settings
from ai_arch_kb.desktop.controller import DesktopController
from ai_arch_kb.ingest.extractor import ClaimExtractorProtocol
from ai_arch_kb.ingest.reviewer import ClaimAuditorProtocol, DeepSeekClaimAuditor
from ai_arch_kb.ingest.validator import ClaimValidator, extract_matching_paper_excerpts
from ai_arch_kb.ledger import BudgetLedger
from ai_arch_kb.schemas import (
    Anchor,
    ClaimAuditDecision,
    ClaimRecord,
    ReviewItem,
    ValidationOutcome,
)

_SAMPLE_FULL_PAPER_MD = """# Playing Atari with Deep Reinforcement Learning

## 1 Introduction
We present the first deep learning model to successfully learn control policies directly
from high-dimensional sensory input using reinforcement learning.

## 4.1 Preprocessing and Model Architecture
The input to the neural network consists of an 84x84x4 image produced by phi.
The first hidden layer convolves 16 filters of 8x8 with stride 4 with the input image and
applies a rectifier nonlinearity. The second hidden layer convolves 32 filters of 4x4 with
stride 2, again followed by a rectifier nonlinearity. The final hidden layer is fully-connected
and consists of 256 rectifier units. The output layer is a fully-connected linear layer with a
single output for each valid action. The number of valid actions varied between 4 and 18 on
the games we considered.

## 5 Experiments
Our DQN agent outperforms all previous approaches on six of the seven games and surpasses
a human expert on three of them.
"""


def test_validate_against_paper_matches_real_paragraphs_and_catches_hallucinations() -> None:
    validator = ClaimValidator()
    good_claim = ClaimRecord(
        claim_id="1312.5602-c5",
        paper_id="1312.5602",
        claim_type="mechanism",
        mechanism=(
            "DQN uses 84x84x4 input, 16 filters of 8x8 stride 4, "
            "32 filters of 4x4 stride 2, and 256 rectifier units."
        ),
        result="Number of valid actions varied between 4 and 18 across games.",
        source_anchor="Section 4.1",  # Human-readable section name, no LaTeXML ID needed
        scale_boundary="7 Atari 2600 games; 4 to 18 actions",
    )
    outcome = validator.validate_against_paper(good_claim, _SAMPLE_FULL_PAPER_MD)
    assert outcome.accepted is True
    assert outcome.numeric_mismatches == []
    assert "4.1 Preprocessing and Model Architecture" in outcome.source_excerpt
    assert "256 rectifier units" in outcome.source_excerpt

    hallucinated = good_claim.model_copy(
        update={
            "claim_id": "1312.5602-bad",
            "result": "Achieved 99.7% win rate across 500 games.",
        }
    )
    bad_out = validator.validate_against_paper(hallucinated, _SAMPLE_FULL_PAPER_MD)
    assert bad_out.accepted is True
    assert "99.7%" in bad_out.numeric_mismatches
    assert "500" in bad_out.numeric_mismatches

    excerpt = extract_matching_paper_excerpts(_SAMPLE_FULL_PAPER_MD, good_claim, max_chars=800)
    assert "84x84x4" in excerpt


def test_batch_full_paper_auditor_sends_full_paper_in_single_call(tmp_path: Path) -> None:
    captured_calls: list[dict[str, Any]] = []

    def _fake_create(**kwargs: Any) -> Any:
        captured_calls.append(kwargs)
        payload = {
            "decisions": [
                {
                    "claim_id": "c-1",
                    "verdict": "approve",
                    "reason": "与 4.1 节网络结构参数完全一致。",
                },
                {
                    "claim_id": "c-2",
                    "verdict": "reject",
                    "reason": "原文未提及 99.7% 胜率，属于幻觉。",
                },
                {
                    "claim_id": "c-3",
                    "verdict": "needs_human",
                    "reason": "实验边界表述略模糊，建议人工确认。",
                },
            ]
        }
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
            usage=SimpleNamespace(prompt_tokens=1800, completion_tokens=160),
        )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create))
    )
    ledger = BudgetLedger(ledger_dir=tmp_path / "ledger")
    auditor = DeepSeekClaimAuditor(
        api_key="sk-test",
        model="glm-5.3",
        ledger=ledger,
        client=fake_client,
        reasoning_effort="low",
    )

    items = [
        ReviewItem(
            claim=ClaimRecord(
                claim_id=f"c-{i}",
                paper_id="1312.5602",
                claim_type="result",
                mechanism="DQN conv net",
                result=f"Result {i}",
                source_anchor="Section 4.1",
                scale_boundary="Atari",
            ),
            validation=ValidationOutcome(claim_id=f"c-{i}", accepted=True),
        )
        for i in (1, 2, 3)
    ]

    decisions = auditor.audit_paper_batch(items=items, paper_markdown=_SAMPLE_FULL_PAPER_MD)
    # All 3 claims audited in ONE single API call with the full paper.md in the prompt
    assert len(captured_calls) == 1
    sent_text = " ".join(str(m["content"]) for m in captured_calls[0]["messages"])
    assert "256 rectifier units" in sent_text
    assert "six of the seven games" in sent_text
    assert captured_calls[0]["reasoning_effort"] == "low"

    assert decisions["c-1"].verdict == "approve"
    assert decisions["c-2"].verdict == "reject"
    assert decisions["c-3"].verdict == "needs_human"
    assert ledger.get_snapshot()["total_calls"] == 1


class _FullPaperStubExtractor(ClaimExtractorProtocol):
    def extract_claims(
        self,
        paper_id: str,
        title: str,
        markdown: str,
        anchors: list[Anchor],
        source_priority: int = 1,
        max_claims: int = 8,
    ) -> list[ClaimRecord]:
        return [
            ClaimRecord(
                claim_id=f"{paper_id}-ok",
                paper_id=paper_id,
                claim_type="mechanism",
                mechanism="DQN 84x84x4 input with 256 rectifier units",
                result="Actions varied between 4 and 18",
                source_anchor="Section 4.1",
                scale_boundary="7 Atari games",
            ),
            ClaimRecord(
                claim_id=f"{paper_id}-bad",
                paper_id=paper_id,
                claim_type="result",
                mechanism="Hallucinated claim",
                result="99.7% win rate",
                source_anchor="Section 5",
                scale_boundary="500 games",
            ),
            ClaimRecord(
                claim_id=f"{paper_id}-ambig",
                paper_id=paper_id,
                claim_type="boundary",
                mechanism="Surpasses human expert",
                result="Surpasses human expert on three games",
                source_anchor="Section 5",
                scale_boundary="Atari",
            ),
        ]

    def retry_rejected_claims(
        self,
        paper_id: str,
        title: str,
        markdown: str,
        anchors: list[Anchor],
        rejected: list[tuple[ClaimRecord, ValidationOutcome]],
        source_priority: int = 1,
    ) -> list[ClaimRecord]:
        return []


class _BatchStubAuditor(ClaimAuditorProtocol):
    def __init__(self) -> None:
        self.received_paper_md = ""
        self.batch_calls = 0

    def audit(self, item: ReviewItem, paper_markdown: str = "") -> ClaimAuditDecision:
        raise AssertionError("Should prefer audit_paper_batch when available")

    def audit_paper_batch(
        self,
        items: list[ReviewItem],
        paper_markdown: str,
    ) -> dict[str, ClaimAuditDecision]:
        self.batch_calls += 1
        self.received_paper_md = paper_markdown
        out: dict[str, ClaimAuditDecision] = {}
        for it in items:
            cid = it.claim.claim_id
            if cid.endswith("-ok"):
                out[cid] = ClaimAuditDecision(verdict="approve", reason="原文完全支持")
            elif cid.endswith("-bad"):
                out[cid] = ClaimAuditDecision(verdict="reject", reason="原文无 99.7% 数据")
            else:
                out[cid] = ClaimAuditDecision(verdict="needs_human", reason="需人工确认边界")
        return out


def test_one_click_extract_and_audit_paper_end_to_end(
    temp_runtime: Path,
    temp_external_store: Path,
    sample_html: str,
) -> None:
    cfg = SystemConfig(
        runtime_root=temp_runtime,
        external_store_root=temp_external_store,
        max_cpu_threads=4,
    )
    ctrl = DesktopController(cfg)
    ctrl.initialize_system()
    html_file = temp_runtime / "p.html"
    html_file.write_text(sample_html, encoding="utf-8")
    ctrl.ingest_local_html("1312.5602", html_file)
    ctrl.save_edited_paper_markdown("1312.5602", _SAMPLE_FULL_PAPER_MD)

    auditor = _BatchStubAuditor()
    res = ctrl.extract_and_audit_paper(
        paper_id="1312.5602",
        max_claims=8,
        auto_apply=True,
        extractor=_FullPaperStubExtractor(),
        auditor=auditor,
    )
    assert auditor.batch_calls == 1
    assert "256 rectifier units" in auditor.received_paper_md
    assert res["extracted"] == 3
    assert res["approved"] == ["1312.5602-ok"]
    assert res["rejected"] == ["1312.5602-bad"]
    assert res["needs_human"] == ["1312.5602-ambig"]

    # Approved claim is indexed in LanceDB; rejected claim removed; only needs_human stays pending
    assert ctrl.get_status()["indexed_claims"] == 1
    assert ctrl.get_status()["pending_reviews"] == 1
    pending = [i for i in ctrl.list_review_queue() if not i.approved]
    assert len(pending) == 1
    assert pending[0].claim.claim_id == "1312.5602-ambig"
    assert pending[0].ai_verdict == "needs_human"
    assert "six of the seven games" in pending[0].validation.source_excerpt


def test_opencode_go_preset_supports_heterogeneous_defaults() -> None:
    payload = build_provider_preset_settings(
        preset_id="opencode_go",
        api_key="sk-oc-go",
        model="deepseek-v4.1-flash",
        apply_global=True,
        apply_tier3=True,
        apply_heterogeneous=True,
    )
    assert payload["TIER1_MODEL"] == "deepseek-v4.1-flash"
    assert payload["REVIEW_MODEL"] == "glm-5.3"
    assert payload["TIER3_MODEL"] == "deepseek-v4-pro"
    assert payload["REVIEW_API_KEY"] == "sk-oc-go"
    assert payload["REVIEW_BASE_URL"] == "https://opencode.ai/zen/go/v1"


def test_clear_claims_and_queue_preserves_archived_papers_and_relocks_chassis(
    temp_runtime: Path,
    temp_external_store: Path,
    sample_html: str,
) -> None:
    cfg = SystemConfig(
        runtime_root=temp_runtime,
        external_store_root=temp_external_store,
        max_cpu_threads=4,
    )
    ctrl = DesktopController(cfg)
    ctrl.initialize_system()
    html_file = temp_runtime / "p.html"
    html_file.write_text(sample_html, encoding="utf-8")
    ctrl.ingest_local_html("1312.5602", html_file)
    ctrl.save_edited_paper_markdown("1312.5602", _SAMPLE_FULL_PAPER_MD)

    ctrl.extract_and_audit_paper(
        paper_id="1312.5602",
        auto_apply=True,
        extractor=_FullPaperStubExtractor(),
        auditor=_BatchStubAuditor(),
    )
    assert ctrl.get_status()["indexed_claims"] == 1
    assert ctrl.get_status()["pending_reviews"] == 1

    # Reject all pending removes only unapproved items, preserving indexed LanceDB claims
    removed_pending = ctrl.reject_all_pending_claims()
    assert removed_pending == 1
    assert ctrl.get_status()["pending_reviews"] == 0
    assert ctrl.get_status()["indexed_claims"] == 1

    res = ctrl.clear_claims_and_queue(clear_queue=True)
    assert res["cleared_indexed"] == 1
    assert res["cleared_queue"] == 1
    assert ctrl.get_status()["indexed_claims"] == 0
    assert ctrl.get_status()["pending_reviews"] == 0
    assert ctrl.list_review_queue() == []
    # Archived paper bundle is untouched and chassis is automatically re-locked
    assert ctrl.list_papers() == ["1312.5602"]
    assert ctrl.permissions.is_writable() is False
