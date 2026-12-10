"""TDD tests for snapshot coverage stats, batch claim extraction, review queue, and exp plan."""

from __future__ import annotations

import json
from pathlib import Path

from ai_arch_kb.config import SystemConfig
from ai_arch_kb.desktop.controller import DesktopController
from ai_arch_kb.ingest.arxiv_fetcher import filter_paper_github_urls
from ai_arch_kb.ingest.extractor import ClaimExtractorProtocol
from ai_arch_kb.ingest.validator import ClaimValidator, ReviewQueue
from ai_arch_kb.schemas import (
    Anchor,
    ChallengeReport,
    ClaimRecord,
    SavedChallengeReport,
    ValidationOutcome,
)


def test_filter_paper_github_urls_drops_arxiv_and_latexml_boilerplate() -> None:
    raw = [
        "https://github.com/brucemiller/LaTeXML",
        "https://github.com/arXiv/html_feedback",
        "https://github.com/Dao-AILab/flash-attention",
        "https://github.com/tkipf/gcn",
    ]
    cleaned = filter_paper_github_urls(raw)
    assert cleaned == [
        "https://github.com/Dao-AILab/flash-attention",
        "https://github.com/tkipf/gcn",
    ]


def test_review_queue_reject_and_controller_approve_clean_claims(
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
    ctrl.ingest_local_html("2502.00001", html_file)

    # 1 clean claim + 1 claim with numeric mismatch (99.9% vs 93.3%)
    clean = ClaimRecord(
        claim_id="c-clean",
        paper_id="2502.00001",
        claim_type="result",
        mechanism="MLA compresses KV cache",
        result="93.3% KV cache reduction",
        source_anchor="sec-intro",
        scale_boundary="7B",
    )
    noisy = ClaimRecord(
        claim_id="c-noisy",
        paper_id="2502.00001",
        claim_type="result",
        mechanism="MLA compresses KV cache",
        result="99.9% KV cache reduction",
        source_anchor="sec-intro",
        scale_boundary="7B",
    )
    ctrl.validate_and_enqueue_claim("2502.00001", clean)
    ctrl.validate_and_enqueue_claim("2502.00001", noisy)

    # Batch approve clean only -> approves c-clean, leaves c-noisy pending
    approved_ids = ctrl.approve_clean_claims()
    assert approved_ids == ["c-clean"]
    assert ctrl.get_status()["indexed_claims"] == 1

    # Reject c-noisy removes it from review queue
    ctrl.reject_claim("c-noisy")
    remaining = ctrl.list_review_queue()
    assert [i.claim.claim_id for i in remaining] == ["c-clean"]
    assert isinstance(ReviewQueue(cfg.review_queue_path), ReviewQueue)
    assert isinstance(ClaimValidator(), ClaimValidator)


class _BatchStubExtractor(ClaimExtractorProtocol):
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
                claim_id=f"{paper_id}-b1",
                paper_id=paper_id,
                claim_type="result",
                mechanism="MLA compresses KV cache",
                result="93.3% KV cache reduction",
                source_anchor="sec-intro",
                scale_boundary="7B",
            )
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


def test_batch_extract_snapshot_stats_and_experiment_from_challenge(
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
    ctrl.ingest_local_html("2502.00001", html_file)

    # Seed a real GitHub URL + a boilerplate URL in meta.json
    meta_path = cfg.sources_dir / "2502.00001" / "meta.json"
    with ctrl.permissions.writable_scope("seed gh urls"):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["github_urls"] = [
            "https://github.com/brucemiller/LaTeXML",
            "https://github.com/Dao-AILab/flash-attention",
        ]
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

    stats = ctrl.get_code_snapshot_stats()
    assert stats["papers_with_repo"] == 1
    assert stats["papers_pulled"] == 0
    assert stats["unique_repos"] == 1
    assert stats["pulled_repos"] == 0

    # Batch extract claims across papers
    batch = ctrl.batch_extract_claims(limit=5, extractor=_BatchStubExtractor())
    assert batch["processed"] == 1
    assert batch["queued_total"] == 1
    assert batch["failed"] == {}

    # Create experiment workspace directly from a SavedChallengeReport
    saved_rep = SavedChallengeReport(
        research_direction="Test MLA on 10M CPU",
        report=ChallengeReport(
            feasibility="Conditionally feasible.",
            conflicts=["7B vs 10M gap."],
            counter_arguments=["Projection overhead at short seq."],
            small_scale_experiment_plan=["Benchmark MHA vs MLA at seq=512 on 4 threads."],
            cited_claim_ids=["2502.00001-b1"],
        ),
        json_path=str(temp_runtime / "reports" / "rep.json"),
        markdown_path=str(temp_runtime / "reports" / "rep.md"),
    )
    exp_dir = ctrl.create_experiment_from_challenge(saved_rep)
    assert exp_dir.exists()
    plan_file = exp_dir / "PLAN.md"
    assert plan_file.exists()
    plan_text = plan_file.read_text(encoding="utf-8")
    assert "Test MLA on 10M CPU" in plan_text
    assert "Benchmark MHA vs MLA at seq=512 on 4 threads." in plan_text
