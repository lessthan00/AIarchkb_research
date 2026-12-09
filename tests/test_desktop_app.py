"""Tests for the NiceGUI desktop control panel backend controller and workflows."""

from __future__ import annotations

from pathlib import Path

from ai_arch_kb.config import SystemConfig
from ai_arch_kb.desktop.controller import DesktopController
from ai_arch_kb.ingest.extractor import ClaimExtractorProtocol
from ai_arch_kb.retrieval.challenger import DirectionChallenger
from ai_arch_kb.schemas import Anchor, ChallengeReport, ClaimRecord, ValidationOutcome


def test_desktop_controller_full_workflow(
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

    # 1. Status & permission toggle
    status = ctrl.get_status()
    assert status["chassis_writable"] is False
    assert status["indexed_claims"] == 0

    ctrl.set_chassis_writable(True, reason="desktop switch test")
    assert ctrl.get_status()["chassis_writable"] is True
    ctrl.set_chassis_writable(False, reason="desktop relock test")
    assert ctrl.get_status()["chassis_writable"] is False

    # 2. Ingest local HTML paper & inspect dual-source viewer bundle
    html_file = temp_runtime / "incoming.html"
    html_file.write_text(sample_html, encoding="utf-8")
    parsed = ctrl.ingest_local_html("2502.00001", html_file)
    assert len(parsed.anchors) >= 4
    assert "2502.00001" in ctrl.list_papers()

    bundle = ctrl.read_paper_bundle("2502.00001")
    assert "Multi-Head Latent Attention" in bundle["markdown"]
    assert "<section" in bundle["html"]
    assert len(bundle["anchors"]) >= 4

    # 3. Validate & enqueue claim, then approve from desktop review queue
    claim = ClaimRecord(
        claim_id="desk-c1",
        paper_id="2502.00001",
        claim_type="result",
        mechanism="Multi-Head Latent Attention compresses KV cache",
        result="93.3% KV cache reduction",
        source_anchor="sec-intro",
        scale_boundary="7B model, 128K context",
    )
    outcome = ctrl.validate_and_enqueue_claim("2502.00001", claim)
    assert outcome.accepted is True
    assert len(ctrl.list_review_queue()) == 1

    ctrl.approve_claim("desk-c1", reviewer_note="Approved in desktop UI")
    assert ctrl.get_status()["indexed_claims"] == 1

    # 4. Stage-1 BM25 search from desktop UI (while chassis is locked read-only)
    assert ctrl.get_status()["chassis_writable"] is False
    hits = ctrl.search_claims("Multi-Head Latent Attention", limit=5)
    assert len(hits) == 1
    assert hits[0].claim_id == "desk-c1"

    # 5. Experiment workspace create, resource snapshot, and safe cleanup
    exp_dir = ctrl.create_experiment("desk_exp_1")
    assert exp_dir.exists()
    assert "desk_exp_1" in ctrl.list_experiments()
    snap = ctrl.snapshot_resources("desk_exp_1")
    assert snap.cpu_thread_limit == 4
    report = ctrl.cleanup_experiment("desk_exp_1")
    assert report.exp_id == "desk_exp_1"


class _StubExtractor(ClaimExtractorProtocol):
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
                claim_id=f"{paper_id}-auto-1",
                paper_id=paper_id,
                claim_type="result",
                mechanism="MLA compresses KV cache",
                result="93.3% KV cache reduction",
                source_anchor="sec-missing",
                scale_boundary="7B model, 128K context",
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
        return [
            rejected[0][0].model_copy(update={"source_anchor": "sec-intro"}),
        ]


def test_desktop_controller_p1_extract_and_challenge_flow(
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

    html_file = temp_runtime / "incoming.html"
    html_file.write_text(sample_html, encoding="utf-8")
    ctrl.ingest_local_html("2502.00001", html_file)

    # 1. Auto-extract claims via Tier-1 extractor with missing-anchor retry
    ext_report = ctrl.extract_claims_for_paper("2502.00001", extractor=_StubExtractor())
    assert ext_report.retried_count == 1
    assert len(ext_report.queued_items) == 1
    assert ext_report.queued_items[0].claim.source_anchor == "sec-intro"

    # Approve and index
    ctrl.approve_claim("2502.00001-auto-1", reviewer_note="Verified")
    hits = ctrl.search_claims("MLA compresses KV cache", limit=5)
    assert len(hits) == 1

    # 2. Run Tier-3 adversarial challenge and persist report to disk
    challenger = DirectionChallenger(
        llm_callable=lambda _prompt: ChallengeReport(
            feasibility="Conditionally feasible on CPU.",
            conflicts=["Scale gap from 7B to 10M."],
            counter_arguments=["Projection overhead may outweigh KV savings on short seqs."],
            small_scale_experiment_plan=["Benchmark MHA vs MLA at d_model=256 on 4 CPU threads."],
            cited_claim_ids=["2502.00001-auto-1"],
        )
    )
    saved = ctrl.run_direction_challenge(
        research_direction="Apply MLA to 10M CPU transformer",
        evidence=hits,
        challenger=challenger,
    )
    assert Path(saved.json_path).exists()
    assert Path(saved.markdown_path).exists()
    assert len(ctrl.list_challenge_reports()) == 1
