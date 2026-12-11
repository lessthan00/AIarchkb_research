"""TDD tests for P0/P1/P2 pipeline optimizations: paper prep, batch queue, IN delete, guard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ai_arch_kb.config import SystemConfig
from ai_arch_kb.desktop.controller import DesktopController
from ai_arch_kb.ingest.arxiv_fetcher import save_source_bundle
from ai_arch_kb.ingest.extractor import (
    ClaimExtractorProtocol,
    prepare_paper_markdown_for_llm,
)
from ai_arch_kb.ingest.reviewer import ClaimAuditorProtocol
from ai_arch_kb.ingest.validator import ClaimValidator, ReviewQueue
from ai_arch_kb.permissions import PermissionController
from ai_arch_kb.schemas import Anchor, ClaimAuditDecision, ClaimRecord, ReviewItem
from ai_arch_kb.store.lancedb_store import KnowledgeStore


def _claim(
    cid: str = "2502.00001-c1",
    pid: str = "2502.00001",
    mechanism: str = "Multi-Head Latent Attention projects KV into a low-rank latent vector.",
    result: str = "Reduces KV cache by 93.3% while matching MHA quality.",
    scale_boundary: str = "7B model, 128K context.",
) -> ClaimRecord:
    return ClaimRecord(
        claim_id=cid,
        paper_id=pid,
        claim_type="mechanism",
        mechanism=mechanism,
        result=result,
        source_anchor="Section 2",
        scale_boundary=scale_boundary,
        source_priority=1,
    )


# ---------------------------------------------------------------------------
# P0-1: Strip References + Head/Tail Preservation
# ---------------------------------------------------------------------------


def test_prepare_paper_markdown_strips_references_and_comments() -> None:
    md = (
        "<!-- LaTeXML comment -->\n"
        "# 1 Introduction\n\nCore architecture idea.\n\n\n\n"
        "## 2 Experiments\n\nAchieves 93.3% reduction.\n\n"
        "## References\n\n"
        + "\n".join(f"[{i}] Author {i}. Paper title {i}. 2024." for i in range(500))
    )
    cleaned = prepare_paper_markdown_for_llm(md, max_chars=96_000)
    assert "LaTeXML comment" not in cleaned
    assert "Core architecture idea." in cleaned
    assert "Achieves 93.3% reduction." in cleaned
    assert "Author 499" not in cleaned
    assert len(cleaned) < 500


def test_prepare_paper_markdown_preserves_head_and_tail_when_over_limit() -> None:
    head = "# 1 Introduction\n" + ("METHOD_BLOCK " * 800)
    middle = "\n## 3 Details\n" + ("MIDDLE_FILLER " * 1500)
    tail = "\n## 6 Limitations and Conclusion\nFINAL_SCALE_BOUNDARY_MARKER 128K context."
    md = head + middle + tail

    cleaned = prepare_paper_markdown_for_llm(md, max_chars=10_000)
    assert len(cleaned) <= 10_200
    assert "METHOD_BLOCK" in cleaned
    assert "FINAL_SCALE_BOUNDARY_MARKER" in cleaned
    assert "truncated" in cleaned.lower()


# ---------------------------------------------------------------------------
# P0-3: Hard Validation Rejects Empty Mechanism or Empty Result
# ---------------------------------------------------------------------------


def test_validator_rejects_empty_mechanism_or_result_in_full_paper_mode() -> None:
    validator = ClaimValidator()
    paper_md = "# ViT\n\nViT-H/14 reaches 88.55% ImageNet accuracy when pre-trained on JFT-300M.\n"
    empty_mech = _claim(cid="2010.11929-c5", pid="2010.11929", mechanism="   ")
    out1 = validator.validate_against_paper(empty_mech, paper_md)
    assert out1.accepted is False
    assert "mechanism" in out1.rejection_reason.lower()

    empty_res = _claim(cid="2010.11929-c6", pid="2010.11929", result="")
    out2 = validator.validate_against_paper(empty_res, paper_md)
    assert out2.accepted is False
    assert "result" in out2.rejection_reason.lower()

    valid = _claim(
        cid="2010.11929-c1",
        pid="2010.11929",
        mechanism="ViT splits images into patches and feeds them to a standard Transformer.",
        result="ViT-H/14 reaches 88.55% ImageNet accuracy.",
        scale_boundary="Pre-trained on JFT-300M.",
    )
    out3 = validator.validate_against_paper(valid, paper_md)
    assert out3.accepted is True


# ---------------------------------------------------------------------------
# P0-2: ReviewQueue Batch Atomic Enqueue & Audit Apply (2 writes instead of 24)
# ---------------------------------------------------------------------------


def test_review_queue_batch_enqueue_and_apply_audit_decisions_single_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    q_path = tmp_path / "review_queue.json"
    queue = ReviewQueue(q_path)
    validator = ClaimValidator()
    paper_md = (
        "Multi-Head Latent Attention projects KV into low-rank latent vector. 93.3% KV cache."
    )

    save_calls = 0
    real_save = queue._save

    def _counting_save(items: list[ReviewItem]) -> None:
        nonlocal save_calls
        save_calls += 1
        real_save(items)

    monkeypatch.setattr(queue, "_save", _counting_save)

    claims = [_claim(cid=f"2502.00001-c{i}") for i in range(1, 5)]
    pairs = [(c, validator.validate_against_paper(c, paper_md)) for c in claims]
    queued = queue.enqueue_batch(pairs)
    assert len(queued) == 4
    assert save_calls == 1  # 1 atomic save for all 4 claims!

    decisions = {
        "2502.00001-c1": ClaimAuditDecision(
            verdict="approve",
            reason="忠实于原文",
            suggested_scale_boundary="7B-671B 模型，128K 上下文（二审补全）",
        ),
        "2502.00001-c2": ClaimAuditDecision(verdict="reject", reason="细节琐碎"),
        "2502.00001-c3": ClaimAuditDecision(verdict="needs_human", reason="需人工复核"),
        # c4 intentionally omitted to verify missing-decision reporting
    }
    res = queue.apply_audit_decisions_batch(
        claim_ids=[c.claim_id for c in claims],
        decisions=decisions,
        auto_apply=True,
    )
    assert save_calls == 2  # Only 1 more atomic save for all 4 decisions!
    assert len(res["approved_claims"]) == 1
    assert res["approved_claims"][0].claim_id == "2502.00001-c1"
    # Verify suggested_scale_boundary was written back to the approved claim!
    assert "二审补全" in res["approved_claims"][0].scale_boundary
    assert res["rejected_ids"] == ["2502.00001-c2"]
    assert res["needs_human_ids"] == ["2502.00001-c3"]
    assert "2502.00001-c4" in res["missing_ids"]


# ---------------------------------------------------------------------------
# P1-1: LanceDB Batch IN Delete + Deferred FTS Rebuild
# ---------------------------------------------------------------------------


def test_lancedb_upsert_uses_single_in_delete_and_optional_deferred_fts(
    temp_runtime: Path,
) -> None:
    chassis = temp_runtime / "readonly_chassis"
    chassis.mkdir(parents=True, exist_ok=True)
    perm = PermissionController(chassis)
    store = KnowledgeStore(db_dir=chassis / "lancedb", permission_controller=perm)

    c1 = _claim(cid="p1-c1", pid="p1")
    c2 = _claim(cid="p1-c2", pid="p1")
    with perm.writable_scope("batch upsert without immediate fts"):
        store.upsert_claims([c1], rebuild_fts=False)
        store.upsert_claims([c1, c2], rebuild_fts=False)
        store.rebuild_fts_index()

    assert store.count() == 2
    hits = store.search_bm25("Multi-Head Latent Attention", limit=5)
    assert len(hits) == 2


# ---------------------------------------------------------------------------
# P1-2 & P2: suggested_scale_boundary Writeback + batch_failures.json Persistence
# ---------------------------------------------------------------------------


def test_batch_extract_persists_failures_json_and_applies_suggested_boundary(
    temp_runtime: Path,
    temp_external_store: Path,
    sample_html: str,
) -> None:
    cfg = SystemConfig(runtime_root=temp_runtime, external_store_root=temp_external_store)
    ctrl = DesktopController(cfg)
    ctrl.initialize_system()
    for pid in ("2502.00020", "2502.00021"):
        save_source_bundle(
            sources_dir=cfg.sources_dir,
            permission_controller=ctrl.permissions,
            paper_id=pid,
            html=sample_html,
        )

    class _Ext(ClaimExtractorProtocol):
        def extract_claims(
            self,
            paper_id: str,
            title: str,
            markdown: str,
            anchors: list[Anchor],
            source_priority: int = 1,
            max_claims: int = 8,
        ) -> list[ClaimRecord]:
            if paper_id == "2502.00020":
                raise RuntimeError("Simulated upstream timeout")
            return [_claim(cid=f"{paper_id}-c1", pid=paper_id, scale_boundary="7B model")]

        def retry_rejected_claims(self, **_kwargs: Any) -> list[ClaimRecord]:
            return []

    class _Aud(ClaimAuditorProtocol):
        def audit(self, item: ReviewItem, paper_markdown: str = "") -> ClaimAuditDecision:
            return ClaimAuditDecision(verdict="approve", reason="ok")

        def audit_paper_batch(
            self, items: list[ReviewItem], paper_markdown: str
        ) -> dict[str, ClaimAuditDecision]:
            return {
                it.claim.claim_id: ClaimAuditDecision(
                    verdict="approve",
                    reason="verified",
                    suggested_scale_boundary="7B model, 128K context, 2T tokens",
                )
                for it in items
            }

    res = ctrl.batch_extract_and_audit_papers(
        max_workers=2,
        max_retries=0,
        extractor=_Ext(),
        auditor=_Aud(),
    )
    assert "2502.00020" in res["failed"]
    assert res["approved"] == ["2502.00021-c1"]

    # Check suggested_scale_boundary was persisted into LanceDB
    indexed = ctrl.store.list_claims(paper_id="2502.00021")
    assert len(indexed) == 1
    assert "2T tokens" in indexed[0].scale_boundary

    # Check batch_failures.json was written to staging_dir
    fail_log = cfg.staging_dir / "batch_failures.json"
    assert fail_log.exists()
    data = json.loads(fail_log.read_text(encoding="utf-8"))
    assert "2502.00020" in data
    assert "Simulated upstream timeout" in data["2502.00020"]["error"]

    # Controller helper loads & clears batch_failures.json
    loaded = ctrl.load_batch_failures()
    assert "2502.00020" in loaded
    assert ctrl.clear_batch_failures() is True
    assert ctrl.load_batch_failures() == {}
    assert ctrl.clear_batch_failures() is False


def test_update_and_approve_claim_validates_non_empty_and_commits_edited_fields(
    temp_runtime: Path,
    temp_external_store: Path,
) -> None:
    cfg = SystemConfig(runtime_root=temp_runtime, external_store_root=temp_external_store)
    ctrl = DesktopController(cfg)
    ctrl.initialize_system()

    paper_md = (
        "Multi-Head Latent Attention projects KV into low-rank latent vector. 93.3% KV cache."
    )
    orig = _claim(cid="2502.00099-c1", pid="2502.00099")
    outcome = ctrl.validator.validate_against_paper(orig, paper_md)
    ctrl.review_queue.enqueue(orig, outcome)

    # Negative case: blank mechanism or result must be rejected
    with pytest.raises(ValueError, match="mechanism"):
        ctrl.update_and_approve_claim(
            "2502.00099-c1",
            mechanism="   ",
            result="Valid result",
            scale_boundary="7B",
        )
    with pytest.raises(ValueError, match="result"):
        ctrl.update_and_approve_claim(
            "2502.00099-c1",
            mechanism="Valid idea",
            result="",
            scale_boundary="7B",
        )

    # Positive case: edited fields are saved in queue AND indexed in LanceDB, chassis stays locked
    updated = ctrl.update_and_approve_claim(
        "2502.00099-c1",
        mechanism="Refined research idea: low-rank KV projection.",
        result="Refined consequence: 93.3% KV cache savings.",
        scale_boundary="7B-671B, 128K context.",
        reviewer_note="Human edited",
    )
    assert updated.approved is True
    assert updated.claim.mechanism == "Refined research idea: low-rank KV projection."
    assert updated.claim.scale_boundary == "7B-671B, 128K context."
    assert ctrl.permissions.is_writable() is False

    indexed = ctrl.store.list_claims(paper_id="2502.00099")
    assert len(indexed) == 1
    assert indexed[0].mechanism == "Refined research idea: low-rank KV projection."
    assert indexed[0].result == "Refined consequence: 93.3% KV cache savings."


def test_lancedb_optimize_requires_writable_and_cli_compacts_fragments(
    temp_runtime: Path,
    temp_external_store: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typer.testing import CliRunner

    from ai_arch_kb.cli import app
    from ai_arch_kb.permissions import ReadOnlyChassisError

    chassis = temp_runtime / "readonly_chassis"
    chassis.mkdir(parents=True, exist_ok=True)
    perm = PermissionController(chassis)
    perm.lock("init")
    store = KnowledgeStore(db_dir=chassis / "lancedb", permission_controller=perm)

    with perm.writable_scope("seed multiple fragments"):
        for idx in range(1, 5):
            store.upsert_claims([_claim(cid=f"p{idx}-c1", pid=f"p{idx}")])

    # Must reject when chassis is read-only
    with pytest.raises(ReadOnlyChassisError):
        store.optimize()

    # Succeeds inside writable_scope and preserves all claims + BM25 search
    with perm.writable_scope("compact fragments"):
        assert store.optimize() is True
    assert store.count() == 4
    assert len(store.search_bm25("Multi-Head Latent Attention", limit=10)) == 4

    # CLI `ai-arch-kb optimize` compacts safely and re-locks chassis
    monkeypatch.setenv("AI_ARCH_KB_ROOT", str(temp_runtime))
    monkeypatch.setenv("DATA_ROOT", str(temp_external_store / "data_root"))
    res = CliRunner().invoke(app, ["optimize"])
    assert res.exit_code == 0, res.output
    assert perm.is_writable() is False
