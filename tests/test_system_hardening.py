"""TDD tests for embedding model switching, concurrent batch extract-audit, and CLI consistency."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from ai_arch_kb.cli import app
from ai_arch_kb.config import SystemConfig, infer_embedding_dimensions
from ai_arch_kb.desktop.controller import DesktopController
from ai_arch_kb.ingest.arxiv_fetcher import save_source_bundle
from ai_arch_kb.ingest.extractor import ClaimExtractorProtocol
from ai_arch_kb.ingest.reviewer import ClaimAuditorProtocol
from ai_arch_kb.ledger import BudgetExceededError
from ai_arch_kb.permissions import PermissionController, ReadOnlyChassisError
from ai_arch_kb.schemas import (
    Anchor,
    ChallengeReport,
    ClaimAuditDecision,
    ClaimRecord,
    HopJudgment,
    ReviewItem,
)
from ai_arch_kb.store.lancedb_store import (
    EmbeddingCache,
    KnowledgeStore,
    StoreMetadataMismatchError,
)

runner = CliRunner()


def _make_claim(paper_id: str, idx: int = 1) -> ClaimRecord:
    return ClaimRecord(
        claim_id=f"{paper_id}-c{idx}",
        paper_id=paper_id,
        claim_type="result",
        mechanism=f"Mechanism for {paper_id} claim {idx} using MLA compression",
        result="93.3% KV cache reduction on 7B model",
        source_anchor="Section 1",
        scale_boundary="7B model, 128K context",
        source_priority=1,
    )


# ---------------------------------------------------------------------------
# 2.1 Embedding Model Switching & Metadata Consistency
# ---------------------------------------------------------------------------


def test_infer_embedding_dimensions_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    assert infer_embedding_dimensions("text-embedding-3-small") == 1536
    assert infer_embedding_dimensions("text-embedding-3-large") == 3072
    assert infer_embedding_dimensions("qwen3-embedding-8b") == 4096
    assert infer_embedding_dimensions("qwen3-embedding-4b") == 2560
    assert infer_embedding_dimensions("bge-m3") == 1024
    assert infer_embedding_dimensions("custom-unknown-embed") == 1536
    assert infer_embedding_dimensions("qwen3-embedding-8b", explicit_dim=2048) == 2048

    monkeypatch.setattr("ai_arch_kb.config.load_dotenv_file", lambda *_a, **_kw: False)
    monkeypatch.setenv("EMBEDDING_MODEL", "qwen3-embedding-8b")
    monkeypatch.delenv("EMBEDDING_DIMENSIONS", raising=False)
    cfg = SystemConfig.from_env()
    assert cfg.models.embedding_model == "qwen3-embedding-8b"
    assert cfg.models.embedding_dimensions == 4096

    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "2048")
    cfg_override = SystemConfig.from_env()
    assert cfg_override.models.embedding_dimensions == 2048


def test_embedding_cache_clear_and_store_switch_embedding_model(temp_runtime: Path) -> None:
    chassis = temp_runtime / "readonly_chassis"
    db_dir = chassis / "lancedb"
    chassis.mkdir(parents=True, exist_ok=True)
    cache_path = temp_runtime / "external_store" / "embedding_cache.json"

    perm = PermissionController(chassis)
    store = KnowledgeStore(
        db_dir=db_dir,
        permission_controller=perm,
        embedding_model="text-embedding-3-small",
        embedding_dimensions=4,
    )
    cache = EmbeddingCache(cache_path)
    with perm.writable_scope("seed store and lock metadata"):
        store.upsert_claims([_make_claim("2502.00001")])
        store.lock_store_metadata()

    cache.get_or_compute("2502.00001", "chunk-a", lambda _t: [0.1, 0.2, 0.3, 0.4])
    assert cache.has_key("2502.00001", "chunk-a")

    # Opening with a new model without switching must raise StoreMetadataMismatchError
    mismatched_store = KnowledgeStore(
        db_dir=db_dir,
        permission_controller=perm,
        embedding_model="qwen3-embedding-8b",
        embedding_dimensions=6,
    )
    with pytest.raises(StoreMetadataMismatchError):
        mismatched_store.verify_store_metadata()
    with pytest.raises(StoreMetadataMismatchError):
        mismatched_store.search_hybrid_detailed(
            query="MLA compression",
            embed_fn=lambda _t: [0.1] * 6,
            cache=cache,
        )

    # Switching while chassis is locked must fail with ReadOnlyChassisError
    with pytest.raises(ReadOnlyChassisError):
        mismatched_store.switch_embedding_model("qwen3-embedding-8b", 6, cache=cache)

    # Switching inside writable_scope updates store_meta.json and clears cache
    with perm.writable_scope("switch embedding model"):
        info = mismatched_store.switch_embedding_model("qwen3-embedding-8b", 6, cache=cache)

    assert info["old_model"] == "text-embedding-3-small"
    assert info["old_dimensions"] == 4
    assert info["new_model"] == "qwen3-embedding-8b"
    assert info["new_dimensions"] == 6
    assert info["cleared_cache_entries"] == 1
    assert not cache.has_key("2502.00001", "chunk-a")
    assert json.loads(cache_path.read_text(encoding="utf-8")) == {}

    # Verification and hybrid search now succeed
    mismatched_store.verify_store_metadata()
    resp = mismatched_store.search_hybrid_detailed(
        query="MLA compression",
        embed_fn=lambda _t: [0.2] * 6,
        cache=cache,
    )
    assert len(resp.hits) == 1
    assert resp.hits[0].cosine_score is not None and resp.hits[0].cosine_score > 0.99


def test_controller_update_api_settings_syncs_embedding_model_and_clears_cache(
    temp_runtime: Path,
    temp_external_store: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Simulate legacy .env that previously pinned EMBEDDING_DIMENSIONS=1536
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "1536")
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-small")
    cfg = SystemConfig(runtime_root=temp_runtime, external_store_root=temp_external_store)
    ctrl = DesktopController(cfg)
    ctrl.initialize_system()

    with ctrl.permissions.writable_scope("lock initial meta"):
        ctrl.store.lock_store_metadata()

    cache = EmbeddingCache(cfg.embedding_cache_path)
    cache.get_or_compute("2502.00001", "old-chunk", lambda _t: [0.5, 0.5, 0.5])
    assert cache.has_key("2502.00001", "old-chunk")

    env_file = tmp_path / ".env"
    ctrl.update_api_settings({"EMBEDDING_MODEL": "qwen3-embedding-8b"}, env_path=env_file)

    assert ctrl.store.embedding_model == "qwen3-embedding-8b"
    assert ctrl.store.embedding_dimensions == 4096
    assert ctrl.permissions.is_writable() is False

    meta = ctrl.store.read_store_metadata()
    assert meta is not None
    assert meta["embedding_model"] == "qwen3-embedding-8b"
    assert meta["dimensions"] == 4096

    reloaded_cache = EmbeddingCache(cfg.embedding_cache_path)
    assert not reloaded_cache.has_key("2502.00001", "old-chunk")


def test_search_hybrid_recomputes_stale_dimension_vector(temp_runtime: Path) -> None:
    chassis = temp_runtime / "readonly_chassis"
    db_dir = chassis / "lancedb"
    chassis.mkdir(parents=True, exist_ok=True)
    cache_path = temp_runtime / "external_store" / "embedding_cache.json"

    perm = PermissionController(chassis)
    store = KnowledgeStore(
        db_dir=db_dir,
        permission_controller=perm,
        embedding_model="qwen3-embedding-8b",
        embedding_dimensions=6,
    )
    claim = _make_claim("2502.00001")
    with perm.writable_scope("seed claim"):
        store.upsert_claims([claim])

    # Pre-populate cache with a stale 4-dim vector for the exact search text
    cache = EmbeddingCache(cache_path)
    search_text = KnowledgeStore._build_search_text(claim)
    cache.get_or_compute(claim.paper_id, search_text, lambda _t: [1.0, 0.0, 0.0, 0.0])

    # Now search with a 6-dim embedder -> must detect dim mismatch and recompute
    resp = store.search_hybrid_detailed(
        query="MLA compression",
        embed_fn=lambda _t: [0.5] * 6,
        cache=cache,
    )
    assert len(resp.hits) == 1
    assert resp.hits[0].cosine_score is not None and resp.hits[0].cosine_score > 0.99


# ---------------------------------------------------------------------------
# 2.2 Concurrent Batch Extract & Audit with Resume + Retry
# ---------------------------------------------------------------------------


def test_batch_extract_and_audit_concurrent_resume_and_retry(
    temp_runtime: Path,
    temp_external_store: Path,
    sample_html: str,
) -> None:
    cfg = SystemConfig(runtime_root=temp_runtime, external_store_root=temp_external_store)
    ctrl = DesktopController(cfg)
    ctrl.initialize_system()

    for pid in ("2502.00001", "2502.00002", "2502.00003"):
        save_source_bundle(
            sources_dir=cfg.sources_dir,
            permission_controller=ctrl.permissions,
            paper_id=pid,
            html=sample_html,
        )

    # Pre-index 2502.00001 to verify resume skips it
    with ctrl.permissions.writable_scope("seed indexed paper"):
        ctrl.store.upsert_claims([_make_claim("2502.00001", 1)])

    attempts: dict[str, int] = {}
    attempts_lock = threading.Lock()

    class _FlakyExtractor(ClaimExtractorProtocol):
        def extract_claims(
            self,
            paper_id: str,
            title: str,
            markdown: str,
            anchors: list[Anchor],
            source_priority: int = 1,
            max_claims: int = 8,
        ) -> list[ClaimRecord]:
            with attempts_lock:
                attempts[paper_id] = attempts.get(paper_id, 0) + 1
                cnt = attempts[paper_id]
            if paper_id == "2502.00002" and cnt == 1:
                raise RuntimeError("HTTP 429 Too Many Requests")
            return [_make_claim(paper_id, 1), _make_claim(paper_id, 2)]

        def retry_rejected_claims(
            self,
            paper_id: str,
            title: str,
            markdown: str,
            anchors: list[Anchor],
            rejected: list[tuple[ClaimRecord, Any]],
            source_priority: int = 1,
        ) -> list[ClaimRecord]:
            return []

    class _ApproveAuditor(ClaimAuditorProtocol):
        def audit(self, item: ReviewItem, paper_markdown: str = "") -> ClaimAuditDecision:
            return ClaimAuditDecision(verdict="approve", reason="verified")

        def audit_paper_batch(
            self, items: list[ReviewItem], paper_markdown: str
        ) -> dict[str, ClaimAuditDecision]:
            return {
                it.claim.claim_id: ClaimAuditDecision(verdict="approve", reason="batch ok")
                for it in items
            }

    res = ctrl.batch_extract_and_audit_papers(
        max_workers=2,
        max_retries=1,
        retry_delay_sec=0.0,
        extractor=_FlakyExtractor(),
        auditor=_ApproveAuditor(),
    )

    assert res["skipped"] == 1
    assert res["processed"] == 2
    assert res["retried_papers"] == 1
    assert len(res["approved"]) == 4
    assert res["failed"] == {}
    assert attempts["2502.00002"] == 2
    assert "2502.00001" not in attempts
    assert ctrl.store.count() == 5  # 1 pre-indexed + 4 new
    assert ctrl.permissions.is_writable() is False


def test_batch_extract_and_audit_stops_on_budget_and_cancel(
    temp_runtime: Path,
    temp_external_store: Path,
    sample_html: str,
) -> None:
    cfg = SystemConfig(runtime_root=temp_runtime, external_store_root=temp_external_store)
    ctrl = DesktopController(cfg)
    ctrl.initialize_system()
    save_source_bundle(
        sources_dir=cfg.sources_dir,
        permission_controller=ctrl.permissions,
        paper_id="2502.00001",
        html=sample_html,
    )

    calls = 0

    class _BudgetExtractor(ClaimExtractorProtocol):
        def extract_claims(
            self,
            paper_id: str,
            title: str,
            markdown: str,
            anchors: list[Anchor],
            source_priority: int = 1,
            max_claims: int = 8,
        ) -> list[ClaimRecord]:
            nonlocal calls
            calls += 1
            raise BudgetExceededError("Daily budget reached")

        def retry_rejected_claims(self, **_kwargs: Any) -> list[ClaimRecord]:
            return []

    res = ctrl.batch_extract_and_audit_papers(
        max_workers=1,
        max_retries=2,
        retry_delay_sec=0.0,
        extractor=_BudgetExtractor(),
    )
    assert res["budget_stopped"] is True
    assert calls == 1  # BudgetExceededError must NOT be retried

    ev = threading.Event()
    ev.set()
    res_cancel = ctrl.batch_extract_and_audit_papers(
        max_workers=2,
        cancel_event=ev,
        extractor=_BudgetExtractor(),
    )
    assert res_cancel["cancelled"] is True
    assert res_cancel["processed"] == 0


# ---------------------------------------------------------------------------
# 2.4 CLI & Desktop Consistency
# ---------------------------------------------------------------------------


def test_cli_extract_claims_uses_role_endpoint_reasoning_effort_and_full_paper_mode(
    tmp_path: Path,
    sample_html: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = tmp_path / "runtime"
    ext_store = tmp_path / "external_store"
    html_file = tmp_path / "paper.html"
    html_file.write_text(sample_html, encoding="utf-8")

    monkeypatch.setenv("AI_ARCH_KB_ROOT", str(runtime))
    monkeypatch.setenv("DATA_ROOT", str(ext_store / "data_root"))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("EXTRACT_API_KEY", "extract-role-key")
    monkeypatch.setenv("EXTRACT_BASE_URL", "https://opencode.ai/zen/go/v1")
    monkeypatch.setenv("EXTRACT_MODEL", "deepseek-v4.1-flash")
    monkeypatch.setenv("REASONING_EFFORT", "low")

    assert runner.invoke(app, ["init"]).exit_code == 0
    assert (
        runner.invoke(
            app, ["ingest-html", "--paper-id", "2502.00001", "--html", str(html_file)]
        ).exit_code
        == 0
    )

    captured_init: dict[str, Any] = {}
    captured_extract: dict[str, Any] = {}

    class _SpyExtractor:
        def __init__(self, **kwargs: Any) -> None:
            captured_init.update(kwargs)

        def extract_claims(self, **kwargs: Any) -> list[ClaimRecord]:
            captured_extract.update(kwargs)
            return [_make_claim("2502.00001", 1)]

        def retry_rejected_claims(self, **_kwargs: Any) -> list[ClaimRecord]:
            return []

    monkeypatch.setattr("ai_arch_kb.cli.DeepSeekClaimExtractor", _SpyExtractor)

    res = runner.invoke(app, ["extract-claims", "2502.00001"])
    assert res.exit_code == 0, res.output
    assert captured_init["api_key"] == "extract-role-key"
    assert captured_init["base_url"] == "https://opencode.ai/zen/go/v1"
    assert captured_init["model"] == "deepseek-v4.1-flash"
    assert captured_init["reasoning_effort"] == "low"
    assert captured_extract["anchors"] == []  # full_paper_mode=True by default


def test_cli_search_multihop_and_challenge_use_role_endpoints_and_reasoning_effort(
    tmp_path: Path,
    sample_html: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = tmp_path / "runtime"
    ext_store = tmp_path / "external_store"
    html_file = tmp_path / "paper.html"
    html_file.write_text(sample_html, encoding="utf-8")

    monkeypatch.setenv("AI_ARCH_KB_ROOT", str(runtime))
    monkeypatch.setenv("DATA_ROOT", str(ext_store / "data_root"))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("MULTIHOP_API_KEY", "mh-role-key")
    monkeypatch.setenv("MULTIHOP_BASE_URL", "https://opencode.ai/zen/go/v1")
    monkeypatch.setenv("MULTIHOP_MODEL", "deepseek-v4.1-flash")
    monkeypatch.setenv("TIER3_API_KEY", "t3-role-key")
    monkeypatch.setenv("TIER3_BASE_URL", "https://opencode.ai/zen/go/v1")
    monkeypatch.setenv("TIER3_MODEL", "deepseek-v4-pro")
    monkeypatch.setenv("REASONING_EFFORT", "low")
    monkeypatch.setenv("TIER3_REASONING_EFFORT", "high")

    assert runner.invoke(app, ["init"]).exit_code == 0
    assert (
        runner.invoke(
            app, ["ingest-html", "--paper-id", "2502.00001", "--html", str(html_file)]
        ).exit_code
        == 0
    )

    # Seed one claim directly into LanceDB
    cfg = SystemConfig(runtime_root=runtime, external_store_root=ext_store)
    perm = PermissionController(cfg.readonly_chassis)
    store = KnowledgeStore(db_dir=cfg.lancedb_dir, permission_controller=perm)
    with perm.writable_scope("seed"):
        store.upsert_claims([_make_claim("2502.00001", 1)])

    mh_init: dict[str, Any] = {}
    t3_init: dict[str, Any] = {}

    class _SpyJudge:
        def __init__(self, **kwargs: Any) -> None:
            mh_init.update(kwargs)

        def judge_batch(self, query: str, candidates: list[ClaimRecord]) -> HopJudgment:
            return HopJudgment(
                relevant_ids=[{"claim_id": candidates[0].claim_id, "reason": "match"}],
                next_queries=[],
            )

    class _SpyChallenger:
        def __init__(self, **kwargs: Any) -> None:
            t3_init.update(kwargs)

        def __call__(self, _prompt: str) -> ChallengeReport:
            return ChallengeReport(
                feasibility="CPU feasible",
                conflicts=["scale gap"],
                counter_arguments=["overhead"],
                small_scale_experiment_plan=["step 1"],
                cited_claim_ids=["2502.00001-c1"],
            )

    monkeypatch.setattr("ai_arch_kb.cli.DeepSeekBatchJudge", _SpyJudge)
    monkeypatch.setattr("ai_arch_kb.cli.DeepSeekChallengerClient", _SpyChallenger)

    res_search = runner.invoke(app, ["search", "MLA compression", "--multihop"])
    assert res_search.exit_code == 0, res_search.output
    assert mh_init["api_key"] == "mh-role-key"
    assert mh_init["model"] == "deepseek-v4.1-flash"
    assert mh_init["reasoning_effort"] == "low"

    res_ch = runner.invoke(app, ["challenge", "MLA compression", "--multihop"])
    assert res_ch.exit_code == 0, res_ch.output
    assert t3_init["api_key"] == "t3-role-key"
    assert t3_init["model"] == "deepseek-v4-pro"
    assert t3_init["reasoning_effort"] == "high"

    # Also verify ledger --breakdown works
    res_led = runner.invoke(app, ["ledger", "--breakdown"])
    assert res_led.exit_code == 0, res_led.output
    assert '"rows"' in res_led.output
    assert '"total_cost_usd"' in res_led.output
