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
    OpenAIEmbeddingClient,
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
    temp_runtime: Path,
    temp_external_store: Path,
    tmp_path: Path,
    sample_html: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    html_file = tmp_path / "paper.html"
    html_file.write_text(sample_html, encoding="utf-8")

    monkeypatch.setattr("ai_arch_kb.config.load_dotenv_file", lambda *_a, **_kw: False)
    monkeypatch.setenv("AI_ARCH_KB_ROOT", str(temp_runtime))
    monkeypatch.setenv("DATA_ROOT", str(temp_external_store / "data_root"))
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

    # Negative/edge case: --anchors-only passes parsed anchors instead of empty list
    captured_extract.clear()
    res_anc = runner.invoke(app, ["extract-claims", "2502.00001", "--anchors-only"])
    assert res_anc.exit_code == 0, res_anc.output
    assert len(captured_extract["anchors"]) > 0

    # Negative case: missing API key fails with exit code 1
    monkeypatch.delenv("EXTRACT_API_KEY", raising=False)
    res_no_key = runner.invoke(app, ["extract-claims", "2502.00001"])
    assert res_no_key.exit_code == 1
    assert "EXTRACT_API_KEY" in res_no_key.output


def test_cli_search_multihop_and_challenge_use_role_endpoints_and_reasoning_effort(
    temp_runtime: Path,
    temp_external_store: Path,
    tmp_path: Path,
    sample_html: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    html_file = tmp_path / "paper.html"
    html_file.write_text(sample_html, encoding="utf-8")

    monkeypatch.setattr("ai_arch_kb.config.load_dotenv_file", lambda *_a, **_kw: False)
    monkeypatch.setenv("AI_ARCH_KB_ROOT", str(temp_runtime))
    monkeypatch.setenv("DATA_ROOT", str(temp_external_store / "data_root"))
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
    cfg = SystemConfig(runtime_root=temp_runtime, external_store_root=temp_external_store)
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


# ---------------------------------------------------------------------------
# 2.5 Stage-2 Batch Embeddings (batch_size=32) & Explicit Model Switch
# ---------------------------------------------------------------------------


def test_openai_embedding_client_embed_batch_chunks_and_preserves_order(
    temp_runtime: Path,
) -> None:
    from types import SimpleNamespace

    from ai_arch_kb.ledger import BudgetLedger

    batch_calls: list[list[str]] = []

    class _FakeEmbeddingsAPI:
        def create(self, *, model: str, input: Any) -> Any:
            assert model == "qwen3-embedding-8b"
            assert isinstance(input, list)
            batch_calls.append(list(input))
            # Return out-of-order indices to verify index sorting
            data = [
                SimpleNamespace(index=idx, embedding=[float(len(txt)), float(idx)])
                for idx, txt in reversed(list(enumerate(input)))
            ]
            return SimpleNamespace(
                data=data,
                usage=SimpleNamespace(prompt_tokens=len(input) * 10),
            )

    fake_client = SimpleNamespace(embeddings=_FakeEmbeddingsAPI())
    ledger = BudgetLedger(ledger_dir=temp_runtime / "ledger")
    emb = OpenAIEmbeddingClient(
        api_key="test-key",
        model="qwen3-embedding-8b",
        ledger=ledger,
        client=fake_client,
    )

    assert emb.embed_batch([]) == []
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    vecs = emb.embed_batch(texts, batch_size=2)

    assert len(batch_calls) == 3  # 2 + 2 + 1
    assert vecs == [[1.0, 0.0], [2.0, 1.0], [3.0, 0.0], [4.0, 1.0], [5.0, 0.0]]
    snap = ledger.get_snapshot()
    assert snap["total_calls"] == 3
    assert snap["total_input_tokens"] == 50


def test_search_hybrid_detailed_uses_embed_batch_and_caches_missing_claims(
    temp_runtime: Path,
) -> None:
    chassis = temp_runtime / "readonly_chassis"
    db_dir = chassis / "lancedb"
    chassis.mkdir(parents=True, exist_ok=True)
    cache_path = temp_runtime / "external_store" / "embedding_cache.json"

    perm = PermissionController(chassis)
    store = KnowledgeStore(
        db_dir=db_dir,
        permission_controller=perm,
        embedding_model="qwen3-embedding-8b",
        embedding_dimensions=4,
    )
    claims = [_make_claim("2502.00001", i) for i in range(1, 6)]
    with perm.writable_scope("seed 5 claims"):
        store.upsert_claims(claims)

    single_calls = 0
    batch_calls: list[int] = []

    class _BatchEmbedder:
        def __call__(self, text: str) -> list[float]:
            nonlocal single_calls
            single_calls += 1
            return [0.5, 0.5, 0.5, 0.5]

        def embed_batch(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
            batch_calls.append(len(texts))
            return [[0.5, 0.5, 0.5, 0.5] for _ in texts]

    cache = EmbeddingCache(cache_path)
    embedder = _BatchEmbedder()

    # First run: 1 single call for query + 1 batch call for all 5 uncached claims
    resp1 = store.search_hybrid_detailed(
        query="MLA compression",
        embed_fn=embedder,
        cache=cache,
        limit=5,
    )
    assert len(resp1.hits) == 5
    assert single_calls == 1
    assert batch_calls == [5]
    assert resp1.cache_hits == 0
    assert resp1.cache_misses == 5

    # Second run: 0 batch calls, all 5 claims served from cache
    resp2 = store.search_hybrid_detailed(
        query="MLA compression",
        embed_fn=embedder,
        cache=cache,
        limit=5,
    )
    assert single_calls == 2
    assert batch_calls == [5]
    assert resp2.cache_hits == 5
    assert resp2.cache_misses == 0


def test_controller_explicit_switch_embedding_model_persists_env_and_clears_cache(
    temp_runtime: Path,
    temp_external_store: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("ai_arch_kb.config.load_dotenv_file", lambda *_a, **_kw: False)
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "1536")
    cfg = SystemConfig(runtime_root=temp_runtime, external_store_root=temp_external_store)
    ctrl = DesktopController(cfg)
    ctrl.initialize_system()
    with ctrl.permissions.writable_scope("lock initial"):
        ctrl.store.lock_store_metadata()

    cache = EmbeddingCache(cfg.embedding_cache_path)
    cache.get_or_compute("2502.00001", "stale-chunk", lambda _t: [1.0, 0.0, 0.0])

    env_file = tmp_path / ".env"
    info = ctrl.switch_embedding_model("qwen3-embedding-8b", env_path=env_file)
    assert info["new_model"] == "qwen3-embedding-8b"
    assert info["new_dimensions"] == 4096
    assert info["cleared_cache_entries"] == 1
    assert ctrl.permissions.is_writable() is False
    env_text = env_file.read_text(encoding="utf-8")
    assert "EMBEDDING_MODEL=qwen3-embedding-8b" in env_text
    assert "EMBEDDING_DIMENSIONS=4096" in env_text


# ---------------------------------------------------------------------------
# 2.6 Thread-Safety & Atomic Temp File Race Protection on Windows
# ---------------------------------------------------------------------------


def test_budget_ledger_concurrent_pre_deduct_and_commit_thread_safe(
    temp_runtime: Path,
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from ai_arch_kb.ledger import BudgetLedger

    ledger = BudgetLedger(
        ledger_dir=temp_runtime / "ledger",
        single_call_budget_usd=0.25,
        daily_budget_usd=100.0,
    )
    errors: list[Exception] = []

    def _worker(i: int) -> None:
        try:
            for _ in range(10):
                tx = ledger.pre_deduct(
                    model="deepseek-v4.1-flash",
                    stage="tier1_claim_extract",
                    estimated_cost_usd=0.01,
                )
                ledger.commit_usage(
                    tx_id=tx,
                    input_tokens=100,
                    output_tokens=50,
                    actual_cost_usd=0.001,
                    model="deepseek-v4.1-flash",
                    stage="tier1_claim_extract",
                )
        except Exception as exc:
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, range(8)))

    assert errors == [], f"Concurrent ledger errors: {errors[:3]}"
    snap = ledger.get_snapshot()
    assert snap["total_calls"] == 80
    assert snap["daily_reserved_usd"] == 0.0
    assert snap["total_input_tokens"] == 8000
    assert snap["total_output_tokens"] == 4000


def test_embed_batch_aborts_ledger_on_error_and_cache_dedups_and_refreshes_stale_dim(
    temp_runtime: Path,
) -> None:
    from types import SimpleNamespace

    from ai_arch_kb.ledger import BudgetLedger

    # 1. Error path: embed_batch must abort ledger transaction so daily_reserved_usd returns to 0
    class _FailingEmbeddingsAPI:
        def create(self, *, model: str, input: Any) -> Any:
            raise RuntimeError("503 Service Unavailable")

    ledger = BudgetLedger(ledger_dir=temp_runtime / "ledger")
    emb = OpenAIEmbeddingClient(
        api_key="test-key",
        model="qwen3-embedding-8b",
        ledger=ledger,
        client=SimpleNamespace(embeddings=_FailingEmbeddingsAPI()),
    )
    with pytest.raises(RuntimeError, match="503 Service Unavailable"):
        emb.embed_batch(["hello", "world"], batch_size=2)
    snap = ledger.get_snapshot()
    assert snap["daily_reserved_usd"] == 0.0
    assert snap["total_calls"] == 0

    # 2. EmbeddingCache.get_or_compute_batch deduplicates missing items & refreshes stale dim
    cache = EmbeddingCache(temp_runtime / "external_store" / "batch_cache.json")
    cache.get_or_compute("p1", "stale-text", lambda _t: [1.0, 0.0])  # 2-dim stale vector
    seen_batch: list[str] = []

    def _batch_fn(texts: list[str]) -> list[list[float]]:
        seen_batch.extend(texts)
        return [[0.25, 0.25, 0.25, 0.25] for _ in texts]

    vecs, hits, misses = cache.get_or_compute_batch(
        items=[("p1", "stale-text"), ("p2", "dup-text"), ("p2", "dup-text")],
        embed_batch_fn=_batch_fn,
        expected_dim=4,
    )
    assert hits == 0
    assert misses == 3
    assert seen_batch == ["stale-text", "dup-text"]  # duplicate sent only once
    assert all(len(v) == 4 for v in vecs)


def test_batch_extract_and_audit_isolates_permanent_failures_and_mixed_verdicts(
    temp_runtime: Path,
    temp_external_store: Path,
    sample_html: str,
) -> None:
    cfg = SystemConfig(runtime_root=temp_runtime, external_store_root=temp_external_store)
    ctrl = DesktopController(cfg)
    ctrl.initialize_system()
    for pid in ("2502.00010", "2502.00011"):
        save_source_bundle(
            sources_dir=cfg.sources_dir,
            permission_controller=ctrl.permissions,
            paper_id=pid,
            html=sample_html,
        )

    class _MixedExtractor(ClaimExtractorProtocol):
        def extract_claims(
            self,
            paper_id: str,
            title: str,
            markdown: str,
            anchors: list[Anchor],
            source_priority: int = 1,
            max_claims: int = 8,
        ) -> list[ClaimRecord]:
            if paper_id == "2502.00010":
                raise RuntimeError("Permanent upstream 500")
            return [_make_claim(paper_id, 1), _make_claim(paper_id, 2), _make_claim(paper_id, 3)]

        def retry_rejected_claims(self, **_kwargs: Any) -> list[ClaimRecord]:
            return []

    class _MixedAuditor(ClaimAuditorProtocol):
        def audit(self, item: ReviewItem, paper_markdown: str = "") -> ClaimAuditDecision:
            return ClaimAuditDecision(verdict="approve", reason="ok")

        def audit_paper_batch(
            self, items: list[ReviewItem], paper_markdown: str
        ) -> dict[str, ClaimAuditDecision]:
            return {
                "2502.00011-c1": ClaimAuditDecision(verdict="approve", reason="verified"),
                "2502.00011-c2": ClaimAuditDecision(verdict="reject", reason="hallucinated"),
                "2502.00011-c3": ClaimAuditDecision(verdict="needs_human", reason="ambiguous"),
            }

    res = ctrl.batch_extract_and_audit_papers(
        max_workers=2,
        max_retries=1,
        retry_delay_sec=0.0,
        extractor=_MixedExtractor(),
        auditor=_MixedAuditor(),
    )
    assert res["processed"] == 1
    assert "2502.00010" in res["failed"]
    assert res["approved"] == ["2502.00011-c1"]
    assert res["rejected"] == ["2502.00011-c2"]
    assert res["needs_human"] == ["2502.00011-c3"]
    assert ctrl.store.count() == 1


def test_atomic_write_text_retries_windows_permission_error_and_cleans_orphan_tmp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os as _os

    from ai_arch_kb.config import atomic_write_text

    target = tmp_path / "state.json"
    real_replace = _os.replace
    calls = 0

    def _flaky_replace(src: Any, dst: Any) -> None:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise PermissionError("simulated Windows lock")
        real_replace(src, dst)

    monkeypatch.setattr("ai_arch_kb.config.os.replace", _flaky_replace)
    atomic_write_text(target, '{"ok": true}')
    assert calls == 3
    assert target.read_text(encoding="utf-8") == '{"ok": true}'
    assert list(tmp_path.glob("*.tmp")) == []

    # Permanent failure must clean up its .tmp file
    def _always_fail(_src: Any, _dst: Any) -> None:
        raise PermissionError("permanent lock")

    monkeypatch.setattr("ai_arch_kb.config.os.replace", _always_fail)
    with pytest.raises(PermissionError, match="permanent lock"):
        atomic_write_text(target, '{"ok": false}')
    assert list(tmp_path.glob("*.tmp")) == []
