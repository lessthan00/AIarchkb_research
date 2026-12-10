"""TDD tests for polished 3-mode retrieval (BM25, SAG2 multi-hop, Stage-2 hybrid)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_arch_kb.config import SystemConfig
from ai_arch_kb.desktop.controller import DesktopController
from ai_arch_kb.permissions import PermissionController
from ai_arch_kb.retrieval.multihop import BatchJudgeProtocol, MultiHopRetriever
from ai_arch_kb.schemas import ClaimRecord, HopJudgment, RelevantEvidence
from ai_arch_kb.store.lancedb_store import EmbeddingCache, KnowledgeStore


class _FakeJudge(BatchJudgeProtocol):
    def judge_batch(self, query: str, candidates: list[ClaimRecord]) -> HopJudgment:
        return HopJudgment(
            relevant_ids=[
                RelevantEvidence(
                    claim_id=c.claim_id,
                    reason=f"Directly addresses {query} via {c.claim_type}",
                )
                for c in candidates[:1]
            ],
            next_queries=["low-rank KV compression"],
        )


def _seed_claims(store: KnowledgeStore, perm: PermissionController) -> None:
    claims = [
        ClaimRecord(
            claim_id="c-mech-1",
            paper_id="2502.00001",
            claim_type="mechanism",
            mechanism="Multi-Head Latent Attention projects KV into low-rank latent vector d_c=512",
            result="Compresses KV cache memory",
            source_anchor="sec-method",
            scale_boundary="7B model, 128K context",
            source_priority=1,
            approved=True,
        ),
        ClaimRecord(
            claim_id="c-res-1",
            paper_id="2502.00001",
            claim_type="result",
            mechanism="MLA latent KV compression",
            result="93.3% KV cache reduction and 1.8x throughput",
            source_anchor="sec-intro",
            scale_boundary="7B model, 2T tokens",
            source_priority=1,
            approved=True,
        ),
        ClaimRecord(
            claim_id="c-bound-1",
            paper_id="2405.04434",
            claim_type="boundary",
            mechanism="MoE auxiliary-loss-free load balancing",
            result="Avoids routing collapse",
            source_anchor="sec-3",
            scale_boundary="16B MoE, 2T tokens",
            source_priority=3,
            approved=True,
        ),
    ]
    with perm.writable_scope("seed retrieval polish claims"):
        store.upsert_claims(claims)


def test_bm25_and_multihop_support_claim_type_and_priority_filters(
    temp_runtime: Path,
) -> None:
    perm = PermissionController(temp_runtime / "readonly_chassis")
    store = KnowledgeStore(
        db_dir=temp_runtime / "readonly_chassis" / "lancedb",
        permission_controller=perm,
    )
    _seed_claims(store, perm)

    mech_only = store.search_bm25(query="KV cache", claim_type="mechanism")
    assert [c.claim_id for c in mech_only] == ["c-mech-1"]

    res_only = store.search_bm25(query="KV cache", claim_type="result")
    assert [c.claim_id for c in res_only] == ["c-res-1"]

    # Priority filter excludes priority=3 claim
    p1_only = store.search_bm25(query="MoE routing", max_source_priority=1)
    assert p1_only == []

    # Multi-hop propagates claim_type filter
    retriever = MultiHopRetriever(store=store, judge=_FakeJudge(), max_hops=2, top_k=5)
    mh = retriever.retrieve(query="KV cache", claim_type="mechanism")
    assert all(c.claim_type == "mechanism" for c in mh.evidence)
    assert "c-mech-1" in mh.reasons


def test_bm25_partial_substring_fallback_recovers_missed_tokens(
    temp_runtime: Path,
) -> None:
    perm = PermissionController(temp_runtime / "readonly_chassis")
    store = KnowledgeStore(
        db_dir=temp_runtime / "readonly_chassis" / "lancedb",
        permission_controller=perm,
    )
    _seed_claims(store, perm)

    # Mid-word substring ("tention") that stemmed FTS misses -> explicitly triggers fallback
    hits, used_fallback = store.search_bm25_with_meta(query="tention", limit=5)
    assert used_fallback is True
    assert len(hits) >= 1
    assert hits[0].claim_id == "c-mech-1"

    # Normal English FTS query does NOT use fallback
    fts_hits, fts_fallback = store.search_bm25_with_meta(query="KV cache", limit=5)
    assert fts_fallback is False
    assert len(fts_hits) >= 1


def test_retrieval_handles_empty_query_empty_db_and_quoted_paper_id(
    temp_runtime: Path,
) -> None:
    perm = PermissionController(temp_runtime / "readonly_chassis")
    store = KnowledgeStore(
        db_dir=temp_runtime / "readonly_chassis" / "lancedb",
        permission_controller=perm,
    )
    # Empty DB returns cleanly without raising
    assert store.search_bm25("KV cache") == []
    assert store.list_claims() == []

    _seed_claims(store, perm)
    # Empty / whitespace query returns []
    assert store.search_bm25("") == []
    assert store.search_bm25("   ") == []
    # Single quote in paper_id is escaped safely without SQL error
    assert store.search_bm25("KV cache", paper_id="2502'00001") == []


def test_hybrid_search_detailed_returns_ranks_cosine_and_cache_stats(
    temp_runtime: Path,
    temp_external_store: Path,
) -> None:
    perm = PermissionController(temp_runtime / "readonly_chassis")
    store = KnowledgeStore(
        db_dir=temp_runtime / "readonly_chassis" / "lancedb",
        permission_controller=perm,
    )
    _seed_claims(store, perm)
    cache = EmbeddingCache(temp_external_store / "embedding_cache.json")

    def fake_embed(text: str) -> list[float]:
        return [1.0, 0.0] if "93.3%" in text or "compression" in text.lower() else [0.2, 0.9]

    detailed = store.search_hybrid_detailed(
        query="compression",
        embed_fn=fake_embed,
        cache=cache,
        limit=3,
        claim_type="result",
    )
    assert len(detailed.hits) == 1
    hit = detailed.hits[0]
    assert hit.claim.claim_id == "c-res-1"
    assert hit.rrf_score > 0.0
    assert hit.cosine_score is not None and hit.cosine_score > 0.9
    assert hit.vector_rank == 1
    assert detailed.cache_misses == 1
    assert detailed.cache_hits == 0

    # Second run hits EmbeddingCache
    detailed2 = store.search_hybrid_detailed(
        query="compression",
        embed_fn=fake_embed,
        cache=cache,
        limit=3,
        claim_type="result",
    )
    assert detailed2.cache_hits == 1
    assert detailed2.cache_misses == 0


def test_desktop_controller_search_detailed_all_three_modes_and_errors(
    temp_runtime: Path,
    temp_external_store: Path,
    sample_html: str,
    monkeypatch: pytest.MonkeyPatch,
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
    _seed_claims(ctrl.store, ctrl.permissions)

    # 1. Stage-1 BM25 mode
    res = ctrl.search_detailed(
        query="KV cache",
        mode="bm25",
        limit=5,
        claim_type="result",
    )
    assert res.mode == "bm25"
    assert res.used_fallback is False
    assert len(res.hits) == 1
    assert res.hits[0].claim.claim_id == "c-res-1"
    assert "93.3%" in res.hits[0].source_excerpt

    # 2. Missing API keys raise clear errors for multihop & hybrid
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        ctrl.search_detailed(query="KV cache", mode="multihop")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        ctrl.search_detailed(query="KV cache", mode="hybrid")

    # 3. SAG2 multi-hop mode through search_detailed (with stubbed judge)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-ds-key")
    monkeypatch.setattr(
        "ai_arch_kb.desktop.controller.DeepSeekBatchJudge",
        lambda **_kw: _FakeJudge(),
    )
    mh_res = ctrl.search_detailed(
        query="KV cache",
        mode="multihop",
        limit=5,
        claim_type="mechanism",
        max_hops=2,
    )
    assert mh_res.mode == "multihop"
    assert mh_res.hops_executed == 2
    assert len(mh_res.executed_queries) >= 2
    assert len(mh_res.hits) == 1
    assert mh_res.hits[0].reason != ""
    assert "d_c = 512" in mh_res.hits[0].source_excerpt

    # 4. Stage-2 hybrid mode through search_detailed (with stubbed embedder)
    monkeypatch.setenv("OPENAI_API_KEY", "test-oai-key")
    monkeypatch.setattr(
        "ai_arch_kb.desktop.controller.OpenAIEmbeddingClient",
        lambda **_kw: lambda txt: [1.0, 0.0] if "93.3%" in txt else [0.1, 0.9],
    )
    hyb_res = ctrl.search_detailed(
        query="93.3%",
        mode="hybrid",
        limit=5,
        claim_type="result",
    )
    assert hyb_res.mode == "hybrid"
    assert len(hyb_res.hits) == 1
    assert hyb_res.hits[0].rrf_score > 0.0
    assert "93.3%" in hyb_res.hits[0].source_excerpt
    assert hyb_res.cache_misses == 1
