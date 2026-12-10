"""TDD tests for polished 3-mode retrieval (BM25, SAG2 multi-hop, Stage-2 hybrid)."""

from __future__ import annotations

from pathlib import Path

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

    # Partial token / mixed CJK+ASCII query where FTS alone can return 0 hits
    hits = store.search_bm25(query="低秩 d_c=512", limit=5)
    assert len(hits) >= 1
    assert hits[0].claim_id == "c-mech-1"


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


def test_desktop_controller_search_detailed_attaches_anchor_source_excerpt(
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
    _seed_claims(ctrl.store, ctrl.permissions)

    res = ctrl.search_detailed(
        query="KV cache",
        mode="bm25",
        limit=5,
        claim_type="result",
    )
    assert res.mode == "bm25"
    assert len(res.hits) == 1
    assert res.hits[0].claim.claim_id == "c-res-1"
    assert "93.3%" in res.hits[0].source_excerpt
