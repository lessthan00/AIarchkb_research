"""TDD tests for Stage-2 hybrid BM25+Embedding search, FTS index, and challenge report browser."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ai_arch_kb.config import SystemConfig
from ai_arch_kb.desktop.controller import DesktopController
from ai_arch_kb.ledger import BudgetLedger
from ai_arch_kb.permissions import PermissionController
from ai_arch_kb.retrieval.challenger import save_challenge_report
from ai_arch_kb.schemas import ChallengeReport, ClaimRecord
from ai_arch_kb.store.lancedb_store import (
    EmbeddingCache,
    KnowledgeStore,
    OpenAIEmbeddingClient,
)


class _FakeEmbeddingsAPI:
    def __init__(self, vector: list[float]) -> None:
        self.vector = vector
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=list(self.vector))],
            usage=SimpleNamespace(prompt_tokens=20),
        )


class _FakeOpenAIEmbedClient:
    def __init__(self, vector: list[float]) -> None:
        self.embeddings = _FakeEmbeddingsAPI(vector)


def test_openai_embedding_client_uses_ledger_pre_deduct(temp_runtime: Path) -> None:
    ledger = BudgetLedger(ledger_dir=temp_runtime / "ledger")
    fake = _FakeOpenAIEmbedClient([0.1, 0.2, 0.7])
    embedder = OpenAIEmbeddingClient(
        api_key="test-key",
        model="text-embedding-3-small",
        ledger=ledger,
        client=fake,
    )
    vec = embedder("latent attention kv cache")
    assert vec == [0.1, 0.2, 0.7]
    snap = ledger.get_snapshot()
    assert snap["total_calls"] == 1
    assert snap["daily_reserved_usd"] == 0.0


def test_stage2_hybrid_search_rrf_fuses_bm25_and_cached_embeddings(
    temp_runtime: Path,
    temp_external_store: Path,
) -> None:
    perm = PermissionController(temp_runtime / "readonly_chassis")
    store = KnowledgeStore(
        db_dir=temp_runtime / "readonly_chassis" / "lancedb",
        permission_controller=perm,
    )
    claims = [
        ClaimRecord(
            claim_id="c-bm25",
            paper_id="2405.04434",
            claim_type="mechanism",
            mechanism="Exact keyword Sparse Routing MoE",
            result="Balances expert load",
            source_anchor="sec-1",
            scale_boundary="16B MoE",
        ),
        ClaimRecord(
            claim_id="c-semantic",
            paper_id="2502.00001",
            claim_type="result",
            mechanism="Low-rank key-value state bottleneck projection",
            result="Cuts decoding memory footprint by 93%",
            source_anchor="sec-2",
            scale_boundary="7B 128K",
        ),
    ]
    with perm.writable_scope("seed hybrid test"):
        store.upsert_claims(claims)

    cache = EmbeddingCache(temp_external_store / "embedding_cache.json")
    embed_calls = 0

    def fake_embed(text: str) -> list[float]:
        nonlocal embed_calls
        embed_calls += 1
        low = text.lower()
        if "memory" in low or "kv" in low or "bottleneck" in low:
            return [1.0, 0.0]
        return [0.0, 1.0]

    # Query uses semantic terms ("KV memory compression") that do not match c-bm25 keywords
    hits = store.search_hybrid(
        query="KV memory compression",
        embed_fn=fake_embed,
        cache=cache,
        limit=2,
    )
    assert len(hits) >= 1
    assert hits[0].claim_id == "c-semantic"
    first_call_count = embed_calls

    # Second search reuses cached claim embeddings (only embeds query once)
    hits2 = store.search_hybrid(
        query="KV memory compression",
        embed_fn=fake_embed,
        cache=cache,
        limit=2,
    )
    assert hits2[0].claim_id == "c-semantic"
    assert embed_calls == first_call_count + 1


def test_stage2_rrf_ranks_dual_bm25_and_vector_match_above_single_channel(
    temp_runtime: Path,
    temp_external_store: Path,
) -> None:
    perm = PermissionController(temp_runtime / "readonly_chassis")
    store = KnowledgeStore(
        db_dir=temp_runtime / "readonly_chassis" / "lancedb",
        permission_controller=perm,
    )
    claims = [
        ClaimRecord(
            claim_id="c-bm25-only",
            paper_id="p1",
            claim_type="mechanism",
            mechanism="RoPE rotary positional embedding frequency scaling",
            result="Extends context window",
            source_anchor="s1",
            scale_boundary="7B",
        ),
        ClaimRecord(
            claim_id="c-vec-only",
            paper_id="p2",
            claim_type="mechanism",
            mechanism="Sinusoidal phase angle interpolation for long sequences",
            result="Improves extrapolation",
            source_anchor="s2",
            scale_boundary="7B",
        ),
        ClaimRecord(
            claim_id="c-both",
            paper_id="p3",
            claim_type="mechanism",
            mechanism="RoPE rotary positional embedding with NTK-aware phase scaling",
            result="Best long-context extrapolation",
            source_anchor="s3",
            scale_boundary="7B",
        ),
    ]
    with perm.writable_scope("seed 3-way rrf"):
        store.upsert_claims(claims)

    cache = EmbeddingCache(temp_external_store / "rrf_cache.json")

    def fake_embed(text: str) -> list[float]:
        if "NTK-aware" in text or text == "RoPE rotary":
            return [1.0, 0.0]
        if "Sinusoidal" in text:
            return [0.95, 0.1]
        return [0.0, 1.0]

    resp = store.search_hybrid_detailed(
        query="RoPE rotary",
        embed_fn=fake_embed,
        cache=cache,
        limit=3,
    )
    # c-both hits BOTH BM25 and Vector -> highest combined RRF score
    assert resp.hits[0].claim.claim_id == "c-both"
    assert resp.hits[0].bm25_rank is not None
    assert resp.hits[0].vector_rank == 1
    assert resp.hits[0].rrf_score > resp.hits[1].rrf_score


def test_desktop_controller_loads_saved_challenge_report_history(
    temp_runtime: Path,
    temp_external_store: Path,
) -> None:
    cfg = SystemConfig(
        runtime_root=temp_runtime,
        external_store_root=temp_external_store,
        max_cpu_threads=4,
    )
    ctrl = DesktopController(cfg)
    ctrl.initialize_system()

    saved = save_challenge_report(
        report=ChallengeReport(
            feasibility="CPU feasible for toy scale.",
            conflicts=["Scale extrapolation risk."],
            counter_arguments=["Extra matmul overhead."],
            small_scale_experiment_plan=["Run 4-thread CPU microbenchmark."],
            cited_claim_ids=["c1"],
        ),
        research_direction="Verify MLA on CPU",
        evidence=[],
        reports_dir=cfg.reports_dir,
    )
    reports = ctrl.list_challenge_reports()
    assert len(reports) == 1
    loaded = ctrl.load_challenge_report(reports[0])
    assert loaded.research_direction == "Verify MLA on CPU"
    assert loaded.markdown_path == saved.markdown_path
