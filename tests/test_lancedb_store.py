"""Tests for LanceDB embedded store (Stage 1 BM25 + Stage 2 embedding cache & metadata lock)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_arch_kb.permissions import PermissionController, ReadOnlyChassisError
from ai_arch_kb.schemas import ClaimRecord
from ai_arch_kb.store.lancedb_store import (
    EmbeddingCache,
    KnowledgeStore,
    StoreMetadataMismatchError,
)


def _sample_claims() -> list[ClaimRecord]:
    return [
        ClaimRecord(
            claim_id="c1",
            paper_id="2502.00001",
            claim_type="mechanism",
            mechanism="Multi-Head Latent Attention (MLA) projects KV into low-rank latent vector",
            result="93.3% KV cache reduction",
            source_anchor="sec-method",
            scale_boundary="7B model, 128K context",
            source_priority=1,
        ),
        ClaimRecord(
            claim_id="c2",
            paper_id="2502.00002",
            claim_type="result",
            mechanism="Grouped-Query Attention (GQA) shares key-value heads across query groups",
            result="4x KV cache reduction with minimal quality drop",
            source_anchor="sec-results",
            scale_boundary="70B model, 4K context",
            source_priority=2,
        ),
    ]


def test_stage1_bm25_indexing_requires_writable_permission_and_filters_metadata(
    temp_runtime: Path,
) -> None:
    chassis = temp_runtime / "readonly_chassis"
    db_dir = chassis / "lancedb"
    chassis.mkdir(parents=True, exist_ok=True)

    controller = PermissionController(chassis)
    controller.lock()
    store = KnowledgeStore(db_dir=db_dir, permission_controller=controller)

    # Writing while locked must fail
    with pytest.raises(ReadOnlyChassisError):
        store.upsert_claims(_sample_claims())

    # Writing inside writable_scope succeeds
    with controller.writable_scope("approve claims"):
        store.upsert_claims(_sample_claims())

    # Reading works even when chassis is locked read-only
    assert controller.is_writable() is False
    hits = store.search_bm25("Multi-Head Latent Attention KV cache", limit=5)
    assert len(hits) >= 1
    assert hits[0].claim_id == "c1"

    # Metadata filter by paper_id and source_priority
    filtered = store.search_bm25(
        "KV cache reduction",
        limit=5,
        paper_id="2502.00002",
        max_source_priority=2,
    )
    assert len(filtered) == 1
    assert filtered[0].claim_id == "c2"


def test_stage2_embedding_cache_and_metadata_lock(temp_runtime: Path) -> None:
    cache_path = temp_runtime / "external_store" / "embedding_cache.json"
    cache = EmbeddingCache(cache_path)

    call_count = 0

    def fake_embed(text: str) -> list[float]:
        nonlocal call_count
        call_count += 1
        return [0.1, 0.2, 0.3, 0.4]

    vec1 = cache.get_or_compute("2502.00001", "chunk-text-1", fake_embed)
    vec2 = cache.get_or_compute("2502.00001", "chunk-text-1", fake_embed)
    assert vec1 == vec2
    assert call_count == 1  # Second call hit local (paper_id, chunk_hash) cache

    # Store metadata lock prevents silent embedding model/dimension drift
    chassis = temp_runtime / "readonly_chassis"
    chassis.mkdir(parents=True, exist_ok=True)
    controller = PermissionController(chassis)
    store = KnowledgeStore(
        db_dir=chassis / "lancedb",
        permission_controller=controller,
        embedding_model="text-embedding-3-small",
        embedding_dimensions=4,
        chunking_version="v1",
    )
    with controller.writable_scope("init meta"):
        store.lock_store_metadata()

    # Reopening with mismatched embedding dimensions raises error
    bad_store = KnowledgeStore(
        db_dir=chassis / "lancedb",
        permission_controller=controller,
        embedding_model="text-embedding-3-small",
        embedding_dimensions=1536,
        chunking_version="v1",
    )
    with pytest.raises(StoreMetadataMismatchError):
        bad_store.verify_store_metadata()
