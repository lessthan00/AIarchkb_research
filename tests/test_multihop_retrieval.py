"""Tests for SAG2-style Python state-machine multi-hop retrieval with DeepSeek batch judging."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_arch_kb.permissions import PermissionController
from ai_arch_kb.retrieval.multihop import (
    BatchJudgeProtocol,
    MultiHopRetriever,
    validate_tier1_model,
)
from ai_arch_kb.schemas import ClaimRecord, HopJudgment, RelevantEvidence
from ai_arch_kb.store.lancedb_store import KnowledgeStore


class FakeBatchJudge(BatchJudgeProtocol):
    def __init__(self, responses: list[HopJudgment | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, list[str]]] = []

    def judge_batch(self, query: str, candidates: list[ClaimRecord]) -> HopJudgment:
        self.calls.append((query, [c.claim_id for c in candidates]))
        if not self._responses:
            return HopJudgment(relevant_ids=[], next_queries=[])
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _build_store(temp_runtime: Path) -> KnowledgeStore:
    chassis = temp_runtime / "readonly_chassis"
    chassis.mkdir(parents=True, exist_ok=True)
    controller = PermissionController(chassis)
    store = KnowledgeStore(db_dir=chassis / "lancedb", permission_controller=controller)
    claims = [
        ClaimRecord(
            claim_id="c1",
            paper_id="2502.00001",
            claim_type="mechanism",
            mechanism="MLA compresses KV cache with low-rank projection",
            result="93.3% KV reduction",
            source_anchor="sec-method",
            scale_boundary="7B, 128K",
        ),
        ClaimRecord(
            claim_id="c2",
            paper_id="2502.00001",
            claim_type="mechanism",
            mechanism="Decoupled RoPE carries rotary positional embedding separately from latent KV",
            result="Preserves positional accuracy during matrix absorption",
            source_anchor="sec-rope",
            scale_boundary="7B, 128K",
        ),
        ClaimRecord(
            claim_id="c3",
            paper_id="2502.00003",
            claim_type="result",
            mechanism="FlashAttention-3 overlaps GEMM and softmax on Hopper GPUs",
            result="75% hardware utilization",
            source_anchor="sec-eval",
            scale_boundary="H100 GPU",
        ),
    ]
    with controller.writable_scope("seed"):
        store.upsert_claims(claims)
    return store


def test_tier1_model_forbids_thinking_models() -> None:
    validate_tier1_model("deepseek-chat")
    with pytest.raises(ValueError, match="non-thinking"):
        validate_tier1_model("deepseek-reasoner")
    with pytest.raises(ValueError, match="non-thinking"):
        validate_tier1_model("deepseek-r1")


def test_multihop_executes_hop2_pure_bm25_and_deduplicates(temp_runtime: Path) -> None:
    store = _build_store(temp_runtime)
    judge = FakeBatchJudge(
        [
            HopJudgment(
                relevant_ids=[RelevantEvidence(claim_id="c1", reason="Direct KV compression")],
                next_queries=["Decoupled RoPE matrix absorption"],
            ),
            HopJudgment(
                relevant_ids=[RelevantEvidence(claim_id="c2", reason="Explains RoPE handling")],
                next_queries=["should not run because max_hops=2"],
            ),
        ]
    )

    retriever = MultiHopRetriever(store=store, judge=judge, max_hops=2, top_k=10)
    result = retriever.retrieve("MLA KV cache compression")

    assert result.hops_executed == 2
    assert result.degraded_to_hop1 is False
    ids = [c.claim_id for c in result.evidence]
    assert ids == ["c1", "c2"]
    assert len(judge.calls) == 2


def test_multihop_retries_once_then_falls_back_to_hop1(temp_runtime: Path) -> None:
    store = _build_store(temp_runtime)
    judge = FakeBatchJudge(
        [
            ValueError("invalid json 1"),
            ValueError("invalid json 2"),
        ]
    )

    retriever = MultiHopRetriever(store=store, judge=judge, max_hops=2, top_k=5)
    result = retriever.retrieve("MLA KV cache")

    assert result.degraded_to_hop1 is True
    assert len(judge.calls) == 2  # initial attempt + 1 retry
    assert len(result.evidence) >= 1
    assert result.evidence[0].claim_id == "c1"
