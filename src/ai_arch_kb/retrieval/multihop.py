"""SAG2-style Python state-machine multi-hop retrieval with DeepSeek batch judging."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any

from ai_arch_kb.config import create_openai_client
from ai_arch_kb.ledger import BudgetLedger
from ai_arch_kb.schemas import ClaimRecord, HopJudgment, MultiHopResult
from ai_arch_kb.store.lancedb_store import KnowledgeStore

_FORBIDDEN_THINKING_MARKERS = ("reasoner", "r1", "o1", "o3", "thinking")
_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def _strip_json_fence(raw: str) -> str:
    match = _JSON_FENCE_RE.match(raw)
    return match.group(1) if match else raw.strip()


def validate_tier1_model(model_name: str) -> None:
    """Enforce non-thinking fast models for Tier-1 batch judging."""
    lowered = model_name.lower().strip()
    for marker in _FORBIDDEN_THINKING_MARKERS:
        if marker in lowered:
            raise ValueError(
                f"Tier-1 batch judge must use a non-thinking model (e.g. deepseek-chat), "
                f"got '{model_name}'"
            )


class BatchJudgeProtocol(ABC):
    """Protocol for Tier-1 batch evidence judging."""

    @abstractmethod
    def judge_batch(self, query: str, candidates: list[ClaimRecord]) -> HopJudgment:
        """Judge a batch of candidate claims and propose 2-3 English next-hop queries."""


class DeepSeekBatchJudge(BatchJudgeProtocol):
    """OpenAI-compatible DeepSeek-Chat batch judge (non-thinking + JSON Mode + Pydantic)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-chat",
        ledger: BudgetLedger | None = None,
        estimated_cost_usd: float = 0.01,
        client: Any | None = None,
        reasoning_effort: str = "",
    ) -> None:
        validate_tier1_model(model)
        self.model = model
        self.ledger = ledger
        self.estimated_cost_usd = estimated_cost_usd
        self.reasoning_effort = reasoning_effort.strip().lower()
        self.client: Any = (
            client
            if client is not None
            else create_openai_client(api_key=api_key, base_url=base_url)
        )

    def judge_batch(self, query: str, candidates: list[ClaimRecord]) -> HopJudgment:
        candidate_payload = [
            {
                "claim_id": c.claim_id,
                "paper_id": c.paper_id,
                "claim_type": c.claim_type,
                "mechanism": c.mechanism,
                "result": c.result,
                "source_anchor": c.source_anchor,
                "scale_boundary": c.scale_boundary,
            }
            for c in candidates
        ]
        system_prompt = (
            "You are a strict AI-architecture evidence filter. "
            "Given a research query and candidate claims, return ONLY valid JSON matching: "
            '{"relevant_ids": [{"claim_id": "...", "reason": "..."}], '
            '"next_queries": ["precise English term 1", "precise English term 2"]}. '
            "Propose at most 3 precise English technical queries if mechanisms are missing."
        )
        user_prompt = json.dumps(
            {"query": query, "candidates": candidate_payload},
            ensure_ascii=False,
        )

        tx_id: str | None = None
        if self.ledger is not None:
            tx_id = self.ledger.pre_deduct(
                model=self.model,
                stage="multihop_batch_judge",
                estimated_cost_usd=self.estimated_cost_usd,
            )

        try:
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0.0,
            }
            if self.reasoning_effort:
                kwargs["reasoning_effort"] = self.reasoning_effort
            response = self.client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content or "{}"
            judgment = HopJudgment.model_validate_json(_strip_json_fence(content))

            if self.ledger is not None and tx_id is not None:
                usage: Any = response.usage
                in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                cost = (in_tok * 0.27 + out_tok * 1.10) / 1_000_000.0
                self.ledger.commit_usage(
                    tx_id=tx_id,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    actual_cost_usd=cost,
                    model=self.model,
                    stage="multihop_batch_judge",
                )
            return judgment
        except Exception:
            if self.ledger is not None and tx_id is not None:
                self.ledger.abort_transaction(
                    tx_id=tx_id,
                    model=self.model,
                    stage="multihop_batch_judge",
                )
            raise


class MultiHopRetriever:
    """Python state machine enforcing bounded SAG2-style multi-hop evidence retrieval."""

    def __init__(
        self,
        store: KnowledgeStore,
        judge: BatchJudgeProtocol,
        max_hops: int = 2,
        top_k: int = 15,
    ) -> None:
        if not 1 <= max_hops <= 3:
            raise ValueError("max_hops must be between 1 and 3")
        self.store = store
        self.judge = judge
        self.max_hops = max_hops
        self.top_k = top_k

    def _judge_with_single_retry(
        self, query: str, candidates: list[ClaimRecord]
    ) -> HopJudgment | None:
        for _attempt in range(2):
            try:
                return self.judge.judge_batch(query, candidates)
            except Exception:
                continue
        return None

    def retrieve(
        self,
        query: str,
        paper_id: str | None = None,
        max_source_priority: int | None = None,
        claim_type: str | None = None,
    ) -> MultiHopResult:
        # Hop 1: Initial recall
        hop1_candidates = self.store.search_bm25(
            query=query,
            limit=self.top_k,
            paper_id=paper_id,
            max_source_priority=max_source_priority,
            claim_type=claim_type,
        )
        executed_queries = [query]
        if not hop1_candidates:
            return MultiHopResult(
                query=query,
                hops_executed=1,
                degraded_to_hop1=False,
                evidence=[],
                executed_queries=executed_queries,
            )

        selected_by_id: dict[str, ClaimRecord] = {}
        reasons: dict[str, str] = {}
        candidate_pool: dict[str, ClaimRecord] = {c.claim_id: c for c in hop1_candidates}

        judgment = self._judge_with_single_retry(query, hop1_candidates)
        if judgment is None:
            # Graceful degradation: return Hop-1 Top-K directly
            return MultiHopResult(
                query=query,
                hops_executed=1,
                degraded_to_hop1=True,
                evidence=hop1_candidates,
                executed_queries=executed_queries,
            )

        for rel in judgment.relevant_ids:
            if rel.claim_id in candidate_pool:
                selected_by_id[rel.claim_id] = candidate_pool[rel.claim_id]
                reasons[rel.claim_id] = rel.reason

        hops_executed = 1
        pending_queries = [q.strip() for q in judgment.next_queries if q.strip()][:3]

        # Hop 2..max_hops: Pure BM25 + metadata filtering (no repeated embedding calls)
        while pending_queries and hops_executed < self.max_hops:
            hops_executed += 1
            next_hop_candidates: list[ClaimRecord] = []
            seen_batch_ids: set[str] = set()

            for sub_query in pending_queries:
                executed_queries.append(sub_query)
                hits = self.store.search_bm25(
                    query=sub_query,
                    limit=self.top_k,
                    paper_id=paper_id,
                    max_source_priority=max_source_priority,
                    claim_type=claim_type,
                )
                for hit in hits:
                    if hit.claim_id not in selected_by_id and hit.claim_id not in seen_batch_ids:
                        seen_batch_ids.add(hit.claim_id)
                        next_hop_candidates.append(hit)
                        candidate_pool[hit.claim_id] = hit

            if not next_hop_candidates:
                break

            hop_judgment = self._judge_with_single_retry(query, next_hop_candidates)
            if hop_judgment is None:
                break

            for rel in hop_judgment.relevant_ids:
                if rel.claim_id in candidate_pool:
                    selected_by_id[rel.claim_id] = candidate_pool[rel.claim_id]
                    reasons[rel.claim_id] = rel.reason

            pending_queries = [q.strip() for q in hop_judgment.next_queries if q.strip()][:3]

        return MultiHopResult(
            query=query,
            hops_executed=hops_executed,
            degraded_to_hop1=False,
            evidence=list(selected_by_id.values()),
            reasons=reasons,
            executed_queries=executed_queries,
        )
