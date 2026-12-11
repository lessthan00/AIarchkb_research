"""LanceDB embedded store (Stage 1 BM25 + filters; Stage 2 vector cache & metadata lock)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import lancedb
import pyarrow as pa
from lancedb.index import FTS

from ai_arch_kb.config import atomic_write_text, create_openai_client
from ai_arch_kb.ledger import BudgetLedger
from ai_arch_kb.permissions import PermissionController
from ai_arch_kb.schemas import ClaimRecord, SearchHit, SearchResponse

_TOKEN_FALLBACK_RE = re.compile(r"[a-zA-Z0-9_=\-.%]+|[\u4e00-\u9fff]{2,}")


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class OpenAIEmbeddingClient:
    """OpenAI-compatible Stage-2 embedding client with BudgetLedger pre-deduct."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str | None = None,
        ledger: BudgetLedger | None = None,
        estimated_cost_usd: float = 0.0005,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.ledger = ledger
        self.estimated_cost_usd = estimated_cost_usd
        if client is not None:
            self.client: Any = client
        else:
            self.client = create_openai_client(
                api_key=api_key,
                base_url=base_url,
                is_embedding=True,
            )

    def __call__(self, text: str) -> list[float]:
        tx_id: str | None = None
        if self.ledger is not None:
            tx_id = self.ledger.pre_deduct(
                model=self.model,
                stage="stage2_embedding",
                estimated_cost_usd=self.estimated_cost_usd,
            )
        try:
            resp = self.client.embeddings.create(model=self.model, input=text)
            vec = [float(x) for x in resp.data[0].embedding]
            if self.ledger is not None and tx_id is not None:
                usage: Any = getattr(resp, "usage", None)
                in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                cost = (in_tok * 0.02) / 1_000_000.0
                self.ledger.commit_usage(
                    tx_id=tx_id,
                    input_tokens=in_tok,
                    output_tokens=0,
                    actual_cost_usd=cost,
                    model=self.model,
                    stage="stage2_embedding",
                )
            return vec
        except Exception:
            if self.ledger is not None and tx_id is not None:
                self.ledger.abort_transaction(
                    tx_id=tx_id,
                    model=self.model,
                    stage="stage2_embedding",
                )
            raise

    def embed_batch(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Embed multiple texts in OpenAI batch requests (cuts high-latency endpoints ~20-30x)."""
        if not texts:
            return []
        step = max(1, int(batch_size))
        results: list[list[float]] = []
        for start in range(0, len(texts), step):
            chunk = texts[start : start + step]
            tx_id: str | None = None
            if self.ledger is not None:
                tx_id = self.ledger.pre_deduct(
                    model=self.model,
                    stage="stage2_embedding",
                    estimated_cost_usd=self.estimated_cost_usd * len(chunk),
                )
            try:
                resp = self.client.embeddings.create(model=self.model, input=chunk)
                ordered = sorted(
                    list(resp.data),
                    key=lambda item: int(getattr(item, "index", 0) or 0),
                )
                vecs = [[float(x) for x in item.embedding] for item in ordered]
                if len(vecs) != len(chunk):
                    raise RuntimeError(
                        f"Embedding batch size mismatch: expected {len(chunk)}, got {len(vecs)}"
                    )
                if self.ledger is not None and tx_id is not None:
                    usage: Any = getattr(resp, "usage", None)
                    in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                    cost = (in_tok * 0.02) / 1_000_000.0
                    self.ledger.commit_usage(
                        tx_id=tx_id,
                        input_tokens=in_tok,
                        output_tokens=0,
                        actual_cost_usd=cost,
                        model=self.model,
                        stage="stage2_embedding",
                    )
                results.extend(vecs)
            except Exception:
                if self.ledger is not None and tx_id is not None:
                    self.ledger.abort_transaction(
                        tx_id=tx_id,
                        model=self.model,
                        stage="stage2_embedding",
                    )
                raise
        return results


class StoreMetadataMismatchError(RuntimeError):
    """Raised when opening a LanceDB store with mismatched embedding/chunking metadata."""


class EmbeddingCache:
    """Local JSON cache keyed by (paper_id, chunk_hash) to avoid redundant embedding API charges."""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, list[float]] = self._load()

    def _load(self) -> dict[str, list[float]]:
        if not self.cache_path.exists():
            return {}
        raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
        return {str(k): [float(x) for x in v] for k, v in raw.items()}

    def _save(self) -> None:
        atomic_write_text(self.cache_path, json.dumps(self._data), encoding="utf-8")

    @staticmethod
    def make_key(paper_id: str, chunk_text: str) -> str:
        digest = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:24]
        return f"{paper_id}:{digest}"

    def has_key(self, paper_id: str, chunk_text: str) -> bool:
        return self.make_key(paper_id, chunk_text) in self._data

    def invalidate(self, paper_id: str, chunk_text: str) -> bool:
        """Remove a single stale entry from the embedding cache."""
        key = self.make_key(paper_id, chunk_text)
        if key not in self._data:
            return False
        del self._data[key]
        self._save()
        return True

    def clear(self) -> int:
        """Clear all cached vectors atomically (e.g. when switching embedding models)."""
        count = len(self._data)
        self._data = {}
        self._save()
        return count

    def get_or_compute(
        self,
        paper_id: str,
        chunk_text: str,
        embed_fn: Callable[[str], list[float]],
    ) -> list[float]:
        key = self.make_key(paper_id, chunk_text)
        if key in self._data:
            return self._data[key]
        vector = [float(x) for x in embed_fn(chunk_text)]
        self._data[key] = vector
        self._save()
        return vector

    def get_or_compute_batch(
        self,
        items: list[tuple[str, str]],
        embed_batch_fn: Callable[[list[str]], list[list[float]]],
        *,
        expected_dim: int | None = None,
    ) -> tuple[list[list[float]], int, int]:
        """Batch-resolve cached vectors, computing all missing/stale entries in one batch call."""
        if not items:
            return [], 0, 0
        keys = [self.make_key(pid, txt) for pid, txt in items]
        missing_keys: list[str] = []
        missing_texts: list[str] = []
        seen_missing: set[str] = set()
        hits = 0
        misses = 0

        for key, (_pid, txt) in zip(keys, items, strict=True):
            cached = self._data.get(key)
            stale = cached is not None and expected_dim is not None and len(cached) != expected_dim
            if cached is not None and not stale:
                hits += 1
            else:
                misses += 1
                if key not in seen_missing:
                    seen_missing.add(key)
                    missing_keys.append(key)
                    missing_texts.append(txt)

        if missing_texts:
            computed = embed_batch_fn(missing_texts)
            if len(computed) != len(missing_keys):
                raise RuntimeError(
                    f"Batch embedder returned {len(computed)} vectors for {len(missing_keys)} texts"
                )
            for key, vec in zip(missing_keys, computed, strict=True):
                self._data[key] = [float(x) for x in vec]
            self._save()

        return [self._data[k] for k in keys], hits, misses


class KnowledgeStore:
    """Embedded LanceDB store with permission-guarded writes and Stage 1/2 retrieval."""

    TABLE_NAME = "claims"
    META_FILENAME = "store_meta.json"

    def __init__(
        self,
        db_dir: Path,
        permission_controller: PermissionController,
        embedding_model: str = "text-embedding-3-small",
        embedding_dimensions: int = 1536,
        chunking_version: str = "v1",
    ) -> None:
        self.db_dir = db_dir
        self.permission_controller = permission_controller
        self.embedding_model = embedding_model
        self.embedding_dimensions = embedding_dimensions
        self.chunking_version = chunking_version
        self._meta_path = self.db_dir / self.META_FILENAME

    def _connect(self) -> Any:
        self.db_dir.mkdir(parents=True, exist_ok=True)
        return lancedb.connect(str(self.db_dir))

    @staticmethod
    def _build_search_text(claim: ClaimRecord) -> str:
        return (
            f"{claim.paper_id} {claim.claim_type} "
            f"{claim.mechanism} {claim.result} {claim.scale_boundary}"
        )

    @staticmethod
    def _claim_to_row(claim: ClaimRecord) -> dict[str, Any]:
        return {
            "claim_id": claim.claim_id,
            "paper_id": claim.paper_id,
            "claim_type": claim.claim_type,
            "mechanism": claim.mechanism,
            "result": claim.result,
            "source_anchor": claim.source_anchor,
            "scale_boundary": claim.scale_boundary,
            "source_priority": claim.source_priority,
            "approved": claim.approved,
            "search_text": KnowledgeStore._build_search_text(claim),
        }

    @staticmethod
    def _row_to_claim(row: dict[str, Any]) -> ClaimRecord:
        return ClaimRecord(
            claim_id=str(row["claim_id"]),
            paper_id=str(row["paper_id"]),
            claim_type=row["claim_type"],
            mechanism=str(row["mechanism"]),
            result=str(row["result"]),
            source_anchor=str(row["source_anchor"]),
            scale_boundary=str(row["scale_boundary"]),
            source_priority=int(row["source_priority"]),
            approved=bool(row.get("approved", True)),
        )

    @staticmethod
    def _schema() -> pa.Schema:
        return pa.schema(
            [
                pa.field("claim_id", pa.string()),
                pa.field("paper_id", pa.string()),
                pa.field("claim_type", pa.string()),
                pa.field("mechanism", pa.string()),
                pa.field("result", pa.string()),
                pa.field("source_anchor", pa.string()),
                pa.field("scale_boundary", pa.string()),
                pa.field("source_priority", pa.int32()),
                pa.field("approved", pa.bool_()),
                pa.field("search_text", pa.string()),
            ]
        )

    def read_store_metadata(self) -> dict[str, Any] | None:
        """Return parsed store_meta.json if present, else None."""
        if not self._meta_path.exists():
            return None
        return dict(json.loads(self._meta_path.read_text(encoding="utf-8")))

    def lock_store_metadata(self) -> None:
        self.permission_controller.assert_writable("lock_store_metadata")
        self.db_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "embedding_model": self.embedding_model,
            "dimensions": self.embedding_dimensions,
            "chunking_version": self.chunking_version,
        }
        self._meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def switch_embedding_model(
        self,
        embedding_model: str,
        embedding_dimensions: int,
        cache: EmbeddingCache | None = None,
    ) -> dict[str, Any]:
        """Safely switch embedding model: update store_meta.json and clear stale vector cache."""
        self.permission_controller.assert_writable("switch_embedding_model")
        prev = self.read_store_metadata() or {}
        old_model = str(prev.get("embedding_model", self.embedding_model))
        old_dim = int(prev.get("dimensions", self.embedding_dimensions))
        self.embedding_model = embedding_model.strip()
        self.embedding_dimensions = int(embedding_dimensions)
        self.lock_store_metadata()
        cleared = cache.clear() if cache is not None else 0
        return {
            "old_model": old_model,
            "old_dimensions": old_dim,
            "new_model": self.embedding_model,
            "new_dimensions": self.embedding_dimensions,
            "cleared_cache_entries": cleared,
        }

    def verify_store_metadata(self) -> None:
        if not self._meta_path.exists():
            return
        stored = json.loads(self._meta_path.read_text(encoding="utf-8"))
        mismatches: list[str] = []
        if stored.get("embedding_model") != self.embedding_model:
            mismatches.append(
                f"embedding_model: stored={stored.get('embedding_model')} vs {self.embedding_model}"
            )
        if int(stored.get("dimensions", -1)) != self.embedding_dimensions:
            mismatches.append(
                f"dimensions: stored={stored.get('dimensions')} vs {self.embedding_dimensions}"
            )
        if stored.get("chunking_version") != self.chunking_version:
            mismatches.append(
                f"chunking_version: stored={stored.get('chunking_version')} vs "
                f"{self.chunking_version}"
            )
        if mismatches:
            raise StoreMetadataMismatchError(
                "LanceDB store metadata mismatch: " + "; ".join(mismatches)
            )

    def _has_table(self, db: Any) -> bool:
        resp = db.list_tables()
        tables = getattr(resp, "tables", resp)
        return self.TABLE_NAME in list(tables)

    def upsert_claims(self, claims: list[ClaimRecord], *, rebuild_fts: bool = True) -> int:
        self.permission_controller.assert_writable("upsert_claims")
        if not claims:
            return 0
        db = self._connect()
        rows = [self._claim_to_row(c) for c in claims]

        if self._has_table(db):
            table = db.open_table(self.TABLE_NAME)
            escaped = [f"'{c.claim_id.replace(chr(39), chr(39) * 2)}'" for c in claims]
            table.delete(f"claim_id IN ({', '.join(escaped)})")
            table.add(rows)
        else:
            table = db.create_table(self.TABLE_NAME, data=rows, schema=self._schema())

        if rebuild_fts:
            table.create_index("search_text", config=FTS(), replace=True)
        return len(claims)

    def rebuild_fts_index(self) -> None:
        """Rebuild the LanceDB BM25 FTS index on search_text (requires writable scope)."""
        self.permission_controller.assert_writable("rebuild_fts_index")
        db = self._connect()
        if not self._has_table(db):
            return
        table = db.open_table(self.TABLE_NAME)
        table.create_index("search_text", config=FTS(), replace=True)

    def optimize(self) -> bool:
        """Compact small LanceDB fragments and prune old table versions (requires writable)."""
        self.permission_controller.assert_writable("optimize")
        db = self._connect()
        if not self._has_table(db):
            return False
        table = db.open_table(self.TABLE_NAME)
        table.optimize()
        return True

    def clear_all_claims(self) -> int:
        """Delete all indexed claims from LanceDB (requires writable chassis scope)."""
        self.permission_controller.assert_writable("clear_all_claims")
        db = self._connect()
        if not self._has_table(db):
            return 0
        existing = self.count()
        db.drop_table(self.TABLE_NAME)
        return existing

    @staticmethod
    def _build_predicates(
        paper_id: str | None = None,
        max_source_priority: int | None = None,
        claim_type: str | None = None,
    ) -> list[str]:
        predicates: list[str] = []
        if paper_id:
            safe_paper_id = paper_id.replace("'", "''")
            predicates.append(f"paper_id = '{safe_paper_id}'")
        if max_source_priority is not None:
            predicates.append(f"source_priority <= {int(max_source_priority)}")
        if claim_type and claim_type.strip().lower() not in ("", "all"):
            safe_type = claim_type.strip().lower().replace("'", "''")
            predicates.append(f"claim_type = '{safe_type}'")
        return predicates

    def _substring_fallback(
        self,
        query: str,
        limit: int,
        paper_id: str | None = None,
        max_source_priority: int | None = None,
        claim_type: str | None = None,
    ) -> list[ClaimRecord]:
        tokens = [t.lower() for t in _TOKEN_FALLBACK_RE.findall(query) if len(t) >= 2]
        if not tokens:
            return []
        candidates = self.list_claims(
            paper_id=paper_id,
            max_source_priority=max_source_priority,
            claim_type=claim_type,
        )
        scored: list[tuple[int, ClaimRecord]] = []
        for claim in candidates:
            hay = self._build_search_text(claim).lower()
            hits = sum(1 for tok in tokens if tok in hay)
            if hits > 0:
                scored.append((hits, claim))
        scored.sort(key=lambda pair: (-pair[0], pair[1].source_priority, pair[1].claim_id))
        return [c for _score, c in scored[:limit]]

    def search_bm25_with_meta(
        self,
        query: str,
        limit: int = 15,
        paper_id: str | None = None,
        max_source_priority: int | None = None,
        claim_type: str | None = None,
    ) -> tuple[list[ClaimRecord], bool]:
        """Run Stage-1 BM25 FTS search, returning (claims, used_substring_fallback)."""
        if not query.strip() or not self.db_dir.exists():
            return [], False
        db = lancedb.connect(str(self.db_dir))
        if not self._has_table(db):
            return [], False
        table = db.open_table(self.TABLE_NAME)

        search_builder = table.search(query, query_type="fts")
        predicates = self._build_predicates(
            paper_id=paper_id,
            max_source_priority=max_source_priority,
            claim_type=claim_type,
        )
        if predicates:
            search_builder = search_builder.where(" AND ".join(predicates))

        rows: list[dict[str, Any]] = search_builder.limit(limit).to_list()
        if rows:
            return [self._row_to_claim(r) for r in rows], False
        fallback = self._substring_fallback(
            query=query,
            limit=limit,
            paper_id=paper_id,
            max_source_priority=max_source_priority,
            claim_type=claim_type,
        )
        return fallback, len(fallback) > 0

    def search_bm25(
        self,
        query: str,
        limit: int = 15,
        paper_id: str | None = None,
        max_source_priority: int | None = None,
        claim_type: str | None = None,
    ) -> list[ClaimRecord]:
        claims, _used_fallback = self.search_bm25_with_meta(
            query=query,
            limit=limit,
            paper_id=paper_id,
            max_source_priority=max_source_priority,
            claim_type=claim_type,
        )
        return claims

    def list_claims(
        self,
        paper_id: str | None = None,
        max_source_priority: int | None = None,
        claim_type: str | None = None,
    ) -> list[ClaimRecord]:
        if not self.db_dir.exists():
            return []
        db = lancedb.connect(str(self.db_dir))
        if not self._has_table(db):
            return []
        table = db.open_table(self.TABLE_NAME)
        query_builder = table.search()
        predicates = self._build_predicates(
            paper_id=paper_id,
            max_source_priority=max_source_priority,
            claim_type=claim_type,
        )
        if predicates:
            query_builder = query_builder.where(" AND ".join(predicates))
        rows: list[dict[str, Any]] = query_builder.limit(100_000).to_list()
        return [self._row_to_claim(r) for r in rows]

    def search_hybrid_detailed(
        self,
        query: str,
        embed_fn: Callable[[str], list[float]],
        cache: EmbeddingCache,
        limit: int = 15,
        paper_id: str | None = None,
        max_source_priority: int | None = None,
        claim_type: str | None = None,
        rrf_k: int = 60,
    ) -> SearchResponse:
        """Stage-2 hybrid retrieval returning full RRF, BM25 rank, cosine score & cache stats."""
        self.verify_store_metadata()
        bm25_hits = self.search_bm25(
            query=query,
            limit=max(limit * 2, 20),
            paper_id=paper_id,
            max_source_priority=max_source_priority,
            claim_type=claim_type,
        )
        all_claims = self.list_claims(
            paper_id=paper_id,
            max_source_priority=max_source_priority,
            claim_type=claim_type,
        )
        if not all_claims:
            return SearchResponse(mode="hybrid", query=query, executed_queries=[query])

        q_vec = embed_fn(query)
        scored_vec: list[tuple[float, ClaimRecord]] = []
        cache_hits = 0
        cache_misses = 0
        batch_method = getattr(embed_fn, "embed_batch", None)
        if callable(batch_method):
            items = [(c.paper_id, self._build_search_text(c)) for c in all_claims]
            vectors, cache_hits, cache_misses = cache.get_or_compute_batch(
                items,
                batch_method,
                expected_dim=len(q_vec),
            )
            for claim, c_vec in zip(all_claims, vectors, strict=True):
                scored_vec.append((_cosine_similarity(q_vec, c_vec), claim))
        else:
            for claim in all_claims:
                chunk = self._build_search_text(claim)
                had_key = cache.has_key(claim.paper_id, chunk)
                c_vec = cache.get_or_compute(
                    paper_id=claim.paper_id,
                    chunk_text=chunk,
                    embed_fn=embed_fn,
                )
                if len(c_vec) != len(q_vec):
                    cache.invalidate(claim.paper_id, chunk)
                    c_vec = cache.get_or_compute(
                        paper_id=claim.paper_id,
                        chunk_text=chunk,
                        embed_fn=embed_fn,
                    )
                    cache_misses += 1
                elif had_key:
                    cache_hits += 1
                else:
                    cache_misses += 1
                scored_vec.append((_cosine_similarity(q_vec, c_vec), claim))
        scored_vec.sort(key=lambda pair: pair[0], reverse=True)
        top_vec = scored_vec[: max(limit * 2, 20)]

        bm25_rank_map: dict[str, int] = {}
        vec_rank_map: dict[str, int] = {}
        cosine_map: dict[str, float] = {}
        rrf_scores: dict[str, float] = {}
        claim_by_id: dict[str, ClaimRecord] = {}

        for rank, claim in enumerate(bm25_hits, start=1):
            claim_by_id[claim.claim_id] = claim
            bm25_rank_map[claim.claim_id] = rank
            rrf_scores[claim.claim_id] = rrf_scores.get(claim.claim_id, 0.0) + 1.0 / (rrf_k + rank)
        for rank, (cos, claim) in enumerate(top_vec, start=1):
            claim_by_id[claim.claim_id] = claim
            vec_rank_map[claim.claim_id] = rank
            cosine_map[claim.claim_id] = round(cos, 4)
            rrf_scores[claim.claim_id] = rrf_scores.get(claim.claim_id, 0.0) + 1.0 / (rrf_k + rank)

        ranked_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:limit]
        hits = [
            SearchHit(
                claim=claim_by_id[cid],
                rank=idx,
                bm25_rank=bm25_rank_map.get(cid),
                vector_rank=vec_rank_map.get(cid),
                cosine_score=cosine_map.get(cid),
                rrf_score=round(rrf_scores[cid], 6),
            )
            for idx, cid in enumerate(ranked_ids, start=1)
        ]
        return SearchResponse(
            mode="hybrid",
            query=query,
            hits=hits,
            executed_queries=[query],
            cache_hits=cache_hits,
            cache_misses=cache_misses,
        )

    def search_hybrid(
        self,
        query: str,
        embed_fn: Callable[[str], list[float]],
        cache: EmbeddingCache,
        limit: int = 15,
        paper_id: str | None = None,
        max_source_priority: int | None = None,
        claim_type: str | None = None,
        rrf_k: int = 60,
    ) -> list[ClaimRecord]:
        """Stage-2 hybrid retrieval returning ranked ClaimRecords."""
        resp = self.search_hybrid_detailed(
            query=query,
            embed_fn=embed_fn,
            cache=cache,
            limit=limit,
            paper_id=paper_id,
            max_source_priority=max_source_priority,
            claim_type=claim_type,
            rrf_k=rrf_k,
        )
        return [h.claim for h in resp.hits]

    def count(self) -> int:
        if not self.db_dir.exists():
            return 0
        db = lancedb.connect(str(self.db_dir))
        if not self._has_table(db):
            return 0
        table = db.open_table(self.TABLE_NAME)
        return int(table.count_rows())
