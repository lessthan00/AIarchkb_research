"""LanceDB embedded store (Stage 1 BM25 + filters; Stage 2 vector cache & metadata lock)."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import lancedb
import pyarrow as pa

from ai_arch_kb.permissions import PermissionController
from ai_arch_kb.schemas import ClaimRecord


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
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data), encoding="utf-8")
        os.replace(tmp, self.cache_path)

    @staticmethod
    def make_key(paper_id: str, chunk_text: str) -> str:
        digest = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:24]
        return f"{paper_id}:{digest}"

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

    def lock_store_metadata(self) -> None:
        self.permission_controller.assert_writable("lock_store_metadata")
        self.db_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "embedding_model": self.embedding_model,
            "dimensions": self.embedding_dimensions,
            "chunking_version": self.chunking_version,
        }
        self._meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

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

    def upsert_claims(self, claims: list[ClaimRecord]) -> int:
        self.permission_controller.assert_writable("upsert_claims")
        if not claims:
            return 0
        db = self._connect()
        rows = [self._claim_to_row(c) for c in claims]

        if self._has_table(db):
            table = db.open_table(self.TABLE_NAME)
            for claim in claims:
                safe_id = claim.claim_id.replace("'", "''")
                table.delete(f"claim_id = '{safe_id}'")
            table.add(rows)
        else:
            table = db.create_table(self.TABLE_NAME, data=rows, schema=self._schema())

        table.create_fts_index("search_text", replace=True, use_tantivy=False)
        return len(claims)

    def search_bm25(
        self,
        query: str,
        limit: int = 15,
        paper_id: str | None = None,
        max_source_priority: int | None = None,
    ) -> list[ClaimRecord]:
        if not self.db_dir.exists():
            return []
        db = lancedb.connect(str(self.db_dir))
        if not self._has_table(db):
            return []
        table = db.open_table(self.TABLE_NAME)

        search_builder = table.search(query, query_type="fts")
        predicates: list[str] = []
        if paper_id:
            safe_paper_id = paper_id.replace("'", "''")
            predicates.append(f"paper_id = '{safe_paper_id}'")
        if max_source_priority is not None:
            predicates.append(f"source_priority <= {int(max_source_priority)}")
        if predicates:
            search_builder = search_builder.where(" AND ".join(predicates))

        rows: list[dict[str, Any]] = search_builder.limit(limit).to_list()
        return [self._row_to_claim(r) for r in rows]

    def count(self) -> int:
        if not self.db_dir.exists():
            return 0
        db = lancedb.connect(str(self.db_dir))
        if not self._has_table(db):
            return 0
        table = db.open_table(self.TABLE_NAME)
        return int(table.count_rows())
