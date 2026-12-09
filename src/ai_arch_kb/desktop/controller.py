"""Testable backend controller for the NiceGUI desktop control panel."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ai_arch_kb.config import SystemConfig, apply_cpu_thread_guardrails
from ai_arch_kb.ingest.arxiv_fetcher import (
    BatchIngestReport,
    fetch_arxiv_html_paper,
    ingest_arxiv_csv,
    load_arxiv_csv,
    save_source_bundle,
    snapshot_github_repo,
)
from ai_arch_kb.ingest.validator import ClaimValidator, ReviewQueue
from ai_arch_kb.ledger import BudgetLedger
from ai_arch_kb.permissions import PermissionController
from ai_arch_kb.retrieval.multihop import DeepSeekBatchJudge, MultiHopRetriever
from ai_arch_kb.schemas import (
    Anchor,
    ClaimRecord,
    CleanupReport,
    MultiHopResult,
    ParsedPaper,
    ResourceSnapshot,
    ReviewItem,
    ValidationOutcome,
)
from ai_arch_kb.store.lancedb_store import KnowledgeStore
from ai_arch_kb.workspace.manager import WorkspaceManager


class DesktopController:
    """Bridges desktop UI actions to the 5-layer AI Arch KB backend."""

    def __init__(self, config: SystemConfig | None = None) -> None:
        self.config = config or SystemConfig.from_env()
        apply_cpu_thread_guardrails(self.config.max_cpu_threads)
        self.permissions = PermissionController(self.config.readonly_chassis)
        self.store = KnowledgeStore(
            db_dir=self.config.lancedb_dir,
            permission_controller=self.permissions,
            embedding_model=self.config.models.embedding_model,
            embedding_dimensions=self.config.models.embedding_dimensions,
        )
        self.ledger = BudgetLedger(
            ledger_dir=self.config.ledger_dir,
            single_call_budget_usd=self.config.single_call_budget_usd,
            daily_budget_usd=self.config.daily_budget_usd,
            max_fix_loops=self.config.max_fix_loops,
        )
        self.review_queue = ReviewQueue(self.config.review_queue_path)
        self.validator = ClaimValidator()
        self.workspace = WorkspaceManager(
            workspace_root=self.config.workspace_root,
            external_store_root=self.config.external_store_root,
            max_threads=self.config.max_cpu_threads,
        )

    def initialize_system(self) -> None:
        for folder in (
            self.config.sources_dir,
            self.config.github_snapshots_dir,
            self.config.lancedb_dir,
            self.config.staging_dir,
            self.config.workspace_root,
            self.config.ledger_dir,
            self.config.external_store_root,
        ):
            folder.mkdir(parents=True, exist_ok=True)
        self.permissions.lock("desktop init default read-only lock")
        self.ledger.get_snapshot()

    def get_status(self) -> dict[str, Any]:
        snap = self.ledger.get_snapshot()
        return {
            "runtime_root": str(self.config.runtime_root),
            "external_store_root": str(self.config.external_store_root),
            "chassis_writable": self.permissions.is_writable(),
            "indexed_claims": self.store.count(),
            "paper_count": len(self.list_papers()),
            "pending_reviews": len([i for i in self.review_queue.list_all() if not i.approved]),
            "daily_spent_usd": snap["daily_spent_usd"],
            "daily_budget_usd": snap["daily_budget_usd"],
            "total_calls": snap["total_calls"],
            "deepseek_configured": bool(os.environ.get("DEEPSEEK_API_KEY", "").strip()),
        }

    def set_chassis_writable(self, writable: bool, reason: str = "desktop panel toggle") -> bool:
        if writable:
            self.permissions.unlock(reason)
        else:
            self.permissions.lock(reason)
        return self.permissions.is_writable()

    def list_papers(self) -> list[str]:
        if not self.config.sources_dir.exists():
            return []
        return sorted(p.name for p in self.config.sources_dir.iterdir() if p.is_dir())

    def read_paper_bundle(self, paper_id: str) -> dict[str, Any]:
        bundle_dir = self.config.sources_dir / paper_id
        if not bundle_dir.exists():
            raise FileNotFoundError(f"Source bundle not found: {paper_id}")
        html = (bundle_dir / "paper.html").read_text(encoding="utf-8")
        markdown = (bundle_dir / "paper.md").read_text(encoding="utf-8")
        meta = json.loads((bundle_dir / "meta.json").read_text(encoding="utf-8"))
        anchors = json.loads((bundle_dir / "anchors.json").read_text(encoding="utf-8"))
        warnings_path = bundle_dir / "warnings.json"
        warnings = (
            json.loads(warnings_path.read_text(encoding="utf-8")) if warnings_path.exists() else []
        )
        return {
            "paper_id": paper_id,
            "meta": meta,
            "markdown": markdown,
            "html": html,
            "anchors": anchors,
            "warnings": warnings,
        }

    def ingest_local_html(self, paper_id: str, html_path: Path) -> ParsedPaper:
        html_text = html_path.read_text(encoding="utf-8")
        _bundle_dir, parsed = save_source_bundle(
            sources_dir=self.config.sources_dir,
            permission_controller=self.permissions,
            paper_id=paper_id.strip(),
            html=html_text,
        )
        return parsed

    def ingest_arxiv(self, arxiv_id: str) -> ParsedPaper:
        _bundle_dir, parsed = fetch_arxiv_html_paper(
            arxiv_id=arxiv_id.strip(),
            sources_dir=self.config.sources_dir,
            permission_controller=self.permissions,
        )
        return parsed

    def default_catalog_path(self) -> Path:
        return Path(__file__).resolve().parents[3] / "catalogs" / "ai_architecture_papers.csv"

    def list_csv_categories(self, csv_path: Path) -> list[str]:
        if not csv_path.exists():
            return []
        rows = load_arxiv_csv(csv_path)
        return sorted({r.category for r in rows if r.category})

    def ingest_csv(
        self,
        csv_path: Path,
        category: str | None = None,
        limit: int | None = None,
    ) -> BatchIngestReport:
        return ingest_arxiv_csv(
            csv_path=csv_path,
            sources_dir=self.config.sources_dir,
            permission_controller=self.permissions,
            category=category,
            limit=limit,
        )

    def snapshot_repo(self, repo_url: str, commit_sha: str | None = None) -> Path:
        return snapshot_github_repo(
            repo_url=repo_url.strip(),
            snapshots_dir=self.config.github_snapshots_dir,
            permission_controller=self.permissions,
            commit_sha=commit_sha.strip() if commit_sha and commit_sha.strip() else None,
        )

    def validate_and_enqueue_claim(self, paper_id: str, claim: ClaimRecord) -> ValidationOutcome:
        anchors_file = self.config.sources_dir / paper_id / "anchors.json"
        if not anchors_file.exists():
            raise FileNotFoundError(f"anchors.json not found for paper_id={paper_id}")
        anchors = [
            Anchor.model_validate(a) for a in json.loads(anchors_file.read_text(encoding="utf-8"))
        ]
        outcome = self.validator.validate(claim, anchors)
        if outcome.accepted:
            self.review_queue.enqueue(claim, outcome)
        return outcome

    def list_review_queue(self) -> list[ReviewItem]:
        return self.review_queue.list_all()

    def approve_claim(self, claim_id: str, reviewer_note: str = "") -> ReviewItem:
        item = self.review_queue.approve(claim_id, reviewer_note=reviewer_note)
        with self.permissions.writable_scope(f"desktop approve {claim_id}"):
            self.store.upsert_claims([item.claim])
        return item

    def search_claims(
        self,
        query: str,
        limit: int = 10,
        paper_id: str | None = None,
    ) -> list[ClaimRecord]:
        return self.store.search_bm25(
            query=query,
            limit=limit,
            paper_id=paper_id.strip() if paper_id and paper_id.strip() else None,
        )

    def search_multihop(
        self,
        query: str,
        limit: int = 10,
        paper_id: str | None = None,
    ) -> MultiHopResult:
        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is not set in .env or environment variables.")
        judge = DeepSeekBatchJudge(
            api_key=api_key,
            base_url=self.config.models.tier1_base_url,
            model=self.config.models.tier1_model,
            ledger=self.ledger,
        )
        retriever = MultiHopRetriever(
            store=self.store,
            judge=judge,
            max_hops=self.config.max_retrieval_hops,
            top_k=limit,
        )
        return retriever.retrieve(
            query=query,
            paper_id=paper_id.strip() if paper_id and paper_id.strip() else None,
        )

    def list_experiments(self) -> list[str]:
        if not self.config.workspace_root.exists():
            return []
        return sorted(p.name for p in self.config.workspace_root.iterdir() if p.is_dir())

    def create_experiment(self, exp_id: str) -> Path:
        return self.workspace.create_experiment(exp_id.strip())

    def snapshot_resources(self, exp_id: str) -> ResourceSnapshot:
        return self.workspace.log_resource_snapshot(exp_id.strip())

    def cleanup_experiment(self, exp_id: str) -> CleanupReport:
        return self.workspace.cleanup_experiment(exp_id.strip())
