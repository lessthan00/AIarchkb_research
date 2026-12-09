"""Testable backend controller for the NiceGUI desktop control panel."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ai_arch_kb.config import (
    SystemConfig,
    apply_cpu_thread_guardrails,
    read_api_settings,
    save_api_settings,
)
from ai_arch_kb.ingest.arxiv_discovery import (
    DeepSeekArxivQueryPlanner,
    DiscoveryReport,
    discover_arxiv_papers,
)
from ai_arch_kb.ingest.arxiv_fetcher import (
    BatchIngestReport,
    fetch_arxiv_html_paper,
    ingest_arxiv_csv,
    load_arxiv_csv,
    save_source_bundle,
    snapshot_github_repo,
)
from ai_arch_kb.ingest.extractor import (
    ClaimExtractionPipeline,
    ClaimExtractorProtocol,
    DeepSeekClaimExtractor,
)
from ai_arch_kb.ingest.paper_summary import (
    DeepSeekIntroTranslator,
    IntroTranslatorProtocol,
    PaperSummaryCache,
    extract_first_paragraph,
)
from ai_arch_kb.ingest.validator import ClaimValidator, ReviewQueue
from ai_arch_kb.ledger import BudgetLedger
from ai_arch_kb.permissions import PermissionController
from ai_arch_kb.retrieval.challenger import (
    DeepSeekChallengerClient,
    DirectionChallenger,
    save_challenge_report,
)
from ai_arch_kb.retrieval.multihop import DeepSeekBatchJudge, MultiHopRetriever
from ai_arch_kb.schemas import (
    Anchor,
    ClaimRecord,
    CleanupReport,
    ExtractionReport,
    MultiHopResult,
    ParsedPaper,
    ResourceSnapshot,
    ReviewItem,
    SavedChallengeReport,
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
        self.summary_cache = PaperSummaryCache(self.config.staging_dir / "paper_summaries.json")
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
            self.config.reports_dir,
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
            "tier3_configured": bool(
                os.environ.get("TIER3_API_KEY", "").strip()
                or os.environ.get("DEEPSEEK_API_KEY", "").strip()
            ),
        }

    def get_api_settings(self, env_path: Path | None = None) -> dict[str, str]:
        return read_api_settings(env_path=env_path)

    def update_api_settings(
        self,
        settings: dict[str, str],
        env_path: Path | None = None,
    ) -> Path:
        saved_path = save_api_settings(settings, env_path=env_path)
        refreshed = SystemConfig.from_env()
        self.config = SystemConfig(
            runtime_root=self.config.runtime_root,
            external_store_root=self.config.external_store_root,
            max_cpu_threads=self.config.max_cpu_threads,
            single_call_budget_usd=refreshed.single_call_budget_usd,
            daily_budget_usd=refreshed.daily_budget_usd,
            max_fix_loops=refreshed.max_fix_loops,
            max_retrieval_hops=refreshed.max_retrieval_hops,
            models=refreshed.models,
        )
        self.ledger.single_call_budget_usd = self.config.single_call_budget_usd
        self.ledger.daily_budget_usd = self.config.daily_budget_usd
        return saved_path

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

    def get_paper_card(self, paper_id: str) -> dict[str, Any]:
        bundle = self.read_paper_bundle(paper_id)
        meta: dict[str, Any] = bundle["meta"]
        warnings: list[dict[str, Any]] = bundle["warnings"]
        anchors: list[dict[str, Any]] = bundle["anchors"]
        abs_url = str(meta.get("abs_url") or f"https://arxiv.org/abs/{paper_id}")
        html_url = str(meta.get("html_url") or f"https://arxiv.org/html/{paper_id}")
        ar5iv_url = f"https://ar5iv.labs.arxiv.org/html/{paper_id}"
        needs_review = len(warnings) > 0 or len(anchors) == 0
        first_para = extract_first_paragraph(str(bundle["markdown"]))
        zh_intro = self.summary_cache.get(paper_id)
        return {
            "paper_id": paper_id,
            "title": str(meta.get("title") or paper_id),
            "authors": list(meta.get("authors") or []),
            "published": str(meta.get("published") or "")[:10],
            "source_priority": int(meta.get("source_priority") or 1),
            "abs_url": abs_url,
            "html_url": html_url,
            "ar5iv_url": ar5iv_url,
            "github_urls": list(meta.get("github_urls") or []),
            "anchor_count": len(anchors),
            "warning_count": len(warnings),
            "warnings": warnings,
            "needs_review": needs_review,
            "format_status": "需要人工审查" if needs_review else "格式没问题",
            "first_paragraph": first_para,
            "zh_intro": zh_intro,
        }

    def list_paper_cards(
        self,
        query: str = "",
        review_filter: str = "all",
        intro_filter: str = "all",
        sort_by: str = "id_desc",
    ) -> list[dict[str, Any]]:
        needle = query.strip().lower()
        rev_mode = review_filter.strip().lower()
        intro_mode = intro_filter.strip().lower()
        cards: list[dict[str, Any]] = []
        for pid in self.list_papers():
            try:
                card = self.get_paper_card(pid)
            except FileNotFoundError:
                continue
            if rev_mode == "ok" and card["needs_review"]:
                continue
            if rev_mode == "needs_review" and not card["needs_review"]:
                continue
            if intro_mode == "translated" and not card["zh_intro"]:
                continue
            if intro_mode == "untranslated" and card["zh_intro"]:
                continue
            if needle:
                haystack = " ".join(
                    [
                        str(card["paper_id"]),
                        str(card["title"]),
                        " ".join(str(a) for a in card["authors"]),
                        str(card["zh_intro"]),
                        str(card["first_paragraph"]),
                        " ".join(str(u) for u in card["github_urls"]),
                    ]
                ).lower()
                if needle not in haystack:
                    continue
            cards.append(card)

        if sort_by == "id_desc":
            cards.sort(key=lambda c: str(c["paper_id"]), reverse=True)
        elif sort_by == "title":
            cards.sort(key=lambda c: str(c["title"]).lower())
        elif sort_by == "warnings_desc":
            cards.sort(key=lambda c: int(c["warning_count"]), reverse=True)
        else:
            cards.sort(key=lambda c: str(c["paper_id"]))
        return cards

    def translate_paper_intro(
        self,
        paper_id: str,
        translator: IntroTranslatorProtocol | None = None,
        force: bool = False,
    ) -> str:
        clean_id = paper_id.strip()
        if not force:
            cached = self.summary_cache.get(clean_id)
            if cached:
                return cached

        bundle = self.read_paper_bundle(clean_id)
        title = str(bundle["meta"].get("title") or clean_id)
        first_para = extract_first_paragraph(str(bundle["markdown"]))
        if not first_para:
            raise ValueError(f"No substantive first paragraph found in paper {clean_id}")

        active_translator = translator
        if active_translator is None:
            api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError("DEEPSEEK_API_KEY is not set in .env or environment variables.")
            active_translator = DeepSeekIntroTranslator(
                api_key=api_key,
                base_url=self.config.models.tier1_base_url,
                model=self.config.models.tier1_model,
                ledger=self.ledger,
            )

        zh_intro = active_translator.translate(title=title, first_paragraph=first_para)
        self.summary_cache.set(clean_id, zh_intro)
        return zh_intro

    def discover_arxiv_to_csv(
        self,
        topic: str,
        csv_path: Path | None = None,
        category: str = "",
        use_ai: bool = True,
        max_results: int = 10,
        append: bool = True,
    ) -> DiscoveryReport:
        target_csv = csv_path or self.default_catalog_path()
        queries: list[str] | None = None
        resolved_category = category.strip() or "Discovered"
        tags: list[str] = []

        if use_ai:
            api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError(
                    "DEEPSEEK_API_KEY is not set. Configure it in Tab 1 or turn off AI expansion."
                )
            planner = DeepSeekArxivQueryPlanner(
                api_key=api_key,
                base_url=self.config.models.tier1_base_url,
                model=self.config.models.tier1_model,
                ledger=self.ledger,
            )
            plan = planner.plan_queries(topic=topic.strip())
            if plan.queries:
                queries = plan.queries
            if not category.strip() and plan.category.strip():
                resolved_category = plan.category.strip()
            tags = plan.tags

        return discover_arxiv_papers(
            topic=topic.strip(),
            csv_path=target_csv,
            category=resolved_category,
            queries=queries,
            default_tags=tags,
            max_results_per_query=max_results,
            append=append,
        )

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

    def list_available_csv_files(self) -> list[Path]:
        catalogs_dir = Path(__file__).resolve().parents[3] / "catalogs"
        if not catalogs_dir.exists():
            return []
        return sorted(catalogs_dir.glob("*.csv"))

    def list_csv_categories(self, csv_path: Path) -> list[str]:
        if not csv_path.exists():
            return []
        rows = load_arxiv_csv(csv_path)
        return sorted({r.category for r in rows if r.category})

    def preview_csv_papers(
        self,
        csv_path: Path,
        category: str | None = None,
        query: str = "",
    ) -> list[dict[str, Any]]:
        if not csv_path.exists():
            return []
        rows = load_arxiv_csv(csv_path, category=category)
        needle = query.strip().lower()
        existing = set(self.list_papers())
        items: list[dict[str, Any]] = []
        for row in rows:
            if needle:
                haystack = (
                    f"{row.arxiv_id} {row.title} {row.year} {row.category} "
                    f"{' '.join(row.tags)} {row.notes}"
                ).lower()
                if needle not in haystack:
                    continue
            items.append(
                {
                    "arxiv_id": row.arxiv_id,
                    "title": row.title,
                    "year": row.year,
                    "category": row.category,
                    "priority": row.priority,
                    "notes": row.notes,
                    "already_imported": row.arxiv_id in existing,
                }
            )
        return items

    def ingest_selected_csv_ids(
        self,
        csv_path: Path,
        selected_ids: list[str],
        fetcher: Callable[[str], tuple[Path, ParsedPaper]] | None = None,
    ) -> BatchIngestReport:
        wanted = {aid.strip() for aid in selected_ids if aid.strip()}
        if not wanted:
            return BatchIngestReport(total_rows=0)
        rows = [r for r in load_arxiv_csv(csv_path) if r.arxiv_id in wanted]
        report = BatchIngestReport(total_rows=len(rows))
        for row in rows:
            cached_html = self.config.sources_dir / row.arxiv_id / "paper.html"
            if cached_html.exists():
                report.skipped_cached.append(row.arxiv_id)
                continue
            try:
                if fetcher is not None:
                    fetcher(row.arxiv_id)
                else:
                    fetch_arxiv_html_paper(
                        arxiv_id=row.arxiv_id,
                        sources_dir=self.config.sources_dir,
                        permission_controller=self.permissions,
                        extra_github_url=row.github_url,
                        source_priority=row.priority,
                    )
                report.succeeded.append(row.arxiv_id)
            except Exception as exc:
                report.failed[row.arxiv_id] = str(exc)
        return report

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

    def extract_claims_for_paper(
        self,
        paper_id: str,
        max_claims: int = 8,
        extractor: ClaimExtractorProtocol | None = None,
    ) -> ExtractionReport:
        bundle_dir = self.config.sources_dir / paper_id.strip()
        if not bundle_dir.exists():
            raise FileNotFoundError(f"Source bundle not found for paper_id={paper_id}")

        active_extractor = extractor
        if active_extractor is None:
            api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError("DEEPSEEK_API_KEY is not set in .env or environment variables.")
            active_extractor = DeepSeekClaimExtractor(
                api_key=api_key,
                base_url=self.config.models.tier1_base_url,
                model=self.config.models.tier1_model,
                ledger=self.ledger,
            )

        pipeline = ClaimExtractionPipeline(
            extractor=active_extractor,
            validator=self.validator,
            review_queue=self.review_queue,
        )
        return pipeline.extract_from_bundle(bundle_dir=bundle_dir, max_claims=max_claims)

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

    def run_direction_challenge(
        self,
        research_direction: str,
        evidence: list[ClaimRecord],
        challenger: DirectionChallenger | None = None,
    ) -> SavedChallengeReport:
        direction = research_direction.strip()
        if not direction:
            raise ValueError("Research direction must not be empty.")
        if not evidence:
            raise ValueError("Cannot run adversarial challenge with empty evidence list.")

        active_challenger = challenger
        if active_challenger is None:
            api_key = (
                os.environ.get("TIER3_API_KEY", "").strip()
                or os.environ.get("DEEPSEEK_API_KEY", "").strip()
            )
            if not api_key:
                raise RuntimeError(
                    "TIER3_API_KEY or DEEPSEEK_API_KEY is not set in .env or environment variables."
                )
            tier3_client = DeepSeekChallengerClient(
                api_key=api_key,
                base_url=self.config.models.tier3_base_url,
                model=self.config.models.tier3_model,
                ledger=self.ledger,
            )
            active_challenger = DirectionChallenger(llm_callable=tier3_client)

        report = active_challenger.evaluate(research_direction=direction, evidence=evidence)
        return save_challenge_report(
            report=report,
            research_direction=direction,
            evidence=evidence,
            reports_dir=self.config.reports_dir,
        )

    def list_challenge_reports(self) -> list[Path]:
        if not self.config.reports_dir.exists():
            return []
        return sorted(self.config.reports_dir.glob("*.md"), reverse=True)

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
