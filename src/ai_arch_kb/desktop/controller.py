"""Testable backend controller for the NiceGUI desktop control panel."""

from __future__ import annotations

import contextlib
import json
import os
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_arch_kb.config import (
    EndpointTestResult,
    SystemConfig,
    apply_cpu_thread_guardrails,
    atomic_write_text,
    build_provider_preset_settings,
    default_auto_approve_clean,
    fetch_remote_models,
    infer_embedding_dimensions,
    probe_llm_endpoint,
    read_api_settings,
    resolve_llm_endpoint,
    resolve_reasoning_effort,
    save_api_settings,
)
from ai_arch_kb.health import (
    clean_boilerplate_snapshots as run_clean_boilerplate_snapshots,
)
from ai_arch_kb.health import (
    run_kb_health_check,
)
from ai_arch_kb.ingest.arxiv_discovery import (
    DeepSeekArxivQueryPlanner,
    DiscoveryReport,
    discover_arxiv_papers,
)
from ai_arch_kb.ingest.arxiv_fetcher import (
    BatchIngestReport,
    _force_rmtree,
    fetch_arxiv_html_paper,
    filter_paper_github_urls,
    ingest_arxiv_csv,
    is_stub_markdown,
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
    DeepSeekFullPaperTranslator,
    DeepSeekIntroTranslator,
    FullPaperTranslatorProtocol,
    IntroTranslatorProtocol,
    PaperSummaryCache,
    extract_first_paragraph,
    split_markdown_for_translation,
)
from ai_arch_kb.ingest.reviewer import ClaimAuditorProtocol, DeepSeekClaimAuditor
from ai_arch_kb.ingest.validator import ClaimValidator, ReviewQueue, resolve_anchor_context
from ai_arch_kb.ledger import BudgetExceededError, BudgetLedger
from ai_arch_kb.permissions import PermissionController
from ai_arch_kb.retrieval.challenger import (
    DeepSeekChallengerClient,
    DirectionChallenger,
    save_challenge_report,
)
from ai_arch_kb.retrieval.matrix import (
    build_evidence_matrix_markdown,
    save_evidence_matrix_report,
)
from ai_arch_kb.retrieval.multihop import DeepSeekBatchJudge, MultiHopRetriever
from ai_arch_kb.schemas import (
    Anchor,
    BoilerplateCleanupResult,
    ClaimRecord,
    CleanupReport,
    CodeSearchHit,
    ExperimentRunMetrics,
    ExtractionReport,
    HealthCheckReport,
    MultiHopResult,
    ParsedPaper,
    ResourceSnapshot,
    ReviewItem,
    SavedChallengeReport,
    SearchHit,
    SearchResponse,
    ValidationOutcome,
)
from ai_arch_kb.store.lancedb_store import EmbeddingCache, KnowledgeStore, OpenAIEmbeddingClient
from ai_arch_kb.workspace.code_search import (
    format_code_reference_markdown,
    search_code_snapshots,
)
from ai_arch_kb.workspace.codegen import DeepSeekExperimentCodegen, ExperimentCodegenProtocol
from ai_arch_kb.workspace.manager import WorkspaceManager


class TaskCancelledError(RuntimeError):
    """Raised when a long-running desktop batch task is gracefully cancelled by the user."""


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
        self.paper_reviews_path = self.config.staging_dir / "paper_reviews.json"
        self.workspace = WorkspaceManager(
            workspace_root=self.config.workspace_root,
            external_store_root=self.config.external_store_root,
            max_threads=self.config.max_cpu_threads,
        )
        self._write_lock = threading.Lock()

    def initialize_system(self, background_lock: bool = False) -> None:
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
        self.permissions.ensure_locked(
            "desktop init default read-only lock",
            background_os_chmod=background_lock,
        )
        self.ledger.get_snapshot()

    def get_status(self) -> dict[str, Any]:
        snap = self.ledger.get_snapshot()
        code_stats = self.get_code_snapshot_stats()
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
            "papers_with_repo": code_stats["papers_with_repo"],
            "papers_pulled": code_stats["papers_pulled"],
            "unique_repos": code_stats["unique_repos"],
            "pulled_repos": code_stats["pulled_repos"],
        }

    def get_api_settings(self, env_path: Path | None = None) -> dict[str, str]:
        return read_api_settings(env_path=env_path)

    def update_api_settings(
        self,
        settings: dict[str, str],
        env_path: Path | None = None,
    ) -> Path:
        prev_emb_model = self.config.models.embedding_model
        prev_emb_dim = self.config.models.embedding_dimensions
        effective_settings = dict(settings)
        if (
            "EMBEDDING_MODEL" in effective_settings
            and effective_settings["EMBEDDING_MODEL"].strip()
            and not str(effective_settings.get("EMBEDDING_DIMENSIONS", "")).strip()
        ):
            inferred = infer_embedding_dimensions(effective_settings["EMBEDDING_MODEL"])
            effective_settings["EMBEDDING_DIMENSIONS"] = str(inferred)
        saved_path = save_api_settings(effective_settings, env_path=env_path)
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

        new_emb_model = self.config.models.embedding_model
        new_emb_dim = self.config.models.embedding_dimensions
        self.store.embedding_model = new_emb_model
        self.store.embedding_dimensions = new_emb_dim

        stored_meta = self.store.read_store_metadata()
        meta_mismatched = stored_meta is not None and (
            stored_meta.get("embedding_model") != new_emb_model
            or int(stored_meta.get("dimensions", -1)) != new_emb_dim
        )
        if meta_mismatched or (
            (new_emb_model != prev_emb_model or new_emb_dim != prev_emb_dim)
            and (stored_meta is not None or self.config.embedding_cache_path.exists())
        ):
            cache = EmbeddingCache(self.config.embedding_cache_path)
            with self.permissions.writable_scope(
                f"sync embedding model {new_emb_model} ({new_emb_dim}d)",
                target_paths=[self.config.lancedb_dir],
            ):
                self.store.switch_embedding_model(
                    embedding_model=new_emb_model,
                    embedding_dimensions=new_emb_dim,
                    cache=cache,
                )
        return saved_path

    def switch_embedding_model(
        self,
        model: str,
        dimensions: int | None = None,
        *,
        persist_env: bool = True,
        env_path: Path | None = None,
    ) -> dict[str, Any]:
        """Safely switch Stage-2 embedding model: update store_meta.json and clear vector cache."""
        clean_model = model.strip()
        if not clean_model:
            raise ValueError("Embedding model name must not be empty.")
        resolved_dim = infer_embedding_dimensions(clean_model, explicit_dim=dimensions)
        if persist_env:
            save_api_settings(
                {
                    "EMBEDDING_MODEL": clean_model,
                    "EMBEDDING_DIMENSIONS": str(resolved_dim),
                },
                env_path=env_path,
            )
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
        cache = EmbeddingCache(self.config.embedding_cache_path)
        with self.permissions.writable_scope(
            f"switch embedding model to {clean_model} ({resolved_dim}d)",
            target_paths=[self.config.lancedb_dir],
        ):
            return self.store.switch_embedding_model(
                embedding_model=clean_model,
                embedding_dimensions=resolved_dim,
                cache=cache,
            )

    def fetch_provider_models(self, base_url: str, api_key: str = "") -> list[str]:
        return fetch_remote_models(base_url=base_url, api_key=api_key)

    def test_single_endpoint(
        self,
        api_key: str,
        base_url: str,
        model: str,
        *,
        is_embedding: bool = False,
        role: str = "global",
        label: str = "全局默认",
        client: Any | None = None,
    ) -> EndpointTestResult:
        return probe_llm_endpoint(
            api_key=api_key,
            base_url=base_url,
            model=model,
            is_embedding=is_embedding,
            role=role,
            label=label,
            client=client,
        )

    def test_all_configured_endpoints(
        self,
        settings: dict[str, str] | None = None,
        *,
        client_factory: Callable[[str, str], Any] | None = None,
    ) -> list[EndpointTestResult]:
        """Probe global + all 7 task endpoints, deduplicating identical (key, url, model) calls."""
        cfg_map = settings if settings is not None else self.get_api_settings()
        g_key = str(cfg_map.get("DEEPSEEK_API_KEY", "")).strip()
        g_url = str(cfg_map.get("DEEPSEEK_BASE_URL", "")).strip()
        g_model = str(cfg_map.get("TIER1_MODEL", "")).strip()

        targets: list[tuple[str, str, str, str, str, bool]] = [
            ("global", "全局默认", g_key, g_url, g_model, False),
            (
                "extract",
                "结论抽取",
                str(cfg_map.get("EXTRACT_API_KEY", "")).strip() or g_key,
                str(cfg_map.get("EXTRACT_BASE_URL", "")).strip() or g_url,
                str(cfg_map.get("EXTRACT_MODEL", "")).strip() or g_model,
                False,
            ),
            (
                "translate",
                "全文翻译",
                str(cfg_map.get("TRANSLATE_API_KEY", "")).strip() or g_key,
                str(cfg_map.get("TRANSLATE_BASE_URL", "")).strip() or g_url,
                str(cfg_map.get("TRANSLATE_MODEL", "")).strip() or g_model,
                False,
            ),
            (
                "review",
                "AI 结论二审",
                str(cfg_map.get("REVIEW_API_KEY", "")).strip() or g_key,
                str(cfg_map.get("REVIEW_BASE_URL", "")).strip() or g_url,
                str(cfg_map.get("REVIEW_MODEL", "")).strip() or g_model,
                False,
            ),
            (
                "discover",
                "arXiv 发现扩展",
                str(cfg_map.get("DISCOVER_API_KEY", "")).strip() or g_key,
                str(cfg_map.get("DISCOVER_BASE_URL", "")).strip() or g_url,
                str(cfg_map.get("DISCOVER_MODEL", "")).strip() or g_model,
                False,
            ),
            (
                "multihop",
                "SAG2 多跳检索",
                str(cfg_map.get("MULTIHOP_API_KEY", "")).strip() or g_key,
                str(cfg_map.get("MULTIHOP_BASE_URL", "")).strip() or g_url,
                str(cfg_map.get("MULTIHOP_MODEL", "")).strip() or g_model,
                False,
            ),
            (
                "tier3",
                "三档质询/代码生成",
                str(cfg_map.get("TIER3_API_KEY", "")).strip() or g_key,
                str(cfg_map.get("TIER3_BASE_URL", "")).strip() or g_url,
                str(cfg_map.get("TIER3_MODEL", "")).strip() or g_model,
                False,
            ),
            (
                "embedding",
                "阶段 2 向量嵌入",
                str(cfg_map.get("OPENAI_API_KEY", "")).strip(),
                str(cfg_map.get("OPENAI_BASE_URL", "")).strip(),
                str(cfg_map.get("EMBEDDING_MODEL", "")).strip(),
                True,
            ),
        ]

        cache: dict[tuple[str, str, str, bool], EndpointTestResult] = {}
        results: list[EndpointTestResult] = []
        for role, label, api_key, base_url, model, is_emb in targets:
            sig = (api_key, base_url, model, is_emb)
            if sig in cache:
                prev = cache[sig]
                results.append(
                    EndpointTestResult(
                        role=role,
                        label=label,
                        ok=prev.ok,
                        model=prev.model,
                        base_url=prev.base_url,
                        latency_ms=prev.latency_ms,
                        detail=f"{prev.detail}（复用 {prev.label} 测试结果）",
                    )
                )
                continue
            injected = client_factory(api_key, base_url) if client_factory is not None else None
            res = probe_llm_endpoint(
                api_key=api_key,
                base_url=base_url,
                model=model,
                is_embedding=is_emb,
                role=role,
                label=label,
                client=injected,
            )
            cache[sig] = res
            results.append(res)
        return results

    def apply_provider_preset(
        self,
        preset_id: str,
        api_key: str,
        model: str,
        *,
        base_url_override: str = "",
        apply_global: bool = True,
        apply_tier3: bool = True,
        apply_roles: list[str] | None = None,
        apply_heterogeneous: bool = True,
        env_path: Path | None = None,
    ) -> Path:
        payload = build_provider_preset_settings(
            preset_id=preset_id,
            api_key=api_key,
            model=model,
            base_url_override=base_url_override,
            apply_global=apply_global,
            apply_tier3=apply_tier3,
            apply_roles=apply_roles,
            apply_heterogeneous=apply_heterogeneous,
        )
        return self.update_api_settings(payload, env_path=env_path)

    def get_extract_review_models(self) -> tuple[str, str]:
        """Return (extract_model, review_model) currently active for heterogeneous cross-audit."""
        ext_ep = resolve_llm_endpoint("extract", self.config)
        rev_ep = resolve_llm_endpoint("review", self.config)
        return ext_ep.model, rev_ep.model

    def get_ledger_breakdown(self, scope: str = "today") -> dict[str, Any]:
        return self.ledger.get_breakdown_summary(scope=scope)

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

    def _load_paper_reviews(self) -> dict[str, dict[str, Any]]:
        if not self.paper_reviews_path.exists():
            return {}
        raw = json.loads(self.paper_reviews_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}

    def _save_paper_reviews(self, data: dict[str, dict[str, Any]]) -> None:
        self.paper_reviews_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.paper_reviews_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.paper_reviews_path)

    def mark_paper_format_reviewed(self, paper_id: str, note: str = "") -> dict[str, Any]:
        clean_id = paper_id.strip()
        reviews = self._load_paper_reviews()
        entry: dict[str, Any] = {
            "reviewed": True,
            "note": note.strip(),
            "reviewed_at": datetime.now(UTC).isoformat(),
        }
        reviews[clean_id] = entry
        self._save_paper_reviews(reviews)
        return entry

    @staticmethod
    def _build_warning_details(
        warnings: list[dict[str, Any]],
        anchors: list[dict[str, Any]],
        markdown: str,
    ) -> list[dict[str, Any]]:
        anchors_by_id = {str(a["anchor_id"]): a for a in anchors}
        md_lines = markdown.splitlines()

        code_labels = {
            "BROKEN_FORMULA": "行内公式 $ 未闭合",
            "EMPTY_SECTION": "空章节（仅有标题无正文）",
            "MISSING_FIGURE_REF": "正文引用图表未解析到图注",
        }
        fix_hints = {
            "BROKEN_FORMULA": (
                "行内公式必须用成对的 $...$ 包裹，块级公式用 $$...$$；"
                "若是美元金额请改写为 USD 或转义 \\$，"
                "修改后点「保存修改并重新校验格式」。"
            ),
            "EMPTY_SECTION": (
                "该标题下没有正文内容。如果只是父级大标题（正文在子标题下），"
                "可直接点「确认格式无误」放行；如果正文丢失，请在下方 Markdown 编辑器中补全后保存。"
            ),
            "MISSING_FIGURE_REF": (
                "正文提到了该图编号但 HTML 中未提取到对应 <figure> 节点。"
                "请点上方官网原文核对原图，按需在下方编辑器补充说明后点「确认格式无误」。"
            ),
        }

        details: list[dict[str, Any]] = []
        for w in warnings:
            code = str(w.get("code", ""))
            aid = str(w.get("anchor_id", ""))
            anchor = anchors_by_id.get(aid)
            anchor_title = str(anchor.get("title", aid)) if anchor else aid
            excerpt = str(anchor.get("text", ""))[:240] if anchor else ""

            if code == "MISSING_FIGURE_REF" and not excerpt:
                fig_num = aid.replace("fig-", "")
                pattern = re.compile(rf"\b(?:Figure|Fig\.)\s*{re.escape(fig_num)}\b", re.IGNORECASE)
                for line in md_lines:
                    if pattern.search(line):
                        excerpt = line.strip()[:240]
                        break

            details.append(
                {
                    "code": code,
                    "code_zh": code_labels.get(code, code),
                    "anchor_id": aid,
                    "anchor_title": anchor_title,
                    "message": str(w.get("message", "")),
                    "excerpt": excerpt or "(该位置无正文片段)",
                    "fix_hint": fix_hints.get(code, "请对照原文检查后保存修改或人工确认。"),
                }
            )
        return details

    def get_paper_warning_details(self, paper_id: str) -> list[dict[str, Any]]:
        bundle_dir = self.config.sources_dir / paper_id
        if not bundle_dir.exists():
            raise FileNotFoundError(f"Source bundle not found: {paper_id}")
        warnings_path = bundle_dir / "warnings.json"
        warnings: list[dict[str, Any]] = (
            json.loads(warnings_path.read_text(encoding="utf-8")) if warnings_path.exists() else []
        )
        if not warnings:
            return []
        anchors: list[dict[str, Any]] = json.loads(
            (bundle_dir / "anchors.json").read_text(encoding="utf-8")
        )
        markdown = (bundle_dir / "paper.md").read_text(encoding="utf-8")
        return self._build_warning_details(warnings, anchors, markdown)

    def save_edited_paper_markdown(
        self,
        paper_id: str,
        new_markdown: str,
    ) -> list[dict[str, Any]]:
        clean_id = paper_id.strip()
        bundle_dir = self.config.sources_dir / clean_id
        if not bundle_dir.exists():
            raise FileNotFoundError(f"Source bundle not found: {clean_id}")

        old_warnings_path = bundle_dir / "warnings.json"
        old_warnings: list[dict[str, Any]] = (
            json.loads(old_warnings_path.read_text(encoding="utf-8"))
            if old_warnings_path.exists()
            else []
        )

        # Re-check unbalanced inline '$' across paragraphs in the edited Markdown
        inline_dollar_re = re.compile(r"(?<!\\)\$")
        broken_lines: list[dict[str, Any]] = []
        for idx, para in enumerate(re.split(r"\n\s*\n", new_markdown), start=1):
            stripped = para.strip()
            if not stripped or stripped.startswith("```"):
                continue
            without_display = stripped.replace("$$", "")
            if len(inline_dollar_re.findall(without_display)) % 2 == 1:
                broken_lines.append(
                    {
                        "code": "BROKEN_FORMULA",
                        "anchor_id": f"para-{idx}",
                        "message": f"Unbalanced inline LaTeX delimiter '$' in paragraph {idx}.",
                    }
                )

        # Keep non-formula warnings + refreshed formula warnings
        kept_warnings = [w for w in old_warnings if w.get("code") != "BROKEN_FORMULA"]
        updated_warnings = kept_warnings + broken_lines

        with self.permissions.writable_scope(
            f"manual fix paper.md for {clean_id}", target_paths=[bundle_dir]
        ):
            (bundle_dir / "paper.md").write_text(new_markdown, encoding="utf-8")
            old_warnings_path.write_text(
                json.dumps(updated_warnings, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        return updated_warnings

    def reparse_paper(self, paper_id: str) -> ParsedPaper:
        """Re-parse an already archived paper.html with the latest HTML/LaTeX parser."""
        clean_id = paper_id.strip()
        bundle_dir = self.config.sources_dir / clean_id
        html_path = bundle_dir / "paper.html"
        if not html_path.exists():
            raise FileNotFoundError(f"paper.html not found for {clean_id}")
        html_text = html_path.read_text(encoding="utf-8")
        meta_path = bundle_dir / "meta.json"
        from ai_arch_kb.schemas import PaperMeta

        meta = (
            PaperMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
            if meta_path.exists()
            else None
        )
        _dir, parsed = save_source_bundle(
            sources_dir=self.config.sources_dir,
            permission_controller=self.permissions,
            paper_id=clean_id,
            html=html_text,
            meta=meta,
        )
        return parsed

    def reparse_all_papers(self) -> tuple[int, dict[str, str]]:
        """Re-parse all archived papers with the latest HTML/LaTeX/image parser."""
        succeeded = 0
        failed: dict[str, str] = {}
        for pid in self.list_papers():
            try:
                self.reparse_paper(pid)
                succeeded += 1
            except Exception as exc:
                failed[pid] = str(exc)
        return succeeded, failed

    def get_paper_card(
        self,
        paper_id: str,
        *,
        snap_map: dict[str, str] | None = None,
        reviews_map: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        bundle_dir = self.config.sources_dir / paper_id
        if not bundle_dir.exists():
            raise FileNotFoundError(f"Source bundle not found: {paper_id}")
        meta: dict[str, Any] = json.loads((bundle_dir / "meta.json").read_text(encoding="utf-8"))
        anchors: list[dict[str, Any]] = json.loads(
            (bundle_dir / "anchors.json").read_text(encoding="utf-8")
        )
        warnings_path = bundle_dir / "warnings.json"
        warnings: list[dict[str, Any]] = (
            json.loads(warnings_path.read_text(encoding="utf-8")) if warnings_path.exists() else []
        )
        markdown = (bundle_dir / "paper.md").read_text(encoding="utf-8")

        abs_url = str(meta.get("abs_url") or f"https://arxiv.org/abs/{paper_id}")
        html_url = str(meta.get("html_url") or f"https://arxiv.org/html/{paper_id}")
        ar5iv_url = f"https://ar5iv.labs.arxiv.org/html/{paper_id}"
        active_reviews = reviews_map if reviews_map is not None else self._load_paper_reviews()
        review_info = active_reviews.get(paper_id, {})
        format_reviewed = bool(review_info.get("reviewed", False))
        blocking_warnings = [w for w in warnings if str(w.get("code", "")) != "MISSING_FIGURE_REF"]
        is_empty_stub, stub_reason = is_stub_markdown(markdown, len(anchors))
        raw_needs_review = len(blocking_warnings) > 0 or len(anchors) == 0 or is_empty_stub
        needs_review = raw_needs_review and not format_reviewed
        if format_reviewed:
            format_status = "人工已确认"
        elif is_empty_stub:
            format_status = "空页面/无效拉取"
        elif needs_review:
            format_status = "需要人工审查"
        else:
            format_status = "格式没问题"
        first_para = extract_first_paragraph(markdown)
        zh_intro = self.summary_cache.get(paper_id)
        warning_details = (
            self._build_warning_details(blocking_warnings, anchors, markdown)
            if blocking_warnings
            else []
        )
        clean_gh_urls = filter_paper_github_urls(list(meta.get("github_urls") or []))
        active_snap_map = (
            snap_map
            if snap_map is not None
            else {
                str(s["repo_name"]).lower(): str(s["local_path"])
                for s in self.list_github_snapshots()
            }
        )
        pulled_paths: dict[str, str] = {}
        for u in clean_gh_urls:
            rname = re.split(r"[/\\]", u.rstrip("/\\"))[-1].removesuffix(".git").lower()
            if rname in active_snap_map:
                pulled_paths[u] = active_snap_map[rname]
        return {
            "paper_id": paper_id,
            "title": str(meta.get("title") or paper_id),
            "authors": list(meta.get("authors") or []),
            "published": str(meta.get("published") or "")[:10],
            "source_priority": int(meta.get("source_priority") or 1),
            "abs_url": abs_url,
            "html_url": html_url,
            "ar5iv_url": ar5iv_url,
            "github_urls": clean_gh_urls,
            "pulled_snapshot_paths": pulled_paths,
            "has_code_snapshot": len(pulled_paths) > 0,
            "anchor_count": len(anchors),
            "warning_count": len(warnings),
            "blocking_warning_count": len(blocking_warnings),
            "is_empty_stub": is_empty_stub,
            "stub_reason": stub_reason,
            "has_zh_full": (bundle_dir / "paper_zh.md").exists(),
            "warnings": warnings,
            "warning_details": warning_details,
            "format_reviewed": format_reviewed,
            "format_review_note": str(review_info.get("note", "")),
            "needs_review": needs_review,
            "format_status": format_status,
            "first_paragraph": first_para,
            "zh_intro": zh_intro,
        }

    def list_paper_cards(
        self,
        query: str = "",
        review_filter: str = "all",
        intro_filter: str = "all",
        sort_by: str = "id_desc",
        snapshot_filter: str = "all",
    ) -> list[dict[str, Any]]:
        needle = query.strip().lower()
        rev_mode = review_filter.strip().lower()
        intro_mode = intro_filter.strip().lower()
        snap_mode = snapshot_filter.strip().lower()
        snap_map = {
            str(s["repo_name"]).lower(): str(s["local_path"]) for s in self.list_github_snapshots()
        }
        reviews_map = self._load_paper_reviews()
        cards: list[dict[str, Any]] = []
        for pid in self.list_papers():
            try:
                card = self.get_paper_card(pid, snap_map=snap_map, reviews_map=reviews_map)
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
            if intro_mode == "zh_full" and not card["has_zh_full"]:
                continue
            if intro_mode == "no_zh_full" and card["has_zh_full"]:
                continue
            if snap_mode == "has_repo" and not card["github_urls"]:
                continue
            if snap_mode == "pulled" and not card["has_code_snapshot"]:
                continue
            if snap_mode == "unpulled" and (not card["github_urls"] or card["has_code_snapshot"]):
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
            cards.sort(key=lambda c: int(c["blocking_warning_count"]), reverse=True)
        else:
            cards.sort(key=lambda c: str(c["paper_id"]))
        return cards

    def list_paper_cards_paged(
        self,
        query: str = "",
        review_filter: str = "all",
        intro_filter: str = "all",
        sort_by: str = "id_desc",
        snapshot_filter: str = "all",
        page: int = 1,
        page_size: int = 20,
    ) -> dict[str, Any]:
        """Return paginated paper cards with total counts and clamped page bounds."""
        total_all = len(self.list_papers())
        filtered = self.list_paper_cards(
            query=query,
            review_filter=review_filter,
            intro_filter=intro_filter,
            sort_by=sort_by,
            snapshot_filter=snapshot_filter,
        )
        size = max(1, int(page_size))
        total_filtered = len(filtered)
        total_pages = max(1, (total_filtered + size - 1) // size)
        clamped_page = max(1, min(int(page), total_pages))
        start = (clamped_page - 1) * size
        end = start + size
        return {
            "items": filtered[start:end],
            "total_all": total_all,
            "total_filtered": total_filtered,
            "page": clamped_page,
            "page_size": size,
            "total_pages": total_pages,
        }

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
            ep = resolve_llm_endpoint("translate", self.config)
            if not ep.api_key:
                raise RuntimeError(
                    "TRANSLATE_API_KEY / DEEPSEEK_API_KEY is not set in .env or environment."
                )
            active_translator = DeepSeekIntroTranslator(
                api_key=ep.api_key,
                base_url=ep.base_url,
                model=ep.model,
                ledger=self.ledger,
            )

        zh_intro = active_translator.translate(title=title, first_paragraph=first_para)
        self.summary_cache.set(clean_id, zh_intro)
        return zh_intro

    def read_paper_zh_markdown(self, paper_id: str) -> str:
        """Read persisted full-paper Chinese translation (paper_zh.md) if available."""
        clean_id = paper_id.strip()
        zh_path = self.config.sources_dir / clean_id / "paper_zh.md"
        if not zh_path.exists():
            return ""
        return zh_path.read_text(encoding="utf-8")

    def translate_paper_full(
        self,
        paper_id: str,
        translator: FullPaperTranslatorProtocol | None = None,
        force: bool = False,
        max_chars_per_chunk: int = 4500,
        progress_cb: Callable[[int, int], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Translate full paper.md to Chinese and persist to paper_zh.md in read-only chassis."""
        clean_id = paper_id.strip()
        bundle_dir = self.config.sources_dir / clean_id
        if not bundle_dir.exists():
            raise FileNotFoundError(f"Source bundle not found: {clean_id}")

        zh_path = bundle_dir / "paper_zh.md"
        if zh_path.exists() and not force:
            return zh_path.read_text(encoding="utf-8")

        md_path = bundle_dir / "paper.md"
        if not md_path.exists():
            raise FileNotFoundError(f"paper.md not found for {clean_id}")
        markdown = md_path.read_text(encoding="utf-8")
        meta_path = bundle_dir / "meta.json"
        title = clean_id
        if meta_path.exists():
            with contextlib.suppress(OSError, ValueError):
                title = str(
                    json.loads(meta_path.read_text(encoding="utf-8")).get("title") or clean_id
                )

        chunks = split_markdown_for_translation(markdown, max_chars=max_chars_per_chunk)
        if not chunks:
            raise ValueError(f"paper.md is empty for {clean_id}; cannot translate.")

        active_translator = translator
        if active_translator is None:
            ep = resolve_llm_endpoint("translate", self.config)
            if not ep.api_key:
                raise RuntimeError(
                    "TRANSLATE_API_KEY / DEEPSEEK_API_KEY is not set in .env or environment."
                )
            active_translator = DeepSeekFullPaperTranslator(
                api_key=ep.api_key,
                base_url=ep.base_url,
                model=ep.model,
                ledger=self.ledger,
            )

        translated_parts: list[str] = []
        total = len(chunks)
        for idx, chunk in enumerate(chunks, start=1):
            if cancel_event is not None and cancel_event.is_set():
                raise TaskCancelledError(f"Translation cancelled for {clean_id} before chunk {idx}")
            if progress_cb is not None:
                progress_cb(idx, total)
            translated_parts.append(
                active_translator.translate_chunk(
                    title=title,
                    chunk=chunk,
                    chunk_index=idx,
                    total_chunks=total,
                )
            )
            if cancel_event is not None and cancel_event.is_set() and idx < total:
                raise TaskCancelledError(f"Translation cancelled for {clean_id} after chunk {idx}")

        full_zh = "\n\n".join(translated_parts).strip() + "\n"
        with self.permissions.writable_scope(
            f"save full Chinese translation paper_zh.md for {clean_id}",
            target_paths=[bundle_dir],
        ):
            zh_path.write_text(full_zh, encoding="utf-8")

        zh_first = extract_first_paragraph(full_zh, max_chars=400)
        if zh_first:
            self.summary_cache.set(clean_id, zh_first)
        return full_zh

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
            ep = resolve_llm_endpoint("discover", self.config)
            if not ep.api_key:
                raise RuntimeError(
                    "DISCOVER_API_KEY / DEEPSEEK_API_KEY is not set. Configure it in Overview."
                )
            planner = DeepSeekArxivQueryPlanner(
                api_key=ep.api_key,
                base_url=ep.base_url,
                model=ep.model,
                ledger=self.ledger,
                reasoning_effort=resolve_reasoning_effort("discover", ep.base_url),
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

    def ingest_arxiv(self, arxiv_id: str, force: bool = False) -> ParsedPaper:
        _bundle_dir, parsed = fetch_arxiv_html_paper(
            arxiv_id=arxiv_id.strip(),
            sources_dir=self.config.sources_dir,
            permission_controller=self.permissions,
            force=force,
        )
        return parsed

    def refetch_paper(self, paper_id: str) -> ParsedPaper:
        """Force re-download arXiv metadata + HTML and overwrite local source bundle."""
        clean_id = paper_id.strip()
        if "/" in clean_id or "\\" in clean_id or ".." in clean_id or not clean_id:
            raise ValueError(f"Invalid paper_id: {paper_id}")
        source_priority = 1
        meta_path = self.config.sources_dir / clean_id / "meta.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                source_priority = int(meta.get("source_priority", 1) or 1)
            except (OSError, ValueError):
                pass
        _bundle_dir, parsed = fetch_arxiv_html_paper(
            arxiv_id=clean_id,
            sources_dir=self.config.sources_dir,
            permission_controller=self.permissions,
            source_priority=source_priority,
            force=True,
        )
        return parsed

    def delete_paper(self, paper_id: str) -> bool:
        """Safely delete an archived paper bundle, summary cache, review mark, and pending queue."""
        clean_id = paper_id.strip()
        if "/" in clean_id or "\\" in clean_id or ".." in clean_id or not clean_id:
            raise ValueError(f"Invalid paper_id: {paper_id}")
        bundle_dir = self.config.sources_dir / clean_id
        if not bundle_dir.exists() or not bundle_dir.is_dir():
            return False

        with self.permissions.writable_scope(
            f"delete paper bundle {clean_id}", target_paths=[bundle_dir]
        ):
            _force_rmtree(bundle_dir)

        self.summary_cache.delete(clean_id)
        reviews = self._load_paper_reviews()
        if clean_id in reviews:
            del reviews[clean_id]
            self._save_paper_reviews(reviews)

        for item in self.review_queue.list_all():
            if not item.approved and item.claim.paper_id == clean_id:
                self.review_queue.reject(item.claim.claim_id)
        return True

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

    def snapshot_repo(
        self,
        repo_url: str,
        commit_sha: str | None = None,
        code_only: bool = True,
    ) -> Path:
        return snapshot_github_repo(
            repo_url=repo_url.strip(),
            snapshots_dir=self.config.github_snapshots_dir,
            permission_controller=self.permissions,
            commit_sha=commit_sha.strip() if commit_sha and commit_sha.strip() else None,
            code_only=code_only,
        )

    def list_github_snapshots(self) -> list[dict[str, Any]]:
        if not self.config.github_snapshots_dir.exists():
            return []
        snapshots: list[dict[str, Any]] = []
        for entry in sorted(self.config.github_snapshots_dir.iterdir()):
            if not entry.is_dir():
                continue
            meta_file = entry / "snapshot_meta.json"
            if meta_file.exists():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                meta["local_path"] = str(entry)
                snapshots.append(meta)
            else:
                snapshots.append(
                    {
                        "repo_name": entry.name,
                        "repo_url": "",
                        "locked_commit_sha": "",
                        "code_only": True,
                        "kept_files": 0,
                        "pruned_files": 0,
                        "total_size_kb": 0.0,
                        "local_path": str(entry),
                    }
                )
        return snapshots

    def get_code_snapshot_stats(self) -> dict[str, Any]:
        """Compute code-snapshot coverage across archived papers (excluding boilerplate URLs)."""
        papers = self.list_papers()
        snap_names = {str(s["repo_name"]).lower() for s in self.list_github_snapshots()}
        papers_with_repo = 0
        papers_pulled = 0
        unique_repos: set[str] = set()
        for pid in papers:
            meta_path = self.config.sources_dir / pid / "meta.json"
            if not meta_path.exists():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            clean_urls = filter_paper_github_urls(list(meta.get("github_urls") or []))
            if not clean_urls:
                continue
            papers_with_repo += 1
            paper_has_snap = False
            for u in clean_urls:
                rname = re.split(r"[/\\]", u.rstrip("/\\"))[-1].removesuffix(".git").lower()
                unique_repos.add(rname)
                if rname in snap_names:
                    paper_has_snap = True
            if paper_has_snap:
                papers_pulled += 1
        pulled_repos = len(unique_repos & snap_names)
        return {
            "papers_total": len(papers),
            "papers_with_repo": papers_with_repo,
            "papers_pulled": papers_pulled,
            "unique_repos": len(unique_repos),
            "pulled_repos": pulled_repos,
            "total_snapshots_on_disk": len(snap_names),
        }

    def snapshot_all_paper_repos(
        self,
        code_only: bool = True,
        max_workers: int = 4,
        limit: int | None = None,
        progress_cb: Callable[[int, int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Batch shallow-clone (--depth 1, code-only) GitHub repos concurrently, P1 first."""
        url_priority: dict[str, tuple[int, str]] = {}
        for pid in self.list_papers():
            try:
                meta_path = self.config.sources_dir / pid / "meta.json"
                if not meta_path.exists():
                    continue
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                prio = max(1, min(5, int(meta.get("source_priority", 1) or 1)))
                for u in filter_paper_github_urls(list(meta.get("github_urls") or [])):
                    key = u.lower()
                    if key not in url_priority or prio < url_priority[key][0]:
                        url_priority[key] = (prio, u)
            except Exception:
                continue

        ordered_urls = [u for _prio, u in sorted(url_priority.values(), key=lambda x: (x[0], x[1]))]

        # Only treat directories with a valid snapshot_meta.json as already pulled
        valid_existing: set[str] = set()
        if self.config.github_snapshots_dir.exists():
            for entry in self.config.github_snapshots_dir.iterdir():
                if entry.is_dir() and (entry / "snapshot_meta.json").exists():
                    valid_existing.add(entry.name.lower())

        pending: list[tuple[str, str]] = []
        skipped: list[str] = []
        seen_names: set[str] = set(valid_existing)
        for url in ordered_urls:
            repo_name = re.split(r"[/\\]", url.rstrip("/\\"))[-1].removesuffix(".git")
            if repo_name.lower() in seen_names:
                skipped.append(repo_name)
                continue
            seen_names.add(repo_name.lower())
            pending.append((repo_name, url))

        if limit is not None and limit > 0:
            pending = pending[:limit]

        succeeded: list[str] = []
        failed: dict[str, str] = {}
        total_pending = len(pending)
        cancelled = False

        def _worker(item: tuple[str, str]) -> tuple[str, str, str | None, bool]:
            rname, target_url = item
            if cancel_event is not None and cancel_event.is_set():
                return rname, target_url, None, True
            try:
                self.snapshot_repo(target_url, code_only=code_only)
                return rname, target_url, None, False
            except Exception as exc:
                return rname, target_url, str(exc), False

        workers = max(1, int(max_workers))
        if workers == 1 or total_pending <= 1:
            for done_idx, item in enumerate(pending, start=1):
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                rname, target_url, err, was_cancelled = _worker(item)
                if was_cancelled:
                    cancelled = True
                    break
                if err is None:
                    succeeded.append(rname)
                else:
                    failed[target_url] = err
                if progress_cb is not None:
                    progress_cb(done_idx, total_pending, rname)
        else:
            done_idx = 0
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_worker, item) for item in pending]
                for fut in as_completed(futures):
                    if fut.cancelled():
                        continue
                    rname, target_url, err, was_cancelled = fut.result()
                    if was_cancelled:
                        cancelled = True
                        continue
                    done_idx += 1
                    if err is None:
                        succeeded.append(rname)
                    else:
                        failed[target_url] = err
                    if progress_cb is not None:
                        progress_cb(done_idx, total_pending, rname)
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        for rem in futures:
                            rem.cancel()

        return {
            "total": len(ordered_urls),
            "succeeded": succeeded,
            "skipped": skipped,
            "failed": failed,
            "cancelled": cancelled,
        }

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
        auto_approve_clean: bool = False,
        full_paper_mode: bool = False,
    ) -> ExtractionReport:
        clean_id = paper_id.strip()
        bundle_dir = self.config.sources_dir / clean_id
        if not bundle_dir.exists():
            raise FileNotFoundError(f"Source bundle not found for paper_id={paper_id}")

        active_extractor = extractor
        if active_extractor is None:
            ep = resolve_llm_endpoint("extract", self.config)
            if not ep.api_key:
                raise RuntimeError(
                    "EXTRACT_API_KEY / DEEPSEEK_API_KEY is not set in .env or environment."
                )
            active_extractor = DeepSeekClaimExtractor(
                api_key=ep.api_key,
                base_url=ep.base_url,
                model=ep.model,
                ledger=self.ledger,
                reasoning_effort=resolve_reasoning_effort("extract", ep.base_url),
            )

        pipeline = ClaimExtractionPipeline(
            extractor=active_extractor,
            validator=self.validator,
            review_queue=self.review_queue,
        )
        report = pipeline.extract_from_bundle(
            bundle_dir=bundle_dir,
            max_claims=max_claims,
            full_paper_mode=full_paper_mode,
        )
        if auto_approve_clean:
            self.approve_clean_claims(
                paper_id=clean_id,
                reviewer_note="Auto-approved (hard validation clean)",
            )
        return report

    def extract_and_audit_paper(
        self,
        paper_id: str,
        max_claims: int = 8,
        auto_apply: bool = True,
        extractor: ClaimExtractorProtocol | None = None,
        auditor: ClaimAuditorProtocol | None = None,
    ) -> dict[str, Any]:
        """Full-paper pipeline: extract from paper.md -> heterogeneous AI full-paper audit -> KB."""
        clean_id = paper_id.strip()
        rep = self.extract_claims_for_paper(
            paper_id=clean_id,
            max_claims=max_claims,
            extractor=extractor,
            auto_approve_clean=False,
            full_paper_mode=True,
        )
        if not rep.queued_items:
            return {
                "paper_id": clean_id,
                "extracted": rep.total_extracted,
                "audited": 0,
                "approved": [],
                "rejected": [],
                "needs_human": [],
                "failed": {},
            }
        audit_res = self.ai_audit_review_queue(
            paper_id=clean_id,
            only_conflicts=False,
            auto_apply=auto_apply,
            auditor=auditor,
            skip_audited=False,
            max_workers=1,
        )
        return {
            "paper_id": clean_id,
            "extracted": rep.total_extracted,
            "audited": audit_res["audited"],
            "approved": audit_res["approved"],
            "rejected": audit_res["rejected"],
            "needs_human": audit_res["needs_human"],
            "failed": audit_res["failed"],
        }

    def batch_extract_and_audit_papers(
        self,
        paper_ids: list[str] | None = None,
        *,
        max_claims: int = 8,
        auto_apply: bool = True,
        skip_extracted: bool = True,
        max_workers: int = 3,
        max_retries: int = 1,
        retry_delay_sec: float = 2.0,
        extractor: ClaimExtractorProtocol | None = None,
        auditor: ClaimAuditorProtocol | None = None,
        progress_cb: Callable[[int, int, str, dict[str, Any] | None], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Batch full-paper extract + heterogeneous AI audit with concurrency & retry."""
        queued_pids = {i.claim.paper_id for i in self.review_queue.list_all()}
        indexed_pids = {c.paper_id for c in self.store.list_claims()}
        extracted_pids = queued_pids | indexed_pids

        if paper_ids is not None:
            raw_ids = [p.strip() for p in paper_ids if p.strip()]
        else:
            cards = self.list_paper_cards()
            valid_cards = [c for c in cards if not c.get("is_empty_stub")]
            valid_cards.sort(key=lambda c: (int(c["source_priority"]), str(c["paper_id"])))
            raw_ids = [str(c["paper_id"]) for c in valid_cards]

        targets: list[str] = []
        skipped = 0
        for pid in raw_ids:
            if skip_extracted and pid in extracted_pids:
                skipped += 1
                continue
            targets.append(pid)

        total_targets = len(targets)
        if total_targets == 0:
            return {
                "total_targets": 0,
                "processed": 0,
                "skipped": skipped,
                "retried_papers": 0,
                "approved": [],
                "rejected": [],
                "needs_human": [],
                "failed": {},
                "budget_stopped": False,
                "cancelled": False,
            }

        budget_flag = threading.Event()
        approved_all: list[str] = []
        rejected_all: list[str] = []
        needs_human_all: list[str] = []
        failed: dict[str, str] = {}
        processed = 0
        retried_papers = 0
        cancelled = False

        def _run_one_paper(
            pid: str,
        ) -> tuple[str, dict[str, Any] | None, str | None, bool, bool, int]:
            if (cancel_event is not None and cancel_event.is_set()) or budget_flag.is_set():
                return pid, None, None, True, False, 0

            attempts_made = 0
            last_err = ""
            for attempt in range(max(0, int(max_retries)) + 1):
                if (cancel_event is not None and cancel_event.is_set()) or budget_flag.is_set():
                    return pid, None, None, True, False, attempts_made
                attempts_made = attempt
                try:
                    # Run full-paper extract + audit; serialize local queue/store mutations via lock
                    active_ext = extractor
                    if active_ext is None:
                        ep = resolve_llm_endpoint("extract", self.config)
                        if not ep.api_key:
                            raise RuntimeError(
                                "EXTRACT_API_KEY / DEEPSEEK_API_KEY is not set in environment."
                            )
                        active_ext = DeepSeekClaimExtractor(
                            api_key=ep.api_key,
                            base_url=ep.base_url,
                            model=ep.model,
                            ledger=self.ledger,
                            reasoning_effort=resolve_reasoning_effort("extract", ep.base_url),
                        )

                    bundle_dir = self.config.sources_dir / pid
                    md_path = bundle_dir / "paper.md"
                    if not md_path.exists():
                        raise FileNotFoundError(f"paper.md not found for {pid}")
                    markdown = md_path.read_text(encoding="utf-8")
                    meta_path = bundle_dir / "meta.json"
                    title = pid
                    source_priority = 1
                    if meta_path.exists():
                        with contextlib.suppress(OSError, ValueError):
                            meta = json.loads(meta_path.read_text(encoding="utf-8"))
                            title = str(meta.get("title") or pid)
                            source_priority = max(
                                1, min(5, int(meta.get("source_priority", 1) or 1))
                            )

                    # LLM call 1 (lock-free concurrent)
                    extracted_claims = active_ext.extract_claims(
                        paper_id=pid,
                        title=title,
                        markdown=markdown,
                        anchors=[],
                        source_priority=source_priority,
                        max_claims=max_claims,
                    )
                    validated_pairs = [
                        (claim, self.validator.validate_against_paper(claim, markdown))
                        for claim in extracted_claims
                    ]
                    with self._write_lock:
                        queued_items = self.review_queue.enqueue_batch(validated_pairs)

                    if not queued_items:
                        res_empty: dict[str, Any] = {
                            "paper_id": pid,
                            "extracted": len(extracted_claims),
                            "audited": 0,
                            "approved": [],
                            "rejected": [],
                            "needs_human": [],
                            "failed": {},
                        }
                        return pid, res_empty, None, False, False, attempts_made

                    # LLM call 2 (lock-free concurrent)
                    active_aud = auditor
                    if active_aud is None:
                        rev_ep = resolve_llm_endpoint("review", self.config)
                        if not rev_ep.api_key:
                            raise RuntimeError(
                                "REVIEW_API_KEY / DEEPSEEK_API_KEY is not set in environment."
                            )
                        active_aud = DeepSeekClaimAuditor(
                            api_key=rev_ep.api_key,
                            base_url=rev_ep.base_url,
                            model=rev_ep.model,
                            ledger=self.ledger,
                            reasoning_effort=resolve_reasoning_effort("review", rev_ep.base_url),
                        )

                    use_batch = (
                        type(active_aud).audit_paper_batch
                        is not ClaimAuditorProtocol.audit_paper_batch
                    )
                    if use_batch:
                        dec_map = active_aud.audit_paper_batch(queued_items, markdown)
                    else:
                        dec_map = {it.claim.claim_id: active_aud.audit(it) for it in queued_items}

                    # Commit decisions + LanceDB upsert under write lock (1 JSON write per paper)
                    claim_ids = [it.claim.claim_id for it in queued_items]
                    with self._write_lock:
                        applied = self.review_queue.apply_audit_decisions_batch(
                            claim_ids=claim_ids,
                            decisions=dec_map,
                            auto_apply=auto_apply,
                        )
                        to_upsert: list[ClaimRecord] = list(applied["approved_claims"])
                        if to_upsert:
                            with self.permissions.writable_scope(
                                f"batch ai audit approve {pid} ({len(to_upsert)} claims)",
                                target_paths=[self.config.lancedb_dir],
                            ):
                                self.store.upsert_claims(to_upsert)

                    p_approved = [c.claim_id for c in to_upsert]
                    p_rejected: list[str] = list(applied["rejected_ids"])
                    p_human: list[str] = list(applied["needs_human_ids"])
                    p_failed: dict[str, str] = {
                        cid: "AI 批量返回中缺少该条结论的判定" for cid in applied["missing_ids"]
                    }

                    res_ok: dict[str, Any] = {
                        "paper_id": pid,
                        "extracted": len(extracted_claims),
                        "audited": len(queued_items) - len(p_failed),
                        "approved": p_approved,
                        "rejected": p_rejected,
                        "needs_human": p_human,
                        "failed": p_failed,
                    }
                    return pid, res_ok, None, False, False, attempts_made
                except BudgetExceededError as exc:
                    budget_flag.set()
                    return pid, None, str(exc), False, True, attempts_made
                except TaskCancelledError:
                    return pid, None, None, True, False, attempts_made
                except Exception as exc:
                    last_err = str(exc)
                    if attempt < max_retries and retry_delay_sec > 0:
                        time.sleep(retry_delay_sec * (attempt + 1))

            return pid, None, last_err, False, False, attempts_made

        workers = max(1, int(max_workers))
        done_count = 0
        if workers == 1 or total_targets <= 1:
            for pid in targets:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                if budget_flag.is_set():
                    break
                r_pid, res_p, err, was_canc, hit_budget, retries = _run_one_paper(pid)
                if was_canc:
                    cancelled = True
                    break
                if hit_budget:
                    if err:
                        failed[r_pid] = err
                    break
                done_count += 1
                if retries > 0:
                    retried_papers += 1
                if err is not None:
                    failed[r_pid] = err
                elif res_p is not None:
                    processed += 1
                    approved_all.extend(res_p["approved"])
                    rejected_all.extend(res_p["rejected"])
                    needs_human_all.extend(res_p["needs_human"])
                if progress_cb is not None:
                    progress_cb(done_count, total_targets, r_pid, res_p)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_run_one_paper, pid) for pid in targets]
                for fut in as_completed(futures):
                    if fut.cancelled():
                        continue
                    r_pid, res_p, err, was_canc, hit_budget, retries = fut.result()
                    if was_canc:
                        cancelled = True
                        continue
                    if hit_budget:
                        if err:
                            failed[r_pid] = err
                        for rem in futures:
                            rem.cancel()
                        continue
                    done_count += 1
                    if retries > 0:
                        retried_papers += 1
                    if err is not None:
                        failed[r_pid] = err
                    elif res_p is not None:
                        processed += 1
                        approved_all.extend(res_p["approved"])
                        rejected_all.extend(res_p["rejected"])
                        needs_human_all.extend(res_p["needs_human"])
                    if progress_cb is not None:
                        progress_cb(done_count, total_targets, r_pid, res_p)
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        for rem in futures:
                            rem.cancel()

        if approved_all:
            with contextlib.suppress(Exception):
                self.optimize_store()

        if failed:
            fail_path = self.config.staging_dir / "batch_failures.json"
            now_iso = datetime.now(UTC).isoformat()
            payload = {
                pid: {"error": err, "timestamp": now_iso} for pid, err in sorted(failed.items())
            }
            atomic_write_text(
                fail_path,
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        return {
            "total_targets": total_targets,
            "processed": processed,
            "skipped": skipped,
            "retried_papers": retried_papers,
            "approved": approved_all,
            "rejected": rejected_all,
            "needs_human": needs_human_all,
            "failed": failed,
            "budget_stopped": budget_flag.is_set(),
            "cancelled": cancelled,
        }

    def list_review_queue(self) -> list[ReviewItem]:
        return self.review_queue.list_all()

    def approve_claim(self, claim_id: str, reviewer_note: str = "") -> ReviewItem:
        item = self.review_queue.approve(claim_id, reviewer_note=reviewer_note)
        with self.permissions.writable_scope(
            f"desktop approve {claim_id}", target_paths=[self.config.lancedb_dir]
        ):
            self.store.upsert_claims([item.claim])
        return item

    def update_and_approve_claim(
        self,
        claim_id: str,
        *,
        mechanism: str,
        result: str,
        scale_boundary: str,
        reviewer_note: str = "Desktop UI (edited)",
    ) -> ReviewItem:
        """Edit a pending claim's core fields, approve it, and commit to LanceDB."""
        self.review_queue.update_claim_fields(
            claim_id,
            mechanism=mechanism,
            result=result,
            scale_boundary=scale_boundary,
        )
        return self.approve_claim(claim_id, reviewer_note=reviewer_note)

    def load_batch_failures(self) -> dict[str, dict[str, str]]:
        """Read persisted batch extraction failure records from staging/batch_failures.json."""
        fail_path = self.config.staging_dir / "batch_failures.json"
        if not fail_path.exists():
            return {}
        try:
            raw = json.loads(fail_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(raw, dict):
            return {}
        return {
            str(k): {
                "error": str(v.get("error", "")) if isinstance(v, dict) else str(v),
                "timestamp": str(v.get("timestamp", "")) if isinstance(v, dict) else "",
            }
            for k, v in raw.items()
        }

    def clear_batch_failures(self) -> bool:
        """Delete staging/batch_failures.json if present."""
        fail_path = self.config.staging_dir / "batch_failures.json"
        if not fail_path.exists():
            return False
        fail_path.unlink(missing_ok=True)
        return True

    def optimize_store(self) -> bool:
        """Compact LanceDB fragments inside a scoped writable window and re-lock immediately."""
        with self.permissions.writable_scope(
            "optimize lancedb fragments",
            target_paths=[self.config.lancedb_dir],
        ):
            return self.store.optimize()

    def reject_claim(self, claim_id: str) -> bool:
        return self.review_queue.reject(claim_id)

    def reject_all_pending_claims(self, paper_id: str | None = None) -> int:
        """Reject and remove all unapproved pending claims without touching indexed LanceDB."""
        return self.review_queue.reject_all_pending(paper_id=paper_id)

    def clear_claims_and_queue(self, clear_queue: bool = True) -> dict[str, int]:
        """Clear all indexed claims in LanceDB (and optionally review_queue.json) safely."""
        with self.permissions.writable_scope(
            "clear all indexed claims", target_paths=[self.config.lancedb_dir]
        ):
            cleared_indexed = self.store.clear_all_claims()
        cleared_queue = self.review_queue.clear_all() if clear_queue else 0
        return {
            "cleared_indexed": cleared_indexed,
            "cleared_queue": cleared_queue,
        }

    def approve_clean_claims(
        self,
        paper_id: str | None = None,
        reviewer_note: str = "Batch approved (no numeric/formula mismatches)",
    ) -> list[str]:
        """Batch-approve all pending claims that have zero numeric/formula mismatches."""
        pid_filter = paper_id.strip() if paper_id and paper_id.strip() else None
        targets: list[ClaimRecord] = []
        approved_ids: list[str] = []
        for item in self.review_queue.list_all():
            if item.approved:
                continue
            if pid_filter and item.claim.paper_id != pid_filter:
                continue
            if item.validation.numeric_mismatches or item.validation.formula_mismatches:
                continue
            updated = self.review_queue.approve(item.claim.claim_id, reviewer_note=reviewer_note)
            targets.append(updated.claim)
            approved_ids.append(updated.claim.claim_id)
        if targets:
            with self.permissions.writable_scope(
                f"batch approve {len(targets)} clean claims",
                target_paths=[self.config.lancedb_dir],
            ):
                self.store.upsert_claims(targets)
        return approved_ids

    def ai_audit_review_queue(
        self,
        paper_id: str | None = None,
        only_conflicts: bool = True,
        auto_apply: bool = False,
        auditor: ClaimAuditorProtocol | None = None,
        limit: int = 0,
        progress_cb: Callable[[int, int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
        max_workers: int = 4,
        skip_audited: bool = True,
    ) -> dict[str, Any]:
        """Run independent AI cross-audit on pending review queue items (concurrent + resumable)."""
        active_auditor = auditor
        if active_auditor is None:
            ep = resolve_llm_endpoint("review", self.config)
            if not ep.api_key:
                raise RuntimeError(
                    "REVIEW_API_KEY / DEEPSEEK_API_KEY is not set in .env or environment."
                )
            active_auditor = DeepSeekClaimAuditor(
                api_key=ep.api_key,
                base_url=ep.base_url,
                model=ep.model,
                ledger=self.ledger,
                reasoning_effort=resolve_reasoning_effort("review", ep.base_url),
            )

        pid_filter = paper_id.strip() if paper_id and paper_id.strip() else None
        candidates: list[ReviewItem] = []
        for item in self.review_queue.list_all():
            if item.approved:
                continue
            if pid_filter and item.claim.paper_id != pid_filter:
                continue
            has_conflict = bool(
                item.validation.numeric_mismatches or item.validation.formula_mismatches
            )
            if only_conflicts and not has_conflict:
                continue
            if skip_audited:
                if not auto_apply and item.ai_verdict:
                    continue
                if auto_apply and item.ai_verdict == "needs_human":
                    continue
            candidates.append(item)

        if limit > 0:
            candidates = candidates[:limit]

        audited = 0
        approved_ids: list[str] = []
        rejected_ids: list[str] = []
        needs_human_ids: list[str] = []
        failed: dict[str, str] = {}
        to_upsert: list[ClaimRecord] = []
        cancelled = False
        total_candidates = len(candidates)
        queue_lock = threading.Lock()

        def _apply_decision(
            cid: str,
            decision: Any,
        ) -> None:
            nonlocal audited
            with queue_lock:
                audited += 1
                self.review_queue.annotate_ai_audit(cid, decision.verdict, decision.reason)
                if auto_apply and decision.verdict == "approve":
                    updated = self.review_queue.approve(
                        cid, reviewer_note=f"AI 二审过审: {decision.reason}"
                    )
                    to_upsert.append(updated.claim)
                    approved_ids.append(cid)
                elif auto_apply and decision.verdict == "reject":
                    self.review_queue.reject(cid)
                    rejected_ids.append(cid)
                elif decision.verdict == "needs_human":
                    needs_human_ids.append(cid)

        def _read_paper_md(pid: str) -> str:
            md_p = self.config.sources_dir / pid / "paper.md"
            if not md_p.exists():
                return ""
            try:
                return md_p.read_text(encoding="utf-8")
            except OSError:
                return ""

        use_batch_api = (
            type(active_auditor).audit_paper_batch is not ClaimAuditorProtocol.audit_paper_batch
        )

        if use_batch_api:
            # Group by paper_id so each paper's full paper.md is sent ONCE for all its claims
            grouped: dict[str, list[ReviewItem]] = {}
            for item in candidates:
                grouped.setdefault(item.claim.paper_id, []).append(item)
            paper_groups = list(grouped.items())
            total_groups = len(paper_groups)

            def _audit_group(
                group: tuple[str, list[ReviewItem]],
            ) -> tuple[str, list[ReviewItem], dict[str, Any] | None, str | None, bool]:
                pid, grp_items = group
                if cancel_event is not None and cancel_event.is_set():
                    return pid, grp_items, None, None, True
                try:
                    paper_md = _read_paper_md(pid)
                    dec_map = active_auditor.audit_paper_batch(grp_items, paper_md)
                    return pid, grp_items, dec_map, None, False
                except Exception as exc:
                    return pid, grp_items, None, str(exc), False

            workers = max(1, int(max_workers))
            if workers == 1 or total_groups <= 1:
                for g_idx, grp in enumerate(paper_groups, start=1):
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        break
                    pid, grp_items, dec_map, err, was_cancelled = _audit_group(grp)
                    if was_cancelled:
                        cancelled = True
                        break
                    if progress_cb is not None:
                        progress_cb(g_idx, total_groups, f"{pid} ({len(grp_items)} 条)")
                    if err is not None:
                        for it in grp_items:
                            failed[it.claim.claim_id] = err
                    elif dec_map is not None:
                        for it in grp_items:
                            cid = it.claim.claim_id
                            dec = dec_map.get(cid)
                            if dec is not None:
                                _apply_decision(cid, dec)
                            else:
                                failed[cid] = "AI 批量返回中缺少该条结论的判定"
            else:
                done_g = 0
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [pool.submit(_audit_group, grp) for grp in paper_groups]
                    for fut in as_completed(futures):
                        if fut.cancelled():
                            continue
                        pid, grp_items, dec_map, err, was_cancelled = fut.result()
                        if was_cancelled:
                            cancelled = True
                            continue
                        done_g += 1
                        if err is not None:
                            for it in grp_items:
                                failed[it.claim.claim_id] = err
                        elif dec_map is not None:
                            for it in grp_items:
                                cid = it.claim.claim_id
                                dec = dec_map.get(cid)
                                if dec is not None:
                                    _apply_decision(cid, dec)
                                else:
                                    failed[cid] = "AI 批量返回中缺少该条结论的判定"
                        if progress_cb is not None:
                            progress_cb(done_g, total_groups, f"{pid} ({len(grp_items)} 条)")
                        if cancel_event is not None and cancel_event.is_set():
                            cancelled = True
                            for rem in futures:
                                rem.cancel()
        else:

            def _audit_one(item: ReviewItem) -> tuple[str, Any | None, str | None, bool]:
                cid = item.claim.claim_id
                if cancel_event is not None and cancel_event.is_set():
                    return cid, None, None, True
                try:
                    dec = active_auditor.audit(item)
                    return cid, dec, None, False
                except Exception as exc:
                    return cid, None, str(exc), False

            workers = max(1, int(max_workers))
            if workers == 1 or total_candidates <= 1:
                for idx, item in enumerate(candidates, start=1):
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        break
                    cid = item.claim.claim_id
                    if progress_cb is not None:
                        progress_cb(idx, total_candidates, cid)
                    _, dec, err, was_cancelled = _audit_one(item)
                    if was_cancelled:
                        cancelled = True
                        break
                    if err is not None:
                        failed[cid] = err
                    elif dec is not None:
                        _apply_decision(cid, dec)
            else:
                done_idx = 0
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures_one = [pool.submit(_audit_one, item) for item in candidates]
                    for fut_one in as_completed(futures_one):
                        if fut_one.cancelled():
                            continue
                        cid, dec, err, was_cancelled = fut_one.result()
                        if was_cancelled:
                            cancelled = True
                            continue
                        done_idx += 1
                        if err is not None:
                            failed[cid] = err
                        elif dec is not None:
                            _apply_decision(cid, dec)
                        if progress_cb is not None:
                            progress_cb(done_idx, total_candidates, cid)
                        if cancel_event is not None and cancel_event.is_set():
                            cancelled = True
                            for rem_one in futures_one:
                                rem_one.cancel()

        if to_upsert:
            with self.permissions.writable_scope(
                f"ai audit approve {len(to_upsert)} claims",
                target_paths=[self.config.lancedb_dir],
            ):
                self.store.upsert_claims(to_upsert)

        return {
            "audited": audited,
            "approved": approved_ids,
            "rejected": rejected_ids,
            "needs_human": needs_human_ids,
            "failed": failed,
            "cancelled": cancelled,
        }

    def batch_extract_claims(
        self,
        paper_ids: list[str] | None = None,
        limit: int = 5,
        max_claims_per_paper: int = 8,
        skip_extracted: bool = True,
        extractor: ClaimExtractorProtocol | None = None,
        progress_cb: Callable[[int, int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
        auto_approve_clean: bool | None = None,
    ) -> dict[str, Any]:
        """Batch-extract candidate ClaimRecords across archived papers with error isolation."""
        existing_pids = {i.claim.paper_id for i in self.review_queue.list_all()}
        candidates = paper_ids if paper_ids is not None else self.list_papers()
        selected: list[str] = []
        skipped = 0
        for pid in candidates:
            if skip_extracted and pid in existing_pids:
                skipped += 1
                continue
            selected.append(pid)
            if limit > 0 and len(selected) >= limit:
                break

        queued_total = 0
        rejected_total = 0
        failed: dict[str, str] = {}
        processed = 0
        cancelled = False
        should_auto_approve = (
            auto_approve_clean if auto_approve_clean is not None else default_auto_approve_clean()
        )
        total_selected = len(selected)
        for idx, pid in enumerate(selected, start=1):
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            if progress_cb is not None:
                progress_cb(idx, total_selected, pid)
            try:
                rep = self.extract_claims_for_paper(
                    paper_id=pid,
                    max_claims=max_claims_per_paper,
                    extractor=extractor,
                    auto_approve_clean=should_auto_approve,
                )
                processed += 1
                queued_total += len(rep.queued_items)
                rejected_total += len(rep.rejected_outcomes)
            except Exception as exc:
                failed[pid] = str(exc)
        return {
            "processed": processed,
            "skipped": skipped,
            "queued_total": queued_total,
            "rejected_total": rejected_total,
            "failed": failed,
            "cancelled": cancelled,
        }

    def revalidate_pending_review_queue(
        self,
        auto_approve_clean: bool | None = None,
    ) -> dict[str, int]:
        """Re-validate pending review items directly against real paper.md full text."""
        items = self.review_queue.list_all()
        md_cache: dict[str, str] = {}
        refreshed = 0
        cleared_conflicts = 0
        changed = False

        for item in items:
            if item.approved:
                continue
            pid = item.claim.paper_id
            if pid not in md_cache:
                md_p = self.config.sources_dir / pid / "paper.md"
                if md_p.exists():
                    try:
                        md_cache[pid] = md_p.read_text(encoding="utf-8")
                    except OSError:
                        md_cache[pid] = ""
                else:
                    md_cache[pid] = ""
            paper_md = md_cache[pid]
            if not paper_md.strip():
                continue
            had_conflict = bool(
                item.validation.numeric_mismatches or item.validation.formula_mismatches
            )
            outcome = self.validator.validate_against_paper(item.claim, paper_md)
            if outcome.accepted and (
                outcome.source_excerpt != item.validation.source_excerpt
                or outcome.numeric_mismatches != item.validation.numeric_mismatches
                or outcome.formula_mismatches != item.validation.formula_mismatches
            ):
                item.validation = outcome
                refreshed += 1
                changed = True
                now_conflict = bool(outcome.numeric_mismatches or outcome.formula_mismatches)
                if had_conflict and not now_conflict:
                    cleared_conflicts += 1

        if changed:
            self.review_queue._save(items)

        should_auto = (
            auto_approve_clean if auto_approve_clean is not None else default_auto_approve_clean()
        )
        auto_approved = 0
        if should_auto:
            auto_approved = len(
                self.approve_clean_claims(
                    reviewer_note="Auto-approved (hard validation clean against paper.md)"
                )
            )
        return {
            "refreshed": refreshed,
            "cleared_conflicts": cleared_conflicts,
            "auto_approved": auto_approved,
        }

    def get_anchor_excerpt(self, paper_id: str, anchor_id: str, max_chars: int = 900) -> str:
        anchors_file = self.config.sources_dir / paper_id / "anchors.json"
        if not anchors_file.exists():
            return ""
        try:
            anchors = [
                Anchor.model_validate(a)
                for a in json.loads(anchors_file.read_text(encoding="utf-8"))
            ]
        except Exception:
            return ""
        _full, excerpt = resolve_anchor_context(anchor_id, anchors, max_excerpt_chars=max_chars)
        return excerpt

    def search_detailed(
        self,
        query: str,
        mode: str = "bm25",
        limit: int = 10,
        paper_id: str | None = None,
        claim_type: str | None = None,
        max_source_priority: int | None = None,
        max_hops: int | None = None,
        judge: Any | None = None,
    ) -> SearchResponse:
        """Unified 3-mode retrieval with scoring metadata, multi-hop trace, and anchor excerpts."""
        clean_pid = paper_id.strip() if paper_id and paper_id.strip() else None
        clean_type = (
            claim_type.strip().lower()
            if claim_type and claim_type.strip().lower() not in ("", "all")
            else None
        )
        selected_mode = mode.strip().lower()

        if selected_mode == "multihop":
            active_judge = judge
            if active_judge is None:
                ep = resolve_llm_endpoint("multihop", self.config)
                if not ep.api_key:
                    raise RuntimeError(
                        "MULTIHOP_API_KEY / DEEPSEEK_API_KEY is not set in .env or environment."
                    )
                active_judge = DeepSeekBatchJudge(
                    api_key=ep.api_key,
                    base_url=ep.base_url,
                    model=ep.model,
                    ledger=self.ledger,
                    reasoning_effort=resolve_reasoning_effort("multihop", ep.base_url),
                )
            hops = max_hops if max_hops is not None else self.config.max_retrieval_hops
            retriever = MultiHopRetriever(
                store=self.store,
                judge=active_judge,
                max_hops=max(1, min(3, hops)),
                top_k=limit,
            )
            mh = retriever.retrieve(
                query=query,
                paper_id=clean_pid,
                max_source_priority=max_source_priority,
                claim_type=clean_type,
            )
            hits = [
                SearchHit(
                    claim=c,
                    rank=idx,
                    reason=mh.reasons.get(c.claim_id, ""),
                    source_excerpt=self.get_anchor_excerpt(c.paper_id, c.source_anchor),
                )
                for idx, c in enumerate(mh.evidence, start=1)
            ]
            return SearchResponse(
                mode="multihop",
                query=query,
                hits=hits,
                hops_executed=mh.hops_executed,
                degraded_to_hop1=mh.degraded_to_hop1,
                executed_queries=mh.executed_queries,
            )

        if selected_mode == "hybrid":
            api_key = os.environ.get("OPENAI_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError(
                    "OPENAI_API_KEY is required for Stage-2 hybrid embedding search."
                )
            embedder = OpenAIEmbeddingClient(
                api_key=api_key,
                model=self.config.models.embedding_model,
                base_url=os.environ.get("OPENAI_BASE_URL", "").strip() or None,
                ledger=self.ledger,
            )
            cache = EmbeddingCache(self.config.embedding_cache_path)
            resp = self.store.search_hybrid_detailed(
                query=query,
                embed_fn=embedder,
                cache=cache,
                limit=limit,
                paper_id=clean_pid,
                max_source_priority=max_source_priority,
                claim_type=clean_type,
            )
            for hit in resp.hits:
                hit.source_excerpt = self.get_anchor_excerpt(
                    hit.claim.paper_id, hit.claim.source_anchor
                )
            return resp

        bm25_claims, used_fallback = self.store.search_bm25_with_meta(
            query=query,
            limit=limit,
            paper_id=clean_pid,
            max_source_priority=max_source_priority,
            claim_type=clean_type,
        )
        hits = [
            SearchHit(
                claim=c,
                rank=idx,
                bm25_rank=idx,
                source_excerpt=self.get_anchor_excerpt(c.paper_id, c.source_anchor),
            )
            for idx, c in enumerate(bm25_claims, start=1)
        ]
        return SearchResponse(
            mode="bm25",
            query=query,
            hits=hits,
            executed_queries=[query],
            used_fallback=used_fallback,
        )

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

    def search_hybrid(
        self,
        query: str,
        limit: int = 10,
        paper_id: str | None = None,
    ) -> list[ClaimRecord]:
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required for Stage-2 hybrid embedding search.")
        embedder = OpenAIEmbeddingClient(
            api_key=api_key,
            model=self.config.models.embedding_model,
            base_url=os.environ.get("OPENAI_BASE_URL", "").strip() or None,
            ledger=self.ledger,
        )
        cache = EmbeddingCache(self.config.embedding_cache_path)
        return self.store.search_hybrid(
            query=query,
            embed_fn=embedder,
            cache=cache,
            limit=limit,
            paper_id=paper_id.strip() if paper_id and paper_id.strip() else None,
        )

    def search_multihop(
        self,
        query: str,
        limit: int = 10,
        paper_id: str | None = None,
    ) -> MultiHopResult:
        ep = resolve_llm_endpoint("multihop", self.config)
        if not ep.api_key:
            raise RuntimeError(
                "MULTIHOP_API_KEY / DEEPSEEK_API_KEY is not set in .env or environment variables."
            )
        judge = DeepSeekBatchJudge(
            api_key=ep.api_key,
            base_url=ep.base_url,
            model=ep.model,
            ledger=self.ledger,
            reasoning_effort=resolve_reasoning_effort("multihop", ep.base_url),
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
            ep = resolve_llm_endpoint("tier3", self.config)
            if not ep.api_key:
                raise RuntimeError(
                    "TIER3_API_KEY or DEEPSEEK_API_KEY is not set in .env or environment variables."
                )
            tier3_client = DeepSeekChallengerClient(
                api_key=ep.api_key,
                base_url=ep.base_url,
                model=ep.model,
                ledger=self.ledger,
                reasoning_effort=resolve_reasoning_effort("tier3", ep.base_url),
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

    def load_challenge_report(self, report_path: Path) -> SavedChallengeReport:
        json_path = report_path.with_suffix(".json")
        if not json_path.exists():
            raise FileNotFoundError(f"Matching JSON report not found: {json_path}")
        return SavedChallengeReport.model_validate_json(json_path.read_text(encoding="utf-8"))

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

    def read_experiment_doc(self, exp_id: str, filename: str) -> str:
        clean_name = filename.strip()
        if clean_name not in ("PLAN.md", "summary.md"):
            raise ValueError(f"Only PLAN.md and summary.md are supported; got: {filename}")
        return self.workspace.read_experiment_doc(exp_id.strip(), clean_name)  # type: ignore[arg-type]

    def write_experiment_doc(self, exp_id: str, filename: str, content: str) -> Path:
        clean_name = filename.strip()
        if clean_name not in ("PLAN.md", "summary.md"):
            raise ValueError(f"Only PLAN.md and summary.md are supported; got: {filename}")
        return self.workspace.write_experiment_doc(exp_id.strip(), clean_name, content)  # type: ignore[arg-type]

    def list_experiment_scripts(self, exp_id: str) -> list[str]:
        return self.workspace.list_experiment_scripts(exp_id.strip())

    def run_experiment_script(
        self,
        exp_id: str,
        script: str,
        timeout_sec: float = 120.0,
    ) -> ExperimentRunMetrics:
        return self.workspace.run_experiment_script(
            exp_id=exp_id.strip(),
            script=script.strip(),
            timeout_sec=timeout_sec,
        )

    def load_experiment_metrics(self, exp_id: str) -> ExperimentRunMetrics | None:
        return self.workspace.load_experiment_metrics(exp_id.strip())

    def compare_experiments(self, exp_ids: list[str] | None = None) -> list[dict[str, Any]]:
        return self.workspace.compare_experiments(exp_ids=exp_ids)

    def generate_experiment_template(
        self,
        exp_id: str,
        filename: str = "run.py",
        overwrite: bool = False,
    ) -> Path:
        return self.workspace.generate_benchmark_template(
            exp_id=exp_id.strip(),
            filename=filename.strip(),
            overwrite=overwrite,
        )

    def generate_experiment_script_from_plan(
        self,
        exp_id: str,
        filename: str = "run.py",
        overwrite: bool = True,
        generator: ExperimentCodegenProtocol | None = None,
    ) -> Path:
        clean_id = exp_id.strip()
        plan_md = self.workspace.read_experiment_doc(clean_id, "PLAN.md")
        if not plan_md.strip():
            raise ValueError(
                f"PLAN.md is empty for experiment '{clean_id}'. Write a plan before AI codegen."
            )
        active_gen = generator
        if active_gen is None:
            ep = resolve_llm_endpoint("tier3", self.config)
            if not ep.api_key:
                raise RuntimeError(
                    "TIER3_API_KEY or DEEPSEEK_API_KEY is not set in .env or environment."
                )
            active_gen = DeepSeekExperimentCodegen(
                api_key=ep.api_key,
                base_url=ep.base_url,
                model=ep.model,
                ledger=self.ledger,
                reasoning_effort=resolve_reasoning_effort("tier3", ep.base_url),
            )
        code = active_gen.generate(
            exp_id=clean_id,
            plan_markdown=plan_md,
            max_threads=self.config.max_cpu_threads,
        )
        return self.workspace.write_experiment_script(
            exp_id=clean_id,
            filename=filename.strip(),
            content=code,
            overwrite=overwrite,
        )

    def append_metrics_to_summary(
        self,
        exp_id: str,
        include_comparison: bool = True,
        compare_exp_ids: list[str] | None = None,
    ) -> Path:
        return self.workspace.append_metrics_to_summary(
            exp_id=exp_id.strip(),
            include_comparison=include_comparison,
            compare_exp_ids=compare_exp_ids,
        )

    def export_evidence_matrix(
        self,
        claims: list[ClaimRecord],
        topic: str = "",
        save_to_reports: bool = False,
    ) -> tuple[str, Path | None]:
        """Build a cross-paper Markdown comparison matrix and optionally save to runtime/reports."""
        excerpts: dict[tuple[str, str], str] = {}
        snap_map = {
            str(s["repo_name"]).lower(): str(s["local_path"]) for s in self.list_github_snapshots()
        }
        code_paths: dict[str, list[str]] = {}
        seen_pids: set[str] = set()
        for c in claims:
            excerpts[(c.paper_id, c.source_anchor)] = self.get_anchor_excerpt(
                c.paper_id, c.source_anchor
            )
            if c.paper_id not in seen_pids:
                seen_pids.add(c.paper_id)
                try:
                    card = self.get_paper_card(c.paper_id, snap_map=snap_map)
                    pulled = list(dict(card.get("pulled_snapshot_paths") or {}).values())
                    if pulled:
                        code_paths[c.paper_id] = [str(p) for p in pulled]
                except FileNotFoundError:
                    continue

        md = build_evidence_matrix_markdown(
            claims,
            topic=topic,
            anchor_excerpts=excerpts,
            code_snapshot_paths=code_paths,
        )
        saved_path: Path | None = None
        if save_to_reports:
            saved_path = save_evidence_matrix_report(
                markdown=md,
                reports_dir=self.config.reports_dir,
                topic=topic,
            )
        return md, saved_path

    def run_health_check(self) -> HealthCheckReport:
        return run_kb_health_check(
            config=self.config,
            store=self.store,
            review_queue=self.review_queue,
            summary_cache=self.summary_cache,
        )

    def clean_boilerplate_snapshots(
        self,
        clean_meta_urls: bool = True,
    ) -> BoilerplateCleanupResult:
        return run_clean_boilerplate_snapshots(
            config=self.config,
            permission_controller=self.permissions,
            clean_meta_urls=clean_meta_urls,
        )

    def create_experiment_from_challenge(
        self,
        saved_report: SavedChallengeReport,
        exp_id: str | None = None,
    ) -> Path:
        """Create an isolated experiment workspace pre-populated with PLAN.md from a challenge."""
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", saved_report.research_direction.strip()).strip("_")
        stamp = datetime.now(UTC).strftime("%m%d_%H%M")
        resolved_id = (exp_id or f"exp_{slug[:24].lower() or 'challenge'}_{stamp}").strip()
        exp_dir = self.create_experiment(resolved_id)
        self.snapshot_resources(resolved_id)

        rep = saved_report.report
        plan_lines = [
            f"# 实验计划：{saved_report.research_direction}",
            "",
            f"- **来源质询报告**: `{saved_report.markdown_path}`",
            f"- **引用证据 ID**: `{', '.join(rep.cited_claim_ids)}`",
            "",
            "## 1. 可行性评估（单机 CPU 约束）",
            "",
            rep.feasibility,
            "",
            "## 2. 必须验证的反方质询与规模边界风险",
            "",
            *[f"- [冲突] {c}" for c in rep.conflicts],
            *[f"- [反方硬伤] {a}" for a in rep.counter_arguments],
            "",
            "## 3. 单机 CPU 小规模对照实验步骤",
            "",
            *[f"- [ ] {step}" for step in rep.small_scale_experiment_plan],
            "",
        ]
        (exp_dir / "PLAN.md").write_text("\n".join(plan_lines), encoding="utf-8")

        summary_path = exp_dir / "summary.md"
        existing_summary = summary_path.read_text(encoding="utf-8") if summary_path.exists() else ""
        if "### 实测记录" not in existing_summary:
            summary_lines = [
                f"# Experiment: {resolved_id}",
                "",
                "## Hypothesis",
                "",
                saved_report.research_direction,
                "",
                f"- **来源质询报告**: `{saved_report.markdown_path}`",
                f"- **引用证据 ID**: `{', '.join(rep.cited_claim_ids)}`",
                "",
                "## Scale Boundary (CPU-only)",
                "",
                rep.feasibility,
                "",
                "## Findings",
                "",
            ]
            summary_path.write_text("\n".join(summary_lines), encoding="utf-8")
        return exp_dir

    def search_code_snapshots(
        self,
        query: str,
        repo_name: str | None = None,
        mode: str = "keyword",
        extensions: tuple[str, ...] | None = None,
        context_lines: int = 3,
        limit: int = 30,
    ) -> list[CodeSearchHit]:
        clean_mode = mode.strip().lower()
        if clean_mode not in ("keyword", "symbol", "class", "def"):
            raise ValueError(f"Unsupported code search mode: {mode}")
        clean_repo = repo_name.strip() if repo_name and repo_name.strip() else None
        return search_code_snapshots(
            snapshots_dir=self.config.github_snapshots_dir,
            query=query,
            repo_name=clean_repo,
            mode=clean_mode,  # type: ignore[arg-type]
            extensions=extensions,
            context_lines=context_lines,
            limit=limit,
        )

    def append_code_reference_to_plan(self, exp_id: str, hit: CodeSearchHit) -> Path:
        clean_id = exp_id.strip()
        if "/" in clean_id or "\\" in clean_id or ".." in clean_id or not clean_id:
            raise ValueError(f"Invalid experiment id: {exp_id}")
        exp_dir = self.config.workspace_root / clean_id
        if not exp_dir.exists() or not exp_dir.is_dir():
            raise FileNotFoundError(f"Experiment workspace not found: {clean_id}")

        plan_path = exp_dir / "PLAN.md"
        existing = plan_path.read_text(encoding="utf-8") if plan_path.exists() else ""
        ref_block = format_code_reference_markdown(hit)
        if not existing.strip():
            updated = f"# 实验计划：{clean_id}\n\n## 代码对照引用\n\n{ref_block}"
        elif "## 代码对照引用" in existing:
            updated = existing.rstrip() + "\n\n" + ref_block
        else:
            updated = existing.rstrip() + "\n\n## 代码对照引用\n\n" + ref_block

        tmp = plan_path.with_suffix(".tmp")
        tmp.write_text(updated, encoding="utf-8")
        os.replace(tmp, plan_path)
        return plan_path
