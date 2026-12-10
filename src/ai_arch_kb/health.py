"""Knowledge-base health checkup, boilerplate snapshot cleanup, and priority progress funnel."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ai_arch_kb.config import SystemConfig
from ai_arch_kb.ingest.arxiv_fetcher import (
    _BOILERPLATE_GITHUB_MARKERS,
    _force_rmtree,
    filter_paper_github_urls,
    is_stub_markdown,
)
from ai_arch_kb.ingest.paper_summary import PaperSummaryCache
from ai_arch_kb.ingest.validator import ReviewQueue
from ai_arch_kb.permissions import PermissionController
from ai_arch_kb.schemas import (
    BoilerplateCleanupResult,
    BoilerplateSnapshotIssue,
    HealthCheckReport,
    PriorityFunnelRow,
)
from ai_arch_kb.store.lancedb_store import KnowledgeStore

_BOILERPLATE_REPO_NAMES: frozenset[str] = frozenset(
    {
        "latexml",
        "html_feedback",
        "ar5iv",
        "mathjax",
        "arxiv",
    }
)


def _dir_size_kb(root: Path) -> float:
    total = 0
    for f in root.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                continue
    return round(total / 1024.0, 2)


def is_boilerplate_snapshot(snapshot_dir: Path) -> tuple[bool, str]:
    """Return (True, reason) if a snapshot directory is an arXiv/LaTeXML boilerplate template."""
    name_low = snapshot_dir.name.strip().lower()
    if name_low in _BOILERPLATE_REPO_NAMES:
        return True, f"模板仓库目录名命中黑名单: {snapshot_dir.name}"

    meta_path = snapshot_dir / "snapshot_meta.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            url = str(meta.get("repo_url", "")).strip()
            url_low = url.lower()
            for marker in _BOILERPLATE_GITHUB_MARKERS:
                if marker in url_low:
                    return True, f"模板仓库 URL 命中过滤规则 ({marker}): {url}"
        except (OSError, ValueError):
            pass
    return False, ""


def _scan_boilerplate_snapshots(snapshots_dir: Path) -> list[BoilerplateSnapshotIssue]:
    if not snapshots_dir.exists() or not snapshots_dir.is_dir():
        return []
    issues: list[BoilerplateSnapshotIssue] = []
    for entry in sorted(snapshots_dir.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir():
            continue
        flagged, reason = is_boilerplate_snapshot(entry)
        if not flagged:
            continue
        repo_url = ""
        meta_path = entry / "snapshot_meta.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                repo_url = str(meta.get("repo_url", "")).strip()
            except (OSError, ValueError):
                pass
        issues.append(
            BoilerplateSnapshotIssue(
                repo_name=entry.name,
                repo_url=repo_url,
                local_path=str(entry),
                size_kb=_dir_size_kb(entry),
                reason=reason,
            )
        )
    return issues


def run_kb_health_check(
    config: SystemConfig,
    store: KnowledgeStore,
    review_queue: ReviewQueue,
    summary_cache: PaperSummaryCache,
) -> HealthCheckReport:
    """Compute KB health diagnostics, boilerplate snapshot findings, and per-priority funnel."""
    boilerplate_issues = _scan_boilerplate_snapshots(config.github_snapshots_dir)
    boilerplate_names = {b.repo_name.lower() for b in boilerplate_issues}

    real_snapshot_names: set[str] = set()
    if config.github_snapshots_dir.exists():
        for entry in config.github_snapshots_dir.iterdir():
            if entry.is_dir() and entry.name.lower() not in boilerplate_names:
                real_snapshot_names.add(entry.name.lower())

    indexed_claims = store.list_claims()
    indexed_paper_ids = {c.paper_id for c in indexed_claims}
    queued_paper_ids = {item.claim.paper_id for item in review_queue.list_all()}
    extracted_paper_ids = queued_paper_ids | indexed_paper_ids

    funnel_map: dict[int, PriorityFunnelRow] = {}
    papers_with_boilerplate_meta: list[str] = []
    empty_or_stub_papers: list[str] = []
    unextracted_candidates: list[tuple[int, str]] = []

    paper_dirs = (
        sorted((p for p in config.sources_dir.iterdir() if p.is_dir()), key=lambda p: p.name)
        if config.sources_dir.exists()
        else []
    )

    for pdir in paper_dirs:
        pid = pdir.name
        meta_path = pdir / "meta.json"
        priority = 1
        raw_urls: list[str] = []
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                raw_prio = int(meta.get("source_priority", 1) or 1)
                priority = max(1, min(5, raw_prio))
                raw_urls = [str(u) for u in (meta.get("github_urls") or [])]
            except (OSError, ValueError):
                pass

        clean_urls = filter_paper_github_urls(raw_urls)
        if len(clean_urls) < len([u for u in raw_urls if str(u).strip()]):
            papers_with_boilerplate_meta.append(pid)

        md_path = pdir / "paper.md"
        anc_path = pdir / "anchors.json"
        if md_path.exists():
            try:
                md_text = md_path.read_text(encoding="utf-8")
                anc_cnt = (
                    len(json.loads(anc_path.read_text(encoding="utf-8")))
                    if anc_path.exists()
                    else 0
                )
                is_stub, _reason = is_stub_markdown(md_text, anc_cnt)
                if is_stub:
                    empty_or_stub_papers.append(pid)
            except (OSError, ValueError):
                empty_or_stub_papers.append(pid)
        else:
            empty_or_stub_papers.append(pid)

        row = funnel_map.get(priority)
        if row is None:
            row = PriorityFunnelRow(priority=priority)
            funnel_map[priority] = row

        row.imported += 1
        if (pdir / "paper_zh.md").exists() or summary_cache.get(pid):
            row.translated += 1
        if pid in extracted_paper_ids:
            row.extracted += 1
        else:
            unextracted_candidates.append((priority, pid))
        if pid in indexed_paper_ids:
            row.indexed += 1

        if clean_urls:
            row.code_with_repo += 1
            for url in clean_urls:
                rname = re.split(r"[/\\]", url.rstrip("/\\"))[-1].removesuffix(".git").lower()
                if rname in real_snapshot_names:
                    row.code_pulled += 1
                    break

    funnel_rows = [funnel_map[k] for k in sorted(funnel_map.keys())]
    unextracted_candidates.sort(key=lambda pair: (pair[0], pair[1]))

    return HealthCheckReport(
        total_imported=sum(r.imported for r in funnel_rows),
        total_translated=sum(r.translated for r in funnel_rows),
        total_extracted=sum(r.extracted for r in funnel_rows),
        total_indexed_papers=sum(r.indexed for r in funnel_rows),
        total_indexed_claims=len(indexed_claims),
        total_papers_with_repo=sum(r.code_with_repo for r in funnel_rows),
        total_papers_code_pulled=sum(r.code_pulled for r in funnel_rows),
        boilerplate_snapshots=boilerplate_issues,
        papers_with_boilerplate_meta_urls=sorted(papers_with_boilerplate_meta),
        empty_or_stub_papers=sorted(empty_or_stub_papers),
        funnel_by_priority=funnel_rows,
        next_action_papers=[pid for _prio, pid in unextracted_candidates[:10]],
    )


def clean_boilerplate_snapshots(
    config: SystemConfig,
    permission_controller: PermissionController,
    clean_meta_urls: bool = True,
) -> BoilerplateCleanupResult:
    """Delete historical boilerplate snapshots and strip boilerplate URLs from meta.json safely."""
    issues = _scan_boilerplate_snapshots(config.github_snapshots_dir)
    dirty_meta_files: list[tuple[str, Path, dict[str, object], list[str]]] = []

    if clean_meta_urls and config.sources_dir.exists():
        for pdir in sorted(config.sources_dir.iterdir(), key=lambda p: p.name):
            if not pdir.is_dir():
                continue
            meta_path = pdir / "meta.json"
            if not meta_path.exists():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            raw_urls = [str(u) for u in (meta.get("github_urls") or [])]
            cleaned = filter_paper_github_urls(raw_urls)
            if len(cleaned) < len([u for u in raw_urls if str(u).strip()]):
                dirty_meta_files.append((pdir.name, meta_path, meta, cleaned))

    if not issues and not dirty_meta_files:
        return BoilerplateCleanupResult()

    removed_names: list[str] = []
    freed_kb = 0.0
    cleaned_papers: list[str] = []

    scoped_targets = [Path(i.local_path) for i in issues] + [p for _, p, _, _ in dirty_meta_files]
    with permission_controller.writable_scope(
        "clean boilerplate snapshots & meta urls", target_paths=scoped_targets
    ):
        for issue in issues:
            target = Path(issue.local_path)
            if target.exists() and target.is_dir():
                _force_rmtree(target)
                removed_names.append(issue.repo_name)
                freed_kb += issue.size_kb

        for pid, meta_path, meta, cleaned in dirty_meta_files:
            meta["github_urls"] = cleaned
            meta_path.write_text(
                json.dumps(meta, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            cleaned_papers.append(pid)

    return BoilerplateCleanupResult(
        removed_snapshots=removed_names,
        freed_kb=round(freed_kb, 2),
        cleaned_meta_papers=cleaned_papers,
    )
