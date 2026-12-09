"""arXiv HTML & metadata fetcher (rate-limited, cached) and pinned GitHub repo snapshotter."""

from __future__ import annotations

import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import arxiv
import httpx
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from ai_arch_kb.ingest.html_parser import parse_paper_html
from ai_arch_kb.permissions import PermissionController
from ai_arch_kb.schemas import PaperMeta, ParsedPaper

_GITHUB_URL_RE = re.compile(r"https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")


def save_source_bundle(
    sources_dir: Path,
    permission_controller: PermissionController,
    paper_id: str,
    html: str,
    meta: PaperMeta | None = None,
) -> tuple[Path, ParsedPaper]:
    """Parse HTML and archive immutable dual-source bundle (HTML + MD + anchors + meta)."""
    parsed = parse_paper_html(html, paper_id=paper_id)
    bundle_dir = sources_dir / paper_id

    github_urls = sorted(set(_GITHUB_URL_RE.findall(html)))
    paper_meta = meta or PaperMeta(
        paper_id=paper_id,
        title=parsed.title,
        github_urls=github_urls,
        source_priority=1,
    )

    with permission_controller.writable_scope(f"archive source bundle {paper_id}"):
        bundle_dir.mkdir(parents=True, exist_ok=True)
        (bundle_dir / "paper.html").write_text(html, encoding="utf-8")
        (bundle_dir / "paper.md").write_text(parsed.markdown, encoding="utf-8")
        (bundle_dir / "meta.json").write_text(
            paper_meta.model_dump_json(indent=2),
            encoding="utf-8",
        )
        (bundle_dir / "anchors.json").write_text(
            json.dumps([a.model_dump() for a in parsed.anchors], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (bundle_dir / "warnings.json").write_text(
            json.dumps([w.model_dump() for w in parsed.warnings], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return bundle_dir, parsed


def fetch_arxiv_html_paper(
    arxiv_id: str,
    sources_dir: Path,
    permission_controller: PermissionController,
    max_retries: int = 3,
    backoff_seconds: float = 2.0,
) -> tuple[Path, ParsedPaper]:
    """Fetch paper metadata from arXiv API and HTML from arxiv.org/html with backoff & cache."""
    clean_id = arxiv_id.strip()
    bundle_dir = sources_dir / clean_id
    cached_html = bundle_dir / "paper.html"
    if cached_html.exists():
        html = cached_html.read_text(encoding="utf-8")
        return bundle_dir, parse_paper_html(html, paper_id=clean_id)

    client = arxiv.Client(page_size=1, delay_seconds=3.0, num_retries=max_retries)
    search = arxiv.Search(id_list=[clean_id])
    results = list(client.results(search))
    if not results:
        raise ValueError(f"arXiv paper not found: {clean_id}")
    entry = results[0]

    html_url = f"https://arxiv.org/html/{clean_id}"
    html_text = ""
    for attempt in Retrying(
        stop=stop_after_attempt(max_retries),
        wait=wait_exponential(multiplier=backoff_seconds, min=backoff_seconds),
        retry=retry_if_exception_type(httpx.HTTPError),
        reraise=True,
    ):
        with attempt:
            resp = httpx.get(
                html_url,
                timeout=30.0,
                follow_redirects=True,
                headers={"User-Agent": "ai-arch-kb/0.1 (personal-research)"},
            )
            resp.raise_for_status()
            html_text = resp.text

    github_urls = sorted(
        set(_GITHUB_URL_RE.findall(entry.summary or "") + _GITHUB_URL_RE.findall(html_text))
    )
    meta = PaperMeta(
        paper_id=clean_id,
        title=entry.title,
        authors=[a.name for a in entry.authors],
        published=entry.published.isoformat() if entry.published else "",
        abs_url=entry.entry_id,
        html_url=html_url,
        github_urls=github_urls,
        source_priority=1,
    )
    return save_source_bundle(
        sources_dir=sources_dir,
        permission_controller=permission_controller,
        paper_id=clean_id,
        html=html_text,
        meta=meta,
    )


def snapshot_github_repo(
    repo_url: str,
    snapshots_dir: Path,
    permission_controller: PermissionController,
    commit_sha: str | None = None,
    name: str | None = None,
) -> Path:
    """Clone a GitHub repository, lock to a specific commit SHA, and protect as read-only."""
    repo_name = name or repo_url.rstrip("/").split("/")[-1].removesuffix(".git")
    target_dir = snapshots_dir / repo_name

    with permission_controller.writable_scope(f"snapshot github repo {repo_name}"):
        snapshots_dir.mkdir(parents=True, exist_ok=True)
        if not target_dir.exists():
            subprocess.run(
                ["git", "clone", "--depth", "50", repo_url, str(target_dir)],
                check=True,
                capture_output=True,
                text=True,
            )
        if commit_sha:
            subprocess.run(
                ["git", "-C", str(target_dir), "checkout", commit_sha],
                check=True,
                capture_output=True,
                text=True,
            )
        head_proc = subprocess.run(
            ["git", "-C", str(target_dir), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        locked_sha = head_proc.stdout.strip()
        snapshot_meta = {
            "repo_url": repo_url,
            "repo_name": repo_name,
            "locked_commit_sha": locked_sha,
            "source_priority": 2,
            "captured_at": datetime.now(UTC).isoformat(),
        }
        (target_dir / "snapshot_meta.json").write_text(
            json.dumps(snapshot_meta, indent=2),
            encoding="utf-8",
        )
    return target_dir
