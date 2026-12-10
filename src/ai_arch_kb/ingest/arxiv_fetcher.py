"""arXiv HTML & metadata fetcher (rate-limited, ar5iv fallback, CSV batch) & GitHub snapshotter."""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import stat
import subprocess
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path

import arxiv
import httpx
from pydantic import BaseModel, Field
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from ai_arch_kb.ingest.html_parser import parse_paper_html
from ai_arch_kb.permissions import PermissionController
from ai_arch_kb.schemas import PaperMeta, ParsedPaper

_GITHUB_URL_RE = re.compile(r"https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_BOILERPLATE_GITHUB_MARKERS: tuple[str, ...] = (
    "brucemiller/latexml",
    "arxiv/html_feedback",
    "arxiv/arxiv",
    "dginev/ar5iv",
    "mathjax/mathjax",
)
_EMPTY_HTML_STUB_MARKERS: tuple[str, ...] = (
    "see pages 1-last of",
    "no html for",
    "html is not available",
    "not available in html",
    "failed to convert",
    "no html version",
)


def is_stub_markdown(markdown: str, anchor_count: int, min_chars: int = 250) -> tuple[bool, str]:
    """Detect empty, placeholder, or \\includepdf-only stub pages from converted Markdown."""
    stripped = markdown.strip()
    low = stripped.lower()
    if not stripped:
        return True, "Empty markdown content"
    if anchor_count == 0 and len(stripped) < min_chars:
        return True, f"Stub page: 0 anchors and only {len(stripped)} chars"
    if len(stripped) < min_chars:
        for marker in _EMPTY_HTML_STUB_MARKERS:
            if marker in low:
                return True, f"Stub placeholder detected ({marker})"
        return True, f"Content too short ({len(stripped)} < {min_chars} chars)"
    if len(stripped) < 600 and any(m in low for m in _EMPTY_HTML_STUB_MARKERS):
        return True, "Stub placeholder page detected"
    return False, ""


def validate_fetched_html(
    html: str,
    paper_id: str,
    min_chars: int = 250,
) -> tuple[bool, str]:
    """Validate that fetched arXiv/ar5iv HTML contains real paper content, not an empty stub."""
    if not html or not html.strip():
        return False, "Empty HTML response"
    parsed = parse_paper_html(html, paper_id=paper_id)
    is_stub, reason = is_stub_markdown(parsed.markdown, len(parsed.anchors), min_chars=min_chars)
    if is_stub:
        return False, reason
    return True, ""


def filter_paper_github_urls(urls: Iterable[str]) -> list[str]:
    """Deduplicate and strip arXiv/LaTeXML boilerplate GitHub URLs."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in urls:
        u = str(raw).strip().rstrip(".,);]/")
        if not u:
            continue
        low = u.lower()
        if any(marker in low for marker in _BOILERPLATE_GITHUB_MARKERS):
            continue
        if low not in seen:
            seen.add(low)
            cleaned.append(u)
    return cleaned


class CsvPaperRow(BaseModel):
    arxiv_id: str
    title: str = ""
    year: str = ""
    category: str = ""
    tags: list[str] = Field(default_factory=list)
    github_url: str = ""
    priority: int = Field(default=1, ge=1, le=5)
    notes: str = ""


class BatchIngestReport(BaseModel):
    total_rows: int
    succeeded: list[str] = Field(default_factory=list)
    skipped_cached: list[str] = Field(default_factory=list)
    failed: dict[str, str] = Field(default_factory=dict)


def load_arxiv_csv(
    csv_path: Path,
    category: str | None = None,
    limit: int | None = None,
) -> list[CsvPaperRow]:
    """Load and deduplicate arXiv paper rows from a UTF-8 / UTF-8-SIG CSV file."""
    rows: list[CsvPaperRow] = []
    seen_ids: set[str] = set()
    cat_filter = category.strip().lower() if category and category.strip() else None

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            aid = (raw.get("arxiv_id") or "").strip()
            if not aid or aid in seen_ids:
                continue
            row_cat = (raw.get("category") or "").strip()
            if cat_filter and row_cat.lower() != cat_filter:
                continue
            seen_ids.add(aid)

            raw_tags = (raw.get("tags") or "").strip()
            tags = [t.strip() for t in re.split(r"[;,]", raw_tags) if t.strip()]
            raw_prio = (raw.get("priority") or "1").strip()
            priority = int(raw_prio) if raw_prio.isdigit() else 1

            rows.append(
                CsvPaperRow(
                    arxiv_id=aid,
                    title=(raw.get("title") or "").strip(),
                    year=(raw.get("year") or "").strip(),
                    category=row_cat,
                    tags=tags,
                    github_url=(raw.get("github_url") or "").strip(),
                    priority=max(1, min(5, priority)),
                    notes=(raw.get("notes") or "").strip(),
                )
            )
            if limit is not None and len(rows) >= limit:
                break
    return rows


def save_source_bundle(
    sources_dir: Path,
    permission_controller: PermissionController,
    paper_id: str,
    html: str,
    meta: PaperMeta | None = None,
) -> tuple[Path, ParsedPaper]:
    """Parse HTML and archive immutable dual-source bundle (HTML + MD + anchors + meta)."""
    parsed = parse_paper_html(
        html,
        paper_id=paper_id,
        base_url=meta.html_url if meta is not None else "",
    )
    bundle_dir = sources_dir / paper_id

    github_urls = filter_paper_github_urls(_GITHUB_URL_RE.findall(html))
    paper_meta = meta or PaperMeta(
        paper_id=paper_id,
        title=parsed.title,
        github_urls=github_urls,
        source_priority=1,
    )

    with permission_controller.writable_scope(
        f"archive source bundle {paper_id}", target_paths=[bundle_dir]
    ):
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


def _download_html_with_fallback(
    arxiv_id: str,
    max_retries: int = 3,
    backoff_seconds: float = 2.0,
) -> tuple[str, str]:
    """Fetch official arxiv.org/html first, falling back to ar5iv HTML5 for older papers."""
    candidate_urls = [
        f"https://arxiv.org/html/{arxiv_id}",
        f"https://ar5iv.labs.arxiv.org/html/{arxiv_id}",
    ]
    last_err: Exception | None = None
    for url in candidate_urls:
        try:
            for attempt in Retrying(
                stop=stop_after_attempt(max_retries),
                wait=wait_exponential(multiplier=backoff_seconds, min=backoff_seconds),
                retry=retry_if_exception_type(httpx.TransportError),
                reraise=True,
            ):
                with attempt:
                    resp = httpx.get(
                        url,
                        timeout=30.0,
                        follow_redirects=True,
                        headers={"User-Agent": "ai-arch-kb/0.1 (personal-research)"},
                    )
                    if resp.status_code == 404:
                        raise httpx.HTTPStatusError(
                            f"404 at {url}", request=resp.request, response=resp
                        )
                    resp.raise_for_status()
                    valid, reason = validate_fetched_html(resp.text, paper_id=arxiv_id)
                    if not valid:
                        raise ValueError(f"Invalid/empty HTML at {url}: {reason}")
                    return url, resp.text
        except (httpx.HTTPError, ValueError) as exc:
            last_err = exc
            continue
    raise RuntimeError(f"Failed to fetch valid HTML for {arxiv_id} from arxiv/ar5iv: {last_err}")


def fetch_arxiv_html_paper(
    arxiv_id: str,
    sources_dir: Path,
    permission_controller: PermissionController,
    max_retries: int = 3,
    backoff_seconds: float = 2.0,
    extra_github_url: str = "",
    source_priority: int = 1,
    force: bool = False,
) -> tuple[Path, ParsedPaper]:
    """Fetch paper metadata from arXiv API and HTML (arxiv.org/html with ar5iv fallback)."""
    clean_id = arxiv_id.strip()
    bundle_dir = sources_dir / clean_id
    cached_html = bundle_dir / "paper.html"
    if cached_html.exists() and not force:
        html = cached_html.read_text(encoding="utf-8")
        return bundle_dir, parse_paper_html(html, paper_id=clean_id)

    client = arxiv.Client(page_size=1, delay_seconds=3.0, num_retries=max_retries)
    search = arxiv.Search(id_list=[clean_id])
    results = list(client.results(search))
    if not results:
        raise ValueError(f"arXiv paper not found: {clean_id}")
    entry = results[0]

    html_url, html_text = _download_html_with_fallback(
        clean_id,
        max_retries=max_retries,
        backoff_seconds=backoff_seconds,
    )

    gh_candidates = (
        _GITHUB_URL_RE.findall(entry.summary or "")
        + _GITHUB_URL_RE.findall(html_text)
        + ([extra_github_url] if extra_github_url else [])
    )
    meta = PaperMeta(
        paper_id=clean_id,
        title=entry.title,
        authors=[a.name for a in entry.authors],
        published=entry.published.isoformat() if entry.published else "",
        abs_url=entry.entry_id,
        html_url=html_url,
        github_urls=filter_paper_github_urls(gh_candidates),
        source_priority=source_priority,
    )
    return save_source_bundle(
        sources_dir=sources_dir,
        permission_controller=permission_controller,
        paper_id=clean_id,
        html=html_text,
        meta=meta,
    )


def ingest_arxiv_csv(
    csv_path: Path,
    sources_dir: Path,
    permission_controller: PermissionController,
    category: str | None = None,
    limit: int | None = None,
    delay_seconds: float = 3.2,
    fetcher: Callable[[str], tuple[Path, ParsedPaper]] | None = None,
) -> BatchIngestReport:
    """Batch-ingest arXiv papers from a CSV file, skipping cached items and isolating errors."""
    rows = load_arxiv_csv(csv_path, category=category, limit=limit)
    report = BatchIngestReport(total_rows=len(rows))

    for idx, row in enumerate(rows):
        cached_html = sources_dir / row.arxiv_id / "paper.html"
        if cached_html.exists():
            report.skipped_cached.append(row.arxiv_id)
            continue

        try:
            if fetcher is not None:
                fetcher(row.arxiv_id)
            else:
                fetch_arxiv_html_paper(
                    arxiv_id=row.arxiv_id,
                    sources_dir=sources_dir,
                    permission_controller=permission_controller,
                    extra_github_url=row.github_url,
                    source_priority=row.priority,
                )
            report.succeeded.append(row.arxiv_id)
        except Exception as exc:
            report.failed[row.arxiv_id] = str(exc)

        if delay_seconds > 0 and idx < len(rows) - 1:
            time.sleep(delay_seconds)

    return report


_CODE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".pyi",
        ".c",
        ".h",
        ".cpp",
        ".hpp",
        ".cc",
        ".cu",
        ".cuh",
        ".triton",
        ".rs",
        ".go",
        ".java",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".sh",
        ".ps1",
        ".bat",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".json",
        ".md",
        ".rst",
        ".txt",
        ".cmake",
    }
)
_CODE_FILENAMES: frozenset[str] = frozenset(
    {
        "makefile",
        "dockerfile",
        "cmakelists.txt",
        "license",
        "readme",
        "setup.py",
        "pyproject.toml",
        "requirements.txt",
    }
)
_PRUNE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        "dist",
        "build",
        ".tox",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
    }
)


def _force_rmtree(path: Path) -> None:
    """Remove directory tree on Windows even if .git packfiles are read-only."""

    def _on_err(func: Callable[..., object], fpath: str, _exc: object) -> None:
        os.chmod(fpath, stat.S_IWRITE)
        func(fpath)

    shutil.rmtree(path, onexc=_on_err)


def _prune_non_code_files(root_dir: Path, max_file_bytes: int = 512 * 1024) -> tuple[int, int, int]:
    """Keep only lightweight source code & config files; prune binaries, weights, and .git."""
    kept_files = 0
    pruned_files = 0
    total_bytes = 0

    for current, dirs, files in os.walk(root_dir, topdown=True):
        cur_path = Path(current)
        for dname in list(dirs):
            if dname.lower() in _PRUNE_DIRS:
                target = cur_path / dname
                if dname.lower() != ".git":
                    pruned_files += sum(1 for p in target.rglob("*") if p.is_file())
                _force_rmtree(target)
                dirs.remove(dname)

        for fname in files:
            fpath = cur_path / fname
            if fname == "snapshot_meta.json" and cur_path == root_dir:
                continue
            ext = fpath.suffix.lower()
            is_code = ext in _CODE_EXTENSIONS or fname.lower() in _CODE_FILENAMES
            try:
                fsize = fpath.stat().st_size
            except OSError:
                fsize = max_file_bytes + 1

            if is_code and fsize <= max_file_bytes:
                kept_files += 1
                total_bytes += fsize
            else:
                os.chmod(fpath, stat.S_IWRITE)
                fpath.unlink(missing_ok=True)
                pruned_files += 1

    # Remove empty directories bottom-up
    for current, _dirs, _files in os.walk(root_dir, topdown=False):
        cur_path = Path(current)
        if cur_path != root_dir and not any(cur_path.iterdir()):
            cur_path.rmdir()

    return kept_files, pruned_files, total_bytes


def snapshot_github_repo(
    repo_url: str,
    snapshots_dir: Path,
    permission_controller: PermissionController,
    commit_sha: str | None = None,
    name: str | None = None,
    code_only: bool = True,
    max_file_bytes: int = 512 * 1024,
    timeout_sec: float = 90.0,
) -> Path:
    """Shallow-clone (--depth 1) a GitHub repo, prune non-code/large assets, and lock read-only."""
    repo_name = name or re.split(r"[/\\]", repo_url.rstrip("/\\"))[-1].removesuffix(".git")
    target_dir = snapshots_dir / repo_name

    git_env = dict(os.environ)
    git_env["GIT_LFS_SKIP_SMUDGE"] = "1"
    git_env["GIT_TERMINAL_PROMPT"] = "0"
    git_env["GCM_INTERACTIVE"] = "never"

    with permission_controller.writable_scope(
        f"snapshot github repo {repo_name}", target_paths=[target_dir]
    ):
        snapshots_dir.mkdir(parents=True, exist_ok=True)
        if target_dir.exists():
            _force_rmtree(target_dir)

        base_cmd = [
            "git",
            "clone",
            "--depth",
            "1",
            "--single-branch",
            "--no-tags",
            "--no-recurse-submodules",
        ]
        filter_cmd = [*base_cmd, f"--filter=blob:limit={max_file_bytes}", repo_url, str(target_dir)]
        try:
            try:
                subprocess.run(
                    filter_cmd,
                    check=True,
                    capture_output=True,
                    text=True,
                    env=git_env,
                    timeout=timeout_sec,
                )
            except subprocess.CalledProcessError:
                if target_dir.exists():
                    _force_rmtree(target_dir)
                subprocess.run(
                    [*base_cmd, repo_url, str(target_dir)],
                    check=True,
                    capture_output=True,
                    text=True,
                    env=git_env,
                    timeout=timeout_sec,
                )

            if commit_sha:
                subprocess.run(
                    ["git", "-C", str(target_dir), "fetch", "--depth", "1", "origin", commit_sha],
                    check=True,
                    capture_output=True,
                    text=True,
                    env=git_env,
                    timeout=timeout_sec,
                )
                subprocess.run(
                    ["git", "-C", str(target_dir), "checkout", "FETCH_HEAD"],
                    check=True,
                    capture_output=True,
                    text=True,
                    env=git_env,
                    timeout=timeout_sec,
                )

            head_proc = subprocess.run(
                ["git", "-C", str(target_dir), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
                env=git_env,
                timeout=15.0,
            )
            locked_sha = head_proc.stdout.strip()
        except subprocess.TimeoutExpired as exc:
            if target_dir.exists():
                _force_rmtree(target_dir)
            raise RuntimeError(f"git clone timed out after {timeout_sec}s for {repo_url}") from exc
        except Exception:
            if target_dir.exists():
                _force_rmtree(target_dir)
            raise

        kept_files = 0
        pruned_files = 0
        total_bytes = 0
        if code_only:
            kept_files, pruned_files, total_bytes = _prune_non_code_files(
                target_dir,
                max_file_bytes=max_file_bytes,
            )
        else:
            for f in target_dir.rglob("*"):
                if f.is_file():
                    kept_files += 1
                    total_bytes += f.stat().st_size

        snapshot_meta = {
            "repo_url": repo_url,
            "repo_name": repo_name,
            "locked_commit_sha": locked_sha,
            "code_only": code_only,
            "kept_files": kept_files,
            "pruned_files": pruned_files,
            "total_size_kb": round(total_bytes / 1024.0, 2),
            "source_priority": 2,
            "captured_at": datetime.now(UTC).isoformat(),
        }
        (target_dir / "snapshot_meta.json").write_text(
            json.dumps(snapshot_meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return target_dir
