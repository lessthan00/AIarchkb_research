"""Lightweight keyword and class/def symbol search over locked GitHub code snapshots."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

from ai_arch_kb.schemas import CodeSearchHit

_CLASS_DEF_RE = re.compile(r"^\s*(?:class|struct)\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_FUNC_DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_SKIP_DIRS: frozenset[str] = frozenset({".git", "__pycache__", "node_modules", ".venv", "venv"})

_LANG_BY_EXT: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".cu": "cpp",
    ".cuh": "cpp",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".hpp": "cpp",
    ".c": "c",
    ".h": "c",
    ".rs": "rust",
    ".go": "go",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "jsx",
    ".sh": "bash",
    ".ps1": "powershell",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".json": "json",
    ".md": "markdown",
}


def _build_snippet(lines: list[str], line_idx: int, context_lines: int) -> str:
    start = max(0, line_idx - context_lines)
    end = min(len(lines), line_idx + context_lines + 1)
    width = len(str(end))
    out: list[str] = []
    for i in range(start, end):
        marker = ">" if i == line_idx else " "
        out.append(f"{marker} {i + 1:>{width}}: {lines[i]}")
    return "\n".join(out)


def _iter_repo_dirs(snapshots_dir: Path, repo_name: str | None) -> list[Path]:
    if not snapshots_dir.exists() or not snapshots_dir.is_dir():
        return []
    if repo_name is not None and repo_name.strip():
        clean_repo = repo_name.strip()
        if "/" in clean_repo or "\\" in clean_repo or ".." in clean_repo:
            raise ValueError(f"Invalid repo_name: {repo_name}")
        target = snapshots_dir / clean_repo
        if target.exists() and target.is_dir():
            return [target]
        return []
    return sorted((p for p in snapshots_dir.iterdir() if p.is_dir()), key=lambda p: p.name.lower())


def search_code_snapshots(
    snapshots_dir: Path,
    query: str,
    repo_name: str | None = None,
    mode: Literal["keyword", "symbol", "class", "def"] = "keyword",
    extensions: tuple[str, ...] | None = None,
    context_lines: int = 3,
    limit: int = 30,
) -> list[CodeSearchHit]:
    """Search locked read-only code snapshots by keyword or class/def symbol definition."""
    needle = query.strip()
    if not needle:
        raise ValueError("Search query must not be empty.")
    needle_low = needle.lower()
    wildcard = needle == "*"
    ext_filter = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in (extensions or ())}
    max_hits = max(1, limit)
    ctx = max(0, context_lines)

    hits: list[CodeSearchHit] = []
    for repo_dir in _iter_repo_dirs(snapshots_dir, repo_name):
        rname = repo_dir.name
        file_paths: list[Path] = []
        for current, dirs, files in os.walk(repo_dir):
            dirs[:] = sorted(d for d in dirs if d.lower() not in _SKIP_DIRS)
            cur_p = Path(current)
            for fname in sorted(files):
                if fname == "snapshot_meta.json" and cur_p == repo_dir:
                    continue
                fpath = cur_p / fname
                if ext_filter and fpath.suffix.lower() not in ext_filter:
                    continue
                file_paths.append(fpath)

        for fpath in file_paths:
            try:
                raw_bytes = fpath.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw_bytes[:4096]:
                continue
            try:
                text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                continue

            rel_path = fpath.relative_to(repo_dir).as_posix()
            lines = text.splitlines()
            for idx, line in enumerate(lines):
                matched = False
                sym_kind: Literal["keyword", "class", "def"] = "keyword"
                sym_name = ""

                if mode == "keyword":
                    if wildcard or needle_low in line.lower():
                        matched = True
                        cls_m = _CLASS_DEF_RE.match(line)
                        def_m = _FUNC_DEF_RE.match(line)
                        if cls_m:
                            sym_kind = "class"
                            sym_name = cls_m.group(1)
                        elif def_m:
                            sym_kind = "def"
                            sym_name = def_m.group(1)
                else:
                    if mode in ("class", "symbol"):
                        cls_m = _CLASS_DEF_RE.match(line)
                        if cls_m and (wildcard or needle_low in cls_m.group(1).lower()):
                            matched = True
                            sym_kind = "class"
                            sym_name = cls_m.group(1)
                    if not matched and mode in ("def", "symbol"):
                        def_m = _FUNC_DEF_RE.match(line)
                        if def_m and (wildcard or needle_low in def_m.group(1).lower()):
                            matched = True
                            sym_kind = "def"
                            sym_name = def_m.group(1)

                if matched:
                    hits.append(
                        CodeSearchHit(
                            repo_name=rname,
                            rel_path=rel_path,
                            line_number=idx + 1,
                            match_line=line.strip(),
                            snippet=_build_snippet(lines, idx, ctx),
                            symbol_kind=sym_kind,
                            symbol_name=sym_name,
                        )
                    )
                    if len(hits) >= max_hits:
                        return hits
    return hits


def format_code_reference_markdown(hit: CodeSearchHit) -> str:
    """Format a CodeSearchHit into a clean Markdown reference block for PLAN.md or clipboard."""
    ext = Path(hit.rel_path).suffix.lower()
    lang = _LANG_BY_EXT.get(ext, "")
    sym_badge = f" (`{hit.symbol_kind} {hit.symbol_name}`)" if hit.symbol_name else ""
    header = f"### `{hit.repo_name}/{hit.rel_path}#L{hit.line_number}`{sym_badge}"
    return f"{header}\n\n```{lang}\n{hit.snippet}\n```\n"
