"""Isolated experiment workspaces, CPU/memory/disk guardrails, and safe cleanup iron rule."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import psutil

from ai_arch_kb.config import apply_cpu_thread_guardrails
from ai_arch_kb.schemas import CleanupReport, ResourceSnapshot

_TEMP_DIR_NAMES = {"tmp", "temp", "__pycache__", ".pytest_cache", "cache", "artifacts_tmp"}
_TEMP_SUFFIXES = {".tmp", ".bak", ".log", ".pyc"}


def _is_link_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    try:
        return bool(os.path.isjunction(path))
    except AttributeError:
        return False


def _remove_link_only(path: Path) -> None:
    """Remove ONLY the symlink or Windows directory junction without touching target contents."""
    if not _is_link_or_junction(path):
        raise ValueError(f"Refusing link-only removal on non-link path: {path}")
    if path.is_dir():
        os.rmdir(path)
    else:
        path.unlink()


class WorkspaceManager:
    """Manages mutable experiment workspaces and external-store junctions safely."""

    def __init__(
        self,
        workspace_root: Path,
        external_store_root: Path,
        max_threads: int = 4,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.external_store_root = external_store_root.resolve()
        self.max_threads = max_threads
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.external_store_root.mkdir(parents=True, exist_ok=True)

    def _exp_dir(self, exp_id: str) -> Path:
        if "/" in exp_id or "\\" in exp_id or ".." in exp_id:
            raise ValueError(f"Invalid experiment id: {exp_id}")
        return self.workspace_root / exp_id

    def create_experiment(self, exp_id: str) -> Path:
        apply_cpu_thread_guardrails(self.max_threads)
        exp_dir = self._exp_dir(exp_id)
        exp_dir.mkdir(parents=True, exist_ok=True)
        summary_path = exp_dir / "summary.md"
        if not summary_path.exists():
            summary_path.write_text(
                f"# Experiment: {exp_id}\n\n"
                "## Hypothesis\n\n"
                "## Scale Boundary (CPU-only)\n\n"
                "## Findings\n",
                encoding="utf-8",
            )
        return exp_dir

    def link_external_dir(self, exp_id: str, external_target: Path, link_name: str) -> Path:
        """Create a Windows directory junction (or POSIX symlink) into the experiment workspace."""
        exp_dir = self._exp_dir(exp_id)
        exp_dir.mkdir(parents=True, exist_ok=True)
        resolved_target = external_target.resolve()
        if not resolved_target.exists() or not resolved_target.is_dir():
            raise FileNotFoundError(f"External target directory not found: {resolved_target}")

        link_path = exp_dir / link_name
        if link_path.exists() or _is_link_or_junction(link_path):
            _remove_link_only(link_path)

        if os.name == "nt":
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link_path), str(resolved_target)],
                check=True,
                capture_output=True,
                text=True,
            )
        else:
            os.symlink(resolved_target, link_path, target_is_directory=True)
        return link_path

    def log_resource_snapshot(self, exp_id: str) -> ResourceSnapshot:
        """Record CPU thread limit, current process RSS memory, and disk free space."""
        apply_cpu_thread_guardrails(self.max_threads)
        exp_dir = self._exp_dir(exp_id)
        exp_dir.mkdir(parents=True, exist_ok=True)

        proc = psutil.Process(os.getpid())
        rss_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

        disk_free_gb: dict[str, float] = {}
        for part in psutil.disk_partitions(all=False):
            try:
                usage = psutil.disk_usage(part.mountpoint)
                disk_free_gb[part.device] = round(usage.free / (1024**3), 2)
            except OSError:
                continue

        snapshot = ResourceSnapshot(
            exp_id=exp_id,
            cpu_thread_limit=self.max_threads,
            rss_mb=rss_mb,
            disk_free_gb=disk_free_gb,
        )
        log_path = exp_dir / "resource_log.jsonl"
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(snapshot.model_dump_json() + "\n")
        return snapshot

    def cleanup_experiment(self, exp_id: str) -> CleanupReport:
        """
        Cleanup Iron Rule:
        - Remove directory junctions / symlinks ONLY (never delete target files in external_store).
        - Remove temporary directories and scratch files.
        - Preserve summary.md and clean experiment source files.
        """
        exp_dir = self._exp_dir(exp_id)
        if not exp_dir.exists():
            raise FileNotFoundError(f"Experiment workspace not found: {exp_dir}")

        removed_links = 0
        removed_temp_paths = 0

        for child in list(exp_dir.iterdir()):
            if _is_link_or_junction(child):
                _remove_link_only(child)
                removed_links += 1
            elif child.is_dir() and child.name.lower() in _TEMP_DIR_NAMES:
                shutil.rmtree(child)
                removed_temp_paths += 1
            elif child.is_file() and child.suffix.lower() in _TEMP_SUFFIXES:
                child.unlink()
                removed_temp_paths += 1

        preserved = sorted(p.name for p in exp_dir.iterdir())
        report = CleanupReport(
            exp_id=exp_id,
            removed_links=removed_links,
            removed_temp_paths=removed_temp_paths,
            preserved_files=preserved,
        )
        (exp_dir / "cleanup_report.json").write_text(
            json.dumps(report.model_dump(), indent=2),
            encoding="utf-8",
        )
        return report
