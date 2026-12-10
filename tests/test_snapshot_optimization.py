"""TDD tests for optimized GitHub code snapshotter (non-interactive, timeout, cleanup, parallel)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from ai_arch_kb.config import SystemConfig
from ai_arch_kb.desktop.controller import DesktopController
from ai_arch_kb.ingest.arxiv_fetcher import snapshot_github_repo
from ai_arch_kb.permissions import PermissionController


def test_snapshot_github_repo_sets_non_interactive_env_no_tags_and_cleans_on_timeout(
    temp_runtime: Path,
) -> None:
    chassis = temp_runtime / "readonly_chassis"
    snaps = chassis / "github_snapshots"
    perm = PermissionController(chassis)
    perm.lock()

    seen_calls: list[tuple[list[str], dict[str, str], float | None]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> Any:
        seen_calls.append((list(cmd), dict(kwargs.get("env", {})), kwargs.get("timeout")))
        # Simulate git creating partial folder before timing out
        target = Path(cmd[-1])
        target.mkdir(parents=True, exist_ok=True)
        (target / "partial.py").write_text("x=1", encoding="utf-8")
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=5)

    with (
        patch("ai_arch_kb.ingest.arxiv_fetcher.subprocess.run", side_effect=_fake_run),
        pytest.raises(RuntimeError, match="timed out"),
    ):
        snapshot_github_repo(
            repo_url="https://github.com/example/slow-repo",
            snapshots_dir=snaps,
            permission_controller=perm,
            timeout_sec=5.0,
        )

    assert len(seen_calls) == 1
    cmd, env, timeout = seen_calls[0]
    assert "--no-tags" in cmd
    assert env.get("GIT_TERMINAL_PROMPT") == "0"
    assert env.get("GCM_INTERACTIVE") == "never"
    assert timeout == 5.0
    # Partial directory must be cleaned up so it does not masquerade as a valid snapshot
    assert not (snaps / "slow-repo").exists()
    # Chassis must be re-locked
    assert perm.is_writable() is False


def test_snapshot_all_paper_repos_prioritizes_p1_retries_corrupt_and_reports_progress(
    temp_runtime: Path,
    temp_external_store: Path,
    sample_html: str,
) -> None:
    cfg = SystemConfig(
        runtime_root=temp_runtime,
        external_store_root=temp_external_store,
        max_cpu_threads=4,
    )
    ctrl = DesktopController(cfg)
    ctrl.initialize_system()

    html_file = temp_runtime / "p.html"
    html_file.write_text(sample_html, encoding="utf-8")
    ctrl.ingest_local_html("2502.00001", html_file)  # P2
    ctrl.ingest_local_html("2502.00002", html_file)  # P1

    with ctrl.permissions.writable_scope("seed repos", target_paths=[cfg.sources_dir]):
        m1 = cfg.sources_dir / "2502.00001" / "meta.json"
        d1 = json.loads(m1.read_text(encoding="utf-8"))
        d1["source_priority"] = 2
        d1["github_urls"] = ["https://github.com/org/p2-repo"]
        m1.write_text(json.dumps(d1), encoding="utf-8")

        m2 = cfg.sources_dir / "2502.00002" / "meta.json"
        d2 = json.loads(m2.read_text(encoding="utf-8"))
        d2["source_priority"] = 1
        d2["github_urls"] = [
            "https://github.com/org/p1-repo",
            "https://github.com/org/broken-repo",
        ]
        m2.write_text(json.dumps(d2), encoding="utf-8")

        # Seed a corrupt partial directory (no snapshot_meta.json) -> should NOT be skipped!
        (cfg.github_snapshots_dir / "p1-repo").mkdir(parents=True, exist_ok=True)

    called_order: list[str] = []
    progress_events: list[tuple[int, int, str]] = []

    def _fake_snapshot(url: str, commit_sha: str | None = None, code_only: bool = True) -> Path:
        rname = url.rstrip("/").split("/")[-1]
        called_order.append(rname)
        if rname == "broken-repo":
            raise RuntimeError("404 repo not found")
        d = cfg.github_snapshots_dir / rname
        d.mkdir(parents=True, exist_ok=True)
        (d / "snapshot_meta.json").write_text(
            json.dumps({"repo_name": rname, "repo_url": url}),
            encoding="utf-8",
        )
        return d

    with patch.object(ctrl, "snapshot_repo", side_effect=_fake_snapshot):
        res = ctrl.snapshot_all_paper_repos(
            code_only=True,
            max_workers=1,
            progress_cb=lambda done, total, name: progress_events.append((done, total, name)),
        )

    # P1 repos attempted before P2 repos (alphabetical within P1); corrupt p1-repo was NOT skipped
    assert called_order == ["broken-repo", "p1-repo", "p2-repo"]
    assert set(res["succeeded"]) == {"p1-repo", "p2-repo"}
    assert "https://github.com/org/broken-repo" in res["failed"]
    assert res["skipped"] == []
    assert len(progress_events) == 3
    assert progress_events[-1][0] == 3
    assert progress_events[-1][1] == 3
