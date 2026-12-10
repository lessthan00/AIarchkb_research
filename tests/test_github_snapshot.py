"""Tests for --depth 1 code-only GitHub repository snapshotting and pruning."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from ai_arch_kb.config import SystemConfig
from ai_arch_kb.desktop.controller import DesktopController
from ai_arch_kb.ingest.arxiv_fetcher import snapshot_github_repo
from ai_arch_kb.permissions import PermissionController


def _create_sample_git_repo(repo_dir: Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )

    # Code files that MUST be kept
    (repo_dir / "src").mkdir(exist_ok=True)
    (repo_dir / "src" / "mla.py").write_text("def mla():\n    return 42\n", encoding="utf-8")
    (repo_dir / "src" / "kernel.cu").write_text("__global__ void k() {}\n", encoding="utf-8")
    (repo_dir / "README.md").write_text("# Sample Repo\n", encoding="utf-8")

    # Non-code / binary / large / dependency files that MUST be pruned
    (repo_dir / "weights.safetensors").write_bytes(b"\x00\x01\x02\x03" * 100)
    (repo_dir / "model.pt").write_bytes(b"PK\x03\x04" * 100)
    (repo_dir / "diagram.png").write_bytes(b"\x89PNG\r\n\x1a\n" * 50)
    (repo_dir / "huge_vocab.json").write_text("x" * (600 * 1024), encoding="utf-8")
    nm = repo_dir / "node_modules" / "pkg"
    nm.mkdir(parents=True, exist_ok=True)
    (nm / "index.js").write_text("module.exports = 1;\n", encoding="utf-8")

    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "initial commit"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return sha


def test_snapshot_github_repo_depth1_keeps_only_code_and_relocks(
    tmp_path: Path,
    temp_runtime: Path,
) -> None:
    origin_repo = tmp_path / "origin_mla_repo"
    expected_sha = _create_sample_git_repo(origin_repo)

    perm = PermissionController(temp_runtime / "readonly_chassis")
    snapshots_dir = temp_runtime / "readonly_chassis" / "github_snapshots"

    snap_dir = snapshot_github_repo(
        repo_url=str(origin_repo),
        snapshots_dir=snapshots_dir,
        permission_controller=perm,
        name="origin_mla_repo",
        code_only=True,
    )

    assert perm.is_writable() is False
    assert (snap_dir / "src" / "mla.py").exists()
    assert (snap_dir / "src" / "kernel.cu").exists()
    assert (snap_dir / "README.md").exists()

    # Binaries, oversized JSON, node_modules, and .git history must be pruned
    assert not (snap_dir / "weights.safetensors").exists()
    assert not (snap_dir / "model.pt").exists()
    assert not (snap_dir / "diagram.png").exists()
    assert not (snap_dir / "huge_vocab.json").exists()
    assert not (snap_dir / "node_modules").exists()
    assert not (snap_dir / ".git").exists()

    meta = json.loads((snap_dir / "snapshot_meta.json").read_text(encoding="utf-8"))
    assert meta["locked_commit_sha"] == expected_sha
    assert meta["code_only"] is True
    assert meta["kept_files"] == 3
    assert meta["pruned_files"] >= 5


def test_desktop_controller_lists_code_only_github_snapshots(
    tmp_path: Path,
    temp_runtime: Path,
    temp_external_store: Path,
) -> None:
    origin_repo = tmp_path / "toy_arch_repo"
    _create_sample_git_repo(origin_repo)

    cfg = SystemConfig(
        runtime_root=temp_runtime,
        external_store_root=temp_external_store,
        max_cpu_threads=4,
    )
    ctrl = DesktopController(cfg)
    ctrl.initialize_system()

    ctrl.snapshot_repo(str(origin_repo))
    snaps = ctrl.list_github_snapshots()
    assert len(snaps) == 1
    assert snaps[0]["repo_name"] == "toy_arch_repo"
    assert snaps[0]["code_only"] is True
    assert snaps[0]["kept_files"] == 3

    # Batch snapshot from archived paper meta.json skips existing & clones new repos
    origin_repo2 = tmp_path / "second_arch_repo"
    _create_sample_git_repo(origin_repo2)
    bundle = ctrl.config.sources_dir / "2502.00099"
    with ctrl.permissions.writable_scope("seed meta"):
        bundle.mkdir(parents=True, exist_ok=True)
        (bundle / "meta.json").write_text(
            json.dumps(
                {
                    "paper_id": "2502.00099",
                    "title": "Test",
                    "github_urls": [str(origin_repo), str(origin_repo2)],
                }
            ),
            encoding="utf-8",
        )
    batch_res = ctrl.snapshot_all_paper_repos(code_only=True)
    assert batch_res["total"] == 2
    assert batch_res["skipped"] == ["toy_arch_repo"]
    assert batch_res["succeeded"] == ["second_arch_repo"]
    assert batch_res["failed"] == {}
