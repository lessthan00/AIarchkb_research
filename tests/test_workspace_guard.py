"""Tests for isolated experiment workspaces, resource guardrails, and safe cleanup iron rule."""

from __future__ import annotations

from pathlib import Path

from ai_arch_kb.workspace.manager import WorkspaceManager


def test_workspace_guardrails_and_safe_cleanup_preserves_external_store(
    temp_runtime: Path,
    temp_external_store: Path,
) -> None:
    # Seed real external dataset file
    real_dataset_dir = temp_external_store / "data_root" / "toy_corpus"
    real_dataset_dir.mkdir(parents=True, exist_ok=True)
    real_data_file = real_dataset_dir / "train.txt"
    real_data_file.write_text("precious external dataset", encoding="utf-8")

    manager = WorkspaceManager(
        workspace_root=temp_runtime / "workspace",
        external_store_root=temp_external_store,
        max_threads=4,
    )

    exp_dir = manager.create_experiment("exp_mla_toy")
    assert exp_dir.exists()
    assert (exp_dir / "summary.md").exists()

    # Link external dataset into experiment workspace (directory junction on Windows)
    link_path = manager.link_external_dir("exp_mla_toy", real_dataset_dir, "data_link")
    assert link_path.exists()
    assert (link_path / "train.txt").read_text(encoding="utf-8") == "precious external dataset"

    # Create temporary artifacts and a keeper script
    tmp_dir = exp_dir / "tmp"
    tmp_dir.mkdir(exist_ok=True)
    (tmp_dir / "scratch.log").write_text("temp output", encoding="utf-8")
    (exp_dir / "exp_clean_code.py").write_text("print('keep me')\n", encoding="utf-8")

    # Record resource snapshot (memory + disk)
    snapshot = manager.log_resource_snapshot("exp_mla_toy")
    assert snapshot.cpu_thread_limit == 4
    assert snapshot.rss_mb > 0
    assert len(snapshot.disk_free_gb) >= 1

    # Execute cleanup iron rule
    report = manager.cleanup_experiment("exp_mla_toy")
    assert report.removed_links >= 1
    assert not link_path.exists()
    assert not tmp_dir.exists()
    # Keeper files survive
    assert (exp_dir / "summary.md").exists()
    assert (exp_dir / "exp_clean_code.py").exists()
    # CRITICAL IRON RULE: external store real files MUST be untouched!
    assert real_data_file.exists()
    assert real_data_file.read_text(encoding="utf-8") == "precious external dataset"
