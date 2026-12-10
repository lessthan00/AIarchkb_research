"""TDD tests for force re-fetching and safely deleting archived papers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from ai_arch_kb.cli import app as cli_app
from ai_arch_kb.config import SystemConfig
from ai_arch_kb.desktop.controller import DesktopController
from ai_arch_kb.schemas import ClaimRecord


def test_delete_paper_removes_bundle_reviews_summary_and_relocks(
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
    ctrl.ingest_local_html("2608.13702", html_file)
    ctrl.ingest_local_html("2502.00001", html_file)
    ctrl.summary_cache.set("2608.13702", "中文简介")
    ctrl.mark_paper_format_reviewed("2608.13702", note="ok")

    claim = ClaimRecord(
        claim_id="c-del-1",
        paper_id="2608.13702",
        claim_type="result",
        mechanism="MLA compresses KV cache",
        result="93.3% KV cache reduction",
        source_anchor="sec-intro",
        scale_boundary="7B",
    )
    ctrl.validate_and_enqueue_claim("2608.13702", claim)
    assert len(ctrl.list_review_queue()) == 1
    assert ctrl.permissions.is_writable() is False

    deleted = ctrl.delete_paper("2608.13702")
    assert deleted is True
    assert ctrl.permissions.is_writable() is False
    assert not (cfg.sources_dir / "2608.13702").exists()
    assert (cfg.sources_dir / "2502.00001").exists()
    assert ctrl.summary_cache.get("2608.13702") == ""
    assert ctrl.list_review_queue() == []

    # Deleting nonexistent paper returns False; path traversal raises ValueError
    assert ctrl.delete_paper("nonexistent") is False
    with pytest.raises(ValueError, match="Invalid paper_id"):
        ctrl.delete_paper("../escape")


def test_refetch_paper_bypasses_cache_with_force_true(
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
    ctrl.ingest_local_html("2608.13702", html_file)

    with patch("ai_arch_kb.desktop.controller.fetch_arxiv_html_paper") as mock_fetch:
        mock_fetch.return_value = (
            cfg.sources_dir / "2608.13702",
            ctrl.reparse_paper("2608.13702"),
        )
        ctrl.refetch_paper("2608.13702")
        assert mock_fetch.call_count == 1
        assert mock_fetch.call_args.kwargs["force"] is True
        assert mock_fetch.call_args.kwargs["arxiv_id"] == "2608.13702"


def test_cli_delete_paper_command(
    temp_runtime: Path,
    temp_external_store: Path,
    sample_html: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AI_ARCH_KB_ROOT", str(temp_runtime))
    monkeypatch.setenv("AI_ARCH_KB_EXTERNAL_STORE", str(temp_external_store))

    cfg = SystemConfig(
        runtime_root=temp_runtime,
        external_store_root=temp_external_store,
        max_cpu_threads=4,
    )
    ctrl = DesktopController(cfg)
    ctrl.initialize_system()
    html_file = temp_runtime / "p.html"
    html_file.write_text(sample_html, encoding="utf-8")
    ctrl.ingest_local_html("2608.13702", html_file)

    runner = CliRunner()
    res = runner.invoke(cli_app, ["delete-paper", "2608.13702"])
    assert res.exit_code == 0, res.output
    assert not (cfg.sources_dir / "2608.13702").exists()
