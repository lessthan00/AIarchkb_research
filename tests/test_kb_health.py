"""TDD tests for KB health checkup, boilerplate snapshot cleanup, and priority progress funnel."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ai_arch_kb.cli import app as cli_app
from ai_arch_kb.config import SystemConfig
from ai_arch_kb.desktop.controller import DesktopController
from ai_arch_kb.health import is_boilerplate_snapshot
from ai_arch_kb.schemas import ClaimRecord


def _seed_snapshot(
    snapshots_dir: Path,
    name: str,
    repo_url: str,
    filename: str = "main.py",
) -> Path:
    d = snapshots_dir / name
    d.mkdir(parents=True, exist_ok=True)
    (d / filename).write_text("print('hello')\n" * 20, encoding="utf-8")
    (d / "snapshot_meta.json").write_text(
        json.dumps(
            {
                "repo_name": name,
                "repo_url": repo_url,
                "locked_commit_sha": "deadbeef",
                "code_only": True,
                "kept_files": 1,
                "pruned_files": 0,
                "total_size_kb": 1.5,
            }
        ),
        encoding="utf-8",
    )
    return d


def test_is_boilerplate_snapshot_detection(temp_runtime: Path) -> None:
    snaps = temp_runtime / "readonly_chassis" / "github_snapshots"
    latexml = _seed_snapshot(snaps, "LaTeXML", "https://github.com/brucemiller/LaTeXML")
    feedback = _seed_snapshot(snaps, "html_feedback", "https://github.com/arXiv/html_feedback")
    custom_named = _seed_snapshot(snaps, "some_mirror", "https://github.com/dginev/ar5iv")
    real_repo = _seed_snapshot(
        snaps, "flash-attention", "https://github.com/Dao-AILab/flash-attention"
    )

    assert is_boilerplate_snapshot(latexml)[0] is True
    assert is_boilerplate_snapshot(feedback)[0] is True
    assert is_boilerplate_snapshot(custom_named)[0] is True
    assert is_boilerplate_snapshot(real_repo)[0] is False


def test_kb_health_empty_state(
    temp_runtime: Path,
    temp_external_store: Path,
) -> None:
    cfg = SystemConfig(
        runtime_root=temp_runtime,
        external_store_root=temp_external_store,
        max_cpu_threads=4,
    )
    ctrl = DesktopController(cfg)
    ctrl.initialize_system()

    report = ctrl.run_health_check()
    assert report.total_imported == 0
    assert report.total_indexed_claims == 0
    assert report.boilerplate_snapshots == []
    assert report.funnel_by_priority == []
    assert report.next_action_papers == []


def test_kb_health_funnel_and_boilerplate_cleanup(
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

    # Seed 3 papers across P1 and P2
    ctrl.ingest_local_html("2502.00001", html_file)  # P1: full pipeline + pulled repo
    ctrl.ingest_local_html(
        "2502.00002", html_file
    )  # P1: imported only, unpulled repo + boilerplate
    ctrl.ingest_local_html("2502.00003", html_file)  # P2: translated + extracted (not indexed)

    with ctrl.permissions.writable_scope("seed priorities and github urls"):
        # Paper 1 (P1): real repo flash-attention + historical LaTeXML boilerplate URL
        m1_p = cfg.sources_dir / "2502.00001" / "meta.json"
        m1 = json.loads(m1_p.read_text(encoding="utf-8"))
        m1["source_priority"] = 1
        m1["github_urls"] = [
            "https://github.com/Dao-AILab/flash-attention",
            "https://github.com/brucemiller/LaTeXML",
        ]
        m1_p.write_text(json.dumps(m1), encoding="utf-8")

        # Paper 2 (P1): real unpulled repo
        m2_p = cfg.sources_dir / "2502.00002" / "meta.json"
        m2 = json.loads(m2_p.read_text(encoding="utf-8"))
        m2["source_priority"] = 1
        m2["github_urls"] = ["https://github.com/deepseek-ai/DeepSeek-V3"]
        m2_p.write_text(json.dumps(m2), encoding="utf-8")

        # Paper 3 (P2): no repo
        m3_p = cfg.sources_dir / "2502.00003" / "meta.json"
        m3 = json.loads(m3_p.read_text(encoding="utf-8"))
        m3["source_priority"] = 2
        m3["github_urls"] = []
        m3_p.write_text(json.dumps(m3), encoding="utf-8")

        # Seed snapshots: 1 real + 2 boilerplate
        _seed_snapshot(
            cfg.github_snapshots_dir,
            "flash-attention",
            "https://github.com/Dao-AILab/flash-attention",
        )
        _seed_snapshot(
            cfg.github_snapshots_dir,
            "LaTeXML",
            "https://github.com/brucemiller/LaTeXML",
        )
        _seed_snapshot(
            cfg.github_snapshots_dir,
            "html_feedback",
            "https://github.com/arXiv/html_feedback",
        )

    # Translations
    ctrl.summary_cache.set("2502.00001", "中文简介 1")
    ctrl.summary_cache.set("2502.00003", "中文简介 3")

    # Claims: Paper 1 approved & indexed; Paper 3 pending in review queue only
    c1 = ClaimRecord(
        claim_id="c-p1",
        paper_id="2502.00001",
        claim_type="result",
        mechanism="MLA compresses KV cache",
        result="93.3% KV cache reduction",
        source_anchor="sec-intro",
        scale_boundary="7B",
        source_priority=1,
    )
    c3 = ClaimRecord(
        claim_id="c-p3",
        paper_id="2502.00003",
        claim_type="result",
        mechanism="MLA compresses KV cache",
        result="93.3% KV cache reduction",
        source_anchor="sec-intro",
        scale_boundary="7B",
        source_priority=2,
    )
    ctrl.validate_and_enqueue_claim("2502.00001", c1)
    ctrl.approve_claim("c-p1")
    ctrl.validate_and_enqueue_claim("2502.00003", c3)

    # Chassis should be locked before health check
    assert ctrl.permissions.is_writable() is False

    report = ctrl.run_health_check()
    assert report.total_imported == 3
    assert report.total_translated == 2
    assert report.total_extracted == 2
    assert report.total_indexed_papers == 1
    assert report.total_indexed_claims == 1
    assert report.total_papers_with_repo == 2
    assert report.total_papers_code_pulled == 1

    assert {b.repo_name for b in report.boilerplate_snapshots} == {"LaTeXML", "html_feedback"}
    assert report.papers_with_boilerplate_meta_urls == ["2502.00001"]
    assert report.next_action_papers == ["2502.00002"]

    by_prio = {row.priority: row for row in report.funnel_by_priority}
    assert by_prio[1].imported == 2
    assert by_prio[1].translated == 1
    assert by_prio[1].extracted == 1
    assert by_prio[1].indexed == 1
    assert by_prio[1].code_with_repo == 2
    assert by_prio[1].code_pulled == 1

    assert by_prio[2].imported == 1
    assert by_prio[2].translated == 1
    assert by_prio[2].extracted == 1
    assert by_prio[2].indexed == 0
    assert by_prio[2].code_with_repo == 0
    assert by_prio[2].code_pulled == 0

    # One-click boilerplate cleanup works while chassis starts locked and re-locks afterward
    cleanup = ctrl.clean_boilerplate_snapshots()
    assert ctrl.permissions.is_writable() is False
    assert set(cleanup.removed_snapshots) == {"LaTeXML", "html_feedback"}
    assert cleanup.freed_kb > 0.0
    assert cleanup.cleaned_meta_papers == ["2502.00001"]

    # Real snapshot preserved; boilerplate removed; meta.json cleaned
    assert (cfg.github_snapshots_dir / "flash-attention").exists()
    assert not (cfg.github_snapshots_dir / "LaTeXML").exists()
    assert not (cfg.github_snapshots_dir / "html_feedback").exists()
    cleaned_meta = json.loads((cfg.sources_dir / "2502.00001" / "meta.json").read_text("utf-8"))
    assert cleaned_meta["github_urls"] == ["https://github.com/Dao-AILab/flash-attention"]

    # Idempotent second cleanup
    cleanup2 = ctrl.clean_boilerplate_snapshots()
    assert cleanup2.removed_snapshots == []
    assert cleanup2.cleaned_meta_papers == []


def test_cli_health_and_clean_boilerplate(
    temp_runtime: Path,
    temp_external_store: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AI_ARCH_KB_ROOT", str(temp_runtime))
    monkeypatch.setenv("AI_ARCH_KB_EXTERNAL_STORE", str(temp_external_store))

    runner = CliRunner()
    init_res = runner.invoke(cli_app, ["init"])
    assert init_res.exit_code == 0, init_res.output

    snaps = temp_runtime / "readonly_chassis" / "github_snapshots"
    _seed_snapshot(snaps, "LaTeXML", "https://github.com/brucemiller/LaTeXML")
    _seed_snapshot(snaps, "real-model", "https://github.com/example/real-model")

    res = runner.invoke(cli_app, ["health"])
    assert res.exit_code == 0, res.output
    assert "LaTeXML" in res.output

    clean_res = runner.invoke(cli_app, ["health", "--clean-boilerplate"])
    assert clean_res.exit_code == 0, clean_res.output
    assert not (snaps / "LaTeXML").exists()
    assert (snaps / "real-model").exists()
