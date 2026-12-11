"""TDD tests for the Antigravity <-> ai-arch-kb 4-stage research CLI JSON contracts & Skill."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from ai_arch_kb.cli import app
from ai_arch_kb.config import SystemConfig
from ai_arch_kb.ingest.arxiv_fetcher import save_source_bundle
from ai_arch_kb.permissions import PermissionController
from ai_arch_kb.schemas import ChallengeReport, ClaimRecord
from ai_arch_kb.store.lancedb_store import KnowledgeStore

runner = CliRunner()
REPO_SKILL_PATH = (
    Path(__file__).resolve().parents[1] / "skills" / "ai-arch-kb-research" / "SKILL.md"
)
GLOBAL_SKILL_PATH = Path.home() / ".agents" / "skills" / "ai-arch-kb-research" / "SKILL.md"


def _seed_research_env(
    temp_runtime: Path,
    temp_external_store: Path,
    sample_html: str,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[SystemConfig, PermissionController]:
    monkeypatch.setattr("ai_arch_kb.config.load_dotenv_file", lambda *_a, **_kw: False)
    monkeypatch.setenv("AI_ARCH_KB_ROOT", str(temp_runtime))
    monkeypatch.setenv("DATA_ROOT", str(temp_external_store / "data_root"))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("TIER3_API_KEY", "test-t3-key")

    cfg = SystemConfig(runtime_root=temp_runtime, external_store_root=temp_external_store)
    perm = PermissionController(cfg.readonly_chassis)
    assert runner.invoke(app, ["init"]).exit_code == 0

    save_source_bundle(
        sources_dir=cfg.sources_dir,
        permission_controller=perm,
        paper_id="2502.00001",
        html=sample_html,
    )
    # Seed a tiny locked code snapshot for Stage-3 code search
    snap_repo = cfg.github_snapshots_dir / "flashmla_demo"
    with perm.writable_scope("seed code snapshot"):
        snap_repo.mkdir(parents=True, exist_ok=True)
        (snap_repo / "mla.py").write_text(
            "def compute_mla_latent_attention(q, kv_latent):\n    return q @ kv_latent\n",
            encoding="utf-8",
        )
        (snap_repo / "snapshot_meta.json").write_text(
            json.dumps({"repo_name": "flashmla_demo", "repo_url": "https://github.com/demo/mla"}),
            encoding="utf-8",
        )

    store = KnowledgeStore(db_dir=cfg.lancedb_dir, permission_controller=perm)
    claims = [
        ClaimRecord(
            claim_id="2502.00001-c1",
            paper_id="2502.00001",
            claim_type="mechanism",
            mechanism="Multi-Head Latent Attention projects KV states into a low-rank latent.",
            result="Compresses KV cache by 93.3% while preserving modeling quality.",
            source_anchor="sec-method",
            scale_boundary="7B model, 128K context, d_c=512.",
            source_priority=1,
            approved=True,
        ),
        ClaimRecord(
            claim_id="2502.00001-c2",
            paper_id="2502.00001",
            claim_type="result",
            mechanism="Low-rank KV projection reduces memory-bandwidth pressure during decoding.",
            result="Achieves 1.8x decoding throughput on 2T-token trained 7B model.",
            source_anchor="sec-results",
            scale_boundary="7B parameter model, 2T tokens.",
            source_priority=1,
            approved=True,
        ),
    ]
    with perm.writable_scope("seed claims"):
        store.upsert_claims(claims)
    assert perm.is_writable() is False
    return cfg, perm


def _parse_json_stdout(output: str) -> Any:
    """Strictly parse CLI --json output, rejecting any ANSI escapes or extra noise."""
    assert "\x1b[" not in output, f"Unexpected ANSI escape codes in JSON output: {output[:200]}"
    return json.loads(output)


# ---------------------------------------------------------------------------
# 1. Full 4-Stage Closed-Loop Integration Test (JSON Contracts + Lock Safety)
# ---------------------------------------------------------------------------


def test_agent_research_full_4stage_closed_loop_json_contracts(
    temp_runtime: Path,
    temp_external_store: Path,
    sample_html: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, perm = _seed_research_env(temp_runtime, temp_external_store, sample_html, monkeypatch)

    class _FakeTier3:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def __call__(self, _prompt: str) -> ChallengeReport:
            return ChallengeReport(
                feasibility="CPU toy microbenchmark feasible for projection overhead only.",
                conflicts=["7B bandwidth bottleneck differs from tiny CPU cache behavior."],
                counter_arguments=["Extra up-projection matmul may hurt short-seq latency."],
                small_scale_experiment_plan=["Compare MHA vs low-rank MLA at seq=128..1024."],
                cited_claim_ids=["2502.00001-c1"],
            )

    monkeypatch.setattr("ai_arch_kb.cli.DeepSeekChallengerClient", _FakeTier3)

    # Stage 1a: search --json
    r_search = runner.invoke(app, ["search", "Multi-Head Latent Attention", "--json"])
    assert r_search.exit_code == 0, r_search.output
    d_search = _parse_json_stdout(r_search.output)
    assert d_search["mode"] == "bm25"
    assert len(d_search["hits"]) >= 1
    first_cid = d_search["hits"][0]["claim"]["claim_id"]
    assert first_cid.startswith("2502.00001-c")

    # Stage 1b: matrix --save --json
    r_mat = runner.invoke(
        app,
        ["matrix", "Multi-Head Latent Attention", "--mode", "bm25", "--save", "--json"],
    )
    assert r_mat.exit_code == 0, r_mat.output
    d_mat = _parse_json_stdout(r_mat.output)
    assert d_mat["claim_count"] >= 1
    assert Path(d_mat["saved_path"]).exists()
    assert "2502.00001" in d_mat["markdown"]

    # Stage 1c: paper-info --json (drill down to original paper.md)
    r_info = runner.invoke(app, ["paper-info", "2502.00001", "--json"])
    assert r_info.exit_code == 0, r_info.output
    d_info = _parse_json_stdout(r_info.output)
    assert d_info["paper_id"] == "2502.00001"
    assert Path(d_info["paper_md_path"]).exists()
    assert len(d_info["claims"]) == 2

    # Stage 2: challenge --claim-ids --json (exact evidence from Stage 1)
    r_ch = runner.invoke(
        app,
        [
            "challenge",
            "Use low-rank MLA projection for CPU decoding",
            "--claim-ids",
            "2502.00001-c1,2502.00001-c2",
            "--json",
        ],
    )
    assert r_ch.exit_code == 0, r_ch.output
    d_ch = _parse_json_stdout(r_ch.output)
    assert Path(d_ch["markdown_path"]).exists()
    assert Path(d_ch["json_path"]).exists()
    assert len(d_ch["report"]["counter_arguments"]) >= 1

    # Stage 3a: exp-new --from-challenge --json
    r_exp = runner.invoke(
        app,
        ["exp-new", "exp_mla_check", "--from-challenge", d_ch["markdown_path"], "--json"],
    )
    assert r_exp.exit_code == 0, r_exp.output
    d_exp = _parse_json_stdout(r_exp.output)
    assert d_exp["exp_id"] == "exp_mla_check"
    plan_path = Path(d_exp["plan_path"])
    assert plan_path.exists()
    assert "反方质询" in plan_path.read_text(encoding="utf-8")
    init_summary = (Path(d_exp["exp_dir"]) / "summary.md").read_text(encoding="utf-8")
    assert "Use low-rank MLA projection for CPU decoding" in init_summary
    assert "CPU toy microbenchmark feasible" in init_summary

    # Stage 3b: search-code --append-exp --json
    r_code = runner.invoke(
        app,
        [
            "search-code",
            "compute_mla_latent_attention",
            "--mode",
            "def",
            "--append-exp",
            "exp_mla_check",
            "--json",
        ],
    )
    assert r_code.exit_code == 0, r_code.output
    d_code = _parse_json_stdout(r_code.output)
    assert len(d_code["hits"]) == 1
    assert d_code["hits"][0]["repo_name"] == "flashmla_demo"
    assert "## 代码对照引用" in plan_path.read_text(encoding="utf-8")

    # Stage 4a: exp-codegen --template --json
    r_gen = runner.invoke(
        app,
        ["exp-codegen", "exp_mla_check", "--template", "--script", "run.py", "--json"],
    )
    assert r_gen.exit_code == 0, r_gen.output
    d_gen = _parse_json_stdout(r_gen.output)
    assert Path(d_gen["script_path"]).exists()

    # Stage 4b: exp-run --auto-summarize --json (verify 4-thread guardrail, metrics.json & summary)
    r_run = runner.invoke(app, ["exp-run", "exp_mla_check", "run.py", "--auto-summarize", "--json"])
    assert r_run.exit_code == 0, r_run.output
    d_run = _parse_json_stdout(r_run.output)
    assert d_run["exit_code"] == 0
    assert d_run["timed_out"] is False
    assert d_run["cpu_thread_limit"] == 4
    assert Path(d_run["summary_path"]).exists()
    assert "### 实测记录" in Path(d_run["summary_path"]).read_text(encoding="utf-8")

    # Stage 4c: exp-summarize --json
    r_sum = runner.invoke(app, ["exp-summarize", "exp_mla_check", "--json"])
    assert r_sum.exit_code == 0, r_sum.output
    d_sum = _parse_json_stdout(r_sum.output)
    summary_path = Path(d_sum["summary_path"])
    assert summary_path.exists()
    assert "## Findings" in summary_path.read_text(encoding="utf-8")

    # Stage 4d: exp-clean --json
    r_clean = runner.invoke(app, ["exp-clean", "exp_mla_check", "--json"])
    assert r_clean.exit_code == 0, r_clean.output
    d_clean = _parse_json_stdout(r_clean.output)
    assert d_clean["exp_id"] == "exp_mla_check"

    # Security invariant: readonly_chassis remained LOCKED throughout the entire 4-stage loop!
    assert perm.is_writable() is False
    assert cfg.lancedb_dir.exists()


# ---------------------------------------------------------------------------
# 2. Negative & Security Boundary Tests
# ---------------------------------------------------------------------------


def test_agent_research_cli_negative_and_security_boundaries(
    temp_runtime: Path,
    temp_external_store: Path,
    sample_html: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, _perm = _seed_research_env(temp_runtime, temp_external_store, sample_html, monkeypatch)

    # 1. Path traversal exp_id must be rejected (not a CLI usage error exit_code=2)
    r_bad_exp = runner.invoke(app, ["exp-new", "../readonly_chassis", "--json"])
    assert r_bad_exp.exit_code == 1 or isinstance(r_bad_exp.exception, ValueError)

    # 2. Missing challenge report path must fail cleanly (exit_code=1, not usage error)
    r_bad_ch = runner.invoke(
        app,
        ["exp-new", "exp_missing_ch", "--from-challenge", str(temp_runtime / "nope.md")],
    )
    assert r_bad_ch.exit_code == 1

    # 3. Missing paper_id in paper-info fails cleanly
    r_bad_paper = runner.invoke(app, ["paper-info", "9999.99999", "--json"])
    assert r_bad_paper.exit_code == 1

    # 4. Hybrid search without OPENAI_API_KEY fails cleanly
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    r_no_emb = runner.invoke(app, ["search", "MLA", "--mode", "hybrid", "--json"])
    assert r_no_emb.exit_code == 1

    # 5. Challenge with non-existent claim_ids fails cleanly
    r_no_cids = runner.invoke(
        app,
        ["challenge", "test idea", "--claim-ids", "does-not-exist", "--json"],
    )
    assert r_no_cids.exit_code == 1

    # 6. exp-summarize before metrics.json exists fails cleanly
    assert runner.invoke(app, ["exp-new", "exp_empty"]).exit_code == 0
    r_no_metrics = runner.invoke(app, ["exp-summarize", "exp_empty", "--json"])
    assert r_no_metrics.exit_code == 1

    # 7. exp-run records non-zero exit_code and enforces OMP_NUM_THREADS=4 inside subprocess
    exp_dir = cfg.workspace_root / "exp_empty"
    (exp_dir / "check_env.py").write_text(
        "import os, sys\nassert os.environ.get('OMP_NUM_THREADS') == '4'\nsys.exit(2)\n",
        encoding="utf-8",
    )
    r_fail_run = runner.invoke(app, ["exp-run", "exp_empty", "check_env.py", "--json"])
    assert r_fail_run.exit_code == 0, r_fail_run.output
    d_fail = _parse_json_stdout(r_fail_run.output)
    assert d_fail["exit_code"] == 2
    assert d_fail["cpu_thread_limit"] == 4

    # 8. Corrupted challenge JSON report must fail cleanly (exit_code=1)
    bad_ch_md = temp_runtime / "corrupt_ch.md"
    bad_ch_md.write_text("# broken", encoding="utf-8")
    (temp_runtime / "corrupt_ch.json").write_text("{not-valid-json", encoding="utf-8")
    r_corrupt_ch = runner.invoke(
        app,
        ["exp-new", "exp_corrupt_ch", "--from-challenge", str(bad_ch_md), "--json"],
    )
    assert r_corrupt_ch.exit_code == 1

    # 9. exp-codegen --from-plan with empty PLAN.md must fail cleanly (exit_code=1)
    (exp_dir / "PLAN.md").write_text("   \n", encoding="utf-8")
    r_empty_plan = runner.invoke(
        app,
        ["exp-codegen", "exp_empty", "--from-plan", "--json"],
    )
    assert r_empty_plan.exit_code == 1

    # 10. exp-run timeout must record timed_out=True in --json output
    (exp_dir / "slow.py").write_text("import time\ntime.sleep(5)\n", encoding="utf-8")
    r_timeout = runner.invoke(
        app,
        ["exp-run", "exp_empty", "slow.py", "--timeout", "0.3", "--json"],
    )
    assert r_timeout.exit_code == 0, r_timeout.output
    d_timeout = _parse_json_stdout(r_timeout.output)
    assert d_timeout["timed_out"] is True
    assert d_timeout["cpu_thread_limit"] == 4

    # 11. exp-codegen --from-plan unexpected network/timeout errors must exit cleanly with code=1
    from ai_arch_kb.desktop.controller import DesktopController

    (exp_dir / "PLAN.md").write_text("# Plan\n- test step\n", encoding="utf-8")

    def _raise_timeout(*_a: Any, **_kw: Any) -> Path:
        raise TimeoutError("simulated upstream timeout")

    monkeypatch.setattr(DesktopController, "generate_experiment_script_from_plan", _raise_timeout)
    r_cg_timeout = runner.invoke(
        app,
        ["exp-codegen", "exp_empty", "--from-plan", "--json"],
    )
    assert r_cg_timeout.exit_code == 1
    assert r_cg_timeout.exception is None or isinstance(r_cg_timeout.exception, SystemExit)


# ---------------------------------------------------------------------------
# 3. Skill-to-CLI Drift Guard Test (Portable Across Any GitHub Clone)
# ---------------------------------------------------------------------------


def test_global_research_skill_exists_valid_frontmatter_and_cli_commands_match() -> None:
    assert REPO_SKILL_PATH.exists(), f"Expected canonical skill in repo at {REPO_SKILL_PATH}"
    text = REPO_SKILL_PATH.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert len(lines) <= 100, f"SKILL.md should stay concise (<=100 lines), got {len(lines)}"
    assert text.startswith("---\n"), "SKILL.md must start with YAML frontmatter"
    assert "name: ai-arch-kb-research" in text
    assert "description:" in text

    # Every `ai-arch-kb <subcommand>` referenced in SKILL.md must exist in Typer CLI!
    registered = {cmd.name for cmd in app.registered_commands if cmd.name}
    referenced = set(re.findall(r"ai-arch-kb\s+([a-z][a-z0-9-]*)", text))
    assert referenced, "SKILL.md must reference ai-arch-kb CLI commands"
    unknown = referenced - registered
    assert not unknown, f"SKILL.md references unregistered CLI commands: {sorted(unknown)}"

    # If the user also installed the global skill locally, ensure it stays in sync with the repo.
    if GLOBAL_SKILL_PATH.exists():
        assert GLOBAL_SKILL_PATH.read_text(encoding="utf-8") == text, (
            f"Global skill {GLOBAL_SKILL_PATH} drifted from repo copy {REPO_SKILL_PATH}"
        )
