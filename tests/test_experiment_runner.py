"""TDD tests for experiment PLAN/summary editing, CPU-guardrailed runner, and metrics comparison."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ai_arch_kb.cli import app as cli_app
from ai_arch_kb.config import SystemConfig
from ai_arch_kb.desktop.controller import DesktopController
from ai_arch_kb.workspace.manager import WorkspaceManager


def test_read_write_experiment_docs_and_validation(
    temp_runtime: Path,
    temp_external_store: Path,
) -> None:
    mgr = WorkspaceManager(
        workspace_root=temp_runtime / "workspace",
        external_store_root=temp_external_store,
        max_threads=4,
    )
    exp_dir = mgr.create_experiment("exp_docs")

    # summary.md exists by default; PLAN.md is empty until written
    assert "# Experiment: exp_docs" in mgr.read_experiment_doc("exp_docs", "summary.md")
    assert mgr.read_experiment_doc("exp_docs", "PLAN.md") == ""

    plan_path = mgr.write_experiment_doc("exp_docs", "PLAN.md", "# Plan\n- Step 1\n")
    assert plan_path == exp_dir / "PLAN.md"
    assert mgr.read_experiment_doc("exp_docs", "PLAN.md") == "# Plan\n- Step 1\n"

    mgr.write_experiment_doc("exp_docs", "summary.md", "# Updated Summary\nLoss=0.31\n")
    assert "Loss=0.31" in mgr.read_experiment_doc("exp_docs", "summary.md")

    # Negative: disallow arbitrary filenames or nonexistent experiments
    with pytest.raises(ValueError, match="PLAN.md"):
        mgr.read_experiment_doc("exp_docs", "../evil.txt")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="PLAN.md"):
        mgr.write_experiment_doc("exp_docs", "run.py", "x")  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        mgr.read_experiment_doc("exp_missing", "PLAN.md")


def test_run_experiment_script_guardrails_metrics_and_history(
    temp_runtime: Path,
    temp_external_store: Path,
) -> None:
    mgr = WorkspaceManager(
        workspace_root=temp_runtime / "workspace",
        external_store_root=temp_external_store,
        max_threads=4,
    )
    exp_dir = mgr.create_experiment("exp_mla_bench")
    script = exp_dir / "bench.py"
    script.write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "assert os.environ['OMP_NUM_THREADS'] == '4'\n"
        "assert os.environ['MKL_NUM_THREADS'] == '4'\n"
        "assert os.environ['OPENBLAS_NUM_THREADS'] == '4'\n"
        "assert os.environ['NUMEXPR_NUM_THREADS'] == '4'\n"
        "assert os.environ['TORCH_NUM_THREADS'] == '4'\n"
        "buf = bytearray(2 * 1024 * 1024)\n"
        "Path('custom_metrics.json').write_text("
        "json.dumps({'val_loss': 0.42, 'kv_ratio': 0.067}), encoding='utf-8')\n"
        "print('METRIC: {\"tok_per_sec\": 128.5}')\n"
        "print('METRIC: converged=true')\n"
        "print('done len=', len(buf))\n",
        encoding="utf-8",
    )
    # Create a tmp script that should be excluded from list_experiment_scripts
    (exp_dir / "tmp").mkdir(exist_ok=True)
    (exp_dir / "tmp" / "scratch.py").write_text("print(1)\n", encoding="utf-8")

    assert mgr.list_experiment_scripts("exp_mla_bench") == ["bench.py"]

    metrics = mgr.run_experiment_script("exp_mla_bench", "bench.py", timeout_sec=30.0)
    assert metrics.exp_id == "exp_mla_bench"
    assert metrics.script == "bench.py"
    assert metrics.exit_code == 0
    assert metrics.timed_out is False
    assert metrics.cpu_thread_limit == 4
    assert metrics.duration_sec >= 0.0
    assert metrics.peak_rss_mb > 0.0
    assert metrics.custom_metrics["val_loss"] == 0.42
    assert metrics.custom_metrics["kv_ratio"] == 0.067
    assert metrics.custom_metrics["tok_per_sec"] == 128.5
    assert metrics.custom_metrics["converged"] is True
    assert "done len=" in metrics.stdout_tail

    # metrics.json & metrics_history.jsonl persisted
    loaded = mgr.load_experiment_metrics("exp_mla_bench")
    assert loaded is not None
    assert loaded.custom_metrics["val_loss"] == 0.42
    history_lines = (exp_dir / "metrics_history.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(history_lines) == 1
    assert json.loads(history_lines[0])["exit_code"] == 0


def test_run_experiment_script_timeout_nonzero_and_security_boundaries(
    temp_runtime: Path,
    temp_external_store: Path,
) -> None:
    mgr = WorkspaceManager(
        workspace_root=temp_runtime / "workspace",
        external_store_root=temp_external_store,
        max_threads=4,
    )
    exp_dir = mgr.create_experiment("exp_edge")

    # 1. Non-zero exit code captured cleanly
    fail_script = exp_dir / "fail.py"
    fail_script.write_text("import sys\nprint('boom', file=sys.stderr)\nsys.exit(3)\n")
    fail_res = mgr.run_experiment_script("exp_edge", "fail.py", timeout_sec=15.0)
    assert fail_res.exit_code == 3
    assert fail_res.timed_out is False
    assert "boom" in fail_res.stderr_tail

    # 2. Timeout kills child cleanly and records timed_out=True
    slow_script = exp_dir / "slow.py"
    slow_script.write_text("import time\ntime.sleep(10)\n", encoding="utf-8")
    slow_res = mgr.run_experiment_script("exp_edge", "slow.py", timeout_sec=0.4)
    assert slow_res.timed_out is True
    assert slow_res.exit_code != 0
    assert slow_res.duration_sec >= 0.3

    # 3. Path traversal outside exp_dir rejected
    outside = temp_runtime / "workspace" / "outside.py"
    outside.write_text("print('escaped')\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside experiment"):
        mgr.run_experiment_script("exp_edge", "../outside.py")

    # 4. Missing script and invalid timeout rejected
    with pytest.raises(FileNotFoundError):
        mgr.run_experiment_script("exp_edge", "does_not_exist.py")
    with pytest.raises(ValueError, match="timeout_sec"):
        mgr.run_experiment_script("exp_edge", "fail.py", timeout_sec=0.0)


def test_compare_experiments_and_cli_exp_run_compare(
    temp_runtime: Path,
    temp_external_store: Path,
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

    exp1 = ctrl.create_experiment("exp_baseline")
    (exp1 / "run.py").write_text(
        'print(\'METRIC: {"loss": 0.85, "tok_s": 100.0}\')\n',
        encoding="utf-8",
    )
    exp2 = ctrl.create_experiment("exp_mla")
    (exp2 / "run.py").write_text(
        'print(\'METRIC: {"loss": 0.72, "tok_s": 145.0}\')\n',
        encoding="utf-8",
    )

    runner = CliRunner()
    r1 = runner.invoke(cli_app, ["exp-run", "exp_baseline", "run.py", "--timeout", "20"])
    assert r1.exit_code == 0, r1.output
    r2 = runner.invoke(cli_app, ["exp-run", "exp_mla", "run.py", "--timeout", "20"])
    assert r2.exit_code == 0, r2.output

    rows = ctrl.compare_experiments(["exp_baseline", "exp_mla"])
    assert len(rows) == 2
    by_id = {r["exp_id"]: r for r in rows}
    assert by_id["exp_baseline"]["loss"] == 0.85
    assert by_id["exp_mla"]["loss"] == 0.72
    assert by_id["exp_mla"]["tok_s"] == 145.0

    rc = runner.invoke(cli_app, ["exp-compare"])
    assert rc.exit_code == 0, rc.output
    assert "exp_baseline" in rc.output
    assert "exp_mla" in rc.output
    assert "0.72" in rc.output
