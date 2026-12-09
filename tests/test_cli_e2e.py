"""End-to-end CLI smoke test across init, ingest, validate, approve, search, and workspace."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from ai_arch_kb.cli import app

runner = CliRunner()


def test_cli_end_to_end_stage1_loop(
    tmp_path: Path,
    sample_html: str,
    monkeypatch: object,
) -> None:
    runtime = tmp_path / "runtime"
    ext_store = tmp_path / "external_store"
    html_file = tmp_path / "paper.html"
    html_file.write_text(sample_html, encoding="utf-8")

    # Monkeypatch env vars for isolated CLI run
    import pytest

    assert isinstance(monkeypatch, pytest.MonkeyPatch)
    monkeypatch.setenv("AI_ARCH_KB_ROOT", str(runtime))
    monkeypatch.setenv("DATA_ROOT", str(ext_store / "data_root"))

    # 1. Init runtime & read-only chassis
    res = runner.invoke(app, ["init"])
    assert res.exit_code == 0, res.output

    # 2. Ingest local HTML paper (CLI handles writable_scope automatically)
    res = runner.invoke(
        app,
        ["ingest-html", "--paper-id", "2502.00001", "--html", str(html_file)],
    )
    assert res.exit_code == 0, res.output
    assert (runtime / "readonly_chassis" / "sources" / "2502.00001" / "paper.html").exists()
    assert (runtime / "readonly_chassis" / "sources" / "2502.00001" / "paper.md").exists()
    assert (runtime / "readonly_chassis" / "sources" / "2502.00001" / "anchors.json").exists()

    # 3. Validate candidate claims JSON into human review queue
    claims_json = tmp_path / "candidate_claims.json"
    claims_json.write_text(
        json.dumps(
            [
                {
                    "claim_id": "c-e2e-1",
                    "paper_id": "2502.00001",
                    "claim_type": "result",
                    "mechanism": "Multi-Head Latent Attention (MLA) compresses KV cache",
                    "result": "93.3% KV cache reduction",
                    "source_anchor": "sec-intro",
                    "scale_boundary": "7B model, 128K context",
                    "source_priority": 1,
                }
            ]
        ),
        encoding="utf-8",
    )
    res = runner.invoke(
        app,
        ["validate-claims", "--paper-id", "2502.00001", "--claims", str(claims_json)],
    )
    assert res.exit_code == 0, res.output

    # 4. Approve claim and commit into LanceDB
    res = runner.invoke(app, ["approve", "c-e2e-1", "--note", "Human checked"])
    assert res.exit_code == 0, res.output

    # 5. BM25 search on locked read-only chassis
    res = runner.invoke(app, ["search", "Multi-Head Latent Attention"])
    assert res.exit_code == 0, res.output
    assert "c-e2e-1" in res.output

    # 6. Create and clean experiment workspace
    res = runner.invoke(app, ["exp-new", "exp_smoke"])
    assert res.exit_code == 0, res.output
    res = runner.invoke(app, ["exp-clean", "exp_smoke"])
    assert res.exit_code == 0, res.output
