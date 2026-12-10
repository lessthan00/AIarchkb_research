"""TDD tests for P5 automation, cancellation, ledger breakdown, codegen, matrix, & OpenCode."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from typer.testing import CliRunner

from ai_arch_kb.cli import app as cli_app
from ai_arch_kb.config import (
    PROVIDER_PRESETS,
    SystemConfig,
    build_provider_preset_settings,
    create_openai_client,
    fetch_remote_models,
    probe_llm_endpoint,
    read_api_settings,
    resolve_llm_endpoint,
    resolve_reasoning_effort,
    save_api_settings,
)
from ai_arch_kb.desktop.controller import DesktopController, TaskCancelledError
from ai_arch_kb.ingest.extractor import ClaimExtractorProtocol
from ai_arch_kb.ingest.paper_summary import FullPaperTranslatorProtocol
from ai_arch_kb.ingest.reviewer import ClaimAuditorProtocol
from ai_arch_kb.ingest.validator import ClaimValidator, resolve_anchor_context
from ai_arch_kb.ledger import BudgetLedger
from ai_arch_kb.retrieval.matrix import build_evidence_matrix_markdown
from ai_arch_kb.schemas import (
    Anchor,
    ClaimAuditDecision,
    ClaimRecord,
    LedgerEvent,
    ReviewItem,
    ValidationOutcome,
)
from ai_arch_kb.workspace.codegen import DeepSeekExperimentCodegen, ExperimentCodegenProtocol
from ai_arch_kb.workspace.manager import WorkspaceManager

# ---------------------------------------------------------------------------
# 1. OpenCode.ai Provider Presets, Key/Model Persistence & Live Model Listing
# ---------------------------------------------------------------------------


def test_opencode_provider_presets_and_settings_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "opencode_go" in PROVIDER_PRESETS
    assert "opencode_zen" in PROVIDER_PRESETS
    assert PROVIDER_PRESETS["opencode_go"].base_url == "https://opencode.ai/zen/go/v1"
    assert PROVIDER_PRESETS["opencode_zen"].base_url == "https://opencode.ai/zen/v1"
    assert "deepseek-v4.1-flash" in PROVIDER_PRESETS["opencode_go"].models

    env_file = tmp_path / ".env"
    for k in (
        "OPENCODE_API_KEY",
        "OPENCODE_BASE_URL",
        "OPENCODE_MODEL",
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_BASE_URL",
        "TIER1_MODEL",
        "TIER3_API_KEY",
        "TIER3_BASE_URL",
        "TIER3_MODEL",
        "REVIEW_API_KEY",
        "REVIEW_BASE_URL",
        "REVIEW_MODEL",
    ):
        monkeypatch.delenv(k, raising=False)

    payload = build_provider_preset_settings(
        preset_id="opencode_go",
        api_key="sk-oc-go-123",
        model="deepseek-v4.1-flash",
        apply_global=True,
        apply_tier3=True,
    )
    save_api_settings(payload, env_path=env_file)
    loaded = read_api_settings(env_path=env_file)
    assert loaded["OPENCODE_API_KEY"] == "sk-oc-go-123"
    assert loaded["OPENCODE_BASE_URL"] == "https://opencode.ai/zen/go/v1"
    assert loaded["OPENCODE_MODEL"] == "deepseek-v4.1-flash"
    assert loaded["DEEPSEEK_API_KEY"] == "sk-oc-go-123"
    assert loaded["DEEPSEEK_BASE_URL"] == "https://opencode.ai/zen/go/v1"
    assert loaded["TIER1_MODEL"] == "deepseek-v4.1-flash"
    assert loaded["TIER3_MODEL"] == "deepseek-v4.1-flash"

    cfg = SystemConfig.from_env()
    ep_extract = resolve_llm_endpoint("extract", cfg)
    assert ep_extract.api_key == "sk-oc-go-123"
    assert ep_extract.base_url == "https://opencode.ai/zen/go/v1"
    assert ep_extract.model == "deepseek-v4.1-flash"

    # Role-specific override without overwriting global
    role_payload = build_provider_preset_settings(
        preset_id="opencode_zen",
        api_key="sk-oc-zen-999",
        model="deepseek-v4-pro",
        apply_global=False,
        apply_tier3=False,
        apply_roles=["review"],
    )
    assert "DEEPSEEK_API_KEY" not in role_payload
    assert role_payload["REVIEW_API_KEY"] == "sk-oc-zen-999"
    assert role_payload["REVIEW_BASE_URL"] == "https://opencode.ai/zen/v1"
    assert role_payload["REVIEW_MODEL"] == "deepseek-v4-pro"

    with pytest.raises(ValueError, match="Unknown provider preset"):
        build_provider_preset_settings("nonexistent_preset", "sk-x", "m")


def test_fetch_remote_models_parses_openai_schema_and_validates_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_get(url: str, headers: dict[str, str], timeout: float) -> httpx.Response:
        assert url == "https://opencode.ai/zen/go/v1/models"
        assert headers["Authorization"] == "Bearer sk-go-test"
        req = httpx.Request("GET", url)
        return httpx.Response(
            200,
            request=req,
            json={
                "data": [
                    {"id": "deepseek-v4-pro"},
                    {"id": "deepseek-v4.1-flash"},
                    {"id": "deepseek-v4.1-flash"},
                    {"id": ""},
                ]
            },
        )

    monkeypatch.setattr(httpx, "get", _fake_get)
    models = fetch_remote_models("https://opencode.ai/zen/go/v1/", "sk-go-test")
    assert models == ["deepseek-v4-pro", "deepseek-v4.1-flash"]

    with pytest.raises(ValueError, match="base_url"):
        fetch_remote_models("   ", "sk-go-test")


# ---------------------------------------------------------------------------
# 2. Ledger Spending Breakdown (Today vs All History)
# ---------------------------------------------------------------------------


def test_ledger_breakdown_aggregates_by_stage_and_model(tmp_path: Path) -> None:
    ledger = BudgetLedger(ledger_dir=tmp_path / "ledger", daily_budget_usd=10.0)
    today = ledger._today()

    # Write historical day + today events including pre_deduct, commit, and abort
    events = [
        LedgerEvent(
            tx_id="t1",
            event_type="pre_deduct",
            day="2025-01-01",
            model="deepseek-chat",
            stage="extract",
            estimated_cost_usd=0.01,
        ),
        LedgerEvent(
            tx_id="t1",
            event_type="commit",
            day="2025-01-01",
            model="deepseek-chat",
            stage="extract",
            input_tokens=1000,
            output_tokens=200,
            actual_cost_usd=0.005,
        ),
        LedgerEvent(
            tx_id="t2",
            event_type="commit",
            day=today,
            model="deepseek-v4.1-flash",
            stage="extract",
            input_tokens=2000,
            output_tokens=400,
            actual_cost_usd=0.012,
        ),
        LedgerEvent(
            tx_id="t3",
            event_type="commit",
            day=today,
            model="deepseek-v4.1-flash",
            stage="extract",
            input_tokens=1500,
            output_tokens=300,
            actual_cost_usd=0.008,
        ),
        LedgerEvent(
            tx_id="t4",
            event_type="commit",
            day=today,
            model="deepseek-v4-pro",
            stage="ai_claim_cross_audit",
            input_tokens=500,
            output_tokens=100,
            actual_cost_usd=0.030,
        ),
        LedgerEvent(
            tx_id="t5",
            event_type="abort",
            day=today,
            model="deepseek-v4-pro",
            stage="ai_claim_cross_audit",
        ),
    ]
    with ledger.jsonl_path.open("a", encoding="utf-8") as fh:
        for ev in events:
            fh.write(ev.model_dump_json() + "\n")

    today_rows = ledger.get_breakdown(day="today")
    assert len(today_rows) == 2
    # Sorted by cost_usd desc
    assert today_rows[0]["stage"] == "ai_claim_cross_audit"
    assert today_rows[0]["model"] == "deepseek-v4-pro"
    assert today_rows[0]["calls"] == 1
    assert today_rows[0]["cost_usd"] == pytest.approx(0.030)

    assert today_rows[1]["stage"] == "extract"
    assert today_rows[1]["model"] == "deepseek-v4.1-flash"
    assert today_rows[1]["calls"] == 2
    assert today_rows[1]["input_tokens"] == 3500
    assert today_rows[1]["output_tokens"] == 700
    assert today_rows[1]["total_tokens"] == 4200
    assert today_rows[1]["cost_usd"] == pytest.approx(0.020)

    all_rows = ledger.get_breakdown(day=None)
    assert len(all_rows) == 3
    assert sum(r["calls"] for r in all_rows) == 4


# ---------------------------------------------------------------------------
# 3. Graceful Batch Cancellation + AI Audit CLI
# ---------------------------------------------------------------------------


class _CancellingExtractor(ClaimExtractorProtocol):
    def __init__(self, cancel_event: threading.Event) -> None:
        self.cancel_event = cancel_event
        self.calls = 0

    def extract_claims(
        self,
        paper_id: str,
        title: str,
        markdown: str,
        anchors: list[Anchor],
        source_priority: int = 1,
        max_claims: int = 8,
    ) -> list[ClaimRecord]:
        self.calls += 1
        # Trigger cancel after first paper completes
        self.cancel_event.set()
        return [
            ClaimRecord(
                claim_id=f"{paper_id}-c1",
                paper_id=paper_id,
                claim_type="result",
                mechanism="MLA compresses KV cache",
                result="93.3% KV cache reduction",
                source_anchor=anchors[0].anchor_id,
                scale_boundary="7B",
            )
        ]

    def retry_rejected_claims(
        self,
        paper_id: str,
        title: str,
        markdown: str,
        anchors: list[Anchor],
        rejected: list[tuple[ClaimRecord, ValidationOutcome]],
        source_priority: int = 1,
    ) -> list[ClaimRecord]:
        return []


class _CancellingTranslator(FullPaperTranslatorProtocol):
    def __init__(self, cancel_event: threading.Event) -> None:
        self.cancel_event = cancel_event
        self.calls = 0

    def translate_chunk(
        self,
        title: str,
        chunk: str,
        chunk_index: int,
        total_chunks: int,
    ) -> str:
        self.calls += 1
        self.cancel_event.set()
        return f"译文块 {chunk_index}"


class _CancellingAuditor(ClaimAuditorProtocol):
    def __init__(self, cancel_event: threading.Event | None = None) -> None:
        self.cancel_event = cancel_event
        self.calls = 0

    def audit(self, item: ReviewItem) -> ClaimAuditDecision:
        self.calls += 1
        if self.cancel_event is not None:
            self.cancel_event.set()
        return ClaimAuditDecision(verdict="approve", reason="Verified against excerpt.")


def test_batch_extract_translate_and_audit_graceful_cancel(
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
    ctrl.ingest_local_html("2505.00001", html_file)
    ctrl.ingest_local_html("2505.00002", html_file)

    # 1. Batch extract stops after first paper when cancel_event is set
    ev_ext = threading.Event()
    extractor = _CancellingExtractor(ev_ext)
    res_ext = ctrl.batch_extract_claims(
        paper_ids=["2505.00001", "2505.00002"],
        limit=0,
        extractor=extractor,
        cancel_event=ev_ext,
    )
    assert res_ext["processed"] == 1
    assert res_ext["cancelled"] is True
    assert extractor.calls == 1

    # 2. Full-paper translation stops mid-chunk and does NOT write partial paper_zh.md
    long_md = ("Paragraph content with enough words to split.\n\n" * 80).strip()
    ctrl.save_edited_paper_markdown("2505.00001", long_md)
    ev_tr = threading.Event()
    translator = _CancellingTranslator(ev_tr)
    with pytest.raises(TaskCancelledError):
        ctrl.translate_paper_full(
            "2505.00001",
            translator=translator,
            max_chars_per_chunk=300,
            cancel_event=ev_tr,
        )
    assert translator.calls == 1
    assert not (cfg.sources_dir / "2505.00001" / "paper_zh.md").exists()

    # 3. AI audit stops after first item when cancel_event is set, preserving already-approved item
    for idx in (1, 2):
        ctrl.validate_and_enqueue_claim(
            "2505.00002",
            ClaimRecord(
                claim_id=f"c-aud-{idx}",
                paper_id="2505.00002",
                claim_type="result",
                mechanism="MLA compresses KV cache",
                result="0.933 KV cache reduction",
                source_anchor="sec-intro",
                scale_boundary="7B",
            ),
        )
    ev_aud = threading.Event()
    auditor = _CancellingAuditor(ev_aud)
    res_aud = ctrl.ai_audit_review_queue(
        paper_id="2505.00002",
        only_conflicts=True,
        auto_apply=True,
        auditor=auditor,
        cancel_event=ev_aud,
        max_workers=1,
    )
    assert res_aud["audited"] == 1
    assert res_aud["cancelled"] is True
    assert len(res_aud["approved"]) == 1
    # 1 auto-approved clean claim from step 1 + 1 AI-audited claim from step 3
    assert ctrl.get_status()["indexed_claims"] == 2


def test_cli_ai_audit_command_runs_and_handles_missing_key(
    temp_runtime: Path,
    temp_external_store: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AI_ARCH_KB_ROOT", str(temp_runtime))
    monkeypatch.setenv("AI_ARCH_KB_EXTERNAL_STORE", str(temp_external_store))
    # Set empty strings so load_dotenv(override=False) does not pull repo .env keys
    monkeypatch.setenv("REVIEW_API_KEY", "")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")

    runner = CliRunner()
    res_init = runner.invoke(cli_app, ["init"])
    assert res_init.exit_code == 0

    # Without API key, ai-audit exits cleanly with code 1 and clear message
    res_no_key = runner.invoke(cli_app, ["ai-audit", "--suggest-only"])
    assert res_no_key.exit_code == 1
    assert "API_KEY" in res_no_key.output or "DEEPSEEK_API_KEY" in res_no_key.output


# ---------------------------------------------------------------------------
# 4. Experiment Template, AI Codegen & metrics.json -> summary.md Writeback
# ---------------------------------------------------------------------------


def test_generate_benchmark_template_runs_and_appends_to_summary(
    temp_runtime: Path,
    temp_external_store: Path,
) -> None:
    mgr = WorkspaceManager(
        workspace_root=temp_runtime / "workspace",
        external_store_root=temp_external_store,
        max_threads=4,
    )
    mgr.create_experiment("exp_tpl_1")

    # Reject path traversal and non-.py filenames
    with pytest.raises(ValueError, match="escapes|Invalid"):
        mgr.generate_benchmark_template("exp_tpl_1", "../outside.py")
    with pytest.raises(ValueError, match=r"\.py"):
        mgr.generate_benchmark_template("exp_tpl_1", "notes.txt")

    # Missing metrics.json before running raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="metrics.json"):
        mgr.append_metrics_to_summary("exp_tpl_1")

    script_path = mgr.generate_benchmark_template("exp_tpl_1", "run.py", overwrite=False)
    assert script_path.exists()
    # Second call with overwrite=False raises FileExistsError
    with pytest.raises(FileExistsError):
        mgr.generate_benchmark_template("exp_tpl_1", "run.py", overwrite=False)

    metrics = mgr.run_experiment_script("exp_tpl_1", "run.py", timeout_sec=30.0)
    assert metrics.exit_code == 0
    assert metrics.timed_out is False
    assert "baseline_ms" in metrics.custom_metrics
    assert "candidate_ms" in metrics.custom_metrics
    assert "speedup" in metrics.custom_metrics

    # Add a trailing section after ## Findings to ensure insertion stays under ## Findings
    mgr.write_experiment_doc(
        "exp_tpl_1",
        "summary.md",
        "# Experiment: exp_tpl_1\n\n## Hypothesis\nTest\n\n## Findings\n\n## Next Steps\nDone\n",
    )
    summary_path = mgr.append_metrics_to_summary("exp_tpl_1", include_comparison=True)
    summary_text = summary_path.read_text(encoding="utf-8")
    assert "## Findings" in summary_text
    assert "baseline_ms" in summary_text
    assert "exp_tpl_1" in summary_text
    assert summary_text.index("baseline_ms") < summary_text.index("## Next Steps")


class _StubCodegen(ExperimentCodegenProtocol):
    def generate(self, exp_id: str, plan_markdown: str, max_threads: int = 4) -> str:
        assert "MLA" in plan_markdown
        return "import json\nprint('METRIC:' + json.dumps({'latency_ms': 1.25, 'status': 'ok'}))\n"


def test_experiment_ai_codegen_syntax_validation_and_sandbox(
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
    ctrl.create_experiment("exp_ai_gen")

    # Empty PLAN.md rejected
    with pytest.raises(ValueError, match="PLAN.md"):
        ctrl.generate_experiment_script_from_plan("exp_ai_gen", generator=_StubCodegen())

    ctrl.write_experiment_doc("exp_ai_gen", "PLAN.md", "# Plan\nTest MLA vs MHA on CPU.")
    out = ctrl.generate_experiment_script_from_plan(
        "exp_ai_gen", filename="ai_run.py", generator=_StubCodegen()
    )
    assert out.name == "ai_run.py"
    metrics = ctrl.run_experiment_script("exp_ai_gen", "ai_run.py", timeout_sec=20.0)
    assert metrics.exit_code == 0
    assert metrics.custom_metrics["latency_ms"] == 1.25

    # Invalid Python syntax from LLM is rejected and ledger transaction aborted
    ledger = BudgetLedger(ledger_dir=temp_runtime / "ledger")
    bad_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content="```python\ndef broken(:\n```")
                        )
                    ],
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10),
                )
            )
        )
    )
    bad_gen = DeepSeekExperimentCodegen(api_key="sk-x", ledger=ledger, client=bad_client)
    with pytest.raises(SyntaxError):
        bad_gen.generate("exp_ai_gen", "# Plan\nTest")
    assert ledger.get_snapshot()["total_calls"] == 0


# ---------------------------------------------------------------------------
# 5. Cross-Paper Evidence Comparison Matrix Export
# ---------------------------------------------------------------------------


def test_evidence_comparison_matrix_markdown_and_save(
    temp_runtime: Path,
    temp_external_store: Path,
    sample_html: str,
) -> None:
    with pytest.raises(ValueError, match="empty"):
        build_evidence_matrix_markdown([])

    cfg = SystemConfig(
        runtime_root=temp_runtime,
        external_store_root=temp_external_store,
        max_cpu_threads=4,
    )
    ctrl = DesktopController(cfg)
    ctrl.initialize_system()
    html_file = temp_runtime / "p.html"
    html_file.write_text(sample_html, encoding="utf-8")
    ctrl.ingest_local_html("2405.04434", html_file)

    claims = [
        ClaimRecord(
            claim_id="c-m1",
            paper_id="2405.04434",
            claim_type="mechanism",
            mechanism="MLA | low-rank KV compression\nwith decoupled RoPE",
            result="93.3% KV cache reduction",
            source_anchor="sec-intro",
            scale_boundary="236B MoE",
            source_priority=1,
            approved=True,
        ),
    ]
    md, saved_path = ctrl.export_evidence_matrix(
        claims=claims,
        topic="KV Cache Compression",
        save_to_reports=True,
    )
    assert saved_path is not None
    assert saved_path.exists()
    assert saved_path.parent == cfg.reports_dir
    expected_header = (
        "| 论文 ID | 优先级 | 类型 | 核心机理 | 量化结果 | 规模边界 | 原文锚点 | 本地代码快照 |"
    )
    assert expected_header in md
    # Pipes & newlines inside cell are escaped so table stays valid
    assert r"MLA \| low-rank KV compression" in md
    assert "93.3% KV cache reduction" in md
    assert "236B MoE" in md
    assert "#sec-intro" in md


# ---------------------------------------------------------------------------
# 6. One-Click API Endpoint Connectivity Test
# ---------------------------------------------------------------------------


def test_llm_endpoint_connectivity_chat_embedding_and_errors(
    temp_runtime: Path,
    temp_external_store: Path,
) -> None:
    # Missing API key or model fails fast without network call
    r_no_key = probe_llm_endpoint("", "https://opencode.ai/zen/go/v1", "deepseek-v4.1-flash")
    assert r_no_key.ok is False
    assert "Key" in r_no_key.detail

    r_no_model = probe_llm_endpoint("sk-test", "https://opencode.ai/zen/go/v1", "")
    assert r_no_model.ok is False
    assert "模型" in r_no_model.detail

    # Fake OpenAI client supporting both chat and embeddings
    calls: list[tuple[str, str]] = []

    def _chat_create(**kwargs: object) -> object:
        model = str(kwargs["model"])
        calls.append(("chat", model))
        if model == "bad-model":
            raise RuntimeError("404 model not found")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))])

    def _embed_create(**kwargs: object) -> object:
        model = str(kwargs["model"])
        calls.append(("embed", model))
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3])])

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_chat_create)),
        embeddings=SimpleNamespace(create=_embed_create),
    )

    r_chat = probe_llm_endpoint(
        "sk-go",
        "https://opencode.ai/zen/go/v1",
        "deepseek-v4.1-flash",
        client=fake_client,
    )
    assert r_chat.ok is True
    assert "OK" in r_chat.detail
    assert r_chat.latency_ms >= 0.0

    r_emb = probe_llm_endpoint(
        "sk-go",
        "https://opencode.ai/zen/go/v1",
        "text-embedding-3-small",
        is_embedding=True,
        client=fake_client,
    )
    assert r_emb.ok is True
    assert "3" in r_emb.detail

    r_fail = probe_llm_endpoint(
        "sk-go",
        "https://opencode.ai/zen/go/v1",
        "bad-model",
        client=fake_client,
    )
    assert r_fail.ok is False
    assert "404 model not found" in r_fail.detail

    # Controller tests all configured roles with deduplication for identical (key, url, model)
    calls.clear()
    cfg = SystemConfig(
        runtime_root=temp_runtime,
        external_store_root=temp_external_store,
        max_cpu_threads=4,
    )
    ctrl = DesktopController(cfg)
    settings = {
        "DEEPSEEK_API_KEY": "sk-go",
        "DEEPSEEK_BASE_URL": "https://opencode.ai/zen/go/v1",
        "TIER1_MODEL": "deepseek-v4.1-flash",
        "EXTRACT_API_KEY": "",
        "EXTRACT_BASE_URL": "",
        "EXTRACT_MODEL": "",
        "TRANSLATE_API_KEY": "",
        "TRANSLATE_BASE_URL": "",
        "TRANSLATE_MODEL": "",
        "REVIEW_API_KEY": "sk-go",
        "REVIEW_BASE_URL": "https://opencode.ai/zen/go/v1",
        "REVIEW_MODEL": "glm-5.3",
        "DISCOVER_API_KEY": "",
        "DISCOVER_BASE_URL": "",
        "DISCOVER_MODEL": "",
        "MULTIHOP_API_KEY": "",
        "MULTIHOP_BASE_URL": "",
        "MULTIHOP_MODEL": "",
        "TIER3_API_KEY": "sk-go",
        "TIER3_BASE_URL": "https://opencode.ai/zen/go/v1",
        "TIER3_MODEL": "deepseek-v4-pro",
        "OPENAI_API_KEY": "sk-go",
        "OPENAI_BASE_URL": "https://opencode.ai/zen/go/v1",
        "EMBEDDING_MODEL": "text-embedding-3-small",
    }
    results = ctrl.test_all_configured_endpoints(
        settings=settings,
        client_factory=lambda _k, _u: fake_client,
    )
    assert len(results) == 8  # global + 7 task roles
    assert all(r.ok for r in results)
    # Only 4 unique network calls: flash (shared), glm-5.3, deepseek-v4-pro, embedding
    assert len(calls) == 4

    # OpenCode endpoints auto-attach x-opencode-session header; embeddings rewrite /zen/go/v1
    oc_client = create_openai_client("sk-oc", "https://opencode.ai/zen/go/v1")
    assert "x-opencode-session" in oc_client.default_headers
    oc_emb = create_openai_client("sk-oc", "https://opencode.ai/zen/go/v1", is_embedding=True)
    assert "inference/go/openai/v1" in str(oc_emb.base_url)
    ds_client = create_openai_client("sk-ds", "https://api.deepseek.com/v1")
    assert "x-opencode-session" not in ds_client.default_headers


# ---------------------------------------------------------------------------
# 7. Reasoning Effort Control, Auto-Approve Clean Claims & Concurrent AI Audit
# ---------------------------------------------------------------------------


def test_reasoning_effort_settings_and_auto_approve_clean_claims(
    tmp_path: Path,
    temp_runtime: Path,
    temp_external_store: Path,
    sample_html: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / ".env"
    for k in ("REASONING_EFFORT", "TIER3_REASONING_EFFORT", "AUTO_APPROVE_CLEAN_CLAIMS"):
        monkeypatch.delenv(k, raising=False)

    save_api_settings(
        {
            "REASONING_EFFORT": "low",
            "TIER3_REASONING_EFFORT": "high",
            "AUTO_APPROVE_CLEAN_CLAIMS": "true",
        },
        env_path=env_file,
    )
    loaded = read_api_settings(env_path=env_file)
    assert loaded["REASONING_EFFORT"] == "low"
    assert loaded["TIER3_REASONING_EFFORT"] == "high"
    assert loaded["AUTO_APPROVE_CLEAN_CLAIMS"] == "true"

    # OpenCode endpoints receive configured reasoning_effort; DeepSeek official does not unless set
    assert resolve_reasoning_effort("review", "https://opencode.ai/zen/go/v1") == "low"
    assert resolve_reasoning_effort("tier3", "https://opencode.ai/zen/go/v1") == "high"
    assert resolve_reasoning_effort("review", "https://api.deepseek.com/v1") == ""

    # Auto-approve clean claims during extraction while leaving conflict claims pending
    cfg = SystemConfig(
        runtime_root=temp_runtime,
        external_store_root=temp_external_store,
        max_cpu_threads=4,
    )
    ctrl = DesktopController(cfg)
    ctrl.initialize_system()
    html_file = temp_runtime / "p.html"
    html_file.write_text(sample_html, encoding="utf-8")
    ctrl.ingest_local_html("2506.00001", html_file)

    class _MixedExtractor(ClaimExtractorProtocol):
        def extract_claims(
            self,
            paper_id: str,
            title: str,
            markdown: str,
            anchors: list[Anchor],
            source_priority: int = 1,
            max_claims: int = 8,
        ) -> list[ClaimRecord]:
            return [
                ClaimRecord(
                    claim_id="c-clean-auto",
                    paper_id=paper_id,
                    claim_type="result",
                    mechanism="MLA compresses KV cache",
                    result="93.3% KV cache reduction",
                    source_anchor="sec-intro",
                    scale_boundary="7B",
                ),
                ClaimRecord(
                    claim_id="c-conflict-pending",
                    paper_id=paper_id,
                    claim_type="result",
                    mechanism="MLA compresses KV cache",
                    result="99.1% KV cache reduction",
                    source_anchor="sec-intro",
                    scale_boundary="7B",
                ),
            ]

        def retry_rejected_claims(
            self,
            paper_id: str,
            title: str,
            markdown: str,
            anchors: list[Anchor],
            rejected: list[tuple[ClaimRecord, ValidationOutcome]],
            source_priority: int = 1,
        ) -> list[ClaimRecord]:
            return []

    ctrl.extract_claims_for_paper(
        "2506.00001",
        extractor=_MixedExtractor(),
        auto_approve_clean=True,
    )
    # Clean claim was auto-approved & indexed into LanceDB; conflict claim remains pending
    assert ctrl.get_status()["indexed_claims"] == 1
    assert ctrl.get_status()["pending_reviews"] == 1
    items = {i.claim.claim_id: i for i in ctrl.list_review_queue()}
    assert items["c-clean-auto"].approved is True
    assert items["c-conflict-pending"].approved is False

    # Concurrent AI audit + skip_audited avoids re-auditing already-annotated claims
    auditor = _CancellingAuditor(cancel_event=None)
    res1 = ctrl.ai_audit_review_queue(
        paper_id="2506.00001",
        only_conflicts=True,
        auto_apply=False,
        auditor=auditor,
        max_workers=4,
        skip_audited=True,
    )
    assert res1["audited"] == 1
    assert auditor.calls == 1

    # Second run with skip_audited=True skips already-audited item (0 extra calls)
    res2 = ctrl.ai_audit_review_queue(
        paper_id="2506.00001",
        only_conflicts=True,
        auto_apply=False,
        auditor=auditor,
        max_workers=4,
        skip_audited=True,
    )
    assert res2["audited"] == 0
    assert auditor.calls == 1


# ---------------------------------------------------------------------------
# 8. Leaf Anchor Context Expansion (LaTeXML .mN -> Parent Section) & Revalidate
# ---------------------------------------------------------------------------


def test_leaf_formula_anchor_expands_to_parent_section_context(
    temp_runtime: Path,
    temp_external_store: Path,
) -> None:
    anchors = [
        Anchor(anchor_id="S4.SS1.p3.m3", kind="formula", title="", text="16"),
        Anchor(anchor_id="S4.SS1.p3.m9", kind="formula", title="", text="256"),
        Anchor(
            anchor_id="S4.SS1",
            kind="section",
            title="4.1 Preprocessing and Model Architecture",
            text=(
                "The input to the neural network consists of an 84x84x4 image. "
                "The first hidden layer convolves 16 filters of 8x8 with stride 4. "
                "The second hidden layer convolves 32 filters of 4x4 with stride 2. "
                "The final hidden layer is fully-connected and consists of 256 rectifier units. "
                "The number of valid actions varied between 4 and 18 on the games we considered."
            ),
            level=2,
        ),
    ]

    full_ctx, excerpt = resolve_anchor_context("S4.SS1.p3.m9", anchors)
    assert "84x84x4" in full_ctx
    assert "256 rectifier units" in excerpt
    assert "S4.SS1" in excerpt

    claim = ClaimRecord(
        claim_id="1312.5602-c5",
        paper_id="1312.5602",
        claim_type="mechanism",
        mechanism=(
            "DQN: 84x84x4 input, 16 filters of 8x8 stride 4, 32 filters of 4x4 stride 2, 256 units."
        ),
        result="Valid actions varied between 4 and 18.",
        source_anchor="S4.SS1.p3.m9",
        scale_boundary="4 to 18 actions",
    )
    outcome = ClaimValidator().validate(claim, anchors)
    assert outcome.accepted is True
    assert outcome.numeric_mismatches == []
    assert "256 rectifier units" in outcome.source_excerpt
    assert len(outcome.source_excerpt) > 100
