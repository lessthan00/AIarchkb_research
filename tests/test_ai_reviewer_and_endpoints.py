"""TDD tests for per-task AI API endpoint resolution and AI cross-auditor for the review queue."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ai_arch_kb.config import (
    SystemConfig,
    read_api_settings,
    resolve_llm_endpoint,
    save_api_settings,
)
from ai_arch_kb.desktop.controller import DesktopController
from ai_arch_kb.ingest.reviewer import ClaimAuditorProtocol, DeepSeekClaimAuditor
from ai_arch_kb.ledger import BudgetLedger
from ai_arch_kb.schemas import ClaimAuditDecision, ClaimRecord, ReviewItem


def test_per_task_endpoint_resolution_fallback_and_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / ".env"
    for key in (
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_BASE_URL",
        "TIER1_MODEL",
        "REVIEW_API_KEY",
        "REVIEW_BASE_URL",
        "REVIEW_MODEL",
        "TRANSLATE_API_KEY",
        "TRANSLATE_BASE_URL",
        "TRANSLATE_MODEL",
        "EXTRACT_API_KEY",
        "EXTRACT_BASE_URL",
        "EXTRACT_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)

    save_api_settings(
        {
            "DEEPSEEK_API_KEY": "sk-global",
            "DEEPSEEK_BASE_URL": "https://api.deepseek.com/v1",
            "TIER1_MODEL": "deepseek-chat",
            "REVIEW_API_KEY": "sk-review-alt",
            "REVIEW_BASE_URL": "https://api.openai.com/v1",
            "REVIEW_MODEL": "gpt-4o-mini",
            "TRANSLATE_MODEL": "deepseek-chat",
        },
        env_path=env_file,
    )
    loaded = read_api_settings(env_path=env_file)
    assert loaded["REVIEW_API_KEY"] == "sk-review-alt"
    assert loaded["REVIEW_MODEL"] == "gpt-4o-mini"

    cfg = SystemConfig.from_env()
    # Role with full override uses its own key/url/model
    rev_ep = resolve_llm_endpoint("review", cfg)
    assert rev_ep.api_key == "sk-review-alt"
    assert rev_ep.base_url == "https://api.openai.com/v1"
    assert rev_ep.model == "gpt-4o-mini"

    # Role with empty override cleanly falls back to global DeepSeek default
    ext_ep = resolve_llm_endpoint("extract", cfg)
    assert ext_ep.api_key == "sk-global"
    assert ext_ep.base_url == "https://api.deepseek.com/v1"
    assert ext_ep.model == "deepseek-chat"

    # Unknown role raises ValueError
    with pytest.raises(ValueError, match="Unknown LLM role"):
        resolve_llm_endpoint("nonexistent_role", cfg)


class _FakeCompletions:
    def __init__(self, payload: dict[str, Any], fail: bool = False) -> None:
        self.payload = payload
        self.fail = fail

    def create(self, **kwargs: Any) -> Any:
        if self.fail:
            raise RuntimeError("audit api error")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(self.payload)))],
            usage=SimpleNamespace(prompt_tokens=320, completion_tokens=90),
        )


class _FakeClient:
    def __init__(self, payload: dict[str, Any], fail: bool = False) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(payload, fail=fail))


def test_deepseek_claim_auditor_parses_decision_and_tracks_ledger(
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
    ctrl.ingest_local_html("2502.00001", html_file)

    claim = ClaimRecord(
        claim_id="c-audit-1",
        paper_id="2502.00001",
        claim_type="result",
        mechanism="MLA compresses KV cache",
        result="99.9% KV cache reduction",
        source_anchor="sec-intro",
        scale_boundary="universal",
    )
    ctrl.validate_and_enqueue_claim("2502.00001", claim)
    item = ctrl.list_review_queue()[0]

    ledger = BudgetLedger(ledger_dir=temp_runtime / "ledger")
    auditor = DeepSeekClaimAuditor(
        api_key="sk-test",
        model="gpt-4o-mini",
        ledger=ledger,
        client=_FakeClient(
            {
                "verdict": "reject",
                "reason": "99.9% contradicts source 93.3% and scale_boundary is overstated.",
                "suggested_scale_boundary": "7B model",
            }
        ),
    )
    decision = auditor.audit(item)
    assert decision.verdict == "reject"
    assert "93.3%" in decision.reason
    assert ledger.get_snapshot()["total_calls"] == 1

    # Failure aborts ledger transaction
    failing = DeepSeekClaimAuditor(
        api_key="sk-test",
        model="gpt-4o-mini",
        ledger=ledger,
        client=_FakeClient({}, fail=True),
    )
    with pytest.raises(RuntimeError, match="audit api error"):
        failing.audit(item)


class _StubAuditor(ClaimAuditorProtocol):
    def audit(self, item: ReviewItem) -> ClaimAuditDecision:
        if "99.9%" in item.claim.result:
            return ClaimAuditDecision(verdict="reject", reason="Hallucinated 99.9% vs 93.3%.")
        if "0.933" in item.claim.result:
            return ClaimAuditDecision(verdict="approve", reason="0.933 is equivalent to 93.3%.")
        return ClaimAuditDecision(verdict="needs_human", reason="Ambiguous boundary.")


def test_controller_ai_audit_review_queue_suggest_and_auto_apply(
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
    ctrl.ingest_local_html("2502.00001", html_file)

    c_bad = ClaimRecord(
        claim_id="c-bad",
        paper_id="2502.00001",
        claim_type="result",
        mechanism="MLA compresses KV cache",
        result="99.9% KV cache reduction",
        source_anchor="sec-intro",
        scale_boundary="7B",
    )
    c_equiv = ClaimRecord(
        claim_id="c-equiv",
        paper_id="2502.00001",
        claim_type="result",
        mechanism="MLA compresses KV cache",
        result="0.933 KV cache reduction",
        source_anchor="sec-intro",
        scale_boundary="7B",
    )
    ctrl.validate_and_enqueue_claim("2502.00001", c_bad)
    ctrl.validate_and_enqueue_claim("2502.00001", c_equiv)

    # 1. Suggest-only mode (auto_apply=False) annotates items without approving/rejecting
    res_suggest = ctrl.ai_audit_review_queue(
        only_conflicts=True,
        auto_apply=False,
        auditor=_StubAuditor(),
    )
    assert res_suggest["audited"] == 2
    assert res_suggest["approved"] == []
    assert res_suggest["rejected"] == []
    assert ctrl.get_status()["indexed_claims"] == 0
    items_after_suggest = {i.claim.claim_id: i for i in ctrl.list_review_queue()}
    assert items_after_suggest["c-bad"].ai_verdict == "reject"
    assert items_after_suggest["c-equiv"].ai_verdict == "approve"

    # 2. Auto-apply mode approves c-equiv into LanceDB and rejects c-bad
    res_apply = ctrl.ai_audit_review_queue(
        only_conflicts=True,
        auto_apply=True,
        auditor=_StubAuditor(),
    )
    assert res_apply["approved"] == ["c-equiv"]
    assert res_apply["rejected"] == ["c-bad"]
    assert ctrl.get_status()["indexed_claims"] == 1
    remaining = ctrl.list_review_queue()
    assert [i.claim.claim_id for i in remaining] == ["c-equiv"]
    assert remaining[0].approved is True
