"""Tests for Tier-3 direction validation and mandatory adversarial challenger."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ai_arch_kb.ledger import BudgetExceededError, BudgetLedger
from ai_arch_kb.retrieval.challenger import (
    DeepSeekChallengerClient,
    DirectionChallenger,
    build_challenge_prompt,
    save_challenge_report,
)
from ai_arch_kb.schemas import ChallengeReport, ClaimRecord


def test_challenge_prompt_contains_evidence_anchors_and_adversarial_mandate() -> None:
    evidence = [
        ClaimRecord(
            claim_id="c1",
            paper_id="2502.00001",
            claim_type="result",
            mechanism="MLA compresses KV cache via low-rank projection",
            result="93.3% KV cache reduction",
            source_anchor="sec-method",
            scale_boundary="7B model, 128K context",
        )
    ]

    prompt = build_challenge_prompt(
        research_direction="Apply MLA to a 10M CPU toy transformer",
        evidence=evidence,
    )
    assert "反方质询" in prompt or "counter" in prompt.lower()
    assert "sec-method" in prompt
    assert "7B model, 128K context" in prompt
    assert "c1" in prompt


def test_challenger_validates_citations_against_converged_evidence() -> None:
    evidence = [
        ClaimRecord(
            claim_id="c1",
            paper_id="2502.00001",
            claim_type="result",
            mechanism="MLA low-rank KV",
            result="93.3% KV cache reduction",
            source_anchor="sec-method",
            scale_boundary="7B model, 128K context",
        )
    ]

    def fake_tier3_llm(prompt: str) -> ChallengeReport:
        return ChallengeReport(
            feasibility="Conditionally feasible on CPU at toy scale.",
            conflicts=[
                "7B/128K memory savings may not dominate latency at 10M/512-token CPU scale."
            ],
            counter_arguments=[
                "Projection overhead W_DKV/W_UKV can outweigh KV savings on small CPU models."
            ],
            small_scale_experiment_plan=[
                "Benchmark standard MHA vs MLA at d_model=256, seq_len=512 on 4 CPU threads."
            ],
            cited_claim_ids=["c1"],
        )

    challenger = DirectionChallenger(llm_callable=fake_tier3_llm)
    report = challenger.evaluate("Test MLA on CPU", evidence)
    assert report.cited_claim_ids == ["c1"]
    assert len(report.counter_arguments) >= 1


def test_challenger_rejects_hallucinated_citations_and_empty_counter_arguments() -> None:
    evidence = [
        ClaimRecord(
            claim_id="c1",
            paper_id="2502.00001",
            claim_type="result",
            mechanism="MLA low-rank KV",
            result="93.3% KV cache reduction",
            source_anchor="sec-method",
            scale_boundary="7B model, 128K context",
        )
    ]

    bad_citation_challenger = DirectionChallenger(
        llm_callable=lambda _p: ChallengeReport(
            feasibility="Feasible.",
            conflicts=[],
            counter_arguments=["Has overhead."],
            small_scale_experiment_plan=["Run benchmark."],
            cited_claim_ids=["c1", "c-hallucinated-999"],
        )
    )
    with pytest.raises(ValueError, match="unknown claim_ids"):
        bad_citation_challenger.evaluate("Test MLA", evidence)

    sycophantic_challenger = DirectionChallenger(
        llm_callable=lambda _p: ChallengeReport(
            feasibility="Everything looks great!",
            conflicts=[],
            counter_arguments=[],
            small_scale_experiment_plan=["Run benchmark."],
            cited_claim_ids=["c1"],
        )
    )
    with pytest.raises(ValueError, match="counter_argument"):
        sycophantic_challenger.evaluate("Test MLA", evidence)


class _FakeReasonerCompletions:
    def __init__(self, content: str, fail: bool = False) -> None:
        self.content = content
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("Reasoner API timeout")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))],
            usage=SimpleNamespace(prompt_tokens=2000, completion_tokens=800),
        )


class _FakeReasonerClient:
    def __init__(self, content: str, fail: bool = False) -> None:
        self.completions = _FakeReasonerCompletions(content, fail=fail)
        self.chat = SimpleNamespace(completions=self.completions)


def test_deepseek_challenger_client_pre_deducts_commits_and_parses_json_fence(
    temp_runtime: Path,
) -> None:
    ledger = BudgetLedger(
        ledger_dir=temp_runtime / "ledger",
        single_call_budget_usd=0.25,
        daily_budget_usd=2.00,
    )
    fenced_json = (
        "```json\n"
        "{\n"
        '  "feasibility": "Feasible for 10M toy CPU validation only.",\n'
        '  "conflicts": ["7B/128K KV savings do not transfer linearly to 512-token CPU runs."],\n'
        '  "counter_arguments": ["Projection overhead slows short-context CPU decoding."],\n'
        '  "small_scale_experiment_plan": ["Compare MHA vs MLA at d_model=256, seq=512."],\n'
        '  "cited_claim_ids": ["c1"]\n'
        "}\n"
        "```"
    )
    fake_client = _FakeReasonerClient(fenced_json)
    tier3 = DeepSeekChallengerClient(
        api_key="test-key",
        model="deepseek-reasoner",
        ledger=ledger,
        client=fake_client,
    )
    evidence = [
        ClaimRecord(
            claim_id="c1",
            paper_id="2502.00001",
            claim_type="result",
            mechanism="MLA compresses KV cache",
            result="93.3% KV cache reduction",
            source_anchor="sec-method",
            scale_boundary="7B model, 128K context",
        )
    ]

    challenger = DirectionChallenger(llm_callable=tier3)
    report = challenger.evaluate("Apply MLA to 10M CPU model", evidence)
    assert report.cited_claim_ids == ["c1"]
    assert len(report.counter_arguments) == 1

    # Reasoner call should not pass unsupported temperature parameter
    call_kwargs = fake_client.completions.calls[0]
    assert call_kwargs["model"] == "deepseek-reasoner"
    assert "temperature" not in call_kwargs

    snap = ledger.get_snapshot()
    assert snap["total_calls"] == 1
    assert snap["daily_reserved_usd"] == 0.0
    assert snap["daily_spent_usd"] > 0.0


def test_deepseek_challenger_client_aborts_on_error_and_enforces_budget(
    temp_runtime: Path,
) -> None:
    ledger = BudgetLedger(
        ledger_dir=temp_runtime / "ledger",
        single_call_budget_usd=0.25,
        daily_budget_usd=2.00,
    )
    tier3_fail = DeepSeekChallengerClient(
        api_key="test-key",
        model="deepseek-reasoner",
        ledger=ledger,
        client=_FakeReasonerClient("", fail=True),
    )
    with pytest.raises(RuntimeError, match="Reasoner API timeout"):
        tier3_fail("test prompt")
    snap = ledger.get_snapshot()
    assert snap["daily_reserved_usd"] == 0.0
    assert snap["total_calls"] == 0

    tight_ledger = BudgetLedger(
        ledger_dir=temp_runtime / "tight_ledger",
        single_call_budget_usd=0.01,
        daily_budget_usd=0.01,
    )
    tier3_blocked = DeepSeekChallengerClient(
        api_key="test-key",
        model="deepseek-reasoner",
        ledger=tight_ledger,
        estimated_cost_usd=0.05,
        client=_FakeReasonerClient("{}"),
    )
    with pytest.raises(BudgetExceededError):
        tier3_blocked("test prompt")


def test_save_challenge_report_writes_json_and_markdown(temp_runtime: Path) -> None:
    report = ChallengeReport(
        feasibility="Conditionally feasible.",
        conflicts=["Scale gap between 7B and 10M."],
        counter_arguments=["Extra matmuls hurt short-context latency."],
        small_scale_experiment_plan=["Run 4-thread CPU microbenchmark."],
        cited_claim_ids=["c1"],
    )
    evidence = [
        ClaimRecord(
            claim_id="c1",
            paper_id="2502.00001",
            claim_type="result",
            mechanism="MLA low-rank KV",
            result="93.3% KV cache reduction",
            source_anchor="sec-method",
            scale_boundary="7B model, 128K context",
        )
    ]
    saved = save_challenge_report(
        report=report,
        research_direction="Apply MLA to 10M CPU model",
        evidence=evidence,
        reports_dir=temp_runtime / "reports",
    )
    json_path = Path(saved.json_path)
    md_path = Path(saved.markdown_path)
    assert json_path.exists()
    assert md_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "Apply MLA to 10M CPU model" in md_text
    assert "Extra matmuls hurt short-context latency." in md_text
    assert "c1" in md_text
