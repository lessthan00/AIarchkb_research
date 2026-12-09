"""Tests for Tier-3 direction validation and mandatory adversarial challenger."""

from __future__ import annotations

from ai_arch_kb.retrieval.challenger import DirectionChallenger, build_challenge_prompt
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
