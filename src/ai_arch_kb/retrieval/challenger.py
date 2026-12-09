"""Tier-3 direction validation and mandatory adversarial challenger."""

from __future__ import annotations

from collections.abc import Callable

from ai_arch_kb.schemas import ChallengeReport, ClaimRecord


def build_challenge_prompt(research_direction: str, evidence: list[ClaimRecord]) -> str:
    """Build a strict prompt enforcing adversarial challenge and scale-boundary scrutiny."""
    evidence_blocks: list[str] = []
    for item in evidence:
        evidence_blocks.append(
            f"- [{item.claim_id}] paper={item.paper_id} anchor={item.source_anchor} "
            f"type={item.claim_type}\n"
            f"  mechanism: {item.mechanism}\n"
            f"  result: {item.result}\n"
            f"  scale_boundary: {item.scale_boundary}"
        )
    evidence_text = "\n".join(evidence_blocks) if evidence_blocks else "(No evidence retrieved)"
    return (
        "你是严格的 AI 架构审稿人与反方质询专家（禁止迎合）。\n"
        f"拟验证研究方向：{research_direction}\n\n"
        "以下为只读底盘收敛后的高纯度证据（含溯源锚点与规模边界）：\n"
        f"{evidence_text}\n\n"
        "请基于上述证据强制输出 JSON：\n"
        "1. feasibility: 可行性评估（必须结合单机 CPU 小规模实验限制）；\n"
        "2. conflicts: 证据间或与目标场景间的潜在冲突点（重点核查 scale_boundary 外推风险）；\n"
        "3. counter_arguments: 强制反方质询（列出至少 1 条可能推翻该方向的硬伤）；\n"
        "4. small_scale_experiment_plan: 可在单机 CPU 上验证假设的小规模对照实验建议；\n"
        "5. cited_claim_ids: 引用的证据 claim_id 列表（只能从上述证据 ID 中选择）。"
    )


class DirectionChallenger:
    """Evaluates a research direction using converged evidence and validates citations."""

    def __init__(self, llm_callable: Callable[[str], ChallengeReport]) -> None:
        self._llm_callable = llm_callable

    def evaluate(
        self,
        research_direction: str,
        evidence: list[ClaimRecord],
    ) -> ChallengeReport:
        prompt = build_challenge_prompt(research_direction, evidence)
        report = self._llm_callable(prompt)
        valid_ids = {item.claim_id for item in evidence}
        unknown_citations = [cid for cid in report.cited_claim_ids if cid not in valid_ids]
        if unknown_citations:
            raise ValueError(
                f"ChallengeReport cited unknown claim_ids not in converged evidence: "
                f"{unknown_citations}"
            )
        if not report.counter_arguments:
            raise ValueError(
                "ChallengeReport must include at least one adversarial counter_argument"
            )
        return report
