"""Tier-3 direction validation, mandatory adversarial challenger, and report persistence."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_arch_kb.config import create_openai_client
from ai_arch_kb.ledger import BudgetLedger
from ai_arch_kb.schemas import ChallengeReport, ClaimRecord, SavedChallengeReport

_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
_SLUG_RE = re.compile(r"[^a-zA-Z0-9\u4e00-\u9fff]+")


def _strip_json_fence(raw: str) -> str:
    match = _JSON_FENCE_RE.match(raw)
    return match.group(1) if match else raw.strip()


def _slugify(text: str, max_len: int = 40) -> str:
    cleaned = _SLUG_RE.sub("_", text.strip()).strip("_")
    return (cleaned[:max_len] or "challenge").lower()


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


class DeepSeekChallengerClient:
    """OpenAI-compatible Tier-3 client (deepseek-reasoner + ledger pre-deduct/commit/abort)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-reasoner",
        ledger: BudgetLedger | None = None,
        estimated_cost_usd: float = 0.05,
        client: Any | None = None,
        reasoning_effort: str = "",
    ) -> None:
        self.model = model
        self.ledger = ledger
        self.estimated_cost_usd = estimated_cost_usd
        self.reasoning_effort = reasoning_effort.strip().lower()
        self.client: Any = (
            client
            if client is not None
            else create_openai_client(api_key=api_key, base_url=base_url)
        )

    def _is_reasoning_model(self) -> bool:
        lowered = self.model.lower()
        return any(m in lowered for m in ("reasoner", "r1", "o1", "o3", "thinking"))

    def __call__(self, prompt: str) -> ChallengeReport:
        tx_id: str | None = None
        if self.ledger is not None:
            tx_id = self.ledger.pre_deduct(
                model=self.model,
                stage="tier3_direction_challenge",
                estimated_cost_usd=self.estimated_cost_usd,
            )

        try:
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a strict adversarial AI architecture reviewer. "
                            "Output ONLY valid JSON with keys: feasibility (str), "
                            "conflicts (list[str]), counter_arguments (list[str]), "
                            "small_scale_experiment_plan (list[str]), cited_claim_ids (list[str])."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                "response_format": {"type": "json_object"},
            }
            if not self._is_reasoning_model():
                kwargs["temperature"] = 0.2
            if self.reasoning_effort:
                kwargs["reasoning_effort"] = self.reasoning_effort

            response = self.client.chat.completions.create(**kwargs)
            raw_content = response.choices[0].message.content or "{}"
            report = ChallengeReport.model_validate_json(_strip_json_fence(raw_content))

            if self.ledger is not None and tx_id is not None:
                usage: Any = response.usage
                in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                if self._is_reasoning_model():
                    cost = (in_tok * 0.55 + out_tok * 2.19) / 1_000_000.0
                else:
                    cost = (in_tok * 0.27 + out_tok * 1.10) / 1_000_000.0
                self.ledger.commit_usage(
                    tx_id=tx_id,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    actual_cost_usd=cost,
                    model=self.model,
                    stage="tier3_direction_challenge",
                )
            return report
        except Exception:
            if self.ledger is not None and tx_id is not None:
                self.ledger.abort_transaction(
                    tx_id=tx_id,
                    model=self.model,
                    stage="tier3_direction_challenge",
                )
            raise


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


def format_challenge_markdown(
    research_direction: str,
    report: ChallengeReport,
    evidence: list[ClaimRecord],
    created_at: str,
) -> str:
    """Render a ChallengeReport and its cited evidence into a readable Markdown document."""
    evidence_map = {e.claim_id: e for e in evidence}
    lines = [
        f"# 三档强制反方质询报告：{research_direction}",
        "",
        f"- **生成时间 (UTC)**: `{created_at}`",
        f"- **输入证据条数**: `{len(evidence)}`",
        f"- **引用证据 ID**: `{', '.join(report.cited_claim_ids) or '无'}`",
        "",
        "## 1. 可行性评估（单机 CPU 约束）",
        "",
        report.feasibility,
        "",
        "## 2. 潜在冲突与规模边界风险",
        "",
    ]
    if report.conflicts:
        lines.extend(f"- {c}" for c in report.conflicts)
    else:
        lines.append("- （无显式冲突）")

    lines.extend(["", "## 3. 强制反方质询（潜在硬伤）", ""])
    lines.extend(f"- {arg}" for arg in report.counter_arguments)

    lines.extend(["", "## 4. 单机 CPU 小规模对照实验计划", ""])
    if report.small_scale_experiment_plan:
        lines.extend(f"- {step}" for step in report.small_scale_experiment_plan)
    else:
        lines.append("- （无）")

    lines.extend(["", "## 5. 引用证据溯源清单", ""])
    for cid in report.cited_claim_ids:
        item = evidence_map.get(cid)
        if item is not None:
            lines.append(
                f"- **[{item.claim_id}]** `{item.paper_id}#{item.source_anchor}` "
                f"({item.claim_type}): {item.mechanism} -> {item.result} "
                f"| *边界*: {item.scale_boundary}"
            )
    lines.append("")
    return "\n".join(lines)


def save_challenge_report(
    report: ChallengeReport,
    research_direction: str,
    evidence: list[ClaimRecord],
    reports_dir: Path,
) -> SavedChallengeReport:
    """Persist a ChallengeReport as both JSON and Markdown under reports_dir."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)
    created_at = now.isoformat()
    stamp = now.strftime("%Y%m%d_%H%M%S")
    slug = _slugify(research_direction)
    base_name = f"challenge_{stamp}_{slug}"

    json_path = reports_dir / f"{base_name}.json"
    md_path = reports_dir / f"{base_name}.md"

    saved = SavedChallengeReport(
        research_direction=research_direction,
        report=report,
        json_path=str(json_path),
        markdown_path=str(md_path),
        created_at=created_at,
    )
    json_path.write_text(saved.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(
        format_challenge_markdown(
            research_direction=research_direction,
            report=report,
            evidence=evidence,
            created_at=created_at,
        ),
        encoding="utf-8",
    )
    return saved
