"""Independent AI cross-auditor for pending ClaimRecords in the review queue."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any

from ai_arch_kb.config import create_openai_client
from ai_arch_kb.ledger import BudgetLedger
from ai_arch_kb.schemas import ClaimAuditDecision, ReviewItem

_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def _strip_json_fence(raw: str) -> str:
    match = _JSON_FENCE_RE.match(raw)
    return match.group(1) if match else raw.strip()


class ClaimAuditorProtocol(ABC):
    """Protocol for independent AI cross-auditing of candidate ClaimRecords against source text."""

    @abstractmethod
    def audit(self, item: ReviewItem) -> ClaimAuditDecision:
        """Audit a ReviewItem against its source_excerpt and validation diffs."""


class DeepSeekClaimAuditor(ClaimAuditorProtocol):
    """OpenAI-compatible AI cross-auditor (supports any provider/model) with BudgetLedger guard."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-chat",
        ledger: BudgetLedger | None = None,
        estimated_cost_usd: float = 0.004,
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

    def audit(self, item: ReviewItem) -> ClaimAuditDecision:
        tx_id: str | None = None
        if self.ledger is not None:
            tx_id = self.ledger.pre_deduct(
                model=self.model,
                stage="ai_claim_cross_audit",
                estimated_cost_usd=self.estimated_cost_usd,
            )

        c = item.claim
        v = item.validation
        system_prompt = (
            "你是 AI 架构科研知识库的独立二审专家。"
            "请严格对照【原文锚点摘录】，审核候选结论是否存在幻觉、"
            "数值/公式错引、规模边界夸大或空洞水结论。\n"
            "判定规则：\n"
            "1. 若数值/公式差异属于等价换算（如 0.933 与 93.3%、空白/括号差异）"
            "且机理、结论、规模边界均忠实于原文且有实质信息量 -> verdict='approve'。\n"
            "2. 若存在编造/错引数据、张冠李戴、明显夸大规模边界"
            "或无信息量的空洞废话 -> verdict='reject'。\n"
            "3. 若原文摘录不足以确定真伪 -> verdict='needs_human'。\n"
            "严格仅输出 JSON 对象："
            '{"verdict": "approve"|"reject"|"needs_human", '
            '"reason": "简明中文理由", "suggested_scale_boundary": "可选修正边界"}'
        )
        user_prompt = (
            f"论文 ID: {c.paper_id} | 锚点: #{c.source_anchor} | 类型: {c.claim_type}\n"
            f"候选机理: {c.mechanism}\n"
            f"候选结论: {c.result}\n"
            f"声称规模边界: {c.scale_boundary}\n"
            f"规则引擎标记的数值差异: {v.numeric_mismatches}\n"
            f"规则引擎标记的公式差异: {v.formula_mismatches}\n"
            f"原文锚点摘录:\n{v.source_excerpt or '(无摘录)'}\n"
        )
        try:
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if "reasoner" not in self.model.lower() and not self.model.lower().startswith("o"):
                kwargs["temperature"] = 0.0
                kwargs["response_format"] = {"type": "json_object"}
            if self.reasoning_effort:
                kwargs["reasoning_effort"] = self.reasoning_effort

            resp = self.client.chat.completions.create(**kwargs)
            raw = str(resp.choices[0].message.content or "").strip()
            decision = ClaimAuditDecision.model_validate_json(_strip_json_fence(raw))
            if self.ledger is not None and tx_id is not None:
                usage: Any = getattr(resp, "usage", None)
                in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                cost = (in_tok * 0.27 + out_tok * 1.10) / 1_000_000.0
                self.ledger.commit_usage(
                    tx_id=tx_id,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    actual_cost_usd=cost,
                    model=self.model,
                    stage="ai_claim_cross_audit",
                )
            return decision
        except Exception:
            if self.ledger is not None and tx_id is not None:
                self.ledger.abort_transaction(
                    tx_id=tx_id,
                    model=self.model,
                    stage="ai_claim_cross_audit",
                )
            raise
