"""Independent AI cross-auditor for pending ClaimRecords in the review queue."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from ai_arch_kb.config import create_openai_client
from ai_arch_kb.ingest.extractor import prepare_paper_markdown_for_llm
from ai_arch_kb.ledger import BudgetLedger
from ai_arch_kb.schemas import ClaimAuditDecision, ReviewItem

_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
_MAX_AUDIT_PAPER_CHARS = 96_000


class _BatchAuditEntry(BaseModel):
    claim_id: str
    verdict: str
    reason: str
    suggested_scale_boundary: str = ""


class _BatchAuditResponse(BaseModel):
    decisions: list[_BatchAuditEntry] = Field(default_factory=list)


def _strip_json_fence(raw: str) -> str:
    match = _JSON_FENCE_RE.match(raw)
    return match.group(1) if match else raw.strip()


class ClaimAuditorProtocol(ABC):
    """Protocol for independent AI cross-auditing of candidate ClaimRecords against full paper."""

    @abstractmethod
    def audit(self, item: ReviewItem, paper_markdown: str = "") -> ClaimAuditDecision:
        """Audit a single ReviewItem against the paper markdown (or fallback excerpt)."""

    def audit_paper_batch(
        self,
        items: list[ReviewItem],
        paper_markdown: str,
    ) -> dict[str, ClaimAuditDecision]:
        """Audit all candidate claims of one paper together against full paper.md."""
        return {it.claim.claim_id: self.audit(it, paper_markdown=paper_markdown) for it in items}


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

    def audit(self, item: ReviewItem, paper_markdown: str = "") -> ClaimAuditDecision:
        tx_id: str | None = None
        if self.ledger is not None:
            tx_id = self.ledger.pre_deduct(
                model=self.model,
                stage="ai_claim_cross_audit",
                estimated_cost_usd=self.estimated_cost_usd,
            )

        c = item.claim
        v = item.validation
        source_block = (
            f"论文全文 (paper.md):\n{paper_markdown[:_MAX_AUDIT_PAPER_CHARS]}\n"
            if paper_markdown.strip()
            else f"原文摘录:\n{v.source_excerpt or '(无摘录)'}\n"
        )
        system_prompt = (
            "你是 AI 架构科研知识库的独立异构二审专家。"
            "请严格对照【论文真实原文】，审核候选结论是否存在幻觉、"
            "数值/公式错引、规模边界夸大或空洞水结论。\n"
            "判定规则：\n"
            "1. 机理、核心数据、规模边界均忠实于论文原文（含等价换算）且有实质信息量 "
            "-> verdict='approve'。\n"
            "2. 存在编造/错引数据、张冠李戴、明显夸大规模边界或空洞废话 -> verdict='reject'。\n"
            "3. 原文信息不足以确定真伪或存在歧义 -> verdict='needs_human'。\n"
            "严格仅输出 JSON 对象："
            '{"verdict": "approve"|"reject"|"needs_human", '
            '"reason": "简明中文理由", "suggested_scale_boundary": "可选修正边界"}'
        )
        user_prompt = (
            f"论文 ID: {c.paper_id} | 位置: {c.source_anchor} | 类型: {c.claim_type}\n"
            f"候选机理: {c.mechanism}\n"
            f"候选结论: {c.result}\n"
            f"声称规模边界: {c.scale_boundary}\n"
            f"规则引擎提示的数值差异: {v.numeric_mismatches}\n"
            f"规则引擎提示的公式差异: {v.formula_mismatches}\n"
            f"{source_block}"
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

    def audit_paper_batch(
        self,
        items: list[ReviewItem],
        paper_markdown: str,
    ) -> dict[str, ClaimAuditDecision]:
        """Audit all claims for a single paper against the real full paper.md in ONE API call."""
        if not items:
            return {}
        if not paper_markdown.strip():
            return super().audit_paper_batch(items, paper_markdown)

        tx_id: str | None = None
        if self.ledger is not None:
            tx_id = self.ledger.pre_deduct(
                model=self.model,
                stage="ai_claim_cross_audit_batch",
                estimated_cost_usd=max(self.estimated_cost_usd, 0.01),
            )

        paper_id = items[0].claim.paper_id
        claims_payload = [
            {
                "claim_id": it.claim.claim_id,
                "claim_type": it.claim.claim_type,
                "location": it.claim.source_anchor,
                "mechanism": it.claim.mechanism,
                "result": it.claim.result,
                "scale_boundary": it.claim.scale_boundary,
                "rule_numeric_diffs": it.validation.numeric_mismatches,
            }
            for it in items
        ]
        system_prompt = (
            "你是 AI 架构科研知识库的独立异构二审专家（与抽取模型分属不同模型家族）。\n"
            "本知识库面向科研复用，核心只保留【研究思路（mechanism）→ 研究后果/收益/代价（result）"
            "→ 成立与规模边界（scale_boundary）】，低层次琐碎细节不进库。\n"
            "请严格对照【论文真实全文 paper.md】，一次性逐条审核该论文的全部候选结论：\n"
            "1. approve：包含清晰的研究思路与实质研究后果，数据/公式/规模边界忠实于原文"
            "（含合理单位/百分比等价换算），三字段均非空，且不与同篇其它过审结论高度重复。\n"
            "2. reject：编造/错引数据、论文找不到依据、张冠李戴、空字段（mechanism/result 为空）、"
            "仅描述琐碎超参/数据预处理/工程脚本细节、或与同篇结论同义重复凑数。\n"
            "3. needs_human：原文信息存在歧义，需要人工复核。\n"
            "若结论可过审但 scale_boundary 不完整，请在 suggested_scale_boundary 中精炼补全。\n"
            "严格仅输出 JSON 对象：\n"
            '{"decisions": [{"claim_id": "...", "verdict": "approve"|"reject"|"needs_human", '
            '"reason": "简明中文理由（指出对应章节/数据依据）", "suggested_scale_boundary": ""}]}'
        )
        prepared_md = prepare_paper_markdown_for_llm(
            paper_markdown, max_chars=_MAX_AUDIT_PAPER_CHARS
        )
        user_prompt = (
            f"=== 论文全文 ({paper_id} / paper.md) ===\n"
            f"{prepared_md}\n\n"
            f"=== 待审候选结论列表 ({len(items)} 条) ===\n"
            f"{json.dumps(claims_payload, ensure_ascii=False, indent=2)}\n"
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
            parsed = _BatchAuditResponse.model_validate_json(_strip_json_fence(raw))
            decisions: dict[str, ClaimAuditDecision] = {}
            for entry in parsed.decisions:
                v_clean = entry.verdict.strip().lower()
                if v_clean not in ("approve", "reject", "needs_human"):
                    v_clean = "needs_human"
                decisions[entry.claim_id.strip()] = ClaimAuditDecision(
                    verdict=v_clean,  # type: ignore[arg-type]
                    reason=entry.reason.strip() or "AI 批量全文二审完成",
                    suggested_scale_boundary=entry.suggested_scale_boundary.strip(),
                )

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
                    stage="ai_claim_cross_audit_batch",
                )
            return decisions
        except Exception:
            if self.ledger is not None and tx_id is not None:
                self.ledger.abort_transaction(
                    tx_id=tx_id,
                    model=self.model,
                    stage="ai_claim_cross_audit_batch",
                )
            raise
