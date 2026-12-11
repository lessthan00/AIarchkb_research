"""Tier-1 automatic ClaimRecord extraction (non-thinking + JSON Mode + Pydantic + ledger)."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from ai_arch_kb.config import create_openai_client
from ai_arch_kb.ingest.validator import ClaimValidator, ReviewQueue
from ai_arch_kb.ledger import BudgetLedger
from ai_arch_kb.retrieval.multihop import validate_tier1_model
from ai_arch_kb.schemas import (
    Anchor,
    ClaimExtractionBatch,
    ClaimRecord,
    ExtractionReport,
    PaperMeta,
    ReviewItem,
    ValidationOutcome,
)

_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
_MAX_MARKDOWN_CHARS = 96_000
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_REFERENCES_HEADING_RE = re.compile(
    r"(?im)^#{1,3}\s*(?:references|bibliography|acknowledg(?:e)?ments?)\b.*$"
)
_EXCESS_BLANK_RE = re.compile(r"\n{3,}")


def prepare_paper_markdown_for_llm(
    markdown: str,
    max_chars: int = _MAX_MARKDOWN_CHARS,
) -> str:
    """Strip references/comments and preserve head+tail if still over max_chars."""
    text = _HTML_COMMENT_RE.sub("", markdown)
    ref_match = _REFERENCES_HEADING_RE.search(text)
    if ref_match is not None and ref_match.start() > 50:
        text = text[: ref_match.start()]
    text = _EXCESS_BLANK_RE.sub("\n\n", text).strip()
    if len(text) <= max_chars:
        return text
    marker = "\n\n[... middle section truncated to preserve both method and final results ...]\n\n"
    budget = max(1000, max_chars - len(marker))
    head_len = int(budget * 0.70)
    tail_len = budget - head_len
    return text[:head_len].rstrip() + marker + text[-tail_len:].lstrip()


def _strip_json_fence(raw: str) -> str:
    match = _JSON_FENCE_RE.match(raw)
    return match.group(1) if match else raw.strip()


def _format_anchor_catalog(anchors: list[Anchor]) -> str:
    substantial = [a for a in anchors if a.kind != "formula" or len(a.text.strip()) >= 25]
    selected = substantial if substantial else anchors
    lines: list[str] = []
    for a in selected:
        snippet = a.text.replace("\n", " ").strip()[:180]
        lines.append(f"- {a.anchor_id} ({a.kind}): {a.title} | {snippet}")
    return "\n".join(lines) if lines else "(No anchors available)"


class ClaimExtractorProtocol(ABC):
    """Protocol for Tier-1 candidate ClaimRecord extraction."""

    @abstractmethod
    def extract_claims(
        self,
        paper_id: str,
        title: str,
        markdown: str,
        anchors: list[Anchor],
        source_priority: int = 1,
        max_claims: int = 8,
    ) -> list[ClaimRecord]:
        """Extract candidate ClaimRecords from an archived paper."""

    @abstractmethod
    def retry_rejected_claims(
        self,
        paper_id: str,
        title: str,
        markdown: str,
        anchors: list[Anchor],
        rejected: list[tuple[ClaimRecord, ValidationOutcome]],
        source_priority: int = 1,
    ) -> list[ClaimRecord]:
        """Retry extraction once for claims rejected due to missing source_anchor."""


class DeepSeekClaimExtractor(ClaimExtractorProtocol):
    """OpenAI-compatible Tier-1 extractor (deepseek-chat, non-thinking, JSON Mode, ledger)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-chat",
        ledger: BudgetLedger | None = None,
        estimated_cost_usd: float = 0.02,
        client: Any | None = None,
        reasoning_effort: str = "",
    ) -> None:
        validate_tier1_model(model)
        self.model = model
        self.ledger = ledger
        self.estimated_cost_usd = estimated_cost_usd
        self.reasoning_effort = reasoning_effort.strip().lower()
        self.client: Any = (
            client
            if client is not None
            else create_openai_client(api_key=api_key, base_url=base_url)
        )

    def _call_json_model(
        self,
        system_prompt: str,
        user_prompt: str,
        stage: str,
        paper_id: str,
        source_priority: int,
    ) -> list[ClaimRecord]:
        tx_id: str | None = None
        if self.ledger is not None:
            tx_id = self.ledger.pre_deduct(
                model=self.model,
                stage=stage,
                estimated_cost_usd=self.estimated_cost_usd,
            )

        try:
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0.0,
            }
            if self.reasoning_effort:
                kwargs["reasoning_effort"] = self.reasoning_effort
            response = self.client.chat.completions.create(**kwargs)
            raw_content = response.choices[0].message.content or '{"claims": []}'
            batch = ClaimExtractionBatch.model_validate_json(_strip_json_fence(raw_content))

            if self.ledger is not None and tx_id is not None:
                usage: Any = response.usage
                in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                cost = (in_tok * 0.27 + out_tok * 1.10) / 1_000_000.0
                self.ledger.commit_usage(
                    tx_id=tx_id,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    actual_cost_usd=cost,
                    model=self.model,
                    stage=stage,
                )

            normalized: list[ClaimRecord] = []
            for idx, claim in enumerate(batch.claims, start=1):
                cid = claim.claim_id.strip() or f"{paper_id}-c{idx}"
                normalized.append(
                    claim.model_copy(
                        update={
                            "claim_id": cid,
                            "paper_id": paper_id,
                            "source_priority": source_priority,
                            "approved": False,
                        }
                    )
                )
            return normalized
        except Exception:
            if self.ledger is not None and tx_id is not None:
                self.ledger.abort_transaction(
                    tx_id=tx_id,
                    model=self.model,
                    stage=stage,
                )
            raise

    def extract_claims(
        self,
        paper_id: str,
        title: str,
        markdown: str,
        anchors: list[Anchor],
        source_priority: int = 1,
        max_claims: int = 8,
    ) -> list[ClaimRecord]:
        if anchors:
            anchor_rule = (
                "Every claim MUST cite an exact `source_anchor` from the provided anchor catalog. "
            )
            anchor_section = (
                "VALID ANCHOR CATALOG (source_anchor MUST be one of these IDs):\n"
                f"{_format_anchor_catalog(anchors)}\n\n"
            )
        else:
            anchor_rule = (
                "Set `source_anchor` to the concise section/table heading from the paper "
                "(e.g. 'Section 4.1' or 'Table 2'). "
            )
            anchor_section = ""

        system_prompt = (
            "You are a research-focused AI-architecture claim extractor. "
            "Your goal is to distill ONLY the paper's core RESEARCH IDEAS and their CONSEQUENCES "
            "— do NOT extract trivial hyperparameter tables, dataset preprocessing details, "
            "engineering boilerplate, or background/related-work trivia (the researcher can read "
            "the original paper for low-level details). "
            "Prefer 3 to 6 high-signal, non-redundant claims rather than padding up to max_claims. "
            "For EVERY claim, ALL THREE fields MUST be non-empty and concise (1-2 sentences each): "
            "`mechanism` = the core research idea / architectural or algorithmic change and why; "
            "`result` = the concrete consequence, empirical gain, trade-off, or failure mode "
            "with exact key numbers/formulas grounded strictly in the paper; "
            "`scale_boundary` = the exact model scale, context length, data/compute regime, or "
            "assumptions under which it holds or breaks. "
            + anchor_rule
            + "Return ONLY valid JSON matching:\n"
            '{"claims": [{"claim_id": "paper_id-c1", "paper_id": "...", '
            '"claim_type": "principle|mechanism|assumption|result|boundary", '
            '"mechanism": "...", "result": "...", "source_anchor": "SECTION_OR_ANCHOR", '
            '"scale_boundary": "...", "source_priority": 1}]}'
        )
        prepared_md = prepare_paper_markdown_for_llm(markdown, max_chars=_MAX_MARKDOWN_CHARS)
        user_prompt = (
            f"paper_id: {paper_id}\n"
            f"title: {title}\n"
            f"max_claims: {max_claims} (quality over quantity: 3-6 core ideas+consequences)\n\n"
            f"{anchor_section}"
            "PAPER MARKDOWN:\n"
            f"{prepared_md}"
        )
        return self._call_json_model(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            stage="tier1_claim_extract",
            paper_id=paper_id,
            source_priority=source_priority,
        )[:max_claims]

    def retry_rejected_claims(
        self,
        paper_id: str,
        title: str,
        markdown: str,
        anchors: list[Anchor],
        rejected: list[tuple[ClaimRecord, ValidationOutcome]],
        source_priority: int = 1,
    ) -> list[ClaimRecord]:
        system_prompt = (
            "You previously extracted claims whose `source_anchor` did not exist in anchors.json. "
            "Fix each rejected claim by selecting an EXACT valid `source_anchor` from the anchor "
            "catalog and ensuring numbers/formulas match the source excerpt. "
            "Drop any claim that cannot be grounded in a valid anchor. "
            'Return ONLY valid JSON: {"claims": [...]}.'
        )
        rejected_payload = [
            {
                "claim": c.model_dump(),
                "rejection_reason": outcome.rejection_reason,
            }
            for c, outcome in rejected
        ]
        user_prompt = (
            f"paper_id: {paper_id}\n"
            f"title: {title}\n\n"
            "VALID ANCHOR CATALOG (source_anchor MUST match one of these IDs exactly):\n"
            f"{_format_anchor_catalog(anchors)}\n\n"
            "REJECTED CLAIMS TO FIX:\n"
            f"{json.dumps(rejected_payload, ensure_ascii=False, indent=2)}\n\n"
            "PAPER MARKDOWN EXCERPT:\n"
            f"{prepare_paper_markdown_for_llm(markdown, max_chars=_MAX_MARKDOWN_CHARS)}"
        )
        return self._call_json_model(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            stage="tier1_claim_extract_retry",
            paper_id=paper_id,
            source_priority=source_priority,
        )


class ClaimExtractionPipeline:
    """Extracts claims via Tier-1, hard-validates anchors, retries missing anchors once, queues."""

    def __init__(
        self,
        extractor: ClaimExtractorProtocol,
        validator: ClaimValidator,
        review_queue: ReviewQueue,
    ) -> None:
        self.extractor = extractor
        self.validator = validator
        self.review_queue = review_queue

    def extract_from_bundle(
        self,
        bundle_dir: Path,
        max_claims: int = 8,
        full_paper_mode: bool = False,
    ) -> ExtractionReport:
        md_path = bundle_dir / "paper.md"
        anchors_path = bundle_dir / "anchors.json"
        meta_path = bundle_dir / "meta.json"
        if not md_path.exists():
            raise FileNotFoundError(f"paper.md not found in bundle: {bundle_dir}")
        if not full_paper_mode and not anchors_path.exists():
            raise FileNotFoundError(
                f"Incomplete archived paper bundle at {bundle_dir} "
                "(requires paper.md and anchors.json)"
            )

        markdown = md_path.read_text(encoding="utf-8")
        anchors = (
            [Anchor.model_validate(a) for a in json.loads(anchors_path.read_text(encoding="utf-8"))]
            if (not full_paper_mode and anchors_path.exists())
            else []
        )
        if meta_path.exists():
            meta = PaperMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
            paper_id = meta.paper_id
            title = meta.title
            source_priority = meta.source_priority
        else:
            paper_id = bundle_dir.name
            title = bundle_dir.name
            source_priority = 1

        candidates = self.extractor.extract_claims(
            paper_id=paper_id,
            title=title,
            markdown=markdown,
            anchors=anchors,
            source_priority=source_priority,
            max_claims=max_claims,
        )

        if full_paper_mode:
            report = ExtractionReport(paper_id=paper_id, total_extracted=len(candidates))
            for claim in candidates:
                clean_claim = claim
                if not clean_claim.source_anchor.strip():
                    clean_claim = clean_claim.model_copy(update={"source_anchor": "paper.md"})
                outcome = self.validator.validate_against_paper(clean_claim, markdown)
                if outcome.accepted:
                    item = self.review_queue.enqueue(clean_claim, outcome)
                    report.queued_items.append(item)
                else:
                    report.rejected_outcomes.append(outcome)
            return report

        queued_items: list[ReviewItem] = []
        rejected_pairs: list[tuple[ClaimRecord, ValidationOutcome]] = []

        for claim in candidates:
            outcome = self.validator.validate(claim, anchors)
            if outcome.accepted:
                queued_items.append(self.review_queue.enqueue(claim, outcome))
            else:
                rejected_pairs.append((claim, outcome))

        retried_count = 0
        final_rejected: list[ValidationOutcome] = []

        # Retry missing-anchor rejections at most once
        if rejected_pairs:
            retried_count = 1
            retried_claims = self.extractor.retry_rejected_claims(
                paper_id=paper_id,
                title=title,
                markdown=markdown,
                anchors=anchors,
                rejected=rejected_pairs,
                source_priority=source_priority,
            )
            for claim in retried_claims:
                outcome = self.validator.validate(claim, anchors)
                if outcome.accepted:
                    queued_items.append(self.review_queue.enqueue(claim, outcome))
                else:
                    final_rejected.append(outcome)

        return ExtractionReport(
            paper_id=paper_id,
            total_extracted=len(candidates),
            queued_items=queued_items,
            rejected_outcomes=final_rejected,
            retried_count=retried_count,
        )
