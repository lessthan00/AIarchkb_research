"""First-paragraph extraction and Tier-1 cached Chinese intro translation for archived papers."""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from openai import OpenAI
from pydantic import BaseModel

from ai_arch_kb.ledger import BudgetLedger
from ai_arch_kb.retrieval.multihop import validate_tier1_model

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def _strip_json_fence(raw: str) -> str:
    match = _JSON_FENCE_RE.match(raw)
    return match.group(1) if match else raw.strip()


def extract_first_paragraph(markdown: str, max_chars: int = 1200) -> str:
    """Extract the first substantive prose paragraph from converted paper Markdown."""
    cleaned = _HTML_COMMENT_RE.sub("", markdown)
    blocks = re.split(r"\n\s*\n", cleaned)
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        prose_lines = [
            ln
            for ln in lines
            if not ln.startswith("#")
            and not ln.startswith("![")
            and not ln.startswith("```")
            and not ln.startswith("|")
        ]
        if not prose_lines:
            continue
        candidate = " ".join(prose_lines).strip()
        if len(candidate) >= 24:
            return candidate[:max_chars]
    return ""


class _ZhIntroResponse(BaseModel):
    zh_intro: str


class IntroTranslatorProtocol(ABC):
    """Protocol for translating a paper's first paragraph into concise Chinese."""

    @abstractmethod
    def translate(self, title: str, first_paragraph: str) -> str:
        """Translate the English first paragraph / abstract into concise Chinese."""


class DeepSeekIntroTranslator(IntroTranslatorProtocol):
    """Tier-1 non-thinking translator (deepseek-chat + JSON Mode + ledger pre-deduct)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-chat",
        ledger: BudgetLedger | None = None,
        estimated_cost_usd: float = 0.004,
        client: Any | None = None,
    ) -> None:
        validate_tier1_model(model)
        self.model = model
        self.ledger = ledger
        self.estimated_cost_usd = estimated_cost_usd
        self.client: Any = (
            client if client is not None else OpenAI(api_key=api_key, base_url=base_url)
        )

    def translate(self, title: str, first_paragraph: str) -> str:
        tx_id: str | None = None
        if self.ledger is not None:
            tx_id = self.ledger.pre_deduct(
                model=self.model,
                stage="tier1_intro_translate",
                estimated_cost_usd=self.estimated_cost_usd,
            )

        system_prompt = (
            "You are a concise AI-architecture translator. Translate the paper's first paragraph "
            "into clear, accurate Chinese while keeping key metrics, acronyms, and model names "
            'exact. Return ONLY JSON: {"zh_intro": "..."}.'
        )
        user_prompt = f"Title: {title}\n\nFirst paragraph:\n{first_paragraph}"
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.0,
            )
            raw = response.choices[0].message.content or '{"zh_intro": ""}'
            parsed = _ZhIntroResponse.model_validate_json(_strip_json_fence(raw))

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
                    stage="tier1_intro_translate",
                )
            return parsed.zh_intro.strip()
        except Exception:
            if self.ledger is not None and tx_id is not None:
                self.ledger.abort_transaction(
                    tx_id=tx_id,
                    model=self.model,
                    stage="tier1_intro_translate",
                )
            raise


class PaperSummaryCache:
    """Atomic JSON cache for paper Chinese intros stored in staging (outside read-only chassis)."""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> dict[str, str]:
        if not self.cache_path.exists():
            return {}
        raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k): str(v) for k, v in raw.items()}
        return {}

    def _save(self, data: dict[str, str]) -> None:
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.cache_path)

    def get(self, paper_id: str) -> str:
        return self._load().get(paper_id, "")

    def set(self, paper_id: str, zh_intro: str) -> None:
        data = self._load()
        data[paper_id] = zh_intro
        self._save(data)

    def delete(self, paper_id: str) -> bool:
        data = self._load()
        if paper_id not in data:
            return False
        del data[paper_id]
        self._save(data)
        return True
