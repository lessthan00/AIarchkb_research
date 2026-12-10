"""Hard claim validation (source_anchor existence + numeric/formula diff) and human review queue."""

from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path

from ai_arch_kb.schemas import Anchor, ClaimRecord, ReviewItem, ValidationOutcome

_NUMBER_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?(?:%|(?:[xX]|[KMBT])\b)?")
_LATEX_FRAGMENT_RE = re.compile(r"\$([^$]+)\$")


class ClaimValidator:
    """Enforces hard anchor existence and highlights numeric/formula discrepancies."""

    def validate(self, claim: ClaimRecord, anchors: list[Anchor]) -> ValidationOutcome:
        anchor_map = {a.anchor_id: a for a in anchors}
        if claim.source_anchor not in anchor_map:
            return ValidationOutcome(
                claim_id=claim.claim_id,
                accepted=False,
                rejection_reason=(
                    f"source_anchor '{claim.source_anchor}' does not exist in anchors.json; "
                    "rejected before human review queue."
                ),
            )

        anchor = anchor_map[claim.source_anchor]
        source_text = f"{anchor.title} {anchor.text}"

        claim_text = f"{claim.mechanism} {claim.result}"
        claim_numbers = set(_NUMBER_TOKEN_RE.findall(claim_text))
        source_numbers = set(_NUMBER_TOKEN_RE.findall(source_text))
        numeric_mismatches = sorted(n for n in claim_numbers if n not in source_numbers)

        claim_formulas = set(_LATEX_FRAGMENT_RE.findall(claim_text))
        formula_mismatches = sorted(f for f in claim_formulas if f not in source_text)

        return ValidationOutcome(
            claim_id=claim.claim_id,
            accepted=True,
            source_excerpt=anchor.text[:500],
            numeric_mismatches=numeric_mismatches,
            formula_mismatches=formula_mismatches,
        )


class ReviewQueue:
    """Staging queue for human review before committing claims to the read-only LanceDB chassis."""

    def __init__(self, queue_path: Path) -> None:
        self.queue_path = queue_path
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> list[ReviewItem]:
        if not self.queue_path.exists():
            return []
        raw = json.loads(self.queue_path.read_text(encoding="utf-8"))
        return [ReviewItem.model_validate(item) for item in raw]

    def _save(self, items: list[ReviewItem]) -> None:
        tmp = self.queue_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps([i.model_dump() for i in items], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp, self.queue_path)

    def enqueue(self, claim: ClaimRecord, validation: ValidationOutcome) -> ReviewItem:
        if not validation.accepted:
            raise ValueError(f"Cannot enqueue rejected claim {claim.claim_id}")
        items = self._load()
        items = [i for i in items if i.claim.claim_id != claim.claim_id]
        new_item = ReviewItem(claim=claim, validation=validation, approved=False)
        items.append(new_item)
        self._save(items)
        return new_item

    def approve(self, claim_id: str, reviewer_note: str = "") -> ReviewItem:
        items = self._load()
        for item in items:
            if item.claim.claim_id == claim_id:
                item.approved = True
                item.claim.approved = True
                item.reviewer_note = reviewer_note
                item.reviewed_at = datetime.now(UTC).isoformat()
                self._save(items)
                return item
        raise KeyError(f"Claim not found in review queue: {claim_id}")

    def reject(self, claim_id: str) -> bool:
        items = self._load()
        kept = [i for i in items if i.claim.claim_id != claim_id]
        if len(kept) == len(items):
            return False
        self._save(kept)
        return True

    def annotate_ai_audit(self, claim_id: str, verdict: str, reason: str) -> ReviewItem:
        items = self._load()
        for item in items:
            if item.claim.claim_id == claim_id:
                item.ai_verdict = verdict  # type: ignore[assignment]
                item.ai_reason = reason.strip()
                self._save(items)
                return item
        raise KeyError(f"Claim not found in review queue: {claim_id}")

    def list_all(self) -> list[ReviewItem]:
        return self._load()

    def list_approved(self) -> list[ReviewItem]:
        return [i for i in self._load() if i.approved]
