"""Hard claim validation (source_anchor existence + numeric/formula diff) and human review queue."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_arch_kb.config import atomic_write_text
from ai_arch_kb.schemas import (
    Anchor,
    ClaimAuditDecision,
    ClaimRecord,
    ReviewItem,
    ValidationOutcome,
)

_NUMBER_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?(?:%|(?:[xX]|[KMBT])\b)?")
_LATEX_FRAGMENT_RE = re.compile(r"\$([^$]+)\$")
_WORD_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]{3,}|[\u4e00-\u9fff]{2,}")


def extract_matching_paper_excerpts(
    paper_markdown: str,
    claim: ClaimRecord,
    max_chars: int = 1200,
) -> str:
    """Locate the most relevant real paragraphs from paper.md for a ClaimRecord."""
    if not paper_markdown.strip():
        return ""

    claim_text = f"{claim.mechanism} {claim.result} {claim.scale_boundary}"
    claim_nums = set(_NUMBER_TOKEN_RE.findall(claim_text))
    claim_words = {w.lower() for w in _WORD_TOKEN_RE.findall(claim_text)}
    anchor_hint = claim.source_anchor.strip().lower()

    blocks: list[tuple[str, str]] = []
    current_heading = ""
    for raw_block in re.split(r"\n\s*\n", paper_markdown):
        blk = raw_block.strip()
        if not blk:
            continue
        lines = blk.splitlines()
        if lines[0].lstrip().startswith("#"):
            current_heading = lines[0].lstrip("#").strip()
            body = "\n".join(lines[1:]).strip()
            if body:
                blocks.append((current_heading, body))
        else:
            blocks.append((current_heading, blk))

    if not blocks:
        return paper_markdown.strip()[:max_chars]

    scored: list[tuple[float, int, str, str]] = []
    for idx, (heading, body) in enumerate(blocks):
        if len(body) < 25:
            continue
        low_body = body.lower()
        low_head = heading.lower()
        body_nums = set(_NUMBER_TOKEN_RE.findall(body))
        num_hits = len(claim_nums & body_nums)
        word_hits = sum(1 for w in claim_words if w in low_body)
        head_bonus = 3.0 if (anchor_hint and anchor_hint in low_head) else 0.0
        score = num_hits * 4.0 + word_hits * 1.0 + head_bonus
        if score > 0:
            scored.append((score, idx, heading, body))

    if not scored:
        head, body = blocks[0]
        prefix = f"[{head}]\n" if head else ""
        return (prefix + body)[:max_chars]

    scored.sort(key=lambda t: (-t[0], t[1]))
    chosen = sorted(scored[:3], key=lambda t: t[1])
    parts: list[str] = []
    used = 0
    for _sc, _idx, heading, body in chosen:
        entry = f"[{heading}]\n{body}" if heading else body
        if used + len(entry) > max_chars and parts:
            break
        parts.append(entry[: max(200, max_chars - used)])
        used += len(parts[-1]) + 2
    return "\n\n".join(parts).strip()


def _find_parent_section_anchor(anchor_id: str, anchors: list[Anchor]) -> Anchor | None:
    """Resolve enclosing parent section anchor for leaf LaTeXML anchors like S4.SS1.p3.m9."""
    anchor_map = {a.anchor_id: a for a in anchors}
    # 1. Walk dot-delimited LaTeXML hierarchy (S4.SS1.p3.m9 -> S4.SS1.p3 -> S4.SS1 -> S4)
    parts = anchor_id.split(".")
    for end in range(len(parts) - 1, 0, -1):
        prefix = ".".join(parts[:end])
        cand = anchor_map.get(prefix)
        if cand is not None and len(cand.text.strip()) >= 80:
            return cand

    # 2. Fallback: nearest substantial section anchor in document order
    idx_pos = next((i for i, a in enumerate(anchors) if a.anchor_id == anchor_id), -1)
    if idx_pos >= 0:
        best: Anchor | None = None
        best_dist = 10**9
        for i, cand in enumerate(anchors):
            if cand.kind == "section" and len(cand.text.strip()) >= 80:
                dist = abs(i - idx_pos)
                if dist < best_dist:
                    best_dist = dist
                    best = cand
        if best is not None:
            return best
    return None


def resolve_anchor_context(
    anchor_id: str,
    anchors: list[Anchor],
    max_excerpt_chars: int = 900,
) -> tuple[str, str]:
    """Return (full_validation_text, contextual_excerpt) for an anchor, expanding leaf nodes."""
    anchor_map = {a.anchor_id: a for a in anchors}
    anchor = anchor_map.get(anchor_id)
    if anchor is None:
        return "", ""

    leaf_text = anchor.text.strip()
    is_leaf = anchor.kind == "formula" or len(leaf_text) < 120
    parent = _find_parent_section_anchor(anchor_id, anchors) if is_leaf else None

    if parent is not None and parent.anchor_id != anchor.anchor_id:
        parent_text = parent.text.strip()
        full_text = f"{parent.title} {parent_text} {anchor.title} {leaf_text}"
        # Center the excerpt window around the leaf token inside the parent section
        window = max(200, max_excerpt_chars)
        pos = parent_text.find(leaf_text) if leaf_text else -1
        if pos >= 0:
            half = window // 2
            start = max(0, pos - half)
            end = min(len(parent_text), start + window)
            if end - start < window:
                start = max(0, end - window)
            snippet = parent_text[start:end].strip()
            if start > 0:
                snippet = "..." + snippet
            if end < len(parent_text):
                snippet = snippet + "..."
        else:
            snippet = parent_text[:window].strip()
            if len(parent_text) > window:
                snippet += "..."
        header = f"[所属章节 #{parent.anchor_id}"
        if parent.title.strip():
            header += f" {parent.title.strip()}"
        header += f" | 命中锚点: {leaf_text[:80]}]\n"
        return full_text, header + snippet

    full_text = f"{anchor.title} {leaf_text}"
    excerpt = leaf_text[:max_excerpt_chars].strip()
    if len(leaf_text) > max_excerpt_chars:
        excerpt += "..."
    return full_text, excerpt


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

        source_text, source_excerpt = resolve_anchor_context(claim.source_anchor, anchors)

        claim_text = f"{claim.mechanism} {claim.result}"
        claim_numbers = set(_NUMBER_TOKEN_RE.findall(claim_text))
        source_numbers = set(_NUMBER_TOKEN_RE.findall(source_text))
        numeric_mismatches = sorted(n for n in claim_numbers if n not in source_numbers)

        claim_formulas = set(_LATEX_FRAGMENT_RE.findall(claim_text))
        formula_mismatches = sorted(f for f in claim_formulas if f not in source_text)

        return ValidationOutcome(
            claim_id=claim.claim_id,
            accepted=True,
            source_excerpt=source_excerpt,
            numeric_mismatches=numeric_mismatches,
            formula_mismatches=formula_mismatches,
        )

    def validate_against_paper(
        self,
        claim: ClaimRecord,
        paper_markdown: str,
        max_excerpt_chars: int = 1200,
    ) -> ValidationOutcome:
        """Validate a claim directly against real paper.md full text (no anchor-snippet lock)."""
        if not paper_markdown.strip():
            return ValidationOutcome(
                claim_id=claim.claim_id,
                accepted=False,
                rejection_reason="paper.md is empty; cannot validate claim against paper.",
            )
        if not claim.mechanism.strip():
            return ValidationOutcome(
                claim_id=claim.claim_id,
                accepted=False,
                rejection_reason="mechanism (research idea) is empty; rejected.",
            )
        if not claim.result.strip():
            return ValidationOutcome(
                claim_id=claim.claim_id,
                accepted=False,
                rejection_reason="result (research consequence) is empty; rejected.",
            )

        claim_text = f"{claim.mechanism} {claim.result}"
        claim_numbers = set(_NUMBER_TOKEN_RE.findall(claim_text))
        paper_numbers = set(_NUMBER_TOKEN_RE.findall(paper_markdown))
        numeric_mismatches = sorted(n for n in claim_numbers if n not in paper_numbers)

        claim_formulas = set(_LATEX_FRAGMENT_RE.findall(claim_text))
        formula_mismatches = sorted(f for f in claim_formulas if f not in paper_markdown)

        excerpt = extract_matching_paper_excerpts(
            paper_markdown,
            claim,
            max_chars=max_excerpt_chars,
        )
        return ValidationOutcome(
            claim_id=claim.claim_id,
            accepted=True,
            source_excerpt=excerpt,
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
        atomic_write_text(
            self.queue_path,
            json.dumps([i.model_dump() for i in items], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def enqueue(self, claim: ClaimRecord, validation: ValidationOutcome) -> ReviewItem:
        if not validation.accepted:
            raise ValueError(f"Cannot enqueue rejected claim {claim.claim_id}")
        items = self._load()
        items = [i for i in items if i.claim.claim_id != claim.claim_id]
        new_item = ReviewItem(claim=claim, validation=validation, approved=False)
        items.append(new_item)
        self._save(items)
        return new_item

    def enqueue_batch(
        self,
        pairs: list[tuple[ClaimRecord, ValidationOutcome]],
    ) -> list[ReviewItem]:
        """Atomically enqueue multiple validated claims in a single JSON read+write."""
        if not pairs:
            return []
        valid_pairs = [(c, v) for c, v in pairs if v.accepted]
        if not valid_pairs:
            return []
        items = self._load()
        incoming_ids = {c.claim_id for c, _v in valid_pairs}
        items = [i for i in items if i.claim.claim_id not in incoming_ids]
        created = [ReviewItem(claim=c, validation=v, approved=False) for c, v in valid_pairs]
        items.extend(created)
        self._save(items)
        return created

    def apply_audit_decisions_batch(
        self,
        claim_ids: list[str],
        decisions: dict[str, ClaimAuditDecision],
        *,
        auto_apply: bool = True,
    ) -> dict[str, Any]:
        """Atomically apply AI audit decisions for a batch of claims in ONE JSON read+write."""
        items = self._load()
        by_id = {i.claim.claim_id: i for i in items}
        approved_claims: list[ClaimRecord] = []
        rejected_ids: list[str] = []
        needs_human_ids: list[str] = []
        missing_ids: list[str] = []
        removed_ids: set[str] = set()
        now_iso = datetime.now(UTC).isoformat()

        for cid in claim_ids:
            dec = decisions.get(cid)
            if dec is None:
                missing_ids.append(cid)
                continue
            item = by_id.get(cid)
            if item is None:
                missing_ids.append(cid)
                continue
            raw_verdict = dec.verdict.strip().lower()
            if raw_verdict == "approve":
                item.ai_verdict = "approve"
            elif raw_verdict == "reject":
                item.ai_verdict = "reject"
            else:
                item.ai_verdict = "needs_human"
            item.ai_reason = dec.reason.strip()
            if auto_apply and item.ai_verdict == "approve":
                suggested = dec.suggested_scale_boundary.strip()
                if suggested:
                    item.claim.scale_boundary = suggested
                item.approved = True
                item.claim.approved = True
                item.reviewer_note = f"AI 二审过审: {item.ai_reason}"
                item.reviewed_at = now_iso
                approved_claims.append(item.claim)
            elif auto_apply and item.ai_verdict == "reject":
                removed_ids.add(cid)
                rejected_ids.append(cid)
            elif item.ai_verdict == "needs_human":
                needs_human_ids.append(cid)

        if removed_ids:
            items = [i for i in items if i.claim.claim_id not in removed_ids]
        self._save(items)
        return {
            "approved_claims": approved_claims,
            "rejected_ids": rejected_ids,
            "needs_human_ids": needs_human_ids,
            "missing_ids": missing_ids,
        }

    def update_claim_fields(
        self,
        claim_id: str,
        *,
        mechanism: str,
        result: str,
        scale_boundary: str,
    ) -> ReviewItem:
        """Update a pending claim's core research fields atomically before approval."""
        clean_mech = mechanism.strip()
        clean_res = result.strip()
        if not clean_mech:
            raise ValueError("mechanism (研究思路) must not be empty.")
        if not clean_res:
            raise ValueError("result (研究后果) must not be empty.")
        items = self._load()
        for item in items:
            if item.claim.claim_id == claim_id:
                item.claim.mechanism = clean_mech
                item.claim.result = clean_res
                item.claim.scale_boundary = scale_boundary.strip()
                self._save(items)
                return item
        raise KeyError(f"Claim '{claim_id}' not found in review queue.")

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

    def reject_all_pending(self, paper_id: str | None = None) -> int:
        """Remove all unapproved pending items (optionally filtered by paper_id)."""
        pid_filter = paper_id.strip() if paper_id and paper_id.strip() else None
        items = self._load()
        kept: list[ReviewItem] = []
        removed = 0
        for item in items:
            if not item.approved and (pid_filter is None or item.claim.paper_id == pid_filter):
                removed += 1
                continue
            kept.append(item)
        if removed > 0:
            self._save(kept)
        return removed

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

    def clear_all(self) -> int:
        """Remove all items from the review queue and return the count removed."""
        items = self._load()
        count = len(items)
        if count > 0 or self.queue_path.exists():
            self._save([])
        return count
