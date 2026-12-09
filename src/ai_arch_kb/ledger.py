"""Append-only JSONL ledger + atomic snapshot with budget and loop circuit breakers."""

from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_arch_kb.schemas import LedgerEvent


class BudgetExceededError(RuntimeError):
    """Raised when a single-call or daily API budget limit would be exceeded."""


class LoopLimitExceededError(RuntimeError):
    """Raised when automatic retry / fix loops exceed the configured limit."""


class BudgetLedger:
    """Pre-deducting cost & loop ledger using append-only JSONL + atomic snapshot."""

    def __init__(
        self,
        ledger_dir: Path,
        single_call_budget_usd: float = 0.25,
        daily_budget_usd: float = 2.00,
        max_fix_loops: int = 3,
    ) -> None:
        self.ledger_dir = ledger_dir
        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.ledger_dir / "ledger.jsonl"
        self.snapshot_path = self.ledger_dir / "snapshot.json"
        self.single_call_budget_usd = single_call_budget_usd
        self.daily_budget_usd = daily_budget_usd
        self.max_fix_loops = max_fix_loops

    @staticmethod
    def _today() -> str:
        return datetime.now(UTC).strftime("%Y-%m-%d")

    def _append_event(self, event: LedgerEvent) -> None:
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(event.model_dump_json() + "\n")

    def _read_events(self) -> list[LedgerEvent]:
        if not self.jsonl_path.exists():
            return []
        events: list[LedgerEvent] = []
        for line in self.jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                events.append(LedgerEvent.model_validate_json(line))
        return events

    def _compute_snapshot(self) -> dict[str, Any]:
        today = self._today()
        events = self._read_events()
        pending: dict[str, float] = {}
        daily_spent = 0.0
        total_calls = 0
        total_input_tokens = 0
        total_output_tokens = 0

        for ev in events:
            if ev.day != today:
                continue
            if ev.event_type == "pre_deduct":
                pending[ev.tx_id] = ev.estimated_cost_usd
            elif ev.event_type == "commit":
                pending.pop(ev.tx_id, None)
                daily_spent += ev.actual_cost_usd
                total_calls += 1
                total_input_tokens += ev.input_tokens
                total_output_tokens += ev.output_tokens
            elif ev.event_type == "abort":
                pending.pop(ev.tx_id, None)

        daily_reserved = sum(pending.values())
        return {
            "day": today,
            "daily_spent_usd": round(daily_spent, 6),
            "daily_reserved_usd": round(daily_reserved, 6),
            "daily_budget_usd": self.daily_budget_usd,
            "single_call_budget_usd": self.single_call_budget_usd,
            "total_calls": total_calls,
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "updated_at": datetime.now(UTC).isoformat(),
        }

    def _write_snapshot_atomic(self, snapshot: dict[str, Any]) -> None:
        tmp_path = self.snapshot_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.snapshot_path)

    def get_snapshot(self) -> dict[str, Any]:
        snapshot = self._compute_snapshot()
        self._write_snapshot_atomic(snapshot)
        return snapshot

    def check_loop_limit(self, loop_count: int) -> None:
        if loop_count > self.max_fix_loops:
            raise LoopLimitExceededError(
                f"Auto-fix loop count {loop_count} exceeds max_fix_loops={self.max_fix_loops}"
            )

    def pre_deduct(
        self,
        model: str,
        stage: str,
        estimated_cost_usd: float,
        hop_count: int = 0,
        loop_count: int = 0,
    ) -> str:
        self.check_loop_limit(loop_count)
        if estimated_cost_usd > self.single_call_budget_usd:
            raise BudgetExceededError(
                f"Estimated cost ${estimated_cost_usd:.4f} exceeds single-call budget "
                f"${self.single_call_budget_usd:.4f}"
            )

        snap = self._compute_snapshot()
        projected = float(snap["daily_spent_usd"]) + float(snap["daily_reserved_usd"])
        if projected + estimated_cost_usd > self.daily_budget_usd:
            raise BudgetExceededError(
                f"Projected daily cost ${projected + estimated_cost_usd:.4f} exceeds "
                f"daily budget ${self.daily_budget_usd:.4f}"
            )

        tx_id = uuid.uuid4().hex[:12]
        self._append_event(
            LedgerEvent(
                tx_id=tx_id,
                event_type="pre_deduct",
                model=model,
                stage=stage,
                estimated_cost_usd=estimated_cost_usd,
                hop_count=hop_count,
                loop_count=loop_count,
            )
        )
        self._write_snapshot_atomic(self._compute_snapshot())
        return tx_id

    def commit_usage(
        self,
        tx_id: str,
        input_tokens: int,
        output_tokens: int,
        actual_cost_usd: float,
        model: str = "",
        stage: str = "",
    ) -> None:
        self._append_event(
            LedgerEvent(
                tx_id=tx_id,
                event_type="commit",
                model=model,
                stage=stage,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                actual_cost_usd=actual_cost_usd,
            )
        )
        self._write_snapshot_atomic(self._compute_snapshot())

    def abort_transaction(self, tx_id: str, model: str = "", stage: str = "") -> None:
        self._append_event(
            LedgerEvent(
                tx_id=tx_id,
                event_type="abort",
                model=model,
                stage=stage,
            )
        )
        self._write_snapshot_atomic(self._compute_snapshot())
