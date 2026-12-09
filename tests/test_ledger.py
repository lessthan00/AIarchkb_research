"""Tests for append-only JSONL ledger, atomic snapshots, and budget circuit breakers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_arch_kb.ledger import (
    BudgetExceededError,
    BudgetLedger,
    LoopLimitExceededError,
)


def test_ledger_append_and_atomic_snapshot(temp_runtime: Path) -> None:
    ledger_dir = temp_runtime / "ledger"
    ledger = BudgetLedger(
        ledger_dir=ledger_dir,
        single_call_budget_usd=0.25,
        daily_budget_usd=1.00,
        max_fix_loops=3,
    )

    tx_id = ledger.pre_deduct(
        model="deepseek-chat",
        stage="hop1_judge",
        estimated_cost_usd=0.05,
        hop_count=1,
        loop_count=0,
    )
    ledger.commit_usage(
        tx_id=tx_id,
        input_tokens=1500,
        output_tokens=300,
        actual_cost_usd=0.02,
    )

    jsonl_path = ledger_dir / "ledger.jsonl"
    snapshot_path = ledger_dir / "snapshot.json"
    assert jsonl_path.exists()
    assert snapshot_path.exists()

    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2  # pre_deduct + commit
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    assert snapshot["daily_spent_usd"] == pytest.approx(0.02, abs=1e-6)
    assert snapshot["total_calls"] == 1


def test_single_call_and_daily_budget_circuit_breakers(temp_runtime: Path) -> None:
    ledger = BudgetLedger(
        ledger_dir=temp_runtime / "ledger",
        single_call_budget_usd=0.10,
        daily_budget_usd=0.15,
        max_fix_loops=2,
    )

    with pytest.raises(BudgetExceededError, match="single-call"):
        ledger.pre_deduct(
            model="deepseek-reasoner",
            stage="challenge",
            estimated_cost_usd=0.12,
        )

    tx1 = ledger.pre_deduct(model="deepseek-chat", stage="hop1", estimated_cost_usd=0.09)
    ledger.commit_usage(tx1, input_tokens=500, output_tokens=100, actual_cost_usd=0.09)

    with pytest.raises(BudgetExceededError, match="daily"):
        ledger.pre_deduct(model="deepseek-chat", stage="hop2", estimated_cost_usd=0.08)


def test_loop_limit_circuit_breaker(temp_runtime: Path) -> None:
    ledger = BudgetLedger(
        ledger_dir=temp_runtime / "ledger",
        single_call_budget_usd=0.50,
        daily_budget_usd=2.00,
        max_fix_loops=2,
    )

    ledger.check_loop_limit(loop_count=2)
    with pytest.raises(LoopLimitExceededError):
        ledger.check_loop_limit(loop_count=3)
