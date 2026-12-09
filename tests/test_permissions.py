"""Tests for dynamic read-only chassis permissions and agent sandbox isolation."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_arch_kb.permissions import (
    AgentSandboxError,
    AgentSandboxGuard,
    PermissionController,
    ReadOnlyChassisError,
)


def test_chassis_defaults_to_readonly_and_blocks_writes(temp_runtime: Path) -> None:
    chassis = temp_runtime / "readonly_chassis"
    chassis.mkdir(parents=True, exist_ok=True)
    controller = PermissionController(chassis)
    controller.lock()

    assert controller.is_writable() is False
    with pytest.raises(ReadOnlyChassisError):
        controller.assert_writable("direct write attempt")

    target = chassis / "protected.txt"
    with controller.writable_scope("seed file"):
        target.write_text("immutable", encoding="utf-8")

    # After exiting scope, file must be read-only on OS level too
    assert controller.is_writable() is False
    with pytest.raises(PermissionError):
        target.write_text("tampered", encoding="utf-8")


def test_writable_scope_restores_readonly_on_exception(temp_runtime: Path) -> None:
    chassis = temp_runtime / "readonly_chassis"
    chassis.mkdir(parents=True, exist_ok=True)
    controller = PermissionController(chassis)
    controller.lock()

    with pytest.raises(RuntimeError, match="boom"), controller.writable_scope("failing op"):
        assert controller.is_writable() is True
        (chassis / "partial.txt").write_text("hello", encoding="utf-8")
        raise RuntimeError("boom")

    assert controller.is_writable() is False
    with pytest.raises(PermissionError):
        (chassis / "partial.txt").write_text("overwrite after crash", encoding="utf-8")


def test_agent_sandbox_guard_enforces_workspace_only_writes(temp_runtime: Path) -> None:
    chassis = temp_runtime / "readonly_chassis"
    workspace = temp_runtime / "workspace" / "exp_001"
    ledger_dir = temp_runtime / "ledger"
    chassis.mkdir(parents=True, exist_ok=True)
    workspace.mkdir(parents=True, exist_ok=True)
    ledger_dir.mkdir(parents=True, exist_ok=True)

    guard = AgentSandboxGuard(
        readonly_chassis=chassis,
        mutable_workspace=workspace,
        protected_roots=[chassis, ledger_dir],
    )

    # Reading chassis is allowed
    guard.assert_can_read(chassis / "paper.md")

    # Writing inside mutable workspace is allowed
    guard.assert_can_write(workspace / "train.py")

    # Writing inside chassis, ledger, or outside workspace is forbidden
    with pytest.raises(AgentSandboxError):
        guard.assert_can_write(chassis / "paper.md")
    with pytest.raises(AgentSandboxError):
        guard.assert_can_write(ledger_dir / "ledger.jsonl")
    with pytest.raises(AgentSandboxError):
        guard.assert_can_write(temp_runtime / "outside.txt")
