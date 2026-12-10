"""Dynamic OS-level read-only chassis permissions and agent sandbox isolation."""

from __future__ import annotations

import json
import os
import stat
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path


class ReadOnlyChassisError(PermissionError):
    """Raised when a write is attempted while the read-only chassis is locked."""


class AgentSandboxError(PermissionError):
    """Raised when an agent attempts to write outside its mutable experiment workspace."""


def _set_file_writable(path: Path, writable: bool) -> None:
    if not path.exists() or path.is_symlink():
        return
    try:
        current = path.stat().st_mode
        if writable:
            os.chmod(path, current | stat.S_IWRITE | stat.S_IREAD)
        else:
            os.chmod(
                path, (current & ~stat.S_IWRITE & ~stat.S_IWGRP & ~stat.S_IWOTH) | stat.S_IREAD
            )
    except OSError:
        # Directory read-only bits behave differently on Windows; files are strictly enforced.
        pass


class PermissionController:
    """Controls dynamic read-only / writable switching for the chassis directory."""

    STATE_FILENAME = ".chassis_permission.json"

    def __init__(self, chassis_root: Path) -> None:
        self.chassis_root = chassis_root.resolve()
        self._state_path = self.chassis_root.parent / self.STATE_FILENAME
        self._lock = threading.RLock()
        self._active_scopes = 0

    def _write_state(self, writable: bool, reason: str) -> None:
        with self._lock:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "chassis_root": str(self.chassis_root),
                "writable": writable,
                "reason": reason,
                "updated_at": datetime.now(UTC).isoformat(),
            }
            tmp = self._state_path.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp, self._state_path)

    def is_writable(self) -> bool:
        if not self._state_path.exists():
            return False
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
            return bool(data.get("writable", False))
        except (OSError, ValueError):
            return False

    def assert_writable(self, operation: str = "write") -> None:
        if not self.is_writable():
            raise ReadOnlyChassisError(
                f"Read-only chassis is LOCKED; refused operation: {operation}"
            )

    def _apply_os_mode(self, writable: bool, roots: Sequence[Path] | None = None) -> None:
        targets = list(roots) if roots is not None else [self.chassis_root]
        for target in targets:
            if not target.exists():
                continue
            if target.is_file():
                _set_file_writable(target, writable)
                continue
            for root, _dirs, files in os.walk(target):
                root_path = Path(root)
                for name in files:
                    _set_file_writable(root_path / name, writable)

    def unlock(self, reason: str = "manual unlock") -> None:
        self.chassis_root.mkdir(parents=True, exist_ok=True)
        self._apply_os_mode(writable=True)
        self._write_state(writable=True, reason=reason)

    def lock(self, reason: str = "default read-only lock") -> None:
        self.chassis_root.mkdir(parents=True, exist_ok=True)
        self._apply_os_mode(writable=False)
        self._write_state(writable=False, reason=reason)

    def ensure_locked(
        self,
        reason: str = "default read-only lock",
        background_os_chmod: bool = False,
    ) -> None:
        """Lock chassis only if not already locked, avoiding startup UI freezes."""
        self.chassis_root.mkdir(parents=True, exist_ok=True)
        if self._state_path.exists() and not self.is_writable():
            return
        if background_os_chmod:
            self._write_state(writable=False, reason=reason)
            threading.Thread(
                target=self._apply_os_mode,
                kwargs={"writable": False},
                daemon=True,
            ).start()
            return
        self.lock(reason=reason)

    @contextmanager
    def writable_scope(
        self,
        reason: str,
        target_paths: Sequence[Path] | None = None,
    ) -> Iterator[None]:
        """Temporarily unlock chassis (or specific target_paths) for a write, always re-locking."""
        with self._lock:
            was_writable = self.is_writable() and self._active_scopes == 0
            self._active_scopes += 1
            if not was_writable:
                self.chassis_root.mkdir(parents=True, exist_ok=True)
                if target_paths is not None:
                    self._apply_os_mode(writable=True, roots=target_paths)
                    self._write_state(writable=True, reason=reason)
                else:
                    self.unlock(reason=reason)
        try:
            yield
        finally:
            with self._lock:
                self._active_scopes = max(0, self._active_scopes - 1)
                if not was_writable:
                    if target_paths is not None:
                        self._apply_os_mode(writable=False, roots=target_paths)
                        if self._active_scopes == 0:
                            self._write_state(writable=False, reason=f"auto-lock after: {reason}")
                    elif self._active_scopes == 0:
                        self.lock(reason=f"auto-lock after: {reason}")


def _is_within(target: Path, root: Path) -> bool:
    try:
        target.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


class AgentSandboxGuard:
    """Hard isolation guard for Agent runtime file access."""

    def __init__(
        self,
        readonly_chassis: Path,
        mutable_workspace: Path,
        protected_roots: Sequence[Path] | None = None,
    ) -> None:
        self.readonly_chassis = readonly_chassis.resolve()
        self.mutable_workspace = mutable_workspace.resolve()
        self.protected_roots = [p.resolve() for p in (protected_roots or [readonly_chassis])]

    def assert_can_read(self, path: Path) -> None:
        resolved = path.resolve()
        if _is_within(resolved, self.readonly_chassis) or _is_within(
            resolved, self.mutable_workspace
        ):
            return
        raise AgentSandboxError(f"Agent read denied outside chassis/workspace: {resolved}")

    def assert_can_write(self, path: Path) -> None:
        resolved = path.resolve()
        for protected in self.protected_roots:
            if _is_within(resolved, protected):
                raise AgentSandboxError(f"Agent write denied on protected path: {resolved}")
        if not _is_within(resolved, self.mutable_workspace):
            raise AgentSandboxError(
                f"Agent write denied outside mutable workspace ({self.mutable_workspace}): "
                f"{resolved}"
            )
