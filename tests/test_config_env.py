"""Tests for .env loading and DeepSeek API key fallback behavior."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_arch_kb.config import load_dotenv_file


def test_load_dotenv_file_sets_unset_vars_without_overwriting_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment line\nDEEPSEEK_API_KEY=sk-from-dotenv\nTIER1_MODEL="deepseek-chat"\n',
        encoding="utf-8",
    )

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("TIER1_MODEL", "already-set-model")

    loaded = load_dotenv_file(env_file)
    assert loaded is True
    import os

    assert os.environ["DEEPSEEK_API_KEY"] == "sk-from-dotenv"
    assert os.environ["TIER1_MODEL"] == "already-set-model"
