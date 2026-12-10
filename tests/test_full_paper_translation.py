"""TDD tests for full-paper Chinese translation, ledger accounting, and paper_zh.md storage."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ai_arch_kb.config import SystemConfig
from ai_arch_kb.desktop.controller import DesktopController
from ai_arch_kb.ingest.paper_summary import (
    DeepSeekFullPaperTranslator,
    FullPaperTranslatorProtocol,
    split_markdown_for_translation,
)
from ai_arch_kb.ledger import BudgetLedger


class _FakeCompletions:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("simulated api failure")
        user_msg = str(kwargs["messages"][-1]["content"])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=f"[译文]\n{user_msg}"))],
            usage=SimpleNamespace(prompt_tokens=300, completion_tokens=280),
        )


class _FakeClient:
    def __init__(self, fail: bool = False) -> None:
        self.completions = _FakeCompletions(fail=fail)
        self.chat = SimpleNamespace(completions=self.completions)


class _CountingTranslator(FullPaperTranslatorProtocol):
    def __init__(self) -> None:
        self.chunk_calls = 0

    def translate_chunk(self, title: str, chunk: str, chunk_index: int, total_chunks: int) -> str:
        self.chunk_calls += 1
        return f"【中文段 {chunk_index}/{total_chunks}】\n{chunk}"


def test_split_markdown_for_translation_preserves_paragraphs_and_bounds() -> None:
    assert split_markdown_for_translation("   ", max_chars=200) == []

    p1 = "# Title\n\nFirst paragraph with $x^2 + y^2$."
    p2 = "## Method\n\n$$E = mc^2$$\n\n" + ("word " * 40)
    p3 = "## Conclusion\n\nFinal thoughts."
    md = f"{p1}\n\n{p2}\n\n{p3}"

    chunks = split_markdown_for_translation(md, max_chars=180)
    assert len(chunks) >= 2
    rejoined = "\n\n".join(chunks)
    assert "$$E = mc^2$$" in rejoined
    assert "Final thoughts." in rejoined


def test_deepseek_full_paper_translator_ledger_commit_and_abort(temp_runtime: Path) -> None:
    ledger = BudgetLedger(ledger_dir=temp_runtime / "ledger")
    fake_ok = _FakeClient(fail=False)
    translator = DeepSeekFullPaperTranslator(
        api_key="test-key",
        model="deepseek-chat",
        ledger=ledger,
        client=fake_ok,
    )
    out = translator.translate_chunk(
        title="MLA Paper",
        chunk="We propose Multi-Head Latent Attention ($d_c = 512$).",
        chunk_index=1,
        total_chunks=2,
    )
    assert "[译文]" in out
    assert "$d_c = 512$" in out
    assert ledger.get_snapshot()["total_calls"] == 1

    # Failure aborts ledger transaction cleanly
    fake_err = _FakeClient(fail=True)
    failing = DeepSeekFullPaperTranslator(
        api_key="test-key",
        model="deepseek-chat",
        ledger=ledger,
        client=fake_err,
    )
    with pytest.raises(RuntimeError, match="simulated api failure"):
        failing.translate_chunk("MLA Paper", "hello", 1, 1)


def test_controller_translate_paper_full_saves_paper_zh_md_caches_and_filters(
    temp_runtime: Path,
    temp_external_store: Path,
    sample_html: str,
) -> None:
    cfg = SystemConfig(
        runtime_root=temp_runtime,
        external_store_root=temp_external_store,
        max_cpu_threads=4,
    )
    ctrl = DesktopController(cfg)
    ctrl.initialize_system()

    html_file = temp_runtime / "p.html"
    html_file.write_text(sample_html, encoding="utf-8")
    ctrl.ingest_local_html("2502.00001", html_file)

    assert ctrl.read_paper_zh_markdown("2502.00001") == ""
    assert ctrl.get_paper_card("2502.00001")["has_zh_full"] is False
    assert ctrl.list_paper_cards(intro_filter="zh_full") == []
    assert ctrl.permissions.is_writable() is False

    stub = _CountingTranslator()
    zh_md = ctrl.translate_paper_full("2502.00001", translator=stub)
    assert ctrl.permissions.is_writable() is False
    assert "【中文段 1/" in zh_md
    assert stub.chunk_calls >= 1

    zh_file = cfg.sources_dir / "2502.00001" / "paper_zh.md"
    assert zh_file.exists()
    assert ctrl.read_paper_zh_markdown("2502.00001") == zh_md
    card_after = ctrl.get_paper_card("2502.00001")
    assert card_after["has_zh_full"] is True
    assert card_after["zh_intro"] != ""
    assert len(ctrl.list_paper_cards(intro_filter="zh_full")) == 1
    assert len(ctrl.list_paper_cards(intro_filter="no_zh_full")) == 0

    # Second call with force=False uses cached paper_zh.md (0 additional API calls)
    calls_before = stub.chunk_calls
    zh_cached = ctrl.translate_paper_full("2502.00001", translator=stub, force=False)
    assert zh_cached == zh_md
    assert stub.chunk_calls == calls_before

    # force=True re-translates and overwrites paper_zh.md
    ctrl.translate_paper_full("2502.00001", translator=stub, force=True)
    assert stub.chunk_calls > calls_before

    # Nonexistent paper fails explicitly
    with pytest.raises(FileNotFoundError):
        ctrl.translate_paper_full("nonexistent", translator=stub)
