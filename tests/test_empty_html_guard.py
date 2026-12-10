"""TDD tests for rejecting empty/stub arXiv HTML pages during fetch and detecting them in health."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ai_arch_kb.config import SystemConfig
from ai_arch_kb.desktop.controller import DesktopController
from ai_arch_kb.ingest.arxiv_fetcher import (
    _download_html_with_fallback,
    validate_fetched_html,
)


def test_validate_fetched_html_rejects_empty_stub_and_pdf_wrapper_pages(
    sample_html: str,
) -> None:
    # Real paper HTML passes
    ok, reason = validate_fetched_html(sample_html, paper_id="2502.00001")
    assert ok is True
    assert reason == ""

    # ar5iv \includepdf stub page rejected
    pdf_stub = (
        "<html><body><article><h1>Untitled Document</h1>"
        "<p>See pages 1-last of <a href='0_adam_main.pdf'>0_adam_main.pdf</a></p>"
        "</article></body></html>"
    )
    ok_stub, reason_stub = validate_fetched_html(pdf_stub, paper_id="1412.6980")
    assert ok_stub is False
    assert "stub" in reason_stub.lower() or "short" in reason_stub.lower()

    # arXiv "No HTML for ..." 200 OK placeholder rejected
    no_html = "<html><body><h1>No HTML for 1707.06347</h1><p>Not available.</p></body></html>"
    ok_no, _ = validate_fetched_html(no_html, paper_id="1707.06347")
    assert ok_no is False

    # Completely blank HTML rejected
    ok_blank, _ = validate_fetched_html("<html><body></body></html>", paper_id="0000.00000")
    assert ok_blank is False


def test_download_html_with_fallback_skips_stub_and_uses_valid_ar5iv(
    sample_html: str,
) -> None:
    stub_resp = SimpleNamespace(
        status_code=200,
        text="<html><body><p>See pages 1-last of main.pdf</p></body></html>",
        request=None,
        raise_for_status=lambda: None,
    )
    valid_resp = SimpleNamespace(
        status_code=200,
        text=sample_html,
        request=None,
        raise_for_status=lambda: None,
    )

    with patch("ai_arch_kb.ingest.arxiv_fetcher.httpx.get", side_effect=[stub_resp, valid_resp]):
        url, html = _download_html_with_fallback("2502.00001", max_retries=1, backoff_seconds=0.0)
        assert "ar5iv" in url
        assert "Multi-Head Latent Attention" in html


def test_download_html_with_fallback_raises_when_all_sources_are_empty_stubs() -> None:
    stub_resp = SimpleNamespace(
        status_code=200,
        text="<html><body><p>See pages 1-last of ppo-min.pdf</p></body></html>",
        request=None,
        raise_for_status=lambda: None,
    )
    with (
        patch("ai_arch_kb.ingest.arxiv_fetcher.httpx.get", side_effect=[stub_resp, stub_resp]),
        pytest.raises(RuntimeError, match="Failed to fetch valid HTML"),
    ):
        _download_html_with_fallback("1707.06347", max_retries=1, backoff_seconds=0.0)


def test_health_check_and_paper_card_flag_existing_stub_papers(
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

    good_file = temp_runtime / "good.html"
    good_file.write_text(sample_html, encoding="utf-8")
    ctrl.ingest_local_html("2502.00001", good_file)

    stub_file = temp_runtime / "stub.html"
    stub_file.write_text(
        "<html><body><article><h1>Untitled Document</h1>"
        "<p>See pages 1-last of 0_adam_main.pdf</p></article></body></html>",
        encoding="utf-8",
    )
    ctrl.ingest_local_html("1412.6980", stub_file)

    stub_card = ctrl.get_paper_card("1412.6980")
    assert stub_card["is_empty_stub"] is True
    assert stub_card["needs_review"] is True

    good_card = ctrl.get_paper_card("2502.00001")
    assert good_card["is_empty_stub"] is False

    health = ctrl.run_health_check()
    assert health.empty_or_stub_papers == ["1412.6980"]
