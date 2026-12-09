"""Tests for HTML paper parsing, anchor indexing, and anomaly detection."""

from __future__ import annotations

from ai_arch_kb.ingest.html_parser import parse_paper_html


def test_parse_paper_html_extracts_anchors_and_strips_boilerplate(sample_html: str) -> None:
    result = parse_paper_html(sample_html, paper_id="2502.00001")

    # Boilerplate nav/header/footer removed from markdown
    assert "arXiv Home" not in result.markdown
    assert "Copyright arXiv 2025" not in result.markdown

    # Core content preserved
    assert "Multi-Head Latent Attention" in result.markdown
    assert "93.3%" in result.markdown

    anchor_ids = {a.anchor_id for a in result.anchors}
    assert "sec-intro" in anchor_ids
    assert "sec-method" in anchor_ids
    assert "eq-1" in anchor_ids
    assert "fig-1" in anchor_ids

    eq_anchor = next(a for a in result.anchors if a.anchor_id == "eq-1")
    assert eq_anchor.kind == "formula"
    assert "W^{DKV}" in eq_anchor.text

    fig_anchor = next(a for a in result.anchors if a.anchor_id == "fig-1")
    assert fig_anchor.kind == "figure"
    assert "128K" in fig_anchor.text


def test_parse_paper_html_flags_anomalies(sample_html: str) -> None:
    result = parse_paper_html(sample_html, paper_id="2502.00001")
    codes = {w.code for w in result.warnings}

    assert "EMPTY_SECTION" in codes
    assert "BROKEN_FORMULA" in codes
    assert "MISSING_FIGURE_REF" in codes
