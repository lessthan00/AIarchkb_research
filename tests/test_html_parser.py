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


def test_parse_paper_html_preserves_unescaped_inline_and_display_latex() -> None:
    html = """<!DOCTYPE html>
<html><head><title>LIF Spiking Test</title></head>
<body><article>
<section id="sec-lif">
  <h2>2.2 LIF Neurons</h2>
  <p>The LIF neuron dynamics are given by</p>
  <table class="ltx_equation">
    <tr><td>
      <math id="eq-lif" display="inline"
            alttext="\\displaystyle\\tau_{RC}\\frac{dv(t)}{dt}=-v(t)+J(t)">
        <mrow><mi>τ</mi><mi>R</mi><mi>C</mi></mrow>
      </math>
    </td><td>(1)</td></tr>
  </table>
  <p>where <math alttext="v(t)" display="inline"><mi>v</mi></math> is voltage and
  <math alttext="\\tau_{RC}" display="inline"><mi>τ</mi></math> is time constant.</p>
</section>
</article></body></html>"""

    parsed = parse_paper_html(html, paper_id="1510.08829")
    # Underscores inside LaTeX must NOT be escaped to \_
    assert r"\tau_{RC}" in parsed.markdown
    assert r"\tau\_{RC}" not in parsed.markdown
    # Display equation in ltx_equation table uses $$...$$, inline uses $...$
    assert r"$$ \displaystyle\tau_{RC}\frac{dv(t)}{dt}=-v(t)+J(t) $$" in parsed.markdown
    assert "| --- |" not in parsed.markdown
    assert r"$v(t)$" in parsed.markdown
    assert r"$\tau_{RC}$" in parsed.markdown

    # Anchor text must contain clean LaTeX instead of split vertical MathML characters
    sec_anchor = next(a for a in parsed.anchors if a.anchor_id == "sec-lif")
    assert r"\tau_{RC}" in sec_anchor.text
    assert "τ R C" not in sec_anchor.text


def test_parse_paper_html_resolves_relative_img_and_svg_object_urls() -> None:
    html = """<!DOCTYPE html>
<html><head><title>Figure Media Test</title></head>
<body><article>
<section id="sec-fig">
  <h2>1 Figures</h2>
  <figure id="fig-1">
    <object data="1510.08829v1/softlif.svg" type="image/svg+xml"></object>
    <figcaption>Figure 1: Soft LIF SVG curve.</figcaption>
  </figure>
  <figure id="fig-2">
    <img src="1510.08829v1/Figures/arch.png" alt="Architecture" />
    <figcaption>Figure 2: PNG architecture diagram.</figcaption>
  </figure>
</section>
</article></body></html>"""

    parsed = parse_paper_html(
        html,
        paper_id="1510.08829",
        base_url="https://arxiv.org/html/1510.08829",
    )
    assert "https://arxiv.org/html/1510.08829v1/softlif.svg" in parsed.markdown
    assert "https://arxiv.org/html/1510.08829v1/Figures/arch.png" in parsed.markdown
