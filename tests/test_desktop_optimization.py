"""TDD tests for desktop startup fast-path, O(N) paper card loading, pagination, and UI modules."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from ai_arch_kb.config import SystemConfig
from ai_arch_kb.desktop import app as desktop_app
from ai_arch_kb.desktop.controller import DesktopController
from ai_arch_kb.permissions import PermissionController


def test_initialize_system_skips_redundant_chmod_when_already_locked(
    temp_runtime: Path,
    temp_external_store: Path,
) -> None:
    cfg = SystemConfig(
        runtime_root=temp_runtime,
        external_store_root=temp_external_store,
        max_cpu_threads=4,
    )
    ctrl = DesktopController(cfg)
    # First init creates state file and locks chassis
    ctrl.initialize_system()
    assert ctrl.permissions.is_writable() is False

    # Second init (e.g. desktop page reload) must NOT walk chassis & call _apply_os_mode again!
    with patch.object(PermissionController, "_apply_os_mode") as mock_chmod:
        ctrl.initialize_system()
        assert mock_chmod.call_count == 0
    assert ctrl.permissions.is_writable() is False

    # If chassis was unlocked, initialize_system MUST re-lock it
    ctrl.set_chassis_writable(True, reason="test unlock")
    with patch.object(PermissionController, "_apply_os_mode") as mock_chmod:
        ctrl.initialize_system()
        assert mock_chmod.call_count == 1
    assert ctrl.permissions.is_writable() is False


def test_list_paper_cards_avoids_reading_html_and_caches_snapshots_once(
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
    for idx in range(1, 6):
        ctrl.ingest_local_html(f"2502.0000{idx}", html_file)

    # list_paper_cards must NOT call read_paper_bundle (which reads huge paper.html)
    # and must call list_github_snapshots / _load_paper_reviews at most once per call.
    with (
        patch.object(
            DesktopController,
            "read_paper_bundle",
            side_effect=AssertionError("list_paper_cards must not read full paper.html bundle"),
        ),
        patch.object(
            DesktopController,
            "list_github_snapshots",
            wraps=ctrl.list_github_snapshots,
        ) as mock_snaps,
        patch.object(
            DesktopController,
            "_load_paper_reviews",
            wraps=ctrl._load_paper_reviews,
        ) as mock_reviews,
    ):
        cards = ctrl.list_paper_cards()
        assert len(cards) == 5
        assert mock_snaps.call_count == 1
        assert mock_reviews.call_count == 1


def test_list_paper_cards_paged_pagination_and_boundaries(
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
    for idx in range(1, 8):
        pid = f"2502.0000{idx}"
        ctrl.ingest_local_html(pid, html_file)
        meta_p = cfg.sources_dir / pid / "meta.json"
        with ctrl.permissions.writable_scope("set title"):
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            meta["title"] = f"Paper Title {idx}"
            meta_p.write_text(json.dumps(meta), encoding="utf-8")

    # Page 1 of size 3 (id_desc -> 7, 6, 5)
    p1 = ctrl.list_paper_cards_paged(page=1, page_size=3, sort_by="id_desc")
    assert p1["total_all"] == 7
    assert p1["total_filtered"] == 7
    assert p1["total_pages"] == 3
    assert p1["page"] == 1
    assert [c["paper_id"] for c in p1["items"]] == ["2502.00007", "2502.00006", "2502.00005"]

    # Page 3 of size 3 (id_desc -> 1)
    p3 = ctrl.list_paper_cards_paged(page=3, page_size=3, sort_by="id_desc")
    assert [c["paper_id"] for c in p3["items"]] == ["2502.00001"]

    # Out-of-bounds page clamps cleanly to valid range
    p_high = ctrl.list_paper_cards_paged(page=99, page_size=3, sort_by="id_desc")
    assert p_high["page"] == 3
    assert [c["paper_id"] for c in p_high["items"]] == ["2502.00001"]

    p_low = ctrl.list_paper_cards_paged(page=0, page_size=3, sort_by="id_desc")
    assert p_low["page"] == 1
    assert len(p_low["items"]) == 3


def test_desktop_app_preserves_public_exports_and_katex_html() -> None:
    assert callable(desktop_app.ensure_local_katex)
    assert callable(desktop_app.render_markdown_with_math_html)
    assert callable(desktop_app.build_desktop_ui)
    assert callable(desktop_app.launch_desktop)

    html_out = desktop_app.render_markdown_with_math_html("Inline $x^2 + y^2$ and $$E = mc^2$$")
    assert "$x^2 + y^2$" in html_out
    assert "$$E = mc^2$$" in html_out


def test_render_markdown_normalizes_latexml_color_models_for_katex() -> None:
    md = (
        "$$ \\displaystyle\\boxed{\\color[rgb]{0,0,1}\\mathbf{c}_{t}^{KV}} "
        "\\displaystyle=W^{DKV}\\mathbf{h}_{t}, \\tag{41} $$\n\n"
        "Inline $\\textcolor[RGB]{255, 128, 0}{x}$ and "
        "$\\color[HTML]{1a2b3c}y$ and $\\color[gray]{0.5}z$ "
        "and $$ \\centering\\mathbf{S}_{t}\\@add@centering = 1 $$"
    )
    html_out = desktop_app.render_markdown_with_math_html(md)
    assert "\\color[rgb]" not in html_out
    assert "\\color{#0000ff}\\mathbf{c}_{t}^{KV}" in html_out
    assert "\\textcolor{#ff8000}{x}" in html_out
    assert "\\color{#1a2b3c}y" in html_out
    assert "\\color{#808080}z" in html_out
    assert "\\@add@centering" not in html_out
    assert "\\centering" not in html_out


def test_missing_figure_ref_does_not_trigger_needs_review(
    temp_runtime: Path,
    temp_external_store: Path,
) -> None:
    cfg = SystemConfig(
        runtime_root=temp_runtime,
        external_store_root=temp_external_store,
        max_cpu_threads=4,
    )
    ctrl = DesktopController(cfg)
    ctrl.initialize_system()

    # HTML that references Figure 2 without a <figure> tag, but has valid formulas and sections
    html_only_fig_ref = (
        "<html><body><article>"
        "<h1 class='ltx_title_document'>Clean Paper With Fig Ref</h1>"
        "<section id='sec-1'><h2>1 Introduction</h2>"
        "<p>As shown in Figure 2, our method converges fast with $O(N)$ complexity "
        "across long sequence benchmarks while maintaining high accuracy and low memory "
        "footprint on CPU-only evaluation setups. Extensive ablations confirm that "
        "latent projection reduces key-value cache overhead without degrading perplexity.</p>"
        "</section></article></body></html>"
    )
    f = temp_runtime / "fig_only.html"
    f.write_text(html_only_fig_ref, encoding="utf-8")
    parsed = ctrl.ingest_local_html("2608.13702", f)
    assert any(w.code == "MISSING_FIGURE_REF" for w in parsed.warnings)

    card = ctrl.get_paper_card("2608.13702")
    assert card["blocking_warning_count"] == 0
    assert card["needs_review"] is False
    assert card["format_status"] == "格式没问题"
    assert len(ctrl.list_paper_cards(review_filter="needs_review")) == 0
    assert len(ctrl.list_paper_cards(review_filter="ok")) == 1
