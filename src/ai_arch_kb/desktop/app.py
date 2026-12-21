"""NiceGUI + pywebview native Windows desktop control panel for AI Arch KB."""

from __future__ import annotations

import socket
from collections.abc import Callable
from typing import Any

from nicegui import app as nicegui_app
from nicegui import ui

from ai_arch_kb.desktop.controller import DesktopController
from ai_arch_kb.desktop.tabs.overview import build_overview_tab
from ai_arch_kb.desktop.tabs.papers import build_papers_tab
from ai_arch_kb.desktop.tabs.review import build_review_tab
from ai_arch_kb.desktop.tabs.search import build_search_tab
from ai_arch_kb.desktop.tabs.settings import build_settings_tab
from ai_arch_kb.desktop.tabs.workspace import build_workspace_tab
from ai_arch_kb.desktop.ui_shared import (
    UIContext,
    build_katex_head_html,
    ensure_local_katex,
    render_markdown_with_math_html,
)

__all__ = [
    "build_desktop_ui",
    "ensure_local_katex",
    "launch_desktop",
    "render_markdown_with_math_html",
]

_NAV_ITEMS: tuple[tuple[str, str, str, Callable[[UIContext], None]], ...] = (
    ("overview", "总览与体检", "dashboard", build_overview_tab),
    ("papers", "论文库与导入", "menu_book", build_papers_tab),
    ("review", "结论入库审核", "fact_check", build_review_tab),
    ("search", "检索与反方质询", "travel_explore", build_search_tab),
    ("workspace", "实验与代码对照", "science", build_workspace_tab),
    ("settings", "API 与模型配置", "tune", build_settings_tab),
)


def build_desktop_ui(controller: DesktopController) -> None:
    """Register the main NiceGUI page with left-sidebar navigation and lazy-mounted tabs."""
    katex_dir = controller.config.external_store_root / "katex"
    local_katex_prefix: str | None = None
    if ensure_local_katex(katex_dir):
        nicegui_app.add_static_files("/static/katex", str(katex_dir))
        local_katex_prefix = "/static/katex"
    katex_head_html = build_katex_head_html(local_katex_prefix)

    @ui.page("/")
    def index_page() -> None:
        controller.initialize_system(background_lock=True)
        ui.dark_mode(True)
        ui.add_head_html(katex_head_html)

        ctx = UIContext(controller=controller)
        status_labels: dict[str, Any] = {}
        active_tab: dict[str, str] = {"key": "overview"}
        mounted_tabs: set[str] = set()
        panel_containers: dict[str, Any] = {}
        nav_buttons: dict[str, Any] = {}

        def refresh_header() -> None:
            st = controller.get_status()
            writable = bool(st["chassis_writable"])
            status_labels["lock_badge"].text = (
                "底盘：可写（注意回锁）" if writable else "底盘：只读保护"
            )
            status_labels["lock_badge"].props(
                f"color={'negative' if writable else 'positive'} outline"
            )
            status_labels[
                "budget"
            ].text = f"今日预算: ${st['daily_spent_usd']:.4f} / ${st['daily_budget_usd']:.2f}"
            status_labels["claims"].text = (
                f"论文: {st['paper_count']} | "
                f"代码快照: {st['papers_pulled']}/{st['papers_with_repo']}篇 | "
                f"已入库: {st['indexed_claims']} | 待审核结论: {st['pending_reviews']}"
            )
            review_btn = nav_buttons.get("review")
            if review_btn is not None:
                pending_n = int(st["pending_reviews"])
                review_btn.text = f"结论入库审核 ({pending_n})" if pending_n > 0 else "结论入库审核"

        ctx.on("header", refresh_header)

        def _refresh_all_visible() -> None:
            refresh_header()
            ctx.emit(active_tab["key"])

        with ui.header().classes("items-center justify-between bg-slate-900 px-4 py-2"):
            with ui.row().classes("items-center gap-3"):
                ui.label("AI Arch KB 个人科研知识库").classes("text-base font-bold text-white")
                status_labels["lock_badge"] = ui.badge("底盘：只读保护", color="positive")
            with ui.row().classes("items-center gap-4"):
                status_labels["claims"] = ui.label("").classes("text-xs text-slate-300")
                status_labels["budget"] = ui.label("").classes("text-xs text-amber-300")
                ui.button(
                    "API 配置",
                    icon="tune",
                    on_click=lambda: switch_tab("settings"),
                ).props("flat dense color=sky-3 size=sm")
                ui.button("刷新", icon="refresh", on_click=_refresh_all_visible).props(
                    "flat dense color=white size=sm"
                )

        def switch_tab(target_key: str) -> None:
            active_tab["key"] = target_key
            for key, _label, _icon, builder in _NAV_ITEMS:
                container = panel_containers[key]
                btn = nav_buttons[key]
                is_active = key == target_key
                container.set_visibility(is_active)
                if is_active:
                    btn.props("color=primary unelevated")
                    if key not in mounted_tabs:
                        mounted_tabs.add(key)
                        with container:
                            builder(ctx)
                else:
                    btn.props("flat color=grey-4")

        ctx.navigate_fn = switch_tab

        with (
            ui.left_drawer(value=True, fixed=True)
            .classes("bg-slate-900/95 border-r border-slate-800 p-3 gap-1")
            .props("width=210")
        ):
            ui.label("工作台导航").classes("text-xs font-semibold text-slate-400 px-2 pb-1")
            for key, label, icon, _builder in _NAV_ITEMS:
                nav_buttons[key] = (
                    ui.button(label, icon=icon, on_click=lambda k=key: switch_tab(k))
                    .classes("w-full kb-nav-btn text-sm")
                    .props("flat align=left color=grey-4")
                )
            ui.separator().classes("my-3")
            ui.label("单机 CPU 护栏：4 线程").classes("text-xs text-slate-500 px-2")

        with ui.column().classes("w-full p-4 max-w-[1440px] mx-auto"):
            for key, _label, _icon, _builder in _NAV_ITEMS:
                panel_containers[key] = ui.column().classes("w-full gap-2")
                panel_containers[key].set_visibility(False)

        refresh_header()
        switch_tab("overview")


def _find_available_port(
    preferred_port: int, host: str = "127.0.0.1", max_tries: int = 50
) -> int:
    """Return preferred_port if free on host, otherwise the next available port."""
    for candidate in range(preferred_port, preferred_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, candidate))
                return candidate
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def launch_desktop(native: bool = True, port: int = 8765) -> None:
    """Launch the NiceGUI desktop application (Windows WebView2 native window by default)."""
    resolved_port = _find_available_port(port)
    controller = DesktopController()
    build_desktop_ui(controller)
    ui.run(
        title="AI Arch KB — 个人科研知识库与实验系统",
        native=native,
        window_size=(1360, 860),
        host="127.0.0.1",
        port=resolved_port,
        reload=False,
    )
