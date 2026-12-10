"""NiceGUI + pywebview native Windows desktop control panel for AI Arch KB."""

from __future__ import annotations

import html as html_lib
import json
import os
import re
from pathlib import Path
from typing import Any

import httpx
import markdown2
from nicegui import app as nicegui_app
from nicegui import run, ui

from ai_arch_kb.desktop.controller import DesktopController
from ai_arch_kb.schemas import ClaimRecord
from ai_arch_kb.workspace.code_search import format_code_reference_markdown

_DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"(?<!\\)\$(?!\$)(.+?)(?<!\\)\$")

_KATEX_FILES: tuple[str, ...] = (
    "katex.min.css",
    "katex.min.js",
    "contrib/auto-render.min.js",
)
_KATEX_CDN_BASES: tuple[str, ...] = (
    "https://registry.npmmirror.com/katex/0.16.11/files/dist",
    "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist",
    "https://unpkg.com/katex@0.16.11/dist",
)


def ensure_local_katex(katex_dir: Path) -> bool:
    """Download and cache minimal KaTeX CSS/JS locally so math renders offline & instantly."""
    if all((katex_dir / rel).exists() for rel in _KATEX_FILES):
        return True
    katex_dir.mkdir(parents=True, exist_ok=True)
    for base in _KATEX_CDN_BASES:
        try:
            for rel in _KATEX_FILES:
                dest = katex_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                resp = httpx.get(f"{base}/{rel}", timeout=10.0, follow_redirects=True)
                resp.raise_for_status()
                dest.write_bytes(resp.content)
            # Also download woff2 fonts referenced in katex.min.css for crisp rendering
            css_text = (katex_dir / "katex.min.css").read_text(encoding="utf-8")
            font_names = sorted(set(re.findall(r"fonts/(KaTeX_[^)'\"]+\.woff2)", css_text)))
            fonts_dir = katex_dir / "fonts"
            fonts_dir.mkdir(parents=True, exist_ok=True)
            for fname in font_names:
                fdest = fonts_dir / fname
                if not fdest.exists():
                    fresp = httpx.get(f"{base}/fonts/{fname}", timeout=10.0, follow_redirects=True)
                    if fresp.status_code == 200:
                        fdest.write_bytes(fresp.content)
            return True
        except Exception:
            continue
    return False


def _build_katex_head_html(local_prefix: str | None) -> str:
    base = local_prefix.rstrip("/") if local_prefix else _KATEX_CDN_BASES[0]
    return f"""
<link rel="stylesheet" href="{base}/katex.min.css">
<script src="{base}/katex.min.js"></script>
<script src="{base}/contrib/auto-render.min.js"></script>
<style>
  body, .q-card, .kb-selectable, .kb-selectable * {{
    user-select: text !important;
    -webkit-user-select: text !important;
  }}
  .kb-math-view {{ line-height: 1.75; font-size: 0.94rem; }}
  .kb-math-view h1 {{ font-size: 1.35rem; font-weight: 700; margin: 0.8rem 0 0.4rem; }}
  .kb-math-view h2 {{ font-size: 1.15rem; font-weight: 600; margin: 0.7rem 0 0.3rem; }}
  .kb-math-view h3 {{ font-size: 1.02rem; font-weight: 600; margin: 0.5rem 0 0.2rem; }}
  .kb-math-view p {{ margin: 0.45rem 0; }}
  .kb-math-view table {{ border-collapse: collapse; margin: 0.5rem 0; width: 100%; }}
  .kb-math-view th, .kb-math-view td {{ border: 1px solid #334155; padding: 0.35rem 0.5rem; }}
  .kb-math-view code {{ background: #1e293b; padding: 0.1rem 0.3rem; border-radius: 0.25rem; }}
  .kb-math-view img {{
    max-width: 100%;
    height: auto;
    background: #ffffff;
    padding: 8px;
    border-radius: 6px;
    margin: 0.6rem 0;
    display: block;
  }}
</style>
<script>
window.kbRenderMath = function() {{
  if (typeof renderMathInElement !== 'function') {{
    setTimeout(window.kbRenderMath, 150);
    return;
  }}
  document.querySelectorAll('.kb-math-target').forEach(function(el) {{
    if (el.dataset.kbMathRendering === '1') return;
    el.dataset.kbMathRendering = '1';
    try {{
      renderMathInElement(el, {{
        delimiters: [
          {{left: '$$', right: '$$', display: true}},
          {{left: '$', right: '$', display: false}},
          {{left: '\\\\(', right: '\\\\)', display: false}},
          {{left: '\\\\[', right: '\\\\]', display: true}}
        ],
        throwOnError: false,
        strict: false
      }});
    }} finally {{
      el.dataset.kbMathRendering = '0';
    }}
  }});
}};
document.addEventListener('DOMContentLoaded', function() {{
  window.kbRenderMath();
  var observer = new MutationObserver(function() {{
    clearTimeout(window._kbMathTimer);
    window._kbMathTimer = setTimeout(window.kbRenderMath, 60);
  }});
  observer.observe(document.body, {{ childList: true, subtree: true }});
}});
</script>
"""


def render_markdown_with_math_html(md_text: str) -> str:
    """Convert Markdown to HTML while protecting $$...$$ and $...$ LaTeX from markdown2."""
    placeholders: dict[str, str] = {}

    def _stash_display(match: re.Match[str]) -> str:
        key = f"KBRENDERMATH{len(placeholders)}END"
        escaped = html_lib.escape(match.group(1), quote=False)
        placeholders[key] = f"$${escaped}$$"
        return key

    def _stash_inline(match: re.Match[str]) -> str:
        key = f"KBRENDERMATH{len(placeholders)}END"
        escaped = html_lib.escape(match.group(1), quote=False)
        placeholders[key] = f"${escaped}$"
        return key

    protected = _DISPLAY_MATH_RE.sub(_stash_display, md_text)
    protected = _INLINE_MATH_RE.sub(_stash_inline, protected)
    rendered = str(
        markdown2.markdown(
            protected,
            extras=["fenced-code-blocks", "tables"],
        )
    )
    for key, val in placeholders.items():
        rendered = rendered.replace(key, val)
    return rendered


def build_desktop_ui(controller: DesktopController) -> None:
    """Register the main NiceGUI page with 5 operational tabs."""
    katex_dir = controller.config.external_store_root / "katex"
    local_katex_prefix: str | None = None
    if ensure_local_katex(katex_dir):
        nicegui_app.add_static_files("/static/katex", str(katex_dir))
        local_katex_prefix = "/static/katex"
    katex_head_html = _build_katex_head_html(local_katex_prefix)

    @ui.page("/")
    def index_page() -> None:
        controller.initialize_system()
        ui.dark_mode(True)
        ui.add_head_html(katex_head_html)

        status_labels: dict[str, Any] = {}

        def refresh_header() -> None:
            st = controller.get_status()
            writable = bool(st["chassis_writable"])
            status_labels["lock_badge"].text = (
                "底盘状态：可写（注意及时回锁）" if writable else "底盘状态：只读保护"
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
                f"已入库结论: {st['indexed_claims']} | 待审阅: {st['pending_reviews']}"
            )

        with ui.header().classes("items-center justify-between bg-slate-900 px-4 py-2"):
            with ui.row().classes("items-center gap-3"):
                ui.label("AI Arch KB 个人科研知识库").classes("text-lg font-bold text-white")
                status_labels["lock_badge"] = ui.badge("底盘状态：只读保护", color="positive")
            with ui.row().classes("items-center gap-4"):
                status_labels["claims"] = ui.label("").classes("text-sm text-slate-300")
                status_labels["budget"] = ui.label("").classes("text-sm text-amber-300")
                ui.button("刷新", on_click=refresh_header).props("flat dense color=white")

        with ui.tabs().classes("w-full bg-slate-800 text-slate-200") as tabs:
            tab_overview = ui.tab("总览与权限")
            tab_ingest = ui.tab("论文入库与对照")
            tab_review = ui.tab("人工审阅队列")
            tab_search = ui.tab("检索与多跳")
            tab_exp = ui.tab("实验工作区")

        with ui.tab_panels(tabs, value=tab_overview).classes("w-full p-4"):
            # --- Tab 1: Overview & Dynamic Permission Switch ---
            with ui.tab_panel(tab_overview):
                with ui.card().classes("w-full max-w-4xl"):
                    ui.label("动态权限治理（只读底盘开关）").classes("text-base font-semibold")
                    ui.label(
                        "默认保持只读锁定；仅在需要手动维护底盘时开启，入库与审阅操作会自动临时放权并回锁。"
                    ).classes("text-xs text-slate-400")

                    def on_perm_toggle(e: Any) -> None:
                        controller.set_chassis_writable(bool(e.value), reason="desktop UI toggle")
                        refresh_header()
                        ui.notify(
                            "底盘已切换为可写" if e.value else "底盘已恢复只读保护",
                            type="warning" if e.value else "positive",
                        )

                    ui.switch(
                        "解锁只读底盘（允许写入）",
                        value=controller.get_status()["chassis_writable"],
                        on_change=on_perm_toggle,
                    )

                with ui.card().classes("w-full max-w-4xl mt-4"):
                    ui.label("API Key 与模型配置（写入本地 .env，立即生效）").classes(
                        "text-base font-semibold"
                    )
                    ui.label(
                        "配置保存在项目根目录 .env（已被 .gitignore 忽略，不会提交到 Git）。"
                        "三档 Key 留空时默认复用 DeepSeek Key。"
                    ).classes("text-xs text-slate-400")
                    api_cfg = controller.get_api_settings()
                    with ui.row().classes("w-full gap-3"):
                        ds_key_in = ui.input(
                            "DEEPSEEK_API_KEY（一档/二档，三档默认回退）",
                            value=api_cfg["DEEPSEEK_API_KEY"],
                            password=True,
                            password_toggle_button=True,
                        ).classes("flex-1")
                        ds_url_in = ui.input(
                            "DEEPSEEK_BASE_URL",
                            value=api_cfg["DEEPSEEK_BASE_URL"],
                        ).classes("w-72")
                        t1_model_in = ui.input(
                            "一档模型 (TIER1_MODEL)",
                            value=api_cfg["TIER1_MODEL"],
                        ).classes("w-44")
                    with ui.row().classes("w-full gap-3"):
                        t3_key_in = ui.input(
                            "TIER3_API_KEY（可选独立三档 Key）",
                            value=api_cfg["TIER3_API_KEY"],
                            password=True,
                            password_toggle_button=True,
                        ).classes("flex-1")
                        t3_url_in = ui.input(
                            "TIER3_BASE_URL",
                            value=api_cfg["TIER3_BASE_URL"],
                        ).classes("w-72")
                        t3_model_in = ui.input(
                            "三档模型 (TIER3_MODEL)",
                            value=api_cfg["TIER3_MODEL"],
                        ).classes("w-44")
                    with ui.row().classes("w-full gap-3 items-center"):
                        oai_key_in = ui.input(
                            "OPENAI_API_KEY（可选，阶段 2 Embedding）",
                            value=api_cfg["OPENAI_API_KEY"],
                            password=True,
                            password_toggle_button=True,
                        ).classes("flex-1")
                        single_budget_in = ui.input(
                            "单次预算上限 (USD)",
                            value=api_cfg["SINGLE_CALL_BUDGET_USD"],
                        ).classes("w-40")
                        daily_budget_in = ui.input(
                            "单日预算上限 (USD)",
                            value=api_cfg["DAILY_BUDGET_USD"],
                        ).classes("w-40")

                    def save_api_cfg() -> None:
                        try:
                            saved = controller.update_api_settings(
                                {
                                    "DEEPSEEK_API_KEY": ds_key_in.value or "",
                                    "DEEPSEEK_BASE_URL": ds_url_in.value or "",
                                    "TIER1_MODEL": t1_model_in.value or "deepseek-chat",
                                    "TIER3_API_KEY": t3_key_in.value or "",
                                    "TIER3_BASE_URL": t3_url_in.value or "",
                                    "TIER3_MODEL": t3_model_in.value or "deepseek-reasoner",
                                    "OPENAI_API_KEY": oai_key_in.value or "",
                                    "SINGLE_CALL_BUDGET_USD": single_budget_in.value or "0.25",
                                    "DAILY_BUDGET_USD": daily_budget_in.value or "2.00",
                                }
                            )
                            refresh_status_md()
                            refresh_header()
                            ui.notify(f"API 配置已写入 {saved} 并立即生效", type="positive")
                        except Exception as exc:
                            ui.notify(f"保存配置失败: {exc}", type="negative")

                    ui.button("保存 API 配置到 .env", on_click=save_api_cfg).props("color=primary")

                with ui.card().classes("w-full max-w-4xl mt-4"):
                    ui.label("系统路径与运行状态").classes("text-base font-semibold")
                    sys_status_md = ui.markdown("")

                    def refresh_status_md() -> None:
                        st = controller.get_status()
                        ds_status = (
                            "已配置" if st["deepseek_configured"] else "未配置（可在上方填写）"
                        )
                        t3_status = "已就绪" if st["tier3_configured"] else "未配置"
                        sys_status_md.set_content(
                            f"- **运行时目录 (`AI_ARCH_KB_ROOT`)**: `{st['runtime_root']}`\n"
                            f"- **外置大文件目录 (`external_store`)**: "
                            f"`{st['external_store_root']}`\n"
                            f"- **DeepSeek 一档/二档 Key**: {ds_status}\n"
                            f"- **三档反方质询 Key**: {t3_status}\n"
                            f"- **论文代码快照覆盖**: `{st['papers_pulled']} / "
                            f"{st['papers_with_repo']}` 篇含真实 GitHub 仓库的论文已拉取"
                            f"（仓库级：`{st['pulled_repos']} / {st['unique_repos']}`）\n"
                            f"- **今日 API 调用次数**: `{st['total_calls']}`"
                        )

                    refresh_status_md()

                with ui.card().classes("w-full max-w-4xl mt-4"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label("知识库健康体检与优先级推进漏斗").classes(
                            "text-base font-semibold"
                        )
                        with ui.row().classes("gap-2"):

                            def do_run_health() -> None:
                                render_health_panel()
                                ui.notify("知识库健康体检已刷新", type="info")

                            def do_clean_boilerplate() -> None:
                                try:
                                    res = controller.clean_boilerplate_snapshots(
                                        clean_meta_urls=True
                                    )
                                    render_health_panel()
                                    refresh_status_md()
                                    refresh_header()
                                    if res.removed_snapshots or res.cleaned_meta_papers:
                                        msg = (
                                            f"已清理 {len(res.removed_snapshots)} 个模板快照"
                                            f"（释放 {res.freed_kb} KB），"
                                            f"修复 {len(res.cleaned_meta_papers)} 篇 meta.json"
                                        )
                                        ui.notify(msg, type="positive")
                                    else:
                                        ui.notify("未发现需要清理的历史模板快照。", type="info")
                                except Exception as exc:
                                    ui.notify(f"清理模板快照失败: {exc}", type="negative")

                            ui.button("运行体检", on_click=do_run_health).props(
                                "dense color=primary"
                            )
                            ui.button(
                                "一键清理历史模板快照",
                                on_click=do_clean_boilerplate,
                            ).props("dense color=warning")

                    health_box = ui.column().classes("w-full gap-2 mt-2")

                    def render_health_panel() -> None:
                        health_box.clear()
                        rep = controller.run_health_check()
                        with health_box:
                            ui.label(
                                f"总览：已导入 {rep.total_imported} 篇 | "
                                f"已翻译 {rep.total_translated} 篇 | "
                                f"已抽取 {rep.total_extracted} 篇 | "
                                f"已入库 {rep.total_indexed_papers} 篇"
                                f"（{rep.total_indexed_claims} 条结论） | "
                                f"源码快照 {rep.total_papers_code_pulled}/"
                                f"{rep.total_papers_with_repo} 篇"
                            ).classes("text-xs text-slate-200")

                            if rep.funnel_by_priority:
                                funnel_cols = [
                                    {"name": "priority", "label": "优先级", "field": "priority"},
                                    {"name": "imported", "label": "已导入", "field": "imported"},
                                    {
                                        "name": "translated",
                                        "label": "已翻译",
                                        "field": "translated",
                                    },
                                    {"name": "extracted", "label": "已抽取", "field": "extracted"},
                                    {"name": "indexed", "label": "已入库", "field": "indexed"},
                                    {"name": "code", "label": "已拉源码/含仓", "field": "code"},
                                ]
                                funnel_rows = [
                                    {
                                        "priority": f"P{r.priority}",
                                        "imported": r.imported,
                                        "translated": r.translated,
                                        "extracted": r.extracted,
                                        "indexed": r.indexed,
                                        "code": f"{r.code_pulled} / {r.code_with_repo}",
                                    }
                                    for r in rep.funnel_by_priority
                                ]
                                ui.table(
                                    columns=funnel_cols,
                                    rows=funnel_rows,
                                    row_key="priority",
                                ).classes("w-full").props("dense flat bordered")

                            if rep.boilerplate_snapshots:
                                ui.label(
                                    f"检测到 {len(rep.boilerplate_snapshots)} 个历史误拉模板快照"
                                    "（建议点击上方「一键清理历史模板快照」）："
                                ).classes("text-xs font-semibold text-amber-300")
                                for issue in rep.boilerplate_snapshots:
                                    ui.label(
                                        f"• {issue.repo_name} ({issue.size_kb} KB) — {issue.reason}"
                                    ).classes("text-xs text-amber-200")
                            else:
                                ui.label("未检测到 LaTeXML / html_feedback 等模板快照。").classes(
                                    "text-xs text-emerald-300"
                                )

                            if rep.papers_with_boilerplate_meta_urls:
                                ui.label(
                                    f"另有 {len(rep.papers_with_boilerplate_meta_urls)} 篇论文的 "
                                    "meta.json 仍含历史模板链接，清理时会同步净化。"
                                ).classes("text-xs text-amber-200")

                            if rep.next_action_papers:
                                ui.label(
                                    "建议优先抽取的高优先级待处理论文："
                                    + ", ".join(rep.next_action_papers)
                                ).classes("text-xs text-sky-300")

                    render_health_panel()

            # --- Tab 2: Paper Ingest & Dual-Source Viewer ---
            with ui.tab_panel(tab_ingest):
                with ui.row().classes("w-full gap-4"):
                    with ui.card().classes("flex-1"):
                        ui.label("在线拉取 arXiv HTML 论文").classes("font-semibold")
                        arxiv_in = ui.input("arXiv ID（例如 2405.04434）").classes("w-full")

                        def do_ingest_arxiv() -> None:
                            try:
                                parsed = controller.ingest_arxiv(arxiv_in.value)
                                msg = (
                                    f"已归档 {parsed.paper_id}（锚点 {len(parsed.anchors)}，"
                                    f"预警 {len(parsed.warnings)}）"
                                )
                                ui.notify(msg, type="positive")
                                refresh_paper_selector()
                                refresh_header()
                            except Exception as exc:
                                ui.notify(f"拉取失败: {exc}", type="negative")

                        ui.button("拉取并归档", on_click=do_ingest_arxiv).props("color=primary")

                    with ui.card().classes("flex-1"):
                        ui.label("导入本地可信 HTML 论文").classes("font-semibold")
                        local_id = ui.input("论文 ID（例如 2502.00001）").classes("w-full")
                        local_path = ui.input("本地 .html 文件完整路径").classes("w-full")

                        def do_ingest_local() -> None:
                            try:
                                parsed = controller.ingest_local_html(
                                    local_id.value, Path(local_path.value)
                                )
                                msg = (
                                    f"已归档 {parsed.paper_id}（锚点 {len(parsed.anchors)}，"
                                    f"预警 {len(parsed.warnings)}）"
                                )
                                ui.notify(msg, type="positive")
                                refresh_paper_selector()
                                refresh_header()
                            except Exception as exc:
                                ui.notify(f"导入失败: {exc}", type="negative")

                        ui.button("导入本地 HTML", on_click=do_ingest_local).props(
                            "color=secondary"
                        )

                with ui.card().classes("w-full mt-4"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label("批量 CSV 导入 arXiv 论文（可视化选择 + 自动跳过已缓存）").classes(
                            "font-semibold"
                        )
                        with ui.row().classes("gap-2"):

                            def open_sources_folder() -> None:
                                folder = controller.config.sources_dir
                                folder.mkdir(parents=True, exist_ok=True)
                                if hasattr(os, "startfile"):
                                    os.startfile(str(folder))

                            def open_catalog_folder() -> None:
                                folder = controller.default_catalog_path().parent
                                folder.mkdir(parents=True, exist_ok=True)
                                if hasattr(os, "startfile"):
                                    os.startfile(str(folder))

                            ui.button(
                                "打开论文落盘目录 ↗",
                                on_click=open_sources_folder,
                            ).props("dense flat")
                            ui.button(
                                "打开 CSV 目录 ↗",
                                on_click=open_catalog_folder,
                            ).props("dense flat")

                    ui.label(f"论文落盘位置（只读底盘）：{controller.config.sources_dir}").classes(
                        "text-xs text-emerald-300"
                    )

                    default_csv = controller.default_catalog_path()
                    available_csvs = [str(p) for p in controller.list_available_csv_files()]
                    selected_csv_ids: set[str] = set()

                    with ui.row().classes("w-full items-center gap-3"):
                        csv_preset_in = ui.select(
                            options=available_csvs or [str(default_csv)],
                            value=str(default_csv) if default_csv.exists() else None,
                            label="选择内置 CSV 目录",
                        ).classes("w-72")
                        csv_path_in = ui.input(
                            "或输入自定义 CSV 完整路径",
                            value=str(default_csv) if default_csv.exists() else "",
                        ).classes("flex-1")

                    with ui.row().classes("w-full items-center gap-3"):
                        csv_cat_in = ui.select(
                            options=["全部"] + controller.list_csv_categories(default_csv),
                            value="全部",
                            label="按方向筛选",
                        ).classes("w-48")
                        csv_kw_in = ui.input("按 ID / 标题 / 备注筛选 CSV 论文").classes("flex-1")
                        csv_limit_in = ui.number(
                            "批量上限（0 不限）",
                            value=5,
                            min=0,
                            step=1,
                        ).classes("w-36")

                    csv_preview_count = ui.label("").classes("text-xs text-slate-400")
                    csv_preview_box = ui.column().classes(
                        "w-full max-h-60 overflow-y-auto bg-slate-900/80 p-2 rounded gap-1"
                    )
                    csv_status_label = ui.label("").classes("text-xs text-slate-300")

                    def render_csv_preview() -> None:
                        csv_preview_box.clear()
                        target = Path(csv_path_in.value.strip()) if csv_path_in.value else None
                        if target is None or not target.exists():
                            csv_preview_count.text = "CSV 文件不存在，请检查路径。"
                            return
                        cat_val = csv_cat_in.value
                        cat = None if cat_val in (None, "", "全部") else str(cat_val)
                        kw = str(csv_kw_in.value or "")
                        rows = controller.preview_csv_papers(target, category=cat, query=kw)
                        imported_cnt = sum(1 for r in rows if r["already_imported"])
                        csv_preview_count.text = (
                            f"匹配 CSV 论文 {len(rows)} 篇（已导入 {imported_cnt} 篇 | "
                            f"已勾选 {len(selected_csv_ids)} 篇）"
                        )
                        with csv_preview_box:
                            if not rows:
                                ui.label("当前筛选条件下无 CSV 论文。").classes(
                                    "text-xs text-slate-400"
                                )
                                return
                            for r in rows[:60]:
                                aid = str(r["arxiv_id"])
                                imported = bool(r["already_imported"])
                                with ui.row().classes("w-full items-center gap-2"):

                                    def _toggle(
                                        e: Any,
                                        target_aid: str = aid,
                                    ) -> None:
                                        if e.value:
                                            selected_csv_ids.add(target_aid)
                                        else:
                                            selected_csv_ids.discard(target_aid)
                                        csv_preview_count.text = (
                                            f"匹配 CSV 论文 {len(rows)} 篇"
                                            f"（已导入 {imported_cnt} 篇 | "
                                            f"已勾选 {len(selected_csv_ids)} 篇）"
                                        )

                                    ui.checkbox(
                                        value=aid in selected_csv_ids,
                                        on_change=_toggle,
                                    ).props("dense")
                                    ui.badge(aid, color="primary").props("outline")
                                    if imported:
                                        ui.badge("已导入", color="positive")
                                    else:
                                        ui.badge("未导入", color="grey").props("outline")
                                    ui.label(
                                        f"[{r['category']}] ({r['year']}) {r['title']}"
                                    ).classes("text-xs text-slate-200")
                            if len(rows) > 60:
                                ui.label(
                                    f"仅预览前 60 条（共 {len(rows)} 条），"
                                    "请通过方向或关键词缩小范围。"
                                ).classes("text-xs text-amber-300")

                    def on_csv_preset_change(e: Any) -> None:
                        if e.value:
                            csv_path_in.value = str(e.value)
                            target = Path(str(e.value))
                            csv_cat_in.options = ["全部"] + controller.list_csv_categories(target)
                            csv_cat_in.value = "全部"
                            csv_cat_in.update()
                            selected_csv_ids.clear()
                            render_csv_preview()

                    csv_preset_in.on_value_change(on_csv_preset_change)
                    csv_cat_in.on_value_change(lambda _e: render_csv_preview())
                    csv_kw_in.on_value_change(lambda _e: render_csv_preview())
                    render_csv_preview()

                    def select_visible_unimported() -> None:
                        target = Path(csv_path_in.value.strip())
                        cat_val = csv_cat_in.value
                        cat = None if cat_val in (None, "", "全部") else str(cat_val)
                        rows = controller.preview_csv_papers(
                            target, category=cat, query=str(csv_kw_in.value or "")
                        )
                        for r in rows[:60]:
                            if not r["already_imported"]:
                                selected_csv_ids.add(str(r["arxiv_id"]))
                        render_csv_preview()

                    def clear_selected_csv() -> None:
                        selected_csv_ids.clear()
                        render_csv_preview()

                    async def do_ingest_selected_csv() -> None:
                        target = Path(csv_path_in.value.strip())
                        if not target.exists():
                            ui.notify(f"CSV 文件不存在: {target}", type="negative")
                            return
                        if not selected_csv_ids:
                            ui.notify("请先在上方列表中勾选要导入的论文。", type="warning")
                            return
                        ids_to_import = sorted(selected_csv_ids)
                        csv_status_label.text = (
                            f"正在导入已勾选的 {len(ids_to_import)} 篇论文（含 ar5iv 回退）..."
                        )
                        try:
                            report = await run.io_bound(
                                controller.ingest_selected_csv_ids,
                                target,
                                ids_to_import,
                            )
                            summary = (
                                f"勾选导入完成：总计 {report.total_rows} | "
                                f"新拉取 {len(report.succeeded)} | "
                                f"缓存跳过 {len(report.skipped_cached)} | "
                                f"失败 {len(report.failed)}"
                            )
                            csv_status_label.text = summary
                            selected_csv_ids.difference_update(report.succeeded)
                            ui.notify(summary, type="positive")
                            render_csv_preview()
                            refresh_paper_selector()
                            refresh_header()
                        except Exception as exc:
                            csv_status_label.text = f"勾选导入出错: {exc}"
                            ui.notify(f"勾选导入失败: {exc}", type="negative")

                    async def do_ingest_csv() -> None:
                        target = Path(csv_path_in.value.strip())
                        if not target.exists():
                            ui.notify(f"CSV 文件不存在: {target}", type="negative")
                            return
                        cat_val = csv_cat_in.value
                        cat = None if cat_val in (None, "", "全部") else str(cat_val)
                        lim_val = int(csv_limit_in.value or 0)
                        lim = lim_val if lim_val > 0 else None
                        csv_status_label.text = "正在后台批量拉取（含 ar5iv 回退与限速保护）..."
                        try:
                            report = await run.io_bound(
                                controller.ingest_csv,
                                target,
                                cat,
                                lim,
                            )
                            summary = (
                                f"完成：总计 {report.total_rows} | "
                                f"新拉取 {len(report.succeeded)} | "
                                f"缓存跳过 {len(report.skipped_cached)} | "
                                f"失败 {len(report.failed)}"
                            )
                            csv_status_label.text = summary
                            ui.notify(summary, type="positive")
                            render_csv_preview()
                            refresh_paper_selector()
                            refresh_header()
                        except Exception as exc:
                            csv_status_label.text = f"批量导入出错: {exc}"
                            ui.notify(f"批量导入失败: {exc}", type="negative")

                    with ui.row().classes("items-center gap-2 mt-2"):
                        ui.button("全选当前未导入", on_click=select_visible_unimported).props(
                            "dense flat"
                        )
                        ui.button("清空勾选", on_click=clear_selected_csv).props("dense flat")
                        ui.button("导入已勾选论文", on_click=do_ingest_selected_csv).props(
                            "color=primary"
                        )
                        ui.button("按分类与上限批量导入", on_click=do_ingest_csv).props(
                            "color=positive"
                        )

                with ui.card().classes("w-full mt-4"):
                    ui.label(
                        "自动化发现新 arXiv 论文并追加到 CSV（程序查官方 API + 可选 AI 扩展检索式）"
                    ).classes("font-semibold")
                    ui.label(
                        "AI 仅负责将研究主题扩展为精准 arXiv 检索式，"
                        "真实论文 ID 全部由程序调用 arXiv 官方 API 获取并自动去重写入 CSV。"
                    ).classes("text-xs text-slate-400")
                    with ui.row().classes("w-full items-center gap-3"):
                        disc_topic_in = ui.input(
                            "研究主题或关键词（例如：稀疏注意力、MoE 路由、测试时扩展）"
                        ).classes("flex-1")
                        disc_cat_in = ui.input("目标分类（留空自动归类）").classes("w-44")
                        disc_max_in = ui.number(
                            "每查询上限",
                            value=8,
                            min=1,
                            max=30,
                            step=1,
                        ).classes("w-28")
                        disc_ai_sw = ui.switch("AI 扩展检索式", value=True)
                    disc_status = ui.label("").classes("text-xs text-slate-300")

                    async def do_discover_arxiv() -> None:
                        topic = (disc_topic_in.value or "").strip()
                        if not topic:
                            ui.notify("请输入要检索的研究主题或关键词。", type="warning")
                            return
                        target_csv = (
                            Path(csv_path_in.value.strip())
                            if csv_path_in.value and csv_path_in.value.strip()
                            else controller.default_catalog_path()
                        )
                        disc_status.text = "正在查询 arXiv 官方 API 并自动去重写入 CSV..."
                        try:
                            rep = await run.io_bound(
                                controller.discover_arxiv_to_csv,
                                topic,
                                target_csv,
                                (disc_cat_in.value or "").strip(),
                                bool(disc_ai_sw.value),
                                max(1, int(disc_max_in.value or 8)),
                                True,
                            )
                            summary = (
                                f"发现完成：新增 {len(rep.added_rows)} 篇写入 CSV | "
                                f"去重跳过 {rep.skipped_existing} 篇 | "
                                f"检索式: {', '.join(rep.queries_used)}"
                            )
                            disc_status.text = summary
                            csv_cat_in.options = ["全部"] + controller.list_csv_categories(
                                target_csv
                            )
                            csv_cat_in.update()
                            refresh_header()
                            ui.notify(summary, type="positive")
                        except Exception as exc:
                            disc_status.text = f"自动发现失败: {exc}"
                            ui.notify(f"自动发现失败: {exc}", type="negative")

                    ui.button("自动检索新 arXiv ID 并追加到 CSV", on_click=do_discover_arxiv).props(
                        "color=accent"
                    )

                with ui.card().classes("w-full mt-4"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label(
                            "已导入论文总览（ID / 中文简介 / 官网直达 / 格式审查状态）"
                        ).classes("font-semibold")
                        with ui.row().classes("gap-2"):

                            async def do_translate_all_missing() -> None:
                                cards = controller.list_paper_cards()
                                missing = [c["paper_id"] for c in cards if not c["zh_intro"]]
                                if not missing:
                                    ui.notify("所有已导入论文均已有中文简介。", type="info")
                                    return
                                ui.notify(
                                    f"开始翻译 {len(missing)} 篇论文的第一段中文简介...",
                                    type="info",
                                )
                                done = 0
                                for pid in missing:
                                    try:
                                        await run.io_bound(controller.translate_paper_intro, pid)
                                        done += 1
                                    except Exception as exc:
                                        ui.notify(f"翻译 {pid} 失败: {exc}", type="negative")
                                        break
                                render_paper_cards()
                                refresh_header()
                                ui.notify(f"已完成 {done} 篇论文首段中文翻译", type="positive")

                            async def do_snapshot_all_papers() -> None:
                                ui.notify(
                                    "正在批量浅克隆全部论文的 GitHub 纯代码快照（--depth 1）...",
                                    type="info",
                                )
                                res = await run.io_bound(controller.snapshot_all_paper_repos, True)
                                render_snapshots()
                                render_paper_cards()
                                refresh_header()
                                msg = (
                                    f"纯代码快照批量完成：总计 {res['total']} | "
                                    f"新增 {len(res['succeeded'])} | "
                                    f"已存在跳过 {len(res['skipped'])} | "
                                    f"失败 {len(res['failed'])}"
                                )
                                ui.notify(
                                    msg,
                                    type="positive" if not res["failed"] else "warning",
                                )

                            async def do_batch_extract_papers() -> None:
                                ui.notify(
                                    "正在批量抽取最多 5 篇未抽取论文的候选结论（一档模型）...",
                                    type="info",
                                )
                                res = await run.io_bound(
                                    controller.batch_extract_claims,
                                    None,
                                    5,
                                    8,
                                    True,
                                )
                                render_review_queue()
                                refresh_header()
                                msg = (
                                    f"批量抽取完成：处理 {res['processed']} 篇 | "
                                    f"跳过已抽取 {res['skipped']} 篇 | "
                                    f"入审阅队列 {res['queued_total']} 条 | "
                                    f"失败 {len(res['failed'])} 篇"
                                )
                                ui.notify(
                                    msg,
                                    type="positive" if not res["failed"] else "warning",
                                )

                            ui.button(
                                "批量抽取 5 篇论文结论",
                                on_click=do_batch_extract_papers,
                            ).props("dense color=accent")
                            ui.button(
                                "一键拉取全部论文纯代码快照",
                                on_click=do_snapshot_all_papers,
                            ).props("dense color=teal")
                            ui.button(
                                "批量翻译缺失中文简介",
                                on_click=do_translate_all_missing,
                            ).props("dense color=secondary")
                            ui.button("刷新论文列表", on_click=lambda: render_paper_cards()).props(
                                "dense flat"
                            )
                    with ui.row().classes("w-full items-center gap-3 mt-2"):
                        paper_search_in = ui.input(
                            "搜索已导入论文（支持 ID / 标题 / 作者 / 中文简介 / 首段）"
                        ).classes("flex-1")
                        paper_status_filter = ui.select(
                            options={
                                "all": "全部格式状态",
                                "ok": "格式没问题",
                                "needs_review": "需要人工审查",
                            },
                            value="all",
                            label="格式状态",
                        ).classes("w-40")
                        paper_intro_filter = ui.select(
                            options={
                                "all": "全部简介状态",
                                "translated": "已有中文简介",
                                "untranslated": "待翻译简介",
                            },
                            value="all",
                            label="中文简介",
                        ).classes("w-36")
                        paper_snap_filter = ui.select(
                            options={
                                "all": "全部代码状态",
                                "has_repo": "含官方代码仓",
                                "pulled": "已拉取快照",
                                "unpulled": "待拉取快照",
                            },
                            value="all",
                            label="代码快照",
                        ).classes("w-36")
                        paper_sort_in = ui.select(
                            options={
                                "id_desc": "ID 倒序（最新）",
                                "id_asc": "ID 正序",
                                "warnings_desc": "预警数降序",
                                "title": "标题字母序",
                            },
                            value="id_desc",
                            label="排序方式",
                        ).classes("w-36")
                        paper_count_label = ui.label("").classes("text-xs text-slate-400")
                    paper_cards_box = ui.column().classes("w-full gap-3 mt-2")

                with ui.card().classes("w-full mt-4"):
                    ui.label("双源本对照阅读器（Markdown + 锚点预警 + 一档自动抽取）").classes(
                        "font-semibold"
                    )
                    with ui.row().classes("w-full items-center gap-3"):
                        paper_select = ui.select(
                            options=controller.list_papers(),
                            label="选择已归档论文",
                        ).classes("w-72")
                        max_claims_in = ui.number(
                            "抽取上限",
                            value=8,
                            min=1,
                            max=20,
                            step=1,
                        ).classes("w-28")
                        extract_btn = ui.button(
                            "一档模型自动抽取候选结论",
                        ).props("color=accent")
                    extract_status_label = ui.label("").classes("text-xs text-slate-300")
                    viewer_md = ui.html(
                        "<p class='text-slate-400'>"
                        "请选择一篇论文查看转换后的 Markdown 与数学公式渲染。</p>",
                        sanitize=False,
                    ).classes(
                        "w-full max-h-96 overflow-y-auto bg-slate-900 p-4 rounded "
                        "kb-selectable kb-math-view kb-math-target"
                    )
                    with ui.row().classes("items-center gap-2 mt-1"):

                        def do_copy_full_md() -> None:
                            pid_val = paper_select.value
                            if not pid_val:
                                ui.notify("请先选择一篇论文。", type="warning")
                                return
                            bundle = controller.read_paper_bundle(str(pid_val))
                            ui.clipboard.write(str(bundle["markdown"]))
                            ui.notify(f"已复制 {pid_val} 的完整 Markdown 原文", type="positive")

                        async def do_reparse_paper() -> None:
                            pid_val = paper_select.value
                            if not pid_val:
                                ui.notify("请先选择一篇论文。", type="warning")
                                return
                            try:
                                parsed = await run.io_bound(controller.reparse_paper, str(pid_val))
                                load_paper_viewer(str(pid_val))
                                render_paper_cards()
                                msg = (
                                    f"已重解析 {pid_val} 公式与锚点"
                                    f"（剩余预警 {len(parsed.warnings)} 条）"
                                )
                                ui.notify(msg, type="positive")
                            except Exception as exc:
                                ui.notify(f"重解析失败: {exc}", type="negative")

                        async def do_reparse_all() -> None:
                            ui.notify("正在批量重解析全部已导入论文的公式与图片...", type="info")
                            ok_cnt, errs = await run.io_bound(controller.reparse_all_papers)
                            if paper_select.value:
                                load_paper_viewer(str(paper_select.value))
                            render_paper_cards()
                            msg = f"批量重解析完成：成功 {ok_cnt} 篇，失败 {len(errs)} 篇"
                            ui.notify(msg, type="positive" if not errs else "warning")

                        ui.button("复制整篇 Markdown", on_click=do_copy_full_md).props("dense flat")
                        ui.button(
                            "重新解析当前论文",
                            on_click=do_reparse_paper,
                        ).props("dense color=secondary")
                        ui.button(
                            "批量重解析全部论文",
                            on_click=do_reparse_all,
                        ).props("dense flat")
                    warnings_box = ui.column().classes("w-full gap-2 mt-2 kb-selectable")

                    with ui.expansion(
                        "在线修复 Markdown 格式（修改错误公式/补全正文后保存并重新校验）",
                        value=False,
                    ).classes("w-full bg-slate-900/60 rounded mt-2"):
                        ui.label(
                            "格式规范：行内公式用成对 $...$，块级公式用 $$...$$，"
                            "普通美元金额写 USD 或 \\$。保存时自动临时解锁底盘并立即回锁。"
                        ).classes("text-xs text-slate-400")
                        md_editor = (
                            ui.textarea(
                                label="编辑当前论文 paper.md",
                                placeholder="选择论文后将自动载入 paper.md 原文...",
                            )
                            .classes("w-full font-mono text-xs")
                            .props("rows=12")
                        )
                        with ui.row().classes("w-full items-center gap-3 mt-2"):
                            review_note_in = ui.input(
                                "人工确认备注（可选，例如：空章节为父标题，已核对原文）"
                            ).classes("flex-1")

                            def do_save_md_fix() -> None:
                                pid_val = paper_select.value
                                if not pid_val:
                                    ui.notify("请先选择一篇论文。", type="warning")
                                    return
                                try:
                                    rem = controller.save_edited_paper_markdown(
                                        str(pid_val),
                                        str(md_editor.value or ""),
                                    )
                                    load_paper_viewer(str(pid_val))
                                    render_paper_cards()
                                    msg = (
                                        f"已保存并重新校验：剩余 {len(rem)} 条预警"
                                        "（底盘已自动回锁）"
                                    )
                                    ui.notify(
                                        msg,
                                        type="positive" if not rem else "info",
                                    )
                                except Exception as exc:
                                    ui.notify(f"保存失败: {exc}", type="negative")

                            def do_confirm_viewer_paper() -> None:
                                pid_val = paper_select.value
                                if not pid_val:
                                    ui.notify("请先选择一篇论文。", type="warning")
                                    return
                                controller.mark_paper_format_reviewed(
                                    str(pid_val),
                                    note=str(review_note_in.value or "人工核对确认无误"),
                                )
                                load_paper_viewer(str(pid_val))
                                render_paper_cards()
                                ui.notify(f"{pid_val} 已确认格式无误并放行", type="positive")

                            ui.button(
                                "保存修改并重新校验格式",
                                on_click=do_save_md_fix,
                            ).props("color=primary")
                            ui.button(
                                "人工确认无误（放行）",
                                on_click=do_confirm_viewer_paper,
                            ).props("color=positive")

                    def render_paper_cards() -> None:
                        paper_cards_box.clear()
                        total_count = len(controller.list_papers())
                        q_text = str(paper_search_in.value or "")
                        status_val = str(paper_status_filter.value or "all")
                        intro_val = str(paper_intro_filter.value or "all")
                        snap_val = str(paper_snap_filter.value or "all")
                        sort_val = str(paper_sort_in.value or "id_desc")
                        cards = controller.list_paper_cards(
                            query=q_text,
                            review_filter=status_val,
                            intro_filter=intro_val,
                            sort_by=sort_val,
                            snapshot_filter=snap_val,
                        )
                        paper_count_label.text = f"显示 {len(cards)} / 共 {total_count} 篇"
                        with paper_cards_box:
                            if not cards:
                                empty_msg = (
                                    "尚未导入论文，请在上方拉取或批量导入。"
                                    if total_count == 0
                                    else "未找到匹配的已导入论文，请调整搜索词或状态筛选。"
                                )
                                ui.label(empty_msg).classes("text-slate-400 text-sm")
                                return
                            for card in cards:
                                pid = str(card["paper_id"])
                                needs_review = bool(card["needs_review"])
                                with ui.card().classes("w-full bg-slate-900/70"):
                                    with ui.row().classes("w-full items-center justify-between"):
                                        with ui.row().classes("items-center gap-2"):
                                            ui.badge(f"ID: {pid}", color="primary")
                                            ui.label(str(card["title"])).classes(
                                                "font-semibold text-sm"
                                            )
                                        with ui.row().classes("items-center gap-2"):
                                            if card["format_reviewed"]:
                                                ui.badge("人工已确认", color="teal")
                                            elif needs_review:
                                                warn_cnt = card["warning_count"]
                                                ui.badge(
                                                    f"需要人工审查（{warn_cnt} 条预警）",
                                                    color="negative",
                                                )
                                            else:
                                                ui.badge("格式没问题", color="positive")
                                            ui.badge(
                                                f"锚点: {card['anchor_count']}",
                                                color="grey",
                                            ).props("outline")
                                    meta_parts = []
                                    if card["published"]:
                                        meta_parts.append(f"发布: {card['published']}")
                                    if card["authors"]:
                                        authors_str = ", ".join(card["authors"][:4])
                                        if len(card["authors"]) > 4:
                                            authors_str += " et al."
                                        meta_parts.append(f"作者: {authors_str}")
                                    if meta_parts:
                                        ui.label(" | ".join(meta_parts)).classes(
                                            "text-xs text-slate-400"
                                        )

                                    # Official external links
                                    with ui.row().classes("items-center gap-4 text-xs mt-1"):
                                        ui.link(
                                            "arXiv 官网摘要页 ↗",
                                            str(card["abs_url"]),
                                            new_tab=True,
                                        ).classes("text-sky-400")
                                        ui.link(
                                            "arXiv HTML 原文 ↗",
                                            str(card["html_url"]),
                                            new_tab=True,
                                        ).classes("text-sky-400")
                                        ui.link(
                                            "ar5iv 备用页 ↗",
                                            str(card["ar5iv_url"]),
                                            new_tab=True,
                                        ).classes("text-slate-400")
                                        pulled_paths: dict[str, str] = card.get(
                                            "pulled_snapshot_paths", {}
                                        )
                                        for gh_url in card["github_urls"][:2]:
                                            repo_short = str(gh_url).rstrip("/").split("/")[-1]
                                            ui.link(
                                                f"GitHub ↗ ({repo_short})",
                                                str(gh_url),
                                                new_tab=True,
                                            ).classes("text-emerald-400")

                                            if str(gh_url) in pulled_paths:
                                                snap_local = pulled_paths[str(gh_url)]
                                                ui.badge("已锁定代码快照", color="teal")

                                                def _open_card_snap(
                                                    p_dir: str = snap_local,
                                                ) -> None:
                                                    if hasattr(os, "startfile"):
                                                        os.startfile(p_dir)

                                                ui.button(
                                                    "打开源码 ↗",
                                                    on_click=_open_card_snap,
                                                ).props("dense flat size=sm")
                                            else:

                                                async def _snap_gh(
                                                    target_url: str = str(gh_url),
                                                ) -> None:
                                                    ui.notify(
                                                        f"正在浅克隆纯代码快照 (--depth 1): "
                                                        f"{target_url} ...",
                                                        type="info",
                                                    )
                                                    try:
                                                        snap_dir = await run.io_bound(
                                                            controller.snapshot_repo,
                                                            target_url,
                                                            None,
                                                            True,
                                                        )
                                                        render_snapshots()
                                                        render_paper_cards()
                                                        refresh_header()
                                                        ui.notify(
                                                            f"纯代码快照已锁定：{snap_dir.name}",
                                                            type="positive",
                                                        )
                                                    except Exception as exc:
                                                        ui.notify(
                                                            f"拉取代码快照失败: {exc}",
                                                            type="negative",
                                                        )

                                                ui.button(
                                                    "拉取纯代码快照",
                                                    on_click=_snap_gh,
                                                ).props("dense flat size=sm color=emerald")

                                    # Chinese first-paragraph summary or English snippet
                                    if card["zh_intro"]:
                                        ui.label(f"中文简介：{card['zh_intro']}").classes(
                                            "text-sm text-emerald-200 mt-1"
                                        )
                                    elif card["first_paragraph"]:
                                        snippet = str(card["first_paragraph"])[:260]
                                        ui.label(f"原文首段：{snippet}...").classes(
                                            "text-xs text-slate-300 mt-1"
                                        )

                                    # Inline preview of exact format warnings if needs review
                                    if needs_review and card["warning_details"]:
                                        with ui.column().classes(
                                            "w-full bg-red-950/40 border border-red-800/60 "
                                            "rounded p-2 mt-1 gap-1"
                                        ):
                                            ui.label("格式问题具体位置（前 3 条）：").classes(
                                                "text-xs font-semibold text-red-300"
                                            )
                                            for wd in card["warning_details"][:3]:
                                                wd_line = (
                                                    f"• [{wd['code_zh']}] #{wd['anchor_id']} "
                                                    f"({wd['anchor_title']}) — {wd['excerpt']}"
                                                )
                                                ui.label(wd_line).classes("text-xs text-red-200")

                                    with ui.row().classes("items-center gap-2 mt-2"):

                                        def _inspect(target_pid: str = pid) -> None:
                                            paper_select.value = target_pid
                                            paper_select.update()

                                        def _confirm_ok(target_pid: str = pid) -> None:
                                            controller.mark_paper_format_reviewed(
                                                target_pid,
                                                note="桌面端人工核对确认无误",
                                            )
                                            render_paper_cards()
                                            ui.notify(
                                                f"{target_pid} 已标记为「人工已确认」",
                                                type="positive",
                                            )

                                        async def _translate_one(target_pid: str = pid) -> None:
                                            try:
                                                await run.io_bound(
                                                    controller.translate_paper_intro, target_pid
                                                )
                                                render_paper_cards()
                                                refresh_header()
                                                ui.notify(
                                                    f"{target_pid} 中文简介翻译完成",
                                                    type="positive",
                                                )
                                            except Exception as exc:
                                                ui.notify(f"翻译失败: {exc}", type="negative")

                                        async def _extract_one(target_pid: str = pid) -> None:
                                            paper_select.value = target_pid
                                            paper_select.update()
                                            await do_extract_claims()

                                        ui.button("查看/修复格式", on_click=_inspect).props(
                                            "dense flat"
                                        )
                                        if needs_review:
                                            ui.button(
                                                "确认格式无误",
                                                on_click=_confirm_ok,
                                            ).props("dense color=positive")
                                        if not card["zh_intro"]:
                                            ui.button(
                                                "翻译第一段中文简介",
                                                on_click=_translate_one,
                                            ).props("dense color=secondary")
                                        ui.button(
                                            "一档抽取结论",
                                            on_click=_extract_one,
                                        ).props("dense color=accent")
                        ui.run_javascript("setTimeout(() => window.kbRenderMath(), 100);")

                    async def do_extract_claims() -> None:
                        selected = paper_select.value
                        if not selected:
                            ui.notify("请先选择一篇已归档论文。", type="warning")
                            return
                        limit_val = max(1, int(max_claims_in.value or 8))
                        extract_status_label.text = (
                            f"正在调用一档模型（deepseek-chat JSON Mode）抽取 {selected} "
                            "并执行锚点硬校验..."
                        )
                        try:
                            rep = await run.io_bound(
                                controller.extract_claims_for_paper,
                                str(selected),
                                limit_val,
                            )
                            summary = (
                                f"抽取完成：{selected} | "
                                f"入审阅队列 {len(rep.queued_items)} 条 | "
                                f"锚点缺失重抽 {rep.retried_count} 次 | "
                                f"最终拒绝 {len(rep.rejected_outcomes)} 条"
                            )
                            extract_status_label.text = summary
                            ui.notify(summary, type="positive")
                            render_review_queue()
                            refresh_header()
                        except Exception as exc:
                            extract_status_label.text = f"抽取失败: {exc}"
                            ui.notify(f"自动抽取失败: {exc}", type="negative")

                    extract_btn.on_click(do_extract_claims)

                    def load_paper_viewer(target_pid: str) -> None:
                        bundle = controller.read_paper_bundle(target_pid)
                        viewer_md.set_content(
                            render_markdown_with_math_html(str(bundle["markdown"]))
                        )
                        md_editor.value = bundle["markdown"]
                        details = controller.get_paper_warning_details(target_pid)
                        card = controller.get_paper_card(target_pid)
                        warnings_box.clear()
                        with warnings_box:
                            if card["format_reviewed"]:
                                note_txt = card["format_review_note"] or "无"
                                ui.label(
                                    f"该论文已由人工确认格式无误（备注：{note_txt}）。"
                                ).classes("text-xs text-teal-300 font-semibold")
                            if details:
                                ui.label(
                                    f"检测到 {len(details)} 处格式预警（含位置与修复方式）："
                                ).classes("text-red-400 font-semibold text-sm")
                                for wd in details:
                                    excerpt_txt = str(wd["excerpt"])
                                    with ui.card().classes(
                                        "w-full bg-red-950/30 border border-red-800/50 p-2 "
                                        "kb-selectable"
                                    ):
                                        with ui.row().classes(
                                            "w-full items-center justify-between"
                                        ):
                                            ui.label(
                                                f"[{wd['code_zh']}] 位置：#{wd['anchor_id']} "
                                                f"（章节：{wd['anchor_title']}）"
                                            ).classes("text-xs font-semibold text-red-300")

                                            def _copy_excerpt(txt: str = excerpt_txt) -> None:
                                                ui.clipboard.write(txt)
                                                ui.notify("已复制出错原文片段", type="positive")

                                            ui.button("复制片段", on_click=_copy_excerpt).props(
                                                "dense flat size=sm"
                                            )
                                        ui.html(
                                            render_markdown_with_math_html(
                                                f"**出错原文片段：** {excerpt_txt}"
                                            ),
                                            sanitize=False,
                                        ).classes(
                                            "text-xs text-slate-200 kb-math-target kb-selectable"
                                        )
                                        ui.label(f"如何修复：{wd['fix_hint']}").classes(
                                            "text-xs text-amber-300"
                                        )
                            else:
                                ui.label("未发现结构或公式异常预警，格式完全正常。").classes(
                                    "text-xs text-emerald-400"
                                )
                        ui.run_javascript("setTimeout(() => window.kbRenderMath(), 80);")

                    def on_paper_change(e: Any) -> None:
                        if not e.value:
                            return
                        load_paper_viewer(str(e.value))

                    paper_select.on_value_change(on_paper_change)

                    paper_search_in.on_value_change(lambda _e: render_paper_cards())
                    paper_status_filter.on_value_change(lambda _e: render_paper_cards())
                    paper_intro_filter.on_value_change(lambda _e: render_paper_cards())
                    paper_snap_filter.on_value_change(lambda _e: render_paper_cards())
                    paper_sort_in.on_value_change(lambda _e: render_paper_cards())

                    def refresh_paper_selector() -> None:
                        paper_select.options = controller.list_papers()
                        paper_select.update()
                        render_paper_cards()

                    render_paper_cards()

            # --- Tab 3: Human Review Queue ---
            with ui.tab_panel(tab_review):
                with ui.row().classes("w-full items-center gap-3"):
                    rev_pid_filter = ui.input("按 paper_id 筛选（可选）").classes("w-56")
                    rev_status_filter = ui.select(
                        options={
                            "pending": "仅看：待人工确认",
                            "all": "全部结论",
                            "approved": "仅看：已过审入库",
                        },
                        value="pending",
                        label="审阅状态",
                    ).classes("w-44")

                    def do_approve_clean() -> None:
                        ids = controller.approve_clean_claims(
                            paper_id=str(rev_pid_filter.value or "")
                        )
                        render_review_queue()
                        refresh_header()
                        ui.notify(
                            f"已批量过审并入库 {len(ids)} 条无冲突结论",
                            type="positive" if ids else "info",
                        )

                    ui.button("批量过审无冲突项", on_click=do_approve_clean).props("color=positive")
                    ui.button("刷新审阅队列", on_click=lambda: render_review_queue()).props("flat")

                review_container = ui.column().classes("w-full gap-3 mt-3")

                def render_review_queue() -> None:
                    review_container.clear()
                    pid_kw = str(rev_pid_filter.value or "").strip().lower()
                    st_mode = str(rev_status_filter.value or "pending")
                    items = []
                    for item in controller.list_review_queue():
                        if st_mode == "pending" and item.approved:
                            continue
                        if st_mode == "approved" and not item.approved:
                            continue
                        if pid_kw and pid_kw not in item.claim.paper_id.lower():
                            continue
                        items.append(item)
                    with review_container:
                        if not items:
                            ui.label("当前筛选条件下审阅队列为空。").classes("text-slate-400")
                            return
                        for item in items:
                            c = item.claim
                            v = item.validation
                            with ui.card().classes("w-full"):
                                with ui.row().classes("items-center justify-between w-full"):
                                    title = (
                                        f"[{c.claim_id}] {c.paper_id} "
                                        f"#{c.source_anchor} ({c.claim_type})"
                                    )
                                    ui.label(title).classes("font-semibold")
                                    if item.approved:
                                        ui.badge("已过审入库", color="positive")
                                    else:
                                        ui.badge("待人工确认", color="warning")
                                ui.label(f"机理: {c.mechanism}").classes("text-sm")
                                ui.label(f"结论: {c.result}").classes("text-sm")
                                ui.label(f"规模边界: {c.scale_boundary}").classes(
                                    "text-xs text-amber-300"
                                )
                                if v.numeric_mismatches or v.formula_mismatches:
                                    ui.label(
                                        f"对照高亮提醒 — 数值差异: {v.numeric_mismatches} | "
                                        f"公式差异: {v.formula_mismatches}"
                                    ).classes("text-xs text-red-400")
                                if not item.approved:
                                    with ui.row().classes("gap-2 mt-1"):

                                        def _approve(cid: str = c.claim_id) -> None:
                                            controller.approve_claim(
                                                cid, reviewer_note="Desktop UI"
                                            )
                                            ui.notify(
                                                f"已过审并写入 LanceDB: {cid}", type="positive"
                                            )
                                            render_review_queue()
                                            refresh_header()

                                        def _reject(cid: str = c.claim_id) -> None:
                                            controller.reject_claim(cid)
                                            ui.notify(
                                                f"已驳回并移出审阅队列: {cid}", type="warning"
                                            )
                                            render_review_queue()
                                            refresh_header()

                                        ui.button("确认无误并入库", on_click=_approve).props(
                                            "dense color=positive"
                                        )
                                        ui.button("驳回并移出", on_click=_reject).props(
                                            "dense flat color=negative"
                                        )

                rev_pid_filter.on_value_change(lambda _e: render_review_queue())
                rev_status_filter.on_value_change(lambda _e: render_review_queue())
                render_review_queue()

            # --- Tab 4: Search, SAG2 Multi-Hop & Tier-3 Adversarial Challenger ---
            with ui.tab_panel(tab_search):
                last_evidence: list[ClaimRecord] = []
                selected_evidence_ids: set[str] = set()

                with ui.card().classes("w-full"):
                    ui.label("三模式知识检索（BM25 / SAG2 多跳 / 阶段 2 混合）").classes(
                        "font-semibold"
                    )
                    with ui.row().classes("w-full items-center gap-3"):
                        q_input = ui.input("输入检索问题或架构术语（支持中英文）").classes("flex-1")
                        search_mode_in = ui.select(
                            options={
                                "bm25": "阶段 1: BM25（零成本）",
                                "multihop": "SAG2 多跳 (DeepSeek)",
                                "hybrid": "阶段 2: BM25 + Embedding 混合",
                            },
                            value="bm25",
                            label="检索模式",
                        ).classes("w-56")
                    with ui.row().classes("w-full items-center gap-3 mt-1"):
                        pid_filter = ui.input("paper_id 过滤（可选）").classes("w-40")
                        ctype_filter = ui.select(
                            options={
                                "all": "全部类型",
                                "principle": "principle（原理）",
                                "mechanism": "mechanism（机理）",
                                "assumption": "assumption（假设）",
                                "result": "result（结论）",
                                "boundary": "boundary（边界）",
                            },
                            value="all",
                            label="结论类型",
                        ).classes("w-44")
                        prio_filter = ui.select(
                            options={
                                "0": "全部优先级",
                                "1": "仅核心 P1",
                                "2": "P1–P2",
                                "3": "P1–P3",
                            },
                            value="0",
                            label="来源优先级",
                        ).classes("w-36")
                        topk_in = ui.number("Top-K", value=10, min=1, max=30, step=1).classes(
                            "w-24"
                        )
                        hops_in = ui.number("多跳上限", value=2, min=1, max=3, step=1).classes(
                            "w-24"
                        )
                        search_btn = ui.button("执行检索").props("color=primary")

                results_box = ui.column().classes("w-full gap-2 mt-4 kb-selectable")

                async def do_search() -> None:
                    query_txt = (q_input.value or "").strip()
                    if not query_txt:
                        ui.notify("请输入检索问题或关键词。", type="warning")
                        return
                    results_box.clear()
                    try:
                        mode = str(search_mode_in.value or "bm25")
                        prio_int = int(prio_filter.value or "0")
                        max_prio = prio_int if prio_int > 0 else None
                        resp = await run.io_bound(
                            controller.search_detailed,
                            query_txt,
                            mode,
                            max(1, int(topk_in.value or 10)),
                            pid_filter.value,
                            str(ctype_filter.value or "all"),
                            max_prio,
                            max(1, min(3, int(hops_in.value or 2))),
                        )

                        last_evidence.clear()
                        selected_evidence_ids.clear()
                        for hit in resp.hits:
                            last_evidence.append(hit.claim)
                            selected_evidence_ids.add(hit.claim.claim_id)

                        if not challenge_dir_in.value:
                            challenge_dir_in.value = query_txt

                        if resp.mode == "multihop":
                            meta_line = (
                                f"SAG2 多跳执行: {resp.hops_executed} 跳 | "
                                f"降级: {resp.degraded_to_hop1} | "
                                f"收敛证据: {len(resp.hits)} 条"
                            )
                        elif resp.mode == "hybrid":
                            meta_line = (
                                f"阶段 2 混合检索（RRF）命中: {len(resp.hits)} 条 | "
                                f"Embedding 缓存命中: {resp.cache_hits} / "
                                f"新计算: {resp.cache_misses}"
                            )
                        else:
                            meta_line = f"阶段 1 BM25 命中: {len(resp.hits)} 条"

                        with results_box:
                            ui.label(meta_line).classes("text-xs font-semibold text-sky-300")
                            if resp.mode == "multihop" and len(resp.executed_queries) > 1:
                                trace_txt = "  →  ".join(resp.executed_queries)
                                ui.label(f"多跳检索轨迹：{trace_txt}").classes(
                                    "text-xs text-slate-300 bg-slate-900/80 px-2 py-1 rounded"
                                )
                            if not resp.hits:
                                ui.label(
                                    "未命中已过审结论（请先在「人工审阅队列」过审写入 LanceDB）。"
                                ).classes("text-sm text-slate-400")
                            for hit in resp.hits:
                                h = hit.claim
                                with ui.card().classes("w-full bg-slate-900/75 kb-selectable"):
                                    with ui.row().classes("w-full items-center justify-between"):
                                        with ui.row().classes("items-center gap-2"):

                                            def _toggle_ev(e: Any, cid: str = h.claim_id) -> None:
                                                if e.value:
                                                    selected_evidence_ids.add(cid)
                                                else:
                                                    selected_evidence_ids.discard(cid)

                                            ui.checkbox(value=True, on_change=_toggle_ev).props(
                                                "dense"
                                            )
                                            ui.badge(f"#{hit.rank}", color="primary")
                                            ui.badge(h.claim_type, color="secondary").props(
                                                "outline"
                                            )
                                            ui.label(
                                                f"[{h.claim_id}] {h.paper_id} #{h.source_anchor}"
                                            ).classes("font-semibold text-sm")
                                        with ui.row().classes("items-center gap-2"):
                                            ui.badge(f"P{h.source_priority}", color="grey").props(
                                                "outline"
                                            )
                                            if resp.mode == "hybrid":
                                                b_tag = (
                                                    f"BM25 #{hit.bm25_rank}"
                                                    if hit.bm25_rank
                                                    else "BM25 -"
                                                )
                                                v_tag = (
                                                    f"Vec #{hit.vector_rank} "
                                                    f"(cos={hit.cosine_score})"
                                                    if hit.vector_rank
                                                    else "Vec -"
                                                )
                                                ui.badge(
                                                    f"RRF={hit.rrf_score:.4f} | {b_tag} | {v_tag}",
                                                    color="teal",
                                                ).props("outline")

                                            def _jump_paper(
                                                target_pid: str = h.paper_id,
                                            ) -> None:
                                                tabs.value = tab_ingest
                                                paper_select.value = target_pid
                                                paper_select.update()

                                            ui.button("跳到论文原文", on_click=_jump_paper).props(
                                                "dense flat size=sm"
                                            )

                                    ui.html(
                                        render_markdown_with_math_html(
                                            f"**机理：** {h.mechanism}  \n**结论：** {h.result}"
                                        ),
                                        sanitize=False,
                                    ).classes("text-sm kb-math-target kb-selectable")
                                    ui.label(f"规模边界: {h.scale_boundary}").classes(
                                        "text-xs text-amber-300"
                                    )
                                    if hit.reason:
                                        ui.label(f"SAG2 入选理由：{hit.reason}").classes(
                                            "text-xs text-emerald-300"
                                        )
                                    if hit.source_excerpt:
                                        src_txt = (
                                            f"溯源锚点 (#{h.source_anchor})：{hit.source_excerpt}"
                                        )
                                        ui.label(src_txt).classes(
                                            "text-xs text-slate-400 bg-slate-950/60 "
                                            "p-2 rounded mt-1"
                                        )
                        refresh_header()
                    except Exception as exc:
                        ui.notify(f"检索失败: {exc}", type="negative")

                search_btn.on_click(do_search)
                q_input.on("keydown.enter", do_search)

                with ui.card().classes("w-full mt-4"):
                    ui.label("三档强制反方质询（deepseek-reasoner + 账本预扣 + 报告落盘）").classes(
                        "font-semibold"
                    )
                    ui.label(
                        "基于上方检索收敛的高纯度证据，强制检验可行性、规模边界外推风险与反方硬伤，"
                        "并将报告落盘到 runtime/reports。"
                    ).classes("text-xs text-slate-400")
                    with ui.row().classes("w-full items-center gap-3"):
                        challenge_dir_in = ui.input("拟验证研究方向（默认沿用检索问题）").classes(
                            "flex-1"
                        )
                        challenge_btn = ui.button("生成反方质询报告并落盘").props(
                            "color=deep-orange"
                        )
                    challenge_status = ui.label("").classes("text-xs text-slate-300")
                    challenge_output = ui.column().classes("w-full gap-2 mt-2")

                    async def do_challenge() -> None:
                        direction = (challenge_dir_in.value or q_input.value or "").strip()
                        if not direction:
                            ui.notify("请输入拟验证的研究方向。", type="warning")
                            return
                        chosen_evidence = [
                            c for c in last_evidence if c.claim_id in selected_evidence_ids
                        ]
                        if not chosen_evidence:
                            ui.notify(
                                "请先执行检索并至少勾选 1 条收敛证据（推荐开启 SAG2 多跳）。",
                                type="warning",
                            )
                            return
                        challenge_status.text = (
                            f"正在调用三档模型（deepseek-reasoner）基于 {len(chosen_evidence)} "
                            "条已勾选证据生成反方质询报告..."
                        )
                        try:
                            saved = await run.io_bound(
                                controller.run_direction_challenge,
                                direction,
                                chosen_evidence,
                            )
                            rep = saved.report
                            challenge_status.text = (
                                f"报告已落盘：{saved.markdown_path}（JSON: {saved.json_path}）"
                            )
                            challenge_output.clear()
                            with challenge_output:
                                ui.label(f"可行性评估：{rep.feasibility}").classes(
                                    "text-sm font-semibold text-emerald-300"
                                )
                                if rep.conflicts:
                                    ui.label("潜在冲突与规模边界风险：").classes(
                                        "text-xs font-semibold text-amber-300 mt-1"
                                    )
                                    for c in rep.conflicts:
                                        ui.label(f"• {c}").classes("text-xs text-amber-200")
                                ui.label("强制反方质询（潜在硬伤）：").classes(
                                    "text-xs font-semibold text-red-400 mt-1"
                                )
                                for arg in rep.counter_arguments:
                                    ui.label(f"• {arg}").classes("text-xs text-red-300")
                                if rep.small_scale_experiment_plan:
                                    ui.label("单机 CPU 小规模对照实验建议：").classes(
                                        "text-xs font-semibold text-sky-300 mt-1"
                                    )
                                    for step in rep.small_scale_experiment_plan:
                                        ui.label(f"• {step}").classes("text-xs text-sky-200")
                                ui.label(f"引用证据 ID：{', '.join(rep.cited_claim_ids)}").classes(
                                    "text-xs text-slate-400 mt-1"
                                )

                                def _make_exp(target_saved: Any = saved) -> None:
                                    try:
                                        exp_p = controller.create_experiment_from_challenge(
                                            target_saved
                                        )
                                        render_experiments()
                                        ui.notify(
                                            f"已创建实验工作区并生成 PLAN.md：{exp_p}",
                                            type="positive",
                                        )
                                    except Exception as exc:
                                        ui.notify(f"创建实验失败: {exc}", type="negative")

                                ui.button(
                                    "基于此质询报告创建实验工作区 (PLAN.md)",
                                    on_click=_make_exp,
                                ).props("dense color=primary").classes("mt-2")
                            ui.notify("三档反方质询报告已生成并落盘", type="positive")
                            refresh_history_reports()
                            refresh_header()
                        except Exception as exc:
                            challenge_status.text = f"质询生成失败: {exc}"
                            ui.notify(f"反方质询失败: {exc}", type="negative")

                    challenge_btn.on_click(do_challenge)

                with ui.card().classes("w-full mt-4"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label("历史三档反方质询报告（runtime/reports）").classes("font-semibold")

                        def open_reports_dir() -> None:
                            controller.config.reports_dir.mkdir(parents=True, exist_ok=True)
                            if hasattr(os, "startfile"):
                                os.startfile(str(controller.config.reports_dir))

                        ui.button("打开报告目录 ↗", on_click=open_reports_dir).props("dense flat")

                    with ui.row().classes("w-full items-center gap-3"):
                        hist_report_sel = ui.select(
                            options=[str(p) for p in controller.list_challenge_reports()],
                            label="选择已落盘的历史质询报告",
                        ).classes("flex-1")

                        def do_exp_from_history() -> None:
                            if not hist_report_sel.value:
                                ui.notify("请先选择一份历史质询报告。", type="warning")
                                return
                            try:
                                loaded = controller.load_challenge_report(
                                    Path(str(hist_report_sel.value))
                                )
                                exp_p = controller.create_experiment_from_challenge(loaded)
                                render_experiments()
                                ui.notify(
                                    f"已基于历史报告创建实验工作区：{exp_p}",
                                    type="positive",
                                )
                            except Exception as exc:
                                ui.notify(f"创建实验失败: {exc}", type="negative")

                        ui.button(
                            "基于历史报告建实验 (PLAN.md)",
                            on_click=do_exp_from_history,
                        ).props("dense color=primary")

                    hist_report_view = ui.html(
                        "<p class='text-xs text-slate-400'>选择一份历史报告以预览内容。</p>",
                        sanitize=False,
                    ).classes(
                        "w-full max-h-80 overflow-y-auto bg-slate-900 p-3 rounded "
                        "kb-selectable kb-math-view kb-math-target"
                    )

                    def on_hist_report_change(e: Any) -> None:
                        if not e.value:
                            return
                        md_p = Path(str(e.value))
                        if md_p.exists():
                            hist_report_view.set_content(
                                render_markdown_with_math_html(md_p.read_text(encoding="utf-8"))
                            )

                    def refresh_history_reports() -> None:
                        hist_report_sel.options = [
                            str(p) for p in controller.list_challenge_reports()
                        ]
                        hist_report_sel.update()

                    hist_report_sel.on_value_change(on_hist_report_change)

            # --- Tab 5: Isolated Experiment Workspaces ---
            with ui.tab_panel(tab_exp):
                with ui.row().classes("items-center gap-3"):
                    exp_in = ui.input("新建实验 ID（例如 exp_mla_cpu）").classes("w-72")

                    def do_new_exp() -> None:
                        try:
                            path = controller.create_experiment(exp_in.value)
                            controller.snapshot_resources(exp_in.value)
                            ui.notify(f"已创建隔离实验工作区: {path}", type="positive")
                            render_experiments()
                        except Exception as exc:
                            ui.notify(f"创建失败: {exc}", type="negative")

                    ui.button("创建实验工作区", on_click=do_new_exp).props("color=primary")

                exp_list_box = ui.column().classes("w-full gap-2 mt-4")

                def render_experiments() -> None:
                    exp_list_box.clear()
                    exps = controller.list_experiments()
                    with exp_list_box:
                        if not exps:
                            ui.label("暂无实验工作区。").classes("text-slate-400")
                            return
                        for exp_id in exps:
                            with (
                                ui.card().classes("w-full"),
                                ui.row().classes("items-center justify-between w-full"),
                            ):
                                ui.label(exp_id).classes("font-semibold")
                                with ui.row().classes("gap-2"):

                                    def _snap(eid: str = exp_id) -> None:
                                        snap = controller.snapshot_resources(eid)
                                        msg = (
                                            f"RSS={snap.rss_mb}MB | "
                                            f"线程限制={snap.cpu_thread_limit}"
                                        )
                                        ui.notify(msg, type="info")

                                    def _clean(eid: str = exp_id) -> None:
                                        rep = controller.cleanup_experiment(eid)
                                        msg = (
                                            f"清理完成：链接 {rep.removed_links}，"
                                            f"临时项 {rep.removed_temp_paths}（外置数据安全）"
                                        )
                                        ui.notify(msg, type="positive")

                                    ui.button("记录资源快照", on_click=_snap).props("dense flat")
                                    ui.button("安全清理（铁律）", on_click=_clean).props(
                                        "dense color=warning"
                                    )

                render_experiments()

                with ui.card().classes("w-full mt-4"):
                    ui.label(
                        "实验文档编辑、4 线程 CPU 护栏运行器与指标记录 "
                        "(PLAN.md / summary.md / metrics.json)"
                    ).classes("font-semibold")
                    with ui.row().classes("w-full items-center gap-3 mt-1"):
                        active_exp_sel = ui.select(
                            options=controller.list_experiments(),
                            value=(
                                controller.list_experiments()[0]
                                if controller.list_experiments()
                                else None
                            ),
                            label="当前实验工作区",
                        ).classes("w-64")
                        doc_type_sel = ui.select(
                            options=["PLAN.md", "summary.md"],
                            value="PLAN.md",
                            label="编辑文档",
                        ).classes("w-40")

                        def open_active_exp_dir() -> None:
                            eid = str(active_exp_sel.value or "").strip()
                            if not eid:
                                ui.notify("请先选择实验工作区。", type="warning")
                                return
                            target = controller.config.workspace_root / eid
                            if target.exists() and hasattr(os, "startfile"):
                                os.startfile(str(target))

                        ui.button(
                            "刷新实验列表", on_click=lambda: refresh_active_exp_selector()
                        ).props("dense flat")
                        ui.button("打开实验目录 ↗", on_click=open_active_exp_dir).props(
                            "dense flat"
                        )

                    with ui.row().classes("w-full gap-4 mt-2"):
                        with ui.column().classes("flex-1 gap-2"):
                            doc_editor = (
                                ui.textarea(label="Markdown 源码编辑（支持 LaTeX）")
                                .classes("w-full font-mono text-xs")
                                .props("rows=12")
                            )
                            with ui.row().classes("gap-2"):

                                def load_active_doc() -> None:
                                    eid = str(active_exp_sel.value or "").strip()
                                    fname = str(doc_type_sel.value or "PLAN.md")
                                    if not eid:
                                        doc_editor.value = ""
                                        doc_preview.set_content(
                                            "<p class='text-xs text-slate-400'>"
                                            "请先创建或选择实验工作区。</p>"
                                        )
                                        return
                                    try:
                                        txt = controller.read_experiment_doc(eid, fname)
                                        doc_editor.value = txt
                                        doc_preview.set_content(
                                            render_markdown_with_math_html(txt)
                                            if txt.strip()
                                            else "<p class='text-xs text-slate-400'>文档为空。</p>"
                                        )
                                    except Exception as exc:
                                        ui.notify(f"读取文档失败: {exc}", type="negative")

                                def save_active_doc() -> None:
                                    eid = str(active_exp_sel.value or "").strip()
                                    fname = str(doc_type_sel.value or "PLAN.md")
                                    if not eid:
                                        ui.notify("请先选择实验工作区。", type="warning")
                                        return
                                    try:
                                        txt = str(doc_editor.value or "")
                                        controller.write_experiment_doc(eid, fname, txt)
                                        doc_preview.set_content(
                                            render_markdown_with_math_html(txt)
                                            if txt.strip()
                                            else "<p class='text-xs text-slate-400'>文档为空。</p>"
                                        )
                                        ui.notify(f"已保存 {eid}/{fname}", type="positive")
                                    except Exception as exc:
                                        ui.notify(f"保存文档失败: {exc}", type="negative")

                                ui.button("保存文档", on_click=save_active_doc).props(
                                    "dense color=primary"
                                )
                                ui.button("重新加载", on_click=load_active_doc).props("dense flat")

                        with ui.column().classes("flex-1 gap-1"):
                            ui.label("实时渲染预览").classes("text-xs text-slate-400")
                            doc_preview = ui.html("", sanitize=False).classes(
                                "w-full max-h-80 overflow-y-auto bg-slate-900 p-3 rounded "
                                "kb-selectable kb-math-view kb-math-target"
                            )

                    ui.separator().classes("my-3")
                    with ui.row().classes("w-full items-center gap-3"):
                        exp_script_in = ui.input(
                            "实验脚本相对路径（例如 run.py）",
                            value="run.py",
                        ).classes("flex-1")
                        exp_timeout_in = ui.number(
                            "超时限制 (秒)",
                            value=120,
                            min=1,
                            max=3600,
                            step=10,
                        ).classes("w-36")
                        run_exp_btn = ui.button("4 线程 CPU 护栏运行并记录 metrics.json").props(
                            "color=positive"
                        )

                    run_metrics_box = ui.column().classes("w-full gap-1 mt-2")

                    def render_active_metrics() -> None:
                        run_metrics_box.clear()
                        eid = str(active_exp_sel.value or "").strip()
                        if not eid:
                            return
                        scripts = controller.list_experiment_scripts(eid)
                        if scripts and (
                            not exp_script_in.value or exp_script_in.value not in scripts
                        ):
                            exp_script_in.value = scripts[0]
                        m = controller.load_experiment_metrics(eid)
                        with run_metrics_box:
                            if m is None:
                                found = ", ".join(scripts) or "无"
                                ui.label(
                                    f"当前实验暂无 metrics.json（发现脚本: {found}）。"
                                ).classes("text-xs text-slate-400")
                                return
                            status_cls = (
                                "text-emerald-300"
                                if m.exit_code == 0 and not m.timed_out
                                else "text-red-300"
                            )
                            ui.label(
                                f"最近运行：{m.script} | 退出码={m.exit_code} | "
                                f"超时={m.timed_out} | 耗时={m.duration_sec}s | "
                                f"峰值 RSS={m.peak_rss_mb}MB | 结束 RSS={m.final_rss_mb}MB | "
                                f"线程护栏={m.cpu_thread_limit}"
                            ).classes(f"text-xs font-semibold {status_cls}")
                            if m.custom_metrics:
                                ui.label(
                                    "自定义指标："
                                    + json.dumps(m.custom_metrics, ensure_ascii=False)
                                ).classes("text-xs text-sky-300")
                            if m.stdout_tail.strip():
                                ui.code(m.stdout_tail[-800:]).classes("w-full text-xs")
                            if m.stderr_tail.strip():
                                ui.label("stderr 尾部：").classes("text-xs text-red-400")
                                ui.code(m.stderr_tail[-800:]).classes("w-full text-xs")

                    async def do_run_experiment_script() -> None:
                        eid = str(active_exp_sel.value or "").strip()
                        script = str(exp_script_in.value or "").strip()
                        if not eid or not script:
                            ui.notify("请先选择实验工作区并指定 Python 脚本。", type="warning")
                            return
                        timeout_s = max(1.0, float(exp_timeout_in.value or 120.0))
                        ui.notify(
                            f"正在 4 线程护栏下运行 {eid}/{script}（超时 {timeout_s}s）...",
                            type="info",
                        )
                        try:
                            m = await run.io_bound(
                                controller.run_experiment_script,
                                eid,
                                script,
                                timeout_s,
                            )
                            render_active_metrics()
                            render_exp_compare_table()
                            ui.notify(
                                f"运行完成：exit={m.exit_code}, 耗时={m.duration_sec}s, "
                                f"峰值RSS={m.peak_rss_mb}MB",
                                type=(
                                    "positive"
                                    if m.exit_code == 0 and not m.timed_out
                                    else "warning"
                                ),
                            )
                        except Exception as exc:
                            ui.notify(f"运行失败: {exc}", type="negative")

                    run_exp_btn.on_click(do_run_experiment_script)

                    def refresh_active_exp_selector() -> None:
                        exps = controller.list_experiments()
                        active_exp_sel.options = exps
                        if exps and active_exp_sel.value not in exps:
                            active_exp_sel.value = exps[0]
                        active_exp_sel.update()
                        load_active_doc()
                        render_active_metrics()

                    def _on_active_exp_change(_e: Any) -> None:
                        load_active_doc()
                        render_active_metrics()

                    active_exp_sel.on_value_change(_on_active_exp_change)
                    doc_type_sel.on_value_change(lambda _e: load_active_doc())
                    load_active_doc()
                    render_active_metrics()

                with ui.card().classes("w-full mt-4"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label("多实验指标横向对比表 (metrics.json)").classes("font-semibold")
                        ui.button("刷新对比表", on_click=lambda: render_exp_compare_table()).props(
                            "dense flat"
                        )
                    exp_compare_box = ui.column().classes("w-full mt-2")

                    def render_exp_compare_table() -> None:
                        exp_compare_box.clear()
                        rows = controller.compare_experiments()
                        with exp_compare_box:
                            if not rows:
                                ui.label(
                                    "暂无已记录 metrics.json 的实验，"
                                    "运行任意实验脚本后即可横向对比。"
                                ).classes("text-xs text-slate-400")
                                return
                            cols = [
                                {"name": k, "label": k, "field": k}
                                for k in rows[0]
                                if k != "timestamp"
                            ]
                            ui.table(columns=cols, rows=rows, row_key="exp_id").classes(
                                "w-full"
                            ).props("dense flat bordered")

                    render_exp_compare_table()

                with ui.card().classes("w-full mt-4"):
                    ui.label(
                        "代码快照轻量源码检索（关键词 / class / def 定位并引用到实验 PLAN.md）"
                    ).classes("font-semibold")
                    with ui.row().classes("w-full items-center gap-3 mt-1"):
                        code_q_in = ui.input(
                            "检索关键词或符号名（如 forward / MLA / * 列出全部定义）"
                        ).classes("flex-1")
                        code_repo_sel = ui.select(
                            options=["全部快照"]
                            + [str(s["repo_name"]) for s in controller.list_github_snapshots()],
                            value="全部快照",
                            label="限定仓库",
                        ).classes("w-48")
                        code_mode_sel = ui.select(
                            options={
                                "keyword": "关键词",
                                "symbol": "class + def 定义",
                                "class": "仅 class / struct",
                                "def": "仅 def 函数",
                            },
                            value="keyword",
                            label="检索模式",
                        ).classes("w-44")
                        code_ext_in = ui.input("扩展名过滤（可选，如 .py,.cu）").classes("w-44")
                        code_search_btn = ui.button("搜索源码").props("color=primary")

                    code_hits_box = ui.column().classes("w-full gap-2 mt-2")

                    def do_search_code() -> None:
                        q = (code_q_in.value or "").strip()
                        if not q:
                            ui.notify("请输入源码检索关键词或符号名。", type="warning")
                            return
                        repo_val = str(code_repo_sel.value or "全部快照")
                        repo_filter = None if repo_val in ("", "全部快照") else repo_val
                        ext_raw = (code_ext_in.value or "").strip()
                        exts = (
                            tuple(e.strip() for e in ext_raw.split(",") if e.strip())
                            if ext_raw
                            else None
                        )
                        try:
                            hits = controller.search_code_snapshots(
                                query=q,
                                repo_name=repo_filter,
                                mode=str(code_mode_sel.value or "keyword"),
                                extensions=exts,
                                limit=30,
                            )
                            code_hits_box.clear()
                            with code_hits_box:
                                if not hits:
                                    ui.label("未命中任何代码快照片段。").classes(
                                        "text-xs text-slate-400"
                                    )
                                    return
                                ui.label(f"共命中 {len(hits)} 处源码片段：").classes(
                                    "text-xs text-emerald-300"
                                )
                                for hit in hits:
                                    ref_md = format_code_reference_markdown(hit)
                                    with ui.card().classes("w-full bg-slate-900/80"):
                                        with ui.row().classes(
                                            "w-full items-center justify-between"
                                        ):
                                            sym_tag = (
                                                f" · {hit.symbol_kind} {hit.symbol_name}"
                                                if hit.symbol_name
                                                else ""
                                            )
                                            ui.label(
                                                f"{hit.repo_name}/{hit.rel_path}:"
                                                f"{hit.line_number}{sym_tag}"
                                            ).classes("text-xs font-semibold text-sky-300")
                                            with ui.row().classes("gap-1"):

                                                def _copy_ref(md_text: str = ref_md) -> None:
                                                    ui.run_javascript(
                                                        "navigator.clipboard.writeText("
                                                        f"{json.dumps(md_text)})"
                                                    )
                                                    ui.notify(
                                                        "已复制代码引用 Markdown 到剪贴板",
                                                        type="positive",
                                                    )

                                                def _append_ref(target_hit: Any = hit) -> None:
                                                    eid = str(active_exp_sel.value or "").strip()
                                                    if not eid:
                                                        ui.notify(
                                                            "请先在上方选择目标实验工作区。",
                                                            type="warning",
                                                        )
                                                        return
                                                    try:
                                                        append_fn = (
                                                            controller.append_code_reference_to_plan
                                                        )
                                                        plan_p = append_fn(eid, target_hit)
                                                        if doc_type_sel.value == "PLAN.md":
                                                            load_active_doc()
                                                        ui.notify(
                                                            f"已追加代码引用到 {plan_p.name}",
                                                            type="positive",
                                                        )
                                                    except Exception as exc:
                                                        ui.notify(
                                                            f"追加失败: {exc}",
                                                            type="negative",
                                                        )

                                                ui.button("复制引用", on_click=_copy_ref).props(
                                                    "dense flat size=sm"
                                                )
                                                ui.button(
                                                    "追加到当前实验 PLAN.md",
                                                    on_click=_append_ref,
                                                ).props("dense color=secondary size=sm")
                                        ui.code(hit.snippet).classes("w-full text-xs")
                        except Exception as exc:
                            ui.notify(f"源码检索失败: {exc}", type="negative")

                    code_search_btn.on_click(do_search_code)
                    code_q_in.on("keydown.enter", do_search_code)

                with ui.card().classes("w-full mt-6"):
                    ui.label(
                        "已锁定的论文官方代码快照"
                        "（--depth 1 浅克隆 · 仅保留源码 · 自动过滤权重与大依赖）"
                    ).classes("font-semibold")
                    ui.label(
                        f"快照存储位置（只读底盘）：{controller.config.github_snapshots_dir}"
                    ).classes("text-xs text-emerald-300")
                    with ui.row().classes("w-full items-center gap-3 mt-1"):
                        gh_url_in = ui.input(
                            "GitHub 仓库 URL（例如 https://github.com/Dao-AILab/flash-attention）"
                        ).classes("flex-1")
                        gh_sha_in = ui.input("指定 Commit SHA（可选）").classes("w-52")

                        async def do_snapshot_manual() -> None:
                            url = (gh_url_in.value or "").strip()
                            if not url:
                                ui.notify("请输入 GitHub 仓库 URL。", type="warning")
                                return
                            ui.notify("正在 --depth 1 浅克隆并裁剪非代码大文件...", type="info")
                            try:
                                snap_dir = await run.io_bound(
                                    controller.snapshot_repo,
                                    url,
                                    (gh_sha_in.value or "").strip() or None,
                                    True,
                                )
                                render_snapshots()
                                ui.notify(f"纯代码快照已只读锁定：{snap_dir.name}", type="positive")
                            except Exception as exc:
                                ui.notify(f"拉取失败: {exc}", type="negative")

                        ui.button("拉取纯代码快照", on_click=do_snapshot_manual).props(
                            "color=secondary"
                        )
                        ui.button(
                            "一键拉取全部论文纯代码快照",
                            on_click=do_snapshot_all_papers,
                        ).props("color=teal")
                    snapshots_box = ui.column().classes("w-full gap-2 mt-3")

                    def render_snapshots() -> None:
                        snapshots_box.clear()
                        snaps = controller.list_github_snapshots()
                        with snapshots_box:
                            if not snaps:
                                ui.label("暂未拉取任何论文代码快照。").classes(
                                    "text-xs text-slate-400"
                                )
                                return
                            for s in snaps:
                                lp = str(s["local_path"])
                                with (
                                    ui.card().classes("w-full bg-slate-900/70"),
                                    ui.row().classes("w-full items-center justify-between"),
                                ):
                                    with ui.column().classes("gap-0"):
                                        ui.label(
                                            f"{s['repo_name']}  "
                                            f"(SHA: {str(s.get('locked_commit_sha', ''))[:10]})"
                                        ).classes("font-semibold text-sm")
                                        ui.label(
                                            f"保留源码: {s.get('kept_files', 0)} 个 | "
                                            f"过滤大文件/依赖: {s.get('pruned_files', 0)} 个 | "
                                            f"总占用: {s.get('total_size_kb', 0.0)} KB"
                                        ).classes("text-xs text-slate-300")

                                    def _open_snap(target_p: str = lp) -> None:
                                        if hasattr(os, "startfile"):
                                            os.startfile(target_p)

                                    ui.button("打开代码目录 ↗", on_click=_open_snap).props(
                                        "dense flat"
                                    )

                    render_snapshots()

        refresh_header()


def launch_desktop(native: bool = True, port: int = 8765) -> None:
    """Launch the NiceGUI desktop application (Windows WebView2 native window by default)."""
    controller = DesktopController()
    build_desktop_ui(controller)
    ui.run(
        title="AI Arch KB — 个人科研知识库与实验系统",
        native=native,
        window_size=(1280, 820),
        port=port,
        reload=False,
    )
