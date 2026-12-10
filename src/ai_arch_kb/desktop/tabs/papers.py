"""Tab 2: Collapsible paper import tools, paginated paper library, and modal dual-source reader."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from nicegui import run, ui

from ai_arch_kb.desktop.controller import TaskCancelledError
from ai_arch_kb.desktop.ui_shared import (
    UIContext,
    copy_to_clipboard,
    open_local_path,
    render_markdown_with_math_html,
    run_with_button_loading,
)
from ai_arch_kb.ledger import BudgetExceededError


def build_papers_tab(ctx: UIContext) -> None:
    controller = ctx.controller
    state: dict[str, Any] = {
        "page": 1,
        "page_size": 20,
        "reader_pid": "",
        "reader_lang": "en",
    }

    # --- Modal Dual-Source Paper Reader & Format Fix Dialog ---
    delete_confirm_dialog = ui.dialog()
    reader_dialog = ui.dialog().props("persistent")
    with (
        reader_dialog,
        ui.card()
        .style("width: 90vw; max-width: 1200px; height: 86vh;")
        .classes("column no-wrap gap-2 p-4"),
    ):
        with ui.row().classes("w-full items-center justify-between no-wrap"):
            reader_title = ui.label("双源本对照阅读器").classes("text-base font-bold truncate")
            with ui.row().classes("items-center gap-2 shrink-0"):
                max_claims_in = ui.number(
                    "抽取上限",
                    value=8,
                    min=1,
                    max=20,
                    step=1,
                ).classes("w-24")
                reader_extract_btn = ui.button("抽取+AI二审入库").props("dense color=accent")
                reader_zh_btn = ui.button("全文翻译").props("dense color=indigo")
                reader_reparse_btn = ui.button("重新解析").props("dense color=secondary")
                reader_refetch_btn = ui.button("重新拉取").props("dense color=teal")
                ui.button(
                    "复制当前 MD",
                    on_click=lambda: _copy_reader_md(),
                ).props("dense flat")
                ui.button(
                    "打开目录 ↗",
                    on_click=lambda: _open_reader_dir(),
                ).props("dense flat")
                ui.button(
                    "删除论文",
                    on_click=lambda: delete_confirm_dialog.open(),
                ).props("dense flat color=negative")
                ui.button("关闭", on_click=reader_dialog.close).props("dense flat color=grey")

        with ui.row().classes("w-full items-center justify-between"):
            reader_status = ui.label("").classes("text-xs text-slate-300")
            reader_lang_toggle = ui.toggle(
                {"en": "英文原文 (paper.md)", "zh": "中文全文 (paper_zh.md)"},
                value="en",
            ).props("dense no-caps toggle-color=primary")

        with (
            ui.element("div")
            .style("flex: 1 1 auto; min-height: 0; overflow-y: auto; display: block;")
            .classes("w-full pr-1")
        ):
            reader_warnings_box = ui.column().classes("w-full gap-2 mb-3 kb-selectable")
            with ui.expansion(
                "在线修复 Markdown 格式（修改错误公式/补全正文后保存并重新校验）",
                value=False,
            ).classes("w-full bg-slate-900/70 rounded mb-3") as reader_fix_exp:
                ui.label(
                    "格式规范：行内公式用成对 $...$，块级公式用 $$...$$，"
                    "普通美元金额写 USD 或 \\$。保存时自动临时解锁底盘并立即回锁。"
                ).classes("text-xs text-slate-400")
                reader_md_editor = (
                    ui.textarea(label="编辑当前论文 paper.md")
                    .classes("w-full font-mono text-xs mt-1")
                    .props("rows=14")
                )
                with ui.row().classes("w-full items-center gap-3 mt-2"):
                    reader_note_in = ui.input(
                        "人工确认备注（可选，例如：空章节为父标题，已核对原文）"
                    ).classes("flex-1")
                    ui.button(
                        "保存修改并重新校验格式",
                        on_click=lambda: _save_reader_md(),
                    ).props("color=primary")
                    ui.button(
                        "人工确认无误（放行）",
                        on_click=lambda: _confirm_reader_paper(),
                    ).props("color=positive")

            reader_md_html = ui.html("", sanitize=False).classes(
                "w-full bg-slate-900 p-4 rounded overflow-x-auto "
                "kb-selectable kb-math-view kb-math-target"
            )

    with delete_confirm_dialog, ui.card().classes("p-4 gap-3"):
        ui.label("确认删除该论文？").classes("text-base font-bold text-red-400")
        ui.label(
            "将从只读底盘删除该论文的 HTML/Markdown/锚点缓存、"
            "中文简介与待审核结论（自动回锁底盘）。"
        ).classes("text-xs text-slate-300")
        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("取消", on_click=delete_confirm_dialog.close).props("flat")

            confirm_del_btn = ui.button("确认删除").props("color=negative")

            async def _confirm_delete_paper() -> None:
                pid = str(state["reader_pid"])
                if not pid:
                    delete_confirm_dialog.close()
                    return

                async def _task() -> None:
                    try:
                        ok = await run.io_bound(controller.delete_paper, pid)
                        delete_confirm_dialog.close()
                        reader_dialog.close()
                        ctx.emit("papers", "review", "header", "overview")
                        ui.notify(
                            f"已删除论文 {pid}" if ok else f"未找到论文 {pid}",
                            type="positive" if ok else "warning",
                        )
                    except Exception as exc:
                        delete_confirm_dialog.close()
                        ui.notify(f"删除失败: {exc}", type="negative")

                await run_with_button_loading(confirm_del_btn, _task)

            confirm_del_btn.on_click(_confirm_delete_paper)

    def _open_reader_dir() -> None:
        pid = str(state["reader_pid"])
        if pid:
            open_local_path(controller.config.sources_dir / pid)

    def _copy_reader_md() -> None:
        pid = str(state["reader_pid"])
        if not pid:
            return
        if state["reader_lang"] == "zh":
            zh_md = controller.read_paper_zh_markdown(pid)
            if zh_md:
                copy_to_clipboard(zh_md, f"已复制 {pid} 的中文全文 Markdown")
                return
        bundle = controller.read_paper_bundle(pid)
        copy_to_clipboard(str(bundle["markdown"]), f"已复制 {pid} 的英文原文 Markdown")

    def _save_reader_md() -> None:
        pid = str(state["reader_pid"])
        if not pid:
            return
        try:
            rem = controller.save_edited_paper_markdown(pid, str(reader_md_editor.value or ""))
            open_paper_reader(pid, open_dialog=False)
            ctx.emit("papers", "overview")
            ui.notify(
                f"已保存并重新校验：剩余 {len(rem)} 条预警（底盘已自动回锁）",
                type="positive" if not rem else "info",
            )
        except Exception as exc:
            ui.notify(f"保存失败: {exc}", type="negative")

    def _confirm_reader_paper() -> None:
        pid = str(state["reader_pid"])
        if not pid:
            return
        controller.mark_paper_format_reviewed(
            pid,
            note=str(reader_note_in.value or "人工核对确认无误"),
        )
        open_paper_reader(pid, open_dialog=False)
        ctx.emit("papers", "overview")
        ui.notify(f"{pid} 已确认格式无误并放行", type="positive")

    async def _do_reader_reparse() -> None:
        pid = str(state["reader_pid"])
        if not pid:
            return

        async def _task() -> None:
            try:
                parsed = await run.io_bound(controller.reparse_paper, pid)
                open_paper_reader(pid, open_dialog=False)
                ctx.emit("papers", "overview")
                ui.notify(
                    f"已重解析 {pid} 公式与锚点（剩余预警 {len(parsed.warnings)} 条）",
                    type="positive",
                )
            except Exception as exc:
                ui.notify(f"重解析失败: {exc}", type="negative")

        await run_with_button_loading(reader_reparse_btn, _task)

    async def _do_reader_extract() -> None:
        pid = str(state["reader_pid"])
        if not pid:
            return

        async def _task() -> None:
            limit_val = max(1, int(max_claims_in.value or 8))
            ext_m, rev_m = controller.get_extract_review_models()
            reader_status.text = (
                f"正在基于 paper.md 全文抽取（{ext_m}）并用 {rev_m} 交叉二审入库 {pid}..."
            )
            try:
                res = await run.io_bound(controller.extract_and_audit_paper, pid, limit_val, True)
                summary = (
                    f"全文流水线完成：{pid} | 抽取 {res['extracted']} 条 | "
                    f"二审过审入库 {len(res['approved'])} 条 | "
                    f"驳回 {len(res['rejected'])} 条 | "
                    f"待人工 {len(res['needs_human'])} 条"
                )
                reader_status.text = summary
                ui.notify(summary, type="positive")
                ctx.emit("review", "header", "overview")
            except Exception as exc:
                reader_status.text = f"抽取/二审失败: {exc}"
                ui.notify(f"抽取或二审失败: {exc}", type="negative")

        await run_with_button_loading(reader_extract_btn, _task)

    async def _do_reader_refetch() -> None:
        pid = str(state["reader_pid"])
        if not pid:
            return

        async def _task() -> None:
            reader_status.text = f"正在从 arXiv / ar5iv 重新拉取 {pid}..."
            try:
                parsed = await run.io_bound(controller.refetch_paper, pid)
                open_paper_reader(pid, open_dialog=False)
                ctx.emit("papers", "header", "overview")
                ui.notify(
                    f"已重新拉取 {pid}（锚点 {len(parsed.anchors)}，预警 {len(parsed.warnings)}）",
                    type="positive",
                )
            except Exception as exc:
                reader_status.text = f"重新拉取失败: {exc}"
                ui.notify(f"重新拉取失败: {exc}", type="negative")

        await run_with_button_loading(reader_refetch_btn, _task)

    async def _do_reader_translate_full() -> None:
        pid = str(state["reader_pid"])
        if not pid:
            return

        async def _task() -> None:
            reader_status.text = f"正在调用一档模型分段翻译 {pid} 全文并保存为 paper_zh.md..."
            try:
                await run.io_bound(controller.translate_paper_full, pid, None, False, 4500, None)
                open_paper_reader(pid, open_dialog=False, lang="zh")
                ctx.emit("papers", "header", "overview")
                ui.notify(f"{pid} 全文翻译已完成并落盘为 paper_zh.md", type="positive")
            except Exception as exc:
                reader_status.text = f"全文翻译失败: {exc}"
                ui.notify(f"全文翻译失败: {exc}", type="negative")

        await run_with_button_loading(reader_zh_btn, _task)

    def _render_reader_body() -> None:
        pid = str(state["reader_pid"])
        if not pid:
            return
        if state["reader_lang"] == "zh":
            zh_md = controller.read_paper_zh_markdown(pid)
            if zh_md.strip():
                reader_md_html.set_content(render_markdown_with_math_html(zh_md))
            else:
                reader_md_html.set_content(
                    "<p class='text-slate-400'>该论文尚未生成中文全文。"
                    "请点击顶部「全文翻译」按钮调用 API 翻译并永久保存为 paper_zh.md。</p>"
                )
        else:
            bundle = controller.read_paper_bundle(pid)
            reader_md_html.set_content(render_markdown_with_math_html(str(bundle["markdown"])))
        ui.run_javascript("setTimeout(() => window.kbRenderMath(), 100);")

    def _on_reader_lang_change(e: Any) -> None:
        state["reader_lang"] = str(e.value or "en")
        _render_reader_body()

    reader_lang_toggle.on_value_change(_on_reader_lang_change)
    reader_reparse_btn.on_click(_do_reader_reparse)
    reader_refetch_btn.on_click(_do_reader_refetch)
    reader_zh_btn.on_click(_do_reader_translate_full)
    reader_extract_btn.on_click(_do_reader_extract)

    def open_paper_reader(
        target_pid: str,
        open_dialog: bool = True,
        lang: str = "en",
    ) -> None:
        state["reader_pid"] = target_pid
        state["reader_lang"] = lang
        reader_lang_toggle.value = lang
        reader_lang_toggle.update()
        bundle = controller.read_paper_bundle(target_pid)
        card = controller.get_paper_card(target_pid)
        reader_title.text = f"[{target_pid}] {card['title']}"
        zh_tag = "已存 paper_zh.md" if card["has_zh_full"] else "未全文翻译"
        reader_status.text = (
            f"格式状态: {card['format_status']} | 锚点: {card['anchor_count']} | "
            f"格式预警: {card['blocking_warning_count']} | 中文全文: {zh_tag}"
        )
        _render_reader_body()
        reader_md_editor.value = str(bundle["markdown"])
        reader_note_in.value = str(card.get("format_review_note", ""))

        reader_warnings_box.clear()
        with reader_warnings_box:
            if card["format_reviewed"]:
                note_txt = card["format_review_note"] or "无"
                ui.label(f"该论文已由人工确认格式无误（备注：{note_txt}）。").classes(
                    "text-xs text-teal-300 font-semibold"
                )
            details = card["warning_details"]
            if details:
                ui.label(f"检测到 {len(details)} 处格式预警（含位置与修复方式）：").classes(
                    "text-red-400 font-semibold text-sm"
                )
                for wd in details:
                    excerpt_txt = str(wd["excerpt"])
                    with ui.card().classes(
                        "w-full bg-red-950/30 border border-red-800/50 p-2 kb-selectable"
                    ):
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label(
                                f"[{wd['code_zh']}] #{wd['anchor_id']}（{wd['anchor_title']}）"
                            ).classes("text-xs font-semibold text-red-300")
                            ui.button(
                                "复制片段",
                                on_click=lambda txt=excerpt_txt: copy_to_clipboard(
                                    txt, "已复制出错原文片段"
                                ),
                            ).props("dense flat size=sm")
                        ui.html(
                            render_markdown_with_math_html(f"**出错原文片段：** {excerpt_txt}"),
                            sanitize=False,
                        ).classes("text-xs text-slate-200 kb-math-target kb-selectable")
                        ui.label(f"如何修复：{wd['fix_hint']}").classes("text-xs text-amber-300")
            else:
                ui.label("未发现结构或公式异常预警，格式完全正常。").classes(
                    "text-xs text-emerald-400"
                )

        if open_dialog:
            reader_fix_exp.value = False
            reader_dialog.open()
        ui.run_javascript("setTimeout(() => window.kbRenderMath(), 100);")

    # --- Collapsible Import & Discovery Drawer ---
    with ui.expansion(
        "导入新论文 / 批量 CSV 导入 / arXiv 自动发现（点击展开）",
        value=False,
    ).classes("w-full bg-slate-900/70 rounded"):
        with ui.row().classes("w-full gap-4"):
            with ui.card().classes("flex-1"):
                ui.label("在线拉取 arXiv HTML 论文").classes("font-semibold text-sm")
                with ui.row().classes("w-full items-center gap-2"):
                    arxiv_in = ui.input("arXiv ID（例如 2405.04434）").classes("flex-1")
                    arxiv_btn = ui.button("拉取并归档").props("color=primary dense")

                async def do_ingest_arxiv() -> None:
                    aid = (arxiv_in.value or "").strip()
                    if not aid:
                        ui.notify("请输入 arXiv ID。", type="warning")
                        return

                    async def _task() -> None:
                        try:
                            parsed = await run.io_bound(controller.ingest_arxiv, aid)
                            ui.notify(
                                f"已归档 {parsed.paper_id}（锚点 {len(parsed.anchors)}，"
                                f"预警 {len(parsed.warnings)}）",
                                type="positive",
                            )
                            ctx.emit("papers", "header", "overview")
                        except Exception as exc:
                            ui.notify(f"拉取失败: {exc}", type="negative")

                    await run_with_button_loading(arxiv_btn, _task)

                arxiv_btn.on_click(do_ingest_arxiv)

            with ui.card().classes("flex-1"):
                ui.label("导入本地可信 HTML 论文").classes("font-semibold text-sm")
                with ui.row().classes("w-full items-center gap-2"):
                    local_id = ui.input("论文 ID").classes("w-32")
                    local_path = ui.input("本地 .html 完整路径").classes("flex-1")
                    local_btn = ui.button("导入").props("color=secondary dense")

                def do_ingest_local() -> None:
                    try:
                        parsed = controller.ingest_local_html(
                            local_id.value, Path(local_path.value)
                        )
                        ui.notify(
                            f"已归档 {parsed.paper_id}（锚点 {len(parsed.anchors)}，"
                            f"预警 {len(parsed.warnings)}）",
                            type="positive",
                        )
                        ctx.emit("papers", "header", "overview")
                    except Exception as exc:
                        ui.notify(f"导入失败: {exc}", type="negative")

                local_btn.on_click(do_ingest_local)

        # CSV Batch Import
        with ui.card().classes("w-full mt-3"):
            with ui.row().classes("w-full items-center justify-between"):
                ui.label("批量 CSV 导入 arXiv 论文（可视化选择 + 自动跳过已缓存）").classes(
                    "font-semibold text-sm"
                )
                with ui.row().classes("gap-2"):
                    ui.button(
                        "打开论文落盘目录 ↗",
                        on_click=lambda: open_local_path(controller.config.sources_dir),
                    ).props("dense flat size=sm")
                    ui.button(
                        "打开 CSV 目录 ↗",
                        on_click=lambda: open_local_path(controller.default_catalog_path().parent),
                    ).props("dense flat size=sm")

            default_csv = controller.default_catalog_path()
            available_csvs = [str(p) for p in controller.list_available_csv_files()]
            selected_csv_ids: set[str] = set()

            with ui.row().classes("w-full items-center gap-3"):
                csv_preset_in = ui.select(
                    options=available_csvs or [str(default_csv)],
                    value=str(default_csv) if default_csv.exists() else None,
                    label="内置 CSV 目录",
                ).classes("w-64")
                csv_path_in = ui.input(
                    "自定义 CSV 路径",
                    value=str(default_csv) if default_csv.exists() else "",
                ).classes("flex-1")
                csv_cat_in = ui.select(
                    options=["全部"] + controller.list_csv_categories(default_csv),
                    value="全部",
                    label="方向筛选",
                ).classes("w-40")
                csv_kw_in = ui.input("关键词筛选").classes("w-44").props("debounce=250")
                csv_limit_in = ui.number("批量上限", value=5, min=0, step=1).classes("w-24")

            csv_preview_count = ui.label("").classes("text-xs text-slate-400")
            csv_preview_box = ui.column().classes(
                "w-full max-h-48 overflow-y-auto bg-slate-900/80 p-2 rounded gap-1"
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
                rows = controller.preview_csv_papers(
                    target, category=cat, query=str(csv_kw_in.value or "")
                )
                imported_cnt = sum(1 for r in rows if r["already_imported"])
                csv_preview_count.text = (
                    f"匹配 CSV 论文 {len(rows)} 篇（已导入 {imported_cnt} | "
                    f"已勾选 {len(selected_csv_ids)}）"
                )
                with csv_preview_box:
                    for r in rows[:50]:
                        aid = str(r["arxiv_id"])
                        with ui.row().classes("w-full items-center gap-2"):

                            def _toggle(e: Any, target_aid: str = aid) -> None:
                                if e.value:
                                    selected_csv_ids.add(target_aid)
                                else:
                                    selected_csv_ids.discard(target_aid)
                                csv_preview_count.text = (
                                    f"匹配 CSV 论文 {len(rows)} 篇（已导入 {imported_cnt} | "
                                    f"已勾选 {len(selected_csv_ids)}）"
                                )

                            ui.checkbox(value=aid in selected_csv_ids, on_change=_toggle).props(
                                "dense"
                            )
                            ui.badge(aid, color="primary").props("outline")
                            ui.badge(
                                "已导入" if r["already_imported"] else "未导入",
                                color="positive" if r["already_imported"] else "grey",
                            )
                            ui.label(f"[{r['category']}] ({r['year']}) {r['title']}").classes(
                                "text-xs text-slate-200"
                            )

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

            with ui.row().classes("items-center gap-2 mt-2"):
                ui.button("加载/刷新 CSV 列表", on_click=render_csv_preview).props("dense flat")

                def _select_unimported() -> None:
                    target = Path(csv_path_in.value.strip())
                    cat_val = csv_cat_in.value
                    cat = None if cat_val in (None, "", "全部") else str(cat_val)
                    rows = controller.preview_csv_papers(
                        target, category=cat, query=str(csv_kw_in.value or "")
                    )
                    for r in rows[:50]:
                        if not r["already_imported"]:
                            selected_csv_ids.add(str(r["arxiv_id"]))
                    render_csv_preview()

                ui.button("全选未导入", on_click=_select_unimported).props("dense flat")

                def _clear_selected_csv() -> None:
                    selected_csv_ids.clear()
                    render_csv_preview()

                ui.button("清空勾选", on_click=_clear_selected_csv).props("dense flat")
                ingest_sel_btn = ui.button("导入已勾选").props("dense color=primary")
                ingest_batch_btn = ui.button("按分类批量导入").props("dense color=positive")

            async def do_ingest_selected_csv() -> None:
                target = Path(csv_path_in.value.strip())
                if not target.exists() or not selected_csv_ids:
                    ui.notify("请确认 CSV 存在并已勾选论文。", type="warning")
                    return

                async def _task() -> None:
                    ids_to_import = sorted(selected_csv_ids)
                    csv_status_label.text = f"正在导入 {len(ids_to_import)} 篇论文..."
                    try:
                        report = await run.io_bound(
                            controller.ingest_selected_csv_ids, target, ids_to_import
                        )
                        summary = (
                            f"完成：总计 {report.total_rows} | 新拉取 {len(report.succeeded)} | "
                            f"跳过 {len(report.skipped_cached)} | 失败 {len(report.failed)}"
                        )
                        csv_status_label.text = summary
                        selected_csv_ids.difference_update(report.succeeded)
                        ui.notify(summary, type="positive")
                        render_csv_preview()
                        ctx.emit("papers", "header", "overview")
                    except Exception as exc:
                        csv_status_label.text = f"导入失败: {exc}"
                        ui.notify(f"导入失败: {exc}", type="negative")

                await run_with_button_loading(ingest_sel_btn, _task)

            async def do_ingest_csv() -> None:
                target = Path(csv_path_in.value.strip())
                if not target.exists():
                    ui.notify(f"CSV 文件不存在: {target}", type="negative")
                    return

                async def _task() -> None:
                    cat_val = csv_cat_in.value
                    cat = None if cat_val in (None, "", "全部") else str(cat_val)
                    lim_val = int(csv_limit_in.value or 0)
                    lim = lim_val if lim_val > 0 else None
                    csv_status_label.text = "正在后台批量拉取..."
                    try:
                        report = await run.io_bound(controller.ingest_csv, target, cat, lim)
                        summary = (
                            f"完成：总计 {report.total_rows} | 新拉取 {len(report.succeeded)} | "
                            f"跳过 {len(report.skipped_cached)} | 失败 {len(report.failed)}"
                        )
                        csv_status_label.text = summary
                        ui.notify(summary, type="positive")
                        render_csv_preview()
                        ctx.emit("papers", "header", "overview")
                    except Exception as exc:
                        csv_status_label.text = f"批量导入失败: {exc}"
                        ui.notify(f"批量导入失败: {exc}", type="negative")

                await run_with_button_loading(ingest_batch_btn, _task)

            ingest_sel_btn.on_click(do_ingest_selected_csv)
            ingest_batch_btn.on_click(do_ingest_csv)

        # AI + Programmatic arXiv Discovery
        with ui.card().classes("w-full mt-3"):
            ui.label("自动化发现新 arXiv 论文并追加到 CSV").classes("font-semibold text-sm")
            with ui.row().classes("w-full items-center gap-3"):
                disc_topic_in = ui.input("研究主题（如：稀疏注意力、MoE 路由）").classes("flex-1")
                disc_cat_in = ui.input("目标分类（留空自动）").classes("w-40")
                disc_max_in = ui.number("每查询上限", value=8, min=1, max=30, step=1).classes(
                    "w-24"
                )
                disc_ai_sw = ui.switch("AI 扩展", value=True)
                disc_btn = ui.button("自动检索并追加 CSV").props("dense color=accent")
            disc_status = ui.label("").classes("text-xs text-slate-300")

            async def do_discover_arxiv() -> None:
                topic = (disc_topic_in.value or "").strip()
                if not topic:
                    ui.notify("请输入研究主题。", type="warning")
                    return

                async def _task() -> None:
                    target_csv = (
                        Path(csv_path_in.value.strip())
                        if csv_path_in.value and csv_path_in.value.strip()
                        else controller.default_catalog_path()
                    )
                    disc_status.text = "正在查询 arXiv 官方 API..."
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
                            f"新增 {len(rep.added_rows)} 篇写入 CSV | "
                            f"去重跳过 {rep.skipped_existing} 篇"
                        )
                        disc_status.text = summary
                        ui.notify(summary, type="positive")
                        ctx.emit("header")
                    except Exception as exc:
                        disc_status.text = f"自动发现失败: {exc}"
                        ui.notify(f"自动发现失败: {exc}", type="negative")

                await run_with_button_loading(disc_btn, _task)

            disc_btn.on_click(do_discover_arxiv)

    # --- Main Paper Library Card (Paginated + Debounced) ---
    with ui.card().classes("w-full mt-3"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("已归档论文库（分页浏览 · 点击卡片直接弹窗阅读与修复）").classes(
                "font-semibold"
            )
            with ui.row().classes("gap-2"):
                batch_extract_btn = ui.button("一键抽取 + AI 全文二审入库").props(
                    "dense color=accent"
                )
                batch_snap_btn = ui.button("一键拉取全部纯代码快照").props("dense color=teal")
                batch_trans_btn = ui.button("批量全文翻译未翻译论文").props("dense color=indigo")
                batch_cancel_btn = ui.button("中止任务").props("dense color=negative")
                batch_cancel_btn.disable()
                batch_reparse_btn = ui.button("批量重解析").props("dense flat")
                ui.button("刷新", on_click=lambda: render_paper_cards()).props("dense flat")

        batch_progress_label = ui.label("").classes("text-xs text-sky-300")
        batch_cancel_holder: list[threading.Event | None] = [None]

        def _begin_batch_cancel() -> threading.Event:
            ev = threading.Event()
            batch_cancel_holder[0] = ev
            batch_cancel_btn.enable()
            return ev

        def _end_batch_cancel() -> None:
            batch_cancel_holder[0] = None
            batch_cancel_btn.disable()

        def do_cancel_batch() -> None:
            ev = batch_cancel_holder[0]
            if ev is not None:
                ev.set()
                batch_progress_label.text = (
                    "正在优雅中止当前批量任务（等待当前项结束后停止，已完成成果将保留）..."
                )
                ui.notify("已请求中止当前批量任务", type="warning")

        batch_cancel_btn.on_click(do_cancel_batch)

        async def do_batch_extract() -> None:
            async def _task() -> None:
                cancel_ev = _begin_batch_cancel()
                try:
                    queued_pids = {i.claim.paper_id for i in controller.list_review_queue()}
                    indexed_pids = {c.paper_id for c in controller.store.list_claims()}
                    extracted_pids = queued_pids | indexed_pids
                    cards = controller.list_paper_cards()
                    candidates = [
                        c
                        for c in cards
                        if not c.get("is_empty_stub") and str(c["paper_id"]) not in extracted_pids
                    ]
                    candidates.sort(key=lambda c: (int(c["source_priority"]), str(c["paper_id"])))
                    target_pids = [str(c["paper_id"]) for c in candidates]
                    if not target_pids:
                        ui.notify("所有有效论文均已完成抽取。", type="info")
                        return

                    processed = 0
                    approved_total = 0
                    rejected_total = 0
                    human_total = 0
                    failed: dict[str, str] = {}
                    budget_stopped = False
                    user_cancelled = False
                    ext_m, rev_m = controller.get_extract_review_models()
                    for idx, pid in enumerate(target_pids, start=1):
                        if cancel_ev.is_set():
                            user_cancelled = True
                            break
                        batch_progress_label.text = (
                            f"全文双模型流水线 {idx} / {len(target_pids)}（{pid}）："
                            f"{ext_m} 抽取 → {rev_m} 对照 paper.md 二审入库..."
                        )
                        try:
                            res = await run.io_bound(
                                controller.extract_and_audit_paper,
                                pid,
                                8,
                                True,
                            )
                            processed += 1
                            approved_total += len(res["approved"])
                            rejected_total += len(res["rejected"])
                            human_total += len(res["needs_human"])
                            ctx.emit("review", "header")
                        except BudgetExceededError as exc:
                            budget_stopped = True
                            ui.notify(f"触发预算熔断，已停止继续处理: {exc}", type="warning")
                            break
                        except Exception as exc:
                            failed[pid] = str(exc)

                    suffix = (
                        "（已手动中止）"
                        if user_cancelled
                        else ("（触发预算上限已暂停）" if budget_stopped else "")
                    )
                    msg = (
                        f"一键抽取+AI二审完成{suffix}：处理 {processed} / {len(target_pids)} 篇 | "
                        f"自动入库 {approved_total} 条 | 驳回 {rejected_total} 条 | "
                        f"待人工 {human_total} 条 | 失败 {len(failed)} 篇"
                    )
                    batch_progress_label.text = msg
                    ctx.emit("review", "header", "overview")
                    ui.notify(
                        msg,
                        type="positive"
                        if not failed and not budget_stopped and not user_cancelled
                        else "warning",
                    )
                finally:
                    _end_batch_cancel()

            await run_with_button_loading(batch_extract_btn, _task)

        async def do_batch_snapshot() -> None:
            async def _task() -> None:
                cancel_ev = _begin_batch_cancel()
                try:
                    batch_progress_label.text = (
                        "正在 4 并发浅克隆纯代码快照（P1 优先 · --no-tags · 90s 超时防卡死）..."
                    )

                    def _on_prog(done: int, total: int, rname: str) -> None:
                        batch_progress_label.text = (
                            f"代码快照进度：{done} / {total}（刚完成 {rname}）"
                        )

                    res = await run.io_bound(
                        controller.snapshot_all_paper_repos, True, 4, None, _on_prog, cancel_ev
                    )
                    suffix = "（已手动中止）" if res.get("cancelled") else ""
                    msg = (
                        f"纯代码快照完成{suffix}：总仓 {res['total']} | "
                        f"新增 {len(res['succeeded'])} | "
                        f"已存在跳过 {len(res['skipped'])} | 失败 {len(res['failed'])}"
                    )
                    if res["failed"]:
                        sample_errs = "; ".join(
                            f"{u.rstrip('/').split('/')[-1]}: {e[:60]}"
                            for u, e in list(res["failed"].items())[:3]
                        )
                        msg += f"（失败示例：{sample_errs}）"
                    batch_progress_label.text = msg
                    ctx.emit("snapshots", "papers", "header", "overview")
                    ok_snap = not res["failed"] and not res.get("cancelled")
                    ui.notify(msg, type="positive" if ok_snap else "warning")
                finally:
                    _end_batch_cancel()

            await run_with_button_loading(batch_snap_btn, _task)

        async def do_batch_translate() -> None:
            async def _task() -> None:
                cancel_ev = _begin_batch_cancel()
                try:
                    cards = controller.list_paper_cards(intro_filter="no_zh_full")
                    candidates = [c for c in cards if not c.get("is_empty_stub")]
                    candidates.sort(key=lambda c: (int(c["source_priority"]), str(c["paper_id"])))
                    missing = [str(c["paper_id"]) for c in candidates]
                    if not missing:
                        ui.notify("所有有效论文均已生成中文全文 (paper_zh.md)。", type="info")
                        return
                    done = 0
                    failed: dict[str, str] = {}
                    budget_stopped = False
                    user_cancelled = False
                    for idx, pid in enumerate(missing, start=1):
                        if cancel_ev.is_set():
                            user_cancelled = True
                            break
                        batch_progress_label.text = (
                            f"正在全文翻译 {idx} / {len(missing)}（{pid} → paper_zh.md）..."
                        )
                        try:
                            await run.io_bound(
                                controller.translate_paper_full,
                                pid,
                                None,
                                False,
                                4500,
                                None,
                                cancel_ev,
                            )
                            done += 1
                            ctx.emit("header")
                        except TaskCancelledError:
                            user_cancelled = True
                            break
                        except BudgetExceededError as exc:
                            budget_stopped = True
                            ui.notify(f"触发预算熔断，已停止继续翻译: {exc}", type="warning")
                            break
                        except Exception as exc:
                            failed[pid] = str(exc)
                    suffix = (
                        "（已手动中止）"
                        if user_cancelled
                        else ("（触发预算上限已暂停）" if budget_stopped else "")
                    )
                    msg = (
                        f"批量全文翻译完成{suffix}：成功 {done} / {len(missing)} 篇"
                        f"（已存 paper_zh.md） | 失败 {len(failed)} 篇"
                    )
                    batch_progress_label.text = msg
                    ctx.emit("papers", "header", "overview")
                    ui.notify(
                        msg,
                        type="positive"
                        if not failed and not budget_stopped and not user_cancelled
                        else "warning",
                    )
                finally:
                    _end_batch_cancel()

            await run_with_button_loading(batch_trans_btn, _task)

        async def do_batch_reparse() -> None:
            async def _task() -> None:
                batch_progress_label.text = "正在批量重解析全部论文的公式与图片..."
                ok_cnt, errs = await run.io_bound(controller.reparse_all_papers)
                msg = f"批量重解析完成：成功 {ok_cnt} 篇，失败 {len(errs)} 篇"
                batch_progress_label.text = msg
                ctx.emit("papers", "overview")
                ui.notify(msg, type="positive" if not errs else "warning")

            await run_with_button_loading(batch_reparse_btn, _task)

        batch_extract_btn.on_click(do_batch_extract)
        batch_snap_btn.on_click(do_batch_snapshot)
        batch_trans_btn.on_click(do_batch_translate)
        batch_reparse_btn.on_click(do_batch_reparse)

        # Filters Row (Debounced)
        with ui.row().classes("w-full items-center gap-3 mt-1"):
            paper_search_in = (
                ui.input("搜索论文（ID / 标题 / 作者 / 中文简介 / 仓库）")
                .classes("flex-1")
                .props("debounce=250 clearable")
            )
            paper_status_filter = ui.select(
                options={"all": "全部格式", "ok": "格式正常", "needs_review": "格式预警"},
                value="all",
                label="排版格式",
            ).classes("w-36")
            paper_intro_filter = ui.select(
                options={
                    "all": "全部译文状态",
                    "zh_full": "已有中文全文",
                    "no_zh_full": "待全文翻译",
                },
                value="all",
                label="中文译文",
            ).classes("w-36")
            paper_snap_filter = ui.select(
                options={
                    "all": "全部代码",
                    "has_repo": "含代码仓",
                    "pulled": "已拉快照",
                    "unpulled": "待拉快照",
                },
                value="all",
                label="代码快照",
            ).classes("w-32")
            paper_sort_in = ui.select(
                options={
                    "id_desc": "ID 倒序",
                    "id_asc": "ID 正序",
                    "warnings_desc": "预警降序",
                    "title": "标题排序",
                },
                value="id_desc",
                label="排序",
            ).classes("w-32")
            page_size_sel = ui.select(
                options={10: "10/页", 20: "20/页", 50: "50/页"},
                value=20,
                label="每页",
            ).classes("w-24")

        # Pagination Bar
        with ui.row().classes("w-full items-center justify-between mt-1"):
            paper_count_label = ui.label("").classes("text-xs text-slate-400")
            with ui.row().classes("items-center gap-2"):
                prev_btn = ui.button("上一页").props("dense flat size=sm")
                page_indicator = ui.label("1 / 1").classes("text-xs text-slate-300")
                next_btn = ui.button("下一页").props("dense flat size=sm")

        paper_cards_box = ui.column().classes("w-full gap-3 mt-2")

        def _go_page(delta: int) -> None:
            state["page"] = max(1, int(state["page"]) + delta)
            render_paper_cards()

        prev_btn.on_click(lambda: _go_page(-1))
        next_btn.on_click(lambda: _go_page(1))

        def _reset_and_render(_e: Any = None) -> None:
            state["page"] = 1
            state["page_size"] = int(page_size_sel.value or 20)
            render_paper_cards()

        def render_paper_cards() -> None:
            paper_cards_box.clear()
            paged = controller.list_paper_cards_paged(
                query=str(paper_search_in.value or ""),
                review_filter=str(paper_status_filter.value or "all"),
                intro_filter=str(paper_intro_filter.value or "all"),
                sort_by=str(paper_sort_in.value or "id_desc"),
                snapshot_filter=str(paper_snap_filter.value or "all"),
                page=int(state["page"]),
                page_size=int(state["page_size"]),
            )
            state["page"] = paged["page"]
            cards: list[dict[str, Any]] = paged["items"]
            total_all = paged["total_all"]
            total_filtered = paged["total_filtered"]
            total_pages = paged["total_pages"]

            paper_count_label.text = f"匹配 {total_filtered} / 共 {total_all} 篇"
            page_indicator.text = f"第 {paged['page']} / {total_pages} 页"
            if paged["page"] <= 1:
                prev_btn.disable()
            else:
                prev_btn.enable()
            if paged["page"] >= total_pages:
                next_btn.disable()
            else:
                next_btn.enable()

            with paper_cards_box:
                if not cards:
                    empty_msg = (
                        "尚未导入论文，请展开上方导入工具拉取或批量导入。"
                        if total_all == 0
                        else "未找到匹配的已导入论文，请调整搜索词或筛选条件。"
                    )
                    ui.label(empty_msg).classes("text-slate-400 text-sm")
                    return

                for card in cards:
                    pid = str(card["paper_id"])
                    needs_review = bool(card["needs_review"])
                    with ui.card().classes("w-full bg-slate-900/70"):
                        with ui.row().classes("w-full items-center justify-between"):
                            with ui.row().classes("items-center gap-2"):
                                ui.badge(f"P{card['source_priority']}", color="indigo")
                                ui.badge(pid, color="primary")
                                ui.label(str(card["title"])).classes("font-semibold text-sm")
                            with ui.row().classes("items-center gap-2"):
                                if card.get("has_zh_full"):
                                    ui.badge("已有中文全文", color="indigo")
                                if card["format_reviewed"]:
                                    ui.badge("格式已确认", color="teal")
                                elif card.get("is_empty_stub"):
                                    ui.badge("空页面/无效拉取", color="negative")
                                elif needs_review:
                                    ui.badge(
                                        f"格式预警（{card['blocking_warning_count']} 条）",
                                        color="negative",
                                    )
                                else:
                                    ui.badge("格式正常", color="positive")
                                ui.badge(f"锚点 {card['anchor_count']}", color="grey").props(
                                    "outline"
                                )

                        meta_parts = []
                        if card["published"]:
                            meta_parts.append(f"发布: {card['published']}")
                        if card["authors"]:
                            authors_str = ", ".join(card["authors"][:4])
                            if len(card["authors"]) > 4:
                                authors_str += " et al."
                            meta_parts.append(f"作者: {authors_str}")
                        if meta_parts:
                            ui.label(" | ".join(meta_parts)).classes("text-xs text-slate-400")

                        with ui.row().classes("items-center gap-3 text-xs mt-1"):
                            ui.link("arXiv 摘要 ↗", str(card["abs_url"]), new_tab=True).classes(
                                "text-sky-400"
                            )
                            ui.link("HTML 原文 ↗", str(card["html_url"]), new_tab=True).classes(
                                "text-sky-400"
                            )
                            ui.link("ar5iv ↗", str(card["ar5iv_url"]), new_tab=True).classes(
                                "text-slate-400"
                            )
                            pulled_paths: dict[str, str] = card.get("pulled_snapshot_paths", {})
                            for gh_url in card["github_urls"][:2]:
                                repo_short = str(gh_url).rstrip("/").split("/")[-1]
                                ui.link(
                                    f"GitHub ↗ ({repo_short})",
                                    str(gh_url),
                                    new_tab=True,
                                ).classes("text-emerald-400")
                                if str(gh_url) in pulled_paths:
                                    snap_local = pulled_paths[str(gh_url)]
                                    ui.badge("已锁定快照", color="teal")
                                    ui.button(
                                        "打开源码 ↗",
                                        on_click=lambda p_dir=snap_local: open_local_path(p_dir),
                                    ).props("dense flat size=sm")
                                else:

                                    async def _snap_gh(target_url: str = str(gh_url)) -> None:
                                        ui.notify(f"正在浅克隆: {target_url} ...", type="info")
                                        try:
                                            snap_dir = await run.io_bound(
                                                controller.snapshot_repo, target_url, None, True
                                            )
                                            ctx.emit("snapshots", "papers", "header", "overview")
                                            ui.notify(
                                                f"纯代码快照已锁定：{snap_dir.name}",
                                                type="positive",
                                            )
                                        except Exception as exc:
                                            ui.notify(f"拉取失败: {exc}", type="negative")

                                    ui.button("拉取快照", on_click=_snap_gh).props(
                                        "dense flat size=sm color=emerald"
                                    )

                        if card["zh_intro"]:
                            ui.label(f"中文简介：{card['zh_intro']}").classes(
                                "text-sm text-emerald-200 mt-1"
                            )
                        elif card["first_paragraph"]:
                            ui.label(f"原文首段：{str(card['first_paragraph'])[:240]}...").classes(
                                "text-xs text-slate-300 mt-1"
                            )

                        with ui.row().classes("items-center gap-2 mt-2"):
                            ui.button(
                                "打开阅读器 / 修复格式",
                                on_click=lambda target_pid=pid: open_paper_reader(target_pid),
                            ).props("dense color=primary")
                            if card.get("has_zh_full"):
                                ui.button(
                                    "读中文全文",
                                    on_click=lambda target_pid=pid: open_paper_reader(
                                        target_pid, lang="zh"
                                    ),
                                ).props("dense color=indigo")

                            if needs_review:

                                def _confirm_ok(target_pid: str = pid) -> None:
                                    controller.mark_paper_format_reviewed(
                                        target_pid, note="桌面端人工核对确认无误"
                                    )
                                    ctx.emit("papers", "overview")
                                    ui.notify(f"{target_pid} 已确认格式无误", type="positive")

                                ui.button("确认格式无误", on_click=_confirm_ok).props(
                                    "dense color=positive"
                                )

                            if not card.get("has_zh_full"):

                                async def _translate_one(target_pid: str = pid) -> None:
                                    ui.notify(
                                        f"正在全文翻译 {target_pid} 并存为 paper_zh.md...",
                                        type="info",
                                    )
                                    try:
                                        await run.io_bound(
                                            controller.translate_paper_full,
                                            target_pid,
                                            None,
                                            False,
                                            4500,
                                            None,
                                        )
                                        ctx.emit("papers", "header", "overview")
                                        ui.notify(
                                            f"{target_pid} 全文翻译完成，已存为 paper_zh.md",
                                            type="positive",
                                        )
                                    except Exception as exc:
                                        ui.notify(f"全文翻译失败: {exc}", type="negative")

                                ui.button("全文翻译", on_click=_translate_one).props(
                                    "dense color=indigo"
                                )

                            async def _extract_one(target_pid: str = pid) -> None:
                                ui.notify(f"正在一档抽取 {target_pid} 候选结论...", type="info")
                                try:
                                    rep = await run.io_bound(
                                        controller.extract_claims_for_paper, target_pid, 8
                                    )
                                    ctx.emit("review", "header", "overview")
                                    msg = (
                                        f"{target_pid} 抽取完成："
                                        f"入审阅队列 {len(rep.queued_items)} 条"
                                    )
                                    ui.notify(msg, type="positive")
                                except Exception as exc:
                                    ui.notify(f"抽取失败: {exc}", type="negative")

                            ui.button("一档抽取结论", on_click=_extract_one).props(
                                "dense color=accent"
                            )

        paper_search_in.on_value_change(_reset_and_render)
        paper_status_filter.on_value_change(_reset_and_render)
        paper_intro_filter.on_value_change(_reset_and_render)
        paper_snap_filter.on_value_change(_reset_and_render)
        paper_sort_in.on_value_change(_reset_and_render)
        page_size_sel.on_value_change(_reset_and_render)

        ctx.on("papers", render_paper_cards)
        render_paper_cards()
