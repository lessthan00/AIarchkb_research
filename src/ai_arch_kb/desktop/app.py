"""NiceGUI + pywebview native Windows desktop control panel for AI Arch KB."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nicegui import run, ui

from ai_arch_kb.desktop.controller import DesktopController


def build_desktop_ui(controller: DesktopController) -> None:
    """Register the main NiceGUI page with 5 operational tabs."""

    @ui.page("/")
    def index_page() -> None:
        controller.initialize_system()
        ui.dark_mode(True)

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
                f"论文: {st['paper_count']} | 已入库结论: {st['indexed_claims']} | "
                f"待审阅: {st['pending_reviews']}"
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
                    ui.label("系统路径与运行状态").classes("text-base font-semibold")
                    st = controller.get_status()
                    ds_status = "已配置" if st["deepseek_configured"] else "未配置（请填 .env）"
                    ui.markdown(
                        f"- **运行时目录 (`AI_ARCH_KB_ROOT`)**: `{st['runtime_root']}`\n"
                        f"- **外置大文件目录 (`external_store`)**: `{st['external_store_root']}`\n"
                        f"- **DeepSeek API Key**: {ds_status}\n"
                        f"- **今日 API 调用次数**: `{st['total_calls']}`"
                    )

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
                    ui.label(
                        "批量 CSV 导入 arXiv 论文（内置 2017–2025 精选目录，自动跳过已缓存）"
                    ).classes("font-semibold")
                    default_csv = controller.default_catalog_path()
                    with ui.row().classes("w-full items-center gap-3"):
                        csv_path_in = ui.input(
                            "CSV 文件路径",
                            value=str(default_csv) if default_csv.exists() else "",
                        ).classes("flex-1")
                        csv_cat_in = ui.select(
                            options=["全部"] + controller.list_csv_categories(default_csv),
                            value="全部",
                            label="按方向筛选",
                        ).classes("w-48")
                        csv_limit_in = ui.number(
                            "单批上限（0 不限）",
                            value=5,
                            min=0,
                            step=1,
                        ).classes("w-40")
                    csv_status_label = ui.label("").classes("text-xs text-slate-300")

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
                            refresh_paper_selector()
                            refresh_header()
                        except Exception as exc:
                            csv_status_label.text = f"批量导入出错: {exc}"
                            ui.notify(f"批量导入失败: {exc}", type="negative")

                    ui.button("开始批量 CSV 导入", on_click=do_ingest_csv).props("color=positive")

                with ui.card().classes("w-full mt-4"):
                    ui.label("双源本对照阅读器（Markdown + 锚点预警）").classes("font-semibold")
                    paper_select = ui.select(
                        options=controller.list_papers(),
                        label="选择已归档论文",
                    ).classes("w-72")
                    viewer_md = ui.markdown(
                        "请选择一篇论文查看转换后的 Markdown 与预警信息。"
                    ).classes("w-full max-h-96 overflow-y-auto bg-slate-900 p-3 rounded")
                    warnings_box = ui.column().classes("w-full")

                    def on_paper_change(e: Any) -> None:
                        if not e.value:
                            return
                        bundle = controller.read_paper_bundle(str(e.value))
                        viewer_md.set_content(bundle["markdown"])
                        warnings_box.clear()
                        with warnings_box:
                            if bundle["warnings"]:
                                ui.label("解析异常预警（需人工核对原文）：").classes(
                                    "text-red-400 font-semibold"
                                )
                                for w in bundle["warnings"]:
                                    ui.label(
                                        f"[{w['code']}] {w['anchor_id']}: {w['message']}"
                                    ).classes("text-xs text-red-300")
                            else:
                                ui.label("未发现结构或公式异常预警。").classes(
                                    "text-xs text-emerald-400"
                                )

                    paper_select.on_value_change(on_paper_change)

                    def refresh_paper_selector() -> None:
                        paper_select.options = controller.list_papers()
                        paper_select.update()

            # --- Tab 3: Human Review Queue ---
            with ui.tab_panel(tab_review):
                review_container = ui.column().classes("w-full gap-3")

                def render_review_queue() -> None:
                    review_container.clear()
                    items = controller.list_review_queue()
                    with review_container:
                        if not items:
                            ui.label("当前审阅队列为空。").classes("text-slate-400")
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

                                    def _approve(cid: str = c.claim_id) -> None:
                                        controller.approve_claim(cid, reviewer_note="Desktop UI")
                                        ui.notify(f"已过审并写入 LanceDB: {cid}", type="positive")
                                        render_review_queue()
                                        refresh_header()

                                    ui.button("确认无误并入库", on_click=_approve).props(
                                        "dense color=positive"
                                    )

                ui.button("刷新审阅队列", on_click=render_review_queue).props("flat")
                render_review_queue()

            # --- Tab 4: Search & SAG2 Multi-Hop ---
            with ui.tab_panel(tab_search):
                with ui.row().classes("w-full items-center gap-3"):
                    q_input = ui.input("输入检索问题或架构术语").classes("flex-1")
                    pid_filter = ui.input("按 paper_id 过滤（可选）").classes("w-48")
                    multihop_sw = ui.switch("开启 SAG2 多跳 (DeepSeek)", value=False)
                results_box = ui.column().classes("w-full gap-2 mt-4")

                def do_search() -> None:
                    results_box.clear()
                    try:
                        if multihop_sw.value:
                            res = controller.search_multihop(
                                q_input.value, paper_id=pid_filter.value
                            )
                            hits = res.evidence
                            meta_line = (
                                f"多跳执行: {res.hops_executed} 跳 | "
                                f"降级: {res.degraded_to_hop1} | 命中: {len(hits)} 条"
                            )
                        else:
                            hits = controller.search_claims(
                                q_input.value, paper_id=pid_filter.value
                            )
                            meta_line = f"阶段 1 BM25 命中: {len(hits)} 条"

                        with results_box:
                            ui.label(meta_line).classes("text-xs text-slate-400")
                            for h in hits:
                                with ui.card().classes("w-full"):
                                    ui.label(
                                        f"[{h.claim_id}] {h.paper_id} #{h.source_anchor} "
                                        f"(priority={h.source_priority})"
                                    ).classes("font-semibold text-sm")
                                    ui.label(f"{h.mechanism} -> {h.result}").classes("text-sm")
                                    ui.label(f"规模边界: {h.scale_boundary}").classes(
                                        "text-xs text-amber-300"
                                    )
                        refresh_header()
                    except Exception as exc:
                        ui.notify(f"检索失败: {exc}", type="negative")

                ui.button("执行检索", on_click=do_search).props("color=primary")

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
