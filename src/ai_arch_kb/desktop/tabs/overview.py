"""Tab 1: Overview dashboard, permission switch, KB health funnel, and .env API configuration."""

from __future__ import annotations

from typing import Any

from nicegui import run, ui

from ai_arch_kb.desktop.ui_shared import UIContext, open_local_path


def build_overview_tab(ctx: UIContext) -> None:
    controller = ctx.controller

    # --- KPI Summary Row ---
    kpi_labels: dict[str, Any] = {}
    with ui.row().classes("w-full gap-3"):
        for key, title, accent in (
            ("papers", "已归档论文", "text-sky-300"),
            ("snapshots", "论文源码快照", "text-teal-300"),
            ("claims", "LanceDB 已入库结论", "text-emerald-300"),
            ("pending", "待审核入库结论", "text-amber-300"),
            ("budget", "今日 API 消耗 / 预算", "text-purple-300"),
        ):
            with ui.card().classes("flex-1 kb-kpi-card p-3"):
                ui.label(title).classes("text-xs text-slate-400")
                kpi_labels[key] = ui.label("--").classes(f"text-lg font-bold {accent}")

    def refresh_kpis() -> None:
        st = controller.get_status()
        kpi_labels["papers"].text = f"{st['paper_count']} 篇"
        kpi_labels["snapshots"].text = f"{st['papers_pulled']} / {st['papers_with_repo']} 篇"
        kpi_labels["claims"].text = f"{st['indexed_claims']} 条"
        kpi_labels["pending"].text = f"{st['pending_reviews']} 条"
        kpi_labels["budget"].text = f"${st['daily_spent_usd']:.4f} / ${st['daily_budget_usd']:.2f}"

    # --- Top 2-Column Row: Permission Switch & System Paths ---
    with ui.row().classes("w-full gap-4 mt-3 items-stretch"):
        with ui.card().classes("flex-1"):
            ui.label("动态权限治理（只读底盘开关）").classes("text-base font-semibold")
            ui.label(
                "默认保持只读锁定；仅在需要手动维护底盘时开启，入库与审阅操作会自动临时放权并回锁。"
            ).classes("text-xs text-slate-400")

            async def on_perm_toggle(e: Any) -> None:
                target_val = bool(e.value)
                perm_switch.disable()
                try:
                    await run.io_bound(
                        controller.set_chassis_writable,
                        target_val,
                        "desktop UI toggle",
                    )
                    ctx.emit("header")
                    ui.notify(
                        "底盘已切换为可写" if target_val else "底盘已恢复只读保护",
                        type="warning" if target_val else "positive",
                    )
                finally:
                    perm_switch.enable()

            perm_switch = ui.switch(
                "解锁只读底盘（允许写入）",
                value=controller.get_status()["chassis_writable"],
                on_change=on_perm_toggle,
            )

            with ui.row().classes("gap-2 mt-2"):
                ui.button(
                    "打开只读底盘目录 ↗",
                    on_click=lambda: open_local_path(controller.config.readonly_chassis),
                ).props("dense flat size=sm")
                ui.button(
                    "打开外置缓存目录 ↗",
                    on_click=lambda: open_local_path(controller.config.external_store_root),
                ).props("dense flat size=sm")
                ui.button(
                    "配置 OpenCode / API 与模型 →",
                    icon="tune",
                    on_click=lambda: ctx.navigate("settings"),
                ).props("dense color=primary size=sm")

        with ui.card().classes("flex-1"):
            ui.label("系统路径与运行状态").classes("text-base font-semibold")
            sys_status_md = ui.markdown("").classes("text-xs")

            def refresh_status_md() -> None:
                st = controller.get_status()
                perm_switch.value = bool(st["chassis_writable"])
                ds_status = "已配置" if st["deepseek_configured"] else "未配置（可在下方填写）"
                t3_status = "已就绪" if st["tier3_configured"] else "未配置"
                sys_status_md.set_content(
                    f"- **运行时目录**: `{st['runtime_root']}`\n"
                    f"- **外置大文件目录**: `{st['external_store_root']}`\n"
                    f"- **DeepSeek 一档/二档 Key**: {ds_status} | **三档质询 Key**: {t3_status}\n"
                    f"- **代码快照覆盖**: `{st['papers_pulled']} / {st['papers_with_repo']}` 篇"
                    f"（仓库级 `{st['pulled_repos']} / {st['unique_repos']}`） | "
                    f"**今日调用**: `{st['total_calls']}` 次"
                )

    # --- KB Health Checkup & Priority Progress Funnel ---
    with ui.card().classes("w-full mt-4"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("知识库健康体检与优先级推进漏斗").classes("text-base font-semibold")
            with ui.row().classes("gap-2"):

                def do_run_health() -> None:
                    render_health_panel()
                    refresh_kpis()
                    refresh_status_md()
                    ui.notify("知识库健康体检已刷新", type="info")

                def do_clean_boilerplate() -> None:
                    try:
                        res = controller.clean_boilerplate_snapshots(clean_meta_urls=True)
                        ctx.emit("header", "overview", "papers", "snapshots")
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

                ui.button("运行体检", on_click=do_run_health).props("dense color=primary")
                ui.button("一键清理历史模板快照", on_click=do_clean_boilerplate).props(
                    "dense color=warning"
                )

        health_box = ui.column().classes("w-full gap-2 mt-2")

        def render_health_panel() -> None:
            health_box.clear()
            rep = controller.run_health_check()
            with health_box:
                ui.label(
                    f"总览：已导入 {rep.total_imported} 篇 | "
                    f"已翻译 {rep.total_translated} 篇 | "
                    f"已抽取 {rep.total_extracted} 篇 | "
                    f"已入库 {rep.total_indexed_papers} 篇（{rep.total_indexed_claims} 条结论） | "
                    f"源码快照 {rep.total_papers_code_pulled}/{rep.total_papers_with_repo} 篇"
                ).classes("text-xs text-slate-200")

                if rep.funnel_by_priority:
                    funnel_cols = [
                        {"name": "priority", "label": "优先级", "field": "priority"},
                        {"name": "imported", "label": "已导入", "field": "imported"},
                        {"name": "translated", "label": "已翻译", "field": "translated"},
                        {"name": "extracted", "label": "已抽取", "field": "extracted"},
                        {"name": "indexed", "label": "已入库", "field": "indexed"},
                        {"name": "code", "label": "已拉源码 / 含仓", "field": "code"},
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
                    ui.table(columns=funnel_cols, rows=funnel_rows, row_key="priority").classes(
                        "w-full"
                    ).props("dense flat bordered")

                if rep.boilerplate_snapshots:
                    ui.label(
                        f"检测到 {len(rep.boilerplate_snapshots)} 个历史误拉模板快照"
                        "（点击上方「一键清理历史模板快照」即可清除）："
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

                if rep.empty_or_stub_papers:
                    ui.label(
                        f"检测到 {len(rep.empty_or_stub_papers)} 篇空页面/无效拉取论文"
                        "（可在论文库中重新拉取或删除）：" + ", ".join(rep.empty_or_stub_papers)
                    ).classes("text-xs font-semibold text-red-300")

                if rep.next_action_papers:
                    ui.label(
                        "建议优先抽取的高优先级待处理论文：" + ", ".join(rep.next_action_papers)
                    ).classes("text-xs text-sky-300")

    # --- API Ledger Spending Breakdown ---
    with ui.card().classes("w-full mt-4"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("API 账本消费明细（按任务阶段与模型聚合）").classes("text-base font-semibold")
            with ui.row().classes("items-center gap-2"):
                ledger_scope_toggle = ui.toggle(
                    {"today": "今日消费", "all": "全部历史"},
                    value="today",
                ).props("dense no-caps toggle-color=primary")
                ui.button("刷新账本", on_click=lambda: render_ledger_breakdown()).props(
                    "dense flat size=sm"
                )

        ledger_summary_label = ui.label("").classes("text-xs text-slate-300 mt-1")
        ledger_table_box = ui.column().classes("w-full mt-2")

        def render_ledger_breakdown() -> None:
            ledger_table_box.clear()
            scope = str(ledger_scope_toggle.value or "today")
            summary = controller.get_ledger_breakdown(scope=scope)
            scope_lbl = f"今日 ({summary['day']})" if scope == "today" else "全部历史"
            ledger_summary_label.text = (
                f"{scope_lbl}：共调用 {summary['total_calls']} 次 | "
                f"输入 {summary['total_input_tokens']:,} tok | "
                f"输出 {summary['total_output_tokens']:,} tok | "
                f"累计费用 ${summary['total_cost_usd']:.6f}"
            )
            rows = summary["rows"]
            with ledger_table_box:
                if not rows:
                    ui.label("当前时间范围内暂无已提交的 API 消费记录。").classes(
                        "text-xs text-slate-400"
                    )
                    return
                cols = [
                    {"name": "stage", "label": "任务阶段 (stage)", "field": "stage"},
                    {"name": "model", "label": "模型 (model)", "field": "model"},
                    {"name": "calls", "label": "调用次数", "field": "calls"},
                    {"name": "input_tokens", "label": "输入 Token", "field": "input_tokens"},
                    {"name": "output_tokens", "label": "输出 Token", "field": "output_tokens"},
                    {"name": "cost_usd", "label": "费用 (USD)", "field": "cost_usd"},
                ]
                display_rows = [
                    {
                        "row_id": f"{r['stage']}::{r['model']}",
                        "stage": r["stage"],
                        "model": r["model"],
                        "calls": r["calls"],
                        "input_tokens": f"{r['input_tokens']:,}",
                        "output_tokens": f"{r['output_tokens']:,}",
                        "cost_usd": f"${r['cost_usd']:.6f}",
                    }
                    for r in rows
                ]
                ui.table(columns=cols, rows=display_rows, row_key="row_id").classes("w-full").props(
                    "dense flat bordered"
                )

        ledger_scope_toggle.on_value_change(lambda _e: render_ledger_breakdown())

    def refresh_all() -> None:
        refresh_kpis()
        refresh_status_md()
        render_health_panel()
        render_ledger_breakdown()

    ctx.on("overview", refresh_all)
    refresh_all()
