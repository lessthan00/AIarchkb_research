"""Tab 1: Overview dashboard, permission switch, KB health funnel, and .env API configuration."""

from __future__ import annotations

from typing import Any

from nicegui import run, ui

from ai_arch_kb.config import PROVIDER_PRESETS
from ai_arch_kb.desktop.ui_shared import (
    UIContext,
    open_local_path,
    run_with_button_loading,
)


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

    # --- Collapsible Per-Task API Key & Model Config ---
    with ui.expansion(
        "全链路 AI API 与模型配置（支持 OpenCode.ai 一键配置 & 按任务独立指定）",
        value=not controller.get_status()["deepseek_configured"],
    ).classes("w-full bg-slate-900/70 rounded mt-4"):
        ui.label(
            "配置保存在项目根目录 .env（已被 .gitignore 忽略）。"
            "可先在下方「OpenCode.ai / 服务商快速配置」中填入 Key 并选择模型一键应用，"
            "也可按任务单独指定不同 Key / Base URL / 模型（留空自动沿用全局默认）。"
        ).classes("text-xs text-slate-400")
        api_cfg = controller.get_api_settings()
        inputs: dict[str, Any] = {}

        # --- OpenCode.ai / Provider Quick Setup Card ---
        with ui.card().classes("w-full bg-slate-950/60 border border-sky-800/60 mt-2 p-3"):
            ui.label("OpenCode.ai / 服务商快速配置（支持 Go 包月套餐与 Zen 按量接口）").classes(
                "text-sm font-semibold text-sky-300"
            )
            preset_options = {pid: p.label for pid, p in PROVIDER_PRESETS.items()}
            init_url = api_cfg.get("OPENCODE_BASE_URL", "https://opencode.ai/zen/go/v1")
            init_preset = "opencode_go"
            if "/zen/v1" in init_url and "/go/" not in init_url:
                init_preset = "opencode_zen"
            elif "api.deepseek.com" in init_url:
                init_preset = "deepseek_official"

            with ui.row().classes("w-full items-center gap-3 mt-1"):
                preset_sel = ui.select(
                    options=preset_options,
                    value=init_preset,
                    label="选择服务商 / 套餐端点",
                ).classes("w-72")
                inputs["OPENCODE_API_KEY"] = ui.input(
                    "OpenCode / 服务商 API Key",
                    value=api_cfg.get("OPENCODE_API_KEY", ""),
                    password=True,
                    password_toggle_button=True,
                ).classes("flex-1")
                inputs["OPENCODE_BASE_URL"] = ui.input(
                    "接口 Base URL",
                    value=init_url or PROVIDER_PRESETS[init_preset].base_url,
                ).classes("w-64")

            init_models = list(PROVIDER_PRESETS[init_preset].models)
            saved_oc_model = api_cfg.get("OPENCODE_MODEL", "").strip()
            if saved_oc_model and saved_oc_model not in init_models:
                init_models.insert(0, saved_oc_model)

            with ui.row().classes("w-full items-center gap-3 mt-1"):
                inputs["OPENCODE_MODEL"] = (
                    ui.select(
                        options=init_models,
                        value=saved_oc_model or init_models[0],
                        label="选择模型（支持直接输入自定义模型 ID）",
                        with_input=True,
                    )
                    .classes("w-72")
                    .props('new-value-mode="add-unique"')
                )
                fetch_models_btn = ui.button("在线拉取可用模型").props("dense color=secondary")
                apply_tier3_sw = ui.switch("同步应用到三档质询/AI代码生成", value=True)
                apply_preset_btn = ui.button("一键应用为全局默认并保存").props(
                    "dense color=primary"
                )

            def _on_preset_change(e: Any) -> None:
                pid = str(e.value or "opencode_go")
                preset = PROVIDER_PRESETS.get(pid)
                if preset is None:
                    return
                inputs["OPENCODE_BASE_URL"].value = preset.base_url
                opts = list(preset.models)
                inputs["OPENCODE_MODEL"].options = opts
                inputs["OPENCODE_MODEL"].value = opts[0]
                inputs["OPENCODE_MODEL"].update()

            preset_sel.on_value_change(_on_preset_change)

            async def do_fetch_models() -> None:
                url = str(inputs["OPENCODE_BASE_URL"].value or "").strip()
                key = str(inputs["OPENCODE_API_KEY"].value or "").strip()
                if not url:
                    ui.notify("请先填写接口 Base URL。", type="warning")
                    return

                async def _task() -> None:
                    try:
                        remote = await run.io_bound(controller.fetch_provider_models, url, key)
                        if not remote:
                            ui.notify("接口未返回可用模型列表。", type="warning")
                            return
                        cur = str(inputs["OPENCODE_MODEL"].value or "").strip()
                        merged = list(dict.fromkeys(([cur] if cur else []) + remote))
                        inputs["OPENCODE_MODEL"].options = merged
                        if not cur or cur not in merged:
                            inputs["OPENCODE_MODEL"].value = merged[0]
                        inputs["OPENCODE_MODEL"].update()
                        ui.notify(f"已拉取 {len(remote)} 个可用模型。", type="positive")
                    except Exception as exc:
                        ui.notify(f"拉取模型列表失败: {exc}", type="negative")

                await run_with_button_loading(fetch_models_btn, _task)

            def do_apply_preset() -> None:
                pid = str(preset_sel.value or "opencode_go")
                key = str(inputs["OPENCODE_API_KEY"].value or "").strip()
                url = str(inputs["OPENCODE_BASE_URL"].value or "").strip()
                model = str(inputs["OPENCODE_MODEL"].value or "").strip()
                if not key:
                    ui.notify("请先填写 OpenCode / 服务商 API Key。", type="warning")
                    return
                if not model:
                    ui.notify("请先选择或输入模型 ID。", type="warning")
                    return
                try:
                    saved = controller.apply_provider_preset(
                        preset_id=pid,
                        api_key=key,
                        model=model,
                        base_url_override=url,
                        apply_global=True,
                        apply_tier3=bool(apply_tier3_sw.value),
                    )
                    inputs["DEEPSEEK_API_KEY"].value = key
                    inputs["DEEPSEEK_BASE_URL"].value = url
                    inputs["TIER1_MODEL"].value = model
                    if apply_tier3_sw.value:
                        inputs["TIER3_API_KEY"].value = key
                        inputs["TIER3_BASE_URL"].value = url
                        inputs["TIER3_MODEL"].value = model
                    ctx.emit("header", "overview")
                    ui.notify(
                        f"已将 {model} ({url}) 应用并写入 {saved}",
                        type="positive",
                    )
                except Exception as exc:
                    ui.notify(f"应用配置失败: {exc}", type="negative")

            fetch_models_btn.on_click(do_fetch_models)
            apply_preset_btn.on_click(do_apply_preset)

        ui.label("全局默认配置（所有留空的独立任务均回退至此）").classes(
            "text-xs font-semibold text-sky-300 mt-2"
        )
        with ui.row().classes("w-full gap-3"):
            inputs["DEEPSEEK_API_KEY"] = ui.input(
                "全局默认 API Key (DEEPSEEK_API_KEY)",
                value=api_cfg["DEEPSEEK_API_KEY"],
                password=True,
                password_toggle_button=True,
            ).classes("flex-1")
            inputs["DEEPSEEK_BASE_URL"] = ui.input(
                "全局默认 Base URL",
                value=api_cfg["DEEPSEEK_BASE_URL"],
            ).classes("w-72")
            inputs["TIER1_MODEL"] = ui.input(
                "全局默认模型 (TIER1_MODEL)",
                value=api_cfg["TIER1_MODEL"],
            ).classes("w-48")
        with ui.row().classes("w-full gap-3"):
            inputs["SINGLE_CALL_BUDGET_USD"] = ui.input(
                "单次调用预算上限 (USD)",
                value=api_cfg["SINGLE_CALL_BUDGET_USD"],
            ).classes("w-44")
            inputs["DAILY_BUDGET_USD"] = ui.input(
                "单日总预算上限 (USD)",
                value=api_cfg["DAILY_BUDGET_USD"],
            ).classes("w-44")

        ui.separator().classes("my-2")
        ui.label("按任务独立配置（留空 = 复用全局默认，支持不同任务配置不同模型/服务商）").classes(
            "text-xs font-semibold text-emerald-300"
        )
        role_rows: tuple[tuple[str, str, str, str], ...] = (
            ("结论抽取", "EXTRACT_API_KEY", "EXTRACT_BASE_URL", "EXTRACT_MODEL"),
            ("全文翻译", "TRANSLATE_API_KEY", "TRANSLATE_BASE_URL", "TRANSLATE_MODEL"),
            ("AI 结论二审", "REVIEW_API_KEY", "REVIEW_BASE_URL", "REVIEW_MODEL"),
            ("arXiv 发现扩展", "DISCOVER_API_KEY", "DISCOVER_BASE_URL", "DISCOVER_MODEL"),
            ("SAG2 多跳检索", "MULTIHOP_API_KEY", "MULTIHOP_BASE_URL", "MULTIHOP_MODEL"),
            ("三档反方质询", "TIER3_API_KEY", "TIER3_BASE_URL", "TIER3_MODEL"),
            ("阶段 2 向量嵌入", "OPENAI_API_KEY", "OPENAI_BASE_URL", "EMBEDDING_MODEL"),
        )
        for label, k_key, k_url, k_model in role_rows:
            with ui.row().classes("w-full items-center gap-3"):
                ui.label(label).classes("w-28 text-xs font-semibold text-slate-200")
                inputs[k_key] = ui.input(
                    f"{k_key}（留空复用默认）",
                    value=api_cfg[k_key],
                    password=True,
                    password_toggle_button=True,
                ).classes("flex-1")
                inputs[k_url] = ui.input(
                    f"{k_url}",
                    value=api_cfg[k_url],
                ).classes("w-64")
                inputs[k_model] = ui.input(
                    f"{k_model}",
                    value=api_cfg[k_model],
                ).classes("w-48")

        def reset_overrides_to_default() -> None:
            for _lbl, k_key, k_url, k_model in role_rows[:5]:
                inputs[k_key].value = ""
                inputs[k_url].value = ""
                inputs[k_model].value = ""
            ui.notify("已清空前 5 项独立覆盖（保存后统一复用全局默认）", type="info")

        def save_api_cfg() -> None:
            try:
                payload = {k: str(ctrl_in.value or "").strip() for k, ctrl_in in inputs.items()}
                saved = controller.update_api_settings(payload)
                ctx.emit("header", "overview")
                ui.notify(f"全部 API 配置已写入 {saved} 并立即生效", type="positive")
            except Exception as exc:
                ui.notify(f"保存配置失败: {exc}", type="negative")

        with ui.row().classes("gap-2 mt-3"):
            ui.button("保存全部 API 配置到 .env", on_click=save_api_cfg).props("color=primary")
            ui.button(
                "清空独立覆盖（统一复用全局默认）",
                on_click=reset_overrides_to_default,
            ).props("flat")

    def refresh_all() -> None:
        refresh_kpis()
        refresh_status_md()
        render_health_panel()
        render_ledger_breakdown()

    ctx.on("overview", refresh_all)
    refresh_all()
