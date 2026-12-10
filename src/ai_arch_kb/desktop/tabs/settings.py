"""Tab 6: Dedicated OpenCode.ai & per-task AI API key / model configuration."""

from __future__ import annotations

from typing import Any

from nicegui import run, ui

from ai_arch_kb.config import PROVIDER_PRESETS, EndpointTestResult
from ai_arch_kb.desktop.ui_shared import UIContext, run_with_button_loading


def build_settings_tab(ctx: UIContext) -> None:
    controller = ctx.controller
    api_cfg = controller.get_api_settings()
    inputs: dict[str, Any] = {}

    ui.label("AI API 与模型配置（OpenCode.ai / DeepSeek / 任意 OpenAI 兼容服务商）").classes(
        "text-lg font-bold"
    )
    ui.label(
        "所有配置保存在项目根目录 .env（已被 .gitignore 忽略，不会提交到 Git）。"
        "你可以先用上方「OpenCode.ai 快速配置」一键启用 Go 套餐或 Zen 接口，"
        "也可以在下方按任务单独覆盖 Key / Base URL / 模型。"
    ).classes("text-xs text-slate-400")

    # --- OpenCode.ai / Provider Quick Setup Card (Always Expanded & Topmost) ---
    with ui.card().classes("w-full bg-slate-900/80 border border-sky-700/70 mt-2 p-4"):
        ui.label("OpenCode.ai / 服务商快速配置（支持 Go 包月套餐与 Zen 按量接口）").classes(
            "text-base font-semibold text-sky-300"
        )
        preset_options = {pid: p.label for pid, p in PROVIDER_PRESETS.items()}
        init_url = api_cfg.get("OPENCODE_BASE_URL", "https://opencode.ai/zen/go/v1")
        init_preset = "opencode_go"
        if "/zen/v1" in init_url and "/go/" not in init_url:
            init_preset = "opencode_zen"
        elif "api.deepseek.com" in init_url:
            init_preset = "deepseek_official"

        with ui.row().classes("w-full items-center gap-3 mt-2"):
            preset_sel = ui.select(
                options=preset_options,
                value=init_preset,
                label="1. 选择服务商 / 套餐端点",
            ).classes("w-72")
            inputs["OPENCODE_API_KEY"] = ui.input(
                "2. 填入 OpenCode / 服务商 API Key",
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

        with ui.row().classes("w-full items-center gap-3 mt-2"):
            inputs["OPENCODE_MODEL"] = (
                ui.select(
                    options=init_models,
                    value=saved_oc_model or init_models[0],
                    label="3. 选择模型（可直接输入自定义模型 ID）",
                    with_input=True,
                )
                .classes("w-80")
                .props('new-value-mode="add-unique"')
            )
            fetch_models_btn = ui.button("在线拉取可用模型").props("dense color=secondary")
            test_preset_btn = ui.button("测试当前配置", icon="network_check").props(
                "dense color=teal"
            )
            apply_tier3_sw = ui.switch("同步应用到三档质询 / AI 代码生成", value=True)
            apply_preset_btn = ui.button("一键应用为全局默认并保存").props("color=primary")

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
                    ui.notify(f"已从 {url}/models 拉取 {len(remote)} 个可用模型。", type="positive")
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
                    apply_heterogeneous=True,
                )
                inputs["DEEPSEEK_API_KEY"].value = key
                inputs["DEEPSEEK_BASE_URL"].value = url
                inputs["TIER1_MODEL"].value = model
                if pid.startswith("opencode_"):
                    inputs["REVIEW_API_KEY"].value = key
                    inputs["REVIEW_BASE_URL"].value = url
                    inputs["REVIEW_MODEL"].value = (
                        "glm-5.3" if model != "glm-5.3" else "kimi-k3.1-pro"
                    )
                if apply_tier3_sw.value:
                    inputs["TIER3_API_KEY"].value = key
                    inputs["TIER3_BASE_URL"].value = url
                    inputs["TIER3_MODEL"].value = (
                        "deepseek-v4-pro" if pid.startswith("opencode_") else model
                    )
                _sync_effective_role_inputs(
                    force_all=False,
                    prev_defaults=(
                        prev_global["key"],
                        prev_global["url"],
                        prev_global["model"],
                    ),
                )
                prev_global["key"] = key
                prev_global["url"] = url
                prev_global["model"] = model
                ctx.emit("header", "overview")
                ui.notify(f"已将 {model} ({url}) 应用并写入 {saved}", type="positive")
            except Exception as exc:
                ui.notify(f"应用配置失败: {exc}", type="negative")

        async def do_test_preset() -> None:
            key = str(inputs["OPENCODE_API_KEY"].value or "").strip()
            url = str(inputs["OPENCODE_BASE_URL"].value or "").strip()
            model = str(inputs["OPENCODE_MODEL"].value or "").strip()

            async def _task() -> None:
                res = await run.io_bound(
                    controller.test_single_endpoint,
                    key,
                    url,
                    model,
                    is_embedding=False,
                    role="preset",
                    label="OpenCode / 服务商快速配置",
                )
                render_test_results([res])
                ui.notify(
                    f"{res.label} ({res.model})：{res.detail} [{res.latency_ms}ms]",
                    type="positive" if res.ok else "negative",
                )

            await run_with_button_loading(test_preset_btn, _task)

        fetch_models_btn.on_click(do_fetch_models)
        test_preset_btn.on_click(do_test_preset)
        apply_preset_btn.on_click(do_apply_preset)

    # --- Global Defaults & Budget Limits ---
    with ui.card().classes("w-full bg-slate-900/70 mt-3 p-4"):
        ui.label("全局默认配置与预算熔断（所有留空的独立任务均回退至此）").classes(
            "text-sm font-semibold text-emerald-300"
        )
        with ui.row().classes("w-full gap-3 mt-1"):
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
            ).classes("w-52")
        with ui.row().classes("w-full items-center gap-3 mt-1"):
            inputs["SINGLE_CALL_BUDGET_USD"] = ui.input(
                "单次调用预算上限 (USD)",
                value=api_cfg["SINGLE_CALL_BUDGET_USD"],
            ).classes("w-44")
            inputs["DAILY_BUDGET_USD"] = ui.input(
                "单日总预算上限 (USD)",
                value=api_cfg["DAILY_BUDGET_USD"],
            ).classes("w-44")
            effort_opts = {
                "low": "low（低思考 · 推荐，快且省）",
                "medium": "medium（中思考）",
                "high": "high（高思考）",
                "max": "max（极限思考）",
                "": "模型默认（不指定）",
            }
            inputs["REASONING_EFFORT"] = ui.select(
                options=effort_opts,
                value=api_cfg.get("REASONING_EFFORT", "low"),
                label="高频任务思考档位（抽取/二审/多跳）",
            ).classes("w-60")
            inputs["TIER3_REASONING_EFFORT"] = ui.select(
                options=effort_opts,
                value=api_cfg.get("TIER3_REASONING_EFFORT", "high"),
                label="三档质询/代码生成思考档位",
            ).classes("w-56")
            auto_clean_sw = ui.switch(
                "无冲突结论抽取后自动入库",
                value=api_cfg.get("AUTO_APPROVE_CLEAN_CLAIMS", "true").lower()
                not in ("0", "false", "no", "off"),
            )

        ui.separator().classes("my-3")
        ui.label(
            "按任务独立覆盖配置（默认已自动填入上方全局默认配置，可直接查看或按需单独修改）"
        ).classes("text-sm font-semibold text-amber-300")
        prev_global: dict[str, str] = {
            "key": api_cfg["DEEPSEEK_API_KEY"],
            "url": api_cfg["DEEPSEEK_BASE_URL"],
            "model": api_cfg["TIER1_MODEL"],
        }
        role_rows: tuple[tuple[str, str, str, str, bool], ...] = (
            ("结论抽取", "EXTRACT_API_KEY", "EXTRACT_BASE_URL", "EXTRACT_MODEL", True),
            ("全文翻译", "TRANSLATE_API_KEY", "TRANSLATE_BASE_URL", "TRANSLATE_MODEL", True),
            ("AI 结论二审", "REVIEW_API_KEY", "REVIEW_BASE_URL", "REVIEW_MODEL", True),
            ("arXiv 发现扩展", "DISCOVER_API_KEY", "DISCOVER_BASE_URL", "DISCOVER_MODEL", True),
            ("SAG2 多跳检索", "MULTIHOP_API_KEY", "MULTIHOP_BASE_URL", "MULTIHOP_MODEL", True),
            ("三档质询/代码生成", "TIER3_API_KEY", "TIER3_BASE_URL", "TIER3_MODEL", False),
            ("阶段 2 向量嵌入", "OPENAI_API_KEY", "OPENAI_BASE_URL", "EMBEDDING_MODEL", False),
        )
        for label, k_key, k_url, k_model, uses_global_all in role_rows:
            if uses_global_all or k_key == "TIER3_API_KEY":
                init_key = api_cfg[k_key] or api_cfg["DEEPSEEK_API_KEY"]
                init_url_val = api_cfg[k_url] or api_cfg["DEEPSEEK_BASE_URL"]
                init_model_val = api_cfg[k_model] or api_cfg["TIER1_MODEL"]
            else:
                init_key = api_cfg[k_key]
                init_url_val = api_cfg[k_url]
                init_model_val = api_cfg[k_model]

            with ui.row().classes("w-full items-center gap-3 mt-1"):
                ui.label(label).classes("w-32 text-xs font-semibold text-slate-200")
                inputs[k_key] = ui.input(
                    k_key,
                    value=init_key,
                    password=True,
                    password_toggle_button=True,
                ).classes("flex-1")
                inputs[k_url] = ui.input(
                    k_url,
                    value=init_url_val,
                ).classes("w-64")
                inputs[k_model] = ui.input(
                    k_model,
                    value=init_model_val,
                ).classes("w-48")
                row_test_btn = ui.button(icon="network_check").props(
                    "dense flat round size=sm color=teal"
                )
                row_test_btn.tooltip(f"单独测试「{label}」连通性")

                async def _test_row(
                    btn: Any = row_test_btn,
                    lbl: str = label,
                    kk: str = k_key,
                    ku: str = k_url,
                    km: str = k_model,
                    is_emb: bool = (k_key == "OPENAI_API_KEY"),
                ) -> None:
                    async def _task() -> None:
                        res = await run.io_bound(
                            controller.test_single_endpoint,
                            str(inputs[kk].value or "").strip(),
                            str(inputs[ku].value or "").strip(),
                            str(inputs[km].value or "").strip(),
                            is_embedding=is_emb,
                            role=kk.lower(),
                            label=lbl,
                        )
                        render_test_results([res])
                        ui.notify(
                            f"{res.label} ({res.model})：{res.detail} [{res.latency_ms}ms]",
                            type="positive" if res.ok else "negative",
                        )

                    await run_with_button_loading(btn, _task)

                row_test_btn.on_click(_test_row)

        def _sync_effective_role_inputs(
            *,
            force_all: bool = False,
            prev_defaults: tuple[str, str, str] | None = None,
        ) -> None:
            g_key = str(inputs["DEEPSEEK_API_KEY"].value or "").strip()
            g_url = str(inputs["DEEPSEEK_BASE_URL"].value or "").strip()
            g_model = str(inputs["TIER1_MODEL"].value or "").strip()
            old_key, old_url, old_model = prev_defaults or ("", "", "")
            for _lbl, k_key, k_url, k_model, uses_global_all in role_rows:
                if not uses_global_all:
                    if k_key == "TIER3_API_KEY":
                        cur_t3_key = str(inputs[k_key].value or "").strip()
                        if force_all or not cur_t3_key or cur_t3_key == old_key:
                            inputs[k_key].value = g_key
                    continue
                cur_k = str(inputs[k_key].value or "").strip()
                cur_u = str(inputs[k_url].value or "").strip()
                cur_m = str(inputs[k_model].value or "").strip()
                if force_all or not cur_k or cur_k == old_key:
                    inputs[k_key].value = g_key
                if force_all or not cur_u or cur_u == old_url:
                    inputs[k_url].value = g_url
                if force_all or not cur_m or cur_m == old_model:
                    inputs[k_model].value = g_model

        def reset_overrides_to_default() -> None:
            _sync_effective_role_inputs(force_all=True)
            ui.notify("已将各任务同步为上方全局默认配置（点击保存即可写入 .env）", type="info")

        def save_api_cfg() -> None:
            try:
                g_key = str(inputs["DEEPSEEK_API_KEY"].value or "").strip()
                g_url = str(inputs["DEEPSEEK_BASE_URL"].value or "").strip()
                g_model = str(inputs["TIER1_MODEL"].value or "").strip()
                payload = {k: str(ctrl_in.value or "").strip() for k, ctrl_in in inputs.items()}
                payload["AUTO_APPROVE_CLEAN_CLAIMS"] = "true" if auto_clean_sw.value else "false"
                # Keep .env clean: store empty override when task matches global default
                for _lbl, k_key, k_url, k_model, uses_global_all in role_rows:
                    if not uses_global_all:
                        continue
                    if payload.get(k_key) == g_key:
                        payload[k_key] = ""
                    if payload.get(k_url) == g_url:
                        payload[k_url] = ""
                    if payload.get(k_model) == g_model:
                        payload[k_model] = ""
                saved = controller.update_api_settings(payload)
                prev_global["key"] = g_key
                prev_global["url"] = g_url
                prev_global["model"] = g_model
                ctx.emit("header", "overview")
                ui.notify(f"全部 API 配置已写入 {saved} 并立即生效", type="positive")
            except Exception as exc:
                ui.notify(f"保存配置失败: {exc}", type="negative")

        def do_switch_embedding() -> None:
            model = str(inputs["EMBEDDING_MODEL"].value or "").strip()
            if not model:
                ui.notify("请先填写阶段 2 向量嵌入模型名称 (EMBEDDING_MODEL)。", type="warning")
                return
            try:
                info = controller.switch_embedding_model(model=model, persist_env=True)
                ctx.emit("header", "overview")
                ui.notify(
                    f"已切换向量模型至 {info['new_model']}（{info['new_dimensions']} 维），"
                    f"并清空 {info['cleared_cache_entries']} 条旧向量缓存（底盘已自动回锁）",
                    type="positive",
                )
            except Exception as exc:
                ui.notify(f"切换向量模型失败: {exc}", type="negative")

        with ui.row().classes("gap-2 mt-4"):
            ui.button("保存全部 API 配置到 .env", on_click=save_api_cfg).props("color=primary")
            test_all_btn = ui.button(
                "一键测试全部配置连通性",
                icon="network_check",
            ).props("color=teal")
            ui.button(
                "同步向量模型并清空旧缓存",
                on_click=do_switch_embedding,
                icon="sync",
            ).props("outline color=amber")
            ui.button(
                "全部同步为全局默认",
                on_click=reset_overrides_to_default,
            ).props("flat")

        test_results_box = ui.column().classes("w-full gap-2 mt-3")

        def render_test_results(results: list[EndpointTestResult]) -> None:
            test_results_box.clear()
            ok_cnt = sum(1 for r in results if r.ok)
            with test_results_box:
                status_cls = "text-emerald-300" if ok_cnt == len(results) else "text-amber-300"
                ui.label(
                    f"连通性测试结果：通过 {ok_cnt} / {len(results)} 项"
                    "（相同 Key/URL/模型自动去重只测一次）"
                ).classes(f"text-xs font-semibold {status_cls}")
                cols = [
                    {"name": "status", "label": "状态", "field": "status"},
                    {"name": "label", "label": "任务角色", "field": "label"},
                    {"name": "model", "label": "模型", "field": "model"},
                    {"name": "latency", "label": "耗时", "field": "latency"},
                    {"name": "detail", "label": "返回详情 / 报错信息", "field": "detail"},
                ]
                rows = [
                    {
                        "role": r.role,
                        "status": "✓ 通过" if r.ok else "✗ 失败",
                        "label": r.label,
                        "model": r.model or "(空)",
                        "latency": f"{r.latency_ms} ms",
                        "detail": r.detail,
                    }
                    for r in results
                ]
                ui.table(columns=cols, rows=rows, row_key="role").classes("w-full").props(
                    "dense flat bordered"
                )

        async def do_test_all() -> None:
            async def _task() -> None:
                payload = {k: str(ctrl_in.value or "").strip() for k, ctrl_in in inputs.items()}
                results = await run.io_bound(controller.test_all_configured_endpoints, payload)
                render_test_results(results)
                ok_cnt = sum(1 for r in results if r.ok)
                ui.notify(
                    f"一键连通性测试完成：{ok_cnt} / {len(results)} 项通过",
                    type="positive" if ok_cnt == len(results) else "warning",
                )

            await run_with_button_loading(test_all_btn, _task)

        test_all_btn.on_click(do_test_all)
