"""Tab 4: 3-mode retrieval (BM25 / SAG2 / Hybrid), Tier-3 challenger, and historical reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nicegui import run, ui

from ai_arch_kb.desktop.ui_shared import (
    UIContext,
    copy_to_clipboard,
    open_local_path,
    render_markdown_with_math_html,
    run_with_button_loading,
)
from ai_arch_kb.schemas import ClaimRecord


def build_search_tab(ctx: UIContext) -> None:
    controller = ctx.controller

    with ui.row().classes("w-full items-center gap-3"):
        q_input = ui.input("输入科研问题或机理关键词（如 KV cache compression）").classes("flex-1")
        pid_input = ui.input("限定论文 ID（可选）").classes("w-40")
        type_filter = ui.select(
            options={
                "all": "全部结论类型",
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
                0: "全部优先级",
                1: "仅 1 级（顶会/核心）",
                2: "1–2 级（核心+开源）",
                3: "1–3 级",
            },
            value=0,
            label="来源优先级",
        ).classes("w-40")

    with ui.row().classes("w-full items-center gap-3 mt-1"):
        mode_sel = ui.select(
            options={
                "bm25": "阶段 1：BM25 零成本全文",
                "multihop": "SAG2：多跳检索 (DeepSeek)",
                "hybrid": "阶段 2：混合向量 RRF (OpenAI 缓存)",
            },
            value="bm25",
            label="检索模式",
        ).classes("w-64")
        hops_sel = ui.select(
            options={1: "1 跳", 2: "2 跳", 3: "3 跳"}, value=2, label="多跳上限"
        ).classes("w-24")
        limit_in = ui.number("Top-K", value=10, min=1, max=30, step=1).classes("w-24")
        search_btn = ui.button("执行检索").props("color=primary")

    search_meta_box = ui.column().classes("w-full gap-1 mt-2")
    search_select_bar = ui.row().classes("w-full items-center gap-2 mt-1")
    search_results = ui.column().classes("w-full gap-2 mt-2")
    last_evidence: list[ClaimRecord] = []
    selected_evidence_ids: set[str] = set()

    def _update_selected_count() -> None:
        search_select_bar.clear()
        if not last_evidence:
            return
        with search_select_bar:
            ui.label(
                f"已勾选 {len(selected_evidence_ids)} / {len(last_evidence)} 条证据用于三档质询"
            ).classes("text-xs text-slate-300")

            def _sel_all() -> None:
                selected_evidence_ids.clear()
                selected_evidence_ids.update(c.claim_id for c in last_evidence)
                _update_selected_count()

            def _sel_none() -> None:
                selected_evidence_ids.clear()
                _update_selected_count()

            def _export_matrix(save_file: bool) -> None:
                chosen = [c for c in last_evidence if c.claim_id in selected_evidence_ids]
                if not chosen:
                    ui.notify("请先至少勾选 1 条证据再导出对比矩阵。", type="warning")
                    return
                topic = (challenge_dir_in.value or q_input.value or "").strip()
                try:
                    md, saved_p = controller.export_evidence_matrix(
                        claims=chosen,
                        topic=topic,
                        save_to_reports=save_file,
                    )
                    if save_file and saved_p is not None:
                        refresh_history_reports()
                        ui.notify(
                            f"已导出 {len(chosen)} 条证据对比矩阵到 {saved_p.name}",
                            type="positive",
                        )
                    else:
                        copy_to_clipboard(
                            md, f"已复制 {len(chosen)} 条跨论文证据对比矩阵 Markdown 到剪贴板"
                        )
                except Exception as exc:
                    ui.notify(f"导出对比矩阵失败: {exc}", type="negative")

            ui.button("全选", on_click=_sel_all).props("dense flat size=sm")
            ui.button("清空", on_click=_sel_none).props("dense flat size=sm")
            ui.button(
                "复制对比矩阵 MD",
                on_click=lambda: _export_matrix(False),
            ).props("dense color=secondary size=sm")
            ui.button(
                "导出矩阵到 runtime/reports",
                on_click=lambda: _export_matrix(True),
            ).props("dense color=teal size=sm")

    async def do_search() -> None:
        query = (q_input.value or "").strip()
        if not query:
            ui.notify("请输入检索关键词或科研问题。", type="warning")
            return

        async def _task() -> None:
            try:
                mode_val = str(mode_sel.value or "bm25")
                limit_val = max(1, int(limit_in.value or 10))
                prio_raw = int(prio_filter.value or 0)
                max_prio = prio_raw if prio_raw > 0 else None
                resp = await run.io_bound(
                    controller.search_detailed,
                    query,
                    mode_val,
                    limit_val,
                    pid_input.value or None,
                    str(type_filter.value or "all"),
                    max_prio,
                    int(hops_sel.value or 2),
                )

                last_evidence.clear()
                last_evidence.extend(h.claim for h in resp.hits)
                selected_evidence_ids.clear()
                selected_evidence_ids.update(c.claim_id for c in last_evidence)

                search_meta_box.clear()
                with search_meta_box:
                    if resp.mode == "multihop":
                        ui.label(
                            f"SAG2 多跳完成：执行 {resp.hops_executed} 跳 | "
                            f"自动降级={resp.degraded_to_hop1} | 命中 {len(resp.hits)} 条"
                        ).classes("text-xs text-amber-300")
                        if resp.executed_queries:
                            ui.label(
                                "多跳检索轨迹：" + "  →  ".join(resp.executed_queries)
                            ).classes("text-xs text-sky-300")
                    elif resp.mode == "hybrid":
                        ui.label(
                            f"阶段 2 混合向量 RRF：命中 {len(resp.hits)} 条 | "
                            f"缓存命中 {resp.cache_hits} / 新算 {resp.cache_misses}"
                        ).classes("text-xs text-emerald-300")
                    else:
                        fb_tag = "（触发子串回退）" if resp.used_fallback else "（原生 FTS）"
                        ui.label(f"阶段 1 BM25 {fb_tag}：命中 {len(resp.hits)} 条").classes(
                            "text-xs text-slate-300"
                        )

                _update_selected_count()
                search_results.clear()
                with search_results:
                    if not resp.hits:
                        ui.label(
                            "未命中已过审结论，请先在「论文库与导入」抽取结论，"
                            "并在「结论入库审核」过审入库。"
                        ).classes("text-slate-400")
                        return
                    for hit in resp.hits:
                        h = hit.claim
                        with ui.card().classes("w-full bg-slate-900/70"):
                            with ui.row().classes("w-full items-center justify-between"):
                                with ui.row().classes("items-center gap-2"):

                                    def _toggle_ev(e: Any, cid: str = h.claim_id) -> None:
                                        if e.value:
                                            selected_evidence_ids.add(cid)
                                        else:
                                            selected_evidence_ids.discard(cid)
                                        _update_selected_count()

                                    ui.checkbox(
                                        value=h.claim_id in selected_evidence_ids,
                                        on_change=_toggle_ev,
                                    ).props("dense")
                                    hit_title = (
                                        f"#{hit.rank} [{h.claim_id}] {h.paper_id} "
                                        f"#{h.source_anchor} "
                                        f"({h.claim_type} · P{h.source_priority})"
                                    )
                                    ui.label(hit_title).classes("font-semibold text-sm")
                                with ui.row().classes("items-center gap-1"):
                                    if hit.rrf_score > 0:
                                        ui.badge(f"RRF {hit.rrf_score:.4f}", color="teal")
                                    if hit.cosine_score is not None:
                                        ui.badge(f"Cos {hit.cosine_score:.3f}", color="indigo")
                                    cite_txt = (
                                        f"[{h.claim_id} | {h.paper_id}#{h.source_anchor}] "
                                        f"{h.mechanism} -> {h.result} (边界: {h.scale_boundary})"
                                    )
                                    ui.button(
                                        "复制引用",
                                        on_click=lambda txt=cite_txt: copy_to_clipboard(
                                            txt, "已复制证据引用"
                                        ),
                                    ).props("dense flat size=sm")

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
                                ui.label(
                                    f"溯源锚点 (#{h.source_anchor})：{hit.source_excerpt}"
                                ).classes("text-xs text-slate-400 bg-slate-950/60 p-2 rounded mt-1")
                ctx.emit("header")
            except Exception as exc:
                ui.notify(f"检索失败: {exc}", type="negative")

        await run_with_button_loading(search_btn, _task)

    search_btn.on_click(do_search)
    q_input.on("keydown.enter", do_search)

    # --- Tier-3 Mandatory Adversarial Challenger ---
    with ui.card().classes("w-full mt-4"):
        ui.label("三档强制反方质询（deepseek-reasoner + 账本预扣 + 报告落盘）").classes(
            "font-semibold"
        )
        with ui.row().classes("w-full items-center gap-3 mt-1"):
            challenge_dir_in = ui.input("拟验证研究方向（默认沿用检索问题）").classes("flex-1")
            challenge_btn = ui.button("生成反方质询报告并落盘").props("color=deep-orange")
        challenge_status = ui.label("").classes("text-xs text-slate-300")
        challenge_output = ui.column().classes("w-full gap-2 mt-2")

        async def do_challenge() -> None:
            direction = (challenge_dir_in.value or q_input.value or "").strip()
            if not direction:
                ui.notify("请输入拟验证的研究方向。", type="warning")
                return
            chosen = [c for c in last_evidence if c.claim_id in selected_evidence_ids]
            if not chosen:
                ui.notify("请先执行检索并至少勾选 1 条证据。", type="warning")
                return

            async def _task() -> None:
                challenge_status.text = (
                    f"正在调用三档模型基于 {len(chosen)} 条证据生成反方质询报告..."
                )
                try:
                    saved = await run.io_bound(
                        controller.run_direction_challenge, direction, chosen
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

                        def _make_exp(target_saved: Any = saved) -> None:
                            try:
                                exp_p = controller.create_experiment_from_challenge(target_saved)
                                ctx.emit("workspace")
                                ui.notify(f"已创建实验工作区：{exp_p.name}", type="positive")
                                ctx.navigate("workspace")
                            except Exception as exc:
                                ui.notify(f"创建实验失败: {exc}", type="negative")

                        ui.button(
                            "基于此报告创建实验工作区 (PLAN.md) →",
                            on_click=_make_exp,
                        ).props("dense color=primary").classes("mt-2")
                    refresh_history_reports()
                    ctx.emit("header")
                    ui.notify("三档反方质询报告已生成并落盘", type="positive")
                except Exception as exc:
                    challenge_status.text = f"质询生成失败: {exc}"
                    ui.notify(f"反方质询失败: {exc}", type="negative")

            await run_with_button_loading(challenge_btn, _task)

        challenge_btn.on_click(do_challenge)

    # --- Historical Challenge Reports Browser ---
    with ui.card().classes("w-full mt-4"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("历史三档反方质询报告（runtime/reports）").classes("font-semibold")
            ui.button(
                "打开报告目录 ↗",
                on_click=lambda: open_local_path(controller.config.reports_dir),
            ).props("dense flat size=sm")

        with ui.row().classes("w-full items-center gap-3 mt-1"):
            hist_report_sel = ui.select(
                options=[str(p) for p in controller.list_challenge_reports()],
                label="选择已落盘的历史质询报告",
            ).classes("flex-1")

            def do_exp_from_history() -> None:
                if not hist_report_sel.value:
                    ui.notify("请先选择一份历史质询报告。", type="warning")
                    return
                try:
                    loaded = controller.load_challenge_report(Path(str(hist_report_sel.value)))
                    exp_p = controller.create_experiment_from_challenge(loaded)
                    ctx.emit("workspace")
                    ui.notify(f"已创建实验工作区：{exp_p.name}", type="positive")
                    ctx.navigate("workspace")
                except Exception as exc:
                    ui.notify(f"创建实验失败: {exc}", type="negative")

            ui.button("基于历史报告建实验 →", on_click=do_exp_from_history).props(
                "dense color=primary"
            )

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
            hist_report_sel.options = [str(p) for p in controller.list_challenge_reports()]
            hist_report_sel.update()

        hist_report_sel.on_value_change(on_hist_report_change)
        ctx.on("search", refresh_history_reports)
