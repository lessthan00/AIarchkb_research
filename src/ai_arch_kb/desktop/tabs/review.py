"""Tab 3: Human + AI cross-audit review queue for extracted ClaimRecords before LanceDB commit."""

from __future__ import annotations

import threading

from nicegui import run, ui

from ai_arch_kb.desktop.ui_shared import (
    UIContext,
    render_markdown_with_math_html,
    run_with_button_loading,
)


def build_review_tab(ctx: UIContext) -> None:
    controller = ctx.controller

    ui.label(
        "结论入库审核闸门：AI 交叉二审已升级为按论文批量读取真实全文 paper.md"
        "（每篇 1 次请求 · 4 并发 · 断点续审），"
        "告别碎片锚点误判；仅 AI 判定存疑的条目需人工复核。"
    ).classes("text-xs text-slate-400 mb-1")

    model_pair_box = ui.row().classes("w-full items-center gap-2 mb-1")

    def _render_model_pair_banner() -> None:
        model_pair_box.clear()
        ext_m, rev_m = controller.get_extract_review_models()
        with model_pair_box:
            if ext_m.lower() != rev_m.lower():
                ui.badge(
                    f"异构双模型就绪：提取 [{ext_m}]  ≠  全文二审 [{rev_m}]",
                    color="positive",
                ).props("outline")
            else:
                ui.badge(
                    f"注意：当前提取与二审同为 [{ext_m}]，"
                    "建议在 API 配置中为二审指定异构模型（如 glm-5.3）",
                    color="warning",
                ).props("outline")
                ui.button(
                    "去切换二审模型 →",
                    on_click=lambda: ctx.navigate("settings"),
                ).props("dense flat size=sm color=amber")

    _render_model_pair_banner()

    with ui.row().classes("w-full items-center gap-3"):
        rev_pid_filter = (
            ui.input("按 paper_id 筛选（可选）").classes("w-48").props("debounce=250 clearable")
        )
        rev_status_filter = ui.select(
            options={
                "pending": "仅看：待审核结论",
                "conflict": "仅看：有数值/公式冲突项",
                "all": "全部结论",
                "approved": "仅看：已过审入库",
            },
            value="pending",
            label="审阅状态",
        ).classes("w-48")

        only_conflict_sw = ui.switch("仅审有差异项", value=False)
        auto_apply_sw = ui.switch("AI 自动过审入库/驳回", value=True)
        ai_audit_btn = ui.button("AI 全文交叉二审").props("dense color=indigo")
        cancel_audit_btn = ui.button("中止二审").props("dense flat color=negative")
        cancel_audit_btn.disable()
        ui.button("刷新", on_click=lambda: render_review_queue()).props("dense flat")
        clear_kb_dialog = ui.dialog()
        with clear_kb_dialog, ui.card().classes("p-4 gap-3 max-w-md"):
            ui.label("确认清空已入库结论？").classes("text-base font-bold text-red-400")
            ui.label(
                "将清空 LanceDB 中全部已入库结论（不会删除任何已下载的论文原文、"
                "中文全文或代码快照），方便用新的「全文双模型异构流水线」重新抽取与入库。"
            ).classes("text-xs text-slate-300")
            clear_queue_sw = ui.switch("同时清空审核队列（含待审与已审记录）", value=True)
            with ui.row().classes("w-full justify-end gap-2 mt-1"):
                ui.button("取消", on_click=clear_kb_dialog.close).props("flat")
                confirm_clear_btn = ui.button("确认清空").props("color=negative")

                async def _do_clear_kb() -> None:
                    async def _task() -> None:
                        try:
                            res = await run.io_bound(
                                controller.clear_claims_and_queue,
                                bool(clear_queue_sw.value),
                            )
                            clear_kb_dialog.close()
                            ctx.emit("review", "header", "overview", "papers")
                            ui.notify(
                                f"已清空：LanceDB 结论 {res['cleared_indexed']} 条，"
                                f"审核队列 {res['cleared_queue']} 条（论文与代码快照已保留）",
                                type="positive",
                            )
                        except Exception as exc:
                            clear_kb_dialog.close()
                            ui.notify(f"清空失败: {exc}", type="negative")

                    await run_with_button_loading(confirm_clear_btn, _task)

                confirm_clear_btn.on_click(_do_clear_kb)

        reject_all_dialog = ui.dialog()
        with reject_all_dialog, ui.card().classes("p-4 gap-3 max-w-md"):
            ui.label("确认一键全驳回待审队列？").classes("text-base font-bold text-amber-400")
            reject_all_desc = ui.label(
                "将移出当前全部未过审的排队结论（不会影响 LanceDB 中已入库的结论）。"
            ).classes("text-xs text-slate-300")
            with ui.row().classes("w-full justify-end gap-2 mt-1"):
                ui.button("取消", on_click=reject_all_dialog.close).props("flat")

                def _do_reject_all_pending() -> None:
                    pid_f = str(rev_pid_filter.value or "").strip() or None
                    removed = controller.reject_all_pending_claims(paper_id=pid_f)
                    reject_all_dialog.close()
                    ctx.emit("review", "header", "overview")
                    ui.notify(
                        f"已一键驳回并移出 {removed} 条待审结论（已入库结论不受影响）",
                        type="warning" if removed else "info",
                    )

                ui.button("确认全驳回", on_click=_do_reject_all_pending).props("color=warning")

        def _open_reject_all_dialog() -> None:
            pid_f = str(rev_pid_filter.value or "").strip()
            if pid_f:
                reject_all_desc.text = (
                    f"将移出论文 {pid_f} 下的全部未过审排队结论（不会影响已入库结论）。"
                )
            else:
                reject_all_desc.text = (
                    "将移出队列中全部未过审的排队结论（不会影响 LanceDB 中已入库的结论）。"
                )
            reject_all_dialog.open()

        ui.button(
            "一键全驳回待审",
            icon="clear_all",
            on_click=_open_reject_all_dialog,
        ).props("dense flat color=warning")
        ui.button(
            "清空已入库结论",
            icon="delete_sweep",
            on_click=clear_kb_dialog.open,
        ).props("dense flat color=negative")

    review_stats_label = ui.label("").classes("text-xs text-sky-300 mt-1")
    review_container = ui.column().classes("w-full gap-3 mt-2")
    audit_cancel_holder: list[threading.Event | None] = [None]

    def do_cancel_audit() -> None:
        ev = audit_cancel_holder[0]
        if ev is not None:
            ev.set()
            review_stats_label.text = "正在优雅中止 AI 二审（已完成项将自动保留）..."
            ui.notify("已请求中止 AI 二审", type="warning")

    cancel_audit_btn.on_click(do_cancel_audit)

    async def do_ai_audit() -> None:
        async def _task() -> None:
            cancel_ev = threading.Event()
            audit_cancel_holder[0] = cancel_ev
            cancel_audit_btn.enable()
            review_stats_label.text = (
                "正在调用「AI 结论二审」配置的模型对照原文摘录交叉核验待审结论..."
            )

            def _on_prog(idx: int, total: int, cid: str) -> None:
                review_stats_label.text = f"AI 交叉二审进度：{idx} / {total}（{cid}）..."

            try:
                res = await run.io_bound(
                    controller.ai_audit_review_queue,
                    str(rev_pid_filter.value or "") or None,
                    bool(only_conflict_sw.value),
                    bool(auto_apply_sw.value),
                    None,
                    0,
                    _on_prog,
                    cancel_ev,
                    4,
                    True,
                )
                suffix = "（已手动中止）" if res.get("cancelled") else ""
                msg = (
                    f"AI 二审完成{suffix}：共审 {res['audited']} 条 | "
                    f"自动过审 {len(res['approved'])} 条 | "
                    f"自动驳回 {len(res['rejected'])} 条 | "
                    f"存疑待人工 {len(res['needs_human'])} 条 | "
                    f"失败 {len(res['failed'])} 条"
                )
                ctx.emit("review", "header", "overview")
                ok_audit = not res["failed"] and not res.get("cancelled")
                ui.notify(msg, type="positive" if ok_audit else "warning")
            except Exception as exc:
                ui.notify(f"AI 二审失败: {exc}", type="negative")
            finally:
                audit_cancel_holder[0] = None
                cancel_audit_btn.disable()

        await run_with_button_loading(ai_audit_btn, _task)

    ai_audit_btn.on_click(do_ai_audit)

    def render_review_queue() -> None:
        _render_model_pair_banner()
        review_container.clear()
        reval = controller.revalidate_pending_review_queue()
        if reval["cleared_conflicts"] or reval["auto_approved"]:
            ctx.emit("header", "overview")
            ui.notify(
                f"已按所属章节上下文重算摘录：消除误报冲突 {reval['cleared_conflicts']} 条，"
                f"自动入库无冲突 {reval['auto_approved']} 条",
                type="positive",
            )
        all_items = controller.list_review_queue()
        pending_all = [i for i in all_items if not i.approved]
        conflict_cnt = sum(
            1
            for i in pending_all
            if i.validation.numeric_mismatches or i.validation.formula_mismatches
        )
        clean_cnt = len(pending_all) - conflict_cnt
        approved_cnt = len(all_items) - len(pending_all)
        review_stats_label.text = (
            f"队列统计：待审 {len(pending_all)} 条（无冲突 {clean_cnt} · 有冲突 {conflict_cnt}） | "
            f"已过审入库 {approved_cnt} 条"
        )

        pid_kw = str(rev_pid_filter.value or "").strip().lower()
        st_mode = str(rev_status_filter.value or "pending")
        items = []
        for item in all_items:
            has_conflict = bool(
                item.validation.numeric_mismatches or item.validation.formula_mismatches
            )
            if st_mode == "pending" and item.approved:
                continue
            if st_mode == "conflict" and (item.approved or not has_conflict):
                continue
            if st_mode == "approved" and not item.approved:
                continue
            if pid_kw and pid_kw not in item.claim.paper_id.lower():
                continue
            items.append(item)

        with review_container:
            if not items:
                with ui.card().classes("w-full bg-slate-900/70"):
                    ui.label("当前筛选条件下暂无待审核的抽取结论。").classes(
                        "text-slate-300 text-sm"
                    )
                    ui.label(
                        "请先在「论文库与导入」点击「批量抽取未抽取论文」或单篇「一档抽取结论」，"
                        "抽取出的结构化结论将自动出现在这里等待入库审核。"
                    ).classes("text-xs text-slate-400")
                    ui.button(
                        "前往论文库抽取结论 →",
                        on_click=lambda: ctx.navigate("papers"),
                    ).props("dense color=primary").classes("mt-2")
                return

            for item in items:
                c = item.claim
                v = item.validation
                with ui.card().classes("w-full bg-slate-900/70"):
                    with ui.row().classes("items-center justify-between w-full"):
                        title = f"[{c.claim_id}] {c.paper_id} #{c.source_anchor} ({c.claim_type})"
                        ui.label(title).classes("font-semibold text-sm")
                        with ui.row().classes("items-center gap-1"):
                            if item.ai_verdict:
                                verdict_map = {
                                    "approve": ("AI 建议过审", "positive"),
                                    "reject": ("AI 建议驳回", "negative"),
                                    "needs_human": ("AI 建议人工复核", "amber"),
                                }
                                v_lbl, v_col = verdict_map.get(
                                    item.ai_verdict, (item.ai_verdict, "grey")
                                )
                                ui.badge(v_lbl, color=v_col).props("outline")
                            if item.approved:
                                ui.badge("已过审入库", color="positive")
                            else:
                                ui.badge("待人工确认", color="warning")

                    ui.html(
                        render_markdown_with_math_html(
                            f"**机理：** {c.mechanism}  \n**结论：** {c.result}"
                        ),
                        sanitize=False,
                    ).classes("text-sm kb-math-target kb-selectable")
                    ui.label(f"规模边界: {c.scale_boundary}").classes("text-xs text-amber-300")

                    if v.numeric_mismatches or v.formula_mismatches:
                        ui.label(
                            f"规则比对差异 — 数值: {v.numeric_mismatches} | "
                            f"公式: {v.formula_mismatches}"
                        ).classes("text-xs text-red-400")

                    if item.ai_reason:
                        ui.label(f"AI 二审意见：{item.ai_reason}").classes(
                            "text-xs text-indigo-300"
                        )

                    if v.source_excerpt:
                        with ui.column().classes(
                            "w-full bg-slate-950/70 border border-slate-800 rounded p-2 mt-1"
                        ):
                            ui.label("论文原文匹配段落（paper.md）：").classes(
                                "text-xs font-semibold text-slate-400"
                            )
                            ui.html(
                                render_markdown_with_math_html(v.source_excerpt),
                                sanitize=False,
                            ).classes("text-xs text-slate-300 kb-math-target kb-selectable")

                    if not item.approved:
                        with ui.row().classes("gap-2 mt-2"):

                            def _approve(cid: str = c.claim_id) -> None:
                                controller.approve_claim(cid, reviewer_note="Desktop UI")
                                ui.notify(f"已过审并写入 LanceDB: {cid}", type="positive")
                                ctx.emit("review", "header", "overview")

                            def _reject(cid: str = c.claim_id) -> None:
                                controller.reject_claim(cid)
                                ui.notify(f"已驳回并移出审阅队列: {cid}", type="warning")
                                ctx.emit("review", "header", "overview")

                            ui.button("人工确认并入库", on_click=_approve).props(
                                "dense color=positive"
                            )
                            ui.button("驳回", on_click=_reject).props("dense flat color=negative")

    rev_pid_filter.on_value_change(lambda _e: render_review_queue())
    rev_status_filter.on_value_change(lambda _e: render_review_queue())
    ctx.on("review", render_review_queue)
    render_review_queue()
