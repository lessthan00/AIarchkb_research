"""Tab 3: Human review queue for extracted ClaimRecords with batch approval and rejection."""

from __future__ import annotations

from nicegui import ui

from ai_arch_kb.desktop.ui_shared import UIContext


def build_review_tab(ctx: UIContext) -> None:
    controller = ctx.controller

    with ui.row().classes("w-full items-center gap-3"):
        rev_pid_filter = (
            ui.input("按 paper_id 筛选（可选）").classes("w-56").props("debounce=250 clearable")
        )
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
            ids = controller.approve_clean_claims(paper_id=str(rev_pid_filter.value or ""))
            ctx.emit("review", "header", "overview")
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
                        title = f"[{c.claim_id}] {c.paper_id} #{c.source_anchor} ({c.claim_type})"
                        ui.label(title).classes("font-semibold")
                        if item.approved:
                            ui.badge("已过审入库", color="positive")
                        else:
                            ui.badge("待人工确认", color="warning")
                    ui.label(f"机理: {c.mechanism}").classes("text-sm")
                    ui.label(f"结论: {c.result}").classes("text-sm")
                    ui.label(f"规模边界: {c.scale_boundary}").classes("text-xs text-amber-300")
                    if v.numeric_mismatches or v.formula_mismatches:
                        ui.label(
                            f"对照高亮提醒 — 数值差异: {v.numeric_mismatches} | "
                            f"公式差异: {v.formula_mismatches}"
                        ).classes("text-xs text-red-400")
                    if not item.approved:
                        with ui.row().classes("gap-2 mt-1"):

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
