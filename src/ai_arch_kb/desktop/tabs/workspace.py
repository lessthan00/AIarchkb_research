"""Tab 5: Experiment workspaces, doc editor, CPU runner, metrics comparison & code search."""

from __future__ import annotations

import json
import threading
from typing import Any

from nicegui import run, ui

from ai_arch_kb.desktop.ui_shared import (
    UIContext,
    copy_to_clipboard,
    open_local_path,
    render_markdown_with_math_html,
    run_with_button_loading,
)
from ai_arch_kb.workspace.code_search import format_code_reference_markdown


def build_workspace_tab(ctx: UIContext) -> None:
    controller = ctx.controller

    # --- Top Row: Create Experiment ---
    with ui.row().classes("w-full items-center gap-3"):
        exp_in = ui.input("新建实验 ID（例如 exp_mla_cpu）").classes("w-72")

        def do_new_exp() -> None:
            eid = (exp_in.value or "").strip()
            if not eid:
                ui.notify("请输入实验 ID。", type="warning")
                return
            try:
                path = controller.create_experiment(eid)
                controller.snapshot_resources(eid)
                exp_in.value = ""
                refresh_workspace_all(select_exp=eid)
                ui.notify(f"已创建隔离实验工作区: {path.name}", type="positive")
            except Exception as exc:
                ui.notify(f"创建失败: {exc}", type="negative")

        ui.button("创建实验工作区", on_click=do_new_exp).props("color=primary")
        ui.button(
            "打开工作区根目录 ↗",
            on_click=lambda: open_local_path(controller.config.workspace_root),
        ).props("dense flat")

    exp_list_box = ui.column().classes("w-full gap-2 mt-3")

    # --- Experiment Editor & CPU-Guardrailed Script Runner ---
    with ui.card().classes("w-full mt-4"):
        ui.label(
            "实验文档编辑、4 线程 CPU 护栏运行器与指标记录 (PLAN.md / summary.md / metrics.json)"
        ).classes("font-semibold")
        with ui.row().classes("w-full items-center gap-3 mt-1"):
            active_exp_sel = ui.select(
                options=controller.list_experiments(),
                value=controller.list_experiments()[0] if controller.list_experiments() else None,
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
                open_local_path(controller.config.workspace_root / eid)

            ui.button("打开当前实验目录 ↗", on_click=open_active_exp_dir).props("dense flat")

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
                                "<p class='text-xs text-slate-400'>请先创建或选择实验工作区。</p>"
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

                    ui.button("保存文档", on_click=save_active_doc).props("dense color=primary")
                    ui.button("重新加载", on_click=load_active_doc).props("dense flat")

            with ui.column().classes("flex-1 gap-1"):
                ui.label("实时渲染预览").classes("text-xs text-slate-400")
                doc_preview = ui.html("", sanitize=False).classes(
                    "w-full max-h-80 overflow-y-auto bg-slate-900 p-3 rounded "
                    "kb-selectable kb-math-view kb-math-target"
                )

        ui.separator().classes("my-3")
        with ui.row().classes("w-full items-center gap-2"):
            exp_script_in = ui.input("实验脚本相对路径（例如 run.py）", value="run.py").classes(
                "flex-1"
            )
            exp_timeout_in = ui.number(
                "超时限制 (秒)", value=120, min=1, max=3600, step=10
            ).classes("w-32")
            gen_tpl_btn = ui.button("生成 CPU 模板").props("dense color=secondary")
            gen_ai_btn = ui.button("AI 按 PLAN 生成脚本").props("dense color=indigo")
            run_exp_btn = ui.button("4 线程运行并记 metrics.json").props("dense color=positive")
            writeback_btn = ui.button("回写 metrics → summary.md").props("dense color=amber")

        def do_gen_template() -> None:
            eid = str(active_exp_sel.value or "").strip()
            script = str(exp_script_in.value or "run.py").strip() or "run.py"
            if not eid:
                ui.notify("请先选择实验工作区。", type="warning")
                return
            try:
                p = controller.generate_experiment_template(eid, filename=script, overwrite=False)
                render_active_metrics()
                ui.notify(f"已生成 CPU 基准脚本模板: {eid}/{p.name}", type="positive")
            except FileExistsError:
                ui.notify(
                    f"{eid}/{script} 已存在（为防覆盖未重写；请更换文件名或手动编辑）。",
                    type="warning",
                )
            except Exception as exc:
                ui.notify(f"生成模板失败: {exc}", type="negative")

        async def do_gen_ai_script() -> None:
            eid = str(active_exp_sel.value or "").strip()
            script = str(exp_script_in.value or "run.py").strip() or "run.py"
            if not eid:
                ui.notify("请先选择实验工作区。", type="warning")
                return

            async def _task() -> None:
                try:
                    p = await run.io_bound(
                        controller.generate_experiment_script_from_plan,
                        eid,
                        script,
                        True,
                    )
                    render_active_metrics()
                    ctx.emit("header", "overview")
                    ui.notify(f"已基于 PLAN.md 生成实验脚本: {eid}/{p.name}", type="positive")
                except Exception as exc:
                    ui.notify(f"AI 生成脚本失败: {exc}", type="negative")

            await run_with_button_loading(gen_ai_btn, _task)

        def do_writeback_summary() -> None:
            eid = str(active_exp_sel.value or "").strip()
            if not eid:
                ui.notify("请先选择实验工作区。", type="warning")
                return
            try:
                summary_p = controller.append_metrics_to_summary(eid, include_comparison=True)
                doc_type_sel.value = "summary.md"
                doc_type_sel.update()
                load_active_doc()
                ui.notify(
                    f"已将最新 metrics.json 与对比表追加到 {eid}/{summary_p.name} 的 ## Findings",
                    type="positive",
                )
            except Exception as exc:
                ui.notify(f"回写 summary.md 失败: {exc}", type="negative")

        gen_tpl_btn.on_click(do_gen_template)
        gen_ai_btn.on_click(do_gen_ai_script)
        writeback_btn.on_click(do_writeback_summary)

        run_metrics_box = ui.column().classes("w-full gap-1 mt-2")

        def render_active_metrics() -> None:
            run_metrics_box.clear()
            eid = str(active_exp_sel.value or "").strip()
            if not eid:
                return
            scripts = controller.list_experiment_scripts(eid)
            if scripts and (not exp_script_in.value or exp_script_in.value not in scripts):
                exp_script_in.value = scripts[0]
            m = controller.load_experiment_metrics(eid)
            with run_metrics_box:
                if m is None:
                    found = ", ".join(scripts) or "无"
                    ui.label(f"当前实验暂无 metrics.json（发现脚本: {found}）。").classes(
                        "text-xs text-slate-400"
                    )
                    return
                status_cls = (
                    "text-emerald-300" if m.exit_code == 0 and not m.timed_out else "text-red-300"
                )
                ui.label(
                    f"最近运行：{m.script} | 退出码={m.exit_code} | 超时={m.timed_out} | "
                    f"耗时={m.duration_sec}s | 峰值 RSS={m.peak_rss_mb}MB | "
                    f"结束 RSS={m.final_rss_mb}MB | 线程护栏={m.cpu_thread_limit}"
                ).classes(f"text-xs font-semibold {status_cls}")
                if m.custom_metrics:
                    ui.label(
                        "自定义指标：" + json.dumps(m.custom_metrics, ensure_ascii=False)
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

            async def _task() -> None:
                timeout_s = max(1.0, float(exp_timeout_in.value or 120.0))
                try:
                    m = await run.io_bound(controller.run_experiment_script, eid, script, timeout_s)
                    render_active_metrics()
                    render_exp_compare_table()
                    ui.notify(
                        f"运行完成：exit={m.exit_code}, 耗时={m.duration_sec}s, "
                        f"峰值RSS={m.peak_rss_mb}MB",
                        type="positive" if m.exit_code == 0 and not m.timed_out else "warning",
                    )
                except Exception as exc:
                    ui.notify(f"运行失败: {exc}", type="negative")

            await run_with_button_loading(run_exp_btn, _task)

        run_exp_btn.on_click(do_run_experiment_script)

    # --- Multi-Experiment Metrics Comparison ---
    with ui.card().classes("w-full mt-4"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("多实验指标横向对比表 (metrics.json)").classes("font-semibold")
            ui.button("刷新对比表", on_click=lambda: render_exp_compare_table()).props("dense flat")
        exp_compare_box = ui.column().classes("w-full mt-2")

        def render_exp_compare_table() -> None:
            exp_compare_box.clear()
            rows = controller.compare_experiments()
            with exp_compare_box:
                if not rows:
                    ui.label(
                        "暂无已记录 metrics.json 的实验，运行任意实验脚本后即可横向对比。"
                    ).classes("text-xs text-slate-400")
                    return
                cols = [{"name": k, "label": k, "field": k} for k in rows[0] if k != "timestamp"]
                ui.table(columns=cols, rows=rows, row_key="exp_id").classes("w-full").props(
                    "dense flat bordered"
                )

    # --- Code Snapshot Lightweight Search ---
    with ui.card().classes("w-full mt-4"):
        ui.label("代码快照轻量源码检索（关键词 / class / def 定位并引用到实验 PLAN.md）").classes(
            "font-semibold"
        )
        with ui.row().classes("w-full items-center gap-3 mt-1"):
            code_q_in = ui.input("检索关键词或符号名（如 forward / MLA / * 列出全部定义）").classes(
                "flex-1"
            )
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
            code_ext_in = ui.input("扩展名（可选，如 .py,.cu）").classes("w-40")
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
            exts = tuple(e.strip() for e in ext_raw.split(",") if e.strip()) if ext_raw else None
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
                        ui.label("未命中任何代码快照片段。").classes("text-xs text-slate-400")
                        return
                    ui.label(f"共命中 {len(hits)} 处源码片段：").classes("text-xs text-emerald-300")
                    for hit in hits:
                        ref_md = format_code_reference_markdown(hit)
                        with ui.card().classes("w-full bg-slate-900/80"):
                            with ui.row().classes("w-full items-center justify-between"):
                                sym_tag = (
                                    f" · {hit.symbol_kind} {hit.symbol_name}"
                                    if hit.symbol_name
                                    else ""
                                )
                                ui.label(
                                    f"{hit.repo_name}/{hit.rel_path}:{hit.line_number}{sym_tag}"
                                ).classes("text-xs font-semibold text-sky-300")
                                with ui.row().classes("gap-1"):
                                    ui.button(
                                        "复制引用",
                                        on_click=lambda md_text=ref_md: copy_to_clipboard(
                                            md_text, "已复制代码引用 Markdown 到剪贴板"
                                        ),
                                    ).props("dense flat size=sm")

                                    def _append_ref(target_hit: Any = hit) -> None:
                                        eid = str(active_exp_sel.value or "").strip()
                                        if not eid:
                                            ui.notify(
                                                "请先在上方选择目标实验工作区。", type="warning"
                                            )
                                            return
                                        try:
                                            append_fn = controller.append_code_reference_to_plan
                                            plan_p = append_fn(eid, target_hit)
                                            if doc_type_sel.value == "PLAN.md":
                                                load_active_doc()
                                            ui.notify(
                                                f"已追加代码引用到 {eid}/{plan_p.name}",
                                                type="positive",
                                            )
                                        except Exception as exc:
                                            ui.notify(f"追加失败: {exc}", type="negative")

                                    ui.button("追加到 PLAN.md", on_click=_append_ref).props(
                                        "dense color=secondary size=sm"
                                    )
                            ui.code(hit.snippet).classes("w-full text-xs")
            except Exception as exc:
                ui.notify(f"源码检索失败: {exc}", type="negative")

        code_search_btn.on_click(do_search_code)
        code_q_in.on("keydown.enter", do_search_code)

    # --- Locked GitHub Code Snapshots Manager ---
    with ui.expansion("已锁定的论文官方代码快照管理（--depth 1 纯源码）", value=False).classes(
        "w-full bg-slate-900/70 rounded mt-4"
    ):
        ui.label(f"快照存储位置（只读底盘）：{controller.config.github_snapshots_dir}").classes(
            "text-xs text-emerald-300"
        )
        with ui.row().classes("w-full items-center gap-3 mt-1"):
            gh_url_in = ui.input(
                "GitHub 仓库 URL（如 https://github.com/Dao-AILab/flash-attention）"
            ).classes("flex-1")
            gh_sha_in = ui.input("Commit SHA（可选）").classes("w-44")
            snap_manual_btn = ui.button("拉取纯代码快照").props("dense color=secondary")
            snap_all_btn = ui.button("一键拉取全部论文快照").props("dense color=teal")
            snap_cancel_btn = ui.button("中止快照").props("dense flat color=negative")
            snap_cancel_btn.disable()

        snap_cancel_holder: list[threading.Event | None] = [None]

        def do_cancel_snap() -> None:
            ev = snap_cancel_holder[0]
            if ev is not None:
                ev.set()
                ui.notify("已请求中止批量快照任务", type="warning")

        snap_cancel_btn.on_click(do_cancel_snap)

        async def do_snapshot_manual() -> None:
            url = (gh_url_in.value or "").strip()
            if not url:
                ui.notify("请输入 GitHub 仓库 URL。", type="warning")
                return

            async def _task() -> None:
                try:
                    snap_dir = await run.io_bound(
                        controller.snapshot_repo,
                        url,
                        (gh_sha_in.value or "").strip() or None,
                        True,
                    )
                    ctx.emit("snapshots", "papers", "header", "overview")
                    ui.notify(f"纯代码快照已只读锁定：{snap_dir.name}", type="positive")
                except Exception as exc:
                    ui.notify(f"拉取失败: {exc}", type="negative")

            await run_with_button_loading(snap_manual_btn, _task)

        async def do_snapshot_all() -> None:
            async def _task() -> None:
                ev = threading.Event()
                snap_cancel_holder[0] = ev
                snap_cancel_btn.enable()
                try:
                    res = await run.io_bound(
                        controller.snapshot_all_paper_repos, True, 4, None, None, ev
                    )
                    ctx.emit("snapshots", "papers", "header", "overview")
                    suffix = "（已手动中止）" if res.get("cancelled") else ""
                    msg = (
                        f"批量快照完成{suffix}：新增 {len(res['succeeded'])} | "
                        f"跳过 {len(res['skipped'])} | 失败 {len(res['failed'])}"
                    )
                    ui.notify(
                        msg,
                        type="positive"
                        if not res["failed"] and not res.get("cancelled")
                        else "warning",
                    )
                finally:
                    snap_cancel_holder[0] = None
                    snap_cancel_btn.disable()

            await run_with_button_loading(snap_all_btn, _task)

        snap_manual_btn.on_click(do_snapshot_manual)
        snap_all_btn.on_click(do_snapshot_all)
        snapshots_box = ui.column().classes("w-full gap-2 mt-3")

    def render_experiments() -> None:
        exp_list_box.clear()
        exps = controller.list_experiments()
        with exp_list_box:
            if not exps:
                ui.label("暂无实验工作区。").classes("text-slate-400 text-sm")
                return
            for exp_id in exps:
                with (
                    ui.card().classes("w-full bg-slate-900/70"),
                    ui.row().classes("items-center justify-between w-full"),
                ):
                    ui.label(exp_id).classes("font-semibold text-sm")
                    with ui.row().classes("gap-2"):

                        def _select(eid: str = exp_id) -> None:
                            active_exp_sel.value = eid
                            active_exp_sel.update()
                            load_active_doc()
                            render_active_metrics()

                        def _snap(eid: str = exp_id) -> None:
                            snap = controller.snapshot_resources(eid)
                            ui.notify(
                                f"RSS={snap.rss_mb}MB | 线程限制={snap.cpu_thread_limit}",
                                type="info",
                            )

                        def _clean(eid: str = exp_id) -> None:
                            rep = controller.cleanup_experiment(eid)
                            ui.notify(
                                f"清理完成：链接 {rep.removed_links}，"
                                f"临时项 {rep.removed_temp_paths}（外置数据安全）",
                                type="positive",
                            )

                        ui.button("编辑/运行", on_click=_select).props("dense flat size=sm")
                        ui.button("资源快照", on_click=_snap).props("dense flat size=sm")
                        ui.button("安全清理", on_click=_clean).props("dense color=warning size=sm")

    def render_snapshots() -> None:
        snaps = controller.list_github_snapshots()
        repo_opts = ["全部快照"] + [str(s["repo_name"]) for s in snaps]
        code_repo_sel.options = repo_opts
        if code_repo_sel.value not in repo_opts:
            code_repo_sel.value = "全部快照"
        code_repo_sel.update()

        snapshots_box.clear()
        with snapshots_box:
            if not snaps:
                ui.label("暂未拉取任何论文代码快照。").classes("text-xs text-slate-400")
                return
            for s in snaps:
                lp = str(s["local_path"])
                with (
                    ui.card().classes("w-full bg-slate-900/80"),
                    ui.row().classes("w-full items-center justify-between"),
                ):
                    with ui.column().classes("gap-0"):
                        ui.label(
                            f"{s['repo_name']}  (SHA: {str(s.get('locked_commit_sha', ''))[:10]})"
                        ).classes("font-semibold text-sm")
                        ui.label(
                            f"保留源码: {s.get('kept_files', 0)} 个 | "
                            f"过滤: {s.get('pruned_files', 0)} 个 | "
                            f"占用: {s.get('total_size_kb', 0.0)} KB"
                        ).classes("text-xs text-slate-300")
                    ui.button("打开目录 ↗", on_click=lambda p=lp: open_local_path(p)).props(
                        "dense flat size=sm"
                    )

    def refresh_workspace_all(select_exp: str | None = None) -> None:
        render_experiments()
        exps = controller.list_experiments()
        active_exp_sel.options = exps
        if select_exp and select_exp in exps:
            active_exp_sel.value = select_exp
        elif exps and active_exp_sel.value not in exps:
            active_exp_sel.value = exps[0]
        elif not exps:
            active_exp_sel.value = None
        active_exp_sel.update()
        load_active_doc()
        render_active_metrics()
        render_exp_compare_table()

    def _on_active_exp_change(_e: Any) -> None:
        load_active_doc()
        render_active_metrics()

    active_exp_sel.on_value_change(_on_active_exp_change)
    doc_type_sel.on_value_change(lambda _e: load_active_doc())

    ctx.on("workspace", refresh_workspace_all)
    ctx.on("snapshots", render_snapshots)
    refresh_workspace_all()
    render_snapshots()
