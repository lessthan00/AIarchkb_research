"""Unified Python CLI control panel for AI Arch KB."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from ai_arch_kb.config import (
    SystemConfig,
    apply_cpu_thread_guardrails,
    resolve_llm_endpoint,
    resolve_reasoning_effort,
)
from ai_arch_kb.health import clean_boilerplate_snapshots, run_kb_health_check
from ai_arch_kb.ingest.arxiv_discovery import DeepSeekArxivQueryPlanner, discover_arxiv_papers
from ai_arch_kb.ingest.arxiv_fetcher import (
    _force_rmtree,
    fetch_arxiv_html_paper,
    ingest_arxiv_csv,
    save_source_bundle,
    snapshot_github_repo,
)
from ai_arch_kb.ingest.extractor import ClaimExtractionPipeline, DeepSeekClaimExtractor
from ai_arch_kb.ingest.paper_summary import PaperSummaryCache
from ai_arch_kb.ingest.validator import ClaimValidator, ReviewQueue
from ai_arch_kb.ledger import BudgetLedger
from ai_arch_kb.permissions import PermissionController
from ai_arch_kb.retrieval.challenger import (
    DeepSeekChallengerClient,
    DirectionChallenger,
    save_challenge_report,
)
from ai_arch_kb.retrieval.multihop import DeepSeekBatchJudge, MultiHopRetriever
from ai_arch_kb.schemas import Anchor, ClaimRecord
from ai_arch_kb.store.lancedb_store import KnowledgeStore
from ai_arch_kb.workspace.code_search import (
    format_code_reference_markdown,
    search_code_snapshots,
)
from ai_arch_kb.workspace.manager import WorkspaceManager

app = typer.Typer(
    name="ai-arch-kb",
    help="Personal AI Architecture Research Knowledge Base & Experiment System CLI.",
    no_args_is_help=True,
)
console = Console()


def _ctx() -> tuple[SystemConfig, PermissionController, KnowledgeStore, BudgetLedger]:
    cfg = SystemConfig.from_env()
    apply_cpu_thread_guardrails(cfg.max_cpu_threads)
    perm = PermissionController(cfg.readonly_chassis)
    store = KnowledgeStore(
        db_dir=cfg.lancedb_dir,
        permission_controller=perm,
        embedding_model=cfg.models.embedding_model,
        embedding_dimensions=cfg.models.embedding_dimensions,
    )
    ledger = BudgetLedger(
        ledger_dir=cfg.ledger_dir,
        single_call_budget_usd=cfg.single_call_budget_usd,
        daily_budget_usd=cfg.daily_budget_usd,
        max_fix_loops=cfg.max_fix_loops,
    )
    return cfg, perm, store, ledger


@app.command("init")
def cmd_init() -> None:
    """Initialize external runtime directories and lock the read-only chassis."""
    cfg, perm, _store, ledger = _ctx()
    for folder in (
        cfg.sources_dir,
        cfg.github_snapshots_dir,
        cfg.lancedb_dir,
        cfg.staging_dir,
        cfg.workspace_root,
        cfg.ledger_dir,
        cfg.reports_dir,
        cfg.external_store_root,
    ):
        folder.mkdir(parents=True, exist_ok=True)
    perm.lock("init default read-only lock")
    ledger.get_snapshot()
    console.print(f"[green]Initialized runtime at:[/green] {cfg.runtime_root}")
    console.print(f"[green]Read-only chassis locked:[/green] {cfg.readonly_chassis}")


@app.command("status")
def cmd_status() -> None:
    """Display chassis lock status, indexed claims, and daily budget snapshot."""
    cfg, perm, store, ledger = _ctx()
    snap = ledger.get_snapshot()
    table = Table(title="AI Arch KB Status")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("Runtime Root", str(cfg.runtime_root))
    table.add_row("External Store", str(cfg.external_store_root))
    table.add_row("Chassis Writable", str(perm.is_writable()))
    table.add_row("Indexed Claims", str(store.count()))
    table.add_row(
        "Daily Spend / Budget",
        f"${snap['daily_spent_usd']:.4f} / ${snap['daily_budget_usd']:.2f}",
    )
    console.print(table)


@app.command("perm")
def cmd_perm(
    action: Annotated[str, typer.Argument(help="lock | unlock")],
    reason: Annotated[str, typer.Option("--reason", help="Audit reason")] = "manual toggle",
) -> None:
    """Toggle read-only chassis permission state explicitly."""
    _cfg, perm, _store, _ledger = _ctx()
    if action == "lock":
        perm.lock(reason)
        console.print("[green]Chassis LOCKED (read-only).[/green]")
    elif action == "unlock":
        perm.unlock(reason)
        console.print(
            "[yellow]Chassis UNLOCKED (writable). Remember to lock after writes![/yellow]"
        )
    else:
        raise typer.BadParameter("action must be 'lock' or 'unlock'")


@app.command("ingest-html")
def cmd_ingest_html(
    paper_id: Annotated[str, typer.Option("--paper-id", help="Unique paper identifier")],
    html_path: Annotated[Path, typer.Option("--html", help="Path to local HTML paper file")],
) -> None:
    """Ingest a local HTML paper into the dual-source read-only chassis."""
    cfg, perm, _store, _ledger = _ctx()
    html_text = html_path.read_text(encoding="utf-8")
    bundle_dir, parsed = save_source_bundle(
        sources_dir=cfg.sources_dir,
        permission_controller=perm,
        paper_id=paper_id,
        html=html_text,
    )
    console.print(f"[green]Archived source bundle:[/green] {bundle_dir}")
    console.print(f"Anchors: {len(parsed.anchors)} | Warnings: {len(parsed.warnings)}")
    for warn in parsed.warnings:
        console.print(f"  [red][{warn.code}][/red] {warn.anchor_id}: {warn.message}")


@app.command("ingest-arxiv")
def cmd_ingest_arxiv(
    arxiv_id: Annotated[str, typer.Argument(help="arXiv identifier, e.g. 2405.04434")],
    force: Annotated[
        bool, typer.Option("--force", help="Force re-download even if cached locally")
    ] = False,
) -> None:
    """Fetch arXiv metadata + HTML and archive into read-only chassis."""
    cfg, perm, _store, _ledger = _ctx()
    bundle_dir, parsed = fetch_arxiv_html_paper(
        arxiv_id=arxiv_id,
        sources_dir=cfg.sources_dir,
        permission_controller=perm,
        force=force,
    )
    console.print(f"[green]Fetched & archived arXiv paper:[/green] {bundle_dir}")
    console.print(f"Anchors: {len(parsed.anchors)} | Warnings: {len(parsed.warnings)}")


@app.command("delete-paper")
def cmd_delete_paper(
    paper_id: Annotated[str, typer.Argument(help="Archived paper_id to delete")],
) -> None:
    """Delete an archived paper bundle from readonly_chassis/sources safely."""
    cfg, perm, _store, _ledger = _ctx()
    clean_id = paper_id.strip()
    if "/" in clean_id or "\\" in clean_id or ".." in clean_id or not clean_id:
        raise typer.BadParameter(f"Invalid paper_id: {paper_id}")
    bundle_dir = cfg.sources_dir / clean_id
    if not bundle_dir.exists():
        console.print(f"[yellow]Paper not found:[/yellow] {clean_id}")
        raise typer.Exit(code=1)
    with perm.writable_scope(f"cli delete paper {clean_id}"):
        _force_rmtree(bundle_dir)
    PaperSummaryCache(cfg.staging_dir / "paper_summaries.json").delete(clean_id)
    console.print(f"[green]Deleted paper bundle:[/green] {clean_id}")


@app.command("translate-paper")
def cmd_translate_paper(
    paper_id: Annotated[
        str, typer.Argument(help="Archived paper_id to translate fully to Chinese")
    ],
    force: Annotated[
        bool, typer.Option("--force", help="Re-translate even if paper_zh.md already exists")
    ] = False,
) -> None:
    """Translate full paper.md to Chinese via Tier-1 API and persist to paper_zh.md."""
    from ai_arch_kb.desktop.controller import DesktopController

    cfg, _perm, _store, _ledger = _ctx()
    ctrl = DesktopController(cfg)
    zh_text = ctrl.translate_paper_full(paper_id=paper_id, force=force)
    zh_path = cfg.sources_dir / paper_id.strip() / "paper_zh.md"
    console.print(
        f"[green]Saved full Chinese translation ({len(zh_text)} chars):[/green] {zh_path}"
    )


@app.command("ingest-csv")
def cmd_ingest_csv(
    csv_path: Annotated[Path, typer.Argument(help="Path to CSV with arxiv_id column")],
    category: Annotated[str | None, typer.Option("--category", help="Filter by category")] = None,
    limit: Annotated[int | None, typer.Option("--limit", help="Max rows to ingest")] = None,
    delay: Annotated[float, typer.Option("--delay", help="Seconds between requests")] = 1.5,
) -> None:
    """Batch-ingest arXiv HTML papers from a CSV catalog (auto-skips cached papers)."""
    cfg, perm, _store, _ledger = _ctx()
    report = ingest_arxiv_csv(
        csv_path=csv_path,
        sources_dir=cfg.sources_dir,
        permission_controller=perm,
        category=category,
        limit=limit,
        delay_seconds=delay,
    )
    console.print(
        f"[green]Batch complete:[/green] total={report.total_rows} | "
        f"succeeded={len(report.succeeded)} | cached={len(report.skipped_cached)} | "
        f"failed={len(report.failed)}"
    )
    for aid, err in report.failed.items():
        console.print(f"  [red]FAILED {aid}:[/red] {err}")


@app.command("discover-arxiv")
def cmd_discover_arxiv(
    topic: Annotated[str, typer.Argument(help="Research topic or arXiv search query")],
    csv_path: Annotated[Path | None, typer.Option("--csv", help="Target CSV catalog path")] = None,
    category: Annotated[str, typer.Option("--category", help="Category label for new rows")] = "",
    max_results: Annotated[int, typer.Option("--max-results", help="Max results per query")] = 10,
    ai: Annotated[
        bool, typer.Option("--ai/--no-ai", help="Use Tier-1 AI to expand arXiv API queries")
    ] = True,
    append: Annotated[
        bool, typer.Option("--append/--no-append", help="Append newly discovered IDs to CSV")
    ] = True,
) -> None:
    """Programmatically discover new arXiv IDs (with optional AI query expansion) and update CSV."""
    cfg, _perm, _store, ledger = _ctx()
    target_csv = csv_path or (
        Path(__file__).resolve().parents[2] / "catalogs" / "ai_architecture_papers.csv"
    )
    queries: list[str] | None = None
    resolved_cat = category.strip() or "Discovered"
    tags: list[str] = []

    if ai:
        ep = resolve_llm_endpoint("discover", cfg)
        if not ep.api_key:
            console.print(
                "[red]DISCOVER_API_KEY / DEEPSEEK_API_KEY is required for --ai expansion.[/red]"
            )
            raise typer.Exit(code=1)
        planner = DeepSeekArxivQueryPlanner(
            api_key=ep.api_key,
            base_url=ep.base_url,
            model=ep.model,
            ledger=ledger,
            reasoning_effort=resolve_reasoning_effort("discover", ep.base_url),
        )
        plan = planner.plan_queries(topic)
        queries = plan.queries or [topic]
        if not category.strip() and plan.category.strip():
            resolved_cat = plan.category.strip()
        tags = plan.tags

    report = discover_arxiv_papers(
        topic=topic,
        csv_path=target_csv,
        category=resolved_cat,
        queries=queries,
        default_tags=tags,
        max_results_per_query=max_results,
        append=append,
    )
    console.print(
        f"[green]Discovered {len(report.added_rows)} new papers[/green] "
        f"(fetched={report.total_fetched}, skipped_existing={report.skipped_existing})"
    )
    for row in report.added_rows:
        console.print(f"  - [{row.arxiv_id}] ({row.year}) {row.title}")


@app.command("snapshot-repo")
def cmd_snapshot_repo(
    repo_url: Annotated[str, typer.Argument(help="GitHub repository URL")],
    commit: Annotated[str | None, typer.Option("--commit", help="Optional commit SHA")] = None,
    name: Annotated[
        str | None, typer.Option("--name", help="Optional snapshot folder name")
    ] = None,
) -> None:
    """Clone and lock a GitHub repository snapshot into the read-only chassis."""
    cfg, perm, _store, _ledger = _ctx()
    target = snapshot_github_repo(
        repo_url=repo_url,
        snapshots_dir=cfg.github_snapshots_dir,
        permission_controller=perm,
        commit_sha=commit,
        name=name,
    )
    console.print(f"[green]Locked GitHub snapshot:[/green] {target}")


@app.command("search-code")
def cmd_search_code(
    query: Annotated[str, typer.Argument(help="Keyword or symbol name (use '*' with symbol mode)")],
    repo: Annotated[str | None, typer.Option("--repo", help="Filter to a single repo name")] = None,
    mode: Annotated[str, typer.Option("--mode", help="keyword | symbol | class | def")] = "keyword",
    limit: Annotated[int, typer.Option("--limit", help="Maximum hits to display")] = 20,
    append_exp: Annotated[
        str | None,
        typer.Option("--append-exp", help="Optional experiment ID to append top hit to PLAN.md"),
    ] = None,
) -> None:
    """Search locked code snapshots in readonly_chassis/github_snapshots."""
    cfg, _perm, _store, _ledger = _ctx()
    clean_mode = mode.strip().lower()
    if clean_mode not in ("keyword", "symbol", "class", "def"):
        raise typer.BadParameter("mode must be one of: keyword, symbol, class, def")

    hits = search_code_snapshots(
        snapshots_dir=cfg.github_snapshots_dir,
        query=query,
        repo_name=repo,
        mode=clean_mode,  # type: ignore[arg-type]
        limit=limit,
    )
    table = Table(title=f"Code Snapshot Hits ({len(hits)})")
    table.add_column("Repo")
    table.add_column("File:Line")
    table.add_column("Kind")
    table.add_column("Match")
    for h in hits:
        label = f"{h.symbol_kind}:{h.symbol_name}" if h.symbol_name else h.symbol_kind
        table.add_row(h.repo_name, f"{h.rel_path}:{h.line_number}", label, h.match_line[:100])
    console.print(table)

    if append_exp and hits:
        exp_dir = cfg.workspace_root / append_exp.strip()
        if not exp_dir.exists():
            console.print(f"[red]Experiment workspace not found: {append_exp}[/red]")
            raise typer.Exit(code=1)
        plan_path = exp_dir / "PLAN.md"
        existing = plan_path.read_text(encoding="utf-8") if plan_path.exists() else ""
        ref_md = format_code_reference_markdown(hits[0])
        if "## 代码对照引用" in existing:
            updated = existing.rstrip() + "\n\n" + ref_md
        else:
            updated = (existing.rstrip() + "\n\n" if existing.strip() else "") + (
                "## 代码对照引用\n\n" + ref_md
            )
        plan_path.write_text(updated, encoding="utf-8")
        console.print(f"[green]Appended top code reference to:[/green] {plan_path}")


@app.command("validate-claims")
def cmd_validate_claims(
    paper_id: Annotated[str, typer.Option("--paper-id", help="Target paper_id")],
    claims_path: Annotated[Path, typer.Option("--claims", help="JSON file of ClaimRecord list")],
) -> None:
    """Hard-validate candidate claims against anchors.json and enqueue valid ones for review."""
    cfg, _perm, _store, _ledger = _ctx()
    anchors_file = cfg.sources_dir / paper_id / "anchors.json"
    if not anchors_file.exists():
        console.print(f"[red]anchors.json not found for paper_id={paper_id}[/red]")
        raise typer.Exit(code=1)

    anchors = [
        Anchor.model_validate(a) for a in json.loads(anchors_file.read_text(encoding="utf-8"))
    ]
    raw_claims = json.loads(claims_path.read_text(encoding="utf-8"))
    claims = [ClaimRecord.model_validate(c) for c in raw_claims]

    validator = ClaimValidator()
    queue = ReviewQueue(cfg.review_queue_path)
    accepted_count = 0
    rejected_count = 0

    for claim in claims:
        outcome = validator.validate(claim, anchors)
        if outcome.accepted:
            queue.enqueue(claim, outcome)
            accepted_count += 1
            if outcome.numeric_mismatches or outcome.formula_mismatches:
                console.print(
                    f"[yellow]Review highlight for {claim.claim_id}:[/yellow] "
                    f"nums={outcome.numeric_mismatches} formulas={outcome.formula_mismatches}"
                )
        else:
            rejected_count += 1
            console.print(f"[red]REJECTED {claim.claim_id}:[/red] {outcome.rejection_reason}")

    console.print(f"Queued for human review: {accepted_count} | Rejected: {rejected_count}")


@app.command("extract-claims")
def cmd_extract_claims(
    paper_id: Annotated[str, typer.Argument(help="Archived paper_id in readonly_chassis/sources")],
    max_claims: Annotated[int, typer.Option("--max-claims", help="Max claims to extract")] = 8,
    full_paper: Annotated[
        bool,
        typer.Option(
            "--full-paper/--anchors-only",
            help="Extract from full paper.md (default, matches Desktop) or legacy anchors.json",
        ),
    ] = True,
) -> None:
    """Auto-extract candidate ClaimRecords via configured extract model, validate, and enqueue."""
    cfg, _perm, _store, ledger = _ctx()
    bundle_dir = cfg.sources_dir / paper_id
    if not bundle_dir.exists():
        console.print(f"[red]Archived paper bundle not found: {paper_id}[/red]")
        raise typer.Exit(code=1)

    ep = resolve_llm_endpoint("extract", cfg)
    if not ep.api_key:
        console.print(
            "[red]EXTRACT_API_KEY / DEEPSEEK_API_KEY is required for extract-claims.[/red]"
        )
        raise typer.Exit(code=1)

    extractor = DeepSeekClaimExtractor(
        api_key=ep.api_key,
        base_url=ep.base_url,
        model=ep.model,
        ledger=ledger,
        reasoning_effort=resolve_reasoning_effort("extract", ep.base_url),
    )
    pipeline = ClaimExtractionPipeline(
        extractor=extractor,
        validator=ClaimValidator(),
        review_queue=ReviewQueue(cfg.review_queue_path),
    )
    report = pipeline.extract_from_bundle(
        bundle_dir=bundle_dir,
        max_claims=max_claims,
        full_paper_mode=full_paper,
    )
    console.print(
        f"[green]Extraction complete for {paper_id}:[/green] "
        f"Queued for review: {len(report.queued_items)} | "
        f"Retried: {report.retried_count} | "
        f"Rejected: {len(report.rejected_outcomes)}"
    )
    for outcome in report.rejected_outcomes:
        console.print(f"  [red]REJECTED {outcome.claim_id}:[/red] {outcome.rejection_reason}")


@app.command("approve")
def cmd_approve(
    claim_id: Annotated[str, typer.Argument(help="Claim ID in review queue")],
    note: Annotated[str, typer.Option("--note", help="Human reviewer note")] = "",
) -> None:
    """Approve a reviewed claim and commit it into LanceDB via writable_scope."""
    cfg, perm, store, _ledger = _ctx()
    queue = ReviewQueue(cfg.review_queue_path)
    item = queue.approve(claim_id, reviewer_note=note)
    with perm.writable_scope(f"approve claim {claim_id}"):
        store.upsert_claims([item.claim])
    console.print(f"[green]Approved & indexed claim:[/green] {claim_id}")


@app.command("ai-audit")
def cmd_ai_audit(
    paper_id: Annotated[str | None, typer.Option("--paper-id", help="Filter by paper_id")] = None,
    only_conflicts: Annotated[
        bool,
        typer.Option(
            "--only-conflicts/--all-pending",
            help="Audit only items with numeric/formula diffs or all pending items",
        ),
    ] = True,
    auto_apply: Annotated[
        bool,
        typer.Option(
            "--auto-apply/--suggest-only",
            help="Automatically approve/reject based on AI verdict or annotate suggestions only",
        ),
    ] = False,
    limit: Annotated[
        int,
        typer.Option("--limit", help="Max pending items to audit in this run (0 = unlimited)"),
    ] = 0,
) -> None:
    """Run independent AI cross-audit on pending review queue items (unattended batch friendly)."""
    from ai_arch_kb.desktop.controller import DesktopController

    cfg, _perm, _store, _ledger = _ctx()
    ctrl = DesktopController(cfg)
    try:
        res = ctrl.ai_audit_review_queue(
            paper_id=paper_id,
            only_conflicts=only_conflicts,
            auto_apply=auto_apply,
            limit=max(0, limit),
        )
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None

    console.print(
        f"[green]AI cross-audit finished:[/green] audited={res['audited']} | "
        f"approved={len(res['approved'])} | rejected={len(res['rejected'])} | "
        f"needs_human={len(res['needs_human'])} | failed={len(res['failed'])}"
    )
    for cid, err in dict(res["failed"]).items():
        console.print(f"  [red]FAILED {cid}:[/red] {err}")


@app.command("search")
def cmd_search(
    query: Annotated[str, typer.Argument(help="Search query")],
    limit: Annotated[int, typer.Option("--limit", help="Top-K results")] = 10,
    paper_id: Annotated[str | None, typer.Option("--paper-id", help="Filter by paper_id")] = None,
    multihop: Annotated[
        bool, typer.Option("--multihop", help="Enable SAG2 multi-hop with DeepSeek")
    ] = False,
) -> None:
    """Search the read-only LanceDB knowledge base (Stage-1 BM25 or SAG2 multi-hop)."""
    cfg, _perm, store, ledger = _ctx()
    if multihop:
        ep = resolve_llm_endpoint("multihop", cfg)
        if not ep.api_key:
            console.print(
                "[red]MULTIHOP_API_KEY / DEEPSEEK_API_KEY is required for --multihop mode.[/red]"
            )
            raise typer.Exit(code=1)
        judge = DeepSeekBatchJudge(
            api_key=ep.api_key,
            base_url=ep.base_url,
            model=ep.model,
            ledger=ledger,
            reasoning_effort=resolve_reasoning_effort("multihop", ep.base_url),
        )
        retriever = MultiHopRetriever(
            store=store,
            judge=judge,
            max_hops=cfg.max_retrieval_hops,
            top_k=limit,
        )
        res = retriever.retrieve(query=query, paper_id=paper_id)
        hits = res.evidence
        console.print(f"Multi-hop executed: {res.hops_executed} | Degraded: {res.degraded_to_hop1}")
    else:
        hits = store.search_bm25(query=query, limit=limit, paper_id=paper_id)

    table = Table(title=f"Search Results ({len(hits)})")
    table.add_column("Claim ID")
    table.add_column("Paper")
    table.add_column("Anchor")
    table.add_column("Mechanism / Result")
    table.add_column("Scale Boundary")
    for hit in hits:
        table.add_row(
            hit.claim_id,
            hit.paper_id,
            hit.source_anchor,
            f"{hit.mechanism} -> {hit.result}",
            hit.scale_boundary,
        )
    console.print(table)


@app.command("challenge")
def cmd_challenge(
    direction: Annotated[str, typer.Argument(help="Research direction or hypothesis to challenge")],
    limit: Annotated[int, typer.Option("--limit", help="Top-K evidence claims")] = 10,
    paper_id: Annotated[str | None, typer.Option("--paper-id", help="Filter by paper_id")] = None,
    multihop: Annotated[
        bool, typer.Option("--multihop/--no-multihop", help="Use SAG2 multi-hop before challenge")
    ] = True,
) -> None:
    """Retrieve evidence and run Tier-3 mandatory adversarial challenge, saving report to disk."""
    cfg, _perm, store, ledger = _ctx()
    if multihop:
        mh_ep = resolve_llm_endpoint("multihop", cfg)
        if not mh_ep.api_key:
            console.print(
                "[red]MULTIHOP_API_KEY / DEEPSEEK_API_KEY is required for --multihop.[/red]"
            )
            raise typer.Exit(code=1)
        judge = DeepSeekBatchJudge(
            api_key=mh_ep.api_key,
            base_url=mh_ep.base_url,
            model=mh_ep.model,
            ledger=ledger,
            reasoning_effort=resolve_reasoning_effort("multihop", mh_ep.base_url),
        )
        retriever = MultiHopRetriever(
            store=store,
            judge=judge,
            max_hops=cfg.max_retrieval_hops,
            top_k=limit,
        )
        evidence = retriever.retrieve(query=direction, paper_id=paper_id).evidence
    else:
        evidence = store.search_bm25(query=direction, limit=limit, paper_id=paper_id)

    if not evidence:
        console.print("[yellow]No evidence retrieved; cannot run adversarial challenge.[/yellow]")
        raise typer.Exit(code=1)

    t3_ep = resolve_llm_endpoint("tier3", cfg)
    if not t3_ep.api_key:
        console.print("[red]TIER3_API_KEY or DEEPSEEK_API_KEY is required for challenge.[/red]")
        raise typer.Exit(code=1)

    tier3_client = DeepSeekChallengerClient(
        api_key=t3_ep.api_key,
        base_url=t3_ep.base_url,
        model=t3_ep.model,
        ledger=ledger,
        reasoning_effort=resolve_reasoning_effort("tier3", t3_ep.base_url),
    )
    challenger = DirectionChallenger(llm_callable=tier3_client)
    report = challenger.evaluate(research_direction=direction, evidence=evidence)
    saved = save_challenge_report(
        report=report,
        research_direction=direction,
        evidence=evidence,
        reports_dir=cfg.reports_dir,
    )
    console.print(f"[green]Feasibility:[/green] {report.feasibility}")
    for arg in report.counter_arguments:
        console.print(f"  [red]Counter-argument:[/red] {arg}")
    console.print(f"[green]Saved report:[/green] {saved.markdown_path}")


@app.command("exp-new")
def cmd_exp_new(
    exp_id: Annotated[str, typer.Argument(help="Experiment workspace identifier")],
) -> None:
    """Create an isolated mutable experiment workspace with CPU guardrails."""
    cfg, _perm, _store, _ledger = _ctx()
    mgr = WorkspaceManager(
        workspace_root=cfg.workspace_root,
        external_store_root=cfg.external_store_root,
        max_threads=cfg.max_cpu_threads,
    )
    exp_dir = mgr.create_experiment(exp_id)
    snap = mgr.log_resource_snapshot(exp_id)
    console.print(f"[green]Created experiment workspace:[/green] {exp_dir}")
    console.print(f"Threads={snap.cpu_thread_limit} | RSS={snap.rss_mb}MB")


@app.command("exp-clean")
def cmd_exp_clean(
    exp_id: Annotated[str, typer.Argument(help="Experiment workspace identifier")],
) -> None:
    """Clean temporary files and external links ONLY (never touches external_store)."""
    cfg, _perm, _store, _ledger = _ctx()
    mgr = WorkspaceManager(
        workspace_root=cfg.workspace_root,
        external_store_root=cfg.external_store_root,
        max_threads=cfg.max_cpu_threads,
    )
    report = mgr.cleanup_experiment(exp_id)
    console.print(
        f"[green]Cleaned {exp_id}:[/green] removed_links={report.removed_links}, "
        f"removed_temp={report.removed_temp_paths}"
    )


@app.command("exp-run")
def cmd_exp_run(
    exp_id: Annotated[str, typer.Argument(help="Experiment workspace identifier")],
    script: Annotated[str, typer.Argument(help="Relative Python script inside the experiment")],
    timeout: Annotated[float, typer.Option("--timeout", help="Timeout in seconds")] = 120.0,
) -> None:
    """Run an experiment script under 4-thread CPU guardrails and record metrics.json."""
    cfg, _perm, _store, _ledger = _ctx()
    mgr = WorkspaceManager(
        workspace_root=cfg.workspace_root,
        external_store_root=cfg.external_store_root,
        max_threads=cfg.max_cpu_threads,
    )
    metrics = mgr.run_experiment_script(exp_id=exp_id, script=script, timeout_sec=timeout)
    status_color = "green" if metrics.exit_code == 0 and not metrics.timed_out else "red"
    console.print(
        f"[{status_color}]Experiment {exp_id} ({metrics.script}) finished:[/{status_color}] "
        f"exit={metrics.exit_code} | timed_out={metrics.timed_out} | "
        f"duration={metrics.duration_sec}s | peak_rss={metrics.peak_rss_mb}MB | "
        f"final_rss={metrics.final_rss_mb}MB"
    )
    if metrics.custom_metrics:
        console.print(f"Custom metrics: {json.dumps(metrics.custom_metrics, ensure_ascii=False)}")


@app.command("exp-compare")
def cmd_exp_compare(
    exp_ids: Annotated[
        list[str] | None,
        typer.Argument(help="Optional list of experiment IDs (defaults to all with metrics.json)"),
    ] = None,
) -> None:
    """Compare recorded metrics.json across experiment workspaces."""
    cfg, _perm, _store, _ledger = _ctx()
    mgr = WorkspaceManager(
        workspace_root=cfg.workspace_root,
        external_store_root=cfg.external_store_root,
        max_threads=cfg.max_cpu_threads,
    )
    rows = mgr.compare_experiments(exp_ids=exp_ids if exp_ids else None)
    if not rows:
        console.print("[yellow]No experiment metrics.json found to compare.[/yellow]")
        return
    base_cols = [
        "exp_id",
        "script",
        "exit_code",
        "duration_sec",
        "peak_rss_mb",
        "final_rss_mb",
    ]
    extra_cols = [
        k
        for k in rows[0]
        if k not in set(base_cols) | {"timed_out", "cpu_thread_limit", "timestamp"}
    ]
    cols = base_cols + extra_cols
    table = Table(title=f"Experiment Metrics Comparison ({len(rows)})")
    for col in cols:
        table.add_column(col, no_wrap=(col == "exp_id"))
    for row in rows:
        table.add_row(*(str(row.get(col, "")) for col in cols))
    console.print(table)


@app.command("health")
def cmd_health(
    clean_boilerplate: Annotated[
        bool,
        typer.Option(
            "--clean-boilerplate",
            help="Remove detected boilerplate snapshots (LaTeXML/html_feedback) & clean meta.json",
        ),
    ] = False,
) -> None:
    """Run KB health checkup: priority progress funnel + boilerplate snapshot diagnostics."""
    cfg, perm, store, _ledger = _ctx()
    queue = ReviewQueue(cfg.review_queue_path)
    summary_cache = PaperSummaryCache(cfg.staging_dir / "paper_summaries.json")

    if clean_boilerplate:
        cleaned = clean_boilerplate_snapshots(cfg, perm, clean_meta_urls=True)
        console.print(
            f"[green]Cleaned boilerplate snapshots:[/green] "
            f"removed={len(cleaned.removed_snapshots)} ({cleaned.freed_kb} KB) | "
            f"cleaned_meta={len(cleaned.cleaned_meta_papers)}"
        )

    rep = run_kb_health_check(
        config=cfg,
        store=store,
        review_queue=queue,
        summary_cache=summary_cache,
    )

    funnel = Table(title="Knowledge Base Priority Progress Funnel")
    funnel.add_column("Priority")
    funnel.add_column("Imported")
    funnel.add_column("Translated")
    funnel.add_column("Extracted")
    funnel.add_column("Indexed Papers")
    funnel.add_column("Code Pulled / With Repo")
    for row in rep.funnel_by_priority:
        funnel.add_row(
            f"P{row.priority}",
            str(row.imported),
            str(row.translated),
            str(row.extracted),
            str(row.indexed),
            f"{row.code_pulled} / {row.code_with_repo}",
        )
    funnel.add_row(
        "TOTAL",
        str(rep.total_imported),
        str(rep.total_translated),
        str(rep.total_extracted),
        f"{rep.total_indexed_papers} ({rep.total_indexed_claims} claims)",
        f"{rep.total_papers_code_pulled} / {rep.total_papers_with_repo}",
    )
    console.print(funnel)

    if rep.boilerplate_snapshots:
        console.print(
            f"[yellow]Detected {len(rep.boilerplate_snapshots)} boilerplate snapshots "
            "(run with --clean-boilerplate to remove):[/yellow]"
        )
        for issue in rep.boilerplate_snapshots:
            console.print(f"  - {issue.repo_name} ({issue.size_kb} KB): {issue.reason}")
    else:
        console.print("[green]No boilerplate code snapshots detected.[/green]")

    if rep.papers_with_boilerplate_meta_urls:
        console.print(
            f"[yellow]Papers with legacy boilerplate URLs in meta.json:[/yellow] "
            f"{len(rep.papers_with_boilerplate_meta_urls)}"
        )
    if rep.empty_or_stub_papers:
        console.print(
            f"[red]Detected {len(rep.empty_or_stub_papers)} empty/stub papers "
            "(consider refetch --force or delete-paper):[/red] "
            + ", ".join(rep.empty_or_stub_papers)
        )
    if rep.next_action_papers:
        console.print(
            "[cyan]Next priority papers to extract:[/cyan] " + ", ".join(rep.next_action_papers)
        )


@app.command("ledger")
def cmd_ledger(
    breakdown: Annotated[
        bool,
        typer.Option("--breakdown", help="Include per-stage and per-model cost/token breakdown"),
    ] = False,
    scope: Annotated[
        str, typer.Option("--scope", help="today | all (used with --breakdown)")
    ] = "today",
) -> None:
    """Print today's API cost & token ledger snapshot (and optional stage/model breakdown)."""
    _cfg, _perm, _store, ledger = _ctx()
    if breakdown:
        console.print_json(json.dumps(ledger.get_breakdown_summary(scope=scope)))
    else:
        snap = ledger.get_snapshot()
        console.print_json(json.dumps(snap))


@app.command("optimize")
def cmd_optimize() -> None:
    """Compact LanceDB small fragments and prune old versions safely."""
    cfg, perm, store, _ledger = _ctx()
    with perm.writable_scope("cli optimize lancedb", target_paths=[cfg.lancedb_dir]):
        compacted = store.optimize()
    if compacted:
        console.print(f"[green]LanceDB optimized[/green] ({store.count()} claims, chassis locked).")
    else:
        console.print("[yellow]No claims table found to optimize.[/yellow]")


@app.command("desktop")
def cmd_desktop(
    web: Annotated[
        bool, typer.Option("--web", help="Open in browser instead of native WebView2 window")
    ] = False,
    port: Annotated[int, typer.Option("--port", help="Local UI port")] = 8765,
) -> None:
    """Launch the NiceGUI + pywebview desktop control panel."""
    from ai_arch_kb.desktop.app import launch_desktop

    launch_desktop(native=not web, port=port)
