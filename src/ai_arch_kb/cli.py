"""Unified Python CLI control panel for AI Arch KB."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from ai_arch_kb.config import SystemConfig, apply_cpu_thread_guardrails
from ai_arch_kb.ingest.arxiv_discovery import DeepSeekArxivQueryPlanner, discover_arxiv_papers
from ai_arch_kb.ingest.arxiv_fetcher import (
    fetch_arxiv_html_paper,
    ingest_arxiv_csv,
    save_source_bundle,
    snapshot_github_repo,
)
from ai_arch_kb.ingest.extractor import ClaimExtractionPipeline, DeepSeekClaimExtractor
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
) -> None:
    """Fetch arXiv metadata + HTML and archive into read-only chassis."""
    cfg, perm, _store, _ledger = _ctx()
    bundle_dir, parsed = fetch_arxiv_html_paper(
        arxiv_id=arxiv_id,
        sources_dir=cfg.sources_dir,
        permission_controller=perm,
    )
    console.print(f"[green]Fetched & archived arXiv paper:[/green] {bundle_dir}")
    console.print(f"Anchors: {len(parsed.anchors)} | Warnings: {len(parsed.warnings)}")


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
        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            console.print("[red]DEEPSEEK_API_KEY is required for --ai query expansion.[/red]")
            raise typer.Exit(code=1)
        planner = DeepSeekArxivQueryPlanner(
            api_key=api_key,
            base_url=cfg.models.tier1_base_url,
            model=cfg.models.tier1_model,
            ledger=ledger,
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
) -> None:
    """Auto-extract candidate ClaimRecords via Tier-1 deepseek-chat, validate, and enqueue."""
    cfg, _perm, _store, ledger = _ctx()
    bundle_dir = cfg.sources_dir / paper_id
    if not bundle_dir.exists():
        console.print(f"[red]Archived paper bundle not found: {paper_id}[/red]")
        raise typer.Exit(code=1)

    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        console.print("[red]DEEPSEEK_API_KEY is required for extract-claims.[/red]")
        raise typer.Exit(code=1)

    extractor = DeepSeekClaimExtractor(
        api_key=api_key,
        base_url=cfg.models.tier1_base_url,
        model=cfg.models.tier1_model,
        ledger=ledger,
    )
    pipeline = ClaimExtractionPipeline(
        extractor=extractor,
        validator=ClaimValidator(),
        review_queue=ReviewQueue(cfg.review_queue_path),
    )
    report = pipeline.extract_from_bundle(bundle_dir=bundle_dir, max_claims=max_claims)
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
        api_key = os.environ.get("DEEPSEEK_API_KEY", "")
        if not api_key:
            console.print("[red]DEEPSEEK_API_KEY is required for --multihop mode.[/red]")
            raise typer.Exit(code=1)
        judge = DeepSeekBatchJudge(
            api_key=api_key,
            base_url=cfg.models.tier1_base_url,
            model=cfg.models.tier1_model,
            ledger=ledger,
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
        t1_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not t1_key:
            console.print("[red]DEEPSEEK_API_KEY is required for --multihop retrieval.[/red]")
            raise typer.Exit(code=1)
        judge = DeepSeekBatchJudge(
            api_key=t1_key,
            base_url=cfg.models.tier1_base_url,
            model=cfg.models.tier1_model,
            ledger=ledger,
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

    t3_key = (
        os.environ.get("TIER3_API_KEY", "").strip()
        or os.environ.get("DEEPSEEK_API_KEY", "").strip()
    )
    if not t3_key:
        console.print("[red]TIER3_API_KEY or DEEPSEEK_API_KEY is required for challenge.[/red]")
        raise typer.Exit(code=1)

    tier3_client = DeepSeekChallengerClient(
        api_key=t3_key,
        base_url=cfg.models.tier3_base_url,
        model=cfg.models.tier3_model,
        ledger=ledger,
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


@app.command("ledger")
def cmd_ledger() -> None:
    """Print today's API cost & token ledger snapshot."""
    _cfg, _perm, _store, ledger = _ctx()
    snap = ledger.get_snapshot()
    console.print_json(json.dumps(snap))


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
