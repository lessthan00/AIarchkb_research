"""Programmatic + AI-assisted arXiv paper discovery and CSV catalog updater."""

from __future__ import annotations

import csv
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import arxiv
from pydantic import BaseModel, Field

from ai_arch_kb.config import create_openai_client
from ai_arch_kb.ingest.arxiv_fetcher import CsvPaperRow, load_arxiv_csv
from ai_arch_kb.ledger import BudgetLedger
from ai_arch_kb.retrieval.multihop import validate_tier1_model

_ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5})(?:v\d+)?", re.IGNORECASE)
_GITHUB_URL_RE = re.compile(r"https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
_CSV_HEADER = ["arxiv_id", "title", "year", "category", "tags", "github_url", "priority", "notes"]


def _strip_json_fence(raw: str) -> str:
    match = _JSON_FENCE_RE.match(raw)
    return match.group(1) if match else raw.strip()


def normalize_arxiv_id(raw: str) -> str:
    """Extract canonical versionless arXiv ID (e.g. '2405.04434') from an ID or URL."""
    text = raw.strip()
    match = _ARXIV_ID_RE.search(text)
    return match.group(1) if match else text


class ArxivQueryPlan(BaseModel):
    queries: list[str] = Field(default_factory=list)
    category: str = "Discovered"
    tags: list[str] = Field(default_factory=list)


class DiscoveryReport(BaseModel):
    topic: str
    queries_used: list[str] = Field(default_factory=list)
    added_rows: list[CsvPaperRow] = Field(default_factory=list)
    skipped_existing: int = 0
    total_fetched: int = 0


class DeepSeekArxivQueryPlanner:
    """Tier-1 non-thinking planner that expands a research topic into arXiv API search queries."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-chat",
        ledger: BudgetLedger | None = None,
        estimated_cost_usd: float = 0.005,
        client: Any | None = None,
        reasoning_effort: str = "",
    ) -> None:
        validate_tier1_model(model)
        self.model = model
        self.ledger = ledger
        self.estimated_cost_usd = estimated_cost_usd
        self.reasoning_effort = reasoning_effort.strip().lower()
        self.client: Any = (
            client
            if client is not None
            else create_openai_client(api_key=api_key, base_url=base_url)
        )

    def plan_queries(self, topic: str, max_queries: int = 3) -> ArxivQueryPlan:
        tx_id: str | None = None
        if self.ledger is not None:
            tx_id = self.ledger.pre_deduct(
                model=self.model,
                stage="tier1_arxiv_query_plan",
                estimated_cost_usd=self.estimated_cost_usd,
            )

        system_prompt = (
            "You generate precise English arXiv API search queries for AI architecture papers. "
            "Never invent arXiv IDs; only output valid arXiv search queries using ti:/abs:/cat: "
            "syntax. Return ONLY JSON: "
            '{"queries": ["ti:\\"...\\" OR abs:\\"...\\""], "category": "ShortCategoryName", '
            '"tags": ["tag1", "tag2"]}.'
        )
        user_prompt = (
            f"Research topic: {topic}\n"
            f"Generate at most {max_queries} focused arXiv API queries targeting cs.LG / cs.CL / "
            "cs.AI architecture papers."
        )
        try:
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0.0,
            }
            if self.reasoning_effort:
                kwargs["reasoning_effort"] = self.reasoning_effort
            response = self.client.chat.completions.create(**kwargs)
            raw = response.choices[0].message.content or "{}"
            plan = ArxivQueryPlan.model_validate_json(_strip_json_fence(raw))
            plan.queries = [q.strip() for q in plan.queries if q.strip()][:max_queries]

            if self.ledger is not None and tx_id is not None:
                usage: Any = response.usage
                in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                cost = (in_tok * 0.27 + out_tok * 1.10) / 1_000_000.0
                self.ledger.commit_usage(
                    tx_id=tx_id,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    actual_cost_usd=cost,
                    model=self.model,
                    stage="tier1_arxiv_query_plan",
                )
            return plan
        except Exception:
            if self.ledger is not None and tx_id is not None:
                self.ledger.abort_transaction(
                    tx_id=tx_id,
                    model=self.model,
                    stage="tier1_arxiv_query_plan",
                )
            raise


def _default_arxiv_search(query: str, max_results: int) -> list[Any]:
    client = arxiv.Client(page_size=min(max_results, 25), delay_seconds=3.0, num_retries=3)
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )
    return list(client.results(search))


def append_papers_to_csv(csv_path: Path, rows: Iterable[CsvPaperRow]) -> int:
    """Append new CsvPaperRow entries to csv_path, deduplicating by canonical arxiv_id."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids: set[str] = set()
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    if file_exists:
        existing_ids = {normalize_arxiv_id(r.arxiv_id) for r in load_arxiv_csv(csv_path)}

    to_write: list[CsvPaperRow] = []
    for row in rows:
        cid = normalize_arxiv_id(row.arxiv_id)
        if not cid or cid in existing_ids:
            continue
        existing_ids.add(cid)
        to_write.append(row.model_copy(update={"arxiv_id": cid}))

    if not to_write:
        return 0

    with csv_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        if not file_exists:
            writer.writerow(_CSV_HEADER)
        for row in to_write:
            writer.writerow(
                [
                    row.arxiv_id,
                    row.title.replace("\n", " ").strip(),
                    row.year,
                    row.category,
                    ";".join(row.tags),
                    row.github_url,
                    str(row.priority),
                    row.notes.replace("\n", " ").strip(),
                ]
            )
    return len(to_write)


def discover_arxiv_papers(
    topic: str,
    csv_path: Path,
    category: str = "Discovered",
    queries: list[str] | None = None,
    default_tags: list[str] | None = None,
    max_results_per_query: int = 10,
    priority: int = 2,
    append: bool = True,
    search_fn: Callable[[str, int], list[Any]] | None = None,
) -> DiscoveryReport:
    """Query arXiv API programmatically, deduplicate against CSV, and optionally append."""
    active_queries = [q.strip() for q in (queries or [topic]) if q.strip()]
    if not active_queries:
        raise ValueError("At least one search topic or query is required.")

    existing_ids: set[str] = set()
    if csv_path.exists():
        existing_ids = {normalize_arxiv_id(r.arxiv_id) for r in load_arxiv_csv(csv_path)}

    searcher = search_fn or _default_arxiv_search
    seen_new: set[str] = set()
    added_rows: list[CsvPaperRow] = []
    skipped_existing = 0
    total_fetched = 0
    tags = [t.strip() for t in (default_tags or []) if t.strip()]

    for q in active_queries:
        entries = searcher(q, max_results_per_query)
        for entry in entries:
            total_fetched += 1
            raw_id = str(getattr(entry, "entry_id", "") or "")
            aid = normalize_arxiv_id(raw_id)
            if not aid:
                continue
            if aid in existing_ids or aid in seen_new:
                skipped_existing += 1
                continue
            seen_new.add(aid)

            title = " ".join(str(getattr(entry, "title", "") or "").split())
            published = getattr(entry, "published", None)
            year = (
                str(published.year) if published is not None and hasattr(published, "year") else ""
            )
            summary = " ".join(str(getattr(entry, "summary", "") or "").split())
            gh_matches = _GITHUB_URL_RE.findall(summary)
            github_url = gh_matches[0].rstrip(".,);]") if gh_matches else ""
            note = summary[:140] + ("..." if len(summary) > 140 else "")

            added_rows.append(
                CsvPaperRow(
                    arxiv_id=aid,
                    title=title,
                    year=year,
                    category=category or "Discovered",
                    tags=tags,
                    github_url=github_url,
                    priority=max(1, min(5, priority)),
                    notes=note,
                )
            )

    if append and added_rows:
        append_papers_to_csv(csv_path, added_rows)

    return DiscoveryReport(
        topic=topic,
        queries_used=active_queries,
        added_rows=added_rows,
        skipped_existing=skipped_existing,
        total_fetched=total_fetched,
    )
