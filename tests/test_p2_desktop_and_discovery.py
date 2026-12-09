"""TDD tests for desktop API key config, automated arXiv CSV discovery, and rich paper cards."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ai_arch_kb.config import SystemConfig, read_api_settings, save_api_settings
from ai_arch_kb.desktop.controller import DesktopController
from ai_arch_kb.ingest.arxiv_discovery import (
    ArxivQueryPlan,
    DeepSeekArxivQueryPlanner,
    append_papers_to_csv,
    discover_arxiv_papers,
    normalize_arxiv_id,
)
from ai_arch_kb.ingest.arxiv_fetcher import load_arxiv_csv
from ai_arch_kb.ingest.paper_summary import (
    DeepSeekIntroTranslator,
    PaperSummaryCache,
    extract_first_paragraph,
)
from ai_arch_kb.ledger import BudgetLedger


class _FakeCompletions:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))],
            usage=SimpleNamespace(prompt_tokens=400, completion_tokens=120),
        )


class _FakeOpenAIClient:
    def __init__(self, content: str) -> None:
        self.completions = _FakeCompletions(content)
        self.chat = SimpleNamespace(completions=self.completions)


def test_save_and_read_api_settings_updates_dotenv_and_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / ".env"
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("TIER3_API_KEY", raising=False)

    save_api_settings(
        {
            "DEEPSEEK_API_KEY": "sk-test-123",
            "TIER3_API_KEY": "sk-tier3-456",
            "TIER1_MODEL": "deepseek-chat",
            "TIER3_MODEL": "deepseek-reasoner",
            "DAILY_BUDGET_USD": "3.50",
        },
        env_path=env_file,
    )
    assert env_file.exists()
    loaded = read_api_settings(env_path=env_file)
    assert loaded["DEEPSEEK_API_KEY"] == "sk-test-123"
    assert loaded["TIER3_API_KEY"] == "sk-tier3-456"
    assert loaded["DAILY_BUDGET_USD"] == "3.50"


def test_normalize_arxiv_id_strips_url_and_version() -> None:
    assert normalize_arxiv_id("https://arxiv.org/abs/2405.04434v2") == "2405.04434"
    assert normalize_arxiv_id("2502.07864v1") == "2502.07864"
    assert normalize_arxiv_id(" 1706.03762 ") == "1706.03762"


def test_ai_query_planner_and_programmatic_arxiv_discovery_append_csv(
    tmp_path: Path,
    temp_runtime: Path,
) -> None:
    csv_path = tmp_path / "catalog.csv"
    csv_path.write_text(
        "arxiv_id,title,year,category,tags,github_url,priority,notes\n"
        "1706.03762,Attention Is All You Need,2017,Attention,transformer,,1,baseline\n",
        encoding="utf-8",
    )

    ledger = BudgetLedger(ledger_dir=temp_runtime / "ledger")
    plan_json = json.dumps(
        {
            "queries": ['ti:"Native Sparse Attention"', 'abs:"linear attention"'],
            "category": "Attention",
            "tags": ["sparse-attention", "linear-attention"],
        }
    )
    planner = DeepSeekArxivQueryPlanner(
        api_key="test-key",
        model="deepseek-chat",
        ledger=ledger,
        client=_FakeOpenAIClient(plan_json),
    )
    plan = planner.plan_queries("稀疏注意力与线性注意力最新进展")
    assert isinstance(plan, ArxivQueryPlan)
    assert len(plan.queries) == 2
    assert ledger.get_snapshot()["total_calls"] == 1

    # Mock arXiv API searcher returning 1 existing ID + 1 brand-new ID with GitHub URL
    fake_entries = [
        SimpleNamespace(
            entry_id="https://arxiv.org/abs/1706.03762v7",
            title="Attention Is All You Need",
            published=datetime(2017, 6, 12, tzinfo=UTC),
            summary="The Transformer architecture.",
        ),
        SimpleNamespace(
            entry_id="https://arxiv.org/abs/2503.99999v1",
            title="Native Sparse Attention v2",
            published=datetime(2025, 3, 15, tzinfo=UTC),
            summary="Fast sparse attention. Code at https://github.com/org/nsa-v2 .",
        ),
    ]

    report = discover_arxiv_papers(
        topic="稀疏注意力",
        csv_path=csv_path,
        category=plan.category,
        queries=plan.queries,
        default_tags=plan.tags,
        max_results_per_query=5,
        search_fn=lambda _q, _n: fake_entries,
        append=True,
    )
    assert len(report.added_rows) == 1
    assert report.added_rows[0].arxiv_id == "2503.99999"
    assert report.added_rows[0].github_url == "https://github.com/org/nsa-v2"
    assert report.skipped_existing >= 1

    rows = load_arxiv_csv(csv_path)
    assert [r.arxiv_id for r in rows] == ["1706.03762", "2503.99999"]

    # Calling append again is idempotent (no duplicates)
    added_again = append_papers_to_csv(csv_path, report.added_rows)
    assert added_again == 0


def test_paper_first_paragraph_extraction_translation_and_rich_desktop_card(
    temp_runtime: Path,
    temp_external_store: Path,
    sample_html: str,
) -> None:
    cfg = SystemConfig(
        runtime_root=temp_runtime,
        external_store_root=temp_external_store,
        max_cpu_threads=4,
    )
    ctrl = DesktopController(cfg)
    ctrl.initialize_system()

    html_file = temp_runtime / "incoming.html"
    html_file.write_text(sample_html, encoding="utf-8")
    ctrl.ingest_local_html("2502.00001", html_file)

    bundle = ctrl.read_paper_bundle("2502.00001")
    first_para = extract_first_paragraph(bundle["markdown"])
    assert "93.3%" in first_para

    # Translate first paragraph via Tier-1 model + cache
    ledger = BudgetLedger(ledger_dir=temp_runtime / "ledger")
    translator = DeepSeekIntroTranslator(
        api_key="test-key",
        model="deepseek-chat",
        ledger=ledger,
        client=_FakeOpenAIClient(
            json.dumps({"zh_intro": "多头潜在注意力（MLA）可将 KV Cache 压缩 93.3%。"})
        ),
    )
    zh = ctrl.translate_paper_intro("2502.00001", translator=translator)
    assert "93.3%" in zh
    assert ledger.get_snapshot()["total_calls"] == 1

    # Second call hits cache without another LLM call
    zh_cached = ctrl.translate_paper_intro("2502.00001", translator=translator)
    assert zh_cached == zh
    assert ledger.get_snapshot()["total_calls"] == 1

    # Rich paper summary list exposes ID, official links, format status, and zh_intro
    cards = ctrl.list_paper_cards()
    assert len(cards) == 1
    card = cards[0]
    assert card["paper_id"] == "2502.00001"
    assert card["abs_url"] == "https://arxiv.org/abs/2502.00001"
    assert card["html_url"] == "https://arxiv.org/html/2502.00001"
    # sample_html intentionally has empty section + broken formula + missing fig ref -> needs review
    assert card["needs_review"] is True
    assert card["warning_count"] >= 2
    assert "93.3%" in card["zh_intro"]
    assert isinstance(PaperSummaryCache(temp_runtime / "staging" / "paper_summaries.json"), object)

    # Search & format/intro filters on imported paper cards
    assert len(ctrl.list_paper_cards(query="2502.00001")) == 1
    assert len(ctrl.list_paper_cards(query="多头潜在注意力")) == 1
    assert len(ctrl.list_paper_cards(query="nonexistent-xyz")) == 0
    assert len(ctrl.list_paper_cards(review_filter="needs_review")) == 1
    assert len(ctrl.list_paper_cards(review_filter="ok")) == 0
    assert len(ctrl.list_paper_cards(intro_filter="translated")) == 1
    assert len(ctrl.list_paper_cards(intro_filter="untranslated")) == 0


def test_csv_preview_and_selective_ingest(
    temp_runtime: Path,
    temp_external_store: Path,
    sample_html: str,
    tmp_path: Path,
) -> None:
    cfg = SystemConfig(
        runtime_root=temp_runtime,
        external_store_root=temp_external_store,
        max_cpu_threads=4,
    )
    ctrl = DesktopController(cfg)
    ctrl.initialize_system()

    csv_file = tmp_path / "custom.csv"
    csv_file.write_text(
        "arxiv_id,title,year,category,tags,github_url,priority,notes\n"
        "2502.00001,FlashMLA Paper,2025,Attention,mla,,1,MLA note\n"
        "2502.00002,MoE Routing Paper,2025,MoE,moe,,2,MoE note\n",
        encoding="utf-8",
    )

    # Preview all & filter by category/query
    all_rows = ctrl.preview_csv_papers(csv_file)
    assert len(all_rows) == 2
    assert all(not r["already_imported"] for r in all_rows)

    attn_rows = ctrl.preview_csv_papers(csv_file, category="Attention")
    assert [r["arxiv_id"] for r in attn_rows] == ["2502.00001"]

    moe_rows = ctrl.preview_csv_papers(csv_file, query="Routing")
    assert [r["arxiv_id"] for r in moe_rows] == ["2502.00002"]

    # Selective ingest of only 2502.00001
    from ai_arch_kb.ingest.arxiv_fetcher import save_source_bundle

    report = ctrl.ingest_selected_csv_ids(
        csv_path=csv_file,
        selected_ids=["2502.00001"],
        fetcher=lambda aid: save_source_bundle(
            sources_dir=ctrl.config.sources_dir,
            permission_controller=ctrl.permissions,
            paper_id=aid,
            html=sample_html,
        ),
    )
    assert report.succeeded == ["2502.00001"]
    assert (ctrl.config.sources_dir / "2502.00001" / "paper.html").exists()
    assert not (ctrl.config.sources_dir / "2502.00002").exists()

    # Preview now marks 2502.00001 as already_imported
    refreshed = {r["arxiv_id"]: r for r in ctrl.preview_csv_papers(csv_file)}
    assert refreshed["2502.00001"]["already_imported"] is True
    assert refreshed["2502.00002"]["already_imported"] is False


def test_paper_format_warning_details_manual_fix_and_confirm(
    temp_runtime: Path,
    temp_external_store: Path,
    sample_html: str,
) -> None:
    cfg = SystemConfig(
        runtime_root=temp_runtime,
        external_store_root=temp_external_store,
        max_cpu_threads=4,
    )
    ctrl = DesktopController(cfg)
    ctrl.initialize_system()

    html_file = temp_runtime / "incoming.html"
    html_file.write_text(sample_html, encoding="utf-8")
    ctrl.ingest_local_html("2502.00001", html_file)

    # 1. Detailed warnings include exact anchor, excerpt, and fix hint
    details = ctrl.get_paper_warning_details("2502.00001")
    codes = {d["code"] for d in details}
    assert "BROKEN_FORMULA" in codes
    assert "EMPTY_SECTION" in codes
    broken = next(d for d in details if d["code"] == "BROKEN_FORMULA")
    assert broken["anchor_id"] == "sec-broken-math"
    assert "$a + b = c" in broken["excerpt"]
    assert "$" in broken["fix_hint"]

    # 2. Edit paper.md to fix the broken formula -> warning clears & chassis relocks
    bundle = ctrl.read_paper_bundle("2502.00001")
    fixed_md = str(bundle["markdown"]).replace(
        "$a + b = c without closing dollar.",
        "$a + b = c$ with closing dollar.",
    )
    remaining = ctrl.save_edited_paper_markdown("2502.00001", fixed_md)
    assert ctrl.get_status()["chassis_writable"] is False
    assert all(w["code"] != "BROKEN_FORMULA" for w in remaining)

    # 3. Human confirms remaining warnings (e.g. empty parent section / external fig ref)
    ctrl.mark_paper_format_reviewed("2502.00001", note="Checked against official HTML")
    card = ctrl.get_paper_card("2502.00001")
    assert card["needs_review"] is False
    assert card["format_reviewed"] is True
    assert card["format_status"] == "人工已确认"


def test_render_markdown_with_math_html_preserves_latex_delimiters() -> None:
    from ai_arch_kb.desktop.app import render_markdown_with_math_html

    md = (
        "Equation:\n\n"
        r"$$ \tau_{RC}\frac{dv(t)}{dt} = -v(t) + J(t) $$"
        "\n\n"
        "When the voltage reaches $V_{th}=1$,\n"
        "the neuron fires a spike,\n"
        r"and $\tau_{RC} < \tau_{ref}$."
    )
    rendered = render_markdown_with_math_html(md)
    assert r"$$ \tau_{RC}\frac{dv(t)}{dt} = -v(t) + J(t) $$" in rendered
    assert r"$\tau_{RC} &lt; \tau_{ref}$" in rendered
    assert r"$V_{th}=1$" in rendered
    assert "<em>" not in rendered
    # Soft line wraps inside a single paragraph must NOT become <br> tags
    assert "<br" not in rendered
