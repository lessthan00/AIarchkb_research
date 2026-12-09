"""Tests for CSV batch arXiv ingestion, ar5iv fallback, and curated catalog integrity."""

from __future__ import annotations

import re
from pathlib import Path

from ai_arch_kb.ingest.arxiv_fetcher import (
    BatchIngestReport,
    ingest_arxiv_csv,
    load_arxiv_csv,
)
from ai_arch_kb.permissions import PermissionController
from ai_arch_kb.schemas import ParsedPaper

_ARXIV_ID_RE = re.compile(r"^\d{4}\.\d{4,5}(?:v\d+)?$")


def test_load_arxiv_csv_handles_bom_dedup_and_filters(tmp_path: Path) -> None:
    csv_file = tmp_path / "papers.csv"
    csv_file.write_text(
        "\ufeffarxiv_id,title,year,category,tags,github_url,priority,notes\n"
        "1706.03762,Attention Is All You Need,2017,Attention,transformer,,1,Foundational\n"
        "1706.03762,Duplicate Entry,2017,Attention,transformer,,1,Duplicate\n"
        "2405.04434,DeepSeek-V2,2024,Attention,mla;moe,https://github.com/deepseek-ai/DeepSeek-V2,1,MLA\n"
        "2312.00752,Mamba,2023,SSM,ssm;selective,https://github.com/state-spaces/mamba,1,SSM\n",
        encoding="utf-8",
    )

    all_rows = load_arxiv_csv(csv_file)
    assert len(all_rows) == 3  # deduplicated by arxiv_id
    assert all_rows[0].arxiv_id == "1706.03762"

    filtered = load_arxiv_csv(csv_file, category="Attention")
    assert [r.arxiv_id for r in filtered] == ["1706.03762", "2405.04434"]

    limited = load_arxiv_csv(csv_file, limit=2)
    assert len(limited) == 2


def test_ingest_arxiv_csv_skips_cached_and_isolates_failures(
    temp_runtime: Path,
    sample_html: str,
) -> None:
    chassis = temp_runtime / "readonly_chassis"
    sources_dir = chassis / "sources"
    controller = PermissionController(chassis)
    controller.lock()

    # Pre-seed one cached paper
    with controller.writable_scope("seed cache"):
        cached_dir = sources_dir / "1706.03762"
        cached_dir.mkdir(parents=True, exist_ok=True)
        (cached_dir / "paper.html").write_text(sample_html, encoding="utf-8")

    csv_file = temp_runtime / "batch.csv"
    csv_file.write_text(
        "arxiv_id,title,year,category,tags,github_url,priority,notes\n"
        "1706.03762,Transformer,2017,Attention,transformer,,1,Cached\n"
        "2405.04434,DeepSeek-V2,2024,Attention,mla,,1,Will succeed\n"
        "9999.99999,Broken Paper,2025,Other,test,,2,Will fail\n",
        encoding="utf-8",
    )

    fetched_ids: list[str] = []

    def fake_fetcher(arxiv_id: str) -> tuple[Path, ParsedPaper]:
        fetched_ids.append(arxiv_id)
        if arxiv_id == "9999.99999":
            raise RuntimeError("404 Not Found")
        return sources_dir / arxiv_id, ParsedPaper(
            paper_id=arxiv_id,
            title="Mock",
            markdown="# Mock\n",
            anchors=[],
        )

    report: BatchIngestReport = ingest_arxiv_csv(
        csv_path=csv_file,
        sources_dir=sources_dir,
        permission_controller=controller,
        fetcher=fake_fetcher,
        delay_seconds=0.0,
    )

    assert report.total_rows == 3
    assert report.skipped_cached == ["1706.03762"]
    assert report.succeeded == ["2405.04434"]
    assert "9999.99999" in report.failed
    assert fetched_ids == ["2405.04434", "9999.99999"]


def test_curated_catalog_csv_is_valid_and_rich() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    catalog_path = repo_root / "catalogs" / "ai_architecture_papers.csv"
    assert catalog_path.exists(), "Curated catalog CSV must exist"

    rows = load_arxiv_csv(catalog_path)
    assert len(rows) >= 200, f"Expected at least 200 curated landmark papers, got {len(rows)}"
    categories = {r.category for r in rows}
    assert len(categories) >= 10, f"Expected at least 10 categories, got {len(categories)}"

    seen: set[str] = set()
    for row in rows:
        assert _ARXIV_ID_RE.match(row.arxiv_id), f"Invalid arXiv ID format: {row.arxiv_id}"
        assert row.arxiv_id not in seen, f"Duplicate arXiv ID in catalog: {row.arxiv_id}"
        seen.add(row.arxiv_id)
        assert row.title.strip()
        assert row.category.strip()
        assert 1 <= row.priority <= 5
