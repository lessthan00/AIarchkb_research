"""Cross-paper evidence comparison matrix builder & exporter for literature review."""

from __future__ import annotations

import os
import re
from datetime import UTC, datetime
from pathlib import Path

from ai_arch_kb.schemas import ClaimRecord


def _escape_md_cell(text: str) -> str:
    cleaned = " ".join(text.replace("\r\n", "\n").splitlines()).strip()
    return cleaned.replace("|", r"\|")


def build_evidence_matrix_markdown(
    claims: list[ClaimRecord],
    *,
    topic: str = "",
    anchor_excerpts: dict[tuple[str, str], str] | None = None,
    code_snapshot_paths: dict[str, list[str]] | None = None,
) -> str:
    """Build a structured cross-paper Markdown comparison matrix from checked ClaimRecords."""
    if not claims:
        raise ValueError("Cannot build evidence comparison matrix from an empty claims list.")

    excerpts = anchor_excerpts or {}
    snap_paths = code_snapshot_paths or {}
    unique_papers = sorted({c.paper_id for c in claims})
    title = topic.strip() or "跨论文证据对比矩阵"
    now_str = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

    lines: list[str] = [
        f"# 跨论文证据对比矩阵：{title}",
        "",
        f"- **生成时间**：{now_str}",
        f"- **涉及论文**：{len(unique_papers)} 篇（`{', '.join(unique_papers)}`）",
        f"- **高纯度证据条数**：{len(claims)} 条",
        "",
        "## 1. 结构化对比矩阵",
        "",
        "| 论文 ID | 优先级 | 类型 | 核心机理 | 量化结果 | 规模边界 | 原文锚点 | 本地代码快照 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for c in claims:
        snaps = snap_paths.get(c.paper_id, [])
        snap_cell = ", ".join(f"`{Path(p).name}`" for p in snaps) if snaps else "—"
        lines.append(
            "| "
            + " | ".join(
                [
                    _escape_md_cell(c.paper_id),
                    f"P{c.source_priority}",
                    _escape_md_cell(c.claim_type),
                    _escape_md_cell(c.mechanism),
                    _escape_md_cell(c.result),
                    _escape_md_cell(c.scale_boundary),
                    f"`#{_escape_md_cell(c.source_anchor)}`",
                    snap_cell,
                ]
            )
            + " |"
        )

    lines.extend(["", "## 2. 溯源锚点与本地代码快照路径", ""])
    for idx, c in enumerate(claims, start=1):
        lines.append(f"### {idx}. [{c.claim_id}] {c.paper_id} `#{c.source_anchor}`")
        lines.append(f"- **核心机理**：{c.mechanism}")
        lines.append(f"- **量化结果**：{c.result}")
        lines.append(f"- **规模边界**：{c.scale_boundary}")
        excerpt = excerpts.get((c.paper_id, c.source_anchor), "").strip()
        if excerpt:
            lines.append(f"- **原文锚点摘录**：> {excerpt}")
        snaps = snap_paths.get(c.paper_id, [])
        if snaps:
            lines.append("- **本地代码快照路径**：" + " ; ".join(f"`{p}`" for p in snaps))
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def save_evidence_matrix_report(
    markdown: str,
    reports_dir: Path,
    topic: str = "",
) -> Path:
    """Atomically save a Markdown evidence comparison matrix into runtime/reports/."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", topic.strip()).strip("_").lower()[:32] or "evidence"
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    target = reports_dir / f"matrix_{slug}_{stamp}.md"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(markdown, encoding="utf-8")
    os.replace(tmp, target)
    return target
