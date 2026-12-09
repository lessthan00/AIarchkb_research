"""HTML paper parser: boilerplate stripping, anchor indexing, Markdown export, anomaly detection."""

from __future__ import annotations

import re

from bs4 import BeautifulSoup, Tag

from ai_arch_kb.schemas import Anchor, AnomalyWarning, ParsedPaper

_FIGURE_REF_RE = re.compile(r"\b(?:Figure|Fig\.)\s*(\d+)\b", re.IGNORECASE)
_INLINE_DOLLAR_RE = re.compile(r"(?<!\\)\$")


def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _has_unbalanced_inline_math(text: str) -> bool:
    # Strip escaped \$ and display $$ first, then count remaining single $.
    without_display = text.replace("$$", "")
    dollars = _INLINE_DOLLAR_RE.findall(without_display)
    return len(dollars) % 2 == 1


def parse_paper_html(html: str, paper_id: str) -> ParsedPaper:
    """Parse paper HTML into clean Markdown, machine-readable anchors, and anomaly warnings."""
    soup = BeautifulSoup(html, "lxml")

    title_tag = soup.find("title")
    title = _clean_whitespace(title_tag.get_text(" ", strip=True)) if title_tag else paper_id

    # Strip boilerplate navigation, headers, footers, scripts, and styles
    for tag_name in ("script", "style", "nav", "header", "footer", "aside"):
        for node in soup.find_all(tag_name):
            node.decompose()

    root = soup.find("article") or soup.find("main") or soup.body or soup

    anchors: list[Anchor] = []
    warnings: list[AnomalyWarning] = []
    md_lines: list[str] = [f"# {title}", ""]

    seen_ids: set[str] = set()
    defined_figure_nums: set[str] = set()

    def _unique_id(preferred: str, prefix: str, idx: int) -> str:
        candidate = preferred.strip() if preferred.strip() else f"{prefix}-{idx}"
        while candidate in seen_ids:
            idx += 1
            candidate = f"{prefix}-{idx}"
        seen_ids.add(candidate)
        return candidate

    sections = root.find_all("section") if isinstance(root, Tag) else []
    if not sections and isinstance(root, Tag):
        sections = [root]

    eq_idx = 0
    fig_idx = 0

    for sec_idx, sec in enumerate(sections, start=1):
        sec_id = _unique_id(str(sec.get("id", "")), "sec", sec_idx)
        heading = sec.find(["h1", "h2", "h3", "h4"])
        heading_text = _clean_whitespace(heading.get_text(" ", strip=True)) if heading else sec_id
        heading_level = int(heading.name[1]) if heading and len(heading.name) == 2 else 2

        # Gather body text excluding the heading itself
        body_paragraphs = [
            _clean_whitespace(p.get_text(" ", strip=True))
            for p in sec.find_all("p", recursive=False)
            if _clean_whitespace(p.get_text(" ", strip=True))
        ]
        sec_full_text = _clean_whitespace(sec.get_text(" ", strip=True))
        non_heading_text = sec_full_text.replace(heading_text, "", 1).strip()

        anchors.append(
            Anchor(
                anchor_id=sec_id,
                kind="section",
                title=heading_text,
                text=non_heading_text or heading_text,
                level=heading_level,
            )
        )

        md_lines.append(f"{'#' * max(1, min(heading_level, 4))} {heading_text} {{#{sec_id}}}")
        md_lines.append("")

        if not non_heading_text:
            warnings.append(
                AnomalyWarning(
                    code="EMPTY_SECTION",
                    anchor_id=sec_id,
                    message=f"Section '{heading_text}' ({sec_id}) has no body content.",
                )
            )

        for p_text in body_paragraphs:
            md_lines.append(p_text)
            md_lines.append("")
            if _has_unbalanced_inline_math(p_text):
                warnings.append(
                    AnomalyWarning(
                        code="BROKEN_FORMULA",
                        anchor_id=sec_id,
                        message=f"Unbalanced inline LaTeX delimiter '$' in section {sec_id}.",
                    )
                )

        # Extract MathML / LaTeX formulas
        for math_node in sec.find_all("math"):
            eq_idx += 1
            eq_id = _unique_id(str(math_node.get("id", "")), "eq", eq_idx)
            alttext = str(math_node.get("alttext", "")).strip()
            eq_text = alttext or _clean_whitespace(math_node.get_text(" ", strip=True))
            anchors.append(
                Anchor(
                    anchor_id=eq_id,
                    kind="formula",
                    title=eq_id,
                    text=eq_text,
                )
            )
            md_lines.append(f"$$ {eq_text} $$  <!-- #{eq_id} -->")
            md_lines.append("")

        # Extract figures and captions
        for fig_node in sec.find_all("figure"):
            fig_idx += 1
            fig_id = _unique_id(str(fig_node.get("id", "")), "fig", fig_idx)
            caption_node = fig_node.find("figcaption")
            caption_text = (
                _clean_whitespace(caption_node.get_text(" ", strip=True))
                if caption_node
                else _clean_whitespace(fig_node.get_text(" ", strip=True))
            )
            for m in _FIGURE_REF_RE.finditer(caption_text):
                defined_figure_nums.add(m.group(1))
            num_match = re.search(r"(\d+)", fig_id)
            if num_match:
                defined_figure_nums.add(num_match.group(1))
            anchors.append(
                Anchor(
                    anchor_id=fig_id,
                    kind="figure",
                    title=fig_id,
                    text=caption_text,
                )
            )
            md_lines.append(f"> [{fig_id}] {caption_text}")
            md_lines.append("")

    # Check figure references across all text against defined figures
    full_markdown = "\n".join(md_lines).strip() + "\n"
    for m in _FIGURE_REF_RE.finditer(full_markdown):
        ref_num = m.group(1)
        if ref_num not in defined_figure_nums:
            warnings.append(
                AnomalyWarning(
                    code="MISSING_FIGURE_REF",
                    anchor_id=f"fig-{ref_num}",
                    message=(
                        f"Referenced Figure {ref_num} not found among extracted <figure> nodes."
                    ),
                )
            )

    return ParsedPaper(
        paper_id=paper_id,
        title=title,
        markdown=full_markdown,
        anchors=anchors,
        warnings=warnings,
    )
