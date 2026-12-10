"""HTML paper parser powered by BeautifulSoup + lxml + markdownify, with anchor & anomaly checks."""

from __future__ import annotations

import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup, NavigableString, Tag
from markdownify import markdownify as html_to_markdown

from ai_arch_kb.schemas import Anchor, AnomalyWarning, ParsedPaper

_FIGURE_REF_RE = re.compile(r"\b(?:Figure|Fig\.)\s*(\d+)\b", re.IGNORECASE)
_INLINE_DOLLAR_RE = re.compile(r"(?<!\\)\$")
_ARXIV_LIKE_RE = re.compile(r"^\d{4}\.\d{4,5}(?:v\d+)?$")


def _resolve_media_url(raw_src: str, paper_id: str, base_url: str) -> str:
    src = raw_src.strip()
    if not src or src.startswith(("http://", "https://", "data:")):
        return src
    effective_base = base_url.strip()
    if not effective_base and _ARXIV_LIKE_RE.match(paper_id.strip()):
        effective_base = f"https://arxiv.org/html/{paper_id.strip()}"
    if not effective_base:
        return src
    if src.startswith("/") or src.startswith(paper_id.strip()):
        return urljoin(effective_base.rstrip("/"), src)
    return urljoin(effective_base.rstrip("/") + "/", src)


def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _has_unbalanced_inline_math(text: str) -> bool:
    without_display = text.replace("$$", "")
    dollars = _INLINE_DOLLAR_RE.findall(without_display)
    return len(dollars) % 2 == 1


def parse_paper_html(html: str, paper_id: str, base_url: str = "") -> ParsedPaper:
    """Parse paper HTML into Markdown (via markdownify), anchor index, and anomaly warnings."""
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
    math_placeholders: dict[str, str] = {}

    def _is_display_math(math_node: Tag) -> bool:
        display_attr = str(math_node.get("display", "")).lower()
        if display_attr == "block":
            return True
        for parent in math_node.parents:
            if not isinstance(parent, Tag):
                continue
            cls_attr = parent.get("class")
            classes = " ".join(cls_attr) if isinstance(cls_attr, list) else str(cls_attr or "")
            if "ltx_equation" in classes or "ltx_eqn_table" in classes:
                return True
        return False

    for sec_idx, sec in enumerate(sections, start=1):
        sec_id = _unique_id(str(sec.get("id", "")), "sec", sec_idx)
        heading = sec.find(["h1", "h2", "h3", "h4"])
        heading_text = _clean_whitespace(heading.get_text(" ", strip=True)) if heading else sec_id
        heading_level = int(heading.name[1]) if heading and len(heading.name) == 2 else 2

        # Unwrap LaTeXML equation tables (<table class="ltx_equation ...">) into clean
        # display math blocks so markdownify never emits broken empty "| | | |" tables.
        for eq_table in list(sec.find_all("table")):
            tbl_cls = eq_table.get("class")
            tbl_classes = " ".join(tbl_cls) if isinstance(tbl_cls, list) else str(tbl_cls or "")
            if "ltx_equation" not in tbl_classes and "ltx_eqn_table" not in tbl_classes:
                continue
            row_blocks: list[str] = []
            eq_rows = eq_table.find_all("tr") or [eq_table]
            for row in eq_rows:
                row_maths = list(row.find_all("math"))
                if not row_maths:
                    continue
                parts: list[str] = []
                for m_node in row_maths:
                    eq_idx += 1
                    eq_id = _unique_id(str(m_node.get("id", "")), "eq", eq_idx)
                    alttext = str(m_node.get("alttext", "")).strip()
                    eq_text = alttext or _clean_whitespace(m_node.get_text(" ", strip=True))
                    anchors.append(
                        Anchor(anchor_id=eq_id, kind="formula", title=eq_id, text=eq_text)
                    )
                    if eq_text:
                        parts.append(eq_text)
                if not parts:
                    continue
                combined = " ".join(parts)
                tag_node = row.find(class_=re.compile(r"ltx_tag_equation"))
                if tag_node is not None:
                    tag_txt = _clean_whitespace(tag_node.get_text(" ", strip=True)).strip("()")
                    if tag_txt:
                        combined = f"{combined} \\tag{{{tag_txt}}}"
                tok = f"KBMATHTOKEN{eq_idx}END"
                math_placeholders[tok] = f"\n\n$$ {combined} $$\n\n"
                row_blocks.append(tok)
            if row_blocks:
                eq_table.replace_with(NavigableString("\n\n" + "\n\n".join(row_blocks) + "\n\n"))

        # Replace remaining <math> nodes FIRST with placeholders so:
        # 1) anchors.json gets clean LaTeX instead of split vertical MathML chars
        # 2) markdownify never escapes underscores '_' inside LaTeX into '\_'
        for math_node in list(sec.find_all("math")):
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
            token = f"KBMATHTOKEN{eq_idx}END"
            if _is_display_math(math_node):
                math_placeholders[token] = f"\n\n$$ {eq_text} $$\n\n"
                math_node.replace_with(NavigableString(f" {token} "))
            else:
                math_placeholders[token] = f"${eq_text}$"
                math_node.replace_with(NavigableString(token))

        def _restore_tokens(raw_text: str) -> str:
            out = raw_text
            for tok, latex in math_placeholders.items():
                if tok in out:
                    out = out.replace(tok, latex.strip())
            return out

        sec_full_text = _restore_tokens(_clean_whitespace(sec.get_text(" ", strip=True)))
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

        if not non_heading_text:
            warnings.append(
                AnomalyWarning(
                    code="EMPTY_SECTION",
                    anchor_id=sec_id,
                    message=f"Section '{heading_text}' ({sec_id}) has no body content.",
                )
            )

        for p_node in sec.find_all("p", recursive=False):
            p_text = _restore_tokens(_clean_whitespace(p_node.get_text(" ", strip=True)))
            if p_text and _has_unbalanced_inline_math(p_text):
                warnings.append(
                    AnomalyWarning(
                        code="BROKEN_FORMULA",
                        anchor_id=sec_id,
                        message=f"Unbalanced inline LaTeX delimiter '$' in section {sec_id}.",
                    )
                )

        for fig_node in sec.find_all("figure"):
            fig_idx += 1
            fig_id = _unique_id(str(fig_node.get("id", "")), "fig", fig_idx)
            caption_node = fig_node.find("figcaption")
            caption_text = (
                _restore_tokens(_clean_whitespace(caption_node.get_text(" ", strip=True)))
                if caption_node
                else _restore_tokens(_clean_whitespace(fig_node.get_text(" ", strip=True)))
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

    # Rewrite relative <img> URLs and convert <object type="image/..."> (e.g. arXiv SVG figures)
    # into standard <img> tags so markdownify preserves them as renderable Markdown images.
    if isinstance(root, Tag):
        for img_node in root.find_all("img"):
            raw_src = str(img_node.get("src", "") or "")
            if raw_src:
                img_node["src"] = _resolve_media_url(raw_src, paper_id, base_url)
        for obj_node in list(root.find_all("object")):
            obj_data = str(obj_node.get("data", "") or "")
            obj_type = str(obj_node.get("type", "") or "").lower()
            if obj_data and (
                obj_type.startswith("image/")
                or obj_data.lower().endswith((".svg", ".png", ".jpg", ".jpeg", ".webp"))
            ):
                resolved = _resolve_media_url(obj_data, paper_id, base_url)
                new_img = soup.new_tag("img", src=resolved, alt=obj_data.split("/")[-1])
                obj_node.replace_with(new_img)

    # Convert cleaned HTML body to Markdown using mature `markdownify` wheel
    raw_md = html_to_markdown(str(root), heading_style="ATX")
    for tok, latex in math_placeholders.items():
        raw_md = raw_md.replace(tok, latex)
    cleaned_md = re.sub(r"\n{3,}", "\n\n", raw_md).strip()
    full_markdown = f"# {title}\n\n{cleaned_md}\n"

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
