"""Shared UI helpers, offline KaTeX renderer, and cross-tab sync context for the desktop app."""

from __future__ import annotations

import html as html_lib
import os
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import markdown2
from nicegui import ui

from ai_arch_kb.desktop.controller import DesktopController

_DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"(?<!\\)\$(?!\$)(.+?)(?<!\\)\$")

_KATEX_FILES: tuple[str, ...] = (
    "katex.min.css",
    "katex.min.js",
    "contrib/auto-render.min.js",
)
_KATEX_CDN_BASES: tuple[str, ...] = (
    "https://registry.npmmirror.com/katex/0.16.11/files/dist",
    "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist",
    "https://unpkg.com/katex@0.16.11/dist",
)


def ensure_local_katex(katex_dir: Path) -> bool:
    """Download and cache minimal KaTeX CSS/JS locally so math renders offline & instantly."""
    if all((katex_dir / rel).exists() for rel in _KATEX_FILES):
        return True
    katex_dir.mkdir(parents=True, exist_ok=True)
    for base in _KATEX_CDN_BASES:
        try:
            for rel in _KATEX_FILES:
                dest = katex_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                resp = httpx.get(f"{base}/{rel}", timeout=10.0, follow_redirects=True)
                resp.raise_for_status()
                dest.write_bytes(resp.content)
            css_text = (katex_dir / "katex.min.css").read_text(encoding="utf-8")
            font_names = sorted(set(re.findall(r"fonts/(KaTeX_[^)'\"]+\.woff2)", css_text)))
            fonts_dir = katex_dir / "fonts"
            fonts_dir.mkdir(parents=True, exist_ok=True)
            for fname in font_names:
                fdest = fonts_dir / fname
                if not fdest.exists():
                    fresp = httpx.get(f"{base}/fonts/{fname}", timeout=10.0, follow_redirects=True)
                    if fresp.status_code == 200:
                        fdest.write_bytes(fresp.content)
            return True
        except Exception:
            continue
    return False


def build_katex_head_html(local_prefix: str | None) -> str:
    base = local_prefix.rstrip("/") if local_prefix else _KATEX_CDN_BASES[0]
    return f"""
<link rel="stylesheet" href="{base}/katex.min.css">
<script src="{base}/katex.min.js"></script>
<script src="{base}/contrib/auto-render.min.js"></script>
<style>
  body, .q-card, .kb-selectable, .kb-selectable * {{
    user-select: text !important;
    -webkit-user-select: text !important;
  }}
  .kb-nav-btn {{ justify-content: flex-start; border-radius: 8px; padding: 8px 12px; }}
  .kb-kpi-card {{
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(51, 65, 85, 0.75);
    border-radius: 10px;
  }}
  .kb-math-view {{ line-height: 1.75; font-size: 0.94rem; }}
  .kb-math-view h1 {{ font-size: 1.35rem; font-weight: 700; margin: 0.8rem 0 0.4rem; }}
  .kb-math-view h2 {{ font-size: 1.15rem; font-weight: 600; margin: 0.7rem 0 0.3rem; }}
  .kb-math-view h3 {{ font-size: 1.02rem; font-weight: 600; margin: 0.5rem 0 0.2rem; }}
  .kb-math-view p {{ margin: 0.45rem 0; }}
  .kb-math-view table {{ border-collapse: collapse; margin: 0.5rem 0; width: 100%; }}
  .kb-math-view th, .kb-math-view td {{ border: 1px solid #334155; padding: 0.35rem 0.5rem; }}
  .kb-math-view code {{ background: #1e293b; padding: 0.1rem 0.3rem; border-radius: 0.25rem; }}
  .kb-math-view img {{
    max-width: 100%;
    height: auto;
    background: #ffffff;
    padding: 8px;
    border-radius: 6px;
    margin: 0.6rem 0;
    display: block;
  }}
</style>
<script>
window.kbRenderMath = function() {{
  if (typeof renderMathInElement !== 'function') {{
    setTimeout(window.kbRenderMath, 150);
    return;
  }}
  document.querySelectorAll('.kb-math-target').forEach(function(el) {{
    var raw = el.innerHTML || '';
    if (el.dataset.kbMathSig === String(raw.length) && el.dataset.kbMathDone === '1') return;
    if (el.dataset.kbMathRendering === '1') return;
    el.dataset.kbMathRendering = '1';
    try {{
      renderMathInElement(el, {{
        delimiters: [
          {{left: '$$', right: '$$', display: true}},
          {{left: '$', right: '$', display: false}},
          {{left: '\\\\(', right: '\\\\)', display: false}},
          {{left: '\\\\[', right: '\\\\]', display: true}}
        ],
        throwOnError: false,
        strict: false
      }});
      el.dataset.kbMathSig = String((el.innerHTML || '').length);
      el.dataset.kbMathDone = '1';
    }} finally {{
      el.dataset.kbMathRendering = '0';
    }}
  }});
}};
document.addEventListener('DOMContentLoaded', function() {{
  window.kbRenderMath();
  var observer = new MutationObserver(function() {{
    clearTimeout(window._kbMathTimer);
    window._kbMathTimer = setTimeout(window.kbRenderMath, 80);
  }});
  observer.observe(document.body, {{ childList: true, subtree: true }});
}});
</script>
"""


def render_markdown_with_math_html(md_text: str) -> str:
    """Convert Markdown to HTML while protecting $$...$$ and $...$ LaTeX from markdown2."""
    placeholders: dict[str, str] = {}

    def _stash_display(match: re.Match[str]) -> str:
        key = f"KBRENDERMATH{len(placeholders)}END"
        escaped = html_lib.escape(match.group(1), quote=False)
        placeholders[key] = f"$${escaped}$$"
        return key

    def _stash_inline(match: re.Match[str]) -> str:
        key = f"KBRENDERMATH{len(placeholders)}END"
        escaped = html_lib.escape(match.group(1), quote=False)
        placeholders[key] = f"${escaped}$"
        return key

    protected = _DISPLAY_MATH_RE.sub(_stash_display, md_text)
    protected = _INLINE_MATH_RE.sub(_stash_inline, protected)
    rendered = str(
        markdown2.markdown(
            protected,
            extras=["fenced-code-blocks", "tables"],
        )
    )
    for key, val in placeholders.items():
        rendered = rendered.replace(key, val)
    return rendered


def open_local_path(path: Path | str) -> None:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    if hasattr(os, "startfile"):
        os.startfile(str(target))


def copy_to_clipboard(text: str, notify_msg: str = "已复制到剪贴板") -> None:
    ui.clipboard.write(text)
    ui.notify(notify_msg, type="positive")


async def run_with_button_loading(
    button: Any,
    coro_fn: Callable[[], Awaitable[None]],
) -> None:
    """Disable a NiceGUI button with Quasar loading spinner while an async action runs."""
    button.props("loading")
    button.disable()
    try:
        await coro_fn()
    finally:
        button.props(remove="loading")
        button.enable()


@dataclass
class UIContext:
    """Cross-tab state & refresh hook registry for the modular desktop UI."""

    controller: DesktopController
    refresh_hooks: dict[str, list[Callable[[], None]]] = field(default_factory=dict)
    navigate_fn: Callable[[str], None] | None = None

    def on(self, topic: str, callback: Callable[[], None]) -> None:
        self.refresh_hooks.setdefault(topic, []).append(callback)

    def emit(self, *topics: str) -> None:
        for topic in topics:
            for cb in self.refresh_hooks.get(topic, ()):
                try:
                    cb()
                except Exception:
                    continue

    def navigate(self, tab_key: str) -> None:
        if self.navigate_fn is not None:
            self.navigate_fn(tab_key)
