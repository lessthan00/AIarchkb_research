"""Shared pytest fixtures for ai-arch-kb verification suite."""

from __future__ import annotations

import contextlib
import os
import stat
from collections.abc import Iterator
from pathlib import Path

import pytest

SAMPLE_PAPER_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>FlashMLA: Efficient Multi-Head Latent Attention</title>
  <style>.nav { display: none; }</style>
</head>
<body>
  <header class="site-header"><nav>arXiv Home | Help</nav></header>
  <main>
    <article>
      <section id="sec-intro">
        <h1>1 Introduction</h1>
        <p>Multi-Head Latent Attention (MLA) compresses KV cache by 93.3% vs standard MHA.</p>
      </section>
      <section id="sec-method">
        <h2>2 Architecture and Compression</h2>
        <p>We project hidden states into a low-rank latent vector of dimension d_c = 512.</p>
        <math id="eq-1" alttext="c_t^{KV} = W^{DKV} h_t">
          <mrow><msub><mi>c</mi><mi>t</mi></msub><mo>=</mo><mi>W</mi><msub><mi>h</mi><mi>t</mi></msub></mrow>
        </math>
        <figure id="fig-1">
          <img src="arch.png" alt="MLA Architecture" />
          <figcaption>Figure 1: MLA reduces KV cache by 93.3% at 128K context.</figcaption>
        </figure>
      </section>
      <section id="sec-results">
        <h2>3 Experimental Results</h2>
        <p>On a 7B parameter model trained on 2T tokens, MLA achieves 1.8x decoding throughput.</p>
        <p>See Figure 1 for the memory curve and Figure 9 for missing reference test.</p>
      </section>
      <section id="sec-empty">
        <h3>3.1 Empty Subsection</h3>
      </section>
      <section id="sec-broken-math">
        <h3>3.2 Broken Formula</h3>
        <p>Unclosed inline math: $a + b = c without closing dollar.</p>
      </section>
    </article>
  </main>
  <footer>Copyright arXiv 2025</footer>
</body>
</html>
"""


@pytest.fixture
def sample_html() -> str:
    return SAMPLE_PAPER_HTML


@pytest.fixture
def temp_runtime(tmp_path: Path) -> Iterator[Path]:
    runtime = tmp_path / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    yield runtime
    # Restore write bit on test temp files so Windows pytest tmpdir rotation never hits WinError 5
    for root, _dirs, files in os.walk(runtime):
        for name in files:
            fpath = Path(root) / name
            if not fpath.is_symlink():
                with contextlib.suppress(OSError):
                    os.chmod(fpath, fpath.stat().st_mode | stat.S_IWRITE)


@pytest.fixture
def temp_external_store(tmp_path: Path) -> Path:
    ext = tmp_path / "external_store"
    ext.mkdir(parents=True, exist_ok=True)
    return ext
