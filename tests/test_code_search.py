"""TDD tests for lightweight source code search over locked GitHub snapshots."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ai_arch_kb.cli import app as cli_app
from ai_arch_kb.config import SystemConfig
from ai_arch_kb.desktop.controller import DesktopController
from ai_arch_kb.workspace.code_search import (
    format_code_reference_markdown,
    search_code_snapshots,
)


def _seed_snapshot_repo(
    snapshots_dir: Path,
    repo_name: str,
    files: dict[str, str | bytes],
) -> Path:
    repo_dir = snapshots_dir / repo_name
    repo_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        fpath = repo_dir / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            fpath.write_bytes(content)
        else:
            fpath.write_text(content, encoding="utf-8")
    (repo_dir / "snapshot_meta.json").write_text(
        json.dumps(
            {
                "repo_name": repo_name,
                "repo_url": f"https://github.com/example/{repo_name}",
                "locked_commit_sha": "abc1234567890",
                "code_only": True,
                "kept_files": len(files),
                "pruned_files": 0,
                "total_size_kb": 1.2,
            }
        ),
        encoding="utf-8",
    )
    return repo_dir


def test_search_code_snapshots_keyword_class_and_def_modes(temp_runtime: Path) -> None:
    snaps = temp_runtime / "readonly_chassis" / "github_snapshots"
    _seed_snapshot_repo(
        snaps,
        "flash-attention",
        {
            "flash_attn/modules/mha.py": (
                "import torch\n"
                "\n"
                "class FlashMHA:\n"
                "    def __init__(self, dim: int) -> None:\n"
                "        self.dim = dim\n"
                "\n"
                "    async def forward_kv_cache(self, x):\n"
                "        return x * 2\n"
            ),
            "csrc/flash_attn.cu": (
                "// CUDA kernel\nstruct FlashKernelConfig {\n    int head_dim;\n};\n"
            ),
            # Binary/non-UTF8 file should be safely skipped without crashing
            "assets/corrupt.py": b"\xff\xfe\x00\x01FlashMHA\x80\x81",
        },
    )
    _seed_snapshot_repo(
        snaps,
        "deepseek-mla",
        {
            "model/mla.py": (
                "class MultiHeadLatentAttention:\n"
                "    def compress_kv_cache(self, kv):\n"
                "        return kv\n"
            ),
        },
    )

    # 1. Keyword search across all repos (case-insensitive, skips snapshot_meta.json)
    kw_hits = search_code_snapshots(snaps, query="kv_cache", mode="keyword", context_lines=1)
    assert len(kw_hits) == 2
    assert {(h.repo_name, h.rel_path, h.line_number) for h in kw_hits} == {
        ("deepseek-mla", "model/mla.py", 2),
        ("flash-attention", "flash_attn/modules/mha.py", 7),
    }
    # Snippet contains surrounding context lines with line numbers
    mha_hit = next(h for h in kw_hits if h.repo_name == "flash-attention")
    assert "7:" in mha_hit.snippet
    assert "return x * 2" in mha_hit.snippet

    # 2. Class definition search (matches Python class + CUDA struct)
    cls_hits = search_code_snapshots(snaps, query="flash", mode="class")
    assert [(h.repo_name, h.symbol_kind, h.symbol_name, h.line_number) for h in cls_hits] == [
        ("flash-attention", "class", "FlashKernelConfig", 2),
        ("flash-attention", "class", "FlashMHA", 3),
    ]

    # 3. Def search (matches sync and async def)
    def_hits = search_code_snapshots(snaps, query="kv_cache", mode="def")
    assert [(h.repo_name, h.symbol_kind, h.symbol_name) for h in def_hits] == [
        ("deepseek-mla", "def", "compress_kv_cache"),
        ("flash-attention", "def", "forward_kv_cache"),
    ]

    # 4. Combined symbol search scoped to a single repo with wildcard '*'
    sym_hits = search_code_snapshots(snaps, query="*", repo_name="deepseek-mla", mode="symbol")
    assert [(h.symbol_kind, h.symbol_name) for h in sym_hits] == [
        ("class", "MultiHeadLatentAttention"),
        ("def", "compress_kv_cache"),
    ]

    # 5. Extension filter + limit
    cu_hits = search_code_snapshots(snaps, query="flash", mode="class", extensions=(".cu",))
    assert len(cu_hits) == 1
    assert cu_hits[0].rel_path == "csrc/flash_attn.cu"

    limited = search_code_snapshots(snaps, query="kv_cache", limit=1)
    assert len(limited) == 1


def test_search_code_snapshots_negative_and_boundary_cases(temp_runtime: Path) -> None:
    snaps = temp_runtime / "readonly_chassis" / "github_snapshots"
    # Non-existent snapshots_dir -> empty list
    assert search_code_snapshots(snaps, query="anything") == []

    _seed_snapshot_repo(snaps, "repo_a", {"a.py": "def alpha():\n    return 1\n"})

    # Empty / whitespace query raises ValueError
    with pytest.raises(ValueError, match="empty"):
        search_code_snapshots(snaps, query="   ")

    # Path traversal in repo_name raises ValueError
    with pytest.raises(ValueError, match="Invalid repo_name"):
        search_code_snapshots(snaps, query="alpha", repo_name="../escape")

    # Unknown repo returns empty list
    assert search_code_snapshots(snaps, query="alpha", repo_name="no_such_repo") == []

    # snapshot_meta.json should never be returned as a code hit
    assert search_code_snapshots(snaps, query="abc1234567890") == []


def test_controller_code_search_and_append_reference_to_plan(
    temp_runtime: Path,
    temp_external_store: Path,
) -> None:
    cfg = SystemConfig(
        runtime_root=temp_runtime,
        external_store_root=temp_external_store,
        max_cpu_threads=4,
    )
    ctrl = DesktopController(cfg)
    ctrl.initialize_system()

    _seed_snapshot_repo(
        cfg.github_snapshots_dir,
        "mini-mla",
        {
            "src/mla.py": (
                "class LatentAttention:\n    def forward(self, q, k, v):\n        return q\n"
            )
        },
    )
    exp_dir = ctrl.create_experiment("exp_code_ref")

    hits = ctrl.search_code_snapshots(query="LatentAttention", mode="class")
    assert len(hits) == 1
    md_ref = format_code_reference_markdown(hits[0])
    assert "mini-mla" in md_ref
    assert "src/mla.py" in md_ref
    assert "L1" in md_ref

    plan_path = ctrl.append_code_reference_to_plan("exp_code_ref", hits[0])
    assert plan_path == exp_dir / "PLAN.md"
    plan_text = plan_path.read_text(encoding="utf-8")
    assert "## 代码对照引用" in plan_text
    assert "mini-mla/src/mla.py#L1" in plan_text
    assert "class LatentAttention:" in plan_text

    # Appending to a nonexistent experiment must fail explicitly
    with pytest.raises(FileNotFoundError):
        ctrl.append_code_reference_to_plan("exp_missing", hits[0])


def test_cli_search_code_command(
    temp_runtime: Path,
    temp_external_store: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AI_ARCH_KB_ROOT", str(temp_runtime))
    monkeypatch.setenv("AI_ARCH_KB_EXTERNAL_STORE", str(temp_external_store))

    _seed_snapshot_repo(
        temp_runtime / "readonly_chassis" / "github_snapshots",
        "toy-rope",
        {"rope.py": "def apply_rotary_emb(x, cos, sin):\n    return x\n"},
    )
    runner = CliRunner()
    res = runner.invoke(cli_app, ["search-code", "apply_rotary_emb", "--mode", "def"])
    assert res.exit_code == 0, res.output
    assert "toy-rope" in res.output
    assert "rope.py" in res.output
    assert "apply_rotary_emb" in res.output
