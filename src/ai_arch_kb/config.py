"""Configuration, external storage paths, and CPU/model-tier guardrails."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_dotenv_file(env_path: Path | None = None) -> bool:
    """Load key=value pairs from .env into os.environ without overwriting existing vars."""
    target = env_path or (Path.cwd() / ".env")
    if not target.exists() or not target.is_file():
        return False
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
    return True


@dataclass(frozen=True)
class ModelTierConfig:
    tier1_model: str = "deepseek-chat"
    tier1_base_url: str = "https://api.deepseek.com/v1"
    tier2_model: str = "deepseek-chat"
    tier2_base_url: str = "https://api.deepseek.com/v1"
    tier3_model: str = "deepseek-reasoner"
    tier3_base_url: str = "https://api.deepseek.com/v1"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536


@dataclass(frozen=True)
class SystemConfig:
    runtime_root: Path
    external_store_root: Path
    max_cpu_threads: int = 4
    single_call_budget_usd: float = 0.25
    daily_budget_usd: float = 2.00
    max_fix_loops: int = 3
    max_retrieval_hops: int = 2
    models: ModelTierConfig = ModelTierConfig()

    @property
    def readonly_chassis(self) -> Path:
        return self.runtime_root / "readonly_chassis"

    @property
    def sources_dir(self) -> Path:
        return self.readonly_chassis / "sources"

    @property
    def github_snapshots_dir(self) -> Path:
        return self.readonly_chassis / "github_snapshots"

    @property
    def lancedb_dir(self) -> Path:
        return self.readonly_chassis / "lancedb"

    @property
    def staging_dir(self) -> Path:
        return self.runtime_root / "staging"

    @property
    def review_queue_path(self) -> Path:
        return self.staging_dir / "review_queue.json"

    @property
    def workspace_root(self) -> Path:
        return self.runtime_root / "workspace"

    @property
    def ledger_dir(self) -> Path:
        return self.runtime_root / "ledger"

    @property
    def embedding_cache_path(self) -> Path:
        return self.external_store_root / "embedding_cache.json"

    @classmethod
    def from_env(cls) -> SystemConfig:
        load_dotenv_file()
        default_base = Path.home() / ".local" / "share" / "ai-arch-kb"
        runtime_root = Path(os.environ.get("AI_ARCH_KB_ROOT", str(default_base / "runtime")))
        ext_root = Path(
            os.environ.get(
                "AI_ARCH_KB_EXTERNAL_STORE",
                str(Path(os.environ.get("DATA_ROOT", str(default_base / "external_store"))).parent),
            )
        )
        return cls(
            runtime_root=runtime_root,
            external_store_root=ext_root,
            max_cpu_threads=int(os.environ.get("OMP_NUM_THREADS", "4")),
            single_call_budget_usd=float(os.environ.get("SINGLE_CALL_BUDGET_USD", "0.25")),
            daily_budget_usd=float(os.environ.get("DAILY_BUDGET_USD", "2.00")),
            max_fix_loops=int(os.environ.get("MAX_FIX_LOOPS", "3")),
            max_retrieval_hops=int(os.environ.get("MAX_RETRIEVAL_HOPS", "2")),
            models=ModelTierConfig(
                tier1_model=os.environ.get("TIER1_MODEL", "deepseek-chat"),
                tier1_base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
                tier2_model=os.environ.get("TIER2_MODEL", "deepseek-chat"),
                tier2_base_url=os.environ.get("TIER2_BASE_URL", "https://api.deepseek.com/v1"),
                tier3_model=os.environ.get("TIER3_MODEL", "deepseek-reasoner"),
                tier3_base_url=os.environ.get("TIER3_BASE_URL", "https://api.deepseek.com/v1"),
                embedding_model=os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small"),
                embedding_dimensions=int(os.environ.get("EMBEDDING_DIMENSIONS", "1536")),
            ),
        )


def apply_cpu_thread_guardrails(max_threads: int = 4) -> None:
    """Enforce single-machine CPU thread limits and UTF-8 encoding."""
    os.environ["PYTHONUTF8"] = "1"
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = str(max_threads)
