"""Configuration, external storage paths, and CPU/model-tier guardrails."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values, load_dotenv, set_key

API_SETTING_KEYS: tuple[str, ...] = (
    "DEEPSEEK_API_KEY",
    "DEEPSEEK_BASE_URL",
    "TIER1_MODEL",
    "EXTRACT_API_KEY",
    "EXTRACT_BASE_URL",
    "EXTRACT_MODEL",
    "TRANSLATE_API_KEY",
    "TRANSLATE_BASE_URL",
    "TRANSLATE_MODEL",
    "REVIEW_API_KEY",
    "REVIEW_BASE_URL",
    "REVIEW_MODEL",
    "DISCOVER_API_KEY",
    "DISCOVER_BASE_URL",
    "DISCOVER_MODEL",
    "MULTIHOP_API_KEY",
    "MULTIHOP_BASE_URL",
    "MULTIHOP_MODEL",
    "TIER3_API_KEY",
    "TIER3_BASE_URL",
    "TIER3_MODEL",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "EMBEDDING_MODEL",
    "SINGLE_CALL_BUDGET_USD",
    "DAILY_BUDGET_USD",
)

LLM_ROLE_PREFIXES: dict[str, str] = {
    "extract": "EXTRACT",
    "translate": "TRANSLATE",
    "review": "REVIEW",
    "discover": "DISCOVER",
    "multihop": "MULTIHOP",
    "tier3": "TIER3",
}


@dataclass(frozen=True)
class ResolvedEndpoint:
    api_key: str
    base_url: str
    model: str


def default_env_path() -> Path:
    """Resolve the repository-root .env file (or cwd/.env fallback)."""
    repo_env = Path(__file__).resolve().parents[2] / ".env"
    if repo_env.parent.exists():
        return repo_env
    return Path.cwd() / ".env"


def load_dotenv_file(env_path: Path | None = None) -> bool:
    """Load key=value pairs from .env using python-dotenv without overwriting existing vars."""
    target = env_path or default_env_path()
    if not target.exists() or not target.is_file():
        return False
    return bool(load_dotenv(dotenv_path=target, override=False))


def read_api_settings(env_path: Path | None = None) -> dict[str, str]:
    """Read editable API & budget settings from .env merged with current process env."""
    target = env_path or default_env_path()
    file_vals: dict[str, str | None] = dotenv_values(target) if target.exists() else {}
    defaults = {
        "DEEPSEEK_API_KEY": "",
        "DEEPSEEK_BASE_URL": "https://api.deepseek.com/v1",
        "TIER1_MODEL": "deepseek-chat",
        "EXTRACT_API_KEY": "",
        "EXTRACT_BASE_URL": "",
        "EXTRACT_MODEL": "",
        "TRANSLATE_API_KEY": "",
        "TRANSLATE_BASE_URL": "",
        "TRANSLATE_MODEL": "",
        "REVIEW_API_KEY": "",
        "REVIEW_BASE_URL": "",
        "REVIEW_MODEL": "",
        "DISCOVER_API_KEY": "",
        "DISCOVER_BASE_URL": "",
        "DISCOVER_MODEL": "",
        "MULTIHOP_API_KEY": "",
        "MULTIHOP_BASE_URL": "",
        "MULTIHOP_MODEL": "",
        "TIER3_API_KEY": "",
        "TIER3_BASE_URL": "https://api.deepseek.com/v1",
        "TIER3_MODEL": "deepseek-reasoner",
        "OPENAI_API_KEY": "",
        "OPENAI_BASE_URL": "",
        "EMBEDDING_MODEL": "text-embedding-3-small",
        "SINGLE_CALL_BUDGET_USD": "0.25",
        "DAILY_BUDGET_USD": "2.00",
    }
    result: dict[str, str] = {}
    for key in API_SETTING_KEYS:
        val = file_vals.get(key)
        if val is None:
            val = os.environ.get(key, defaults[key])
        result[key] = str(val).strip()
    return result


def save_api_settings(settings: dict[str, str], env_path: Path | None = None) -> Path:
    """Persist API & budget settings to local .env and sync os.environ immediately."""
    target = env_path or default_env_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.write_text("# Local AI Arch KB configuration (never commit)\n", encoding="utf-8")

    for key, raw_val in settings.items():
        if key not in API_SETTING_KEYS:
            continue
        cleaned = str(raw_val).strip()
        set_key(str(target), key, cleaned, quote_mode="never")
        os.environ[key] = cleaned
    return target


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
    def reports_dir(self) -> Path:
        return self.runtime_root / "reports"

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


def resolve_llm_endpoint(role: str, config: SystemConfig | None = None) -> ResolvedEndpoint:
    """Resolve (api_key, base_url, model) for a specific AI task role with global fallback."""
    key_role = role.strip().lower()
    if key_role not in LLM_ROLE_PREFIXES:
        raise ValueError(f"Unknown LLM role: {role}")

    cfg = config or SystemConfig.from_env()
    prefix = LLM_ROLE_PREFIXES[key_role]

    default_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key_role == "tier3":
        default_url = cfg.models.tier3_base_url
        default_model = cfg.models.tier3_model
    else:
        default_url = cfg.models.tier1_base_url
        default_model = cfg.models.tier1_model

    api_key = os.environ.get(f"{prefix}_API_KEY", "").strip() or default_key
    base_url = os.environ.get(f"{prefix}_BASE_URL", "").strip() or default_url
    model = os.environ.get(f"{prefix}_MODEL", "").strip() or default_model
    return ResolvedEndpoint(api_key=api_key, base_url=base_url, model=model)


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
