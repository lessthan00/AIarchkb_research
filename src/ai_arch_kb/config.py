"""Configuration, external storage paths, and CPU/model-tier guardrails."""

from __future__ import annotations

import contextlib
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values, load_dotenv, set_key
from openai import OpenAI

_OPENCODE_SESSION_ID = f"ai-arch-kb-{uuid.uuid4().hex[:12]}"


def create_openai_client(
    api_key: str,
    base_url: str | None = None,
    timeout: float | None = 90.0,
    *,
    is_embedding: bool = False,
) -> OpenAI:
    """Create an OpenAI SDK client, auto-attaching x-opencode-session for opencode.ai endpoints."""
    clean_url = (base_url or "").strip() or None
    if is_embedding and clean_url and clean_url.rstrip("/").lower().endswith("/zen/go/v1"):
        clean_url = "https://opencode.ai/inference/go/openai/v1"
    kwargs: dict[str, Any] = {"api_key": api_key}
    if clean_url:
        kwargs["base_url"] = clean_url
    if timeout is not None:
        kwargs["timeout"] = timeout
    if clean_url and "opencode.ai" in clean_url.lower():
        kwargs["default_headers"] = {"x-opencode-session": _OPENCODE_SESSION_ID}
    return OpenAI(**kwargs)


def resolve_reasoning_effort(role: str, base_url: str = "") -> str:
    """Resolve reasoning_effort ('low'|'medium'|'high'|'max'|'') safely for the target endpoint."""
    # DeepSeek official API rejects the OpenAI reasoning_effort parameter on chat/reasoner models.
    if "api.deepseek.com" in base_url.lower():
        return ""
    key = "TIER3_REASONING_EFFORT" if role.strip().lower() == "tier3" else "REASONING_EFFORT"
    default_val = "high" if key == "TIER3_REASONING_EFFORT" else "low"
    val = os.environ.get(key, default_val).strip().lower()
    if val in ("low", "medium", "high", "max"):
        return val
    return ""


KNOWN_EMBEDDING_DIMENSIONS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
    "qwen3-embedding-8b": 4096,
    "qwen3-embedding-4b": 2560,
    "qwen3-embedding-0.6b": 1024,
    "bge-m3": 1024,
    "nomic-embed-text": 768,
}


def infer_embedding_dimensions(model: str, explicit_dim: int | None = None) -> int:
    """Resolve embedding vector dimensions from explicit override or known model catalog."""
    if explicit_dim is not None and explicit_dim > 0:
        return int(explicit_dim)
    clean = model.strip().lower()
    if clean in KNOWN_EMBEDDING_DIMENSIONS:
        return KNOWN_EMBEDDING_DIMENSIONS[clean]
    for name, dim in KNOWN_EMBEDDING_DIMENSIONS.items():
        if name in clean:
            return dim
    return 1536


def default_auto_approve_clean() -> bool:
    """Return whether hard-validated clean claims should auto-approve into LanceDB."""
    raw = os.environ.get("AUTO_APPROVE_CLEAN_CLAIMS", "true").strip().lower()
    return raw not in ("0", "false", "no", "off")


API_SETTING_KEYS: tuple[str, ...] = (
    "OPENCODE_API_KEY",
    "OPENCODE_BASE_URL",
    "OPENCODE_MODEL",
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
    "EMBEDDING_DIMENSIONS",
    "REASONING_EFFORT",
    "TIER3_REASONING_EFFORT",
    "AUTO_APPROVE_CLEAN_CLAIMS",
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


@dataclass(frozen=True)
class EndpointTestResult:
    role: str
    label: str
    ok: bool
    model: str
    base_url: str
    latency_ms: float
    detail: str


def probe_llm_endpoint(
    api_key: str,
    base_url: str,
    model: str,
    *,
    is_embedding: bool = False,
    role: str = "global",
    label: str = "全局默认",
    timeout: float = 15.0,
    client: Any | None = None,
) -> EndpointTestResult:
    """Perform a minimal live connectivity probe against a chat or embedding endpoint."""
    clean_key = api_key.strip()
    clean_url = base_url.strip()
    clean_model = model.strip()
    if not clean_key:
        return EndpointTestResult(
            role=role,
            label=label,
            ok=False,
            model=clean_model,
            base_url=clean_url,
            latency_ms=0.0,
            detail="API Key 为空，请先填写。",
        )
    if not clean_model:
        return EndpointTestResult(
            role=role,
            label=label,
            ok=False,
            model=clean_model,
            base_url=clean_url,
            latency_ms=0.0,
            detail="模型名称为空，请先填写或选择模型。",
        )

    t0 = time.perf_counter()
    try:
        active_client: Any = (
            client
            if client is not None
            else create_openai_client(
                api_key=clean_key,
                base_url=clean_url or None,
                timeout=timeout,
                is_embedding=is_embedding,
            )
        )
        if is_embedding:
            resp = active_client.embeddings.create(model=clean_model, input="ping")
            vec = list(resp.data[0].embedding)
            if not vec:
                raise RuntimeError("Embedding endpoint returned an empty vector.")
            detail = f"连通成功（向量维度={len(vec)}）"
        else:
            kwargs: dict[str, Any] = {
                "model": clean_model,
                "messages": [{"role": "user", "content": "Reply with OK"}],
                "max_tokens": 16,
            }
            resp = active_client.chat.completions.create(**kwargs)
            msg = getattr(resp.choices[0], "message", None)
            content = str(getattr(msg, "content", "") or "").strip()
            reasoning = str(getattr(msg, "reasoning_content", "") or "").strip()
            preview = (content or reasoning or "已收到响应").replace("\n", " ")[:48]
            detail = f"连通成功（返回: {preview}）"
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return EndpointTestResult(
            role=role,
            label=label,
            ok=True,
            model=clean_model,
            base_url=clean_url,
            latency_ms=latency_ms,
            detail=detail,
        )
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return EndpointTestResult(
            role=role,
            label=label,
            ok=False,
            model=clean_model,
            base_url=clean_url,
            latency_ms=latency_ms,
            detail=str(exc).strip()[:240] or type(exc).__name__,
        )


@dataclass(frozen=True)
class ProviderPreset:
    preset_id: str
    label: str
    base_url: str
    models: tuple[str, ...]


PROVIDER_PRESETS: dict[str, ProviderPreset] = {
    "opencode_go": ProviderPreset(
        preset_id="opencode_go",
        label="OpenCode Go（包月套餐 · /zen/go/v1）",
        base_url="https://opencode.ai/zen/go/v1",
        models=("deepseek-v4.1-flash", "deepseek-v4-pro", "deepseek-v4-flash"),
    ),
    "opencode_zen": ProviderPreset(
        preset_id="opencode_zen",
        label="OpenCode Zen（按量/免费 · /zen/v1）",
        base_url="https://opencode.ai/zen/v1",
        models=(
            "deepseek-v4.1-flash",
            "deepseek-v4-pro",
            "deepseek-v4.1-flash-free",
            "deepseek-v4.1-flash-ultra-fast",
        ),
    ),
    "deepseek_official": ProviderPreset(
        preset_id="deepseek_official",
        label="DeepSeek 官方 API（api.deepseek.com/v1）",
        base_url="https://api.deepseek.com/v1",
        models=("deepseek-chat", "deepseek-reasoner", "deepseek-v4-pro", "deepseek-flash"),
    ),
}


def build_provider_preset_settings(
    preset_id: str,
    api_key: str,
    model: str,
    *,
    base_url_override: str = "",
    apply_global: bool = True,
    apply_tier3: bool = False,
    apply_roles: list[str] | None = None,
    apply_heterogeneous: bool = False,
) -> dict[str, str]:
    """Build .env setting overrides from a named provider preset (e.g. OpenCode Go/Zen)."""
    clean_id = preset_id.strip().lower()
    if clean_id not in PROVIDER_PRESETS:
        raise ValueError(f"Unknown provider preset: {preset_id}")
    preset = PROVIDER_PRESETS[clean_id]
    resolved_url = base_url_override.strip() or preset.base_url
    resolved_key = api_key.strip()
    resolved_model = model.strip() or preset.models[0]

    payload: dict[str, str] = {}
    if clean_id.startswith("opencode_"):
        payload["OPENCODE_API_KEY"] = resolved_key
        payload["OPENCODE_BASE_URL"] = resolved_url
        payload["OPENCODE_MODEL"] = resolved_model

    if apply_global:
        payload["DEEPSEEK_API_KEY"] = resolved_key
        payload["DEEPSEEK_BASE_URL"] = resolved_url
        payload["TIER1_MODEL"] = resolved_model

    if apply_tier3:
        payload["TIER3_API_KEY"] = resolved_key
        payload["TIER3_BASE_URL"] = resolved_url
        payload["TIER3_MODEL"] = (
            "deepseek-v4-pro"
            if (apply_heterogeneous and clean_id.startswith("opencode_"))
            else resolved_model
        )

    if apply_heterogeneous and clean_id.startswith("opencode_"):
        payload["REVIEW_API_KEY"] = resolved_key
        payload["REVIEW_BASE_URL"] = resolved_url
        payload["REVIEW_MODEL"] = "glm-5.3" if resolved_model != "glm-5.3" else "kimi-k3.1-pro"

    for role in apply_roles or []:
        r = role.strip().lower()
        if r not in LLM_ROLE_PREFIXES:
            raise ValueError(f"Unknown LLM role: {role}")
        prefix = LLM_ROLE_PREFIXES[r]
        payload[f"{prefix}_API_KEY"] = resolved_key
        payload[f"{prefix}_BASE_URL"] = resolved_url
        payload[f"{prefix}_MODEL"] = resolved_model

    return payload


def fetch_remote_models(base_url: str, api_key: str = "", timeout: float = 10.0) -> list[str]:
    """Query an OpenAI-compatible /models endpoint and return sorted unique model IDs."""
    clean_url = base_url.strip().rstrip("/")
    if not clean_url:
        raise ValueError("base_url must not be empty.")
    headers: dict[str, str] = {}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    resp = httpx.get(f"{clean_url}/models", headers=headers, timeout=timeout)
    resp.raise_for_status()
    body = resp.json()
    items = body.get("data", []) if isinstance(body, dict) else []
    ids = sorted(
        {
            str(entry.get("id", "")).strip()
            for entry in items
            if isinstance(entry, dict) and str(entry.get("id", "")).strip()
        }
    )
    return ids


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
        "OPENCODE_API_KEY": "",
        "OPENCODE_BASE_URL": "https://opencode.ai/zen/go/v1",
        "OPENCODE_MODEL": "deepseek-v4.1-flash",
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
        "EMBEDDING_DIMENSIONS": "",
        "REASONING_EFFORT": "low",
        "TIER3_REASONING_EFFORT": "high",
        "AUTO_APPROVE_CLEAN_CLAIMS": "true",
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
        emb_model = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small").strip()
        raw_emb_dim = os.environ.get("EMBEDDING_DIMENSIONS", "").strip()
        explicit_dim = int(raw_emb_dim) if raw_emb_dim.isdigit() and int(raw_emb_dim) > 0 else None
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
                embedding_model=emb_model or "text-embedding-3-small",
                embedding_dimensions=infer_embedding_dimensions(
                    emb_model or "text-embedding-3-small", explicit_dim=explicit_dim
                ),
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


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Atomically write text using a unique temp file + Windows-safe os.replace retry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp_path.write_text(content, encoding=encoding)
        last_exc: PermissionError | None = None
        for attempt in range(5):
            try:
                os.replace(tmp_path, path)
                return
            except PermissionError as exc:
                last_exc = exc
                time.sleep(0.02 * (attempt + 1))
        if last_exc is not None:
            raise last_exc
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
