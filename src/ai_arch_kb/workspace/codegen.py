"""AI-assisted CPU benchmark script generator from PLAN.md with syntax & budget guardrails."""

from __future__ import annotations

import ast
import re
from abc import ABC, abstractmethod
from typing import Any

from ai_arch_kb.config import create_openai_client
from ai_arch_kb.ledger import BudgetLedger

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)


def _extract_python_code(raw: str) -> str:
    match = _CODE_FENCE_RE.search(raw)
    return (match.group(1) if match else raw).strip() + "\n"


class ExperimentCodegenProtocol(ABC):
    """Protocol for generating a self-contained CPU benchmark script from PLAN.md."""

    @abstractmethod
    def generate(self, exp_id: str, plan_markdown: str, max_threads: int = 4) -> str:
        """Return syntactically valid Python source code for the experiment."""


class DeepSeekExperimentCodegen(ExperimentCodegenProtocol):
    """OpenAI-compatible LLM code generator with BudgetLedger tracking and AST validation."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-chat",
        ledger: BudgetLedger | None = None,
        estimated_cost_usd: float = 0.012,
        client: Any | None = None,
        reasoning_effort: str = "",
    ) -> None:
        self.model = model
        self.ledger = ledger
        self.estimated_cost_usd = estimated_cost_usd
        self.reasoning_effort = reasoning_effort.strip().lower()
        self.client: Any = (
            client
            if client is not None
            else create_openai_client(api_key=api_key, base_url=base_url)
        )

    def generate(self, exp_id: str, plan_markdown: str, max_threads: int = 4) -> str:
        if not plan_markdown.strip():
            raise ValueError("PLAN.md content must not be empty for AI script generation.")

        tx_id: str | None = None
        if self.ledger is not None:
            tx_id = self.ledger.pre_deduct(
                model=self.model,
                stage="experiment_codegen",
                estimated_cost_usd=self.estimated_cost_usd,
            )

        system_prompt = (
            "你是单机纯 CPU（Windows 11, <= 16GB 内存）AI 架构对照实验工程师。\n"
            "请严格根据用户的实验计划 PLAN.md，生成一个可直接运行的单文件 Python "
            "最小对照基准脚本。\n"
            "硬性要求：\n"
            "1. 仅使用 Python 标准库（如 math, random, time, tracemalloc, json, os）"
            "或常见轻量库（若非必需尽量只用标准库以确保零依赖秒跑），严禁依赖 CUDA/GPU。\n"
            f"2. 在入口处检查并限制线程数 <= {max_threads}（OMP_NUM_THREADS 等）。\n"
            "3. 必须包含 baseline 与 candidate 两个清晰对照函数，用 time.perf_counter() 与 "
            "tracemalloc 测量耗时与峰值内存。\n"
            "4. 最后必须打印一行以 `METRIC:` 开头的合法 JSON，例如：\n"
            '   `print("METRIC:" + json.dumps({"baseline_ms": ..., "candidate_ms": ..., '
            '"speedup": ..., "peak_py_kb": ...}))`\n'
            "5. 仅输出完整 Python 代码（不要附加解释文字）。"
        )
        user_prompt = f"实验 ID: {exp_id}\n\n=== PLAN.md ===\n{plan_markdown[:8000]}\n"

        try:
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if "reasoner" not in self.model.lower() and not self.model.lower().startswith("o"):
                kwargs["temperature"] = 0.2
            if self.reasoning_effort:
                kwargs["reasoning_effort"] = self.reasoning_effort

            resp = self.client.chat.completions.create(**kwargs)
            raw = str(resp.choices[0].message.content or "").strip()
            code = _extract_python_code(raw)
            # Validate syntax before committing ledger or writing to disk
            ast.parse(code)

            if self.ledger is not None and tx_id is not None:
                usage: Any = getattr(resp, "usage", None)
                in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                cost = (in_tok * 0.27 + out_tok * 1.10) / 1_000_000.0
                self.ledger.commit_usage(
                    tx_id=tx_id,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    actual_cost_usd=cost,
                    model=self.model,
                    stage="experiment_codegen",
                )
            return code
        except Exception:
            if self.ledger is not None and tx_id is not None:
                self.ledger.abort_transaction(
                    tx_id=tx_id,
                    model=self.model,
                    stage="experiment_codegen",
                )
            raise
