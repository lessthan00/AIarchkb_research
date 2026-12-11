"""Isolated experiment workspaces, CPU/memory/disk guardrails, and safe cleanup iron rule."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Literal

import psutil

from ai_arch_kb.config import apply_cpu_thread_guardrails
from ai_arch_kb.schemas import CleanupReport, ExperimentRunMetrics, ResourceSnapshot

_TEMP_DIR_NAMES = {"tmp", "temp", "__pycache__", ".pytest_cache", "cache", "artifacts_tmp"}
_TEMP_SUFFIXES = {".tmp", ".bak", ".log", ".pyc"}
_ALLOWED_EXPERIMENT_DOCS: frozenset[str] = frozenset({"PLAN.md", "summary.md"})


def _parse_scalar_value(raw: str) -> float | int | str | bool:
    val = raw.strip()
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def _extract_stdout_metrics(stdout: str) -> dict[str, float | int | str | bool]:
    metrics: dict[str, float | int | str | bool] = {}
    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped.startswith("METRIC:"):
            continue
        payload = stripped.removeprefix("METRIC:").strip()
        if not payload:
            continue
        if payload.startswith("{") and payload.endswith("}"):
            try:
                parsed = json.loads(payload)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                for k, v in parsed.items():
                    if isinstance(v, (bool, int, float, str)):
                        metrics[str(k)] = v
        elif "=" in payload:
            key, raw_val = payload.split("=", 1)
            k_clean = key.strip()
            if k_clean:
                metrics[k_clean] = _parse_scalar_value(raw_val)
    return metrics


def _sample_tree_rss_mb(pid: int) -> float | None:
    try:
        proc = psutil.Process(pid)
        total = proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return round(float(total) / (1024.0 * 1024.0), 2)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return None


def _kill_process_tree(pid: int) -> None:
    with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
        proc = psutil.Process(pid)
        for child in proc.children(recursive=True):
            with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                child.kill()
        proc.kill()


def _is_link_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    try:
        return bool(os.path.isjunction(path))
    except AttributeError:
        return False


def _remove_link_only(path: Path) -> None:
    """Remove ONLY the symlink or Windows directory junction without touching target contents."""
    if not _is_link_or_junction(path):
        raise ValueError(f"Refusing link-only removal on non-link path: {path}")
    if path.is_dir():
        os.rmdir(path)
    else:
        path.unlink()


class WorkspaceManager:
    """Manages mutable experiment workspaces and external-store junctions safely."""

    def __init__(
        self,
        workspace_root: Path,
        external_store_root: Path,
        max_threads: int = 4,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.external_store_root = external_store_root.resolve()
        self.max_threads = max_threads
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.external_store_root.mkdir(parents=True, exist_ok=True)

    def _exp_dir(self, exp_id: str) -> Path:
        if "/" in exp_id or "\\" in exp_id or ".." in exp_id:
            raise ValueError(f"Invalid experiment id: {exp_id}")
        return self.workspace_root / exp_id

    def create_experiment(self, exp_id: str) -> Path:
        apply_cpu_thread_guardrails(self.max_threads)
        exp_dir = self._exp_dir(exp_id)
        exp_dir.mkdir(parents=True, exist_ok=True)
        summary_path = exp_dir / "summary.md"
        if not summary_path.exists():
            summary_path.write_text(
                f"# Experiment: {exp_id}\n\n"
                "## Hypothesis\n\n"
                "## Scale Boundary (CPU-only)\n\n"
                "## Findings\n",
                encoding="utf-8",
            )
        return exp_dir

    def link_external_dir(self, exp_id: str, external_target: Path, link_name: str) -> Path:
        """Create a Windows directory junction (or POSIX symlink) into the experiment workspace."""
        exp_dir = self._exp_dir(exp_id)
        exp_dir.mkdir(parents=True, exist_ok=True)
        resolved_target = external_target.resolve()
        if not resolved_target.exists() or not resolved_target.is_dir():
            raise FileNotFoundError(f"External target directory not found: {resolved_target}")

        link_path = exp_dir / link_name
        if link_path.exists() or _is_link_or_junction(link_path):
            _remove_link_only(link_path)

        if os.name == "nt":
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link_path), str(resolved_target)],
                check=True,
                capture_output=True,
                text=True,
            )
        else:
            os.symlink(resolved_target, link_path, target_is_directory=True)
        return link_path

    def log_resource_snapshot(self, exp_id: str) -> ResourceSnapshot:
        """Record CPU thread limit, current process RSS memory, and disk free space."""
        apply_cpu_thread_guardrails(self.max_threads)
        exp_dir = self._exp_dir(exp_id)
        exp_dir.mkdir(parents=True, exist_ok=True)

        proc = psutil.Process(os.getpid())
        rss_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

        disk_free_gb: dict[str, float] = {}
        for part in psutil.disk_partitions(all=False):
            try:
                usage = psutil.disk_usage(part.mountpoint)
                disk_free_gb[part.device] = round(usage.free / (1024**3), 2)
            except OSError:
                continue

        snapshot = ResourceSnapshot(
            exp_id=exp_id,
            cpu_thread_limit=self.max_threads,
            rss_mb=rss_mb,
            disk_free_gb=disk_free_gb,
        )
        log_path = exp_dir / "resource_log.jsonl"
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(snapshot.model_dump_json() + "\n")
        return snapshot

    def cleanup_experiment(self, exp_id: str) -> CleanupReport:
        """
        Cleanup Iron Rule:
        - Remove directory junctions / symlinks ONLY (never delete target files in external_store).
        - Remove temporary directories and scratch files.
        - Preserve summary.md and clean experiment source files.
        """
        exp_dir = self._exp_dir(exp_id)
        if not exp_dir.exists():
            raise FileNotFoundError(f"Experiment workspace not found: {exp_dir}")

        removed_links = 0
        removed_temp_paths = 0

        for child in list(exp_dir.iterdir()):
            if _is_link_or_junction(child):
                _remove_link_only(child)
                removed_links += 1
            elif child.is_dir() and child.name.lower() in _TEMP_DIR_NAMES:
                shutil.rmtree(child)
                removed_temp_paths += 1
            elif child.is_file() and child.suffix.lower() in _TEMP_SUFFIXES:
                child.unlink()
                removed_temp_paths += 1

        preserved = sorted(p.name for p in exp_dir.iterdir())
        report = CleanupReport(
            exp_id=exp_id,
            removed_links=removed_links,
            removed_temp_paths=removed_temp_paths,
            preserved_files=preserved,
        )
        (exp_dir / "cleanup_report.json").write_text(
            json.dumps(report.model_dump(), indent=2),
            encoding="utf-8",
        )
        return report

    def read_experiment_doc(
        self,
        exp_id: str,
        filename: Literal["PLAN.md", "summary.md"],
    ) -> str:
        if filename not in _ALLOWED_EXPERIMENT_DOCS:
            raise ValueError(f"Only PLAN.md and summary.md are editable; got: {filename}")
        exp_dir = self._exp_dir(exp_id)
        if not exp_dir.exists() or not exp_dir.is_dir():
            raise FileNotFoundError(f"Experiment workspace not found: {exp_dir}")
        doc_path = exp_dir / filename
        if not doc_path.exists():
            return ""
        return doc_path.read_text(encoding="utf-8")

    def write_experiment_doc(
        self,
        exp_id: str,
        filename: Literal["PLAN.md", "summary.md"],
        content: str,
    ) -> Path:
        if filename not in _ALLOWED_EXPERIMENT_DOCS:
            raise ValueError(f"Only PLAN.md and summary.md are editable; got: {filename}")
        exp_dir = self._exp_dir(exp_id)
        if not exp_dir.exists() or not exp_dir.is_dir():
            raise FileNotFoundError(f"Experiment workspace not found: {exp_dir}")
        doc_path = exp_dir / filename
        tmp = doc_path.with_suffix(".tmp")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, doc_path)
        return doc_path

    def list_experiment_scripts(self, exp_id: str) -> list[str]:
        exp_dir = self._exp_dir(exp_id)
        if not exp_dir.exists() or not exp_dir.is_dir():
            return []
        scripts: list[str] = []
        for current, dirs, files in os.walk(exp_dir):
            dirs[:] = sorted(d for d in dirs if d.lower() not in _TEMP_DIR_NAMES)
            cur_p = Path(current)
            for fname in sorted(files):
                if fname.endswith(".py"):
                    scripts.append((cur_p / fname).relative_to(exp_dir).as_posix())
        return sorted(scripts)

    def run_experiment_script(
        self,
        exp_id: str,
        script: str,
        timeout_sec: float = 120.0,
        python_executable: str | None = None,
        extra_args: list[str] | None = None,
    ) -> ExperimentRunMetrics:
        """Run a Python script inside exp_dir with CPU thread guardrails, timeout, and RSS logs."""
        if timeout_sec <= 0:
            raise ValueError("timeout_sec must be greater than 0.")
        exp_dir = self._exp_dir(exp_id).resolve()
        if not exp_dir.exists() or not exp_dir.is_dir():
            raise FileNotFoundError(f"Experiment workspace not found: {exp_dir}")

        script_path = (exp_dir / script).resolve()
        try:
            script_path.relative_to(exp_dir)
        except ValueError as exc:
            raise ValueError(f"Script path escapes outside experiment workspace: {script}") from exc
        if not script_path.exists() or not script_path.is_file():
            raise FileNotFoundError(f"Experiment script not found: {script_path}")

        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        for var in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "TORCH_NUM_THREADS",
        ):
            env[var] = str(self.max_threads)

        py_exe = python_executable or sys.executable
        cmd = [py_exe, str(script_path), *(extra_args or [])]

        start = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            cwd=str(exp_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        stdout_chunks: list[str] = []
        stderr_chunks: list[str] = []

        def _drain(stream: Any, target: list[str]) -> None:
            if stream is None:
                return
            try:
                target.append(str(stream.read()))
            finally:
                stream.close()

        t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_chunks), daemon=True)
        t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_chunks), daemon=True)
        t_out.start()
        t_err.start()

        peak_rss = 0.0
        final_rss = 0.0
        timed_out = False

        while True:
            rss = _sample_tree_rss_mb(proc.pid)
            if rss is not None:
                final_rss = rss
                if rss > peak_rss:
                    peak_rss = rss
            if proc.poll() is not None:
                break
            if time.monotonic() - start > timeout_sec:
                timed_out = True
                _kill_process_tree(proc.pid)
                break
            time.sleep(0.02)

        try:
            exit_code = proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            _kill_process_tree(proc.pid)
            exit_code = 124
        if timed_out and exit_code == 0:
            exit_code = 124

        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
        duration = round(time.monotonic() - start, 3)

        stdout_text = "".join(stdout_chunks)
        stderr_text = "".join(stderr_chunks)

        custom_metrics: dict[str, float | int | str | bool] = {}
        custom_file = exp_dir / "custom_metrics.json"
        if custom_file.exists():
            try:
                loaded_custom = json.loads(custom_file.read_text(encoding="utf-8"))
                if isinstance(loaded_custom, dict):
                    for k, v in loaded_custom.items():
                        if isinstance(v, (bool, int, float, str)):
                            custom_metrics[str(k)] = v
            except (OSError, ValueError):
                pass
        custom_metrics.update(_extract_stdout_metrics(stdout_text))

        metrics = ExperimentRunMetrics(
            exp_id=exp_id,
            script=script_path.relative_to(exp_dir).as_posix(),
            exit_code=int(exit_code),
            timed_out=timed_out,
            duration_sec=duration,
            cpu_thread_limit=self.max_threads,
            timeout_sec=timeout_sec,
            peak_rss_mb=peak_rss,
            final_rss_mb=final_rss,
            custom_metrics=custom_metrics,
            stdout_tail=stdout_text[-2000:],
            stderr_tail=stderr_text[-2000:],
        )
        metrics_path = exp_dir / "metrics.json"
        tmp = metrics_path.with_suffix(".tmp")
        tmp.write_text(metrics.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp, metrics_path)

        with (exp_dir / "metrics_history.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(metrics.model_dump_json() + "\n")
        return metrics

    def load_experiment_metrics(self, exp_id: str) -> ExperimentRunMetrics | None:
        exp_dir = self._exp_dir(exp_id)
        metrics_path = exp_dir / "metrics.json"
        if not metrics_path.exists():
            return None
        return ExperimentRunMetrics.model_validate_json(metrics_path.read_text(encoding="utf-8"))

    def compare_experiments(self, exp_ids: list[str] | None = None) -> list[dict[str, Any]]:
        """Build a side-by-side comparison table across experiments with recorded metrics.json."""
        if exp_ids is not None:
            targets = [eid.strip() for eid in exp_ids if eid.strip()]
        else:
            targets = sorted(p.name for p in self.workspace_root.iterdir() if p.is_dir())

        loaded: list[ExperimentRunMetrics] = []
        custom_keys: set[str] = set()
        for eid in targets:
            m = self.load_experiment_metrics(eid)
            if m is not None:
                loaded.append(m)
                custom_keys.update(m.custom_metrics.keys())

        sorted_custom_keys = sorted(custom_keys)
        rows: list[dict[str, Any]] = []
        for m in loaded:
            row: dict[str, Any] = {
                "exp_id": m.exp_id,
                "script": m.script,
                "exit_code": m.exit_code,
                "timed_out": m.timed_out,
                "duration_sec": m.duration_sec,
                "peak_rss_mb": m.peak_rss_mb,
                "final_rss_mb": m.final_rss_mb,
                "cpu_thread_limit": m.cpu_thread_limit,
                "timestamp": m.timestamp,
            }
            for key in sorted_custom_keys:
                row[key] = m.custom_metrics.get(key, "")
            rows.append(row)
        return rows

    def _resolve_script_path(self, exp_id: str, filename: str) -> Path:
        clean_name = filename.strip()
        if not clean_name or not clean_name.endswith(".py"):
            raise ValueError(f"Experiment script must be a .py file; got: {filename}")
        exp_dir = self._exp_dir(exp_id).resolve()
        if not exp_dir.exists() or not exp_dir.is_dir():
            raise FileNotFoundError(f"Experiment workspace not found: {exp_dir}")
        target = (exp_dir / clean_name).resolve()
        try:
            target.relative_to(exp_dir)
        except ValueError as exc:
            raise ValueError(
                f"Script path escapes outside experiment workspace: {filename}"
            ) from exc
        return target

    def write_experiment_script(
        self,
        exp_id: str,
        filename: str,
        content: str,
        overwrite: bool = True,
    ) -> Path:
        """Atomically write a Python script strictly inside the experiment workspace."""
        target = self._resolve_script_path(exp_id, filename)
        if target.exists() and not overwrite:
            raise FileExistsError(f"Experiment script already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, target)
        return target

    def generate_benchmark_template(
        self,
        exp_id: str,
        filename: str = "run.py",
        overwrite: bool = False,
    ) -> Path:
        """Generate a CPU-guardrailed minimal benchmark script template with METRIC JSON output."""
        template = f'''"""Minimal CPU-only benchmark template for experiment: {exp_id}."""

from __future__ import annotations

import json
import os
import time
import tracemalloc

MAX_CPU_THREADS = {self.max_threads}


def enforce_cpu_guardrails(max_threads: int = MAX_CPU_THREADS) -> dict[str, int]:
    """Verify and enforce single-machine CPU thread limits."""
    applied: dict[str, int] = {{}}
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TORCH_NUM_THREADS",
    ):
        raw = os.environ.get(var, str(max_threads))
        try:
            val = min(int(raw), max_threads)
        except ValueError:
            val = max_threads
        os.environ[var] = str(val)
        applied[var] = val
    return applied


def run_baseline(n: int = 20000) -> float:
    """Replace with baseline architecture mechanism."""
    acc = 0.0
    for i in range(1, n + 1):
        acc += (i * 0.5) / (i + 1.0)
    return acc


def run_candidate(n: int = 20000) -> float:
    """Replace with proposed candidate mechanism."""
    return sum((i * 0.5) / (i + 1.0) for i in range(1, n + 1))


def main() -> None:
    threads = enforce_cpu_guardrails()
    print(f"[guardrails] CPU threads: {{threads}}")

    tracemalloc.start()

    t0 = time.perf_counter()
    base_val = run_baseline()
    baseline_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    cand_val = run_candidate()
    candidate_ms = (time.perf_counter() - t1) * 1000.0

    _cur, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    speedup = round(baseline_ms / candidate_ms, 3) if candidate_ms > 0 else 0.0
    metrics = {{
        "baseline_ms": round(baseline_ms, 3),
        "candidate_ms": round(candidate_ms, 3),
        "speedup": speedup,
        "peak_py_kb": round(peak_bytes / 1024.0, 2),
        "delta": round(abs(base_val - cand_val), 9),
    }}
    print("METRIC:" + json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
'''
        return self.write_experiment_script(
            exp_id=exp_id,
            filename=filename,
            content=template,
            overwrite=overwrite,
        )

    @staticmethod
    def format_metrics_markdown(
        metrics: ExperimentRunMetrics,
        comparison_rows: list[dict[str, Any]] | None = None,
    ) -> str:
        """Format latest ExperimentRunMetrics and optional comparison table as Markdown."""
        status_txt = "PASS" if metrics.exit_code == 0 and not metrics.timed_out else "FAIL/TIMEOUT"
        lines: list[str] = [
            f"### 实测记录 ({metrics.timestamp[:19]} UTC · `{metrics.script}`)",
            "",
            (
                f"- **运行状态**：`{status_txt}`"
                f"（exit={metrics.exit_code}, timed_out={metrics.timed_out}）"
            ),
            (
                f"- **耗时 / 线程护栏**：`{metrics.duration_sec}s`"
                f"（`<= {metrics.cpu_thread_limit}` CPU threads）"
            ),
            (
                f"- **内存占用**：峰值 RSS `{metrics.peak_rss_mb} MB` / "
                f"结束 RSS `{metrics.final_rss_mb} MB`"
            ),
        ]
        if metrics.custom_metrics:
            lines.append("- **核心指标 (`METRIC`)**：")
            for k, v in sorted(metrics.custom_metrics.items()):
                lines.append(f"  - `{k}`: `{v}`")

        if comparison_rows:
            base_cols = ["exp_id", "script", "exit_code", "duration_sec", "peak_rss_mb"]
            ignored = set(base_cols) | {
                "timed_out",
                "cpu_thread_limit",
                "final_rss_mb",
                "timestamp",
            }
            all_extra = [k for k in comparison_rows[0] if k not in ignored]
            # Prefer shared metrics (>=2 exps), then current exp metrics; cap at 6 extra cols.
            max_extra_cols = 6
            shared = [
                k
                for k in all_extra
                if sum(1 for r in comparison_rows if str(r.get(k, "")).strip() != "") >= 2
            ]
            current_only = [k for k in all_extra if k not in shared and k in metrics.custom_metrics]
            remaining = [k for k in all_extra if k not in shared and k not in current_only]
            extra_cols = (shared + current_only + remaining)[:max_extra_cols]
            omitted_count = max(0, len(all_extra) - len(extra_cols))
            cols = base_cols + extra_cols
            lines.extend(["", "#### 多实验横向对比", ""])
            lines.append("| " + " | ".join(cols) + " |")
            lines.append("| " + " | ".join("---" for _ in cols) + " |")
            for row in comparison_rows:
                vals = [str(row.get(c, "")).replace("|", r"\|") for c in cols]
                lines.append("| " + " | ".join(vals) + " |")
            if omitted_count > 0:
                lines.append(
                    f"\n*注：横向对比表仅展示前 {len(extra_cols)} 项核心/公共自定义指标，"
                    f"其余 {omitted_count} 项完整指标见上方「核心指标 (`METRIC`)」。*"
                )

        return "\n".join(lines).rstrip() + "\n"

    def append_metrics_to_summary(
        self,
        exp_id: str,
        include_comparison: bool = True,
        compare_exp_ids: list[str] | None = None,
    ) -> Path:
        """Append latest metrics.json and optional comparison table into summary.md Findings."""
        metrics = self.load_experiment_metrics(exp_id)
        if metrics is None:
            raise FileNotFoundError(
                f"metrics.json not found for experiment '{exp_id}'. Run a script first."
            )

        comp_rows = (
            self.compare_experiments(exp_ids=compare_exp_ids) if include_comparison else None
        )
        block = self.format_metrics_markdown(metrics, comparison_rows=comp_rows).strip()

        existing = self.read_experiment_doc(exp_id, "summary.md")
        if not existing.strip():
            existing = (
                f"# Experiment: {exp_id}\n\n"
                "## Hypothesis\n\n"
                "## Scale Boundary (CPU-only)\n\n"
                "## Findings\n"
            )

        lines = existing.splitlines()
        findings_idx: int | None = None
        for idx, line in enumerate(lines):
            if line.strip().lower() == "## findings":
                findings_idx = idx
                break

        if findings_idx is None:
            updated = existing.rstrip() + "\n\n## Findings\n\n" + block + "\n"
        else:
            next_h2_idx: int | None = None
            for idx in range(findings_idx + 1, len(lines)):
                if lines[idx].startswith("## "):
                    next_h2_idx = idx
                    break
            if next_h2_idx is None:
                updated = existing.rstrip() + "\n\n" + block + "\n"
            else:
                before = "\n".join(lines[:next_h2_idx]).rstrip()
                after = "\n".join(lines[next_h2_idx:]).lstrip("\n")
                updated = f"{before}\n\n{block}\n\n{after}\n"

        return self.write_experiment_doc(exp_id, "summary.md", updated)
