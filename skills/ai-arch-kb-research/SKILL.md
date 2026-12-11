---
name: ai-arch-kb-research
description: Drives the 4-stage AI architecture research loop against the local AI Arch KB (147 papers, 862 claims, 115 code snapshots) via JSON CLI contracts. Use when researching AI architecture papers, finding research gaps, running adversarial direction challenges, cross-referencing code snapshots, or designing/running CPU-guarded microbenchmarks (查论文、找 Research Gap、科研闭环、架构调研、反方质询、做实验验证).
---

# AI Arch KB 4-Stage Research Workflow

## Environment Setup (Mandatory Before Every Command)

Always enter the repo and dot-source the externalized environment script first (PowerShell):

```powershell
Set-Location C:\Users\38149\.gemini\antigravity\scratch\ai-arch-kb; . .\scripts\env.ps1
```

Always append `--json` to research CLI commands so stdout is pure UTF-8 JSON with zero ANSI noise.

## 4-Stage Dialogue Loop

### Stage 1: Evidence Retrieval & Research Gap Discussion
1. Decompose the user's question into focused architectural queries (mechanism, metric, scale boundary).
2. Retrieve structured claims and build a cross-paper comparison matrix:
   ```powershell
   ai-arch-kb search "<query>" --mode bm25 --limit 10 --json
   ai-arch-kb matrix "<query>" --mode bm25 --save --json
   ```
   Use `--mode multihop` for cross-paper synthesis or `--mode hybrid` when `OPENAI_API_KEY` is configured.
3. When exact equations, tables, or ablations are needed, look up local source paths and read `paper.md` directly via `read_file`:
   ```powershell
   ai-arch-kb paper-info <paper_id> --json
   ```
4. Synthesize findings with exact `claim_id` citations and discuss the candidate **Research Gap** with the user.

### Stage 2: Heterogeneous Adversarial Challenge (Confirmation Gate)
1. Lock the exact `claim_id` list from Stage 1 and run the independent Tier-3 adversarial challenger:
   ```powershell
   ai-arch-kb challenge "<direction>" --claim-ids c1,c2,... --json
   ```
2. Present the feasibility assessment, scale-boundary conflicts, and counter-arguments to the user.
3. **STOP & CONFIRM**: Discuss whether to falsify, pivot, or proceed. **Never create an experiment workspace without explicit user approval.**

### Stage 3: Experiment Workspace & Code Snapshot Cross-Reference
1. After user approval, initialize an isolated workspace seeded from the Stage 2 challenge report:
   ```powershell
   ai-arch-kb exp-new <exp_id> --from-challenge <markdown_path> --json
   ```
2. Cross-reference local locked open-source implementations and append the top match to `PLAN.md`. **Always pass `--repo <repo_name>`** (from `paper-info`'s `pulled_snapshot_paths`) to avoid slow full-snapshot scans:
   ```powershell
   ai-arch-kb search-code "<symbol_or_keyword>" --repo <repo_name> --mode def --append-exp <exp_id> --json
   ```

### Stage 4: Guarded Codegen, Execution, Summary & Cleanup
1. Generate a CPU-guarded benchmark template (preferred: fast & offline) and customize `runtime/workspace/<exp_id>/run.py` directly:
   ```powershell
   ai-arch-kb exp-codegen <exp_id> --template --script run.py --json
   ```
   (Optional: `--from-plan` uses remote Tier-3 LLM generation from `PLAN.md`.)
2. Execute **exclusively** through `ai-arch-kb exp-run` with `--auto-summarize` (enforces 4-thread CPU guardrail, records `metrics.json`, and writes `summary.md` `## Findings` immediately):
   ```powershell
   ai-arch-kb exp-run <exp_id> run.py --timeout 120 --auto-summarize --json
   ```
3. Optionally refresh `summary.md` via `ai-arch-kb exp-summarize <exp_id> --json`, then clean temporary scratch files:
   ```powershell
   ai-arch-kb exp-clean <exp_id> --json
   ```

## Hard Redlines
- **NEVER** modify, delete, or unlock `readonly_chassis/` directly during research workflows.
- **NEVER** create a `.venv` inside the repository; always `. .\scripts\env.ps1` first.
- **NEVER** run experiment scripts directly with bare `python`; always use `ai-arch-kb exp-run --json`.
- **NEVER** skip the Stage 2 user confirmation gate before calling `ai-arch-kb exp-new`.
