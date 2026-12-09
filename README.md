# AI Arch KB — 个人 AI 架构科研知识库与实验系统

面向单机纯 CPU 环境（Windows 11 + 16GB 内存）的个人 AI 架构知识库与实验工程底座。

## 核心设计原则

1. **依赖外置与 Git 源码隔离**：
   - 虚拟环境通过 `UV_PROJECT_ENVIRONMENT` 放置在系统用户目录（默认 `%USERPROFILE%\.local\share\ai-arch-kb\venv`），**开发目录内不生成 `.venv`**。
   - 运行时只读底盘、LanceDB 数据库、模型权重/数据集缓存（`HF_HOME` / `TORCH_HOME` / `DATA_ROOT` / `CHECKPOINT_ROOT`）与账本统一落在 `AI_ARCH_KB_ROOT` 外置目录。
2. **动态权限硬隔离**：
   - 只读底盘默认处于只读保护状态；仅在写入/入库时通过控制面板/CLI 临时放权并在完成后自动恢复只读。
   - Agent 沙箱守卫严格限制写入权限在可变实验工作区内，禁止触碰底盘和权限开关。
3. **双源本溯源 + 硬校验入库**：
   - 保存原始 `paper.html` + 转换后 `paper.md` + `meta.json` + 机器可读锚点索引 `anchors.json`。
   - 抽取的 `ClaimRecord` 必须通过 `source_anchor` 存在性硬校验与公式/数值对照检查，才能进入人工审阅队列。
4. **两阶段冷启动 + SAG2 风格多跳检索**：
   - 阶段 1：LanceDB 原生 BM25 全文检索 + 元数据过滤（零 Embedding 成本）。
   - 阶段 2：按需开启 `text-embedding-3-small` 与 `(paper_id, chunk_hash)` 本地缓存。
   - Python 状态机硬控 2–3 跳检索 + `deepseek-chat` 批量判定（JSON Mode + Pydantic，失败重试 1 次后自动降级回第 1 跳 Top-K）。
5. **账本预扣与熔断**：
   - 追加式 JSONL + 原子替换快照，单次/单日预算超限或改错循环超限直接硬中断。

## 快速开始

```powershell
# 1. 加载环境变量（自动把 venv 指向系统外置目录）
. .\scripts\env.ps1

# 2. 同步依赖到系统外置 venv（Python 3.12）
uv sync --python 3.12 --extra dev

# 3. 运行全量代码质量检查与测试（Ruff + Mypy + Pytest）
.\scripts\check.ps1

# 4. 初始化运行时目录与只读底盘
uv run --python 3.12 ai-arch-kb init
uv run --python 3.12 ai-arch-kb status
```
