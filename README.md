# EVOCA

[中文](#中文说明) | [English](#english-guide)

---

<a id="中文说明"></a>

## 中文说明

### 1. 为什么开发此项目

算力与模型能力有限的小型团队，通常拥有单张消费级显卡（如 16 GB 显存的本地工作站）以及对外部前沿大模型或 AI Agent CLI（如 `agy`、`claude`、`pi`、OpenAI 兼容接口或 Anthropic API）的调用权限，但缺乏从零研发专有大模型的海量算力预算。

**EVOCA** 正是为这一场景设计的本地递归自我改进（Recursive Self-Improvement, RSI）工程系统：它让外部前沿智能体只充当提出假设、合成工具、示范纠错与设计架构的**教师（Teacher）**，而把系统提示词、Agent Harness、本地多模态模型权重、网络底层结构以及推理与算子基础设施，持续、受控地沉淀为本地自有资产：

1. **L1 提示词与规则进化**：持续优化本地推理使用的系统提示词、行为规范与输出格式（`PromptBundle`）。
2. **L2 本地 Harness 与工具进化**：优化推理编排模式（`direct` / `react` / `plan_then_act`、反思与视觉分辨率预算），并由外部教师按需合成受沙盒保护的 Python 工具插件。
3. **L3 模型权重 RSI**：结合本地自举采样与外部教师示范纠错，基于 4-bit NF4 QLoRA（冻结视觉塔）与 DPO 对本地多模态模型（`Qwen/Qwen3-VL-4B-Instruct`）进行轻量化权重迭代，并通过 LoRA 动态挂载提供推理服务。
4. **L4 基础架构自优化**：在固定时间预算内搜索混合注意力（MHA / GQA / MLA / Sliding Window）、稀疏 MoE（`aux_loss` / `aux_free`）、Mamba、Gated DeltaNet 与自定义因果模块设计，并支持 Dense-to-MoE 嫁接实验。
5. **L5 AI Infra 与算子优化**：面向单卡显存约束搜索最优推理服务调度配置（vLLM / SGLang），并由教师合成、编译和迭代高性能 Triton GPU 算子。

同时，项目将虚拟环境、模型权重、缓存与临时文件严格隔离在项目根目录内部，避免污染宿主机环境，并提供本地中文可视化看板追踪全过程。

---

### 2. 如何使用此项目

#### 2.1 环境准备与依赖安装

本项目统一使用 `uv` 管理 Python 环境，且所有缓存与数据目录均限定在项目根目录内。

```bash
# 1. 进入项目根目录并加载隔离环境变量（每次打开新终端需执行）
source scripts/env.sh

# 2. 同步主环境与本地推理引擎环境
uv sync --dev
uv sync --project engines/vllm

# 3. 检查本地 GPU、目录隔离状态、教师后端与引擎就绪情况
uv run evoca doctor
```

#### 2.2 配置外部教师后端

编辑 [configs/teachers.yaml](configs/teachers.yaml) 配置主备教师路由，可用后端包括：

- **本地外部智能体 CLI**：`agy`、`claude`、`pi`（系统自动检测可执行文件）
- **API 后端**：在当前 shell 或未入库的 `.env` 文件中设置 `OPENAI_API_KEY`（可选 `OPENAI_BASE_URL`）或 `ANTHROPIC_API_KEY`

#### 2.3 下载本地模型并构建任务数据

```bash
# 下载本地 Qwen3 系列模型至 models/
uv run evoca models download

# 构建多模态与编程等进化评测基准任务至 artifacts/bench/
uv run evoca bench build
```

#### 2.4 运行各阶段自进化或全链路流水线

```bash
# 分别运行 L1–L5 任意阶段
uv run evoca evolve l1 --iterations 5 --teacher-budget 30
uv run evoca evolve l2 --iterations 5 --teacher-budget 30
uv run evoca evolve l3 --iterations 1 --teacher-budget 30
uv run evoca evolve l4 --iterations 6 --teacher-budget 20 --time-budget 120
uv run evoca evolve l5 --iterations 4 --teacher-budget 20

# 或运行全阶段串联进化（L1 -> L2 -> L3 -> L1 -> L4 -> L5）
uv run evoca evolve all --iterations 2 --teacher-budget 40

# 如需在不调用真实 GPU/外部 API 的情况下体验编排流程，可追加 --fake
uv run evoca evolve all --iterations 1 --fake
```

#### 2.5 管理冠军版本、本地推理服务与监控面板

```bash
# 手动切换指定阶段的冠军版本（支持 l1..l5）
uv run evoca promote <stage> <candidate_id>
uv run evoca rollback <stage> <candidate_id>

# 启停本地推理服务（默认优先加载 artifacts/l5/champion_serving.yaml）
uv run evoca serve start
uv run evoca serve status
uv run evoca serve stop

# 启动本地可视化监控面板（默认地址 http://127.0.0.1:8765）
uv run evoca dashboard
```

---

<a id="english-guide"></a>

## English Guide

### 1. Why Build This Project

Resource-constrained teams often have modest local compute—such as a single 16 GB consumer GPU—alongside access to frontier external LLMs or AI agent CLIs (`agy`, `claude`, `pi`, OpenAI-compatible APIs, or Anthropic APIs), without the budget to pretrain large proprietary foundation models from scratch.

**EVOCA** is an end-to-end **five-stage Recursive Self-Improvement (RSI)** framework built for that setup. External frontier models act strictly as **Teachers** that propose hypotheses, synthesize sandboxed tools, provide verified demonstrations, and design architectures, while every improved asset is distilled and retained locally under statistical gating and single-GPU isolation:

1. **L1 Prompt & Rule Evolution**: Iteratively refines system prompts, operational rules, and output formatting (`PromptBundle`).
2. **L2 Agent Harness & Tool Synthesis**: Evolves execution strategies (`direct`, `react`, `plan_then_act`, reflection, visual pixel budgets) and synthesizes AST-checked, subprocess-sandboxed Python tool plugins.
3. **L3 Model Weight RSI**: Combines local self-sampling with verified teacher distillation to run 4-bit NF4 QLoRA (frozen vision tower) and DPO fine-tuning on a local multimodal model (`Qwen/Qwen3-VL-4B-Instruct`), evaluated via dynamic LoRA serving.
4. **L4 Architecture Self-Evolution**: Searches hybrid causal blocks (MHA, GQA, MLA, Sliding Window, `aux_loss`/`aux_free` SparseMoE, Mamba, Gated DeltaNet, and custom causal PyTorch blocks) under a fixed wall-clock training budget, plus Dense-to-MoE upcycling grafts.
5. **L5 AI Infra & Kernel Optimization**: Tunes local serving parameters (vLLM / SGLang) under VRAM constraints and evolves custom Triton GPU kernels.

All virtual environments, downloaded weights, caches, and runtime scratch files are contained strictly inside the project directory, paired with a local FastAPI dashboard for real-time inspection.

---

### 2. How to Use This Project

#### 2.1 Environment Setup

EVOCA manages all Python environments with `uv` and isolates caches and temporary files inside the repository root.

```bash
# 1. Load workspace-contained environment variables (run in each new shell)
source scripts/env.sh

# 2. Sync the main environment and the isolated vLLM serving environment
uv sync --dev
uv sync --project engines/vllm

# 3. Inspect local GPU, path containment, teacher backends, and engine status
uv run evoca doctor
```

#### 2.2 Configure External Teachers

Configure primary and fallback teacher routing in [configs/teachers.yaml](configs/teachers.yaml):

- **Local agent CLIs**: `agy`, `claude`, `pi` (detected automatically from `PATH`)
- **API backends**: Export `OPENAI_API_KEY` (and optional `OPENAI_BASE_URL`) or `ANTHROPIC_API_KEY` in your shell or git-ignored `.env` file

#### 2.3 Download Local Models & Build Task Data

```bash
# Download local Qwen3 models into models/
uv run evoca models download

# Build multimodal, reasoning, coding, and tool-use tasks into artifacts/bench/
uv run evoca bench build
```

#### 2.4 Run Stage-by-Stage or Full-Pipeline Evolution

```bash
# Run individual L1-L5 stages
uv run evoca evolve l1 --iterations 5 --teacher-budget 30
uv run evoca evolve l2 --iterations 5 --teacher-budget 30
uv run evoca evolve l3 --iterations 1 --teacher-budget 30
uv run evoca evolve l4 --iterations 6 --teacher-budget 20 --time-budget 120
uv run evoca evolve l5 --iterations 4 --teacher-budget 20

# Run the full chained RSI pipeline (L1 -> L2 -> L3 -> L1 -> L4 -> L5)
uv run evoca evolve all --iterations 2 --teacher-budget 40

# Dry-run the full orchestration offline without GPU or external API calls
uv run evoca evolve all --iterations 1 --fake
```

#### 2.5 Champion Management, Local Serving & Dashboard

```bash
# Manually promote or roll back a stage champion (l1..l5)
uv run evoca promote <stage> <candidate_id>
uv run evoca rollback <stage> <candidate_id>

# Start/stop the local inference server (defaults to artifacts/l5/champion_serving.yaml when present)
uv run evoca serve start
uv run evoca serve status
uv run evoca serve stop

# Launch the local monitoring dashboard (default: http://127.0.0.1:8765)
uv run evoca dashboard
```
