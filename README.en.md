# EVOCA

[中文](README.md) | **English**

## 1. Why Build This Project

Resource-constrained teams often have modest local compute—such as a single 16 GB consumer GPU—alongside access to frontier external LLMs or AI agent CLIs (`agy`, `claude`, `pi`, OpenAI-compatible APIs, or Anthropic APIs), without the budget to pretrain large proprietary foundation models from scratch.

**EVOCA** is an end-to-end **five-stage Recursive Self-Improvement (RSI)** framework built for that setup. External frontier models act strictly as **Teachers** that propose hypotheses, synthesize sandboxed tools, provide verified demonstrations, and design architectures, while every improved asset is distilled and retained locally under statistical gating and single-GPU isolation:

1. **L1 Prompt & Rule Evolution**: Iteratively refines system prompts, operational rules, and output formatting (`PromptBundle`).
2. **L2 Agent Harness & Tool Synthesis**: Evolves execution strategies (`direct`, `react`, `plan_then_act`, reflection, visual pixel budgets) and synthesizes AST-checked, subprocess-sandboxed Python tool plugins.
3. **L3 Model Weight RSI**: Combines local self-sampling with verified teacher distillation to run 4-bit NF4 QLoRA (frozen vision tower) and DPO fine-tuning on a local multimodal model (`Qwen/Qwen3-VL-4B-Instruct`), evaluated via dynamic LoRA serving.
4. **L4 Architecture Self-Evolution**: Searches hybrid causal blocks (MHA, GQA, MLA, Sliding Window, `aux_loss`/`aux_free` SparseMoE, Mamba, Gated DeltaNet, and custom causal PyTorch blocks) under a fixed wall-clock training budget, plus Dense-to-MoE upcycling grafts.
5. **L5 AI Infra & Kernel Optimization**: Tunes local serving parameters (vLLM / SGLang) under VRAM constraints and evolves custom Triton GPU kernels.

All virtual environments, downloaded weights, caches, and runtime scratch files are contained strictly inside the project directory, paired with a local FastAPI dashboard for real-time inspection.

---

## 2. How to Use This Project

### 2.1 Environment Setup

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

### 2.2 Configure External Teachers

Configure primary and fallback teacher routing in [configs/teachers.yaml](configs/teachers.yaml):

- **Local agent CLIs**: `agy`, `claude`, `pi` (detected automatically from `PATH`)
- **API backends**: Export `OPENAI_API_KEY` (and optional `OPENAI_BASE_URL`) or `ANTHROPIC_API_KEY` in your shell or git-ignored `.env` file

### 2.3 Download Local Models & Build Task Data

```bash
# Download local Qwen3 models into models/
uv run evoca models download

# Build multimodal, reasoning, coding, and tool-use tasks into artifacts/bench/
uv run evoca bench build
```

### 2.4 Run Stage-by-Stage or Full-Pipeline Evolution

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

### 2.5 Champion Management, Local Serving & Dashboard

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
