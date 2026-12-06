# EVOCA：外部强智能体驱动的五阶段递归自我改进（RSI）系统

EVOCA 是一套面向单卡本地算力（实测硬件：NVIDIA RTX 5070 Ti 16 GB `sm_120`、WSL2 Ubuntu 24.04）的端到端五阶段递归自我改进（Recursive Self-Improvement, RSI）系统。系统以外部强智能体（`agy` CLI、`claude`/`pi` 预设、OpenAI 兼容接口或 Anthropic API）担任**教师（Teacher）**，在不泄露本地运行库与模型资产的前提下，通过严格统计门控、AST + 资源限额沙盒与单卡独占锁，持续进化本地 AI 系统的五个核心层级，并将优化产物全部沉淀为企业自有本地资产：

1. **L1 提示词与规则进化（[l1_prompt.py](src/evoca/stages/l1_prompt.py)）**：围绕 `PromptBundle`（系统提示词、规则、Few-shot、输出格式）开展 GEPA 风格 Pareto 进化与错误轨迹反思。
2. **L2 本地 Harness 与工具进化（[l2_harness.py](src/evoca/stages/l2_harness.py)）**：联合优化执行模式（`direct` / `react` / `plan_then_act`）、反思校验、视觉分辨率预算，并由教师**自动合成沙箱隔离的 Python 工具插件**。
3. **L3 模型权重 RSI（[stage.py](src/evoca/stages/l3_weights/stage.py)）**：基于 ReST-EM / STaR 本地采样与二次验真教师蒸馏，利用 4-bit NF4 QLoRA（冻结视觉塔）+ 无参考模型 DPO 对本地 `Qwen/Qwen3-VL-4B-Instruct` 实施权重迭代，并挂载 vLLM `--enable-lora` 评测。
4. **L4 模型基础架构自优化（[stage.py](src/evoca/stages/l4_arch/stage.py)）**：支持 MHA / GQA / MLA / Sliding Window（含 RoPE、QK-Norm、Gated Attention）、SwiGLU / SparseMoE（`aux_loss` & `aux_free`）、纯 PyTorch 分块因果 `Mamba` / `GatedDeltaNet` 及教师自定义因果 Block，并附带 `Qwen3-0.6B` Dense-to-MoE 嫁接与 KL 蒸馏修复实验（[graft.py](src/evoca/stages/l4_arch/graft.py)）。
5. **L5 AI Infra 与 Triton 算子优化（[stage.py](src/evoca/stages/l5_infra/stage.py)）**：基于 SSE 流式并发压测（`C=1/4/8`）与质量探针优化 vLLM 服务参数（[ConstrainedGate](src/evoca/core/gate.py)），并自动进化经 `fp16`/`bf16` `allclose` 校验与 `triton.testing.do_bench` 验证的高性能 Triton GPU 算子（已实现 RMSNorm **6.11x**、SwiGLU **4.82x** 加速并反哺 L4 模型）。

---

## 核心工程特性

- **目录绝对隔离**：通过 [scripts/env.sh](scripts/env.sh)、[uv.toml](uv.toml) 与 [paths.py](src/evoca/paths.py) 将 Python 虚拟环境、Hugging Face 模型权重与缓存、`uv` 缓存、Playwright 浏览器、Triton/Inductor/vLLM/FlashInfer 缓存全部严格限定在项目根目录内。
- **双环境依赖隔离**：主训练与进化环境（Python 3.12 + `torch 2.11+cu128` + `transformers 5.25` + `trl`/`peft`/`bitsandbytes`）与独立推理引擎环境 `engines/vllm`（Python 3.14 + `vllm 0.34.0`）、`engines/sglang` 解耦管理，统一使用 `uv`。
- **单卡 16 GB 安全锁机制**：[gpu.py](src/evoca/core/gpu.py) 提供基于 `fcntl` 的 `GpuLease` 独占锁，在 L3/L4/L5 切换前自动停服释放显存并在独立子进程运行训练或算子压测，防止显存泄漏。
- **中文可视化实时监控**：[dashboard/app.py](src/evoca/dashboard/app.py) 提供 FastAPI + Chart.js 中文全链路监控面板，覆盖 5 阶段进化曲线、Diff 对比、L5 吞吐-延迟帕累托图、教师 Token 账本与环境隔离诊断。

---

## 快速开始

### 1. 加载项目内隔离环境并诊断

```bash
source scripts/env.sh
uv run evoca doctor
```

### 2. 下载本地基座模型与构建多模态评测基准

```bash
uv run evoca models download          # 下载 Qwen3-VL-2B / Qwen3-VL-4B / Qwen3-0.6B 至 models/
uv run evoca bench build              # 构建确定性 1400 题（vision_synth/gsm8k/mbpp/tool_tasks）
```

### 3. 命令行运行各阶段进化与服务管理

```bash
# 分阶段执行真实进化
uv run evoca evolve l1 --iterations 5 --teacher-budget 30
uv run evoca evolve l2 --iterations 5 --teacher-budget 30
uv run evoca evolve l3 --iterations 1 --teacher-budget 30
uv run evoca evolve l4 --iterations 6 --teacher-budget 20 --time-budget 120
uv run evoca evolve l5 --iterations 4 --teacher-budget 20

# 一键全链路编排（支持 --fake 离线 CI 快速校验）
uv run evoca evolve all --iterations 1 --fake
uv run evoca evolve all --iterations 2 --teacher-budget 40

# 手动晋升 / 回滚阶段冠军，或基于 L5 冠军配置启停本地推理服务
uv run evoca promote <stage> <candidate_id>
uv run evoca rollback <stage> <candidate_id>
uv run evoca serve start
uv run evoca serve status
uv run evoca serve stop

# 启动中文可视化看板（默认 http://127.0.0.1:8765）
uv run evoca dashboard
```

---

## 五阶段实测成果总览（RTX 5070 Ti 16 GB）

| 阶段 | 基线结果 | 最佳探索 / 冠军产物 | 关键指标与门控决策 |
|---|---|---|---|
| **L1 提示词** | `dev=0.7188`, `holdout=0.7500` | `l1-iter2-9abc7c` 达 `dev=0.7354`（GSM8K 0.9833）；[champion.yaml](artifacts/l1/champion.yaml) | 严格统计门控（`P=0.693 < 0.90`）拒收边缘波动，保守保留基线 |
| **L2 Harness** | `dev=0.7250`, `holdout=0.7396` | **`l2-iter1-5ce752` 晋升**：[champion.yaml](artifacts/l2/champion.yaml) + 3 个教师工具 | **`dev=0.8104 (+8.54%)`**, **`holdout=0.8375 (+9.79%)`**, `tool_tasks 0.400 -> 0.700` |
| **L3 权重 RSI** | `dev=0.7479`, `holdout=0.7792` | `l3-iter_1_3bc964`（130 SFT + 17 DPO, 峰值显存 8,438 MB） | `gsm8k 0.950->0.967`, `tool_tasks 0.400->0.475`，门控拦截 `mbpp` 轻微退步保护泛化 |
| **L4 模型架构** | `dev_loss=2.1171 (ppl=8.307)` | **`l4-iter2-ada883` 晋升**：[champion_arch.yaml](artifacts/l4/champion_arch.yaml) | **`dev_loss=2.0862 (ppl=8.055)`**, `holdout_loss=2.2897`；外加 `Qwen3-0.6B` MoE 嫁接 KL 修复 `ppl 10.060 -> 9.675` |
| **L5 AI Infra** | `C8=174.25 tok/s`, `P95=4.168s` | `l5-iter1-f56e32`（`404.94 tok/s`, `P95=1.424s`）+ **Triton 算子双晋升** | 服务吞吐 **+132.4%**（边界 `-0.05` 触发严格 Holdout 拦截）；**RMSNorm 6.11x**、**SwiGLU 4.82x** |

---

## 文档与审计索引

- 系统分析与设计：[00-需求分析.md](docs/00-需求分析.md) · [01-架构设计.md](docs/01-架构设计.md) · [02-模型选型.md](docs/02-模型选型.md) · [03-开发流程.md](docs/03-开发流程.md)
- 模块开发审计（M0–M10）：[M0](docs/audit/M0-scaffold.md) · [M1](docs/audit/M1-core-teachers.md) · [M2](docs/audit/M2-dashboard-playwright.md) · [M3](docs/audit/M3-local-runtime.md) · [M4](docs/audit/M4-benchmarks.md) · [M5](docs/audit/M5-l1-prompt.md) · [M6](docs/audit/M6-l2-harness.md) · [M7](docs/audit/M7-l3-weights.md) · [M8](docs/audit/M8-l4-arch.md) · [M9](docs/audit/M9-l5-infra.md) · [M10](docs/audit/M10-e2e-acceptance.md)
- 项目总验收报告：[验收报告.md](docs/验收报告.md)
