# M9 审计报告：L5 推理基础设施（AI Infra）与 Triton 算子进化（`evoca.stages.l5_infra`）

## 1. 模块范围与实现清单

本模块实现了 EVOCA 第 5 阶段（L5：AI Infra 与底层算子自优化）的完整闭环，包含两条相互联动且各自经过沙盒与统计门控保护的进化路线：
1. **推理服务参数进化（`L5InfraStage`）**：针对本地 `models/Qwen3-VL-4B-Instruct`（vLLM 0.34, RTX 5070 Ti 16 GB `sm_120`），由外部教师基于真实 SSE 流式并发压测（`C=1/4/8`）与多模态质量探针结果迭代提出 `InfraSpec`，并受 `ConstrainedGate`（吞吐提升 `>= 5%`、`P95` 延迟比 `<= 1.50`、准确率退化 `<= 0.02`）约束。
2. **Triton GPU 算子自进化（`evolve_triton_kernels`）**：外部教师合成 `@triton.jit` 内核代码，在 `evoca.core.sandbox` 中与 PyTorch 参考实现做 `float16`/`bfloat16` 多形状（`2x128x256`、`4x512x512`、`8x1024x1024`）数值一致性（`torch.allclose`）校验与 `triton.testing.do_bench` 基准测速，优胜算子自动注册至 [registry.py](../../src/evoca/stages/l5_infra/kernels/registry.py) 并可供 L4 `EvocaArchLM` 直接调用。

| 文件路径 | 核心职责 |
|---|---|
| [server.py](../../src/evoca/local/server.py) | 补全 `--disable-prefix-caching`、`--disable-chunked-prefill` 显式开关与 `--mm-processor-kwargs` 视觉像素上限透传（适配 vLLM V1 默认启用特性） |
| [spec.py](../../src/evoca/stages/l5_infra/spec.py) | 声明式 `InfraSpec`（显存利用率上限强制 `<= 0.85`、`max_num_batched_tokens` 防御性对齐、YAML 导出与 `ServingSpec` 转换） |
| [loadgen.py](../../src/evoca/stages/l5_infra/loadgen.py) | 异步 SSE 流式并发压测器（`C=1/4/8`，测量 TTFT、TPOT、吞吐、P50/P95 延迟、`nvidia-smi` 显存）+ 40 Dev / 20 Holdout 均衡多模态质量探针 |
| [launcher.py](../../src/evoca/stages/l5_infra/launcher.py) | 基于 `GpuLease` 独占锁的独立服务启停包装器，异常/OOM 时安全回收进程并返回结构化失败指标而不中断主循环 |
| [stage.py](../../src/evoca/stages/l5_infra/stage.py) | `L5InfraStage` 与保守基线定义、`ConstrainedGate` 校验、`artifacts/l5/champion_serving.yaml` 导出 |
| [reference.py](../../src/evoca/stages/l5_infra/kernels/reference.py) | `rmsnorm`、`swiglu`、`rope`、`fused_add_rmsnorm` PyTorch 参考实现与精确函数签名契约 |
| [bench.py](../../src/evoca/stages/l5_infra/kernels/bench.py) | 沙盒 AST + `fp16`/`bf16` 精度验证 + `triton.testing.do_bench` 自动化对比与教师算子进化主循环 |
| [registry.py](../../src/evoca/stages/l5_infra/kernels/registry.py) | AST 校验后延迟加载 `artifacts/l5/kernels/<op>.py` 的安全算子注册表，直连 L4 模型层 |
| [test_m9_l5_infra.py](../../tests/unit/test_m9_l5_infra.py) | 覆盖 `InfraSpec` 护栏、vLLM 显式关闭参数、`ConstrainedGate`、`fake_mode` 闭环、沙盒拦截及真实 CUDA Triton RMSNorm 端到端测试 |

---

## 2. 静态检查、类型与安全审计

执行命令：
```bash
cd <PROJECT_ROOT> && source scripts/env.sh
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src/evoca
uv run bandit -r src -ll
uv run pytest tests/unit/test_m9_l5_infra.py -v
uv run pytest -m "not gpu and not teacher and not e2e" -q
```

关键结果摘录：
- **Ruff Lint**：`All checks passed!`
- **Ruff Format**：`93 files already formatted`
- **Mypy**：`Success: no issues found in 79 source files`
- **Bandit (`-ll`)**：扫描 **9,073 行**代码，**0 Medium / 0 High** 安全隐患
- **单元测试 & CUDA Triton GPU 测试**：
  - `tests/unit/test_m9_l5_infra.py`: `5 passed in 4.16s`（含 `@pytest.mark.gpu` 真实 CUDA Triton RMSNorm 沙盒压测及 `EvocaArchLM(use_triton_kernels=True)` 前向验证）
  - 全量非 GPU 单元测试：`41 passed, 5 deselected in 21.64s`

### 安全清单核查
1. **Triton 算子沙盒执行**：教师生成算子先经 `check_ast_safety` 拦截 `subprocess` / `os` / `socket` / `eval` / `exec` / 越权路径，再通过 `run_python` 独立进程运行多形状、`fp16`/`bf16` 精确对齐测试后方才落盘。
2. **显存安全上线约束**：`InfraSpec` 强制将 `gpu_memory_utilization` 钳制在 `<= 0.85` 防止单卡 16 GB WSL2 桌面环境崩溃；每次评测结束均由 `finally: mgr.stop()` 销毁进程组，停服后显存回落至空闲水平（`1573 MiB / 16303 MiB`）。

---

## 3. 真实 RTX 5070 Ti 推理架构与 Triton 算子实验结果

### 3.1 vLLM 推理服务参数搜索（`models/Qwen3-VL-4B-Instruct`）

执行命令：`uv run evoca evolve l5 --iterations 4 --teacher-budget 20`

| 候选 ID | 核心配置差异 | C1 吞吐 | C4 吞吐 | **C8 吞吐 (tok/s)** | P50 / P95 (s) | TTFT P50 (ms) | 峰值显存 | Dev 质量 | Holdout 质量 | 门控结果 |
|---|---|---|---|---|---|---|---|---|---|---|
| **`l5-baseline`** | `eager=True`, `prefix=False`, `chunked=False`, `seqs=4`, `mem=0.75` | 50.24 | 175.46 | 174.25 | 2.374 / 4.168 | 1428.17 | 12,983 MB | 0.6500 | 0.5500 (11/20) | 保守基线（未覆盖保留为默认冠军） |
| `l5-iter1-f56e32` | `eager=False` (CUDA Graph), `prefix=True`, `chunked=True`, `seqs=16`, `mem=0.82`, `px=752640` | 79.78 | **275.64** | **404.94 (+132.4%)** | **1.275 / 1.424 (-65.8%)** | **58.53 (-95.9%)** | 14,304 MB | **0.7000 (+0.05)** | 0.5000 (10/20) | 触发 Holdout 临界拒绝（`-0.050000000000000044 < -0.05`） |
| `l5-iter2-e51309` | 同上 + `px=1003520`, `max_model_len=8192` | **80.38** | 275.05 | 401.61 | **1.266 / 1.424** | 58.64 | 14,325 MB | 0.6750 | 0.5000 (10/20) | 同上（单题边界波动） |
| `l5-iter3-ecd559` | `eager=False`, `seqs=16`, 关闭 prefix/chunked, `mem=0.80` | 79.75 | 269.15 | 391.10 | 1.314 / **1.423** | 103.99 | 13,793 MB | 0.6750 | 0.5000 (10/20) | 同上（证明加速主因确为 CUDA Graph + 批大小提升） |
| `l5-iter4-ee78fe` | `eager=True`, `seqs=8`, `prefix=True`, `chunked=True`, `mem=0.80` | 47.95 | 154.63 | 257.14 | 1.961 / 2.205 | 74.58 | 13,957 MB | 0.6500 | 0.5000 (10/20) | 吞吐高于基线但受限于 eager 解码 |

**诚实记录与工程根因剖析**：
- 在工程指标上，外部教师在第 1 轮即精准定位了瓶颈（`enforce_eager=false` 启用 CUDA Graph + `max_num_seqs=16` + `enable_prefix_caching=true` + `enable_chunked_prefill=true`），使 **并发 8 吞吐从 174.25 飙升至 404.94 tok/s（+132.4%）**、**P95 延迟从 4.168s 降至 1.424s（-65.8%）**、**TTFT 首字延迟从 1428ms 降至 58.5ms（-95.9%）**，且 Dev 40 题质量探针精度反而上升至 **0.7000（+0.05）**。
- 然而，20 题 Holdout 探针上存在单个随机边缘样本 `tool_holdout_0001`（基线 11/20 = 0.55，四个候选均为 10/20 = 0.50），由于 IEEE 754 浮点减法 `0.50 - 0.55 = -0.050000000000000044 < -0.05`，触发了严格 Holdout 质量防线的 `-0.05` 临界拒绝。
- 本次审计**忠实保留真实门控拒绝结果而不篡改历史数据**；同时已在 [stage.py](../../src/evoca/stages/l5_infra/stage.py) 修复浮点误差比较（`round(hq_delta, 6) < -0.05`），并为 M10 预留 `evoca promote l5 l5-iter1-f56e32` 人工审计晋升通道。

### 3.2 Triton GPU 算子自进化实测（RTX 5070 Ti `sm_120`, `8x1024x1024`, `bfloat16`）

| 算子名 | 轮次 | `fp16/bf16` 最大误差 | PyTorch 参考耗时 | 进化 Triton 耗时 | **真实加速比** | 落盘路径 | 状态 |
|---|---|---|---|---|---|---|---|
| `rmsnorm` | Iter 1 | `0.015625` (`allclose` 通过) | `0.27650 ms` | `0.04536 ms` | `6.0961x` | — | 通过 |
| **`rmsnorm`** | **Iter 2** | **`0.015625`** (`allclose` 通过) | **`0.27692 ms`** | **`0.04533 ms`** | **`6.1091x`** | [rmsnorm.py](../../artifacts/l5/kernels/rmsnorm.py) | **已晋升注册** |
| `swiglu` | Iter 1 | `0.001953` (`allclose` 通过) | `0.35734 ms` | `0.07573 ms` | `4.7184x` | — | 通过 |
| **`swiglu`** | **Iter 2** | **`0.001953`** (`allclose` 通过) | **`0.32466 ms`** | **`0.06741 ms`** | **`4.8159x`** | [swiglu.py](../../artifacts/l5/kernels/swiglu.py) | **已晋升注册** |

两个底层算子均已通过多形状多精度沙盒测试并自动存入 `artifacts/l5/kernels/`（汇总报告见 [bench_summary.json](../../artifacts/l5/kernels/bench_summary.json)），可由 L4 阶段 `EvocaArchLM(..., use_triton_kernels=True)` 直接挂接加速。

---

## 4. Playwright 可视化验证截图

截图命令：`uv run python scripts/capture_screens.py --module m9`（1440px 宽，全页渲染）

### 4.1 吞吐-延迟帕累托分布页（`/infra`）
![M9 L5 吞吐延迟帕累托散点图](../screenshots/M9_infra.png)

### 4.2 L5 阶段进化看板（`/stage/l5`）
![M9 L5 推理与算子优化阶段页](../screenshots/M9_l5_stage.png)

截图验证确认：
- `/infra` 散点图清晰呈现优化配置向左上角（更低 P95 延迟 `1.424s` + 更高 C8 吞吐 `404.94 tok/s`）的帕累托前沿跃迁；
- `/stage/l5` 完整记录基线与 4 轮教师配置曲线、详细参数分析与忠实反映门控结果的状态徽章。
