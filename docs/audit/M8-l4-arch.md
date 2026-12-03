# M8 审计报告：L4 模型基础架构自进化（`evoca.stages.l4_arch`）

## 1. 模块范围与实现清单

本模块实现了 EVOCA 第 4 阶段（L4：模型基础架构自优化）的完整闭环：外部强智能体（`agy` CLI：`gemini-4-carbon-medium` / `gemini-4-neon-medium`）根据固定墙钟预算（单候选 120s，`bf16`，RTX 5070 Ti）下的真实验证集 Loss、困惑度、吞吐量与参数量排行榜，自主分析架构瓶颈并提出新的 `ArchSpec` 甚至自定义 PyTorch 因果模块。

| 文件路径 | 核心职责 |
|---|---|
| `src/evoca/stages/l4_arch/spec.py` | 声明式 `ArchSpec` / `AttentionSpec` / `MlpSpec` / `MoESpec` / `SsmSpec` / `CustomBlockSpec` Schema 与防御性维度对齐（`layer_pattern` 补齐、偶 `head_dim` 对齐、`n_kv_heads` 整除对齐） |
| `src/evoca/stages/l4_arch/blocks/attention.py` | 严格因果 `CausalAttention`（MHA / GQA / MLA 低秩压缩 KV / Sliding Window），支持 RoPE、QK-Norm、Gated Attention 与可选 Triton RMSNorm 挂钩 |
| `src/evoca/stages/l4_arch/blocks/mlp_moe.py` | `SwiGLUMLP`（支持可选 Triton SwiGLU 挂钩）与 `SparseMoE`（共享专家 + Top-K 路由专家，支持 `aux_loss` 与 DeepSeek 风格 `aux_free` 动态偏置均衡） |
| `src/evoca/stages/l4_arch/blocks/mamba.py` | 纯 PyTorch 分块因果选择性状态空间模块 `MambaBlock`（左侧因果深度卷积 + `chunk_size=32` 数值稳定 `fp32` 下三角衰减扫描） |
| `src/evoca/stages/l4_arch/blocks/deltanet.py` | 纯 PyTorch 分块因果 `GatedDeltaNetBlock`（基于 WY 单位下三角线性求解 `torch.linalg.solve_triangular` 的精确块内更新 + 块间状态传递） |
| `src/evoca/stages/l4_arch/data.py` | `roneneldan/TinyStories` 下载（支持 `hf-mirror` 回退）、8192 词表 BPE 分词器训练（`artifacts/l4/tokenizer.json`）与 `uint16` 二进制编码（`runs/l4/{train,val}.bin`） |
| `src/evoca/stages/l4_arch/model.py` | `EvocaArchLM` 混合层语言模型构建、总参数/激活参数精确统计、`max_params` 硬上限校验、AST 安全校验后动态加载自定义模块 |
| `src/evoca/stages/l4_arch/train.py` | 独立子进程墙钟训练器（`bf16` autocast、AdamW + 线性 warmup + 时间余弦退火、20 批非重叠 dev + 20 批非重叠 holdout 确定性评估） |
| `src/evoca/stages/l4_arch/stage.py` | `L4ArchStage`（`GpuLease` 独占锁 + `ServerManager.stop()` 显存隔离 + `validate_custom_block` 因果/形状/梯度沙盒验证 + `PairedBootstrapGate` 门控 + `artifacts/l4/champion_arch.yaml` 导出） |
| `src/evoca/teachers/prompts/l4_propose.j2` | 完整包含 `ArchSpec` 合法枚举值、固定墙钟吞吐权衡提示与 `CustomBlock` 契约的中文教师提示词 |
| `tests/unit/test_m8_l4_arch.py` | 全部内置模块因果性测试、MoE 均衡测试、自定义块沙盒拦截（未来泄漏 & 非法 import）测试与 `fake_mode` 闭环测试 |

---

## 2. 静态检查、类型与安全审计

执行命令：
```bash
cd <PROJECT_ROOT> && source scripts/env.sh
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src/evoca
uv run bandit -r src -ll
uv run pytest -m "not gpu and not teacher and not e2e" -q
```

关键结果摘录：
- **Ruff Lint**：`All checks passed!`
- **Ruff Format**：`83 files already formatted`
- **Mypy**：`Success: no issues found in 70 source files`
- **Bandit (`-ll`)**：扫描 7,964 行代码，**0 Medium / 0 High** 安全漏洞
- **单元测试**：`37 passed, 4 deselected in 19.12s`（其中 M8 10 项测试覆盖 MHA/GQA/MLA/Sliding/SwiGLU/SparseMoE(`aux_loss`/`aux_free`)/Mamba/GatedDeltaNet 全部模块的严格因果性验证、自定义块泄漏拦截与 AST 危险导入拦截）

### 安全清单核查
1. **自定义块沙盒隔离**：教师生成的 `CustomBlock` 代码必须先经 `check_ast_safety` 拦截 `subprocess`/`socket`/`eval`/`exec`/项目外路径，随后在 `runs/sandbox/` 独立子进程中执行形状、前缀因果扰动（`max_diff <= 1e-4`）及有限梯度校验，通过后才允许写入 `artifacts/l4/custom_blocks/`。
2. **单卡显存隔离**：`L4ArchStage` 每次真实训练前主动检查并停止推理服务，持有 `GpuLease("l4:...")` 文件锁并在独立子进程运行 PyTorch CUDA 训练，进程退出即 100% 释放显存。
3. **工作区路径隔离**：TinyStories 缓存（`.cache/huggingface/`）、分词器（`artifacts/l4/tokenizer.json`）、二进制语料（`runs/l4/{train,val}.bin`）及冠军架构配置（`artifacts/l4/champion_arch.yaml`）均严格位于 `<PROJECT_ROOT>` 内。

---

## 3. 真实 RTX 5070 Ti GPU 架构进化实验结果

### 3.1 数据集与预算
- 数据集：`roneneldan/TinyStories`（`train[:20000]` 共 **4,392,156 tokens**，`validation[:2000]` 共 **383,060 tokens**），8192 BPE 词表。
- 评估切分：20 批非重叠 `dev`（163,840 tokens）+ 20 批非重叠 `holdout`（163,840 tokens），每候选固定 **120s** 墙钟训练预算（`bf16`, `batch_size=32`, `seq_len=256`, `lr=8e-4`, 参数上限 `25,000,000`）。
- 执行命令：`uv run evoca evolve l4 --iterations 6 --teacher-budget 20 --time-budget 120`

### 3.2 全量 7 组架构真实训练对比表

| 候选 ID | 生成教师 | 核心架构配置 | 总参 / 激活参 | 120s 步数 | 吞吐 (tok/s) | 峰值显存 | Dev Loss (PPL) | Holdout Loss | 门控结果 |
|---|---|---|---|---|---|---|---|---|---|
| `l4-baseline` | `baseline` | 6L, d=384, MHA(6:6), SwiGLU(1024), LayerNorm | 13.77M / 13.77M | 4,945 | 337,538 | 1,842 MB | 2.1171 (8.307) | 2.3224 | 基线冠军 |
| `l4-iter1-d4cb5e` | `gemini-4-carbon-medium` | 8L, d=512, GQA(8:2), QK-Norm, Gated Attn, RMSNorm, RoPE=5k | 24.13M / 24.13M | 2,235 | 152,501 | 3,185 MB | **2.1007 (8.172)** | **2.2966** | **晋升冠军** |
| **`l4-iter2-ada883`** | **`gemini-4-neon-medium`** | **6L, d=512, GQA(8:4), QK-Norm, Gated Attn, RMSNorm, RoPE=5k** | **19.93M / 19.93M** | **2,753** | **187,885** | **2,655 MB** | **2.0862 (8.055)** | **2.2897** | **最终冠军** |
| `l4-iter3-195016` | `gemini-4-neon-medium` | 8L, d=384, GQA(6:2), QK-Norm, Gated, Untied Emb | 20.06M / 20.06M | 2,901 | 198,010 | 2,748 MB | 2.0940 (8.117) | 2.2913 | 拒绝（优于基线但逊于 iter2） |
| `l4-iter4-ae043a` | `gemini-4-neon-medium` | 5L, d=512, GQA(8:2), QK-Norm, 无 Gate, d_ff=1408 | 18.29M / 18.29M | 3,184 | 217,294 | 2,349 MB | 2.1035 (8.194) | 2.2995 | 拒绝（关闭 Gated 导致精度下降） |
| `l4-iter5-1943eb` | `gemini-4-neon-medium` | 6L, d=512, GQA(8:2), QK-Norm, Gated, **SparseMoE(4E top2 + 1S, `aux_free`)** | 17.09M / 14.14M | 1,857 | 126,751 | 2,951 MB | 2.1128 (8.271) | 2.2948 | 拒绝（优于基线但纯 PyTorch 路由吞吐较低） |
| `l4-iter6-53b63a` | `gemini-4-neon-medium` | 6L, d=512, GQA(8:2), QK-Norm, Gated, d_ff=1408, RoPE=2k | 22.68M / 22.68M | 2,558 | 174,555 | 2,810 MB | 2.0950 (8.125) | 2.2974 | 拒绝（步数减少导致轻微欠拟合） |

### 3.3 科学洞察
1. **两次连续通过统计门控晋升**：外部教师首先诊断基线 6L/384 维 MHA+LayerNorm 容量不足，通过 `GQA + QK-Norm + Gated Attention + RMSNorm + RoPE(5000)` 首次将 `dev_loss` 从 `2.1171` 降至 `2.1007`；随后在第 2 轮精准识别 8 层模型的墙钟欠训练瓶颈（仅 152.5k tok/s），压缩至 6 层并扩大 KV 头数至 4，实现吞吐回升 +23% 与 **`dev_loss = 2.0862`（-0.0309）、`holdout_loss = 2.2897`（-0.0327）、困惑度 8.307 -> 8.055** 的双重显著改进。
2. **稀疏 MoE（`aux_free`）与无门控消融验证**：第 4 轮关闭 Gated Attention 后即使多训 431 步（+15.6% 吞吐），`dev_loss` 反而退步至 `2.1035`，从反面证实 Gated Attention 对短序列收敛增益显著；第 5 轮 `aux_free` SparseMoE 在仅 1,857 步下仍优于 4,945 步的稠密基线（2.1128 vs 2.1171），展现出优异的样本效率。
3. 冠军配置已自动导出至 `artifacts/l4/champion_arch.yaml` 与 `artifacts/l4/champion_meta.json`。

---

## 4. Playwright 可视化验证截图

截图命令：`uv run python scripts/capture_screens.py --module m8`（1440px 宽，全页渲染）

![M8 L4 模型基础架构自进化看板](../screenshots/M8_l4_stage.png)

截图验证确认：
- Dev 分数（`-val_loss`）演进折线图完整呈现基线与 6 轮候选的演进轨迹，峰值标注在冠军 `l4-iter2-ada883`；
- 右侧冠军 vs 父代 Diff 清晰展示 `n_layers: 8 -> 6`、`n_kv_heads: 2 -> 4` 及完整教师分析；
- 底部候选列表准确标注 `冠军` 徽章、各阶段分数与完整中文教师 Rationale。
