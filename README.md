# EVOCA：外部智能驱动的五阶段递归自我改进（RSI）系统

EVOCA 是一套面向单卡本地算力（RTX 5070 Ti 16GB）的五阶段递归自我改进工程系统：利用外部强智能体（`agy` CLI / OpenAI / Anthropic）作为**教师（Teacher）**，持续进化本地智能体与 Qwen3 多模态模型的五大核心层级：

1. **L1 提示词与规则进化**：优化系统提示词、格式规范与 Few-shot 示例。
2. **L2 Harness 与工具进化**：优化 ReAct / Plan-then-Act / Self-Consistency 编排并合成沙箱验证过的工具插件。
3. **L3 模型权重 RSI**：基于 ReST-EM / STaR + 教师蒸馏，使用 QLoRA（4bit NF4，冻结视觉塔）迭代本地 `Qwen3-VL-4B-Instruct` 权重。
4. **L4 基础架构自优化**：在固定墙钟预算下进化 Transformer / GQA / MLA / MoE / Mamba / Gated DeltaNet 架构与新型 Block。
5. **L5 AI Infra 与算子优化**：针对 vLLM / SGLang 推理参数压测寻优，并由教师生成、验证和基准测试 Triton Kernel。

## 快速环境加载

本项目所有缓存、虚拟环境、模型、浏览器与临时文件严格隔离在项目根目录内。执行任何命令前请先加载环境变量：

```bash
source scripts/env.sh
uv run evoca doctor
```
