# M5 智能体框架与 L1 外部智能提示词进化审计报告

## 1. 设计要点
- **本地智能体基础设施（`src/evoca/agent/`）**：
  - [prompt.py](../../src/evoca/agent/prompt.py)：`PromptBundle` 结构化封装 `system_prompt`、`rules`、`few_shot`、`output_format`，支持统一系统消息渲染与 YAML 落盘。
  - [harness.py](../../src/evoca/agent/harness.py) & [loop.py](../../src/evoca/agent/loop.py)：支持 `direct` / `react` / `plan_then_act` 执行模式、原生 OpenAI `tool_calls` + 文本 JSON 工具解析回退、`reflection` / `self_check` 验证、以及 `self_consistency_n` 多数投票；并补齐尾轮工具执行后的强制最终回答与非原生调用角色兼容。
  - 内置工具（`src/evoca/agent/tools/`）：安全 AST 计算器（[calculator.py](../../src/evoca/agent/tools/calculator.py)，限制幂指数 `<=1000` 防 DoS）、沙箱 Python 执行（[python_exec.py](../../src/evoca/agent/tools/python_exec.py)）、PIL 局部裁剪放大（[image_crop.py](../../src/evoca/agent/tools/image_crop.py)）、字符串与日期精确操作（[text_ops.py](../../src/evoca/agent/tools/text_ops.py)），以及面向 L2 教师合成插件的沙箱隔离加载器 `SandboxPluginTool`。
- **L1 提示词进化阶段（[l1_prompt.py](../../src/evoca/stages/l1_prompt.py)）**：
  - 极简基线起步（`You are a helpful assistant.`），每轮将 ≤8 条真实失败轨迹和 Pareto 前沿喂给外部教师（`l1_propose.j2`），每第 3 轮自动触发双 Pareto 父代 `merge`。

---

## 2. 真实 5 轮 L1 进化实测结果（`agy` 教师 + `Qwen3-VL-4B-Instruct`）

运行命令：`uv run evoca evolve l1 --iterations 5 --teacher-budget 30`（`agy_opus` 返回退出码 3 后路由器自动回退至 `agy_neon` / `gemini-4-neon-high`，共消耗教师调用 10/30，含回退尝试；结束后 vLLM 正常停服，显存回落至 `1575 MiB`）。

| 候选 ID | 模式 / 教师 | Minibatch (8题) | Dev (200题) | `gsm8k` | `mbpp` | `tool_tasks` | `vision_synth` | Holdout | 门控结果 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `l1-baseline` | 基线 | 0.6250 | **0.7188** | 0.9333 | 0.7250 | 0.3500 | 0.8667 | **0.7500** | 初始冠军 |
| `l1-iter1-197466` | mutate (`gemini-4-neon-high`) | 0.6250 | 0.7084 | 0.9667 | 0.6750 | 0.3250 | 0.8667 | - | 未过门控（Δ=-0.0104, P=0.365） |
| `l1-iter2-9abc7c` | mutate (`gemini-4-neon-high`) | 0.6250 | **0.7354** | **0.9833** | 0.7000 | **0.4250** | 0.8333 | - | 未过严格统计门控（Δ=+0.0166, P=0.693 < 0.90） |
| `l1-iter3-b74c83` | merge (`gemini-4-neon-high`) | 0.5000 | 0.7146 | 0.9667 | **0.7500** | 0.3250 | 0.8167 | - | 未过门控（Δ=-0.0041, P=0.403） |
| `l1-iter4-d545a0` | mutate (`gemini-4-neon-high`) | 0.3750 | - | - | - | - | - | - | Minibatch 剪枝（0.375 < 0.495） |
| `l1-iter5-a98780` | mutate (`gemini-4-neon-high`) | 0.3750 | - | - | - | - | - | - | Minibatch 剪枝（0.375 < 0.495） |

### 诚实分析（为何本轮未触发严格门控晋升）
1. **分套件权衡明显**：`l1-iter2-9abc7c` 实际上将整体 Dev 从 `0.7188` 提升至 `0.7354`（+1.66%，`gsm8k` 升至 `98.3%`、`tool_tasks` 升至 `42.5%`），但因同时要求纯视觉题输出较长核验步骤导致 `vision_synth` 轻微回落（`-3.3%`），配对 Bootstrap 置信度为 `0.693`，被 `P >= 0.90` 的严格防过拟合门控拦下。
2. **纯提示词对计算/高分辨小字任务存在能力天花板**：大整数乘法与 800×800 图像小字受限于无工具直出与 `image_max_pixels=200704` 默认像素上限，这正好印证了进入 **L2 Harness 与工具进化**（调用 `calculator`、`text_ops`、`python_exec`、`image_crop` 及放开像素配置）的必要性。

---

## 3. 安全与人工代码审计清单
| 检查项 | 状态 | 说明 |
| :--- | :--- | :--- |
| 计算器防 DoS | 通过 | `CalculatorTool` 限制表达式 ≤300 字符且幂指数 `<=1000`（单测验证 `9 ** 9999` 被拒绝） |
| 代码与插件工具沙箱隔离 | 通过 | `PythonExecTool` 与 `SandboxPluginTool` 全部经由 `core.sandbox.run_python` 运行 |
| 图像裁剪路径隔离 | 通过 | `ImageCropTool` 输入与输出路径均经 `safe_join` 限制在项目内 |
| Bandit 静态扫描 | 通过 | 扫描 4,936 行代码，0 个中高危问题 |

---

## 4. 测试与校验真实输出摘录
- `uv run ruff check src tests`: `All checks passed!`
- `uv run ruff format --check src tests`: `61 files already formatted`
- `uv run mypy src/evoca`: `Success: no issues found in 52 source files`
- `uv run pytest -m "not gpu and not teacher and not e2e" -q`: `22 passed, 3 deselected in 4.75s`（含 `test_l1_prompt_stage_promotes_with_mock_teacher_and_fake_llm` 证明引擎可稳定晋升）
- `uv run bandit -r src -ll`: `No issues identified.`

---

## 5. 可视化校验截图
![M5 L1 提示词进化阶段页](../screenshots/M5_l1_stage.png)

---

## 6. 问题与修复
- 发现初始 `minibatch <= champ_mini` 剪枝策略对 8 题离散平局过于激进，修正为 `mini_res.mean < champ_mini.mean - 0.13` 后第 1–3 轮候选均正常进入完整 `dev` 评测，第 4–5 轮显著退化候选则快速剪枝。
- 发现外部教师主用后端 `agy_opus` 当前环境退出码 3，`TeacherRouter` 自动无缝回退至 `agy_neon`（`gemini-4-neon-high`）完成全部 5 轮提案。
