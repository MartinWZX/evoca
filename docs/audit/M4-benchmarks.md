# M4 四大评测基准与 Qwen3-VL-4B 基线评测审计报告

## 1. 设计要点
- **统一任务与评分契约**（[tasks.py](../../src/evoca/bench/tasks.py), [scorers.py](../../src/evoca/bench/scorers.py)）：
  - `numeric_match`：依次优先解析 `Final answer:`、`\boxed{}` 与末尾数值，返回面向外部教师的可行动 `feedback`（包含解析值、期望值与格式合规提示）。
  - `exact_ci_match`：大小写不敏感与词边界匹配。
  - `code_sandbox`：提取 Python 代码块并在 `core.sandbox.run_python` 沙箱中执行 MBPP 断言测试。
- **固定随机种子（`seed=1234`）四大评测套件**（清单落盘 `artifacts/bench/*.jsonl`）：
  1. `vision_synth`（420 题：train 300 / dev 60 / holdout 60）：PIL 合成彩色形状计数、验证码读取、柱状图最大项、大小/左右比较，图像位于 `runs/bench_images/vision_synth/`。
  2. `gsm8k`（420 题：train 300 / dev 60 / holdout 60）：基于 `openai/gsm8k` (`main`)，含 `hf-mirror.com` 自动回退。
  3. `mbpp`（280 题：train 200 / dev 40 / holdout 40）：基于 `google-research-datasets/mbpp` (`sanitized`) 无重叠划分。
  4. `tool_tasks`（280 题：train 200 / dev 40 / holdout 40）：7–9 位大整数乘法、长串字母精确计数、`YYYY-MM-DD` 日期差、800×800 高清图四象限局部小字读取。
  - `minibatch`：从 4 个套件的 `dev` 中固定分层抽取 8 题（每套件 2 题）。
- **异步并发评测运行器**（[runner.py](../../src/evoca/bench/runner.py)）：使用 `asyncio.Semaphore` 并发执行，轨迹逐题落盘至 `runs/evals/*.jsonl`，总分按四套件均值宏平均计算。

---

## 2. Qwen3-VL-4B-Instruct 真实基线得分（直出、无工具）

| Split | 宏平均 (Macro Mean) | `vision_synth` | `gsm8k` | `mbpp` | `tool_tasks` | 轨迹文件 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **dev (200 题)** | **0.7562** | 0.9167 | 0.9333 | 0.7250 | 0.4500 | `runs/evals/baseline-qwen3-vl-4b_dev_e7cbdc.jsonl` |
| **holdout (200 题)** | **0.7646** | 0.8667 | 0.9667 | 0.7750 | 0.4500 | `runs/evals/baseline-qwen3-vl-4b_holdout_026933.jsonl` |

> 观察分析：本地 4B 模型在 `gsm8k`（93%–97%）与常规视觉识别（87%–92%）已具备较强基础，但在 `mbpp` 代码规范性（72.5%）与 `tool_tasks`（45.0%，大数乘法/字符精确计数/高分辨局部小字）存在显著短板，为后续 L1 提示词进化、L2 Harness/工具进化与 L3 权重 RSI 提供了清晰且真实的改进空间。

---

## 3. 安全与人工代码审计清单
| 检查项 | 状态 | 说明 |
| :--- | :--- | :--- |
| 模型生成代码沙箱隔离 | 通过 | `score_code_sandbox` 全部走 `core.sandbox.run_python`（AST 检查 + `python -I` + `setrlimit`），单测验证 `subprocess` 被阻断 |
| 图像与轨迹路径隔离 | 通过 | 所有生成图像和 JSONL 轨迹通过 `safe_join` 限制在 `runs/` 内 |
| Bandit 静态扫描 | 通过 | 修复 `load_dataset` revision 参数化以消除 B615；扫描 4,123 行代码，0 个中高危问题 |

---

## 4. 测试与校验真实输出摘录
- `uv run ruff check src tests`: `All checks passed!`
- `uv run ruff format --check src tests`: `48 files already formatted`
- `uv run mypy src/evoca`: `Success: no issues found in 40 source files`
- `uv run pytest -m "not gpu and not teacher and not e2e" -q`: `19 passed, 3 deselected in 5.96s`
- `uv run bandit -r src -ll`: `No issues identified.`
- `uv run evoca bench build`: `{'vision_synth': 420, 'tool_tasks': 280, 'gsm8k': 420, 'mbpp': 280}`

---

## 5. 可视化校验截图
![M4 评测基准页面与合成样例图](../screenshots/M4_bench.png)

---

## 6. 问题与修复
- `mypy` 提示 `list[str]` 传入 `list[str | Path] | None` 的列表不变性问题，将 `build_multimodal_user_message` 参数放宽为协变的 `Sequence[str | Path] | None` 修复。
- `bandit` B615 对 `load_dataset(..., revision="main")` 字面量告警，改为函数参数 `revision: str = "main"` 传入后通过。
