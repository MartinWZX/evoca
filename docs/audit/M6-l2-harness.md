# M6 L2 本地智能体 Harness 与工具合成进化审计报告

## 1. 设计要点
- **L2 Harness 与工具进化阶段**（[l2_harness.py](../../src/evoca/stages/l2_harness.py)）：
  - 基于 L1 冠军 `PromptBundle`（[champion.yaml](../../artifacts/l1/champion.yaml)），从 `direct` 无工具基线出发，进化 `HarnessSpec`（执行模式、最大步数、工具集、反思/校验、采样温度、最大 Token 与图像分辨率像素上限 `image_max_pixels`）。
  - **教师合成工具四道安全流水线**（`validate_and_register_tool`）：
    1. 工具名正则校验（`^[a-z][a-z0-9_]{1,36}$`）；
    2. 源码与单测双 AST 拒绝表检查（`check_ast_safety`）；
    3. 临时沙箱目录执行 `ruff check`；
    4. 在 `core.sandbox.run_python` 中执行教师提供的断言单元测试；通过后持久化至 `artifacts/l2/tools/<name>.py` 与 `.meta.json`，运行期一律封装为 `SandboxPluginTool` 在独立子进程沙箱中执行。

---

## 2. 真实 5 轮 L2 进化实测结果（`agy` 教师 + `Qwen3-VL-4B-Instruct`）

总计产生 5 个外部教师提案（含 3 个通过全部安全与沙箱单测的新工具插件），并实现**显著统计门控晋升**（结束后 vLLM 自动停服，显存回落至 `1441 MiB`）：

| 候选 ID | 模式 | 启用工具（*为教师新合成并通过沙箱*） | Dev (200题) | Holdout (200题) | 分套件详情（Dev / Holdout） | 门控结果 |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| `l2-baseline` | `direct` | `[]` | 0.7250 | 0.7396 | Dev: gsm 0.933 / mbpp 0.725 / tool 0.375 / vis 0.867<br/>Hold: gsm 0.967 / mbpp 0.775 / tool 0.400 / vis 0.817 | 初始基线 |
| `l2-iter1-c6eccc` | `react` | `image_crop`, `calculator`, `spatial_item_counter`* | 0.7521 | - | Dev: gsm 0.983 / mbpp 0.675 / tool 0.550 / vis 0.800 | 未过门控（P=0.707 < 0.90） |
| **`l2-iter1-5ce752`** | **`plan_then_act`** | `image_crop`, `visual_observation_verifier`*, `calculator`（+`reflection`, `image_max_pixels=602112`） | **0.8104** (+8.54%) | **0.8375** (+9.79%) | Dev: gsm **0.967** / mbpp **0.800** / tool **0.625** / vis **0.850**<br/>Hold: gsm **0.983** / mbpp **0.800** / tool **0.700** / vis **0.867** | **通过全部门控，晋升新冠军** |
| `l2-iter2-f9762a` | `direct` | `grid_count_aggregator`* | 0.7646 | - | Dev: gsm 0.967 / mbpp 0.775 / tool 0.450 / vis 0.867 | 未超越新冠军 |
| `l2-iter3-d81c68` | `plan_then_act` | `calculator`, `python_exec` | - (mini 0.50) | - | Minibatch 剪枝（0.50 < 0.62） | 剪枝跳过 |
| `l2-iter4-30038d` | `direct` | `[]` | 0.7479 | - | Dev: gsm 0.950 / mbpp 0.725 / tool 0.450 / vis 0.867 | 未超越新冠军 |

### 教师合成并通过沙箱验证的新工具资产
1. [spatial_item_counter.py](../../artifacts/l2/tools/spatial_item_counter.py)：空间网格去重与颜色/形状精确计数辅助工具。
2. [visual_observation_verifier.py](../../artifacts/l2/tools/visual_observation_verifier.py)：视觉观察结构化校验工具（纳入冠军 `l2-iter1-5ce752`）。
3. [grid_count_aggregator.py](../../artifacts/l2/tools/grid_count_aggregator.py)：网格分块计数聚合工具。

冠军配置已落盘至 [champion.yaml](../../artifacts/l2/champion.yaml)，`tool_tasks` 在未见过的 Holdout 上从 **0.400 跃升至 0.700（+30.0%）**，四大套件全线提升。

---

## 3. 安全与人工代码审计清单
| 检查项 | 状态 | 说明 |
| :--- | :--- | :--- |
| 教师合成工具防恶意代码 | 通过 | 单元测试验证 `import subprocess` 工具被 `check_ast_safety` 拦截；全部 3 个真实合成工具均通过 AST + Ruff + 沙箱断言 |
| 工具运行期隔离 | 通过 | 所有插件通过 `SandboxPluginTool` 在 `python -I` + `setrlimit` 独立子进程执行 |
| Bandit 静态扫描 | 通过 | 扫描 5,165 行代码，0 个中高危问题 |

---

## 4. 测试与校验真实输出摘录
- `uv run ruff check src tests`: `All checks passed!`
- `uv run ruff format --check src tests`: `63 files already formatted`
- `uv run mypy src/evoca`: `Success: no issues found in 53 source files`
- `uv run pytest -m "not gpu and not teacher and not e2e" -q`: `24 passed, 3 deselected in 5.03s`
- `uv run bandit -r src -ll`: `No issues identified.`

---

## 5. 可视化校验截图
![M6 L2 Harness 与工具进化阶段页](../screenshots/M6_l2_stage.png)

---

## 6. 问题与修复
- L2 第 2 轮发现 `high` 档外部教师在同时编写工具代码与单测时偶发超过 `150s` 超时（且 `agy_opus` 返回 429 余额不足）；将 [teachers.yaml](../../configs/teachers.yaml) 主路由调整为 `gemini-4-neon-medium` / `gemini-4-carbon-medium`（超时放宽至 `240s`）后，续跑 4 轮实现 `4/4` 零超时稳定返回并产出显著晋升冠军。
