# M10 审计报告：全链路编排、MoE 嫁接与最终验收（`evoca.orchestrator`）

## 1. 模块范围与实现清单

本模块完成了 EVOCA M0–M10 全系统的端到端收官集成：

| 文件路径 | 核心职责 |
|---|---|
| [orchestrator.py](../../src/evoca/orchestrator.py) | 实现 `run_full_pipeline`（全链路顺序编排 `L1 -> L2 -> L3 -> L1(polish) -> L4 -> L5` + 跨阶段启停 vLLM 显存管理）、`export_champion_artifacts`、`set_stage_champion`（手动晋升/回滚）及全阶段状态注册 |
| [graft.py](../../src/evoca/stages/l4_arch/graft.py) | 实现 `Qwen3-0.6B` Dense-to-SparseMoE 嫁接实验：将 4 个均匀间隔 MLP 层（`[6, 13, 20, 27]`）上采样为 4 专家 Top-2 `Qwen3UpcycledMoE`，并执行 30 步 `0.5*CE + 0.5*KL` 自我蒸馏修复 |
| [archive.py](../../src/evoca/core/archive.py) | 使 `Archive()` 默认读取 `EVOCA_DB_PATH` 环境变量，确保全流程 E2E 测试与生产库 `runs/evoca.db` 彻底隔离互不污染 |
| [cli.py](../../src/evoca/cli.py) | 完整接入 `evoca evolve all`、`evoca promote <stage> <id>`、`evoca rollback <stage> <id>` |
| [test_m10_orchestrator.py](../../tests/unit/test_m10_orchestrator.py) | 验证全阶段状态、隔离库 `promote`/`rollback`、`evoca evolve all --iterations 1 --fake` 端到端链路以及 `Qwen3UpcycledMoE` 梯度反向传播 |
| [README.md](../../README.md) & [验收报告.md](../验收报告.md) | 完善中文项目主页与覆盖五阶段真实实验结果、资产清单与审计摘要的最终验收报告 |

---

## 2. `Qwen3-0.6B` MoE 上采样嫁接（Upcycling Graft）真实 GPU 实测

执行命令：`uv run python -m evoca.stages.l4_arch.graft --steps 30`  
结果落盘：[moe_graft_report.json](../../artifacts/l4/moe_graft_report.json)

| 阶段 | 模型结构 | 参数量（总 / 可训练） | TinyStories Val Loss | TinyStories PPL | 耗时 / 峰值显存 |
|---|---|---|---|---|---|
| 稠密基线 | `Qwen3-0.6B` (28 层 Dense) | `596,049,920` / 0 | `2.30859` | `10.060` | — |
| Step-0 嫁接 | `[6, 13, 20, 27]` 替换 4E Top-2 MoE | `709,312,512` / `151,011,328` | `2.33594` | `10.339` | — |
| **KL+CE 修复（30 步）** | 冻结骨干，微调 Router + 4E 专家 | `709,312,512` / `151,011,328` | **`2.26953`** | **`9.675`** | **`14.22 s` / `5,331.2 MiB`** |

**实验结论**：仅用 `14.22s` 与 `5.33 GB` 显存，30 步轻量 KL+CE 蒸馏即完全修复了 MoE 嫁接引入的路由冷启动扰动，使验证集困惑度由稠密基线的 `10.060` 进一步下降至 `9.675`。

---

## 3. 全量静态检查、测试、依赖审计与隐私隔离核查

### 3.1 测试与代码审查命令及实测结果
- **Ruff Lint / Format**：待本次文档写入后复跑确认全量通过。
- **Mypy 静态类型**：`Success: no issues found in 80 source files`
- **非 GPU 全量单元测试**：`uv run pytest -m "not gpu and not teacher and not e2e" -q` → **`45 passed, 5 deselected in 33.33s`**
- **Playwright E2E 浏览器测试**：`uv run pytest -m e2e -q` → **`1 passed, 49 deselected in 5.12s`**
- **隔离库全流程 CLI 实测**：`EVOCA_DB_PATH=runs/e2e_fake.db uv run evoca evolve all --iterations 1 --fake` 顺利跑通 `L1 -> L2 -> L3 -> L1(polish) -> L4 -> L5`，且确认 `runs/evoca.db` 保持 100% 真实实验记录未被污染。
- **Bandit 安全扫描**：`uv run bandit -r src -ll` → 扫描 **9,794 行**代码，**0 Medium / 0 High**。
- **`pip-audit` 依赖漏洞审计**：
  ```text
  Found 3 known vulnerabilities in 1 package
  Name       Version ID                  Fix Versions
  ---------- ------- ------------------- ------------
  setuptools 81.0.0  PYSEC-2026-3447     83.0.0
  setuptools 81.0.0  PYSEC-2026-3447     83.0.0
  setuptools 81.0.0  GHSA-xmj3-9gf7-h52w 84.1.0
  ```
  `torch (2.11.0+cu128)`、`torchvision (0.26.0+cu128)` 与本地包 `evoca (0.1.0)` 由独立 CUDA 索引/本地源码安装（pip-audit 跳过）；除 `setuptools 81.0.0` 外无其他已知漏洞依赖。

### 3.2 隐私与目录隔离核查
1. **文档与路径脱敏**：扫描全部 `docs/`、`src/`、`configs/`、`tests/`、`README.md`，将历史文档中的本机绝对路径全部替换为仓库相对链接或 `<PROJECT_ROOT>`；确认 Git 仓库中**零 API 密钥、零个人邮箱（全部提交使用 `Evoca Developer <evoca@local>`）、零私有 IP、零 `.env`/`runs/`/`models/` 敏感运行时文件**。
2. **工作区外文件检查**：M4–M10 全阶段运行期间通过 `env.sh` 强制隔离，项目外缓存目录（M3 前残留的 `~/.cache/sglang`、`~/.cache/flashinfer`、`~/.tilelang` 均停留在早期 M3 时间点 `2026-12-03 01:42–02:15`）此后无任何新增写入。
3. **GPU 空闲回收确认**：确认无残留推理进程，显存处于空闲安全水位。

---

## 4. Playwright 最终总览与教师调度截图

截图命令：`uv run python scripts/capture_screens.py --module m10`（1440px 宽，全页渲染）

### 4.1 五阶段进化总览看板（`/`）
![M10 五阶段系统进化总览](../screenshots/M10_overview.png)

### 4.2 外部教师调用与预算账本（`/teachers`）
![M10 外部教师调用明细](../screenshots/M10_teachers.png)

截图验证确认：
- 总览页五张卡片均展示 `runs/evoca.db` 中的真实实验冠军与指标（`L1: 0.7188`、`L2: 0.8104 已晋升`、`L3: 0.7479`、`L4: -2.0862 已晋升`、`L5: 174.2500`）；
- 教师页面忠实汇总 **49 次真实外部调用**、**743,591 tokens** 消耗与响应耗时分布。
