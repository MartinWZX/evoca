# M1 进化核心引擎与外部教师层审计报告

## 1. 设计要点
- **核心进化引擎（`src/evoca/core/`）**：
  - [types.py](../../src/evoca/core/types.py)：定义 `Candidate`、`EvalResult`、`ProposalContext`、`GateDecision`、`Stage` 协议，统一覆盖 L1–L5 五个阶段。
  - [archive.py](../../src/evoca/core/archive.py)：基于 SQLite WAL 模式的持久化存档（`runs/evoca.db`），管理 `candidates`、`evals`、`champions`、`events`、`teacher_calls`，并实现 GEPA 风格的逐任务 Pareto 前沿父代采样（`select_pareto_parents`）。
  - [gate.py](../../src/evoca/core/gate.py)：实现 `PairedBootstrapGate`（dev 提升 ≥ δ、配对 bootstrap 1000 次 P(diff>0) ≥ 0.90、holdout 退化 ≤ 0.02）与面向 L5 的 `ConstrainedGate`。
  - [engine.py](../../src/evoca/core/engine.py)：`EvolutionLoop` 实现基线初始化 → Pareto 选父代 → 外部教师提案 → 本地物化 → Minibatch 剪枝 → Full Dev → 统计门控 → Holdout 复核 → 晋升冠军的完整闭环。
  - [sandbox.py](../../src/evoca/core/sandbox.py)：`run_python` 先执行静态 AST 拒绝表检查（禁止 `subprocess`、`socket`、`ctypes`、`os.system`、`shutil.rmtree`、`eval`/`exec`、`../` 及外部系统路径），再在 `runs/sandbox/<uuid>/` 下以 `python -I`、脱敏环境变量和 `resource.setrlimit` 限额运行。
  - [gpu.py](../../src/evoca/core/gpu.py) & [budget.py](../../src/evoca/core/budget.py)：单卡 `fcntl` 文件互斥锁 `GpuLease` 与调用/Token 双维度 `BudgetTracker`。
- **外部教师层（`src/evoca/teachers/`）**：
  - [cli_agent.py](../../src/evoca/teachers/cli_agent.py)：支持 `agy` / `claude` / `pi` 预设，调用 `agy` 时固定工作目录 `runs/teacher_ws/`，启用 `--disable-slash-commands`、`--sandbox`、`--mode plan`、`--json-schema`，严禁 `--dangerously-skip-permissions`。
  - **教师侧防写守卫**：所有发往 CLI 教师的提示词自动注入「只作为顾问回答、禁止读写文件/执行命令」前缀；每次调用前后对 `src/`、`configs/`、`artifacts/` 文件元数据（`mtime_ns`, `size`）做快照比对，发现改动即记录错误日志、标记 `status="integrity_violation"` 并丢弃回复。
  - [router.py](../../src/evoca/teachers/router.py) & [schemas.py](../../src/evoca/teachers/schemas.py) & [cache.py](../../src/evoca/teachers/cache.py)：支持按角色路由与 Fallback、SHA-256 SQLite 缓存、Pydantic JSON Schema 校验及最多 2 次错误反馈自愈重试，内置 8 个 Jinja2 提示词模板（`src/evoca/teachers/prompts/*.j2`）。

---

## 2. 实测结论：`agy` CLI 行为校验
1. **`--mode plan` + `--json-schema` 实测**：在 `runs/teacher_ws/` 执行 `agy -p "..." --model gemini-4-carbon-low --output-format json --disable-slash-commands --sandbox --mode plan --json-schema '...' --print-timeout 60s`，返回 `status: "SUCCESS"` 及合法 `structured_output: {"msg": "plan-ok", "ok": true}`（耗时 4.98s），已固定启用 `--mode plan`。
2. **`--input-format stream-json` 实测**：提示缺少 `"event"` 字段包装，因此按计划采用 95k 字符长度截断并输出 warning 日志的稳健策略。

---

## 3. 安全与人工代码审计清单
| 检查项 | 状态 | 说明 |
| :--- | :--- | :--- |
| 密钥不进日志和 Git | 通过 | 沙箱环境变量清空所有 Key/Token；日志经脱敏过滤器处理 |
| 子进程均设超时 | 通过 | `CliAgentTeacher` 设 `asyncio.wait_for` 超时并强杀子进程；`sandbox.py` 设 `timeout` 与 `RLIMIT_CPU` |
| 教师生成代码仅限沙箱执行 | 通过 | `sandbox.run_python` 含 AST 拒绝表 + `python -I` + `setrlimit` |
| 路径限制在项目根目录 | 通过 | `Archive`、`TeacherCache`、`sandbox`、`CliAgentTeacher` 全部经过 `safe_join` |
| GPU 锁必然释放 | 通过 | `GpuLease.__exit__` 在 `finally` 中 `LOCK_UN` 并关闭文件句柄 |
| 外部调用预算上限 | 通过 | `BudgetTracker` 拦截超额调用并抛出 `BudgetExceeded` |
| Bandit 静态扫描 | 通过 | `uv run bandit -r src -ll` 扫描 2,318 行代码，0 个中高危问题 |

---

## 4. 测试与校验真实输出摘录
- `uv run ruff check src tests`: `All checks passed!`
- `uv run ruff format --check src tests`: `27 files already formatted`
- `uv run mypy src/evoca`（`evoca.core.*` 与 `evoca.teachers.*` 开启 `strict = true`）: `Success: no issues found in 24 source files`
- `uv run pytest -m "not gpu and not teacher and not e2e" -q`: `10 passed, 1 deselected in 2.65s`（覆盖引擎晋升、Pareto 采样、统计/约束门控、沙箱阻断与超时、GPU 锁互斥、预算/缓存/Schema 修复重试、完整性守卫阻断篡改）
- `uv run pytest -m teacher tests/integration/test_m1_live_agy.py -v`: `1 passed in 18.93s`（真实调用 `agy` `gemini-4-carbon-low` 返回结构化 JSON）
- `uv run bandit -r src -ll`: `No issues identified.`

---

## 5. 可视化截图
M2 阶段构建 Dashboard 后已补拍外部教师调用与统计页面截图：

![M1 外部教师调用统计](../screenshots/M2_teachers.png)

## 6. 问题与修复
- `mypy` 严格模式下 `CliAgentTeacher._parse_stdout` 对 `data.get("usage")` 二次调用推断联合类型报错，提取局部 `maybe_usage` 并做 `isinstance(..., dict)` 收窄后通过。
- `bandit` B701 对 Jinja2 `autoescape=False` 告警，改为 `select_autoescape(["html", "xml"])` 后清零告警。
