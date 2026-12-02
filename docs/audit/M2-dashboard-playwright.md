# M2 中文可视化 Dashboard 与 Playwright 自动化校验审计报告

## 1. 设计要点
- **全中文 FastAPI + Jinja2 + Chart.js 面板**（[app.py](../../src/evoca/dashboard/app.py)）：
  - 前端静态资源完全本地化：`chart.umd.min.js`（212,619 字节）保存在 `src/evoca/dashboard/static/vendor/`，不依赖外网 CDN。
  - 页面覆盖：`/` 总览（5 阶段卡片 + 冠军分数演进时间线 + 事件流）、`/stage/{l1..l5}`（Dev 分数曲线 + 冠军与父代 Diff + 候选表与教师 Rationale + 演示迭代按钮）、`/bench`、`/teachers`、`/infra`、`/doctor`、`/runs/{id}`、`/logs/view`。
  - 演示交互接口：`POST /api/demo/run?stage=lX` 在独立隔离库 `runs/m2_demo.db` 中真实运行 2 轮 `EvolutionLoop` + `MockTeacher`，前端点击 `data-testid="run-demo-l1"` 后自动轮询并刷新渲染结果。
- **Playwright 自动化截图与 E2E 测试**：
  - Playwright Chromium 浏览器二进制严格安装在项目内 `.cache/ms-playwright/`。
  - 编写通用截图脚本 [capture_screens.py](../../scripts/capture_screens.py)（1440×900 全页截图）及端到端测试 [test_m2_dashboard.py](../../tests/e2e/test_m2_dashboard.py)。

---

## 2. 安全与人工代码审计清单
| 检查项 | 状态 | 说明 |
| :--- | :--- | :--- |
| 日志与图片访问路径越界防护 | 通过 | `/logs/view` 与 `/bench/image/` 均使用 `safe_join` 严格限制在 `runs/` 内，单测验证 `../pyproject.toml` 返回 `403` |
| 子进程启动与回收 | 通过 | `capture_screens.py` 与 E2E 测试在 `finally` 中 `terminate()` + `kill()` 回收 uvicorn 子进程 |
| Bandit 静态扫描 | 通过 | `uv run bandit -r src -ll` 扫描 2,738 行代码，0 个中高危问题 |

---

## 3. 测试与校验真实输出摘录
- `uv run ruff check src tests`: `All checks passed!`
- `uv run ruff format --check src tests`: `31 files already formatted`
- `uv run mypy src/evoca`: `Success: no issues found in 26 source files`
- `uv run pytest -m "not gpu and not teacher and not e2e" -q`: `11 passed, 2 deselected in 3.11s`
- `uv run pytest -m e2e tests/e2e/test_m2_dashboard.py -v`: `1 passed in 16.49s`
- `uv run python scripts/capture_screens.py --module m2`: 成功生成 5 张 1440px 宽 PNG 截图。

---

## 4. 可视化操作与结果截图

### 4.1 总览页（点击 L1 演示后）
![M2 总览页](../screenshots/M2_overview.png)

### 4.2 L1 阶段页操作前与点击「运行演示迭代」后
![M2 L1 演示前](../screenshots/M2_demo_l1_before.png)
![M2 L1 演示后](../screenshots/M2_demo_l1_after.png)

### 4.3 环境诊断页（补拍 M0）与外部教师统计页（补拍 M1）
![M2 环境诊断](../screenshots/M2_doctor.png)
![M2 外部教师统计](../screenshots/M2_teachers.png)

---

## 5. 问题与修复
- 宿主机环境配置了 SOCKS 代理，`httpx` 初始缺少 `socksio` 导致下载 Chart.js 报错；通过 `uv add "httpx[socks]>=0.28.0"` 解决，同时确保 `OpenAICompatTeacher` / `AnthropicTeacher` / `LocalLLM` 在代理环境下均可正常使用。
- 截图脚本与 E2E 测试使用独立 `EVOCA_DB_PATH=runs/m2_demo.db`，避免演示数据污染后续真实阶段进化的 `runs/evoca.db`。
