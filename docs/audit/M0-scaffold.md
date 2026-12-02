# M0 脚手架与环境基线审计报告

## 1. 设计要点
- **包管理与 CUDA 索引**：通过 `uv` 管理 Python 3.12 虚拟环境与依赖锁文件，使用 PyTorch CUDA 12.8 索引安装 `torch==2.11.0+cu128` 与 `transformers==5.25.0`、`trl==1.19.0`、`peft==0.22.0`、`bitsandbytes==0.50.2`。
- **绝对目录隔离**：编写 [env.sh](../../scripts/env.sh) 与 [uv.toml](../../uv.toml)，将 `HF_HOME`、`UV_CACHE_DIR`、`XDG_CACHE_HOME`、`PLAYWRIGHT_BROWSERS_PATH`、`TRITON_CACHE_DIR`、`TORCHINDUCTOR_CACHE_DIR`、`VLLM_CACHE_ROOT`、`TMPDIR`、`PIP_CACHE_DIR` 全部固定在 `<PROJECT_ROOT>` 内部；[paths.py](../../src/evoca/paths.py) 提供 `safe_join` 路径越界拦截。
- **诊断入口**：实现 `evoca doctor`（[cli.py](../../src/evoca/cli.py)），核查 GPU、CUDA、路径隔离、外部教师可用性、本地模型与推理引擎状态，并落盘至 `runs/doctor_last.json`。
- **核心文档**：完成 [00-需求分析.md](../../docs/00-需求分析.md)、[01-架构设计.md](../../docs/01-架构设计.md)、[02-模型选型.md](../../docs/02-模型选型.md)、[03-开发流程.md](../../docs/03-开发流程.md)。

---

## 2. 安全与人工代码审计清单
| 检查项 | 状态 | 说明 |
| :--- | :--- | :--- |
| 密钥不进日志和 Git | 通过 | [logging.py](../../src/evoca/logging.py) 实现 `SecretRedactionFilter` 脱敏，`.env` 加入 `.gitignore` |
| 子进程均设超时 | 通过 | `cli.py` 中 `nvidia-smi` 调用设置 `timeout=10` |
| 所有路径限制在项目内 | 通过 | `paths.safe_join()` 强制校验 `is_relative_to(project_root())`，单测覆盖越界拦截 |
| Bandit 静态扫描 | 通过 | 0 个中高危问题（`# nosec B404/B603` 仅用于固定参数的 `nvidia-smi` 探测） |

---

## 3. 测试与校验真实输出摘录

### 3.1 `evoca doctor`
```
EVOCA 环境诊断  项目根目录: <PROJECT_ROOT>
PyTorch: 2.11.0+cu128 | CUDA: 12.8 | 可用: True | nvcc: /usr/local/cuda-12.8/bin/nvcc
  GPU 0: NVIDIA GeForce RTX 5070 Ti (15.92 GB, sm_12.0)
  nvidia-smi: NVIDIA GeForce RTX 5070 Ti, 1898 MiB, 16303 MiB
目录隔离检查：HF_HOME / UV_CACHE_DIR / XDG_CACHE_HOME / PLAYWRIGHT_BROWSERS_PATH / TRITON_CACHE_DIR / TORCHINDUCTOR_CACHE_DIR / VLLM_CACHE_ROOT / TMPDIR / PIP_CACHE_DIR 全部「隔离正常」
外部教师后端状态：agy_opus / agy_sonnet / agy_neon / agy_carbon「可用」；claude_cli / pi_cli「未安装」；openai_compat / anthropic「未设置 API Key」
```

### 3.2 代码检查、类型检查、单元测试与安全审计
- `uv run ruff check src tests`: `All checks passed!`
- `uv run ruff format --check src tests`: `7 files already formatted`
- `uv run mypy src/evoca`: `Success: no issues found in 6 source files`
- `uv run pytest -m "not gpu and not teacher and not e2e" -q`: `4 passed in 1.20s`
- `uv run bandit -r src -ll`: `No issues identified.`

---

## 4. 可视化截图说明
按总体开发计划，M0 阶段尚未构建 Dashboard 服务，`/doctor` 页面可视化截图（`M2_doctor.png`）将在 M2 完成 Dashboard 后补齐并嵌入对应记录。

## 5. 问题与修复
- `uv sync` 初次提示 `uv.toml` 与 `pyproject.toml` 中的 `[[tool.uv.index]]` 存在重叠提示，保持 `uv.toml` 仅配置 `cache-dir = ".cache/uv"`、索引保留在 `pyproject.toml` 后解析正常，`torch==2.11.0+cu128` 成功安装。
