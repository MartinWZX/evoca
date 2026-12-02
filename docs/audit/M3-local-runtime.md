# M3 本地多模态推理运行时（vLLM / SGLang / Qwen3-VL）审计报告

## 1. 设计要点
- **独立推理环境隔离**：
  - 主环境固定 `torch==2.11.0+cu128` + `transformers==5.25.0`（用于 QLoRA 训练、架构进化与 Dashboard）。
  - `engines/vllm/` 与 `engines/sglang/` 各自维护独立的 `pyproject.toml`、`uv.lock` 与 `.venv`，通过 `uv run --project engines/<name>` 以子进程方式隔离启动，彻底消除推理框架与训练依赖的版本冲突。
- **模型注册表与分片完整性校验**（[models.py](../../src/evoca/local/models.py)）：
  - 注册 `Qwen3-VL-4B-Instruct`（主力）、`Qwen3-VL-2B-Instruct`（快速冒烟）、`Qwen3-0.6B`（L4 Graft 目标）。
  - `_is_model_complete()` 校验 `config.json` 与 `model.safetensors.index.json` 引用的所有 `.safetensors` 分片均已落盘（单文件模型则校验 `model.safetensors`），避免断点中断后误判已完成；支持 `HF_ENDPOINT=https://hf-mirror.com` 自动回退。
- **推理服务生命周期与 Blackwell 容错**（[server.py](../../src/evoca/local/server.py)）：
  - `ServerManager` 使用 `start_new_session=True` 启动并在停服时向整个进程组发送 `SIGTERM`→`SIGKILL`，将 PID 写入 `runs/serve/server.pid`，防止单卡显存泄漏。
  - 内置 Blackwell 回退链（默认 → `--enforce-eager` → `VLLM_ATTENTION_BACKEND=FLASH_ATTN` → `VLLM_USE_FLASHINFER_SAMPLER=0`）。
- **异步多模态客户端与 FakeLocalLLM**（[client.py](../../src/evoca/local/client.py), [fake.py](../../src/evoca/local/fake.py)）：
  - 本地回环请求统一使用 `trust_env=False`，避免宿主机 SOCKS 代理劫持 `127.0.0.1`。
  - `encode_image_data_url()` 通过 `safe_join` 强制校验图像路径位于项目根目录内。

---

## 2. 实测环境与推理性能数据
| 组件 | 实测版本 / 参数 | 实测结果 |
| :--- | :--- | :--- |
| **vLLM 独立环境** | `vllm 0.34.0` / `torch 2.14.0+cu130` / `CUDA 13.0` | **全部通过**（`FLASH_ATTN` v2 + CUDA Graphs + `torch.compile` 均默认可用） |
| **Qwen3-VL-2B-Instruct (vLLM)** | `gpu_memory_utilization=0.75`, `max_model_len=8192`, `enforce_eager=False` | 显存 `12471 / 16303 MiB`；文本 `17*23` → `391`（0.66s）；图像 `digits_4827.png` → `4827`（0.21s） |
| **Qwen3-VL-4B-Instruct (vLLM)** | `gpu_memory_utilization=0.80`, `max_model_len=8192`, `enforce_eager=False` | 显存 `13229 / 16303 MiB`；文本 `17*23` → `391`（1.72s）；图像 `digits_4827.png` → `4827`（0.14s）；停服后回落至 `1561 MiB` |
| **SGLang 独立环境（尽力而为）** | `sglang 1.0.0` / `torch 2.14.1+cu130` / `CUDA 13.0` | 依赖安装成功；2B 启动时 `deep_gemm::_C.so` (`deep_gemm::init_jit`) 在当前 RTX 5070 Ti / WSL2 环境下触发子进程 `sigquit`（退出码 137）。按计划记录原因，SGLang 命令构建适配器以单元测试覆盖，主力服务固定使用 vLLM。 |

最终验证稳定参数已固化至 [default_vllm.yaml](../../configs/serving/default_vllm.yaml)。

---

## 3. 安全与人工代码审计清单
| 检查项 | 状态 | 说明 |
| :--- | :--- | :--- |
| 缓存与路径目录隔离 | 通过 | 发现 FlashInfer 默认写入 `~/.cache/flashinfer`，已在 [env.sh](../../scripts/env.sh) 增加 `FLASHINFER_WORKSPACE_BASE="$EVOCA_ROOT"` 并在 `evoca doctor` 中纳入核查 |
| 图像读取防越界 | 通过 | `encode_image_data_url("/etc/passwd")` 抛出 `ValueError`（单元测试覆盖） |
| 进程组回收与显存释放 | 通过 | `ServerManager.stop()` 清理进程组，冒烟后显存从 `13229 MiB` 完整释放至 `1561 MiB` |
| Bandit 静态扫描 | 通过 | 修复 `snapshot_download` `revision="main"` 固定（B615）；扫描 3,343 行代码，0 个中高危问题 |

---

## 4. 测试与校验真实输出摘录
- `uv run ruff check src tests`: `All checks passed!`
- `uv run ruff format --check src tests`: `38 files already formatted`
- `uv run mypy src/evoca`: `Success: no issues found in 31 source files`
- `uv run pytest -m "not gpu and not teacher and not e2e" -q`: `16 passed, 3 deselected in 4.44s`
- `uv run pytest -m gpu tests/integration/test_m3_vllm_smoke.py -v`: `1 passed in 48.65s`
- `Qwen3-VL-4B-Instruct` 冒烟校验：`4B SMOKE PASSED! NVIDIA GeForce RTX 5070 Ti, 13229 MiB, 16303 MiB text=1.72s img=0.14s`
- `uv run bandit -r src -ll`: `No issues identified.`

---

## 5. 可视化校验截图

### 5.1 M3 2B + 4B 文本与多模态图像冒烟日志页
![M3 冒烟日志](../screenshots/M3_smoke.png)

### 5.2 M3 更新后的环境诊断页（三模型已下载、推理引擎已就绪）
![M3 环境诊断](../screenshots/M3_doctor.png)

---

## 6. 问题与修复
1. **模型下载断点误跳过**：初始版本仅检测 `config.json`，导致中断后的 4B 目录被误判完整；已改为 `_is_model_complete()` 严格核对 `model.safetensors.index.json` 的所有分片并补齐单元测试。
2. **FlashInfer 缓存路径外溢**：首次启动 vLLM 时发现 FlashInfer 默认指向 `~/.cache/flashinfer`；在 `scripts/env.sh` 显式设置 `FLASHINFER_WORKSPACE_BASE="$EVOCA_ROOT"` 修复。
3. **SGLang `deep_gemm` JIT 崩溃**：在 RTX 5070 Ti / WSL2 环境下 SGLang 启动阶段因 `deep_gemm::init_jit` 触发 `sigquit` 退出，按计划如实记录并采用实测稳定的 vLLM 0.34.0 作为主力推理后端。
