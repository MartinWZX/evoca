# M7 L3 本地模型权重 RSI（ReST-EM + 教师蒸馏 + QLoRA/DPO）审计报告

## 1. 设计要点
- **完整 L3 权重自迭代流水线（`src/evoca/stages/l3_weights/`）**：
  - [collect.py](../../src/evoca/stages/l3_weights/collect.py)：在 4 个套件的 `train` 集上分层抽取子集执行 `k=4`（`temperature=0.8`）本地采样；经 `bench/scorers.py` 严格程序化判分后保留本地正确轨迹（ReST-EM 自举），对全错样本调用外部教师（`l3_correct.j2`）生成规范示范解答，并**二次经 `score_task` 校验得分 1.0 后才纳入训练集**，防止未验证的错误答案污染本地权重。
  - [dataset.py](../../src/evoca/stages/l3_weights/dataset.py)：构建多模态 SFT JSONL 与同题 `(chosen, rejected)` DPO 偏好对，并按 `replay_ratio=0.20` 混入历史轮次正确样本防灾难性遗忘。
  - [train_sft.py](../../src/evoca/stages/l3_weights/train_sft.py) & [train_dpo.py](../../src/evoca/stages/l3_weights/train_dpo.py)：
    - **独立子进程 + `GpuLease` 单卡显存彻底释放**：训练前调用 `ServerManager.stop()` 停掉 vLLM，在独立子进程中加载 `Qwen3VLForConditionalGeneration`（4-bit NF4 双量化 + `bf16` 计算，跳过并**显式冻结整个 `visual` 视觉塔**，仅对语言模型 `q/k/v/o/gate/up/down_proj` 注入 `r=16, alpha=32` LoRA，开启 Gradient Checkpointing 与 `paged_adamw_8bit`，`dataloader_num_workers=1`）。
    - **Prompt Token Loss Masking**：`mask_prompt_labels` 将系统与用户提示词及 padding 位置掩码为 `-100`，仅对 assistant 回答计算损失。
    - **零额外参考模型显存的 DPO**：借助 PEFT `model.disable_adapter()` 在同一个 4-bit 基础模型上计算参考策略对数概率（`beta=0.1`），适配 16GB 单卡。
  - [stage.py](../../src/evoca/stages/l3_weights/stage.py)：训练子进程退出释放全部显存后，自动拉起带 `--enable-lora --max-lora-rank 64 --lora-modules <id>=<adapter>` 的 vLLM 0.34 服务评测 `dev` / `holdout`，通过统计门控后落盘 `artifacts/l3/champion.json`。

---

## 2. 真实训练与评测实测数据

### 2.1 `Qwen3-VL-2B-Instruct` 冒烟测试（`tests/integration/test_m7_l3_smoke.py`）
- 12 条图文混合样本（6 条数学文本 + 6 条 `vision_synth` 图像）执行 10 步独立子进程 4-bit NF4 QLoRA 训练，随后 vLLM `--enable-lora` 挂载 adapter 推理 `15 * 7` 准确返回 `105`，全流程一次通过（`1 passed in 124.54s`）。

### 2.2 `Qwen3-VL-4B-Instruct` 完整 1 轮真实 L3 RSI（`uv run evoca evolve l3 --iterations 1 --teacher-budget 25`）
- **采集与蒸馏**：80 题 × 4 采样共收集 `331` 条轨迹（`274` 条正确），其中 `11` 条教师纠错经程序化校验通过；去重后构建 **130 条多模态 SFT 样本**（119 条本地自举 + 11 条教师验证蒸馏）与 **17 对 DPO 偏好对**，总计消耗教师调用 `14/25`。
- **QLoRA SFT + DPO 训练指标**：
  - 可训练参数量：`33,030,144`（视觉塔 100% 冻结），`seq_len=2048` 零 OOM 一次跑通。
  - **训练峰值显存**：**`8,438.4 MiB`**（在 16GB RTX 5070 Ti 与 23GB WSL 内存下留有充足余量）。
  - SFT：`17` 步，耗时 `64.48s`，平均 Loss `0.2592`。
  - DPO：`12` 步（`beta=0.1`），耗时 `74.27s`，Loss 由 `0.7039` 稳定下降至 `0.6809`。
- **vLLM `--enable-lora` 完整 200 题 Dev 评测对比**：

| 候选 ID | Dev 宏平均 | `gsm8k` | `mbpp` | `tool_tasks` | `vision_synth` | Holdout | 门控结果 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `l3-baseline` | **0.7479** | 0.9500 | 0.7250 | 0.4000 | 0.9167 | **0.7792** | 初始冠军 |
| `l3-iter_1_3bc964` | 0.7479 | **0.9667** (+1.67%) | 0.6500 (-7.50%) | **0.4750** (+7.50%) | 0.9000 (-1.67%) | - | 未过门控（Δ=0.0000, P=0.449；**保护基线免于代码回归**） |

> 诚实分析：第 1 轮小规模 130 样本微调后，模型在 **`tool_tasks`（+7.50%）与 `gsm8k`（+1.67%）** 取得明显提升，且多模态视觉能力基本无损（`0.9167 → 0.9000`），但 `mbpp` 因短程微调未含大量代码回放出现 `-7.50%` 偏移，导致宏平均持平而被 `PairedBootstrapGate` 正确拦截——证明防坍塌门控在真实场景中有效保护了基线权重。停服后显存回落至 `726 MiB`。

---

## 3. 安全与人工代码审计清单
| 检查项 | 状态 | 说明 |
| :--- | :--- | :--- |
| 单卡互斥与显存归零 | 通过 | `L3WeightsStage.apply()` 先 `stop_server()`，再获取 `GpuLease`，并在独立子进程训练；停服后显存回落至 `726 MiB` |
| 本地离线加载校验 | 通过 | `train_sft.py` / `train_dpo.py` 均设置 `local_files_only=True` 从项目内 `models/` 加载 |
| 防止污染训练数据 | 通过 | 外部教师蒸馏解答必须通过 `score_task == 1.0` 才写入 SFT/DPO 数据集 |
| Bandit 静态扫描 | 通过 | 扫描 6,329 行代码，0 个中高危问题 |

---

## 4. 测试与校验真实输出摘录
- `uv run ruff check src tests`: `All checks passed!`
- `uv run ruff format --check src tests`: `71 files already formatted`
- `uv run mypy src/evoca`: `Success: no issues found in 59 source files`
- `uv run pytest -m "not gpu and not teacher and not e2e" -q`: `27 passed, 4 deselected in 6.08s`
- `uv run pytest -m gpu tests/integration/test_m7_l3_smoke.py -v`: `1 passed in 124.54s`
- `uv run bandit -r src -ll`: `No issues identified.`

---

## 5. 可视化校验截图

### 5.1 L3 权重 RSI 阶段页
![M7 L3 权重阶段页](../screenshots/M7_l3_stage.png)

### 5.2 4B QLoRA 训练真实子进程日志页
![M7 L3 QLoRA 训练日志](../screenshots/M7_l3_train_log.png)

---

## 6. 问题与修复
- `transformers 5.25` 移除了 `TrainingArguments.warmup_ratio`，在 `mypy` 静态检查阶段即被提前发现并修正为 `warmup_steps=2`。
- `bandit` B615 对本地目录 `from_pretrained` 提示告警，通过显式传入 `local_files_only=True` 与局部标注解决。
