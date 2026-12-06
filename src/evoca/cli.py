"""EVOCA 命令行入口。"""

from __future__ import annotations

import json
import os
import shutil
import subprocess  # nosec B404
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from evoca.config import load_evoca_config, load_teachers_config
from evoca.paths import ensure_project_dirs, project_root, safe_join

app = typer.Typer(
    name="evoca",
    help="EVOCA：基于外部强智能体驱动的五阶段递归自我改进（RSI）系统",
    no_args_is_help=True,
)
console = Console()


def collect_doctor_report() -> dict[str, Any]:
    """收集本地环境、GPU、教师端、模型和路径隔离状态的诊断报告。"""
    root = project_root()
    ensure_project_dirs()
    cfg = load_evoca_config()
    teachers_cfg = load_teachers_config()

    # 1. 路径与隔离检查
    env_vars = [
        "HF_HOME",
        "UV_CACHE_DIR",
        "XDG_CACHE_HOME",
        "PLAYWRIGHT_BROWSERS_PATH",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "VLLM_CACHE_ROOT",
        "FLASHINFER_WORKSPACE_BASE",
        "TMPDIR",
        "PIP_CACHE_DIR",
    ]
    path_checks: dict[str, dict[str, Any]] = {}
    for var in env_vars:
        val = os.environ.get(var, "")
        in_project = False
        if val:
            try:
                in_project = Path(val).resolve().is_relative_to(root)
            except OSError:
                in_project = False
        path_checks[var] = {"value": val or "(未设置)", "in_project": in_project}

    # 2. GPU 与 CUDA 检查
    gpu_info: dict[str, Any] = {
        "cuda_available": False,
        "devices": [],
        "nvcc": shutil.which("nvcc") or "未安装",
    }
    try:
        import torch

        gpu_info["torch_version"] = torch.__version__
        gpu_info["cuda_version"] = torch.version.cuda
        gpu_info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                gpu_info["devices"].append(
                    {
                        "index": idx,
                        "name": props.name,
                        "total_vram_gb": round(props.total_memory / (1024**3), 2),
                        "capability": f"{props.major}.{props.minor}",
                    }
                )
    except Exception as exc:  # noqa: BLE001
        gpu_info["error"] = str(exc)

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(  # nosec B603
                [nvidia_smi, "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            gpu_info["nvidia_smi"] = proc.stdout.strip()
        except Exception as exc:  # noqa: BLE001
            gpu_info["nvidia_smi_error"] = str(exc)

    # 3. 教师端可用性检查
    teacher_status: dict[str, dict[str, Any]] = {}
    for name, backend in teachers_cfg.backends.items():
        if backend.type == "cli_agent":
            cmd_path = shutil.which(backend.command or "")
            teacher_status[name] = {
                "type": f"cli_agent({backend.preset})",
                "model": backend.model,
                "available": cmd_path is not None,
                "detail": cmd_path or "未安装",
            }
        elif backend.type == "openai_compat":
            has_key = bool(os.environ.get(backend.api_key_env))
            teacher_status[name] = {
                "type": "openai_compat",
                "model": backend.model,
                "available": has_key,
                "detail": "已配置密钥" if has_key else f"未设置 {backend.api_key_env}",
            }
        elif backend.type == "anthropic":
            has_key = bool(os.environ.get(backend.api_key_env))
            teacher_status[name] = {
                "type": "anthropic",
                "model": backend.model,
                "available": has_key,
                "detail": "已配置密钥" if has_key else f"未设置 {backend.api_key_env}",
            }

    # 4. 本地模型检查
    models_dir = safe_join(root, cfg.paths.models_dir)
    expected_models = [
        "Qwen3-VL-2B-Instruct",
        "Qwen3-VL-4B-Instruct",
        "Qwen3-0.6B",
    ]
    model_status: dict[str, dict[str, Any]] = {}
    for m_name in expected_models:
        m_path = safe_join(models_dir, m_name)
        exists = m_path.exists() and any(m_path.iterdir()) if m_path.is_dir() else False
        model_status[m_name] = {"path": str(m_path), "downloaded": exists}

    # 5. 独立推理引擎环境检查
    engines_status: dict[str, dict[str, Any]] = {}
    for eng in ("vllm", "sglang"):
        eng_dir = safe_join(root, "engines", eng)
        venv_dir = eng_dir / ".venv"
        engines_status[eng] = {
            "configured": (eng_dir / "pyproject.toml").exists(),
            "synced": venv_dir.exists(),
        }

    report: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "project_root": str(root),
        "path_checks": path_checks,
        "gpu": gpu_info,
        "teachers": teacher_status,
        "models": model_status,
        "engines": engines_status,
    }

    report_path = safe_join(root, "runs", "doctor_last.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


@app.command()
def doctor() -> None:
    """检查本地 GPU、依赖、教师后端、模型下载与目录隔离状态。"""
    report = collect_doctor_report()
    console.print(f"[bold cyan]EVOCA 环境诊断[/bold cyan]  项目根目录: {report['project_root']}")

    gpu = report["gpu"]
    console.print(
        f"PyTorch: {gpu.get('torch_version', 'N/A')} | CUDA: {gpu.get('cuda_version', 'N/A')} "
        f"| 可用: {gpu.get('cuda_available')} | nvcc: {gpu.get('nvcc')}"
    )
    for dev in gpu.get("devices", []):
        console.print(
            f"  GPU {dev['index']}: {dev['name']} ({dev['total_vram_gb']} GB, sm_{dev['capability']})"
        )
    if gpu.get("nvidia_smi"):
        console.print(f"  nvidia-smi: {gpu['nvidia_smi']}")

    path_table = Table(title="目录隔离检查（须全部位于项目根目录下）")
    path_table.add_column("环境变量")
    path_table.add_column("路径")
    path_table.add_column("状态")
    for k, v in report["path_checks"].items():
        status = (
            "[green]隔离正常[/green]"
            if v["in_project"]
            else "[yellow]未隔离/未加载 env.sh[/yellow]"
        )
        path_table.add_row(k, v["value"], status)
    console.print(path_table)

    t_table = Table(title="外部教师后端状态")
    t_table.add_column("名称")
    t_table.add_column("类型")
    t_table.add_column("模型")
    t_table.add_column("状态")
    for name, info in report["teachers"].items():
        st = "[green]可用[/green]" if info["available"] else f"[dim]{info['detail']}[/dim]"
        t_table.add_row(name, info["type"], info["model"], st)
    console.print(t_table)

    m_table = Table(title="本地模型与推理引擎状态")
    m_table.add_column("组件")
    m_table.add_column("状态")
    m_table.add_column("路径/说明")
    for name, info in report["models"].items():
        st = "[green]已下载[/green]" if info["downloaded"] else "[yellow]未下载[/yellow]"
        m_table.add_row(name, st, info["path"])
    for eng, info in report["engines"].items():
        st = "[green]已就绪[/green]" if info["synced"] else "[yellow]未安装[/yellow]"
        m_table.add_row(f"engine:{eng}", st, f"configured={info['configured']}")
    console.print(m_table)


@app.command()
def evolve(
    stage: str = typer.Argument(..., help="阶段名称：l1, l2, l3, l4, l5 或 all"),
    iterations: int = typer.Option(3, "--iterations", "-n", help="进化轮数"),
    teacher_budget: int = typer.Option(30, "--teacher-budget", "-b", help="教师调用次数上限"),
    fake: bool = typer.Option(False, "--fake", help="使用 MockTeacher 与 FakeLocalLLM 跑通流程"),
    concurrency: int = typer.Option(8, "--concurrency", "-c", help="评测并发数"),
    time_budget: float = typer.Option(120.0, "--time-budget", help="L4 单候选墙钟训练秒数"),
    kernels: bool = typer.Option(
        True, "--kernels/--no-kernels", help="L5 是否同时运行 Triton 算子进化"
    ),
) -> None:
    """运行指定阶段或全流程的自进化循环。"""
    import asyncio

    from evoca.bench.suites import ensure_suites_built
    from evoca.core.archive import Archive
    from evoca.core.budget import BudgetTracker
    from evoca.core.engine import EvolutionLoop
    from evoca.local.client import LocalLLM
    from evoca.local.fake import FakeLocalLLM
    from evoca.local.server import ServerManager, ServingSpec
    from evoca.stages.l1_prompt import L1PromptStage
    from evoca.stages.l2_harness import L2HarnessStage
    from evoca.stages.l3_weights.stage import L3WeightsStage
    from evoca.stages.l4_arch.stage import L4ArchStage
    from evoca.stages.l5_infra.kernels.bench import evolve_triton_kernels
    from evoca.stages.l5_infra.stage import L5InfraStage
    from evoca.teachers.cache import TeacherCache
    from evoca.teachers.mock import MockTeacher
    from evoca.teachers.router import TeacherRouter

    st = stage.lower()
    if st not in ("l1", "l2", "l3", "l4", "l5", "all"):
        console.print(f"[red]未知阶段: {stage}，请使用 l1/l2/l3/l4/l5 或 all。[/red]")
        raise typer.Exit(code=1)

    if st == "all":
        from evoca.orchestrator import run_full_pipeline

        summary = run_full_pipeline(
            iterations=iterations,
            teacher_budget=teacher_budget,
            fake=fake,
            concurrency=concurrency,
            l4_time_budget=time_budget,
        )
        console.print(
            f"[green]EVOCA 五阶段全链路进化完成！[/green] "
            f"run_id={summary['run_id']} | champions={summary['champions']} | "
            f"教师调用={summary['teacher_calls_used']}"
        )
        return

    archive = Archive()
    budget = BudgetTracker(max_calls=teacher_budget, max_tokens=1_500_000)

    if st == "l5":
        ensure_suites_built()
        if fake:
            l5_mock_reply: dict[str, Any] = {
                "analysis": "Mock L5: enable CUDA graphs, prefix caching, chunked prefill, max_num_seqs=16",
                "infra_spec": {
                    "engine": "vllm",
                    "quantization": "none",
                    "kv_cache_dtype": "auto",
                    "max_model_len": 8192,
                    "max_num_seqs": 16,
                    "max_num_batched_tokens": 4096,
                    "gpu_memory_utilization": 0.82,
                    "enable_prefix_caching": True,
                    "enable_chunked_prefill": True,
                    "enforce_eager": False,
                    "speculative": None,
                    "mm_max_pixels": 602112,
                },
                "rationale": "Mock L5 开启 CUDA Graph、Prefix Caching 与高并发批处理",
            }
            router = TeacherRouter(
                backends={"mock": MockTeacher(replies=[l5_mock_reply])},
                roles={"proposer": ["mock"], "coder": ["mock"]},
                cache=TeacherCache(db_path="runs/fake_teacher_cache.db"),
                archive=archive,
                budget=budget,
                use_cache=False,
            )
            l5_stage = L5InfraStage(
                router=router,
                fake_mode=True,
                data_dir="runs/l5_fake",
                artifacts_dir="artifacts/l5_fake",
            )
            champ = asyncio.run(
                EvolutionLoop(archive).run(l5_stage, iterations=iterations, budget=budget)
            )
            console.print(f"[green]L5 (fake) 推理优化完成，冠军:[/green] {champ.id}")
            return

        router = TeacherRouter.from_config(archive=archive, budget=budget)
        l5_stage = L5InfraStage(router=router, fake_mode=False)
        champ = asyncio.run(
            EvolutionLoop(archive).run(l5_stage, iterations=iterations, budget=budget)
        )
        dev_ev = archive.get_latest_eval(champ.id, "dev")
        console.print(
            f"[green]L5 推理基础设施优化完成！冠军:[/green] {champ.id} | "
            f"C8吞吐={dev_ev.metrics.get('throughput_c8') if dev_ev else 0.0} tok/s | "
            f"P95={dev_ev.metrics.get('p95_c8_s') if dev_ev else 0.0}s | "
            f"质量={dev_ev.metrics.get('quality_acc') if dev_ev else 0.0} | "
            f"教师调用={budget.calls_used}/{budget.max_calls}"
        )
        if kernels:
            ksum = asyncio.run(
                evolve_triton_kernels(router=router, ops=("rmsnorm", "swiglu"), iterations=2)
            )
            for op, info in ksum.items():
                best = info.get("best") or {}
                console.print(
                    f"  Triton 算子 {op}: promoted={info.get('promoted')} "
                    f"speedup={best.get('speedup', 0.0)}x "
                    f"(ref={best.get('ref_ms')}ms, triton={best.get('triton_ms')}ms)"
                )
        return

    if st == "l4":
        if fake:
            l4_mock_reply: dict[str, Any] = {
                "analysis": "Mock L4: upgrade to hybrid GQA + Mamba + DeltaNet + RMSNorm",
                "arch_spec": {
                    "d_model": 64,
                    "n_layers": 2,
                    "vocab_size": 8192,
                    "max_seq_len": 64,
                    "layer_pattern": ["mamba", "attn"],
                    "attention": {
                        "kind": "gqa",
                        "n_heads": 4,
                        "n_kv_heads": 2,
                        "qk_norm": True,
                        "gated": True,
                    },
                    "mlp": {"kind": "swiglu", "d_ff": 128},
                    "norm": "rmsnorm",
                },
                "custom_block": None,
                "rationale": "Mock L4 混合 Mamba + GQA + RMSNorm 架构进化",
            }
            router = TeacherRouter(
                backends={"mock": MockTeacher(replies=[l4_mock_reply])},
                roles={"proposer": ["mock"]},
                cache=TeacherCache(db_path="runs/fake_teacher_cache.db"),
                archive=archive,
                budget=budget,
                use_cache=False,
            )
            l4_stage = L4ArchStage(
                router=router,
                time_budget_s=1.5,
                fake_mode=True,
                data_dir="runs/l4_fake",
                artifacts_dir="artifacts/l4_fake",
            )
            champ = asyncio.run(
                EvolutionLoop(archive).run(l4_stage, iterations=iterations, budget=budget)
            )
            console.print(f"[green]L4 (fake) 架构进化完成，冠军:[/green] {champ.id}")
            return

        router = TeacherRouter.from_config(archive=archive, budget=budget)
        l4_stage = L4ArchStage(router=router, time_budget_s=time_budget, fake_mode=False)
        champ = asyncio.run(
            EvolutionLoop(archive).run(l4_stage, iterations=iterations, budget=budget)
        )
        dev_ev = archive.get_latest_eval(champ.id, "dev")
        hold_ev = archive.get_latest_eval(champ.id, "holdout")
        val_loss = dev_ev.metrics.get("val_loss") if dev_ev else None
        console.print(
            f"[green]L4 架构进化完成！冠军:[/green] {champ.id} | "
            f"dev_loss={val_loss} | dev_mean={dev_ev.mean if dev_ev else 0.0:.4f} | "
            f"holdout_mean={hold_ev.mean if hold_ev else 0.0:.4f} | "
            f"教师调用={budget.calls_used}/{budget.max_calls}"
        )
        return

    ensure_suites_built()

    if st == "l3":
        if fake:
            router = TeacherRouter(
                backends={"mock": MockTeacher()},
                roles={"proposer": ["mock"], "generator": ["mock"]},
                cache=TeacherCache(db_path="runs/fake_teacher_cache.db"),
                archive=archive,
                budget=budget,
                use_cache=False,
            )
            l3_stage = L3WeightsStage(router=router, fake_mode=True, concurrency=concurrency)
            champ = asyncio.run(
                EvolutionLoop(archive).run(l3_stage, iterations=iterations, budget=budget)
            )
            console.print(f"[green]L3 (fake) 进化完成，冠军:[/green] {champ.id}")
            return

        router = TeacherRouter.from_config(archive=archive, budget=budget)
        l3_stage = L3WeightsStage(router=router, fake_mode=False, concurrency=concurrency)
        try:
            champ = asyncio.run(
                EvolutionLoop(archive).run(l3_stage, iterations=iterations, budget=budget)
            )
            dev_ev = archive.get_latest_eval(champ.id, "dev")
            hold_ev = archive.get_latest_eval(champ.id, "holdout")
            console.print(
                f"[green]L3 权重进化完成！冠军:[/green] {champ.id} | "
                f"dev={dev_ev.mean if dev_ev else 0.0:.4f} | holdout={hold_ev.mean if hold_ev else 0.0:.4f} | "
                f"教师调用={budget.calls_used}/{budget.max_calls}"
            )
        finally:
            l3_stage.stop_server()
        return

    if fake:
        if st == "l1":
            mock_reply: dict[str, Any] = {
                "analysis": "Mock analysis: add CoT and Final answer format",
                "new_bundle": {
                    "system_prompt": "You are an accurate problem solver.",
                    "rules": ["Think step by step before giving the final result."],
                    "few_shot": [],
                    "output_format": "End with: Final answer: <value>",
                },
                "rationale": "Mock L1 prompt improvement",
            }
        else:
            mock_reply = {
                "analysis": "Mock L2: enable react + calculator",
                "spec": {
                    "mode": "react",
                    "max_steps": 3,
                    "tools": ["calculator", "text_ops"],
                    "self_consistency_n": 1,
                    "reflection": False,
                    "verifier": "none",
                    "answer_extraction": "final_answer_regex",
                    "temperature": 0.0,
                    "max_tokens": 256,
                    "image_max_pixels": 200704,
                },
                "new_tools": [],
                "rationale": "Mock L2 harness improvement",
            }
        mock_teacher = MockTeacher(replies=[mock_reply])
        router = TeacherRouter(
            backends={"mock": mock_teacher},
            roles={"proposer": ["mock"]},
            cache=TeacherCache(db_path="runs/fake_teacher_cache.db"),
            archive=archive,
            budget=budget,
            use_cache=False,
        )
        client: LocalLLM | FakeLocalLLM = FakeLocalLLM()
        stage_obj: Any = (
            L1PromptStage(router=router, client=client, concurrency=concurrency)
            if st == "l1"
            else L2HarnessStage(router=router, client=client, concurrency=concurrency)
        )
        champ = asyncio.run(
            EvolutionLoop(archive).run(stage_obj, iterations=iterations, budget=budget)
        )
        console.print(f"[green]{st.upper()} (fake) 进化完成，冠军:[/green] {champ.id}")
        return

    spec = ServingSpec.from_yaml("configs/serving/default_vllm.yaml")
    mgr = ServerManager(spec)
    started_here = False
    if not mgr.is_healthy():
        spec = mgr.start(log_name=f"vllm_{st}_evolve.log")
        started_here = True
    try:
        router = TeacherRouter.from_config(archive=archive, budget=budget)
        local_client = LocalLLM(base_url=f"{mgr.base_url}/v1", model=spec.served_model_name)
        live_stage: Any = (
            L1PromptStage(router=router, client=local_client, concurrency=concurrency)
            if st == "l1"
            else L2HarnessStage(router=router, client=local_client, concurrency=concurrency)
        )
        champ = asyncio.run(
            EvolutionLoop(archive).run(live_stage, iterations=iterations, budget=budget)
        )
        dev_ev = archive.get_latest_eval(champ.id, "dev")
        hold_ev = archive.get_latest_eval(champ.id, "holdout")
        console.print(
            f"[green]{st.upper()} 进化完成！冠军:[/green] {champ.id} | "
            f"dev={dev_ev.mean if dev_ev else 0.0:.4f} | holdout={hold_ev.mean if hold_ev else 0.0:.4f} | "
            f"教师调用={budget.calls_used}/{budget.max_calls}"
        )
    finally:
        if started_here:
            mgr.stop()


@app.command()
def bench(
    action: str = typer.Argument("run", help="动作：build / run"),
    target: str = typer.Option("fake", "--target", help="评测目标：local 或 fake"),
    split: str = typer.Option(
        "dev", "--split", help="数据集切分：train / minibatch / dev / holdout"
    ),
    concurrency: int = typer.Option(8, "--concurrency", "-c", help="异步并发数"),
    save_archive: bool = typer.Option(
        True, "--save-archive/--no-save-archive", help="是否写入 SQLite 存档"
    ),
) -> None:
    """构建或运行本地多模态与代码评测基准。"""
    import asyncio

    from evoca.bench.runner import BenchmarkRunner, make_direct_solver
    from evoca.bench.suites import build_all_suites, ensure_suites_built
    from evoca.core.archive import Archive
    from evoca.core.types import Candidate
    from evoca.local.client import LocalLLM
    from evoca.local.fake import FakeLocalLLM

    if action == "build":
        counts = build_all_suites()
        console.print(f"[green]评测套件构建完成:[/green] {counts}")
        return

    if action != "run":
        console.print(f"[red]未知动作: {action}[/red]")
        raise typer.Exit(code=2)

    ensure_suites_built()
    client: LocalLLM | FakeLocalLLM = LocalLLM() if target == "local" else FakeLocalLLM()
    solver = make_direct_solver(client)
    cand_id = f"baseline-{target}"

    async def _run() -> Any:
        runner = BenchmarkRunner(concurrency=concurrency)
        return await runner.evaluate_split(cand_id, split, solver)  # type: ignore[arg-type]

    res = asyncio.run(_run())
    if save_archive:
        archive = Archive()
        if archive.get_candidate(cand_id) is None:
            archive.save_candidate(
                Candidate(
                    id=cand_id,
                    stage="l1",
                    payload={"target": target, "system_prompt": "You are a helpful assistant."},
                    created_by="baseline",
                    rationale=f"M4 {target} 基线评测",
                )
            )
        archive.save_eval(res)
    console.print(
        f"[green]评测完成[/green] target={target} split={split} "
        f"宏平均={res.mean:.4f} 各套件={res.metrics.get('per_suite')} traces={res.traces_path}"
    )


@app.command()
def serve(
    action: str = typer.Argument("status", help="动作：start / stop / status"),
    config: str | None = typer.Option(
        None,
        "--config",
        help="服务配置文件（默认优先使用 artifacts/l5/champion_serving.yaml，否则回退 default_vllm.yaml）",
    ),
    model: str | None = typer.Option(
        None, "--model", help="覆盖模型路径（例如 models/Qwen3-VL-2B-Instruct）"
    ),
) -> None:
    """管理本地 vLLM / SGLang 推理服务。"""
    from evoca.local.server import ServerManager, ServingSpec

    if config is None:
        champ_cfg = safe_join(project_root(), "artifacts", "l5", "champion_serving.yaml")
        cfg_path = (
            "artifacts/l5/champion_serving.yaml"
            if champ_cfg.is_file()
            else "configs/serving/default_vllm.yaml"
        )
    else:
        cfg_path = config
    spec = ServingSpec.from_yaml(cfg_path)
    if model is not None:
        spec.model_path = model
    mgr = ServerManager(spec)

    if action == "status":
        console.print(json.dumps(mgr.status(), ensure_ascii=False, indent=2))
        return
    if action == "stop":
        mgr.stop()
        console.print("[green]推理服务已停止。[/green]")
        return
    if action == "start":
        used = mgr.start()
        console.print(
            f"[green]推理服务已启动:[/green] {mgr.base_url} (model={used.model_path}, enforce_eager={used.enforce_eager})"
        )
        return
    console.print(f"[red]未知动作: {action}[/red]")
    raise typer.Exit(code=2)


@app.command("models")
def models_cmd(
    action: str = typer.Argument("download", help="动作：download / list"),
    names: Annotated[
        list[str] | None, typer.Argument(help="要下载的模型名称列表，默认全部")
    ] = None,
) -> None:
    """下载或查看本地模型注册表。"""
    from evoca.local.models import MODEL_REGISTRY, download_model

    if action == "list":
        for name, spec in MODEL_REGISTRY.items():
            console.print(f"- {name} ({spec.repo_id}, {spec.modality}): {spec.notes}")
        return
    if action == "download":
        targets = names or list(MODEL_REGISTRY.keys())
        for name in targets:
            path = download_model(name)
            console.print(f"[green]就绪:[/green] {name} -> {path}")
        return
    console.print(f"[red]未知动作: {action}[/red]")
    raise typer.Exit(code=2)


@app.command()
def dashboard(
    host: str = typer.Option("127.0.0.1", "--host", help="监听地址"),
    port: int = typer.Option(8765, "--port", help="监听端口"),
) -> None:
    """启动中文可视化监控面板（FastAPI + Chart.js）。"""
    import uvicorn

    console.print(f"[green]正在启动 EVOCA Dashboard: http://{host}:{port}[/green]")
    uvicorn.run("evoca.dashboard.app:app", host=host, port=port, log_level="info")


@app.command()
def promote(
    stage: str = typer.Argument(..., help="阶段：l1..l5"),
    candidate_id: str = typer.Argument(..., help="候选 ID"),
) -> None:
    """手动将指定候选晋升为冠军并刷新阶段产物文件。"""
    from evoca.orchestrator import set_stage_champion

    st = stage.lower()
    if st not in ("l1", "l2", "l3", "l4", "l5"):
        console.print(f"[red]无效阶段: {stage}[/red]")
        raise typer.Exit(code=2)
    try:
        res = set_stage_champion(st, candidate_id, action="promote")  # type: ignore[arg-type]
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(
        f"[green]已晋升 {st.upper()} 冠军为 {res['candidate_id']} (dev={res['score']:.4f})[/green] "
        f"产物={res['exported']}"
    )


@app.command()
def rollback(
    stage: str = typer.Argument(..., help="阶段：l1..l5"),
    candidate_id: str = typer.Argument(..., help="回滚目标候选 ID"),
) -> None:
    """回滚指定阶段的冠军版本并恢复对应产物配置。"""
    from evoca.orchestrator import set_stage_champion

    st = stage.lower()
    if st not in ("l1", "l2", "l3", "l4", "l5"):
        console.print(f"[red]无效阶段: {stage}[/red]")
        raise typer.Exit(code=2)
    try:
        res = set_stage_champion(st, candidate_id, action="rollback")  # type: ignore[arg-type]
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(
        f"[green]已回滚 {st.upper()} 冠军至 {res['candidate_id']} (dev={res['score']:.4f})[/green] "
        f"产物={res['exported']}"
    )


if __name__ == "__main__":
    app()
