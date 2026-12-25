"""根据硬件 Profile 与阶段配置动态拼装 verl SFT/GRPO/OPD/SDPO 启动命令。"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

from code_rl.config import get_project_root
from code_rl.experiment import ExperimentTracker
from code_rl.hardware import HardwareInfo


def build_sft_command(
    cfg: dict[str, Any],
    hw_info: HardwareInfo,
    output_dir: str | Path,
) -> list[str]:
    """生成阶段一 SFT（torchrun + verl fsdp_sft_trainer）命令列表。"""
    sft_cfg = cfg["sft"]
    hw_cfg = cfg["hardware"]
    models_cfg = cfg["models"]

    n_gpus = int(hw_cfg.get("n_gpus", hw_info.effective_gpus))
    per_dev_bs = int(hw_cfg.get("sft_per_device_batch_size", 2))
    grad_accum = int(hw_cfg.get("sft_grad_accum", 16))
    global_bs = int(sft_cfg.get("global_batch_size", n_gpus * per_dev_bs * grad_accum))
    lora_cfg = sft_cfg.get("lora", {})

    cmd = [
        "torchrun",
        f"--nproc_per_node={n_gpus}",
        "--standalone",
        "-m",
        str(sft_cfg.get("trainer_module", "verl.trainer.fsdp_sft_trainer")),
        f"data.train_files={sft_cfg['train_file']}",
        f"data.val_files={sft_cfg['val_file']}",
        f"data.max_length={int(sft_cfg.get('max_seq_length', 8192))}",
        f"data.train_batch_size={global_bs}",
        f"data.micro_batch_size_per_gpu={per_dev_bs}",
        f"model.partial_pretrain={models_cfg['student']}",
        f"model.enable_gradient_checkpointing={str(hw_cfg.get('gradient_checkpointing', True)).lower()}",
        f"model.lora_rank={int(lora_cfg.get('rank', 32)) if lora_cfg.get('enabled', True) else 0}",
        f"model.lora_alpha={int(lora_cfg.get('alpha', 64))}",
        f"model.target_modules={lora_cfg.get('target_modules', 'all-linear')}",
        f"optim.lr={sft_cfg.get('learning_rate', 1e-5)}",
        f"optim.lr_scheduler={sft_cfg.get('lr_scheduler', 'cosine')}",
        f"optim.warmup_steps_ratio={sft_cfg.get('warmup_ratio', 0.05)}",
        f"trainer.total_epochs={int(sft_cfg.get('num_epochs', 2))}",
        f"trainer.default_local_dir={str(Path(output_dir) / 'checkpoints')}",
        f"trainer.n_gpus_per_node={n_gpus}",
        "trainer.nnodes=1",
        f"trainer.save_freq={int(sft_cfg.get('save_every_steps', 100))}",
    ]
    return cmd


def build_rl_command(
    algo: str,
    cfg: dict[str, Any],
    hw_info: HardwareInfo,
    init_checkpoint: str,
    output_dir: str | Path,
) -> list[str]:
    """根据算法（grpo / opd / sdpo）与当前 GPU 数量生成统一 verl 启动命令。"""
    algo_norm = algo.strip().lower()
    if algo_norm not in {"grpo", "opd", "sdpo"}:
        raise ValueError(f"不支持的算法类型: {algo}")

    rl_cfg = cfg["rl"]
    hw_cfg = cfg["hardware"]
    project_root = get_project_root()

    n_gpus = int(hw_cfg.get("n_gpus", hw_info.effective_gpus))
    param_offload = str(hw_cfg.get("fsdp_param_offload", True)).lower()
    optim_offload = str(hw_cfg.get("fsdp_optimizer_offload", True)).lower()
    ref_offload = str(hw_cfg.get("ref_param_offload", True)).lower()
    vllm_mem = float(hw_cfg.get("vllm_gpu_memory_utilization", 0.5))
    tp_size = int(hw_cfg.get("tensor_parallel_size", 1))
    micro_bs = int(hw_cfg.get("rl_ppo_micro_batch_size_per_gpu", 1))
    logp_micro_bs = int(hw_cfg.get("rl_log_prob_micro_batch_size_per_gpu", 2))
    lora_cfg = rl_cfg.get("lora", {})
    reward_fn_path = str(project_root / "src" / "code_rl" / "rewards" / "grpo_reward.py")

    cmd = [
        sys.executable,
        "-m",
        str(rl_cfg["trainer_module"]),
        f"data.train_files={rl_cfg['train_file']}",
        f"data.val_files={rl_cfg['val_file']}",
        f"data.train_batch_size={int(rl_cfg.get('prompt_batch_size', 32))}",
        f"data.max_prompt_length={int(rl_cfg.get('max_prompt_length', 2048))}",
        f"data.max_response_length={int(rl_cfg.get('max_response_length', 4096))}",
        "data.filter_overlong_prompts=True",
        f"actor_rollout_ref.model.path={init_checkpoint}",
        f"actor_rollout_ref.model.enable_gradient_checkpointing={str(hw_cfg.get('gradient_checkpointing', True)).lower()}",
        f"actor_rollout_ref.model.use_remove_padding={str(hw_cfg.get('use_remove_padding', True)).lower()}",
        f"actor_rollout_ref.model.lora_rank={int(lora_cfg.get('rank', 32)) if lora_cfg.get('enabled', True) else 0}",
        f"actor_rollout_ref.model.lora_alpha={int(lora_cfg.get('alpha', 16))}",
        f"actor_rollout_ref.model.target_modules={lora_cfg.get('target_modules', 'all-linear')}",
        f"actor_rollout_ref.actor.optim.lr={rl_cfg.get('lr', 1e-6)}",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={int(rl_cfg.get('mini_batch_size', 16))}",
        f"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu={micro_bs}",
        f"actor_rollout_ref.actor.fsdp_config.param_offload={param_offload}",
        f"actor_rollout_ref.actor.fsdp_config.optimizer_offload={optim_offload}",
        f"actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu={logp_micro_bs}",
        f"actor_rollout_ref.ref.fsdp_config.param_offload={ref_offload}",
        "actor_rollout_ref.rollout.name=vllm",
        f"actor_rollout_ref.rollout.tensor_model_parallel_size={tp_size}",
        f"actor_rollout_ref.rollout.gpu_memory_utilization={vllm_mem}",
        f"actor_rollout_ref.rollout.n={int(rl_cfg.get('rollout_n', 8))}",
        f"actor_rollout_ref.rollout.temperature={float(rl_cfg.get('temperature', 1.0))}",
        f"actor_rollout_ref.rollout.val_kwargs.n={int(rl_cfg.get('val_rollout_n', 8))}",
        f"actor_rollout_ref.rollout.val_kwargs.temperature={float(rl_cfg.get('val_temperature', 0.6))}",
        f"actor_rollout_ref.rollout.val_kwargs.top_p={float(rl_cfg.get('val_top_p', 0.95))}",
        f"trainer.n_gpus_per_node={n_gpus}",
        "trainer.nnodes=1",
        f"trainer.total_training_steps={int(rl_cfg.get('total_steps', 200))}",
        f"trainer.save_freq={int(rl_cfg.get('save_freq', 50))}",
        f"trainer.test_freq={int(rl_cfg.get('test_freq', 25))}",
        f"trainer.default_local_dir={str(Path(output_dir) / 'checkpoints')}",
    ]

    if algo_norm == "grpo":
        cmd.extend(
            [
                f"algorithm.adv_estimator={rl_cfg.get('adv_estimator', 'grpo')}",
                f"actor_rollout_ref.actor.kl_loss_coef={float(rl_cfg.get('kl_loss_coef', 0.0))}",
                f"actor_rollout_ref.actor.entropy_coeff={float(rl_cfg.get('entropy_coeff', 0.0))}",
                f"actor_rollout_ref.actor.clip_ratio_low={float(rl_cfg.get('clip_ratio_low', 0.2))}",
                f"actor_rollout_ref.actor.clip_ratio_high={float(rl_cfg.get('clip_ratio_high', 0.28))}",
                f"custom_reward_function.path={reward_fn_path}",
                "custom_reward_function.name=verl_compute_score",
            ]
        )
    elif algo_norm == "opd":
        cmd.extend(
            [
                "distillation.enabled=True",
                f"distillation.distillation_loss.loss_mode={rl_cfg.get('loss_mode', 'reverse_kl')}",
                f"distillation.distillation_loss.kl_penalty_coef={float(rl_cfg.get('kl_penalty_coef', 1.0))}",
                f"distillation.teacher_models.primary_teacher.base_model={rl_cfg['teacher_model']}",
                f"distillation.teacher_mode={hw_cfg.get('opd_teacher_mode', 'sequential_offload')}",
                f"distillation.effective_vocab_size={int(rl_cfg.get('effective_vocab_size', 151669))}",
            ]
        )
    elif algo_norm == "sdpo":
        cmd.extend(
            [
                f"actor_rollout_ref.actor.optim.weight_decay={float(rl_cfg.get('weight_decay', 0.01))}",
                f"actor_rollout_ref.actor.grad_clip={float(rl_cfg.get('grad_clip', 1.0))}",
                f"sdpo.is_clip={float(rl_cfg.get('is_clip', 2.0))}",
                f"sdpo.kl_coef={float(rl_cfg.get('kl_coef', 0.0))}",
                f"sdpo.feedback_max_chars={int(rl_cfg.get('feedback_max_chars', 2000))}",
                f"custom_reward_function.path={reward_fn_path}",
                "custom_reward_function.name=verl_compute_score",
            ]
        )

    return cmd


def launch_or_dry_run(
    cmd: list[str],
    tracker: ExperimentTracker,
    dry_run: bool = True,
    env_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """执行训练命令或执行 dry-run 校验，并把真实执行结果写入实验追踪器。"""
    cmd_str = " ".join(shlex.quote(tok) for tok in cmd)
    tracker.log(f"启动命令: {cmd_str}")

    if dry_run:
        result = {
            "dry_run": True,
            "executed": False,
            "command": cmd,
            "command_str": cmd_str,
            "note": "Dry-run mode only: validated config and command generation without launching GPU training.",
        }
        tracker.record_metrics(result)
        return result

    env = os.environ.copy()
    project_src = str(get_project_root() / "src")
    env["PYTHONPATH"] = f"{project_src}{os.pathsep}{env.get('PYTHONPATH', '')}".strip(os.pathsep)
    if env_overrides:
        env.update(env_overrides)

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        clean_line = line.rstrip("\r\n")
        print(clean_line, flush=True)
        tracker.log(clean_line)

    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"训练子进程异常退出，exit_code={ret}")

    result = {
        "dry_run": False,
        "executed": True,
        "exit_code": 0,
        "command": cmd,
    }
    tracker.record_metrics(result)
    return result
