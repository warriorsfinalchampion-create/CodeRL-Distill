"""阶段一：SFT CoT 冷启动启动脚本（支持原生 PyTorch/PEFT 与 verl 双后端 + 自动合并 HF 权重）。"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from code_rl.algorithms.native_sft import run_native_sft
from code_rl.config import load_stage_config
from code_rl.experiment import ExperimentTracker
from code_rl.hardware import detect_hardware
from code_rl.training.checkpoint_merger import merge_lora_or_fsdp_to_hf
from code_rl.training.checkpoint_utils import find_latest_checkpoint, publish_latest_pointer
from code_rl.training.verl_launcher import build_sft_command, launch_or_dry_run


def main() -> None:
    parser = argparse.ArgumentParser(description="运行阶段一 SFT 10K CoT 冷启动")
    parser.add_argument("--gpus", type=str, default="auto", help="GPU 数量: auto | 1 | 4 | 8")
    parser.add_argument("--backend", type=str, default=None, choices=["native", "verl"], help="训练引擎后端")
    parser.add_argument("--dry-run", action="store_true", help="仅验证配置与生成完整命令，不真实启动训练")
    parser.add_argument("--output-dir", type=str, default=None, help="覆盖实验输出根目录")
    parser.add_argument("--exp-id", type=str, default=None, help="内部多卡 DDP 共享实验 ID")
    parser.add_argument("overrides", nargs="*", help="点分配置覆写，如 sft.learning_rate=1e-5")
    args = parser.parse_args()

    override_gpus = None if args.gpus == "auto" else int(args.gpus)
    hw_info = detect_hardware(override_gpus=override_gpus)
    cfg = load_stage_config("sft", hardware_profile=hw_info.profile_name, overrides=args.overrides)
    backend = args.backend or str(cfg["sft"].get("backend", "native"))
    outputs_dir = Path(args.output_dir or cfg["paths"]["outputs_dir"])

    # 多卡 Native DDP 模式：顶层进程自动拉起 torchrun 并在 rank0 管理 ExperimentTracker
    if backend == "native" and not args.dry_run and hw_info.effective_gpus > 1 and "LOCAL_RANK" not in os.environ:
        cmd = [
            "torchrun",
            f"--nproc_per_node={hw_info.effective_gpus}",
            "--standalone",
            str(Path(__file__).resolve()),
            "--gpus",
            str(hw_info.effective_gpus),
            "--backend",
            "native",
            "--output-dir",
            str(outputs_dir),
            *args.overrides,
        ]
        rc = subprocess.run(cmd, check=False).returncode
        if rc != 0:
            sys.exit(rc)
        return

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if local_rank != 0:
        # 非主进程直接参与 DDP 训练（共享输出目录路径）
        dummy_tracker_dir = outputs_dir / (args.exp_id or "ddp_worker")
        dummy_tracker_dir.mkdir(parents=True, exist_ok=True)
        class _WorkerStub:
            exp_dir = dummy_tracker_dir
            def log(self, msg: str) -> None:
                pass
            def record_metrics(self, m: dict) -> None:
                pass
        run_native_sft(cfg, tracker=_WorkerStub())  # type: ignore[arg-type]
        return

    with ExperimentTracker(
        outputs_dir=outputs_dir,
        resolved_config=cfg,
        project_root=PROJECT_ROOT,
        stage="sft",
        seed=int(cfg.get("seed", 42)),
        dataset_info={"train_file": cfg["sft"]["train_file"], "val_file": cfg["sft"]["val_file"]},
        model_info={"student": cfg["models"]["student"], "backend": backend},
        hw_info=hw_info,
    ) as tracker:
        if backend == "native":
            if args.dry_run:
                tracker.record_metrics(
                    {
                        "dry_run": True,
                        "executed": False,
                        "backend": "native",
                        "n_gpus": hw_info.effective_gpus,
                        "train_file": cfg["sft"]["train_file"],
                        "val_file": cfg["sft"]["val_file"],
                    }
                )
                print(f"[{tracker.exp_id}] SFT (native) dry-run -> {tracker.exp_dir}")
                return
            merged_dir = run_native_sft(cfg, tracker=tracker)
            ptr = publish_latest_pointer("sft", merged_dir, cfg["paths"]["checkpoints_dir"])
            tracker.log(f"已发布 SFT 合并后 HF 检查点指针: {ptr} -> {merged_dir}")
            print(f"[{tracker.exp_id}] SFT (native) completed -> {merged_dir}")
        else:
            cmd = build_sft_command(cfg, hw_info=hw_info, output_dir=tracker.exp_dir)
            res = launch_or_dry_run(cmd, tracker=tracker, dry_run=args.dry_run)
            if not res["dry_run"]:
                latest = find_latest_checkpoint(tracker.exp_dir / "checkpoints") or (tracker.exp_dir / "checkpoints")
                merged_dir = merge_lora_or_fsdp_to_hf(
                    cfg["models"]["student"], latest, tracker.exp_dir / "checkpoints" / "hf_merged"
                )
                ptr = publish_latest_pointer("sft", merged_dir, cfg["paths"]["checkpoints_dir"])
                tracker.log(f"已发布 SFT 检查点指针: {ptr} -> {merged_dir}")
            print(f"[{tracker.exp_id}] SFT (verl) {'dry-run' if res['dry_run'] else 'completed'} -> {tracker.exp_dir}")


if __name__ == "__main__":
    main()
