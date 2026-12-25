"""阶段二：GRPO / OPD / SDPO 三路统一启动脚本（支持原生分阶段隔离引擎与 verl 双后端）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from code_rl.algorithms.native_rl import run_native_rl
from code_rl.config import load_stage_config
from code_rl.experiment import ExperimentTracker
from code_rl.hardware import detect_hardware
from code_rl.training.checkpoint_merger import merge_lora_or_fsdp_to_hf
from code_rl.training.checkpoint_utils import (
    find_latest_checkpoint,
    publish_latest_pointer,
    resolve_checkpoint_pointer,
)
from code_rl.training.verl_launcher import build_rl_command, launch_or_dry_run


def main() -> None:
    parser = argparse.ArgumentParser(description="运行阶段二在线强化学习/自蒸馏算法")
    parser.add_argument("--algo", required=True, choices=["grpo", "opd", "sdpo"], help="算法分支")
    parser.add_argument("--backend", type=str, default=None, choices=["native", "verl"], help="训练引擎后端")
    parser.add_argument("--init-checkpoint", type=str, default=None, help="SFT 初始检查点路径或指针")
    parser.add_argument("--gpus", type=str, default="auto", help="GPU 数量: auto | 1 | 4 | 8")
    parser.add_argument("--dry-run", action="store_true", help="仅验证配置与生成完整命令")
    parser.add_argument("--output-dir", type=str, default=None, help="覆盖实验输出根目录")
    parser.add_argument("overrides", nargs="*", help="点分配置覆写，如 rl.total_steps=200")
    args = parser.parse_args()

    override_gpus = None if args.gpus == "auto" else int(args.gpus)
    hw_info = detect_hardware(override_gpus=override_gpus)
    cfg = load_stage_config(args.algo, hardware_profile=hw_info.profile_name, overrides=args.overrides)
    backend = args.backend or str(cfg["rl"].get("backend", "native"))
    outputs_dir = Path(args.output_dir or cfg["paths"]["outputs_dir"])
    init_ckpt = resolve_checkpoint_pointer(args.init_checkpoint or cfg["models"]["student"])

    model_info = {"init_checkpoint": init_ckpt, "student": cfg["models"]["student"], "backend": backend}
    if args.algo == "opd":
        model_info["teacher"] = cfg["rl"]["teacher_model"]

    with ExperimentTracker(
        outputs_dir=outputs_dir,
        resolved_config=cfg,
        project_root=PROJECT_ROOT,
        stage=f"rl_{args.algo}",
        seed=int(cfg.get("seed", 42)),
        dataset_info={"train_file": cfg["rl"]["train_file"], "val_file": cfg["rl"]["val_file"]},
        model_info=model_info,
        hw_info=hw_info,
    ) as tracker:
        if backend == "native":
            if args.dry_run:
                tracker.record_metrics(
                    {
                        "dry_run": True,
                        "executed": False,
                        "backend": "native",
                        "algo": args.algo,
                        "init_checkpoint": init_ckpt,
                        "n_gpus": hw_info.effective_gpus,
                    }
                )
                print(f"[{tracker.exp_id}] {args.algo.upper()} (native) dry-run -> {tracker.exp_dir}")
                return
            merged_dir = run_native_rl(
                algo=args.algo,
                cfg=cfg,
                hw_info=hw_info,
                init_checkpoint=init_ckpt,
                tracker=tracker,
            )
            ptr = publish_latest_pointer(args.algo, merged_dir, cfg["paths"]["checkpoints_dir"])
            tracker.log(f"已发布 {args.algo.upper()} 合并后 HF 检查点指针: {ptr} -> {merged_dir}")
            print(f"[{tracker.exp_id}] {args.algo.upper()} (native) completed -> {merged_dir}")
        else:
            cmd = build_rl_command(
                algo=args.algo,
                cfg=cfg,
                hw_info=hw_info,
                init_checkpoint=init_ckpt,
                output_dir=tracker.exp_dir,
            )
            res = launch_or_dry_run(cmd, tracker=tracker, dry_run=args.dry_run)
            if not res["dry_run"]:
                latest = find_latest_checkpoint(tracker.exp_dir / "checkpoints") or (tracker.exp_dir / "checkpoints")
                merged_dir = merge_lora_or_fsdp_to_hf(
                    init_ckpt, latest, tracker.exp_dir / "checkpoints" / "hf_merged"
                )
                ptr = publish_latest_pointer(args.algo, merged_dir, cfg["paths"]["checkpoints_dir"])
                tracker.log(f"已发布 {args.algo.upper()} 检查点指针: {ptr} -> {merged_dir}")
            print(f"[{tracker.exp_id}] {args.algo.upper()} (verl) {'dry-run' if res['dry_run'] else 'completed'} -> {tracker.exp_dir}")


if __name__ == "__main__":
    main()
