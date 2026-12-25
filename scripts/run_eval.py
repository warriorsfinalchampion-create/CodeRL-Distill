"""阶段三：Thinking-Aware 四基准防污染评测入口（默认原生内置基准，支持外部 CLI 与离线预测打分）。"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from code_rl.config import load_stage_config
from code_rl.evaluation.native_eval import run_native_benchmark_eval
from code_rl.evaluation.runner import build_eval_commands, evaluate_predictions_offline
from code_rl.experiment import ExperimentTracker
from code_rl.hardware import detect_hardware
from code_rl.sandbox.factory import create_sandbox
from code_rl.training.checkpoint_utils import resolve_checkpoint_pointer


def main() -> None:
    parser = argparse.ArgumentParser(description="运行阶段三代码评测流水线")
    parser.add_argument("--checkpoint", type=str, default=None, help="待评测模型或检查点路径/指针")
    parser.add_argument("--label", type=str, default=None, help="评测标签（如 base / sft / grpo / opd / sdpo）")
    parser.add_argument("--mode", type=str, default=None, choices=["native", "external"], help="评测执行模式")
    parser.add_argument("--predictions-file", type=str, default=None, help="可选：已有生成结果的 JSONL 文件（离线打分）")
    parser.add_argument("--benchmarks", type=str, default=None, help="逗号分隔基准名，覆盖 eval.yaml")
    parser.add_argument("--gpus", type=str, default="auto", help="GPU 数量: auto | 1 | 4 | 8")
    parser.add_argument("--dry-run", action="store_true", help="仅验证配置与生成完整评测命令")
    parser.add_argument("--output-dir", type=str, default=None, help="覆盖实验输出根目录")
    parser.add_argument("overrides", nargs="*", help="点分配置覆写")
    args = parser.parse_args()

    override_gpus = None if args.gpus == "auto" else int(args.gpus)
    hw_info = detect_hardware(override_gpus=override_gpus)
    extra = []
    if args.benchmarks:
        extra.append({"eval": {"benchmarks": [b.strip() for b in args.benchmarks.split(",") if b.strip()]}})

    cfg = load_stage_config("eval", hardware_profile=hw_info.profile_name, overrides=args.overrides, extra_dicts=extra)
    mode = args.mode or str(cfg["eval"].get("mode", "native"))
    outputs_dir = Path(args.output_dir or cfg["paths"]["outputs_dir"])
    ckpt = resolve_checkpoint_pointer(args.checkpoint or cfg["models"]["student"])
    label = args.label or Path(args.checkpoint or ckpt).stem

    with ExperimentTracker(
        outputs_dir=outputs_dir,
        resolved_config=cfg,
        project_root=PROJECT_ROOT,
        stage="evaluation",
        seed=int(cfg.get("seed", 42)),
        dataset_info={"benchmarks": cfg["eval"]["benchmarks"], "mode": mode},
        model_info={"checkpoint": ckpt, "label": label},
        hw_info=hw_info,
    ) as tracker:
        if args.predictions_file:
            pred_path = Path(args.predictions_file)
            samples: list[dict[str, Any]] = []
            with pred_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        samples.append(json.loads(line))
            sandbox = create_sandbox(cfg)
            ks = tuple(int(k) for k in cfg["eval"].get("ks", [1, 8]))
            summary, evaluated = evaluate_predictions_offline(samples, sandbox=sandbox, ks=ks)
            summary["label"] = label
            tracker.write_predictions(evaluated)
            tracker.record_metrics(summary)
            tracker.log(f"离线沙箱评测完成: {json.dumps(summary, ensure_ascii=False)}")
            print(f"[{tracker.exp_id}] 离线评测完成 -> {tracker.exp_dir}")
            return

        if args.dry_run:
            cmds = build_eval_commands(cfg, checkpoint_path=ckpt, eval_out_dir=tracker.exp_dir / "benchmarks")
            payload = {
                "dry_run": True,
                "executed": False,
                "mode": mode,
                "label": label,
                "checkpoint": ckpt,
                "commands": {name: " ".join(shlex.quote(t) for t in cmd) for name, cmd in cmds.items()},
            }
            tracker.record_metrics(payload)
            print(f"[{tracker.exp_id}] EVAL ({mode}) dry-run -> {tracker.exp_dir}")
            return

        if mode == "native":
            metrics = run_native_benchmark_eval(
                cfg=cfg,
                hw_info=hw_info,
                checkpoint_path=ckpt,
                label=label,
                tracker=tracker,
            )
            print(
                f"[{tracker.exp_id}] EVAL (native:{label}) completed -> "
                f"LCB={metrics['lcb_pass1']}, HE+={metrics['humaneval_plus_pass1']}, "
                f"MBPP+={metrics['mbpp_plus_pass1']}, BCB={metrics['bigcodebench_pass1']}"
            )
            return

        cmds = build_eval_commands(cfg, checkpoint_path=ckpt, eval_out_dir=tracker.exp_dir / "benchmarks")
        results: dict[str, Any] = {"label": label, "mode": "external", "checkpoint": ckpt, "benchmarks": {}}
        for name, cmd in cmds.items():
            tracker.log(f"开始执行外部评测 [{name}]: {' '.join(shlex.quote(t) for t in cmd)}")
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
            tracker.log(proc.stdout[-4000:])
            if proc.returncode != 0:
                tracker.log(proc.stderr[-4000:])
                raise RuntimeError(f"评测基准 {name} 运行失败，exit_code={proc.returncode}")
            results["benchmarks"][name] = {"exit_code": 0, "status": "completed"}
        tracker.record_metrics(results)
        print(f"[{tracker.exp_id}] EVAL (external) 完成 -> {tracker.exp_dir}")


if __name__ == "__main__":
    main()
