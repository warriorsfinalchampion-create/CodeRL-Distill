"""实验产出自动扫描、多算法横评汇总表与典型失败案例提取脚本。"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from code_rl.config import load_stage_config


def generate_summary_report(outputs_dir: str | Path) -> tuple[dict[str, Any], str]:
    """扫描 outputs_dir 下所有 EXP-* 目录并生成对比汇总 JSON 与 Markdown 报告。"""
    root = Path(outputs_dir)
    exp_dirs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("EXP-")) if root.exists() else []

    runs: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    error_totals: dict[str, Counter[str]] = {}
    sample_failures: list[dict[str, Any]] = []

    for exp_dir in exp_dirs:
        meta_path = exp_dir / "meta.json"
        metrics_path = exp_dir / "metrics.json"
        pred_path = exp_dir / "predictions.jsonl"

        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}

        stage = str(meta.get("stage", "unknown"))
        status = str(meta.get("status", "unknown"))
        hw_profile = str(meta.get("hardware_profile", "unknown"))
        duration = meta.get("duration_seconds")

        runs.append(
            {
                "exp_id": exp_dir.name,
                "stage": stage,
                "status": status,
                "hardware_profile": hw_profile,
                "duration_seconds": duration,
                "dry_run": bool(metrics.get("dry_run", False)),
            }
        )

        if stage == "evaluation" and not metrics.get("dry_run", False):
            label = str(metrics.get("label") or meta.get("model", {}).get("label") or exp_dir.name)
            pass_k = metrics.get("pass_at_k", {})
            eval_rows.append(
                {
                    "exp_id": exp_dir.name,
                    "label": label,
                    "lcb_pass1": metrics.get("lcb_pass1", "N/A"),
                    "humaneval_plus_pass1": metrics.get("humaneval_plus_pass1", "N/A"),
                    "mbpp_plus_pass1": metrics.get("mbpp_plus_pass1", "N/A"),
                    "bigcodebench_pass1": metrics.get("bigcodebench_pass1", "N/A"),
                    "pass_at_1": pass_k.get("pass@1", "N/A"),
                    "pass_at_8": pass_k.get("pass@8", "N/A"),
                    "avg_response_chars": metrics.get("avg_response_chars", "N/A"),
                    "truncation_rate": metrics.get("truncation_rate", "N/A"),
                    "benchmarks": metrics.get("benchmarks", {}),
                }
            )
            err_bd = metrics.get("error_breakdown", {})
            if isinstance(err_bd, dict):
                error_totals.setdefault(f"{exp_dir.name}:{label}", Counter()).update({k: int(v) for k, v in err_bd.items()})

            if pred_path.exists() and len(sample_failures) < 10:
                with pred_path.open("r", encoding="utf-8") as pf:
                    for line in pf:
                        if len(sample_failures) >= 10:
                            break
                        rec = json.loads(line)
                        if not rec.get("passed", True):
                            sample_failures.append(
                                {
                                    "exp_id": exp_dir.name,
                                    "label": label,
                                    "task_id": rec.get("task_id"),
                                    "error_type": rec.get("error_type"),
                                    "first_failure": str(rec.get("first_failure", ""))[:200],
                                }
                            )

    md_lines = [
        "# Code RL 实验汇总与对比分析报告",
        "",
        f"- **扫描实验目录总数**：{len(exp_dirs)}",
        "",
        "## 1. 评测指标对比",
        "",
    ]
    if eval_rows:
        md_lines.extend(
            [
                "| 实验 ID | 模型 / 阶段 | LiveCodeBench Pass@1 | HumanEval+ Pass@1 | MBPP+ Pass@1 | BigCodeBench Pass@1 | 综合 Pass@1 | 综合 Pass@8 | 截断率 |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for row in eval_rows:
            md_lines.append(
                f"| {row['exp_id']} | {row['label']} | {row['lcb_pass1']} | "
                f"{row['humaneval_plus_pass1']} | {row['mbpp_plus_pass1']} | {row['bigcodebench_pass1']} | "
                f"{row['pass_at_1']} | {row['pass_at_8']} | {row['truncation_rate']} |"
            )
    else:
        md_lines.append("暂无真实 GPU 评测记录（仅存在 dry-run 或未执行评测）。")

    md_lines.extend(["", "## 2. 错误类型分布", ""])
    if error_totals:
        for label, cnt in error_totals.items():
            dist = ", ".join(f"{k}: {v}" for k, v in cnt.most_common())
            md_lines.append(f"- **{label}**：{dist}")
    else:
        md_lines.append("暂无错误分布统计。")

    md_lines.extend(["", "## 3. 典型失败案例抽样（最多 10 条）", ""])
    if sample_failures:
        for idx, sf in enumerate(sample_failures, 1):
            md_lines.append(f"{idx}. `[{sf['label']} / {sf['task_id']}]` **{sf['error_type']}**: `{sf['first_failure']}`")
    else:
        md_lines.append("暂无失败样本记录。")

    md_lines.extend(
        [
            "",
            "## 4. 全量实验流水线记录索引",
            "",
            "| 实验 ID | 阶段 | 状态 | 硬件档位 | 耗时(s) | Dry-Run |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for r in runs:
        md_lines.append(
            f"| {r['exp_id']} | {r['stage']} | {r['status']} | {r['hardware_profile']} | {r['duration_seconds']} | {r['dry_run']} |"
        )

    summary_json = {
        "total_experiments": len(exp_dirs),
        "evaluations": eval_rows,
        "error_totals": {k: dict(v) for k, v in error_totals.items()},
        "sample_failures": sample_failures,
        "runs": runs,
    }
    return summary_json, "\n".join(md_lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="生成多算法实验对比与误差分析报告")
    parser.add_argument("--outputs-dir", type=str, default=None, help="实验输出根目录")
    args = parser.parse_args()

    cfg = load_stage_config("eval")
    out_dir = Path(args.outputs_dir or cfg["paths"]["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_json, summary_md = generate_summary_report(out_dir)
    json_path = out_dir / "comparison_summary.json"
    md_path = out_dir / "comparison_summary.md"
    json_path.write_text(json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(summary_md, encoding="utf-8")
    print(f"已生成汇总报告: {md_path} ({summary_json['total_experiments']} runs)")


if __name__ == "__main__":
    main()
