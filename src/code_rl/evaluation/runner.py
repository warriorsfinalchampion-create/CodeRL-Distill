"""三维防污染评测命令组装、本地预测评测与横评汇总报表生成。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from code_rl.evaluation.metrics import aggregate_eval_results
from code_rl.rewards.grpo_reward import compute_grpo_reward
from code_rl.sandbox.base import CodeSandbox


def build_eval_commands(
    cfg: dict[str, Any],
    checkpoint_path: str,
    eval_out_dir: str | Path,
) -> dict[str, list[str]]:
    """为 LiveCodeBench / EvalPlus / BigCodeBench 构建标准化评测命令行。"""
    eval_cfg = cfg.get("eval", {})
    dec = eval_cfg.get("decoding", {})
    benchmarks = eval_cfg.get("benchmarks", ["livecodebench", "evalplus", "bigcodebench"])
    out_root = Path(eval_out_dir)

    temp = float(dec.get("temperature", 0.6))
    top_p = float(dec.get("top_p", 0.95))
    n_samples = int(dec.get("n_samples", 8))
    max_tokens = int(dec.get("max_new_tokens", 4096))
    backend = str(eval_cfg.get("backend", "vllm"))

    cmds: dict[str, list[str]] = {}
    if "livecodebench" in benchmarks:
        cmds["livecodebench"] = [
            sys.executable,
            "-m",
            "lcb_runner.runner.main",
            "--model",
            checkpoint_path,
            "--scenario",
            "codegeneration",
            "--release_version",
            str(eval_cfg.get("livecodebench_release", "release_v5")),
            "--n",
            str(n_samples),
            "--temperature",
            str(temp),
            "--top_p",
            str(top_p),
            "--max_tokens",
            str(max_tokens),
            "--evaluate",
            "--output_dir",
            str(out_root / "livecodebench"),
        ]

    if "evalplus" in benchmarks:
        for ds in eval_cfg.get("evalplus_datasets", ["humaneval", "mbpp"]):
            cmds[f"evalplus_{ds}"] = [
                "evalplus.evaluate",
                "--model",
                checkpoint_path,
                "--dataset",
                str(ds),
                "--backend",
                backend,
                "--n_samples",
                str(n_samples),
                "--temperature",
                str(temp),
                "--greedy" if temp == 0.0 else "--root",
                str(out_root / f"evalplus_{ds}"),
            ]

    if "bigcodebench" in benchmarks:
        cmds["bigcodebench"] = [
            "bigcodebench.evaluate",
            "--model",
            checkpoint_path,
            "--split",
            str(eval_cfg.get("bigcodebench_split", "instruct")),
            "--subset",
            str(eval_cfg.get("bigcodebench_subset", "hard")),
            "--backend",
            backend,
            "--n_samples",
            str(n_samples),
            "--temperature",
            str(temp),
            "--save_path",
            str(out_root / "bigcodebench" / "results.jsonl"),
        ]

    return cmds


def evaluate_predictions_offline(
    samples: list[dict[str, Any]],
    sandbox: CodeSandbox,
    ks: tuple[int, ...] = (1, 8),
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """使用内置沙箱对已生成的样本列表进行客观单元测试评测并聚合指标。"""
    evaluated: list[dict[str, Any]] = []
    for sample in samples:
        resp = str(sample.get("response", ""))
        test_spec = sample.get("test_spec", {})
        reward, sbx_res = compute_grpo_reward(resp, test_spec=test_spec, sandbox=sandbox, mode="binary")
        evaluated.append(
            {
                "task_id": str(sample.get("task_id", sample.get("id", "unknown"))),
                "sample_idx": int(sample.get("sample_idx", 0)),
                "passed": bool(sbx_res.passed),
                "reward": reward,
                "error_type": sbx_res.error_type,
                "first_failure": sbx_res.first_failure,
                "response_chars": len(resp),
                "truncated": bool(sample.get("truncated", False)),
            }
        )
    summary = aggregate_eval_results(evaluated, ks=ks)
    return summary, evaluated


def render_comparison_markdown(runs: list[dict[str, Any]]) -> str:
    """将多个检查点/算法（Instruct / SFT / GRPO / OPD / SDPO）的指标汇总为对比 Markdown 表。"""
    lines = [
        "# 算法横向评测对比汇总",
        "",
        "| 实验 ID | 模型 / 算法阶段 | LiveCodeBench Pass@1 | HumanEval+ Pass@1 | MBPP+ Pass@1 | BigCodeBench Pass@1 | 截断率 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in runs:
        lines.append(
            f"| {r.get('exp_id', 'N/A')} | {r.get('label', 'N/A')} | "
            f"{r.get('lcb_pass1', '未评测')} | {r.get('humaneval_plus_pass1', '未评测')} | "
            f"{r.get('mbpp_plus_pass1', '未评测')} | {r.get('bigcodebench_pass1', '未评测')} | "
            f"{r.get('truncation_rate', 'N/A')} |"
        )
    return "\n".join(lines) + "\n"
