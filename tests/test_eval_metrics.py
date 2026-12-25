"""测试无偏 Pass@K 计算、指标聚合与离线预测评测。"""

from __future__ import annotations

import numpy as np

from code_rl.evaluation.metrics import aggregate_eval_results, estimate_pass_at_k
from code_rl.evaluation.runner import build_eval_commands, evaluate_predictions_offline, render_comparison_markdown
from code_rl.config import load_stage_config
from code_rl.sandbox.local_subprocess import LocalSubprocessSandbox


def test_estimate_pass_at_k():
    assert estimate_pass_at_k(8, 0, 1) == 0.0
    assert estimate_pass_at_k(8, 8, 1) == 1.0
    assert np.isclose(estimate_pass_at_k(8, 4, 1), 0.5)
    # 8 选 4 对时，pass@5 必然为 1.0（最多 4 个错）
    assert estimate_pass_at_k(8, 4, 5) == 1.0


def test_offline_evaluation_and_summary():
    sbx = LocalSubprocessSandbox(timeout_seconds=3.0)
    samples = [
        {
            "task_id": "t1",
            "sample_idx": 0,
            "response": "<think>ok</think>\n```python\ndef sq(x): return x * x\n```",
            "test_spec": {"mode": "assert", "tests": ["assert sq(3) == 9"]},
            "truncated": False,
        },
        {
            "task_id": "t1",
            "sample_idx": 1,
            "response": "<think>wrong</think>\n```python\ndef sq(x): return x + x\n```",
            "test_spec": {"mode": "assert", "tests": ["assert sq(3) == 9"]},
            "truncated": True,
        },
    ]
    summary, evaluated = evaluate_predictions_offline(samples, sandbox=sbx, ks=(1, 2))
    assert len(evaluated) == 2
    assert summary["num_tasks"] == 1
    assert summary["pass_at_k"]["pass@1"] == 0.5
    assert summary["pass_at_k"]["pass@2"] == 1.0
    assert summary["truncation_rate"] == 0.5

    eval_cfg = load_stage_config("eval", hardware_profile="1xA800_80G")
    cmds = build_eval_commands(eval_cfg, "ckpt/grpo", "outputs/eval")
    assert "livecodebench" in cmds
    assert "evalplus_humaneval" in cmds
    assert "bigcodebench" in cmds

    md = render_comparison_markdown([{"exp_id": "EXP-1", "label": "SFT", "lcb_pass1": "0.31"}])
    assert "EXP-1" in md
