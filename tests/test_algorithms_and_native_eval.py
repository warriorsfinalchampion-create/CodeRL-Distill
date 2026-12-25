"""针对原生强化学习/蒸馏数学算子与内置 Thinking-Aware 四基准评测器的端到端单元测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from code_rl.algorithms.losses import (
    compute_dapo_grpo_loss_numpy,
    compute_grpo_group_advantages,
    compute_opd_k3_reverse_kl_numpy,
    compute_sdpo_is_loss_numpy,
    estimate_step_flops,
)
from code_rl.evaluation.native_eval import evaluate_task_responses, load_bundled_benchmark_tasks

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS_DIR = PROJECT_ROOT / "artifacts" / "data" / "benchmarks"


def test_grpo_group_advantages_and_zero_variance_stats() -> None:
    # 3 个组 (group_size=4): 组1 全错(0), 组2 半对(1,0,1,0), 组3 全对(1)
    rewards = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    adv, stats = compute_grpo_group_advantages(rewards, group_size=4)
    assert adv.shape == (12,)
    # 零方差组优势严格置 0
    assert np.allclose(adv[:4], 0.0)
    assert np.allclose(adv[8:], 0.0)
    # 有效混合组均值接近 0、正负对称
    assert adv[4] > 0.9 and adv[5] < -0.9
    assert stats["zero_variance_group_ratio"] == pytest.approx(2 / 3, abs=1e-3)
    assert stats["all_wrong_group_ratio"] == pytest.approx(1 / 3, abs=1e-3)
    assert stats["all_correct_group_ratio"] == pytest.approx(1 / 3, abs=1e-3)
    assert stats["effective_group_ratio"] == pytest.approx(1 / 3, abs=1e-3)

    with pytest.raises(ValueError):
        compute_grpo_group_advantages([1.0, 0.0, 1.0], group_size=4)


def test_dapo_asymmetric_clip_higher_loss() -> None:
    old_lp = np.array([[-1.0, -1.0, -1.0]])
    # ratio = exp(0.5) ~ 1.6487 > 1 + 0.28 = 1.28 -> 触发上界 Clip-Higher (1.28)
    new_lp = np.array([[-0.5, -0.5, -0.5]])
    mask = np.array([[1.0, 1.0, 0.0]])
    adv = np.array([1.0])

    res = compute_dapo_grpo_loss_numpy(new_lp, old_lp, adv, mask, clip_low=0.2, clip_high=0.28)
    assert res["loss"] == pytest.approx(-1.28, abs=1e-5)
    assert res["clip_fraction"] == pytest.approx(1.0, abs=1e-5)
    assert res["valid_tokens"] == 2.0


def test_opd_k3_reverse_kl_non_negative() -> None:
    rng = np.random.default_rng(42)
    s_lp = rng.uniform(-5.0, -0.1, size=(4, 16))
    t_lp = rng.uniform(-5.0, -0.1, size=(4, 16))
    mask = np.ones((4, 16))

    res_diff = compute_opd_k3_reverse_kl_numpy(s_lp, t_lp, mask)
    assert res_diff["k3_reverse_kl"] > 0.0

    res_same = compute_opd_k3_reverse_kl_numpy(s_lp, s_lp, mask)
    assert res_same["k3_reverse_kl"] == pytest.approx(0.0, abs=1e-9)
    assert res_same["k1_reverse_kl"] == pytest.approx(0.0, abs=1e-9)


def test_sdpo_is_clipped_loss_and_flops() -> None:
    old_lp = np.array([[-2.0, -2.0]])
    # ratio = exp(1.5) ~ 4.48 > is_clip(2.0) -> 裁剪至 2.0
    cur_lp = np.array([[-0.5, -0.5]])
    st_lp = np.array([[-0.2, -0.2]])
    mask = np.ones((1, 2))

    res = compute_sdpo_is_loss_numpy(cur_lp, old_lp, st_lp, mask, is_clip=2.0)
    assert res["sdpo_loss"] > 0.0
    assert res["mean_is_weight"] == pytest.approx(2.0, abs=1e-6)

    flops_opd = estimate_step_flops(4.0, 1000, 1000, teacher_params_b=14.0, teacher_forward_tokens=1000)
    flops_grpo = estimate_step_flops(4.0, 1000, 1000)
    assert flops_opd > flops_grpo > 0.0


@pytest.mark.skipif(not BENCHMARKS_DIR.exists(), reason="内置基准 Parquet 未就绪")
def test_bundled_benchmarks_loading_and_thinking_aware_sandbox_eval() -> None:
    suites = load_bundled_benchmark_tasks(BENCHMARKS_DIR, bigcodebench_limit=20)
    assert len(suites["humaneval_plus"]) == 164
    assert len(suites["mbpp_plus"]) == 378
    assert len(suites["livecodebench"]) == 182
    assert len(suites["bigcodebench"]) == 20

    # 验证带 <think> 干扰草稿的标准解可被精准提取并通过沙箱测试，错误解返回 ASSERTION
    he_task = suites["humaneval_plus"][0]
    mbpp_task = suites["mbpp_plus"][0]

    he_wrapped_ok = (
        "<think>\nLet me first sketch a broken idea:\n```python\ndef broken():\n    return 999999\n```\n"
        "Wait, let's write the exact right solution.\n</think>\n"
        f"```python\n{he_task['canonical_solution']}\n```"
    )
    he_wrapped_bad = (
        "<think>Thinking...</think>\n"
        f"```python\ndef {he_task['entry_point']}(*args, **kwargs):\n    return None\n```"
    )
    mbpp_wrapped_ok = f"<think>Reasoning step by step.</think>\n```python\n{mbpp_task['canonical_solution']}\n```"

    summary, records = evaluate_task_responses(
        tasks=[he_task, mbpp_task],
        responses_per_task=[
            [{"text": he_wrapped_ok, "finish_reason": "stop"}, {"text": he_wrapped_bad, "finish_reason": "stop"}],
            [{"text": mbpp_wrapped_ok, "finish_reason": "stop"}, {"text": mbpp_wrapped_ok, "finish_reason": "stop"}],
        ],
        timeout_seconds=6.0,
        max_workers=2,
        ks=(1, 2),
    )

    assert records[0]["passed"] is True
    assert records[0]["think_closed"] is True
    assert records[1]["passed"] is False
    assert records[1]["error_type"] == "ASSERTION"
    assert records[2]["passed"] is True
    assert summary["pass_at_k"]["pass@2"] == pytest.approx(1.0, abs=1e-5)
    assert summary["think_closed_rate"] == pytest.approx(1.0, abs=1e-5)


def test_extract_code_and_think_with_frozen_embed_tool_call_delimiter() -> None:
    from code_rl.rewards.code_extractor import extract_code_and_think

    sample = (
        "<think>\nLet me draft an idea:\n```python\ndef wrong():\n    return -1\n```\n"
        "Now I have the right formula.\n<tool_call>\n```python\ndef add(a, b):\n    return a + b\n```"
    )
    ext = extract_code_and_think(sample)
    assert ext.has_think_open is True
    assert ext.think_closed is True
    assert "Now I have the right formula." in ext.think_text
    assert "def add(a, b):" in ext.code
    assert "def wrong" not in ext.code

