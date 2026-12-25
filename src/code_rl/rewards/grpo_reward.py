"""GRPO 规则奖励计算器及 verl 框架原生 compute_score 适配接口。"""

from __future__ import annotations

import json
from typing import Any

from code_rl.rewards.code_extractor import extract_code_and_think
from code_rl.sandbox.base import CodeSandbox, SandboxResult
from code_rl.sandbox.local_subprocess import LocalSubprocessSandbox

_DEFAULT_SANDBOX: CodeSandbox | None = None


def _get_default_sandbox() -> CodeSandbox:
    global _DEFAULT_SANDBOX
    if _DEFAULT_SANDBOX is None:
        _DEFAULT_SANDBOX = LocalSubprocessSandbox(timeout_seconds=5.0, memory_limit_mb=1024)
    return _DEFAULT_SANDBOX


def compute_grpo_reward(
    response_text: str,
    test_spec: dict[str, Any] | list[str],
    sandbox: CodeSandbox | None = None,
    mode: str = "binary",
    format_penalty: float = 0.0,
) -> tuple[float, SandboxResult]:
    """计算单条响应的 GRPO 规则奖励（DeepCoder 二值全过奖励或 AceCoder 通过率奖励）。"""
    extracted = extract_code_and_think(response_text)
    sbx = sandbox or _get_default_sandbox()

    if not extracted.code:
        res = SandboxResult(
            passed=False,
            pass_rate=0.0,
            passed_tests=0,
            total_tests=0,
            error_type="EMPTY_CODE",
            first_failure="未从模型响应中提取到 Python 代码块",
            concise_feedback="ERROR_TYPE: EMPTY_CODE\nFIRST_FAILURE: 响应中缺少 ```python``` 代码块",
        )
        return float(-abs(format_penalty)) if format_penalty else 0.0, res

    res = sbx.run_tests(extracted.code, test_spec)
    if mode == "binary":
        score = 1.0 if res.passed else 0.0
    elif mode == "pass_rate":
        score = float(res.pass_rate)
    else:
        raise ValueError(f"不支持的 GRPO 奖励模式: {mode}")

    if format_penalty and not extracted.think_closed:
        score = max(0.0, score - abs(float(format_penalty)))
    return score, res


def verl_compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
) -> float:
    """兼容 verl custom_reward_function 标准的入口函数。"""
    del data_source
    test_spec = ground_truth
    if isinstance(ground_truth, str):
        try:
            test_spec = json.loads(ground_truth)
        except json.JSONDecodeError:
            test_spec = {"mode": "assert", "tests": [ground_truth]}

    mode = "binary"
    if extra_info and "reward_mode" in extra_info:
        mode = str(extra_info["reward_mode"])

    score, _ = compute_grpo_reward(solution_str, test_spec=test_spec, mode=mode)
    return float(score)
