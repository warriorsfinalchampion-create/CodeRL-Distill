"""SDPO（arXiv:2601.20802）沙箱文本反馈裁剪与 Self-Teacher 提示构建。"""

from __future__ import annotations

from code_rl.sandbox.base import SandboxResult


def format_sdpo_feedback(result: SandboxResult, max_chars: int = 2000) -> str:
    """将沙箱执行结果提炼为低噪声、严格限长的环境反馈文本。"""
    if result.passed:
        return f"Verification passed: all {result.total_tests} unit tests succeeded."

    raw = result.concise_feedback.strip()
    if not raw:
        raw = f"ERROR_TYPE: {result.error_type}\nFIRST_FAILURE: {result.first_failure}"

    if len(raw) <= max_chars:
        return raw

    head_len = max_chars // 2
    tail_len = max_chars - head_len - 25
    return f"{raw[:head_len]}\n... [truncated] ...\n{raw[-max(0, tail_len):]}"


def build_sdpo_self_teacher_prompt(
    problem_prompt: str,
    failed_response: str,
    feedback_text: str,
    max_failed_chars: int = 3600,
    passed: bool = False,
) -> str:
    """构建 SDPO Self-Teacher 条件提示，保留首尾确保末尾 Python 代码块不被截断。"""
    trimmed_attempt = failed_response.strip()
    if len(trimmed_attempt) > max_failed_chars:
        head_n = max_failed_chars // 3
        tail_n = max(0, max_failed_chars - head_n - 40)
        trimmed_attempt = (
            f"{trimmed_attempt[:head_n]}\n... [middle reasoning truncated] ...\n{trimmed_attempt[-tail_n:]}"
        )

    if passed:
        return (
            f"{problem_prompt.strip()}\n\n"
            "### Previous Attempt (Verified Correct)\n"
            f"{trimmed_attempt}\n\n"
            "### Execution Feedback from Unit Tests\n"
            f"{feedback_text.strip()}\n\n"
            "### Instruction\n"
            "The solution above passed all unit tests. Keep the reasoning concise inside <think>...</think> "
            "and output the clean, verified ```python``` code block."
        )

    return (
        f"{problem_prompt.strip()}\n\n"
        "### Previous Attempt (Failed)\n"
        f"{trimmed_attempt}\n\n"
        "### Execution Feedback from Unit Tests\n"
        f"{feedback_text.strip()}\n\n"
        "### Instruction for Self-Correction\n"
        "Analyze the execution feedback above, fix the bug in the reasoning and implementation, "
        "and provide the corrected solution inside <think>...</think> and a ```python``` code block."
    )
