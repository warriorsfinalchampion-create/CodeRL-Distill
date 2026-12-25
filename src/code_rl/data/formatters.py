"""将清洗后的代码样本转换为 SFT 与 verl RL（GRPO/OPD/SDPO 共享）标准格式。"""

from __future__ import annotations

import json
from typing import Any

SYSTEM_PROMPT = (
    "You are an expert Python programmer. Think step by step inside <think>...</think> "
    "tags, then provide a complete, self-contained Python solution inside a ```python``` code block."
)


def build_chat_messages(problem_prompt: str) -> list[dict[str, str]]:
    """构造 Qwen3 对话输入消息列表。"""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": problem_prompt.strip()},
    ]


def format_sft_record(
    problem_id: str,
    problem_prompt: str,
    cot_thought: str,
    solution_code: str,
    source: str = "unknown",
    test_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """构造带 <think>...</think> + ```python``` 的标准 SFT 训练样本。"""
    assistant_content = (
        f"<think>\n{cot_thought.strip()}\n</think>\n\n"
        f"```python\n{solution_code.strip()}\n```"
    )
    return {
        "id": problem_id,
        "source": source,
        "prompt": problem_prompt.strip(),
        "messages": [
            *build_chat_messages(problem_prompt),
            {"role": "assistant", "content": assistant_content},
        ],
        "response": assistant_content,
        "test_spec": test_spec or {},
    }


def count_test_cases(test_spec: dict[str, Any] | list[Any]) -> int:
    """统计 assert / stdio / pytest_module 测试规格中的测试用例数。"""
    if isinstance(test_spec, list):
        return len(test_spec)
    if not isinstance(test_spec, dict):
        return 0
    mode = str(test_spec.get("mode", "assert"))
    if mode == "pytest_module":
        code = str(test_spec.get("test_code", ""))
        fn_cnt = sum(1 for ln in code.splitlines() if ln.lstrip().startswith("def test_"))
        assert_cnt = sum(1 for ln in code.splitlines() if "assert " in ln)
        return max(fn_cnt, assert_cnt)
    return len(test_spec.get("tests", []))


def format_verl_rl_record(
    problem_id: str,
    problem_prompt: str,
    test_spec: dict[str, Any],
    reference_solution: str = "",
    reference_cot: str = "",
    source: str = "unknown",
) -> dict[str, Any]:
    """构造同时兼容 GRPO / OPD / SDPO 三算法的共享样本格式。"""
    return {
        "id": problem_id,
        "data_source": source,
        "ability": "code",
        "prompt": build_chat_messages(problem_prompt),
        "raw_prompt": problem_prompt.strip(),
        "reward_model": {
            "style": "rule",
            "ground_truth": json.dumps(test_spec, ensure_ascii=False),
        },
        "extra_info": {
            "problem_id": problem_id,
            "source": source,
            "reference_solution": reference_solution.strip(),
            "reference_cot": reference_cot.strip(),
            "num_tests": count_test_cases(test_spec),
        },
    }
