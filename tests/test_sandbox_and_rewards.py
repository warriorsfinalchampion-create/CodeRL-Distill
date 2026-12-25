"""测试代码安全沙箱、AST 预检、GRPO 奖励、SDPO 文本反馈与 SandboxFusion 客户端。"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from code_rl.rewards.code_extractor import extract_code_and_think
from code_rl.rewards.grpo_reward import compute_grpo_reward, verl_compute_score
from code_rl.rewards.sdpo_feedback import build_sdpo_self_teacher_prompt, format_sdpo_feedback
from code_rl.sandbox.ast_guard import check_code_safety
from code_rl.sandbox.local_subprocess import LocalSubprocessSandbox
from code_rl.sandbox.sandbox_fusion import SandboxFusionClient


def test_ast_guard_blocks_dangerous_code():
    safe_ok, _ = check_code_safety("def add(a, b):\n    return a + b")
    assert safe_ok is True

    for bad_code in (
        "import os\nos.system('rm -rf /')",
        "import shutil\nshutil.rmtree('/tmp/x')",
        "import socket\nsocket.socket()",
        "import subprocess\nsubprocess.run(['ls'])",
    ):
        ok, reason = check_code_safety(bad_code)
        assert ok is False
        assert "SECURITY_BLOCKED" in reason


def test_local_subprocess_sandbox_all_modes():
    sbx = LocalSubprocessSandbox(timeout_seconds=1.5, memory_limit_mb=512)
    tests = {"mode": "assert", "tests": ["assert add(1, 2) == 3", "assert add(-1, 1) == 0"]}

    # 1. 全部通过
    res_ok = sbx.run_tests("def add(a, b):\n    return a + b\n", tests)
    assert res_ok.passed is True
    assert res_ok.pass_rate == 1.0
    assert res_ok.error_type == "NONE"

    # 2. 断言失败（含首个失败用例）
    res_fail = sbx.run_tests("def add(a, b):\n    return a - b\n", tests)
    assert res_fail.passed is False
    assert res_fail.error_type == "ASSERTION"
    assert "Test #1 failed" in res_fail.first_failure

    # 3. 运行时异常
    res_rt = sbx.run_tests("def add(a, b):\n    return 1 / 0\n", tests)
    assert res_rt.passed is False
    assert res_rt.error_type == "RUNTIME"
    assert "ZeroDivisionError" in res_rt.first_failure

    # 4. 死循环超时强杀
    res_to = sbx.run_tests("def add(a, b):\n    while True:\n        pass\n", tests, timeout_seconds=0.8)
    assert res_to.passed is False
    assert res_to.error_type == "TIMEOUT"

    # 5. stdin/stdout 竞赛模式
    stdio_spec = {"mode": "stdio", "tests": [{"input": "2 5\n", "output": "7\n"}, {"input": "10 20\n", "output": "30\n"}]}
    res_stdio = sbx.run_tests("a, b = map(int, input().split())\nprint(a + b)", stdio_spec)
    assert res_stdio.passed is True
    assert res_stdio.passed_tests == 2


def test_grpo_reward_and_sdpo_feedback():
    resp_good = "<think>Add two numbers.</think>\n```python\ndef add(a, b):\n    return a + b\n```"
    extracted = extract_code_and_think(resp_good)
    assert extracted.format_valid is True

    spec = {"mode": "assert", "tests": ["assert add(2, 3) == 5", "assert add(0, 0) == 0"]}
    score, res = compute_grpo_reward(resp_good, spec, mode="binary")
    assert score == 1.0
    assert res.passed is True

    assert verl_compute_score("kodcode", resp_good, spec) == 1.0

    resp_bad = "<think>Subtract mistakenly.</think>\n```python\ndef add(a, b):\n    return a - b\n```"
    score_bad, res_bad = compute_grpo_reward(resp_bad, spec, mode="binary")
    assert score_bad == 0.0
    fb = format_sdpo_feedback(res_bad, max_chars=500)
    assert "ASSERTION" in fb
    prompt = build_sdpo_self_teacher_prompt("Write add(a, b).", resp_bad, fb)
    assert "Execution Feedback from Unit Tests" in prompt


def test_sandbox_fusion_client_mocked():
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "status": "Success",
        "run_result": {"status": "Finished", "return_code": 0, "stdout": "__SANDBOX_PASSED__=1/1", "stderr": ""},
    }
    client = SandboxFusionClient(endpoint="http://127.0.0.1:8080")
    with patch("code_rl.sandbox.sandbox_fusion.requests.post", return_value=mock_resp):
        res = client.run_tests("def f(x): return x", ["assert f(1) == 1"])
    assert res.passed is True
    assert res.error_type == "NONE"


def test_local_subprocess_pytest_module_mode():
    sbx = LocalSubprocessSandbox(timeout_seconds=5.0, memory_limit_mb=512)
    test_code = (
        "from solution import mul\n\n"
        "def test_mul_pos():\n"
        "    assert mul(2, 3) == 6\n\n"
        "def test_mul_zero():\n"
        "    assert mul(0, 9) == 0\n"
    )
    res_ok = sbx.run_tests("def mul(a, b):\n    return a * b\n", {"mode": "pytest_module", "test_code": test_code})
    assert res_ok.passed is True
    assert res_ok.passed_tests == 2

    res_fail = sbx.run_tests("def mul(a, b):\n    return a + b\n", {"mode": "pytest_module", "test_code": test_code})
    assert res_fail.passed is False
    assert res_fail.error_type == "ASSERTION"
    assert "test_mul_pos" in res_fail.first_failure

