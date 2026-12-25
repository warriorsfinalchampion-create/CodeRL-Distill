"""bytedance/SandboxFusion HTTP 客户端适配器（预留容器化沙箱升级接口）。"""

from __future__ import annotations

import json
import time
from typing import Any

import requests

from code_rl.sandbox.base import CodeSandbox, SandboxResult


class SandboxFusionClient(CodeSandbox):
    """通过 HTTP API 调用 SandboxFusion 执行测试并映射为统一 SandboxResult。"""

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:8080",
        timeout_seconds: float = 5.0,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.timeout_seconds = float(timeout_seconds)

    def _compose_script(self, code: str, test_spec: dict[str, Any] | list[str]) -> tuple[str, int]:
        if isinstance(test_spec, list):
            tests = test_spec
            setup_code = ""
        else:
            tests = test_spec.get("tests", [])
            setup_code = str(test_spec.get("setup_code", ""))
        tests_json = json.dumps([str(t) for t in tests], ensure_ascii=False)
        script = (
            f"{setup_code}\n{code}\n\n"
            f"__tests = {tests_json}\n"
            "for __idx, __stmt in enumerate(__tests):\n"
            "    exec(compile(__stmt, f'<test_{__idx}>', 'exec'))\n"
            "print(f'__SANDBOX_PASSED__={len(__tests)}/{len(__tests)}')\n"
        )
        return script, len(tests)

    def run_tests(
        self,
        code: str,
        test_spec: dict[str, Any] | list[str],
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        t0 = time.perf_counter()
        timeout = float(timeout_seconds or self.timeout_seconds)
        script, total_tests = self._compose_script(code, test_spec)

        payload = {
            "code": script,
            "language": "python",
            "run_timeout": timeout,
        }
        try:
            resp = requests.post(
                f"{self.endpoint}/run_code",
                json=payload,
                timeout=timeout + 3.0,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            return SandboxResult(
                passed=False,
                pass_rate=0.0,
                passed_tests=0,
                total_tests=total_tests,
                error_type="SANDBOX_ERROR",
                stderr=str(exc),
                first_failure=f"SandboxFusion 请求失败: {exc}",
                concise_feedback=f"ERROR_TYPE: SANDBOX_ERROR\nFIRST_FAILURE: {exc}",
                elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        run_result = data.get("run_result") or {}
        status = str(data.get("status", run_result.get("status", ""))).lower()
        stdout = str(run_result.get("stdout", ""))
        stderr = str(run_result.get("stderr", ""))
        ret_code = run_result.get("return_code", -1)

        if status == "timeout" or "timeout" in str(run_result.get("status", "")).lower():
            return SandboxResult(
                passed=False,
                pass_rate=0.0,
                passed_tests=0,
                total_tests=total_tests,
                error_type="TIMEOUT",
                stdout=stdout,
                stderr=stderr,
                first_failure=f"Execution timed out ({timeout:.1f}s)",
                concise_feedback=f"ERROR_TYPE: TIMEOUT\nPASSED: 0/{total_tests}",
                elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        passed = (status == "success" or ret_code == 0) and (
            f"__SANDBOX_PASSED__={total_tests}/{total_tests}" in stdout or not stderr
        )
        if passed:
            return SandboxResult(
                passed=True,
                pass_rate=1.0,
                passed_tests=total_tests,
                total_tests=total_tests,
                error_type="NONE",
                stdout=stdout,
                stderr=stderr,
                concise_feedback=f"ALL_PASSED ({total_tests}/{total_tests})",
                elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        err_type = "ASSERTION" if "AssertionError" in stderr else "RUNTIME"
        first_line = stderr.strip().splitlines()[-1] if stderr.strip() else "Execution failed"
        return SandboxResult(
            passed=False,
            pass_rate=0.0,
            passed_tests=0,
            total_tests=total_tests,
            error_type=err_type,
            stdout=stdout,
            stderr=stderr,
            traceback=stderr[-1500:],
            first_failure=first_line,
            concise_feedback=f"ERROR_TYPE: {err_type}\nFIRST_FAILURE: {first_line}\nTRACEBACK:\n{stderr[-1200:]}",
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
