"""加固版无特权 Python subprocess 进程隔离沙箱（支持 assert 单测与 stdin/stdout 竞赛评测）。"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any

from code_rl.sandbox.ast_guard import check_code_safety
from code_rl.sandbox.base import CodeSandbox, SandboxResult


def _build_assert_runner_script(code_file: str, result_file: str, tests: list[str], setup_code: str) -> str:
    tests_json = json.dumps(tests, ensure_ascii=False)
    setup_json = json.dumps(setup_code, ensure_ascii=False)
    return textwrap.dedent(
        f"""
        import contextlib
        import io
        import json
        import traceback

        RESULT_PATH = {result_file!r}
        CODE_PATH = {code_file!r}
        TESTS = json.loads({tests_json!r})
        SETUP_CODE = json.loads({setup_json!r})

        def main():
            ns = {{"__name__": "__sandbox_solution__"}}
            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            try:
                with open(CODE_PATH, "r", encoding="utf-8") as f:
                    src = f.read()
                with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                    if SETUP_CODE.strip():
                        exec(compile(SETUP_CODE, "<setup>", "exec"), ns)
                    exec(compile(src, "<solution>", "exec"), ns)
            except Exception as exc:
                payload = {{
                    "passed": False,
                    "passed_tests": 0,
                    "total_tests": len(TESTS),
                    "error_type": (
                        "SYNTAX"
                        if isinstance(exc, SyntaxError)
                        else ("ASSERTION" if isinstance(exc, AssertionError) else "RUNTIME")
                    ),
                    "stdout": stdout_buf.getvalue()[:2000],
                    "stderr": stderr_buf.getvalue()[:2000],
                    "traceback": traceback.format_exc()[-2000:],
                    "first_failure": f"{{type(exc).__name__}}: {{exc}}",
                }}
                with open(RESULT_PATH, "w", encoding="utf-8") as rf:
                    json.dump(payload, rf, ensure_ascii=False)
                return

            passed_cnt = 0
            first_failure = ""
            error_type = "NONE"
            tb_text = ""
            for idx, stmt in enumerate(TESTS):
                try:
                    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                        exec(compile(stmt, f"<test_{{idx}}>", "exec"), ns)
                    passed_cnt += 1
                except AssertionError as exc:
                    if not first_failure:
                        error_type = "ASSERTION"
                        tb_text = traceback.format_exc()[-1500:]
                        detail = str(exc).strip()
                        first_failure = f"Test #{{idx + 1}} failed: {{stmt}}" + (f" ({{detail}})" if detail else "")
                except Exception as exc:
                    if not first_failure:
                        error_type = "RUNTIME"
                        tb_text = traceback.format_exc()[-1500:]
                        first_failure = f"Test #{{idx + 1}} raised {{type(exc).__name__}}: {{exc}} | stmt={{stmt}}"

            payload = {{
                "passed": passed_cnt == len(TESTS) and len(TESTS) > 0,
                "passed_tests": passed_cnt,
                "total_tests": len(TESTS),
                "error_type": "NONE" if passed_cnt == len(TESTS) else error_type,
                "stdout": stdout_buf.getvalue()[:2000],
                "stderr": stderr_buf.getvalue()[:2000],
                "traceback": tb_text,
                "first_failure": first_failure,
            }}
            with open(RESULT_PATH, "w", encoding="utf-8") as rf:
                json.dump(payload, rf, ensure_ascii=False)

        if __name__ == "__main__":
            main()
        """
    )


def _build_stdio_runner_script(code_file: str, result_file: str, tests: list[dict[str, str]]) -> str:
    tests_json = json.dumps(tests, ensure_ascii=False)
    return textwrap.dedent(
        f"""
        import contextlib
        import io
        import json
        import sys
        import traceback

        RESULT_PATH = {result_file!r}
        CODE_PATH = {code_file!r}
        TESTS = json.loads({tests_json!r})

        def _norm(s: str) -> str:
            return "\\n".join(line.rstrip() for line in s.strip().splitlines())

        def main():
            with open(CODE_PATH, "r", encoding="utf-8") as f:
                src = f.read()
            try:
                compiled = compile(src, "<solution>", "exec")
            except SyntaxError as exc:
                payload = {{
                    "passed": False,
                    "passed_tests": 0,
                    "total_tests": len(TESTS),
                    "error_type": "SYNTAX",
                    "stdout": "",
                    "stderr": "",
                    "traceback": traceback.format_exc()[-1500:],
                    "first_failure": f"SyntaxError: {{exc}}",
                }}
                with open(RESULT_PATH, "w", encoding="utf-8") as rf:
                    json.dump(payload, rf, ensure_ascii=False)
                return

            passed_cnt = 0
            first_failure = ""
            error_type = "NONE"
            tb_text = ""
            last_out = ""
            last_err = ""
            for idx, case in enumerate(TESTS):
                inp = str(case.get("input", ""))
                exp = str(case.get("output", ""))
                in_buf = io.StringIO(inp)
                out_buf = io.StringIO()
                err_buf = io.StringIO()
                old_stdin = sys.stdin
                ns = {{"__name__": "__main__"}}
                try:
                    sys.stdin = in_buf
                    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                        exec(compiled, ns)
                    actual = out_buf.getvalue()
                    last_out = actual[:1000]
                    last_err = err_buf.getvalue()[:1000]
                    if _norm(actual) == _norm(exp):
                        passed_cnt += 1
                    elif not first_failure:
                        error_type = "ASSERTION"
                        first_failure = (
                            f"Case #{{idx + 1}} mismatch | input={{inp[:200]!r}} | "
                            f"expected={{exp[:200]!r}} | actual={{actual[:200]!r}}"
                        )
                except SystemExit:
                    actual = out_buf.getvalue()
                    if _norm(actual) == _norm(exp):
                        passed_cnt += 1
                    elif not first_failure:
                        error_type = "ASSERTION"
                        first_failure = (
                            f"Case #{{idx + 1}} mismatch | input={{inp[:200]!r}} | "
                            f"expected={{exp[:200]!r}} | actual={{actual[:200]!r}}"
                        )
                except Exception as exc:
                    if not first_failure:
                        error_type = "RUNTIME"
                        tb_text = traceback.format_exc()[-1500:]
                        first_failure = f"Case #{{idx + 1}} raised {{type(exc).__name__}}: {{exc}}"
                finally:
                    sys.stdin = old_stdin

            payload = {{
                "passed": passed_cnt == len(TESTS) and len(TESTS) > 0,
                "passed_tests": passed_cnt,
                "total_tests": len(TESTS),
                "error_type": "NONE" if passed_cnt == len(TESTS) else error_type,
                "stdout": last_out,
                "stderr": last_err,
                "traceback": tb_text,
                "first_failure": first_failure,
            }}
            with open(RESULT_PATH, "w", encoding="utf-8") as rf:
                json.dump(payload, rf, ensure_ascii=False)

        if __name__ == "__main__":
            main()
        """
    )


def _build_pytest_module_runner_script(code_file: str, test_file: str, result_file: str) -> str:
    return textwrap.dedent(
        f"""
        import contextlib
        import io
        import json
        import os
        import sys
        import traceback

        RESULT_PATH = {result_file!r}
        CODE_PATH = {code_file!r}
        TEST_PATH = {test_file!r}

        def main():
            sol_dir = os.path.dirname(CODE_PATH)
            if sol_dir not in sys.path:
                sys.path.insert(0, sol_dir)

            with open(TEST_PATH, "r", encoding="utf-8") as tf:
                test_src = tf.read()

            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()

            # 若测试用到 @pytest / pytest. / fixture 参数（如 capsys, tmp_path），优先通过 pytest.main 执行
            use_pytest = ("@pytest" in test_src or "pytest." in test_src or any(
                fx in test_src for fx in ("(capsys", "(tmp_path", "(monkeypatch", "(tmpdir", "capsys,", "tmp_path,")
            ))
            if use_pytest:
                try:
                    import pytest
                except ImportError:
                    pytest = None
                if pytest is not None:
                    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                        rc = pytest.main(["-q", "--tb=short", "-p", "no:cacheprovider", TEST_PATH])
                    out_txt = stdout_buf.getvalue()
                    err_txt = stderr_buf.getvalue()
                    passed = (rc == 0)
                    payload = {{
                        "passed": passed,
                        "passed_tests": 1 if passed else 0,
                        "total_tests": 1,
                        "error_type": "NONE" if passed else ("ASSERTION" if "AssertionError" in out_txt else "RUNTIME"),
                        "stdout": out_txt[:2000],
                        "stderr": err_txt[:2000],
                        "traceback": "" if passed else out_txt[-1500:],
                        "first_failure": "" if passed else (out_txt.strip().splitlines()[-1] if out_txt.strip() else f"pytest exit={{rc}}"),
                    }}
                    with open(RESULT_PATH, "w", encoding="utf-8") as rf:
                        json.dump(payload, rf, ensure_ascii=False)
                    return

            # 轻量高并发路径：加载 solution 到全局命名空间 + 执行 test_solution.py 并逐个调用 test_*()
            ns = {{"__name__": "__sandbox_test__"}}
            try:
                with open(CODE_PATH, "r", encoding="utf-8") as cf:
                    sol_src = cf.read()
                with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                    exec(compile(sol_src, CODE_PATH, "exec"), ns)
                    exec(compile(test_src, TEST_PATH, "exec"), ns)
            except Exception as exc:
                payload = {{
                    "passed": False,
                    "passed_tests": 0,
                    "total_tests": 1,
                    "error_type": (
                        "SYNTAX"
                        if isinstance(exc, SyntaxError)
                        else ("ASSERTION" if isinstance(exc, AssertionError) else "RUNTIME")
                    ),
                    "stdout": stdout_buf.getvalue()[:2000],
                    "stderr": stderr_buf.getvalue()[:2000],
                    "traceback": traceback.format_exc()[-2000:],
                    "first_failure": f"{{type(exc).__name__}}: {{exc}}",
                }}
                with open(RESULT_PATH, "w", encoding="utf-8") as rf:
                    json.dump(payload, rf, ensure_ascii=False)
                return

            test_fns = [(name, obj) for name, obj in ns.items() if name.startswith("test_") and callable(obj)]
            if not test_fns:
                payload = {{
                    "passed": False,
                    "passed_tests": 0,
                    "total_tests": 1,
                    "error_type": "SANDBOX_ERROR",
                    "stdout": stdout_buf.getvalue()[:2000],
                    "stderr": stderr_buf.getvalue()[:2000],
                    "traceback": "",
                    "first_failure": "未在测试模块中发现任何 test_* 测试函数",
                }}
                with open(RESULT_PATH, "w", encoding="utf-8") as rf:
                    json.dump(payload, rf, ensure_ascii=False)
                return

            passed_cnt = 0
            first_failure = ""
            error_type = "NONE"
            tb_text = ""
            for fn_name, fn_obj in test_fns:
                try:
                    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                        fn_obj()
                    passed_cnt += 1
                except AssertionError as exc:
                    if not first_failure:
                        error_type = "ASSERTION"
                        tb_text = traceback.format_exc()[-1500:]
                        detail = str(exc).strip()
                        first_failure = f"{{fn_name}} failed" + (f": {{detail}}" if detail else "")
                except Exception as exc:
                    if not first_failure:
                        error_type = "RUNTIME"
                        tb_text = traceback.format_exc()[-1500:]
                        first_failure = f"{{fn_name}} raised {{type(exc).__name__}}: {{exc}}"

            payload = {{
                "passed": passed_cnt == len(test_fns),
                "passed_tests": passed_cnt,
                "total_tests": len(test_fns),
                "error_type": "NONE" if passed_cnt == len(test_fns) else error_type,
                "stdout": stdout_buf.getvalue()[:2000],
                "stderr": stderr_buf.getvalue()[:2000],
                "traceback": tb_text,
                "first_failure": first_failure,
            }}
            with open(RESULT_PATH, "w", encoding="utf-8") as rf:
                json.dump(payload, rf, ensure_ascii=False)

        if __name__ == "__main__":
            main()
        """
    )


def _format_concise_feedback(
    error_type: str,
    passed_tests: int,
    total_tests: int,
    first_failure: str,
    tb_text: str,
) -> str:
    if error_type == "NONE":
        return f"ALL_PASSED ({passed_tests}/{total_tests})"
    parts = [f"ERROR_TYPE: {error_type}", f"PASSED: {passed_tests}/{total_tests}"]
    if first_failure:
        parts.append(f"FIRST_FAILURE: {first_failure}")
    if tb_text:
        parts.append(f"TRACEBACK:\n{tb_text}")
    return "\n".join(parts)


class LocalSubprocessSandbox(CodeSandbox):
    """基于独立临时目录、AST 预检、环境变量隔离、资源限额与进程组强杀的轻量沙箱。"""

    def __init__(
        self,
        timeout_seconds: float = 5.0,
        memory_limit_mb: int = 1024,
        enable_ast_guard: bool = True,
    ) -> None:
        self.timeout_seconds = float(timeout_seconds)
        self.memory_limit_mb = int(memory_limit_mb)
        self.enable_ast_guard = bool(enable_ast_guard)

    def _build_safe_env(self, tmpdir: str | None = None) -> dict[str, str]:
        safe_env = {
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "MALLOC_ARENA_MAX": "2",
            "MPLBACKEND": "Agg",
        }
        for key in ("PATH", "SystemRoot", "COMSPEC", "WINDIR", "TEMP", "TMP", "TMPDIR", "LD_LIBRARY_PATH"):
            if key in os.environ:
                safe_env[key] = os.environ[key]
        if tmpdir:
            mpl_cache = os.path.join(tempfile.gettempdir(), "code_rl_mpl_cache")
            os.makedirs(mpl_cache, exist_ok=True)
            safe_env["TMPDIR"] = tmpdir
            safe_env["TMP"] = tmpdir
            safe_env["TEMP"] = tmpdir
            safe_env["MPLCONFIGDIR"] = mpl_cache
            safe_env["XDG_CACHE_HOME"] = mpl_cache
        return safe_env

    def _make_preexec_fn(self, timeout_sec: float):
        if os.name != "posix":
            return None

        mem_bytes = self.memory_limit_mb * 1024 * 1024
        vmem_bytes = max(mem_bytes * 8, 16 * 1024 * 1024 * 1024)
        cpu_secs = max(2, int(timeout_sec) + 2)

        def _apply_limits() -> None:
            import resource  # type: ignore

            for res_name, limit_val in (
                ("RLIMIT_CPU", (cpu_secs, cpu_secs)),
                ("RLIMIT_DATA", (mem_bytes * 4, mem_bytes * 4)),
                ("RLIMIT_AS", (vmem_bytes, vmem_bytes)),
                ("RLIMIT_FSIZE", (64 * 1024 * 1024, 64 * 1024 * 1024)),
            ):
                res_id = getattr(resource, res_name, None)
                if res_id is not None:
                    try:
                        resource.setrlimit(res_id, limit_val)
                    except (ValueError, OSError):
                        pass

        return _apply_limits

    def run_tests(
        self,
        code: str,
        test_spec: dict[str, Any] | list[str],
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        t0 = time.perf_counter()
        timeout = float(timeout_seconds or self.timeout_seconds)

        if not code or not code.strip():
            return SandboxResult(
                passed=False,
                pass_rate=0.0,
                passed_tests=0,
                total_tests=0,
                error_type="EMPTY_CODE",
                first_failure="候选代码为空",
                concise_feedback="ERROR_TYPE: EMPTY_CODE\nFIRST_FAILURE: 未提取到可执行 Python 代码",
                elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        if self.enable_ast_guard:
            safe, reason = check_code_safety(code)
            if not safe:
                err_type = "SYNTAX" if reason.startswith("SYNTAX:") else "SECURITY_BLOCKED"
                return SandboxResult(
                    passed=False,
                    pass_rate=0.0,
                    passed_tests=0,
                    total_tests=0,
                    error_type=err_type,
                    first_failure=reason,
                    concise_feedback=f"ERROR_TYPE: {err_type}\nFIRST_FAILURE: {reason}",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
                )

        if isinstance(test_spec, list):
            mode = "assert"
            tests = test_spec
            setup_code = ""
            test_code = ""
        else:
            mode = str(test_spec.get("mode", "assert"))
            tests = test_spec.get("tests", [])
            setup_code = str(test_spec.get("setup_code", ""))
            test_code = str(test_spec.get("test_code", ""))

        total_tests = 1 if (mode == "pytest_module" and test_code.strip()) else len(tests)
        if total_tests == 0:
            return SandboxResult(
                passed=False,
                pass_rate=0.0,
                passed_tests=0,
                total_tests=0,
                error_type="SANDBOX_ERROR",
                first_failure="测试集为空",
                concise_feedback="ERROR_TYPE: SANDBOX_ERROR\nFIRST_FAILURE: 题目缺少可执行测试用例",
                elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        with tempfile.TemporaryDirectory(prefix="code_rl_sbx_") as tmpdir:
            tmp_path = Path(tmpdir)
            code_file = tmp_path / "solution.py"
            runner_file = tmp_path / "runner.py"
            result_file = tmp_path / "result.json"

            code_file.write_text(code, encoding="utf-8")
            if mode == "pytest_module":
                test_file = tmp_path / "test_solution.py"
                test_file.write_text(test_code, encoding="utf-8")
                runner_src = _build_pytest_module_runner_script(str(code_file), str(test_file), str(result_file))
            elif mode == "stdio":
                runner_src = _build_stdio_runner_script(str(code_file), str(result_file), tests)
            else:
                runner_src = _build_assert_runner_script(
                    str(code_file), str(result_file), [str(t) for t in tests], setup_code
                )
            runner_file.write_text(runner_src, encoding="utf-8")

            popen_kwargs: dict[str, Any] = {
                "cwd": tmpdir,
                "env": self._build_safe_env(tmpdir=tmpdir),
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
            }
            if os.name == "posix":
                popen_kwargs["start_new_session"] = True
                popen_kwargs["preexec_fn"] = self._make_preexec_fn(timeout)
            else:
                popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

            proc = subprocess.Popen([sys.executable, "-I", str(runner_file)], **popen_kwargs)
            try:
                proc_out, proc_err = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    proc.kill()
                proc.communicate()
                return SandboxResult(
                    passed=False,
                    pass_rate=0.0,
                    passed_tests=0,
                    total_tests=total_tests,
                    error_type="TIMEOUT",
                    first_failure=f"Execution timed out after {timeout:.1f}s",
                    concise_feedback=f"ERROR_TYPE: TIMEOUT\nPASSED: 0/{total_tests}\nFIRST_FAILURE: 代码执行超过 {timeout:.1f}s 被强制终止",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
                )

            if not result_file.exists():
                err_msg = (proc_err or proc_out or "沙箱子进程异常退出且未写出结果文件")[:1000]
                return SandboxResult(
                    passed=False,
                    pass_rate=0.0,
                    passed_tests=0,
                    total_tests=total_tests,
                    error_type="RUNTIME",
                    stderr=err_msg,
                    first_failure=err_msg,
                    concise_feedback=f"ERROR_TYPE: RUNTIME\nPASSED: 0/{total_tests}\nFIRST_FAILURE: {err_msg}",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
                )

            raw = json.loads(result_file.read_text(encoding="utf-8"))
            passed_cnt = int(raw.get("passed_tests", 0))
            tot_cnt = max(1, int(raw.get("total_tests", total_tests)))
            err_type = str(raw.get("error_type", "NONE"))
            first_failure = str(raw.get("first_failure", ""))
            tb_text = str(raw.get("traceback", ""))
            return SandboxResult(
                passed=bool(raw.get("passed", False)),
                pass_rate=round(passed_cnt / tot_cnt, 4),
                passed_tests=passed_cnt,
                total_tests=tot_cnt,
                error_type=err_type,
                stdout=str(raw.get("stdout", "")),
                stderr=str(raw.get("stderr", "")),
                traceback=tb_text,
                first_failure=first_failure,
                concise_feedback=_format_concise_feedback(err_type, passed_cnt, tot_cnt, first_failure, tb_text),
                elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
            )
