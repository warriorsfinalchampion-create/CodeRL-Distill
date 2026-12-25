"""沙箱工厂与多进程/多线程并发评测调度工具。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from code_rl.sandbox.base import CodeSandbox, SandboxResult
from code_rl.sandbox.local_subprocess import LocalSubprocessSandbox
from code_rl.sandbox.sandbox_fusion import SandboxFusionClient


def create_sandbox(cfg: dict[str, Any]) -> CodeSandbox:
    """根据配置构建代码执行沙箱实例。"""
    sbx_cfg = cfg.get("sandbox", {})
    backend = str(sbx_cfg.get("backend", "local_subprocess"))
    timeout = float(sbx_cfg.get("timeout_seconds", 5.0))

    if backend == "sandbox_fusion":
        endpoint = str(sbx_cfg.get("sandbox_fusion_endpoint", "http://127.0.0.1:8080"))
        return SandboxFusionClient(endpoint=endpoint, timeout_seconds=timeout)
    if backend == "local_subprocess":
        return LocalSubprocessSandbox(
            timeout_seconds=timeout,
            memory_limit_mb=int(sbx_cfg.get("memory_limit_mb", 1024)),
            enable_ast_guard=bool(sbx_cfg.get("enable_ast_guard", True)),
        )
    raise ValueError(f"未知沙箱后端类型: {backend}")


def evaluate_batch(
    sandbox: CodeSandbox,
    items: list[tuple[str, dict[str, Any] | list[str]]],
    max_workers: int = 8,
) -> list[SandboxResult]:
    """并发运行一批 (code, test_spec) 评测任务，保持原始顺序返回。"""
    if not items:
        return []
    workers = max(1, min(int(max_workers), len(items)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(sandbox.run_tests, code, spec) for code, spec in items]
        return [fut.result() for fut in futures]
