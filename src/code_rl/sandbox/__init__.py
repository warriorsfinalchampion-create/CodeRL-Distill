"""代码执行沙箱模块（统一接口 + 加固无特权进程隔离 + SandboxFusion 适配器）。"""

from code_rl.sandbox.ast_guard import check_code_safety
from code_rl.sandbox.base import CodeSandbox, SandboxResult
from code_rl.sandbox.factory import create_sandbox, evaluate_batch
from code_rl.sandbox.local_subprocess import LocalSubprocessSandbox
from code_rl.sandbox.sandbox_fusion import SandboxFusionClient

__all__ = [
    "CodeSandbox",
    "LocalSubprocessSandbox",
    "SandboxFusionClient",
    "SandboxResult",
    "check_code_safety",
    "create_sandbox",
    "evaluate_batch",
]
