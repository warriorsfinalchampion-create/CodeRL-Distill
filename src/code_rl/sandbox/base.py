"""统一的代码执行沙箱抽象接口与结构化返回模型。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class SandboxResult:
    """单次代码执行与单元测试结果（同时服务于 GRPO 标量奖励与 SDPO 文本反馈）。"""

    passed: bool
    pass_rate: float
    passed_tests: int
    total_tests: int
    error_type: str  # NONE | SYNTAX | RUNTIME | ASSERTION | TIMEOUT | SECURITY_BLOCKED | EMPTY_CODE | SANDBOX_ERROR
    stdout: str = ""
    stderr: str = ""
    traceback: str = ""
    first_failure: str = ""
    concise_feedback: str = ""
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CodeSandbox(ABC):
    """代码执行沙箱抽象基类。"""

    @abstractmethod
    def run_tests(
        self,
        code: str,
        test_spec: dict[str, Any] | list[str],
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        """在隔离环境中运行候选代码及其单元测试并返回结构化结果。"""
