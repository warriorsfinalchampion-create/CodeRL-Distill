"""静态 AST 安全预检：拦截高危系统调用与破坏性模块导入。"""

from __future__ import annotations

import ast

FORBIDDEN_MODULES = frozenset(
    {
        "subprocess",
        "socket",
        "http",
        "urllib",
        "requests",
        "ftplib",
        "smtplib",
        "ctypes",
        "multiprocessing",
        "pty",
        "fcntl",
        "resource",
        "signal",
        "importlib",
    }
)

FORBIDDEN_OS_ATTRS = frozenset(
    {
        "system",
        "popen",
        "remove",
        "unlink",
        "rmdir",
        "removedirs",
        "rename",
        "replace",
        "kill",
        "killpg",
        "fork",
        "execv",
        "execl",
        "execve",
        "spawnl",
        "spawnv",
        "environ",
    }
)

FORBIDDEN_SHUTIL_ATTRS = frozenset({"rmtree", "move", "copy", "copytree"})

FORBIDDEN_BUILTINS = frozenset({"eval", "exec", "compile", "__import__", "open"})


def check_code_safety(code: str, allow_open: bool = False) -> tuple[bool, str]:
    """检查 Python 代码语法并拦截高危导入或函数调用。返回 (是否安全, 拦截说明)。"""
    if not code or not code.strip():
        return False, "EMPTY_CODE: 候选代码为空"

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SYNTAX: 第 {exc.lineno} 行语法错误 - {exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in FORBIDDEN_MODULES:
                    return False, f"SECURITY_BLOCKED: 禁止导入模块 '{alias.name}'"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root_mod = node.module.split(".")[0]
                if root_mod in FORBIDDEN_MODULES:
                    return False, f"SECURITY_BLOCKED: 禁止从模块 '{node.module}' 导入"
        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name):
                if node.value.id == "os" and node.attr in FORBIDDEN_OS_ATTRS:
                    return False, f"SECURITY_BLOCKED: 禁止调用 'os.{node.attr}'"
                if node.value.id == "shutil" and node.attr in FORBIDDEN_SHUTIL_ATTRS:
                    return False, f"SECURITY_BLOCKED: 禁止调用 'shutil.{node.attr}'"
                if node.value.id == "pathlib" and node.attr in {"Path"}:
                    return False, "SECURITY_BLOCKED: 禁止直接使用 pathlib.Path 访问文件系统"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in FORBIDDEN_BUILTINS:
                    if allow_open and node.func.id == "open":
                        continue
                    return False, f"SECURITY_BLOCKED: 禁止调用内置函数 '{node.func.id}'"

    return True, "OK"
