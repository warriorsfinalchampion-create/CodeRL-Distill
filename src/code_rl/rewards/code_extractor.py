"""从模型响应中解析 <think> 推理链与 Python 代码块。"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

# Qwen3-4B-Instruct-2507 在冻结词嵌入层做 LoRA SFT 后，闭合思考块可能输出 </think> 或临近特殊分隔符 <tool_call> / </tool_call>
_THINK_RE = re.compile(r"<think>(.*?)(?:</think>|</tool_call>|<tool_call>)", re.DOTALL)
_PY_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_CODE_STARTER_RE = re.compile(r"^(?:from\s+\S+\s+import\s+|import\s+\S+|def\s+[A-Za-z_]|class\s+[A-Za-z_]|@[A-Za-z_])", re.MULTILINE)


def _try_extract_unfenced_python(region: str) -> str:
    """当闭合思考标签后模型直接输出无三反引号包裹的合法 Python 代码（如 BigCodeBench）时安全提取。"""
    cleaned = region.strip()
    if not cleaned:
        return ""
    # 剥离可能残留的孤立反引号行
    lines = [ln for ln in cleaned.splitlines() if ln.strip() not in {"```", "```python", "```py"}]
    candidate = "\n".join(lines).strip()
    if not candidate:
        return ""
    for cand in (candidate, candidate[m.start() :].strip() if (m := _CODE_STARTER_RE.search(candidate)) else ""):
        if not cand or not any(kw in cand for kw in ("def ", "class ", "import ", "return ")):
            continue
        try:
            tree = ast.parse(cand)
        except SyntaxError:
            continue
        if tree.body and any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom))
            for node in tree.body
        ):
            return cand
    return ""


@dataclass
class ExtractedResponse:
    """结构化解析后的模型输出。"""

    has_think_open: bool
    think_closed: bool
    think_text: str
    code: str
    format_valid: bool


def extract_code_and_think(response_text: str) -> ExtractedResponse:
    """提取模型响应中的 <think>...</think> 推理链与最后一个 Python 代码块（兼容闭合思考后无反引号合法代码）。"""
    text = response_text or ""
    has_open = "<think>" in text
    think_match = _THINK_RE.search(text)
    think_closed = think_match is not None
    think_text = think_match.group(1).strip() if think_match else ""

    search_region = text[think_match.end() :] if think_match else text
    code_matches = _PY_BLOCK_RE.findall(search_region)
    if not code_matches and think_match:
        unfenced = _try_extract_unfenced_python(search_region)
        if unfenced:
            return ExtractedResponse(
                has_think_open=has_open,
                think_closed=True,
                think_text=think_text,
                code=unfenced,
                format_valid=True,
            )
        code_matches = _PY_BLOCK_RE.findall(text)

    if code_matches:
        code = code_matches[-1].strip()
        format_valid = think_closed and bool(code)
    else:
        code = ""
        format_valid = False

    return ExtractedResponse(
        has_think_open=has_open,
        think_closed=think_closed,
        think_text=think_text,
        code=code,
        format_valid=format_valid,
    )
