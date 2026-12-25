"""基于 N-gram 重叠的评测基准防污染过滤器（对齐 KodCode / OpenCodeReasoning 9-gram 实践）。"""

from __future__ import annotations

import re
from typing import Iterable


def normalize_text(text: str) -> str:
    """统一大小写与空白符，降低格式差异导致的漏检。"""
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    return cleaned


def extract_ngrams(text: str, n: int = 9) -> set[tuple[str, ...]]:
    """提取规范化词级 N-gram；对不足 n 个词的短文本退化为完整词序列签名。"""
    tokens = re.findall(r"[a-z0-9_]+|[^\w\s]", normalize_text(text))
    if not tokens:
        return set()
    if len(tokens) < n:
        return {tuple(tokens)}
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


class NgramDecontaminator:
    """针对 LiveCodeBench / EvalPlus / BigCodeBench 评测题库的 N-gram 查重器。"""

    def __init__(self, benchmark_texts: Iterable[str] | None = None, ngram_size: int = 9) -> None:
        self.ngram_size = int(ngram_size)
        self._index: set[tuple[str, ...]] = set()
        if benchmark_texts:
            self.add_benchmark_texts(benchmark_texts)

    def add_benchmark_texts(self, texts: Iterable[str]) -> int:
        added = 0
        for txt in texts:
            grams = extract_ngrams(txt, self.ngram_size)
            self._index.update(grams)
            added += len(grams)
        return added

    def is_contaminated(self, candidate_text: str) -> bool:
        if not self._index:
            return False
        grams = extract_ngrams(candidate_text, self.ngram_size)
        return any(g in self._index for g in grams)

    def filter_records(
        self,
        records: list[dict],
        text_key: str = "prompt",
    ) -> tuple[list[dict], int]:
        """过滤命中评测集 N-gram 的样本，返回 (干净样本列表, 被剔除数量)。"""
        clean: list[dict] = []
        removed = 0
        for rec in records:
            if self.is_contaminated(str(rec.get(text_key, ""))):
                removed += 1
            else:
                clean.append(rec)
        return clean, removed
