"""无偏 Pass@K 估算与三维诊断指标汇总。"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Chen et al. 无偏 Pass@k 估计：1 - C(n-c, k) / C(n, k)。"""
    if n <= 0 or k <= 0:
        return 0.0
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def aggregate_eval_results(
    records: list[dict[str, Any]],
    ks: tuple[int, ...] = (1, 8),
) -> dict[str, Any]:
    """按题目分组统计 Pass@K、平均输出长度、截断率及错误分布。"""
    if not records:
        return {
            "num_tasks": 0,
            "num_samples": 0,
            "pass_at_k": {f"pass@{k}": 0.0 for k in ks},
            "avg_response_chars": 0.0,
            "truncation_rate": 0.0,
            "error_breakdown": {},
        }

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    error_counts: Counter[str] = Counter()
    total_chars = 0
    truncated_cnt = 0

    for rec in records:
        tid = str(rec.get("task_id", "unknown"))
        by_task[tid].append(rec)
        err = str(rec.get("error_type", "NONE" if rec.get("passed") else "UNKNOWN"))
        error_counts[err] += 1
        total_chars += int(rec.get("response_chars", len(str(rec.get("response", "")))))
        if rec.get("truncated"):
            truncated_cnt += 1

    pass_scores: dict[str, float] = {}
    for k in ks:
        per_task = []
        for task_samples in by_task.values():
            n = len(task_samples)
            c = sum(1 for s in task_samples if s.get("passed"))
            per_task.append(estimate_pass_at_k(n, c, min(k, n)))
        pass_scores[f"pass@{k}"] = round(float(np.mean(per_task)), 4)

    n_samples = len(records)
    return {
        "num_tasks": len(by_task),
        "num_samples": n_samples,
        "pass_at_k": pass_scores,
        "avg_response_chars": round(total_chars / n_samples, 2),
        "truncation_rate": round(truncated_cnt / n_samples, 4),
        "error_breakdown": dict(error_counts),
    }
