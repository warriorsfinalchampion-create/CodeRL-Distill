"""OPD 词表对齐（Qwen3-4B vs Qwen3-14B）与 K1 Reverse-KL 计算工具。"""

from __future__ import annotations

from typing import Any

import numpy as np


def align_vocab_logits(
    student_logits: Any,
    teacher_logits: Any,
    effective_vocab_size: int = 151669,
) -> tuple[Any, Any]:
    """截断学生(151936)与教师(152064)尾部 padding 词表至有效对齐维度(151669)。"""
    s_vocab = student_logits.shape[-1]
    t_vocab = teacher_logits.shape[-1]
    cut = min(int(effective_vocab_size), int(s_vocab), int(t_vocab))
    if cut <= 0:
        raise ValueError(f"无效的对齐词表维度: {cut}")
    return student_logits[..., :cut], teacher_logits[..., :cut]


def compute_k1_reverse_kl(
    student_logprobs: np.ndarray,
    teacher_logprobs: np.ndarray,
    response_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """基于学生采样序列上的对数概率差计算无偏 K1 Reverse-KL 估计。"""
    s_lp = np.asarray(student_logprobs, dtype=np.float64)
    t_lp = np.asarray(teacher_logprobs, dtype=np.float64)
    if s_lp.shape != t_lp.shape:
        raise ValueError(f"logprobs 形状不一致: {s_lp.shape} vs {t_lp.shape}")

    token_rkl = s_lp - t_lp
    if response_mask is None:
        mask = np.ones_like(token_rkl, dtype=np.float64)
    else:
        mask = np.asarray(response_mask, dtype=np.float64)
        if mask.shape != token_rkl.shape:
            raise ValueError(f"response_mask 形状不一致: {mask.shape} vs {token_rkl.shape}")

    denom = float(np.sum(mask))
    mean_rkl = float(np.sum(token_rkl * mask) / denom) if denom > 0 else 0.0
    return {
        "mean_reverse_kl": mean_rkl,
        "masked_token_count": int(denom),
        "token_reverse_kl": token_rkl,
    }
