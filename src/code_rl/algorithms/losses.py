"""核心数学算子：GRPO/DAPO Clip-Higher、OPD Schulman K3 Reverse-KL、SDPO IS-Clipped 自蒸馏与机理统计。

同时提供纯 NumPy 实现（供无 GPU 环境单元测试与指标校验）及 PyTorch Tensor 自动前反向计算。
"""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_grpo_group_advantages(
    rewards: list[float] | np.ndarray,
    group_size: int,
    eps: float = 1e-6,
) -> tuple[np.ndarray, dict[str, float]]:
    """按组计算 GRPO 相对优势 (r - mean) / (std + eps)，并统计零方差废组率（Zero-Variance Ratio）。"""
    r = np.asarray(rewards, dtype=np.float64)
    if r.ndim != 1 or len(r) == 0 or len(r) % group_size != 0:
        raise ValueError(f"rewards 长度 ({len(r)}) 必须为 group_size ({group_size}) 的正整数倍")

    groups = r.reshape(-1, group_size)
    means = groups.mean(axis=1, keepdims=True)
    stds = groups.std(axis=1, keepdims=True)

    zero_var_mask = (stds.squeeze(-1) < 1e-8)
    all_wrong_mask = np.all(groups <= 0.0, axis=1)
    all_correct_mask = np.all(groups >= 1.0 - 1e-8, axis=1)

    adv = np.where(stds < 1e-8, 0.0, (groups - means) / (stds + eps))
    n_groups = groups.shape[0]
    stats = {
        "reward_mean": float(r.mean()),
        "reward_std": float(r.std()),
        "zero_variance_group_ratio": round(float(zero_var_mask.sum() / n_groups), 4),
        "all_wrong_group_ratio": round(float(all_wrong_mask.sum() / n_groups), 4),
        "all_correct_group_ratio": round(float(all_correct_mask.sum() / n_groups), 4),
        "effective_group_ratio": round(float((~zero_var_mask).sum() / n_groups), 4),
    }
    return adv.reshape(-1), stats


def compute_dapo_grpo_loss_numpy(
    logprobs: np.ndarray,
    old_logprobs: np.ndarray,
    advantages: np.ndarray,
    response_mask: np.ndarray,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
) -> dict[str, float]:
    """DAPO 风格 Token-level 归一化不对称裁剪（Clip-Higher）策略梯度损失（NumPy 参考实现）。"""
    lp = np.asarray(logprobs, dtype=np.float64)
    old_lp = np.asarray(old_logprobs, dtype=np.float64)
    mask = np.asarray(response_mask, dtype=np.float64)
    adv = np.asarray(advantages, dtype=np.float64)
    if adv.ndim == 1:
        adv = adv[:, None]

    ratio = np.exp(np.clip(lp - old_lp, -20.0, 20.0))
    clipped_ratio = np.clip(ratio, 1.0 - clip_low, 1.0 + clip_high)
    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    per_tok_obj = np.minimum(surr1, surr2)

    valid_tokens = max(1.0, float(mask.sum()))
    loss = -float((per_tok_obj * mask).sum() / valid_tokens)
    approx_entropy = float((-lp * mask).sum() / valid_tokens)
    clip_frac = float((((ratio < 1.0 - clip_low) | (ratio > 1.0 + clip_high)) * mask).sum() / valid_tokens)
    return {
        "loss": loss,
        "approx_entropy": approx_entropy,
        "clip_fraction": clip_frac,
        "valid_tokens": valid_tokens,
    }


def compute_opd_k3_reverse_kl_numpy(
    student_logprobs: np.ndarray,
    teacher_logprobs: np.ndarray,
    response_mask: np.ndarray,
) -> dict[str, float]:
    """Schulman K3 非负低方差 Reverse-KL 估计器：exp(log_t - log_s) - 1 - (log_t - log_s) >= 0。"""
    s_lp = np.asarray(student_logprobs, dtype=np.float64)
    t_lp = np.asarray(teacher_logprobs, dtype=np.float64)
    mask = np.asarray(response_mask, dtype=np.float64)

    log_ratio = np.clip(t_lp - s_lp, -15.0, 15.0)
    k3_per_token = np.exp(log_ratio) - 1.0 - log_ratio
    k1_per_token = s_lp - t_lp

    valid_tokens = max(1.0, float(mask.sum()))
    return {
        "k3_reverse_kl": float((k3_per_token * mask).sum() / valid_tokens),
        "k1_reverse_kl": float((k1_per_token * mask).sum() / valid_tokens),
        "approx_entropy": float((-s_lp * mask).sum() / valid_tokens),
        "valid_tokens": valid_tokens,
    }


def compute_sdpo_is_loss_numpy(
    student_logprobs: np.ndarray,
    old_student_logprobs: np.ndarray,
    self_teacher_logprobs: np.ndarray,
    response_mask: np.ndarray,
    is_clip: float = 2.0,
) -> dict[str, float]:
    """SDPO（arXiv:2601.20802）：带重要性采样裁剪的反馈条件 Self-Teacher 在线自蒸馏损失。"""
    s_lp = np.asarray(student_logprobs, dtype=np.float64)
    old_lp = np.asarray(old_student_logprobs, dtype=np.float64)
    st_lp = np.asarray(self_teacher_logprobs, dtype=np.float64)
    mask = np.asarray(response_mask, dtype=np.float64)

    is_weight = np.minimum(np.exp(np.clip(s_lp - old_lp, -15.0, 15.0)), float(is_clip))
    # Stop-grad 系数：(log pi_S - log pi_SelfTeacher) 作为 token 级优势指导策略更新
    log_diff = np.clip(st_lp - s_lp, -15.0, 15.0)
    k3_div = np.exp(log_diff) - 1.0 - log_diff
    weighted_div = is_weight * k3_div

    valid_tokens = max(1.0, float(mask.sum()))
    return {
        "sdpo_loss": float((weighted_div * mask).sum() / valid_tokens),
        "mean_is_weight": float((is_weight * mask).sum() / valid_tokens),
        "approx_entropy": float((-s_lp * mask).sum() / valid_tokens),
        "valid_tokens": valid_tokens,
    }


def estimate_step_flops(
    student_params_b: float,
    generated_tokens: int,
    trained_tokens: int,
    teacher_params_b: float = 0.0,
    teacher_forward_tokens: int = 0,
) -> float:
    """近似估算单步总计算量 FLOPs（生成前向 ~2ND + 训练前反向 ~6ND + 教师前向 ~2N_TD）。"""
    n_s = student_params_b * 1e9
    n_t = teacher_params_b * 1e9
    flops = (2.0 * n_s * generated_tokens) + (6.0 * n_s * trained_tokens) + (2.0 * n_t * teacher_forward_tokens)
    return float(flops)


def compute_torch_policy_loss(
    algo: str,
    student_logprobs: Any,
    old_logprobs: Any,
    response_mask: Any,
    advantages: Any = None,
    teacher_logprobs: Any = None,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    is_clip: float = 2.0,
) -> tuple[Any, dict[str, float]]:
    """PyTorch 可微损失函数（用于原生 GPU 训练器反向传播）。"""
    import torch

    mask = response_mask.float()
    valid_tokens = torch.clamp(mask.sum(), min=1.0)
    approx_entropy = float(((-student_logprobs.detach()) * mask).sum().item() / valid_tokens.item())

    if algo == "grpo":
        adv = advantages.unsqueeze(-1) if advantages.dim() == 1 else advantages
        ratio = torch.exp(torch.clamp(student_logprobs - old_logprobs, -20.0, 20.0))
        clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
        obj = torch.minimum(ratio * adv, clipped * adv)
        loss = -(obj * mask).sum() / valid_tokens
        return loss, {"loss": float(loss.item()), "policy_entropy": approx_entropy}

    if algo == "opd":
        # 对策略梯度等价形式：最小化 student 与 frozen teacher 的 token-level Reverse-KL
        # d/d_theta E_{y~pi_theta}[log pi_theta - log pi_T] -> stop_grad(log pi_theta - log pi_T + 1) * log pi_theta
        # 同时记录非负 K3 散度便于观测收敛
        with torch.no_grad():
            token_adv = torch.clamp(teacher_logprobs - student_logprobs.detach(), -10.0, 10.0)
            log_r = torch.clamp(teacher_logprobs - student_logprobs.detach(), -10.0, 10.0)
            k3_val = float(((torch.exp(log_r) - 1.0 - log_r) * mask).sum().item() / valid_tokens.item())
        ratio = torch.exp(torch.clamp(student_logprobs - old_logprobs, -20.0, 20.0))
        clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
        obj = torch.minimum(ratio * token_adv, clipped * token_adv)
        loss = -(obj * mask).sum() / valid_tokens
        return loss, {"loss": float(loss.item()), "k3_reverse_kl": k3_val, "policy_entropy": approx_entropy}

    if algo == "sdpo":
        with torch.no_grad():
            is_w = torch.clamp(torch.exp(torch.clamp(student_logprobs.detach() - old_logprobs, -10.0, 10.0)), max=is_clip)
            token_adv = is_w * torch.clamp(teacher_logprobs - student_logprobs.detach(), -10.0, 10.0)
            log_r = torch.clamp(teacher_logprobs - student_logprobs.detach(), -10.0, 10.0)
            k3_val = float(((torch.exp(log_r) - 1.0 - log_r) * mask).sum().item() / valid_tokens.item())
        loss = -(token_adv * student_logprobs * mask).sum() / valid_tokens
        return loss, {"loss": float(loss.item()), "sdpo_k3_div": k3_val, "policy_entropy": approx_entropy}

    raise ValueError(f"未知算法: {algo}")
