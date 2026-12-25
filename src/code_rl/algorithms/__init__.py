"""自包含核心后训练算法算子与原生 PyTorch/PEFT/vLLM 训练引擎。"""

from code_rl.algorithms.losses import (
    compute_dapo_grpo_loss_numpy,
    compute_grpo_group_advantages,
    compute_opd_k3_reverse_kl_numpy,
    compute_sdpo_is_loss_numpy,
    estimate_step_flops,
)

__all__ = [
    "compute_dapo_grpo_loss_numpy",
    "compute_grpo_group_advantages",
    "compute_opd_k3_reverse_kl_numpy",
    "compute_sdpo_is_loss_numpy",
    "estimate_step_flops",
]
