"""奖励计算与 SDPO 文本反馈模块。"""

from code_rl.rewards.code_extractor import ExtractedResponse, extract_code_and_think
from code_rl.rewards.grpo_reward import compute_grpo_reward, verl_compute_score
from code_rl.rewards.sdpo_feedback import build_sdpo_self_teacher_prompt, format_sdpo_feedback

__all__ = [
    "ExtractedResponse",
    "build_sdpo_self_teacher_prompt",
    "compute_grpo_reward",
    "extract_code_and_think",
    "format_sdpo_feedback",
    "verl_compute_score",
]
