"""训练调度、检查点指针与 OPD 词表对齐工具模块。"""

from code_rl.training.checkpoint_utils import (
    find_latest_checkpoint,
    publish_latest_pointer,
    resolve_checkpoint_pointer,
)
from code_rl.training.opd_utils import align_vocab_logits, compute_k1_reverse_kl
from code_rl.training.verl_launcher import (
    build_rl_command,
    build_sft_command,
    launch_or_dry_run,
)

__all__ = [
    "align_vocab_logits",
    "build_rl_command",
    "build_sft_command",
    "compute_k1_reverse_kl",
    "find_latest_checkpoint",
    "launch_or_dry_run",
    "publish_latest_pointer",
    "resolve_checkpoint_pointer",
]
