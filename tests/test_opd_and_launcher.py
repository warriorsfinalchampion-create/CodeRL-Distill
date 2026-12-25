"""测试 OPD 词表对齐、K1 Reverse-KL 与 1/4/8 卡 verl 启动命令生成。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from code_rl.config import load_stage_config
from code_rl.hardware import detect_hardware
from code_rl.training.opd_utils import align_vocab_logits, compute_k1_reverse_kl
from code_rl.training.verl_launcher import build_rl_command, build_sft_command


def test_align_vocab_logits_and_k1_kl():
    s_logits = np.zeros((2, 4, 151936), dtype=np.float32)
    t_logits = np.zeros((2, 4, 152064), dtype=np.float32)
    s_aligned, t_aligned = align_vocab_logits(s_logits, t_logits, effective_vocab_size=151669)
    assert s_aligned.shape == (2, 4, 151669)
    assert t_aligned.shape == (2, 4, 151669)

    s_lp = np.array([[-1.0, -2.0, -3.0]], dtype=np.float32)
    t_lp = np.array([[-1.5, -2.5, -1.0]], dtype=np.float32)
    mask = np.array([[1, 1, 0]], dtype=np.float32)
    res = compute_k1_reverse_kl(s_lp, t_lp, response_mask=mask)
    assert res["masked_token_count"] == 2
    assert np.isclose(res["mean_reverse_kl"], 0.5)


def test_verl_launch_commands_across_gpu_counts(tmp_path: Path):
    for gpus in (1, 4, 8):
        hw = detect_hardware(override_gpus=gpus)
        sft_cfg = load_stage_config("sft", hardware_profile=hw.profile_name)
        sft_cmd = build_sft_command(sft_cfg, hw, tmp_path)
        assert f"--nproc_per_node={gpus}" in sft_cmd
        assert "data.train_batch_size=32" in sft_cmd

        for algo in ("grpo", "opd", "sdpo"):
            rl_cfg = load_stage_config(algo, hardware_profile=hw.profile_name)
            cmd = build_rl_command(algo, rl_cfg, hw, init_checkpoint="ckpt/sft", output_dir=tmp_path)
            assert f"trainer.n_gpus_per_node={gpus}" in cmd
            assert "data.train_batch_size=32" in cmd
            if algo == "opd":
                assert "distillation.teacher_models.primary_teacher.base_model=Qwen/Qwen3-14B" in cmd
            elif algo == "grpo":
                assert "algorithm.adv_estimator=grpo" in cmd
            elif algo == "sdpo":
                assert "sdpo.is_clip=2.0" in cmd
