"""测试配置合并、环境变量展开、1/4/8 卡映射与全局 Batch Size 不变性。"""

from __future__ import annotations

import os
from pathlib import Path

from code_rl.config import apply_dot_overrides, deep_merge, expand_env_vars, load_stage_config
from code_rl.hardware import detect_hardware, select_hardware_profile


def test_deep_merge_and_env_expansion(monkeypatch):
    monkeypatch.setenv("CODE_RL_STORAGE_ROOT", "/ssd/my_exp")
    cfg = expand_env_vars({"paths": {"root": "${CODE_RL_STORAGE_ROOT:-./artifacts}/sub"}})
    assert cfg["paths"]["root"] == "/ssd/my_exp/sub"

    merged = deep_merge({"a": {"x": 1, "y": 2}, "b": 3}, {"a": {"y": 99}, "c": 4})
    assert merged == {"a": {"x": 1, "y": 99}, "b": 3, "c": 4}


def test_dot_overrides():
    cfg = apply_dot_overrides({"rl": {"lr": 1e-6}}, ["rl.lr=2.5e-6", "sandbox.backend=sandbox_fusion"])
    assert cfg["rl"]["lr"] == 2.5e-6
    assert cfg["sandbox"]["backend"] == "sandbox_fusion"


def test_hardware_profile_mapping_and_global_batch_invariance():
    assert select_hardware_profile(1) == "1xA800_80G"
    assert select_hardware_profile(2) == "1xA800_80G"
    assert select_hardware_profile(4) == "4xA800_80G"
    assert select_hardware_profile(8) == "8xA800_80G"

    hw1 = detect_hardware(override_gpus=1)
    assert hw1.profile_name == "1xA800_80G"

    # 断言 1/4/8 卡的 SFT 与 RL 全局有效 Batch Size 完全一致（32）
    for n_gpus, profile in ((1, "1xA800_80G"), (4, "4xA800_80G"), (8, "8xA800_80G")):
        sft_cfg = load_stage_config("sft", hardware_profile=profile)
        hw = sft_cfg["hardware"]
        assert hw["n_gpus"] == n_gpus
        assert hw["n_gpus"] * hw["sft_per_device_batch_size"] * hw["sft_grad_accum"] == 32
        assert sft_cfg["sft"]["global_batch_size"] == 32

        grpo_cfg = load_stage_config("grpo", hardware_profile=profile)
        assert grpo_cfg["rl"]["prompt_batch_size"] == 32
        assert grpo_cfg["rl"]["max_response_length"] == 8192
