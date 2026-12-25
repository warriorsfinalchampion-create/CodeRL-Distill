"""检查点权重合并工具：将 PEFT LoRA Adapter 或 verl FSDP 分片合并为标准 HuggingFace 单体目录。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def merge_lora_or_fsdp_to_hf(
    base_model_path: str,
    checkpoint_dir: str | Path,
    output_hf_dir: str | Path,
) -> Path:
    """将 LoRA adapter 或 FSDP 分片合并导出为可直接被 vLLM 加载的标准 HF 模型目录。"""
    ckpt = Path(checkpoint_dir)
    out = Path(output_hf_dir)

    if (ckpt / "config.json").exists() and not (ckpt / "adapter_config.json").exists():
        return ckpt

    if (ckpt / "adapter_config.json").exists():
        import torch  # type: ignore
        from peft import PeftModel  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        out.mkdir(parents=True, exist_ok=True)
        tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            torch_dtype=torch.bfloat16,
            device_map="cpu",
            trust_remote_code=True,
        )
        peft_model = PeftModel.from_pretrained(base_model, str(ckpt))
        merged = peft_model.merge_and_unload()
        merged.save_pretrained(str(out), safe_serialization=True)
        tokenizer.save_pretrained(str(out))
        return out

    # 回退：尝试调用 verl.model_merger 处理 FSDP 分片检查点
    actor_dir = ckpt / "actor" if (ckpt / "actor").exists() else ckpt
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "verl.model_merger",
        "--backend",
        "fsdp",
        "--hf_model_path",
        base_model_path,
        "--local_dir",
        str(actor_dir),
        "--target_dir",
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"模型检查点合并失败 ({ckpt}): {proc.stderr[-1000:]}")
    return out
