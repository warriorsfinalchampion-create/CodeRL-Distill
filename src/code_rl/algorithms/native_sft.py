"""原生 PyTorch + Transformers + PEFT LoRA SFT 训练器（保留 <think> 标签、仅对回答区间算 Loss、自动合并 HF 权重）。"""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

from code_rl.algorithms.losses import estimate_step_flops
from code_rl.experiment import ExperimentTracker
from code_rl.training.checkpoint_merger import merge_lora_or_fsdp_to_hf


def _encode_sft_example(tokenizer: Any, messages: list[dict[str, str]], max_seq_length: int) -> dict[str, list[int]] | None:
    """精确构造 Prompt + Assistant (<think>...code) 序列，并将 Prompt 区间 label 置为 -100。"""
    if len(messages) < 3:
        return None
    prompt_msgs = messages[:-1]
    assistant_text = str(messages[-1].get("content", "")).strip()
    if not assistant_text:
        return None

    prompt_str = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    eos = tokenizer.eos_token or ""
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    resp_ids = tokenizer.encode(assistant_text + eos, add_special_tokens=False)

    if len(prompt_ids) >= max_seq_length - 32:
        return None
    full_ids = (prompt_ids + resp_ids)[:max_seq_length]
    labels = ([-100] * len(prompt_ids) + resp_ids)[:max_seq_length]
    return {"input_ids": full_ids, "labels": labels}


def _collate_pad(batch: list[dict[str, list[int]]], pad_id: int, device: Any) -> dict[str, Any]:
    import torch  # type: ignore

    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids = []
    attn_mask = []
    labels = []
    for item in batch:
        pad_n = max_len - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_id] * pad_n)
        attn_mask.append([1] * len(item["input_ids"]) + [0] * pad_n)
        labels.append(item["labels"] + [-100] * pad_n)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attn_mask, dtype=torch.long, device=device),
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
    }


def run_native_sft(
    cfg: dict[str, Any],
    tracker: ExperimentTracker,
) -> Path:
    """运行原生 SFT 训练并在结束时导出合并后的标准 HF 模型目录。"""
    import pyarrow.parquet as pq  # type: ignore
    import torch  # type: ignore
    from peft import LoraConfig, get_peft_model  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup  # type: ignore

    sft_cfg = cfg["sft"]
    hw_cfg = cfg["hardware"]
    student_model_id = str(cfg["models"]["student"])
    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_distributed = world_size > 1
    if is_distributed and not torch.distributed.is_initialized():
        torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group(backend="nccl")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    tracker.log(f"[NativeSFT] 加载分词器与模型: {student_model_id} (world_size={world_size})")
    tokenizer = AutoTokenizer.from_pretrained(student_model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    max_len = int(sft_cfg.get("max_seq_length", 8192))
    train_rows = pq.read_table(sft_cfg["train_file"], columns=["messages"]).to_pylist()
    val_rows = pq.read_table(sft_cfg["val_file"], columns=["messages"]).to_pylist()

    train_data = [enc for r in train_rows if (enc := _encode_sft_example(tokenizer, r["messages"], max_len)) is not None]
    val_data = [enc for r in val_rows[:250] if (enc := _encode_sft_example(tokenizer, r["messages"], max_len)) is not None]
    tracker.log(f"[NativeSFT] 编码完成: train={len(train_data)}, val={len(val_data)}, max_seq_length={max_len}")

    model = AutoModelForCausalLM.from_pretrained(
        student_model_id,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    if hw_cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    lora_cfg = sft_cfg.get("lora", {})
    if lora_cfg.get("enabled", True):
        target_mods = lora_cfg.get("target_modules", "all-linear")
        peft_config = LoraConfig(
            r=int(lora_cfg.get("rank", 32)),
            lora_alpha=int(lora_cfg.get("alpha", 64)),
            lora_dropout=float(lora_cfg.get("dropout", 0.05)),
            target_modules=target_mods,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_config)
        model.enable_input_require_grads()

    model.to(device)
    if is_distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])

    per_dev_bs = int(hw_cfg.get("sft_per_device_batch_size", 2))
    global_bs = int(sft_cfg.get("global_batch_size", 32))
    grad_accum = max(1, global_bs // max(1, per_dev_bs * world_size))
    num_epochs = int(sft_cfg.get("num_epochs", 2))

    steps_per_epoch = math.ceil(len(train_data) / (per_dev_bs * world_size * grad_accum))
    total_steps = max(1, steps_per_epoch * num_epochs)
    warmup_steps = max(1, int(total_steps * float(sft_cfg.get("warmup_ratio", 0.05))))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(sft_cfg.get("learning_rate", 1e-5)),
        weight_decay=float(sft_cfg.get("weight_decay", 0.01)),
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    def _eval_val_loss() -> float:
        if not val_data:
            return 0.0
        eval_mod = model.module if hasattr(model, "module") else model
        eval_mod.eval()
        losses = []
        with torch.no_grad():
            for i in range(0, len(val_data), per_dev_bs):
                batch = _collate_pad(val_data[i : i + per_dev_bs], tokenizer.pad_token_id, device)
                out = eval_mod(**batch)
                losses.append(float(out.loss.item()))
        model.train()
        return round(sum(losses) / max(1, len(losses)), 4)

    step_metrics_path = tracker.exp_dir / "step_metrics.jsonl"
    global_step = 0
    cum_tokens = 0
    cum_flops = 0.0
    t_start = time.time()
    save_every = int(sft_cfg.get("save_every_steps", 100))

    model.train()
    for epoch in range(num_epochs):
        rng = random.Random(seed + epoch)
        shuffled = list(train_data)
        rng.shuffle(shuffled)
        if is_distributed and len(shuffled) >= per_dev_bs * world_size:
            usable = (len(shuffled) // (per_dev_bs * world_size)) * (per_dev_bs * world_size)
            shuffled = shuffled[:usable]
        shard = shuffled[local_rank::world_size]

        optimizer.zero_grad()
        micro_cnt = 0
        running_loss = 0.0
        step_tokens = 0

        for idx in range(0, len(shard), per_dev_bs):
            chunk = shard[idx : idx + per_dev_bs]
            if not chunk:
                continue
            batch = _collate_pad(chunk, tokenizer.pad_token_id, device)
            ntoks = int(batch["attention_mask"].sum().item())
            step_tokens += ntoks * world_size

            out = model(**batch)
            loss = out.loss / grad_accum
            loss.backward()
            running_loss += float(out.loss.item())
            micro_cnt += 1

            if micro_cnt >= grad_accum:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                cum_tokens += step_tokens
                cum_flops += estimate_step_flops(4.0, 0, step_tokens)
                avg_loss = round(running_loss / micro_cnt, 4)

                if local_rank == 0 and (global_step == 1 or global_step % 10 == 0 or global_step == total_steps):
                    rec: dict[str, Any] = {
                        "step": global_step,
                        "total_steps": total_steps,
                        "epoch": epoch + 1,
                        "train_loss": avg_loss,
                        "lr": round(float(scheduler.get_last_lr()[0]), 8),
                        "cumulative_trained_tokens": cum_tokens,
                        "cumulative_flops": cum_flops,
                        "elapsed_seconds": round(time.time() - t_start, 2),
                    }
                    if global_step % save_every == 0 or global_step == total_steps:
                        rec["val_loss"] = _eval_val_loss()
                    with step_metrics_path.open("a", encoding="utf-8") as sf:
                        sf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    tracker.log(f"[NativeSFT] step={global_step}/{total_steps} loss={avg_loss} tokens={cum_tokens}")

                micro_cnt = 0
                running_loss = 0.0
                step_tokens = 0

    if is_distributed:
        torch.distributed.barrier()

    merged_dir = tracker.exp_dir / "checkpoints" / "hf_merged"
    if local_rank == 0:
        raw_model = model.module if hasattr(model, "module") else model
        adapter_dir = tracker.exp_dir / "checkpoints" / "lora_adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        raw_model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        tracker.log(f"[NativeSFT] 正在合并 LoRA 权重至标准 HF 目录: {merged_dir}")
        merge_lora_or_fsdp_to_hf(student_model_id, adapter_dir, merged_dir)
        final_val = _eval_val_loss()
        tracker.record_metrics(
            {
                "dry_run": False,
                "executed": True,
                "backend": "native_sft",
                "total_steps": global_step,
                "final_val_loss": final_val,
                "cumulative_trained_tokens": cum_tokens,
                "cumulative_flops": cum_flops,
                "merged_checkpoint": str(merged_dir),
            }
        )

    if is_distributed:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()

    return merged_dir
