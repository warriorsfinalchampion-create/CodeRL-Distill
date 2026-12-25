r"""原生分阶段隔离（Phase-Isolated）On-Policy RL 与在线蒸馏引擎（统一支持 GRPO / OPD / SDPO）。

设计亮点：
1. 主调度进程全程零 CUDA 初始化；将 vLLM 采样、14B 外部教师 / SDPO Self-Teacher 前向打分、
   4B 学生 LoRA 更新 + 权重合并全部隔离在独立子进程阶段，每次子进程退出 100% 释放显存，
   彻底杜绝单卡/多卡 80GB 上 vLLM 与 PyTorch 显存上下文冲突（OOM）。
2. 采用分块融合 `-F.cross_entropy` 计算逐 Token 对数概率，避免实例化 `[8192, 151669]` 巨型
   `log_softmax` 张量，峰值激活显存降低 8 倍以上，同时保持精确梯度。
3. 在每个 Macro-Chunk 更新前一次性基于采样策略 $\pi_{\text{rollout}}$ 计算 `old_logprobs`，确保跨子批的
   DAPO `Clip-Higher` 与 SDPO 重要性采样裁剪（`is_clip=2.0`）严格数学对齐；GRPO 自动跳过零优势废组反向传播。
4. 跨 Macro-Step 持久化保存 LoRA Adapter 与 AdamW 优化器状态，每步记录 `step_metrics.jsonl`。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from code_rl.algorithms.losses import (
    compute_grpo_group_advantages,
    compute_torch_policy_loss,
    estimate_step_flops,
)
from code_rl.experiment import ExperimentTracker
from code_rl.hardware import HardwareInfo
from code_rl.rewards.code_extractor import extract_code_and_think
from code_rl.rewards.sdpo_feedback import build_sdpo_self_teacher_prompt, format_sdpo_feedback
from code_rl.sandbox.factory import create_sandbox, evaluate_batch
from code_rl.training.checkpoint_merger import merge_lora_or_fsdp_to_hf


def _chunked_token_logprobs_torch(
    pred_logits: Any,
    target_ids: Any,
    effective_vocab_size: int | None = None,
    chunk_size: int = 1024,
) -> Any:
    """分块融合 cross_entropy 计算逐 token log-prob，兼顾前向推理与可微反向传播，避免巨型 [T, V] 张量。"""
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    total_t = int(pred_logits.shape[0])
    v_dim = int(pred_logits.shape[-1])
    eff_v = min(v_dim, int(effective_vocab_size)) if effective_vocab_size is not None else v_dim
    clamped_tgt = torch.clamp(target_ids[:total_t], min=0, max=eff_v - 1)

    chunks = []
    for start in range(0, total_t, chunk_size):
        end = min(total_t, start + chunk_size)
        slice_logits = pred_logits[start:end, :eff_v].float()
        slice_tgt = clamped_tgt[start:end]
        chunks.append(-F.cross_entropy(slice_logits, slice_tgt, reduction="none"))
    return torch.cat(chunks, dim=0) if chunks else pred_logits.new_zeros((0,), dtype=torch.float32)


def _run_rollout_worker(payload_path: Path, out_path: Path) -> None:
    """子进程阶段 1：使用 vLLM 对一批 Prompt 执行高吞吐 On-Policy Rollout，退出即 100% 释放显存。"""
    from transformers import AutoTokenizer  # type: ignore
    from vllm import LLM, SamplingParams  # type: ignore

    req = json.loads(payload_path.read_text(encoding="utf-8"))
    model_path = req["model_path"]
    prompts_msgs = req["prompts"]
    n_rollouts = int(req["rollout_n"])
    max_tokens = int(req["max_response_length"])
    temperature = float(req["temperature"])
    tp_size = int(req.get("tp_size", 1))
    gpu_mem = float(req.get("gpu_mem", 0.80))

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    think_prefill = "<think>\n" if bool(req.get("use_think_prefill", True)) else ""
    formatted_prompts = [
        tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + think_prefill
        for msgs in prompts_msgs
    ]

    llm = LLM(
        model=model_path,
        tensor_parallel_size=tp_size,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_mem,
        max_model_len=min(16384, max_tokens + int(req.get("max_prompt_length", 2048))),
    )
    sampling_params = SamplingParams(
        n=n_rollouts,
        temperature=temperature,
        top_p=1.0 if temperature >= 0.99 else 0.95,
        max_tokens=max_tokens,
    )
    outputs = llm.generate(formatted_prompts, sampling_params)

    records = []
    for p_idx, out in enumerate(outputs):
        for r_idx, cand in enumerate(out.outputs):
            records.append(
                {
                    "prompt_idx": p_idx,
                    "rollout_idx": r_idx,
                    "prompt_str": formatted_prompts[p_idx],
                    "response_text": cand.text,
                    "num_gen_tokens": len(cand.token_ids),
                    "finish_reason": str(cand.finish_reason),
                }
            )
    out_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")


def _encode_response_ids(
    tokenizer: Any,
    response_text: str,
    append_eos: bool = False,
    map_tool_close_to_think_end: bool = False,
) -> list[int]:
    """编码回答序列：在 finish_reason=='stop' 时补回被 vLLM 剥离的 EOS (<|im_end|>), 并在 OPD 教师端 1:1 对齐思考闭合符。"""
    r_ids = list(tokenizer.encode(response_text, add_special_tokens=False))
    if map_tool_close_to_think_end and r_ids:
        think_end_ids = tokenizer.encode("</think>", add_special_tokens=False)
        if len(think_end_ids) == 1:
            think_end_id = int(think_end_ids[0])
            remap: set[int] = set()
            for alias in ("<tool_call>", "</tool_call>"):
                a_ids = tokenizer.encode(alias, add_special_tokens=False)
                if len(a_ids) == 1:
                    remap.add(int(a_ids[0]))
            if remap:
                r_ids = [think_end_id if tid in remap else tid for tid in r_ids]
    if append_eos and getattr(tokenizer, "eos_token_id", None) is not None:
        eos_id = int(tokenizer.eos_token_id)
        if not r_ids or r_ids[-1] != eos_id:
            r_ids.append(eos_id)
    return r_ids


def _compute_sequence_token_logprobs(
    model: Any,
    tokenizer: Any,
    prompt_str: str,
    response_text: str,
    max_total_len: int,
    effective_vocab_size: int | None,
    device: Any,
    append_eos: bool = False,
    map_tool_close_to_think_end: bool = False,
) -> np.ndarray:
    """给定条件上下文 prompt_str，计算模型在 response_text 逐 token 上的精确 log-prob（无梯度）。"""
    import torch  # type: ignore

    p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    r_ids = _encode_response_ids(
        tokenizer,
        response_text,
        append_eos=append_eos,
        map_tool_close_to_think_end=map_tool_close_to_think_end,
    )
    if not r_ids:
        return np.zeros((0,), dtype=np.float32)

    if len(p_ids) + len(r_ids) > max_total_len:
        keep_r = max(1, max_total_len - len(p_ids))
        if keep_r < 16:
            p_ids = p_ids[-(max_total_len - min(len(r_ids), max_total_len // 2)) :]
            keep_r = max(1, max_total_len - len(p_ids))
        r_ids = r_ids[:keep_r]

    full_ids = torch.tensor([p_ids + r_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(input_ids=full_ids).logits[0]
        start = max(0, len(p_ids) - 1)
        end = start + len(r_ids)
        pred_logits = logits[start:end]
        target = torch.tensor(r_ids[: pred_logits.shape[0]], dtype=torch.long, device=pred_logits.device)
        gathered = _chunked_token_logprobs_torch(pred_logits, target, effective_vocab_size=effective_vocab_size)
    return gathered.cpu().numpy().astype(np.float32)


def _run_teacher_logprob_worker(payload_path: Path, out_npz_path: Path) -> None:
    """子进程阶段 2B（供 OPD 14B 外部教师或 SDPO Self-Teacher 使用）：计算逐 token log-prob 并退出释放显存。"""
    import torch  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    req = json.loads(payload_path.read_text(encoding="utf-8"))
    teacher_model_path = req["teacher_model_path"]
    items = req["items"]
    max_total_len = int(req.get("max_total_len", 10240))
    eff_vocab = req.get("effective_vocab_size")
    map_think_close = bool(req.get("map_tool_close_to_think_end", False))

    tokenizer = AutoTokenizer.from_pretrained(teacher_model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        teacher_model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    model.eval()
    first_dev = next(model.parameters()).device

    arrays: dict[str, np.ndarray] = {}
    for idx, item in enumerate(items):
        lp = _compute_sequence_token_logprobs(
            model=model,
            tokenizer=tokenizer,
            prompt_str=item["teacher_prompt_str"],
            response_text=item["response_text"],
            max_total_len=max_total_len,
            effective_vocab_size=eff_vocab,
            device=first_dev,
            append_eos=bool(item.get("append_eos", False)),
            map_tool_close_to_think_end=map_think_close,
        )
        arrays[f"arr_{idx}"] = lp

    np.savez_compressed(out_npz_path, **arrays)


def _run_student_update_worker(payload_path: Path, out_path: Path) -> None:
    """子进程阶段 3：加载学生 LoRA + 优化器状态，执行 cur_macro 步连续更新，合并导出下一轮 HF 模型后退出释放显存。"""
    import torch  # type: ignore
    from peft import LoraConfig, PeftModel, get_peft_model  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    req = json.loads(payload_path.read_text(encoding="utf-8"))
    algo_norm = str(req["algo"])
    rl_cfg = req["rl_cfg"]
    hw_cfg = req["hw_cfg"]
    init_checkpoint = str(req["init_checkpoint"])
    adapter_dir = Path(req["adapter_dir"])
    opt_state_path = Path(req["opt_state_path"])
    target_merge = Path(req["target_merge"])
    rollouts: list[dict[str, Any]] = req["rollouts"]
    rewards: list[float] = req["rewards"]
    think_meta: list[dict[str, Any]] = req["think_meta"]
    teacher_npz_path = req.get("teacher_npz_path")

    cur_macro = int(req["cur_macro"])
    prompt_bs = int(req["prompt_bs"])
    rollout_n = int(req["rollout_n"])
    max_total_len = int(req["max_total_len"])
    eff_vocab = int(req["eff_vocab"])
    lr = float(rl_cfg.get("lr", 1e-6))

    teacher_lps: list[np.ndarray] = []
    if teacher_npz_path and Path(teacher_npz_path).exists():
        loaded = np.load(teacher_npz_path)
        teacher_lps = [loaded[f"arr_{i}"] for i in range(len(rollouts))]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
    rank = int(os.environ.get("RANK", "0"))
    is_dist = world_size > 1
    if is_dist and not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="gloo")
    torch.manual_seed(int(rl_cfg.get("seed", 42)))

    tokenizer = AutoTokenizer.from_pretrained(init_checkpoint, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        init_checkpoint,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    if hw_cfg.get("gradient_checkpointing", True):
        base_model.gradient_checkpointing_enable()
        base_model.config.use_cache = False

    lora_cfg = rl_cfg.get("lora", {})
    if adapter_dir.exists() and (adapter_dir / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=True)
    else:
        p_cfg = LoraConfig(
            r=int(lora_cfg.get("rank", 32)),
            lora_alpha=int(lora_cfg.get("alpha", 16)),
            lora_dropout=0.0,
            target_modules=lora_cfg.get("target_modules", "all-linear"),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, p_cfg)
    model.enable_input_require_grads()
    model.to(device)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        betas=(float(rl_cfg.get("adam_beta1", 0.9)), float(rl_cfg.get("adam_beta2", 0.999))),
        weight_decay=float(rl_cfg.get("weight_decay", 0.01)),
    )
    if opt_state_path.exists():
        optimizer.load_state_dict(torch.load(opt_state_path, map_location=device, weights_only=False))

    # 关键数学对齐：在更新 model 前，一次性计算整个 macro-chunk 在采样策略 pi_rollout 下的精确 old_logprobs（多卡时按序列分片并行）
    model.eval()
    parsed_meta: list[tuple[list[int], list[int], bool] | None] = []
    local_old_lps: dict[int, np.ndarray] = {}
    for s_idx, rec in enumerate(rollouts):
        is_stop = rec.get("finish_reason") == "stop"
        p_ids = tokenizer.encode(rec["prompt_str"], add_special_tokens=False)
        r_ids = _encode_response_ids(tokenizer, rec["response_text"], append_eos=is_stop, map_tool_close_to_think_end=False)
        if not r_ids:
            parsed_meta.append(None)
            continue
        if rl_cfg.get("overlong_mask", True) and rec.get("finish_reason") == "length" and algo_norm == "grpo":
            parsed_meta.append(None)
            continue
        parsed_meta.append((p_ids, r_ids, is_stop))
        if (s_idx % world_size) == rank:
            old_lp = _compute_sequence_token_logprobs(
                model,
                tokenizer,
                rec["prompt_str"],
                rec["response_text"],
                max_total_len,
                eff_vocab,
                device,
                append_eos=is_stop,
                map_tool_close_to_think_end=False,
            )
            local_old_lps[s_idx] = old_lp

    if is_dist:
        gathered_shards: list[dict[int, np.ndarray]] = [{} for _ in range(world_size)]
        torch.distributed.all_gather_object(gathered_shards, local_old_lps)
        all_old_lps: dict[int, np.ndarray] = {}
        for shard_dict in gathered_shards:
            all_old_lps.update(shard_dict)
    else:
        all_old_lps = local_old_lps

    precomputed_items: list[dict[str, Any] | None] = []
    for s_idx, meta_entry in enumerate(parsed_meta):
        if meta_entry is None:
            precomputed_items.append(None)
            continue
        p_ids, r_ids, _ = meta_entry
        old_lp = all_old_lps.get(s_idx)
        if old_lp is None or len(old_lp) == 0:
            precomputed_items.append(None)
            continue
        if len(p_ids) + len(r_ids) > max_total_len:
            keep_r = max(1, max_total_len - len(p_ids))
            if keep_r < 16:
                p_ids = p_ids[-(max_total_len - min(len(r_ids), max_total_len // 2)) :]
                keep_r = max(1, max_total_len - len(p_ids))
            r_ids = r_ids[:keep_r]
        r_ids = r_ids[: len(old_lp)]
        t_lp = teacher_lps[s_idx][: len(old_lp)] if teacher_lps else None
        if t_lp is not None and len(t_lp) < len(old_lp):
            r_ids = r_ids[: len(t_lp)]
            old_lp = old_lp[: len(t_lp)]
        precomputed_items.append(
            {
                "p_ids": p_ids,
                "r_ids": r_ids,
                "old_lp": old_lp,
                "t_lp": t_lp,
            }
        )

    seqs_per_step = prompt_bs * rollout_n
    step_summaries: list[dict[str, Any]] = []

    for m_idx in range(cur_macro):
        sl_start = m_idx * seqs_per_step
        sl_end = sl_start + seqs_per_step
        step_rollouts = rollouts[sl_start:sl_end]
        step_rewards = rewards[sl_start:sl_end]
        step_thinks = think_meta[sl_start:sl_end]
        step_pre = precomputed_items[sl_start:sl_end]

        adv_arr, grp_stats = compute_grpo_group_advantages(step_rewards, group_size=rollout_n)

        active_seqs = []
        passive_entropies: list[float] = []
        for idx_in_step, pre in enumerate(step_pre):
            if pre is None:
                continue
            adv_val = float(adv_arr[idx_in_step])
            if algo_norm == "grpo" and abs(adv_val) < 1e-9:
                # 零方差组梯度严格为 0，跳过冗余反向传播并保留精确采样熵统计
                passive_entropies.append(float(-np.mean(pre["old_lp"])))
                continue
            active_seqs.append({**pre, "adv": adv_val})

        model.train()
        optimizer.zero_grad()
        denom = max(1, len(active_seqs) + len(passive_entropies))
        grad_denom = max(1, len(active_seqs))
        local_loss_sum = 0.0
        local_active_ent_sum = 0.0
        local_k3_sum = 0.0

        for a_idx, item in enumerate(active_seqs):
            if (a_idx % world_size) != rank:
                continue
            p_ids = item["p_ids"]
            r_ids = item["r_ids"]
            full = torch.tensor([p_ids + r_ids], dtype=torch.long, device=device)
            logits = model(input_ids=full).logits[0]
            start = max(0, len(p_ids) - 1)
            pred = logits[start : start + len(r_ids)]
            tgt = torch.tensor(r_ids, dtype=torch.long, device=device)
            cur_lp = _chunked_token_logprobs_torch(pred, tgt, effective_vocab_size=eff_vocab).unsqueeze(0)
            old_lp_t = torch.tensor(item["old_lp"], dtype=torch.float32, device=device).unsqueeze(0)
            mask_t = torch.ones_like(cur_lp)
            adv_t = torch.tensor([item["adv"]], dtype=torch.float32, device=device)
            t_lp_t = (
                torch.tensor(item["t_lp"], dtype=torch.float32, device=device).unsqueeze(0)
                if item["t_lp"] is not None
                else None
            )

            loss_i, l_stats = compute_torch_policy_loss(
                algo=algo_norm,
                student_logprobs=cur_lp,
                old_logprobs=old_lp_t,
                response_mask=mask_t,
                advantages=adv_t,
                teacher_logprobs=t_lp_t,
                clip_low=float(rl_cfg.get("clip_ratio_low", 0.2)),
                clip_high=float(rl_cfg.get("clip_ratio_high", 0.28)),
                is_clip=float(rl_cfg.get("is_clip", 2.0)),
            )
            (loss_i / grad_denom).backward()
            local_loss_sum += l_stats["loss"]
            local_active_ent_sum += l_stats["policy_entropy"]
            local_k3_sum += l_stats.get("k3_reverse_kl", l_stats.get("sdpo_k3_div", 0.0))

        if active_seqs:
            if is_dist:
                for p in model.parameters():
                    if not p.requires_grad:
                        continue
                    g_cpu = (
                        p.grad.detach().float().cpu()
                        if p.grad is not None
                        else torch.zeros(p.shape, dtype=torch.float32, device="cpu")
                    )
                    torch.distributed.all_reduce(g_cpu, op=torch.distributed.ReduceOp.SUM)
                    p.grad = g_cpu.to(device=p.device, dtype=p.dtype)
                stat_vec = torch.tensor(
                    [local_loss_sum, local_active_ent_sum, local_k3_sum], dtype=torch.float64, device="cpu"
                )
                torch.distributed.all_reduce(stat_vec, op=torch.distributed.ReduceOp.SUM)
                local_loss_sum, local_active_ent_sum, local_k3_sum = (
                    float(stat_vec[0].item()),
                    float(stat_vec[1].item()),
                    float(stat_vec[2].item()),
                )

            torch.nn.utils.clip_grad_norm_(model.parameters(), float(rl_cfg.get("grad_clip", 1.0)))
            optimizer.step()
            optimizer.zero_grad()

        step_loss_sum = local_loss_sum
        step_ent_sum = sum(passive_entropies) + local_active_ent_sum
        step_k3_sum = local_k3_sum

        gen_toks = sum(int(r["num_gen_tokens"]) for r in step_rollouts)
        closed_thinks = [int(t["think_chars"]) for t in step_thinks if t["think_closed"]]
        step_summaries.append(
            {
                "loss": round(step_loss_sum / grad_denom, 5) if active_seqs else 0.0,
                "online_pass_rate": round(grp_stats["reward_mean"], 4),
                "zero_variance_group_ratio": grp_stats["zero_variance_group_ratio"],
                "all_wrong_group_ratio": grp_stats["all_wrong_group_ratio"],
                "all_correct_group_ratio": grp_stats["all_correct_group_ratio"],
                "policy_entropy": round(step_ent_sum / denom, 4),
                "k3_divergence": round(step_k3_sum / grad_denom, 5) if algo_norm in {"opd", "sdpo"} else None,
                "gen_toks": gen_toks,
                "avg_response_tokens": round(gen_toks / max(1, len(step_rollouts)), 1),
                "avg_think_chars": round(sum(closed_thinks) / max(1, len(closed_thinks)), 1) if closed_thinks else 0.0,
                "think_closed_ratio": round(
                    sum(1 for t in step_thinks if t["think_closed"]) / max(1, len(step_thinks)), 4
                ),
            }
        )

    if rank == 0:
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        torch.save(optimizer.state_dict(), opt_state_path)
    del model, base_model, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if rank == 0:
        merge_lora_or_fsdp_to_hf(init_checkpoint, adapter_dir, target_merge)
        out_path.write_text(
            json.dumps({"steps": step_summaries, "merged_dir": str(target_merge)}, ensure_ascii=False),
            encoding="utf-8",
        )
    if is_dist:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def _resolve_visible_gpu_ids(n_gpus: int) -> list[str]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw and raw.lower() not in {"none", "-1", "void"}:
        devs = [d.strip() for d in raw.split(",") if d.strip() and d.strip() != "-1"]
        if len(devs) >= n_gpus:
            return devs[:n_gpus]
    return [str(i) for i in range(n_gpus)]


def _build_worker_env(
    cuda_dev: str | None = None,
    cache_dir: Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    src_dir = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{env.get('PYTHONPATH', '')}".strip(os.pathsep)
    if cuda_dev is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_dev)
    if cache_dir is not None:
        for sub in ("xdg", "vllm", "inductor", "triton"):
            (cache_dir / sub).mkdir(parents=True, exist_ok=True)
        short_tmp = Path(f"/tmp/crl_rl_{os.getpid()}_{cuda_dev or '0'}")
        short_tmp.mkdir(parents=True, exist_ok=True)
        env["TMPDIR"] = str(short_tmp)
        env["XDG_CACHE_HOME"] = str(cache_dir / "xdg")
        env["VLLM_CACHE_ROOT"] = str(cache_dir / "vllm")
        env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_dir / "inductor")
        env["TRITON_CACHE_DIR"] = str(cache_dir / "triton")
    if extra_env:
        env.update(extra_env)
    return env


def _invoke_worker(worker_mode: str, payload_path: Path, out_path: Path) -> None:
    cmd = [
        sys.executable,
        "-m",
        "code_rl.algorithms.native_rl",
        "--worker",
        worker_mode,
        "--payload",
        str(payload_path),
        "--out",
        str(out_path),
    ]
    env = _build_worker_env()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"子阶段 worker [{worker_mode}] 失败 (rc={proc.returncode}):\n{proc.stderr[-2500:]}")


def _invoke_workers_parallel(
    worker_mode: str,
    jobs: list[tuple[Path, Path, str, Path]],
    extra_envs: list[dict[str, str]] | None = None,
) -> None:
    """跨多张 GPU 并行拉起独立子进程（每进程绑定单卡 + 独立编译缓存目录），全部完成后返回。"""
    procs: list[tuple[int, subprocess.Popen[str]]] = []
    for s_idx, (payload_p, out_p, cuda_dev, cache_dir) in enumerate(jobs):
        cmd = [
            sys.executable,
            "-m",
            "code_rl.algorithms.native_rl",
            "--worker",
            worker_mode,
            "--payload",
            str(payload_p),
            "--out",
            str(out_p),
        ]
        ext = extra_envs[s_idx] if extra_envs and s_idx < len(extra_envs) else None
        env = _build_worker_env(cuda_dev=cuda_dev, cache_dir=cache_dir, extra_env=ext)
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", env=env)
        procs.append((s_idx, p))

    errors: list[str] = []
    for s_idx, p in procs:
        _, stderr = p.communicate()
        if p.returncode != 0:
            errors.append(f"[shard={s_idx} rc={p.returncode}] {stderr[-1500:]}")
    if errors:
        raise RuntimeError(f"并行子阶段 worker [{worker_mode}] 失败:\n" + "\n".join(errors))


def _find_free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_native_rl(
    algo: str,
    cfg: dict[str, Any],
    hw_info: HardwareInfo,
    init_checkpoint: str,
    tracker: ExperimentTracker,
) -> Path:
    """运行原生分阶段隔离的 GRPO / OPD / SDPO 在线强化/蒸馏循环，主进程零 GPU 占用。"""
    import pyarrow.parquet as pq  # type: ignore
    from transformers import AutoTokenizer  # type: ignore

    algo_norm = algo.strip().lower()
    rl_cfg = cfg["rl"]
    hw_cfg = cfg["hardware"]
    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)

    prompt_bs = int(rl_cfg.get("prompt_batch_size", 32))
    rollout_n = int(rl_cfg.get("rollout_n", 8 if algo_norm != "opd" else 4))
    max_prompt_len = int(rl_cfg.get("max_prompt_length", 2048))
    max_resp_len = int(rl_cfg.get("max_response_length", 4096))
    max_total_len = max_prompt_len + max_resp_len
    total_steps = int(rl_cfg.get("total_steps", 200))
    macro_steps = max(1, int(rl_cfg.get("macro_steps_per_rollout", 4)))
    eff_vocab = int(cfg["models"].get("tokenizer_effective_vocab_size", 151669))

    train_rows = pq.read_table(rl_cfg["train_file"]).to_pylist()
    rng = random.Random(seed)
    rng.shuffle(train_rows)
    sandbox = create_sandbox(cfg)
    n_gpus = max(1, hw_info.effective_gpus)
    dp_workers = n_gpus if n_gpus >= 2 else 1
    visible_devs = _resolve_visible_gpu_ids(dp_workers)
    sbx_workers = max(int(hw_cfg.get("sandbox_max_workers", 8)), min(32, 8 * dp_workers))

    work_dir = tracker.exp_dir / "work_buffers"
    ckpt_root = tracker.exp_dir / "checkpoints"
    adapter_dir = ckpt_root / "lora_adapter"
    opt_state_path = ckpt_root / "optimizer.pt"
    rolling_merged_dir = ckpt_root / "rolling_merged"
    final_merged_dir = ckpt_root / "hf_merged"
    work_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    current_rollout_model = init_checkpoint
    step_metrics_path = tracker.exp_dir / "step_metrics.jsonl"

    tp_size = 1
    vllm_gpu_mem = 0.80 if n_gpus >= 1 else 0.60

    tokenizer_cpu = AutoTokenizer.from_pretrained(init_checkpoint, trust_remote_code=True) if algo_norm == "sdpo" else None

    global_step = 0
    cursor = 0
    cum_gen_tokens = 0
    cum_flops = 0.0
    t_start = time.time()

    tracker.log(
        f"[NativeRL:{algo_norm.upper()}] 启动: init={init_checkpoint}, steps={total_steps}, "
        f"batch={prompt_bs}, K={rollout_n}, max_resp={max_resp_len}, gpus={n_gpus}"
    )

    while global_step < total_steps:
        cur_macro = min(macro_steps, total_steps - global_step)
        needed_prompts = cur_macro * prompt_bs
        batch_rows = []
        for _ in range(needed_prompts):
            batch_rows.append(train_rows[cursor % len(train_rows)])
            cursor += 1

        # === 阶段 1: vLLM 子进程高吞吐采样（多卡时按 Prompt 分片双/多路并发采样） ===
        rollout_req = work_dir / "rollout_req.json"
        rollout_out = work_dir / "rollout_out.json"
        use_prefill = bool(rl_cfg.get("use_think_prefill", True))
        temp_val = float(rl_cfg.get("temperature", 1.0))
        if dp_workers <= 1 or len(batch_rows) < dp_workers:
            rollout_req.write_text(
                json.dumps(
                    {
                        "model_path": current_rollout_model,
                        "prompts": [r["prompt"] for r in batch_rows],
                        "rollout_n": rollout_n,
                        "max_prompt_length": max_prompt_len,
                        "max_response_length": max_resp_len,
                        "temperature": temp_val,
                        "tp_size": tp_size,
                        "gpu_mem": vllm_gpu_mem,
                        "use_think_prefill": use_prefill,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            _invoke_worker("rollout", rollout_req, rollout_out)
            rollouts: list[dict[str, Any]] = json.loads(rollout_out.read_text(encoding="utf-8"))
        else:
            r_jobs: list[tuple[Path, Path, str, Path]] = []
            r_offsets: list[tuple[int, Path]] = []
            total_p = len(batch_rows)
            for s_idx in range(dp_workers):
                p_start = (total_p * s_idx) // dp_workers
                p_end = (total_p * (s_idx + 1)) // dp_workers
                s_req = work_dir / f"rollout_req_s{s_idx}.json"
                s_out = work_dir / f"rollout_out_s{s_idx}.json"
                s_req.write_text(
                    json.dumps(
                        {
                            "model_path": current_rollout_model,
                            "prompts": [r["prompt"] for r in batch_rows[p_start:p_end]],
                            "rollout_n": rollout_n,
                            "max_prompt_length": max_prompt_len,
                            "max_response_length": max_resp_len,
                            "temperature": temp_val,
                            "tp_size": 1,
                            "gpu_mem": vllm_gpu_mem,
                            "use_think_prefill": use_prefill,
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                r_jobs.append((s_req, s_out, visible_devs[s_idx], work_dir / f"gpu_cache_{s_idx}"))
                r_offsets.append((p_start, s_out))
            _invoke_workers_parallel("rollout", r_jobs)
            rollouts = []
            for p_offset, s_out in r_offsets:
                shard_recs = json.loads(s_out.read_text(encoding="utf-8"))
                for rec in shard_recs:
                    rec["prompt_idx"] = int(rec["prompt_idx"]) + p_offset
                    rollouts.append(rec)
            rollout_out.write_text(json.dumps(rollouts, ensure_ascii=False), encoding="utf-8")

        # === 阶段 2A: CPU 并发沙箱单元测试判分 ===
        think_prefill = "<think>\n" if bool(rl_cfg.get("use_think_prefill", True)) else ""
        eval_pairs = []
        think_meta = []
        for rec in rollouts:
            p_row = batch_rows[int(rec["prompt_idx"])]
            gt_spec = json.loads(p_row["reward_model"]["ground_truth"])
            full_assistant_text = think_prefill + rec["response_text"]
            ext = extract_code_and_think(full_assistant_text)
            think_meta.append({"think_closed": ext.think_closed, "think_chars": len(ext.think_text), "has_code": bool(ext.code)})
            eval_pairs.append((ext.code, gt_spec))

        sbx_results = evaluate_batch(sandbox, eval_pairs, max_workers=sbx_workers)
        rewards = []
        for tm, res in zip(think_meta, sbx_results):
            if not tm["has_code"]:
                rewards.append(0.0)
            elif rl_cfg.get("reward_mode", "binary") == "pass_rate":
                rewards.append(float(res.pass_rate))
            else:
                rewards.append(1.0 if res.passed else 0.0)

        # === 阶段 2B: OPD 外部强教师 或 SDPO 反馈条件 Self-Teacher logprob 子进程打分 ===
        t_npz_str: str | None = None
        if algo_norm in {"opd", "sdpo"}:
            t_items = []
            for rec, tm, sbx_res in zip(rollouts, think_meta, sbx_results):
                p_row = batch_rows[int(rec["prompt_idx"])]
                is_stop = rec.get("finish_reason") == "stop"
                if algo_norm == "opd":
                    t_prompt_str = rec["prompt_str"]
                else:
                    assert tokenizer_cpu is not None
                    is_passed = bool(tm["has_code"] and sbx_res.passed)
                    if rl_cfg.get("blind_feedback", False):
                        fb_txt = "Verification passed." if is_passed else "ERROR: Unit tests failed."
                    elif not tm["has_code"]:
                        fb_txt = (
                            "ERROR: No valid ```python``` code block was extracted (response terminated or truncated "
                            "before closing </think> and writing code). You MUST close thinking and output a complete "
                            "```python``` solution block."
                        )
                    else:
                        fb_txt = format_sdpo_feedback(sbx_res, max_chars=int(rl_cfg.get("feedback_max_chars", 2000)))
                    st_user_content = build_sdpo_self_teacher_prompt(
                        problem_prompt=str(p_row["raw_prompt"]),
                        failed_response=think_prefill + rec["response_text"],
                        feedback_text=fb_txt,
                        passed=is_passed,
                    )
                    st_msgs = [
                        {"role": "system", "content": p_row["prompt"][0]["content"]},
                        {"role": "user", "content": st_user_content},
                    ]
                    t_prompt_str = (
                        tokenizer_cpu.apply_chat_template(st_msgs, tokenize=False, add_generation_prompt=True)
                        + think_prefill
                    )
                t_items.append(
                    {
                        "teacher_prompt_str": t_prompt_str,
                        "response_text": rec["response_text"],
                        "append_eos": is_stop,
                    }
                )

            t_req = work_dir / "teacher_req.json"
            t_npz = work_dir / "teacher_lps.npz"
            t_model = str(rl_cfg["teacher_model"]) if algo_norm == "opd" else current_rollout_model
            if dp_workers <= 1 or len(t_items) < dp_workers:
                t_req.write_text(
                    json.dumps(
                        {
                            "teacher_model_path": t_model,
                            "items": t_items,
                            "max_total_len": max_total_len + 2048,
                            "effective_vocab_size": eff_vocab,
                            "map_tool_close_to_think_end": (algo_norm == "opd"),
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                _invoke_worker("teacher_logprob", t_req, t_npz)
            else:
                t_jobs: list[tuple[Path, Path, str, Path]] = []
                t_index_maps: list[tuple[list[int], Path]] = []
                for s_idx in range(dp_workers):
                    orig_indices = list(range(s_idx, len(t_items), dp_workers))
                    s_req = work_dir / f"teacher_req_s{s_idx}.json"
                    s_npz = work_dir / f"teacher_lps_s{s_idx}.npz"
                    s_req.write_text(
                        json.dumps(
                            {
                                "teacher_model_path": t_model,
                                "items": [t_items[i] for i in orig_indices],
                                "max_total_len": max_total_len + 2048,
                                "effective_vocab_size": eff_vocab,
                                "map_tool_close_to_think_end": (algo_norm == "opd"),
                            },
                            ensure_ascii=False,
                        ),
                        encoding="utf-8",
                    )
                    t_jobs.append((s_req, s_npz, visible_devs[s_idx], work_dir / f"gpu_cache_{s_idx}"))
                    t_index_maps.append((orig_indices, s_npz))
                _invoke_workers_parallel("teacher_logprob", t_jobs)
                merged_arrays: dict[str, np.ndarray] = {}
                for orig_indices, s_npz in t_index_maps:
                    loaded_s = np.load(s_npz)
                    for local_i, global_i in enumerate(orig_indices):
                        merged_arrays[f"arr_{global_i}"] = loaded_s[f"arr_{local_i}"]
                np.savez_compressed(t_npz, **merged_arrays)
            t_npz_str = str(t_npz)

        # === 阶段 3: PyTorch 学生 LoRA 更新子进程（支持单卡及多卡 Gloo DDP 同步梯度，退出即 100% 释放显存） ===
        target_merge = final_merged_dir if (global_step + cur_macro) >= total_steps else rolling_merged_dir
        upd_req = work_dir / "update_req.json"
        upd_out = work_dir / "update_out.json"
        upd_req.write_text(
            json.dumps(
                {
                    "algo": algo_norm,
                    "rl_cfg": rl_cfg,
                    "hw_cfg": hw_cfg,
                    "init_checkpoint": init_checkpoint,
                    "adapter_dir": str(adapter_dir),
                    "opt_state_path": str(opt_state_path),
                    "target_merge": str(target_merge),
                    "rollouts": rollouts,
                    "rewards": rewards,
                    "think_meta": think_meta,
                    "teacher_npz_path": t_npz_str,
                    "cur_macro": cur_macro,
                    "prompt_bs": prompt_bs,
                    "rollout_n": rollout_n,
                    "max_total_len": max_total_len,
                    "eff_vocab": eff_vocab,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        if dp_workers <= 1:
            _invoke_worker("student_update", upd_req, upd_out)
        else:
            port = _find_free_local_port()
            u_jobs: list[tuple[Path, Path, str, Path]] = []
            u_envs: list[dict[str, str]] = []
            for s_idx in range(dp_workers):
                u_jobs.append((upd_req, upd_out, visible_devs[s_idx], work_dir / f"gpu_cache_{s_idx}"))
                u_envs.append(
                    {
                        "MASTER_ADDR": "127.0.0.1",
                        "MASTER_PORT": str(port),
                        "WORLD_SIZE": str(dp_workers),
                        "RANK": str(s_idx),
                        "LOCAL_RANK": "0",
                    }
                )
            _invoke_workers_parallel("student_update", u_jobs, extra_envs=u_envs)
        upd_res = json.loads(upd_out.read_text(encoding="utf-8"))
        current_rollout_model = str(upd_res["merged_dir"])

        for s_item in upd_res["steps"]:
            global_step += 1
            gen_toks = int(s_item["gen_toks"])
            cum_gen_tokens += gen_toks
            t_param_b = 14.0 if algo_norm == "opd" else (4.0 if algo_norm == "sdpo" else 0.0)
            t_fwd_toks = gen_toks if algo_norm in {"opd", "sdpo"} else 0
            cum_flops += estimate_step_flops(4.0, gen_toks, gen_toks, t_param_b, t_fwd_toks)

            step_rec = {
                "step": global_step,
                "total_steps": total_steps,
                "algo": algo_norm,
                "loss": s_item["loss"],
                "online_pass_rate": s_item["online_pass_rate"],
                "zero_variance_group_ratio": s_item["zero_variance_group_ratio"],
                "all_wrong_group_ratio": s_item["all_wrong_group_ratio"],
                "all_correct_group_ratio": s_item["all_correct_group_ratio"],
                "policy_entropy": s_item["policy_entropy"],
                "k3_divergence": s_item["k3_divergence"],
                "avg_response_tokens": s_item["avg_response_tokens"],
                "avg_think_chars": s_item["avg_think_chars"],
                "think_closed_ratio": s_item["think_closed_ratio"],
                "cumulative_generated_tokens": cum_gen_tokens,
                "cumulative_flops": cum_flops,
                "elapsed_seconds": round(time.time() - t_start, 2),
            }
            with step_metrics_path.open("a", encoding="utf-8") as sf:
                sf.write(json.dumps(step_rec, ensure_ascii=False) + "\n")
            tracker.log(
                f"[NativeRL:{algo_norm.upper()}] step={global_step}/{total_steps} "
                f"pass={step_rec['online_pass_rate']} zero_var={step_rec['zero_variance_group_ratio']} "
                f"ent={step_rec['policy_entropy']} gen_toks={cum_gen_tokens}"
            )

    tracker.record_metrics(
        {
            "dry_run": False,
            "executed": True,
            "backend": "native_rl",
            "algo": algo_norm,
            "total_steps": global_step,
            "cumulative_generated_tokens": cum_gen_tokens,
            "cumulative_flops": cum_flops,
            "merged_checkpoint": str(final_merged_dir),
        }
    )
    return final_merged_dir


def _worker_cli() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", required=True, choices=["rollout", "teacher_logprob", "student_update"])
    parser.add_argument("--payload", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.worker == "rollout":
        _run_rollout_worker(Path(args.payload), Path(args.out))
    elif args.worker == "teacher_logprob":
        _run_teacher_logprob_worker(Path(args.payload), Path(args.out))
    elif args.worker == "student_update":
        _run_student_update_worker(Path(args.payload), Path(args.out))


if __name__ == "__main__":
    _worker_cli()
