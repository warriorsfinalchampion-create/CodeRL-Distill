"""数据清洗、去污染、AST/沙箱复验及 SFT(10K)/RL(8K+2K) 互斥切分导出管线。"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from code_rl.data.decontamination import NgramDecontaminator, normalize_text
from code_rl.data.formatters import count_test_cases, format_sft_record, format_verl_rl_record
from code_rl.sandbox.ast_guard import check_code_safety
from code_rl.sandbox.base import CodeSandbox
from code_rl.sandbox.factory import evaluate_batch
from code_rl.sandbox.local_subprocess import LocalSubprocessSandbox


def _save_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _try_save_parquet(records: list[dict[str, Any]], path: Path) -> bool:
    """若环境安装 pyarrow 则同步导出 Parquet（verl 默认读取格式），否则静默跳过。"""
    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore
    except ImportError:
        return False

    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(records)
    pq.write_table(table, path)
    return True


def _validate_and_filter_items(
    raw_items: list[dict[str, Any]],
    decontaminator: NgramDecontaminator,
    sandbox: CodeSandbox,
    min_unit_tests: int = 2,
    min_cot_chars: int = 20,
    max_cot_chars: int = 24000,
    verify_all_in_sandbox: bool = True,
    require_cot: bool = True,
    sandbox_max_workers: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    stats = {
        "total_raw": len(raw_items),
        "dropped_duplicate": 0,
        "dropped_contaminated": 0,
        "dropped_few_tests": 0,
        "dropped_cot_invalid": 0,
        "dropped_ast_unsafe": 0,
        "dropped_sandbox_failed": 0,
        "kept": 0,
    }
    candidates: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()

    for item in raw_items:
        pid = str(item.get("id", f"item_{len(candidates)}"))
        prompt = str(item.get("prompt", "")).strip()
        norm_p = normalize_text(prompt)
        if not prompt or pid in seen_ids or norm_p in seen_prompts:
            stats["dropped_duplicate"] += 1
            continue

        if decontaminator.is_contaminated(prompt):
            stats["dropped_contaminated"] += 1
            continue

        test_spec = item.get("test_spec") or {}
        if count_test_cases(test_spec) < min_unit_tests:
            stats["dropped_few_tests"] += 1
            continue

        cot = str(item.get("cot", "")).strip()
        if require_cot and (len(cot) < min_cot_chars or len(cot) > max_cot_chars):
            stats["dropped_cot_invalid"] += 1
            continue

        solution = str(item.get("solution", "")).strip()
        if not solution:
            stats["dropped_ast_unsafe"] += 1
            continue
        safe, _ = check_code_safety(solution)
        if not safe:
            stats["dropped_ast_unsafe"] += 1
            continue

        seen_ids.add(pid)
        seen_prompts.add(norm_p)
        candidates.append(item)

    if verify_all_in_sandbox and candidates:
        pairs = [(str(x["solution"]), x["test_spec"]) for x in candidates]
        sbx_results = evaluate_batch(sandbox, pairs, max_workers=sandbox_max_workers)
        kept = []
        for item, res in zip(candidates, sbx_results):
            if res.passed:
                kept.append(item)
            else:
                stats["dropped_sandbox_failed"] += 1
    else:
        kept = candidates

    stats["kept"] = len(kept)
    return kept, stats


def _audit_and_replace_pool(
    selected: list[dict[str, Any]],
    backup_pool: list[dict[str, Any]],
    sandbox: CodeSandbox,
    audit_count: int,
    max_workers: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """当未开启全量沙箱运行时，对入选集执行分层抽样沙箱审计并自动替换任何失败条目。"""
    if audit_count <= 0 or not selected:
        return selected, {"audited_count": 0, "passed_count": 0, "replaced_count": 0, "pass_rate": None}

    n_audit = min(audit_count, len(selected))
    indices = rng.sample(range(len(selected)), n_audit)
    pairs = [(str(selected[i]["solution"]), selected[i]["test_spec"]) for i in indices]
    results = evaluate_batch(sandbox, pairs, max_workers=max_workers)

    failed_indices = [idx for idx, res in zip(indices, results) if not res.passed]
    passed_first_try = n_audit - len(failed_indices)
    replaced = 0
    backup_cursor = 0

    for bad_idx in failed_indices:
        while backup_cursor < len(backup_pool):
            cand = backup_pool[backup_cursor]
            backup_cursor += 1
            res = sandbox.run_tests(str(cand["solution"]), cand["test_spec"])
            if res.passed:
                selected[bad_idx] = cand
                replaced += 1
                break

    return selected, {
        "audited_count": n_audit,
        "initial_passed_count": passed_first_try,
        "replaced_count": replaced,
        "initial_pass_rate": round(passed_first_try / n_audit, 4),
    }


def _select_mutually_exclusive(
    rl_pool: list[dict[str, Any]],
    sft_pool: list[dict[str, Any]],
    rl_train_target: int,
    rl_val_target: int,
    sft_target: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """确保 RL Train、RL Val 与 SFT 三者 ID 与题干 100% 互斥；RL 不足时可从 SFT 独占池补齐。"""
    rl_candidates = list(rl_pool)
    sft_candidates = list(sft_pool)
    rng.shuffle(rl_candidates)
    rng.shuffle(sft_candidates)

    used_ids: set[str] = set()
    used_prompts: set[str] = set()

    def _take_unique(pool: list[dict[str, Any]], limit: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        chosen: list[dict[str, Any]] = []
        leftover: list[dict[str, Any]] = []
        for item in pool:
            pid = str(item["id"])
            norm_p = normalize_text(str(item["prompt"]))
            if len(chosen) < limit and pid not in used_ids and norm_p not in used_prompts:
                used_ids.add(pid)
                used_prompts.add(norm_p)
                chosen.append(item)
            elif pid not in used_ids and norm_p not in used_prompts:
                leftover.append(item)
        return chosen, leftover

    rl_total_needed = rl_train_target + rl_val_target
    rl_chosen, rl_leftover = _take_unique(rl_candidates, rl_total_needed)

    # 若主 RL 池经去污染过滤后不足目标数量，从 SFT 独占池补足
    if len(rl_chosen) < rl_total_needed:
        need = rl_total_needed - len(rl_chosen)
        sup_chosen, sft_remaining = _take_unique(sft_candidates, need)
        rl_chosen.extend(sup_chosen)
        sft_candidates = sft_remaining

    rl_train_sel = rl_chosen[:rl_train_target]
    rl_val_sel = rl_chosen[rl_train_target : rl_train_target + rl_val_target]

    sft_sel, sft_backup = _take_unique(sft_candidates, sft_target)
    return sft_sel, rl_train_sel, rl_val_sel, sft_backup, rl_leftover


def build_datasets(
    sft_raw: list[dict[str, Any]],
    rl_raw: list[dict[str, Any]],
    output_dir: str | Path,
    benchmark_prompts: list[str] | None = None,
    cfg: dict[str, Any] | None = None,
    sandbox: CodeSandbox | None = None,
) -> dict[str, Any]:
    """执行完整清洗、去污染、AST/沙箱核验与 SFT/RL 互斥切分导出，返回统计摘要。"""
    data_cfg = (cfg or {}).get("data", {})
    decontam_cfg = data_cfg.get("decontamination", {})
    filter_cfg = data_cfg.get("filtering", {})
    split_cfg = data_cfg.get("splits", {})

    ngram_size = int(decontam_cfg.get("ngram_size", 9))
    min_tests = int(filter_cfg.get("min_unit_tests", 2))
    min_cot = int(filter_cfg.get("min_cot_chars", 20))
    max_cot = int(filter_cfg.get("max_cot_chars", 24000))
    verify_all = bool(
        filter_cfg.get("verify_all_in_sandbox", filter_cfg.get("verify_sft_reference_in_sandbox", True))
    )
    audit_n = int(filter_cfg.get("sandbox_audit_samples_per_split", 0))
    sbx_workers = int(filter_cfg.get("sandbox_max_workers", 8))
    seed = int(split_cfg.get("seed", 42))

    sft_target = int(split_cfg.get("sft_target_size", 10000))
    rl_train_target = int(split_cfg.get("rl_train_size", 8000))
    rl_val_target = int(split_cfg.get("rl_val_size", 2000))

    decontam = NgramDecontaminator(benchmark_prompts or [], ngram_size=ngram_size)
    sbx = sandbox or LocalSubprocessSandbox(timeout_seconds=5.0)

    rl_clean, rl_stats = _validate_and_filter_items(
        rl_raw,
        decontaminator=decontam,
        sandbox=sbx,
        min_unit_tests=min_tests,
        min_cot_chars=0,
        max_cot_chars=max_cot,
        verify_all_in_sandbox=verify_all,
        require_cot=False,
        sandbox_max_workers=sbx_workers,
    )
    sft_clean, sft_stats = _validate_and_filter_items(
        sft_raw,
        decontaminator=decontam,
        sandbox=sbx,
        min_unit_tests=min_tests,
        min_cot_chars=min_cot,
        max_cot_chars=max_cot,
        verify_all_in_sandbox=verify_all,
        require_cot=True,
        sandbox_max_workers=sbx_workers,
    )

    rng = random.Random(seed)
    sft_sel, rl_train_sel, rl_val_sel, sft_backup, rl_backup = _select_mutually_exclusive(
        rl_pool=rl_clean,
        sft_pool=sft_clean,
        rl_train_target=rl_train_target,
        rl_val_target=rl_val_target,
        sft_target=sft_target,
        rng=rng,
    )

    if verify_all:
        sft_audit = {"mode": "full_verification", "audited_count": len(sft_sel), "initial_pass_rate": 1.0}
        rl_audit = {"mode": "full_verification", "audited_count": len(rl_train_sel) + len(rl_val_sel), "initial_pass_rate": 1.0}
    else:
        sft_sel, sft_audit = _audit_and_replace_pool(
            sft_sel, sft_backup, sandbox=sbx, audit_count=audit_n, max_workers=sbx_workers, rng=rng
        )
        sft_audit["mode"] = "stratified_sample_audit"
        rl_train_sel, rl_train_audit = _audit_and_replace_pool(
            rl_train_sel, rl_backup + sft_backup[len(sft_backup) // 2 :], sandbox=sbx, audit_count=audit_n, max_workers=sbx_workers, rng=rng
        )
        rl_audit = {"mode": "stratified_sample_audit", **rl_train_audit}

    sft_records = [
        format_sft_record(
            problem_id=str(x["id"]),
            problem_prompt=str(x["prompt"]),
            cot_thought=str(x["cot"]),
            solution_code=str(x["solution"]),
            source=str(x.get("source", "synthetic")),
            test_spec=x.get("test_spec"),
        )
        for x in sft_sel
    ]
    rl_train_records = [
        format_verl_rl_record(
            problem_id=str(x["id"]),
            problem_prompt=str(x["prompt"]),
            test_spec=x["test_spec"],
            reference_solution=str(x.get("solution", "")),
            reference_cot=str(x.get("cot", "")),
            source=str(x.get("source", "synthetic")),
        )
        for x in rl_train_sel
    ]
    rl_val_records = [
        format_verl_rl_record(
            problem_id=str(x["id"]),
            problem_prompt=str(x["prompt"]),
            test_spec=x["test_spec"],
            reference_solution=str(x.get("solution", "")),
            reference_cot=str(x.get("cot", "")),
            source=str(x.get("source", "synthetic")),
        )
        for x in rl_val_sel
    ]

    out_path = Path(output_dir) / "processed"
    _save_jsonl(sft_records, out_path / "sft_10k.jsonl")
    _save_jsonl(rl_train_records, out_path / "rl_train_8k.jsonl")
    _save_jsonl(rl_val_records, out_path / "rl_val_2k.jsonl")

    pq_ok = (
        _try_save_parquet(sft_records, out_path / "sft_10k.parquet")
        and _try_save_parquet(rl_train_records, out_path / "rl_train_8k.parquet")
        and _try_save_parquet(rl_val_records, out_path / "rl_val_2k.parquet")
    )

    summary = {
        "output_dir": str(out_path),
        "parquet_exported": pq_ok,
        "benchmark_prompts_indexed": len(benchmark_prompts or []),
        "sft_stats": sft_stats,
        "rl_stats": rl_stats,
        "sandbox_audit": {"sft": sft_audit, "rl": rl_audit},
        "exported_counts": {
            "sft": len(sft_records),
            "rl_train": len(rl_train_records),
            "rl_val": len(rl_val_records),
        },
    }
    (out_path / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def generate_smoke_dataset(output_dir: str | Path, seed: int = 42) -> dict[str, Any]:
    """生成离线迷你自验证数据集（包含故意污染与坏题，用于本地端到端验证清洗管线）。"""
    valid_problems = [
        {
            "id": f"smoke_{i:03d}",
            "source": "smoke_synthetic",
            "prompt": f"Write a Python function `solve_{i}(nums)` that returns the sum of even squares in `nums` plus {i}.",
            "cot": f"We need to iterate through nums, filter even integers, square each, sum them, and add offset {i}.",
            "solution": f"def solve_{i}(nums):\n    return sum(x * x for x in nums if x % 2 == 0) + {i}",
            "test_spec": {
                "mode": "assert",
                "tests": [
                    f"assert solve_{i}([1, 2, 3, 4]) == {20 + i}",
                    f"assert solve_{i}([]) == {i}",
                    f"assert solve_{i}([-2, 5]) == {4 + i}",
                ],
            },
        }
        for i in range(18)
    ]

    benchmark_leak = [
        "Write a Python function `leak_fn(x)` that checks if integer x is a prime number in O(sqrt(n))."
    ]
    dirty_samples = [
        {
            "id": "dirty_leak",
            "source": "smoke_dirty",
            "prompt": "Write a Python function `leak_fn(x)` that checks if integer x is a prime number in O(sqrt(n)).",
            "cot": "Loop from 2 to sqrt(x) and check divisibility carefully.",
            "solution": "def leak_fn(x):\n    return x > 1 and all(x % d != 0 for d in range(2, int(x**0.5) + 1))",
            "test_spec": {"mode": "assert", "tests": ["assert leak_fn(2)", "assert not leak_fn(4)", "assert leak_fn(17)"]},
        },
        {
            "id": "dirty_wrong_sol",
            "source": "smoke_dirty",
            "prompt": "Write a Python function `bad_add(a, b)` that returns a + b.",
            "cot": "Just add a and b directly in Python.",
            "solution": "def bad_add(a, b):\n    return a - b",
            "test_spec": {"mode": "assert", "tests": ["assert bad_add(1, 2) == 3", "assert bad_add(0, 5) == 5", "assert bad_add(-1, 1) == 0"]},
        },
        {
            "id": "dirty_few_tests",
            "source": "smoke_dirty",
            "prompt": "Write a Python function `one_test(x)` returning x * 2.",
            "cot": "Multiply input x by 2 and return the result.",
            "solution": "def one_test(x):\n    return x * 2",
            "test_spec": {"mode": "assert", "tests": ["assert one_test(3) == 6"]},
        },
    ]

    smoke_cfg = {
        "data": {
            "decontamination": {"ngram_size": 9},
            "filtering": {
                "min_unit_tests": 3,
                "min_cot_chars": 20,
                "max_cot_chars": 24000,
                "verify_all_in_sandbox": True,
            },
            "splits": {"sft_target_size": 6, "rl_train_size": 8, "rl_val_size": 4, "seed": seed},
        }
    }
    return build_datasets(
        sft_raw=valid_problems[12:] + dirty_samples,
        rl_raw=valid_problems[:12] + dirty_samples,
        output_dir=output_dir,
        benchmark_prompts=benchmark_leak,
        cfg=smoke_cfg,
    )
