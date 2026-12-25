"""从去污染后的纯 KodCode-Light-RL-10K 池构建高单测覆盖、中难题提纯与 12 领域分层抽样的正式 RL-4K 数据集。

筛选规则（seed=42 完全确定性可复现）：
1. 血统纯化：仅保留 data_source == 'KodCode-Light-RL-10K' 的四基准 9-gram 去污染样本（5,761 条，0 掺杂 SFT 池）；
2. 防 Reward Hacking 强单测过滤：剔除 num_tests < 5 的弱验证样本（184 条），保留 5,577 条强单测题（5~40 个单测）；
3. 分层验证集切分：按 (gpt_difficulty, subset) 分层均匀留出 500 条独立验证集 rl_val_500.parquet；
4. 中难题提纯 + 12 领域分层抽样：将剩余池中的 Hard 与 Medium 高价值题全数收入训练集（大幅提升中难题占比至 ~40%），
   剩余名额在 Easy 池内按 12 大代码子领域（subset）等比例优先选取高单测覆盖样本，凑齐精确 4,000 条 rl_train_4k.parquet
   （对应 batch_size=32 完整 1.0 Epoch = 125 Steps），并导出紧凑 ID 清单供集群零上传秒级同步。
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore
import pyarrow.parquet as pq  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def curate_rl_4k(
    processed_dir: Path,
    raw_rl_parquet: Path,
    train_target: int = 4000,
    val_target: int = 500,
    min_tests: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    raw_rows = pq.read_table(
        raw_rl_parquet,
        columns=["question_id", "subset", "gpt_difficulty", "gpt_pass_percentage"],
    ).to_pylist()
    meta_map = {
        str(r["question_id"]): {
            "subset": str(r.get("subset") or "Unknown"),
            "difficulty": str(r.get("gpt_difficulty") or "easy").lower(),
            "gpt_pass_percentage": float(r.get("gpt_pass_percentage") or 0.0),
        }
        for r in raw_rows
    }

    src_rows = pq.read_table(processed_dir / "rl_train_8k.parquet").to_pylist()
    native_rows = [r for r in src_rows if r.get("data_source") == "KodCode-Light-RL-10K"]

    strong_rows: list[dict[str, Any]] = []
    dropped_weak = 0
    for r in native_rows:
        nt = int(r["extra_info"].get("num_tests", 0))
        if nt < min_tests:
            dropped_weak += 1
            continue
        m = meta_map.get(str(r["id"]), {"subset": "Unknown", "difficulty": "easy", "gpt_pass_percentage": 0.0})
        enriched = dict(r)
        extra = dict(r["extra_info"])
        extra["difficulty"] = m["difficulty"]
        extra["subset"] = m["subset"]
        enriched["extra_info"] = extra
        strong_rows.append(enriched)

    rng = random.Random(seed)

    # 1. 按 (difficulty, subset) 分层抽取 500 条同分布验证集
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in strong_rows:
        key = (str(r["extra_info"]["difficulty"]), str(r["extra_info"]["subset"]))
        strata[key].append(r)

    for key in sorted(strata.keys()):
        rng.shuffle(strata[key])

    total_strong = len(strong_rows)
    val_selected: list[dict[str, Any]] = []
    rem_pool: list[dict[str, Any]] = []

    sorted_keys = sorted(strata.keys())
    raw_quotas = {k: (len(strata[k]) * val_target) / total_strong for k in sorted_keys}
    int_quotas = {k: min(len(strata[k]), int(math.floor(raw_quotas[k]))) for k in sorted_keys}
    deficit = val_target - sum(int_quotas.values())
    by_frac = sorted(sorted_keys, key=lambda k: (raw_quotas[k] - int_quotas[k], len(strata[k])), reverse=True)
    for k in by_frac:
        if deficit <= 0:
            break
        if int_quotas[k] < len(strata[k]):
            int_quotas[k] += 1
            deficit -= 1

    for k in sorted_keys:
        q = int_quotas[k]
        val_selected.extend(strata[k][:q])
        rem_pool.extend(strata[k][q:])

    assert len(val_selected) == val_target, f"val_selected={len(val_selected)} != {val_target}"

    # 2. 训练集：全数吸纳剩余池中的 Hard 与 Medium，提升有效非零方差学习前沿占比
    train_hard = [r for r in rem_pool if r["extra_info"]["difficulty"] == "hard"]
    train_med = [r for r in rem_pool if r["extra_info"]["difficulty"] == "medium"]
    easy_pool = [r for r in rem_pool if r["extra_info"]["difficulty"] not in {"hard", "medium"}]

    easy_needed = train_target - (len(train_hard) + len(train_med))
    if easy_needed < 0 or easy_needed > len(easy_pool):
        raise ValueError(f"Easy 配额异常: easy_needed={easy_needed}, easy_pool={len(easy_pool)}")

    # 在 Easy 池中按 12 大子领域（subset）等比例分层，每个领域内优先挑选 num_tests 更高的强验证样本
    easy_by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in easy_pool:
        easy_by_domain[str(r["extra_info"]["subset"])].append(r)

    dom_keys = sorted(easy_by_domain.keys())
    for dk in dom_keys:
        rng.shuffle(easy_by_domain[dk])
        easy_by_domain[dk].sort(key=lambda x: int(x["extra_info"]["num_tests"]), reverse=True)

    dom_raw = {dk: (len(easy_by_domain[dk]) * easy_needed) / len(easy_pool) for dk in dom_keys}
    dom_int = {dk: min(len(easy_by_domain[dk]), int(math.floor(dom_raw[dk]))) for dk in dom_keys}
    dom_def = easy_needed - sum(dom_int.values())
    for dk in sorted(dom_keys, key=lambda k: (dom_raw[k] - dom_int[k], len(easy_by_domain[k])), reverse=True):
        if dom_def <= 0:
            break
        if dom_int[dk] < len(easy_by_domain[dk]):
            dom_int[dk] += 1
            dom_def -= 1

    train_easy: list[dict[str, Any]] = []
    for dk in dom_keys:
        train_easy.extend(easy_by_domain[dk][: dom_int[dk]])

    train_selected = train_hard + train_med + train_easy
    assert len(train_selected) == train_target, f"train_selected={len(train_selected)} != {train_target}"

    # 固定种子全局均匀洗牌，保证每步 32 题内难度与领域混合均衡
    rng.shuffle(train_selected)
    rng.shuffle(val_selected)

    # 校验 Train / Val / SFT 100% 零重叠
    train_ids = {str(r["id"]) for r in train_selected}
    val_ids = {str(r["id"]) for r in val_selected}
    assert len(train_ids & val_ids) == 0, "Train 与 Val 存在重叠 ID！"
    sft_ids = set(pq.read_table(processed_dir / "sft_10k.parquet", columns=["id"]).column("id").to_pylist())
    sft_val_ids = set(pq.read_table(processed_dir / "sft_val_500.parquet", columns=["id"]).column("id").to_pylist())
    assert len((train_ids | val_ids) & (sft_ids | sft_val_ids)) == 0, "RL 与 SFT 存在重叠 ID！"

    train_out = processed_dir / "rl_train_4k.parquet"
    val_out = processed_dir / "rl_val_500.parquet"
    pq.write_table(pa.Table.from_pylist(train_selected), train_out)
    pq.write_table(pa.Table.from_pylist(val_selected), val_out)

    manifest = {
        "seed": seed,
        "min_tests": min_tests,
        "train_items": [
            {"id": str(r["id"]), "difficulty": r["extra_info"]["difficulty"], "subset": r["extra_info"]["subset"]}
            for r in train_selected
        ],
        "val_items": [
            {"id": str(r["id"]), "difficulty": r["extra_info"]["difficulty"], "subset": r["extra_info"]["subset"]}
            for r in val_selected
        ],
    }
    (processed_dir / "rl_4k_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    summary = {
        "source": "KodCode/KodCode-Light-RL-10K (9-gram decontaminated against 4 benchmarks)",
        "seed": seed,
        "native_decontaminated_total": len(native_rows),
        "dropped_weak_tests_lt_5": dropped_weak,
        "strong_test_pool_ge_5": len(strong_rows),
        "rl_train_4k": {
            "count": len(train_selected),
            "steps_at_bs32": len(train_selected) // 32,
            "epochs": 1.0,
            "min_num_tests": min(int(r["extra_info"]["num_tests"]) for r in train_selected),
            "median_num_tests": sorted(int(r["extra_info"]["num_tests"]) for r in train_selected)[len(train_selected) // 2],
            "difficulty_distribution": dict(Counter(r["extra_info"]["difficulty"] for r in train_selected)),
            "domain_distribution": dict(Counter(r["extra_info"]["subset"] for r in train_selected)),
        },
        "rl_val_500": {
            "count": len(val_selected),
            "difficulty_distribution": dict(Counter(r["extra_info"]["difficulty"] for r in val_selected)),
            "domain_distribution": dict(Counter(r["extra_info"]["subset"] for r in val_selected)),
        },
    }
    (processed_dir / "rl_4k_curation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    proc_dir = PROJECT_ROOT / "artifacts" / "data" / "processed"
    raw_p = PROJECT_ROOT / "artifacts" / "data" / "raw" / "KodCode__KodCode-Light-RL-10K" / "data" / "train-00000-of-00001.parquet"
    summary = curate_rl_4k(proc_dir, raw_p)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
