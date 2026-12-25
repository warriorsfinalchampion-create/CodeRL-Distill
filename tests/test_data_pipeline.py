"""测试 9-gram 去污染、格式构造以及离线数据清洗管线。"""

from __future__ import annotations

import json
from pathlib import Path

from code_rl.data.build_datasets import generate_smoke_dataset
from code_rl.data.decontamination import NgramDecontaminator


def test_ngram_decontamination_filters_overlap():
    bench = [
        "Given an array of integers nums and an integer target, return indices of the two numbers such that they add up to target."
    ]
    decontam = NgramDecontaminator(bench, ngram_size=9)
    records = [
        {
            "id": "leak_1",
            "prompt": "Problem: Given an array of integers nums and an integer target, return indices of the two numbers such that they add up to target. Solve in O(n).",
        },
        {
            "id": "clean_1",
            "prompt": "Write a function to compute the longest palindromic subsequence of a given ASCII string.",
        },
    ]
    clean, removed = decontam.filter_records(records)
    assert removed == 1
    assert [r["id"] for r in clean] == ["clean_1"]


def test_generate_smoke_dataset_filters_dirty_items(tmp_path: Path):
    summary = generate_smoke_dataset(tmp_path, seed=42)
    assert summary["sft_stats"]["dropped_contaminated"] == 1
    assert summary["sft_stats"]["dropped_few_tests"] == 1
    assert summary["sft_stats"]["dropped_sandbox_failed"] == 1
    assert summary["exported_counts"] == {"sft": 6, "rl_train": 8, "rl_val": 4}

    out_dir = Path(summary["output_dir"])
    assert (out_dir / "sft_10k.jsonl").exists()
    assert (out_dir / "rl_train_8k.jsonl").exists()
    assert (out_dir / "rl_val_2k.jsonl").exists()

    first_rl = json.loads((out_dir / "rl_train_8k.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert first_rl["ability"] == "code"
    assert "ground_truth" in first_rl["reward_model"]
