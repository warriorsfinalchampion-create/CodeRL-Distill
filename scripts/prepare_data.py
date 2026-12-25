"""阶段零/一数据准备入口：数据清洗、9-gram 去污染、沙箱核验与 SFT/RL 切分导出。"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from code_rl.config import load_stage_config
from code_rl.data.build_datasets import build_datasets, generate_smoke_dataset
from code_rl.experiment import ExperimentTracker
from code_rl.hardware import detect_hardware
from code_rl.rewards.code_extractor import extract_code_and_think
from code_rl.sandbox.factory import create_sandbox


def _load_local_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _ensure_raw_files(raw_dir: Path, mirror: str) -> None:
    """若本地 raw 目录尚缺所需 Parquet 文件，则从 hf-mirror 自动断点续传拉取。"""
    base = mirror.rstrip("/")
    required = [
        (f"{base}/datasets/KodCode/KodCode-V1-SFT-R1/resolve/main/data/train-00000-of-00011.parquet",
         raw_dir / "KodCode__KodCode-V1-SFT-R1/data/train-00000-of-00011.parquet"),
        (f"{base}/datasets/KodCode/KodCode-V1-SFT-R1/resolve/main/data/train-00001-of-00011.parquet",
         raw_dir / "KodCode__KodCode-V1-SFT-R1/data/train-00001-of-00011.parquet"),
        (f"{base}/datasets/KodCode/KodCode-Light-RL-10K/resolve/main/data/train-00000-of-00001.parquet",
         raw_dir / "KodCode__KodCode-Light-RL-10K/data/train-00000-of-00001.parquet"),
        (f"{base}/datasets/evalplus/humanevalplus/resolve/main/data/test-00000-of-00001-5973903632b82d40.parquet",
         raw_dir / "evalplus__humanevalplus/data/test-00000.parquet"),
        (f"{base}/datasets/evalplus/mbppplus/resolve/main/data/test-00000-of-00001-d5781c9c51e02795.parquet",
         raw_dir / "evalplus__mbppplus/data/test-00000.parquet"),
        (f"{base}/datasets/bigcode/bigcodebench/resolve/main/data/v0.1.4-00000-of-00001.parquet",
         raw_dir / "bigcode__bigcodebench/data/v0.1.4.parquet"),
        (f"{base}/datasets/livecodebench/test_generation/resolve/main/test.parquet",
         raw_dir / "livecodebench/lcb_test_gen.parquet"),
    ]
    for url, dst in required:
        if dst.exists() and dst.stat().st_size > 1024:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {dst.name} from {mirror}...", flush=True)
        proc = subprocess.run(
            ["curl.exe" if sys.platform == "win32" else "curl", "-L", "--retry", "5", "--retry-delay", "2", "-C", "-", "-sS", "-o", str(dst), url],
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"下载失败: {url} (rc={proc.returncode})")


def _parse_kodcode_rows(parquet_paths: list[Path], source_label: str) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq  # type: ignore

    cols = ["question_id", "question", "solution", "r1_solution", "r1_correctness", "test", "conversations"]
    items: list[dict[str, Any]] = []
    for p in parquet_paths:
        if not p.exists():
            continue
        tbl = pq.read_table(p, columns=cols)
        for row in tbl.to_pylist():
            if str(row.get("r1_correctness", "")).lower() != "true":
                continue
            convs = row.get("conversations") or []
            assistant_raw = ""
            if isinstance(convs, list) and len(convs) >= 2 and isinstance(convs[1], dict):
                assistant_raw = str(convs[1].get("value", ""))

            extracted = extract_code_and_think(assistant_raw)
            cot_text = extracted.think_text
            # 优先使用已验证正确的 r1_solution 或提取到的代码块，否则回退至参考解 solution
            code = str(row.get("r1_solution") or extracted.code or row.get("solution") or "").strip()
            test_code = str(row.get("test") or "").strip()
            if not cot_text or not code or not test_code:
                continue

            items.append(
                {
                    "id": str(row.get("question_id", "")),
                    "source": source_label,
                    "prompt": str(row.get("question") or "").strip(),
                    "cot": cot_text,
                    "solution": code,
                    "test_spec": {"mode": "pytest_module", "test_code": test_code},
                }
            )
    return items


def _load_benchmark_prompts(raw_dir: Path) -> list[str]:
    import pyarrow.parquet as pq  # type: ignore

    prompts: list[str] = []
    for rel, col_names in (
        ("evalplus__humanevalplus/data/test-00000.parquet", ("prompt",)),
        ("evalplus__mbppplus/data/test-00000.parquet", ("prompt",)),
        ("bigcode__bigcodebench/data/v0.1.4.parquet", ("complete_prompt", "instruct_prompt")),
        ("livecodebench/lcb_test_gen.parquet", ("question_content",)),
        ("livecodebench/data/test-00000-of-00003.parquet", ("question",)),
    ):
        p = raw_dir / rel
        if not p.exists():
            continue
        tbl = pq.read_table(p)
        for col in col_names:
            if col in tbl.column_names:
                for val in tbl[col].to_pylist():
                    if val:
                        prompts.append(str(val))
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser(description="准备 SFT-10K 与 RL-10K (8K/2K) 共享数据集")
    parser.add_argument("--smoke-test", action="store_true", help="离线生成迷你自验证集并跑通清洗管线")
    parser.add_argument("--verify-all-in-sandbox", action="store_true", help="强制对全部样本执行沙箱真跑（Linux HPC 推荐）")
    parser.add_argument("--hf-mirror", type=str, default="https://hf-mirror.com", help="HuggingFace 镜像地址")
    parser.add_argument("--sft-jsonl", type=str, default=None, help="可选：本地原始 SFT JSONL 路径")
    parser.add_argument("--rl-jsonl", type=str, default=None, help="可选：本地原始 RL JSONL 路径")
    parser.add_argument("--data-dir", type=str, default=None, help="覆盖数据输出目录")
    parser.add_argument("--output-dir", type=str, default=None, help="覆盖实验追踪目录")
    parser.add_argument("overrides", nargs="*", help="点分配置覆写项，如 data.splits.sft_target_size=10000")
    args = parser.parse_args()

    hw_info = detect_hardware()
    extra = [{"data": {"filtering": {"verify_all_in_sandbox": True}}}] if args.verify_all_in_sandbox else []
    cfg = load_stage_config("data", hardware_profile=hw_info.profile_name, overrides=args.overrides, extra_dicts=extra)
    data_dir = Path(args.data_dir or cfg["paths"]["data_dir"])
    outputs_dir = Path(args.output_dir or cfg["paths"]["outputs_dir"])

    with ExperimentTracker(
        outputs_dir=outputs_dir,
        resolved_config=cfg,
        project_root=PROJECT_ROOT,
        stage="data_preparation",
        seed=int(cfg.get("seed", 42)),
        dataset_info={"mode": "smoke_test" if args.smoke_test else "kodcode_route_a"},
        hw_info=hw_info,
    ) as tracker:
        if args.smoke_test:
            tracker.log("运行离线 --smoke-test 数据清洗与去污染演练...")
            summary = generate_smoke_dataset(data_dir, seed=int(cfg.get("seed", 42)))
        elif args.sft_jsonl and args.rl_jsonl:
            tracker.log(f"从本地 JSONL 加载数据: {args.sft_jsonl} / {args.rl_jsonl}")
            sft_raw = _load_local_jsonl(Path(args.sft_jsonl))
            rl_raw = _load_local_jsonl(Path(args.rl_jsonl))
            sandbox = create_sandbox(cfg)
            summary = build_datasets(sft_raw=sft_raw, rl_raw=rl_raw, output_dir=data_dir, cfg=cfg, sandbox=sandbox)
        else:
            raw_dir = data_dir / "raw"
            _ensure_raw_files(raw_dir, mirror=args.hf_mirror)
            tracker.log("读取本地缓存 KodCode Parquet 分片与四基准去污染题库...")

            sft_shards = [
                raw_dir / "KodCode__KodCode-V1-SFT-R1" / s for s in cfg["data"]["sources"]["sft_pool"][0]["shards"]
            ]
            rl_shards = [
                raw_dir / "KodCode__KodCode-Light-RL-10K" / s for s in cfg["data"]["sources"]["rl_pool"][0]["shards"]
            ]
            sft_raw = _parse_kodcode_rows(sft_shards, source_label="KodCode-V1-SFT-R1")
            rl_raw = _parse_kodcode_rows(rl_shards, source_label="KodCode-Light-RL-10K")
            bench_prompts = _load_benchmark_prompts(raw_dir)
            tracker.log(f"加载完成: sft_raw={len(sft_raw)}, rl_raw={len(rl_raw)}, benchmark_prompts={len(bench_prompts)}")

            sandbox = create_sandbox(cfg)
            summary = build_datasets(
                sft_raw=sft_raw,
                rl_raw=rl_raw,
                output_dir=data_dir,
                benchmark_prompts=bench_prompts,
                cfg=cfg,
                sandbox=sandbox,
            )

        tracker.record_metrics(summary)
        tracker.log(f"数据准备完成: {json.dumps(summary['exported_counts'], ensure_ascii=False)}")
        print(f"[{tracker.exp_id}] 数据构建完成 -> {summary['output_dir']}")


if __name__ == "__main__":
    main()
