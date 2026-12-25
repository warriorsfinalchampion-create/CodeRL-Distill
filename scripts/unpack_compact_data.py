"""从紧凑去重归档 compact_splits.json 重建完整 Schema 的正式 Parquet 训练与验证数据集。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from code_rl.data.formatters import build_chat_messages


def reconstruct_parquets_from_compact(processed_dir: Path, remove_compact: bool = False) -> dict[str, int]:
    """读取 processed_dir/compact_splits.json 并写出四份标准 Parquet 文件。"""
    import pyarrow as pa  # type: ignore
    import pyarrow.parquet as pq  # type: ignore

    compact_path = processed_dir / "compact_splits.json"
    if not compact_path.is_file():
        raise FileNotFoundError(f"未找到紧凑数据文件: {compact_path}")

    payload = json.loads(compact_path.read_text(encoding="utf-8"))
    counts: dict[str, int] = {}

    for split_name, rows in payload.get("sft", {}).items():
        full_rows: list[dict[str, Any]] = []
        for r in rows:
            prompt = str(r["prompt"])
            resp = str(r["response"])
            full_rows.append(
                {
                    "id": r["id"],
                    "source": r["source"],
                    "prompt": prompt,
                    "messages": [*build_chat_messages(prompt), {"role": "assistant", "content": resp}],
                    "response": resp,
                    "test_spec": r.get("test_spec") or None,
                }
            )
        out_p = processed_dir / f"{split_name}.parquet"
        pq.write_table(pa.Table.from_pylist(full_rows), out_p)
        counts[f"{split_name}.parquet"] = len(full_rows)

    for split_name, rows in payload.get("rl", {}).items():
        full_rows = []
        for r in rows:
            raw_p = str(r["raw_prompt"])
            pid = str(r["id"])
            src = str(r["data_source"])
            full_rows.append(
                {
                    "id": pid,
                    "data_source": src,
                    "ability": "code",
                    "prompt": build_chat_messages(raw_p),
                    "raw_prompt": raw_p,
                    "reward_model": {
                        "style": "rule",
                        "ground_truth": str(r["ground_truth"]),
                    },
                    "extra_info": {
                        "problem_id": pid,
                        "source": src,
                        "reference_solution": str(r.get("reference_solution", "")),
                        "reference_cot": "",
                        "num_tests": int(r.get("num_tests", 2)),
                    },
                }
            )
        out_p = processed_dir / f"{split_name}.parquet"
        pq.write_table(pa.Table.from_pylist(full_rows), out_p)
        counts[f"{split_name}.parquet"] = len(full_rows)

    if remove_compact:
        compact_path.unlink(missing_ok=True)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="从紧凑 JSON 重建正式 Parquet 数据集")
    parser.add_argument(
        "--processed-dir",
        type=str,
        default=str(PROJECT_ROOT / "artifacts" / "data" / "processed"),
        help="processed 目录路径",
    )
    parser.add_argument("--remove-compact", action="store_true", help="重建成功后删除 compact_splits.json 释放空间")
    args = parser.parse_args()

    counts = reconstruct_parquets_from_compact(Path(args.processed_dir), remove_compact=args.remove_compact)
    for fname, cnt in counts.items():
        print(f"Reconstructed {fname}: {cnt} rows")


if __name__ == "__main__":
    main()
