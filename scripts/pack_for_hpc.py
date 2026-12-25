"""将项目纯净代码与已验证正式数据集打包为可直接上传 HPC 的单一 tar.gz 压缩包。"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INCLUDE_ROOT_FILES = (
    ".gitignore",
    "LICENSE",
    "README.md",
    "pyproject.toml",
    "requirements-hpc.txt",
)

INCLUDE_DIRS = ("configs", "docs", "scripts", "src", "tests")

INCLUDE_PROCESSED_FILES = (
    "sft_10k.parquet",
    "sft_val_500.parquet",
    "rl_train_4k.parquet",
    "rl_val_500.parquet",
    "dataset_summary.json",
    "rl_4k_curation_summary.json",
)

INCLUDE_BENCHMARK_FILES = (
    "humaneval_plus.parquet",
    "mbpp_plus.parquet",
    "bigcodebench_v014.parquet",
    "livecodebench_v5.parquet",
)

EXCLUDED_NAMES = {"__pycache__", ".pytest_cache", ".git", ".venv", "venv"}


def _should_skip(path: Path) -> bool:
    for part in path.parts:
        if part in EXCLUDED_NAMES:
            return True
    if path.suffix in {".pyc", ".pyo", ".key", ".pem"}:
        return True
    if path.name.startswith(".env"):
        return True
    return False


def _build_compact_splits_bytes(proc_dir: Path) -> bytes:
    """提取去重后的最小无损字段（消除 messages/prompt/response 重复存储与 Snappy 二次压缩膨胀）。"""
    import pyarrow.parquet as pq  # type: ignore

    payload: dict[str, dict[str, list[dict[str, object]]]] = {"sft": {}, "rl": {}}
    for name in ("sft_10k", "sft_val_500"):
        rows = pq.read_table(proc_dir / f"{name}.parquet").to_pylist()
        payload["sft"][name] = [
            {"id": r["id"], "source": r["source"], "prompt": r["prompt"], "response": r["response"]}
            for r in rows
        ]
    for name in ("rl_train_4k", "rl_val_500"):
        rows = pq.read_table(proc_dir / f"{name}.parquet").to_pylist()
        payload["rl"][name] = [
            {
                "id": r["id"],
                "data_source": r["data_source"],
                "raw_prompt": r["raw_prompt"],
                "ground_truth": r["reward_model"]["ground_truth"],
                "reference_solution": r["extra_info"].get("reference_solution", ""),
                "num_tests": r["extra_info"].get("num_tests", 5),
                "difficulty": r["extra_info"].get("difficulty", "easy"),
                "subset": r["extra_info"].get("subset", "Unknown"),
            }
            for r in rows
        ]
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def build_hpc_bundle(project_root: Path, output_tar: Path, compact: bool = False) -> dict[str, object]:
    """构建发布包并返回统计及 SHA256 校验值。compact=True 时输出 <50MB 的单文件 tar.xz 归档。"""
    output_tar.parent.mkdir(parents=True, exist_ok=True)
    added_files: list[str] = []
    tar_mode = "w:xz" if (compact or output_tar.name.endswith(".xz")) else "w:gz"

    with tarfile.open(output_tar, tar_mode) as tf:
        for fn in INCLUDE_ROOT_FILES:
            src = project_root / fn
            if src.is_file():
                tf.add(src, arcname=fn)
                added_files.append(fn)

        for dname in INCLUDE_DIRS:
            dpath = project_root / dname
            if not dpath.exists():
                continue
            for f in sorted(dpath.rglob("*")):
                if f.is_file() and not _should_skip(f):
                    rel = f.relative_to(project_root).as_posix()
                    tf.add(f, arcname=rel)
                    added_files.append(rel)

        proc_dir = project_root / "artifacts" / "data" / "processed"
        if compact:
            summary_src = proc_dir / "dataset_summary.json"
            if summary_src.is_file():
                tf.add(summary_src, arcname="artifacts/data/processed/dataset_summary.json")
                added_files.append("artifacts/data/processed/dataset_summary.json")
            raw_json = _build_compact_splits_bytes(proc_dir)
            ti = tarfile.TarInfo(name="artifacts/data/processed/compact_splits.json")
            ti.size = len(raw_json)
            tf.addfile(ti, io.BytesIO(raw_json))
            added_files.append("artifacts/data/processed/compact_splits.json")
        else:
            for fn in INCLUDE_PROCESSED_FILES:
                src = proc_dir / fn
                if not src.is_file():
                    raise FileNotFoundError(f"缺少必选正式数据集文件: {src}")
                arc = f"artifacts/data/processed/{fn}"
                tf.add(src, arcname=arc)
                added_files.append(arc)

        bench_dir = project_root / "artifacts" / "data" / "benchmarks"
        for fn in INCLUDE_BENCHMARK_FILES:
            src = bench_dir / fn
            if not src.is_file():
                raise FileNotFoundError(f"缺少必选内置评测基准文件: {src}")
            arc = f"artifacts/data/benchmarks/{fn}"
            tf.add(src, arcname=arc)
            added_files.append(arc)

    sha256 = hashlib.sha256(output_tar.read_bytes()).hexdigest()
    sha_file = output_tar.with_suffix("").with_suffix(".sha256")
    sha_file.write_text(f"{sha256}  {output_tar.name}\n", encoding="utf-8")

    return {
        "bundle_path": str(output_tar),
        "sha256_path": str(sha_file),
        "sha256": sha256,
        "file_count": len(added_files),
        "size_mb": round(output_tar.stat().st_size / (1024 * 1024), 2),
        "files": added_files,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="打包干净代码与正式数据集用于上传 HPC")
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROJECT_ROOT / "artifacts" / "code_rl_hpc_bundle.tar.gz"),
        help="输出 tar.gz 路径",
    )
    parser.add_argument("--compact", action="store_true", help="输出去重高压缩单文件 tar.xz（体积 < 50MB，适配 Web 门户单文件上传）")
    args = parser.parse_args()

    out_p = Path(args.output)
    if args.compact and out_p.name == "code_rl_hpc_bundle.tar.gz":
        out_p = out_p.with_name("code_rl_hpc_compact.tar.xz")

    info = build_hpc_bundle(PROJECT_ROOT, out_p, compact=args.compact)
    print(f"打包完成: {info['bundle_path']}")
    print(f"文件总数: {info['file_count']} | 压缩包体积: {info['size_mb']} MB")
    print(f"SHA256  : {info['sha256']}")


if __name__ == "__main__":
    main()
