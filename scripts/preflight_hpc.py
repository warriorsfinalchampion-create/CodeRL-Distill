"""上机前 10 秒全项体检脚本：检查硬件、存储读写、正式 Parquet 数据、沙箱自检与训练/评测依赖。"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from code_rl.config import load_stage_config
from code_rl.hardware import detect_hardware
from code_rl.sandbox.factory import create_sandbox


def run_preflight_checks(
    cfg: dict[str, Any],
    strict_gpu: bool = False,
    override_gpus: int | None = None,
) -> dict[str, Any]:
    """执行全项环境体检并返回结构化报告。"""
    hw = detect_hardware(override_gpus=override_gpus)
    storage_root = Path(cfg["paths"]["storage_root"])
    data_processed_dir = Path(cfg["paths"]["data_dir"]) / "processed"

    hard_failures: list[str] = []
    warnings: list[str] = []

    # 1. 存储读写与剩余空间
    storage_root.mkdir(parents=True, exist_ok=True)
    probe_file = storage_root / ".write_probe"
    try:
        probe_file.write_text("ok", encoding="utf-8")
        probe_file.unlink()
        writable = True
    except Exception as exc:
        writable = False
        hard_failures.append(f"存储目录不可写 ({storage_root}): {exc}")

    free_gb = round(shutil.disk_usage(storage_root).free / (1024**3), 2)
    if free_gb < 20.0:
        warnings.append(f"磁盘剩余空间偏低 ({free_gb} GB < 20 GB)，建议指向高速 SSD")

    # 2. 检查正式 Parquet 数据集与内置评测基准
    expected_counts = {
        "sft_10k.parquet": 10000,
        "sft_val_500.parquet": 500,
        "rl_train_4k.parquet": 4000,
        "rl_val_500.parquet": 500,
    }
    data_status: dict[str, Any] = {}
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError:
        pq = None
        hard_failures.append("缺少 pyarrow，无法校验 Parquet 数据集")

    for fname, exp_rows in expected_counts.items():
        fpath = data_processed_dir / fname
        if not fpath.exists():
            data_status[fname] = {"exists": False, "rows": 0}
            hard_failures.append(f"缺少正式数据集文件: {fpath}")
        elif pq is not None:
            pf = pq.ParquetFile(fpath)
            rows = pf.metadata.num_rows
            data_status[fname] = {"exists": True, "rows": rows, "size_mb": round(fpath.stat().st_size / (1024**2), 2)}
            if rows != exp_rows:
                hard_failures.append(f"数据集行数不符: {fname} 实际={rows}, 预期={exp_rows}")

    # 3. 沙箱自检（pytest_module）
    sbx = create_sandbox(cfg)
    sbx_res = sbx.run_tests(
        "def add(a, b):\n    return a + b\n",
        {"mode": "pytest_module", "test_code": "from solution import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"},
    )
    if not sbx_res.passed:
        hard_failures.append(f"沙箱冒烟自检失败: {sbx_res.error_type} - {sbx_res.first_failure}")

    # 4. 关键包检查
    pkgs = {}
    for mod in ("pyarrow", "huggingface_hub", "torch", "transformers", "peft", "accelerate", "vllm", "verl", "evalplus", "bigcodebench", "lcb_runner"):
        try:
            m = __import__(mod)
            pkgs[mod] = str(getattr(m, "__version__", "installed"))
        except ImportError:
            pkgs[mod] = "missing"

    if strict_gpu:
        if hw.detected_gpus < 1:
            hard_failures.append("--strict-gpu 模式下未检测到 GPU")
        # 原生训练与评测引擎仅强依赖 torch / transformers / peft / vllm / pyarrow；verl 仅在使用 verl 后端时必需
        for req_pkg in ("pyarrow", "torch", "transformers", "peft", "vllm"):
            if pkgs.get(req_pkg) == "missing":
                hard_failures.append(f"--strict-gpu 模式下缺少必需依赖: {req_pkg}")
        if pkgs.get("verl") == "missing":
            warnings.append("未安装 verl（默认使用原生分阶段隔离训练器 backend=native，不受影响）")
    else:
        for opt_pkg in ("torch", "transformers", "vllm", "verl"):
            if pkgs.get(opt_pkg) == "missing":
                warnings.append(f"GPU 训练包 '{opt_pkg}' 当前未安装（在本地无卡环境属于正常现象）")

    ok = len(hard_failures) == 0
    return {
        "ok": ok,
        "strict_gpu": strict_gpu,
        "hardware": hw.to_dict(),
        "storage": {"root": str(storage_root), "writable": writable, "free_gb": free_gb},
        "datasets": data_status,
        "sandbox_smoke_passed": sbx_res.passed,
        "packages": pkgs,
        "hard_failures": hard_failures,
        "warnings": warnings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="HPC 上机前全项体检脚本")
    parser.add_argument("--gpus", type=str, default="auto", help="GPU 数量覆盖: auto | 1 | 4 | 8")
    parser.add_argument("--strict-gpu", action="store_true", help="HPC GPU 节点模式：缺失 GPU 或 verl/vllm 等训练包即报错")
    parser.add_argument("--report-path", type=str, default=None, help="输出体检 JSON 报告路径")
    args = parser.parse_args()

    override = None if args.gpus == "auto" else int(args.gpus)
    hw = detect_hardware(override_gpus=override)
    cfg = load_stage_config("eval", hardware_profile=hw.profile_name)
    report = run_preflight_checks(cfg, strict_gpu=args.strict_gpu, override_gpus=override)

    out_path = Path(args.report_path or (Path(cfg["paths"]["outputs_dir"]) / "preflight_report.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"=== Preflight Check ({'PASS' if report['ok'] else 'FAIL'}) ===")
    print(f"Hardware Profile : {report['hardware']['profile_name']} (detected={report['hardware']['detected_gpus']})")
    print(f"Storage Root     : {report['storage']['root']} (free={report['storage']['free_gb']} GB)")
    print(f"Sandbox Smoke    : {'PASS' if report['sandbox_smoke_passed'] else 'FAIL'}")
    for fname, info in report["datasets"].items():
        print(f"Dataset          : {fname} -> exists={info.get('exists')}, rows={info.get('rows')}")
    for w in report["warnings"]:
        print(f"[WARN] {w}")
    for err in report["hard_failures"]:
        print(f"[FAIL] {err}")
    print(f"Report saved to  : {out_path}")

    if not report["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
