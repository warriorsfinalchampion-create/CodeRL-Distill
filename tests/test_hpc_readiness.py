"""测试检查点指针、上机体检脚本与汇总报告生成。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from code_rl.training.checkpoint_utils import (
    find_latest_checkpoint,
    publish_latest_pointer,
    resolve_checkpoint_pointer,
)
from scripts.generate_report import generate_summary_report
from scripts.preflight_hpc import run_preflight_checks


def test_checkpoint_pointer_lifecycle(tmp_path: Path):
    ckpt_root = tmp_path / "exp_ckpts"
    (ckpt_root / "global_step_50").mkdir(parents=True)
    (ckpt_root / "global_step_150").mkdir(parents=True)

    latest = find_latest_checkpoint(ckpt_root)
    assert latest is not None
    assert latest.name == "global_step_150"

    ptr = publish_latest_pointer("sft", latest, tmp_path / "pointers")
    resolved = resolve_checkpoint_pointer(str(ptr))
    assert Path(resolved) == latest.resolve()
    # 测试无后缀目录传参回退读取 .txt 指针
    resolved_no_ext = resolve_checkpoint_pointer(str(tmp_path / "pointers" / "sft_latest"))
    assert Path(resolved_no_ext) == latest.resolve()
    # 测试远程 HF 模型名原样透传
    assert resolve_checkpoint_pointer("Qwen/Qwen3-4B-Instruct-2507") == "Qwen/Qwen3-4B-Instruct-2507"


def test_generate_summary_report(tmp_path: Path):
    exp1 = tmp_path / "EXP-20261214-001"
    exp1.mkdir()
    (exp1 / "meta.json").write_text(
        json.dumps({"stage": "evaluation", "status": "completed", "hardware_profile": "4xA800_80G", "duration_seconds": 12.5}),
        encoding="utf-8",
    )
    (exp1 / "metrics.json").write_text(
        json.dumps(
            {
                "label": "grpo",
                "pass_at_k": {"pass@1": 0.42, "pass@8": 0.65},
                "avg_response_chars": 1800,
                "truncation_rate": 0.02,
                "error_breakdown": {"NONE": 42, "ASSERTION": 58},
            }
        ),
        encoding="utf-8",
    )
    (exp1 / "predictions.jsonl").write_text(
        json.dumps({"task_id": "t_1", "passed": False, "error_type": "ASSERTION", "first_failure": "assert 1 == 2"}) + "\n",
        encoding="utf-8",
    )

    summary_json, summary_md = generate_summary_report(tmp_path)
    assert summary_json["total_experiments"] == 1
    assert len(summary_json["evaluations"]) == 1
    assert "grpo" in summary_md
    assert "t_1" in summary_md


def test_preflight_checks_detects_missing_dataset(tmp_path: Path):
    cfg = {
        "paths": {"storage_root": str(tmp_path), "data_dir": str(tmp_path / "data")},
        "sandbox": {"backend": "local_subprocess", "timeout_seconds": 3.0, "memory_limit_mb": 512, "enable_ast_guard": True},
    }
    report = run_preflight_checks(cfg, strict_gpu=False, override_gpus=1)
    assert report["ok"] is False
    assert report["sandbox_smoke_passed"] is True
    assert any("sft_10k.parquet" in err for err in report["hard_failures"])
