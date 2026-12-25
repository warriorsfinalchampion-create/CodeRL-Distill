"""测试 ExperimentTracker 自动生成唯一 ID、保存 7 类产物与异常堆栈捕获。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from code_rl.experiment import ExperimentTracker, generate_experiment_id
from code_rl.hardware import detect_hardware


def test_experiment_id_monotonic_increment(tmp_path: Path):
    id1 = generate_experiment_id(tmp_path, date_str="20261214")
    assert id1 == "EXP-20261214-001"
    (tmp_path / id1).mkdir()
    id2 = generate_experiment_id(tmp_path, date_str="20261214")
    assert id2 == "EXP-20261214-002"


def test_tracker_saves_artifacts_on_success(tmp_path: Path):
    hw = detect_hardware(override_gpus=1)
    cfg = {"seed": 42, "stage": "sft"}
    with ExperimentTracker(
        outputs_dir=tmp_path,
        resolved_config=cfg,
        project_root=Path(__file__).resolve().parents[1],
        stage="sft",
        seed=42,
        dataset_info={"name": "unit_test"},
        model_info={"student": "Qwen/Qwen3-4B-Instruct-2507"},
        hw_info=hw,
    ) as tracker:
        tracker.log("step 1 completed")
        tracker.record_metrics({"loss": 0.42})
        tracker.append_prediction({"id": "t1", "passed": True})

    exp_dir = tmp_path / tracker.exp_id
    assert (exp_dir / "resolved_config.yaml").exists()
    assert (exp_dir / "meta.json").exists()
    assert (exp_dir / "env.json").exists()
    assert (exp_dir / "run.log").exists()
    assert (exp_dir / "metrics.json").exists()
    assert (exp_dir / "predictions.jsonl").exists()
    assert not (exp_dir / "error.json").exists()

    meta = json.loads((exp_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "completed"
    assert meta["seed"] == 42


def test_tracker_records_error_json_on_exception(tmp_path: Path):
    hw = detect_hardware(override_gpus=1)
    with pytest.raises(ValueError, match="boom"):
        with ExperimentTracker(
            outputs_dir=tmp_path,
            resolved_config={"seed": 42},
            project_root=Path(__file__).resolve().parents[1],
            stage="rl_grpo",
            hw_info=hw,
        ) as tracker:
            raise ValueError("boom")

    err = json.loads((tracker.exp_dir / "error.json").read_text(encoding="utf-8"))
    assert err["exception_type"] == "ValueError"
    assert "boom" in err["message"]
    assert "Traceback" in err["traceback"]
    meta = json.loads((tracker.exp_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "failed"
