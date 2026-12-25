"""实验可复现性自动留档管理器（自动归档生效配置、环境快照、训练曲线、评测指标与样本级输出）。"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

from code_rl.config import save_yaml
from code_rl.hardware import HardwareInfo, detect_hardware


def generate_experiment_id(outputs_dir: str | Path, date_str: str | None = None) -> str:
    """生成不与已有输出目录冲突的唯一实验 ID（格式 EXP-YYYYMMDD-NNN）。"""
    out_root = Path(outputs_dir)
    day = date_str or datetime.now().strftime("%Y%m%d")
    prefix = f"EXP-{day}-"
    max_seq = 0
    if out_root.exists():
        for entry in out_root.iterdir():
            if entry.is_dir() and entry.name.startswith(prefix):
                suffix = entry.name[len(prefix) :]
                if suffix.isdigit():
                    max_seq = max(max_seq, int(suffix))
    return f"{prefix}{max_seq + 1:03d}"


def collect_git_info(project_root: str | Path) -> dict[str, Any]:
    """安全收集当前仓库 Git Commit、分支、脏状态与 diff 摘要。"""
    root = str(project_root)

    def _run_git(args: list[str]) -> str | None:
        try:
            proc = subprocess.run(
                ["git", "-C", root, *args],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0:
                return proc.stdout.strip()
        except Exception:
            return None
        return None

    commit = _run_git(["rev-parse", "HEAD"])
    branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"])
    status = _run_git(["status", "--porcelain"])
    diff_stat = _run_git(["diff", "--stat"])
    return {
        "git_initialized": commit is not None or status is not None,
        "commit": commit or "UNCOMMITTED_HEAD",
        "branch": branch or "UNKNOWN",
        "dirty": bool(status),
        "status_summary": status.splitlines()[:50] if status else [],
        "diff_stat": diff_stat or "",
    }


def collect_env_info(hw_info: HardwareInfo | None = None) -> dict[str, Any]:
    """收集 Python、OS、GPU 及核心依赖版本信息。"""
    hw = hw_info or detect_hardware()
    pkg_versions: dict[str, str] = {}
    for pkg in ("yaml", "numpy", "requests", "torch", "transformers", "vllm", "peft", "datasets", "verl", "evalplus"):
        try:
            mod = __import__(pkg)
            pkg_versions[pkg] = str(getattr(mod, "__version__", "installed"))
        except ImportError:
            pkg_versions[pkg] = "not_installed"

    torch_cuda: dict[str, Any] = {"available": False}
    if pkg_versions.get("torch") != "not_installed":
        try:
            import torch  # type: ignore

            torch_cuda = {
                "available": bool(torch.cuda.is_available()),
                "cuda_version": getattr(torch.version, "cuda", None),
                "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
            }
        except Exception:
            pass

    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "hardware": hw.to_dict(),
        "torch_cuda": torch_cuda,
        "packages": pkg_versions,
    }


class ExperimentTracker:
    """在独立 EXP-YYYYMMDD-NNN 目录中自动保存实验全生命周期 7 类产物。"""

    def __init__(
        self,
        outputs_dir: str | Path,
        resolved_config: dict[str, Any],
        project_root: str | Path,
        stage: str,
        seed: int = 42,
        dataset_info: dict[str, Any] | None = None,
        model_info: dict[str, Any] | None = None,
        hw_info: HardwareInfo | None = None,
        exp_id: str | None = None,
    ) -> None:
        self.outputs_dir = Path(outputs_dir)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        if exp_id is not None:
            self.exp_id = exp_id
            self.exp_dir = self.outputs_dir / self.exp_id
            self.exp_dir.mkdir(parents=True, exist_ok=False)
        else:
            while True:
                cand_id = generate_experiment_id(self.outputs_dir)
                cand_dir = self.outputs_dir / cand_id
                try:
                    cand_dir.mkdir(parents=True, exist_ok=False)
                    self.exp_id = cand_id
                    self.exp_dir = cand_dir
                    break
                except FileExistsError:
                    time.sleep(0.05)

        self.resolved_config = resolved_config
        self.project_root = Path(project_root)
        self.stage = stage
        self.seed = seed
        self.dataset_info = dataset_info or {}
        self.model_info = model_info or {}
        self.hw_info = hw_info or detect_hardware()

        self._start_time: float = 0.0
        self.meta_path = self.exp_dir / "meta.json"
        self.env_path = self.exp_dir / "env.json"
        self.config_path = self.exp_dir / "resolved_config.yaml"
        self.log_path = self.exp_dir / "run.log"
        self.metrics_path = self.exp_dir / "metrics.json"
        self.predictions_path = self.exp_dir / "predictions.jsonl"
        self.error_path = self.exp_dir / "error.json"
        self._meta: dict[str, Any] = {}

    def __enter__(self) -> "ExperimentTracker":
        self._start_time = time.time()
        save_yaml(self.resolved_config, self.config_path)

        env_info = collect_env_info(self.hw_info)
        with self.env_path.open("w", encoding="utf-8") as f:
            json.dump(env_info, f, ensure_ascii=False, indent=2)

        self._meta = {
            "exp_id": self.exp_id,
            "stage": self.stage,
            "status": "running",
            "seed": self.seed,
            "start_time": datetime.now().isoformat(timespec="seconds"),
            "end_time": None,
            "duration_seconds": None,
            "git": collect_git_info(self.project_root),
            "dataset": self.dataset_info,
            "model": self.model_info,
            "hardware_profile": self.hw_info.profile_name,
        }
        self._flush_meta()
        self.log(f"[{self.exp_id}] 初始化实验目录: {self.exp_dir}")
        self.log(f"[{self.exp_id}] 阶段={self.stage}, 硬件档位={self.hw_info.profile_name}, 种子={self.seed}")
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        elapsed = round(time.time() - self._start_time, 3)
        self._meta["end_time"] = datetime.now().isoformat(timespec="seconds")
        self._meta["duration_seconds"] = elapsed

        if exc_type is not None:
            self._meta["status"] = "failed"
            tb_str = "".join(traceback.format_exception(exc_type, exc_val, exc_tb))
            err_payload = {
                "exp_id": self.exp_id,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "exception_type": exc_type.__name__,
                "message": str(exc_val),
                "traceback": tb_str,
                "exit_code": 1,
            }
            with self.error_path.open("w", encoding="utf-8") as f:
                json.dump(err_payload, f, ensure_ascii=False, indent=2)
            self.log(f"[ERROR] 实验异常中止: {exc_type.__name__}: {exc_val}")
            self._flush_meta()
            return False

        self._meta["status"] = "completed"
        self._flush_meta()
        self.log(f"[{self.exp_id}] 实验正常结束，总耗时 {elapsed}s")
        return False

    def _flush_meta(self) -> None:
        with self.meta_path.open("w", encoding="utf-8") as f:
            json.dump(self._meta, f, ensure_ascii=False, indent=2)

    def log(self, message: str) -> None:
        """追加带时间戳的一行日志到 run.log。"""
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {message}\n"
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line)

    def record_metrics(self, metrics: dict[str, Any]) -> None:
        """保存结构化评估或运行指标到 metrics.json。"""
        with self.metrics_path.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)

    def append_prediction(self, record: dict[str, Any]) -> None:
        """追加一条样本级预测/评测详情到 predictions.jsonl。"""
        with self.predictions_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def write_predictions(self, records: list[dict[str, Any]]) -> None:
        """批量写出样本级预测详情到 predictions.jsonl。"""
        with self.predictions_path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
