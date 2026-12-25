"""硬件 GPU 自动探测与 1/4/8 卡弹性 Profile 映射。"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class HardwareInfo:
    """描述当前运行环境的 GPU 数量、型号与自动选中的硬件配置档位。"""

    detected_gpus: int
    effective_gpus: int
    profile_name: str
    gpu_names: list[str]
    gpu_memories_mb: list[int]
    detection_source: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def select_hardware_profile(n_gpus: int) -> str:
    """将可用 GPU 数量映射为标准硬件配置文件名（1x / 4x / 8x A800 80GB）。"""
    if n_gpus >= 8:
        return "8xA800_80G"
    if n_gpus >= 4:
        return "4xA800_80G"
    return "1xA800_80G"


def _parse_cuda_visible_devices() -> list[str] | None:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return None
    stripped = raw.strip()
    if stripped == "" or stripped.lower() in {"none", "-1", "void"}:
        return []
    return [tok.strip() for tok in stripped.split(",") if tok.strip() and tok.strip() != "-1"]


def _query_nvidia_smi() -> tuple[list[str], list[int]]:
    if shutil.which("nvidia-smi") is None:
        return [], []
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return [], []
        names: list[str] = []
        mems: list[int] = []
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                names.append(parts[0])
                try:
                    mems.append(int(float(parts[1])))
                except ValueError:
                    mems.append(0)
        return names, mems
    except Exception:
        return [], []


def detect_hardware(override_gpus: int | None = None) -> HardwareInfo:
    """自动探测可用 GPU；在无 GPU 环境下安全回退至 1xA800_80G 配置（用于本地 dry-run）。"""
    if override_gpus is not None:
        if override_gpus < 1:
            raise ValueError(f"override_gpus 必须 >= 1，当前为 {override_gpus}")
        profile = select_hardware_profile(override_gpus)
        return HardwareInfo(
            detected_gpus=override_gpus,
            effective_gpus=override_gpus,
            profile_name=profile,
            gpu_names=[f"ManualOverride({override_gpus}xGPU)"] * override_gpus,
            gpu_memories_mb=[81920] * override_gpus,
            detection_source="cli_override",
        )

    visible = _parse_cuda_visible_devices()
    smi_names, smi_mems = _query_nvidia_smi()

    if visible is not None:
        n_gpus = len(visible)
        source = "CUDA_VISIBLE_DEVICES"
        names = smi_names[:n_gpus] if len(smi_names) >= n_gpus else [f"GPU-{i}" for i in visible]
        mems = smi_mems[:n_gpus] if len(smi_mems) >= n_gpus else [0] * n_gpus
    elif smi_names:
        n_gpus = len(smi_names)
        source = "nvidia-smi"
        names = smi_names
        mems = smi_mems
    else:
        n_gpus = 0
        source = "cpu_fallback"
        names = []
        mems = []

    profile = select_hardware_profile(n_gpus)
    effective_gpus = n_gpus if n_gpus > 0 else 1
    return HardwareInfo(
        detected_gpus=n_gpus,
        effective_gpus=effective_gpus,
        profile_name=profile,
        gpu_names=names,
        gpu_memories_mb=mems,
        detection_source=source,
    )


def resolve_storage_root(project_root: str | Path) -> Path:
    """解析大文件与产物存储根目录，支持 CODE_RL_STORAGE_ROOT 指向 HPC SSD。"""
    env_root = os.environ.get("CODE_RL_STORAGE_ROOT", "").strip()
    if env_root:
        return Path(env_root)
    return Path(project_root) / "artifacts"
