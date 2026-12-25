"""跨阶段检查点自动发现与纯文本指针交接（兼容 SFT -> GRPO/OPD/SDPO -> Eval）。"""

from __future__ import annotations

import re
from pathlib import Path

_STEP_RE = re.compile(r"(?:global_step_|checkpoint[-_])(\d+)")


def find_latest_checkpoint(checkpoints_dir: str | Path) -> Path | None:
    """在 checkpoints_dir 下查找步数最大（或最新修改）的检查点目录。"""
    root = Path(checkpoints_dir)
    if not root.exists():
        return None
    if (root / "config.json").exists():
        return root

    candidates: list[tuple[int, float, Path]] = []
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        match = _STEP_RE.search(entry.name)
        step = int(match.group(1)) if match else -1
        candidates.append((step, entry.stat().st_mtime, entry))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def publish_latest_pointer(
    stage_name: str,
    ckpt_path: str | Path,
    checkpoints_root: str | Path,
) -> Path:
    """将阶段最新检查点路径写入 <checkpoints_root>/<stage_name>_latest.txt。"""
    root = Path(checkpoints_root)
    root.mkdir(parents=True, exist_ok=True)
    pointer_file = root / f"{stage_name}_latest.txt"
    resolved = str(Path(ckpt_path).resolve())
    pointer_file.write_text(resolved + "\n", encoding="utf-8")
    return pointer_file


def resolve_checkpoint_pointer(path_or_pointer: str) -> str:
    """解析检查点指针文件或直接返回有效模型/路径标识。"""
    raw = (path_or_pointer or "").strip()
    if not raw:
        return raw

    p = Path(raw)
    if p.is_file() and p.suffix == ".txt":
        target = p.read_text(encoding="utf-8").strip()
        return target or raw

    txt_fallback = Path(f"{raw}.txt")
    if not p.exists() and txt_fallback.is_file():
        target = txt_fallback.read_text(encoding="utf-8").strip()
        return target or raw

    return raw
