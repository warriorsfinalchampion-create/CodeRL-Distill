"""通过 ModelScope 官方公开直链预缓存 Qwen3-4B-Instruct-2507 与 Qwen3-14B 至本地高速 SSD，规避 HuggingFace 出口流量限流。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODELS = (
    ("Qwen/Qwen3-4B-Instruct-2507", "Qwen3-4B-Instruct-2507"),
    ("Qwen/Qwen3-14B", "Qwen3-14B"),
)


def download_model(repo_id: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    api_url = f"https://www.modelscope.cn/api/v1/models/{repo_id}/repo/files"
    req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    files = [f for f in data["Data"]["Files"] if f.get("Type") != "tree"]
    print(f"[ModelScope] {repo_id}: 共 {len(files)} 个文件 -> {out_dir}", flush=True)

    for idx, f_info in enumerate(files, start=1):
        rel_path = str(f_info["Path"])
        exp_size = int(f_info.get("Size", 0))
        dest = out_dir / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)

        if dest.exists() and exp_size > 0 and dest.stat().st_size == exp_size:
            print(f"  [{idx}/{len(files)}] SKIP (已完整): {rel_path} ({exp_size} bytes)", flush=True)
            continue

        dl_url = f"https://www.modelscope.cn/models/{repo_id}/resolve/master/{rel_path}"
        print(f"  [{idx}/{len(files)}] DOWNLOADING: {rel_path} ({exp_size / (1024**2):.2f} MB)...", flush=True)
        cmd = [
            "curl",
            "-fL",
            "--retry",
            "5",
            "--retry-delay",
            "3",
            "-C",
            "-",
            "-o",
            str(dest),
            dl_url,
        ]
        rc = subprocess.run(cmd, check=False).returncode
        if rc != 0 or (exp_size > 0 and dest.stat().st_size != exp_size):
             actual = dest.stat().st_size if dest.exists() else -1
             raise RuntimeError(f"下载校验失败 {rel_path}: rc={rc}, actual={actual}, expected={exp_size}")
        print(f"  [{idx}/{len(files)}] OK: {rel_path}", flush=True)


def bind_local_model_in_configs(project_root: Path, key: str, local_expr: str) -> None:
    base_yaml = project_root / "configs" / "base.yaml"
    txt = base_yaml.read_text(encoding="utf-8")
    if key == "student":
        txt = txt.replace('student: "Qwen/Qwen3-4B-Instruct-2507"', f'student: "{local_expr}"')
        base_yaml.write_text(txt, encoding="utf-8")
    elif key == "teacher":
        txt = txt.replace('teacher: "Qwen/Qwen3-14B"', f'teacher: "{local_expr}"')
        base_yaml.write_text(txt, encoding="utf-8")
        opd_yaml = project_root / "configs" / "opd.yaml"
        opd_txt = opd_yaml.read_text(encoding="utf-8")
        opd_txt = opd_txt.replace('teacher_model: "Qwen/Qwen3-14B"', f'teacher_model: "{local_expr}"')
        opd_yaml.write_text(opd_txt, encoding="utf-8")


def main() -> None:
    storage_root = Path(os.environ.get("CODE_RL_STORAGE_ROOT", str(PROJECT_ROOT / "artifacts")))
    models_root = storage_root / "models"

    s_dir = models_root / "Qwen3-4B-Instruct-2507"
    download_model("Qwen/Qwen3-4B-Instruct-2507", s_dir)
    bind_local_model_in_configs(PROJECT_ROOT, "student", "${CODE_RL_STORAGE_ROOT:-./artifacts}/models/Qwen3-4B-Instruct-2507")
    print("[ModelScope] Student Qwen3-4B-Instruct-2507 下载并校验 100% 完成，已绑定本地 SSD 路径！", flush=True)

    t_dir = models_root / "Qwen3-14B"
    download_model("Qwen/Qwen3-14B", t_dir)
    bind_local_model_in_configs(PROJECT_ROOT, "teacher", "${CODE_RL_STORAGE_ROOT:-./artifacts}/models/Qwen3-14B")
    print("[ModelScope] Teacher Qwen3-14B 下载并校验 100% 完成，已绑定本地 SSD 路径！PREFETCH_ALL_DONE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ModelScope ERROR] {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
