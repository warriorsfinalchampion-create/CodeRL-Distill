#!/usr/bin/env bash
set -euo pipefail

# HPC 环境只读诊断与依赖安装脚本
# 用法:
#   bash scripts/setup_hpc_env.sh --check-only     # 仅只读诊断硬件/容器/磁盘
#   bash scripts/setup_hpc_env.sh                  # 诊断并安装 Python 依赖

CHECK_ONLY=0
if [[ "${1:-}" == "--check-only" ]]; then
  CHECK_ONLY=1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "=== [1/4] 基础系统与 GPU 探测 ==="
python3 --version
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
else
  echo "[WARN] 未检测到 nvidia-smi（当前可能位于无卡登录环境或 CPU 节点）"
fi

echo "=== [2/4] 容器工具与沙箱权限检测 ==="
for tool in docker singularity apptainer; do
  if command -v "${tool}" >/dev/null 2>&1; then
    echo "${tool}: $(command -v "${tool}")"
  else
    echo "${tool}: not_found"
  fi
done

echo "=== [3/4] 磁盘与高速存储根目录 ==="
df -h "${HOME}"
if [[ -n "${CODE_RL_STORAGE_ROOT:-}" ]]; then
  mkdir -p "${CODE_RL_STORAGE_ROOT}"
  df -h "${CODE_RL_STORAGE_ROOT}"
else
  echo "[INFO] 未设置 CODE_RL_STORAGE_ROOT，将默认使用 ${PROJECT_ROOT}/artifacts"
fi

if [[ "${CHECK_ONLY}" -eq 1 ]]; then
  echo "[OK] 只读诊断完成。"
  exit 0
fi

echo "=== [4/4] 安装项目包与 HPC 依赖 ==="
cd "${PROJECT_ROOT}"
python3 -m pip install --upgrade pip
python3 -m pip install -e ".[dev]"
python3 -m pip install -r requirements-hpc.txt

echo "[INFO] 请按节点 CUDA 环境确认已安装 verl、lasgroup/SDPO 与 LiveCodeBench:"
echo "  pip install git+https://github.com/verl-project/verl.git"
echo "  pip install git+https://github.com/lasgroup/SDPO.git"
echo "  pip install git+https://github.com/LiveCodeBench/LiveCodeBench.git"
echo "[OK] 环境准备脚本执行完毕。"
