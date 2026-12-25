#!/usr/bin/env bash
set -euo pipefail

# 双卡 / 多卡协同分流调度脚本（与单卡 OPD 作业无冲突并行执行 SDPO + 分支评测 + 汇总报告）
GPUS="${1:-2}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"
STORAGE_ROOT="${CODE_RL_STORAGE_ROOT:-${PROJECT_ROOT}/artifacts}"
HOST_TAG="$(hostname 2>/dev/null || echo job2)"
CACHE_BASE="${STORAGE_ROOT}/cache_${HOST_TAG}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-${STORAGE_ROOT}/hf_cache}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export TMPDIR="${CACHE_BASE}/tmp"
export XDG_CACHE_HOME="${CACHE_BASE}/xdg"
export VLLM_CACHE_ROOT="${CACHE_BASE}/vllm"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_BASE}/inductor"
export TRITON_CACHE_DIR="${CACHE_BASE}/triton"

STATE_DIR="${STORAGE_ROOT}/pipeline_state"
CKPT_DIR="${STORAGE_ROOT}/checkpoints"
mkdir -p "${STATE_DIR}" "${CKPT_DIR}" "${TMPDIR}" "${XDG_CACHE_HOME}" "${VLLM_CACHE_ROOT}" "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"

echo "=== [Dual-GPU Parallel Branch] 启动 (GPUS=${GPUS}, HOST=${HOST_TAG}, STORAGE=${STORAGE_ROOT}) ==="

# 1. 运行 SDPO (125 步双卡数据并行)
if [[ ! -f "${STATE_DIR}/sdpo.done" ]]; then
  echo ">>> [Job2 阶段 1] 双卡并行运行 SDPO (沙箱反馈自蒸馏, GPUS=${GPUS})"
  date +"%Y-%m-%dT%H:%M:%S" > "${STATE_DIR}/sdpo.running"
  python3 scripts/run_rl.py --algo sdpo --gpus "${GPUS}" --init-checkpoint "${CKPT_DIR}/sft_latest.txt"
  date +"%Y-%m-%dT%H:%M:%S" > "${STATE_DIR}/sdpo.done"
  rm -f "${STATE_DIR}/sdpo.running"
else
  echo "[SKIP] sdpo.done 已存在"
fi

# 2. 双卡并行评测已完成的 GRPO 检查点
if [[ ! -f "${STATE_DIR}/eval_grpo.done" ]]; then
  echo ">>> [Job2 阶段 2] 双卡并行评测 GRPO 四基准 (GPUS=${GPUS})"
  python3 scripts/run_eval.py --gpus "${GPUS}" --checkpoint "${CKPT_DIR}/grpo_latest.txt" --label grpo
  date +"%Y-%m-%dT%H:%M:%S" > "${STATE_DIR}/eval_grpo.done"
else
  echo "[SKIP] eval_grpo.done 已存在"
fi

# 3. 双卡并行评测刚完成的 SDPO 检查点
if [[ ! -f "${STATE_DIR}/eval_sdpo.done" ]]; then
  echo ">>> [Job2 阶段 3] 双卡并行评测 SDPO 四基准 (GPUS=${GPUS})"
  python3 scripts/run_eval.py --gpus "${GPUS}" --checkpoint "${CKPT_DIR}/sdpo_latest.txt" --label sdpo
  date +"%Y-%m-%dT%H:%M:%S" > "${STATE_DIR}/eval_sdpo.done"
else
  echo "[SKIP] eval_sdpo.done 已存在"
fi

# 4. 协同等待单卡 OPD 及 eval_opd 完成（若单卡刚跑完 OPD 尚未启动 eval_opd，则由双卡直接抢占加速评测）
echo ">>> [Job2 阶段 4] 检查 OPD 与 eval_opd 完成状态..."
while [[ ! -f "${STATE_DIR}/opd.done" ]]; do
  sleep 20
done

if [[ ! -f "${STATE_DIR}/eval_opd.done" && ! -f "${STATE_DIR}/eval_opd.running" ]]; then
  date +"%Y-%m-%dT%H:%M:%S" > "${STATE_DIR}/eval_opd.running"
  echo ">>> [Job2 阶段 4B] 由双卡接管并行评测 OPD 四基准 (GPUS=${GPUS})"
  python3 scripts/run_eval.py --gpus "${GPUS}" --checkpoint "${CKPT_DIR}/opd_latest.txt" --label opd
  date +"%Y-%m-%dT%H:%M:%S" > "${STATE_DIR}/eval_opd.done"
  rm -f "${STATE_DIR}/eval_opd.running"
else
  while [[ ! -f "${STATE_DIR}/eval_opd.done" ]]; do
    sleep 20
  done
fi

date +"%Y-%m-%dT%H:%M:%S" > "${STATE_DIR}/eval_all.done"

if [[ ! -f "${STATE_DIR}/report.done" ]]; then
  echo ">>> [Job2 阶段 5] 生成最终五模型四基准对比汇总报告"
  python3 scripts/generate_report.py --outputs-dir "${STORAGE_ROOT}/outputs"
  date +"%Y-%m-%dT%H:%M:%S" > "${STATE_DIR}/report.done"
fi

echo "=== [Dual-GPU Parallel Branch] 全部分支训练、评测与报告生成圆满完成 ==="
