#!/usr/bin/env bash
set -euo pipefail

# 一键全流程调度脚本（支持 1/4/8 卡自适应 + 指针自动交接 + SSD 路径重定向 + 跨作业断点续跑）
# 用法:
#   bash scripts/run_pipeline.sh                  # 自动探测卡数，按序运行全部未完成阶段
#   bash scripts/run_pipeline.sh --gpus 4         # 强制按 4 卡 Profile 运行
#   bash scripts/run_pipeline.sh --stages preflight,eval_base,sft,eval_sft,grpo,opd,sdpo,eval_all,report
#   bash scripts/run_pipeline.sh --dry-run        # 无 GPU 环境全链路命令行演练

GPUS="auto"
STAGES="preflight,eval_base,data,sft,eval_sft,grpo,opd,sdpo,eval_all,report"
DRY_RUN_FLAG=""
FORCE_RERUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus)
      GPUS="$2"
      shift 2
      ;;
    --stages)
      STAGES="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN_FLAG="--dry-run"
      shift
      ;;
    --force)
      FORCE_RERUN=1
      shift
      ;;
    *)
      echo "未知参数: $1"
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"
STORAGE_ROOT="${CODE_RL_STORAGE_ROOT:-${PROJECT_ROOT}/artifacts}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-${STORAGE_ROOT}/hf_cache}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export TMPDIR="${STORAGE_ROOT}/tmp"
export XDG_CACHE_HOME="${STORAGE_ROOT}/cache"
export VLLM_CACHE_ROOT="${STORAGE_ROOT}/cache/vllm"
export TORCHINDUCTOR_CACHE_DIR="${STORAGE_ROOT}/cache/inductor"
export TRITON_CACHE_DIR="${STORAGE_ROOT}/cache/triton"

STATE_DIR="${STORAGE_ROOT}/pipeline_state"
CKPT_DIR="${STORAGE_ROOT}/checkpoints"
PROC_DATA_DIR="${STORAGE_ROOT}/data/processed"
mkdir -p "${STATE_DIR}" "${CKPT_DIR}" "${HF_HOME}" "${TMPDIR}" "${VLLM_CACHE_ROOT}" "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"

stage_done() {
  local name="$1"
  [[ "${FORCE_RERUN}" -eq 0 && -f "${STATE_DIR}/${name}.done" ]]
}

mark_done() {
  local name="$1"
  if [[ -z "${DRY_RUN_FLAG}" ]]; then
    date +"%Y-%m-%dT%H:%M:%S" > "${STATE_DIR}/${name}.done"
  fi
}

echo "=== Code RL 全流程调度启动 (GPUS=${GPUS}, STORAGE=${STORAGE_ROOT}, DRY_RUN=${DRY_RUN_FLAG:-off}) ==="

IFS=',' read -ra STAGE_LIST <<< "${STAGES}"
for stage in "${STAGE_LIST[@]}"; do
  if stage_done "${stage}"; then
    echo "[SKIP] 阶段 '${stage}' 已完成（如需重跑请加 --force）"
    continue
  fi

  case "${stage}" in
    preflight)
      if [[ -f "${PROC_DATA_DIR}/compact_splits.json" && ! -f "${PROC_DATA_DIR}/sft_10k.parquet" ]]; then
        echo ">>> [阶段 preflight] 检测到紧凑归档 compact_splits.json，自动重建正式 Parquet 数据集"
        python3 scripts/unpack_compact_data.py --processed-dir "${PROC_DATA_DIR}" --remove-compact
      fi
      echo ">>> [阶段 preflight] 执行上机全项体检"
      if [[ -n "${DRY_RUN_FLAG}" ]]; then
        python3 scripts/preflight_hpc.py --gpus "${GPUS}"
      else
        python3 scripts/preflight_hpc.py --gpus "${GPUS}" --strict-gpu
      fi
      mark_done "${stage}"
      ;;
    env_check)
      echo ">>> [阶段 env_check] 检测节点硬件与环境"
      bash scripts/setup_hpc_env.sh --check-only
      mark_done "${stage}"
      ;;
    data)
      if [[ "${FORCE_RERUN}" -eq 0 && -f "${PROC_DATA_DIR}/sft_10k.parquet" && -f "${PROC_DATA_DIR}/rl_train_4k.parquet" && -f "${PROC_DATA_DIR}/rl_val_500.parquet" ]]; then
        echo "[SKIP] 正式 Parquet 数据集已就绪 (${PROC_DATA_DIR})，跳过重复构建"
        mark_done "${stage}"
      else
        echo ">>> [阶段 data] 准备 SFT-10K 与 RL-10K (8K/2K) 共享数据集"
        if [[ -n "${DRY_RUN_FLAG}" ]]; then
          python3 scripts/prepare_data.py --smoke-test
        else
          python3 scripts/prepare_data.py
        fi
        mark_done "${stage}"
      fi
      ;;
    eval_base)
      echo ">>> [阶段 eval_base] 评测 Qwen3-4B-Instruct-2507 零样本基线"
      python3 scripts/run_eval.py --gpus "${GPUS}" --label base ${DRY_RUN_FLAG}
      mark_done "${stage}"
      ;;
    sft)
      echo ">>> [阶段 sft] 运行 SFT 10K CoT 冷启动"
      python3 scripts/run_sft.py --gpus "${GPUS}" ${DRY_RUN_FLAG}
      mark_done "${stage}"
      ;;
    eval_sft)
      echo ">>> [阶段 eval_sft] 评测 SFT 冷启动检查点"
      python3 scripts/run_eval.py --gpus "${GPUS}" --checkpoint "${CKPT_DIR}/sft_latest.txt" --label sft ${DRY_RUN_FLAG}
      mark_done "${stage}"
      ;;
    grpo)
      echo ">>> [阶段 grpo] 运行 GRPO 对照分支"
      python3 scripts/run_rl.py --algo grpo --gpus "${GPUS}" --init-checkpoint "${CKPT_DIR}/sft_latest.txt" ${DRY_RUN_FLAG}
      mark_done "${stage}"
      ;;
    opd)
      echo ">>> [阶段 opd] 运行 OPD (Qwen3-14B 外部教师) 对照分支"
      python3 scripts/run_rl.py --algo opd --gpus "${GPUS}" --init-checkpoint "${CKPT_DIR}/sft_latest.txt" ${DRY_RUN_FLAG}
      mark_done "${stage}"
      ;;
    sdpo)
      echo ">>> [阶段 sdpo] 运行 SDPO (沙箱反馈自蒸馏) 对照分支"
      python3 scripts/run_rl.py --algo sdpo --gpus "${GPUS}" --init-checkpoint "${CKPT_DIR}/sft_latest.txt" ${DRY_RUN_FLAG}
      mark_done "${stage}"
      ;;
    eval_all)
      echo ">>> [阶段 eval_all] 对 GRPO / OPD / SDPO 执行三维防污染基准评测"
      for algo in grpo opd sdpo; do
        python3 scripts/run_eval.py --gpus "${GPUS}" --checkpoint "${CKPT_DIR}/${algo}_latest.txt" --label "${algo}" ${DRY_RUN_FLAG}
      done
      mark_done "${stage}"
      ;;
    report)
      echo ">>> [阶段 report] 生成多算法对比与误差分析报告"
      python3 scripts/generate_report.py --outputs-dir "${STORAGE_ROOT}/outputs"
      mark_done "${stage}"
      ;;
    *)
      echo "[ERROR] 未知阶段名: ${stage}"
      exit 1
      ;;
  esac
done

echo "=== 指定阶段已全部执行完毕 ==="
