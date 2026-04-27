#!/usr/bin/env bash
set -euo pipefail

# Launch paired TSBM/GSBM sweeps for the artificial gaussian_generalized_kl setting.
#
# Current default is a visually valid KL probe close to the attr=5 classic
# runs. Very low attr / large kernel_std can make TSBM look better in scalar
# cost while the VI bridge no longer reaches target snapshots. This sweep keeps
# attr fixed near the meaningful target-following regime, varies entropy and
# kernel_std conservatively, and can run TSBM with a GSBM warmstart.
#
# Examples:
#   scripts/launch_gaussian_kl_sweep.sh
#   GPUS=0,1,2 JOBS_PER_GPU=2 KERNEL_STDS=0.5,0.7 ENTS=0,0.05,0.1 TSBM_WARMSTARTS=0,500 ./scripts/launch_gaussian_kl_sweep.sh
#   DRY_RUN=1 ATTRS=5 KERNEL_STDS=0.7 ENTS=0 TSBM_WARMSTARTS=500 ./scripts/launch_gaussian_kl_sweep.sh
#   DIM=50 ATTRS=5 KERNEL_STDS=0.7 ENTS=0 NUM_S_PER_T_VALUES=16 TSBM_WARMSTARTS=500 ./scripts/launch_gaussian_kl_sweep.sh
#   METHODS=tsbm ATTRS=5 KERNEL_STDS=0.7 ENTS=0 TSBM_WARMSTARTS=500 TSBM_FINETUNE_EPOCHS=0,50,100,250,500 ./scripts/launch_gaussian_kl_sweep.sh
#
# Note: with the current trainer, GSBM warmstart for TSBM is only shape-safe
# with num_s_per_t=1. Warmstarted TSBM commands therefore use
# TSBM_WARMSTART_NUM_S_PER_T, default 1, while non-warmstarted TSBM and GSBM
# use NUM_S_PER_T_VALUES.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

SETTING="${SETTING:-gaussian_generalized_kl}"
DIM="${DIM:-2}"
OUT_ROOT="${OUT_ROOT:-experiments/gaussian_generalized_kl/sweep_dim${DIM}_attr5_warmstart_probe}"

GPUS="${GPUS:-0,1,2}"
JOBS_PER_GPU="${JOBS_PER_GPU:-1}"

METHODS="${METHODS:-tsbm,gsbm}"
ATTRS="${ATTRS:-5}"
KERNEL_STDS="${KERNEL_STDS:-0.5,0.7}"
ENTS="${ENTS:-0,0.05,0.1}"
NUM_S_PER_T_VALUES="${NUM_S_PER_T_VALUES:-16}"
TSBM_WARMSTARTS="${TSBM_WARMSTARTS:-0,500}"
TSBM_WARMSTART_NUM_S_PER_T="${TSBM_WARMSTART_NUM_S_PER_T:-1}"
TSBM_FINETUNE_EPOCHS="${TSBM_FINETUNE_EPOCHS:-}"

NUM_EPOCHS="${NUM_EPOCHS:-2500}"
BIDIR="${BIDIR:-null}"
EXTRA_OVERRIDES="${EXTRA_OVERRIDES:-kl_div.include_constants=False spline.nitr_first_it=1500 spline.nitr=500}"

DRY_RUN="${DRY_RUN:-0}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

IFS=',' read -r -a GPU_LIST <<< "$GPUS"
IFS=',' read -r -a METHOD_LIST <<< "$METHODS"
IFS=',' read -r -a ATTR_LIST <<< "$ATTRS"
IFS=',' read -r -a KERNEL_STD_LIST <<< "$KERNEL_STDS"
IFS=',' read -r -a ENT_LIST <<< "$ENTS"
IFS=',' read -r -a NUM_S_PER_T_LIST <<< "$NUM_S_PER_T_VALUES"
IFS=',' read -r -a TSBM_WARMSTART_LIST <<< "$TSBM_WARMSTARTS"
if [[ -n "$TSBM_FINETUNE_EPOCHS" ]]; then
  IFS=',' read -r -a TSBM_FINETUNE_EPOCH_LIST <<< "$TSBM_FINETUNE_EPOCHS"
else
  TSBM_FINETUNE_EPOCH_LIST=("")
fi

if [[ "${#GPU_LIST[@]}" -eq 0 ]]; then
  echo "No GPUs configured. Set GPUS=0,1,2 or similar." >&2
  exit 1
fi

if [[ "$JOBS_PER_GPU" -lt 1 ]]; then
  echo "JOBS_PER_GPU must be >= 1." >&2
  exit 1
fi

MAX_JOBS=$(( ${#GPU_LIST[@]} * JOBS_PER_GPU ))
RUN_ID="$(date +%Y%m%d_%H%M%S)"
MASTER_LOG_DIR="${OUT_ROOT}/_launcher_logs/${RUN_ID}"
mkdir -p "$MASTER_LOG_DIR"

pids=()
gpu_cursor=0
status=0
DIM_OVERRIDES=()

compact_float() {
  local value="$1"
  value="${value//./p}"
  value="${value//-/_}"
  echo "$value"
}

repeat_list() {
  local value="$1"
  local count="$2"
  local out=""
  local i
  for ((i = 0; i < count; i++)); do
    if [[ "$i" -gt 0 ]]; then
      out+=","
    fi
    out+="${value}"
  done
  echo "[${out}]"
}

alternating_list() {
  local first="$1"
  local second="$2"
  local count="$3"
  local out=""
  local i value
  for ((i = 0; i < count; i++)); do
    if [[ "$i" -gt 0 ]]; then
      out+=","
    fi
    if (( i % 2 == 0 )); then
      value="$first"
    else
      value="$second"
    fi
    out+="${value}"
  done
  echo "[${out}]"
}

build_dim_overrides() {
  DIM_OVERRIDES=("dim=${DIM}")

  if [[ "$DIM" == "2" ]]; then
    return
  fi

  local mu_0 mu_1 gmm_center_a gmm_center_b gaussian_center
  mu_0="$(repeat_list "-11." "$DIM")"
  mu_1="$(repeat_list "11." "$DIM")"
  gmm_center_a="$(alternating_list "-6." "7." "$DIM")"
  gmm_center_b="$(alternating_list "-4." "5." "$DIM")"
  gaussian_center="$(alternating_list "8." "1." "$DIM")"

  DIM_OVERRIDES+=(
    "dataset.mu_0=${mu_0}"
    "dataset.mu_1=${mu_1}"
    "quad_cost.y_cfg.y_centers=[[${gmm_center_a},${gmm_center_b}],${gaussian_center}]"
    "plot.projection=first2"
    "plot.lim_x_down=-90"
    "plot.lim_x_up=90"
    "plot.lim_y_down=-20"
    "plot.lim_y_up=20"
  )
}

running_jobs() {
  jobs -pr | wc -l
}

wait_for_slot() {
  while [[ "$(running_jobs)" -ge "$MAX_JOBS" ]]; do
    echo "waiting for a free slot ($(running_jobs)/${MAX_JOBS} jobs running)..."
    if ! wait -n; then
      status=1
    fi
  done
}

launch_one() {
  local method="$1"
  local attr="$2"
  local kernel_std="$3"
  local ent="$4"
  local num_s_per_t="$5"
  local warmstart="$6"
  local finetune_epochs="${7:-}"
  local effective_num_s_per_t="$num_s_per_t"
  local total_epochs="$NUM_EPOCHS"

  if [[ "$method" == "tsbm" && "$warmstart" != "0" ]]; then
    effective_num_s_per_t="$TSBM_WARMSTART_NUM_S_PER_T"
  fi

  if [[ "$method" == "tsbm" && "$warmstart" != "0" && -n "$finetune_epochs" ]]; then
    total_epochs=$(( warmstart + finetune_epochs ))
  fi

  local gpu="${GPU_LIST[$gpu_cursor]}"
  gpu_cursor=$(( (gpu_cursor + 1) % ${#GPU_LIST[@]} ))

  local attr_tag kernel_tag ent_tag ns_tag warm_tag finetune_tag out_dir log_file
  local dim_tag
  attr_tag="$(compact_float "$attr")"
  kernel_tag="$(compact_float "$kernel_std")"
  ent_tag="$(compact_float "$ent")"
  ns_tag="$(compact_float "$effective_num_s_per_t")"
  warm_tag="$(compact_float "$warmstart")"
  finetune_tag="$(compact_float "$finetune_epochs")"
  dim_tag="$(compact_float "$DIM")"

  if [[ "$method" == "tsbm" ]]; then
    out_dir="${OUT_ROOT}/${method}_dim${dim_tag}_attr${attr_tag}_ks${kernel_tag}_ent${ent_tag}_ns${ns_tag}_warm${warm_tag}"
    log_file="${MASTER_LOG_DIR}/${method}_dim${dim_tag}_attr${attr_tag}_ks${kernel_tag}_ent${ent_tag}_ns${ns_tag}_warm${warm_tag}.log"
    if [[ -n "$finetune_epochs" ]]; then
      out_dir="${out_dir}_ft${finetune_tag}"
      log_file="${MASTER_LOG_DIR}/${method}_dim${dim_tag}_attr${attr_tag}_ks${kernel_tag}_ent${ent_tag}_ns${ns_tag}_warm${warm_tag}_ft${finetune_tag}.log"
    fi
  else
    out_dir="${OUT_ROOT}/${method}_dim${dim_tag}_attr${attr_tag}_ks${kernel_tag}_ent${ent_tag}_ns${ns_tag}"
    log_file="${MASTER_LOG_DIR}/${method}_dim${dim_tag}_attr${attr_tag}_ks${kernel_tag}_ent${ent_tag}_ns${ns_tag}.log"
  fi

  if [[ "$SKIP_EXISTING" == "1" && -f "${out_dir}/test_logs/version_0/metrics.csv" ]]; then
    echo "skip existing: ${out_dir}"
    return
  fi

  local vi_loss use_cv
  if [[ "$method" == "tsbm" ]]; then
    vi_loss="ours"
    use_cv="True"
  elif [[ "$method" == "gsbm" ]]; then
    vi_loss="gsbm"
    use_cv="False"
  else
    echo "Unknown method: ${method}" >&2
    exit 1
  fi

  local -a cmd=(
    python main.py
    "setting=${SETTING}"
    "spline.vi_loss=${vi_loss}"
    "use_control_variate=${use_cv}"
    "bidir=${BIDIR}"
    "kl_div.attr=${attr}"
    "kl_div.kernel_std=${kernel_std}"
    "kl_div.ent=${ent}"
    "num_s_per_t=${effective_num_s_per_t}"
    "num_epochs_gsbm_pretraining=${warmstart}"
    "num_epochs=${total_epochs}"
    "hydra.run.dir=${out_dir}"
  )
  cmd+=("${DIM_OVERRIDES[@]}")

  if [[ -n "$EXTRA_OVERRIDES" ]]; then
    # shellcheck disable=SC2206
    local -a extra=( $EXTRA_OVERRIDES )
    cmd+=("${extra[@]}")
  fi

  if [[ "$DRY_RUN" == "1" ]]; then
    echo "gpu ${gpu}: ${cmd[*]}"
    return
  fi

  wait_for_slot
  echo "launch gpu ${gpu}: ${cmd[*]}"
  (
    export CUDA_VISIBLE_DEVICES="$gpu"
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
    echo "${cmd[*]}"
    "${cmd[@]}"
  ) > "$log_file" 2>&1 &
  pids+=("$!")
  echo "  pid ${!}; log ${log_file}"
}

echo "root: ${ROOT_DIR}"
echo "out:  ${OUT_ROOT}"
echo "logs: ${MASTER_LOG_DIR}"
echo "gpus: ${GPUS}; jobs_per_gpu: ${JOBS_PER_GPU}; max_jobs: ${MAX_JOBS}"
echo "methods: ${METHODS}"
echo "dim: ${DIM}"
echo "tsbm_warmstarts: ${TSBM_WARMSTARTS}"
echo "tsbm_warmstart_num_s_per_t: ${TSBM_WARMSTART_NUM_S_PER_T}"
if [[ -n "$TSBM_FINETUNE_EPOCHS" ]]; then
  echo "tsbm_finetune_epochs: ${TSBM_FINETUNE_EPOCHS}"
  echo "tsbm total epochs with warmstart = warmstart + finetune_epochs"
fi

build_dim_overrides

for attr in "${ATTR_LIST[@]}"; do
  for kernel_std in "${KERNEL_STD_LIST[@]}"; do
    for ent in "${ENT_LIST[@]}"; do
      for num_s_per_t in "${NUM_S_PER_T_LIST[@]}"; do
        for method in "${METHOD_LIST[@]}"; do
          if [[ "$method" == "tsbm" ]]; then
            for warmstart in "${TSBM_WARMSTART_LIST[@]}"; do
              if [[ "$warmstart" != "0" && -n "$TSBM_FINETUNE_EPOCHS" ]]; then
                for finetune_epochs in "${TSBM_FINETUNE_EPOCH_LIST[@]}"; do
                  launch_one "$method" "$attr" "$kernel_std" "$ent" "$num_s_per_t" "$warmstart" "$finetune_epochs"
                done
              else
                launch_one "$method" "$attr" "$kernel_std" "$ent" "$num_s_per_t" "$warmstart"
              fi
            done
          else
            launch_one "$method" "$attr" "$kernel_std" "$ent" "$num_s_per_t" "0"
          fi
        done
      done
    done
  done
done

if [[ "$DRY_RUN" == "1" ]]; then
  echo "dry run complete"
  exit 0
fi

if [[ "${#pids[@]}" -eq 0 ]]; then
  echo "no experiments launched"
else
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      status=1
    fi
  done
fi

if [[ "$status" -eq 0 ]]; then
  echo "all experiments completed"
else
  echo "one or more experiments failed; inspect ${MASTER_LOG_DIR}" >&2
fi

exit "$status"
