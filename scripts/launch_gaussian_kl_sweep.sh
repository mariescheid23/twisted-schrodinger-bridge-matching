#!/usr/bin/env bash
set -euo pipefail

# Launch paired TSBM/GSBM sweeps for the artificial gaussian_generalized_kl setting.
#
# Current default is a state-gap reduction probe. Completed attr=1,
# kernel_std=1, ent=1 runs showed TSBM is cheaper in control cost but still
# pays too much state cost at the final checkpoint. This sweep keeps entropy
# on, lowers attraction, and smooths the KL snapshot kernel so TSBM's control
# advantage has a better chance to win on final total cost.
#
# Examples:
#   scripts/launch_gaussian_kl_sweep.sh
#   GPUS=0,1,2 JOBS_PER_GPU=2 ATTRS=0.25,0.5 KERNEL_STDS=1.0,1.5 ENTS=1.0 ./scripts/launch_gaussian_kl_sweep.sh
#   DRY_RUN=1 ATTRS=0.5 KERNEL_STDS=1.5 ENTS=1.0 ./scripts/launch_gaussian_kl_sweep.sh
#   DIM=50 ATTRS=0.5 KERNEL_STDS=1.5 ENTS=1.0 NUM_S_PER_T_VALUES=64 ./scripts/launch_gaussian_kl_sweep.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

SETTING="${SETTING:-gaussian_generalized_kl}"
DIM="${DIM:-2}"
OUT_ROOT="${OUT_ROOT:-experiments/gaussian_generalized_kl/sweep_dim${DIM}_state_gap_probe}"

GPUS="${GPUS:-0,1,2}"
JOBS_PER_GPU="${JOBS_PER_GPU:-1}"

METHODS="${METHODS:-tsbm,gsbm}"
ATTRS="${ATTRS:-0.25,0.5,0.75}"
KERNEL_STDS="${KERNEL_STDS:-1.0,1.5}"
ENTS="${ENTS:-0.5,1.0}"
NUM_S_PER_T_VALUES="${NUM_S_PER_T_VALUES:-64}"

NUM_EPOCHS="${NUM_EPOCHS:-2500}"
BIDIR="${BIDIR:-null}"
EXTRA_OVERRIDES="${EXTRA_OVERRIDES:-kl_div.include_constants=True}"

DRY_RUN="${DRY_RUN:-0}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

IFS=',' read -r -a GPU_LIST <<< "$GPUS"
IFS=',' read -r -a METHOD_LIST <<< "$METHODS"
IFS=',' read -r -a ATTR_LIST <<< "$ATTRS"
IFS=',' read -r -a KERNEL_STD_LIST <<< "$KERNEL_STDS"
IFS=',' read -r -a ENT_LIST <<< "$ENTS"
IFS=',' read -r -a NUM_S_PER_T_LIST <<< "$NUM_S_PER_T_VALUES"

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

  local gpu="${GPU_LIST[$gpu_cursor]}"
  gpu_cursor=$(( (gpu_cursor + 1) % ${#GPU_LIST[@]} ))

  local attr_tag kernel_tag ent_tag ns_tag out_dir log_file
  local dim_tag
  attr_tag="$(compact_float "$attr")"
  kernel_tag="$(compact_float "$kernel_std")"
  ent_tag="$(compact_float "$ent")"
  ns_tag="$(compact_float "$num_s_per_t")"
  dim_tag="$(compact_float "$DIM")"

  out_dir="${OUT_ROOT}/${method}_dim${dim_tag}_attr${attr_tag}_ks${kernel_tag}_ent${ent_tag}_ns${ns_tag}"
  log_file="${MASTER_LOG_DIR}/${method}_dim${dim_tag}_attr${attr_tag}_ks${kernel_tag}_ent${ent_tag}_ns${ns_tag}.log"

  if [[ "$SKIP_EXISTING" == "1" && -f "${out_dir}/.hydra/config.yaml" ]]; then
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
    "num_s_per_t=${num_s_per_t}"
    "num_epochs=${NUM_EPOCHS}"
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

build_dim_overrides

for attr in "${ATTR_LIST[@]}"; do
  for kernel_std in "${KERNEL_STD_LIST[@]}"; do
    for ent in "${ENT_LIST[@]}"; do
      for num_s_per_t in "${NUM_S_PER_T_LIST[@]}"; do
        for method in "${METHOD_LIST[@]}"; do
          launch_one "$method" "$attr" "$kernel_std" "$ent" "$num_s_per_t"
        done
      done
    done
  done
done

if [[ "$DRY_RUN" == "1" ]]; then
  echo "dry run complete"
  exit 0
fi

for pid in "${pids[@]:-}"; do
  if ! wait "$pid"; then
    status=1
  fi
done

if [[ "$status" -eq 0 ]]; then
  echo "all experiments completed"
else
  echo "one or more experiments failed; inspect ${MASTER_LOG_DIR}" >&2
fi

exit "$status"
