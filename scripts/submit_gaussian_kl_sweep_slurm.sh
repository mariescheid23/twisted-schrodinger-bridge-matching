#!/usr/bin/env bash
set -euo pipefail

# Submit paired TSBM/GSBM gaussian_generalized_kl sweeps as a Slurm job array.
#
# Current default is a state-gap reduction probe. Completed attr=1,
# kernel_std=1, ent=1 runs showed TSBM is cheaper in control cost but still
# pays too much state cost at the final checkpoint. This sweep keeps entropy
# on, lowers attraction, and smooths the KL snapshot kernel so TSBM's control
# advantage has a better chance to win on final total cost.
#
# Example:
#   OUT_ROOT=experiments/gaussian_generalized_kl/slurm_state_gap_probe \
#   ATTRS=0.25,0.5 KERNEL_STDS=1.0,1.5 ENTS=1.0 NUM_S_PER_T_VALUES=64 \
#   scripts/submit_gaussian_kl_sweep_slurm.sh
#   DIM=50 ATTRS=0.5 KERNEL_STDS=1.5 ENTS=1.0 NUM_S_PER_T_VALUES=64 scripts/submit_gaussian_kl_sweep_slurm.sh
#
# Optional Slurm settings:
#   PARTITION=gpu ACCOUNT=my_account TIME=12:00:00 MEM=24G CPUS_PER_TASK=4 ARRAY_CONCURRENCY=6

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

SETTING="${SETTING:-gaussian_generalized_kl}"
DIM="${DIM:-2}"
OUT_ROOT="${OUT_ROOT:-experiments/gaussian_generalized_kl/slurm_dim${DIM}_state_gap_probe}"

ATTRS="${ATTRS:-0.25,0.5,0.75}"
KERNEL_STDS="${KERNEL_STDS:-1.0,1.5}"
ENTS="${ENTS:-0.5,1.0}"
NUM_S_PER_T_VALUES="${NUM_S_PER_T_VALUES:-64}"
NUM_EPOCHS="${NUM_EPOCHS:-2500}"
BIDIR="${BIDIR:-null}"
EXTRA_OVERRIDES="${EXTRA_OVERRIDES:-kl_div.include_constants=True}"

METHODS="${METHODS:-tsbm,gsbm}"
ARRAY_CONCURRENCY="${ARRAY_CONCURRENCY:-6}"
DRY_RUN="${DRY_RUN:-0}"

PARTITION="${PARTITION:-}"
ACCOUNT="${ACCOUNT:-}"
TIME="${TIME:-12:00:00}"
MEM="${MEM:-24G}"
CPUS_PER_TASK="${CPUS_PER_TASK:-4}"
GRES="${GRES:-gpu:1}"

RUN_ID="$(date +%Y%m%d_%H%M%S)"
SLURM_DIR="${OUT_ROOT}/_slurm/${RUN_ID}"
LOG_DIR="${SLURM_DIR}/logs"
CMD_FILE="${SLURM_DIR}/commands.txt"
mkdir -p "$LOG_DIR"

IFS=',' read -r -a METHOD_LIST <<< "$METHODS"
IFS=',' read -r -a ATTR_LIST <<< "$ATTRS"
IFS=',' read -r -a KERNEL_STD_LIST <<< "$KERNEL_STDS"
IFS=',' read -r -a ENT_LIST <<< "$ENTS"
IFS=',' read -r -a NUM_S_PER_T_LIST <<< "$NUM_S_PER_T_VALUES"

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

DIM_OVERRIDES=()
build_dim_overrides

: > "$CMD_FILE"

for attr in "${ATTR_LIST[@]}"; do
  for kernel_std in "${KERNEL_STD_LIST[@]}"; do
    for ent in "${ENT_LIST[@]}"; do
      for num_s_per_t in "${NUM_S_PER_T_LIST[@]}"; do
        for method in "${METHOD_LIST[@]}"; do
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

          attr_tag="$(compact_float "$attr")"
          kernel_tag="$(compact_float "$kernel_std")"
          ent_tag="$(compact_float "$ent")"
          ns_tag="$(compact_float "$num_s_per_t")"
          dim_tag="$(compact_float "$DIM")"
          out_dir="${OUT_ROOT}/${method}_dim${dim_tag}_attr${attr_tag}_ks${kernel_tag}_ent${ent_tag}_ns${ns_tag}"

          printf '%q ' python main.py \
            "setting=${SETTING}" \
            "spline.vi_loss=${vi_loss}" \
            "use_control_variate=${use_cv}" \
            "bidir=${BIDIR}" \
            "kl_div.attr=${attr}" \
            "kl_div.kernel_std=${kernel_std}" \
            "kl_div.ent=${ent}" \
            "num_s_per_t=${num_s_per_t}" \
            "num_epochs=${NUM_EPOCHS}" \
            "hydra.run.dir=${out_dir}" \
            "${DIM_OVERRIDES[@]}" \
            ${EXTRA_OVERRIDES}
          printf '\n'
        done
      done
    done
  done
done > "$CMD_FILE"

N_TASKS="$(wc -l < "$CMD_FILE")"
if [[ "$N_TASKS" -lt 1 ]]; then
  echo "No commands generated." >&2
  exit 1
fi

SBATCH_ARGS=(
  --job-name=gaussian-kl
  --array="1-${N_TASKS}%${ARRAY_CONCURRENCY}"
  --gres="${GRES}"
  --cpus-per-task="${CPUS_PER_TASK}"
  --mem="${MEM}"
  --time="${TIME}"
  --output="${LOG_DIR}/%A_%a.out"
  --error="${LOG_DIR}/%A_%a.err"
  --export=ALL,CMD_FILE="${CMD_FILE}",ROOT_DIR="${ROOT_DIR}"
)

if [[ -n "$PARTITION" ]]; then
  SBATCH_ARGS+=(--partition="$PARTITION")
fi
if [[ -n "$ACCOUNT" ]]; then
  SBATCH_ARGS+=(--account="$ACCOUNT")
fi

echo "commands: ${CMD_FILE}"
echo "logs:     ${LOG_DIR}"
echo "tasks:    ${N_TASKS}"
echo "dim:      ${DIM}"

if [[ "$DRY_RUN" == "1" ]]; then
  echo "dry run complete; commands written to ${CMD_FILE}"
  exit 0
fi

if ! command -v sbatch >/dev/null 2>&1; then
  echo "sbatch not found in PATH. Run this on a machine with Slurm available." >&2
  exit 1
fi

sbatch "${SBATCH_ARGS[@]}" <<'SLURM_SCRIPT'
#!/usr/bin/env bash
set -euo pipefail

cd "$ROOT_DIR"

if [[ -n "${CONDA_PREFIX:-}" ]]; then
  echo "Using active conda env: ${CONDA_PREFIX}"
fi

cmd="$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$CMD_FILE")"
echo "host: $(hostname)"
echo "task: ${SLURM_ARRAY_TASK_ID}"
echo "cmd:  ${cmd}"
eval "$cmd"
SLURM_SCRIPT
