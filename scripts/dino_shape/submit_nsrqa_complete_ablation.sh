#!/usr/bin/env bash
set -euo pipefail

# Complete the corruption x CT 2x2 ablation on a study that the generic pipeline
# (submit_nsrqa_roi_pipeline.sh, DESIGN=core) trained with C1I1 + C0I0 only.
# Usually started through the pipeline: STAGE=ablate ROI=Lung_L VERSION=v3 ...
#
# The core prepare already wrote every arm's config and per-seed manifest, all derived
# from the same fitted corruption. This script trains only the arms that are missing,
# with those configs as they are:
#   contour-only study (V3_STUDY), task 0  nsrqa_corruption          -> C1I0
#   CT + contour study (STUDY_ROOT), task 1 ct_contour_no_corruption -> C0I1 (+ CT-absent eval)
#                                    task 2 ct_only_segmenter        -> ct_only
# C1I1 and C0I0 are reused, so they are the same models as in the core results.
# Then, per seed, the postprocess job with DESIGN=full: floor-corrected scoring of all arms,
# the depth sweep and the per-seed 2x2 (seed<S>_ablation). The core scoring dirs
# seed<S> / seed<S>_depth_sweep are copied to *_core first, because the full rerun
# overwrites them (C1I1 / C0I0 numbers do not change). Finally:
#   region detection of all five arms -> evaluations_floor_corrected/region_detection_full
#   (the core region_detection is left as it is)
#   seed pooling                     -> evaluations_floor_corrected/ablation_seeds
#
# Required: ROI, STUDY_ROOT, V3_STUDY. Options: SEEDS ("91 92 93"), ARRAY_LIMIT, EXCLUDE,
# DEPTHS, MIN_COMPONENT_ML, REGION_ARGS, JOB_TAG, DRY_RUN=1 (print the plan, submit nothing).

PROJECT_ROOT="${PROJECT_ROOT:-/home/shaohan/contour_qa_experiments}"
ROI="${ROI:?set ROI}"
ROI_LC="${ROI,,}"
STUDY_ROOT="${STUDY_ROOT:?set STUDY_ROOT (the CT + contour study)}"
V3_STUDY="${V3_STUDY:?set V3_STUDY (the contour-only study)}"
SEEDS="${SEEDS:-91 92 93}"
JOB_TAG="${JOB_TAG:-${ROI_LC:0:6}}"
ARRAY_LIMIT="${ARRAY_LIMIT:-}"
EXCLUDE="${EXCLUDE:-}"
DEPTHS="${DEPTHS:-3,4.5,5.25,6,7.5}"
MIN_COMPONENT_ML="${MIN_COMPONENT_ML:-0.05}"
REGION_ARGS="${REGION_ARGS:-}"
DRY_RUN="${DRY_RUN:-0}"

cd "${PROJECT_ROOT}"
source "${PROJECT_ROOT}/scripts/dino_shape/activate_3dino_env.sh"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

jobid() { printf '%s' "$1" | cut -d';' -f1; }
arr() { [[ -n "${ARRAY_LIMIT}" ]] && printf '%s%%%s' "$1" "${ARRAY_LIMIT}" || printf '%s' "$1"; }
join() { local IFS=,; printf '%s' "$*"; }
N_FAKE=0
sb() {  # sbatch --parsable wrapper; DRY_RUN prints the call and returns a fake id
  if [[ "${DRY_RUN}" == "1" ]]; then
    N_FAKE=$((N_FAKE + 1)); echo "  [dry-run] sbatch $*" >&2; printf 'DRY%s' "${N_FAKE}"
  else
    jobid "$(sbatch --parsable -p hugo --account=geoffrey_hugo "$@")"
  fi
}
# Manifest row -> "config<TAB>checkpoint"
row() {
  python - "$1" "$2" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1], newline="", encoding="utf-8")))
idx = int(sys.argv[2])
r = next((r for r in rows if int(r["task_index"]) == idx), None)
if r is None:
    sys.exit(f"{sys.argv[1]} has no task_index {idx}")
print(f"{r['arm']}\t{r['config']}\t{r['checkpoint']}")
PY
}
has_eval() { [[ -d "$1/actual_autoseg_cases" && -s "$1/actual_autoseg_testing.csv" ]]; }

mkdir -p "${STUDY_ROOT}/logs" "${V3_STUDY}/logs"
export DEPTHS MIN_COMPONENT_ML EXCLUDE
SUMMARY=()
POSTS=()

for SEED in ${SEEDS}; do
  echo
  echo "=== ${ROI} seed ${SEED} ==="
  V3_MAN="${V3_STUDY}/experiment_manifest_seed${SEED}.csv"
  CT_MAN="${STUDY_ROOT}/experiment_manifest_seed${SEED}.csv"
  for f in "${V3_MAN}" "${CT_MAN}"; do
    [[ -s "${f}" ]] || { echo "Missing ${f}: was seed ${SEED} trained with the core design?" >&2; exit 2; }
  done

  # The core arms must be there: the 2x2 reuses them.
  IFS=$'\t' read -r ARM CFG CKPT < <(row "${V3_MAN}" 1)
  [[ "${ARM}" == "no_corruption" && -s "${CKPT}" ]] || { echo "C0I0 (${ARM}) checkpoint missing: ${CKPT}" >&2; exit 2; }
  IFS=$'\t' read -r ARM CFG CKPT < <(row "${CT_MAN}" 0)
  [[ "${ARM}" == "ct_contour_corruption" && -s "${CKPT}" ]] || { echo "C1I1 (${ARM}) checkpoint missing: ${CKPT}" >&2; exit 2; }
  has_eval "${STUDY_ROOT}/evaluations/ct_contour_corruption_ct_absent/seed${SEED}" \
    || { echo "C1I1 CT-absent evaluation missing for seed ${SEED}" >&2; exit 2; }

  # Which arms still need training / evaluation.
  C_TRAIN=(); C_EVAL=(); T_TRAIN=(); T_EVAL=(); A_EVAL=()
  IFS=$'\t' read -r ARM CFG CKPT < <(row "${V3_MAN}" 0)
  [[ "${ARM}" == "nsrqa_corruption" ]] || { echo "${V3_MAN} task 0 is ${ARM}, expected nsrqa_corruption" >&2; exit 2; }
  [[ -s "${CFG}" ]] || { echo "Missing config ${CFG}" >&2; exit 2; }
  [[ -s "${CKPT}" ]] || C_TRAIN+=(0)
  { [[ -s "${CKPT}" ]] && has_eval "${V3_STUDY}/evaluations/${ARM}/seed${SEED}"; } || C_EVAL+=(0)
  for i in 1 2; do
    IFS=$'\t' read -r ARM CFG CKPT < <(row "${CT_MAN}" "${i}")
    [[ "${i}" == 1 && "${ARM}" != "ct_contour_no_corruption" ]] && { echo "${CT_MAN} task 1 is ${ARM}" >&2; exit 2; }
    [[ "${i}" == 2 && "${ARM}" != "ct_only_segmenter" ]] && { echo "${CT_MAN} task 2 is ${ARM}" >&2; exit 2; }
    [[ -s "${CFG}" ]] || { echo "Missing config ${CFG}" >&2; exit 2; }
    [[ -s "${CKPT}" ]] || T_TRAIN+=("${i}")
    { [[ -s "${CKPT}" ]] && has_eval "${STUDY_ROOT}/evaluations/${ARM}/seed${SEED}"; } || T_EVAL+=("${i}")
    if [[ "${i}" == 1 ]]; then
      { [[ -s "${CKPT}" ]] && has_eval "${STUDY_ROOT}/evaluations/${ARM}_ct_absent/seed${SEED}"; } || A_EVAL+=(1)
    fi
  done
  echo "train: contour [${C_TRAIN[*]:-}] CT [${T_TRAIN[*]:-}]; evaluate: contour [${C_EVAL[*]:-}] CT [${T_EVAL[*]:-}] CT-absent [${A_EVAL[*]:-}]"

  V3_EXPORTS="ALL,PROJECT_ROOT=${PROJECT_ROOT},STUDY_ROOT=${V3_STUDY},ROI=${ROI},MANIFEST=${V3_MAN}"
  CT_EXPORTS="ALL,PROJECT_ROOT=${PROJECT_ROOT},STUDY_ROOT=${STUDY_ROOT},ROI=${ROI},MANIFEST=${CT_MAN}"
  V3_LOGS=(--output="${V3_STUDY}/logs/slurm-%x-%A_%a.out" --error="${V3_STUDY}/logs/slurm-%x-%A_%a.err")
  CT_LOGS=(--output="${STUDY_ROOT}/logs/slurm-%x-%A_%a.out" --error="${STUDY_ROOT}/logs/slurm-%x-%A_%a.err")
  # Evaluations wait for the whole train array of their study (afterok), so an arm whose
  # checkpoint exists but whose evaluation is missing can ride along.
  WAIT=()
  CT_ID="-"; CE_ID="-"; TT_ID="-"; TE_ID="-"; TA_ID="-"
  if (( ${#C_TRAIN[@]} )); then
    CT_ID="$(sb --job-name="${JOB_TAG}_s${SEED}_c_train" --export="${V3_EXPORTS}" "${V3_LOGS[@]}" \
      --array="$(arr "$(join "${C_TRAIN[@]}")")" jobs/lung_l_nsrqa_month_temporal_ablation_train.job)"
  fi
  if (( ${#C_EVAL[@]} )); then
    DEP=(); [[ "${CT_ID}" != "-" ]] && DEP=(--dependency="afterok:${CT_ID}")
    CE_ID="$(sb --job-name="${JOB_TAG}_s${SEED}_c_eval" ${DEP[@]+"${DEP[@]}"} --export="${V3_EXPORTS}" "${V3_LOGS[@]}" \
      --array="$(arr "$(join "${C_EVAL[@]}")")" jobs/lung_l_nsrqa_month_temporal_ablation_eval.job)"
    WAIT+=("${CE_ID}")
  fi
  if (( ${#T_TRAIN[@]} )); then
    TT_ID="$(sb --job-name="${JOB_TAG}_s${SEED}_ctc_train" --export="${CT_EXPORTS}" "${CT_LOGS[@]}" \
      --array="$(arr "$(join "${T_TRAIN[@]}")")" jobs/lung_l_nsrqa_month_temporal_ablation_train.job)"
  fi
  DEP=(); [[ "${TT_ID}" != "-" ]] && DEP=(--dependency="afterok:${TT_ID}")
  if (( ${#T_EVAL[@]} )); then
    TE_ID="$(sb --job-name="${JOB_TAG}_s${SEED}_ctc_eval" ${DEP[@]+"${DEP[@]}"} --export="${CT_EXPORTS},IMAGE_MODE=present" "${CT_LOGS[@]}" \
      --array="$(arr "$(join "${T_EVAL[@]}")")" jobs/lung_l_nsrqa_month_temporal_ablation_eval.job)"
    WAIT+=("${TE_ID}")
  fi
  if (( ${#A_EVAL[@]} )); then
    TA_ID="$(sb --job-name="${JOB_TAG}_s${SEED}_ctc_ctabsent" ${DEP[@]+"${DEP[@]}"} --export="${CT_EXPORTS},IMAGE_MODE=absent" "${CT_LOGS[@]}" \
      --array="$(arr "$(join "${A_EVAL[@]}")")" jobs/lung_l_nsrqa_month_temporal_ablation_eval.job)"
    WAIT+=("${TA_ID}")
  fi

  # Keep the core scoring: the DESIGN=full postprocess rewrites these directories.
  FC="${STUDY_ROOT}/evaluations_floor_corrected"
  for d in "seed${SEED}" "seed${SEED}_depth_sweep"; do
    if [[ -d "${FC}/${d}" && ! -e "${FC}/${d}_core" ]]; then
      if [[ "${DRY_RUN}" == "1" ]]; then echo "  [dry-run] cp -a ${FC}/${d} ${FC}/${d}_core"
      else cp -a "${FC}/${d}" "${FC}/${d}_core"; fi
    fi
  done

  DEP=(); (( ${#WAIT[@]} )) && DEP=(--dependency="afterok$(printf ':%s' "${WAIT[@]}")")
  POST="$(sb --job-name="${JOB_TAG}_s${SEED}_post" ${DEP[@]+"${DEP[@]}"} \
    --export="ALL,PROJECT_ROOT=${PROJECT_ROOT},STUDY_ROOT=${STUDY_ROOT},V3_STUDY=${V3_STUDY},NOCORR_STUDY=${V3_STUDY},SEED=${SEED},ROI=${ROI},DESIGN=full" \
    --output="${STUDY_ROOT}/logs/slurm-%x-%j.out" --error="${STUDY_ROOT}/logs/slurm-%x-%j.err" \
    jobs/lung_l_ct_contour_nsrqa_postprocess.job)"
  POSTS+=("${POST}")
  SUMMARY+=("seed ${SEED}: contour train ${CT_ID} eval ${CE_ID} | CT train ${TT_ID} eval ${TE_ID} ct-absent ${TA_ID} | post ${POST}")
done

FC="${STUDY_ROOT}/evaluations_floor_corrected"
AFTER_POSTS="--dependency=afterok$(printf ':%s' "${POSTS[@]}")"

export SEEDS EXTRA_ARGS="--arms C0I0 C1I0 C0I1 C1I1 ct_only ${REGION_ARGS}"
REG="$(sb --job-name="${JOB_TAG}_regions_full" "${AFTER_POSTS}" \
  --export="ALL,PROJECT_ROOT=${PROJECT_ROOT},ROI=${ROI},STUDY_ROOT=${STUDY_ROOT},OUT=${FC}/region_detection_full" \
  --output="${STUDY_ROOT}/logs/slurm-%x-%j.out" --error="${STUDY_ROOT}/logs/slurm-%x-%j.err" \
  jobs/nsrqa_region_detection.job)"

DIRS=""
for SEED in ${SEEDS}; do DIRS+=" --ablation-dir seed${SEED}=${FC}/seed${SEED}_ablation"; done
POOL_CMD="cd ${PROJECT_ROOT} && source scripts/dino_shape/activate_3dino_env.sh && export PYTHONPATH=${PROJECT_ROOT}:\${PYTHONPATH:-} && python -m analysis.ablation_corruption_ct_seeds${DIRS} --output-dir ${FC}/ablation_seeds && python -m analysis.plot_ablation_corruption_ct --ablation-dir ${FC}/ablation_seeds"
POOL="$(sb --job-name="${JOB_TAG}_ablation_pool" "${AFTER_POSTS}" --cpus-per-task=2 --mem=16G --time=02:00:00 \
  --output="${STUDY_ROOT}/logs/slurm-%x-%j.out" --error="${STUDY_ROOT}/logs/slurm-%x-%j.err" \
  --wrap="${POOL_CMD}")"

echo
echo "Submitted (${ROI}, ${STUDY_ROOT}):"
printf '  %s\n' "${SUMMARY[@]}"
echo "  region detection (5 arms) ${REG} -> ${FC}/region_detection_full"
echo "  seed pooling              ${POOL} -> ${FC}/ablation_seeds"
