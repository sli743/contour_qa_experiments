#!/usr/bin/env bash
set -euo pipefail
# PatchCore baseline on a trained CT + contour study (one GPU job, no training).
#   ROI=Lung_L STUDY=/scratch/shaohan/contour_QA/lung_l_ct_contour_nsrqa_v1 bash scripts/dino_shape/submit_patchcore.sh
# Region truth comes from the ROI's profile (analysis.make_roi_pipeline_configs), the same
# settings as the study's region detection, which must have run (C1I1 / C0I0 comparison).
# EXCLUDE="26,100" leaves patients out. Output: ${STUDY}/evaluations_floor_corrected/patchcore
PROJECT_ROOT="${PROJECT_ROOT:-/home/shaohan/contour_qa_experiments}"
ROI="${ROI:?set ROI}"
STUDY="${STUDY:?set STUDY (the CT + contour study root)}"
SCRATCH="${SCRATCH:-/scratch/shaohan/contour_QA}"
cd "${PROJECT_ROOT}"
source "${PROJECT_ROOT}/scripts/dino_shape/activate_3dino_env.sh"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

eval "$(python -m analysis.make_roi_pipeline_configs --roi "${ROI}" --scratch "${SCRATCH}" --print-only)"
[[ -s "${STUDY}/evaluations_floor_corrected/region_detection/seed91/per_case.csv" ]] || \
  echo "WARNING: no region detection under ${STUDY}; PatchCore runs without the C1I1 / C0I0 comparison" >&2
CLIN="${CLINICAL_CSV:-${SCRATCH}/ood_clinical_flags.csv}"
[[ -s "${CLIN}" ]] || CLIN=""
OUT="${STUDY}/evaluations_floor_corrected/patchcore"
mkdir -p "${OUT}"
# Values with commas cannot go through --export=<list>; the job reads them from the environment.
export ROI STUDY_ROOT="${STUDY}" CLINICAL_CSV="${CLIN}" EXCLUDE_IDS="${EXCLUDE:-}" SEEDS="${SEEDS:-91 92 93}"
export REGION_ARGS="--t ${TRUTH_T} --min-region-ml ${MIN_REGION_ML} --positive-ml ${POSITIVE_ML} --min-component-ml ${MIN_COMPONENT_ML}"
export EXTRA_ARGS="${EXTRA_ARGS:-}"
JOB="$(sbatch --parsable -p hugo --account=geoffrey_hugo --job-name="${ROI,,}_patchcore" --export=ALL \
  --output="${OUT}/slurm-%x-%j.out" --error="${OUT}/slurm-%x-%j.err" jobs/nsrqa_patchcore.job)"
echo "${ROI}: PatchCore job ${JOB} (${REGION_ARGS}) -> ${OUT}"
