#!/usr/bin/env bash
set -euo pipefail

# Training-month diagnostic: run the trained models of one ROI on its Month1+Month2
# (training1 / validation1) patients, then ask whether the clinically flagged training
# cases were learned. Not a held-out result: these patients' approved contours were
# used to fit the models.
#
# For every seed it evaluates
#   C0I0  contour only, no corruption   (<roi>_nsrqa_month_temporal_family_validated_<V>, row 1)
#   C1I1  CT + contour, corruption      (<roi>_ct_contour_nsrqa_<V>, row 0)
#   C1I1x cross-attention variant       (<roi>_ct_contour_nsrqa_<V>_crossattn, row 0; if trained)
# on (a) the clean approved contour: reconstruction error = was the shape learned?
# and (b) the real autoseg: deep change = would the case be flagged?
#
#   ROI=Heart bash scripts/dino_shape/submit_nsrqa_trainmonth_eval.sh
#
# Steps:
#   1. CPU  preprocess training1 + validation1 autoseg into <contour study>/actual_autoseg_preprocessed_dev
#           (same crop / centring as Month3; skipped when it exists)
#   2. GPU  one eval per arm x seed -> <CT study>/evaluations_dev/<arm>/seed<S>
#   3. CPU  floor-corrected scores per seed and split, then the flag summary
#           (analysis.trainmonth_ood_summary) -> <CT study>/evaluations_dev/trainmonth_ood
# Options: VERSION (v3), SEEDS ("91 92 93"), CROSSATTN (auto|0|1), CLINICAL_CSV.

PROJECT_ROOT="${PROJECT_ROOT:-/home/shaohan/contour_qa_experiments}"
ROI="${ROI:?set ROI, e.g. Heart}"
ROI_LC="${ROI,,}"
SCRATCH="${SCRATCH:-/scratch/shaohan/contour_QA}"
VERSION="${VERSION:-v3}"
SEEDS="${SEEDS:-91 92 93}"
V3_STUDY="${V3_STUDY:-${SCRATCH}/${ROI_LC}_nsrqa_month_temporal_family_validated_${VERSION}}"
CT_STUDY="${CT_STUDY:-${SCRATCH}/${ROI_LC}_ct_contour_nsrqa_${VERSION}}"
X_STUDY="${X_STUDY:-${CT_STUDY}_crossattn}"
CROSSATTN="${CROSSATTN:-auto}"
RAW_DATA_ROOT="${RAW_DATA_ROOT:-/home/shaohan/radformation-data/data}"
CLINICAL_CSV="${CLINICAL_CSV:-${SCRATCH}/ood_clinical_flags.csv}"
DEV_INPUT_ROOT="${V3_STUDY}/actual_autoseg_preprocessed_dev"
DEV_EVAL_ROOT="${CT_STUDY}/evaluations_dev"
TAG="${ROI_LC:0:6}"

cd "${PROJECT_ROOT}"
source "${PROJECT_ROOT}/scripts/dino_shape/activate_3dino_env.sh"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
jobid() { printf '%s' "$1" | cut -d';' -f1; }

# GROUP, CENTER_METHOD and the region-truth depths of the ROI, read without writing any config.
eval "$(python - "${ROI}" <<'PY'
import sys, yaml
from analysis import make_roi_pipeline_configs as m
roi = sys.argv[1]
reg = yaml.safe_load(open(m.REGISTRY, encoding="utf-8"))["rois"][roi]
prof = m.REGION_PROFILE_BY_ROI.get(roi, reg["profile"])
s = m.PROFILE_SETTINGS[prof]
center = m.DATA_STUDY_BY_ROI.get(roi, (None, "foreground_centroid"))[1]
print(f"GROUP={reg['data_group']} CENTER_METHOD={center} TRUTH_T={s['TRUTH_T']} "
      f"DEPTHS={s['DEPTHS']} MIN_COMPONENT_ML={s['MIN_COMPONENT_ML']}")
PY
)"
[[ -s "${CLINICAL_CSV}" ]] || { echo "ERROR: missing ${CLINICAL_CSV}" >&2; exit 2; }

# Arms: label | study | manifest row
ARMS=("contour_only_no_corruption|${V3_STUDY}|1" "ct_contour_corruption|${CT_STUDY}|0")
if [[ "${CROSSATTN}" == "1" || ( "${CROSSATTN}" == "auto" && -d "${X_STUDY}/models" ) ]]; then
  ARMS+=("ct_contour_corruption_crossattn|${X_STUDY}|0")
fi
for S in ${SEEDS}; do
  for a in "${ARMS[@]}"; do
    IFS='|' read -r LABEL STUDY ROW <<< "${a}"
    [[ -s "${STUDY}/experiment_manifest_seed${S}.csv" ]] || { echo "ERROR: missing ${STUDY}/experiment_manifest_seed${S}.csv" >&2; exit 2; }
  done
done
mkdir -p "${DEV_EVAL_ROOT}/logs"
LOGS=(--output="${DEV_EVAL_ROOT}/logs/slurm-%x-%A_%a.out" --error="${DEV_EVAL_ROOT}/logs/slurm-%x-%A_%a.err")
BASE="ALL,PROJECT_ROOT=${PROJECT_ROOT},RAW_DATA_ROOT=${RAW_DATA_ROOT},ROI=${ROI},MODE=autoseg_centered,GROUP=${GROUP},CENTER_METHOD=${CENTER_METHOD},DEV_INPUT_ROOT=${DEV_INPUT_ROOT},DEV_EVAL_ROOT=${DEV_EVAL_ROOT}"

DEP=()
if [[ -d "${DEV_INPUT_ROOT}/autoseg_centered/${ROI}" ]]; then
  PREP="reused"
else
  FIRST="$(set -- ${SEEDS}; echo "$1")"
  PREP="$(jobid "$(sbatch --parsable -p hugo --account=geoffrey_hugo --job-name="${TAG}_dev_prep" \
    --export="${BASE},STUDY_ROOT=${V3_STUDY},MANIFEST=${V3_STUDY}/experiment_manifest_seed${FIRST}.csv" \
    --output="${DEV_EVAL_ROOT}/logs/slurm-%x-%j.out" --error="${DEV_EVAL_ROOT}/logs/slurm-%x-%j.err" \
    jobs/lung_l_nsrqa_month_temporal_dev_reconstruction_prepare.job)")"
  DEP=(--dependency="afterok:${PREP}")
fi

EVALS=()
for S in ${SEEDS}; do
  for a in "${ARMS[@]}"; do
    IFS='|' read -r LABEL STUDY ROW <<< "${a}"
    J="$(jobid "$(sbatch --parsable -p hugo --account=geoffrey_hugo --job-name="${TAG}_dev_s${S}" \
      ${DEP[@]+"${DEP[@]}"} --array="${ROW}" "${LOGS[@]}" \
      --export="${BASE},STUDY_ROOT=${STUDY},MANIFEST=${STUDY}/experiment_manifest_seed${S}.csv,ARM_NAME=${LABEL}" \
      jobs/lung_l_nsrqa_month_temporal_dev_reconstruction_eval.job)")"
    EVALS+=("${J}")
  done
done

LABELS=""
for a in "${ARMS[@]}"; do LABELS+="${a%%|*} "; done
export DEPTHS ARMS_LIST="${LABELS% }" SEEDS
SUM="$(jobid "$(sbatch --parsable -p hugo --account=geoffrey_hugo --job-name="${TAG}_dev_sum" \
  --dependency="afterok:$(IFS=:; echo "${EVALS[*]}")" \
  --export="ALL,PROJECT_ROOT=${PROJECT_ROOT},ROI=${ROI},EVAL_ROOT=${DEV_EVAL_ROOT},MIN_COMPONENT_ML=${MIN_COMPONENT_ML},TRUTH_T=${TRUTH_T},CLINICAL_CSV=${CLINICAL_CSV}" \
  --output="${DEV_EVAL_ROOT}/logs/slurm-%x-%j.out" --error="${DEV_EVAL_ROOT}/logs/slurm-%x-%j.err" \
  jobs/nsrqa_trainmonth_summary.job)")"

cat <<EOF
Submitted ${ROI} training-month diagnostic (${VERSION}; group ${GROUP}, centre ${CENTER_METHOD})
  prepare  ${PREP} -> ${DEV_INPUT_ROOT}
  evals    ${EVALS[*]} -> ${DEV_EVAL_ROOT}/<arm>/seed<S>   (arms: ${LABELS})
  summary  ${SUM} -> ${DEV_EVAL_ROOT}/trainmonth_ood/report.md
EOF
