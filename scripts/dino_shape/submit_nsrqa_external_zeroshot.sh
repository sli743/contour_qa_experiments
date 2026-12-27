#!/usr/bin/env bash
set -euo pipefail
# Zero-shot NSR-QA on external data: one GPU job per ROI (jobs/nsrqa_external_zeroshot.job).
#   bash scripts/dino_shape/submit_nsrqa_external_zeroshot.sh
#   ROIS="SpinalCord Heart" VERSION=v4 bash scripts/dino_shape/submit_nsrqa_external_zeroshot.sh
# Defaults: LCTSC at /scratch/shaohan/external/lctsc, all 60 patients, v3 models, seeds 91-93.
#   EXT_NAME=nsclc bash scripts/dino_shape/submit_nsrqa_external_zeroshot.sh   (NSCLC-Radiomics at /scratch/shaohan/external/nsclc)
# Outputs: /scratch/shaohan/contour_QA/<ext>_<roi>_zeroshot_<version>/
PROJECT_ROOT="${PROJECT_ROOT:-/home/shaohan/contour_qa_experiments}"
ROIS="${ROIS:-Lung_L Lung_R SpinalCord Esophagus Heart}"
VERSION="${VERSION:-v3}"
SCRATCH="${SCRATCH:-/scratch/shaohan/contour_QA}"
EXT_NAME="${EXT_NAME:-lctsc}"
EXT_ROOT="${EXT_ROOT:-/scratch/shaohan/external/${EXT_NAME}}"
cd "${PROJECT_ROOT}"
for ROI in ${ROIS}; do
  OUT="${SCRATCH}/${EXT_NAME}_${ROI,,}_zeroshot_${VERSION}"
  mkdir -p "${OUT}/logs"
  J="$(sbatch --parsable -p hugo --account=geoffrey_hugo --job-name="zs_${ROI,,}_${VERSION}" \
    --export="ALL,PROJECT_ROOT=${PROJECT_ROOT},ROI=${ROI},VERSION=${VERSION},SCRATCH=${SCRATCH},EXT_NAME=${EXT_NAME},EXT_ROOT=${EXT_ROOT}" \
    --output="${OUT}/logs/slurm-%x-%j.out" --error="${OUT}/logs/slurm-%x-%j.err" \
    jobs/nsrqa_external_zeroshot.job)"
  echo "${ROI} ${VERSION}: job ${J} -> ${OUT}"
done
