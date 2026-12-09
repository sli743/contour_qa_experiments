#!/usr/bin/env bash
set -euo pipefail

# Contour token masking test (image_conditioning.contour_token_mask).
#
# C1I1 can reproduce its input contour and pay little attention to the CT (the
# early-fusion mask stem learned to copy the input outright). This retrains C1I1
# with whole 16^3 contour patches hidden during training. The patches are seeded
# on boundary tokens, or on the corrupted region for half the masked cases, and
# grown into 1^3 or 3^3 token blocks. They are erased in the input contour
# (set to 0.5) before 3DINO, and their tokens are replaced by a learned mask
# token, so the decoder must rebuild them from the CT. Only CT-present cases are
# masked; evaluation is unchanged (no masking at test time). Everything else is
# the existing C1I1 config of the same seed (copied from OLD_STUDY/configs), so
# the comparison with C1I1 is exact.
#
# Per seed: train (1 GPU task), Month3 + clean-approved eval, CT-absent eval.
# Then region detection: C0I0 and C1I1 from OLD_STUDY/evaluations plus the new arm
# (C1I1t) from STUDY_ROOT, with the ROI profile's region-truth settings.
#
#   ROI=Lung_L bash scripts/dino_shape/submit_ct_contour_token_mask.sh
#   ROI=Lung_R bash scripts/dino_shape/submit_ct_contour_token_mask.sh
#   (also Heart, Liver, Esophagus: any ROI with a v3 study and a large_solid or medium_tubular profile)
#
# Options: TM_PROBABILITY (0.5, share of CT-present training cases masked),
# TM_CHANGED_SHARE (0.5, share of masked cases seeded on the corrupted region),
# TM_SEED_FRACTION ("0.03 0.12"), TM_BLOCKS ("1 3"; "1" for medium_tubular), SEEDS, EXCLUDE, CT_ABSENT, ARRAY_LIMIT,
# OLD_STUDY (default <roi>_ct_contour_nsrqa_v3), STUDY_ROOT (default <roi>_ct_contour_nsrqa_v3_tokenmask).

PROJECT_ROOT="${PROJECT_ROOT:-/home/shaohan/contour_qa_experiments}"
ROI="${ROI:-Lung_L}"
ROI_LC="${ROI,,}"
JOB_TAG="${JOB_TAG:-${ROI_LC:0:6}}"
OLD_STUDY="${OLD_STUDY:-/scratch/shaohan/contour_QA/${ROI_LC}_ct_contour_nsrqa_v3}"
STUDY_ROOT="${STUDY_ROOT:-/scratch/shaohan/contour_QA/${ROI_LC}_ct_contour_nsrqa_v3_tokenmask}"
SEEDS="${SEEDS:-91 92 93}"
EXCLUDE="${EXCLUDE:-}"
CT_ABSENT="${CT_ABSENT:-1}"
ARRAY_LIMIT="${ARRAY_LIMIT:-}"
TM_PROBABILITY="${TM_PROBABILITY:-0.5}"
TM_CHANGED_SHARE="${TM_CHANGED_SHARE:-0.5}"
TM_SEED_FRACTION="${TM_SEED_FRACTION:-0.03 0.12}"
# Region-truth settings and default block sizes follow the ROI's anatomy profile
# (configs/dino_shape/all_roi_nsrqa_registry.yaml, analysis.make_roi_pipeline_configs),
# as in its v3 region detection. A 16^3 token patch is ~24 mm, already wider than a
# medium tubular structure, so those mask single tokens only (a 3^3 block would erase
# a ~72 mm segment).
REGISTRY="${PROJECT_ROOT}/configs/dino_shape/all_roi_nsrqa_registry.yaml"
PROFILE="$(awk -v r="${ROI}:" '$1 == r { for (i = 1; i <= NF; i++) if ($i == "profile:") { p = $(i + 1); gsub(/[},]/, "", p); print p } }' "${REGISTRY}")"
case "${PROFILE}" in
  large_solid)    DEF_REGION="--t 4.5 --min-region-ml 0.5 --positive-ml 2.0 --min-component-ml 0.05"; DEF_BLOCKS="1 3" ;;
  medium_tubular) DEF_REGION="--t 3.0 --min-region-ml 0.1 --positive-ml 0.5 --min-component-ml 0.02"; DEF_BLOCKS="1" ;;
  *) echo "${ROI}: profile '${PROFILE}' has no region-truth settings (see ${REGISTRY})" >&2; exit 2 ;;
esac
TM_BLOCKS="${TM_BLOCKS:-${DEF_BLOCKS}}"
REGION_ARGS="${REGION_ARGS:-${DEF_REGION}}"
ARM=ct_contour_corruption_tokenmask

cd "${PROJECT_ROOT}"
source "${PROJECT_ROOT}/scripts/dino_shape/activate_3dino_env.sh"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
mkdir -p "${STUDY_ROOT}/configs" "${STUDY_ROOT}/logs"

# Same Month3 crops (with CT) as the existing study.
SRC_CROPS="$(readlink -f "${OLD_STUDY}/actual_autoseg_preprocessed")"
[[ -d "${SRC_CROPS}/autoseg_centered" ]] || { echo "Missing ${SRC_CROPS}/autoseg_centered" >&2; exit 2; }
LINK="${STUDY_ROOT}/actual_autoseg_preprocessed"
if [[ -e "${LINK}" || -L "${LINK}" ]]; then
  [[ "$(readlink -f "${LINK}")" == "${SRC_CROPS}" ]] || { echo "${LINK} points elsewhere" >&2; exit 2; }
else
  ln -s "${SRC_CROPS}" "${LINK}"
fi

# The comparison arms must already be evaluated for every seed.
for SEED in ${SEEDS}; do
  for a in contour_only_no_corruption ct_contour_corruption; do
    [[ -d "${OLD_STUDY}/evaluations/${a}/seed${SEED}/actual_autoseg_cases" ]] || {
      echo "Missing ${OLD_STUDY}/evaluations/${a}/seed${SEED} (train/evaluate ${OLD_STUDY} first)" >&2; exit 2; }
  done
done

jobid() { printf '%s' "$1" | cut -d';' -f1; }
arr() { [[ -n "${ARRAY_LIMIT}" ]] && printf '%s%%%s' "$1" "${ARRAY_LIMIT}" || printf '%s' "$1"; }
EVALS=()
SUMMARY=()

for SEED in ${SEEDS}; do
  SRC_CFG="${OLD_STUDY}/configs/ct_contour_corruption_seed${SEED}.yaml"
  MANIFEST="${STUDY_ROOT}/experiment_manifest_seed${SEED}.csv"
  python - "${SRC_CFG}" "${STUDY_ROOT}" "${ARM}" "${SEED}" "${ROI_LC}" "${MANIFEST}" \
    "${TM_PROBABILITY}" "${TM_CHANGED_SHARE}" "${TM_SEED_FRACTION}" "${TM_BLOCKS}" <<'PY'
import copy, csv, sys
from pathlib import Path
import yaml

src, study, arm, seed, roi_lc, manifest, prob, share, seed_frac, blocks = sys.argv[1:]
study = Path(study)
cfg = yaml.safe_load(Path(src).read_text(encoding="utf-8"))
img = cfg.get("image_conditioning") or {}
if not img.get("enabled") or img.get("contour_input", "mask") != "mask":
    sys.exit(f"{src} is not a CT + contour config")
if (img.get("contour_token_mask") or {}).get("enabled"):
    sys.exit(f"{src} already uses contour token masking")
new = copy.deepcopy(cfg)
tm = {
    "enabled": True,
    "probability": float(prob),
    "seed_fraction": [float(v) for v in seed_frac.split()],
    "block_tokens": [int(v) for v in blocks.split()],
    "changed_seed_share": float(share),
    "fill_value": 0.5,
    "only_with_image": True,
}
if len(tm["seed_fraction"]) != 2 or any(k < 1 or k % 2 == 0 for k in tm["block_tokens"]):
    sys.exit(f"bad TM_SEED_FRACTION / TM_BLOCKS: {tm}")
new["image_conditioning"]["contour_token_mask"] = tm
new["experiment_name"] = f"{roi_lc}_{arm}_seed{seed}"
new["output_root"] = str(study / "models" / arm)
meta = dict(new.get("study_metadata") or {})
meta.update({
    "arm": arm,
    "intervention": "as ct_contour_corruption, plus training-only contour token masking "
                    "(hidden 16^3 patches erased in the input and replaced by a learned token)",
    "contour_token_mask": tm,
    "source_ct_contour_config": str(Path(src).resolve()),
})
new["study_metadata"] = meta
model_dir = Path(new["output_root"]) / new["experiment_name"]
if model_dir.exists():
    sys.exit(f"{model_dir} exists; remove it or pick another STUDY_ROOT")
cfg_path = study / "configs" / f"{arm}_seed{seed}.yaml"
cfg_path.write_text(yaml.safe_dump(new, sort_keys=False), encoding="utf-8")
with open(manifest, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["task_index", "arm", "seed", "config", "experiment_name", "model_dir", "checkpoint"])
    w.writeheader()
    w.writerow({"task_index": 0, "arm": arm, "seed": seed, "config": str(cfg_path),
                "experiment_name": new["experiment_name"], "model_dir": str(model_dir),
                "checkpoint": str(model_dir / "checkpoints" / "best_decoder.pth")})
print(f"seed {seed}: {cfg_path}  (from {src}; token mask {tm})")
PY

  EXPORTS="ALL,PROJECT_ROOT=${PROJECT_ROOT},STUDY_ROOT=${STUDY_ROOT},ROI=${ROI},MANIFEST=${MANIFEST}"
  LOGS=(--output="${STUDY_ROOT}/logs/slurm-%x-%A_%a.out" --error="${STUDY_ROOT}/logs/slurm-%x-%A_%a.err")
  TRAIN="$(jobid "$(sbatch --parsable -p hugo --account=geoffrey_hugo --job-name="${JOB_TAG}_s${SEED}_tm_train" \
    --export="${EXPORTS}" "${LOGS[@]}" --array="$(arr 0)" \
    jobs/lung_l_nsrqa_month_temporal_ablation_train.job)")"
  EVAL="$(jobid "$(sbatch --parsable -p hugo --account=geoffrey_hugo --job-name="${JOB_TAG}_s${SEED}_tm_eval" \
    --dependency="aftercorr:${TRAIN}" \
    --export="${EXPORTS},IMAGE_MODE=present" "${LOGS[@]}" --array="$(arr 0)" \
    jobs/lung_l_nsrqa_month_temporal_ablation_eval.job)")"
  EVALS+=("${EVAL}")
  LINE="seed ${SEED}: train ${TRAIN} eval ${EVAL}"
  if [[ "${CT_ABSENT}" == "1" ]]; then
    ABS="$(jobid "$(sbatch --parsable -p hugo --account=geoffrey_hugo --job-name="${JOB_TAG}_s${SEED}_tm_ctabsent" \
      --dependency="aftercorr:${TRAIN}" \
      --export="${EXPORTS},IMAGE_MODE=absent" "${LOGS[@]}" --array="$(arr 0)" \
      jobs/lung_l_nsrqa_month_temporal_ablation_eval.job)")"
    LINE+=" ct-absent ${ABS}"
  fi
  SUMMARY+=("${LINE}")
done

# Region detection: C0I0 + C1I1 from OLD_STUDY, C1I1t from STUDY_ROOT.
# Values contain spaces and '=', so they go through the environment (--export=ALL).
DEP="afterok$(printf ':%s' "${EVALS[@]}")"
export PROJECT_ROOT ROI SEEDS EXCLUDE
export OUT="${STUDY_ROOT}/evaluations_floor_corrected/region_detection"
export EXTRA_ARGS="--arms C0I0 C1I1 C1I1t --arm-root C1I1t=${STUDY_ROOT}/evaluations/${ARM} ${REGION_ARGS}"
mkdir -p "$(dirname "${OUT}")"
REG="$(jobid "$(STUDY_ROOT="${OLD_STUDY}" sbatch --parsable -p hugo --account=geoffrey_hugo \
  --job-name="${JOB_TAG}_tm_regions" --dependency="${DEP}" --export=ALL \
  --output="${STUDY_ROOT}/logs/slurm-%x-%j.out" --error="${STUDY_ROOT}/logs/slurm-%x-%j.err" \
  jobs/nsrqa_region_detection.job)")"

echo
echo "Submitted ${ROI} contour token masking study -> ${STUDY_ROOT}"
printf '  %s\n' "${SUMMARY[@]}"
echo "  region detection ${REG} -> ${OUT}{,_assessable} (excluded: ${EXCLUDE:-none})"
echo "Check training: ${STUDY_ROOT}/models/${ARM}/*/logs/epoch_timing.csv (train_token_mask_* columns) and image_guidance.csv"
