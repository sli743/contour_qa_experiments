# Generic NSR-QA pipeline (any ROI)

The design was frozen on 2026-11-23, after the Lung_L / Lung_R studies. The Lung_L / Lung_R method is used unchanged, with no ROI-specific repairs.

| Part | Setting |
|---|---|
| Model | **C1I1**: frozen 3DINO; CT added through gated token fusion and a zero-initialised full-resolution stem on the last two decoder stages; CT dropout 0.3 (`LUNG_L_CT_CONTOUR_NSRQA.md`) |
| Corruption | The ROI's own fit, using the Lung_L v3 realized-severity method with the same corruption types. The leak branch and the mask stem stay off. |
| Comparison | **C0I0**: contour only, no corruption, same network. `WITH_CT_ONLY=1` adds the CT-only segmenter. `DESIGN=full` runs the whole 2×2 instead. |
| Seeds | 91, 92, 93 |
| Score | Volume of deep model change. The depth cutoff is calibrated per arm by the label-free clean-floor rule. Out-of-scan padding is masked. |
| Evaluation | Region detection with depth-matched truth: AP, ρ, recall@k; region recall split into missing and extra; false regions on approved contours. |

Why this design:
- Lung_L: C1I1 ranks best (ρ 0.41 vs 0.17 for C0I0; AP 0.71).
- Lung_R: it ties C0I0 on ranking, but finds the errors' location (region recall 0.43 vs 0.10).
- The early-fusion mask stem and the leak corruption did not help.
- **Known limit:** extra volume that looks plausible on the CT is not trimmed.

## Run

```bash
STAGE=prep  ROI=Heart bash scripts/dino_shape/submit_nsrqa_roi_pipeline.sh
# check the crop audit + fit report / example bank, then
STAGE=train ROI=Heart bash scripts/dino_shape/submit_nsrqa_roi_pipeline.sh
```

`prep` runs these steps (CPU only):
1. `analysis.make_roi_pipeline_configs` writes `<roi>_error_field_characterization_v1/config.yaml` and `<roi>_nsrqa_synthetic_severity_fit_v3method/config.yaml`. Both are the Lung_R configs with only the ROI, names, data paths and output directories replaced.
2. The crop clipping audit runs, writing to `<roi>_fov_clipping_audit_v1`.
3. Error-field characterization runs on training1 only.
4. The severity fit runs.
5. The contour-only study is prepared, including the Month3 autoseg-centred crops of the ROI's crop group.

**Starting point of the fit:** the ROI's month-temporal all-ROI config (`all_roi_NSRQA_month_temporal_study/configs/<ROI>/nsrqa.yaml`). It has the same corruption mix and training recipe as the Lung_L v3 fallback config, with that ROI's anatomy-profile severities.

**Note:** the lungs started from a first-pass severity calibration instead. The fit config allows either starting point.

**End-truncation guard**, the one addition to the lung method:
- **Why:** truncation is a held-out error type. On Esophagus, about 1 in 5 fitted dropouts, and some noise draws (which keep only the largest piece), cut a whole end segment off: HD95 15–109 mm, against a real 95th percentile of 8 mm.
- **What it does:** any draw that shortens the structure's top-to-bottom extent by more than the limit is redrawn, up to 8 times, then left clean.
- **The limit:** the ROI's real 95th-percentile endpoint error (`max_abs_endpoint_error_mm`, at least 3 mm): about 6 mm for Esophagus, 21 mm for Heart.
- **Where:** the guard lives in `training/corruptions/stochastic_region_dropout.redraw_if_truncated` and is used by both the fit (`forced_branch`) and training.
- **Configs:** it is enabled by the fit config's `end_truncation_guard`, which stores `max_end_truncation_mm` in the fitted config. Configs without that key are unchanged.

**Dropout size fix** (2026-11-30), the second addition:
- **The bug:** the seed voxel carries a +4 score boost, so for small removed fractions the seed component's threshold search often jumps from the seed alone straight to a region many times too large. It then kept the 1-voxel seed, and the absolute 0.08 fraction window accepted it.
- **How often:** 1-voxel dropouts were 12% for Lung_R, 31% for Esophagus, 54% for Heart and 87% for Liver.
- **The fix:** the fit config's `dropout_component_calibration` sets:
  - `region_search: priority_flood`, which grows the seed-connected region to the exact target size, highest score first;
  - `removed_fraction_relative_tolerance: 0.5`.
- **Scope:** configs without these keys are unchanged. Lung_L, Lung_R, Heart and Esophagus were fitted and trained without the fix.

**Dropout islands fix** (2026-12-04), the third addition (first found in Lung_R v4b, `LUNG_R_NSRQA_SEVERITY_CALIBRATION.md`):
- **The bug:** some approved masks carry stray islands (Lung_R patient 120: a 530,500-voxel lung plus a 16-voxel island). The remaining-component limit was an absolute 1, so any removal from such a mask was rejected. A seed on an island removed about 1 voxel and failed the depth check.
- **How often:** after 24 rejections the draw reverts to clean. That happened on every dropout draw for those patients: 17% of Lung_L and 21% of Lung_R dropouts, in v1 and v3 alike. The no-op audit fails as a result.
- **The fix:** `dropout_component_calibration` sets:
  - `seed_on_largest_component: true`;
  - `max_extra_remaining_components: 0`, meaning no pieces beyond the mask's own count.
- **Scope:** identical to before on single-piece masks. Configs without the keys are unchanged. Generated configs include it from 2026-12-04 on; earlier fits (every ROI up to v3) were made without it.

To redo an ROI that is already trained (for example with the dropout fix), run a new version next to v1. The fit goes to `*_fit_v3method_v2`, and the studies to `*_family_validated_v2` and `*_ct_contour_nsrqa_v2`:
```bash
VERSION=v2 STAGE=prep  ROI=Heart bash scripts/dino_shape/submit_nsrqa_roi_pipeline.sh
VERSION=v2 STAGE=train ROI=Heart bash scripts/dino_shape/submit_nsrqa_roi_pipeline.sh
```

**Global-offset cap** (opt-in experiment, 2026-12-02):
- **Why:** Liver's real error is below the 1-voxel offset floor (1−Dice p90 0.022), but its fit set the global offset to 1.6–6.6 mm, a 11–35% volume change.
- **Effect seen:** the trained C1I1 then shrinks or inflates whole clean livers (97, 62, 129), which costs it the patient ranking.
- **The setting:** `GLOBAL_OFFSET_MAX_MM` caps the fitted range (`parameter_limits.global_mm` upper). The floor of 1.575 mm stays. Pass it to both stages:
```bash
VERSION=v2 GLOBAL_OFFSET_MAX_MM=2.25 STAGE=prep  ROI=Liver bash scripts/dino_shape/submit_nsrqa_roi_pipeline.sh
VERSION=v2 GLOBAL_OFFSET_MAX_MM=2.25 STAGE=train ROI=Liver bash scripts/dino_shape/submit_nsrqa_roi_pipeline.sh
```

**Data-driven global-offset cap** (opt-in, 2026-12-03). This is the Liver cap turned into a rule that every ROI gets, using training data only:
- **The rule:** before the search, apply the offset to every training mask over a grid of magnitudes, from the 1-voxel floor up to the configured upper bound in 0.075 mm steps. Record each mask's changed fraction, the larger of inward and outward. The cap is the largest magnitude whose median changed fraction stays within the real training P95 of `changed_fraction_gt`.
- **If even the floor is too large:** the offset is pinned at the floor, as Lung_L's own fit chose.
- **Outputs:** `global_offset_cap.json` and `global_offset_cap_cases.csv` in the fit directory, plus the cap in `effective_parameter_limits.json`.
- **Real training P95 changed fraction:** Liver 0.057, Lung_L 0.081, Heart 0.176, Esophagus 0.496.
- **Scope:** configs without `global_offset_cap` are unchanged.
```bash
VERSION=v3 GLOBAL_OFFSET_RULE=1 STAGE=prep  ROI=Liver bash scripts/dino_shape/submit_nsrqa_roi_pipeline.sh
VERSION=v3 GLOBAL_OFFSET_RULE=1 STAGE=train ROI=Liver bash scripts/dino_shape/submit_nsrqa_roi_pipeline.sh
```

**Contour token masking** (experiment, 2026-12-08; `scripts/dino_shape/submit_ct_contour_token_mask.sh`):
- **Why:** C1I1 can reproduce its input and lean little on the CT. The early-fusion mask stem learned to copy the input outright, and extra lung that looks plausible on CT is never trimmed.
- **What it does:** during training only, whole 16³ contour patches are hidden, so the decoder must rebuild them from the CT.
  - The patches are seeded on boundary tokens, or on the corrupted region for half the masked cases, then grown into 1³ or 3³ token blocks.
  - They are erased in the input contour (set to 0.5) *before* 3DINO, because its global attention would otherwise leak them through neighbouring tokens. Their tokens are then replaced by a learned mask token.
  - Only cases with CT present are masked, and half of those by default.
  - Evaluation is unchanged: nothing is masked at test time.
- **Config:** `image_conditioning.contour_token_mask` (`models/dino_shape/dino_image_contour_autoencoder.py`). Without it, the model and checkpoints are unchanged.
- **The run:** retrains C1I1 from the v3 study's own configs with masking added (arm `C1I1t`). It is then compared with C1I1 and C0I0 by region detection.
- **Training check:** `train_token_mask_*` columns in `epoch_timing.csv` show the masked-case share, hidden tokens per case and the boundary share hidden.
- **Per ROI:** region-truth settings follow the registry profile. Medium tubular ROIs (Esophagus) mask single tokens only by default: one 16³ patch (~24 mm) already spans the structure.
```bash
for R in Lung_L Lung_R Heart Liver Esophagus; do ROI=$R bash scripts/dino_shape/submit_ct_contour_token_mask.sh; done
```
- **Result (Lung_L/Lung_R, 2026-12-10):** neutral. Ranking and clinical-flag AP were unchanged, there were small localisation gains (Lung_L deep-error recall +0.05), extra lung was still not trimmed, and the drop with the CT turned off was the same as C1I1's.

**Cross-attention fusion** (experiment, 2026-12-14; `scripts/dino_shape/submit_ct_contour_crossattn.sh`):
- **Why:** the gated fusion mixes CT and contour tokens at the same position only, and 3DINO's own attention runs within one scan. Contour tokens cannot reach CT evidence a few tokens away from the edge, such as the superior end of the heart.
- **What it does:** `image_conditioning.fusion: cross_attn`.
  - Contour tokens query all CT tokens of the crop, through 2 pre-norm blocks with 8 heads, width 256, and a 3D sine/cosine position code.
  - The result is added through a zero-initialised per-channel `gamma`, so training starts from the contour-only model.
  - With the CT absent, the attention contribution is off.
- **The run:** retrains C1I1 from the v3 study's own configs with only the fusion changed (arm `C1I1x`). It is then compared with C1I1 and C0I0 by region detection.
- **Mechanism check** (`image_guidance.csv`, validation, boundary query tokens):
  - `attn_mean_distance_tokens` against `attn_uniform_distance_tokens`;
  - `attn_local_mass` (attention share within the 3×3×3 token neighbourhood);
  - `attn_entropy_norm`;
  - `fusion_gamma_abs_mean`.
  A mean distance near 0 with local mass near 1 means attention is acting like the gate.
```bash
for R in Heart Lung_L Lung_R; do ROI=$R bash scripts/dino_shape/submit_ct_contour_crossattn.sh; done
```
- **Result (2026-12-15): no gain over C1I1.**

  | | C1I1x vs C1I1 |
  |---|---|
  | Lung_L | AP 0.76 vs 0.71 (CI touches 0, 2/3 seeds); clinical-flag AP 0.75 vs 0.70 |
  | Lung_R | region recall +0.05 (3/3 seeds), but false regions per case +0.14 (0.47 vs 0.33); AP 0.51 vs 0.52 |
  | Heart | still no signal: ρ −0.13; clinical-flag AP 0.33 vs 0.40 |
  | Extra lung | still not trimmed |

  - **Attention:** it is not local. The mean distance on boundary tokens equals the uniform value (Lung_L 6.79 vs 6.78 tokens, Heart 5.28 vs 5.31), with under 3% of attention in the 3×3×3 neighbourhood, and gamma stays about 0.01–0.02.
  - **Reading:** the CT is used as a global summary, so in practice the model behaves like the gate. A local window or distance bias would be the next variant, but only a small gain is expected.

**SpinalCord** (2026-12-15):
- **Why:** after Lung_L it has the most clinical P flags. Month 2 has 10 of 35, the most of any ROI; Month 3 has 7 of 57. Month 1 has none for any ROI, because the workbook has no Month-1 rows.
- **Data:** the all-ROI crop is 96×96×192 (288 mm in z), centred on the centroid. Approved cords span 222–492 mm (median 342), so most are clipped, and clipping hides exactly the S/I extent errors that drive the clinical flags. The pipeline therefore uses the existing coverage-safe study `spinalcord_large_fov_month_temporal_NSRQA_study`:
  - crop 96×128×384 (576 mm in z), centred on the approved bounding-box midpoint;
  - the same planned month-temporal split (52/14/57 patients with a cord);
  - every approved cord fully inside the crop (`manifests/spinalcord_large_fov_coverage_audit.csv`).
  This is `DATA_STUDY_BY_ROI` in `analysis.make_roi_pipeline_configs`. The Month3 autoseg crops and the crop audit use the same bounding-box centring (`CENTER_METHOD=bbox_midpoint`).
- **Region truth:** the `thin_tubular` profile (`REGION_PROFILE_BY_ROI`):
  - truth depth 2.25 mm, which excludes 1-voxel jitter but keeps end segments;
  - region core ≥ 0.1 mL, positive ≥ 0.3 mL (about a 1 cm missing or extra segment);
  - score depths 1.5–3.75 mm.
  These values are provisional: check them against the error fields after prep. The registry's `thin_branching` profile still drives the corruption severities.
- **Truncation guard:** enabled as for every ROI. Its limit is the cord's real p95 endpoint error.
- **Earlier result:** the old contour-only NSR-QA on the same large-FOV data had no ranking signal (Spearman ρ 0.01–0.17).
```bash
STAGE=prep ROI=SpinalCord VERSION=v3 GLOBAL_OFFSET_RULE=1 bash scripts/dino_shape/submit_nsrqa_roi_pipeline.sh
```
- **v3 prep check:** no clipped crops; all 57 Month-3 autoseg crops OK. But the v3 corruptions never cut an end: synthetic HD99 ≤ ~4 mm, against a real P90 of 36 mm. In 15 of 52 training cases the autoseg stops 15–48 mm short at the inferior end. Superior errors are ≤ 4.5 mm. One case runs 39 mm past the inferior end.

**Endpoint branch `endpoint_si` (S/I crop / extension), v4** (2026-12-15). Opt-in with `ENDPOINT_CORRUPTION=1`; off for every other run.
- **Corruption:** `training/corruptions/endpoint_si.py`. Four events:
  - inferior crop and superior crop: whole axial slices removed from one end;
  - inferior extension and superior extension: the end cross-section copied outward.

  The anatomical side comes from the image direction (`inferior_is_low_z`). Cropping keeps at least half of the S/I extent.
- **Fit** (`calibrate_endpoint_from_real` in the severity fit). It runs before the multiplier search and uses the same principle, realized-quantile matching to the real training errors, separately per direction:
  - **Event:** a real endpoint error ≥ 6 mm (error-field `inferior_missing_mm` etc.).
  - **Branch weight:** share of training cases with an event ÷ the non-clean probability. The five original branches keep their relative weights and share the rest.
  - **Event shares:** proportional to the real counts, each at least 10% of the branch.
  - **Length range:** the uniform [lo, hi] mm per event whose realized lengths best match the real P25/P50/P75/P90. Events with fewer than 3 real cases use a 6–45 mm prior.
  - **Multiplier search:** then runs with the branch in the mixture, so the warp, noise and offset severities adjust to what endpoint_si already covers.
  - **Truncation guard:** other branches may shorten an end by at most 6 mm.
  - **Dropout targets:** come from missing components that do not touch an S/I end. If too few remain, the unfiltered targets are kept and this is recorded.
- **Expected for SpinalCord:**
  - prevalence 16/52, so about 38% of non-clean draws are endpoint draws;
  - within the branch, about 70% inferior crop and 10% each for the other three events.
- **Outputs:**
  - `endpoint_calibration.json` and `endpoint_length_fit.csv` in the fit directory, plus a section in `report.md`;
  - example-bank files `corrupted_input_endpoint_<event>_patient_<id>.nii.gz`, shown in `TrainingCorruptionExampleViewer`.
- **Prepare:** accepts this one change to the frozen mixture (the five original branches scaled by one common factor, plus endpoint_si) and keeps it in the arm configs.
```bash
ENDPOINT_CORRUPTION=1 STAGE=prep ROI=SpinalCord VERSION=v4 GLOBAL_OFFSET_RULE=1 bash scripts/dino_shape/submit_nsrqa_roi_pipeline.sh
```
The train stage now only reads the settings (`--print-only`) and never rewrites the fit config.

To refit an already prepared ROI (before training):
```bash
REFIT=1 STAGE=prep ROI=Esophagus bash scripts/dino_shape/submit_nsrqa_roi_pipeline.sh
```

`train` (GPU) runs, for each seed:
1. Train and evaluate C1I1 and C0I0: on Month3 autoseg, on the clean approved contour, and C1I1 with the CT off.
2. Per-seed scoring and depth calibration (`<roi>_ct_contour_nsrqa_v1/evaluations_floor_corrected/seed<S>*`).

Then pooled region detection, with and without `EXCLUDE`, writes `region_detection{,_assessable}`.

`ablate` (GPU, 2026-12-16; `scripts/dino_shape/submit_nsrqa_complete_ablation.sh`) completes the corruption × CT 2×2 on a study that `train` ran with the core design:
- **Why:** the first Lung_L / Lung_R ablation (`*_ct_contour_nsrqa_v1`) used the older corruption fits. The v3 studies have only C1I1 and C0I0, and Lung_R's C0I0 clinical-flag AP moved 0.55 → 0.42 with retraining alone, so the 2×2 needs redoing with the v3 corruption.
- **What it trains:** only the missing arms, from the configs the core prepare already wrote (same fitted corruption, same seeds):
  - C1I0 (`nsrqa_corruption`, contour study);
  - C0I1 (`ct_contour_no_corruption`) plus its CT-absent evaluation;
  - ct_only (`ct_only_segmenter`).

  C1I1 and C0I0 are reused unchanged. Arms that already have a checkpoint or evaluation are skipped, so a rerun picks up only what failed.
- **Scoring:** per seed, the postprocess runs with `DESIGN=full`, giving `seed<S>_ablation`. The core `seed<S>` and `seed<S>_depth_sweep` are first copied to `*_core`, because the full rerun rewrites them (the C1I1 and C0I0 numbers do not change).
- **Outputs:** five-arm region detection goes to `region_detection_full`, leaving the core `region_detection` untouched. Seed pooling goes to `ablation_seeds`.
```bash
DRY_RUN=1 STAGE=ablate ROI=Lung_L VERSION=v3 bash scripts/dino_shape/submit_nsrqa_roi_pipeline.sh   # plan only
STAGE=ablate ROI=Lung_L VERSION=v3 bash scripts/dino_shape/submit_nsrqa_roi_pipeline.sh
STAGE=ablate ROI=Lung_R VERSION=v3 bash scripts/dino_shape/submit_nsrqa_roi_pipeline.sh
```

To see what a model changes on chosen cases (false alarms, missed errors), use `jobs/export_change_overlays.job` (`analysis/export_change_overlays.py`). It writes:
- PNG overlays;
- NIfTIs for 3D Slicer / ITK-SNAP;
- a per-region table: trim or grow, depth, HU, share in true error, share also changed on the approved input, and overlap with the patient's other approved ROIs.

The defaults are the Liver v1 false alarms; pass `ROI`, `STUDY`, `PATIENTS`, `T` and `MIN_REGION_ML` for others.

To score the trained studies against the clinical MAD-based OOD definition instead of the depth-matched truth, use `jobs/mad_ood_eval.job` (`analysis/mad_ood_eval.py`). It works in three steps:
1. Month-1 limits per ROI for DSC and HD95: s = 1.4826·MAD, floored at the P25 across the thorax ROIs. DSC limits are [x̃−5s, x̃+3s] and HD95 limits [x̃−3s, x̃+5s].
2. Month-3 OOD flags.
3. Ranking of the flagged cases by each study's deep-change score: AP, precision/recall@k, and C1I1−C0I0 with a paired bootstrap.

## PatchCore baseline (`analysis/patchcore_ct_contour.py`, 2026-12-15)

A no-training baseline that runs on an already trained CT + contour study. It uses the same frozen 3DINO, the same Month-3 crops and the same depth-matched truth.
- **Memory bank:** CT and contour token features (24 mm tokens) of the approved training1 contours. Only tokens within 2 tokens of the contour and inside the scan FOV are kept.
- **Two scores per token:**
  - `PC`: joint PatchCore, the nearest-neighbour distance of the concatenated [CT; contour] feature.
  - `PCc`: CT-conditioned. Take the 10 bank tokens with the most similar CT, then score the query contour's distance to the closest of their contours. It asks "is this contour unusual given this CT?", so unusual CT alone does not score.
- **Token threshold:** the P99 of the approved validation1 tokens. These are held out from the bank, and no Month-3 data is used.
- **Patient score:** anomaly mass, the sum of the excess over the threshold.
- **Regions:** connected anomalous tokens. A true region counts as detected when ≥ `detect_frac` of its deep core lies in anomalous tokens. A model region counts as correct if it touches true error, which is looser than the trained arms' rule because a token is 24 mm.
- **Compared with:** C1I1 and C0I0 from the study's `region_detection/seed<S>/per_case.csv`, scored with the same functions, plus clinical-flag AP. PatchCore minus C1I1 uses a paired bootstrap.
```bash
ROI=Lung_L STUDY=/scratch/shaohan/contour_QA/lung_l_ct_contour_nsrqa_v1 bash scripts/dino_shape/submit_patchcore.sh
```
Output: `<study>/evaluations_floor_corrected/patchcore/` (`report.md`, `summary.csv`, `effects.csv`, `per_case.csv`, `regions.csv`, per-case token score maps).

## Truth settings by anatomy profile (`analysis/make_roi_pipeline_configs.py`)

| Profile | Truth / score depth | Region core | Positive patient | Min component | Score depth grid |
|---|---|---|---|---|---|
| large_solid (Lung, Heart, Liver, Stomach) | 4.5 mm | 0.5 mL | 2.0 mL | 0.05 mL | 3–7.5 mm |
| medium_tubular (Esophagus, Trachea, Aorta, …) | 3.0 mm | 0.1 mL | 0.5 mL | 0.02 mL | 1.5–4.5 mm |

Thin and branching ROIs (Bronchus, Carina, brachial plexus, SpinalCord) are refused for now. At 1.5 mm voxels, "deep change" barely exists in them, and SpinalCord has its own large-FOV preparation.
