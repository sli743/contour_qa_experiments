"""Write the per-ROI configs of the generic NSR-QA pipeline (any ROI in the registry).

The pipeline is the Lung_L/Lung_R one, unchanged in method:
  error-field characterization (training1 only) -> realized-severity fit (Lung_L v3
  method) -> contour-only study prepare -> CT + contour study.

Two configs are derived from the Lung_R copies, which are themselves the Lung_L
settings with only data paths changed:
  configs/dino_shape/lung_r_error_field_characterization.yaml
  configs/dino_shape/lung_r_nsrqa_synthetic_severity_fit_v3method.yaml
Only roi, names, data paths and output directories are replaced.

Starting config of the fit: the ROI's month-temporal all-ROI NSR-QA config
(<temporal study>/configs/<ROI>/nsrqa.yaml). It has the same corruption mixture
and training recipe as the Lung_L v3 fallback config, with the ROI's anatomy-profile
severities; the fit's multiplier search starts from those. (The lungs started from a
first-pass severity calibration instead; the fit config allows either.)
The fit config also enables the end-truncation guard, the only addition to the lung
method: draws that cut an S/I end segment off (held-out truncation) are redrawn.

--endpoint-corruption (opt-in, any ROI) adds the endpoint_si branch (S/I crop / extension,
fitted per direction from the real endpoint errors; training/corruptions/endpoint_si.py).

SpinalCord (REGION_PROFILE_BY_ROI, DATA_STUDY_BY_ROI): data and Month3 autoseg crops come
from the coverage-safe large-FOV study (96x128x384, bounding-box midpoint centring; the
all-ROI 288 mm crop clips most cords), and region truth uses the thin_tubular profile.

Prints shell assignments (GROUP, PROFILE, DATA_STUDY, CENTER_METHOD, the profile's
region-truth settings and config paths) for the driver script to eval.

  python -m analysis.make_roi_pipeline_configs --roi Heart --scratch /scratch/shaohan/contour_QA
"""
from __future__ import annotations

import argparse
import shlex
from pathlib import Path

import yaml

EF_TEMPLATE = "configs/dino_shape/lung_r_error_field_characterization.yaml"
FIT_TEMPLATE = "configs/dino_shape/lung_r_nsrqa_synthetic_severity_fit_v3method.yaml"
REGISTRY = "configs/dino_shape/all_roi_nsrqa_registry.yaml"

# Depth-matched truth and score grids by anatomy profile. Large solid = the lung
# settings. Medium tubular structures are ~15-25 mm across, so a 4.5 mm-deep core
# would almost never exist: 3 mm (2 voxels), smaller regions and positives.
PROFILE_SETTINGS = {
    "large_solid": {"TRUTH_T": 4.5, "MIN_REGION_ML": 0.5, "POSITIVE_ML": 2.0, "MIN_COMPONENT_ML": 0.05,
                    "DEPTHS": "3,4.5,5.25,6,7.5"},
    "medium_tubular": {"TRUTH_T": 3.0, "MIN_REGION_ML": 0.1, "POSITIVE_ML": 0.5, "MIN_COMPONENT_ML": 0.02,
                       "DEPTHS": "1.5,2.25,3,3.75,4.5"},
    # Unbranched thin tube (spinal cord, ~10-15 mm across, radius 5-7 mm). A 2.25 mm core
    # excludes 1-voxel boundary jitter (depth <= 1.5 mm) but keeps end-segment errors, whose
    # depth reaches the cord radius. Region core >= 0.1 mL ~ 2-3 mm of cord core; positive
    # >= 0.3 mL ~ a 1 cm missing/extra segment. Provisional: check against the error fields.
    "thin_tubular": {"TRUTH_T": 2.25, "MIN_REGION_ML": 0.1, "POSITIVE_ML": 0.3, "MIN_COMPONENT_ML": 0.01,
                     "DEPTHS": "1.5,2.25,3,3.75"},
}

# Region-truth profile where the registry's corruption profile does not fit: the registry
# lumps SpinalCord with the branching airways (thin_branching), but for region truth it is
# a single unbranched tube. Carina (2027-01-02 audit, carina_small_roi_audit_v1): ~13 mL of
# distal trachea + both main bronchi (15-20 mm airways, ~60x29x48 mm); its real errors are
# 20-30 mm end segments (extra 4-10 mL), so the medium_tubular truth (3 mm core, 0.5 mL
# positive) fits. Run as a 1.5 mm negative control: flags are clinician-shortened carinas.
# Other thin_branching ROIs (Bronchus, brachial plexus) stay unsupported.
REGION_PROFILE_BY_ROI = {"SpinalCord": "thin_tubular", "Carina": "medium_tubular"}

# ROIs whose all-ROI temporal crops clip the structure: use a coverage-safe study with the
# same month-temporal split instead (data paths, Month3 autoseg crops) and its centring.
# SpinalCord: the all-ROI crop is 96x96x192 (288 mm in z) on the centroid, but approved
# cords span 222-492 mm (median 342); the large-FOV study uses 96x128x384 (576 mm) on the
# bounding-box midpoint, and every approved cord lies fully inside
# (manifests/spinalcord_large_fov_coverage_audit.csv).
DATA_STUDY_BY_ROI = {"SpinalCord": ("spinalcord_large_fov_month_temporal_NSRQA_study", "bbox_midpoint")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roi", required=True)
    ap.add_argument("--scratch", default="/scratch/shaohan/contour_QA")
    ap.add_argument("--temporal-study", default="/scratch/shaohan/contour_QA/all_roi_NSRQA_month_temporal_study")
    ap.add_argument("--registry", default=REGISTRY)
    ap.add_argument("--fit-suffix", default="v3method")
    ap.add_argument("--global-offset-max-mm", type=float, default=None,
                    help="opt-in cap on the fitted global boundary offset (parameter_limits.global_mm upper). "
                         "For ROIs whose real error is below the 1-voxel offset floor (Liver: 1-Dice p90 0.022 "
                         "vs 11-35%% volume change from the fitted 1.6-6.6 mm offset)")
    ap.add_argument("--global-offset-cap-rule", action="store_true",
                    help="data-driven cap on the global offset, from training data only: the largest magnitude "
                         "whose median realized changed fraction on the training masks stays within the real "
                         "P95 changed_fraction_gt; pinned at the 1-voxel floor if even that is too large")
    ap.add_argument("--min-dropout-cases", type=int, default=None,
                    help="opt-in: minimum number of training cases with a real penetrating missing component "
                         "the dropout fit needs (fit template default 8). For ROIs whose autoseg rarely "
                         "under-segments (A_Aorta: 7)")
    ap.add_argument("--no-data-override", action="store_true",
                    help="use --temporal-study even for ROIs listed in DATA_STUDY_BY_ROI")
    ap.add_argument("--endpoint-corruption", action="store_true",
                    help="add the endpoint_si branch (S/I crop / extension), fitted per direction from the "
                         "ROI's real endpoint errors (fit config endpoint_corruption). Off by default")
    ap.add_argument("--print-only", action="store_true",
                    help="print the shell assignments without (re)writing the configs (train stage)")
    args = ap.parse_args()

    roi, roi_lc = args.roi, args.roi.lower()
    scratch = Path(args.scratch)
    reg = yaml.safe_load(Path(args.registry).read_text(encoding="utf-8"))
    if roi not in reg["rois"]:
        raise SystemExit(f"{roi} is not in {args.registry}")
    group, profile = reg["rois"][roi]["data_group"], reg["rois"][roi]["profile"]
    region_profile = REGION_PROFILE_BY_ROI.get(roi, profile)
    if region_profile not in PROFILE_SETTINGS:
        raise SystemExit(f"{roi}: profile {profile} has no region-truth settings yet "
                         f"(supported: {', '.join(PROFILE_SETTINGS)}); thin structures are left out on purpose")

    data_study, center_method = Path(args.temporal_study), "foreground_centroid"
    if roi in DATA_STUDY_BY_ROI and not args.no_data_override:
        name, center_method = DATA_STUDY_BY_ROI[roi]
        data_study = scratch / name
    start = data_study / "configs" / roi / "nsrqa.yaml"
    if not start.is_file():
        raise SystemExit(f"missing {start}: prepare the month-temporal all-ROI study first")
    start_cfg = yaml.safe_load(start.read_text(encoding="utf-8"))
    data = start_cfg["data"]
    if data.get("roi_name") not in (None, roi):
        raise SystemExit(f"{start} is for {data.get('roi_name')}, not {roi}")

    ef_dir = scratch / f"{roi_lc}_error_field_characterization_v1"
    fit_dir = scratch / f"{roi_lc}_nsrqa_synthetic_severity_fit_{args.fit_suffix}"
    out = {"GROUP": group, "PROFILE": region_profile, "START_CONFIG": str(start),
           "DATA_STUDY": str(data_study), "CENTER_METHOD": center_method,
           "EF_CONFIG": str(ef_dir / "config.yaml"), "EF_DIR": str(ef_dir),
           "FIT_CONFIG": str(fit_dir / "config.yaml"), "FIT_DIR": str(fit_dir),
           "ENDPOINT": int(args.endpoint_corruption), **PROFILE_SETTINGS[region_profile]}
    if args.print_only:
        for k, v in out.items():
            print(f"{k}={shlex.quote(str(v))}")
        return
    for d in (ef_dir, fit_dir):
        d.mkdir(parents=True, exist_ok=True)

    ef = yaml.safe_load(Path(EF_TEMPLATE).read_text(encoding="utf-8"))
    ef.update({"experiment_name": f"{roi_lc}_error_field_characterization_v1", "roi": roi,
               "output_dir": str(ef_dir)})
    ef_path = ef_dir / "config.yaml"
    ef_path.write_text(yaml.safe_dump(ef, sort_keys=False), encoding="utf-8")

    fit = yaml.safe_load(Path(FIT_TEMPLATE).read_text(encoding="utf-8"))
    fit.update({"experiment_name": f"{roi_lc}_nsrqa_synthetic_severity_fit_{args.fit_suffix}", "roi": roi,
                "initial_training_config": str(start), "fallback_training_config": str(start),
                "error_field_root": str(ef_dir)})
    fit["data"] = {"train_label_dir": data["train_label_dir"], "train_ct_dir": data["train_ct_dir"]}
    # Truncation is a held-out error type; on tubular ROIs dropout / noise can cut an
    # end segment off. Reject draws that shorten the S/I extent by more than the ROI's
    # real p95 endpoint error (no effect where corruptions never do that).
    fit["end_truncation_guard"] = {"enabled": True, "quantile": 0.95, "min_mm": 3.0, "max_redraws": 8}
    # Dropout fix: the threshold search could return the 1-voxel seed, which the absolute
    # 0.08 fraction window accepted (87% of Liver draws, 54% Heart). Grow the region to
    # the exact target size and check it relative to the target instead.
    # Islands fix (Lung_R v4b): approved masks with stray islands rejected every dropout draw
    # (17-21% of lung dropouts reverted to clean). The component limit was an absolute 1, and a
    # seed on an island removed ~1 voxel. Seed on the largest piece and allow no pieces beyond
    # the mask's own count. Identical to before on single-piece masks.
    fit.setdefault("dropout_component_calibration", {}).update(
        {"region_search": "priority_flood", "removed_fraction_relative_tolerance": 0.5,
         "seed_on_largest_component": True, "max_extra_remaining_components": 0})
    if args.min_dropout_cases is not None:
        if args.min_dropout_cases < 5:
            raise SystemExit("--min-dropout-cases below 5 leaves too few cases for the p10/p90 targets")
        fit["dropout_component_calibration"]["minimum_component_cases"] = int(args.min_dropout_cases)
    if args.global_offset_max_mm is not None:
        lo = float(fit["parameter_limits"]["global_mm"][0])
        fit["parameter_limits"]["global_mm"] = [lo, float(args.global_offset_max_mm)]
    if args.global_offset_cap_rule:
        fit["global_offset_cap"] = {"enabled": True, "metric": "changed_fraction_gt", "quantile": 0.95,
                                    "case_statistic": "median", "step_mm": 0.075}
    if args.endpoint_corruption:
        # S/I crop / extension branch (training/corruptions/endpoint_si.py). An event is a
        # real endpoint error >= 6 mm (4 slices; shorter differences stay with the surface
        # branches, and the guard keeps those from cutting more). Every event keeps >= 10%
        # of the branch so rare directions are still trained; events with < 3 real cases
        # use the prior range 6-45 mm (SpinalCord real ends: 9-48 mm). Cropping keeps at least
        # half of the S/I extent.
        fit["endpoint_corruption"] = {
            "enabled": True, "min_event_mm": 6.0, "event_floor_share": 0.10, "max_branch_share": 0.6,
            "min_events_for_fit": 3, "max_fraction_of_length": 0.5,
            "quantiles": [0.25, 0.5, 0.75, 0.9], "draws_per_candidate": 4000,
            "prior_length_mm": {e: [6.0, 45.0] for e in
                                ("inferior_missing", "superior_missing", "inferior_excess", "superior_excess")},
        }
        # End-touching missing components are end crops now; dropout fits the others.
        fit["dropout_component_calibration"]["exclude_end_components"] = True
    fit["output"] = {"directory": str(fit_dir),
                     "recommended_experiment_name": f"dino_shape_stochastic_region_dropout_{roi}_metric_fit_{args.fit_suffix}"}
    fit_path = fit_dir / "config.yaml"
    fit_path.write_text(yaml.safe_dump(fit, sort_keys=False), encoding="utf-8")

    for k, v in out.items():
        print(f"{k}={shlex.quote(str(v))}")


if __name__ == "__main__":
    main()
