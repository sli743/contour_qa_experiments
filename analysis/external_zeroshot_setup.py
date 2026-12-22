#!/usr/bin/env python3
"""Set up a zero-shot NSR-QA evaluation of already trained models on external data.

For each seed, finds the trained C1I1 (CT study, arm ct_contour_corruption) and C0I0
(contour study, arm no_corruption) checkpoints from the studies' experiment manifests,
copies their configs into the external study (spatial_conditioning.raw_data_root, if used,
points at the external raw root) and writes experiment_manifest_seed<S>.csv in the layout
scripts/dino_shape/run_lung_l_nsrqa_corruption_ablation_eval_task.sh reads. The arm names
are the postprocess ones (ct_contour_corruption, contour_only_no_corruption), so
analysis.score_nsrqa_floor_corrected and analysis.region_detection_ct run on the external
study's evaluations/ directly.

Nothing is retrained: weights, corruption fit and crop geometry are the site's.

    python -m analysis.external_zeroshot_setup --roi Lung_L \
        --ct-study /scratch/shaohan/contour_QA/lung_l_ct_contour_nsrqa_v3 \
        --contour-study /scratch/shaohan/contour_QA/lung_l_nsrqa_month_temporal_family_validated_v3 \
        --ext-root /scratch/shaohan/external/lctsc --split-yaml /scratch/shaohan/external/lctsc/split_all_test.yaml \
        --study-root /scratch/shaohan/contour_QA/lctsc_lung_l_zeroshot_v3 --seeds 91 92 93
Prints PATIENT_IDS=... and TEMPLATE=... for the job script.
"""
from __future__ import annotations

import argparse
import csv
import json
import shlex
from pathlib import Path

import yaml

ARMS = {  # output arm name -> (source study key, source manifest arm)
    "ct_contour_corruption": ("ct", "ct_contour_corruption"),
    "contour_only_no_corruption": ("contour", "no_corruption"),
}


def manifest_row(study: Path, arm: str, seed: str) -> dict:
    for name in (f"experiment_manifest_seed{seed}.csv", "experiment_manifest.csv"):
        path = study / name
        if not path.is_file():
            continue
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["arm"] == arm and str(row["seed"]) == seed:
                    return row
    raise SystemExit(f"no {arm} seed {seed} in {study}/experiment_manifest*.csv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roi", required=True)
    ap.add_argument("--ct-study", required=True)
    ap.add_argument("--contour-study", required=True)
    ap.add_argument("--ext-root", required=True, help="external raw root (images/, labels-approved/, labels-autoseg/)")
    ap.add_argument("--split-yaml", required=True, help="patients to evaluate = its month3 list")
    ap.add_argument("--study-root", required=True)
    ap.add_argument("--seeds", nargs="+", default=["91", "92", "93"])
    args = ap.parse_args()

    studies = {"ct": Path(args.ct_study), "contour": Path(args.contour_study)}
    ext = Path(args.ext_root).resolve()
    root = Path(args.study_root)
    (root / "configs").mkdir(parents=True, exist_ok=True)

    split = yaml.safe_load(Path(args.split_yaml).read_text(encoding="utf-8"))
    pids = [str(p) for p in (split.get("month3") or [])]
    have = [p for p in pids
            if (ext / "labels-approved" / f"patient{p}_{args.roi}_approved.nii.gz").is_file()
            and (ext / "labels-autoseg" / f"patient{p}_{args.roi}_autoseg.nii.gz").is_file()]
    if not have:
        raise SystemExit(f"no {args.roi} approved + autoseg pairs under {ext}")

    template = None
    sources = []
    for seed in [str(s) for s in args.seeds]:
        rows = []
        for idx, (out_arm, (key, src_arm)) in enumerate(ARMS.items()):
            src = manifest_row(studies[key], src_arm, seed)
            ckpt = Path(src["checkpoint"])
            if not ckpt.is_file():
                raise SystemExit(f"missing checkpoint {ckpt}")
            cf = yaml.safe_load(Path(src["config"]).read_text(encoding="utf-8"))
            if (cf.get("data") or {}).get("roi_name") not in (None, args.roi):
                raise SystemExit(f"{src['config']} is for {cf['data']['roi_name']}, not {args.roi}")
            sc = cf.get("spatial_conditioning") or {}
            if sc.get("enabled"):
                sc["raw_data_root"] = str(ext)
            cfg_out = root / "configs" / f"{out_arm}_seed{seed}.yaml"
            cfg_out.write_text(yaml.safe_dump(cf, sort_keys=False), encoding="utf-8")
            if template is None:
                found = sorted(Path(cf["data"]["test_label_dir"]).glob("*.nii.gz"))
                if found:
                    template = found[0]
            rows.append({"task_index": idx, "arm": out_arm, "seed": seed, "config": str(cfg_out),
                         "experiment_name": f"{args.roi.lower()}_{out_arm}_seed{seed}_zeroshot",
                         "model_dir": src["model_dir"], "checkpoint": str(ckpt)})
            sources.append({"arm": out_arm, "seed": seed, "source_config": src["config"], "checkpoint": str(ckpt)})
        with (root / f"experiment_manifest_seed{seed}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if template is None:
        raise SystemExit("no preprocessed test label found to take the crop grid from")

    meta = {"roi": args.roi, "ext_root": str(ext), "split_yaml": args.split_yaml,
            "ct_study": str(studies["ct"]), "contour_study": str(studies["contour"]),
            "n_patients": len(have), "missing_pairs": sorted(set(pids) - set(have)),
            "crop_template": str(template), "models": sources}
    (root / "zeroshot_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"PATIENT_IDS={shlex.quote(','.join(have))}")
    print(f"TEMPLATE={shlex.quote(str(template))}")


if __name__ == "__main__":
    main()
