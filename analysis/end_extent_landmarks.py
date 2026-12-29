"""Step 0 of an extent check: is an ROI's end drawn at a consistent anatomical level?

Motivation (A_Aorta v3, 2026-12-28): the two large clinically flagged aorta errors
(Month3 154, 100) are 31-36 mm of extra autoseg below the approved inferior end, and
the denoising QA ranks them 12-24 of 56 because Months 1+2 have no end errors to fit.
An extent check would instead learn where approved ends sit relative to anatomy and
flag autosegs that stop outside that range. That only works if the approved end
follows anatomy. This script measures it, per end, against landmarks from other
contours on the same scan and against the edge of the scan itself:

  * approved / autoseg end (S/I, mm) and end difference (true end error);
  * distance from each end to the scan edge (does the ROI simply run to the image edge?);
  * offsets "beyond" each landmark (mm, + = further toward that end), landmarks taken
    from the autoseg (what a QA tool would have) and from the approved contours;
  * Months 1+2: spread of the approved offset (median, IQR, robust SD) per landmark;
  * Month3: a robust z of the AUTOSEG offset against the Months 1+2 approved
    distribution (the candidate extent score), and its ranks for the cases with a
    real end error >= --end-error-mm.

Clinical flags are not read here (they stay local); join them to end_extent_per_case.csv.
Labels are read from the raw data; only the header of the CT is read (scan extent).

  python -m analysis.end_extent_landmarks --roi A_Aorta --end inferior \
      --output-dir /scratch/shaohan/contour_QA/a_aorta_end_extent_v1
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import SimpleITK as sitk

from analysis.characterize_lung_error_fields import build_temporal_split
from analysis.superior_end_convention import auc, extent, label_path, md_table, q, read_mask

# end -> {landmark name: (ROI, feature of its S/I extent)}
LANDMARKS = {
    "inferior": {
        "lung_l_bottom": ("Lung_L", "bottom"),
        "lung_r_bottom": ("Lung_R", "bottom"),
        "liver_top": ("Liver", "top"),
        "heart_bottom": ("Heart", "bottom"),
        "esophagus_bottom": ("Esophagus", "bottom"),
        "stomach_top": ("Stomach", "top"),
    },
    "superior": {
        "lung_l_top": ("Lung_L", "top"),
        "lung_r_top": ("Lung_R", "top"),
        "carina_centroid": ("Carina", "centroid"),
        "trachea_top": ("Trachea", "top"),
        "heart_top": ("Heart", "top"),
    },
}
# slice area that counts toward the ROI's own extent (mm2); thin ROIs need a lower bar
MIN_AREA_BY_ROI = {"A_Aorta": 100.0, "SpinalCord": 20.0, "Esophagus": 30.0}


def scan_z_range(path: Path):
    r = sitk.ImageFileReader()
    r.SetFileName(str(path))
    r.ReadImageInformation()
    sx, sy, sz = r.GetSize()
    img = sitk.Image([1, 1, 1], sitk.sitkUInt8)
    img.SetOrigin(r.GetOrigin()); img.SetSpacing(r.GetSpacing()); img.SetDirection(r.GetDirection())
    zs = [img.TransformContinuousIndexToPhysicalPoint(((sx - 1) / 2, (sy - 1) / 2, float(k)))[2] for k in (0, sz - 1)]
    return float(min(zs)), float(max(zs)), float(r.GetSpacing()[2])


def beyond(z_end: float, z_ref: float, end: str) -> float:
    """mm by which z_end lies further toward `end` than z_ref (LPS z, superior positive)."""
    return (z_ref - z_end) if end == "inferior" else (z_end - z_ref)


def one_case(args) -> Dict:
    pid, split, cohort, root, roi, ends, min_area = args
    row: Dict = {"patient_id": pid, "split": split, "cohort": cohort}
    try:
        for kind in ("approved", "autoseg"):
            p = label_path(root, pid, roi, kind)
            if not p.is_file():
                row["status"] = f"missing {kind}"
                return row
            e = extent(*read_mask(p), min_area)
            if e is None:
                row["status"] = f"empty {kind}"
                return row
            row[f"{kind}_top"], row[f"{kind}_bottom"] = e["top"], e["bottom"]
        ct = root / "images" / f"patient{pid}_image.nii.gz"
        if ct.is_file():
            row["scan_bottom"], row["scan_top"], row["scan_dz"] = scan_z_range(ct)
        for end in ends:
            f = "bottom" if end == "inferior" else "top"
            # + = autoseg runs further toward this end than the approved contour (excess)
            row[f"{end}_autoseg_beyond_approved_mm"] = beyond(row[f"autoseg_{f}"], row[f"approved_{f}"], end)
            if "scan_bottom" in row:
                edge = row["scan_bottom"] if end == "inferior" else row["scan_top"]
                for kind in ("approved", "autoseg"):
                    row[f"{end}_{kind}_to_scan_edge_mm"] = -beyond(row[f"{kind}_{f}"], edge, end)
            for name, (lroi, feat) in LANDMARKS[end].items():
                for src in ("autoseg", "approved"):
                    p = label_path(root, pid, lroi, src)
                    if not p.is_file():
                        continue
                    le = extent(*read_mask(p), 0.0)
                    if le is None:
                        continue
                    row[f"lm_{src}_{name}"] = le[feat]
                    for kind in ("approved", "autoseg"):
                        row[f"{end}_{kind}_beyond_{name}_{src}_mm"] = beyond(row[f"{kind}_{f}"], le[feat], end)
        row["status"] = "ok"
    except Exception as exc:  # keep going; report per case
        row["status"] = f"error: {exc}"
    return row


def robust_center_scale(x: pd.Series, floor_mm: float):
    x = x.dropna()
    med = float(x.median())
    mad = float((x - med).abs().median()) * 1.4826
    return med, max(mad, floor_mm)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roi", default="A_Aorta")
    ap.add_argument("--end", choices=["inferior", "superior", "both"], default="inferior")
    ap.add_argument("--raw-data-root", default="/home/shaohan/radformation-data/data")
    ap.add_argument("--split-yaml", default="configs/dino_shape/month_temporal_nsrqa_split.yaml")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--min-area-mm2", type=float, default=None,
                    help="slice area counting toward the ROI's extent (default by ROI, else 100)")
    ap.add_argument("--end-error-mm", type=float, default=6.0,
                    help="|approved - autoseg end| at least this = a real end error (4 slices at 1.5 mm)")
    ap.add_argument("--edge-mm", type=float, default=3.0,
                    help="an end within this of the scan edge counts as 'at the scan edge'")
    ap.add_argument("--scale-floor-mm", type=float, default=3.0,
                    help="lower bound on the robust SD used for the z score (landmark jitter)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    args = ap.parse_args()

    ends = ["inferior", "superior"] if args.end == "both" else [args.end]
    min_area = args.min_area_mm2 if args.min_area_mm2 is not None else MIN_AREA_BY_ROI.get(args.roi, 100.0)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.raw_data_root)
    split, cohorts = build_temporal_split(Path(args.split_yaml))
    tasks = [(pid, s, cohorts.get(pid, ""), root, args.roi, ends, min_area)
             for s in ("training1", "validation1", "testing1") for pid in split[s]]
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        rows: List[Dict] = list(ex.map(one_case, tasks, chunksize=2))
    df = pd.DataFrame(rows).sort_values(["split", "patient_id"])
    ok = df[df["status"] == "ok"].copy()
    dev, test = ok[ok["split"] != "testing1"], ok[ok["split"] == "testing1"]

    bad = df[df["status"] != "ok"]["status"].value_counts()
    lines = [f"# {args.roi}: is the end drawn at a consistent anatomical level? (extent check, step 0)", "",
             f"Cases: {len(df)} (ok {len(ok)}: Months 1+2 {len(dev)}, Month3 {len(test)}"
             + ("".join(f"; {k}: {v}" for k, v in bad.items())) + ")",
             f"ROI extent counts slices with area > {min_area:g} mm2. Offsets in mm, median [IQR]; "
             "'beyond' = further toward that end (for the inferior end: lower). "
             f"Real end error: |approved - autoseg end| >= {args.end_error_mm:g} mm.", ""]
    summary: Dict = {}

    for end in ends:
        lines += [f"## {end.capitalize()} end", ""]
        diff = f"{end}_autoseg_beyond_approved_mm"
        for label, d in (("Months 1+2", dev), ("Month3", test)):
            err = d[diff].abs() >= args.end_error_mm
            lines.append(f"- {label}: autoseg beyond approved {q(d[diff])}; real end errors {int(err.sum())}"
                         + (" (" + ", ".join(f"{int(r.patient_id)}: {r[diff]:+.1f}" for _, r in d[err].iterrows()) + ")"
                            if err.any() else ""))
        for kind in ("approved", "autoseg"):
            col = f"{end}_{kind}_to_scan_edge_mm"
            if col in ok:
                for label, d in (("Months 1+2", dev), ("Month3", test)):
                    at = (d[col] <= args.edge_mm).sum()
                    lines.append(f"- {label} {kind} end to scan edge: {q(d[col])}; at the edge (<= {args.edge_mm:g} mm): "
                                 f"{int(at)}/{int(d[col].notna().sum())}")
        lines.append("")

        rows_t, z_cols = [], []
        for name in LANDMARKS[end]:
            for src in ("autoseg", "approved"):
                a_col, s_col = f"{end}_approved_beyond_{name}_{src}_mm", f"{end}_autoseg_beyond_{name}_{src}_mm"
                if a_col not in ok or dev[a_col].notna().sum() < 5:
                    continue
                med, scale = robust_center_scale(dev[a_col], args.scale_floor_mm)
                zc = f"z_{end}_{name}_{src}"
                ok[zc] = (ok[s_col] - med) / scale
                z_cols.append(zc)
                tz = ok.loc[ok["split"] == "testing1", [zc, diff, "patient_id"]].dropna()
                err = tz[diff].abs() >= args.end_error_mm
                ranks = tz[zc].abs().rank(ascending=False, method="min")
                err_ranks = ", ".join(f"{int(p)}@{int(r)}" for p, r in zip(tz.loc[err, "patient_id"], ranks[err]))
                rows_t.append({
                    "landmark": f"{name} ({src})", "n dev": int(dev[a_col].notna().sum()),
                    "approved beyond lm, M1+2": q(dev[a_col]),
                    "robust SD": f"{(dev[a_col] - dev[a_col].median()).abs().median() * 1.4826:.1f}",
                    "SD": f"{dev[a_col].std():.1f}",
                    "autoseg beyond lm, M3": q(test[s_col]),
                    "M3 |z| ranks of real end errors": err_ranks or "-",
                    "AUC |z| (end error vs rest)": f"{auc(tz.loc[err, zc].abs().to_numpy(), tz.loc[~err, zc].abs().to_numpy()):.2f}",
                })
                summary[f"{end}:{name}:{src}"] = {"dev_median_mm": med, "dev_scale_mm": scale,
                                                  "dev_n": int(dev[a_col].notna().sum())}
        if rows_t:
            lines += ["Approved end vs landmark in Months 1+2 (a tight spread = an anatomical convention), and the "
                      "candidate score on Month3: |z| of the autoseg offset against that distribution "
                      f"(scale = max(robust SD, {args.scale_floor_mm:g} mm)).", "", md_table(pd.DataFrame(rows_t)), ""]
        # Scan-edge score for comparison: autoseg end distance from the edge vs the approved one
        col = f"{end}_autoseg_to_scan_edge_mm"
        if col in ok:
            med, scale = robust_center_scale(dev[f"{end}_approved_to_scan_edge_mm"], args.scale_floor_mm)
            ok[f"z_{end}_scan_edge"] = (med - ok[col]) / scale
            z_cols.append(f"z_{end}_scan_edge")

        test_rows = ok[(ok["split"] == "testing1") & (ok[diff].abs() >= args.end_error_mm)]
        if not test_rows.empty and z_cols:
            show = ["patient_id", diff] + [c for c in z_cols]
            lines += ["Month3 cases with a real end error (z per landmark; + = autoseg further toward the end):", "",
                      md_table(test_rows[show].round(2)), ""]

    df = df.merge(ok[["patient_id", "split"] + [c for c in ok.columns if c.startswith("z_")]],
                  on=["patient_id", "split"], how="left")
    df.to_csv(out / "end_extent_per_case.csv", index=False)
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for end in ends:
            diff = f"{end}_autoseg_beyond_approved_mm"
            names = [n for n in LANDMARKS[end] if f"{end}_approved_beyond_{n}_autoseg_mm" in ok
                     and ok[f"{end}_approved_beyond_{n}_autoseg_mm"].notna().sum() >= 5]
            if f"{end}_approved_to_scan_edge_mm" in ok:
                names.append("scan_edge")
            if not names:
                continue
            fig, axes = plt.subplots(1, len(names), figsize=(3.8 * len(names), 3.8), squeeze=False)
            for ax, n in zip(axes[0], names):
                if n == "scan_edge":
                    xa, xs = -ok[f"{end}_approved_to_scan_edge_mm"], -ok[f"{end}_autoseg_to_scan_edge_mm"]
                else:
                    xa, xs = ok[f"{end}_approved_beyond_{n}_autoseg_mm"], ok[f"{end}_autoseg_beyond_{n}_autoseg_mm"]
                err = ok[diff].abs() >= args.end_error_mm
                for m, mk, lab in ((ok["split"] != "testing1", "o", "M1+2"), (ok["split"] == "testing1", "^", "M3")):
                    ax.scatter(xs[m & ~err], xa[m & ~err], s=14, marker=mk, c="tab:blue", alpha=0.6, label=f"{lab}")
                    ax.scatter(xs[m & err], xa[m & err], s=30, marker=mk, c="tab:red", label=f"{lab} end error")
                lo, hi = np.nanmin([xa.min(), xs.min()]) - 5, np.nanmax([xa.max(), xs.max()]) + 5
                ax.plot([lo, hi], [lo, hi], "k:", lw=0.8)
                ax.set_xlabel(f"autoseg {end} end beyond {n} (mm)", fontsize=8)
                ax.set_ylabel(f"approved {end} end beyond {n} (mm)", fontsize=8)
            axes[0][0].legend(fontsize=6)
            fig.tight_layout()
            fig.savefig(out / f"{end}_end_vs_landmarks.png", dpi=130)
            plt.close(fig)
    except Exception as exc:
        print(f"plot skipped: {exc}")

    (out / "metadata.json").write_text(json.dumps({**vars(args), "min_area_used": min_area,
                                                   "dev_distributions": summary}, indent=2), encoding="utf-8")
    print((out / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
