"""Step 0 for a small ROI (Carina): size, real error, where the error sits, crop and grid.

Before fitting and training NSR-QA on a small structure, this measures, at native
resolution on the raw labels (Months 1+2 and Month3; diagnostic only, trains nothing):

  * size: approved / autoseg volume (mL), bounding-box extent per axis (mm), and how many
    3DINO tokens (16 voxels) the approved contour spans at a given grid spacing;
  * real error: Dice, HD95, max HD, mean surface distance, volume ratio;
  * where the error sits: extra / missing mL above, below or inside the other contour's
    S/I range (extent / convention vs cross-section), and the share of it inside the
    approved Trachea and Bronchus (how much airway each contour includes);
  * end offsets: autoseg top / bottom minus approved (mm, + = superior), the "starting
    point" difference;
  * crop: the cube side (mm) centred on the AUTOSEG centroid (what exists at QA time) that
    contains the whole approved and autoseg contour, and coverage for candidate crop sides.

Clinical flags are not read here (they stay local); join them to small_roi_audit_per_case.csv
(rank by true 1-Dice there to get the ceiling AP any QA score can reach).

  python -m analysis.small_roi_audit --roi Carina \
      --output-dir /scratch/shaohan/contour_QA/carina_small_roi_audit_v1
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
from scipy import ndimage

from analysis.characterize_lung_error_fields import build_temporal_split
from analysis.superior_end_convention import label_path, md_table, on_grid, q, read_mask, slice_z_mm

CONTEXT_ROIS = ("Trachea", "Bronchus")
TOKEN_VOXELS = 16
GRID_MM = (1.5, 1.0, 0.75, 0.5)
CROP_SIDES_MM = (64.0, 96.0, 128.0, 192.0)


def world_bbox(img: sitk.Image, arr: np.ndarray):
    """Axis-aligned world bbox (x, y, z mins and maxes, mm) of the mask's voxel centres."""
    idx = np.argwhere(arr)  # z, y, x
    lo, hi = idx.min(0)[::-1], idx.max(0)[::-1]
    corners = [img.TransformIndexToPhysicalPoint((int(a), int(b), int(c)))
               for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])]
    pts = np.array(corners)
    return pts.min(0), pts.max(0)


def world_centroid(img: sitk.Image, arr: np.ndarray) -> np.ndarray:
    c = np.argwhere(arr).mean(0)[::-1]  # x, y, z continuous index
    return np.array(img.TransformContinuousIndexToPhysicalPoint(tuple(float(v) for v in c)))


def surface_distances(a: np.ndarray, b: np.ndarray, sampling) -> np.ndarray:
    """Symmetric surface-to-surface distances (mm) of two non-empty masks on the same grid."""
    sa = a & ~ndimage.binary_erosion(a)
    sb = b & ~ndimage.binary_erosion(b)
    da = ndimage.distance_transform_edt(~sb, sampling=sampling)[sa]
    db = ndimage.distance_transform_edt(~sa, sampling=sampling)[sb]
    return np.concatenate([da, db])


def one_case(args) -> Dict:
    pid, split, cohort, root, roi, margin_vox = args
    row: Dict = {"patient_id": pid, "split": split, "cohort": cohort}
    try:
        paths = {k: label_path(root, pid, roi, k) for k in ("approved", "autoseg")}
        for k, p in paths.items():
            if not p.is_file():
                row["status"] = f"missing {k}"
                return row
        app_img, app = read_mask(paths["approved"])
        auto_img, auto_native = read_mask(paths["autoseg"])
        if not app.any() or not auto_native.any():
            row["status"] = "empty " + ("approved" if not app.any() else "autoseg")
            return row
        auto = on_grid(auto_img, auto_native, app_img)
        if not auto.any():
            row["status"] = "autoseg outside approved grid"
            return row
        sp = np.array(app_img.GetSpacing())  # x, y, z
        sampling = sp[::-1]
        vox_ml = float(np.prod(sp)) / 1000.0
        row["spacing_x_mm"], row["spacing_y_mm"], row["spacing_z_mm"] = (float(v) for v in sp)

        # crop both masks to their union bbox + margin (EDT cost)
        idx = np.argwhere(app | auto)
        lo = np.maximum(idx.min(0) - margin_vox, 0)
        hi = np.minimum(idx.max(0) + margin_vox + 1, app.shape)
        sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        a, b = app[sl], auto[sl]
        z = slice_z_mm(app_img, app.shape[0])[sl[0]]

        inter = float((a & b).sum())
        row["approved_ml"], row["autoseg_ml"] = float(a.sum() * vox_ml), float(b.sum() * vox_ml)
        row["volume_ratio"] = row["autoseg_ml"] / row["approved_ml"]
        row["dice"] = 2 * inter / float(a.sum() + b.sum())
        d = surface_distances(a, b, sampling)
        row["hd95_mm"], row["hd_max_mm"], row["msd_mm"] = float(np.percentile(d, 95)), float(d.max()), float(d.mean())

        for kind, m in (("approved", a), ("autoseg", b)):
            zs = z[m.any(axis=(1, 2))]
            row[f"{kind}_top"], row[f"{kind}_bottom"] = float(zs.max()), float(zs.min())
        row["top_autoseg_minus_approved_mm"] = row["autoseg_top"] - row["approved_top"]
        row["bottom_autoseg_minus_approved_mm"] = row["autoseg_bottom"] - row["approved_bottom"]

        # where the disagreement sits, relative to the other contour's S/I range
        zz = z[:, None, None]
        for name, err, ref in (("extra", b & ~a, "approved"), ("missing", a & ~b, "autoseg")):
            top, bot = row[f"{ref}_top"], row[f"{ref}_bottom"]
            row[f"{name}_ml"] = float(err.sum() * vox_ml)
            row[f"{name}_above_ml"] = float((err & (zz > top)).sum() * vox_ml)
            row[f"{name}_below_ml"] = float((err & (zz < bot)).sum() * vox_ml)
            row[f"{name}_inside_range_ml"] = row[f"{name}_ml"] - row[f"{name}_above_ml"] - row[f"{name}_below_ml"]
        for croi in CONTEXT_ROIS:
            p = label_path(root, pid, croi, "approved")
            if not p.is_file():
                continue
            cm = on_grid(*read_mask(p), app_img)[sl]
            for name, err in (("extra", b & ~a), ("missing", a & ~b)):
                row[f"{name}_in_{croi}_frac"] = float((err & cm).sum() / err.sum()) if err.any() else np.nan
            row[f"approved_in_{croi}_frac"] = float((a & cm).sum() / a.sum())

        # size, tokens, crop centred on the autoseg centroid
        amin, amax = world_bbox(app_img, app)
        smin, smax = world_bbox(auto_img, auto_native)
        ext = amax - amin + sp
        for ax, e in zip("xyz", ext):
            row[f"approved_extent_{ax}_mm"] = float(e)
        c = world_centroid(auto_img, auto_native)
        row["centroid_shift_mm"] = float(np.linalg.norm(world_centroid(app_img, app) - c))
        half = np.maximum(np.maximum(np.abs(amax - c), np.abs(amin - c)),
                          np.maximum(np.abs(smax - c), np.abs(smin - c))) + sp / 2
        row["crop_side_needed_mm"] = float(2 * half.max())
        row["status"] = "ok"
    except Exception as exc:  # keep going; report per case
        row["status"] = f"error: {exc}"
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roi", default="Carina")
    ap.add_argument("--raw-data-root", default="/home/shaohan/radformation-data/data")
    ap.add_argument("--split-yaml", default="configs/dino_shape/month_temporal_nsrqa_split.yaml")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--margin-vox", type=int, default=12, help="margin around the union bbox for distances")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.raw_data_root)
    split, cohorts = build_temporal_split(Path(args.split_yaml))
    tasks = [(pid, s, cohorts.get(pid, ""), root, args.roi, args.margin_vox)
             for s in ("training1", "validation1", "testing1") for pid in split[s]]
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        rows: List[Dict] = list(ex.map(one_case, tasks, chunksize=2))
    df = pd.DataFrame(rows).sort_values(["split", "patient_id"])
    df.to_csv(out / "small_roi_audit_per_case.csv", index=False)

    ok = df[df["status"] == "ok"].copy()
    groups = (("Months 1+2", ok[ok["split"] != "testing1"]), ("Month3", ok[ok["split"] == "testing1"]))
    bad = df[df["status"] != "ok"]["status"].value_counts()
    lines = [f"# {args.roi}: size, real error, error location, crop and grid (small-ROI step 0)", "",
             f"Cases: {len(df)} (ok {len(ok)}" + "".join(f"; {k}: {v}" for k, v in bad.items()) + ")",
             "Native resolution, raw labels; autoseg resampled (nearest) onto the approved grid. "
             "Values: median [IQR]. S/I offsets: + = superior.", ""]

    def tab(cols: Dict[str, str]) -> str:
        t = [{"quantity": lab, **{g: q(d[c]) if c in d else "-" for g, d in groups}} for c, lab in cols.items()]
        return md_table(pd.DataFrame(t))

    lines += ["## Size", "", tab({
        "approved_ml": "approved volume (mL)", "autoseg_ml": "autoseg volume (mL)",
        "approved_extent_x_mm": "approved extent x / L-R (mm)", "approved_extent_y_mm": "approved extent y / A-P (mm)",
        "approved_extent_z_mm": "approved extent z / S-I (mm)", "spacing_z_mm": "native slice spacing (mm)"}), ""]
    if not ok.empty:
        ext = ok[[f"approved_extent_{a}_mm" for a in "xyz"]].median()
        tok = [{"grid (mm)": f"{g:g}", "token (mm)": f"{g * TOKEN_VOXELS:g}",
                **{f"tokens along {a}": f"{ext[f'approved_extent_{a}_mm'] / (g * TOKEN_VOXELS):.1f}" for a in "xyz"}}
               for g in GRID_MM]
        lines += [f"3DINO tokens ({TOKEN_VOXELS} voxels) spanned by the median approved contour:", "",
                  md_table(pd.DataFrame(tok)), ""]

    lines += ["## Real error (autoseg vs approved)", "", tab({
        "dice": "Dice", "hd95_mm": "HD95 (mm)", "hd_max_mm": "max HD (mm)", "msd_mm": "mean surface distance (mm)",
        "volume_ratio": "autoseg / approved volume",
        "top_autoseg_minus_approved_mm": "autoseg top - approved top (mm)",
        "bottom_autoseg_minus_approved_mm": "autoseg bottom - approved bottom (mm)",
        "centroid_shift_mm": "centroid shift (mm)"}), ""]
    for g, d in groups:
        if d.empty:
            continue
        cut = {t: int((d["dice"] < t).sum()) for t in (0.6, 0.7, 0.8)}
        lines.append(f"- {g}: n {len(d)}; Dice < 0.6 / 0.7 / 0.8: {cut[0.6]} / {cut[0.7]} / {cut[0.8]}")
    lines.append("")

    loc = {f"{n}_{w}_ml": f"{n} {w.replace('_', ' ')} (mL)"
           for n in ("extra", "missing") for w in ("above", "below", "inside_range")}
    loc.update({f"{n}_in_{r}_frac": f"share of {n} inside approved {r}" for n in ("extra", "missing") for r in CONTEXT_ROIS})
    loc.update({f"approved_in_{r}_frac": f"share of approved {args.roi} inside approved {r}" for r in CONTEXT_ROIS})
    lines += ["## Where the disagreement sits", "",
              "Extra = autoseg not in approved, placed against the approved S/I range; missing = approved not in "
              "autoseg, against the autoseg range. Above / below = an extent (starting point) difference; inside "
              "range = cross-section.", "", tab(loc), ""]
    for g, d in groups:
        if d.empty:
            continue
        tot = d["extra_ml"] + d["missing_ml"]
        ends = d[[f"{n}_{w}_ml" for n in ("extra", "missing") for w in ("above", "below")]].sum(axis=1)
        share = (ends / tot.where(tot > 0)).dropna()
        lines.append(f"- {g}: share of all disagreement that is beyond an S/I end: {q(share * 100)} %")
    lines.append("")

    lines += ["## Crop", "",
              "Cube side (mm) centred on the autoseg centroid that contains the whole approved and autoseg contour:", "",
              tab({"crop_side_needed_mm": "cube side needed (mm)"}), ""]
    cov = [{"crop side (mm)": f"{s:g}", **{f"{g}: fully inside": f"{int((d['crop_side_needed_mm'] <= s).sum())}/{len(d)}"
                                             for g, d in groups},
            **{f"128^3 grid (mm)": f"{s / 128:.2f}"}} for s in CROP_SIDES_MM]
    lines += [md_table(pd.DataFrame(cov)), ""]

    worst = ok[ok["split"] == "testing1"].sort_values("dice").head(15)
    if not worst.empty:
        cols = ["patient_id", "dice", "hd95_mm", "volume_ratio", "top_autoseg_minus_approved_mm",
                "bottom_autoseg_minus_approved_mm", "extra_above_ml", "extra_below_ml", "extra_inside_range_ml",
                "missing_above_ml", "missing_below_ml", "missing_inside_range_ml"]
        lines += ["## Month3, 15 lowest Dice", "", md_table(worst[cols].round(2)), ""]

    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "metadata.json").write_text(json.dumps({**vars(args), "token_voxels": TOKEN_VOXELS}, indent=2),
                                       encoding="utf-8")
    print((out / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
