"""Is the cord contour too wide? A CT edge check at native resolution.

Clinical observation (Month-3 flags 15, 136): the approved cord is a uniformly shrunken
copy of the autoseg along the whole length; the autoseg runs partly into the CSF around
the cord (not to the bony canal). The cord-CSF edge is faint per voxel (~35 vs ~10 HU)
but the error is uniform, so pooling the whole cord makes it measurable.

Per patient, on the native CT grid (raw paths from the preprocess manifest):

  profile   mean HU of soft-tissue voxels (-100..300 HU, drops bone, metal, air) binned by
            in-plane signed distance d to the contour surface (d < 0 inside), over all
            axial slices with contour. Computed for the autoseg (the score) and, for
            checking, for the approved contour.
  shell_hu  core HU (d <= -core_mm) minus inner-shell HU (-shell_mm < d <= 0): large when
            the outer ring of the contour holds CSF, i.e. the contour is too wide.
  edge_mm   where the smoothed profile falls fastest inside [-edge_search_mm, +2] mm;
            negative = the cord edge lies inside the contour. Score = -edge_mm.
  truth     on slices both contours cover: median per-slice equivalent-radius difference
            autoseg - approved (width_offset_mm), median area ratio approved/autoseg, and the
            median margin difference in each in-plane direction (anterior, posterior,
            left, right; + = autoseg wider on that side).

Outputs (--output-dir): per_patient.csv, profiles.csv (long), summary printed with
Spearman of each score against the true width offset and the ranks of --highlight ids.
No approved contour is used by the scores. Clinical AP is computed offline from
per_patient.csv (the flag file stays off the server).

  python -m analysis.cord_width_check \
    --manifest <study>/actual_autoseg_preprocessed/manifests/SpinalCord_preprocess_manifest.csv \
    --highlight 15,136 --workers 8 --output-dir <study>/evaluations_floor_corrected/cord_width_check
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, stats

BINS = np.round(np.arange(-6.0, 6.0001, 0.5), 2)


def read(path, ref=None, label=False):
    import SimpleITK as sitk

    img = sitk.ReadImage(str(path))
    if ref is not None and (img.GetSize() != ref.GetSize() or img.GetSpacing() != ref.GetSpacing()
                            or img.GetOrigin() != ref.GetOrigin() or img.GetDirection() != ref.GetDirection()):
        img = sitk.Resample(img, ref, sitk.Transform(), sitk.sitkNearestNeighbor if label else sitk.sitkLinear,
                            0 if label else -1024.0)
    return img


def signed_dist_2d(mask: np.ndarray, sp_yx) -> np.ndarray:
    """In-plane signed distance (mm) to the mask surface per axial slice; < 0 inside."""
    big = 1e6  # no distance across slices
    samp = (big, sp_yx[0], sp_yx[1])
    out = ndimage.distance_transform_edt(~mask, sampling=samp)
    inside = ndimage.distance_transform_edt(mask, sampling=samp)
    return np.where(mask, -inside + 0.5 * min(sp_yx), out - 0.5 * min(sp_yx)).astype(np.float32)


def profile(ct, sd, zmask, a):
    sel = zmask[:, None, None] & (sd >= BINS[0] - 0.25) & (sd < BINS[-1] + 0.25) & (ct > a["hu_lo"]) & (ct < a["hu_hi"])
    d, v = sd[sel], ct[sel]
    idx = np.clip(np.round((d - BINS[0]) / 0.5).astype(int), 0, len(BINS) - 1)
    n = np.bincount(idx, minlength=len(BINS)).astype(float)
    s = np.bincount(idx, weights=v, minlength=len(BINS))
    hu = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    core = v[d <= -a["core_mm"]]
    shell = v[(d > -a["shell_mm"]) & (d <= 0)]
    shell_hu = float(core.mean() - shell.mean()) if core.size > 20 and shell.size > 20 else np.nan
    # edge: steepest fall of the smoothed profile in [-edge_search_mm, +2]
    good = np.isfinite(hu)
    sm = ndimage.gaussian_filter1d(np.interp(BINS, BINS[good], hu[good]), 1.0) if good.sum() > 4 else hu
    grad = np.gradient(sm, BINS)
    win = (BINS >= -a["edge_search_mm"]) & (BINS <= 2.0)
    edge = float(BINS[win][np.argmin(grad[win])]) if np.isfinite(grad[win]).any() else np.nan
    return hu, n, shell_hu, edge


def radius(mask_slice, area_px, sp):
    return np.sqrt(area_px * sp[1] * sp[2] / np.pi)


def margins(sa, sb, sp):
    """Margin difference (mm) of sa vs sb along each in-plane axis, measured from sb's centroid row/column."""
    cy, cx = (int(round(c)) for c in ndimage.center_of_mass(sb))
    out = {}
    for name, line_a, line_b, s in (("y", sa[:, cx], sb[:, cx], sp[1]), ("x", sa[cy, :], sb[cy, :], sp[2])):
        ia, ib = np.nonzero(line_a)[0], np.nonzero(line_b)[0]
        if ia.size and ib.size:
            out[f"{name}_lo"] = (ib.min() - ia.min()) * s  # + = a reaches further toward low index
            out[f"{name}_hi"] = (ia.max() - ib.max()) * s
    return out


def run_case(job):
    pid, ct_p, auto_p, app_p, a = job
    import SimpleITK as sitk

    ct_img = read(ct_p)
    ct = sitk.GetArrayFromImage(ct_img).astype(np.float32)
    sp = np.array(tuple(reversed(ct_img.GetSpacing())))
    d = ct_img.GetDirection()
    auto = sitk.GetArrayFromImage(read(auto_p, ct_img, True)) > 0
    has_app = isinstance(app_p, str) and Path(app_p).exists()
    app = sitk.GetArrayFromImage(read(app_p, ct_img, True)) > 0 if has_app else None
    if not auto.any():
        return {"patient_id": pid, "status": "empty autoseg"}, []
    # crop to a box around both contours (+15 mm in-plane)
    both = auto | (app if app is not None else False)
    zz, yy, xx = np.nonzero(both)
    m = (np.ceil(15 / sp[1:])).astype(int)
    sl = (slice(zz.min(), zz.max() + 1), slice(max(yy.min() - m[0], 0), yy.max() + m[0] + 1),
          slice(max(xx.min() - m[1], 0), xx.max() + m[1] + 1))
    ct, auto = ct[sl], auto[sl]
    app = app[sl] if app is not None else None
    min_px = max(1, int(round(a["min_slice_mm2"] / (sp[1] * sp[2]))))
    area_a = auto.sum(axis=(1, 2))
    za = area_a >= min_px

    row = {"patient_id": pid, "status": "ok", "n_slices": int(za.sum()), "spacing_zyx": json.dumps(sp.round(3).tolist())}
    prof_rows = []
    hu, n, row["shell_hu"], row["edge_mm"] = profile(ct, signed_dist_2d(auto, sp[1:]), za, a)
    row["score_edge"] = -row["edge_mm"] if np.isfinite(row["edge_mm"]) else np.nan
    prof_rows += [{"patient_id": pid, "contour": "autoseg", "d_mm": b, "hu": h, "n": c} for b, h, c in zip(BINS, hu, n)]
    row["median_radius_mm"] = float(np.median(radius(None, area_a[za], sp))) if za.any() else np.nan

    if app is not None and app.any():
        area_r = app.sum(axis=(1, 2))
        zr = area_r >= min_px
        hu_r, n_r, row["app_shell_hu"], row["app_edge_mm"] = profile(ct, signed_dist_2d(app, sp[1:]), zr, a)
        prof_rows += [{"patient_id": pid, "contour": "approved", "d_mm": b, "hu": h, "n": c}
                      for b, h, c in zip(BINS, hu_r, n_r)]
        shared = np.nonzero(za & zr)[0]
        if shared.size:
            ra, rr = radius(None, area_a[shared], sp), radius(None, area_r[shared], sp)
            row["true_width_offset_mm"] = float(np.median(ra - rr))
            row["true_width_offset_p25_mm"] = float(np.percentile(ra - rr, 25))
            row["true_area_ratio"] = float(np.median(area_r[shared] / area_a[shared]))
            row["true_shrunk_slice_frac"] = float(np.mean(ra - rr >= a["shrink_mm"]))
            mg = [margins(auto[z], app[z], sp) for z in shared]
            ant_lo = d[4] > 0  # LPS: +y posterior, so low y index = anterior when direction y is +1
            right_lo = d[0] > 0  # LPS: +x left, so low x index = right
            names = {"y_lo": "anterior" if ant_lo else "posterior", "y_hi": "posterior" if ant_lo else "anterior",
                     "x_lo": "right" if right_lo else "left", "x_hi": "left" if right_lo else "right"}
            for k, nm in names.items():
                v = [g[k] for g in mg if k in g]
                row[f"true_margin_{nm}_mm"] = float(np.median(v)) if v else np.nan
        row["true_end_len_mm"] = float(abs(np.nonzero(za)[0].min() - np.nonzero(zr)[0].min())
                                       + abs(np.nonzero(za)[0].max() - np.nonzero(zr)[0].max())) * sp[0] \
            if za.any() and zr.any() else np.nan
    return row, prof_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="preprocess manifest CSV (patient_id, raw_ct, raw_autoseg, raw_approved)")
    ap.add_argument("--hu-lo", type=float, default=-100.0)
    ap.add_argument("--hu-hi", type=float, default=300.0)
    ap.add_argument("--core-mm", type=float, default=2.5, help="core = deeper than this inside the contour")
    ap.add_argument("--shell-mm", type=float, default=1.5, help="inner shell = this far inside the surface")
    ap.add_argument("--edge-search-mm", type=float, default=4.0)
    ap.add_argument("--min-slice-mm2", type=float, default=10.0)
    ap.add_argument("--shrink-mm", type=float, default=0.5, help="a slice counts as shrunk if radius drops this much")
    ap.add_argument("--highlight", default="", help="comma list of patient ids to report ranks for")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    man = pd.read_csv(args.manifest, dtype={"patient_id": str})
    if "status" in man.columns:
        man = man[man.status.fillna("ok") == "ok"]
    a = {k: getattr(args, k) for k in ("hu_lo", "hu_hi", "core_mm", "shell_mm", "edge_search_mm", "min_slice_mm2",
                                       "shrink_mm")}
    jobs = [(r.patient_id, r.raw_ct, r.raw_autoseg, getattr(r, "raw_approved", None), a) for r in man.itertuples()]
    rows, profs = [], []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, (row, pr) in enumerate(ex.map(run_case, jobs)):
            rows.append(row)
            profs += pr
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_patient.csv", index=False)
    pd.DataFrame(profs).to_csv(out / "profiles.csv", index=False)
    (out / "metadata.json").write_text(json.dumps({"manifest": args.manifest, **a}, indent=2))

    ok = df[df.status == "ok"].copy()
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(f"\n{len(ok)} patients")
        cols = [c for c in ("true_width_offset_mm", "true_area_ratio", "true_margin_anterior_mm",
                            "true_margin_posterior_mm", "true_margin_left_mm", "true_margin_right_mm",
                            "shell_hu", "edge_mm", "app_shell_hu", "app_edge_mm", "median_radius_mm") if c in ok]
        print(ok[cols].describe().round(2).to_string())
        if "true_width_offset_mm" in ok:
            print("\nSpearman with true width offset (autoseg - approved radius):")
            for sc in ("shell_hu", "score_edge"):
                x, y = ok[sc], ok["true_width_offset_mm"]
                g = x.notna() & y.notna()
                print(f"  {sc}: rho {stats.spearmanr(x[g], y[g])[0]:.2f}  (n {g.sum()})")
        hl = [h.strip() for h in args.highlight.split(",") if h.strip()]
        for sc in ("shell_hu", "score_edge"):
            r = ok[sc].rank(ascending=False, method="min")
            print(f"\nTop 10 by {sc}:")
            show = [c for c in ("patient_id", sc, "true_width_offset_mm", "true_area_ratio") if c in ok]
            print(ok.assign(rank=r).sort_values("rank").head(10)[["rank"] + show].round(2).to_string(index=False))
            for h in hl:
                if (ok.patient_id == h).any():
                    print(f"  patient {h}: rank {int(r[ok.patient_id == h].iloc[0])} of {len(ok)}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
