"""Export what a QA model changes on chosen cases: overlays, NIfTIs and a region table.

Built to inspect the Liver C1I1 false alarms (clean cases 97, 62, 139, 129 get 8-15 mL
of deep change, as much on the approved contour as on the autoseg), next to cases where
it does trim real error (47, 131, 34). Works for any ROI / arm of a CT study.

Per patient, arm, seed and input (Month3 autoseg; clean approved):
  model regions   connected pieces of model change whose deep part (depth >= --t, the QA
                  score's depth) is >= --min-region-ml, exactly as analysis.region_detection_ct.
                  kind = trim (model removes input voxels) or grow (model adds voxels).
  per region      deep / total mL, max depth, S/I position within the approved extent,
                  share inside true error (autoseg input only), CT HU (median, p10, p90),
                  share inside other approved ROIs of that patient (raw labels resampled
                  to the crop; e.g. IVC, heart, gallbladder, stomach), and, on the autoseg
                  input, the share that the same arm/seed also changes on the approved input
                  ("also_on_clean": high = the model disagrees with the CT, not the autoseg).
Outputs (--output-dir):
  regions.csv, cases.csv, report.md
  png/<pid>_<arm>_s<seed>_<input>.png   axial / coronal / sagittal through the largest
      deep model region (else the largest true error, else the ROI centre).
      green = approved, yellow = input, magenta = model output;
      filled red = deep trim, cyan = deep grow.
  nifti/<pid>/<arm>_s<seed>_<input>/   ct, approved, input, model output and change_labels
      (1 deep trim, 2 deep grow, 3 shallow trim, 4 shallow grow) for 3D Slicer / ITK-SNAP;
      written for --nifti-seeds only.

  python -m analysis.export_change_overlays --eval-root <ct study>/evaluations --roi Liver \
    --patients 97 62 139 129 47 131 34 --output-dir <ct study>/change_overlays
"""
from __future__ import annotations

import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

from analysis.calibrate_nsrqa_depth_threshold import case_dirs, load, scan_fov_mask
from analysis.region_detection_ct import ARMS, depth_map, regions

INPUTS = {"autoseg": ("actual_autoseg_cases", "autoseg_input.nii.gz"),
          "approved": ("clean_approved_cases", "approved.nii.gz")}


def same_grid(a: sitk.Image, b: sitk.Image) -> bool:
    return (a.GetSize() == b.GetSize() and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-5)
            and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-3)
            and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-5))


def to_grid(arr: np.ndarray, src: sitk.Image, ref: sitk.Image) -> np.ndarray:
    """Binary mask on src's grid -> ref's grid (physical space, nearest neighbour)."""
    if same_grid(src, ref):
        return arr
    m = sitk.GetImageFromArray(arr.astype(np.uint8))
    m.CopyInformation(src)
    return sitk.GetArrayFromImage(sitk.Resample(m, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0,
                                                sitk.sitkUInt8)) > 0


def other_rois(raw_root: Path, pid: str, roi: str, ref: sitk.Image) -> tuple[dict, float]:
    """Other approved ROIs of the patient on the crop grid, plus a geometry check
    (Dice of the ROI's own raw approved label resampled to the crop vs the crop's approved)."""
    out, own = {}, None
    folder = raw_root / "labels-approved"
    prefix = f"patient{pid}_"
    for p in sorted(folder.glob(f"{prefix}*_approved.nii.gz")):
        name = p.name[len(prefix):-len("_approved.nii.gz")]
        img = sitk.ReadImage(str(p))
        m = to_grid(sitk.GetArrayFromImage(img) > 0, img, ref)
        if name == roi:
            own = m
        elif m.any():
            out[name] = m
    return out, own


def pct(x: np.ndarray, q: float) -> float:
    return float(np.percentile(x, q)) if x.size else np.nan


def window(ct: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((ct - lo) / (hi - lo), 0, 1)


def save_png(path: Path, ct, app, inp, rec, labels_img, centre, title, win):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z, y, x = centre
    views = [("axial", lambda a: a[z]), ("coronal", lambda a: a[:, y, :]), ("sagittal", lambda a: a[:, :, x])]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax, (name, cut) in zip(axes, views):
        origin = "upper" if name == "axial" else "lower"  # array z increases superiorly
        ax.imshow(window(cut(ct), *win), cmap="gray", origin=origin, interpolation="nearest")
        lab = cut(labels_img)
        over = np.zeros(lab.shape + (4,))
        over[lab == 1] = (1, 0.1, 0.1, 0.55)
        over[lab == 2] = (0.1, 0.9, 1, 0.55)
        ax.imshow(over, origin=origin, interpolation="nearest")
        for m, c in ((app, "lime"), (inp, "yellow"), (rec, "magenta")):
            s = cut(m)
            if s.any() and not s.all():
                ax.contour(s.astype(float), levels=[0.5], colors=c, linewidths=0.8, origin=origin)
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(title + "\ngreen approved | yellow input | magenta model | red deep trim | cyan deep grow",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def one_patient(job):
    pid, cases, a = job  # cases: list of (arm, seed, input, case_dir, clean_dir_or_None)
    out = Path(a["output_dir"])
    reg_rows, case_rows, rois_cache, ct_paths = [], [], {}, {}
    # CT arms first, so contour-only arms can borrow their CT crop
    cases = sorted(cases, key=lambda c: not (c[3] / "ct.nii.gz").exists())
    for arm, seed, kind, case_dir, clean_dir in cases:
        img = sitk.ReadImage(str(case_dir / INPUTS[kind][1]))
        sp = tuple(reversed(img.GetSpacing()))
        vml = float(np.prod(img.GetSpacing())) / 1000.0
        inp = sitk.GetArrayFromImage(img) > 0
        rec = load(case_dir / "nsrqa_reconstruction.nii.gz")
        app = load(case_dir / "approved.nii.gz")
        ct_path = case_dir / "ct.nii.gz"
        key = (img.GetSize(), tuple(np.round(img.GetOrigin(), 2)))
        if not ct_path.exists():  # contour-only arms may not keep the CT: borrow it from another arm's same crop
            ct_path = ct_paths.get(key, ct_path)
        elif key not in ct_paths:
            ct_paths[key] = ct_path
        ct = sitk.GetArrayFromImage(sitk.ReadImage(str(ct_path))).astype(np.float32) if ct_path.exists() else None
        valid = scan_fov_mask(ct_path, a["fov_margin_mm"])
        t = a["t"]

        if key not in rois_cache:
            o, own = other_rois(Path(a["raw_data_root"]), pid, a["roi"], img) if a["raw_data_root"] else ({}, None)
            union = np.logical_or.reduce(list(o.values())) if o else None
            rois_cache[key] = (o, own, union)
        others, own_raw, others_union = rois_cache[key]
        geo_dice = np.nan
        if own_raw is not None:
            geo_dice = float(2 * (own_raw & app).sum() / max(own_raw.sum() + app.sum(), 1))

        err = inp ^ app
        if valid is not None:
            err &= valid
        m_depth, m_lab = depth_map(inp, rec, sp, vml, a["min_component_ml"], valid)
        model_regs = regions(m_depth, m_lab, t, vml, a["min_region_ml"])

        clean_change = None  # same arm/seed change on the approved input, on this grid
        if kind == "autoseg" and clean_dir is not None:
            c_img = sitk.ReadImage(str(clean_dir / "approved.nii.gz"))
            c_app = sitk.GetArrayFromImage(c_img) > 0
            c_rec = load(clean_dir / "nsrqa_reconstruction.nii.gz")
            clean_change = to_grid(c_app ^ c_rec, c_img, img)

        zs = np.nonzero(app.any(axis=(1, 2)))[0]
        z0, z1 = (zs.min(), zs.max()) if zs.size else (0, inp.shape[0] - 1)
        change_lab = np.zeros(inp.shape, np.uint8)
        deep = m_depth >= t - 1e-6
        trim_all, grow_all = inp & ~rec, rec & ~inp
        change_lab[trim_all & (m_lab > 0)] = 3
        change_lab[grow_all & (m_lab > 0)] = 4
        change_lab[trim_all & deep] = 1
        change_lab[grow_all & deep] = 2

        rows = []
        for rid, core, piece in model_regs:
            trim = bool((piece & inp).any())
            cz, cy, cx = (int(round(v.mean())) for v in np.nonzero(core))
            r = {"patient_id": pid, "arm": arm, "seed": seed, "input": kind, "region": rid,
                 "kind": "trim" if trim else "grow",
                 "deep_ml": float(core.sum() * vml), "piece_ml": float(piece.sum() * vml),
                 "max_depth_mm": float(m_depth[core].max()),
                 "z_rel": (cz - z0) / max(z1 - z0, 1),
                 "centre_zyx": f"{cz},{cy},{cx}",
                 "in_true_error": float((piece & err).sum() / piece.sum()) if kind == "autoseg" else np.nan,
                 "also_on_clean": float((piece & clean_change).sum() / piece.sum()) if clean_change is not None else np.nan}
            if ct is not None:
                hu = ct[piece]
                r.update({"hu_median": pct(hu, 50), "hu_p10": pct(hu, 10), "hu_p90": pct(hu, 90)})
            shares = sorted(((float((piece & m).sum() / piece.sum()), n) for n, m in others.items()), reverse=True)
            shares = [(s, n) for s, n in shares if s >= 0.02][:4]
            r["in_other_rois"] = "; ".join(f"{n} {s:.0%}" for s, n in shares)
            r["in_no_roi"] = float((piece & ~others_union).sum() / piece.sum()) if others_union is not None else np.nan
            rows.append(r)
        rows.sort(key=lambda r: -r["deep_ml"])
        reg_rows += rows

        case_rows.append({"patient_id": pid, "arm": arm, "seed": seed, "input": kind,
                          "deep_change_ml": float(deep.sum() * vml),
                          "deep_trim_ml": float((deep & trim_all).sum() * vml),
                          "deep_grow_ml": float((deep & grow_all).sum() * vml),
                          "n_model_regions": len(model_regs),
                          "true_error_ml": float(err.sum() * vml) if kind == "autoseg" else np.nan,
                          "roi_ml": float(app.sum() * vml), "geometry_check_dice": geo_dice})

        if rows:
            centre = tuple(int(v) for v in rows[0]["centre_zyx"].split(","))
        elif kind == "autoseg" and err.any():
            centre = tuple(int(round(v.mean())) for v in np.nonzero(err))
        else:
            centre = tuple(int(round(v.mean())) for v in np.nonzero(app)) if app.any() else tuple(s // 2 for s in app.shape)
        if ct is not None:
            png = out / "png" / f"{pid}_{arm}_s{seed}_{kind}.png"
            title = (f"{a['roi']} patient {pid} | {arm} seed {seed} | input {kind} | "
                     f"deep change {case_rows[-1]['deep_change_ml']:.1f} mL in {len(model_regs)} regions")
            save_png(png, ct, app, inp, rec, change_lab, centre, title, a["window"])

        if seed in a["nifti_seeds"]:
            nd = out / "nifti" / pid / f"{arm}_s{seed}_{kind}"
            nd.mkdir(parents=True, exist_ok=True)
            if ct_path.exists():
                shutil.copy2(ct_path, nd / "ct.nii.gz")
            for name in ("approved.nii.gz", "nsrqa_reconstruction.nii.gz"):
                shutil.copy2(case_dir / name, nd / name)
            if kind == "autoseg":
                shutil.copy2(case_dir / INPUTS[kind][1], nd / INPUTS[kind][1])
            lab_img = sitk.GetImageFromArray(change_lab)
            lab_img.CopyInformation(img)
            sitk.WriteImage(lab_img, str(nd / "change_labels.nii.gz"), True)
    return reg_rows, case_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-root", required=True, help="<ct study>/evaluations")
    ap.add_argument("--roi", required=True)
    ap.add_argument("--patients", nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", default=["C1I1", "C0I0"], choices=list(ARMS))
    ap.add_argument("--seeds", nargs="+", default=["91", "92", "93"])
    ap.add_argument("--nifti-seeds", nargs="*", default=["91"])
    ap.add_argument("--mode", default="autoseg_centered")
    ap.add_argument("--split", default="testing1")
    ap.add_argument("--t", type=float, default=4.5)
    ap.add_argument("--min-region-ml", type=float, default=0.5)
    ap.add_argument("--min-component-ml", type=float, default=0.05)
    ap.add_argument("--fov-margin-mm", type=float, default=4.5)
    ap.add_argument("--raw-data-root", default="/home/shaohan/radformation-data/data",
                    help="for the other approved ROIs (labels-approved); empty string to skip")
    ap.add_argument("--window", type=float, nargs=2, default=[-160.0, 240.0], help="CT display window (HU)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    out = Path(args.output_dir)
    (out / "png").mkdir(parents=True, exist_ok=True)
    a = {k: getattr(args, k) for k in ("t", "min_region_ml", "min_component_ml", "fov_margin_mm", "roi",
                                        "raw_data_root", "nifti_seeds", "output_dir")}
    a["window"] = tuple(args.window)
    tail = Path(args.mode) / args.roi / args.split
    jobs = {pid: [] for pid in args.patients}
    for arm in args.arms:
        for seed in args.seeds:
            root = Path(args.eval_root) / ARMS[arm] / f"seed{seed}"
            dirs = {k: case_dirs(root / sub / tail) for k, (sub, _) in INPUTS.items()}
            for pid in args.patients:
                for kind in INPUTS:
                    d = dirs[kind].get(pid)
                    if d is None:
                        print(f"missing: {arm} seed{seed} {kind} patient {pid}", flush=True)
                        continue
                    jobs[pid].append((arm, seed, kind, d, dirs["approved"].get(pid) if kind == "autoseg" else None))

    reg_rows, case_rows = [], []
    with ProcessPoolExecutor(args.workers) as ex:
        for pid, (rr, cr) in zip(jobs, ex.map(one_patient, [(p, c, a) for p, c in jobs.items()])):
            reg_rows += rr
            case_rows += cr
            print(f"patient {pid}: {len(cr)} cases, {len(rr)} model regions", flush=True)
    rg, cs = pd.DataFrame(reg_rows), pd.DataFrame(case_rows)
    rg.to_csv(out / "regions.csv", index=False)
    cs.to_csv(out / "cases.csv", index=False)

    lines = [f"# {args.roi}: what the model changes on patients {', '.join(args.patients)}", "",
             f"Depth >= {args.t} mm, region deep core >= {args.min_region_ml} mL. Seeds {', '.join(args.seeds)}.", ""]
    bad = cs[cs["geometry_check_dice"] < 0.9]
    if len(bad):
        lines += [f"**Warning:** the raw {args.roi} label resampled to the crop matches the crop's approved "
                  f"contour with Dice < 0.9 in {len(bad)} cases, so the other-ROI overlaps may be misplaced.", ""]
    if len(cs):
        piv = cs.groupby(["patient_id", "arm", "input"])[["deep_change_ml", "deep_trim_ml", "deep_grow_ml",
                                                          "n_model_regions"]].mean().round(2)
        lines += ["## Deep change per case (mean over seeds)", "", piv.reset_index().to_markdown(index=False), ""]
    if len(rg):
        cols = [c for c in ("patient_id", "arm", "seed", "input", "kind", "deep_ml", "max_depth_mm", "z_rel",
                            "in_true_error", "also_on_clean", "hu_median", "in_other_rois", "in_no_roi") if c in rg]
        big = rg[rg["deep_ml"] >= 1.0].sort_values(["patient_id", "arm", "input", "seed", "deep_ml"],
                                                    ascending=[True, True, True, True, False])
        lines += ["## Model regions with >= 1 mL deep change", "",
                  "z_rel: 0/1 = first/last slice of the approved ROI in array z order (1 = superior for a standard "
                  "LPS crop). in_true_error / also_on_clean: share of the region.", "",
                  big[cols].round(2).to_markdown(index=False), ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}/report.md, regions.csv, cases.csv, png/, nifti/")


if __name__ == "__main__":
    main()
