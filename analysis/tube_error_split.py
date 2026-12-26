"""Split tube contour errors into end extent vs cross-section, and score each part.

For tubular ROIs (SpinalCord, Esophagus) most of the autoseg-vs-approved error can
sit where the tube stops (a convention as much as an error), while the depth-based
QA score mixes that with errors in the tube's cross-section. This script asks which
part the NSR-QA scores actually track, without retraining anything.

Per case (input = autoseg, reference = approved, rec = model output), for both the
true error (input vs approved) and the model's change (input vs rec):

  slices          axial slices with >= --min-slice-mm2 of contour, inside the scan FOV
  shared slab     slices where both masks have contour
  end part        voxels that differ on slices only one mask covers (the tube ends)
  cross-section   voxels that differ on shared slices
  sup_mm, inf_mm  how far the second mask reaches past the first at each end
                  (truth: + = approved goes further, i.e. autoseg too short;
                   model: + = rec extends the input, - = rec crops it)
  per-slice       centroid shift (mm), |area ratio - 1|, 1 - Dice on shared slices
  deep            depth >= t mm to the other surface (same rule as the QA score),
                  split into end and cross-section parts
  rel_deep        cross-section voxels deeper than --rel-frac x the input's per-slice
                  equivalent radius: a depth rule scaled to the tube width

Outputs (--output-dir):
  seed<S>/per_case.csv     one row per arm x patient: true_* and model_* columns
  composition.csv          how the true error divides between ends and cross-section
  score_vs_truth.csv       Spearman rho and AP (worst quarter of each truth as
                           positive) for every model score x truth component, per seed
                           and the seed mean
  If --flags is given (CSV with patient_id and a 0/1 column --flag-col), clinical AP
  of every score is added (flag_ap.csv).

  python -m analysis.tube_error_split --eval-root <study>/evaluations --roi SpinalCord \
    --seeds 91 92 93 --arms C0I0 C1I1 --t 2.25 --workers 8 \
    --output-dir <study>/evaluations_floor_corrected/tube_error_split
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, stats

from analysis.ablation_corruption_ct import ap_at
from analysis.calibrate_nsrqa_depth_threshold import case_dirs, load, scan_fov_mask
from analysis.region_detection_ct import ARMS, arm_root, depth_map

PARTS = ("true", "model")


def slice_stats(a: np.ndarray, b: np.ndarray, valid_z: np.ndarray, sp, min_px: int, sup_high: bool):
    """End/cross-section geometry of b relative to a. Arrays are z, y, x."""
    area_a = a.sum(axis=(1, 2))
    area_b = b.sum(axis=(1, 2))
    za = (area_a >= min_px) & valid_z
    zb = (area_b >= min_px) & valid_z
    shared = za & zb
    out = {"n_shared_slices": int(shared.sum())}

    def ends(z):
        idx = np.nonzero(z)[0]
        return (idx.min(), idx.max()) if idx.size else (None, None)

    (a_lo, a_hi), (b_lo, b_hi) = ends(za), ends(zb)
    if a_lo is None or b_lo is None:
        out.update(sup_mm=np.nan, inf_mm=np.nan)
    else:
        hi_mm = (b_hi - a_hi) * sp[0]  # + = b reaches further toward high index
        lo_mm = (a_lo - b_lo) * sp[0]  # + = b reaches further toward low index
        out["sup_mm"], out["inf_mm"] = (hi_mm, lo_mm) if sup_high else (lo_mm, hi_mm)
    out["end_len_mm"] = float(np.nansum(np.abs([out["sup_mm"], out["inf_mm"]])))

    shifts, area_dev, one_m_dice, rel_shift = [], [], [], []
    for z in np.nonzero(shared)[0]:
        sa, sb = a[z], b[z]
        ca = np.array(ndimage.center_of_mass(sa)) * sp[1:]
        cb = np.array(ndimage.center_of_mass(sb)) * sp[1:]
        d = float(np.linalg.norm(ca - cb))
        shifts.append(d)
        r = np.sqrt(area_a[z] * sp[1] * sp[2] / np.pi)
        rel_shift.append(d / r if r > 0 else np.nan)
        area_dev.append(abs(area_b[z] / area_a[z] - 1.0))
        one_m_dice.append(1.0 - 2.0 * (sa & sb).sum() / (area_a[z] + area_b[z]))
    q = lambda v, p: float(np.nanpercentile(v, p)) if len(v) else np.nan  # noqa: E731
    out.update(
        xs_shift_p95_mm=q(shifts, 95), xs_shift_max_mm=q(shifts, 100),
        xs_rel_shift_p95=q(rel_shift, 95), xs_area_dev_med=q(area_dev, 50), xs_area_dev_p95=q(area_dev, 95),
        xs_1mdice_mean=float(np.mean(one_m_dice)) if one_m_dice else np.nan,
    )
    return out, shared


def part_metrics(a, b, valid, valid_z, sp, vml, a_args, sup_high):
    """All metrics of b vs a (truth: a = input, b = approved; model: a = input, b = rec)."""
    min_px = max(1, int(round(a_args["min_slice_mm2"] / (sp[1] * sp[2]))))
    out, shared = slice_stats(a, b, valid_z, sp, min_px, sup_high)
    diff = a ^ b
    if valid is not None:
        diff &= valid
    sh = shared[:, None, None]
    out["err_ml"] = float(diff.sum() * vml)
    out["end_ml"] = float((diff & ~sh).sum() * vml)
    out["xs_ml"] = float((diff & sh).sum() * vml)
    depth, _ = depth_map(a, b, sp, vml, a_args["min_component_ml"], valid)
    deep = depth >= a_args["t"] - 1e-6
    out["deep_ml"] = float(deep.sum() * vml)
    out["end_deep_ml"] = float((deep & ~sh).sum() * vml)
    out["xs_deep_ml"] = float((deep & sh).sum() * vml)
    r = np.sqrt(a.sum(axis=(1, 2)) * sp[1] * sp[2] / np.pi)  # input's equivalent radius per slice
    rel = depth >= np.maximum(a_args["rel_frac"] * r, sp[1])[:, None, None]
    out["xs_rel_deep_ml"] = float((rel & (depth > 0) & sh).sum() * vml)
    return out


def score_case(job):
    arm, pid, case_dir, a_args = job
    import SimpleITK as sitk

    img = sitk.ReadImage(str(case_dir / "autoseg_input.nii.gz"))
    sp = np.array(tuple(reversed(img.GetSpacing())))
    vml = float(np.prod(img.GetSpacing())) / 1000.0
    sup_high = img.GetDirection()[8] > 0  # LPS: +z is superior
    inp = sitk.GetArrayFromImage(img) > 0
    app = load(case_dir / "approved.nii.gz")
    rec = load(case_dir / "nsrqa_reconstruction.nii.gz")
    valid = scan_fov_mask(case_dir / "ct.nii.gz", a_args["fov_margin_mm"])
    valid_z = valid[:, 0, 0].copy() if valid is not None else np.ones(inp.shape[0], bool)
    row = {"arm": arm, "patient_id": pid}
    for name, other in (("true", app), ("model", rec)):
        m = part_metrics(inp, other, valid, valid_z, sp, vml, a_args, sup_high)
        row.update({f"{name}_{k}": v for k, v in m.items()})
    return row


SCORES = ["model_deep_ml", "model_end_deep_ml", "model_xs_deep_ml", "model_xs_rel_deep_ml", "model_end_ml",
          "model_end_len_mm", "model_xs_ml", "model_xs_shift_p95_mm", "model_xs_area_dev_p95"]
TRUTHS = ["true_deep_ml", "true_end_deep_ml", "true_xs_deep_ml", "true_end_len_mm", "true_end_ml", "true_xs_ml",
          "true_xs_shift_p95_mm", "true_xs_1mdice_mean"]


def collect(seed: str, args) -> pd.DataFrame:
    out = Path(args.output_dir) / f"seed{seed}"
    path = out / "per_case.csv"
    if args.reuse_cache and path.exists():
        return pd.read_csv(path, dtype={"patient_id": str})
    out.mkdir(parents=True, exist_ok=True)
    tail = Path(args.mode) / args.roi / args.split
    a_args = {k: getattr(args, k) for k in ("t", "min_component_ml", "fov_margin_mm", "min_slice_mm2", "rel_frac")}
    jobs = []
    for arm in args.arms:
        cases = case_dirs(arm_root(arm, args) / f"seed{seed}" / "actual_autoseg_cases" / tail)
        if not cases:
            raise SystemExit(f"[seed{seed} {arm}] no cases under {arm_root(arm, args)}")
        jobs += [(arm, pid, d, a_args) for pid, d in cases.items()]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(score_case, jobs, chunksize=2))
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"seed{seed}: {len(df)} rows -> {path}", flush=True)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-root", required=True)
    ap.add_argument("--seeds", nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", default=["C0I0", "C1I1"], choices=list(ARMS))
    ap.add_argument("--arm-root", action="append", default=[], help="LABEL=<arm dir> for an arm outside --eval-root")
    ap.add_argument("--roi", required=True)
    ap.add_argument("--mode", default="autoseg_centered")
    ap.add_argument("--split", default="testing1")
    ap.add_argument("--t", type=float, default=2.25, help="depth threshold (mm), as the QA score for this ROI")
    ap.add_argument("--rel-frac", type=float, default=0.5, help="relative depth: fraction of the tube radius")
    ap.add_argument("--min-component-ml", type=float, default=0.05)
    ap.add_argument("--min-slice-mm2", type=float, default=10.0, help="a slice counts as covered above this area")
    ap.add_argument("--fov-margin-mm", type=float, default=4.5)
    ap.add_argument("--top-frac", type=float, default=0.25, help="AP positives: worst fraction of each truth")
    ap.add_argument("--exclude", default="")
    ap.add_argument("--flags", default="", help="optional CSV: patient_id + 0/1 flag column for clinical AP")
    ap.add_argument("--flag-col", default="flagged")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--reuse-cache", action="store_true")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    data = {s: collect(s, args) for s in args.seeds}
    excl = {e.strip() for e in args.exclude.split(",") if e.strip()}
    pids = sorted(set.intersection(*[set(df[df.arm == a].patient_id) for df in data.values() for a in args.arms])
                  - excl, key=lambda s: (len(s), s))
    by = {s: {a: df[df.arm == a].set_index("patient_id").loc[pids] for a in args.arms} for s, df in data.items()}
    truth = next(iter(next(iter(by.values())).values()))[TRUTHS + ["true_err_ml", "true_sup_mm", "true_inf_mm"]]
    n = len(pids)

    # 1. Where the true error sits.
    err = truth["true_err_ml"].replace(0, np.nan)
    comp = {
        "roi": args.roi, "n": n,
        "pooled_end_share": float(truth["true_end_ml"].sum() / truth["true_err_ml"].sum()),
        "pooled_end_share_deep": float(truth["true_end_deep_ml"].sum() / max(truth["true_deep_ml"].sum(), 1e-9)),
        "median_case_end_share": float((truth["true_end_ml"] / err).median()),
        "median_end_len_mm": float(truth["true_end_len_mm"].median()),
        "median_sup_mm": float(truth["true_sup_mm"].median()), "median_inf_mm": float(truth["true_inf_mm"].median()),
        "median_xs_shift_p95_mm": float(truth["true_xs_shift_p95_mm"].median()),
        "median_xs_1mdice": float(truth["true_xs_1mdice_mean"].median()),
        "rho_end_vs_xs_deep": float(stats.spearmanr(truth["true_end_deep_ml"], truth["true_xs_deep_ml"])[0]),
    }
    pd.DataFrame([comp]).to_csv(out / "composition.csv", index=False)

    # 2. Which truth component each score tracks.
    rows = []
    k = max(1, int(round(args.top_frac * n)))
    for s, d in by.items():
        for a, df in d.items():
            for sc in SCORES:
                x = df[sc].fillna(0).to_numpy()
                for tr in TRUTHS:
                    y = truth[tr].fillna(0).to_numpy()
                    pos = np.zeros(n, bool)
                    pos[np.argsort(-y, kind="stable")[:k]] = True
                    rho = float(stats.spearmanr(x, y)[0]) if np.std(x) > 0 and np.std(y) > 0 else np.nan
                    rows.append({"seed": s, "arm": a, "score": sc, "truth": tr, "rho": rho, "ap_top": ap_at(x, pos)})
    sv = pd.DataFrame(rows)
    mean = sv.groupby(["arm", "score", "truth"], as_index=False)[["rho", "ap_top"]].mean().assign(seed="mean")
    pd.concat([sv, mean], ignore_index=True).to_csv(out / "score_vs_truth.csv", index=False)

    flag_tab = None
    if args.flags:
        fl = pd.read_csv(args.flags, dtype={"patient_id": str}).set_index("patient_id")[args.flag_col]
        pos = fl.reindex(pids).fillna(0).astype(int).to_numpy().astype(bool)
        frows = [{"seed": s, "arm": a, "score": sc, "clinical_ap": ap_at(df[sc].fillna(0).to_numpy(), pos)}
                 for s, d in by.items() for a, df in d.items() for sc in SCORES]
        flag_tab = pd.DataFrame(frows).groupby(["arm", "score"], as_index=False)["clinical_ap"].mean()
        flag_tab.assign(n_flagged=int(pos.sum()), chance=float(pos.mean())).to_csv(out / "flag_ap.csv", index=False)

    (out / "metadata.json").write_text(json.dumps({
        "eval_root": args.eval_root, "roi": args.roi, "seeds": args.seeds, "arms": args.arms, "n_patients": n,
        "excluded": sorted(excl), "t": args.t, "rel_frac": args.rel_frac, "min_slice_mm2": args.min_slice_mm2,
        "top_frac": args.top_frac, "flags": args.flags or None}, indent=2))

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(f"\n{args.roi}: n={n}\nWhere the true error is:")
        print(pd.DataFrame([comp]).round(3).T.to_string(header=False))
        print("\nTruth medians:")
        print(truth.median().round(2).to_string())
        m = mean.pivot_table(index=["arm", "score"], columns="truth", values="rho").round(2)
        print("\nSpearman rho, seed mean (rows: model score, columns: truth component):")
        print(m[TRUTHS].to_string())
        m = mean.pivot_table(index=["arm", "score"], columns="truth", values="ap_top").round(2)
        print(f"\nAP with the worst {args.top_frac:.0%} of each truth as positive (chance {k / n:.2f}):")
        print(m[TRUTHS].to_string())
        if flag_tab is not None:
            print("\nClinical AP:")
            print(flag_tab.pivot(index="score", columns="arm", values="clinical_ap").round(3).to_string())
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
