"""Re-evaluate the NSR-QA studies against the clinical MAD-based OOD definition.

Truth (per ROI, from the raw autoseg vs approved labels at native resolution):
  1. Baseline = Month-1 cases (cohort month1; a patient also in Month3 counts as
     Month3, as in the temporal split). Per ROI and metric (DSC, HD95): median x~,
     MAD = median|x - x~|, s_MAD = 1.4826 * MAD.
  2. Floor: s_eff = max(s_MAD, P25 of s_MAD across the site's ROIs for that metric)
     (--floor-rois, default the 16 thorax ROIs of the temporal study).
  3. Asymmetric limits (thorax A=5, B=3; pelvis A=B=3 via --A/--B):
       DSC  : LCL = x~ - A s, UCL = x~ + B s
       HD95 : LCL = x~ - B s, UCL = x~ + A s
  4. Sentinels: DSC == 1.0 or HD == 0.0 (identical contours) are flagged separately.
     Optional pragmatic caps (--cap ROI:dsc_min:0.5, ROI:hd_max:150) tighten a limit.
  HD: --hd-metric hdmax_mm (default; maximum Hausdorff, which is what the clinical
  workbook's "haus" values are: e.g. Lung_L 47 = 24 mm vs HD95 1.3 mm) or hd95_mm.
  At native resolution HD95 is one voxel (~1.09 mm) for most Month-1 cases, so its
  MAD is ~0.001 mm and about half of Month-3 cases would be flagged.
  5. Months 2 and 3 are checked against the fixed Month-1 limits.
  Labels: ood_poor = DSC < LCL or HD95 > UCL (the poorer-agreement side: what a QA
  model should find); ood_good = DSC > UCL or HD95 < LCL; ood_any = either, or a sentinel.
  HD95 = 95th percentile of the pooled symmetric surface distances (both directions).

Continuous evaluation (primary): severity = max(z_dsc, z_hd), the poor-side robust z in
  units of s (z_dsc = (x~ - DSC)/s, z_hd = (HD - x~)/s; OOD <=> severity > A). Per study and
  arm, Spearman rho between the seed-mean QA score and severity / z_dsc / z_hd, on all cases
  and on severity >= 1, with a patient bootstrap CI and the paired C1I1 - C0I0 difference.
  Scatter plots per study and pooled over ROIs (QA score as a within-ROI percentile rank),
  one row each for severity, z_dsc and z_hd.
  With --clinical-csv the workbook's DSC / HD values are compared with the recomputed ones
  (metric_check_*), and the clinically flagged cases are highlighted.

Binary evaluation (secondary; Month3 = testing1, the only cases no model was trained on):
  For each study (ROI=path), arm and score column, per seed and for the seed-mean score:
  n, n_ood, AP, AUC (secondary), precision/recall/enrichment at k (--ks), and for
  C1I1 - C0I0 a paired patient bootstrap of the AP and precision@k difference.
  Default score = qa_change_deep<t>_ml, t = the ROI profile's truth depth (4.5 mm
  large solid, 3 mm tubular), the same deep-change score as the region evaluation.
  If the study has region_detection/patient_truth.csv, the OOD labels are crossed
  with the depth-matched positives.

  python -m analysis.mad_ood_eval --output-dir /scratch/.../mad_ood_eval_v1 \
    --study Lung_L=/scratch/.../lung_l_ct_contour_nsrqa_v1 --study Liver=/scratch/.../liver_ct_contour_nsrqa_v1
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml
from scipy import ndimage, stats
from sklearn.metrics import average_precision_score, roc_auc_score

from analysis.characterize_lung_error_fields import build_temporal_split
from analysis.make_roi_pipeline_configs import PROFILE_SETTINGS, REGISTRY

STRUCT6 = ndimage.generate_binary_structure(3, 1)
ARM_FILES = {"C0I0": "contour_only_no_corruption", "C1I1": "ct_contour_corruption",
             "C1I0": "contour_only_v3", "C0I1": "ct_contour_no_corruption", "ct_only": "ct_only_segmenter"}


# ----------------------------------------------------------------------------- metrics
def read(path: Path):
    img = sitk.ReadImage(str(path))
    return img, sitk.GetArrayFromImage(img) > 0


def on_grid(img: sitk.Image, arr: np.ndarray, ref: sitk.Image) -> np.ndarray:
    same = (img.GetSize() == ref.GetSize() and np.allclose(img.GetSpacing(), ref.GetSpacing(), atol=1e-5)
            and np.allclose(img.GetOrigin(), ref.GetOrigin(), atol=1e-3)
            and np.allclose(img.GetDirection(), ref.GetDirection(), atol=1e-5))
    if same:
        return arr
    m = sitk.GetImageFromArray(arr.astype(np.uint8))
    m.CopyInformation(img)
    return sitk.GetArrayFromImage(sitk.Resample(m, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0,
                                                sitk.sitkUInt8)) > 0


def dsc_hd(a: np.ndarray, b: np.ndarray, spacing_zyx) -> tuple[float, float, float]:
    """DSC, HD95 (pooled symmetric surface distances) and the maximum Hausdorff distance."""
    if not a.any() or not b.any():
        return np.nan, np.nan, np.nan
    dsc = 2.0 * (a & b).sum() / (a.sum() + b.sum())
    # crop to the union bounding box (+ margin) before the distance transforms
    idx = np.nonzero(a | b)
    sl = tuple(slice(max(int(v.min()) - 2, 0), int(v.max()) + 3) for v in idx)
    a, b = a[sl], b[sl]
    sa = a & ~ndimage.binary_erosion(a, STRUCT6, border_value=0)
    sb = b & ~ndimage.binary_erosion(b, STRUCT6, border_value=0)
    da = ndimage.distance_transform_edt(~sa, sampling=spacing_zyx)
    db = ndimage.distance_transform_edt(~sb, sampling=spacing_zyx)
    both = np.concatenate([db[sa], da[sb]])
    return float(dsc), float(np.percentile(both, 95)), float(both.max())


def one_case(job) -> dict:
    pid, roi, month, root = job
    row = {"patient_id": int(pid), "roi": roi, "month": month}
    ap_ = root / "labels-approved" / f"patient{pid}_{roi}_approved.nii.gz"
    au_ = root / "labels-autoseg" / f"patient{pid}_{roi}_autoseg.nii.gz"
    if not (ap_.is_file() and au_.is_file()):
        row["status"] = "missing"
        return row
    try:
        a_img, app = read(ap_)
        u_img, auto = read(au_)
        auto = on_grid(u_img, auto, a_img)
        if not app.any() or not auto.any():
            row["status"] = "empty"
            return row
        row["dsc"], row["hd95_mm"], row["hdmax_mm"] = dsc_hd(auto, app, tuple(reversed(a_img.GetSpacing())))
        row["status"] = "ok"
    except Exception as exc:  # report per case, keep going
        row["status"] = f"error: {exc}"
    return row


# ----------------------------------------------------------------------------- limits
def limits(base: pd.DataFrame, A: float, B: float, floor_q: float, caps: list[str]) -> pd.DataFrame:
    rows = []
    for (roi, metric), v in base.melt(id_vars="roi", value_vars=["dsc", "hd_mm"], var_name="metric").dropna() \
            .groupby(["roi", "metric"])["value"]:
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med)))
        rows.append({"roi": roi, "metric": metric, "n_month1": int(v.size), "median": med, "mad": mad,
                     "s_mad": 1.4826 * mad})
    lim = pd.DataFrame(rows)
    lim["floor"] = lim.groupby("metric")["s_mad"].transform(lambda s: float(np.percentile(s, floor_q)))
    lim["s_eff"] = np.maximum(lim["s_mad"], lim["floor"])
    lim["floored"] = lim["s_mad"] < lim["floor"]
    dsc = lim["metric"] == "dsc"
    lim["lcl"] = np.where(dsc, lim["median"] - A * lim["s_eff"], lim["median"] - B * lim["s_eff"])
    lim["ucl"] = np.where(dsc, lim["median"] + B * lim["s_eff"], lim["median"] + A * lim["s_eff"])
    for spec in caps:  # ROI:dsc_min:0.5 or ROI:hd_max:150 -> tighter limit only
        roi, kind, val = spec.split(":")
        m = (lim["roi"] == roi) & (lim["metric"] == ("dsc" if kind == "dsc_min" else "hd_mm"))
        if kind == "dsc_min":
            lim.loc[m, "lcl"] = np.maximum(lim.loc[m, "lcl"], float(val))
        else:
            lim.loc[m, "ucl"] = np.minimum(lim.loc[m, "ucl"], float(val))
    return lim


def flag(cases: pd.DataFrame, lim: pd.DataFrame) -> pd.DataFrame:
    w = lim.pivot(index="roi", columns="metric", values=["lcl", "ucl"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    c = cases.merge(w, left_on="roi", right_index=True, how="left")
    c["dsc_low"] = c["dsc"] < c["lcl_dsc"]
    c["dsc_high"] = c["dsc"] > c["ucl_dsc"]
    c["hd_high"] = c["hd_mm"] > c["ucl_hd_mm"]
    c["hd_low"] = c["hd_mm"] < c["lcl_hd_mm"]
    c["sentinel"] = (c["dsc"] >= 1.0) | (c["hd_mm"] <= 0.0)
    c["ood_poor"] = c["dsc_low"] | c["hd_high"]
    c["ood_good"] = (c["dsc_high"] | c["hd_low"]) & ~c["ood_poor"]
    c["ood_any"] = c["ood_poor"] | c["ood_good"] | c["sentinel"]
    return c


# ----------------------------------------------------------------------------- evaluation
def at_k(y: np.ndarray, s: np.ndarray, k: int) -> tuple[float, float]:
    top = np.argsort(-s, kind="stable")[:k]
    hit = y[top].sum()
    return hit / k, hit / max(y.sum(), 1)


def rank_metrics(y: np.ndarray, s: np.ndarray, ks) -> dict:
    out = {"n": int(y.size), "n_ood": int(y.sum()), "base_rate": float(y.mean())}
    ok = 0 < y.sum() < y.size
    out["ap"] = float(average_precision_score(y, s)) if ok else np.nan
    out["auc"] = float(roc_auc_score(y, s)) if ok else np.nan
    for k in ks:
        p, r = at_k(y, s, k)
        out[f"prec@{k}"], out[f"recall@{k}"] = p, r
        out[f"enrich@{k}"] = p / out["base_rate"] if out["base_rate"] > 0 else np.nan
    return out


def load_scores(study: Path, arm: str, seed: str) -> pd.DataFrame | None:
    p = study / "evaluations_floor_corrected" / f"seed{seed}" / f"{ARM_FILES[arm]}_floor_corrected_scores.csv"
    if not p.is_file():
        return None
    d = pd.read_csv(p)
    d["patient_id"] = d["patient_id"].astype(int)
    return d


def evaluate(roi: str, study: Path, ood: pd.DataFrame, args, rng) -> tuple[list, list, list]:
    reg = yaml.safe_load(Path(REGISTRY).read_text(encoding="utf-8"))["rois"].get(roi, {})
    t = PROFILE_SETTINGS.get(reg.get("profile"), PROFILE_SETTINGS["large_solid"])["TRUTH_T"]
    score_cols = [f"qa_change_deep{t:g}_ml"] + list(args.extra_scores)
    lab = ood[(ood["roi"] == roi) & (ood["month"] == "month3") & (ood["status"] == "ok")] \
        .set_index("patient_id")
    per_seed, pooled, diffs = [], [], []
    for label in args.label:
        mean_scores = {}
        for arm in args.arms:
            for col in score_cols:
                seed_vals = []
                for seed in args.seeds:
                    d = load_scores(study, arm, seed)
                    if d is None or col not in d:
                        continue
                    d = d[d["patient_id"].isin(lab.index)].set_index("patient_id")[col]
                    seed_vals.append(d)
                    y = lab.loc[d.index, label].to_numpy(bool)
                    per_seed.append({"roi": roi, "label": label, "arm": arm, "score": col, "seed": seed,
                                     **rank_metrics(y, d.to_numpy(float), args.ks)})
                if not seed_vals:
                    continue
                m = pd.concat(seed_vals, axis=1).mean(axis=1)
                mean_scores[(arm, col)] = m
                y = lab.loc[m.index, label].to_numpy(bool)
                pooled.append({"roi": roi, "label": label, "arm": arm, "score": col, "seed": "mean",
                               "n_seeds": len(seed_vals), **rank_metrics(y, m.to_numpy(float), args.ks)})
        # paired bootstrap of C1I1 - C0I0 on the seed-mean score
        for col in score_cols:
            if ("C1I1", col) not in mean_scores or ("C0I0", col) not in mean_scores:
                continue
            a, b = mean_scores[("C1I1", col)], mean_scores[("C0I0", col)]
            idx = a.index.intersection(b.index)
            y = lab.loc[idx, label].to_numpy(bool)
            if not 0 < y.sum() < y.size:
                continue
            sa, sb = a.loc[idx].to_numpy(float), b.loc[idx].to_numpy(float)
            k = args.ks[0]
            est = {"ap": average_precision_score(y, sa) - average_precision_score(y, sb),
                   f"prec@{k}": at_k(y, sa, k)[0] - at_k(y, sb, k)[0]}
            boots = {m: [] for m in est}
            for _ in range(args.bootstrap):
                i = rng.integers(0, y.size, y.size)
                if not 0 < y[i].sum() < y.size:
                    continue
                boots["ap"].append(average_precision_score(y[i], sa[i]) - average_precision_score(y[i], sb[i]))
                boots[f"prec@{k}"].append(at_k(y[i], sa[i], k)[0] - at_k(y[i], sb[i], k)[0])
            for m, v in est.items():
                bv = np.asarray(boots[m])
                diffs.append({"roi": roi, "label": label, "score": col, "metric": m, "C1I1_minus_C0I0": float(v),
                              "ci_lo": float(np.percentile(bv, 2.5)) if bv.size else np.nan,
                              "ci_hi": float(np.percentile(bv, 97.5)) if bv.size else np.nan,
                              "p_gt_0": float((bv > 0).mean()) if bv.size else np.nan})
    return per_seed, pooled, diffs


# ----------------------------------------------------------------------------- continuous severity
def add_severity(c: pd.DataFrame, lim: pd.DataFrame) -> pd.DataFrame:
    """Poor-side robust z per metric (units of s_eff) and severity = max of the two.

    z_dsc = (x~ - DSC) / s, z_hd = (HD - x~) / s; severity > A <=> ood_poor (without caps)."""
    w = lim.pivot(index="roi", columns="metric", values=["median", "s_eff"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    c = c.merge(w, left_on="roi", right_index=True, how="left")
    c["z_dsc"] = (c["median_dsc"] - c["dsc"]) / c["s_eff_dsc"]
    c["z_hd"] = (c["hd_mm"] - c["median_hd_mm"]) / c["s_eff_hd_mm"]
    c["severity"] = c[["z_dsc", "z_hd"]].max(axis=1, skipna=False)
    return c


def hd_check(cases: pd.DataFrame, cl: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clinical workbook values vs the recomputed metrics on the same patient / ROI / month."""
    m = cl.merge(cases[["patient_id", "roi", "month", "dsc", "hd95_mm", "hdmax_mm"]],
                 on=["patient_id", "roi", "month"], how="inner")
    rows, summ = [], []
    for metric, cands in (("dice", ["dsc"]), ("haus", ["hdmax_mm", "hd95_mm"])):
        d = m[m["metric"].astype(str).str.lower() == metric].dropna(subset=cands)
        for cand in cands:
            diff = d[cand] - d["value"]
            tol = 0.005 if metric == "dice" else 1.5
            rho = stats.spearmanr(d["value"], d[cand])[0] if len(d) > 2 else np.nan
            summ.append({"clinical_metric": metric, "recomputed": cand, "n": len(d),
                         "median_diff": float(diff.median()) if len(d) else np.nan,
                         "median_abs_diff": float(diff.abs().median()) if len(d) else np.nan,
                         "p90_abs_diff": float(diff.abs().quantile(0.9)) if len(d) else np.nan,
                         f"share_within_tol": float((diff.abs() <= tol).mean()) if len(d) else np.nan,
                         "tol": tol, "spearman": rho})
            rows.append(d.assign(recomputed=cand, recomputed_value=d[cand], diff=diff)[
                ["patient_id", "roi", "month", "metric", "value", "recomputed", "recomputed_value", "diff",
                 "failed_limit"]])
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), pd.DataFrame(summ)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return np.nan
    return float(stats.spearmanr(x[ok], y[ok])[0])


def boot_ci(x: np.ndarray, y: np.ndarray, rng, n: int, z: np.ndarray | None = None):
    """Patient bootstrap of spearman(x, y), or of spearman(x, y) - spearman(z, y) if z is given."""
    vals = []
    for _ in range(n):
        i = rng.integers(0, x.size, x.size)
        v = spearman(x[i], y[i]) - (spearman(z[i], y[i]) if z is not None else 0.0)
        if np.isfinite(v):
            vals.append(v)
    v = np.asarray(vals)
    if not v.size:
        return np.nan, np.nan, np.nan
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), float((v > 0).mean())


TARGETS = ("severity", "z_dsc", "z_hd")
TARGET_LABEL = {"severity": "MAD severity = max(z_dsc, z_hd), poor side",
                "z_dsc": "z_dsc = (median DSC - DSC) / s, Dice alone",
                "z_hd": "z_hd = (HD - median HD) / s, Hausdorff alone"}


def correlate(roi: str, study: Path, flagged: pd.DataFrame, args, rng):
    """Spearman between each arm's QA score and the MAD severity, per seed and seed-mean."""
    reg = yaml.safe_load(Path(REGISTRY).read_text(encoding="utf-8"))["rois"].get(roi, {})
    t = PROFILE_SETTINGS.get(reg.get("profile"), PROFILE_SETTINGS["large_solid"])["TRUTH_T"]
    primary = f"qa_change_deep{t:g}_ml"
    lab = flagged[(flagged["roi"] == roi) & (flagged["month"] == "month3") & (flagged["status"] == "ok")] \
        .set_index("patient_id")
    rows, means = [], {}
    for arm in args.arms:
        for col in [primary] + list(args.extra_scores):
            seeds = {}
            for seed in args.seeds:
                d = load_scores(study, arm, seed)
                if d is not None and col in d:
                    seeds[seed] = d[d["patient_id"].isin(lab.index)].set_index("patient_id")[col]
            if not seeds:
                continue
            m = pd.concat(seeds.values(), axis=1).mean(axis=1)
            means[(arm, col)] = m
            for target in TARGETS:
                y = lab.loc[m.index, target].to_numpy(float)
                for subset in ("all", "severity>=1"):
                    keep = np.ones(y.size, bool) if subset == "all" else \
                        (lab.loc[m.index, "severity"].to_numpy(float) >= 1.0)
                    x = m.to_numpy(float)[keep]
                    yy = y[keep]
                    per_seed = [spearman(s.reindex(m.index).to_numpy(float)[keep], yy) for s in seeds.values()]
                    r = {"roi": roi, "arm": arm, "score": col, "primary": col == primary, "target": target,
                         "subset": subset, "n": int(keep.sum()), "rho": spearman(x, yy),
                         "rho_seed_mean": float(np.nanmean(per_seed)) if per_seed else np.nan,
                         "rho_seed_sd": float(np.nanstd(per_seed)) if len(per_seed) > 1 else np.nan}
                    if col == primary:
                        r["ci_lo"], r["ci_hi"], _ = boot_ci(x, yy, rng, args.bootstrap)
                    rows.append(r)
    diffs = []
    if ("C1I1", primary) in means and ("C0I0", primary) in means:
        a, b = means[("C1I1", primary)], means[("C0I0", primary)]
        idx = a.index.intersection(b.index)
        for target in TARGETS:
            for subset in ("all", "severity>=1"):
                keep = np.ones(len(idx), bool) if subset == "all" else \
                    (lab.loc[idx, "severity"].to_numpy(float) >= 1.0)
                y = lab.loc[idx, target].to_numpy(float)[keep]
                xa, xb = a.loc[idx].to_numpy(float)[keep], b.loc[idx].to_numpy(float)[keep]
                lo, hi, p = boot_ci(xa, y, rng, args.bootstrap, z=xb)
                diffs.append({"roi": roi, "score": primary, "target": target, "subset": subset, "n": int(keep.sum()),
                              "rho_C1I1": spearman(xa, y), "rho_C0I0": spearman(xb, y),
                              "diff": spearman(xa, y) - spearman(xb, y), "ci_lo": lo, "ci_hi": hi, "p_gt_0": p})
    return rows, diffs, means, primary, lab


def plot_study(path: Path, tag: str, roi: str, means: dict, primary: str, lab: pd.DataFrame, arms, A: float,
               flag_col: str, corr: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = [a for a in arms if (a, primary) in means]
    if not arms:
        return
    # rows: combined severity, then each metric alone; the poor-side limit is A for all three
    fig, axes = plt.subplots(len(TARGETS), len(arms), figsize=(6.2 * len(arms), 5.2 * len(TARGETS)),
                             squeeze=False)
    for row, target in zip(axes, TARGETS):
        for ax, arm in zip(row, arms):
            s = means[(arm, primary)]
            sev = lab.loc[s.index, target].to_numpy(float)
            y = s.to_numpy(float)
            flagged = lab.loc[s.index, flag_col].to_numpy(bool)
            ax.scatter(sev[~flagged], y[~flagged], s=22, c="#2a78d6", alpha=0.75, label="not flagged")
            ax.scatter(sev[flagged], y[flagged], s=40, c="#eb6834", edgecolors="k", linewidths=0.5,
                       label=f"{flag_col}")
            for pid, xv, yv, f in zip(s.index, sev, y, flagged):
                if f or xv > A:
                    ax.annotate(str(pid), (xv, yv), fontsize=7, xytext=(3, 3), textcoords="offset points")
            ax.axvline(A, ls="--", c="gray", lw=1)
            ax.set_xscale("symlog", linthresh=1.0)
            ax.set_yscale("symlog", linthresh=0.1)
            r = corr[(corr["arm"] == arm) & (corr["target"] == target) & corr["primary"]]
            txt = ", ".join(f"{q.subset}: rho {q.rho:.2f} [{q.ci_lo:.2f}, {q.ci_hi:.2f}] n={q.n}"
                            for q in r.itertuples())
            ax.set_title(f"{arm} vs {target}\n{txt}", fontsize=8)
            ax.set_xlabel(f"{TARGET_LABEL[target]} (units of s; dashed = OOD limit)")
            ax.set_ylabel(f"{primary} (seed mean)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7, loc="upper left")
    fig.suptitle(f"{roi} | {tag} | Month 3", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_pooled(path: Path, items: list, arms, A: float, flag_col: str):
    """All ROIs: QA score as a within-ROI percentile rank vs MAD severity."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(TARGETS), len(arms), figsize=(6.2 * len(arms), 5.2 * len(TARGETS)),
                             squeeze=False)
    rows = []
    for axrow, target in zip(axes, TARGETS):
        for ax, arm in zip(axrow, arms):
            xs, ys = [], []
            for roi, tag, means, primary, lab in items:
                if (arm, primary) not in means:
                    continue
                s = means[(arm, primary)]
                sev = lab.loc[s.index, target].to_numpy(float)
                pr = stats.rankdata(s.to_numpy(float)) / len(s)
                f = lab.loc[s.index, flag_col].to_numpy(bool)
                ax.scatter(sev, pr, s=np.where(f, 34, 14), alpha=0.7, label=f"{roi} ({tag})",
                           edgecolors=np.where(f, "k", "none"), linewidths=0.6)
                xs.append(sev)
                ys.append(pr)
            if xs:
                x, y = np.concatenate(xs), np.concatenate(ys)
                rows.append({"target": target, "arm": arm, "n": int(np.isfinite(x).sum()),
                             "rho_pooled": spearman(y, x)})
                ax.set_title(f"{arm} vs {target}: pooled rho {rows[-1]['rho_pooled']:.2f} "
                             f"(black edge = {flag_col})", fontsize=9)
            ax.axvline(A, ls="--", c="gray", lw=1)
            ax.set_xscale("symlog", linthresh=1.0)
            ax.set_xlabel(f"{TARGET_LABEL[target]} (units of s)")
            ax.set_ylabel("QA score, percentile rank within ROI")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return pd.DataFrame(rows)


def severity_bins(A: float):
    """Bin edges / labels for the box plots: inside 1 s, 1-3 s, 3 s to the OOD limit, beyond it."""
    edges = [-np.inf, 1.0, 3.0, A, np.inf]
    labels = ["<1", "1-3", f"3-{A:g}", f">{A:g} (OOD)"]
    return edges, labels


def _bin(values: np.ndarray, A: float) -> np.ndarray:
    edges, labels = severity_bins(A)
    idx = np.digitize(values, edges[1:-1], right=False)
    out = np.array([labels[i] for i in idx], dtype=object)
    out[~np.isfinite(values)] = None
    return out


def _box(ax, groups: list, labels: list, flags: list, log: bool):
    rng = np.random.default_rng(0)
    data = [g if len(g) else np.array([np.nan]) for g in groups]
    ax.boxplot(data, widths=0.55, showfliers=False, medianprops={"color": "k"},
               boxprops={"color": "#555"}, whiskerprops={"color": "#555"}, capprops={"color": "#555"})
    for i, (g, f) in enumerate(zip(groups, flags), start=1):
        if not len(g):
            continue
        x = i + rng.uniform(-0.18, 0.18, len(g))
        ax.scatter(x[~f], g[~f], s=14, c="#2a78d6", alpha=0.7, zorder=3)
        ax.scatter(x[f], g[f], s=30, c="#eb6834", edgecolors="k", linewidths=0.5, zorder=4)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels([f"{l}\nn={len(g)}" for l, g in zip(labels, groups)], fontsize=8)
    if log:
        ax.set_yscale("symlog", linthresh=0.1)
        top = max((float(np.nanmax(g)) for g in groups if len(g)), default=1.0)
        ax.set_ylim(0, top * 1.6 + 0.05)  # scores are >= 0; leave room above the largest point
    ax.grid(alpha=0.3, axis="y")


def plot_study_box(path: Path, tag: str, roi: str, means: dict, primary: str, lab: pd.DataFrame, arms,
                   A: float, flag_col: str) -> list:
    """QA score by MAD severity bin (box + points; orange = flag_col). Returns per-bin summary rows."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = [a for a in arms if (a, primary) in means]
    if not arms:
        return []
    _, labels = severity_bins(A)
    rows = []
    fig, axes = plt.subplots(len(TARGETS), len(arms), figsize=(5.2 * len(arms), 4.4 * len(TARGETS)),
                             squeeze=False)
    for axrow, target in zip(axes, TARGETS):
        for ax, arm in zip(axrow, arms):
            s = means[(arm, primary)]
            b = _bin(lab.loc[s.index, target].to_numpy(float), A)
            y = s.to_numpy(float)
            f = lab.loc[s.index, flag_col].to_numpy(bool)
            groups = [y[b == l] for l in labels]
            _box(ax, groups, labels, [f[b == l] for l in labels], log=True)
            ax.set_title(f"{arm}: {primary} by {target} bin", fontsize=9)
            ax.set_xlabel(f"{TARGET_LABEL[target]} (units of s)", fontsize=8)
            ax.set_ylabel(f"{primary} (seed mean)", fontsize=8)
            for l, g in zip(labels, groups):
                rows.append({"study": tag, "roi": roi, "arm": arm, "target": target, "bin": l, "n": len(g),
                             "median": float(np.median(g)) if len(g) else np.nan,
                             "q1": float(np.percentile(g, 25)) if len(g) else np.nan,
                             "q3": float(np.percentile(g, 75)) if len(g) else np.nan})
    fig.suptitle(f"{roi} | {tag} | Month 3 | orange = {flag_col}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return rows


def plot_pooled_box(path: Path, items: list, arms, A: float, flag_col: str):
    """All ROIs: within-ROI percentile rank of the QA score by MAD severity bin."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, labels = severity_bins(A)
    fig, axes = plt.subplots(len(TARGETS), len(arms), figsize=(5.2 * len(arms), 4.4 * len(TARGETS)),
                             squeeze=False)
    for axrow, target in zip(axes, TARGETS):
        for ax, arm in zip(axrow, arms):
            ys, bs, fs = [], [], []
            for roi, tag, means, primary, lab in items:
                if (arm, primary) not in means:
                    continue
                s = means[(arm, primary)]
                ys.append(stats.rankdata(s.to_numpy(float)) / len(s))
                bs.append(_bin(lab.loc[s.index, target].to_numpy(float), A))
                fs.append(lab.loc[s.index, flag_col].to_numpy(bool))
            if not ys:
                continue
            y, b, f = np.concatenate(ys), np.concatenate(bs), np.concatenate(fs)
            _box(ax, [y[b == l] for l in labels], labels, [f[b == l] for l in labels], log=False)
            ax.axhline(0.5, ls=":", c="gray", lw=1)
            ax.set_ylim(0, 1.02)
            ax.set_title(f"{arm}: pooled, by {target} bin", fontsize=9)
            ax.set_xlabel(f"{TARGET_LABEL[target]} (units of s)", fontsize=8)
            ax.set_ylabel("QA score, percentile rank within ROI", fontsize=8)
    fig.suptitle(f"All ROIs (last study per ROI) | Month 3 | orange = {flag_col}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def md(df: pd.DataFrame, cols=None, digits=3) -> str:
    d = df if cols is None else df[[c for c in cols if c in df]]
    return d.round(digits).to_markdown(index=False) if len(d) else "_none_"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--raw-data-root", default="/home/shaohan/radformation-data/data")
    ap.add_argument("--split-yaml", default="configs/dino_shape/month_temporal_nsrqa_split.yaml")
    ap.add_argument("--floor-rois", nargs="*", default=None,
                    help="ROIs for limits + floor (default: reference_active_rois of the split yaml)")
    ap.add_argument("--A", type=float, default=5.0, help="poor side multiplier (thorax 5, pelvis 3)")
    ap.add_argument("--B", type=float, default=3.0, help="good side multiplier")
    ap.add_argument("--floor-quantile", type=float, default=25.0)
    ap.add_argument("--cap", action="append", default=[], help="ROI:dsc_min:0.5 or ROI:hd_max:150")
    ap.add_argument("--hd-metric", choices=["hdmax_mm", "hd95_mm"], default="hdmax_mm",
                    help="distance metric of the limits: hdmax_mm = maximum Hausdorff (matches the clinical "
                         "workbook's 'haus' values); hd95_mm = pooled HD95, which sits at one voxel for most "
                         "Month-1 cases so its MAD collapses (~0.001 mm)")
    ap.add_argument("--study", action="append", default=[], help="ROI=<ct study dir>[:tag]; repeatable")
    ap.add_argument("--arms", nargs="+", default=["C1I1", "C0I0"], choices=list(ARM_FILES))
    ap.add_argument("--seeds", nargs="+", default=["91", "92", "93"])
    ap.add_argument("--label", nargs="+", default=["ood_poor", "ood_any"])
    ap.add_argument("--extra-scores", nargs="*", default=["qa_1_minus_dice", "qa_hd95_mm"])
    ap.add_argument("--ks", type=int, nargs="+", default=[5, 10])
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--clinical-csv", default=None,
                    help="clinical OOD flags (patient_id, roi, metric, month, failed_limit P/G, domain); adds the "
                         "labels clinical_poor (any P) and clinical_any, and a recomputed-vs-clinical agreement table")
    ap.add_argument("--reuse-cases", action="store_true", help="reuse <output-dir>/cases_metrics.csv")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    split_cfg = yaml.safe_load(Path(args.split_yaml).read_text(encoding="utf-8"))
    rois = list(args.floor_rois or split_cfg["reference_active_rois"])
    study_rois = [s.split("=", 1)[0] for s in args.study]
    rois += [r for r in study_rois if r not in rois]
    _, cohort = build_temporal_split(Path(args.split_yaml))

    cache = out / "cases_metrics.csv"
    cases = pd.read_csv(cache) if args.reuse_cases and cache.is_file() else None
    if cases is not None and args.hd_metric not in cases:
        print(f"{cache} has no {args.hd_metric}: recomputing", flush=True)
        cases = None
    if cases is None:
        root = Path(args.raw_data_root)
        jobs = [(pid, roi, month, root) for pid, month in sorted(cohort.items()) for roi in rois]
        print(f"{len(jobs)} patient-ROI pairs ({len(cohort)} patients x {len(rois)} ROIs)", flush=True)
        rows = []
        with ProcessPoolExecutor(max(1, args.workers)) as ex:
            for i, r in enumerate(ex.map(one_case, jobs, chunksize=4)):
                rows.append(r)
                if (i + 1) % 200 == 0:
                    print(f"  {i + 1}/{len(jobs)}", flush=True)
        cases = pd.DataFrame(rows)
        cases.to_csv(cache, index=False)

    cases["hd_mm"] = cases[args.hd_metric]
    ok = cases[cases["status"] == "ok"]
    floor_set = list(args.floor_rois or split_cfg["reference_active_rois"])
    base = ok[(ok["month"] == "month1") & ok["roi"].isin(floor_set)]
    lim = limits(base, args.A, args.B, args.floor_quantile, args.cap)
    lim.to_csv(out / "limits.csv", index=False)
    flagged = add_severity(flag(cases, lim), lim)
    agree, hd_rows, hd_summ = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    if args.clinical_csv:
        cl = pd.read_csv(args.clinical_csv)
        cl["month"] = "month" + cl["month"].astype(str)
        cl["patient_id"] = cl["patient_id"].astype(int)
        hd_rows, hd_summ = hd_check(cases, cl)
        hd_rows.to_csv(out / "metric_check_rows.csv", index=False)
        hd_summ.to_csv(out / "metric_check_summary.csv", index=False)
        g = cl.groupby(["patient_id", "roi", "month"]).agg(
            clinical_poor=("failed_limit", lambda s: bool((s.astype(str).str.upper() == "P").any())),
            clinical_any=("failed_limit", "size"),
            clinical_domain=("domain", lambda s: " ".join(sorted(set(map(str, s)))))).reset_index()
        g["clinical_any"] = g["clinical_any"] > 0
        flagged = flagged.merge(g, on=["patient_id", "roi", "month"], how="left")
        for c in ("clinical_poor", "clinical_any"):
            flagged[c] = flagged[c].fillna(False).astype(bool)
        if "clinical_poor" not in args.label:
            args.label = list(args.label) + ["clinical_poor"]
        okm = flagged[(flagged["status"] == "ok") & flagged["month"].isin(["month2", "month3"])
                      & flagged["roi"].isin(cl["roi"].unique())]
        agree = okm.groupby(["roi", "month"]).apply(lambda d: pd.Series({
            "n": len(d), "recomputed_poor": int(d["ood_poor"].sum()), "clinical_poor": int(d["clinical_poor"].sum()),
            "both": int((d["ood_poor"] & d["clinical_poor"]).sum()),
            "only_recomputed": " ".join(map(str, sorted(d.loc[d["ood_poor"] & ~d["clinical_poor"], "patient_id"]))),
            "only_clinical": " ".join(map(str, sorted(d.loc[~d["ood_poor"] & d["clinical_poor"], "patient_id"])))})
        ).reset_index()
        agree.to_csv(out / "recomputed_vs_clinical.csv", index=False)
    flagged.to_csv(out / "cases_flagged.csv", index=False)

    rate = flagged[flagged["status"] == "ok"].groupby(["roi", "month"]).agg(
        n=("patient_id", "size"), ood_poor=("ood_poor", "sum"), dsc_low=("dsc_low", "sum"),
        hd_high=("hd_high", "sum"), ood_good=("ood_good", "sum"), sentinel=("sentinel", "sum"),
        ood_any=("ood_any", "sum")).reset_index()
    rate.to_csv(out / "flag_rates.csv", index=False)

    rng = np.random.default_rng(88)
    per_seed, pooled, diffs, cross = [], [], [], []
    corr_rows, corr_diffs, plot_items, box_rows = [], [], {}, []
    flag_col = "clinical_poor" if args.clinical_csv else "ood_poor"
    (out / "plots").mkdir(exist_ok=True)
    for spec in args.study:
        roi, path = spec.split("=", 1)
        study = Path(path)
        tag = study.name
        cr, cd, means, primary, lab = correlate(roi, study, flagged, args, rng)
        for r in cr + cd:
            r["study"] = tag
        corr_rows += cr
        corr_diffs += cd
        plot_study(out / "plots" / f"{tag}_severity_vs_qa.png", tag, roi, means, primary, lab, args.arms, args.A,
                   flag_col, pd.DataFrame(cr))
        box_rows += plot_study_box(out / "plots" / f"{tag}_severity_bins_box.png", tag, roi, means, primary, lab,
                                   args.arms, args.A, flag_col)
        plot_items[roi] = (roi, tag, means, primary, lab)  # pooled plot: last study given per ROI
        ps, po, df = evaluate(roi, study, flagged, args, rng)
        for r in ps + po + df:
            r["study"] = tag
        per_seed += ps
        pooled += po
        diffs += df
        pt = study / "evaluations_floor_corrected" / "region_detection" / "patient_truth.csv"
        if pt.is_file():
            t = pd.read_csv(pt)
            t["patient_id"] = t["patient_id"].astype(int)
            lab = flagged[(flagged["roi"] == roi) & (flagged["month"] == "month3") & (flagged["status"] == "ok")]
            m = lab.merge(t[["patient_id", "positive", "true_deep_ml"]], on="patient_id")
            for (o, p), g in m.groupby(["ood_poor", "positive"]):
                cross.append({"study": tag, "roi": roi, "ood_poor": bool(o), "depth_positive": bool(p), "n": len(g),
                              "patients": " ".join(map(str, sorted(g["patient_id"])))})
    corr_df, cdiff_df = pd.DataFrame(corr_rows), pd.DataFrame(corr_diffs)
    corr_df.to_csv(out / "corr_severity_vs_qa.csv", index=False)
    cdiff_df.to_csv(out / "corr_c1i1_minus_c0i0.csv", index=False)
    pooled_corr = plot_pooled(out / "plots" / "pooled_severity_vs_qa_rank.png", list(plot_items.values()),
                              args.arms, args.A, flag_col) if plot_items else pd.DataFrame()
    if plot_items:
        plot_pooled_box(out / "plots" / "pooled_severity_bins_box.png", list(plot_items.values()), args.arms,
                        args.A, flag_col)
    pd.DataFrame(box_rows).to_csv(out / "severity_bins_summary.csv", index=False)
    ps_df, po_df, df_df, cr_df = (pd.DataFrame(x) for x in (per_seed, pooled, diffs, cross))
    for name, d in (("eval_per_seed", ps_df), ("eval_seed_mean_score", po_df), ("eval_c1i1_minus_c0i0", df_df),
                    ("ood_vs_depth_truth", cr_df)):
        d.to_csv(out / f"{name}.csv", index=False)

    # seed spread of the per-seed metrics
    spread = pd.DataFrame()
    if len(ps_df):
        mcols = ["ap", "auc"] + [f"{m}@{k}" for k in args.ks for m in ("prec", "recall")]
        spread = ps_df.groupby(["study", "roi", "label", "arm", "score"])[mcols].agg(["mean", "std"])
        spread.columns = [f"{a}_{b}" for a, b in spread.columns]
        spread = spread.reset_index()
        spread.to_csv(out / "eval_per_seed_spread.csv", index=False)

    k0 = args.ks[0]
    lines = ["# NSR-QA against MAD-based OOD (Month-1 limits)", "",
             f"Limits: per ROI and metric from Month-1 cases; s = max(1.4826 MAD, P{args.floor_quantile:g} of "
             f"s_MAD over {len(floor_set)} ROIs); DSC [x~ - {args.A:g}s, x~ + {args.B:g}s], "
             f"HD ({args.hd_metric}) [x~ - {args.B:g}s, x~ + {args.A:g}s]. Caps: {', '.join(args.cap) or 'none'}.",
             "ood_poor = DSC below LCL or HD above UCL (what QA should catch); ood_any adds the good side "
             "and the sentinels (DSC = 1 or HD95 = 0).", "",
             "## Limits", "", md(lim, ["roi", "metric", "n_month1", "median", "s_mad", "s_eff", "floored", "lcl", "ucl"]), "",
             "## Flag counts", "", md(rate), ""]
    if len(hd_summ):
        lines += ["## Metric check against the clinical workbook", "",
                  "Workbook values (flagged cases only) vs the recomputed metric for the same patient, ROI and "
                  "month. The HD definition of the limits should be the one that matches 'haus'.", "",
                  md(hd_summ), ""]
    if len(corr_df):
        prim = corr_df[corr_df["primary"]]
        lines += ["## Correlation of the QA score with the MAD severity (Month 3, seed-mean score)", "",
                  "severity = max(z_dsc, z_hd), poor side, in units of s (OOD at > A). Spearman rho; CI = patient "
                  "bootstrap. subset severity>=1 drops the cases inside one s of the Month-1 median.", "",
                  md(prim[prim["target"] == "severity"].sort_values(["study", "subset", "arm"]),
                     ["study", "subset", "arm", "n", "rho", "ci_lo", "ci_hi", "rho_seed_mean", "rho_seed_sd"]), "",
                  "### By metric (z_dsc, z_hd)", "",
                  md(prim[prim["target"] != "severity"].sort_values(["study", "target", "subset", "arm"]),
                     ["study", "target", "subset", "arm", "n", "rho", "ci_lo", "ci_hi"]), ""]
    if len(cdiff_df):
        lines += ["### C1I1 - C0I0 rho (paired patient bootstrap)", "", md(cdiff_df), ""]
    if len(pooled_corr):
        lines += ["### Pooled over ROIs (QA score as within-ROI percentile rank; last study per ROI)", "",
                  md(pooled_corr), "", "Plots: `plots/<study>_severity_vs_qa.png`, "
                  "`plots/pooled_severity_vs_qa_rank.png`; box plots by severity bin (<1, 1-3, 3-A, >A s): "
                  "`plots/<study>_severity_bins_box.png`, `plots/pooled_severity_bins_box.png`, medians and "
                  "quartiles in `severity_bins_summary.csv`.", ""]
    if len(agree):
        lines += ["## Recomputed ood_poor vs the clinical workbook (poor side, P)", "",
                  "Patients with a status-ok label only; the clinical list also covers patients without "
                  "preprocessed data.", "", md(agree), ""]
    if len(po_df):
        cols = ["study", "label", "arm", "score", "n", "n_ood", "base_rate", "ap", "auc"] + \
               [f"{m}@{k}" for k in args.ks for m in ("prec", "recall", "enrich")]
        lines += ["## Secondary: ranking of Month-3 OOD cases (binary labels, seed-mean score)", "",
                  "Primary score: deep-change volume at the ROI's truth depth. AUC is secondary.", "",
                  md(po_df.sort_values(["study", "label", "score", "arm"]), cols), ""]
    if len(spread):
        lines += ["## Per-seed metrics (mean, sd over seeds)", "", md(spread), ""]
    if len(df_df):
        lines += [f"## C1I1 - C0I0 (paired patient bootstrap, seed-mean score; prec@{k0})", "", md(df_df), ""]
    if len(cr_df):
        lines += ["## MAD OOD vs the depth-matched truth used so far", "", md(cr_df), ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}/report.md")


if __name__ == "__main__":
    main()
