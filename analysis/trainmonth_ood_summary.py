"""Were the clinically flagged *training* cases learned? (training-month diagnostic)

Reads the floor-corrected scores of the trained models on their own Month1+Month2
patients (training1 / validation1; jobs/nsrqa_trainmonth_summary.job) and joins
the clinical workbook flags (failed_limit P, any month, this ROI).

Two questions per arm, seed-mean per patient:
  learned   clean_recon_1_minus_dice: reconstruction error of the clean *approved*
            contour. High = the model treats this approved shape as abnormal, i.e.
            the shape was not learned. Percentile among all training-month patients.
  flagged   qa_change_deep<depth>_ml on the real autoseg (the pipeline's score at the
            truth depth) and its rank: would the case have been flagged?

Groups: positives = AC / AV / MI / I flags (autoseg contour error, anatomical variation,
metal implant, image issue); H (human editing error: the approved contour is the wrong one) is reported apart;
unflagged = the rest. AP of the deep change for the positives, chance = their share.
Not a held-out result: the approved contours of these patients were training data
(validation1 only steered checkpoint selection).

  python -m analysis.trainmonth_ood_summary --scores-root <eval_dev>/trainmonth_ood/scores \
      --roi Heart --arms contour_only_no_corruption ct_contour_corruption --seeds 91 92 93 \
      --depth 4.5 --clinical-csv /scratch/shaohan/contour_QA/ood_clinical_flags.csv --output-dir <out>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# I (image issue, e.g. duplicated inferior slices) is abnormal input and counts as positive.
POSITIVE = {"AC", "AV", "MI", "I"}
SHORT = {"contour_only_no_corruption": "C0I0", "ct_contour_corruption": "C1I1",
         "ct_contour_corruption_crossattn": "C1I1x"}


def average_precision(score: np.ndarray, pos: np.ndarray) -> float:
    if not pos.any():
        return float("nan")
    order = np.argsort(-score, kind="stable")
    hits = pos[order]
    prec = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(prec[hits].mean())


def flag_table(path: str, roi: str) -> pd.DataFrame:
    cl = pd.read_csv(path)
    cl = cl[(cl["roi"] == roi) & (cl["failed_limit"].astype(str).str.upper() == "P")].copy()
    cl["patient_id"] = cl["patient_id"].astype(str)
    g = cl.groupby("patient_id").agg(
        domain=("domain", lambda s: "+".join(sorted(set(map(str, s))))),
        flag_months=("month", lambda s: ",".join(map(str, sorted(set(s))))),
        flag_metrics=("metric", lambda s: ",".join(sorted(set(map(str, s)))))).reset_index()
    return g


def group_of(domain) -> str:
    if not isinstance(domain, str) or not domain:
        return "unflagged"
    parts = set(domain.split("+"))
    if parts & POSITIVE:
        return "positive (AC/AV/MI/I)"
    if "H" in parts:
        return "H"
    if "I" in parts:
        return "I"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores-root", required=True)
    ap.add_argument("--roi", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", required=True)
    ap.add_argument("--depth", type=float, required=True, help="truth depth: the deep-change score column")
    ap.add_argument("--clinical-csv", required=True)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    root, out = Path(args.scores_root), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for seed in args.seeds:
        for split in ("training1", "validation1"):
            for arm in args.arms:
                p = root / f"seed{seed}_{split}" / f"{arm}_floor_corrected_scores.csv"
                if not p.is_file():
                    print(f"missing {p}; skipped")
                    continue
                d = pd.read_csv(p)
                d["seed"], d["split"], d["arm"] = seed, split, arm
                frames.append(d)
    if not frames:
        raise SystemExit(f"no score files under {root}")
    df = pd.concat(frames, ignore_index=True)
    df["patient_id"] = df["patient_id"].astype(str)

    depth_cols = {float(c[len("qa_change_deep"):-len("_ml")]): c for c in df.columns
                  if c.startswith("qa_change_deep") and c.endswith("_ml")}
    use = min(depth_cols, key=lambda t: abs(t - args.depth))
    score_col = depth_cols[use]
    if use != args.depth:
        print(f"depth {args.depth} not scored; using {use} mm")

    keep = ["true_error_ml", "true_1_minus_dice", "clean_recon_1_minus_dice", score_col, "qa_1_minus_dice", "qa_hd95_mm"]
    keep = [c for c in keep if c in df.columns]
    per = df.groupby(["arm", "split", "patient_id"])[keep].mean().reset_index()
    per = per.merge(flag_table(args.clinical_csv, args.roi), on="patient_id", how="left")
    per["group"] = per["domain"].map(group_of)
    per = per.rename(columns={score_col: "deep_change_ml"})

    per["deep_rank"] = per.groupby("arm")["deep_change_ml"].rank(ascending=False, method="average")
    per["clean_recon_pct"] = per.groupby("arm")["clean_recon_1_minus_dice"].rank(pct=True) * 100
    rows, lines = [], []
    lines.append(f"# {args.roi}: training-month diagnostic (Month1 + Month2, training1 + validation1)\n")
    lines.append("Not held out: these approved contours were training data. Seed mean over "
                 f"{', '.join(args.seeds)}. Deep change at {use:g} mm on the real autoseg; "
                 "clean-recon 1-Dice = reconstruction error of the clean approved contour "
                 "(high = shape not learned). Positives = AC/AV/MI/I flags; H apart.\n")
    for arm in args.arms:
        d = per[per["arm"] == arm].copy()
        if d.empty:
            continue
        pos = (d["group"] == "positive (AC/AV/MI/I)").to_numpy()
        apv = average_precision(d["deep_change_ml"].to_numpy(float), pos)
        n = len(d)
        name = SHORT.get(arm, arm)
        lines.append(f"\n## {name} ({arm}): {n} patients, {int(pos.sum())} positives, "
                     f"AP {apv:.2f} (chance {pos.mean():.2f})\n")
        grp = d.groupby("group").agg(n=("patient_id", "size"),
                                     clean_recon_median=("clean_recon_1_minus_dice", "median"),
                                     clean_recon_pct_median=("clean_recon_pct", "median"),
                                     true_error_ml_median=("true_error_ml", "median"),
                                     deep_change_ml_median=("deep_change_ml", "median"),
                                     deep_change_nonzero=("deep_change_ml", lambda s: int((s > 0).sum())),
                                     deep_rank_median=("deep_rank", "median")).reset_index()
        lines.append(grp.to_markdown(index=False, floatfmt=".3g") + "\n")
        flagged = d[d["group"] != "unflagged"].sort_values("deep_rank")
        cols = ["patient_id", "split", "domain", "flag_months", "true_error_ml", "clean_recon_1_minus_dice",
                "clean_recon_pct", "deep_change_ml", "deep_rank"]
        lines.append("\nFlagged patients (rank of deep change among all training-month patients; "
                     "clean-recon percentile among them):\n")
        lines.append(flagged[[c for c in cols if c in flagged]].to_markdown(index=False, floatfmt=".3g") + "\n")
        for _, r in grp.iterrows():
            rows.append({"arm": arm, **r.to_dict(), "ap_positives": apv, "chance": pos.mean()})

    per.to_csv(out / "per_patient.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "group_summary.csv", index=False)
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
