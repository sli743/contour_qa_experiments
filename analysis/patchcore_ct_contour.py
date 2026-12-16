"""PatchCore baseline for NSR-QA: nearest-neighbour anomaly scoring of CT + contour patches.

No training, no corruptions. The frozen 3DINO encoder of the CT + contour study embeds
the contour crop and the CT crop into one token grid each (16^3 voxels = 24 mm per
token). A memory bank holds the tokens of the approved training1 (Month1+Month2)
contours with their CT. A Month3 autoseg token is anomalous when nothing in the bank
looks like it. Two scores per token (features L2-normalised per modality):

  joint (PC)    PatchCore on the concatenated [CT; contour] feature: distance to the
                nearest bank token.
  ct_cond (PCc) CT-conditioned: take the K bank tokens with the most similar CT
                feature, score = distance from the query's contour feature to the
                closest of their contour features. Asks "is this contour unusual given
                this CT", so a normal contour on unusual CT does not score.

Tokens scored: within --dilate-tokens of the contour (approved for the bank and the
clean check, autoseg for the test input) and inside the scan FOV. Token threshold tau
per score = --tau-quantile of the tokens of the approved validation1 contours (held
out from the bank, Month1+Month2; no Month3 data). Patient score = anomaly mass,
sum over tokens of max(0, s - tau); score_max is also saved.

Evaluation on the same Month3 case directories, truth and settings as
analysis.region_detection_ct (depth-matched truth regions, --t, --min-region-ml, ...):
  detected region     >= --detect-frac of its deep core lies in anomalous tokens
  model region        connected anomalous tokens (26-connected); correct if it touches
                      true autoseg-vs-approved error. Looser than the trained arms'
                      rule (>= correct_frac of the change inside error), because a 24 mm
                      token is mostly correct tissue even when it holds an error.
  clean regions       anomalous token regions on the approved input
  deep_change_ml      holds the anomaly mass here, so region_detection_ct.metrics
                      gives ap / rho / recall@k against the same truth; deep_change
                      precision is undefined for PatchCore (NaN).
Clinical flags (--clinical-csv, de-identified): Month3 patients with a P flag for the
ROI; AP of each score. The trained arms (C1I1, C0I0) are read from the study's
region_detection/seed<S>/per_case.csv and scored by the same functions (seed mean);
PatchCore minus C1I1 is bootstrapped over patients.

  python -m analysis.patchcore_ct_contour --ct-study <ct study> --roi Lung_L \
      --t 4.5 --min-region-ml 0.5 --positive-ml 2.0 --min-component-ml 0.05 \
      --clinical-csv /scratch/shaohan/contour_QA/ood_clinical_flags.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import torch.nn.functional as F
import yaml
from scipy import ndimage

from analysis.ablation_corruption_ct import ap_at
from analysis.calibrate_lung_l_nsrqa_severity import build_patient_index
from analysis.calibrate_nsrqa_depth_threshold import case_dirs, load, scan_fov_mask
from analysis.region_detection_ct import budgets, depth_map, metrics, regions
from models.dino_shape.dino_image_contour_autoencoder import image_cfg, load_ct_array
from models.dino_shape.dino_shape_autoencoder import Frozen3DINOEncoder

VARIANTS = {"PC": "joint", "PCc": "ct_cond"}
STRUCT26 = np.ones((3, 3, 3), dtype=bool)


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def pads_for(shape, ps):
    out = []
    for size, m in zip(shape, ps):
        total = (int(m) - int(size) % int(m)) % int(m)
        out.append((total // 2, total - total // 2))
    return out  # [(z0,z1),(y0,y1),(x0,x1)]


def pad_np(a: np.ndarray, pads, value: float) -> np.ndarray:
    return np.pad(a, pads, mode="constant", constant_values=value)


class Embedder:
    def __init__(self, cfg: dict, device: str):
        d = cfg["dino"]
        self.enc = Frozen3DINOEncoder(Path(d["repo_path"]).expanduser(), Path(d["checkpoint_path"]).expanduser(),
                                      d.get("config_name", "train/vit3d_highres")).to(device).eval()
        self.ps = tuple(int(p) for p in self.enc.patch_size)
        self.cfg = cfg
        self.device = device

    @torch.no_grad()
    def tokens(self, vol: np.ndarray) -> torch.Tensor:
        """[C, gz, gy, gx] L2-normalised token features of an already padded volume."""
        x = torch.from_numpy(np.ascontiguousarray(vol, dtype=np.float32))[None, None].to(self.device)
        grid, _ = self.enc(x)
        return F.normalize(grid[0].float(), dim=0)

    def case(self, mask: np.ndarray, ct_path: Path, fov: np.ndarray | None):
        """Contour and CT tokens plus per-token FOV fraction and contour occupancy."""
        pads = pads_for(mask.shape, self.ps)
        ct = load_ct_array(sitk.ReadImage(str(ct_path)), self.cfg)
        if ct.shape != mask.shape:
            raise ValueError(f"CT {ct.shape} and contour {mask.shape} differ: {ct_path}")
        m_tok = self.tokens(pad_np(mask.astype(np.float32), pads, 0.0))
        c_tok = self.tokens(pad_np(ct, pads, -1.0))  # air after normalisation, as the model pads
        valid = np.ones(mask.shape, np.float32) if fov is None else fov.astype(np.float32)
        pooled = lambda v: F.avg_pool3d(torch.from_numpy(pad_np(v, pads, 0.0))[None, None],  # noqa: E731
                                        self.ps, self.ps)[0, 0].numpy()
        return m_tok, c_tok, pooled(valid), pooled(mask.astype(np.float32)), pads


def query_tokens(occupancy: np.ndarray, fov_frac: np.ndarray, dilate: int) -> np.ndarray:
    sel = occupancy > 0
    if dilate > 0:
        sel = ndimage.binary_dilation(sel, STRUCT26, iterations=int(dilate))
    return sel & (fov_frac >= 0.5)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

@torch.no_grad()
def knn_scores(qc: torch.Tensor, qm: torch.Tensor, bc: torch.Tensor, bm: torch.Tensor, k: int,
               chunk: int = 512) -> dict:
    """Per query token: joint distance and CT-conditioned contour distance (unit features)."""
    joint, cond = [], []
    for i in range(0, qc.shape[0], chunk):
        sc = qc[i:i + chunk] @ bc.T
        sm = qm[i:i + chunk] @ bm.T
        # ||[c;m] - [c';m']||^2 = 4 - 2(c.c' + m.m') for unit c, m
        joint.append(torch.sqrt(torch.clamp(4.0 - 2.0 * (sc + sm).max(dim=1).values, min=0.0)))
        idx = sc.topk(min(k, sc.shape[1]), dim=1).indices
        best_m = sm.gather(1, idx).max(dim=1).values
        cond.append(torch.sqrt(torch.clamp(2.0 - 2.0 * best_m, min=0.0)))
    return {"joint": torch.cat(joint).cpu().numpy(), "ct_cond": torch.cat(cond).cpu().numpy()}


def flatten(m_tok, c_tok, sel):
    s = torch.from_numpy(sel).to(m_tok.device)
    return c_tok[:, s].T.contiguous(), m_tok[:, s].T.contiguous()


def score_grids(emb: Embedder, bank, k: int, mask: np.ndarray, ct_path: Path, fov, dilate: int):
    m_tok, c_tok, fov_frac, occ, pads = emb.case(mask, ct_path, fov)
    sel = query_tokens(occ, fov_frac, dilate)
    grids = {}
    if sel.any():
        qc, qm = flatten(m_tok, c_tok, sel)
        sc = knn_scores(qc.to(bank[0].dtype), qm.to(bank[0].dtype), bank[0], bank[1], k)
        for v, s in sc.items():
            g = np.zeros(sel.shape, np.float32)
            g[sel] = s
            grids[v] = g
    else:
        grids = {v: np.zeros(sel.shape, np.float32) for v in VARIANTS.values()}
    return grids, sel, pads


def to_voxels(token_grid: np.ndarray, ps, pads, shape) -> np.ndarray:
    v = token_grid
    for ax, p in enumerate(ps):
        v = np.repeat(v, p, axis=ax)
    (z0, _), (y0, _), (x0, _) = pads
    return v[z0:z0 + shape[0], y0:y0 + shape[1], x0:x0 + shape[2]]


# ---------------------------------------------------------------------------
# Evaluation (same truth as region_detection_ct.score_case)
# ---------------------------------------------------------------------------

def eval_case(pid, inp, app, sp, vml, valid, grids_inp, grids_app, sel_inp, sel_app, tau, ps, pads, a):
    t, mr, mc = a["t"], a["min_region_ml"], a["min_component_ml"]
    err = inp ^ app
    if valid is not None:
        err &= valid
    t_depth, t_lab = depth_map(inp, app, sp, vml, mc, valid)
    t_deep = t_depth >= t - 1e-6
    true_regs = regions(t_depth, t_lab, t, vml, mr)
    rows, reg_rows = [], []
    for lab, var in VARIANTS.items():
        g, th = grids_inp[var], tau[var]
        anom_tok = (g > th) & sel_inp
        anom = to_voxels(anom_tok, ps, pads, inp.shape)
        g_vox = to_voxels(g, ps, pads, inp.shape)
        n_det, core_cov = 0, 0.0
        kinds = {("true", "missing"): 0, ("true", "extra"): 0, ("det", "missing"): 0, ("det", "extra"): 0}
        for rid, core, piece in true_regs:
            core_n = int(core.sum())
            cov = float((core & anom).sum() / core_n)
            det = cov >= a["detect_frac"]
            kind = "missing" if (piece & app).any() else "extra"
            kinds[("true", kind)] += 1
            kinds[("det", kind)] += int(det)
            n_det += int(det)
            core_cov += core_n * vml * cov
            reg_rows.append({"arm": lab, "patient_id": pid, "region": rid, "kind": kind,
                             "core_ml": core_n * vml, "max_depth_mm": float(t_depth[core].max()),
                             "anomalous_coverage": cov, "detected": bool(det),
                             "max_token_score": float(g_vox[core].max())})
        comp, n_comp = ndimage.label(anom_tok, STRUCT26)
        n_correct = 0
        for i in range(1, n_comp + 1):
            if (to_voxels(comp == i, ps, pads, inp.shape) & err).any():
                n_correct += 1
        g_app = grids_app[var]
        clean_comp = ndimage.label((g_app > th) & sel_app, STRUCT26)[1]
        excess = np.clip(g[sel_inp] - th, 0, None)
        rows.append({
            "arm": lab, "patient_id": pid,
            "true_deep_ml": float(t_deep.sum() * vml),
            "n_true_regions": len(true_regs), "n_detected": n_det,
            **{f"n_{w}_{kd}": kinds[(w, kd)] for w in ("true", "det") for kd in ("missing", "extra")},
            "true_core_ml": float(sum(int(c.sum()) for _, c, _ in true_regs) * vml),
            "core_covered_ml": core_cov,
            "deep_change_ml": float(excess.sum()),  # anomaly mass (the patient score)
            "deep_change_in_error_ml": np.nan,
            "score_max": float(g[sel_inp].max()) if sel_inp.any() else 0.0,
            "n_query_tokens": int(sel_inp.sum()), "n_anomalous_tokens": int(anom_tok.sum()),
            "n_model_regions": int(n_comp), "n_model_correct": int(n_correct),
            "clean_n_regions": int(clean_comp),
            "clean_anomaly_mass": float(np.clip(g_app[sel_app] - th, 0, None).sum()),
        })
    return rows, reg_rows


def clinical_positive(path: str | None, roi: str, pids) -> np.ndarray | None:
    if not path or not Path(path).is_file():
        return None
    cl = pd.read_csv(path)
    cl = cl[(cl["roi"] == roi) & (cl["failed_limit"].astype(str).str.upper() == "P")
            & (cl["month"].astype(str).str.replace("month", "") == "3")]
    flagged = set(cl["patient_id"].astype(str))
    return np.array([p in flagged for p in pids])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ct-study", required=True, help="CT + contour study root (configs/, evaluations/)")
    ap.add_argument("--config", default=None, help="default <ct-study>/configs/ct_contour_corruption_seed91.yaml")
    ap.add_argument("--roi", required=True)
    ap.add_argument("--seeds", nargs="+", default=["91", "92", "93"], help="trained-arm seeds to compare with")
    ap.add_argument("--compare-arms", nargs="+", default=["C1I1", "C0I0"])
    ap.add_argument("--mode", default="autoseg_centered")
    ap.add_argument("--split", default="testing1")
    ap.add_argument("--k", type=int, default=10, help="CT neighbours for the CT-conditioned score")
    ap.add_argument("--dilate-tokens", type=int, default=2)
    ap.add_argument("--tau-quantile", type=float, default=0.99)
    ap.add_argument("--t", type=float, default=4.5)
    ap.add_argument("--min-component-ml", type=float, default=0.05)
    ap.add_argument("--min-region-ml", type=float, default=0.5)
    ap.add_argument("--detect-frac", type=float, default=0.1)
    ap.add_argument("--fov-margin-mm", type=float, default=4.5)
    ap.add_argument("--positive-ml", type=float, default=2.0)
    ap.add_argument("--budgets", default="10,0.2")
    ap.add_argument("--exclude", default="")
    ap.add_argument("--clinical-csv", default=None)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--output-dir", default=None,
                    help="default <ct-study>/evaluations_floor_corrected/patchcore")
    args = ap.parse_args()

    study = Path(args.ct_study)
    out = Path(args.output_dir or study / "evaluations_floor_corrected" / "patchcore")
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = Path(args.config) if args.config else study / "configs" / "ct_contour_corruption_seed91.yaml"
    if not cfg_path.is_file() and not args.config:  # older studies: one config per arm
        found = sorted((study / "configs").glob("ct_contour_corruption*.yaml"))
        if not found:
            raise SystemExit(f"no ct_contour_corruption config under {study / 'configs'}; pass --config")
        cfg_path = found[0]
    print(f"config (data paths, 3DINO, CT window): {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["image_conditioning"] = image_cfg(cfg)
    data = cfg["data"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    emb = Embedder(cfg, device)
    ps = emb.ps
    a = {k: getattr(args, k) for k in ("t", "min_region_ml", "min_component_ml", "detect_frac", "fov_margin_mm")}

    def pairs(label_dir, ct_dir):
        labels, cts = build_patient_index(Path(label_dir)), build_patient_index(Path(ct_dir))
        return [(pid, labels[pid], cts[pid]) for pid in sorted(set(labels) & set(cts))]

    # Memory bank: approved training1 contours + CT.
    bank_c, bank_m, n_bank_cases = [], [], 0
    for pid, lp, cp in pairs(data["train_label_dir"], data["train_ct_dir"]):
        mask = load(lp)
        m_tok, c_tok, fov_frac, occ, _ = emb.case(mask, cp, scan_fov_mask(cp, args.fov_margin_mm))
        sel = query_tokens(occ, fov_frac, args.dilate_tokens)
        c, m = flatten(m_tok, c_tok, sel)
        dtype = torch.float16 if device == "cuda" else torch.float32  # fp16 matmul is GPU-only
        bank_c.append(c.to(dtype))
        bank_m.append(m.to(dtype))
        n_bank_cases += 1
    bank = (torch.cat(bank_c), torch.cat(bank_m))
    print(f"bank: {bank[0].shape[0]} tokens from {n_bank_cases} training1 cases (dim {bank[0].shape[1]})", flush=True)

    # Token threshold from approved validation1 contours (not in the bank, no Month3 data).
    val = {v: [] for v in VARIANTS.values()}
    n_val = 0
    for pid, lp, cp in pairs(data["validation_label_dir"], data["validation_ct_dir"]):
        grids, sel, _ = score_grids(emb, bank, args.k, load(lp), cp, scan_fov_mask(cp, args.fov_margin_mm),
                                    args.dilate_tokens)
        for v in val:
            val[v].append(grids[v][sel])
        n_val += 1
    tau = {v: float(np.quantile(np.concatenate(s), args.tau_quantile)) for v, s in val.items()}
    print(f"tau (P{100 * args.tau_quantile:g} of {n_val} validation1 approved cases): {tau}", flush=True)

    # Month3 cases: the CT + contour study's evaluation crops (same truth as region detection).
    tail = Path(args.mode) / args.roi / args.split
    seed0 = args.seeds[0]
    root = study / "evaluations" / "ct_contour_corruption" / f"seed{seed0}"
    cases = case_dirs(root / "actual_autoseg_cases" / tail)
    if not cases:
        raise SystemExit(f"no cases under {root / 'actual_autoseg_cases' / tail}")
    rows, regs = [], []
    for i, (pid, d) in enumerate(sorted(cases.items(), key=lambda kv: (len(kv[0]), kv[0]))):
        img = sitk.ReadImage(str(d / "autoseg_input.nii.gz"))
        sp = tuple(reversed(img.GetSpacing()))
        vml = float(np.prod(img.GetSpacing())) / 1000.0
        inp = sitk.GetArrayFromImage(img) > 0
        app = load(d / "approved.nii.gz")
        valid = scan_fov_mask(d / "ct.nii.gz", args.fov_margin_mm)
        g_inp, s_inp, pads = score_grids(emb, bank, args.k, inp, d / "ct.nii.gz", valid, args.dilate_tokens)
        g_app, s_app, _ = score_grids(emb, bank, args.k, app, d / "ct.nii.gz", valid, args.dilate_tokens)
        r, rr = eval_case(pid, inp, app, sp, vml, valid, g_inp, g_app, s_inp, s_app, tau, ps, pads, a)
        rows += r
        regs += rr
        np.savez_compressed(out / f"token_scores_patient_{pid}.npz", sel_autoseg=s_inp, sel_approved=s_app,
                            **{f"{v}_autoseg": g_inp[v] for v in VARIANTS.values()},
                            **{f"{v}_approved": g_app[v] for v in VARIANTS.values()})
        if (i + 1) % 10 == 0:
            print(f"Month3: {i + 1}/{len(cases)} cases", flush=True)
    pc = pd.DataFrame(rows)
    pc["patient_id"] = pc["patient_id"].astype(str)
    pc.to_csv(out / "per_case.csv", index=False)
    pd.DataFrame(regs).to_csv(out / "regions.csv", index=False)

    # Trained arms from region detection (same truth settings expected).
    trained = {}
    rd = study / "evaluations_floor_corrected" / "region_detection"
    for s in args.seeds:
        p = rd / f"seed{s}" / "per_case.csv"
        if p.is_file():
            df = pd.read_csv(p, dtype={"patient_id": str})
            for arm in args.compare_arms:
                if (df.arm == arm).any():
                    trained.setdefault(arm, {})[s] = df[df.arm == arm]
    excl = {e.strip() for e in args.exclude.split(",") if e.strip()}
    pid_sets = [set(pc.patient_id)] + [set(df.patient_id) for d in trained.values() for df in d.values()]
    pids = sorted(set.intersection(*pid_sets) - excl, key=lambda s: (len(s), s))
    by = {lab: pc[pc.arm == lab].set_index("patient_id").loc[pids].reset_index() for lab in VARIANTS}
    truth = by["PC"]["true_deep_ml"].to_numpy()
    for arm, d in trained.items():
        for s, df in d.items():
            d[s] = df.set_index("patient_id").loc[pids].reset_index()
            diff = float(np.max(np.abs(d[s]["true_deep_ml"].to_numpy() - truth)))
            if diff > 0.05:
                print(f"WARNING: {arm} seed{s} truth differs from PatchCore truth by up to {diff:.2f} mL "
                      "(different region-truth settings?)")
    pos = truth >= args.positive_ml
    clin = clinical_positive(args.clinical_csv, args.roi, pids)
    ks = budgets(args.budgets, len(pids))
    print(f"n={len(pids)} Month3 patients, truth positives {int(pos.sum())}"
          + (f", clinical P flags {int(clin.sum())}" if clin is not None else ""))

    def evaluate(idx=None):
        p = pos if idx is None else pos[idx]
        y = truth if idx is None else truth[idx]
        c = None if clin is None else (clin if idx is None else clin[idx])

        def one(df):
            df = df if idx is None else df.iloc[idx]
            m = metrics(df, p, y, ks)
            if c is not None:
                m["clinical_ap"] = ap_at(df["deep_change_ml"].to_numpy(), c)
            return m

        res = {lab: one(df) for lab, df in by.items()}
        for arm, d in trained.items():
            per = [one(df) for df in d.values()]
            res[arm] = {k: float(np.nanmean([m[k] for m in per])) for k in per[0]}
        return res

    point = evaluate()
    for lab in VARIANTS:  # PatchCore has no voxel-level change, so no change precision
        point[lab]["deep_change_precision"] = np.nan
    summary = pd.DataFrame(point).T
    summary.index.name = "arm"
    summary.to_csv(out / "summary.csv")
    keys = ["ap", "clinical_ap", "rho_truth_deep", "region_recall", "deep_error_recall",
            "region_precision", "fp_regions_per_case", "clean_regions_per_case"] + \
           [f"recall@{k}" for k in ks]
    keys = [k for k in keys if k in summary.columns]
    print(summary[keys].round(3).to_string())

    eff_rows = []
    if "C1I1" in trained and args.bootstrap > 0:
        rng = np.random.default_rng(0)
        boots = {lab: {k: [] for k in keys} for lab in VARIANTS}
        for _ in range(int(args.bootstrap)):
            idx = rng.integers(0, len(pids), len(pids))
            r = evaluate(idx)
            for lab in VARIANTS:
                for k in keys:
                    boots[lab][k].append(r[lab][k] - r["C1I1"][k])
        for lab in VARIANTS:
            for k in keys:
                v = np.asarray(boots[lab][k], float)
                v = v[np.isfinite(v)]
                eff_rows.append({"contrast": f"{lab}-C1I1", "metric": k,
                                 "estimate": point[lab][k] - point["C1I1"][k],
                                 "ci_low": float(np.quantile(v, 0.025)) if len(v) else np.nan,
                                 "ci_high": float(np.quantile(v, 0.975)) if len(v) else np.nan,
                                 "p_gt_0": float((v > 0).mean()) if len(v) else np.nan})
    eff = pd.DataFrame(eff_rows)
    eff.to_csv(out / "effects.csv", index=False)

    meta = {"roi": args.roi, "ct_study": str(study), "bank_cases": n_bank_cases,
            "bank_tokens": int(bank[0].shape[0]), "validation_cases": n_val, "tau": tau,
            "tau_quantile": args.tau_quantile, "k": args.k, "dilate_tokens": args.dilate_tokens,
            "token_mm": [float(p) * 1.5 for p in ps], "n_patients": len(pids),
            "truth_positives": int(pos.sum()), "clinical_positives": None if clin is None else int(clin.sum()),
            "excluded": sorted(excl), "region_truth": a, "positive_ml": args.positive_ml,
            "compared_arms": {arm: sorted(d) for arm, d in trained.items()}}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    lines = [f"# PatchCore baseline, {args.roi}", "",
             f"Bank: {meta['bank_tokens']} tokens from {n_bank_cases} training1 cases; tau from {n_val} "
             f"validation1 cases (P{100 * args.tau_quantile:g}): "
             + ", ".join(f"{k} {v:.3f}" for k, v in tau.items()) + ".",
             f"Month3: {len(pids)} patients, {int(pos.sum())} truth positives"
             + (f", {int(clin.sum())} clinical P flags." if clin is not None else "."), "",
             "PC = joint [CT; contour] PatchCore; PCc = CT-conditioned contour distance. Trained arms: seed mean. "
             "PatchCore region precision counts a region correct if it touches true error (looser than the trained arms).",
             "", "```", summary[keys].round(3).to_string(), "```", ""]
    if len(eff):
        lines += ["## PatchCore minus C1I1 (paired patient bootstrap)", "",
                  "```", eff.round(3).to_string(index=False), "```", ""]
    (out / "report.md").write_text("\n".join(lines))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
