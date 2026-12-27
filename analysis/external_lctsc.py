"""Public TCIA thorax collections as external NSR-QA test sets (--dataset).

  lctsc            LCTSC (AAPM 2017 challenge), 60 patients, RTOG 1106-edited contours. pids 1001..
  nsclc_radiomics  NSCLC-Radiomics (Maastro "Lung1"), 422 patients, clinical RT contours. pids 2001..

Writes the raw layout the NSR-QA pipeline already reads, in its own root:

  <root>/images/patient{pid}_image.nii.gz
  <root>/labels-approved/patient{pid}_{ROI}_approved.nii.gz   (the collection's RTSTRUCT)
  <root>/labels-autoseg/patient{pid}_{ROI}_autoseg.nii.gz     (TotalSegmentator)
  <root>/<dataset>_id_key.csv                                 (pid <-> collection patient ID, split, site)
  <root>/split_all_test.yaml (+ split_challenge.yaml for LCTSC) (month-style split files)

ROIs: Lung_L, Lung_R, Heart, Esophagus, SpinalCord (whichever the RTSTRUCT has; unmapped
names are listed in convert_log.csv). TotalSegmentator also writes landmarks for
analysis.superior_end_convention (Trachea, A_Aorta, V_VenaCava_S) as autoseg.
pids are offset per dataset so they never collide with site IDs or each other.

Steps (each skips work already done):
  download  NBIA REST API, public collection, no login. Needs internet: run on a login node.
            Only CT and RTSTRUCT series are fetched.
  convert   CT series -> NIfTI (LPS), RTSTRUCT contours -> masks on the CT grid.
  autoseg   TotalSegmentator (GPU), lobes merged into Lung_L / Lung_R.
  splits    split yaml files.

  python -m analysis.external_lctsc download --dataset nsclc_radiomics --root /scratch/shaohan/external/nsclc
  python -m analysis.external_lctsc convert  --dataset nsclc_radiomics --root /scratch/shaohan/external/nsclc
  python -m analysis.external_lctsc autoseg  --dataset nsclc_radiomics --root /scratch/shaohan/external/nsclc
  python -m analysis.external_lctsc splits   --dataset nsclc_radiomics --root /scratch/shaohan/external/nsclc
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

NBIA = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
DATASETS = {
    "lctsc": {"collection": "LCTSC", "key": "lctsc_id_key.csv", "pid0": 1001, "modalities": None},
    "nsclc_radiomics": {"collection": "NSCLC-Radiomics", "key": "nsclc_radiomics_id_key.csv", "pid0": 2001,
                        "modalities": {"CT", "RTSTRUCT"}},
}
ROIS = ("Lung_L", "Lung_R", "Heart", "Esophagus", "SpinalCord")
# normalised RTSTRUCT name -> ROI (None = known, deliberately skipped)
ALIASES = {
    "lungl": "Lung_L", "leftlung": "Lung_L", "lunglt": "Lung_L", "lungleft": "Lung_L", "lungsleft": "Lung_L",
    "lungr": "Lung_R", "rightlung": "Lung_R", "lungrt": "Lung_R", "lungright": "Lung_R", "lungsright": "Lung_R",
    "heart": "Heart",
    "esophagus": "Esophagus", "oesophagus": "Esophagus", "esophag": "Esophagus",
    "spinalcord": "SpinalCord", "cord": "SpinalCord", "myelum": "SpinalCord", "spinalcanal": None,
}
# TotalSegmentator (v2, task "total") class -> ROI; lobes are merged.
TS_MAP = {
    "Lung_L": ("lung_upper_lobe_left", "lung_lower_lobe_left"),
    "Lung_R": ("lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"),
    "Heart": ("heart",),
    "Esophagus": ("esophagus",),
    "SpinalCord": ("spinal_cord",),
    "Trachea": ("trachea",),
    "A_Aorta": ("aorta",),
    "V_VenaCava_S": ("superior_vena_cava",),
}


def norm(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower())


def get_json(url: str):
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


# ---------------------------------------------------------------- download
def cmd_download(root: Path, ds: dict) -> None:
    dcm = root / "dicom"
    dcm.mkdir(parents=True, exist_ok=True)
    coll = ds["collection"]
    series = get_json(f"{NBIA}/getSeries?Collection={urllib.parse.quote(coll)}")
    if ds["modalities"]:
        series = [s for s in series if s.get("Modality") in ds["modalities"]]
    print(f"{len(series)} series in {coll}" + (f" ({'/'.join(sorted(ds['modalities']))} only)" if ds["modalities"] else ""))
    for i, s in enumerate(sorted(series, key=lambda x: (x["PatientID"], x["Modality"])), 1):
        uid, pid, mod = s["SeriesInstanceUID"], s["PatientID"], s["Modality"]
        dest = dcm / pid / f"{mod}_{uid}"
        if dest.is_dir() and any(dest.iterdir()):
            continue
        tmp = dest.with_name(dest.name + ".part")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        with urllib.request.urlopen(f"{NBIA}/getImage?SeriesInstanceUID={uid}", timeout=600) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(tmp)
        tmp.rename(dest)
        print(f"[{i}/{len(series)}] {pid} {mod} {sum(1 for _ in dest.rglob('*.dcm'))} files", flush=True)


# ---------------------------------------------------------------- convert
def read_ct(series_dirs: List[Path], ref_uid: Optional[str]):
    import SimpleITK as sitk
    best = None
    for d in series_dirs:
        reader = sitk.ImageSeriesReader()
        for uid in reader.GetGDCMSeriesIDs(str(d)):
            files = reader.GetGDCMSeriesFileNames(str(d), uid)
            if ref_uid and uid == ref_uid:
                return files
            if best is None or len(files) > len(best):
                best = files
    return best


def fill_polygon(xs: np.ndarray, ys: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """Even-odd scanline fill at pixel centres. xs = column index, ys = row index (continuous)."""
    h, w = shape
    out = np.zeros(shape, dtype=bool)
    x0, y0 = xs, ys
    x1, y1 = np.roll(xs, -1), np.roll(ys, -1)
    rows = np.arange(max(0, int(np.ceil(ys.min()))), min(h - 1, int(np.floor(ys.max()))) + 1)
    for r in rows:
        cross = ((y0 <= r) & (y1 > r)) | ((y1 <= r) & (y0 > r))
        if not cross.any():
            continue
        xi = x0[cross] + (r - y0[cross]) * (x1[cross] - x0[cross]) / (y1[cross] - y0[cross])
        xi.sort()
        for a, b in zip(xi[0::2], xi[1::2]):
            c0, c1 = max(0, int(np.ceil(a))), min(w - 1, int(np.floor(b)))
            if c1 >= c0:
                out[r, c0:c1 + 1] = True
    return out


def rasterize(ct, contours: List[np.ndarray]) -> np.ndarray:
    """contours: list of (n,3) patient-mm points (LPS). Returns z,y,x bool array on the CT grid."""
    size = ct.GetSize()
    mask = np.zeros((size[2], size[1], size[0]), dtype=bool)
    for pts in contours:
        idx = np.array([ct.TransformPhysicalPointToContinuousIndex(tuple(map(float, p))) for p in pts])
        k = int(round(float(np.median(idx[:, 2]))))
        if not 0 <= k < size[2] or len(idx) < 3:
            continue
        mask[k] ^= fill_polygon(idx[:, 0], idx[:, 1], (size[1], size[0]))  # XOR: inner rings are holes
    return mask


def write_mask(arr: np.ndarray, ct, path: Path) -> None:
    import SimpleITK as sitk
    img = sitk.GetImageFromArray(arr.astype(np.uint8))
    img.CopyInformation(ct)
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(path), True)


def id_key(root: Path, ds: dict) -> List[Dict[str, str]]:
    """pid per collection patient. LCTSC: sorted order (kept as first released). Others: the
    trailing number of the patient ID (e.g. LUNG1-001 -> pid0 + 0), stable if a download is partial."""
    ids = sorted(p.name for p in (root / "dicom").iterdir() if p.is_dir())
    rows = []
    for i, lid in enumerate(ids):
        if ds["collection"] == "LCTSC":
            m = re.search(r"(Train|Test)-S(\d)-(\d+)", lid)
            part, site, num = (m.group(1), m.group(2), int(m.group(3))) if m else ("?", "?", 0)
            split = "train" if part == "Train" else ("test_offsite" if num < 200 else "test_live")
            rows.append({"pid": str(ds["pid0"] + i), "lctsc_id": lid, "split": split, "site": f"S{site}"})
        else:
            m = re.search(r"(\d+)$", lid)
            if not m:
                print(f"skip {lid}: no trailing number in the patient ID")
                continue
            rows.append({"pid": str(ds["pid0"] - 1 + int(m.group(1))), "source_id": lid, "split": "test",
                         "site": ds["collection"]})
    return rows


def source_id(row: Dict[str, str]) -> str:
    return row.get("source_id") or row.get("lctsc_id", "")


def cmd_convert(root: Path, ds: dict) -> None:
    import pydicom
    import SimpleITK as sitk
    key = id_key(root, ds)
    log = []
    for row in key:
        pid, lid = row["pid"], source_id(row)
        ct_out = root / "images" / f"patient{pid}_image.nii.gz"
        pdir = root / "dicom" / lid
        rs_files = [f for d in pdir.glob("RTSTRUCT_*") for f in d.rglob("*.dcm")]
        rec = {"pid": pid, "source_id": lid, "status": "ok", "rois": "", "unmapped": ""}
        rs = pydicom.dcmread(str(rs_files[0])) if rs_files else None
        ref_uid = None
        if rs is not None:
            try:
                ref_uid = (rs.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0]
                           .RTReferencedSeriesSequence[0].SeriesInstanceUID)
            except (AttributeError, IndexError):
                ref_uid = None
        files = read_ct([d for d in pdir.glob("CT_*")], ref_uid)
        if not files:
            rec["status"] = "no_ct"; log.append(rec); continue
        ct = sitk.ReadImage(list(files))
        if not ct_out.is_file():
            ct_out.parent.mkdir(parents=True, exist_ok=True)
            sitk.WriteImage(ct, str(ct_out), True)
        if rs is None:
            rec["status"] = "no_rtstruct"; log.append(rec); continue
        names = {int(r.ROINumber): r.ROIName for r in rs.StructureSetROISequence}
        found, unmapped = [], []
        for rc in getattr(rs, "ROIContourSequence", []):
            name = names.get(int(rc.ReferencedROINumber), "")
            roi = ALIASES.get(norm(name))
            if roi is None:
                unmapped.append(name); continue
            contours = [np.asarray(c.ContourData, dtype=float).reshape(-1, 3)
                        for c in getattr(rc, "ContourSequence", []) if getattr(c, "ContourData", None)]
            mask = rasterize(ct, contours)
            if mask.any():
                write_mask(mask, ct, root / "labels-approved" / f"patient{pid}_{roi}_approved.nii.gz")
                found.append(roi)
        rec["rois"] = ";".join(sorted(found)); rec["unmapped"] = ";".join(unmapped)
        log.append(rec)
        print(f"{pid} {lid}: {rec['rois']}" + (f" (unmapped: {rec['unmapped']})" if unmapped else ""), flush=True)
    write_csv(root / "convert_log.csv", log)
    write_csv(root / ds["key"], key)


# ---------------------------------------------------------------- autoseg
def cmd_autoseg(root: Path, device: str, fast: bool) -> None:
    import SimpleITK as sitk
    classes = sorted({c for v in TS_MAP.values() for c in v})
    exe = shutil.which("TotalSegmentator")
    if exe is None:
        sys.exit("TotalSegmentator not on PATH (activate its environment)")
    log = []
    for ct_path in sorted((root / "images").glob("patient*_image.nii.gz")):
        pid = ct_path.name[len("patient"):-len("_image.nii.gz")]
        outs = {roi: root / "labels-autoseg" / f"patient{pid}_{roi}_autoseg.nii.gz" for roi in TS_MAP}
        if all(p.is_file() for p in outs.values()):
            continue
        work = root / "totalseg_raw" / f"patient{pid}"
        if not all((work / f"{c}.nii.gz").is_file() for c in classes):
            cmd = [exe, "-i", str(ct_path), "-o", str(work), "--roi_subset", *classes, "--device", device]
            if fast:
                cmd.append("--fast")
            try:
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError as e:
                print(f"{pid}: TotalSegmentator failed ({e.returncode}); skipped", flush=True)
                log.append({"pid": pid, "status": f"totalseg_failed_{e.returncode}"})
                continue
        ct = sitk.ReadImage(str(ct_path))
        rec = {"pid": pid, "status": "ok"}
        for roi, parts in TS_MAP.items():
            arr = None
            for c in parts:
                img = sitk.ReadImage(str(work / f"{c}.nii.gz"))
                img = sitk.Resample(img, ct, sitk.Transform(), sitk.sitkNearestNeighbor, 0)  # same grid unless TS changed it
                a = sitk.GetArrayFromImage(img) > 0
                arr = a if arr is None else (arr | a)
            write_mask(arr, ct, outs[roi])
            rec[roi] = int(arr.sum())
        log.append(rec)
        print(f"{pid}: " + " ".join(f"{k}={v}" for k, v in rec.items() if k not in ("pid", "status")), flush=True)
    if log:
        write_csv(root / "autoseg_log.csv", log)


# ---------------------------------------------------------------- splits
def cmd_splits(root: Path, ds: dict, name: str) -> None:
    import yaml
    key = list(csv.DictReader(open(root / ds["key"])))
    have = {p.name[len("patient"):-len("_image.nii.gz")] for p in (root / "images").glob("patient*_image.nii.gz")}
    pids = [int(r["pid"]) for r in key if r["pid"] in have]
    base = {"version": 1, "source_data_root": str(root), "seed": 88, "validation_fraction": 0.2,
            "validation_strategy": "stratified_by_month", "overlap_policy": "month3_test_priority"}
    (root / "split_all_test.yaml").write_text(yaml.safe_dump(
        {**base, "study_name": f"{name}_all_test", "month1": [], "month2": [], "month3": pids}, sort_keys=False))
    msg = f"split_all_test: {len(pids)} test"
    if ds["collection"] == "LCTSC":
        train = [int(r["pid"]) for r in key if r["pid"] in have and r["split"] == "train"]
        test = [p for p in pids if p not in train]
        (root / "split_challenge.yaml").write_text(yaml.safe_dump(
            {**base, "study_name": "lctsc_challenge", "month1": train, "month2": [], "month3": test}, sort_keys=False))
        msg += f"; split_challenge: {len(train)} train / {len(test)} test"
    print(msg)


def write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["download", "convert", "autoseg", "splits"])
    ap.add_argument("--dataset", default="lctsc", choices=list(DATASETS))
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--fast", action="store_true", help="TotalSegmentator 3 mm model (CPU fallback)")
    a = ap.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    ds = DATASETS[a.dataset]
    {"download": lambda: cmd_download(a.root, ds), "convert": lambda: cmd_convert(a.root, ds),
     "autoseg": lambda: cmd_autoseg(a.root, a.device, a.fast),
     "splits": lambda: cmd_splits(a.root, ds, a.dataset)}[a.step]()


if __name__ == "__main__":
    main()
