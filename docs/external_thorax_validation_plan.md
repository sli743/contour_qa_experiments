# External thorax validation of NSR-QA: plan

Goal: test NSR-QA (C1I1 = CT + corruption, C0I0 = contour only) on public thorax CT with
physician contours, and use a dataset with one written contouring guideline to test whether
the Heart failure at our site is a contouring-convention problem.

## Correction to the earlier shortlist

There are two different AIMI releases, and only one has corrected pairs:

| Release | Structures | Corrections |
|---|---|---|
| Krishnaswamy et al., Sci Data 2024 (Zenodo 7975081): NSCLC-Radiomics + NLST | nnU-Net heart, aorta, trachea, esophagus | None. NSCLC-Radiomics has its own expert heart/esophagus, so AI vs expert pairs exist |
| BAMF / AIMI (Zenodo 13244892): lung-ct, lung2-ct (Anti-PD-1-Lung, LUNG-PET-CT-Dx, NSCLC Radiogenomics, RIDER, TCGA-LUAD/LUSC, QIN-LUNG-CT, SPIE-AAPM) | Lung + nodules 3–30 mm | ~10% reviewed; corrected when not "strongly agree"; Likert 1–5 per segment in qa-results.csv |

So corrected pairs exist for **lung only**, not heart. Dataset B below combines both releases.

## Dataset A: LCTSC (AAPM 2017 challenge, TCIA, CC BY 3.0)

- 60 patients, 3 institutions (20 each); challenge split 36 train / 12 off-site test / 12 live test.
- Structures: Lung_L, Lung_R, Heart, Esophagus, SpinalCord (RTSTRUCT, DICOM). Average 4DCT or free-breathing CT.
- All contours reviewed and edited to the RTOG 1106 atlas. Heart superior border: "begin at the level of
  the inferior aspect of the pulmonary artery passing the midline".
- No autoseg: we generate it (see Autoseg below).

What it answers:
1. **Heart convention test.** Rerun `analysis/superior_end_convention.py` on LCTSC: the approved heart top
   relative to the pulmonary-artery landmark should have a small SD (one written rule), unlike our site
   (extended vs kept differ by 15–20 mm at every landmark). Then run NSR-QA Heart. If Heart region recall and
   truth AP rise to lung-like levels on LCTSC, the Heart failure at our site is the convention, not the model.
2. Same five ROIs as our study, so every per-ROI result has an external counterpart.

## Dataset B: NSCLC-Radiomics + AIMI annotations (IDC / TCIA, CC BY)

- B1 (heart, esophagus): about 420 NSCLC-Radiomics patients; the expert heart/esophagus exist only in a subset
  (count to be checked after download). Autoseg = the released nnU-Net heart/esophagus. Expert contours were
  drawn independently, not as corrections, so the "error" mixes AI error and convention difference.
- B2 (lung, true corrections): BAMF lung-ct reviewed cases, AI segmentation vs the reviewer's corrected one,
  with the Likert rating as a ready-made flag (≤3 = edits needed). Reviewers include radiologists ("rad*")
  and non-experts ("ne*"): use the radiologist rows for the main analysis. Lungs may be one combined label:
  check, and evaluate as Lung (both) if so.

## Autoseg for LCTSC

1. Preferred: our clinical autoseg tool on the LCTSC DICOM (same error pattern as our training data). Needs the
   tool to accept TCIA DICOM; outputs RTSTRUCT.
2. Fallback: TotalSegmentator (open; heart, lungs by lobe → merge to Lung_L/Lung_R, esophagus, spinal cord).
   Its error pattern differs from ours; report which one was used.

## Data conversion (new code, server side)

- Download: TCIA via NBIA Data Retriever (LCTSC, NSCLC-Radiomics); IDC via `idc-index` / `s5cmd` (AIMI DICOM-SEG).
- Convert to the raw layout the pipeline already reads, in a separate root per dataset
  (e.g. `/scratch/shaohan/external/lctsc/data`):
  - `images/patient{id}_image.nii.gz` (CT, HU)
  - `labels-approved/patient{id}_{ROI}_approved.nii.gz`
  - `labels-autoseg/patient{id}_{ROI}_autoseg.nii.gz`
- RTSTRUCT → mask with rt-utils or platipy; DICOM-SEG → mask with highdicom/pydicom-seg. Name map per dataset
  (e.g. LCTSC `Lung_L`, NSCLC-Radiomics `Heart`/`Esophagus` variants). Numeric IDs with an ID key kept on scratch.
- Audit per case: orientation (LPS), spacing, empty masks, crop clipping (`audit_lung_fov_clipping.py`).

## Evaluation modes

1. **Zero-shot (first, no training):** run the trained Month1+2 models (v3, seeds 91–93, C1I1 and C0I0) on every
   external case. Needs a split file that marks all external cases as test and points the prepare step at the
   external raw root. Tests transfer to new sites and scanners.
2. **Refit on the external data (second, LCTSC only):** fit the corruption on the 36 challenge-training cases,
   train C1I1/C0I0, test on the 24 test cases. Tests the method rather than our weights. Small: report as exploratory.

## Metrics

- Truth-based (no clinical flags): region recall (missing/extra), false regions per case, truth AP on deep error
  ≥4.5 mm (2.25 mm for SpinalCord), ρ with true deep error, top-10 located recall.
- B2: AP with Likert ≤3 (radiologist) as positives, the closest thing to our clinical AP.
- Heart on LCTSC: the superior-end landmark SD and the v3/v4 Heart arms side by side.
- Paired patient bootstrap (B=2000) for C1I1 − C0I0, as for our data.

## Order of work

1. LCTSC download + conversion + autoseg (TotalSegmentator unless our tool can run on it).
2. LCTSC convention check (CPU, quick) — answers the Heart question by itself.
3. LCTSC zero-shot NSR-QA, all five ROIs.
4. B2 BAMF lung pairs: download, convert, zero-shot Lung.
5. B1 NSCLC-Radiomics heart/esophagus zero-shot.
6. LCTSC refit (optional).

## Open questions for the user

- Can our clinical autoseg tool be run on the LCTSC DICOM?
- Is TCIA/IDC download allowed from the cluster (internet on login or transfer nodes)?
