"""NSR-QA Case Viewer: full CT + every ROI's approved / autoseg contour + NSR-QA output.

Data root (raw layout, as written by analysis.external_lctsc and used by the site data):
    <root>/images/patient{pid}_image.nii.gz
    <root>/labels-approved/patient{pid}_{ROI}_approved.nii.gz
    <root>/labels-autoseg/patient{pid}_{ROI}_autoseg.nii.gz
    <root>/*_id_key.csv                (optional: pid -> original case id, shown in the list)

Results folder (optional): a folder holding NSR-QA studies, e.g. D:\\aiqa\\contour_QA. Any
sub-folder with evaluations/ct_contour_corruption/ is offered (zero-shot studies
<ext>_<roi>_zeroshot_<v> and the site studies alike). For the chosen study, patient case
outputs are read from
    evaluations/<arm>/seed<S>/actual_autoseg_cases/autoseg_centered/<ROI>/testing1/patient_<pid>/
and patients are ranked by the study's region-detection score (deep_change_ml, seed mean)
from evaluations_floor_corrected/region_detection/seed<S>/per_case.csv.

The NSR-QA masks live on the model's crop grid but in physical space, so they overlay the
full CT directly.
"""
import csv
import json
import logging
import os
import re
from pathlib import Path

import ctk
import numpy as np
import qt
import slicer
from slicer.ScriptedLoadableModule import *

DEFAULT_DATA_ROOT = r"D:\aiqa\external\lctsc"
DEFAULT_RESULTS_ROOT = r"D:\aiqa\contour_QA"

ROI_COLORS = {
    "Lung_L": (0.25, 0.60, 1.00), "Lung_R": (0.10, 0.80, 0.80), "Heart": (0.95, 0.25, 0.30),
    "Esophagus": (0.95, 0.65, 0.20), "SpinalCord": (0.95, 0.90, 0.20), "Liver": (0.65, 0.40, 0.20),
    "Trachea": (0.70, 0.85, 1.00), "A_Aorta": (0.85, 0.10, 0.10), "A_Pulmonary": (0.30, 0.30, 0.95),
    "V_VenaCava_S": (0.40, 0.40, 0.90), "Stomach": (0.85, 0.55, 0.75), "Carina": (0.80, 0.80, 0.80),
}
SOURCE_COLORS = {"approved": (0.00, 0.85, 1.00), "autoseg": (1.00, 0.30, 0.00)}
DIFF_COLORS = {"missing": (0.95, 0.00, 1.00), "extra": (1.00, 0.95, 0.00)}  # approved-only / autoseg-only
QA_SPECS = [  # key, label, file, color
    ("recon", "NSR-QA reconstruction", "nsrqa_reconstruction.nii.gz", (0.30, 0.85, 0.25)),
    ("adds", "Model adds (input missing)", "missing_input_vs_reconstruction.nii.gz", (0.00, 1.00, 0.60)),
    ("removes", "Model removes (input extra)", "excess_input_vs_reconstruction.nii.gz", (1.00, 0.15, 0.15)),
]
ARMS = [  # label, evaluations/<dir>, region_detection arm label
    ("C1I1  CT + corruption", "ct_contour_corruption", "C1I1"),
    ("C0I0  contour only", "contour_only_no_corruption", "C0I0"),
    ("C1I1  CT switched off", "ct_contour_corruption_ct_absent", None),
]
WINDOWS = {"Lung": (-600, 1500), "Mediastinum": (40, 400), "Bone": (400, 1800)}
TABLE_COLS = [("approved", "Approved"), ("autoseg", "Autoseg"), ("missing", "Missing"), ("extra", "Extra")]


def _lighter(c, f=0.45):
    return tuple(min(1.0, x + (1.0 - x) * f) for x in c)


class NSRQACaseViewer(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = "NSR-QA Case Viewer"
        self.parent.categories = ["Segmentation"]
        self.parent.dependencies = ["Segmentations"]
        self.parent.contributors = ["AIQA contour QA"]
        self.parent.helpText = (
            "Full CT with every ROI's approved and autoseg contour, their differences, and the "
            "NSR-QA reconstruction / change masks of a chosen study, arm and seed. Patients can be "
            "ranked by the study's NSR-QA score.")
        self.parent.acknowledgementText = "AIQA contour-QA workflow."


class NSRQACaseViewerWidget(ScriptedLoadableModuleWidget):
    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        self.logic = NSRQACaseViewerLogic()
        self.ct = None
        self.segNodes = {}   # "contours", "diffs", "qa" -> segmentation node
        self.segIds = {}     # (roi, kind) -> (node key, segment id)
        self.studies = {}    # display name -> Path
        self._updatingTable = False

        # ---- data
        box = ctk.ctkCollapsibleButton(); box.text = "Data"; self.layout.addWidget(box)
        form = qt.QFormLayout(box)
        self.dataRoot = ctk.ctkPathLineEdit(); self.dataRoot.filters = ctk.ctkPathLineEdit.Dirs
        self.dataRoot.settingKey = "NSRQACaseViewer/dataRoot"
        if not self.dataRoot.currentPath:
            self.dataRoot.currentPath = DEFAULT_DATA_ROOT
        form.addRow("Data root:", self.dataRoot)
        self.resultsRoot = ctk.ctkPathLineEdit(); self.resultsRoot.filters = ctk.ctkPathLineEdit.Dirs
        self.resultsRoot.settingKey = "NSRQACaseViewer/resultsRoot"
        if not self.resultsRoot.currentPath:
            self.resultsRoot.currentPath = DEFAULT_RESULTS_ROOT
        form.addRow("Results folder:", self.resultsRoot)
        self.scanButton = qt.QPushButton("Scan"); form.addRow(self.scanButton)
        self.studyCombo = qt.QComboBox(); form.addRow("NSR-QA study:", self.studyCombo)
        self.armCombo = qt.QComboBox()
        for label, _d, _a in ARMS:
            self.armCombo.addItem(label)
        form.addRow("Arm:", self.armCombo)
        self.seedCombo = qt.QComboBox(); form.addRow("Seed:", self.seedCombo)
        self.patientCombo = qt.QComboBox(); form.addRow("Patient:", self.patientCombo)
        row = qt.QHBoxLayout()
        self.prevButton = qt.QPushButton("< Prev"); self.loadButton = qt.QPushButton("Load")
        self.nextButton = qt.QPushButton("Next >"); self.clearButton = qt.QPushButton("Clear")
        for b in (self.prevButton, self.loadButton, self.nextButton, self.clearButton):
            row.addWidget(b)
        form.addRow(row)

        # ---- contours
        cbox = ctk.ctkCollapsibleButton(); cbox.text = "Contours"; self.layout.addWidget(cbox)
        clay = qt.QVBoxLayout(cbox)
        self.table = qt.QTableWidget(0, len(TABLE_COLS))
        self.table.setHorizontalHeaderLabels([c[1] for c in TABLE_COLS])
        self.table.horizontalHeader().setSectionResizeMode(qt.QHeaderView.Stretch)
        self.table.setMinimumHeight(180)
        clay.addWidget(self.table)
        crow = qt.QHBoxLayout()
        self.allApproved = qt.QPushButton("All approved"); self.allAutoseg = qt.QPushButton("All autoseg")
        self.noneButton = qt.QPushButton("None")
        for b in (self.allApproved, self.allAutoseg, self.noneButton):
            crow.addWidget(b)
        clay.addLayout(crow)
        cform = qt.QFormLayout(); clay.addLayout(cform)
        self.colorMode = qt.QComboBox(); self.colorMode.addItems(["By ROI (autoseg lighter, outline)", "By source (approved cyan, autoseg orange)"])
        cform.addRow("Colours:", self.colorMode)

        # ---- NSR-QA
        qbox = ctk.ctkCollapsibleButton(); qbox.text = "NSR-QA output (study ROI)"; self.layout.addWidget(qbox)
        qform = qt.QFormLayout(qbox)
        self.qaChecks = {}
        for key, label, _f, color in QA_SPECS:
            cb = qt.QCheckBox(); cb.checked = key != "recon"
            self.qaChecks[key] = cb
            qform.addRow(self._colorLabel(label, color), cb)
        self.scoreLabel = qt.QLabel(""); self.scoreLabel.wordWrap = True
        self.scoreLabel.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        qform.addRow(self.scoreLabel)

        # ---- display
        dbox = ctk.ctkCollapsibleButton(); dbox.text = "Display"; self.layout.addWidget(dbox)
        dform = qt.QFormLayout(dbox)
        self.windowCombo = qt.QComboBox(); self.windowCombo.addItems(list(WINDOWS))
        dform.addRow("CT window:", self.windowCombo)
        self.opacity = ctk.ctkSliderWidget(); self.opacity.minimum = 0; self.opacity.maximum = 1
        self.opacity.singleStep = 0.05; self.opacity.decimals = 2; self.opacity.value = 0.25
        dform.addRow("2D fill opacity:", self.opacity)
        self.thickness = ctk.ctkSliderWidget(); self.thickness.minimum = 1; self.thickness.maximum = 6
        self.thickness.singleStep = 1; self.thickness.decimals = 0; self.thickness.value = 2
        dform.addRow("Outline thickness:", self.thickness)
        self.show3D = qt.QCheckBox(); dform.addRow("Show in 3D:", self.show3D)
        self.centreCombo = qt.QComboBox(); self.centreButton = qt.QPushButton("Centre on")
        crow2 = qt.QHBoxLayout(); crow2.addWidget(self.centreButton); crow2.addWidget(self.centreCombo)
        dform.addRow(crow2)

        self.status = qt.QLabel("Pick the data root and results folder, then Scan."); self.status.wordWrap = True
        self.layout.addWidget(self.status)
        self.layout.addStretch(1)

        self.scanButton.connect("clicked()", self.onScan)
        self.studyCombo.connect("currentIndexChanged(int)", self.onStudyChanged)
        self.armCombo.connect("currentIndexChanged(int)", self.onStudyChanged)
        self.loadButton.connect("clicked()", self.onLoad)
        self.prevButton.connect("clicked()", lambda: self.step(-1))
        self.nextButton.connect("clicked()", lambda: self.step(1))
        self.clearButton.connect("clicked()", self.clear)
        self.table.connect("itemChanged(QTableWidgetItem*)", self.updateDisplay)
        self.allApproved.connect("clicked()", lambda: self.setColumn("approved"))
        self.allAutoseg.connect("clicked()", lambda: self.setColumn("autoseg"))
        self.noneButton.connect("clicked()", lambda: self.setColumn(None))
        self.colorMode.connect("currentIndexChanged(int)", self.updateDisplay)
        for cb in self.qaChecks.values():
            cb.connect("toggled(bool)", self.updateDisplay)
        self.windowCombo.connect("currentIndexChanged(int)", self.applyWindow)
        self.opacity.connect("valueChanged(double)", self.updateDisplay)
        self.thickness.connect("valueChanged(double)", self.updateDisplay)
        self.show3D.connect("toggled(bool)", self.updateDisplay)
        self.centreButton.connect("clicked()", self.centreOnRoi)

        if os.path.isdir(self.dataRoot.currentPath):
            self.onScan()

    @staticmethod
    def _colorLabel(text, color):
        r, g, b = [int(round(c * 255)) for c in color]
        label = qt.QLabel(text)
        label.setStyleSheet(f"QLabel {{ font-weight: 600; color: rgb({r},{g},{b}); }}")
        return label

    def cleanup(self):
        self.clear()

    # ---------------------------------------------------------------- browsing
    def onScan(self):
        self.studies = self.logic.findStudies(Path(self.resultsRoot.currentPath))
        self.studyCombo.blockSignals(True)
        self.studyCombo.clear()
        self.studyCombo.addItem("(none)")
        for name in self.studies:
            self.studyCombo.addItem(name)
        # Prefer a study made for this data root (zero-shot metadata names it).
        root = os.path.normcase(os.path.basename(os.path.normpath(self.dataRoot.currentPath)))
        for i, name in enumerate(self.studies, start=1):
            if name.lower().startswith(root + "_"):
                self.studyCombo.setCurrentIndex(i)
                break
        self.studyCombo.blockSignals(False)
        self.onStudyChanged()

    def currentStudy(self):
        return self.studies.get(self.studyCombo.currentText)

    def currentArm(self):
        return ARMS[max(0, self.armCombo.currentIndex)]

    def onStudyChanged(self, *_):
        study = self.currentStudy()
        self.seedCombo.clear()
        seeds = self.logic.seeds(study, self.currentArm()[1]) if study else []
        for s in seeds:
            self.seedCombo.addItem(s)
        patients = self.logic.patients(Path(self.dataRoot.currentPath))
        names = self.logic.caseNames(Path(self.dataRoot.currentPath))
        scores = self.logic.scores(study, self.currentArm()[2]) if study else {}
        if scores:
            patients = sorted(patients, key=lambda p: -scores.get(p, (-1.0, 0))[0])
        self.patientCombo.clear()
        for rank, pid in enumerate(patients, start=1):
            text = pid
            if pid in names:
                text += f"  ({names[pid]})"
            if pid in scores:
                s, t = scores[pid]
                text = f"#{rank}  {text}   score {s:.1f} mL | true {t:.1f} mL"
            self.patientCombo.addItem(text, pid)
        roi = self.logic.studyRoi(study) if study else None
        msg = f"{len(patients)} patient(s)."
        if study:
            msg += f" Study ROI: {roi or '?'}; seeds {', '.join(seeds) or 'none for this arm'}."
            msg += " Ranked by NSR-QA score (seed mean)." if scores else " No region-detection scores yet."
        self.status.text = msg

    def step(self, d):
        n = self.patientCombo.count
        if n:
            self.patientCombo.setCurrentIndex((self.patientCombo.currentIndex + d) % n)
            self.onLoad()

    # ---------------------------------------------------------------- loading
    def onLoad(self):
        pid = self.patientCombo.itemData(self.patientCombo.currentIndex)
        if pid is None:
            return
        self.clear()
        root = Path(self.dataRoot.currentPath)
        try:
            self.ct = self.logic.loadCT(root, pid)
            slicer.util.setSliceViewerLayers(background=self.ct, foreground=None, label=None)
            self.applyWindow()
            contours = self.logic.newSegmentation(f"Contours-patient{pid}", self.ct)
            diffs = self.logic.newSegmentation(f"Differences-patient{pid}", self.ct)
            self.segNodes = {"contours": contours, "diffs": diffs}
            rois = self.logic.rois(root, pid)
            for roi in rois:
                arrays = {}
                for kind in ("approved", "autoseg"):
                    path = self.logic.labelPath(root, pid, roi, kind)
                    if path.is_file():
                        sid, arr, ref = self.logic.importLabel(path, contours, f"{roi} {kind}", self.ct)
                        if sid:
                            self.segIds[(roi, kind)] = ("contours", sid)
                        arrays[kind] = (arr, ref)
                if len(arrays) == 2 and arrays["approved"][0].shape == arrays["autoseg"][0].shape:
                    app, aut = arrays["approved"][0], arrays["autoseg"][0]
                    for kind, arr in (("missing", app & ~aut), ("extra", aut & ~app)):
                        sid = self.logic.importArray(arr, arrays["approved"][1], diffs, f"{roi} {kind}", self.ct)
                        if sid:
                            self.segIds[(roi, kind)] = ("diffs", sid)
                for _arr, ref in arrays.values():
                    slicer.mrmlScene.RemoveNode(ref)
            qaMsg = self.loadQA(pid)
            self.fillTable(rois)
            self.centreCombo.clear()
            self.centreCombo.addItems(rois)
            studyRoi = self.logic.studyRoi(self.currentStudy()) if self.currentStudy() else None
            if studyRoi in rois:
                self.centreCombo.setCurrentText(studyRoi)
            self.updateDisplay()  # also builds 3D surfaces when "Show in 3D" is on
            slicer.util.resetSliceViews()
            self.status.text = f"Loaded patient {pid}: {len(rois)} ROI(s). {qaMsg}"
        except Exception as exc:
            logging.exception("NSRQACaseViewer load failed")
            slicer.util.errorDisplay(str(exc))

    def loadQA(self, pid):
        study = self.currentStudy()
        self.scoreLabel.text = ""
        if not study:
            return ""
        roi = self.logic.studyRoi(study)
        seed = self.seedCombo.currentText
        label, armDir, regArm = self.currentArm()
        caseDir = self.logic.caseDir(study, armDir, seed, roi, pid)
        if not caseDir:
            return f"No NSR-QA case for {roi} / {armDir} / seed {seed}."
        qa = self.logic.newSegmentation(f"NSRQA-{roi}-{armDir}-seed{seed}-patient{pid}", self.ct)
        self.segNodes["qa"] = qa
        for key, name, fname, color in QA_SPECS:
            path = caseDir / fname
            if path.is_file():
                sid, _arr, ref = self.logic.importLabel(path, qa, name, self.ct, color)
                slicer.mrmlScene.RemoveNode(ref)
                if sid:
                    self.segIds[("__qa__", key)] = ("qa", sid)
        self.scoreLabel.text = self.logic.describe(study, caseDir, regArm, seed, pid)
        return f"NSR-QA: {roi}, {label.split()[0]}, seed {seed}."

    def fillTable(self, rois):
        self._updatingTable = True
        self.table.setRowCount(len(rois))
        self.table.setVerticalHeaderLabels(rois)
        studyRoi = self.logic.studyRoi(self.currentStudy()) if self.currentStudy() else None
        for r, roi in enumerate(rois):
            for c, (kind, _label) in enumerate(TABLE_COLS):
                item = qt.QTableWidgetItem()
                if (roi, kind) in self.segIds:
                    item.setFlags(qt.Qt.ItemIsUserCheckable | qt.Qt.ItemIsEnabled)
                    on = kind in ("approved", "autoseg") and (studyRoi is None or roi == studyRoi)
                    item.setCheckState(qt.Qt.Checked if on else qt.Qt.Unchecked)
                else:
                    item.setFlags(qt.Qt.NoItemFlags)
                    item.setText("-")
                self.table.setItem(r, c, item)
        self._updatingTable = False

    def setColumn(self, kind):
        self._updatingTable = True
        for r in range(self.table.rowCount):
            for c, (k, _l) in enumerate(TABLE_COLS):
                item = self.table.item(r, c)
                if item and item.flags() & qt.Qt.ItemIsUserCheckable:
                    item.setCheckState(qt.Qt.Checked if k == kind else qt.Qt.Unchecked)
        self._updatingTable = False
        self.updateDisplay()

    def checked(self, roi, kind):
        rois = [self.table.verticalHeaderItem(r).text() for r in range(self.table.rowCount)]
        if roi not in rois:
            return False
        item = self.table.item(rois.index(roi), [k for k, _l in TABLE_COLS].index(kind))
        return bool(item) and item.checkState() == qt.Qt.Checked

    # ---------------------------------------------------------------- display
    def updateDisplay(self, *_):
        if self._updatingTable or not self.segNodes:
            return
        fill = float(self.opacity.value)
        thick = max(1, int(round(float(self.thickness.value))))
        byRoi = self.colorMode.currentIndex == 0
        for node in self.segNodes.values():
            d = node.GetDisplayNode()
            d.SetVisibility(True); d.SetVisibility2D(True); d.SetVisibility3D(bool(self.show3D.checked))
            try:
                d.SetSliceIntersectionThickness(thick)
            except Exception:
                pass
            if self.show3D.checked:
                try:
                    node.CreateClosedSurfaceRepresentation()
                except Exception:
                    pass
        for (roi, kind), (nodeKey, sid) in self.segIds.items():
            node = self.segNodes[nodeKey]
            d = node.GetDisplayNode()
            seg = node.GetSegmentation().GetSegment(sid)
            if roi == "__qa__":
                on = bool(self.qaChecks[kind].checked)
                d.SetSegmentVisibility(sid, on)
                d.SetSegmentOpacity2DFill(sid, 0.0 if kind == "recon" else 0.5)
                d.SetSegmentOpacity2DOutline(sid, 1.0)
                continue
            d.SetSegmentVisibility(sid, self.checked(roi, kind))
            if kind in DIFF_COLORS:
                seg.SetColor(*DIFF_COLORS[kind])
                d.SetSegmentOpacity2DFill(sid, 0.5)
                d.SetSegmentOpacity2DOutline(sid, 0.0)
                continue
            base = ROI_COLORS.get(roi, (0.8, 0.8, 0.8))
            if byRoi:
                seg.SetColor(*(base if kind == "approved" else _lighter(base)))
                d.SetSegmentOpacity2DFill(sid, fill if kind == "approved" else 0.0)
            else:
                seg.SetColor(*SOURCE_COLORS[kind])
                d.SetSegmentOpacity2DFill(sid, fill)
            d.SetSegmentOpacity2DOutline(sid, 1.0)
            d.SetSegmentOpacity3D(sid, 0.6 if kind == "approved" else 0.35)

    def applyWindow(self, *_):
        if self.ct and self.ct.GetDisplayNode():
            level, width = WINDOWS[self.windowCombo.currentText]
            d = self.ct.GetDisplayNode()
            d.AutoWindowLevelOff()
            d.SetWindowLevel(width, level)

    def centreOnRoi(self):
        roi = self.centreCombo.currentText
        for kind in ("approved", "autoseg"):
            if (roi, kind) in self.segIds:
                nodeKey, sid = self.segIds[(roi, kind)]
                node = self.segNodes[nodeKey]
                try:
                    centre = node.GetSegmentCenterRAS(sid)
                except Exception:
                    centre = None
                if centre:
                    slicer.modules.markups.logic().JumpSlicesToLocation(*centre, True)
                    return

    def clear(self):
        for node in list(self.segNodes.values()) + ([self.ct] if self.ct else []):
            try:
                slicer.mrmlScene.RemoveNode(node)
            except Exception:
                pass
        self.ct, self.segNodes, self.segIds = None, {}, {}
        self._updatingTable = True
        self.table.setRowCount(0)
        self._updatingTable = False


class NSRQACaseViewerLogic(ScriptedLoadableModuleLogic):
    # ---------------------------------------------------------------- data root
    @staticmethod
    def _key(pid):
        return (0, int(pid)) if str(pid).isdigit() else (1, str(pid))

    def patients(self, root):
        pids = []
        for p in (root / "images").glob("patient*_image.nii.gz"):
            m = re.match(r"patient(.+)_image\.nii\.gz$", p.name)
            if m:
                pids.append(m.group(1))
        return sorted(pids, key=self._key)

    def caseNames(self, root):
        names = {}
        for key in sorted(root.glob("*_id_key.csv")):
            with key.open(newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    names[r["pid"]] = r.get("source_id") or r.get("lctsc_id", "")
        return names

    def rois(self, root, pid):
        found = set()
        for kind in ("approved", "autoseg"):
            for p in (root / f"labels-{kind}").glob(f"patient{pid}_*_{kind}.nii.gz"):
                found.add(p.name[len(f"patient{pid}_"):-len(f"_{kind}.nii.gz")])
        main = [r for r in ROI_COLORS if r in found]
        return main + sorted(found - set(main))

    @staticmethod
    def labelPath(root, pid, roi, kind):
        return root / f"labels-{kind}" / f"patient{pid}_{roi}_{kind}.nii.gz"

    def loadCT(self, root, pid):
        path = root / "images" / f"patient{pid}_image.nii.gz"
        node = slicer.util.loadVolume(str(path))
        if not node:
            raise RuntimeError(f"Could not load {path}")
        node.SetName(f"CT-patient{pid}")
        return node

    # ---------------------------------------------------------------- segmentations
    @staticmethod
    def newSegmentation(name, ct):
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
        node.SetName(name)
        node.CreateDefaultDisplayNodes()
        node.SetReferenceImageGeometryParameterFromVolumeNode(ct)
        return node

    def _import(self, label, segNode, name, color):
        seg = segNode.GetSegmentation()
        before = {seg.GetNthSegmentID(i) for i in range(seg.GetNumberOfSegments())}
        slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(label, segNode)
        new = [seg.GetNthSegmentID(i) for i in range(seg.GetNumberOfSegments())
               if seg.GetNthSegmentID(i) not in before]
        if not new:
            return None
        for extra in new[1:]:  # multi-label files: keep one segment
            seg.RemoveSegment(extra)
        s = seg.GetSegment(new[0])
        s.SetName(name)
        if color:
            s.SetColor(*color)
        return new[0]

    def importLabel(self, path, segNode, name, ct, color=None):
        """Returns (segment id, boolean array, label node); the caller removes the label node."""
        label = slicer.util.loadLabelVolume(str(path))
        if not label:
            raise RuntimeError(f"Could not load {path}")
        arr = slicer.util.arrayFromVolume(label) > 0
        if arr.any():
            binary = arr.astype(np.uint8)
            slicer.util.updateVolumeFromArray(label, binary)
            sid = self._import(label, segNode, name, color)
        else:
            sid = None
        return sid, arr, label

    def importArray(self, arr, refLabel, segNode, name, ct):
        if not arr.any():
            return None
        node = slicer.modules.volumes.logic().CloneVolume(slicer.mrmlScene, refLabel, name)
        try:
            slicer.util.updateVolumeFromArray(node, arr.astype(np.uint8))
            return self._import(node, segNode, name, None)
        finally:
            slicer.mrmlScene.RemoveNode(node)

    # ---------------------------------------------------------------- studies
    def findStudies(self, results):
        out = {}
        if not results.is_dir():
            return out
        for d in sorted(results.iterdir(), key=lambda p: p.name.lower()):
            if (d / "evaluations" / "ct_contour_corruption").is_dir():
                out[d.name] = d
        # zero-shot studies first: they match external data roots
        return dict(sorted(out.items(), key=lambda kv: ("zeroshot" not in kv[0], kv[0].lower())))

    def studyRoi(self, study):
        meta = study / "zeroshot_metadata.json"
        if meta.is_file():
            try:
                return json.loads(meta.read_text(encoding="utf-8")).get("roi")
            except Exception:
                pass
        hits = list((study / "evaluations" / "ct_contour_corruption").glob(
            "seed*/actual_autoseg_cases/autoseg_centered/*"))
        return hits[0].name if hits else None

    def seeds(self, study, armDir):
        return sorted(p.name[4:] for p in (study / "evaluations" / armDir).glob("seed*") if p.is_dir())

    def caseDir(self, study, armDir, seed, roi, pid):
        if not seed or not roi:
            return None
        base = study / "evaluations" / armDir / f"seed{seed}" / "actual_autoseg_cases" / "autoseg_centered" / roi
        for split in ("testing1", "validation1", "training1"):
            d = base / split / f"patient_{pid}"
            if d.is_dir():
                return d
        return None

    def _perCase(self, study):
        rows = []
        for f in (study / "evaluations_floor_corrected" / "region_detection").glob("seed*/per_case.csv"):
            with f.open(newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    r["_seed"] = f.parent.name[4:]
                    rows.append(r)
        return rows

    def scores(self, study, regArm):
        """pid -> (seed-mean deep_change_ml, seed-mean true_deep_ml) for one arm."""
        if not regArm:
            return {}
        acc = {}
        for r in self._perCase(study):
            if r.get("arm") != regArm:
                continue
            try:
                s, t = float(r["deep_change_ml"]), float(r["true_deep_ml"])
            except (KeyError, ValueError):
                continue
            a = acc.setdefault(str(r["patient_id"]), [0.0, 0.0, 0])
            a[0] += s; a[1] += t; a[2] += 1
        return {p: (a[0] / a[2], a[1] / a[2]) for p, a in acc.items() if a[2]}

    def describe(self, study, caseDir, regArm, seed, pid):
        lines = []
        for r in self._perCase(study):
            if r.get("arm") == regArm and r.get("_seed") == seed and str(r.get("patient_id")) == str(pid):
                def g(k):
                    return r.get(k, "NA")
                lines.append(f"Seed {seed}: score (deep change) {g('deep_change_ml')} mL, of which in true "
                             f"error {g('deep_change_in_error_ml')} mL; true deep error {g('true_deep_ml')} mL")
                lines.append(f"True regions {g('n_true_regions')} (missing {g('n_true_missing')}), detected "
                             f"{g('n_detected')}; model regions {g('n_model_regions')}")
        m = caseDir / "metrics.json"
        if m.is_file():
            d = json.loads(m.read_text(encoding="utf-8"))
            def f(k, n=3):
                v = d.get(k)
                return "NA" if v is None else f"{float(v):.{n}f}"
            lines.append(f"Autoseg vs approved: 1-Dice {f('true_1_minus_dice')}, HD95 {f('true_hd95_mm', 1)} mm")
            lines.append(f"Autoseg vs NSR-QA: 1-Dice {f('qa_1_minus_dice')}, HD95 {f('qa_hd95_mm', 1)} mm")
        return "\n".join(lines) or "No scores for this case."


class NSRQACaseViewerTest(ScriptedLoadableModuleTest):
    def runTest(self):
        slicer.mrmlScene.Clear(0)
        self.delayDisplay("NSR-QA Case Viewer loaded")
