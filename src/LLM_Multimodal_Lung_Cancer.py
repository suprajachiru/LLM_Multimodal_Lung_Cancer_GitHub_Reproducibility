#!/usr/bin/env python3
"""
Executable research implementation for the LLM-enhanced multimodal lung cancer
research framework. Generated sequentially from the companion Colab notebook.

Usage:
  python src/LLM_Multimodal_Lung_Cancer.py --mode synthetic
  python src/LLM_Multimodal_Lung_Cancer.py --mode lidc

Synthetic mode is a software smoke test only, not scientific evidence.
"""
import argparse
_parser = argparse.ArgumentParser()
_parser.add_argument("--mode", choices=("lidc", "synthetic"), default="lidc")
_parser.add_argument("--work-dir", default="./lung_llm_runs")
_args, _unknown = _parser.parse_known_args()

# Install dependencies separately using: pip install -r requirements.txt

# ===== Notebook code cell 4 =====
CFG = dict(
    # ---------------- data ----------------
    DATA_MODE=_args.mode,              # "lidc" (real LIDC-IDRI from TCIA) | "synthetic" (fast smoke test)
    COHORT_UNIT="scan",            # "scan": one case per CT examination (largest eligible nodule), as in the paper
                                   # "nodule": every eligible nodule is a sample (still patient-level split)
    MIN_READERS=1,                 # nodule must be marked by >= this many radiologists
    MIN_DIAM_MM=3.0,               # LIDC "nodule >= 3 mm" category
    INCLUDE_RADIOLOGIST_SEMANTICS=False,  # Fig. 1: radiologist-scored nodule characteristics excluded
    MAX_CASES=None,                # e.g. 100 for a quick partial run on real data
    VOXEL_MM=1.0, VOL=128,         # 1.0x1.0x1.0 mm, 128^3 voxels
    HU_MIN=-1000, HU_MAX=400,      # intensity normalisation window
    # ---------------- LLM ----------------
    LLM_NAME="BioMistral/BioMistral-7B",
    LLM_REVISION="refs/pr/16",     # Hugging Face's official safetensors conversion of the same weights (main branch has only a 14 GB .bin)
    LLM_MODE="auto",               # "lora" (paper) | "frozen" (cached BioMistral features, much faster) | "auto" (lora if GPU >= 20 GB)
    LLM_QUANT="4bit",              # "4bit" | "8bit" | "none"
    LLM_MAX_TOKENS=192,
    LORA_R=8, LORA_ALPHA=16, LORA_DROPOUT=0.05, LORA_TARGETS=("q_proj", "v_proj"),
    # ---------------- model (Table 5) ----------------
    D=256, HEADS=4, FUSION_LAYERS=2, DROPOUT=0.20,
    # ---------------- training (Table 5) ----------------
    LR=1e-4, LLM_LR=2e-5, WD=1e-4, BATCH=8, EPOCHS=50, PATIENCE=8,
    W_DIAG=1.0, LAMBDA=0.5, BETA=1e-4,
    L2_IN_LOSS=False,              # False: beta*||theta||^2 applied as AdamW's decoupled weight decay (stable).
                                   # True: literal Eq. 25 term added to the loss -> with Adam it shrinks the 3D CNN's
                                   #       weights to ~0 within a few epochs and the CT branch never learns.
    EARLY_STOP_ON="val_score",     # "val_score" = val AUC − val MAE (paper does not say what it monitors) | "val_loss"
    MIN_EPOCHS=15,                 # no early stop before this epoch (CT branch trained from scratch learns slowly)
    SPLIT=(0.70, 0.15, 0.15), SEED=42, N_RUNS=5, THRESH=0.5,
    AMP=True,
    AUG=dict(rot_deg=15, shift_vox=6, scale=(0.9, 1.1), noise_std=0.02, flip=True),
    # ---------------- experiments ----------------
    CONFIGS=["CT-only", "Clinical-only", "CT + Clinical", "CT + LLM", "Attention multimodal",
             "Proposed framework", "A1", "A5"],
    # ---------------- XAI ----------------
    N_XAI_CASES=12,                # test cases used for global SHAP
    SHAP_MAX_EXACT=10,             # exact Shapley if #attributes <= this, else permutation sampling
    SHAP_PERMUTATIONS=64,
    # ---------------- storage ----------------
    WORK_DIR=_args.work_dir,
    USE_DRIVE=False,                # keep preprocessed CT ROIs (~3.5 GB) + results on Google Drive: a disconnect then loses nothing
    DRIVE_DIR="/content/drive/MyDrive/lung_llm",
    KEEP_DICOM=False,              # delete raw DICOMs after ROI extraction (LIDC-IDRI is ~125 GB)
    DL_CHUNK=4,                    # series downloaded per TCIA call
)

# quick smoke-test overrides for synthetic mode (comment out to use paper settings on synthetic data)
if CFG["DATA_MODE"] == "synthetic":
    CFG.update(VOL=64, EPOCHS=6, PATIENCE=3, MIN_EPOCHS=1, N_RUNS=2, N_XAI_CASES=4)

# ===== Notebook code cell 6 =====
import os, sys, json, time, math, random, shutil, glob, gc, copy, itertools, warnings, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
warnings.filterwarnings("ignore")

# compatibility patches for pylidc (old numpy aliases, Python >= 3.12 configparser)
for _a, _b in [("int", int), ("bool", bool), ("float", float), ("object", object)]:
    if not hasattr(np, _a):
        setattr(np, _a, _b)
import configparser
if not hasattr(configparser, "SafeConfigParser"):
    configparser.SafeConfigParser = configparser.ConfigParser

import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             roc_curve, confusion_matrix, mean_absolute_error, mean_squared_error, r2_score)
from scipy.ndimage import map_coordinates

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_GB = torch.cuda.get_device_properties(0).total_memory / 1e9 if DEVICE.type == "cuda" else 0.0
print(f"torch {torch.__version__} | device {DEVICE} | GPU memory {GPU_GB:.1f} GB")
if CFG["LLM_MODE"] == "auto":
    CFG["LLM_MODE"] = "lora" if GPU_GB >= 20 else "frozen"
    print("LLM_MODE auto ->", CFG["LLM_MODE"])
if DEVICE.type != "cuda":
    CFG["AMP"] = False
    if CFG["LLM_QUANT"] != "none":
        print("No GPU: bitsandbytes quantisation unavailable -> LLM_QUANT='none'")
        CFG["LLM_QUANT"] = "none"

if CFG["USE_DRIVE"]:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        CFG["WORK_DIR"] = CFG["DRIVE_DIR"]
        print("Saving data and results to Google Drive:", CFG["DRIVE_DIR"])
    except ImportError:
        print("Not running in Colab -> saving locally in", CFG["WORK_DIR"])
WORK = Path(CFG["WORK_DIR"]); WORK.mkdir(parents=True, exist_ok=True)
DATA = WORK / ("data_" + CFG["DATA_MODE"]); (DATA / "roi").mkdir(parents=True, exist_ok=True); (DATA / "slice").mkdir(exist_ok=True)
RES = WORK / ("results_" + CFG["DATA_MODE"]); RES.mkdir(exist_ok=True)
FIG = RES / "figures"; FIG.mkdir(exist_ok=True)
json.dump({k: (list(v) if isinstance(v, tuple) else v) for k, v in CFG.items()}, open(RES / "config.json", "w"), indent=2)

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
seed_everything(CFG["SEED"])

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3})
MODEL_COLORS = {"CT-only": "#4C72B0", "Clinical-only": "#DD8452", "CT + Clinical": "#55A868",
                "CT + LLM": "#C44E52", "Attention multimodal": "#8172B3", "Proposed framework": "#D62728",
                "A1": "#937860", "A5": "#DA8BC3"}

# ===== Notebook code cell 8 =====
PAPER_T8 = pd.DataFrame({
    "Model": ["CT-only", "Clinical-only", "CT + Clinical", "CT + LLM", "Attention multimodal", "Proposed framework"],
    "Accuracy": [89.74, 83.86, 91.68, 93.21, 94.31, 95.12], "Accuracy_sd": [0.91, 1.14, 0.76, 0.64, 0.57, 0.48],
    "Precision": [90.15, 84.22, 92.12, 93.65, 94.72, 95.35], "Precision_sd": [0.88, 1.08, 0.72, 0.59, 0.53, 0.46],
    "Recall": [88.62, 82.91, 90.85, 92.76, 93.88, 94.91], "Recall_sd": [1.02, 1.26, 0.89, 0.73, 0.64, 0.52],
    "F1": [89.38, 83.56, 91.47, 93.20, 94.30, 95.13], "F1_sd": [0.94, 1.17, 0.81, 0.65, 0.56, 0.47],
    "AUC": [94.02, 90.11, 95.38, 96.24, 96.78, 97.18], "AUC_sd": [0.71, 0.92, 0.63, 0.51, 0.43, 0.36],
    "MAE": [0.162, 0.181, 0.139, 0.121, 0.108, 0.094], "MAE_sd": [0.012, 0.014, 0.010, 0.009, 0.008, 0.007],
    "RMSE": [0.221, 0.247, 0.194, 0.171, 0.151, 0.133], "RMSE_sd": [0.015, 0.018, 0.013, 0.012, 0.010, 0.009],
    "R2": [0.721, 0.654, 0.801, 0.846, 0.879, 0.912], "R2_sd": [0.026, 0.031, 0.021, 0.019, 0.016, 0.014],
}).set_index("Model")

ABLATION = {  # Table 7 -> which configuration implements each ablation
    "A1": ("CT branch removed", "A1"),
    "A2": ("Clinical/LLM branch removed", "CT-only"),
    "A3": ("LLM replaced with conventional clinical encoder, retaining cross-modal attention", "Attention multimodal"),
    "A4": ("Cross-modal attention replaced by concatenation", "CT + LLM"),
    "A5": ("Risk-prediction head removed", "A5"),
    "A6": ("Complete proposed model", "Proposed framework"),
}
PAPER_T10 = pd.DataFrame({
    "Accuracy": [87.96, 89.74, 94.31, 93.21, 94.47, 95.12], "Accuracy_sd": [0.98, 0.91, 0.57, 0.64, 0.55, 0.48],
    "F1": [87.61, 89.38, 94.30, 93.20, 94.38, 95.13], "F1_sd": [1.02, 0.94, 0.56, 0.65, 0.57, 0.47],
    "AUC": [92.84, 94.02, 96.78, 96.24, 96.83, 97.18], "AUC_sd": [0.78, 0.71, 0.43, 0.51, 0.42, 0.36],
    "MAE": [0.174, 0.162, 0.108, 0.121, np.nan, 0.094], "MAE_sd": [0.013, 0.012, 0.008, 0.009, np.nan, 0.007],
    "RMSE": [0.238, 0.221, 0.151, 0.171, np.nan, 0.133], "RMSE_sd": [0.016, 0.015, 0.010, 0.012, np.nan, 0.009],
}, index=list(ABLATION))
PAPER_T12 = pd.DataFrame({
    "Trainable params (M)": [33.2, 0.6, 33.8, 35.1, 36.4],
    "Train time/epoch (min)": [7.8, 1.4, 8.6, 11.7, 13.2],
    "Inference time/sample (s)": [0.42, 0.08, 0.49, 0.68, 0.76],
    "GPU memory (GB)": [7.8, 2.1, 8.4, 11.6, 13.8],
}, index=["CT-only", "Clinical-only", "CT + Clinical", "CT + LLM", "Proposed framework"])

# Table 6 / Table 9: component matrix of every configuration
ARCH = {
    #  name                    CT     clin    LLM    fusion       risk head
    "CT-only":              dict(ct=True,  clin=False, llm=False, fusion="none",   risk=True),
    "Clinical-only":        dict(ct=False, clin=True,  llm=False, fusion="none",   risk=True),
    "CT + Clinical":        dict(ct=True,  clin=True,  llm=False, fusion="concat", risk=True),
    "CT + LLM":             dict(ct=True,  clin=True,  llm=True,  fusion="concat", risk=True),
    "Attention multimodal": dict(ct=True,  clin=True,  llm=False, fusion="xattn",  risk=True),
    "Proposed framework":   dict(ct=True,  clin=True,  llm=True,  fusion="xattn",  risk=True),
    "A1":                   dict(ct=False, clin=True,  llm=True,  fusion="none",   risk=True),   # LLM clinical-only
    "A5":                   dict(ct=True,  clin=True,  llm=True,  fusion="xattn",  risk=False),  # no risk head
}
tick = lambda b: "✓" if b else "—"
print(pd.DataFrame({n: {"CT encoder": tick(a["ct"]), "Clinical encoder": tick(a["clin"]), "LLM": tick(a["llm"]),
                        "Fusion": {"none": "—", "concat": "Concatenation", "xattn": "Cross-modal attention"}[a["fusion"]],
                        "Diagnosis": "✓", "Risk": tick(a["risk"])} for n, a in ARCH.items()}).T.to_string())

# ===== Notebook code cell 10 =====
def build_lidc_annotation_table():
    out = DATA / "lidc_nodules_all.csv"
    if out.exists():
        return pd.read_csv(out)
    import pylidc as pl
    rows = []
    scans = pl.query(pl.Scan).all()
    print(f"pylidc: {len(scans)} scans, clustering annotations (≈2–3 min)…")
    sem_names = ["subtlety", "internalStructure", "calcification", "sphericity", "margin", "lobulation", "spiculation", "texture"]
    for s in scans:
        try:
            clusters = s.cluster_annotations(verbose=False)
        except Exception as e:
            print("cluster failed", s.patient_id, e); continue
        for j, cl in enumerate(clusters):
            mal = [a.malignancy for a in cl]
            cen = np.mean([a.centroid for a in cl], axis=0)
            row = dict(patient_id=s.patient_id, scan_id=s.id, series_uid=s.series_instance_uid,
                       study_uid=s.study_instance_uid, nodule_idx=j, n_readers=len(cl),
                       mal_mean=float(np.mean(mal)), mal_ratings="|".join(map(str, mal)),
                       diameter_mm=float(np.mean([a.diameter for a in cl])),
                       volume_mm3=float(np.mean([a.volume for a in cl])),
                       surface_mm2=float(np.mean([a.surface_area for a in cl])),
                       cen_r=float(cen[0]), cen_c=float(cen[1]), cen_k=float(cen[2]),
                       pixel_spacing=float(s.pixel_spacing), slice_thickness=float(s.slice_thickness),
                       slice_spacing=float(s.slice_spacing), contrast_used=bool(s.contrast_used),
                       n_slices=len(s.slice_zvals), n_nodules_in_scan=len(clusters))
            for n in sem_names:
                row["sem_" + n] = float(np.mean([getattr(a, n) for a in cl]))
            rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(out, index=False)
    return df

def select_cohort(nod):
    e = nod[(nod.n_readers >= CFG["MIN_READERS"]) & (nod.diameter_mm >= CFG["MIN_DIAM_MM"]) & (nod.mal_mean != 3.0)].copy()
    if CFG["COHORT_UNIT"] == "scan":
        e = e.sort_values("diameter_mm").groupby("scan_id").tail(1)
    e["y_diag"] = (e.mal_mean > 3).astype(int)
    e["y_risk"] = (e.mal_mean - 1.0) / 4.0
    e["case_id"] = e.patient_id + "_s" + e.scan_id.astype(str) + "_n" + e.nodule_idx.astype(str)
    e = e.sort_values(["patient_id", "scan_id", "nodule_idx"]).reset_index(drop=True)
    if CFG["MAX_CASES"]:
        pids = e.patient_id.drop_duplicates().sample(frac=1, random_state=CFG["SEED"]).values
        e = e.set_index("patient_id").loc[pids].reset_index().head(CFG["MAX_CASES"])
        e = e.sort_values(["patient_id", "scan_id", "nodule_idx"]).reset_index(drop=True)
    return e

if CFG["DATA_MODE"] == "lidc":
    nodules_all = build_lidc_annotation_table()
    cohort = select_cohort(nodules_all)
    print(f"all clustered nodules: {len(nodules_all)} | eligible cases: {len(cohort)} "
          f"| scans: {cohort.scan_id.nunique()} | patients: {cohort.patient_id.nunique()} "
          f"| malignant: {cohort.y_diag.mean():.1%}")

# ===== Notebook code cell 12 =====
DICOM_ROOT = Path("/content/lidc_dicom") if Path("/content").exists() else WORK / "lidc_dicom"

def setup_pylidc():
    DICOM_ROOT.mkdir(parents=True, exist_ok=True)
    with open(os.path.expanduser("~/.pylidcrc"), "w") as f:
        f.write(f"[dicom]\npath = {DICOM_ROOT}\nwarn = True\n")

def extract_roi(vol, spacing, center):
    """vol (rows, cols, slices) HU; spacing (sr, sc, sz) mm; center (r, c, k) voxel -> (VOL,VOL,VOL) as (z, y, x)"""
    n = CFG["VOL"]; off = (np.arange(n) - (n - 1) / 2.0) * CFG["VOXEL_MM"]
    rr, cc, kk = [center[i] + off / spacing[i] for i in range(3)]
    R, C, K = np.meshgrid(rr, cc, kk, indexing="ij")
    roi = map_coordinates(vol.astype(np.float32), [R, C, K], order=1, mode="constant", cval=-1024.0)
    return np.clip(roi, -1024, 3071).astype(np.int16).transpose(2, 0, 1)

def dicom_header_attributes(img):
    def g(tag):
        v = getattr(img, tag, None)
        return None if v in (None, "") else v
    age = g("PatientAge")
    try:
        age = float(re.sub(r"[^0-9.]", "", str(age))) if age else None
        age = age if age and 10 < age < 110 else None
    except Exception:
        age = None
    sex = g("PatientSex"); sex = {"M": "male", "F": "female"}.get(str(sex).strip().upper(), None) if sex else None
    kvp = g("KVP")
    try: kvp = float(kvp) if kvp is not None else None
    except Exception: kvp = None
    manu = g("Manufacturer"); kern = g("ConvolutionKernel")
    return dict(sex=sex, age=age, manufacturer=str(manu).strip() if manu else None, kvp=kvp,
                kernel=str(kern).strip() if kern else None)

def process_scan(scan_id, rows):
    import pylidc as pl
    scan = pl.query(pl.Scan).filter(pl.Scan.id == int(scan_id)).first()
    images = scan.load_all_dicom_images(verbose=False)
    vol = np.stack([im.pixel_array * float(im.RescaleSlope) + float(im.RescaleIntercept) for im in images], axis=-1)
    spacing = np.array([scan.pixel_spacing, scan.pixel_spacing, scan.slice_spacing], dtype=float)
    hdr = dicom_header_attributes(images[0])
    recs = []
    for _, r in rows.iterrows():
        center = np.array([r.cen_r, r.cen_c, r.cen_k])
        np.save(DATA / "roi" / f"{r.case_id}.npy", extract_roi(vol, spacing, center))
        k = int(np.clip(round(r.cen_k), 0, vol.shape[2] - 1))
        sl = np.clip((vol[:, :, k] + 1350) / 1500.0, 0, 1)            # lung window L-600/W1500
        half_px = CFG["VOL"] / 2 * CFG["VOXEL_MM"] / scan.pixel_spacing
        np.savez_compressed(DATA / "slice" / f"{r.case_id}.npz", img=(sl * 255).astype(np.uint8),
                            center=np.array([r.cen_r, r.cen_c]), half_px=half_px,
                            radius_px=r.diameter_mm / 2 / scan.pixel_spacing)
        recs.append(dict(case_id=r.case_id, **hdr))
    return recs

def download_and_preprocess(cohort):
    from tcia_utils import nbia
    setup_pylidc()
    meta_path = DATA / "dicom_header_attributes.csv"
    done = pd.read_csv(meta_path) if meta_path.exists() else pd.DataFrame(columns=["case_id"])
    fail_path = DATA / "failed_scans.txt"
    failed = set()                          # previously failed scans are tried again in every new session
    if fail_path.exists(): fail_path.unlink()
    todo = cohort[~cohort.case_id.isin(done.case_id)]
    scans = [s for s in todo.scan_id.unique() if str(s) not in failed]
    print(f"{len(scans)} scans to download/process ({len(done)} cases already done)")
    t0 = time.time()
    for ci in range(0, len(scans), CFG["DL_CHUNK"]):
        chunk = scans[ci:ci + CFG["DL_CHUNK"]]
        sub = todo[todo.scan_id.isin(chunk)]
        uid2pid = dict(zip(sub.series_uid, sub.patient_id))
        dl = DICOM_ROOT / "_dl"; dl.mkdir(exist_ok=True)
        try:
            nbia.downloadSeries(list(uid2pid), input_type="list", path=str(dl))
        except Exception as e:
            print("download error:", e)
        for uid, pid in uid2pid.items():
            src = dl / uid
            if src.exists():
                dst = DICOM_ROOT / pid / uid; dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists(): shutil.rmtree(dst)
                shutil.move(str(src), str(dst))
        new = []
        for s in chunk:
            rows = sub[sub.scan_id == s]
            for attempt in range(3):
                try:
                    new += process_scan(s, rows); break
                except Exception as e:
                    if attempt < 2:          # usually an incomplete TCIA download: fetch this series again on its own
                        print(f"scan {s} ({rows.patient_id.iloc[0]}) attempt {attempt+1} failed ({e}); re-downloading")
                        uid, pid = rows.series_uid.iloc[0], rows.patient_id.iloc[0]
                        shutil.rmtree(DICOM_ROOT / pid, ignore_errors=True); shutil.rmtree(dl / uid, ignore_errors=True)
                        try:
                            nbia.downloadSeries([uid], input_type="list", path=str(dl))
                            dst = DICOM_ROOT / pid / uid; dst.parent.mkdir(parents=True, exist_ok=True)
                            shutil.move(str(dl / uid), str(dst))
                        except Exception as e2:
                            print("   re-download error:", e2)
                        time.sleep(5)
                    else:
                        print(f"scan {s} ({rows.patient_id.iloc[0]}) skipped after 3 attempts: {e}")
                        with open(fail_path, "a") as f: f.write(f"{s}\n")
            if not CFG["KEEP_DICOM"]:
                shutil.rmtree(DICOM_ROOT / rows.patient_id.iloc[0], ignore_errors=True)
        if new:
            done = pd.concat([done, pd.DataFrame(new)], ignore_index=True); done.to_csv(meta_path, index=False)
        n_done = ci + len(chunk); el = time.time() - t0
        print(f"  {n_done}/{len(scans)} scans | {el/60:.1f} min elapsed | ETA {el/n_done*(len(scans)-n_done)/60:.0f} min", flush=True)
    return done

if CFG["DATA_MODE"] == "lidc":
    header_attrs = download_and_preprocess(cohort)

# ===== Notebook code cell 14 =====
def make_synthetic(n_patients=180, seed=0):
    rng = np.random.default_rng(seed)
    n = CFG["VOL"]; zz, yy, xx = np.meshgrid(*[np.arange(n) - n / 2] * 3, indexing="ij")
    rows, hdr = [], []
    for p in range(n_patients):
        pid = f"SYN-{p:04d}"
        for j in range(rng.integers(1, 3)):
            age = rng.normal(62, 9); sex = rng.choice(["male", "female"]); diam = rng.uniform(3, 30)
            spic = rng.uniform(0, 1)
            logit = 0.18 * (diam - 12) + 2.0 * (spic - 0.5) + 0.03 * (age - 62) + rng.normal(0, 0.6)
            S = float(np.clip(np.round((1 + 4 / (1 + np.exp(-logit))) * 4) / 4, 1, 5))
            if S == 3.0: S = 3.25
            r = diam / 2 / CFG["VOXEL_MM"]
            ang = np.arctan2(yy, xx); rad = r * (1 + 0.35 * spic * np.sin(7 * ang))
            vol = rng.normal(-850, 60, (n, n, n))
            vol += 900 * (np.sqrt(zz ** 2 + yy ** 2 + xx ** 2) < rad)
            cid = f"{pid}_s{p}_n{j}"
            np.save(DATA / "roi" / f"{cid}.npy", np.clip(vol, -1024, 3071).astype(np.int16))
            sl = np.clip((vol[n // 2] + 1350) / 1500, 0, 1)
            sl = np.pad(sl, n // 2, constant_values=0.05)
            np.savez_compressed(DATA / "slice" / f"{cid}.npz", img=(sl * 255).astype(np.uint8),
                                center=np.array([n, n], float), half_px=n / 2, radius_px=r)
            rows.append(dict(patient_id=pid, scan_id=p, nodule_idx=j, case_id=cid, n_readers=4, mal_mean=S,
                             diameter_mm=diam, volume_mm3=4 / 3 * np.pi * (diam / 2) ** 3, surface_mm2=np.pi * diam ** 2,
                             cen_r=256 + rng.normal(0, 60), cen_c=rng.uniform(100, 412), cen_k=rng.uniform(20, 280),
                             pixel_spacing=0.7, slice_thickness=float(rng.choice([1.25, 2.5])), slice_spacing=1.25,
                             contrast_used=bool(rng.random() < 0.2), n_slices=300, n_nodules_in_scan=2,
                             **{f"sem_{k}": float(rng.uniform(1, 5)) for k in ["subtlety", "internalStructure", "calcification",
                                "sphericity", "margin", "lobulation", "texture"]}, sem_spiculation=1 + 4 * spic))
            hdr.append(dict(case_id=cid, sex=sex, age=age if rng.random() > 0.1 else None,
                            manufacturer=rng.choice(["GE MEDICAL SYSTEMS", "SIEMENS", "TOSHIBA"]), kvp=120.0, kernel="STANDARD"))
    c = pd.DataFrame(rows); c["y_diag"] = (c.mal_mean > 3).astype(int); c["y_risk"] = (c.mal_mean - 1) / 4
    return c, pd.DataFrame(hdr)

if CFG["DATA_MODE"] == "synthetic":
    cohort, header_attrs = make_synthetic()
    print(f"synthetic cases: {len(cohort)}, patients: {cohort.patient_id.nunique()}, malignant {cohort.y_diag.mean():.1%}")

# ===== Notebook code cell 16 =====
df = cohort.merge(header_attrs, on="case_id", how="inner")
df = df[[os.path.exists(DATA / "roi" / f"{c}.npy") for c in df.case_id]].reset_index(drop=True)

def patient_split(d, seed):
    gss = GroupShuffleSplit(n_splits=1, train_size=CFG["SPLIT"][0], random_state=seed)
    tr, rest = next(gss.split(d, groups=d.patient_id))
    r = d.iloc[rest]
    gss2 = GroupShuffleSplit(n_splits=1, train_size=CFG["SPLIT"][1] / (CFG["SPLIT"][1] + CFG["SPLIT"][2]), random_state=seed)
    va, te = next(gss2.split(r, groups=r.patient_id))
    s = np.array(["train"] * len(d), dtype=object); s[rest[va]] = "val"; s[rest[te]] = "test"
    return s
df["split"] = patient_split(df, CFG["SEED"])
assert not (set(df[df.split == "train"].patient_id) & set(df[df.split == "test"].patient_id))

# derived, non-target clinical/nodule attributes
df["location_side"] = np.where(df.cen_c < 256, "right", "left")        # image left = patient right
df["location_level"] = pd.cut(df.cen_k / df.n_slices.clip(lower=1), [-1, 1 / 3, 2 / 3, 2],
                              labels=["lower", "middle", "upper"]).astype(str)   # pylidc sorts z ascending (feet->head)
df["contrast"] = np.where(df.contrast_used, "used", "not used")

CLIN_NUM = ["age", "diameter_mm", "volume_mm3", "slice_thickness", "kvp", "n_nodules_in_scan"]
CLIN_CAT = ["sex", "manufacturer", "contrast", "location_side", "location_level"]
for c in CLIN_NUM: df[c] = pd.to_numeric(df[c], errors="coerce")
if CFG["INCLUDE_RADIOLOGIST_SEMANTICS"]:
    CLIN_NUM += [c for c in df.columns if c.startswith("sem_")]
# drop attributes that are missing for > 50 % of training cases (not "verified" for most records)
tr_mask = df.split == "train"
CLIN_NUM = [c for c in CLIN_NUM if df.loc[tr_mask, c].notna().mean() >= 0.5]
CLIN_CAT = [c for c in CLIN_CAT if df.loc[tr_mask, c].notna().mean() >= 0.5]
CLIN_ATTRS = CLIN_NUM + CLIN_CAT
print("clinical predictor attributes:", CLIN_ATTRS)
leak = {"mal_mean", "mal_ratings", "y_diag", "y_risk"} & set(CLIN_ATTRS)
assert not leak, f"target leakage: {leak}"

# training-subset-based imputation (median / mode)
IMPUTE = {c: float(df.loc[tr_mask, c].median()) for c in CLIN_NUM}
IMPUTE.update({c: df.loc[tr_mask, c].mode().iloc[0] for c in CLIN_CAT})
for c in CLIN_ATTRS:
    df[c] = df[c].fillna(IMPUTE[c])

# numeric normalisation + one-hot (for the conventional MLP clinical encoder)
NUM_STATS = {c: (float(df.loc[tr_mask, c].mean()), float(df.loc[tr_mask, c].std() + 1e-6)) for c in CLIN_NUM}
CAT_LEVELS = {c: sorted(df.loc[tr_mask, c].astype(str).unique()) for c in CLIN_CAT}

def encode_tabular(d):
    """returns list of per-attribute vectors (one 'token' per attribute) concatenated + attribute slices"""
    cols, slices, i = [], {}, 0
    for c in CLIN_NUM:
        m, s = NUM_STATS[c]; cols.append(((d[c].values - m) / s)[:, None]); slices[c] = (i, i + 1); i += 1
    for c in CLIN_CAT:
        lv = CAT_LEVELS[c]; oh = np.stack([(d[c].astype(str).values == l) for l in lv], 1).astype(float)
        cols.append(oh); slices[c] = (i, i + len(lv)); i += len(lv)
    return np.concatenate(cols, 1).astype(np.float32), slices

TAB, TAB_SLICES = encode_tabular(df)

# Standardised clinical text template for BioMistral-7B
FMT = {
    "age": lambda v: f"Patient age: {v:.0f} years.",
    "sex": lambda v: f"Patient sex: {v}.",
    "diameter_mm": lambda v: f"Nodule diameter: {v:.1f} mm.",
    "volume_mm3": lambda v: f"Nodule volume: {v:.0f} cubic mm.",
    "slice_thickness": lambda v: f"CT slice thickness: {v:.2f} mm.",
    "kvp": lambda v: f"Tube voltage: {v:.0f} kVp.",
    "n_nodules_in_scan": lambda v: f"Number of nodules in this scan: {v:.0f}.",
    "manufacturer": lambda v: f"Scanner manufacturer: {v}.",
    "contrast": lambda v: f"Intravenous contrast: {v}.",
    "location_side": lambda v: f"Nodule located in the {v} lung.",
    "location_level": lambda v: f"Nodule in the {v} third of the scanned range.",
}
def clinical_text(rec, drop=()):
    parts = []
    for c in CLIN_ATTRS:
        if c in drop: continue
        if c in FMT: parts.append(FMT[c](rec[c]))
        else: parts.append(f"{c.replace('sem_', 'radiologist ').replace('_', ' ')} score: {rec[c]:.1f}.")
    return "Lung nodule clinical record. " + " ".join(parts)
df["text"] = [clinical_text(r) for _, r in df.iterrows()]
print("\nexample clinical text:\n ", df.text.iloc[0])

# Table 3A
t3a = pd.DataFrame({s: [int((df.split == s).sum()), 100 * (df.split == s).mean(), int(df[df.split == s].patient_id.nunique()),
                        100 * df[df.split == s].y_diag.mean()] for s in ["train", "val", "test"]},
                   index=["Number of cases", "Percentage (%)", "Patients", "Malignant (%)"])
t3a["Total"] = [len(df), 100.0, df.patient_id.nunique(), 100 * df.y_diag.mean()]
t3a.columns = ["Training", "Validation", "Testing", "Total"]
print("\nTable 3A (this run) — paper: 590 / 126 / 126 / 842 cases\n", t3a.round(2).to_string())
t3a.to_csv(RES / "table3A_cohort.csv"); df.drop(columns=["text"]).to_csv(RES / "cohort_final.csv", index=False)

# ===== Notebook code cell 18 =====
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].hist(df.mal_mean, bins=np.arange(0.875, 5.3, 0.25), color="#4C72B0", edgecolor="white")
ax[0].axvline(3, color="k", ls="--", lw=1); ax[0].set(title="Mean radiologist malignancy rating S", xlabel="S (1–5)", ylabel="Cases")
ax[0].text(3.05, ax[0].get_ylim()[1] * 0.9, "S = 3 excluded", fontsize=8)
ax[1].hist(df.y_risk, bins=20, color="#55A868", edgecolor="white"); ax[1].set(title="Normalised risk R = (S−1)/4", xlabel="R", ylabel="Cases")
ct = pd.crosstab(df.split, df.y_diag).reindex(["train", "val", "test"])
ct.plot.bar(stacked=True, ax=ax[2], color=["#4C72B0", "#C44E52"], rot=0); ax[2].legend(["Benign", "Malignant"])
for i, s in enumerate(ct.index): ax[2].text(i, ct.loc[s].sum() + 3, f"{ct.loc[s].sum()}", ha="center")
ax[2].set(title="Patient-level split (70/15/15)", xlabel="", ylabel="Cases")
plt.tight_layout(); plt.savefig(FIG / "cohort_distribution.png", bbox_inches="tight"); plt.show()

# sample ROIs
samp = df.groupby("y_diag").head(4)
fig, ax = plt.subplots(2, 4, figsize=(12, 6))
for a, (_, r) in zip(ax.ravel(), samp.iterrows()):
    v = np.load(DATA / "roi" / f"{r.case_id}.npy"); n = v.shape[0]
    a.imshow(np.clip((v[n // 2] + 1000) / 1400, 0, 1), cmap="gray"); a.axis("off")
    a.set_title(f"{'Malignant' if r.y_diag else 'Benign'}  S={r.mal_mean:.2f}\n{r.diameter_mm:.1f} mm", fontsize=9)
plt.suptitle(f"Preprocessed {CFG['VOL']}³ ROIs at {CFG['VOXEL_MM']} mm (central axial slice)"); plt.tight_layout()
plt.savefig(FIG / "sample_rois.png", bbox_inches="tight"); plt.show()

# ===== Notebook code cell 20 =====
class LungDS(torch.utils.data.Dataset):
    def __init__(self, d, preload):
        self.d = d.reset_index(drop=True); self.idx = d.index.values
        self.cache = {c: np.load(DATA / "roi" / f"{c}.npy") for c in self.d.case_id} if preload else None
    def __len__(self): return len(self.d)
    def __getitem__(self, i):
        r = self.d.iloc[i]
        v = self.cache[r.case_id] if self.cache is not None else np.load(DATA / "roi" / f"{r.case_id}.npy")
        return dict(ct=torch.from_numpy(v.astype(np.int16)), tab=torch.from_numpy(TAB[self.idx[i]]),
                    y_d=torch.tensor(float(r.y_diag)), y_r=torch.tensor(float(r.y_risk)), row=int(self.idx[i]))

def collate(b):
    return dict(ct=torch.stack([x["ct"] for x in b]), tab=torch.stack([x["tab"] for x in b]),
                y_d=torch.stack([x["y_d"] for x in b]), y_r=torch.stack([x["y_r"] for x in b]),
                row=torch.tensor([x["row"] for x in b]))

def normalize_ct(ct):
    return ((ct.float() - CFG["HU_MIN"]) / (CFG["HU_MAX"] - CFG["HU_MIN"])).clamp(0, 1).unsqueeze(1)

def augment_ct(x):
    """random 3D rotation (about z), scaling, translation, flips, intensity noise — training only"""
    B = x.shape[0]; a = CFG["AUG"]; dev = x.device
    th = torch.empty(B, device=dev).uniform_(-a["rot_deg"], a["rot_deg"]) * math.pi / 180
    sc = torch.empty(B, device=dev).uniform_(*a["scale"])
    sh = torch.empty(B, 3, device=dev).uniform_(-a["shift_vox"], a["shift_vox"]) * 2 / x.shape[-1]
    A = torch.zeros(B, 3, 4, device=dev)
    c, s = torch.cos(th) / sc, torch.sin(th) / sc
    A[:, 0, 0], A[:, 0, 1], A[:, 1, 0], A[:, 1, 1], A[:, 2, 2] = c, -s, s, c, 1 / sc   # (x, y) in-plane, z scale
    A[:, :, 3] = sh
    if a["flip"]:
        fl = (torch.rand(B, 3, device=dev) < 0.5).float() * -2 + 1
        A[:, :, :3] = A[:, :, :3] * fl[:, None, :]
    grid = F.affine_grid(A, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return (x + a["noise_std"] * torch.randn_like(x)).clamp(0, 1)

roi_gb = len(df) * CFG["VOL"] ** 3 * 2 / 1e9
try:
    import psutil; free_gb = psutil.virtual_memory().available / 1e9
except Exception:
    free_gb = 8
PRELOAD = roi_gb < 0.4 * free_gb
print(f"ROI data {roi_gb:.1f} GB, RAM free {free_gb:.1f} GB -> preload={PRELOAD}")
DS = {s: LungDS(df[df.split == s], PRELOAD) for s in ["train", "val", "test"]}

# ===== Notebook code cell 22 =====
class BasicBlock3D(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.c1 = nn.Conv3d(cin, cout, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm3d(cout)
        self.c2 = nn.Conv3d(cout, cout, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm3d(cout)
        self.down = None if stride == 1 and cin == cout else nn.Sequential(nn.Conv3d(cin, cout, 1, stride, bias=False), nn.BatchNorm3d(cout))
    def forward(self, x):
        o = F.relu(self.b1(self.c1(x)), inplace=True); o = self.b2(self.c2(o))
        return F.relu(o + (x if self.down is None else self.down(x)), inplace=True)

class ResNet3D18(nn.Module):
    """3D ResNet-18 (MedicalNet / MONAI layout): 33.2 M parameters"""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(1, 64, 7, 2, 3, bias=False), nn.BatchNorm3d(64), nn.ReLU(inplace=True), nn.MaxPool3d(3, 2, 1))
        cfg, layers, cin = [(64, 1), (128, 2), (256, 2), (512, 2)], [], 64
        for cout, st in cfg:
            layers.append(nn.Sequential(BasicBlock3D(cin, cout, st), BasicBlock3D(cout, cout))); cin = cout
        self.layer1, self.layer2, self.layer3, self.layer4 = layers
        for m in self.modules():
            if isinstance(m, nn.Conv3d): nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
    def forward(self, x):
        x = self.layer3(self.layer2(self.layer1(self.stem(x))))
        self.fmap = self.layer4(x)                    # (B, 512, 4, 4, 4) for VOL=128 — kept for Grad-CAM
        return self.fmap

class TabularTokenizer(nn.Module):
    """conventional clinical encoder: one token per attribute (numeric: x·w+b, categorical: embedding of one-hot) + MLP"""
    def __init__(self, slices, d, p):
        super().__init__()
        self.slices = list(slices.values()); self.names = list(slices)
        self.proj = nn.ModuleList([nn.Linear(b - a, d) for a, b in self.slices])
        self.attr_emb = nn.Parameter(torch.randn(len(self.slices), d) * 0.02)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(p), nn.Linear(2 * d, d))
    def forward(self, tab):
        t = torch.stack([pr(tab[:, a:b]) for pr, (a, b) in zip(self.proj, self.slices)], 1) + self.attr_emb
        return t + self.mlp(t), None                 # (B, k, d), no padding mask

class LLMBackbone:
    """BioMistral-7B loaded once (quantised); LoRA adapters attached fresh for every run; frozen mode memoises features by text"""
    def __init__(self):
        from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
        name, rev = CFG["LLM_NAME"], CFG["LLM_REVISION"]
        kw = {}
        if CFG["LLM_QUANT"] == "4bit":
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        elif CFG["LLM_QUANT"] == "8bit":
            kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        dt = torch.float16 if DEVICE.type == "cuda" else torch.float32
        def load(revision):
            self.tok = AutoTokenizer.from_pretrained(name, revision=revision)
            try:
                return AutoModel.from_pretrained(name, revision=revision, dtype=dt, device_map={"": 0} if DEVICE.type == "cuda" else None, **kw)
            except TypeError:
                return AutoModel.from_pretrained(name, revision=revision, torch_dtype=dt, device_map={"": 0} if DEVICE.type == "cuda" else None, **kw)
        try:
            self.base = load(rev)
        except Exception as e:
            print(f"revision {rev} failed ({e}); loading main"); self.base = load(None)
        if self.tok.pad_token is None: self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "right"
        self.base.eval(); [p.requires_grad_(False) for p in self.base.parameters()]
        self.hidden = self.base.config.hidden_size
        self.model = self.base; self.memo = {}; self.memo_enabled = True
        print(f"loaded {name} | hidden {self.hidden} | quant {CFG['LLM_QUANT']} | mode {CFG['LLM_MODE']}")
    def attach_lora(self):
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        self.detach_lora()
        m = self.base
        if CFG["LLM_QUANT"] in ("4bit", "8bit"):
            m = prepare_model_for_kbit_training(m, use_gradient_checkpointing=True)
        cfg = LoraConfig(r=CFG["LORA_R"], lora_alpha=CFG["LORA_ALPHA"], lora_dropout=CFG["LORA_DROPOUT"],
                         target_modules=list(CFG["LORA_TARGETS"]), bias="none")
        self.model = get_peft_model(m, cfg)
        return [p for p in self.model.parameters() if p.requires_grad]
    def lora_state(self):
        return {n: p.detach().cpu().clone() for n, p in self.model.named_parameters() if "lora_" in n}
    def load_lora_state(self, sd):
        named = dict(self.model.named_parameters())
        for n, v in sd.items(): named[n].data.copy_(v.to(named[n].device, named[n].dtype))
    def detach_lora(self):
        if self.model is not self.base:
            self.base = self.model.unload(); self.model = self.base
            [p.requires_grad_(False) for p in self.base.parameters()]
    def tokenize(self, texts):
        return self.tok(list(texts), return_tensors="pt", padding=True, truncation=True, max_length=CFG["LLM_MAX_TOKENS"])
    def encode(self, texts, train=False):
        """returns hidden states (B, T, hidden) float32 and key padding mask (B, T) True = pad"""
        if CFG["LLM_MODE"] == "frozen":
            miss = [t for t in dict.fromkeys(texts) if t not in self.memo]; tmp = {}
            for i in range(0, len(miss), 16):
                ch = miss[i:i + 16]; b = self.tokenize(ch).to(DEVICE)
                with torch.no_grad():
                    h = self.base(**b).last_hidden_state.float()
                for t, hh, m in zip(ch, h, b["attention_mask"]):
                    (self.memo if self.memo_enabled else tmp)[t] = hh[m.bool()].half().cpu()
            hs = [self.memo[t] if t in self.memo else tmp[t] for t in texts]; T = max(len(h) for h in hs)
            H = torch.zeros(len(hs), T, self.hidden); pad = torch.ones(len(hs), T, dtype=torch.bool)
            for i, h in enumerate(hs): H[i, :len(h)] = h.float(); pad[i, :len(h)] = False
            return H.to(DEVICE), pad.to(DEVICE)
        b = self.tokenize(texts).to(DEVICE)
        self.model.train(train)
        with torch.set_grad_enabled(train and torch.is_grad_enabled()):
            h = self.model(**b).last_hidden_state.float()
        return h, ~b["attention_mask"].bool()

class LLMClinicalEncoder(nn.Module):
    def __init__(self, llm, d, p):
        super().__init__(); self.llm = llm
        self.proj = nn.Sequential(nn.LayerNorm(llm.hidden), nn.Linear(llm.hidden, d), nn.GELU(), nn.Dropout(p))
    def forward(self, texts):
        h, pad = self.llm.encode(texts, train=self.training)
        return self.proj(h), pad

class FusionLayer(nn.Module):
    def __init__(self, d, heads, p):
        super().__init__()
        self.v2c = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.c2v = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.nv, self.nc, self.nv2, self.nc2 = [nn.LayerNorm(d) for _ in range(4)]
        self.fv = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(p), nn.Linear(2 * d, d))
        self.fc = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(p), nn.Linear(2 * d, d))
    def forward(self, hv, hc, cpad):
        zvc, avc = self.v2c(hv, hc, hc, key_padding_mask=cpad, need_weights=True, average_attn_weights=True)  # Eq.13-15
        zcv, acv = self.c2v(hc, hv, hv, need_weights=True, average_attn_weights=True)                         # Eq.16-17
        hv2 = self.nv(hv + zvc); hc2 = self.nc(hc + zcv)
        return self.nv2(hv2 + self.fv(hv2)), self.nc2(hc2 + self.fc(hc2)), zvc, zcv, avc, acv

def masked_mean(x, pad=None):
    if pad is None: return x.mean(1)
    keep = (~pad).float().unsqueeze(-1); return (x * keep).sum(1) / keep.sum(1).clamp(min=1)

class MultimodalNet(nn.Module):
    def __init__(self, arch, llm=None):
        super().__init__()
        d, p = CFG["D"], CFG["DROPOUT"]; self.arch = arch
        if arch["ct"]:
            self.ct_enc = ResNet3D18(); self.Wv = nn.Linear(512, d)                       # Eq. 10
            n_tok = max(1, CFG["VOL"] // 32) ** 3; self.pos_v = nn.Parameter(torch.randn(1, n_tok, d) * 0.02)
        if arch["clin"]:
            self.clin_enc = LLMClinicalEncoder(llm, d, p) if arch["llm"] else TabularTokenizer(TAB_SLICES, d, p)
            self.Wc = nn.Linear(d, d)                                                      # Eq. 11
        if arch["fusion"] == "xattn":
            self.fusion = nn.ModuleList([FusionLayer(d, CFG["HEADS"], p) for _ in range(CFG["FUSION_LAYERS"])])
            n_in = 4 * d
        elif arch["fusion"] == "concat":
            n_in = 2 * d
        else:
            n_in = d
        self.Wf = nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Dropout(p))            # Eq. 18
        self.head_d = nn.Linear(d, 1)                                                      # Eq. 19
        self.head_r = nn.Linear(d, 1) if arch["risk"] else None                            # Eq. 21
    def forward(self, ct=None, tab=None, texts=None, return_attn=False):
        hv = hc = cpad = None
        if self.arch["ct"]:
            fm = self.ct_enc(ct); hv = self.Wv(fm.flatten(2).transpose(1, 2)) + self.pos_v
        if self.arch["clin"]:
            hc, cpad = self.clin_enc(texts) if self.arch["llm"] else self.clin_enc(tab)
            hc = self.Wc(hc)
        attn = None
        if self.arch["fusion"] == "xattn":
            for layer in self.fusion:
                hv, hc, zvc, zcv, avc, acv = layer(hv, hc, cpad)
            ff = torch.cat([hv.mean(1), zvc.mean(1), masked_mean(hc, cpad), masked_mean(zcv, cpad)], -1)
            attn = dict(v2c=avc, c2v=acv, cpad=cpad)
        elif self.arch["fusion"] == "concat":
            ff = torch.cat([hv.mean(1), masked_mean(hc, cpad)], -1)
        else:
            ff = hv.mean(1) if hv is not None else masked_mean(hc, cpad)
        ff = self.Wf(ff)
        logit = self.head_d(ff).squeeze(-1)
        risk = torch.sigmoid(self.head_r(ff).squeeze(-1)) if self.head_r is not None else None
        return (logit, risk, attn) if return_attn else (logit, risk)

def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"3D ResNet-18 parameters: {sum(p.numel() for p in ResNet3D18().parameters())/1e6:.1f} M (paper CT-only: 33.2 M)")

# ===== Notebook code cell 24 =====
LLM = None
def get_llm():
    global LLM
    if LLM is None: LLM = LLMBackbone()
    return LLM

def batch_inputs(b, model, train):
    ct = None
    if model.arch["ct"]:
        ct = normalize_ct(b["ct"].to(DEVICE, non_blocking=True))
        if train: ct = augment_ct(ct)
    texts = list(df.text.values[b["row"].numpy()]) if model.arch["llm"] else None
    return ct, b["tab"].to(DEVICE), texts

def l2_reg(model):
    return sum((p.float() ** 2).sum() for n, p in model.named_parameters()
               if p.requires_grad and p.ndim > 1 and "llm" not in n and "lora" not in n)

def compute_loss(model, logit, risk, b):
    y_d, y_r = b["y_d"].to(DEVICE), b["y_r"].to(DEVICE)
    L = CFG["W_DIAG"] * F.binary_cross_entropy_with_logits(logit.float(), y_d)            # Eq. 23
    if risk is not None: L = L + CFG["LAMBDA"] * F.mse_loss(risk.float(), y_r)             # Eq. 24-25
    return L

@torch.no_grad()
def predict(model, ds, bs=None):
    model.eval(); P, R, Y, YR, rows = [], [], [], [], []
    dl = torch.utils.data.DataLoader(ds, batch_size=bs or CFG["BATCH"], shuffle=False, collate_fn=collate, num_workers=2)
    loss, n = 0.0, 0
    for b in dl:
        ct, tab, texts = batch_inputs(b, model, False)
        with torch.autocast("cuda", dtype=torch.float16, enabled=CFG["AMP"]):
            logit, risk = model(ct, tab, texts)
        loss += compute_loss(model, logit, risk, b).item() * len(logit); n += len(logit)
        P.append(torch.sigmoid(logit.float()).cpu()); Y.append(b["y_d"]); YR.append(b["y_r"]); rows.append(b["row"])
        R.append(risk.float().cpu() if risk is not None else torch.full_like(b["y_r"], float("nan")))
    cat = lambda x: torch.cat(x).numpy()
    return dict(p=cat(P), r=cat(R), y=cat(Y), yr=cat(YR), row=cat(rows), loss=loss / max(n, 1))

def metrics(o):
    yh = (o["p"] >= CFG["THRESH"]).astype(int)
    m = dict(Accuracy=100 * accuracy_score(o["y"], yh), Precision=100 * precision_score(o["y"], yh, zero_division=0),
             Recall=100 * recall_score(o["y"], yh, zero_division=0), F1=100 * f1_score(o["y"], yh, zero_division=0),
             AUC=100 * roc_auc_score(o["y"], o["p"]) if len(np.unique(o["y"])) > 1 else np.nan)
    if not np.isnan(o["r"]).all():
        m.update(MAE=mean_absolute_error(o["yr"], o["r"]), RMSE=math.sqrt(mean_squared_error(o["yr"], o["r"])),
                 R2=r2_score(o["yr"], o["r"]))
    else:
        m.update(MAE=np.nan, RMSE=np.nan, R2=np.nan)
    return m

def train_one(name, run):
    arch = ARCH[name]; seed = CFG["SEED"] + run; seed_everything(seed)
    llm = get_llm() if arch["llm"] else None
    lora_params = llm.attach_lora() if (llm and CFG["LLM_MODE"] == "lora") else []
    model = MultimodalNet(arch, llm).to(DEVICE)
    lora_ids = {id(p) for p in lora_params}
    main_params = [p for p in model.parameters() if p.requires_grad and id(p) not in lora_ids]
    groups = [dict(params=main_params, lr=CFG["LR"])] + ([dict(params=lora_params, lr=CFG["LLM_LR"])] if lora_params else [])
    opt = torch.optim.AdamW(groups, weight_decay=CFG["WD"])   # decoupled L2 (wd = 1e-4 = beta)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG["EPOCHS"])
    scaler = torch.amp.GradScaler("cuda", enabled=CFG["AMP"])
    g = torch.Generator(); g.manual_seed(seed)
    dl = torch.utils.data.DataLoader(DS["train"], batch_size=CFG["BATCH"], shuffle=True, collate_fn=collate,
                                     num_workers=2, drop_last=True, generator=g, pin_memory=DEVICE.type == "cuda")
    n_train = count_trainable(model) + sum(p.numel() for p in lora_params)
    if DEVICE.type == "cuda": torch.cuda.reset_peak_memory_stats()
    best, best_state, best_lora, bad, hist, ep_times = -1e9, None, None, 0, [], []
    for ep in range(CFG["EPOCHS"]):
        model.train(); t0 = time.time(); tl, nb = 0.0, 0
        for b in dl:
            ct, tab, texts = batch_inputs(b, model, True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=CFG["AMP"]):
                logit, risk = model(ct, tab, texts)
            loss = compute_loss(model, logit, risk, b)                                      # Eq. 23-24
            if CFG["L2_IN_LOSS"]: loss = loss + CFG["BETA"] * l2_reg(model)                 # Eq. 25 (literal)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(main_params + lora_params, 5.0)
            scaler.step(opt); scaler.update(); tl += loss.item(); nb += 1
        sched.step()
        if DEVICE.type == "cuda": torch.cuda.synchronize()
        ep_times.append(time.time() - t0)
        vo = predict(model, DS["val"]); vm = metrics(vo)
        hist.append(dict(epoch=ep + 1, train_loss=tl / max(nb, 1), val_loss=vo["loss"], val_auc=vm["AUC"], val_mae=vm["MAE"]))
        if CFG["EARLY_STOP_ON"] == "val_loss":
            score = -vo["loss"]
        else:
            score = (vm["AUC"] / 100 if not np.isnan(vm["AUC"]) else 0) - (vm["MAE"] if not np.isnan(vm["MAE"]) else 0)
        if score > best + 1e-4:
            best, bad = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_lora = llm.lora_state() if lora_params else None
        else:
            bad += 1
        print(f"  [{name} run{run+1}] ep {ep+1:02d} train {tl/max(nb,1):.4f} | val loss {vo['loss']:.4f} AUC {vm['AUC']:.2f} "
              f"MAE {vm['MAE']:.3f} | {ep_times[-1]:.1f}s", flush=True)
        if bad >= CFG["PATIENCE"] and ep + 1 >= CFG["MIN_EPOCHS"]:
            print(f"  early stop at epoch {ep+1}"); break
    if best_state is not None: model.load_state_dict(best_state)
    if best_lora is not None: llm.load_lora_state(best_lora)
    peak = torch.cuda.max_memory_allocated() / 1e9 if DEVICE.type == "cuda" else np.nan
    # inference time per sample (batch 1)
    model.eval(); sub = torch.utils.data.Subset(DS["test"], range(min(20, len(DS["test"]))))
    t0 = time.time(); predict(model, sub, bs=1)
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    inf = (time.time() - t0) / len(sub)
    to = predict(model, DS["test"]); tm = metrics(to)
    info = dict(trainable_M=n_train / 1e6, epoch_min=np.mean(ep_times) / 60, infer_s=inf, gpu_gb=peak, epochs=len(hist))
    model.lora_sd = best_lora
    return model, tm, to, hist, info

# ===== Notebook code cell 26 =====
if DEVICE.type != "cuda" and CFG["DATA_MODE"] == "lidc":
    raise RuntimeError("A GPU runtime is required: Runtime > Change runtime type > GPU, then Runtime > Run all. "
                       "Preprocessed scans are kept on Google Drive and are not downloaded again.")

RUNS_FILE = RES / "runs.json"
RUNS = json.load(open(RUNS_FILE)) if RUNS_FILE.exists() else {}
KEEP_MODELS = {"Proposed framework", "Attention multimodal"}       # kept in memory (run 1) for XAI
MODELS = {}

for name in CFG["CONFIGS"]:
    for run in range(CFG["N_RUNS"]):
        key = f"{name}|{run}"
        ckpt = RES / f"model_{name.replace(' ', '_').replace('+', 'plus')}_run{run}.pt"
        if key in RUNS and not (run == 0 and name in KEEP_MODELS and not ckpt.exists()):
            continue
        print(f"\n=== {name} — run {run+1}/{CFG['N_RUNS']} (seed {CFG['SEED']+run}) ===")
        model, tm, to, hist, info = train_one(name, run)
        RUNS[key] = dict(metrics=tm, info=info, hist=hist,
                         pred=dict(case_id=list(df.case_id.values[to["row"]]), p=to["p"].tolist(), r=to["r"].tolist(),
                                   y=to["y"].tolist(), yr=to["yr"].tolist()))
        json.dump(RUNS, open(RUNS_FILE, "w"))
        print("  TEST:", {k: round(v, 4) for k, v in tm.items()})
        if run == 0 and name in KEEP_MODELS:
            torch.save({"model": model.state_dict(), "lora": model.lora_sd}, ckpt)
        if ARCH[name]["llm"] and CFG["LLM_MODE"] == "lora":
            LLM.detach_lora()
        del model; gc.collect(); torch.cuda.empty_cache() if DEVICE.type == "cuda" else None

# ===== Notebook code cell 28 =====
MET = ["Accuracy", "Precision", "Recall", "F1", "AUC", "MAE", "RMSE", "R2"]
def summarize(names):
    out = {}
    for n in names:
        ms = [RUNS[k]["metrics"] for k in RUNS if k.split("|")[0] == n]
        if not ms: continue
        d = pd.DataFrame(ms); out[n] = {**{m: d[m].mean() for m in MET}, **{m + "_sd": d[m].std(ddof=1) if len(d) > 1 else 0 for m in MET},
                                        "n_runs": len(d)}
    return pd.DataFrame(out).T

T8 = summarize(PAPER_T8.index)
def pm(df_, m, dec):
    return df_[m].map(lambda v: f"{v:.{dec}f}") + " ± " + df_[m + "_sd"].map(lambda v: f"{v:.{dec}f}")
def fmt_table(df_, mets):
    return pd.DataFrame({m: pm(df_, m, 3 if m in ("MAE", "RMSE", "R2") else 2) for m in mets if m in df_})

ours8 = fmt_table(T8, MET); paper8 = fmt_table(PAPER_T8, MET)
cmp8 = pd.concat({"This reimplementation": ours8, "Paper (Table 8)": paper8.loc[ours8.index]}, axis=1).swaplevel(axis=1)
cmp8 = cmp8[[c for m in MET for c in [(m, "This reimplementation"), (m, "Paper (Table 8)")]]]
try: display(cmp8)
except NameError: print(cmp8.to_string())
T8.to_csv(RES / "table8_reproduced.csv"); cmp8.to_csv(RES / "table8_vs_paper.csv")

# ===== Notebook code cell 30 =====
names8 = [n for n in PAPER_T8.index if n in T8.index]
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for ax, m in zip(axes.ravel(), MET):
    x = np.arange(len(names8)); w = 0.38
    ax.bar(x - w / 2, T8.loc[names8, m], w, yerr=T8.loc[names8, m + "_sd"], capsize=3,
           color=[MODEL_COLORS[n] for n in names8], edgecolor="k", lw=0.5, label="This reimplementation")
    ax.bar(x + w / 2, PAPER_T8.loc[names8, m], w, yerr=PAPER_T8.loc[names8, m + "_sd"], capsize=3,
           color="lightgray", edgecolor="k", lw=0.5, hatch="//", label="Paper")
    ax.set_xticks(x); ax.set_xticklabels([n.replace(" multimodal", "\nmultimodal").replace(" framework", "\nframework") for n in names8],
                                         rotation=45, ha="right", fontsize=8)
    lo = np.nanmin(np.r_[T8.loc[names8, m].values, PAPER_T8.loc[names8, m].values])
    hi = np.nanmax(np.r_[T8.loc[names8, m].values, PAPER_T8.loc[names8, m].values])
    if m in ("Accuracy", "Precision", "Recall", "F1", "AUC"): ax.set_ylim(max(0, lo - 10), min(100, hi + 4))
    ax.set_title(m + (" (%) ↑" if m not in ("MAE", "RMSE", "R2") else (" ↓" if m != "R2" else " ↑")))
h_, l_ = axes[0, 0].get_legend_handles_labels(); fig.legend(h_[:2], ["This reimplementation", "Paper"], loc="upper right")
plt.suptitle("Table 8 — diagnostic & risk-prediction performance: reimplementation (coloured) vs paper (grey)", fontsize=12)
plt.tight_layout(); plt.savefig(FIG / "table8_comparison_bars.png", bbox_inches="tight"); plt.show()

# radar-style summary of classification metrics for our models
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
for n in names8:
    ax[0].plot(["Accuracy", "Precision", "Recall", "F1", "AUC"], T8.loc[n, ["Accuracy", "Precision", "Recall", "F1", "AUC"]],
               "o-", color=MODEL_COLORS[n], label=n)
ax[0].set(title="Classification metrics (%) — this reimplementation", ylabel="%"); ax[0].legend(fontsize=8)
for n in names8:
    ax[1].plot(["MAE", "RMSE", "1−R²"], [T8.loc[n, "MAE"], T8.loc[n, "RMSE"], 1 - T8.loc[n, "R2"]], "o-", color=MODEL_COLORS[n], label=n)
ax[1].set(title="Risk-estimation errors (lower is better)"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "table8_metric_profiles.png", bbox_inches="tight"); plt.show()

# ===== Notebook code cell 32 =====
def run_pred(name, run=0):
    p = RUNS[f"{name}|{run}"]["pred"]; return {k: np.array(v) for k, v in p.items() if k != "case_id"}

fig, ax = plt.subplots(1, 3, figsize=(17, 5))
for n in names8:
    o = run_pred(n); fpr, tpr, _ = roc_curve(o["y"], o["p"])
    ax[0].plot(fpr, tpr, color=MODEL_COLORS[n], lw=2 if n == "Proposed framework" else 1.3,
               label=f"{n} (AUC {100*roc_auc_score(o['y'], o['p']):.2f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=0.8); ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test set, run 1)")
ax[0].legend(fontsize=8, loc="lower right")
o = run_pred("Proposed framework") if "Proposed framework|0" in RUNS else run_pred(names8[-1])
cm = confusion_matrix(o["y"], (o["p"] >= CFG["THRESH"]).astype(int))
ax[1].imshow(cm, cmap="Blues"); ax[1].grid(False)
for (i, j), v in np.ndenumerate(cm): ax[1].text(j, i, f"{v}\n({100*v/cm.sum():.1f}%)", ha="center", va="center",
                                                color="white" if v > cm.max() / 2 else "black", fontsize=11)
ax[1].set_xticks([0, 1]); ax[1].set_yticks([0, 1]); ax[1].set_xticklabels(["Benign", "Malignant"]); ax[1].set_yticklabels(["Benign", "Malignant"])
ax[1].set(xlabel="Predicted", ylabel="Radiologist label", title="Confusion matrix — proposed framework")
ax[2].scatter(o["yr"], o["r"], c=o["y"], cmap="coolwarm", s=22, edgecolor="k", lw=0.3)
ax[2].plot([0, 1], [0, 1], "k--", lw=0.8)
ax[2].set(xlabel="Normalised mean radiologist rating R", ylabel="Predicted risk", title=
          f"Risk estimation — proposed (MAE {mean_absolute_error(o['yr'], o['r']):.3f}, R² {r2_score(o['yr'], o['r']):.3f})")
plt.tight_layout(); plt.savefig(FIG / "roc_confusion_regression.png", bbox_inches="tight"); plt.show()

fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
for n in names8:
    h = pd.DataFrame(RUNS[f"{n}|0"]["hist"])
    ax[0].plot(h.epoch, h.train_loss, color=MODEL_COLORS[n], label=n); ax[1].plot(h.epoch, h.val_loss, color=MODEL_COLORS[n])
    ax[2].plot(h.epoch, h.val_auc, color=MODEL_COLORS[n])
ax[0].set(title="Training loss (Eq. 25)", xlabel="Epoch"); ax[1].set(title="Validation loss", xlabel="Epoch")
ax[2].set(title="Validation AUC (%)", xlabel="Epoch"); ax[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIG / "training_curves.png", bbox_inches="tight"); plt.show()

# ===== Notebook code cell 34 =====
rows10 = {}
for a, (desc, cfg_name) in ABLATION.items():
    ms = [RUNS[k]["metrics"] for k in RUNS if k.split("|")[0] == cfg_name]
    if ms: d = pd.DataFrame(ms); rows10[a] = {"Modification": desc, **{m: d[m].mean() for m in MET}, **{m + "_sd": d[m].std(ddof=1) if len(d) > 1 else 0 for m in MET}}
T10 = pd.DataFrame(rows10).T
for m in MET: T10[m] = T10[m].astype(float); T10[m + "_sd"] = T10[m + "_sd"].astype(float)
if "A5" in T10.index: T10.loc["A5", ["MAE", "RMSE", "R2"]] = np.nan
M10 = ["Accuracy", "F1", "AUC", "MAE", "RMSE"]
ours10 = fmt_table(T10, M10).replace("nan ± nan", "—"); paper10 = fmt_table(PAPER_T10, M10).replace("nan ± nan", "—")
cmp10 = pd.concat({"Ours": ours10, "Paper": paper10.loc[ours10.index]}, axis=1).swaplevel(axis=1)
cmp10 = cmp10[[c for m in M10 for c in [(m, "Ours"), (m, "Paper")]]]
cmp10.insert(0, ("", "Modification"), T10["Modification"])
print(cmp10.to_string()); T10.to_csv(RES / "table10_ablation_reproduced.csv"); cmp10.to_csv(RES / "table10_vs_paper.csv")

fig, axes = plt.subplots(1, 5, figsize=(20, 4))
idx = list(T10.index)
for ax, m in zip(axes, M10):
    x = np.arange(len(idx)); w = 0.38
    ax.bar(x - w / 2, T10[m], w, yerr=T10[m + "_sd"], capsize=3, color=["#C44E52" if i == "A6" else "#4C72B0" for i in idx],
           edgecolor="k", lw=0.5, label="Ours")
    ax.bar(x + w / 2, PAPER_T10.loc[idx, m], w, yerr=PAPER_T10.loc[idx, m + "_sd"], capsize=3, color="lightgray",
           edgecolor="k", lw=0.5, hatch="//", label="Paper")
    ax.set_xticks(x); ax.set_xticklabels(idx); ax.set_title(m + (" (%)" if m in ("Accuracy", "F1", "AUC") else ""))
    if m in ("Accuracy", "F1", "AUC"):
        lo = np.nanmin(np.r_[T10[m].values, PAPER_T10.loc[idx, m].values]); ax.set_ylim(max(0, lo - 8), 100)
axes[0].legend(fontsize=8)
plt.suptitle("Table 10 — ablation A1–A6 (A1 CT removed, A2 clinical removed, A3 MLP instead of LLM, A4 concat instead of attention, A5 no risk head, A6 full)")
plt.tight_layout(); plt.savefig(FIG / "table10_ablation_bars.png", bbox_inches="tight"); plt.show()

# component contribution (paper's three questions)
def mF1(n): return T8.loc[n, "F1"] if n in T8.index else np.nan
q = pd.DataFrame({
    "Comparison": ["Multimodal vs best single modality", "LLM vs conventional clinical encoder (A6 − A3)",
                   "Cross-modal attention vs concatenation (A6 − A4)"],
    "ΔF1 ours": [mF1("CT + Clinical") - max(mF1("CT-only"), mF1("Clinical-only")),
                 mF1("Proposed framework") - mF1("Attention multimodal"), mF1("Proposed framework") - mF1("CT + LLM")],
    "ΔF1 paper": [91.47 - 89.38, 95.13 - 94.30, 95.13 - 93.20]})
print(q.round(2).to_string(index=False)); q.to_csv(RES / "component_contributions.csv", index=False)

# ===== Notebook code cell 36 =====
stab = pd.DataFrame([{"Model": k.split("|")[0], "Run": int(k.split("|")[1]) + 1, **v["metrics"]} for k, v in RUNS.items()])
stab.to_csv(RES / "per_run_metrics.csv", index=False)
fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
order = [n for n in CFG["CONFIGS"] if n in stab.Model.unique()]
for ax, m in zip(axes, ["F1", "AUC", "MAE", "RMSE"]):
    data = [stab[stab.Model == n][m].dropna().values for n in order]
    bp = ax.boxplot(data, patch_artist=True, widths=0.6)
    for patch, n in zip(bp["boxes"], order): patch.set_facecolor(MODEL_COLORS[n]); patch.set_alpha(0.7)
    for i, dd in enumerate(data): ax.scatter(np.full(len(dd), i + 1) + np.random.uniform(-0.1, 0.1, len(dd)), dd, s=12, c="k", zorder=3)
    ax.set_xticks(range(1, len(order) + 1)); ax.set_xticklabels(order, rotation=45, ha="right", fontsize=8); ax.set_title(f"{m} across runs")
plt.suptitle("Run-to-run stability (μ ± σ over repeated runs, Eq. 36)"); plt.tight_layout()
plt.savefig(FIG / "run_stability_boxplots.png", bbox_inches="tight"); plt.show()

# ===== Notebook code cell 38 =====
T12 = pd.DataFrame({n: {"Trainable params (M)": np.mean([RUNS[k]["info"]["trainable_M"] for k in RUNS if k.split("|")[0] == n]),
                        "Train time/epoch (min)": np.mean([RUNS[k]["info"]["epoch_min"] for k in RUNS if k.split("|")[0] == n]),
                        "Inference time/sample (s)": np.mean([RUNS[k]["info"]["infer_s"] for k in RUNS if k.split("|")[0] == n]),
                        "GPU memory (GB)": np.mean([RUNS[k]["info"]["gpu_gb"] for k in RUNS if k.split("|")[0] == n]),
                        "Epochs run (mean)": np.mean([RUNS[k]["info"]["epochs"] for k in RUNS if k.split("|")[0] == n])}
                    for n in CFG["CONFIGS"] if any(k.split("|")[0] == n for k in RUNS)}).T
T12.to_csv(RES / "table12_complexity_reproduced.csv")
cmp12 = pd.concat({"Ours": T12[PAPER_T12.columns], "Paper": PAPER_T12}, axis=1).swaplevel(axis=1)
cmp12 = cmp12[[c for m in PAPER_T12.columns for c in [(m, "Ours"), (m, "Paper")]]]
print(f"GPU: {torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else 'CPU'} (paper: RTX 4090) | LLM mode: {CFG['LLM_MODE']}")
print(cmp12.round(3).to_string())
fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
for ax, c in zip(axes, PAPER_T12.columns):
    n_ = [n for n in T12.index]; ax.barh(n_, T12[c], color=[MODEL_COLORS[n] for n in n_]); ax.set_title(c); ax.invert_yaxis()
plt.tight_layout(); plt.savefig(FIG / "table12_complexity.png", bbox_inches="tight"); plt.show()

# ===== Notebook code cell 40 =====
def load_xai_model(name):
    ckpt = RES / f"model_{name.replace(' ', '_').replace('+', 'plus')}_run0.pt"
    arch = ARCH[name]; llm = get_llm() if arch["llm"] else None
    sd = torch.load(ckpt, map_location=DEVICE)
    if llm is not None and CFG["LLM_MODE"] == "lora":
        llm.attach_lora(); llm.load_lora_state(sd["lora"])
    if llm is not None: llm.memo_enabled = False          # do not cache the many SHAP coalition texts
    m = MultimodalNet(arch, llm).to(DEVICE); m.load_state_dict(sd["model"]); m.eval()
    return m

XNAME = "Proposed framework" if (RES / "model_Proposed_framework_run0.pt").exists() else "Attention multimodal"
xmodel = load_xai_model(XNAME)
print("XAI model:", XNAME)

def gradcam3d(model, i):
    r = df.iloc[i]; ct = normalize_ct(torch.from_numpy(np.load(DATA / "roi" / f"{r.case_id}.npy")).unsqueeze(0).to(DEVICE))
    tab = torch.from_numpy(TAB[i:i + 1]).to(DEVICE); texts = [r.text] if model.arch["llm"] else None
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        fm_store = {}
        def hook(m, inp, out):
            out.retain_grad(); fm_store["a"] = out
        h = model.ct_enc.layer4.register_forward_hook(hook)
        logit, risk, attn = model(ct, tab, texts, return_attn=True)
        logit.sum().backward(); h.remove()
    A = fm_store["a"]; w = A.grad.mean(dim=(2, 3, 4), keepdim=True)
    cam = F.relu((w * A).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=ct.shape[-3:], mode="trilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return ct[0, 0].detach().cpu().numpy(), cam.detach().cpu().numpy(), torch.sigmoid(logit).item(), \
           (risk.item() if risk is not None else np.nan), attn

@torch.no_grad()
def predict_variants(model, i, drop_sets):
    """diagnosis prob & risk for case i with given attribute subsets removed (CT fixed)"""
    r = df.iloc[i]; ct = normalize_ct(torch.from_numpy(np.load(DATA / "roi" / f"{r.case_id}.npy")).unsqueeze(0).to(DEVICE))
    P, R = [], []
    for s in range(0, len(drop_sets), 16):
        ds_ = drop_sets[s:s + 16]; B = len(ds_)
        texts, tabs = None, None
        if model.arch["llm"]:
            texts = [clinical_text(r, drop=set(d)) for d in ds_]
        else:
            t = np.repeat(TAB[i:i + 1], B, 0).copy()
            for b, d in enumerate(ds_):
                for c in d:
                    a0, a1 = TAB_SLICES[c]
                    t[b, a0:a1] = 0.0 if c in CLIN_NUM else [(lv == str(IMPUTE[c])) for lv in CAT_LEVELS[c]]
            tabs = torch.from_numpy(t).to(DEVICE)
        with torch.autocast("cuda", dtype=torch.float16, enabled=CFG["AMP"]):
            lg, rk = model(ct.expand(B, -1, -1, -1, -1) if model.arch["ct"] else None, tabs, texts)
        P += torch.sigmoid(lg.float()).cpu().tolist(); R += (rk.float().cpu().tolist() if rk is not None else [np.nan] * B)
    return np.array(P), np.array(R)

def shapley(model, i, seed=0):
    k = len(CLIN_ATTRS); attrs = CLIN_ATTRS
    if k <= CFG["SHAP_MAX_EXACT"]:
        subsets = list(itertools.chain.from_iterable(itertools.combinations(range(k), s) for s in range(k + 1)))
        drops = [[attrs[j] for j in range(k) if j not in S] for S in subsets]          # coalition S present
        P, R = predict_variants(model, i, drops); val = {S: (p, r) for S, p, r in zip(subsets, P, R)}
        phi = np.zeros((k, 2))
        for j in range(k):
            for S in subsets:
                if j in S: continue
                Sj = tuple(sorted(S + (j,))); wgt = math.factorial(len(S)) * math.factorial(k - len(S) - 1) / math.factorial(k)
                phi[j] += wgt * (np.array(val[Sj]) - np.array(val[S]))
        return phi
    rng = np.random.default_rng(seed); phi = np.zeros((k, 2))
    for _ in range(CFG["SHAP_PERMUTATIONS"]):
        perm = rng.permutation(k); drops = [[attrs[j] for j in perm[t:]] for t in range(k + 1)]
        P, R = predict_variants(model, i, drops)
        for t, j in enumerate(perm): phi[j] += [P[t + 1] - P[t], R[t + 1] - R[t]]
    return phi / CFG["SHAP_PERMUTATIONS"]

PRETTY = {"age": "Age", "sex": "Sex", "diameter_mm": "Nodule size", "volume_mm3": "Nodule volume", "slice_thickness": "Slice thickness",
          "kvp": "Tube voltage", "n_nodules_in_scan": "No. of nodules", "manufacturer": "Scanner", "contrast": "Contrast",
          "location_side": "Lung side", "location_level": "Nodule level"}
pretty = lambda c: PRETTY.get(c, c.replace("sem_", "").capitalize())

# ===== Notebook code cell 42 =====
test_idx = np.where(df.split == "test")[0]
o = run_pred(XNAME); case2p = dict(zip(RUNS[f"{XNAME}|0"]["pred"]["case_id"], o["p"]))
cands = [i for i in test_idx if df.y_diag.iloc[i] == 1 and case2p.get(df.case_id.iloc[i], 0) >= 0.5]
ci = max(cands, key=lambda i: df.diameter_mm.iloc[i] if df.diameter_mm.iloc[i] < 25 else 0) if cands else test_idx[0]
ctv, cam, pd_, pr_, attn = gradcam3d(xmodel, ci)
phi = shapley(xmodel, ci)
r = df.iloc[ci]; sl = np.load(DATA / "slice" / f"{r.case_id}.npz")

def fig3(ci, ctv, cam, pd_, pr_, phi, fname):
    r = df.iloc[ci]; sl = np.load(DATA / "slice" / f"{r.case_id}.npz")
    img, (cr, cc), half, rad = sl["img"], sl["center"], float(sl["half_px"]), float(sl["radius_px"])
    n = ctv.shape[0]; zc = n // 2
    # paste ROI-level CAM (central axial plane) into full-slice pixel coordinates
    cam_full = np.zeros(img.shape, np.float32)
    rr = np.arange(img.shape[0]); cc_ = np.arange(img.shape[1])
    ri = (rr - (cr - half)) / (2 * half) * (n - 1); cj = (cc_ - (cc - half)) / (2 * half) * (n - 1)
    RI, CJ = np.meshgrid(ri, cj, indexing="ij"); inside = (RI >= 0) & (RI <= n - 1) & (CJ >= 0) & (CJ <= n - 1)
    cam_full[inside] = map_coordinates(cam[zc], [RI[inside], CJ[inside]], order=1)
    fig = plt.figure(figsize=(15, 10.5))
    gs = fig.add_gridspec(2, 2, hspace=0.25, wspace=0.12)
    a = fig.add_subplot(gs[0, 0]); a.imshow(img, cmap="gray"); a.axis("off")
    a.add_patch(Circle((cc, cr), max(rad * 1.8, 12), fill=False, ec="red", lw=2.5, ls="--"))
    H_, W_ = img.shape
    txy = lambda x, y: (float(np.clip(x + 0.18 * W_ if x < 0.6 * W_ else x - 0.45 * W_, 0.03 * W_, 0.6 * W_)), float(max(y - 0.25 * H_, 0.06 * H_)))
    a.annotate("Detected Nodule", xy=(cc + rad * 1.3, cr - rad * 1.3), xytext=txy(cc, cr), color="k", fontsize=11,
               fontweight="bold", bbox=dict(boxstyle="round", fc="white", ec="red"), arrowprops=dict(color="red", lw=2.5, arrowstyle="->"))
    a.set_title("(a) Original CT Slice (Lung Nodule)", fontsize=13, fontweight="bold", color="white",
                bbox=dict(boxstyle="round", fc="#1f4e9c", ec="none"), pad=10)
    b = fig.add_subplot(gs[0, 1]); b.imshow(img, cmap="gray"); hm = b.imshow(cam_full, cmap="jet", alpha=0.45, vmin=0, vmax=1); b.axis("off")
    pk = np.unravel_index(np.argmax(cam_full), cam_full.shape) if cam_full.max() > 0.05 else (int(cr), int(cc))
    b.add_patch(Circle((pk[1], pk[0]), max(rad * 1.8, 14), fill=False, ec="red", lw=2.5, ls="--"))
    b.annotate("High Attribution\nRegion", xy=(pk[1], pk[0] - rad), xytext=txy(pk[1], pk[0]), fontsize=11,
               fontweight="bold", bbox=dict(boxstyle="round", fc="white", ec="red"), arrowprops=dict(color="red", lw=2.5, arrowstyle="->"))
    cb = plt.colorbar(hm, ax=b, fraction=0.046, pad=0.02, ticks=[0, 1]); cb.ax.set_yticklabels(["Low\nImportance", "High\nImportance"])
    b.set_title("(b) CT Attribution Map (Grad-CAM)", fontsize=13, fontweight="bold", color="white",
                bbox=dict(boxstyle="round", fc="#2e7d32", ec="none"), pad=10)
    c = fig.add_subplot(gs[1, 0]); top = np.argsort(-np.abs(phi[:, 0]))[:5]; vals = phi[top, 0]
    cols = ["#f25b6e", "#f5b041", "#3498db", "#58d68d", "#a569bd"]
    c.barh([pretty(CLIN_ATTRS[j]) for j in top][::-1], np.abs(vals)[::-1], color=cols[:len(top)][::-1])
    for y_, (v, s_) in enumerate(zip(np.abs(vals)[::-1], np.sign(vals)[::-1])):
        c.text(v, y_, f" {'+' if s_ >= 0 else '−'}{v:.3f}", va="center", fontweight="bold")
    c.set_xlabel("|SHAP value| (effect on malignancy probability; sign shown)", fontweight="bold"); c.grid(axis="y", alpha=0)
    c.set_xlim(0, np.abs(vals).max() * 1.3 + 1e-6)
    c.set_title("(c) Clinical Feature Attribution (SHAP)", fontsize=13, fontweight="bold", color="white",
                bbox=dict(boxstyle="round", fc="#e67e22", ec="none"), pad=10)
    d = fig.add_subplot(gs[1, 1]); d.axis("off")
    lab = "Malignant" if pd_ >= CFG["THRESH"] else "Benign"
    d.text(0.5, 0.80, "Lung Cancer Diagnosis", ha="center", fontsize=15, fontweight="bold")
    d.text(0.5, 0.64, f"{lab}  (p = {pd_:.3f})", ha="center", fontsize=18, fontweight="bold", color="#c0392b" if lab == "Malignant" else "#1e8449",
           bbox=dict(boxstyle="round,pad=0.6", fc="#fdecea", ec="#e6b0aa"))
    d.text(0.5, 0.40, "Risk Prediction", ha="center", fontsize=15, fontweight="bold")
    d.text(0.5, 0.24, f"Continuous Risk Score: {pr_:.2f}", ha="center", fontsize=16, fontweight="bold", color="#1a237e",
           bbox=dict(boxstyle="round,pad=0.6", fc="#e3f2fd", ec="#90caf9"))
    d.text(0.5, 0.06, f"Radiologists: mean rating S = {r.mal_mean:.2f} → R = {r.y_risk:.2f} ({'malignant' if r.y_diag else 'benign'})",
           ha="center", fontsize=11, style="italic")
    d.set_title("(d) Model Output (Multimodal Prediction)", fontsize=13, fontweight="bold", color="white",
                bbox=dict(boxstyle="round", fc="#6a1b9a", ec="none"), pad=10)
    plt.savefig(FIG / fname, bbox_inches="tight"); plt.show()

fig3(ci, ctv, cam, pd_, pr_, phi, "fig3_multimodal_explainability.png")
print(f"case {df.case_id.iloc[ci]} — values in this figure are real model outputs for this test case")

# ===== Notebook code cell 44 =====
gal = [i for i in test_idx if df.y_diag.iloc[i] == 1][:4] + [i for i in test_idx if df.y_diag.iloc[i] == 0][:4]
fig, ax = plt.subplots(2, len(gal), figsize=(2.6 * len(gal), 5.6))
for j, i in enumerate(gal):
    v, c_, p_, rk_, _ = gradcam3d(xmodel, i); zc = v.shape[0] // 2
    ax[0, j].imshow(v[zc], cmap="gray"); ax[1, j].imshow(v[zc], cmap="gray"); ax[1, j].imshow(c_[zc], cmap="jet", alpha=0.45)
    ax[0, j].set_title(f"{'Malig.' if df.y_diag.iloc[i] else 'Benign'} S={df.mal_mean.iloc[i]:.2f}\np={p_:.2f} risk={rk_:.2f}", fontsize=8)
    ax[0, j].axis("off"); ax[1, j].axis("off")
plt.suptitle(f"3D Grad-CAM (central axial plane of the 128³ ROI) — {XNAME}"); plt.tight_layout()
plt.savefig(FIG / "gradcam_gallery.png", bbox_inches="tight"); plt.show()

xs = test_idx[:CFG["N_XAI_CASES"]]
PHI = np.stack([shapley(xmodel, i, seed=k) for k, i in enumerate(xs)])         # (n, k, 2)
glob_ = pd.DataFrame({"attribute": [pretty(c) for c in CLIN_ATTRS],
                      "mean|SHAP| diagnosis": np.abs(PHI[:, :, 0]).mean(0), "mean|SHAP| risk": np.abs(PHI[:, :, 1]).mean(0)}
                     ).sort_values("mean|SHAP| diagnosis", ascending=False)
glob_.to_csv(RES / "shap_global_clinical.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(14, 0.45 * len(CLIN_ATTRS) + 1.5))
for a_, col, colr in zip(ax, ["mean|SHAP| diagnosis", "mean|SHAP| risk"], ["#C44E52", "#4C72B0"]):
    g_ = glob_.sort_values(col); a_.barh(g_.attribute, g_[col], color=colr); a_.set_title(col + f" (n={len(xs)} test cases)")
plt.tight_layout(); plt.savefig(FIG / "shap_global_clinical.png", bbox_inches="tight"); plt.show()

# ===== Notebook code cell 46 =====
if attn is not None:
    A = attn["v2c"][0].detach().float().cpu().numpy()            # (64 visual tokens, n_c clinical tokens)
    cpad = attn["cpad"][0].cpu().numpy() if attn["cpad"] is not None else np.zeros(A.shape[1], bool)
    A = A[:, ~cpad]
    if xmodel.arch["llm"]:
        txt = df.text.iloc[ci]; enc = get_llm().tok(txt, return_offsets_mapping=True, truncation=True, max_length=CFG["LLM_MAX_TOKENS"])
        spans, pos = [], 0
        for c in CLIN_ATTRS:
            s_ = FMT[c](df.iloc[ci][c]) if c in FMT else None
            if s_ is None: continue
            st = txt.find(s_); spans.append((pretty(c), st, st + len(s_)))
        lab_ = []
        for (a0, a1) in enc["offset_mapping"][:A.shape[1]]:
            nm = [s[0] for s in spans if s[1] <= a0 < s[2]]; lab_.append(nm[0] if nm else "(template)")
        agg = pd.DataFrame(A.T, index=lab_).groupby(level=0).sum().T
    else:
        agg = pd.DataFrame(A, columns=[pretty(c) for c in CLIN_ATTRS])
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.5), gridspec_kw=dict(width_ratios=[3, 1.3]))
    im = ax[0].imshow(agg.values.T, aspect="auto", cmap="Purples"); ax[0].grid(False)
    ax[0].set_yticks(range(agg.shape[1])); ax[0].set_yticklabels(agg.columns, fontsize=8)
    ax[0].set(xlabel="Visual token (4×4×4 grid of 3D ResNet layer-4)", title="Visual-to-clinical attention A_v→c"); plt.colorbar(im, ax=ax[0])
    agg.mean(0).sort_values().plot.barh(ax=ax[1], color="#8172B3"); ax[1].set_title("Attention mass per clinical attribute")
    plt.tight_layout(); plt.savefig(FIG / "cross_modal_attention.png", bbox_inches="tight"); plt.show()

# ===== Notebook code cell 48 =====
key = ["Accuracy", "F1", "AUC", "MAE", "RMSE", "R2"]
if "Proposed framework" in T8.index:
    s = pd.DataFrame({"Paper": PAPER_T8.loc["Proposed framework", key], "Ours (mean)": T8.loc["Proposed framework", key],
                      "Ours (SD)": T8.loc["Proposed framework", [k + "_sd" for k in key]].values})
    s["Difference"] = s["Ours (mean)"] - s["Paper"]; print(s.round(3).to_string()); s.to_csv(RES / "summary_proposed_vs_paper.csv")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    cl = ["Accuracy", "F1", "AUC"]; x = np.arange(3)
    ax[0].bar(x - 0.2, s.loc[cl, "Paper"], 0.4, color="lightgray", edgecolor="k", hatch="//", label="Paper")
    ax[0].bar(x + 0.2, s.loc[cl, "Ours (mean)"], 0.4, yerr=s.loc[cl, "Ours (SD)"], color="#D62728", edgecolor="k", capsize=4, label="Ours")
    ax[0].set_xticks(x); ax[0].set_xticklabels(cl); ax[0].set_ylim(max(0, s.loc[cl, ["Paper", "Ours (mean)"]].values.min() - 10), 100)
    ax[0].legend(); ax[0].set_title("Proposed framework: classification (%)")
    rl = ["MAE", "RMSE", "R2"]
    ax[1].bar(x - 0.2, s.loc[rl, "Paper"], 0.4, color="lightgray", edgecolor="k", hatch="//", label="Paper")
    ax[1].bar(x + 0.2, s.loc[rl, "Ours (mean)"], 0.4, yerr=s.loc[rl, "Ours (SD)"], color="#4C72B0", edgecolor="k", capsize=4, label="Ours")
    ax[1].set_xticks(x); ax[1].set_xticklabels(rl); ax[1].legend(); ax[1].set_title("Proposed framework: risk estimation")
    plt.tight_layout(); plt.savefig(FIG / "summary_proposed_vs_paper.png", bbox_inches="tight"); plt.show()

shutil.make_archive(str(WORK / f"lung_llm_results_{CFG['DATA_MODE']}"), "zip", RES)
print("All tables (CSV) and figures (PNG, 300 dpi) saved in", RES)
print("Zip:", WORK / f"lung_llm_results_{CFG['DATA_MODE']}.zip")
try:
    from google.colab import files; files.download(str(WORK / f"lung_llm_results_{CFG['DATA_MODE']}.zip"))
except Exception:
    pass

# ===== Notebook code cell 51 =====
# ================= SAVE ALL OUTPUTS =================
import os, json, shutil, time, zipfile
from pathlib import Path
import pandas as pd

stamp = time.strftime("%Y%m%d_%H%M")
OUT = WORK / f"all_outputs_{CFG['DATA_MODE']}{'_cpu' if DEVICE.type != 'cuda' else ''}_{stamp}"
OUT.mkdir(parents=True, exist_ok=True)

# 1) every table in one Excel workbook (+ CSV copies)
tables = {}
for nm in ["t3a", "T8", "cmp8", "T10", "cmp10", "q", "T12", "cmp12", "stab", "glob_", "s"]:
    obj = globals().get(nm)
    if isinstance(obj, pd.DataFrame) and len(obj):
        tables[nm] = obj
sheet_names = {"t3a": "Table3A_cohort", "T8": "Table8_ours", "cmp8": "Table8_vs_paper", "T10": "Table10_ours",
               "cmp10": "Table10_vs_paper", "q": "Component_contrib", "T12": "Table12_ours", "cmp12": "Table12_vs_paper",
               "stab": "Per_run_metrics", "glob_": "SHAP_global", "s": "Proposed_vs_paper"}
paper = {"Paper_Table8": PAPER_T8, "Paper_Table10": PAPER_T10, "Paper_Table12": PAPER_T12}
(OUT / "tables").mkdir(exist_ok=True)
try:
    with pd.ExcelWriter(OUT / "all_tables.xlsx") as xw:
        for nm, t in list(tables.items()):
            t2 = t.copy()
            if isinstance(t2.columns, pd.MultiIndex):
                t2.columns = [" | ".join(str(x) for x in c if str(x)) for c in t2.columns]
            t2.to_excel(xw, sheet_name=sheet_names[nm][:31])
            t2.to_csv(OUT / "tables" / f"{sheet_names[nm]}.csv")
        for nm, t in paper.items():
            t.to_excel(xw, sheet_name=nm); t.to_csv(OUT / "tables" / f"{nm}.csv")
    print(f"tables: {len(tables)} reproduced + 3 paper tables -> all_tables.xlsx")
except Exception as e:
    print("Excel export skipped:", e)

# 2) figures, CSVs, per-run results (runs.json), config, cohort
shutil.copytree(RES, OUT / "results", dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("*.pt"))            # model weights saved separately below
if "df" in globals():
    df.drop(columns=["text"], errors="ignore").to_csv(OUT / "cohort_final.csv", index=False)
    df[["case_id", "split", "text"]].to_csv(OUT / "clinical_texts.csv", index=False)
json.dump({k: (list(v) if isinstance(v, tuple) else v) for k, v in CFG.items()}, open(OUT / "config_used.json", "w"), indent=2)

# 3) environment info (for the methods section / reproducibility)
import platform, sklearn
env = {"python": platform.python_version(), "torch": torch.__version__, "sklearn": sklearn.__version__,
       "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU",
       "n_cases": int(len(df)) if "df" in globals() else None, "clinical_attributes": CLIN_ATTRS if "CLIN_ATTRS" in globals() else None}
try:
    import transformers; env["transformers"] = transformers.__version__
except Exception: pass
json.dump(env, open(OUT / "environment.json", "w"), indent=2)

# 4) trained model checkpoints (run 1 of the models used for XAI)
pts = list(Path(RES).glob("*.pt"))
if pts:
    (OUT / "models").mkdir(exist_ok=True)
    for p in pts: shutil.copy2(p, OUT / "models" / p.name)

# 5) this notebook with all printed outputs and plots (Colab only)
try:
    from google.colab import _message
    nb = _message.blocking_request("get_ipynb", timeout_sec=120)["ipynb"]
    json.dump(nb, open(OUT / "notebook_with_outputs.ipynb", "w"))
    print("notebook with outputs saved")
except Exception as e:
    print("notebook snapshot skipped (use File > Download > .ipynb):", type(e).__name__)

# 6) one zip of everything
INCLUDE_MODELS_IN_ZIP = False        # checkpoints are ~130 MB each; they stay in the folder either way
zip_path = str(OUT) + ".zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in OUT.rglob("*"):
        if f.is_file() and (INCLUDE_MODELS_IN_ZIP or "models" not in f.relative_to(OUT).parts):
            zf.write(f, f.relative_to(OUT))
size_mb = os.path.getsize(zip_path) / 1e6
n_files = sum(len(f) for _, _, f in os.walk(OUT))
print(f"\nSaved {n_files} files -> {OUT}")
print(f"Zip: {zip_path} ({size_mb:.1f} MB)")
if str(WORK).startswith("/content/drive"):
    print("These are on your Google Drive, so they survive a disconnect.")

# 7) download the zip to your computer
try:
    from google.colab import files
    files.download(zip_path)
except Exception:
    pass
