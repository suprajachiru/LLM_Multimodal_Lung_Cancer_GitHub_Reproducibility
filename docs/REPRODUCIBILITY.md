# Reproducibility checklist

## Environment
* Google Colab with a GPU runtime (tested on NVIDIA Tesla T4, 15 GB).
* Google Drive with ~5 GB free (preprocessed scans ~3.5 GB, results).
* Packages are installed by the first notebook cell: `pylidc`, `tcia_utils`, `pydicom`, `transformers`, `peft`, `accelerate`, `bitsandbytes` (plus Colab's preinstalled `torch`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`).

## Steps performed by the notebook
| Section | Step |
|---|---|
| 1 | Settings (`CFG`), identical to `docs/config.json` |
| 2 | Imports, seeds, Google Drive |
| 3 | Values printed in the manuscript (for side-by-side tables) |
| 4 | Cohort from the LIDC-IDRI annotations (`pylidc`) |
| 5 | Download of the 806 CT series from TCIA; 1 mm resampling; 128³ ROI; DICOM header attributes |
| 6 | Clinical attributes, training-only imputation, clinical text, patient-level split (Table 3A) |
| 7–8 | Dataset with augmentation; models |
| 9–10 | Training and evaluation, 8 configurations × 5 runs (resumable) |
| 11 | Table 8, ROC, confusion matrix, risk scatter, training curves |
| 12 | Table 9 questions, Table 10 ablation |
| 13 | Run-to-run stability |
| 14 | Table 12 complexity |
| 15 | Grad-CAM, SHAP, Fig. 3, attention map |
| 16–17 | Summary and export of all outputs |

## Built-in checks
* No patient in more than one subset (assertion).
* No target-derived column among the clinical predictors (assertion).
* Imputation statistics from the training subset only.
* Every table and figure is computed from saved run outputs.

## Expected runtime (Tesla T4)
| Step | Time |
|---|---|
| Annotation clustering | ~3 min |
| TCIA download + preprocessing | ~3 h (once; kept on Drive) |
| BioMistral download + features | ~15 min |
| 8 configurations × 5 runs | ~5 h |
| Explainability + export | ~30 min |


## Public-release reporting note

The notebook's cohort-selection and implementation details may not exactly reconstruct the manuscript's 842-case cohort. Always report the actual cohort/split counts recorded by the run. Manuscript reference metrics are not execution outputs. Synthetic mode is for software smoke testing only and must not be used for clinical or scientific performance claims.
