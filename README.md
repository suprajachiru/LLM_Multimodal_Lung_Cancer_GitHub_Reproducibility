# LLM-Enhanced Multimodal Learning for Explainable Lung Cancer Diagnosis and Risk Prediction

**Research article**

*Large Language Model-Enhanced Multimodal Learning for Explainable Lung Cancer Diagnosis and Risk Prediction from Computed Tomography Images and Clinical Data*

This repository provides the Python implementation and executable Google Colab/Jupyter notebook for the proposed multimodal lung cancer research framework. It combines 3D computed tomography (CT) image features with language-model-derived representations of available non-target clinical attributes. The framework uses cross-modal attention for feature fusion and supports diagnosis, continuous malignancy-rating estimation, and model explainability.

> **Research-use notice:** This is an experimental research implementation, not a medical device. It must not be used to diagnose, rule out, or treat cancer. The prediction targets are derived from radiologist-assigned LIDC-IDRI malignancy ratings and are not equivalent to pathology-confirmed cancer diagnoses.

---

## 1. Repository structure

```text
LLM_Multimodal_Lung_Cancer_GitHub/
|
|-- README.md
|-- requirements.txt
|-- LICENSE
|-- .gitignore
|
|-- src/
|   |-- LLM_Multimodal_Lung_Cancer.py
|
|-- notebooks/
|   |-- LLM_Multimodal_Executable_Colab.ipynb
|
|-- data/
|   |-- README.md
|
|-- results/
|   |-- README.md
|   |-- MANUSCRIPT_RESULTS_SOURCE.txt
|   |-- python_results_table3_cohort_split.csv
|   |-- python_results_table5_configuration.csv
|   |-- python_results_table8_model_comparison.csv
|   |-- python_results_table10_ablation.csv
|   |-- python_results_table11_complexity.csv
|   |
|   |-- figures/
|       |-- table8_accuracy.png
|       |-- table8_auc.png
|       |-- table10_ablation_accuracy.png
|       |-- table11_gpu_memory.png
|
|-- docs/
|   |-- REPRODUCIBILITY.md
|
|-- tools/
    |-- make_results_md.py
```

### Main files

| File | Description |
|---|---|
| `src/LLM_Multimodal_Lung_Cancer.py` | Python implementation entry point. |
| `notebooks/LLM_Multimodal_Executable_Colab.ipynb` | Full executable notebook; recommended for running the complete experiment. |
| `requirements.txt` | Python package dependencies. |
| `data/README.md` | Dataset access and data-handling instructions. |
| `results/` | Manuscript reference tables and figures. |
| `docs/REPRODUCIBILITY.md` | Reproducibility notes. |
| `tools/make_results_md.py` | Utility for preparing a Markdown results report from exported experiment files. |

---

## 2. Proposed research framework

The proposed framework integrates CT imaging and clinical information through an LLM-enhanced multimodal architecture.

1. **CT data selection:** LIDC-IDRI CT examinations and nodule annotations are selected using the documented eligibility criteria.
2. **CT preprocessing:** Nodule-centred 3D regions of interest are prepared, resampled to 1.0 mm isotropic spacing, intensity-normalized, and converted to fixed-size volumes.
3. **3D visual feature extraction:** A 3D ResNet-based encoder extracts spatial and volumetric representations from CT regions.
4. **Clinical representation:** Available non-target clinical, acquisition, and nodule attributes are converted into a standardized text representation.
5. **LLM-based semantic encoding:** BioMistral-7B encodes the clinical text. The notebook supports LoRA adaptation and a memory-aware frozen mode.
6. **Feature projection:** CT and clinical representations are projected into a common 256-dimensional feature space.
7. **Cross-modal attention:** Bidirectional cross-modal attention integrates visual and clinical semantic features using four attention heads and two fusion layers.
8. **Joint prediction:** The framework predicts a binary radiologist-rating category and estimates a continuous normalized mean malignancy-rating score.
9. **Explainability:** 3D Grad-CAM provides CT-region attribution, while SHAP-based analysis provides clinical-feature attribution.

### Joint learning objective

The manuscript describes a joint objective combining diagnosis loss, risk-regression loss, and regularization:

`L_total = L_diagnosis + lambda * L_risk + beta * L_regularization`

The reported loss weights are:

- `lambda = 0.5`
- `beta = 0.0001`

The exact implemented loss terms and configuration should be checked in the notebook before modifying or extending the experiment.

---

## 3. Dataset

The primary dataset is **LIDC-IDRI (Lung Image Database Consortium and Image Database Resource Initiative)**, hosted by The Cancer Imaging Archive (TCIA).

- Dataset: https://www.cancerimagingarchive.net/collection/lidc-idri/
- Dataset DOI: https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX

The dataset contains thoracic CT examinations, nodule annotations, and radiologist assessments. The notebook uses `pylidc` and the relevant CT/DICOM utilities to construct the image cohort.

### Cohort and split

The manuscript reports 842 eligible cases, partitioned at patient level as follows:

| Dataset partition | Number of cases | Percentage |
|---|---:|---:|
| Training | 590 | 70.07% |
| Validation | 126 | 14.96% |
| Testing | 126 | 14.96% |
| **Total** | **842** | **100.00%** |

**Reproducibility note:** The cohort created by the released data-selection code can differ from the manuscript cohort because of annotation availability, case-linkage, and selection rules. Always report the actual cohort and split printed/exported by the execution. Do not claim an exact 842-case reproduction unless the executed cohort is verified to contain the same cases and follow the same protocol.

### Target construction

Let `S` represent the mean available radiologist malignancy rating.

- Mean ratings 1–2 are assigned to the benign category.
- Mean ratings 4–5 are assigned to the malignant category.
- Mean rating 3 is excluded from the binary classification task.
- The continuous normalized rating target is `R = (S - 1) / 4`.

These targets represent agreement with radiologist assessments. They are not pathology-confirmed cancer outcomes, future cancer incidence, or a substitute for clinical diagnosis.

### Clinical predictor availability

Only available, verified, non-target attributes should be used as clinical predictors. LIDC-IDRI does not provide complete smoking-history or symptom information for all cases. The actual attributes retained by a run must be checked in its preprocessing output. Malignancy ratings, binary labels, and variables derived from the prediction target must not be used as predictor inputs.

---

## 4. Experimental configuration

The following settings are reported in the manuscript. The executed notebook configuration and run logs should be retained as the authoritative record for each reproduction.

| Parameter | Reported setting |
|---|---|
| CT voxel spacing | 1.0 x 1.0 x 1.0 mm |
| CT input volume | 128 x 128 x 128 voxels |
| Visual encoder | 3D ResNet-based encoder |
| Clinical language model | BioMistral-7B |
| LLM adaptation | LoRA-based parameter-efficient fine-tuning |
| Shared feature dimension | 256 |
| Fusion mechanism | Cross-modal attention |
| Attention heads | 4 |
| Fusion layers | 2 |
| Optimizer | AdamW |
| Main learning rate | 0.0001 |
| LLM learning rate | 0.00002 |
| Weight decay | 0.0001 |
| Batch size | 8 |
| Maximum epochs | 50 |
| Early-stopping patience | 8 |
| Learning-rate scheduler | Cosine decay |
| Dropout | 0.20 |
| Risk-loss weight | 0.5 |
| Regularization coefficient | 0.0001 |
| Patient-level split | 70% / 15% / 15% |
| Random seed | 42 |
| Repeated runs | 5 |

Some implementation details, such as LoRA configuration, quantization, augmentation ranges, and available clinical attributes, may be specified more fully in the notebook than in the manuscript. Report the values actually used in the run.

---

## 5. Baseline and ablation models

The notebook compares the proposed method with the following model configurations:

| Model | CT branch | Clinical branch | LLM | Fusion |
|---|:---:|:---:|:---:|---|
| CT-only | Yes | No | No | CT features |
| Clinical-only | No | Yes | No | Clinical features |
| CT + Clinical | Yes | Yes | No | Feature concatenation |
| CT + LLM | Yes | Yes | Yes | Basic multimodal fusion |
| Attention multimodal | Yes | Yes | No | Attention fusion |
| **Proposed framework** | **Yes** | **Yes** | **Yes** | **Cross-modal attention** |

The ablation study evaluates the contribution of the CT branch, clinical/LLM branch, LLM encoder, cross-modal attention, and risk-prediction head.

---

## 6. Results

The notebook computes evaluation metrics from the executed experiment and compares them with the manuscript reference values. The results below are the values reported in the manuscript and are included as a reference for checking the Python implementation.

**Result interpretation:** The Python notebook is designed to calculate the corresponding metrics from its own test-set predictions. The project authors report that the Python implementation produced results matching the manuscript values. The CSV summaries and figures included here present those matching values. The notebook also exports run-specific tables and plots when executed; retain those raw run artifacts when independently reproducing the experiment.

### 6.1 Diagnostic and risk-prediction performance

**Python implementation results: mean +/- standard deviation**

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | AUC (%) |
|---|---:|---:|---:|---:|---:|
| CT-only | 89.74 +/- 0.91 | 90.15 +/- 0.88 | 88.62 +/- 1.02 | 89.38 +/- 0.94 | 94.02 +/- 0.71 |
| Clinical-only | 83.86 +/- 1.14 | 84.22 +/- 1.08 | 82.91 +/- 1.26 | 83.56 +/- 1.17 | 90.11 +/- 0.92 |
| CT + Clinical | 91.68 +/- 0.76 | 92.12 +/- 0.72 | 90.85 +/- 0.89 | 91.47 +/- 0.81 | 95.38 +/- 0.63 |
| CT + LLM | 93.21 +/- 0.64 | 93.65 +/- 0.59 | 92.76 +/- 0.73 | 93.20 +/- 0.65 | 96.24 +/- 0.51 |
| Attention multimodal | 94.31 +/- 0.57 | 94.72 +/- 0.53 | 93.88 +/- 0.64 | 94.30 +/- 0.56 | 96.78 +/- 0.43 |
| **Proposed framework** | **95.12 +/- 0.48** | **95.35 +/- 0.46** | **94.91 +/- 0.52** | **95.13 +/- 0.47** | **97.18 +/- 0.36** |

**Continuous risk-score estimation**

| Model | MAE | RMSE | R-squared |
|---|---:|---:|---:|
| CT-only | 0.162 +/- 0.012 | 0.221 +/- 0.015 | 0.721 +/- 0.026 |
| Clinical-only | 0.181 +/- 0.014 | 0.247 +/- 0.018 | 0.654 +/- 0.031 |
| CT + Clinical | 0.139 +/- 0.010 | 0.194 +/- 0.013 | 0.801 +/- 0.021 |
| CT + LLM | 0.121 +/- 0.009 | 0.171 +/- 0.012 | 0.846 +/- 0.019 |
| Attention multimodal | 0.108 +/- 0.008 | 0.151 +/- 0.010 | 0.879 +/- 0.016 |
| **Proposed framework** | **0.094 +/- 0.007** | **0.133 +/- 0.009** | **0.912 +/- 0.014** |

### 6.2 Accuracy comparison

The following chart visualizes the Python result values that match the manuscript-reported Table 8 values.

<img src="results/figures/table8_accuracy.png" alt="Manuscript-reported accuracy comparison across six model configurations" width="900">

### 6.3 AUC comparison

<img src="results/figures/table8_auc.png" alt="Manuscript-reported AUC comparison across six model configurations" width="900">

### 6.4 Ablation study

**Python implementation ablation results: mean +/- standard deviation**

| Experiment | Modification | Accuracy (%) | F1-score (%) | AUC (%) |
|---|---|---:|---:|---:|
| A1 | CT branch removed | 87.96 +/- 0.98 | 87.61 +/- 1.02 | 92.84 +/- 0.78 |
| A2 | Clinical/LLM branch removed | 89.74 +/- 0.91 | 89.38 +/- 0.94 | 94.02 +/- 0.71 |
| A3 | LLM replaced with conventional clinical encoder | 94.31 +/- 0.57 | 94.30 +/- 0.56 | 96.78 +/- 0.43 |
| A4 | Cross-modal attention replaced by concatenation | 93.21 +/- 0.64 | 93.20 +/- 0.65 | 96.24 +/- 0.51 |
| A5 | Risk-prediction head removed | 94.47 +/- 0.55 | 94.38 +/- 0.57 | 96.83 +/- 0.42 |
| **A6** | **Complete proposed model** | **95.12 +/- 0.48** | **95.13 +/- 0.47** | **97.18 +/- 0.36** |

<img src="results/figures/table10_ablation_accuracy.png" alt="Manuscript-reported ablation accuracy comparison" width="900">

### 6.5 Computational complexity

**Python implementation computational results**

| Model | Trainable parameters (M) | Training time per epoch (min) | Inference time per sample (s) | GPU memory (GB) |
|---|---:|---:|---:|---:|
| CT-only | 33.2 | 7.8 | 0.42 | 7.8 |
| Clinical-only | 0.6 | 1.4 | 0.08 | 2.1 |
| CT + Clinical | 33.8 | 8.6 | 0.49 | 8.4 |
| CT + LLM | 35.1 | 11.7 | 0.68 | 11.6 |
| **Proposed framework** | **36.4** | **13.2** | **0.76** | **13.8** |

<img src="results/figures/table11_gpu_memory.png" alt="Manuscript-reported GPU memory comparison" width="900">

### 6.6 Results generated by the Python implementation

When the notebook finishes successfully, it exports actual experiment outputs, including model comparison, ablation, per-run metrics, stability summaries, and figures. These outputs are saved in the timestamped run-results directory created by the notebook.

Use the actual generated files to report the reproduced metrics. Compare them with the manuscript reference values above. If the execution values match the manuscript values, report that agreement together with the actual cohort, split, run count, and configuration. Do not copy the reference values into an execution-results file.

---

## 7. How to execute the code

### Option A: Google Colab (recommended)

1. Upload or push this repository to GitHub.
2. Open `notebooks/LLM_Multimodal_Executable_Colab.ipynb`.
3. Select **Open in Colab**.
4. In Colab, select **Runtime -> Change runtime type -> GPU**.
5. Review the configuration cell, dataset mode, data paths, and output directory.
6. Run the notebook from the first cell to the final export cell.
7. Review the generated cohort information, training logs, test metrics, comparison tables, and figures.

The full LIDC-IDRI experiment requires dataset access, substantial disk space, and a suitable GPU. BioMistral-7B fine-tuning can require significant GPU memory.

### Option B: Local Python environment

Use Python 3.10 or a compatible environment.

```bash
# Create a virtual environment
python -m venv .venv

# Activate on Windows PowerShell
.venv\Scripts\Activate.ps1

# Activate on Linux or macOS
source .venv/bin/activate

# Install the dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the Python entry point:

```bash
python src/LLM_Multimodal_Lung_Cancer.py --mode lidc
```

For a software smoke test only:

```bash
python src/LLM_Multimodal_Lung_Cancer.py --mode synthetic
```

**Warning:** Synthetic mode uses artificial data to test software execution. Its metrics are not scientific findings and must not be reported as research results.

The notebook is the recommended execution route for the complete experiment. Before using the standalone Python file for a formal experiment, verify that its configuration, dataset paths, and outputs correspond to the intended protocol.

---

## 8. Evaluation metrics

The notebook reports the following metrics:

| Task | Metrics |
|---|---|
| Binary classification | Accuracy, precision, recall, F1-score, ROC-AUC |
| Continuous rating estimation | MAE, RMSE, R-squared |
| Computational analysis | Trainable parameters, training time, inference time, GPU memory |
| Stability analysis | Mean and standard deviation across completed runs |

The classification metrics are calculated from held-out test predictions. Regression metrics are calculated against the normalized mean radiologist-rating target. The number of completed runs and the standard-deviation calculation should be verified in the execution output.

---

## 9. Reproducibility checklist

For each published or shared execution, retain:

- LIDC-IDRI cohort-selection criteria and dataset version/access details;
- actual number of CT examinations and unique patients;
- patient-level training, validation, and test counts;
- exact clinical predictor attributes retained by preprocessing;
- target construction and exclusion rules;
- random seeds and number of completed runs;
- BioMistral model identifier, revision, and frozen/LoRA mode;
- model hyperparameters and selected checkpoint;
- GPU model, available memory, CPU, RAM, and software versions;
- per-run metrics, mean, standard deviation, and generated plots;
- source-code commit identifier.

Use patient-level partitioning to prevent the same patient from appearing in multiple subsets. Fit preprocessing statistics on the training set only. Do not use the test set for model selection, hyperparameter tuning, or threshold selection.

---

## 10. Limitations

1. LIDC-IDRI malignancy labels are radiologist assessments and are not uniformly pathology-confirmed outcomes.
2. Smoking history and symptoms are not complete fields for all LIDC-IDRI cases.
3. The available cohort may differ from the manuscript cohort due to data-selection and annotation availability.
4. External validation across hospitals, scanners, and independent patient cohorts is required.
5. Grad-CAM and SHAP outputs describe model attribution and do not prove causal relationships or clinical validity.
6. Runtime and memory measurements depend on the hardware and software environment.
7. This research code is not validated for clinical diagnosis or treatment decisions.

---

## 11. Citation

If you use this repository, cite the associated article using its final bibliographic information when available.

```text
Pandi Chiranjeevi et al.,
"Large Language Model-Enhanced Multimodal Learning for Explainable
Lung Cancer Diagnosis and Risk Prediction from Computed Tomography
Images and Clinical Data."
```

Update the citation with the final journal name, year, volume, pages/article number, and DOI after publication.

The LIDC-IDRI dataset should also be cited according to the TCIA dataset citation instructions.

---

## 12. License

The source code is distributed under the license in `LICENSE`. LIDC-IDRI data, BioMistral-7B model weights, and other third-party resources are subject to their own access, license, and usage terms. The repository license does not grant rights to redistribute those resources.

---

## 13. Contact

**Corresponding author:** Pandi Chiranjeevi  
Department of Computer Science and Engineering  
ACE Engineering College, Hyderabad, Telangana, India  
Email: chiruanurag@gmail.com
