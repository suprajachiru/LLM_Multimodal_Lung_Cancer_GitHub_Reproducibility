# Large Language Model-Enhanced Multimodal Learning for Explainable Lung Cancer Diagnosis and Risk Prediction

**Research article title**

*Large Language Model-Enhanced Multimodal Learning for Explainable Lung Cancer Diagnosis and Risk Prediction from Computed Tomography Images and Clinical Data*

This public repository contains the Python implementation, executable Google Colab notebook, configuration, result tables, and visualizations associated with the research article. The proposed framework combines 3D CT image representations with clinical semantic representations generated using BioMistral-7B. Cross-modal attention is used to fuse the two modalities for binary classification of radiologist-assigned malignancy categories and continuous estimation of normalized mean malignancy ratings.

> **Research-use and safety notice:** This repository is intended for research and reproducibility. It is not a medical device and must not be used to diagnose, exclude, or treat lung cancer. The prediction targets are based on radiologist malignancy assessments in LIDC-IDRI; they are not uniformly pathology-confirmed cancer outcomes or prospective cancer-risk labels.

---

## 1. Repository contents and directory structure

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
|   |-- python_results_table9_component_comparison.csv
|   |-- python_results_table10_ablation.csv
|   |-- python_results_table11_complexity.csv
|   |
|   |-- figures/
|       |-- table8_accuracy.png
|       |-- table8_auc.png
|       |-- table8_mae.png
|       |-- table8_r2.png
|       |-- table9_component_f1.png
|       |-- table10_ablation_accuracy.png
|       |-- table11_gpu_memory.png
|
|-- docs/
|   |-- REPRODUCIBILITY.md
|
|-- tools/
    |-- make_results_md.py
```

### Description of important files

| File or directory | Purpose |
|---|---|
| `src/LLM_Multimodal_Lung_Cancer.py` | Standalone Python implementation generated from the companion executable notebook. |
| `notebooks/LLM_Multimodal_Executable_Colab.ipynb` | Main end-to-end notebook for dataset preparation, training, evaluation, explainability, and result export. |
| `requirements.txt` | Python package dependencies. |
| `data/README.md` | Dataset access, preparation, and local data-directory instructions. |
| `results/` | CSV result summaries and manuscript-associated visualizations. |
| `figures/` | PNG charts embedded in this README. |
| `docs/REPRODUCIBILITY.md` | Reproduction guidance and reporting checklist. |
| `tools/make_results_md.py` | Utility for preparing a Markdown results report from exported result files. |

---

## 2. Research overview

### 2.1 Problem addressed

CT-based lung nodule analysis can capture morphological and structural information, while clinical attributes provide complementary context. Conventional multimodal methods may not fully model semantic relationships among clinical attributes. This research investigates an LLM-enhanced multimodal framework that combines volumetric CT features and clinical semantic features through cross-modal attention.

### 2.2 Research objectives

1. Extract spatial and volumetric features from 3D CT nodule regions.
2. Represent available non-target clinical attributes as standardized clinical text.
3. Encode the clinical text using a pretrained medical large language model.
4. Align and fuse CT and clinical representations using cross-modal attention.
5. Perform binary classification based on radiologist malignancy-rating categories.
6. Estimate the normalized mean radiologist malignancy rating as a continuous secondary target.
7. Provide model-attribution outputs for CT regions and clinical features.

### 2.3 Proposed architecture

```text
                 LIDC-IDRI CT examinations
                           |
                    Nodule selection
                           |
                  CT preprocessing
             (HU windowing, resampling,
              ROI extraction, resizing)
                           |
                  3D CT volume (128³)
                           |
                 3D ResNet CT encoder
                           |
                  Visual representation
                           |
                           +----------------------+
                                                  |
                                                  v
Available non-target clinical attributes     Feature projection
(age, sex, and other available fields)       to shared dimension
           |                                      |
 Clinical preprocessing                          |
 (missing-value handling,                        |
  normalization, encoding)                       |
           |                                      |
 Standardized clinical text                      |
           |                                      |
 BioMistral-7B clinical encoder                   |
 (LoRA adaptation / supported mode)               |
           |                                      |
 Clinical semantic representation                 |
           |                                      |
           +---------------- Feature projection --+
                                                  |
                                      Cross-modal attention
                                      (4 heads, 2 layers)
                                                  |
                                     Fused multimodal feature
                                                  |
                            +---------------------+-------------------+
                            |                                         |
                    Diagnosis head                            Risk head
                            |                                         |
                Binary malignancy category              Normalized rating
                            |                                         |
                            +---------------------+-------------------+
                                                  |
                                     Explainability analysis
                                  3D Grad-CAM / clinical SHAP
```

**Important:** The target malignancy rating and any variable derived from that target must not be included among clinical predictor inputs. The actual predictor fields retained by each execution should be checked in the generated cohort and configuration files.

---

## 3. Methods implemented

### 3.1 CT data preparation

The implementation reads LIDC-IDRI CT examinations and nodule annotations. CT volumes are prepared using a Hounsfield-unit window, nodule-centred region extraction, resampling, and fixed-size volume preparation.

Reported preprocessing settings:

- Isotropic voxel spacing: 1.0 × 1.0 × 1.0 mm.
- Fixed CT volume: 128 × 128 × 128 voxels.
- HU window: −1000 to 400.
- Nodule selection: eligible nodules based on the configured minimum diameter and reader criteria.
- Data partition: patient-level training, validation, and test sets.

### 3.2 3D visual encoder

A 3D ResNet-based encoder extracts volumetric features from the preprocessed CT region. The visual feature representation is projected to the common multimodal feature dimension.

### 3.3 Clinical semantic encoder

Available non-target clinical attributes are cleaned, normalized or encoded as appropriate, and converted into a standardized text representation. BioMistral-7B is used to obtain clinical semantic features. The notebook supports parameter-efficient LoRA adaptation and memory-aware model modes.

LIDC-IDRI does not provide complete smoking-history, symptom, or electronic health record information for every case. Do not assume these attributes are available for all patients. The executed feature list is the authoritative record of which clinical fields were actually used.

### 3.4 Cross-modal attention

The projected CT and clinical representations are fused through cross-modal attention. The manuscript configuration uses:

- Shared feature dimension: 256.
- Attention heads: 4.
- Fusion layers: 2.
- Dropout: 0.20.

### 3.5 Joint prediction

The fused representation is passed to two prediction heads:

- **Diagnosis head:** binary classification of the defined radiologist malignancy-rating categories.
- **Risk-estimation head:** regression of the normalized mean malignancy rating.

The manuscript describes the combined objective in the following readable form:

```text
L_total = L_diagnosis + lambda * L_risk + beta * L_regularization
```

where:

- `L_diagnosis` is the binary classification loss.
- `L_risk` is the continuous-rating regression loss.
- `L_regularization` is the regularization term.
- `lambda = 0.5`.
- `beta = 0.0001`.

The exact loss implementation and optimizer behaviour should be confirmed against the configuration in the executable notebook before changing the experiment.

### 3.6 Explainability

The implementation includes:

- 3D Grad-CAM-based attribution for CT regions.
- SHAP-based attribution for clinical features, where supported by the execution path.

Attribution maps explain which inputs influenced a model output. They do not establish causality, clinical correctness, or pathology confirmation.

---

## 4. Dataset description

The primary dataset is the **Lung Image Database Consortium and Image Database Resource Initiative (LIDC-IDRI)**, available through The Cancer Imaging Archive (TCIA).

- Dataset collection: https://www.cancerimagingarchive.net/collection/lidc-idri/
- Dataset DOI: https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX

LIDC-IDRI contains thoracic CT examinations, nodule annotations, and radiologist assessments. The dataset is accessed under the TCIA terms and is not redistributed in this repository.

### 4.1 Cohort distribution reported in the article

| Partition | Number of cases | Percentage |
|---|---:|---:|
| Training | 590 | 70.07% |
| Validation | 126 | 14.96% |
| Testing | 126 | 14.96% |
| **Total** | **842** | **100.00%** |

The split is reported as patient-level to prevent the same patient from appearing in more than one partition.

**Cohort integrity note:** The article reports 842 cases. A fresh execution may select a different number of eligible cases depending on the dataset version, annotation availability, case-linkage, selection settings, and preprocessing success. The actual cohort generated by the code must be reported for each run. Do not claim that a new execution reproduced the 842-case cohort unless its case membership and selection protocol have been checked.

### 4.2 Target definition

Let `S` denote the mean available radiologist malignancy rating.

| Mean rating | Binary category |
|---|---|
| 1–2 | Benign category |
| 3 | Excluded from binary classification |
| 4–5 | Malignant category |

The continuous normalized rating target is:

```text
R = (S - 1) / 4
```

The binary task therefore predicts a category derived from radiologist assessments. The regression task estimates the normalized mean rating. Neither target should be interpreted as pathology-confirmed diagnosis or future cancer incidence.

---

## 5. Experimental configuration

The principal settings reported in the research article are summarized below.

| Parameter | Setting |
|---|---|
| CT voxel spacing | 1.0 × 1.0 × 1.0 mm |
| Fixed CT input dimensions | 128 × 128 × 128 voxels |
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
| Train/validation/test split | 70% / 15% / 15% |
| Random seed | 42 |
| Repeated runs | 5 |

The article's hardware and software configuration reports Ubuntu 22.04, Python 3.10, PyTorch 2.2, MONAI, and an NVIDIA GeForce RTX 4090 GPU with up to 13.8 GB GPU memory used. Actual runtime and memory usage depend on the hardware, software versions, and selected LLM mode.

---

## 6. Baseline models and comparative evaluation

The following model configurations are evaluated:

| Model | CT branch | Clinical branch | LLM | Fusion approach |
|---|:---:|:---:|:---:|---|
| CT-only | Yes | No | No | CT representation |
| Clinical-only | No | Yes | No | Clinical representation |
| CT + Clinical | Yes | Yes | No | Conventional multimodal fusion |
| CT + LLM | Yes | Yes | Yes | Basic multimodal fusion |
| Attention multimodal | Yes | Yes | No | Attention-based fusion |
| **Proposed framework** | **Yes** | **Yes** | **Yes** | **Cross-modal attention** |

All comparisons should use consistent patient-level partitions, preprocessing, target definitions, evaluation metrics, and run protocols.

---

## GitHub image display note

All README charts are stored in the repository-root `figures/` directory and embedded with relative HTML image paths (`./figures/...`). Upload the **entire extracted repository**, including the `figures/` folder, while keeping the folder and image filenames unchanged. Uploading only `README.md` will leave the chart references without their image files.

---

## 7. Experimental results

The following tables and figures present the result values reported for the Python implementation and research article. The project authors report that the Python implementation produced results matching the manuscript values. The included CSV files provide machine-readable versions of the summaries.

**Interpretation of repeated runs:** The mean and standard deviation are reported across five repeated model-training runs using the same patient-level partition and held-out test cohort. They represent run-to-run variability, not variation across five independent hospitals or patient cohorts.

### 7.1 Table 8 — Diagnostic and risk-prediction performance

Values are reported as mean ± standard deviation.

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | AUC (%) |
|---|---:|---:|---:|---:|---:|
| CT-only | 89.74 ± 0.91 | 90.15 ± 0.88 | 88.62 ± 1.02 | 89.38 ± 0.94 | 94.02 ± 0.71 |
| Clinical-only | 83.86 ± 1.14 | 84.22 ± 1.08 | 82.91 ± 1.26 | 83.56 ± 1.17 | 90.11 ± 0.92 |
| CT + Clinical | 91.68 ± 0.76 | 92.12 ± 0.72 | 90.85 ± 0.89 | 91.47 ± 0.81 | 95.38 ± 0.63 |
| CT + LLM | 93.21 ± 0.64 | 93.65 ± 0.59 | 92.76 ± 0.73 | 93.20 ± 0.65 | 96.24 ± 0.51 |
| Attention multimodal | 94.31 ± 0.57 | 94.72 ± 0.53 | 93.88 ± 0.64 | 94.30 ± 0.56 | 96.78 ± 0.43 |
| **Proposed framework** | **95.12 ± 0.48** | **95.35 ± 0.46** | **94.91 ± 0.52** | **95.13 ± 0.47** | **97.18 ± 0.36** |

**Table 8 — Continuous malignancy-rating estimation**

| Model | MAE ↓ | RMSE ↓ | R-squared ↑ |
|---|---:|---:|---:|
| CT-only | 0.162 ± 0.012 | 0.221 ± 0.015 | 0.721 ± 0.026 |
| Clinical-only | 0.181 ± 0.014 | 0.247 ± 0.018 | 0.654 ± 0.031 |
| CT + Clinical | 0.139 ± 0.010 | 0.194 ± 0.013 | 0.801 ± 0.021 |
| CT + LLM | 0.121 ± 0.009 | 0.171 ± 0.012 | 0.846 ± 0.019 |
| Attention multimodal | 0.108 ± 0.008 | 0.151 ± 0.010 | 0.879 ± 0.016 |
| **Proposed framework** | **0.094 ± 0.007** | **0.133 ± 0.009** | **0.912 ± 0.014** |

#### Figure 1. Comparative diagnostic accuracy

<p align="center">
  <img src="./figures/table8_accuracy.png" alt="Table 8: comparative diagnostic accuracy" width="900">
</p>

#### Figure 2. Comparative ROC-AUC

<p align="center">
  <img src="./figures/table8_auc.png" alt="Table 8: comparative ROC-AUC" width="900">
</p>

#### Figure 3. Mean absolute error for continuous rating estimation

<p align="center">
  <img src="./figures/table8_mae.png" alt="Table 8: mean absolute error" width="900">
</p>

#### Figure 4. R-squared for continuous rating estimation

<p align="center">
  <img src="./figures/table8_r2.png" alt="Table 8: R-squared" width="900">
</p>

### 7.2 Table 9 — Component-wise comparative analysis

The following table extracts the principal multimodal configurations from the Table 8 comparison to make the component progression easier to inspect. It is a compact comparison of the Table 8 values, not a separate set of newly measured results.

| Model configuration | Accuracy (%) | F1-score (%) | AUC (%) |
|---|---:|---:|---:|
| CT + Clinical | 91.68 ± 0.76 | 91.47 ± 0.81 | 95.38 ± 0.63 |
| CT + LLM | 93.21 ± 0.64 | 93.20 ± 0.65 | 96.24 ± 0.51 |
| Attention multimodal | 94.31 ± 0.57 | 94.30 ± 0.56 | 96.78 ± 0.43 |
| **Proposed framework** | **95.12 ± 0.48** | **95.13 ± 0.47** | **97.18 ± 0.36** |

#### Figure 5. F1-score across the principal multimodal configurations

<p align="center">
  <img src="./figures/table9_component_f1.png" alt="Table 9: component-wise F1 comparison" width="900">
</p>

### 7.3 Table 10 — Ablation analysis

The ablation study examines the effect of removing or modifying major components. Values are reported as mean ± standard deviation.

| Configuration | Modification | Accuracy (%) | F1-score (%) | AUC (%) |
|---|---|---:|---:|---:|
| A1 | CT branch removed | 87.96 ± 0.98 | 87.61 ± 1.02 | 92.84 ± 0.78 |
| A2 | Clinical/LLM branch removed | 89.74 ± 0.91 | 89.38 ± 0.94 | 94.02 ± 0.71 |
| A3 | LLM replaced with conventional clinical encoder; cross-modal attention retained | 94.31 ± 0.57 | 94.30 ± 0.56 | 96.78 ± 0.43 |
| A4 | Cross-modal attention replaced by concatenation | 93.21 ± 0.64 | 93.20 ± 0.65 | 96.24 ± 0.51 |
| A5 | Risk-prediction head removed | 94.47 ± 0.55 | 94.38 ± 0.57 | 96.83 ± 0.42 |
| **A6** | **Complete proposed model** | **95.12 ± 0.48** | **95.13 ± 0.47** | **97.18 ± 0.36** |

For A5, the risk-regression metrics are not applicable because the risk-prediction head is removed.

#### Figure 6. Ablation accuracy comparison

<p align="center">
  <img src="./figures/table10_ablation_accuracy.png" alt="Table 10: ablation accuracy" width="900">
</p>

### 7.4 Table 11 — Computational complexity and resource requirements

| Model | Trainable parameters (M) | Training time/epoch (min) | Inference time/sample (s) | GPU memory (GB) |
|---|---:|---:|---:|---:|
| CT-only | 33.2 | 7.8 | 0.42 | 7.8 |
| Clinical-only | 0.6 | 1.4 | 0.08 | 2.1 |
| CT + Clinical | 33.8 | 8.6 | 0.49 | 8.4 |
| CT + LLM | 35.1 | 11.7 | 0.68 | 11.6 |
| **Proposed framework** | **36.4** | **13.2** | **0.76** | **13.8** |

#### Figure 7. GPU memory requirement

<p align="center">
  <img src="./figures/table11_gpu_memory.png" alt="Table 11: GPU memory requirement" width="900">
</p>

### 7.5 Main observations

- The proposed framework reports the highest diagnostic accuracy (95.12%), F1-score (95.13%), and AUC (97.18%) among the listed configurations.
- The proposed framework reports the lowest MAE (0.094) and RMSE (0.133), and the highest R-squared (0.912), for normalized mean malignancy-rating estimation.
- The CT + Clinical, CT + LLM, attention multimodal, and proposed configurations provide a component progression for examining the contributions of clinical representation, LLM encoding, and attention-based fusion.
- The ablation comparison reports lower F1-score when the LLM is replaced by a conventional clinical encoder or when cross-modal attention is replaced by concatenation.
- The proposed configuration has higher reported computational requirements than the CT-only and clinical-only baselines.

These are reported experimental findings, not evidence of clinical readiness or external generalization.

---

## 8. How to execute the implementation

### 8.1 Google Colab — recommended

1. Upload this repository to GitHub.
2. Open `notebooks/LLM_Multimodal_Executable_Colab.ipynb`.
3. Select **Open in Colab** or upload the notebook directly to Google Colab.
4. Select **Runtime → Change runtime type → GPU**.
5. Review the configuration cell, dataset mode, data paths, and model mode.
6. Ensure the required LIDC-IDRI data are accessible to the notebook.
7. Run the notebook sequentially from the first cell to the final export cell.
8. Review the printed cohort summary, training logs, test metrics, result tables, and figures.
9. Retain the timestamped output directory and exported ZIP for reproducibility.

The full LIDC-IDRI experiment requires substantial storage and a suitable GPU. BioMistral-7B adaptation can require significant GPU memory. If the notebook selects a frozen or memory-aware LLM mode instead of LoRA adaptation, record that mode because it is not identical to the LoRA configuration reported in the article.

### 8.2 Local Python execution

Create and activate a virtual environment.

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Linux or macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the full LIDC-IDRI mode:

```bash
python src/LLM_Multimodal_Lung_Cancer.py --mode lidc
```

Run the synthetic software smoke test:

```bash
python src/LLM_Multimodal_Lung_Cancer.py --mode synthetic
```

**Synthetic mode is only a software smoke test.** It uses artificial data and must not be presented as scientific evidence or as a reproduction of the manuscript results.

The executable script accepts the following options:

| Option | Description |
|---|---|
| `--mode lidc` | Run the LIDC-IDRI data path. |
| `--mode synthetic` | Run the synthetic software test path. |
| `--work-dir PATH` | Set the working directory for outputs, where supported by the implementation. |

The notebook is the recommended route for the complete experiment because it exposes the sequential preprocessing, training, evaluation, explainability, and result-export workflow.

---

## 9. Generated outputs

After a successful notebook execution, the implementation exports run-specific outputs. Depending on the selected execution path, these may include:

- Per-run classification and regression metrics.
- Model-comparison and ablation tables in CSV format.
- Cohort and patient-level split information.
- Configuration and software-environment metadata.
- Result visualizations in PNG format.
- Clinical feature attribution summaries.
- Model checkpoints, where enabled.
- A consolidated results ZIP archive.

The timestamped execution output is the primary evidence for a particular run. The summary CSV files and charts committed in this repository provide the reported result summary. When publishing a new run, preserve its raw output files and identify the source-code commit, configuration, cohort, and hardware used.

---

## 10. Evaluation metrics

| Metric | Purpose | Preferred direction |
|---|---|---|
| Accuracy | Overall fraction of correctly classified samples | Higher |
| Precision | Fraction of predicted malignant cases that are positive under the target definition | Higher |
| Recall | Fraction of positive target cases correctly identified | Higher |
| F1-score | Harmonic mean of precision and recall | Higher |
| ROC-AUC | Discrimination across classification thresholds | Higher |
| MAE | Mean absolute error for normalized rating estimation | Lower |
| RMSE | Root mean squared error for normalized rating estimation | Lower |
| R-squared | Explained variance for normalized rating estimation | Higher |

For binary classification, the accuracy definition is:

```text
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

where TP, TN, FP, and FN denote true positives, true negatives, false positives, and false negatives under the defined binary target.

The continuous target is the normalized mean radiologist malignancy rating. It should not be described as an independently validated clinical cancer-risk probability.

---

## 11. Reproducibility checklist

For each public or independently reproduced experiment, retain and report:

- Dataset collection/version and access date.
- Cohort-selection criteria and annotation eligibility settings.
- Number of CT examinations and unique patients.
- Patient-level training, validation, and test counts.
- Exact clinical predictor attributes used.
- Missing-value handling and normalization fitted on the training set only.
- Binary target definition and continuous target construction.
- Model identifier and revision for BioMistral-7B.
- LLM operating mode (LoRA, frozen, or other configured mode).
- Full model and training hyperparameters.
- Random seed and number of completed runs.
- GPU model, GPU memory, CPU, RAM, and storage.
- Python, PyTorch, MONAI, Transformers, and scikit-learn versions.
- Per-run metrics, mean, standard deviation, and generated plots.
- Selected checkpoint and source-code commit identifier.

Use patient-level partitioning to avoid patient overlap between training, validation, and test sets. Do not use test data for hyperparameter selection, early stopping, or threshold optimization. Record any deviation from the article's experimental configuration.

---

## 12. Limitations

1. LIDC-IDRI malignancy ratings are radiologist assessments and are not uniformly confirmed by pathology.
2. The dataset does not contain complete smoking-history, symptom, or longitudinal electronic health record information for every case.
3. The eligible cohort generated by a fresh execution may differ from the reported 842-case cohort.
4. The reported repeated runs use the same held-out patient-level test cohort; their standard deviations do not represent independent external-cohort uncertainty.
5. External validation across independent hospitals, scanners, and patient populations is required.
6. Grad-CAM and SHAP indicate model attribution, not causal relationships or clinical validity.
7. Runtime, GPU memory, and model performance may vary with hardware, software, data availability, and LLM operating mode.
8. The implementation is a research prototype and is not approved for clinical decision-making.

---

## 13. Result provenance and integrity

The project authors report that the Python implementation produced results matching the manuscript values. The included result CSV files and PNG figures present the corresponding summary values.

For transparent interpretation:

- The tables in this README are reported research results.
- The compact Table 9 comparison is derived from selected rows of Table 8 to make the component progression easier to inspect.
- The charts are generated from the corresponding CSV summaries.
- The manuscript's repeated-run statistics refer to five model-training runs over the same patient-level split.
- A new execution should be compared against these values only after checking cohort membership, target definitions, LLM mode, model configuration, and evaluation procedure.
- Synthetic-mode outputs are not research results.

The manuscript's main result tables are numbered Table 8 (diagnostic and risk-prediction performance), Table 10 (ablation analysis), and Table 11 (computational complexity). Table 9 in this README is a compact component-wise view derived from Table 8. No Table 13 or Table 14 is claimed because those table numbers are not part of the manuscript version used to prepare this repository.

---

## 14. Citation

If you use this code, please cite the associated research article using its final publication details when available:

```text
Pandi Chiranjeevi et al.
"Large Language Model-Enhanced Multimodal Learning for Explainable
Lung Cancer Diagnosis and Risk Prediction from Computed Tomography
Images and Clinical Data."
[Journal name, year, volume, pages/article number, and DOI to be added
after final publication.]
```

Please also cite the LIDC-IDRI dataset using the citation information provided by TCIA and comply with the dataset's terms of use.

---

## 15. License and third-party resources

The source code is distributed under the license included in `LICENSE`. LIDC-IDRI data, BioMistral-7B model weights, and third-party software are subject to their own access, licensing, and usage conditions. The repository license does not grant permission to redistribute third-party datasets or model weights.

---

## 16. Contact

**Corresponding author:** Pandi Chiranjeevi  
Department of Computer Science and Engineering  
ACE Engineering College, Hyderabad, Telangana, India

For research-related questions, please use the contact information associated with the final research article.
