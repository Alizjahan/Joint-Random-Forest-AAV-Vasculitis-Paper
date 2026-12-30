<p align="center">
  <img src="assets/header.jpg" alt="JointRF-AAV Banner" width="100%">
</p>

<h1 align="center">JointRF-AAV: Constrained Continuous–Ordinal Random Forest</h1>

<p align="center">
  <strong>Bivariate Joint Random Forest with Constrained Negative Log-Likelihood Loss for Proteomic Biomarker Analysis and Remission Assessment in ANCA-Associated Vasculitis (AAV)</strong>
</p>

<p align="center">
  <a href="https://alizjahan.github.io/Joint-Random-Forest-AAV-Vasculitis-Paper/"><img src="https://img.shields.io/badge/Project%20Page-GitHub%20Pages-0c4f4a?style=flat-square" alt="Project Page"></a>
  <img src="https://img.shields.io/badge/Institution-Shahid%20Beheshti%20University-1e3a5f?style=flat-square" alt="SBU">
  <img src="https://img.shields.io/badge/Status-Pre--Submission%20(Private)-7c3f12?style=flat-square" alt="Status">
  <img src="https://img.shields.io/badge/Python-3.10%2B-0c4f4a?style=flat-square" alt="Python">
  <img src="https://img.shields.io/badge/License-MIT-4c2a6b?style=flat-square" alt="License">
</p>

> [!NOTE]
> This repository accompanies a manuscript currently under preparation at the Faculty of Mathematical Sciences, Shahid Beheshti University, Tehran, Iran. It is kept **Private** until peer review and submission. The academic project page lives in [`docs/`](docs/) (ready for **GitHub Pages** from `main` → `/docs`).

---

## Research Overview

Monitoring disease progression and remission in **ANCA-associated vasculitis (AAV)** requires jointly modeling two correlated clinical endpoints:

1. **Continuous Renal Function ($Z = \text{eGFR}$):** Estimated glomerular filtration rate, modeled via a conditionally Gaussian distribution.
2. **Ordinal Vasculitis Severity ($Y = \text{BVAS} \in \{0, 1, 2\}$):** Birmingham Vasculitis Activity Score categorized into remission ($Y=0$), moderate activity ($1 \le \text{BVAS} \le 17$), and severe flare ($\text{BVAS} \ge 18$), modeled via a latent probit variable $Y^*$.

Standard machine learning pipelines fit independent regression and classification models, discarding the intrinsic negative physiological correlation ($\rho \approx -0.32$) and overfitting severely on high-dimensional proteomic cohorts. **JointRF-AAV** solves both issues by embedding the **probit scale identification constraint** directly inside a **Constrained Joint Negative Log-Likelihood Loss**:

$$\mathrm{Var}(Y_i^* \mid X_i) = \sigma_b^2 + \sigma_e^2 = 1$$

---

## Method & Architecture

<p align="center">
  <img src="assets/architecture_flowchart.jpg" alt="JointRF-AAV Architecture Flowchart" width="100%">
</p>

Every terminal split inside `JointTree` directly minimizes the sum of left and right **Joint Negative Log-Likelihood** losses (`weight_y = 2.0`), followed by validation-set cutpoint calibration (`calibrate_cutpoints`) maximizing `Macro-F1` without any test-time `eGFR` leakage.

---

## Repository Structure

```text
Joint-Random-Forest-AAV-Vasculitis-Paper/
├── assets/
│   ├── header.jpg                          # Repository banner
│   └── architecture_flowchart.jpg          # 300 DPI model architecture flowchart
├── src/
│   ├── __init__.py                         # Package exports
│   ├── joint_random_forest.py              # Standalone Joint NLL, JointTree & BivariateJointRandomForest
│   └── run_pipeline.py                     # Full training, inference & benchmark pipeline
├── notebooks/
│   └── JointRF_AAV_Analysis.ipynb          # Reproducible analysis notebook (imports from src/)
├── data/
│   ├── 260216 V3_2026 von 250228_DataFreeze.csv           # Curated dataset (private collaboration copy)
│   └── README.md                           # Data provenance & governance notes
├── paper/
│   ├── manuscript_en.tex                   # English manuscript LaTeX source
│   ├── manuscript_en.pdf                   # Compiled English manuscript PDF
│   └── figures/                            # Publication-ready figures
├── results/
│   ├── benchmark_results.json                 # Complete JSON benchmark outputs
│   ├── multi_split_comparison.csv   # Train / Validation / Test summary table
│   ├── eda_correlations_and_vif.csv        # Correlation & VIF diagnostics
│   ├── statistical_inference_egfr_ols.csv  # OLS regression estimates (eGFR)
│   └── statistical_inference_bvas_probit.csv # Ordinal probit estimates (BVAS)
├── docs/
│   ├── index.html                          # Academic project page (GitHub Pages)
│   ├── .nojekyll                           # Disable Jekyll processing
│   └── static/                             # Bulma CSS, JS, figures, JSON data & PDF
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Benchmark Results (Independent Test Set, $N_{\text{test}} = 30$)

| Scenario | Split | Regular RF RMSE | JointRF RMSE | RMSE Improvement | Regular RF $R^2$ | JointRF $R^2$ | Regular RF Acc. | JointRF Acc. | Regular RF Macro-F1 | JointRF Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Case 1 (22 Features)** | `VAL` | 20.75 | 21.64 | -4.3% | 0.308 | 0.248 | 65.52% | **72.41%** | 0.547 | **0.655** |
| **Case 1 (22 Features)** | `TEST` | 18.15 | **16.73** | **+7.84%** | 0.189 | **0.311** | 76.67% | **76.67%** | 0.683 | **0.693** |
| **Case 2 (16 Pruned)** | `VAL` | 20.24 | 20.96 | -3.5% | 0.342 | 0.295 | 65.52% | **75.86%** | 0.547 | **0.691** |
| **Case 2 (16 Pruned)** | `TEST` | 18.62 | **16.77** | **+9.95%** | 0.146 | **0.308** | 70.00% | **73.33%** | 0.622 | **0.644** |

> *Improvement percentages are computed from unrounded values (`results/benchmark_results.json`).*

---

## Environment Setup & Reproducibility

```bash
git clone https://github.com/Alizjahan/Joint-Random-Forest-AAV-Vasculitis-Paper.git
cd Joint-Random-Forest-AAV-Vasculitis-Paper
pip install -r requirements.txt
```

### Quick Usage (Python Module)

```python
from src import BivariateJointRandomForest

model = BivariateJointRandomForest(
    n_trees=150,
    max_depth=5,
    min_samples_leaf=4,
    max_features=0.6,
    subsample=0.8,
    weight_y=2.0,
    random_state=42,
)
model.fit(X_train, z_train, y_train)
model.calibrate_cutpoints(X_val, y_val)

egfr_pred = model.predict_z(X_test)
bvas_pred = model.predict_y(X_test)
```

### Interactive Notebook

Open `notebooks/JointRF_AAV_Analysis.ipynb` — all markdown cells are in formal English and core model classes are imported directly from `src/joint_random_forest.py`.

---

## Data Source

This work analyzes the curated clinical and targeted proteomic cohort from:

> Jerke, U., Kirchner, M., Bartolomaeus, T. U. P., et al. (2026). *Towards a proteomic plasma biomarker panel for diagnosing vasculitis remission*. **Nature Communications**, 17:6825. DOI: `10.1038/s41467-026-75755-6`  
> Raw proteomics data: ProteomeXchange / PRIDE (`PXD079232`).

---

## Authors & Supervision

| Role | Name | Affiliation |
| :--- | :--- | :--- |
| Author | **Alireza Jahanbakhsh** (`@Alizjahan`) | M.Sc. Student in Data Science, Shahid Beheshti University, Tehran, Iran |
| Author | **Ehsan Shahbazi** (`@EhsanShahbazii`) | M.Sc. Student in Data Science, Shahid Beheshti University, Tehran, Iran |
| Supervisor & Corresponding Author | [**Prof. Ehsan Bahrami Samani**](https://scholar.google.com/citations?user=P4blMhIAAAAJ&hl=en) ([Google Scholar](https://scholar.google.com/citations?user=P4blMhIAAAAJ&hl=en)) | Professor of Statistics, Shahid Beheshti University, Tehran, Iran |

---

## License

This project is released under the [MIT License](LICENSE).
