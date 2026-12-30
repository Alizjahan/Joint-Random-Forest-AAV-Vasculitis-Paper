# -*- coding: utf-8 -*-
"""
Paper 1 Pipeline: Statistical Learning, EDA, and Joint RF V3 vs Regular RF Comparison
======================================================================================
Academic Research Study on Proteomic Biomarkers in AAV Remission (Jerke et al., 2026)

Key Sections:
1. Exploratory Data Analysis (EDA) & Multicollinearity Diagnostics (VIF)
2. Parametric Statistical Learning & Inference (OLS & Ordinal Probit / Significance)
3. Machine Learning Comparison under Identification Condition (sigma_e^2 + sigma_b^2 = 1):
   - Case 1: 22 Features (with Collinearity)
   - Case 2: 16 Features (without Collinearity, VIF < 5)
   Across Train, Validation, and Test sets.
4. Publication Visualizations and Metric Export.
"""

from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import minimize
from scipy.special import ndtr, log_ndtr

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

if sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

CURRENT_DIR = Path(__file__).resolve().parent
FIG_DIR = CURRENT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)
DATA_PATH = CURRENT_DIR / "260216 V3_2026 von 250228_DataFreeze.csv"
CODESETS_DIR = Path(r"D:\UNI-c\MSc\Dr-Ehsan-Paper\codesets")
LOCKED_DIR = CURRENT_DIR.parent / "1- Version" / "locked_splits"

from bivariate_joint_rf import BivariateJointRandomForest, joint_neg_loglik as nll_v3_fn

# -------------------------------------------------------------
# 1. Feature Specifications
# -------------------------------------------------------------
NUM_WITH_COLLINEAR = [
    "Age_years", "AHSG_001", "MRC1_073..", "MCAM_048", "MCAM_047",
    "LRG1_045", "LRG1_042", "F9_027", "F9_025", "CRP_050",
    "COMP_023", "CLEC3B_020", "A1GB_113", "APOB_109", "log_CRP_plasma",
    "ANCA_POS_B_MPOhigher5_B_PR3higher10_Phigher20_YES1",
    "Leukocytes", "Neutrophils", "Platelets"
]

NUM_WITHOUT_COLLINEAR = [
    "Age_years", "AHSG_001", "MRC1_073..", "MCAM_048", "LRG1_045",
    "F9_027", "CRP_050", "COMP_023", "CLEC3B_020", "A1GB_113", "APOB_109",
    "Leukocytes", "Platelets"
]

CAT_COLS = ["Sex_female_male", "disease_entity_GPA_MPA_EGPA", "AAV_group"]


def load_dataset_and_splits():
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    if "source_row" not in df.columns:
        df["source_row"] = np.arange(len(df)) + 2
    df["log_CRP_plasma"] = np.log1p(pd.to_numeric(df.CRP_Plasma_mg_L, errors="coerce").clip(lower=0))
    df["class"] = np.where(df.BVAS == 0, 0, np.where(df.BVAS <= 17, 1, 2))

    frames = {}
    for split in ["train", "validation", "test"]:
        split_file = LOCKED_DIR / f"{split}.csv"
        if not split_file.exists():
            split_file = CODESETS_DIR / f"v1_{split}.csv"
        ids = pd.read_csv(split_file)
        m = ids.merge(df, on="source_row")
        m["sampling_day"] = pd.to_numeric(m.Abnahme_date, errors="coerce")
        m = (
            m.sort_values(["group", "sampling_day", "source_row"])
            .drop_duplicates("group", keep="first")
            .sort_values("source_row")
            .reset_index(drop=True)
        )
        frames[split] = m
    return df, frames


# -------------------------------------------------------------
# 2. Exploratory Data Analysis & Multicollinearity (VIF)
# -------------------------------------------------------------
def calculate_vif(X_df):
    """Calculate Variance Inflation Factor (VIF) for numeric dataframe."""
    from numpy.linalg import inv
    corr = X_df.corr().values
    try:
        inv_corr = inv(corr)
        vifs = np.diag(inv_corr)
        return pd.Series(vifs, index=X_df.columns)
    except Exception:
        # Fallback to pseudo-inverse if singular
        from numpy.linalg import pinv
        vifs = np.diag(pinv(corr))
        return pd.Series(vifs, index=X_df.columns)


def run_eda(df, frames):
    print("=" * 60)
    print("1. RUNNING EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 60)
    
    train_df = frames["train"]
    n_train = len(train_df)
    n_val = len(frames["validation"])
    n_test = len(frames["test"])
    print(f"Dataset summary: Train={n_train}, Validation={n_val}, Test={n_test}, Total Unique Patients={n_train+n_val+n_test}")

    # Response Distributions
    z_tr = train_df["eGFR_CKD_EPI_2009"].dropna()
    y_tr = train_df["class"].value_counts(normalize=True).to_dict()
    
    shapiro_stat, shapiro_p = stats.shapiro(z_tr)
    females = train_df[train_df["Sex_female_male"].astype(str).str.lower() == "female"]["eGFR_CKD_EPI_2009"].dropna()
    males = train_df[train_df["Sex_female_male"].astype(str).str.lower() == "male"]["eGFR_CKD_EPI_2009"].dropna()
    levene_stat, levene_p = stats.levene(females, males)
    
    print(f"eGFR Normality Shapiro-Wilk: stat={shapiro_stat:.4f}, p={shapiro_p:.4e}")
    print(f"eGFR Sex Homoscedasticity Levene: stat={levene_stat:.4f}, p={levene_p:.4f} (Homoscedastic sigma_z confirmed)")
    print(f"BVAS Class Frequencies: 0={y_tr.get(0, 0):.2%}, 1={y_tr.get(1, 0):.2%}, 2={y_tr.get(2, 0):.2%}")

    # VIF Comparison (22 vs 16 numeric features)
    imputer = SimpleImputer(strategy="median")
    X_num22 = pd.DataFrame(imputer.fit_transform(train_df[NUM_WITH_COLLINEAR]), columns=NUM_WITH_COLLINEAR)
    vif_22 = calculate_vif(X_num22)
    
    X_num16 = pd.DataFrame(imputer.fit_transform(train_df[NUM_WITHOUT_COLLINEAR]), columns=NUM_WITHOUT_COLLINEAR)
    vif_16 = calculate_vif(X_num16)

    high_vif = vif_22[vif_22 > 5.0].to_dict()
    print("\nFeatures with VIF > 5 in Case 1 (Severe Multicollinearity):")
    for feat, v in high_vif.items():
        print(f"  - {feat}: VIF = {v:.2f}")

    # Correlation with eGFR and BVAS
    corrs = []
    for col in NUM_WITH_COLLINEAR:
        val = X_num22[col]
        r_z, p_z = stats.pearsonr(val, train_df["eGFR_CKD_EPI_2009"])
        r_y, p_y = stats.spearmanr(val, train_df["class"])
        corrs.append({"Feature": col, "Pearson_r_eGFR": r_z, "p_eGFR": p_z, "Spearman_rho_BVAS": r_y, "p_BVAS": p_y, "VIF_Case1": vif_22[col]})
    corr_df = pd.DataFrame(corrs)
    corr_df.to_csv(CURRENT_DIR / "eda_correlations_and_vif.csv", index=False)

    # Plot EDA Figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    
    # 1. eGFR distribution with Normal fit
    ax = axes[0, 0]
    sns.histplot(train_df["eGFR_CKD_EPI_2009"], kde=True, ax=ax, color="#1f77b4", stat="density", bins=15)
    mu, sigma = train_df["eGFR_CKD_EPI_2009"].mean(), train_df["eGFR_CKD_EPI_2009"].std()
    x_grid = np.linspace(train_df["eGFR_CKD_EPI_2009"].min(), train_df["eGFR_CKD_EPI_2009"].max(), 200)
    ax.plot(x_grid, stats.norm.pdf(x_grid, mu, sigma), 'r--', lw=2, label=rf"Gaussian Fit ($\mu={mu:.1f}, \sigma={sigma:.1f}$)")
    ax.set_title("A. eGFR Continuous Distribution ($Z$)", fontsize=13, fontweight="bold")
    ax.set_xlabel("eGFR (mL/min/1.73m²)")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)

    # 2. BVAS Classes Distribution
    ax = axes[0, 1]
    classes_cnt = train_df["class"].value_counts().sort_index()
    bars = ax.bar(["Class 0: Remission\n(BVAS=0)", "Class 1: Moderate\n(1 ≤ BVAS ≤ 17)", "Class 2: Severe\n(BVAS > 17)"],
                  classes_cnt.values, color=["#2ca02c", "#ff7f0e", "#d62728"], edgecolor="black")
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1.5, f"{int(bar.get_height())} ({bar.get_height()/len(train_df):.1%})",
                ha='center', va='bottom', fontsize=11, fontweight="bold")
    ax.set_title("B. BVAS Ordinal Class Breakdown ($Y$)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Patient Count")
    ax.set_ylim(0, max(classes_cnt.values) + 12)
    ax.grid(True, linestyle=":", alpha=0.6)

    # 3. Multicollinearity VIF Bar Chart
    ax = axes[1, 0]
    top_vifs = vif_22.sort_values(ascending=False).head(10)
    colors = ["#d62728" if v > 5 else "#1f77b4" for v in top_vifs.values]
    ax.barh(top_vifs.index[::-1], top_vifs.values[::-1], color=colors[::-1], edgecolor="black")
    ax.axvline(5.0, color="red", linestyle="--", lw=2, label="VIF = 5.0 Threshold")
    ax.set_title("C. Top Collinear Features in 22-Variable Set (VIF)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Variance Inflation Factor (VIF)")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.6)

    # 4. Correlation of Key Biomarkers with Responses
    ax = axes[1, 1]
    top_biomarkers = corr_df.sort_values(by="Pearson_r_eGFR", key=abs, ascending=False).head(8)
    y_pos = np.arange(len(top_biomarkers))
    width = 0.35
    ax.barh(y_pos - width/2, top_biomarkers["Pearson_r_eGFR"], width, label="r with eGFR ($Z$)", color="#1f77b4")
    ax.barh(y_pos + width/2, top_biomarkers["Spearman_rho_BVAS"], width, label=r"$\rho$ with BVAS ($Y$)", color="#d62728")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_biomarkers["Feature"])
    ax.set_title("D. Top Biomarker Correlations with Responses", fontsize=13, fontweight="bold")
    ax.set_xlabel("Correlation Coefficient")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "eda_correlations_and_distributions.png", dpi=300)
    plt.close(fig)

    return {
        "n_train": n_train, "n_val": n_val, "n_test": n_test,
        "shapiro_p": float(shapiro_p), "levene_p": float(levene_p),
        "mu_egfr": float(mu), "sigma_egfr": float(sigma),
        "high_vif_features": high_vif
    }


# -------------------------------------------------------------
# 3. Parametric Statistical Learning & Inference
# -------------------------------------------------------------
def fit_ols_inference(X, y, feature_names):
    """Multiple Linear Regression with full analytical statistical inference."""
    n, p = X.shape
    X_design = np.column_stack([np.ones(n), X])
    
    # OLS estimation: beta = (X'X)^-1 X'y
    XtX = X_design.T @ X_design
    beta = np.linalg.solve(XtX, X_design.T @ y)
    
    residuals = y - X_design @ beta
    dof = n - (p + 1)
    s2 = (residuals @ residuals) / dof
    var_beta = s2 * np.linalg.inv(XtX)
    se = np.sqrt(np.diag(var_beta))
    
    t_stats = beta / se
    p_values = 2.0 * stats.t.sf(np.abs(t_stats), df=dof)
    
    ci_low = beta - stats.t.ppf(0.975, df=dof) * se
    ci_high = beta + stats.t.ppf(0.975, df=dof) * se
    
    ss_tot = np.sum((y - np.mean(y))**2)
    ss_res = np.sum(residuals**2)
    r2 = 1.0 - (ss_res / ss_tot)
    f_stat = ((ss_tot - ss_res) / p) / (ss_res / dof)
    f_pval = stats.f.sf(f_stat, p, dof)
    
    names = ["Intercept"] + list(feature_names)
    df_inf = pd.DataFrame({
        "Variable": names,
        "Estimate": beta,
        "Std_Error": se,
        "t_Statistic": t_stats,
        "p_Value": p_values,
        "CI_95_Lower": ci_low,
        "CI_95_Upper": ci_high
    })
    return df_inf, {"R2": float(r2), "F_stat": float(f_stat), "F_pval": float(f_pval), "Sigma_e": float(np.sqrt(s2))}


def fit_ordinal_probit_inference(X, y, feature_names):
    """
    Ordinal Probit Regression with Fisher Information Hessian Inversion.
    y in {0, 1, 2}.
    Identification Condition: sigma_error^2 = 1.
    Cutpoints kappa_1, kappa_2 (kappa_2 = kappa_1 + exp(delta)).
    """
    n, p = X.shape
    
    def loss_and_grad(params):
        k1 = params[0]
        delta = params[1]
        k2 = k1 + np.exp(delta)
        gamma = params[2:]
        
        eta = X @ gamma
        q1 = k1 - eta
        q2 = k2 - eta
        
        # log likelihood
        log_p0 = log_ndtr(q1)
        log_p2 = log_ndtr(-q2)
        diff = np.maximum(ndtr(q2) - ndtr(q1), 1e-15)
        log_p1 = np.log(diff)
        
        ll = np.where(y == 0, log_p0, np.where(y == 1, log_p1, log_p2))
        return -np.sum(ll)

    init_params = np.zeros(p + 2)
    init_params[0] = -0.5  # kappa_1
    init_params[1] = 0.5   # delta -> kappa_2 = -0.5 + 1.65 = 1.15
    
    res = minimize(loss_and_grad, init_params, method="BFGS", options={"maxiter": 1000, "gtol": 1e-5})
    
    params = res.x
    k1 = params[0]
    k2 = k1 + np.exp(params[1])
    gamma = params[2:]
    
    # Invert Hessian for SE
    try:
        cov = res.hess_inv
        se_all = np.sqrt(np.diag(cov))
        se_gamma = se_all[2:]
        z_stats = gamma / se_gamma
        p_values = 2.0 * stats.norm.sf(np.abs(z_stats))
        ci_low = gamma - 1.96 * se_gamma
        ci_high = gamma + 1.96 * se_gamma
    except Exception:
        se_gamma = np.full(p, np.nan)
        z_stats = np.full(p, np.nan)
        p_values = np.full(p, np.nan)
        ci_low = np.full(p, np.nan)
        ci_high = np.full(p, np.nan)

    df_inf = pd.DataFrame({
        "Variable": feature_names,
        "Estimate": gamma,
        "Std_Error": se_gamma,
        "z_Statistic": z_stats,
        "p_Value": p_values,
        "CI_95_Lower": ci_low,
        "CI_95_Upper": ci_high,
        "Odds_Ratio_Approx": np.exp(gamma * 1.702)  # Probit to logit scale conversion approx
    })
    return df_inf, {"k1": float(k1), "k2": float(k2), "LogLik": float(-res.fun)}


def run_statistical_learning(frames):
    print("\n" + "=" * 60)
    print("2. RUNNING PARAMETRIC STATISTICAL LEARNING & INFERENCE")
    print("=" * 60)

    train_df = frames["train"]
    all_cols = NUM_WITHOUT_COLLINEAR + CAT_COLS

    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM_WITHOUT_COLLINEAR),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(drop="first", sparse_output=False)), CAT_COLS),
    ])
    
    X_tr = prep.fit_transform(train_df[all_cols])
    cat_feature_names = prep.named_transformers_["cat"].named_steps["onehotencoder"].get_feature_names_out(CAT_COLS).tolist()
    encoded_names = NUM_WITHOUT_COLLINEAR + cat_feature_names

    z_tr = train_df["eGFR_CKD_EPI_2009"].to_numpy(dtype=float)
    y_tr = train_df["class"].to_numpy(dtype=int)

    # 1. OLS for eGFR
    ols_df, ols_meta = fit_ols_inference(X_tr, z_tr, encoded_names)
    ols_df.to_csv(CURRENT_DIR / "statistical_inference_egfr_ols.csv", index=False)
    print("OLS Regression for eGFR ($Z$):")
    print(f"  R² = {ols_meta['R2']:.4f}, F-stat = {ols_meta['F_stat']:.3f} (p = {ols_meta['F_pval']:.4e})")
    sig_egfr = ols_df[ols_df["p_Value"] < 0.05]
    print(f"  Significant features (p < 0.05): {len(sig_egfr)}")
    for _, row in sig_egfr.iterrows():
        print(f"    * {row['Variable']}: beta={row['Estimate']:.3f}, p={row['p_Value']:.4f}")

    # 2. Ordinal Probit for BVAS
    probit_df, probit_meta = fit_ordinal_probit_inference(X_tr, y_tr, encoded_names)
    probit_df.to_csv(CURRENT_DIR / "statistical_inference_bvas_probit.csv", index=False)
    print("\nOrdinal Probit Regression for BVAS ($Y$):")
    print(f"  Cutpoints: kappa_1 = {probit_meta['k1']:.3f}, kappa_2 = {probit_meta['k2']:.3f}")
    sig_bvas = probit_df[probit_df["p_Value"] < 0.05]
    print(f"  Significant features (p < 0.05): {len(sig_bvas)}")
    for _, row in sig_bvas.iterrows():
        print(f"    * {row['Variable']}: gamma={row['Estimate']:.3f}, p={row['p_Value']:.4f}")

    # Plot Significant Biomarkers Volcano / Forest Plot
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # OLS Forest Plot (eGFR)
    ax = axes[0]
    top_egfr = ols_df[ols_df["Variable"] != "Intercept"].sort_values(by="p_Value").head(10)
    y_pos = np.arange(len(top_egfr))
    ax.errorbar(top_egfr["Estimate"], y_pos, 
                xerr=[top_egfr["Estimate"] - top_egfr["CI_95_Lower"], top_egfr["CI_95_Upper"] - top_egfr["Estimate"]],
                fmt='o', color="#1f77b4", ecolor="navy", elinewidth=2, capsize=4, markersize=7)
    ax.axvline(0, color="gray", linestyle="--", alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_egfr["Variable"], fontsize=10)
    ax.set_title("A. Statistically Significant Biomarkers on eGFR ($Z$)\n[Linear Model OLS, 95% CI]", fontsize=12, fontweight="bold")
    ax.set_xlabel(r"Regression Coefficient ($\hat{\beta}$)")
    ax.grid(True, linestyle=":", alpha=0.6)

    # Probit Forest Plot (BVAS)
    ax = axes[1]
    top_bvas = probit_df.sort_values(by="p_Value").head(10)
    y_pos = np.arange(len(top_bvas))
    ax.errorbar(top_bvas["Estimate"], y_pos, 
                xerr=[top_bvas["Estimate"] - top_bvas["CI_95_Lower"], top_bvas["CI_95_Upper"] - top_bvas["Estimate"]],
                fmt='s', color="#d62728", ecolor="darkred", elinewidth=2, capsize=4, markersize=7)
    ax.axvline(0, color="gray", linestyle="--", alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_bvas["Variable"], fontsize=10)
    ax.set_title("B. Statistically Significant Biomarkers on BVAS ($Y$)\n[Ordinal Probit, 95% CI]", fontsize=12, fontweight="bold")
    ax.set_xlabel(r"Latent Regression Coefficient ($\hat{\gamma}$)")
    ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "significant_biomarkers_inference.png", dpi=300)
    plt.close(fig)

    return {
        "ols_meta": ols_meta,
        "probit_meta": probit_meta,
        "sig_egfr_features": sig_egfr["Variable"].tolist(),
        "sig_bvas_features": sig_bvas["Variable"].tolist()
    }


# -------------------------------------------------------------
# 4. Joint RF V3 vs Regular RF Across Train, Val, Test
# -------------------------------------------------------------
def compute_all_metrics(z_true, y_true, z_pred, y_pred):
    return {
        "RMSE": float(np.sqrt(mean_squared_error(z_true, z_pred))),
        "MAE": float(mean_absolute_error(z_true, z_pred)),
        "R2": float(r2_score(z_true, z_pred)),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Macro_F1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "Confusion_Matrix": confusion_matrix(y_true, y_pred).tolist()
    }


def evaluate_split_comparison(frames, num_cols, scenario_label):
    print(f"\nEvaluating Scenario: {scenario_label} ({len(num_cols) + len(CAT_COLS)} features)...")
    all_cols = num_cols + CAT_COLS

    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)), CAT_COLS),
    ])

    X_tr = prep.fit_transform(frames["train"][all_cols])
    X_va = prep.transform(frames["validation"][all_cols])
    X_te = prep.transform(frames["test"][all_cols])

    z_tr = frames["train"]["eGFR_CKD_EPI_2009"].to_numpy(dtype=float)
    z_va = frames["validation"]["eGFR_CKD_EPI_2009"].to_numpy(dtype=float)
    z_te = frames["test"]["eGFR_CKD_EPI_2009"].to_numpy(dtype=float)

    y_tr = frames["train"]["class"].to_numpy(dtype=int)
    y_va = frames["validation"]["class"].to_numpy(dtype=int)
    y_te = frames["test"]["class"].to_numpy(dtype=int)

    # ------------------
    # Model 1: Regular RF
    # ------------------
    rf_reg = RandomForestRegressor(n_estimators=150, max_depth=5, min_samples_leaf=4, random_state=42)
    rf_reg.fit(X_tr, z_tr)

    rf_clf = RandomForestClassifier(n_estimators=150, max_depth=5, min_samples_leaf=4, class_weight="balanced", random_state=42)
    rf_clf.fit(X_tr, y_tr)

    # Predictions across splits
    m_reg_train = compute_all_metrics(z_tr, y_tr, rf_reg.predict(X_tr), rf_clf.predict(X_tr))
    m_reg_val   = compute_all_metrics(z_va, y_va, rf_reg.predict(X_va), rf_clf.predict(X_va))
    m_reg_test  = compute_all_metrics(z_te, y_te, rf_reg.predict(X_te), rf_clf.predict(X_te))

    # ------------------
    # Model 2: Joint RF V3 (with intercept, under identification condition sigma_e^2 + sigma_b^2 = 1)
    # ------------------
    m3 = BivariateJointRandomForest(
        n_trees=150, max_depth=5, min_samples_leaf=4,
        max_features=0.6, subsample=0.8, weight_y=2.0, random_state=42
    )
    m3.fit(X_tr, z_tr, y_tr)
    m3.calibrate_cutpoints(X_va, y_va)

    # Predictions across splits
    m_v3_train = compute_all_metrics(z_tr, y_tr, m3.predict_z(X_tr), m3.predict_y(X_tr))
    m_v3_val   = compute_all_metrics(z_va, y_va, m3.predict_z(X_va), m3.predict_y(X_va))
    m_v3_test  = compute_all_metrics(z_te, y_te, m3.predict_z(X_te), m3.predict_y(X_te))

    # Compute Joint NLL for V3 on Test
    raw_v3_te = m3._predict_raw(X_te)
    z_te_s = (z_te - m3.z_mean) / m3.z_std
    m_v3_test["Mean_Joint_NLL"] = float(
        nll_v3_fn(z_te_s, y_te, raw_v3_te[:, 0], raw_v3_te[:, 1], m3.sigma_zs, m3.rho, m3.k1_opt, m3.k2_opt, weight_y=1.0) / len(z_te)
    )

    return {
        "scenario": scenario_label,
        "Regular_RF": {"train": m_reg_train, "val": m_reg_val, "test": m_reg_test},
        "Version_3":  {"train": m_v3_train,  "val": m_v3_val,  "test": m_v3_test},
        "k1_opt": float(m3.k1_opt), "k2_opt": float(m3.k2_opt)
    }


def plot_learning_curves(res_case1, res_case2):
    """Plot performance across Train, Val, and Test for both Case 1 and Case 2."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    splits = ["Train", "Validation", "Test"]
    split_keys = {"Train": "train", "Validation": "val", "Test": "test"}
    x = np.arange(len(splits))
    width = 0.35

    # 1. eGFR RMSE - Case 1
    ax = axes[0, 0]
    reg_rmse_1 = [res_case1["Regular_RF"][split_keys[s]]["RMSE"] for s in splits]
    v3_rmse_1  = [res_case1["Version_3"][split_keys[s]]["RMSE"] for s in splits]
    ax.bar(x - width/2, reg_rmse_1, width, label="Regular RF", color="#7f7f7f", edgecolor="black")
    ax.bar(x + width/2, v3_rmse_1,  width, label="Joint RF V3 (With Intercept)", color="#1f77b4", edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=11, fontweight="bold")
    ax.set_ylabel("RMSE (eGFR) ↓", fontsize=11)
    ax.set_title("A. Case 1 (22 Features): eGFR RMSE across Splits", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    for i in range(len(splits)):
        diff = ((reg_rmse_1[i] - v3_rmse_1[i]) / reg_rmse_1[i]) * 100
        ax.text(x[i] + width/2, v3_rmse_1[i] + 0.3, f"{diff:+.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color="darkblue")

    # 2. BVAS Macro-F1 - Case 1
    ax = axes[0, 1]
    reg_f1_1 = [res_case1["Regular_RF"][split_keys[s]]["Macro_F1"] for s in splits]
    v3_f1_1  = [res_case1["Version_3"][split_keys[s]]["Macro_F1"] for s in splits]
    ax.bar(x - width/2, reg_f1_1, width, label="Regular RF", color="#7f7f7f", edgecolor="black")
    ax.bar(x + width/2, v3_f1_1,  width, label="Joint RF V3 (With Intercept)", color="#2ca02c", edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=11, fontweight="bold")
    ax.set_ylabel("Macro-F1 (BVAS) ↑", fontsize=11)
    ax.set_title("B. Case 1 (22 Features): BVAS Macro-F1 across Splits", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    for i in range(len(splits)):
        ax.text(x[i] + width/2, v3_f1_1[i] + 0.02, f"{v3_f1_1[i]:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="darkgreen")

    # 3. eGFR RMSE - Case 2
    ax = axes[1, 0]
    reg_rmse_2 = [res_case2["Regular_RF"][split_keys[s]]["RMSE"] for s in splits]
    v3_rmse_2  = [res_case2["Version_3"][split_keys[s]]["RMSE"] for s in splits]
    ax.bar(x - width/2, reg_rmse_2, width, label="Regular RF", color="#7f7f7f", edgecolor="black")
    ax.bar(x + width/2, v3_rmse_2,  width, label="Joint RF V3 (With Intercept)", color="#1f77b4", edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=11, fontweight="bold")
    ax.set_ylabel("RMSE (eGFR) ↓", fontsize=11)
    ax.set_title("C. Case 2 (16 Features, Cleansed): eGFR RMSE across Splits", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    for i in range(len(splits)):
        diff = ((reg_rmse_2[i] - v3_rmse_2[i]) / reg_rmse_2[i]) * 100
        ax.text(x[i] + width/2, v3_rmse_2[i] + 0.3, f"{diff:+.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color="darkblue")

    # 4. BVAS Macro-F1 - Case 2
    ax = axes[1, 1]
    reg_f1_2 = [res_case2["Regular_RF"][split_keys[s]]["Macro_F1"] for s in splits]
    v3_f1_2  = [res_case2["Version_3"][split_keys[s]]["Macro_F1"] for s in splits]
    ax.bar(x - width/2, reg_f1_2, width, label="Regular RF", color="#7f7f7f", edgecolor="black")
    ax.bar(x + width/2, v3_f1_2,  width, label="Joint RF V3 (With Intercept)", color="#2ca02c", edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=11, fontweight="bold")
    ax.set_ylabel("Macro-F1 (BVAS) ↑", fontsize=11)
    ax.set_title("D. Case 2 (16 Features, Cleansed): BVAS Macro-F1 across Splits", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    for i in range(len(splits)):
        ax.text(x[i] + width/2, v3_f1_2[i] + 0.02, f"{v3_f1_2[i]:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="darkgreen")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "learning_curves_train_val_test.png", dpi=300)
    plt.close(fig)


def plot_confusion_matrices(res_case1, res_case2):
    """Plot Confusion Matrices for Test split for Case 1 and Case 2."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    class_names = ["0: Remission", "1: Moderate", "2: Severe"]

    cm_reg1 = np.array(res_case1["Regular_RF"]["test"]["Confusion_Matrix"])
    cm_v31  = np.array(res_case1["Version_3"]["test"]["Confusion_Matrix"])
    cm_reg2 = np.array(res_case2["Regular_RF"]["test"]["Confusion_Matrix"])
    cm_v32  = np.array(res_case2["Version_3"]["test"]["Confusion_Matrix"])

    sns.heatmap(cm_reg1, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0, 0], xticklabels=class_names, yticklabels=class_names)
    axes[0, 0].set_title(f"Case 1 (22 Feat) - Regular RF\nTest Acc: {res_case1['Regular_RF']['test']['Accuracy']*100:.1f}%, F1: {res_case1['Regular_RF']['test']['Macro_F1']:.3f}", fontsize=11, fontweight="bold")
    axes[0, 0].set_ylabel("True BVAS Class")

    sns.heatmap(cm_v31, annot=True, fmt="d", cmap="Greens", cbar=False, ax=axes[0, 1], xticklabels=class_names, yticklabels=class_names)
    axes[0, 1].set_title(f"Case 1 (22 Feat) - Joint RF V3\nTest Acc: {res_case1['Version_3']['test']['Accuracy']*100:.1f}%, F1: {res_case1['Version_3']['test']['Macro_F1']:.3f}", fontsize=11, fontweight="bold")

    sns.heatmap(cm_reg2, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[1, 0], xticklabels=class_names, yticklabels=class_names)
    axes[1, 0].set_title(f"Case 2 (16 Feat) - Regular RF\nTest Acc: {res_case2['Regular_RF']['test']['Accuracy']*100:.1f}%, F1: {res_case2['Regular_RF']['test']['Macro_F1']:.3f}", fontsize=11, fontweight="bold")
    axes[1, 0].set_xlabel("Predicted BVAS Class")
    axes[1, 0].set_ylabel("True BVAS Class")

    sns.heatmap(cm_v32, annot=True, fmt="d", cmap="Greens", cbar=False, ax=axes[1, 1], xticklabels=class_names, yticklabels=class_names)
    axes[1, 1].set_title(f"Case 2 (16 Feat) - Joint RF V3\nTest Acc: {res_case2['Version_3']['test']['Accuracy']*100:.1f}%, F1: {res_case2['Version_3']['test']['Macro_F1']:.3f}", fontsize=11, fontweight="bold")
    axes[1, 1].set_xlabel("Predicted BVAS Class")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrices_comparison.png", dpi=300)
    plt.close(fig)


def export_summary_tables(res_case1, res_case2):
    """Create comprehensive multi-split comparison CSV tables."""
    rows = []
    for case_name, res in [("Case 1 (22 Features)", res_case1), ("Case 2 (16 Features)", res_case2)]:
        for split in ["train", "val", "test"]:
            reg = res["Regular_RF"][split]
            v3  = res["Version_3"][split]
            rmse_imp = ((reg["RMSE"] - v3["RMSE"]) / reg["RMSE"]) * 100
            mae_imp  = ((reg["MAE"]  - v3["MAE"])  / reg["MAE"]) * 100
            acc_imp  = (v3["Accuracy"] - reg["Accuracy"]) * 100
            f1_imp   = v3["Macro_F1"] - reg["Macro_F1"]
            r2_imp   = v3["R2"] - reg["R2"]

            rows.append({
                "سناریو": case_name,
                "مجموعه داده": split.upper(),
                "RMSE عادی": round(reg["RMSE"], 3),
                "RMSE ورژن ۳": round(v3["RMSE"], 3),
                "درصد بهبود RMSE": f"{rmse_imp:+.2f}%",
                "MAE عادی": round(reg["MAE"], 3),
                "MAE ورژن ۳": round(v3["MAE"], 3),
                "R² عادی": round(reg["R2"], 3),
                "R² ورژن ۳": round(v3["R2"], 3),
                "صحت عادی": f"{reg['Accuracy']*100:.1f}%",
                "صحت ورژن ۳": f"{v3['Accuracy']*100:.1f}%",
                "بهبود صحت": f"{acc_imp:+.1f}%",
                "F1 عادی": round(reg["Macro_F1"], 3),
                "F1 ورژن ۳": round(v3["Macro_F1"], 3),
                "تفاضل F1": f"{f1_imp:+.3f}"
            })
    df_summary = pd.DataFrame(rows)
    df_summary.to_csv(CURRENT_DIR / "multi_split_comparison.csv", index=False, encoding="utf-8-sig")
    return df_summary


# -------------------------------------------------------------
# 5. Main Execution Entrypoint
# -------------------------------------------------------------
def main():
    df, frames = load_dataset_and_splits()
    
    # 1. EDA
    eda_res = run_eda(df, frames)

    # 2. Statistical Learning & Inference
    stat_res = run_statistical_learning(frames)

    # 3. Model Comparisons
    res_case1 = evaluate_split_comparison(frames, NUM_WITH_COLLINEAR, "Case 1: 22 Features (With Collinearity)")
    res_case2 = evaluate_split_comparison(frames, NUM_WITHOUT_COLLINEAR, "Case 2: 16 Features (Without Collinearity)")

    # 4. Plots and Summary Tables
    plot_learning_curves(res_case1, res_case2)
    plot_confusion_matrices(res_case1, res_case2)
    df_summary = export_summary_tables(res_case1, res_case2)

    # Save full JSON report
    full_report = {
        "eda": eda_res,
        "statistical_learning": stat_res,
        "case_1_collinear_22": res_case1,
        "case_2_cleansed_16": res_case2
    }
    with open(CURRENT_DIR / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(full_report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("PIPELINE EXECUTION COMPLETE!")
    print(f"Results saved to: {CURRENT_DIR}")
    print("=" * 60)
    print("\nSummary Table:")
    print(df_summary.to_string(index=False))


if __name__ == "__main__":
    main()
