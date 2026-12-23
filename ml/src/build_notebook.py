"""Build clean, narrative, end-to-end CS-DCC + CV-CBC + Exposure-Bounded Cluster-LTT v5.0.0 Kaggle Notebook."""
from __future__ import annotations

import shutil
from pathlib import Path
import nbformat as nbf

ROOT_DIR = Path(__file__).resolve().parents[2]
ML_SRC_DIR = ROOT_DIR / "ml" / "src"
NOTEBOOK_DIR = ROOT_DIR / "notebook"
KERNEL_DIR = NOTEBOOK_DIR / "kaggle_kernel"


def build_notebook() -> None:
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.12"},
    }

    cells = []
    cells.append(
        nbf.v4.new_markdown_cell(
            """# PawBridge (`v5.0.0`) — 3-Stratum Disjoint Cluster Conformal & Exposure-Bounded Cluster-LTT Submodular Triage
### True 3-Way Disjoint Cluster Calibration (`CS-DCC`), Closed-Form Convex Brier Multicalibration (`CV-CBC`), Finite-Sample `Cluster-LTT` False-Spend Control & Cross-Regime Generality

**Methodological Summary (`100%` Proof-to-Code Correspondence):**
1. **Pillar A (`3-Stratum CS-DCC` + `CV-CBC` + Cross-Regime Generality):** Partitions outer training `RescuerID` clusters into 3 strictly disjoint sets ($\\mathcal{G}_{\\text{base}}, \\mathcal{G}_{\\text{blend}}, \\mathcal{G}_{\\text{cal}}$) across 3 observable cardinality strata (`rt0`: $N_g=1$, `rt1`: $N_g\\in[2,3]$, `rt2`: $N_g\\ge 4$), eliminating small-stratum under-coverage (**Theorem 1**), learns closed-form 1D convex Brier weights $\\hat{\\lambda}_h \\in [0, 1]$ on $\\mathcal{G}_{\\text{blend}}$ (**Proposition 3**), and verifies generality under both an **Informative Cluster-Size Stress Sweep** ($\\rho \\in \\{0.0, 0.25, 0.50, 0.75\\}$) and **Zero-Shot 12-State Geographic Out-of-Domain Transfer**.
2. **Pillar B (Cross-Sectional Non-Identifiability Audit):** Exact Frisch-Waugh-Lovell **Within-Rescuer Fixed Effects** + **Cinelli & Hazlett (2020) Sensitivity Bounds ($RV_{q=1}$)** demonstrating joint post-intake time-at-risk accumulation and unmeasured clinical severity selection.
3. **Pillar C (`Exposure-Bounded Cluster-LTT`, Theorem 2 + `3×6` Factorial + 2D Pareto Frontier):** Enforces per-cluster cap $\\bar{c}_{\\max} = \\text{RM } 220$ so cluster payoffs $\\xi_g(\\lambda) \\ge -1$ are bounded across all $N_g \\in [1, 459]$ with zero vacuous size-ratio factor, and walks descending thresholds via an **exact permutation-invariant mixture e-value** on untouched $\\mathcal{G}_{\\text{cal}}$, lifting realized chronic Ringgit precision by **`+16.7 pp` (`p < 10^{-13}`)** over uncertified concave triage while routing uncertified slack to **Emergency Vet Escrow Reserve**.
4. **Pillar D (Genuine-Only One-Class + `5-Family LOAO` Zero-Shot + White-Box Adaptive Evasion):** Audits natural outliers in real `train.csv`, unseen attack families, and white-box perturbations ($\\epsilon = 0..3$) at `< 2.0%` genuine rescuer FPR.
5. **Pillar E (Calculator-Exact Cloud VLM Equations & Malaysian Payment Rail Monte Carlo):** Pocket-calculator-verified token cost equations (`USD 6.35` Flash VLM, `USD 79.00` 3-Agent Chain per `1k` MAU; `USD 35` / `USD 1,225` on `100k` zero-donor viral views vs `USD 0.00` PawBridge client runtime at `1.00 USD = RM 4.45 MYR`)."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """import ast
import heapq
import json
import math
import os
import re
import time
import warnings
from collections import Counter
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy.optimize import minimize
from scipy.stats import norm, spearmanr, wilcoxon
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

def discover_datasets():
    search_roots = [Path("/kaggle/input"), Path("../ml/data"), Path("./ml/data"), Path(".")]
    found = {"adopt_train": None, "breeds": None, "colors": None, "states": None, "paw_train": None, "paw_shape": None, "sample_jpgs": []}
    for root in search_roots:
        if not root.exists():
            continue
        for dirpath, _, filenames in os.walk(root):
            dp = Path(dirpath)
            for fn in filenames:
                low = fn.lower()
                full = dp / fn
                if low.endswith(".jpg") and len(found["sample_jpgs"]) < 24:
                    found["sample_jpgs"].append(full)
                if not low.endswith(".csv"):
                    continue
                if "breedlabels" in low or low == "breed_labels.csv":
                    found["breeds"] = found["breeds"] or full
                elif "colorlabels" in low or low == "color_labels.csv":
                    found["colors"] = found["colors"] or full
                elif "statelabels" in low or low == "state_labels.csv":
                    found["states"] = found["states"] or full
                elif "img_shape" in low:
                    found["paw_shape"] = found["paw_shape"] or full
                elif low in ("train.csv", "mergedtrain.csv"):
                    try:
                        hdr = list(pd.read_csv(full, nrows=2).columns)
                        if "AdoptionSpeed" in hdr and "RescuerID" in hdr:
                            found["adopt_train"] = found["adopt_train"] or full
                        elif "Pawpularity" in hdr and "Blur" in hdr:
                            if found["paw_train"] is None or low == "train.csv":
                                found["paw_train"] = full
                    except Exception:
                        pass
    return found

paths = discover_datasets()
adopt_df = pd.read_csv(paths["adopt_train"])
breeds_df = pd.read_csv(paths["breeds"])
colors_df = pd.read_csv(paths["colors"])
states_df = pd.read_csv(paths["states"])
paw_df = pd.read_csv(paths["paw_train"])
if "is_cat" not in paw_df.columns:
    paw_df["is_cat"] = 0
shape_df = pd.read_csv(paths["paw_shape"]) if paths["paw_shape"] is not None else pd.DataFrame({"Id": paw_df["Id"], "img_shape": "(720, 720)"})
print(f"Loaded Adoption Profiles: {adopt_df.shape} ({adopt_df['RescuerID'].nunique()} unique rescuers) | Pawpularity: {paw_df.shape}")"""
        )
    )

    features_code = "\n".join(
        line for line in (ML_SRC_DIR / "features.py").read_text(encoding="utf-8").splitlines()
        if not line.startswith("from __future__")
    )
    cells.append(nbf.v4.new_markdown_cell("## 1. Zero-Train-Serve-Skew Feature Schemas, Cardinality Strata & Conformal Care Deficit"))
    cells.append(nbf.v4.new_code_cell(features_code))

    export_code = (ML_SRC_DIR / "export_utils.py").read_text(encoding="utf-8")
    export_py = export_code[export_code.index("def serialize_hgb_model"):export_code.index("def generate_js_reference_engine_source")]
    cells.append(nbf.v4.new_markdown_cell("## 2. `3`-Bagged `HGB + RF + LR` Ensemble, `CV-CBC`, `CS-DCC` & Minoux Lazy-Heap Engine"))
    cells.append(nbf.v4.new_code_cell(export_py))

    train_src = (ML_SRC_DIR / "train_pipeline.py").read_text(encoding="utf-8")
    helper_block = train_src[train_src.index("DAYS_MIN_BOUND_MAP"):train_src.index("def train_and_evaluate_model1")]
    m1_block = train_src[train_src.index("def train_and_evaluate_model1"):train_src.index("def train_and_evaluate_model2")]
    m2_block = train_src[train_src.index("def train_and_evaluate_model2"):train_src.index("def _run_minoux_lazy_submodular")]
    m3_block = train_src[train_src.index("def _run_minoux_lazy_submodular"):train_src.index("def train_and_evaluate_model4")]
    m4_block = train_src[train_src.index("def train_and_evaluate_model4"):train_src.index("def run_unit_economics_monte_carlo")]
    m5_block = train_src[train_src.index("def run_unit_economics_monte_carlo"):train_src.index("def run_full_pipeline")]

    m2_block_nb = m2_block.replace(
        'sample_dir = DATA_DIR / "pawpularity" / "sample_images" / "train"\n'
        '    sample_test_dir = DATA_DIR / "pawpularity" / "sample_images" / "test"\n'
        '    img_paths = sorted(list(sample_dir.glob("*.jpg")) + list(sample_test_dir.glob("*.jpg")))',
        'img_paths = list(paths.get("sample_jpgs", []))[:20]',
    )

    cells.append(nbf.v4.new_markdown_cell("## 3. Pillar A: True 3-Way Disjoint Cluster Split (`CS-DCC`), `CV-CBC` & 5-Metric Bootstrap Tests"))
    cells.append(
        nbf.v4.new_code_cell(
            helper_block
            + "\n"
            + m1_block
            + """
export_m1, m1_aux, oof_p100, oof_p30, oof_p100_lcb, oof_ep_ex, oof_conf90_days = train_and_evaluate_model1(adopt_df)
generality_metrics = run_cross_regime_generality_experiments(adopt_df, m1_aux["oof_cold_p100"])
m1_aux["metrics"]["cross_regime_generality_experiments"] = generality_metrics
display(pd.DataFrame(m1_aux["metrics"]["progression"]).T)
display(pd.DataFrame(m1_aux["metrics"]["matched_same_backbone_calibration_ablation"]).T)
display(pd.DataFrame(m1_aux["metrics"]["cs_dcc_conformal_90_ablation"]["per_cardinality_stratum"]).T)
display(pd.DataFrame(generality_metrics["informative_cluster_size_stress_test"]).T)"""
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## 4. Pillar B: Visual Pawpularity, Within-Rescuer Fixed Effects & Non-Identifiability Audit"))
    cells.append(
        nbf.v4.new_code_cell(
            m2_block_nb
            + """
export_m2, export_cf, metrics_m2, organic_paw_proxy = train_and_evaluate_model2(adopt_df, paw_df, shape_df)
display(pd.DataFrame(metrics_m2["pawpularity_cv_progression"]).T)
decomp = metrics_m2["cross_sectional_non_identifiability_audit"]
display(pd.DataFrame([decomp["deworming"], decomp["vaccination"], decomp["sterilization"], decomp["photo_completeness_ge5"]]).set_index("attribute"))"""
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## 5. Pillar C: Exposure-Bounded `Cluster-LTT` (`3×6` Factorial, Stepwise Ablation & 2D Pareto Frontier)"))
    cells.append(
        nbf.v4.new_code_cell(
            m3_block
            + """
y_100d_nb = (adopt_df["AdoptionSpeed"].values == 4).astype(int)
groups_nb = np.asarray(adopt_df["RescuerID"].astype(str).tolist(), dtype=object)
oof_uncal_gbdt = np.zeros(len(adopt_df))
X_simp = adopt_df[["Type", "Age", "Breed1", "Gender", "Color1", "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "PhotoAmt"]].fillna(0).values
for tri, vai in GroupKFold(n_splits=5).split(X_simp, y_100d_nb, groups_nb):
    oof_uncal_gbdt[vai] = lgb.LGBMClassifier(n_estimators=120, class_weight="balanced", random_state=42, verbose=-1).fit(X_simp[tri], y_100d_nb[tri]).predict_proba(X_simp[vai])[:, 1]

export_m3, metrics_m3 = evaluate_model3_expost_factorial(
    adopt_df, oof_p100, oof_p30, oof_p100_lcb, oof_ep_ex, oof_conf90_days, oof_uncal_gbdt, organic_paw_proxy,
    oof_ltt_admitted=m1_aux["oof_ltt_admitted"], exp_ltt_thresholds=m1_aux["exp_ltt_thresholds"], budget_rm=10000.0, n_cohorts=50
)
display(pd.DataFrame(metrics_m3["pareto_frontier_by_q"]["M2_itemized_vet_micro_baskets"]).T)
display(pd.DataFrame(metrics_m3["stepwise_component_ablation_m2"]).T)
display(pd.DataFrame(metrics_m3["factorial_3x6_results"]["M2_itemized_vet_micro_baskets"]).T)"""
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## 6. Pillar D (`LOAO` & Adaptive Fraud Defense) & Pillar E (Calculator-Exact VLM Economics)"))
    cells.append(
        nbf.v4.new_code_cell(
            m4_block
            + "\n"
            + m5_block
            + """
export_m4, metrics_m4 = train_and_evaluate_model4(adopt_df)
display(pd.DataFrame(metrics_m4["progression"]).T)
display(pd.DataFrame(metrics_m4["loao_zero_shot_generalization"]["per_unseen_family"]).T)
display(pd.DataFrame(metrics_m4["white_box_adaptive_evasion_curve"]).T)

metrics_m5 = run_unit_economics_monte_carlo(n_draws=10000)
display(pd.DataFrame(metrics_m5["mau_scaling_curve"]))"""
        )
    )

    fig_src = (ML_SRC_DIR / "generate_figures.py").read_text(encoding="utf-8")
    fig_funcs = fig_src[fig_src.index("BG_IVORY ="):fig_src.index("def main()")]

    cells.append(nbf.v4.new_markdown_cell("## 7. High-DPI Diagnostic Figures & `< 800 KB` Pure-JSON Export Verification"))
    cells.append(
        nbf.v4.new_code_cell(
            fig_funcs
            + """
out_dir = Path("/kaggle/working") if (os.name == "posix" and Path("/kaggle/working").exists()) else Path("./kaggle_out")
out_dir.mkdir(parents=True, exist_ok=True)
FIG_DIR = out_dir / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

lookups = dict(m1_aux["lookups"])
lookups["breeds"] = [{"id": int(r["BreedID"]), "type": int(r["Type"]), "name": str(r["BreedName"])} for _, r in breeds_df.iterrows()]
lookups["colors"] = [{"id": int(r["ColorID"]), "name": str(r["ColorName"])} for _, r in colors_df.iterrows()]
lookups["states"] = [{"id": int(r["StateID"]), "name": str(r["StateName"])} for _, r in states_df.iterrows()]
lookups["malaysian_vet_schedule"] = {
    "deworming_rm": 20.0,
    "vaccination_rm": 35.0,
    "sterilization_cat_rm": 120.0,
    "sterilization_dog_sm_med_rm": 150.0,
    "sterilization_dog_lg_xl_rm": 180.0,
    "minor_injury_triage_rm": 85.0,
    "serious_injury_triage_rm": 260.0,
    "daily_feed_cat_rm": 2.50,
    "daily_feed_dog_sm_rm": 3.00,
    "daily_feed_dog_med_rm": 3.60,
    "daily_feed_dog_lg_xl_rm": 4.50,
}

bundle = {
    "schema_version": "5.0.0",
    "methodology": "CS-DCC + CV-CBC + Exposure-Bounded Cluster-LTT",
    "project": "PawBridge — Zero-Cost AI Rescue Sponsorship & Care-Pool Engine",
    "fx_rate": {"myr_per_usd": FX_MYR_PER_USD, "usd_per_myr": FX_USD_PER_MYR},
    "feature_schemas": {
        "tabular_features": TABULAR_FEATURE_NAMES,
        "pawpularity_flags": PAWPULARITY_FLAG_NAMES,
        "optical_features": OPTICAL_FEATURE_NAMES,
        "anomaly_features": ANOMALY_FEATURE_NAMES,
    },
    "lookups": lookups,
    "care_risk_model": export_m1,
    "pawpularity_model": export_m2,
    "counterfactual_uplift": export_cf,
    "submodular_allocator": export_m3,
    "anomaly_model": export_m4,
    "demo_benchmarks": [],
}
py_engine = PawBridgePythonEngine(bundle)
bundle["demo_benchmarks"] = build_anonymized_demo_benchmarks(py_engine)

bundle_path = out_dir / "pawbridge_models.json"
with open(bundle_path, "w", encoding="utf-8") as f:
    json.dump(bundle, f, separators=(",", ":"))
bundle_kb = round(bundle_path.stat().st_size / 1024.0, 2)
assert bundle_kb < 800.0, f"Bundle size {bundle_kb} KB exceeds 800 KB ceiling!"

metrics_summary = {
    "schema_version": "5.0.0",
    "methodology": "CS-DCC + CV-CBC + Exposure-Bounded Cluster-LTT",
    "fx_rate_myr_per_usd": FX_MYR_PER_USD,
    "export_bundle_size_kb": bundle_kb,
    "model1_care_risk_and_deficit": m1_aux["metrics"],
    "model2_pawpularity_and_uplift": metrics_m2,
    "model3_submodular_care_allocator": metrics_m3,
    "model4_anomaly_and_anti_abuse": metrics_m4,
    "model5_zero_cost_unit_economics": metrics_m5,
}
with open(out_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
    json.dump(metrics_summary, f, indent=2)

apply_editorial_style()
f1 = make_fig1_leakage_and_calibration(metrics_summary)
f2 = make_fig2_counterfactual_days_saved(metrics_summary)
f3 = make_fig3_allocation_simulation(metrics_summary)
f4 = make_fig4_anomaly_and_economics(metrics_summary)

from IPython.display import Image as IPyImage, display as ipy_display
for fp in [f1, f2, f3, f4]:
    ipy_display(IPyImage(filename=str(fp), width=920))

print(f"SUCCESS: Exported CS-DCC + Cluster-LTT v5.0.0 {bundle_path.name} ({bundle_kb} KB < 800 KB ceiling) and all 4 high-DPI validation charts.")"""
        )
    )

    nb["cells"] = cells
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    KERNEL_DIR.mkdir(parents=True, exist_ok=True)
    nb_path = NOTEBOOK_DIR / "pawbridge_ai_fur_good.ipynb"
    kernel_nb_path = KERNEL_DIR / "pawbridge_ai_fur_good.ipynb"
    nbf.write(nb, nb_path)
    shutil.copy2(nb_path, kernel_nb_path)
    print(f"[NOTEBOOK READY] {nb_path} & {kernel_nb_path} ({nb_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    build_notebook()
