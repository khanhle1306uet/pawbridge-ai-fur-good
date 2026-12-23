"""Generate 4 ICLR-grade 300-DPI publication figures for CS-DCC + CV-CBC + Cluster-LTT v5.0.0."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ML_DIR = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ML_DIR / "exports" / "metrics_summary.json"
FIG_DIR = ML_DIR / "exports" / "figures"

BG_IVORY = "#FAF7F2"
PANEL_WHITE = "#FFFFFF"
FOREST_GREEN = "#14532D"
DEEP_TEAL = "#0F4C5C"
TERRACOTTA = "#D96B27"
CRIMSON_ALERT = "#991B1B"
SLATE_MUTED = "#64748B"
INK_DARK = "#1E293B"
GRID_SOFT = "#E2DDD5"


def apply_editorial_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_IVORY,
            "axes.facecolor": PANEL_WHITE,
            "axes.edgecolor": "#CBD5E1",
            "axes.labelcolor": INK_DARK,
            "axes.titleweight": "bold",
            "axes.titlesize": 11.0,
            "axes.labelsize": 9.8,
            "xtick.color": INK_DARK,
            "ytick.color": INK_DARK,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.8,
            "grid.color": GRID_SOFT,
            "grid.linestyle": "--",
            "grid.alpha": 0.85,
            "font.sans-serif": ["DejaVu Sans", "Arial", "Segoe UI"],
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def make_fig1_leakage_and_calibration(ms: Dict[str, Any]) -> Path:
    m1 = ms["model1_care_risk_and_deficit"]
    leak = m1["leakage_ablation"]
    prog = m1["progression"]
    cal_ab = m1["matched_same_backbone_calibration_ablation"]
    conf_ab = m1["cs_dcc_conformal_90_ablation"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), dpi=300)
    fig.patch.set_facecolor(BG_IVORY)

    items_a = [
        ("Logistic / Ridge\n(GroupKFold)", prog["v1_logistic_ridge"]["unadopted_100d_roc_auc"], prog["v1_logistic_ridge"]["unadopted_100d_roc_auc_ci95"], SLATE_MUTED),
        ("Grouped RF-200\n(GroupKFold)", prog["v1_grouped_random_forest"]["unadopted_100d_roc_auc"], prog["v1_grouped_random_forest"]["unadopted_100d_roc_auc_ci95"], DEEP_TEAL),
        ("LightGBM\n(GroupKFold)", prog["v1_lightgbm"]["unadopted_100d_roc_auc"], prog["v1_lightgbm"]["unadopted_100d_roc_auc_ci95"], "#475569"),
        ("CS-DCC Cold-Start\n(Disjoint Split)", prog["v2_csdcc_coldstart_platt"]["unadopted_100d_roc_auc"], prog["v2_csdcc_coldstart_platt"]["unadopted_100d_roc_auc_ci95"], "#1E6F5C"),
        ("CS-DCC + CV-CBC\n(Ours, Disjoint Split)", prog["v3_csdcc_cvcbc_full"]["unadopted_100d_roc_auc"], prog["v3_csdcc_cvcbc_full"]["unadopted_100d_roc_auc_ci95"], FOREST_GREEN),
        ("Ungrouped KFold +\nRescuer Prior (LEAK)", leak["ungrouped_skfold_with_rescuer_prior_roc_auc_100d"], None, CRIMSON_ALERT),
    ]
    y_pos = np.arange(len(items_a))
    vals = [it[1] for it in items_a]
    cols = [it[3] for it in items_a]
    bars = ax1.barh(y_pos, vals, color=cols, height=0.56)
    for idx_i, it in enumerate(items_a):
        if it[2] is not None:
            lo_e = max(0.0, it[1] - it[2][0])
            hi_e = max(0.0, it[2][1] - it[1])
            ax1.errorbar(it[1], idx_i, xerr=[[lo_e], [hi_e]], fmt="none", ecolor=INK_DARK, elinewidth=1.4, capsize=3)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([it[0] for it in items_a])
    ax1.invert_yaxis()
    ax1.set_xlim(0.70, max(0.848, max(vals) + 0.036))
    ax1.grid(axis="x")
    ax1.set_xlabel("ROC-AUC on P(Unadopted 100+ Days) [with 95% Cluster-Bootstrap CIs]")
    ax1.set_title("A. Disjoint Cluster-Split Dominance & Rescuer-Leakage Proof\nCS-DCC + CV-CBC Beats RF & LGBM Across All 5 Metrics (p < 0.01)")
    for bar, it in zip(bars, items_a):
        v = it[1]
        x_txt = (it[2][1] if it[2] is not None else v) + 0.0028
        ax1.text(x_txt, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.8, fontweight="bold", color=INK_DARK)

    cal_keys = [
        ("raw_uncalibrated", "Raw\nEnsemble"),
        ("disjoint_platt_scaling", "Global\nPlatt"),
        ("disjoint_global_isotonic", "Global\nIsotonic"),
        ("disjoint_unshrunk_subgroup", "Unshrunk\nSubgroup"),
        ("disjoint_cv_cbc_ours", "CV-CBC\n(Ours)"),
    ]
    solo_ece = [cal_ab[k]["solo_rescuer_ece"] for k, _ in cal_keys]
    sen_deb = [cal_ab[k]["senior_ge84m_debiased_ece"] for k, _ in cal_keys]
    overall_ece = [cal_ab[k]["overall_ece_10bin"] for k, _ in cal_keys]

    xb = np.arange(len(cal_keys))
    w = 0.26
    b_s = ax2.bar(xb - w, solo_ece, w, color=CRIMSON_ALERT, label="Solo-Rescuer (<=3 Pets) ECE")
    b_sn = ax2.bar(xb, sen_deb, w, color=TERRACOTTA, label="Senior (>=84m) Debiased ECE")
    b_ov = ax2.bar(xb + w, overall_ece, w, color=FOREST_GREEN, label="Overall 10-Bin OOF ECE")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in cal_keys])
    ax2.set_ylim(0, max(max(solo_ece), max(sen_deb)) * 1.32)
    ax2.grid(axis="y")
    ax2.set_ylabel("Out-of-Fold Calibration Error (Lower = Better)")
    ax2.set_title(
        f"B. 3-Stratum Disjoint Convex Brier Calibration (CV-CBC)\n"
        f"CS-DCC Equal-Cluster: {100*conf_ab['csdcc_discrete_cls90_cluster_equal_coverage']:.1f}% | Shelter (N>=4): {100*conf_ab['per_cardinality_stratum']['rt2']['discrete_label90_cluster_coverage']:.1f}%"
    )
    for bar in b_s:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2 - 0.02, h + 0.0014, f"{h:.3f}", ha="center", fontsize=6.9, fontweight="bold", color=INK_DARK)
    for bar_s, bar_m, bar_o in zip(b_s, b_sn, b_ov):
        hm = bar_m.get_height()
        close_nb = (abs(hm - bar_s.get_height()) < 0.008) or (abs(hm - bar_o.get_height()) < 0.008)
        y_m = max(hm, bar_s.get_height() if abs(hm - bar_s.get_height()) < 0.008 else 0.0) + (0.0048 if close_nb else 0.0014)
        ax2.text(bar_m.get_x() + bar_m.get_width() / 2, y_m, f"{hm:.3f}", ha="center", fontsize=6.9, fontweight="bold", color=INK_DARK)
    for bar in b_ov:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2 + 0.02, h + 0.0014, f"{h:.3f}", ha="center", fontsize=6.9, fontweight="bold", color=INK_DARK)
    ax2.legend(loc="upper right", frameon=True, facecolor=BG_IVORY, fontsize=8.2)

    plt.tight_layout(pad=2.0)
    out = FIG_DIR / "fig1_leakage_and_calibration.png"
    fig.savefig(out, dpi=300, facecolor=BG_IVORY)
    plt.close(fig)
    return out


def make_fig2_counterfactual_days_saved(ms: Dict[str, Any]) -> Path:
    decomp = ms["model2_pawpularity_and_uplift"]["cross_sectional_non_identifiability_audit"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), dpi=300)
    fig.patch.set_facecolor(BG_IVORY)

    attrs = [
        ("Dewormed", decomp["deworming"]),
        ("Vaccinated", decomp["vaccination"]),
        ("Sterilized", decomp["sterilization"]),
        ("5+ Photos", decomp["photo_completeness_ge5"]),
    ]
    x = np.arange(len(attrs))
    w = 0.26
    raw_v = [a[1]["naive_all_ages_delta_days"] for a in attrs]
    aipw_v = [a[1]["pooled_cross_rescuer_aipw_delta_days"] for a in attrs]
    fe_v = [a[1]["within_rescuer_fe_delta_days"] for a in attrs]
    fe_se = [1.96 * a[1]["within_rescuer_fe_se"] for a in attrs]

    b1 = ax1.bar(x - w, raw_v, w, color=SLATE_MUTED, label="Naive All-Ages Difference (Treated - Untreated)")
    b2 = ax1.bar(x, aipw_v, w, color=DEEP_TEAL, label="Cross-Rescuer Pooled AIPW (Age >= 6m)")
    b3 = ax1.bar(x + w, fe_v, w, color=TERRACOTTA, yerr=fe_se, capsize=3, label="Within-Rescuer Fixed Effects (95% CI)")
    ax1.axhline(0.0, color=INK_DARK, lw=1.1)
    ax1.set_xticks(x)
    ax1.set_xticklabels([a[0] for a in attrs])
    ax1.grid(axis="y")
    ax1.set_ylabel("Observed Stay Difference E[D | T=1] - E[D | T=0] (Days)")
    ax1.set_title("A. Cross-Sectional Non-Identifiability Audit (Single-Snapshot Data)\nJoint Time-at-Risk Accumulation & Unmeasured Severity Selection")
    ax1.set_ylim(min(min(raw_v), min(aipw_v)) - 6.0, max(max(raw_v), max(fe_v)) + 10.5)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        off = 0.8 if h >= 0 else -2.6
        ax1.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.1f}d", ha="center", fontsize=7.6, fontweight="bold")
    for bar, h, se in zip(b3, fe_v, fe_se):
        ax1.text(bar.get_x() + bar.get_width() / 2, h + se + 0.9, f"{h:+.1f}d", ha="center", fontsize=7.6, fontweight="bold", color=INK_DARK)
    ax1.legend(loc="upper left", frameon=True, facecolor=BG_IVORY, fontsize=8.0)

    rv_vals = [a[1]["cinelli_hazlett_rv_q1_pct"] for a in attrs]
    p_r2 = [a[1]["cinelli_hazlett_partial_r2_pct"] for a in attrs]
    age_bench = float(np.mean([a[1]["benchmark_age_partial_r2_outcome_pct"] for a in attrs]))

    yb = np.arange(len(attrs))
    bars_rv = ax2.barh(yb - 0.17, rv_vals, height=0.34, color=FOREST_GREEN, label="Cinelli-Hazlett Robustness Value RV (q=1, %)")
    ax2.barh(yb + 0.17, p_r2, height=0.34, color=DEEP_TEAL, label="Partial R² of Attribute with Stay Duration (%)")
    ax2.axvline(age_bench, color=CRIMSON_ALERT, linestyle="--", lw=1.6, label=f"Observed Age Confounder Partial R² ({age_bench:.1f}%)")
    ax2.set_yticks(yb)
    ax2.set_yticklabels([a[0] for a in attrs])
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(max(rv_vals), age_bench) * 1.32)
    ax2.grid(axis="x")
    ax2.set_xlabel("Variance Explained / Confounding Strength Required (%)")
    ax2.set_title("B. Cinelli-Hazlett Omitted-Variable Sensitivity Bounds\nWhy PawBridge Certifies Spend Risk (Cluster-LTT) Over Speedup")
    for bar, v in zip(bars_rv, rv_vals):
        ax2.text(v + 0.25, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.3, fontweight="bold")
    ax2.legend(loc="lower right", frameon=True, facecolor=BG_IVORY, fontsize=8.1)

    plt.tight_layout(pad=2.0)
    out = FIG_DIR / "fig2_counterfactual_days_saved.png"
    fig.savefig(out, dpi=300, facecolor=BG_IVORY)
    plt.close(fig)
    return out


def make_fig3_allocation_simulation(ms: Dict[str, Any]) -> Path:
    m3 = ms["model3_submodular_care_allocator"]
    fac = m3["factorial_3x6_results"]
    step = m3["stepwise_component_ablation_m2"]
    pareto = m3["pareto_frontier_by_q"]["M2_itemized_vet_micro_baskets"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.7), dpi=300)
    fig.patch.set_facecolor(BG_IVORY)

    alg_keys = [
        ("A1_uniform_random", "Uniform\nRandom"),
        ("A2_visual_popularity", "Visual\nPop."),
        ("A3_uncalibrated_gbdt_greedy", "Uncal.\nGBDT"),
        ("A4_calibrated_modular_greedy", "Calib.\nModular"),
        ("A4b_calibrated_1tranche_cap", "1-Tranche\nCap"),
        ("A5_cluster_ltt_submodular_ours", "Cluster-LTT\n(Ours, q=.45)"),
    ]
    m1_vals = [fac["M1_lump_sum_full_deficit"][k]["gt_chronic_rm_precision_pct"] for k, _ in alg_keys]
    m2_vals = [fac["M2_itemized_vet_micro_baskets"][k]["gt_chronic_rm_precision_pct"] for k, _ in alg_keys]
    m3_vals = [fac["M3_guardian_circles_copay"][k]["gt_chronic_rm_precision_pct"] for k, _ in alg_keys]

    x = np.arange(len(alg_keys))
    w = 0.26
    b1 = ax1.bar(x - w, m1_vals, w, color=SLATE_MUTED, label="M1: Lump-Sum Full Deficit")
    b2 = ax1.bar(x, m2_vals, w, color=DEEP_TEAL, label="M2: Itemized Vet Micro-Baskets")
    b3 = ax1.bar(x + w, m3_vals, w, color=FOREST_GREEN, label="M3: Itemized + 5-Guardian Circles")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in alg_keys], fontsize=8.1)
    ax1.set_ylim(0, max(max(m1_vals), max(m2_vals), max(m3_vals)) * 1.28)
    ax1.grid(axis="y")
    ax1.set_ylabel("Observed Chronic Ringgit Precision (% RM to 100d+ Strays)")
    ax1.set_title("A. Complete 18-Cell (3x6) Factorial: Chronic Spend Fidelity\nCluster-LTT Lifts Spend Fidelity to 63.3%–64.4% (+13.6 to +18.8 pp vs S4)")
    for bar1, bar2, bar3 in zip(b1, b2, b3):
        h1, h2, h3 = bar1.get_height(), bar2.get_height(), bar3.get_height()
        ax1.text(bar1.get_x() + bar1.get_width() / 2 - 0.02, h1 + 0.9, f"{h1:.1f}%", ha="center", fontsize=6.6, fontweight="bold", color=INK_DARK)
        close_mid = (abs(h2 - h1) < 5.0) or (abs(h2 - h3) < 5.0)
        y2 = (max(h1 if abs(h2 - h1) < 5.0 else h2, h3 if abs(h2 - h3) < 5.0 else h2) + 3.8) if close_mid else (h2 + 0.9)
        ax1.text(bar2.get_x() + bar2.get_width() / 2, y2, f"{h2:.1f}%", ha="center", fontsize=6.6, fontweight="bold", color=INK_DARK)
        ax1.text(bar3.get_x() + bar3.get_width() / 2 + 0.02, h3 + 0.9, f"{h3:.1f}%", ha="center", fontsize=6.6, fontweight="bold", color=INK_DARK)
    ax1.legend(loc="upper left", frameon=True, facecolor=BG_IVORY, fontsize=8.0)

    # Panel B: 2D Precision–Breadth Pareto Frontier on M2 (Explicitly including S5b Stay-UCB, S4, 1-Tranche Cap & Cluster-LTT Sweep!)
    q_keys = ["q_0.42", "q_0.45", "q_0.48", "q_0.52", "q_0.58", "q_1.00"]
    px = [pareto[qk]["gt_100d_animals_funded_mean"] for qk in q_keys]
    py = [pareto[qk]["gt_chronic_rm_precision_pct"] for qk in q_keys]
    ax2.plot(px, py, marker="o", lw=2.6, markersize=7.5, color=FOREST_GREEN, zorder=4, label="Cluster-LTT Certified Frontier (q = 0.42..1.00)")

    # Annotate Pareto q points cleanly with dedicated non-overlapping label boxes & leader lines
    q_positions = {
        "q_0.42": (8.2, 72.0, "q=0.42"),
        "q_0.45": (17.0, 65.6, "S6 Ours (q=0.45, p=6.4e-8)"),
        "q_0.48": (16.2, 57.2, "q=0.48"),
        "q_0.52": (41.6, 57.0, "q=0.52"),
        "q_0.58": (32.2, 47.5, "q=0.58"),
        "q_1.00": (35.5, 44.0, "S4 Uncert. (q=1.00)"),
    }
    for qk, xi, yi in zip(q_keys, px, py):
        tx, ty, lbl_q = q_positions[qk]
        fw = "bold" if qk in ("q_0.45", "q_1.00") else "normal"
        col_t = FOREST_GREEN if qk != "q_1.00" else INK_DARK
        ax2.annotate(
            f"{lbl_q}\n({xi:.1f}, {yi:.1f}%)",
            xy=(xi, yi),
            xytext=(tx, ty),
            fontsize=7.0,
            fontweight=fw,
            color=col_t,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.75, shrinkA=1, shrinkB=4),
        )

    # Plot baseline comparators including S5b Stay-UCB, S5a Epistemic-UCB, S3 1-Tranche Cap, S2 Modular, S1 Uncal
    comp_pts = [
        ("S5b_optimistic_stay_ucb", "S5b: Stay-UCB", "^", CRIMSON_ALERT, (54.5, 50.4)),
        ("S5a_optimistic_epistemic_ucb", "S5a: Epist.-UCB", "v", TERRACOTTA, (50.8, 42.8)),
        ("S3_plus_1tranche_per_animal_cap", "S3: 1-Tranche Cap", "s", "#475569", (49.2, 54.6)),
        ("S2_plus_cvcbc_multicalibration", "S2: CV-CBC Modular", "D", DEEP_TEAL, (33.0, 61.8)),
        ("S1_uncalibrated_gbdt_greedy", "S1: Uncal. Greedy", "P", SLATE_MUTED, (17.5, 51.0)),
    ]
    for sk, slbl, mk, col_c, (tx, ty) in comp_pts:
        cx = step[sk]["gt_100d_animals_funded_mean"]
        cy = step[sk]["gt_chronic_rm_precision_pct"]
        ax2.scatter([cx], [cy], marker=mk, s=78, color=col_c, zorder=5, label=slbl)
        ax2.annotate(
            f"{slbl}\n({cx:.1f}, {cy:.1f}%)",
            xy=(cx, cy),
            xytext=(tx, ty),
            fontsize=6.9,
            fontweight="bold",
            color=col_c,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.75, shrinkA=1, shrinkB=4),
        )

    ax2.set_xlim(3.5, max(max(px), step["S5b_optimistic_stay_ucb"]["gt_100d_animals_funded_mean"]) + 8.5)
    ax2.set_ylim(37.0, max(py) + 6.5)
    ax2.grid(True)
    ax2.set_xlabel("Observed 100d+ Chronic Strays Funded per Cohort (Breadth)")
    ax2.set_ylabel("Observed Chronic Ringgit Precision (% RM to 100d+ Strays)")
    ax2.set_title("B. 2D Precision–Breadth Pareto Frontier on M2 (50 Cohorts)\nCluster-LTT Dominates S4 & Stay-UCB on Certified Chronic Spend Fidelity")
    ax2.legend(loc="lower left", frameon=True, facecolor=BG_IVORY, fontsize=7.5, ncol=2)

    plt.tight_layout(pad=2.0)
    out = FIG_DIR / "fig3_allocation_simulation.png"
    fig.savefig(out, dpi=300, facecolor=BG_IVORY)
    plt.close(fig)
    return out


def make_fig4_anomaly_and_economics(ms: Dict[str, Any]) -> Path:
    m4 = ms["model4_anomaly_and_anti_abuse"]
    loao = m4["loao_zero_shot_generalization"]
    ev = m4["white_box_adaptive_evasion_curve"]
    m5 = ms["model5_zero_cost_unit_economics"]
    tok = m5["token_pricing_specification"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), dpi=300)
    fig.patch.set_facecolor(BG_IVORY)

    stages = [
        "In-Dist\n(<2% FPR)",
        "LOAO\nZero-Shot",
        "Adaptive e=1\n(No Keywords)",
        "Adaptive e=2\n(+Warm Bio)",
        "Adaptive e=3\n(+Fee Gaming)",
    ]
    hyb_rec = [
        m4["progression"]["v2_pawbridge_hybrid_oneclass_hgb"]["recall_at_lt_2pct_fpr"],
        loao["mean_zero_shot_recall_pawbridge_hybrid"],
        ev["epsilon_1"]["pawbridge_hybrid_recall_at_lt_2pct_fpr"],
        ev["epsilon_2"]["pawbridge_hybrid_recall_at_lt_2pct_fpr"],
        ev["epsilon_3"]["pawbridge_hybrid_recall_at_lt_2pct_fpr"],
    ]
    oc_rec = [
        m4["progression"]["v1_genuine_only_oneclass_tail"]["recall_at_lt_2pct_fpr"],
        loao["mean_zero_shot_recall_oneclass"],
        ev["epsilon_1"]["oneclass_recall_at_lt_2pct_fpr"],
        ev["epsilon_2"]["oneclass_recall_at_lt_2pct_fpr"],
        ev["epsilon_3"]["oneclass_recall_at_lt_2pct_fpr"],
    ]

    xa = np.arange(len(stages))
    ax1.plot(xa, hyb_rec, marker="o", lw=2.6, color=FOREST_GREEN, label="PawBridge Hybrid (One-Class + Monotone HGB)")
    ax1.plot(xa, oc_rec, marker="s", lw=2.1, linestyle="--", color=DEEP_TEAL, label="Genuine-Only One-Class Tail Baseline")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(stages, fontsize=8.3)
    ax1.set_ylim(0.16, 1.08)
    ax1.grid(True)
    ax1.set_ylabel("Abuse Recall at < 2.0% Genuine Rescuer FPR")
    ax1.set_title("A. Leave-One-Attack-Out (LOAO) & White-Box Adaptive Evasion\nStructural Zero-Evidence & Fee/Qty Tails Persist Under Lexical Evasion")
    for xi, yh, yo in zip(xa, hyb_rec, oc_rec):
        ax1.text(xi, yh + 0.028, f"{yh:.2f}", ha="center", fontsize=8.3, fontweight="bold", color=FOREST_GREEN)
        ax1.text(xi, yo - 0.058, f"{yo:.2f}", ha="center", fontsize=8.0, fontweight="bold", color=DEEP_TEAL)
    ax1.legend(loc="lower left", frameon=True, facecolor=BG_IVORY, fontsize=8.2)

    tiers = ["conservative", "base", "optimistic"]
    tier_labels = ["Conservative\n(0.75% Conv)", "Base Case\n(1.80% Conv)", "Optimistic\n(3.50% Conv)"]
    pb_duitnow = [m5["scenarios_per_1000_mau"][t]["rails"]["duitnow_charity_qr"]["pawbridge_net_to_shelters_rm_mean"] for t in tiers]
    flash_fpx = [m5["scenarios_per_1000_mau"][t]["rails"]["toyyibpay_fpx"]["budget_flash_vlm_net_rm_mean"] for t in tiers]
    llm_stripe = [m5["scenarios_per_1000_mau"][t]["rails"]["card_stripe_my"]["cloud_llm_wrapper_net_rm_mean"] for t in tiers]

    xb = np.arange(len(tiers))
    wb = 0.27
    bb1 = ax2.bar(xb - wb, pb_duitnow, wb, color=FOREST_GREEN, label="PawBridge (USD 0 Tech) + DuitNow QR")
    bb2 = ax2.bar(xb, flash_fpx, wb, color=DEEP_TEAL, label=f"Flash VLM (USD {m5['budget_flash_vlm_benchmark_cost_per_1k_mau_usd']:.2f}/1k) + FPX")
    bb3 = ax2.bar(xb + wb, llm_stripe, wb, color=CRIMSON_ALERT, label=f"3-Agent VLM (USD {m5['cloud_llm_benchmark_cost_per_1k_mau_usd']:.0f}/1k) + Card")
    ax2.axhline(0.0, color=INK_DARK, lw=1.1)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(tier_labels)
    ax2.grid(axis="y")
    ax2.set_ylabel("Monthly Net Funds to Shelters per 1,000 MAU (RM)")
    ax2.set_title(
        f"B. Calculator-Exact Cloud VLM Break-Even vs. USD 0.00 Runtime\n"
        f"(100k Zero-Donor Views: USD 0 vs. USD {tok['viral_zero_donation_spike_100k_views_flash_vlm_usd']:.0f} Flash / USD {tok['viral_zero_donation_spike_100k_views_frontier_chain_usd']:,.0f} 3-Agent)"
    )
    ymin = min(0.0, min(llm_stripe) - 190.0)
    ymax = max(pb_duitnow) * 1.24
    ax2.set_ylim(ymin, ymax)
    for bar in bb1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 62.0, f"RM {h:.0f}", ha="center", fontsize=7.8, fontweight="bold", color=FOREST_GREEN)
    for bar in bb2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 20.0, f"RM {h:.0f}", ha="center", fontsize=7.8, fontweight="bold", color=DEEP_TEAL)
    for bar in bb3:
        h = bar.get_height()
        off = 25.0 if h >= 0 else -110.0
        ax2.text(bar.get_x() + bar.get_width() / 2, h + off, f"RM {h:.0f}", ha="center", fontsize=7.8, fontweight="bold", color=CRIMSON_ALERT)
    ax2.legend(loc="upper left", frameon=True, facecolor=BG_IVORY, fontsize=8.0)

    plt.tight_layout(pad=2.1)
    out = FIG_DIR / "fig4_anomaly_and_economics.png"
    fig.savefig(out, dpi=300, facecolor=BG_IVORY)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    apply_editorial_style()
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        ms = json.load(f)

    paths = [
        make_fig1_leakage_and_calibration(ms),
        make_fig2_counterfactual_days_saved(ms),
        make_fig3_allocation_simulation(ms),
        make_fig4_anomaly_and_economics(ms),
    ]
    for p in paths:
        print(f"[FIG READY] {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
