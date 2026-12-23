"""CS-DCC + CV-CBC + LCB-Submodular (v4.0.0) pure-JSON serializer, reference engine & JS generator.

Guarantees max_abs_diff == 0.0 (< 1e-12) between Python and browser JavaScript across:
  - Distilled Multi-Family CareRisk Ensemble (3 Cluster-Bagged HGBs + RandomForest + Scaled Logistic + Lexical)
  - Cross-Validated Convex Brier Multicalibration (CV-CBC) over 4 Cluster-Cardinality Strata
  - Cardinality-Stratified Disjoint Cluster Conformal (CS-DCC) 90% Discrete-Label & Stay Bounds
  - Pessimistic Lower-Confidence Submodular Welfare (LCB-Submodular) + Exact Minoux Lazy-Heap Cohort Allocator
  - Hybrid Genuine-Only One-Class + Monotone HGB Anti-Abuse Guard
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
from sklearn.isotonic import IsotonicRegression

from .features import (
    ANOMALY_FEATURE_NAMES,
    CANVAS_SIZE,
    FX_MYR_PER_USD,
    GENERIC_NAMES,
    OPTICAL_FEATURE_NAMES,
    PAWPULARITY_FLAG_NAMES,
    SOLICITATION_KEYWORDS,
    TABULAR_FEATURE_NAMES,
    URGENCY_KEYWORDS,
    WARMTH_KEYWORDS,
    _safe_float,
    _safe_int,
    compute_genuine_oneclass_score,
    compute_hebmc_group_keys,
    compute_malaysian_care_deficit,
    compute_optical_quality_score_and_flags,
    extract_anomaly_features,
    extract_optical_features_from_rgb_grid,
    extract_tabular_features,
    round_det,
)


def serialize_hgb_model(estimator: Any, round_digits: int = 8) -> Dict[str, Any]:
    baseline = float(np.asarray(estimator._baseline_prediction).ravel()[0])
    trees: List[List[List[Any]]] = []
    for iter_predictors in estimator._predictors:
        nodes = iter_predictors[0].nodes
        compact_nodes: List[List[Any]] = []
        for nd in nodes:
            if int(nd["is_leaf"]) == 1:
                compact_nodes.append([1, round(float(nd["value"]), round_digits)])
            else:
                compact_nodes.append(
                    [
                        0,
                        int(nd["feature_idx"]),
                        round(float(nd["num_threshold"]), round_digits),
                        int(nd["left"]),
                        int(nd["right"]),
                        int(nd["missing_go_to_left"]),
                    ]
                )
        trees.append(compact_nodes)
    return {"baseline": round(baseline, round_digits), "trees": trees}


def serialize_rf_prob_model(rf_estimator: Any, round_digits: int = 7) -> Dict[str, Any]:
    """Export RandomForestClassifier into the EXACT same tree format as HGB.

    Each leaf stores `p_class1 / n_estimators` and `baseline = 0.0`, so `eval_rf_mean_and_std`
    recovers both the exact ensemble mean and exact per-tree standard deviation in one pass!
    """
    n_trees = float(len(rf_estimator.estimators_))
    trees: List[List[List[Any]]] = []
    for dt in rf_estimator.estimators_:
        t_ = dt.tree_
        feat = t_.feature
        thresh = t_.threshold
        left = t_.children_left
        right = t_.children_right
        vals = t_.value
        compact_nodes: List[List[Any]] = []
        for i in range(t_.node_count):
            if int(left[i]) == -1:
                counts = vals[i][0]
                tot = float(np.sum(counts))
                p1 = float(counts[1]) / max(1.0, tot) if len(counts) > 1 else 0.0
                compact_nodes.append([1, round(p1 / n_trees, round_digits)])
            else:
                compact_nodes.append(
                    [
                        0,
                        int(feat[i]),
                        round(float(thresh[i]), round_digits),
                        int(left[i]),
                        int(right[i]),
                        1,
                    ]
                )
        trees.append(compact_nodes)
    return {"baseline": 0.0, "trees": trees}


def serialize_scaled_logistic(pipeline_clf: Any, round_digits: int = 8) -> Dict[str, Any]:
    scaler = pipeline_clf.named_steps["standardscaler"]
    clf = pipeline_clf.named_steps["logisticregression"]
    return {
        "mean": [round(float(x), round_digits) for x in scaler.mean_],
        "scale": [round(float(x), round_digits) for x in scaler.scale_],
        "coef": [round(float(x), round_digits) for x in clf.coef_[0]],
        "intercept": round(float(clf.intercept_[0]), round_digits),
    }


def serialize_isotonic(iso: IsotonicRegression, round_digits: int = 8) -> Dict[str, List[float]]:
    xs = [round(float(x), round_digits) for x in iso.X_thresholds_]
    ys = [round(float(y), round_digits) for y in iso.y_thresholds_]
    return {"x": xs, "y": ys}


def eval_json_trees(model_dict: Mapping[str, Any], features: Sequence[float]) -> float:
    acc = float(model_dict["baseline"])
    for nodes in model_dict["trees"]:
        idx = 0
        while True:
            nd = nodes[idx]
            if nd[0] == 1:
                acc += float(nd[1])
                break
            fval = float(features[nd[1]])
            if math.isnan(fval):
                idx = nd[3] if nd[5] == 1 else nd[4]
            elif fval <= float(nd[2]):
                idx = nd[3]
            else:
                idx = nd[4]
    return acc


def eval_rf_mean_and_std(model_dict: Mapping[str, Any], features: Sequence[float]) -> Tuple[float, float]:
    """Evaluate RF probability mean and exact tree-level standard deviation in one pass."""
    trees = model_dict["trees"]
    n_t = float(len(trees))
    acc = 0.0
    sq_acc = 0.0
    for nodes in trees:
        idx = 0
        while True:
            nd = nodes[idx]
            if nd[0] == 1:
                v_scaled = float(nd[1])
                p_tree = v_scaled * n_t
                acc += v_scaled
                sq_acc += p_tree * p_tree
                break
            fval = float(features[nd[1]])
            if math.isnan(fval):
                idx = nd[3] if nd[5] == 1 else nd[4]
            elif fval <= float(nd[2]):
                idx = nd[3]
            else:
                idx = nd[4]
    mean_p = acc
    var_p = max(0.0, (sq_acc / max(1.0, n_t)) - mean_p * mean_p)
    return min(0.999, max(0.001, mean_p)), math.sqrt(var_p)


def eval_sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def eval_scaled_logistic_prob(lr_dict: Mapping[str, Any], features: Sequence[float]) -> float:
    means = lr_dict["mean"]
    scales = lr_dict["scale"]
    coefs = lr_dict["coef"]
    acc = float(lr_dict["intercept"])
    for i in range(len(coefs)):
        sc = float(scales[i])
        z = (float(features[i]) - float(means[i])) / (sc if sc > 1e-12 else 1.0)
        acc += float(coefs[i]) * z
    return eval_sigmoid(acc)


def eval_isotonic(iso_dict: Mapping[str, Sequence[float]], val: float) -> float:
    xs = iso_dict["x"]
    ys = iso_dict["y"]
    n = len(xs)
    if val <= xs[0]:
        return float(ys[0])
    if val >= xs[n - 1]:
        return float(ys[n - 1])
    lo = 0
    hi = n - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if xs[mid] <= val:
            lo = mid
        else:
            hi = mid
    dx = xs[hi] - xs[lo]
    if dx <= 0.0:
        return float(ys[lo])
    t = (val - xs[lo]) / dx
    return float(ys[lo] + t * (ys[hi] - ys[lo]))


def apply_cvcbc_calibration(
    raw_prob: float,
    cal_dict: Mapping[str, Any],
    parent_key: str,
    fine_key: str,
) -> float:
    """Exact 1D Convex Brier Calibration (CV-CBC): (1 - lambda_h) * g_coarse(x) + lambda_h * g_fine(x)."""
    eps = 1e-5
    p_c = min(1.0 - eps, max(eps, float(raw_prob)))
    logit_raw = math.log(p_c / (1.0 - p_c))
    g_ab = cal_dict["global_ab"]
    c_map = cal_dict["coarse_ab"]
    f_map = cal_dict["fine_ab"]
    l_map = cal_dict["lam_map"]

    ac, bc = c_map.get(parent_key, g_ab)
    g_coarse = eval_sigmoid(float(ac) * logit_raw + float(bc))
    af, bf = f_map.get(fine_key, (ac, bc))
    g_fine = eval_sigmoid(float(af) * logit_raw + float(bf))
    lam = float(l_map.get(fine_key, 0.0))
    return (1.0 - lam) * g_coarse + lam * g_fine


def _heap_less(a: Sequence[Any], b: Sequence[Any]) -> bool:
    """Strict total order for deterministic max-heap across Python & JS: (density, cost, -item_idx)."""
    if a[0] != b[0]:
        return a[0] < b[0]
    if a[1] != b[1]:
        return a[1] < b[1]
    return a[2] > b[2]


def _heap_push(heap: List[List[Any]], node: List[Any]) -> None:
    heap.append(node)
    i = len(heap) - 1
    while i > 0:
        p = (i - 1) >> 1
        if _heap_less(heap[p], heap[i]):
            heap[p], heap[i] = heap[i], heap[p]
            i = p
        else:
            break


def _heap_pop(heap: List[List[Any]]) -> List[Any]:
    top = heap[0]
    last = heap.pop()
    n = len(heap)
    if n > 0:
        heap[0] = last
        i = 0
        while True:
            l = (i << 1) + 1
            r = l + 1
            best = i
            if l < n and _heap_less(heap[best], heap[l]):
                best = l
            if r < n and _heap_less(heap[best], heap[r]):
                best = r
            if best != i:
                heap[i], heap[best] = heap[best], heap[i]
                i = best
            else:
                break
    return top


class PawBridgePythonEngine:
    """Exact pure-JSON Python inference engine for CS-DCC + CV-CBC + LCB-Submodular v4.0.0."""

    def __init__(self, bundle: Mapping[str, Any]) -> None:
        self.bundle = bundle
        lk = bundle["lookups"]
        self.breed_priors = {int(k): float(v) for k, v in lk["breed1_stay4_priors"].items()}
        self.breed_freqs = {int(k): float(v) for k, v in lk["breed1_freqs"].items()}
        self.state_priors = {int(k): float(v) for k, v in lk["state_stay4_priors"].items()}
        self.global_prior = float(lk["global_stay4_prior"])
        self.lex_weights = {str(k): float(v) for k, v in lk["lexical_scorer"]["weights"].items()}
        self.lex_bias = float(lk["lexical_scorer"]["bias"])
        self.cohort_fee_stats = {
            k: tuple(float(x) for x in v) for k, v in bundle["anomaly_model"]["cohort_fee_stats"].items()
        }

    def predict_care_risk_core(self, rec: Mapping[str, Any]) -> Dict[str, Any]:
        feats = extract_tabular_features(
            rec,
            self.breed_priors,
            self.breed_freqs,
            self.state_priors,
            self.global_prior,
            self.lex_weights,
            self.lex_bias,
        )
        m1 = self.bundle["care_risk_model"]
        w_hgb, w_rf, w_lr = [float(x) for x in m1["ensemble_weights"]]

        p7_raw = eval_sigmoid(eval_json_trees(m1["stay_7d_hgb"], feats))

        p30_hgb = eval_sigmoid(eval_json_trees(m1["stay_30d_hgb"], feats))
        p30_rf, _ = eval_rf_mean_and_std(m1["stay_30d_rf"], feats)
        p30_lr = eval_scaled_logistic_prob(m1["stay_30d_lr"], feats)
        p30_raw = w_hgb * p30_hgb + w_rf * p30_rf + w_lr * p30_lr

        # 3 Cluster-Bagged HGB sub-ensembles + RF + Scaled Logistic for P(Unadopted 100d+) & Epistemic Jackknife Std
        hgb_bags = m1["unadopted_100d_hgb_bags"]
        bag_ps = [eval_sigmoid(eval_json_trees(bg, feats)) for bg in hgb_bags]
        p100_hgb = sum(bag_ps) / float(len(bag_ps))
        bag_var = sum((bp - p100_hgb) ** 2 for bp in bag_ps) / float(len(bag_ps))
        hgb_jack_std = math.sqrt(max(0.0, bag_var))

        p100_rf, rf_tree_std = eval_rf_mean_and_std(m1["unadopted_100d_rf"], feats)
        p100_lr = eval_scaled_logistic_prob(m1["unadopted_100d_lr"], feats)
        p100_raw = w_hgb * p100_hgb + w_rf * p100_rf + w_lr * p100_lr

        parent_k, fine_k = compute_hebmc_group_keys(rec)
        p_7d = eval_isotonic(m1["stay_7d_isotonic"], p7_raw)
        p_30d = apply_cvcbc_calibration(p30_raw, m1["stay_30d_cvcbc"], parent_k, fine_k)
        p_100d = apply_cvcbc_calibration(p100_raw, m1["unadopted_100d_cvcbc"], parent_k, fine_k)

        p_7d = min(0.995, max(0.005, p_7d))
        p_30d = min(p_7d, max(0.003, p_30d))
        p_100d = min(p_30d, max(0.001, p_100d))

        p_90d = math.exp((10.0 / 70.0) * math.log(p_30d) + (60.0 / 70.0) * math.log(p_100d))
        p_90d = min(p_30d, max(p_100d, p_90d))

        surv_days = (
            3.0 * (1.0 - p_7d)
            + 19.0 * (p_7d - p_30d)
            + 60.0 * (p_30d - p_100d)
            + 120.0 * p_100d
        )
        reg_days = min(135.0, max(1.0, eval_json_trees(m1["expected_days_trees"], feats)))
        expected_days = 0.65 * surv_days + 0.35 * reg_days

        # CS-DCC 90% Disjoint Cluster-Conformal Quantiles & Epistemic LCB
        conf_cfg = m1["cs_dcc_conformal_90"]
        rt_prefix = parent_k.split("_")[0]
        q_stay_map = conf_cfg["stratum_q90_stay_norm"]
        q_cls_map = conf_cfg["stratum_q90_cls_score"]
        q_stay_norm = float(q_stay_map.get(rt_prefix, q_stay_map["rtu"]))
        q_cls_90 = float(q_cls_map.get(rt_prefix, q_cls_map["rtu"]))

        uncert_factor = math.sqrt(max(0.04, p_30d * (1.0 - 0.5 * p_100d)))
        q90_days_add = q_stay_norm * uncert_factor

        # Exact 90% Discrete-Label Conformal Prediction Set C_{0.90}(X) subset of {0, 1}
        cls_set: List[int] = []
        if p_100d <= q_cls_90 + 1e-12:
            cls_set.append(0)
        if (1.0 - p_100d) <= q_cls_90 + 1e-12:
            cls_set.append(1)
        if not cls_set:
            cls_set.append(1 if p_100d >= 0.5 else 0)

        # Exposure-Bounded Cluster-LTT (Theorem 2) admission gate + backward-compatible dispersion diagnostic
        ltt_cfg = self.bundle["submodular_allocator"]["cluster_ltt_certification"]
        ltt_thresh = float(ltt_cfg["default_threshold_lambda"])
        ltt_q_target = float(ltt_cfg["default_q"])
        c_max_cluster_rm = float(ltt_cfg["c_max_cluster_rm"])
        ltt_certified = bool(p_100d >= ltt_thresh)

        ep_raw = 0.60 * hgb_jack_std + 0.40 * rf_tree_std
        b0, b1, b2 = [float(x) for x in conf_cfg["epistemic_poly_beta"]]
        ep_baseline = b0 + b1 * p_100d + b2 * (p_100d * p_100d)
        ep_excess = max(0.0, ep_raw - ep_baseline)
        gamma_lcb = float(conf_cfg["gamma_lcb"])
        p_100d_lcb = min(p_100d, max(0.001, p_100d - gamma_lcb * ep_excess))

        deficit = compute_malaysian_care_deficit(rec, expected_days, p_100d, conformal_q90_days_add=q90_days_add)
        return {
            "features": feats,
            "hebmc_stratum": fine_k,
            "cardinality_stratum": rt_prefix,
            "p_stay_7d": p_7d,
            "p_stay_30d": p_30d,
            "p_stay_90d": p_90d,
            "p_unadopted_100d": p_100d,
            "p_unadopted_100d_lcb": p_100d_lcb,
            "cluster_ltt_threshold": ltt_thresh,
            "cluster_ltt_certified": ltt_certified,
            "cluster_ltt_q_target": ltt_q_target,
            "cluster_cap_rm": c_max_cluster_rm,
            "epistemic_sigma": ep_raw,
            "epistemic_excess": ep_excess,
            "cs_dcc_cls90_set": cls_set,
            "expected_days": expected_days,
            "conformal_q90_days_margin": q90_days_add,
            "care_deficit": deficit,
        }

    def predict_pawpularity_and_vision(
        self,
        flags: Mapping[str, Any] | None = None,
        rgb_192: np.ndarray | None = None,
        orig_width: int = 192,
        orig_height: int = 192,
        is_cat: int = 0,
    ) -> Dict[str, Any]:
        opt = None
        opt_diag = None
        if rgb_192 is not None:
            opt = extract_optical_features_from_rgb_grid(rgb_192, orig_width, orig_height)
            opt_diag = compute_optical_quality_score_and_flags(opt)

        effective_flags: Dict[str, float] = {}
        base_suggested = opt_diag["suggested_flags"] if opt_diag is not None else {}
        user_flags = flags or {}
        for fn in PAWPULARITY_FLAG_NAMES:
            if fn in user_flags and user_flags[fn] is not None:
                effective_flags[fn] = 1.0 if float(user_flags[fn]) >= 0.5 else 0.0
            else:
                effective_flags[fn] = float(base_suggested.get(fn, 0))

        aspect = opt["aspect_ratio"] if opt is not None else float(min(2.5, max(0.4, orig_width / max(1.0, orig_height))))
        is_portrait = 1.0 if aspect < 0.92 else 0.0
        is_landscape = 1.0 if aspect > 1.15 else 0.0
        log_mp = math.log(1.0 + (float(orig_width) * float(orig_height)) / 1e6)

        paw_feats = [effective_flags[fn] for fn in PAWPULARITY_FLAG_NAMES] + [
            float(is_cat),
            aspect,
            is_portrait,
            is_landscape,
            log_mp,
        ]
        m2 = self.bundle["pawpularity_model"]
        base_paw = eval_json_trees(m2["trees"], paw_feats)

        optical_delta = 0.0
        if opt_diag is not None:
            optical_delta = 0.16 * (float(opt_diag["optical_quality_score"]) - 58.0)
        paw_score = min(100.0, max(1.0, base_paw + optical_delta))

        return {
            "pawpularity_score": paw_score,
            "base_checklist_pawpularity": base_paw,
            "optical_metrics": opt,
            "optical_diagnostics": opt_diag,
            "effective_flags": effective_flags,
        }

    def predict_counterfactuals(
        self,
        rec: Mapping[str, Any],
        base_risk: Mapping[str, Any] | None = None,
        optical_score: float | None = None,
    ) -> List[Dict[str, Any]]:
        """100% Non-Circular Conformal Deficit Coverage & Sensitivity-Audited Interventions."""
        if base_risk is None:
            base_risk = self.predict_care_risk_core(rec)
        sens_cfg = self.bundle["counterfactual_uplift"]["within_rescuer_sensitivity"]

        pet_type = _safe_int(rec.get("Type", 1), 1)
        size = min(4, max(1, _safe_int(rec.get("MaturitySize", 2), 2)))
        vacc = _safe_int(rec.get("Vaccinated", 2), 2)
        deworm = _safe_int(rec.get("Dewormed", 2), 2)
        steril = _safe_int(rec.get("Sterilized", 2), 2)
        photo_amt = max(0.0, _safe_float(rec.get("PhotoAmt", 1.0), 1.0))

        p100_lcb = float(base_risk["p_unadopted_100d_lcb"])
        p30 = float(base_risk["p_stay_30d"])
        conf_up_rm = float(base_risk["care_deficit"]["conformal_90_upper_deficit_rm"])
        daily_feed = float(base_risk["care_deficit"]["daily_feed_rate_rm"])

        interventions: List[Dict[str, Any]] = []

        def _add_item(
            action_id: str,
            label: str,
            cost_rm: float,
            covered_rm: float,
            intervention_type: str,
            fe_delta_days: float,
            rv_pct: float,
            ration_days_funded: float,
        ) -> None:
            long_stay_weight = 0.55 * p100_lcb + 0.45 * p30
            expected_longstay_rm_covered = covered_rm * long_stay_weight
            pct_conf_covered = 100.0 * min(1.0, covered_rm / max(15.0, conf_up_rm))
            interventions.append(
                {
                    "action_id": action_id,
                    "label": label,
                    "intervention_type": intervention_type,
                    "cost_rm": round_det(cost_rm, 6),
                    "cost_usd": round_det(cost_rm / FX_MYR_PER_USD, 6),
                    "deficit_covered_rm": round_det(covered_rm, 6),
                    "expected_longstay_liability_covered_rm": round_det(expected_longstay_rm_covered, 6),
                    "liability_covered_per_rm": round_det(expected_longstay_rm_covered / max(1.0, cost_rm), 6),
                    "pct_conformal_90_deficit_covered": round_det(pct_conf_covered, 6),
                    "care_days_funded_equivalent": round_det(ration_days_funded, 6),
                    "within_rescuer_fe_delta_days": round_det(fe_delta_days, 6),
                    "cinelli_hazlett_rv_pct": round_det(rv_pct, 6),
                    "causal_identification_status": "incurred_cost_coverage_non_causal",
                }
            )

        if deworm != 1:
            _add_item(
                "deworming",
                "Deworming Clinic Voucher (RM 20)",
                20.0,
                20.0,
                "mandatory_vet_deficit",
                float(sens_cfg["deworming_fe_delta_days"]),
                float(sens_cfg["deworming_rv_pct"]),
                20.0 / daily_feed,
            )
        if vacc != 1:
            _add_item(
                "vaccination",
                "Core 5-in-1 / FVRCP Vaccine Voucher (RM 35)",
                35.0,
                35.0,
                "mandatory_vet_deficit",
                float(sens_cfg["vaccination_fe_delta_days"]),
                float(sens_cfg["vaccination_rv_pct"]),
                35.0 / daily_feed,
            )
        if steril != 1:
            steril_full = 120.0 if pet_type == 2 else (150.0 if size <= 2 else 180.0)
            _add_item(
                "sterilization_circle",
                f"5-Guardian Spay/Neuter Circle (5x RM 16 = RM 80 Donor Share / RM {int(steril_full)} Clinic Value)",
                80.0,
                steril_full,
                "guardian_circle_vet_deficit",
                float(sens_cfg["sterilization_fe_delta_days"]),
                float(sens_cfg["sterilization_rv_pct"]),
                steril_full / daily_feed,
            )

        _add_item(
            "kibble_ration",
            "Shelter Ration Micro-Basket (RM 45 Feed Coverage)",
            45.0,
            45.0,
            "physical_ration_coverage",
            0.0,
            0.0,
            45.0 / daily_feed,
        )

        need_photo = (photo_amt < 5.0) or (optical_score is not None and optical_score < 68.0)
        if need_photo:
            interventions.append(
                {
                    "action_id": "ai_photo_profile_upgrade",
                    "label": "AI Photo Coach Reshoot (5 Clear Angles, RM 0 Client-Side)",
                    "intervention_type": "zero_cost_visibility_audit",
                    "cost_rm": 0.0,
                    "cost_usd": 0.0,
                    "deficit_covered_rm": 0.0,
                    "expected_longstay_liability_covered_rm": 0.0,
                    "liability_covered_per_rm": 0.0,
                    "pct_conformal_90_deficit_covered": 0.0,
                    "care_days_funded_equivalent": 0.0,
                    "within_rescuer_fe_delta_days": round_det(float(sens_cfg["photo_fe_delta_days"]), 6),
                    "cinelli_hazlett_rv_pct": round_det(float(sens_cfg["photo_rv_pct"]), 6),
                    "causal_identification_status": "observational_visibility_audit_non_identifiable",
                }
            )

        return interventions

    def predict_anomaly(self, rec: Mapping[str, Any]) -> Dict[str, Any]:
        afeats = extract_anomaly_features(rec, self.cohort_fee_stats)
        am = self.bundle["anomaly_model"]
        hgb_prob = eval_isotonic(am["isotonic"], eval_sigmoid(eval_json_trees(am["trees"], afeats)))
        oc_prob = compute_genuine_oneclass_score(afeats, am["oneclass_ref"])
        w_oc = float(am["oneclass_blend_weight"])
        prob = (1.0 - w_oc) * hgb_prob + w_oc * oc_prob

        thresh = float(am["threshold_lt_2pct_fpr"])
        fee_z_val = float(afeats[2])
        qty_z_val = float(afeats[3])
        is_flagged = bool(prob >= thresh)
        reasons: List[str] = []
        if afeats[4] > 0.5:
            reasons.append("Zero listing photos combined with elevated adoption fee (>= RM 160).")
        if afeats[5] > 0.5:
            reasons.append("Zero-photo urgent/injury solicitation plea — vet photo & invoice verification required.")
        if fee_z_val > 3.5:
            reasons.append("Adjusted fee per pet exceeds Malaysian species/breed rescuer norm (fee_z > 3.5).")
        if qty_z_val > 4.0 and afeats[10] < 0.55:
            reasons.append("Unusually large animal count paired with repetitive boilerplate text.")
        if afeats[13] >= 1.0:
            reasons.append("Direct off-platform cash/deposit solicitation phrasing detected.")
        if afeats[14] > 0.5:
            reasons.append("Biological contradiction: infant <=1 month marked sterilized with high/solicited fee.")
        if afeats[15] > 0.5:
            reasons.append("High fee (>= RM 300/pet) despite zero completed vaccination, deworming, or sterilization.")
        if is_flagged and not reasons:
            reasons.append("Elevated multi-signal anomaly pattern (one-class tail + HGB hybrid) — routed to vet-invoice escrow review.")
        return {
            "anomaly_score": prob,
            "oneclass_tail_score": oc_prob,
            "supervised_hgb_score": hgb_prob,
            "threshold_lt_2pct_fpr": thresh,
            "fee_z": fee_z_val,
            "quantity_z": qty_z_val,
            "flagged": is_flagged,
            "route_to_escrow_review": is_flagged,
            "risk_tier": "escrow_review" if is_flagged else ("watch" if prob >= 0.5 * thresh else "verified_normal"),
            "reasons": reasons,
        }

    def predict_all(
        self,
        rec: Mapping[str, Any],
        flags: Mapping[str, Any] | None = None,
        rgb_192: np.ndarray | None = None,
        orig_width: int = 192,
        orig_height: int = 192,
    ) -> Dict[str, Any]:
        is_cat = 1 if _safe_int(rec.get("Type", 1), 1) == 2 else 0
        risk = self.predict_care_risk_core(rec)
        vis = self.predict_pawpularity_and_vision(flags, rgb_192, orig_width, orig_height, is_cat=is_cat)
        opt_score = (
            float(vis["optical_diagnostics"]["optical_quality_score"])
            if vis["optical_diagnostics"] is not None
            else None
        )
        cfs = self.predict_counterfactuals(rec, base_risk=risk, optical_score=opt_score)
        anom = self.predict_anomaly(rec)

        # Exposure-Bounded Cluster-LTT (Theorem 2) + Concave Submodular Priority:
        p100 = float(risk["p_unadopted_100d"])
        p100_lcb = float(risk["p_unadopted_100d_lcb"])
        ltt_thresh = float(risk["cluster_ltt_threshold"])
        ltt_cert = bool(risk["cluster_ltt_certified"])
        p30 = float(risk["p_stay_30d"])
        inj = (float(risk["features"][21]) - 1.0) / 2.0
        urgency = 0.55 * p100 + 0.30 * p30 + 0.15 * inj
        paw_norm = float(vis["pawpularity_score"]) / 100.0
        is_dark = float(risk["features"][13])
        is_sen = float(risk["features"][6])
        is_mix = float(risk["features"][7])
        neglect_gap = min(
            0.98,
            max(0.10, (1.0 - 0.75 * paw_norm) + 0.12 * is_dark + 0.15 * is_sen + 0.08 * is_mix),
        )
        best_liab_per_rm = max([float(c["liability_covered_per_rm"]) for c in cfs if float(c["cost_rm"]) > 0], default=0.35)
        alloc_cfg = self.bundle["submodular_allocator"]["lcb_submodular_params"]
        pi0 = float(alloc_cfg["baseline_pi0"])
        lcb_excess = max(0.002, p100 - pi0)
        cert_mult = 1.25 if ltt_cert else 0.65
        submodular_priority = 100.0 * cert_mult * (0.65 * p100 + 0.35 * urgency) * (0.75 + 0.25 * neglect_gap) * (0.65 + 0.55 * best_liab_per_rm)

        return {
            "hebmc_stratum": risk["hebmc_stratum"],
            "cardinality_stratum": risk["cardinality_stratum"],
            "p_stay_7d": round_det(float(risk["p_stay_7d"]), 6),
            "p_stay_30d": round_det(float(risk["p_stay_30d"]), 6),
            "p_stay_90d": round_det(float(risk["p_stay_90d"]), 6),
            "p_unadopted_100d": round_det(p100, 6),
            "p_unadopted_100d_lcb": round_det(p100_lcb, 6),
            "cluster_ltt_threshold": round_det(ltt_thresh, 6),
            "cluster_ltt_certified": ltt_cert,
            "cluster_ltt_q_target": round_det(float(risk["cluster_ltt_q_target"]), 6),
            "cluster_cap_rm": round_det(float(risk["cluster_cap_rm"]), 6),
            "epistemic_uncertainty_sigma": round_det(float(risk["epistemic_sigma"]), 6),
            "cs_dcc_cls90_set": risk["cs_dcc_cls90_set"],
            "expected_days": round_det(float(risk["expected_days"]), 6),
            "care_deficit": risk["care_deficit"],
            "pawpularity_score": round_det(float(vis["pawpularity_score"]), 6),
            "optical_metrics": (
                {k: round_det(float(v), 6) for k, v in vis["optical_metrics"].items()}
                if vis["optical_metrics"] is not None
                else None
            ),
            "optical_diagnostics": vis["optical_diagnostics"],
            "effective_flags": vis["effective_flags"],
            "counterfactuals": cfs,
            "submodular_ranking": {
                "urgency": round_det(urgency, 6),
                "neglect_gap": round_det(neglect_gap, 6),
                "lcb_excess_risk": round_det(lcb_excess, 6),
                "cluster_ltt_margin": round_det(p100 - ltt_thresh, 6),
                "cluster_ltt_certified": ltt_cert,
                "best_liability_covered_per_rm": round_det(best_liab_per_rm, 6),
                "priority_score": round_det(submodular_priority, 6),
            },
            "anomaly": {
                "anomaly_score": round_det(float(anom["anomaly_score"]), 6),
                "oneclass_tail_score": round_det(float(anom["oneclass_tail_score"]), 6),
                "supervised_hgb_score": round_det(float(anom["supervised_hgb_score"]), 6),
                "threshold_lt_2pct_fpr": round_det(float(anom["threshold_lt_2pct_fpr"]), 6),
                "fee_z": round_det(float(anom["fee_z"]), 6),
                "quantity_z": round_det(float(anom["quantity_z"]), 6),
                "flagged": anom["flagged"],
                "route_to_escrow_review": anom["route_to_escrow_review"],
                "risk_tier": anom["risk_tier"],
                "reasons": anom["reasons"],
            },
        }

    def allocate_cohort_submodular(
        self,
        cohort_records: Sequence[Mapping[str, Any]],
        budget_rm: float = 10000.0,
        regime: str = "M2_itemized_vet_micro_baskets",
        q_target: float | None = None,
    ) -> Dict[str, Any]:
        """Exact Minoux Lazy-Heap Cohort Allocator with Exposure-Bounded Cluster-LTT Certification (Theorem 2).

        Enforces per-rescuer cluster cap c_max_cluster_rm AND finite-sample Cluster-LTT admission threshold
        lambda_hat_{q, delta}, routing any uncertified remainder safely to Emergency Vet Escrow Reserve.
        Matches `allocateCohortSubmodular` in `pawbridge_inference_ref.js` to max_abs_diff == 0.0.
        """
        cfg = self.bundle["submodular_allocator"]["lcb_submodular_params"]
        ltt_cfg = self.bundle["submodular_allocator"]["cluster_ltt_certification"]
        tau_p = float(cfg["tau_pet_rm"])
        tau_r = float(cfg["tau_resc_rm"])
        c_max = float(ltt_cfg["c_max_cluster_rm"])

        if q_target is None:
            q_eff = float(ltt_cfg["default_q"])
            lam_cert = float(ltt_cfg["default_threshold_lambda"])
        elif float(q_target) >= 1.0:
            q_eff = 1.0
            lam_cert = 0.0
        else:
            q_eff = float(q_target)
            q_key = f"{q_eff:.2f}"
            lam_cert = float(ltt_cfg["thresholds_by_q"].get(q_key, ltt_cfg["default_threshold_lambda"]))

        m_c = len(cohort_records)
        resc_map: Dict[str, int] = {}
        pet_resc = [0] * m_c
        w_pet = [0.0] * m_c
        pet_admitted = [False] * m_c
        items: List[Tuple[int, str, float, float]] = []

        for loc_i, rec in enumerate(cohort_records):
            rid = str(rec.get("RescuerID", f"solo_{loc_i}"))
            if rid not in resc_map:
                resc_map[rid] = len(resc_map)
            pet_resc[loc_i] = resc_map[rid]

            risk = self.predict_care_risk_core(rec)
            p100 = float(risk["p_unadopted_100d"])
            w_pet[loc_i] = max(0.001, p100)
            pet_admitted[loc_i] = p100 >= lam_cert

            pet_type = _safe_int(rec.get("Type", 1), 1)
            size = min(4, max(1, _safe_int(rec.get("MaturitySize", 2), 2)))
            steril_unit = 120.0 if pet_type == 2 else (150.0 if size <= 2 else 180.0)

            if regime == "M1_lump_sum_full_deficit":
                ask = max(60.0, float(risk["care_deficit"]["unmet_vet_rm"]) + float(risk["care_deficit"]["daily_feed_rate_rm"]) * 45.0 * (max(1, min(10, _safe_int(rec.get("Quantity", 1), 1))) ** 0.80))
                items.append((loc_i, "lump_sum", ask, ask))
            else:
                if _safe_int(rec.get("Sterilized", 2), 2) != 1:
                    d_cost = steril_unit if regime == "M2_itemized_vet_micro_baskets" else 80.0
                    items.append((loc_i, "sterilization", d_cost, steril_unit))
                items.append((loc_i, "kibble_ration", 45.0, 45.0))
                if _safe_int(rec.get("Vaccinated", 2), 2) != 1:
                    items.append((loc_i, "vaccination", 35.0, 35.0))
                if _safe_int(rec.get("Dewormed", 2), 2) != 1:
                    items.append((loc_i, "deworming", 20.0, 20.0))

        n_items = len(items)
        n_resc = len(resc_map)
        pet_v = [0.0] * m_c
        resc_u = [0.0] * n_resc
        resc_spend = [0.0] * n_resc
        pet_ver = [0] * m_c
        resc_ver = [0] * n_resc

        def _marginal_density(k_idx: int) -> float:
            p_i, _, c_e, v_e = items[k_idx]
            r_i = pet_resc[p_i]
            dh = w_pet[p_i] * (tau_p * math.log(1.0 + (pet_v[p_i] + v_e) / tau_p) - tau_p * math.log(1.0 + pet_v[p_i] / tau_p))
            dr = tau_r * math.log(1.0 + (resc_u[r_i] + dh) / tau_r) - tau_r * math.log(1.0 + resc_u[r_i] / tau_r)
            return (dr / c_e) + 1e-7 * c_e

        heap: List[List[Any]] = []
        cap_lim = min(float(budget_rm), c_max)
        for k in range(n_items):
            p_i, _, c_e, _ = items[k]
            if pet_admitted[p_i] and c_e <= cap_lim + 1e-9:
                dens = _marginal_density(k)
                _heap_push(heap, [dens, c_e, k, 0, 0])

        n_admitted_items = len(heap)
        rem = float(budget_rm)
        selected_indices: List[int] = []
        spend_by_pet = [0.0] * m_c
        cov_by_pet = [0.0] * m_c
        lazy_evals = n_admitted_items
        naive_evals = 0

        while heap and rem >= 20.0:
            node = _heap_pop(heap)
            _, c_e, k_idx, pv_seen, rv_seen = node
            p_i = items[k_idx][0]
            r_i = pet_resc[p_i]
            if c_e > rem or resc_spend[r_i] + c_e > c_max + 1e-9:
                continue
            if pv_seen != pet_ver[p_i] or rv_seen != resc_ver[r_i]:
                new_dens = _marginal_density(k_idx)
                lazy_evals += 1
                _heap_push(heap, [new_dens, c_e, k_idx, pet_ver[p_i], resc_ver[r_i]])
                continue

            naive_evals += (n_admitted_items - len(selected_indices))
            selected_indices.append(k_idx)
            v_e = items[k_idx][3]
            old_h = w_pet[p_i] * tau_p * math.log(1.0 + pet_v[p_i] / tau_p)
            pet_v[p_i] += v_e
            new_h = w_pet[p_i] * tau_p * math.log(1.0 + pet_v[p_i] / tau_p)
            resc_u[r_i] += (new_h - old_h)
            resc_spend[r_i] += c_e
            pet_ver[p_i] += 1
            resc_ver[r_i] += 1
            spend_by_pet[p_i] += c_e
            cov_by_pet[p_i] += v_e
            rem -= c_e

        obj_val = sum(tau_r * math.log(1.0 + u_g / tau_r) for u_g in resc_u)
        n_pets_funded = sum(1 for s in spend_by_pet if s >= 20.0)
        return {
            "n_listings": m_c,
            "n_candidate_items": n_items,
            "n_admitted_items": n_admitted_items,
            "n_selected_items": len(selected_indices),
            "n_pets_funded": n_pets_funded,
            "target_false_spend_q": round_det(q_eff, 6),
            "certified_threshold_lambda": round_det(lam_cert, 6),
            "cluster_cap_rm": round_det(c_max, 6),
            "total_spent_rm": round_det(float(budget_rm - rem), 6),
            "escrow_reserve_rm": round_det(float(rem), 6),
            "objective_value": round_det(obj_val, 6),
            "lazy_heap_evals": int(lazy_evals),
            "naive_quadratic_evals": int(naive_evals),
        }


def generate_js_reference_engine_source() -> str:
    """Emit zero-dependency ES/CommonJS compatible JS inference & cohort allocator matching v4.0.0 to 0.0."""
    urg_json = json.dumps(list(URGENCY_KEYWORDS))
    warm_json = json.dumps(list(WARMTH_KEYWORDS))
    solic_json = json.dumps(list(SOLICITATION_KEYWORDS))
    gen_names_json = json.dumps(sorted(GENERIC_NAMES))
    paw_flags_json = json.dumps(PAWPULARITY_FLAG_NAMES)

    return f"""/**
 * PawBridge CS-DCC + CV-CBC + Exposure-Bounded Cluster-LTT v5.0.0 Zero-Cost Browser Engine (Reference Implementation)
 * 3-Bagged HGB + RF + Scaled Logistic + CV-CBC Convex Brier Multicalibration + 3-Stratum CS-DCC 90% Conformal
 * + Exposure-Bounded Cluster-LTT False-Spend Control + Exact Minoux Lazy-Heap Cohort Allocator.
 * 100% deterministic IEEE-754 float64 parity (max_abs_diff == 0.0 vs Python).
 */
const FX_MYR_PER_USD = {FX_MYR_PER_USD};
const CANVAS_SIZE = {CANVAS_SIZE};
const URGENCY_KEYWORDS = {urg_json};
const WARMTH_KEYWORDS = {warm_json};
const SOLICITATION_KEYWORDS = {solic_json};
const GENERIC_NAMES = new Set({gen_names_json});
const PAWPULARITY_FLAG_NAMES = {paw_flags_json};

function safeFloat(val, defVal = 0.0) {{
  if (val === null || val === undefined || val === "") return defVal;
  const f = Number(val);
  return Number.isFinite(f) ? f : defVal;
}}

function safeInt(val, defVal = 0) {{
  return Math.round(safeFloat(val, defVal));
}}

function cleanText(val) {{
  if (val === null || val === undefined) return "";
  if (typeof val === "number" && !Number.isFinite(val)) return "";
  return String(val);
}}

function tokenizeWords(text) {{
  const m = text.toLowerCase().match(/[a-z0-9]+/g);
  return m ? m : [];
}}

function tokenizeLexSet(text) {{
  const m = text.toLowerCase().match(/[a-z0-9]{{2,}}/g);
  if (!m) return [];
  return Array.from(new Set(m)).sort();
}}

function roundTo(val, digits) {{
  const p = Math.pow(10, digits);
  if (val >= 0.0) return Math.floor(val * p + 0.5) / p;
  return -Math.floor((-val) * p + 0.5) / p;
}}

function evalJsonTrees(modelDict, features) {{
  let acc = Number(modelDict.baseline);
  const trees = modelDict.trees;
  for (let t = 0; t < trees.length; t++) {{
    const nodes = trees[t];
    let idx = 0;
    while (true) {{
      const nd = nodes[idx];
      if (nd[0] === 1) {{
        acc += nd[1];
        break;
      }}
      const fval = features[nd[1]];
      if (Number.isNaN(fval)) {{
        idx = nd[5] === 1 ? nd[3] : nd[4];
      }} else if (fval <= nd[2]) {{
        idx = nd[3];
      }} else {{
        idx = nd[4];
      }}
    }}
  }}
  return acc;
}}

function evalRfMeanAndStd(modelDict, features) {{
  const trees = modelDict.trees;
  const nT = trees.length;
  let acc = 0.0;
  let sqAcc = 0.0;
  for (let t = 0; t < nT; t++) {{
    const nodes = trees[t];
    let idx = 0;
    while (true) {{
      const nd = nodes[idx];
      if (nd[0] === 1) {{
        const vScaled = nd[1];
        const pTree = vScaled * nT;
        acc += vScaled;
        sqAcc += pTree * pTree;
        break;
      }}
      const fval = features[nd[1]];
      if (Number.isNaN(fval)) {{
        idx = nd[5] === 1 ? nd[3] : nd[4];
      }} else if (fval <= nd[2]) {{
        idx = nd[3];
      }} else {{
        idx = nd[4];
      }}
    }}
  }}
  const meanP = acc;
  const varP = Math.max(0.0, (sqAcc / Math.max(1, nT)) - meanP * meanP);
  return [Math.min(0.999, Math.max(0.001, meanP)), Math.sqrt(varP)];
}}

function evalSigmoid(x) {{
  if (x >= 0.0) {{
    const z = Math.exp(-x);
    return 1.0 / (1.0 + z);
  }}
  const z = Math.exp(x);
  return z / (1.0 + z);
}}

function evalScaledLogisticProb(lrDict, features) {{
  const means = lrDict.mean;
  const scales = lrDict.scale;
  const coefs = lrDict.coef;
  let acc = Number(lrDict.intercept);
  for (let i = 0; i < coefs.length; i++) {{
    const sc = scales[i];
    const z = (features[i] - means[i]) / (sc > 1e-12 ? sc : 1.0);
    acc += coefs[i] * z;
  }}
  return evalSigmoid(acc);
}}

function evalIsotonic(isoDict, val) {{
  const xs = isoDict.x;
  const ys = isoDict.y;
  const n = xs.length;
  if (val <= xs[0]) return ys[0];
  if (val >= xs[n - 1]) return ys[n - 1];
  let lo = 0;
  let hi = n - 1;
  while (lo + 1 < hi) {{
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= val) lo = mid;
    else hi = mid;
  }}
  const dx = xs[hi] - xs[lo];
  if (dx <= 0.0) return ys[lo];
  const t = (val - xs[lo]) / dx;
  return ys[lo] + t * (ys[hi] - ys[lo]);
}}

function computeHebmcGroupKeys(rec) {{
  const petType = safeInt(rec.Type ?? 1, 1) === 2 ? 2 : 1;
  const ageM = Math.max(0.0, safeFloat(rec.Age ?? 6.0, 6.0));
  const ageTier = ageM <= 3.0 ? 0 : (ageM < 84.0 ? 1 : 2);
  let rt = "rtu";
  const rawCnt = rec.RescuerListingCount;
  const rawTier = rec.RescuerTier;
  if (rawCnt !== null && rawCnt !== undefined && String(rawCnt).trim() !== "") {{
    const cnt = safeFloat(rawCnt, -1.0);
    if (cnt >= 0.0) {{
      if (cnt <= 1.0) rt = "rt0";
      else if (cnt <= 3.0) rt = "rt1";
      else rt = "rt2";
    }}
  }} else if (rawTier !== null && rawTier !== undefined && String(rawTier).trim() !== "") {{
    const ts = String(rawTier).trim().toLowerCase();
    if (ts === "0" || ts === "rt0" || ts === "singleton" || ts === "solo" || ts === "individual") rt = "rt0";
    else if (ts === "rt1" || ts === "small") rt = "rt1";
    else if (ts === "1" || ts === "2" || ts === "3" || ts === "rt2" || ts === "rt3" || ts === "foster" || ts === "medium" || ts === "shelter" || ts === "high" || ts === "institutional") rt = "rt2";
  }}
  return [`${{rt}}_at${{ageTier}}`, `${{rt}}_at${{ageTier}}_pt${{petType}}`];
}}

function applyCvcbcCalibration(rawProb, calDict, parentKey, fineKey) {{
  const eps = 1e-5;
  const pc = Math.min(1.0 - eps, Math.max(eps, rawProb));
  const logitRaw = Math.log(pc / (1.0 - pc));
  const gAb = calDict.global_ab;
  const cMap = calDict.coarse_ab;
  const fMap = calDict.fine_ab;
  const lMap = calDict.lam_map;

  const cPair = Object.prototype.hasOwnProperty.call(cMap, parentKey) ? cMap[parentKey] : gAb;
  const gCoarse = evalSigmoid(Number(cPair[0]) * logitRaw + Number(cPair[1]));
  const fPair = Object.prototype.hasOwnProperty.call(fMap, fineKey) ? fMap[fineKey] : cPair;
  const gFine = evalSigmoid(Number(fPair[0]) * logitRaw + Number(fPair[1]));
  const lam = Object.prototype.hasOwnProperty.call(lMap, fineKey) ? Number(lMap[fineKey]) : 0.0;
  return (1.0 - lam) * gCoarse + lam * gFine;
}}

function extractTabularFeatures(rec, bundle) {{
  const lookups = bundle.lookups;
  const globalPrior = Number(lookups.global_stay4_prior);
  const petType = safeInt(rec.Type ?? 1, 1);
  const isCat = petType === 2 ? 1.0 : 0.0;

  const ageMonths = Math.max(0.0, safeFloat(rec.Age ?? 6.0, 6.0));
  const log1pAge = Math.log(1.0 + ageMonths);
  const sqrtAge = Math.sqrt(ageMonths);
  const isInfant = ageMonths <= 2.0 ? 1.0 : 0.0;
  const isJuvenile = ageMonths <= 6.0 ? 1.0 : 0.0;
  const isSenior = ageMonths >= 84.0 ? 1.0 : 0.0;

  const breed1 = safeInt(rec.Breed1 ?? 307, 307);
  const breed2 = safeInt(rec.Breed2 ?? 0, 0);
  const isMixedBreed = (breed1 === 0 || breed1 === 307 || breed2 !== 0) ? 1.0 : 0.0;
  const hasB2 = breed2 !== 0 ? 1.0 : 0.0;

  const genderCode = Math.min(3, Math.max(1, safeInt(rec.Gender ?? 1, 1)));
  const maturitySize = Math.min(4, Math.max(1, safeInt(rec.MaturitySize ?? 2, 2)));
  const furLength = Math.min(3, Math.max(1, safeInt(rec.FurLength ?? 1, 1)));

  const c1 = safeInt(rec.Color1 ?? 1, 1);
  const c2 = safeInt(rec.Color2 ?? 0, 0);
  const c3 = safeInt(rec.Color3 ?? 0, 0);
  const numColors = (c1 > 0 ? 1 : 0) + (c2 > 0 ? 1 : 0) + (c3 > 0 ? 1 : 0);
  const isDarkCoat = ((c1 === 1 || c1 === 2) && (c2 === 0 || c2 === 1 || c2 === 2)) ? 1.0 : 0.0;

  const vacc = safeInt(rec.Vaccinated ?? 2, 2);
  const deworm = safeInt(rec.Dewormed ?? 2, 2);
  const steril = safeInt(rec.Sterilized ?? 2, 2);

  const health = Math.min(3, Math.max(1, safeInt(rec.Health ?? 1, 1)));
  const quantity = Math.max(1.0, Math.min(30.0, safeFloat(rec.Quantity ?? 1.0, 1.0)));
  const log1pQty = Math.log(1.0 + quantity);

  const fee = Math.max(0.0, safeFloat(rec.Fee ?? 0.0, 0.0));
  const isFree = fee <= 0.0 ? 1.0 : 0.0;
  const log1pFee = Math.log(1.0 + fee);
  const feePerPet = fee / quantity;

  const photoAmt = Math.max(0.0, Math.min(30.0, safeFloat(rec.PhotoAmt ?? 1.0, 1.0)));
  const log1pPhotos = Math.log(1.0 + photoAmt);
  const zeroPhotos = photoAmt <= 0.0 ? 1.0 : 0.0;
  const videoAmt = Math.max(0.0, Math.min(10.0, safeFloat(rec.VideoAmt ?? 0.0, 0.0)));

  const rawName = cleanText(rec.Name ?? "").trim().toLowerCase().replace(/[^a-z0-9 ]+/g, "").trim();
  const hasMeaningfulName = (rawName.length < 2 || GENERIC_NAMES.has(rawName)) ? 0.0 : 1.0;

  const desc = cleanText(rec.Description ?? "");
  const log1pDescChars = Math.log(1.0 + desc.length);
  const lexCfg = lookups.lexical_scorer;
  let lexScore = Number(lexCfg.bias);
  const lexW = lexCfg.weights;
  for (const tok of tokenizeLexSet(desc)) {{
    if (Object.prototype.hasOwnProperty.call(lexW, tok)) {{
      lexScore += Number(lexW[tok]);
    }}
  }}

  const stateId = safeInt(rec.State ?? 41326, 41326);
  const bMap = lookups.breed1_stay4_priors;
  const bfMap = lookups.breed1_freqs;
  const sMap = lookups.state_stay4_priors;
  const breed1Prior = Object.prototype.hasOwnProperty.call(bMap, String(breed1)) ? Number(bMap[String(breed1)]) : globalPrior;
  const breed1Freq = Object.prototype.hasOwnProperty.call(bfMap, String(breed1)) ? Number(bfMap[String(breed1)]) : 0.001;
  const logBreed1Freq = Math.log(breed1Freq + 1e-5);
  const statePrior = Object.prototype.hasOwnProperty.call(sMap, String(stateId)) ? Number(sMap[String(stateId)]) : globalPrior;

  return [
    isCat, ageMonths, log1pAge, sqrtAge, isInfant, isJuvenile, isSenior,
    isMixedBreed, hasB2, genderCode, maturitySize, furLength, numColors,
    isDarkCoat, c1,
    vacc === 1 ? 1.0 : 0.0, vacc === 2 ? 1.0 : 0.0,
    deworm === 1 ? 1.0 : 0.0, deworm === 2 ? 1.0 : 0.0,
    steril === 1 ? 1.0 : 0.0, steril === 2 ? 1.0 : 0.0,
    health, quantity, log1pQty, isFree, log1pFee, feePerPet,
    photoAmt, log1pPhotos, zeroPhotos, videoAmt,
    hasMeaningfulName, log1pDescChars, breed1Prior, logBreed1Freq, statePrior, lexScore
  ];
}}

function extractAnomalyFeatures(rec, bundle) {{
  const petType = safeInt(rec.Type ?? 1, 1);
  const breed1 = safeInt(rec.Breed1 ?? 307, 307);
  const breed2 = safeInt(rec.Breed2 ?? 0, 0);
  const isMixed = (breed1 === 0 || breed1 === 307 || breed2 !== 0) ? 1 : 0;
  const cohortKey = `${{petType}}_${{isMixed}}`;
  const stats = bundle.anomaly_model.cohort_fee_stats[cohortKey] || [0.0, 50.0, 1.0, 1.5];
  const medFee = Number(stats[0]);
  const iqrFee = Number(stats[1]);
  const medQty = stats.length >= 4 ? Number(stats[2]) : 1.0;
  const iqrQty = stats.length >= 4 ? Number(stats[3]) : 1.5;

  const fee = Math.max(0.0, safeFloat(rec.Fee ?? 0.0, 0.0));
  const quantity = Math.max(1.0, safeFloat(rec.Quantity ?? 1.0, 1.0));
  const feePerPet = fee / quantity;
  const log1pFee = Math.log(1.0 + fee);

  const ageMonths = Math.max(0.0, safeFloat(rec.Age ?? 6.0, 6.0));
  const steril = safeInt(rec.Sterilized ?? 2, 2);
  const vacc = safeInt(rec.Vaccinated ?? 2, 2);
  const deworm = safeInt(rec.Dewormed ?? 2, 2);
  const photoAmt = Math.max(0.0, safeFloat(rec.PhotoAmt ?? 1.0, 1.0));

  const desc = cleanText(rec.Description ?? "");
  const descCharLen = desc.length;
  const words = tokenizeWords(desc);
  const descWordCount = words.length;
  const uniqueSet = new Set(words);
  const uniqueRatio = words.length > 0 ? (uniqueSet.size / Math.max(1.0, descWordCount)) : 0.0;

  const descLower = desc.toLowerCase();
  let urgHits = 0;
  for (const kw of URGENCY_KEYWORDS) if (descLower.includes(kw)) urgHits += 1;
  let warmHits = 0;
  for (const kw of WARMTH_KEYWORDS) if (descLower.includes(kw)) warmHits += 1;
  let solicHits = 0;
  for (const kw of SOLICITATION_KEYWORDS) if (descLower.includes(kw)) solicHits += 1;
  const excessUrg = (photoAmt >= 1.0 && solicHits === 0) ? Math.max(0, urgHits - 1) : urgHits;
  const urgencyDensity = excessUrg / Math.max(5.0, descWordCount);

  const vetVerifiedCredit = ((vacc === 1 || steril === 1) && photoAmt >= 2.0 && descWordCount >= 16.0) ? 80.0 : 0.0;
  const adjustedFee = Math.max(0.0, feePerPet - vetVerifiedCredit);
  const feeZ = (adjustedFee - medFee) / Math.max(35.0, iqrFee);
  const quantityZ = (quantity - medQty) / Math.max(1.5, iqrQty);

  const zeroPhotoHighFee = (photoAmt <= 0.0 && fee >= 160.0) ? 1.0 : 0.0;
  const zeroPhotoInjuryPlea = (photoAmt <= 0.0 && (urgHits >= 1 || solicHits >= 1)) ? 1.0 : 0.0;
  const contradictoryYoungSterilized = (ageMonths <= 1.0 && steril === 1 && (fee >= 160.0 || solicHits >= 1.0 || photoAmt <= 0.0)) ? 1.0 : 0.0;
  const unverifiedMedicalHighFee = (vacc !== 1 && deworm !== 1 && steril !== 1 && feePerPet >= 300.0) ? 1.0 : 0.0;

  return [
    log1pFee, feePerPet, feeZ, quantityZ, zeroPhotoHighFee, zeroPhotoInjuryPlea,
    photoAmt, quantity, descCharLen, descWordCount, uniqueRatio, urgencyDensity,
    warmHits, solicHits, contradictoryYoungSterilized, unverifiedMedicalHighFee
  ];
}}

function computeGenuineOneClassScore(afeats, oneclassRef) {{
  const zFz = Math.max(0.0, afeats[2] - 1.5);
  const zQz = Math.max(0.0, afeats[3] - 1.5);
  const zNoPhoto = afeats[6] <= 0.0 ? 2.8 : 0.0;
  const zLowUniq = afeats[9] >= 6.0 ? Math.max(0.0, (0.65 - afeats[10]) / 0.12) : 0.0;
  const zShort = (afeats[2] > 2.5 || afeats[6] <= 0.0) ? Math.max(0.0, (7.0 - afeats[9]) / 3.5) : 0.0;
  const zUrg = 4.0 * afeats[11];
  const zSol = 2.4 * afeats[13];
  const zFlags = 2.8 * (afeats[4] + afeats[5] + afeats[14] + afeats[15]);

  const rawEnergy = (
    0.28 * (zFz * zFz) + 0.16 * (zQz * zQz) + 0.18 * (zNoPhoto * zNoPhoto) +
    0.16 * (zLowUniq * zLowUniq) + 0.14 * (zShort * zShort) +
    0.22 * (zUrg * zUrg) + 0.28 * (zSol * zSol) + 0.34 * zFlags
  );
  return 1.0 - Math.exp(-0.20 * rawEnergy);
}}

function extractOpticalFeaturesFromPixels(pixels, origWidth = 192, origHeight = 192, stride = 4) {{
  const N = CANVAS_SIZE;
  const totalPx = N * N;
  const lum = new Float64Array(totalPx);
  let sumLum = 0.0;
  let sumWarmth = 0.0;

  for (let i = 0; i < totalPx; i++) {{
    const base = i * stride;
    const r = pixels[base];
    const g = pixels[base + 1];
    const b = pixels[base + 2];
    const l = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;
    lum[i] = l;
    sumLum += l;
    sumWarmth += (r - b) / (r + g + b + 1.0);
  }}
  const luminanceMean = sumLum / totalPx;
  const warmthRatio = sumWarmth / totalPx;

  let sumSqDiff = 0.0;
  for (let i = 0; i < totalPx; i++) {{
    const d = lum[i] - luminanceMean;
    sumSqDiff += d * d;
  }}
  const contrastRms = Math.sqrt(sumSqDiff / totalPx);

  const intCount = (N - 2) * (N - 2);
  const lap = new Float64Array(intCount);
  let lapSum = 0.0;
  let k = 0;
  for (let y = 1; y < N - 1; y++) {{
    const row = y * N;
    for (let x = 1; x < N - 1; x++) {{
      const v = lum[row - N + x] + lum[row + N + x] + lum[row + x - 1] + lum[row + x + 1] - 4.0 * lum[row + x];
      lap[k++] = v;
      lapSum += v;
    }}
  }}
  const lapMean = lapSum / intCount;
  let lapVarSum = 0.0;
  for (let i = 0; i < intCount; i++) {{
    const d = lap[i] - lapMean;
    lapVarSum += d * d;
  }}
  const sharpnessLaplacian = Math.log(1.0 + 1000.0 * (lapVarSum / intCount));

  const c0 = N >> 2;
  const c1 = (3 * N) >> 2;
  let totalGrad = 0.0;
  let centerGrad = 0.0;
  const totalGradCnt = (N - 1) * (N - 1);
  const centerGradCnt = (c1 - c0) * (c1 - c0);

  for (let y = 0; y < N - 1; y++) {{
    const row = y * N;
    const inY = y >= c0 && y < c1;
    for (let x = 0; x < N - 1; x++) {{
      const g = Math.abs(lum[row + x + 1] - lum[row + x]) + Math.abs(lum[row + N + x] - lum[row + x]);
      totalGrad += g;
      if (inY && x >= c0 && x < c1) centerGrad += g;
    }}
  }}
  const borderMean = (totalGrad - centerGrad) / Math.max(1.0, totalGradCnt - centerGradCnt);
  const centerMean = centerGrad / Math.max(1.0, centerGradCnt);
  const centerFraming = centerMean / (borderMean + 1e-6);
  const aspectRatio = Math.min(2.5, Math.max(0.4, origWidth / Math.max(1.0, origHeight)));

  return {{
    sharpness_laplacian: sharpnessLaplacian,
    luminance_mean: luminanceMean,
    contrast_rms: contrastRms,
    warmth_ratio: warmthRatio,
    center_framing: centerFraming,
    aspect_ratio: aspectRatio
  }};
}}

function computeOpticalDiagnostics(opt) {{
  const sharp = opt.sharpness_laplacian;
  const lum = opt.luminance_mean;
  const contrast = opt.contrast_rms;
  const warmth = opt.warmth_ratio;
  const framing = opt.center_framing;

  const sharpScore = Math.min(1.0, Math.max(0.0, (sharp - 0.35) / 2.45));
  const lumPenalty = Math.abs(lum - 0.54);
  const lumScore = Math.min(1.0, Math.max(0.0, 1.0 - Math.max(0.0, lumPenalty - 0.08) / 0.38));
  const contrastScore = Math.min(1.0, Math.max(0.0, (contrast - 0.06) / 0.18));
  const framingScore = Math.min(1.0, Math.max(0.0, (framing - 0.70) / 0.85));
  const warmthScore = Math.min(1.0, Math.max(0.0, 1.0 - Math.abs(warmth - 0.04) / 0.25));

  const opticalScore = 100.0 * (
    0.34 * sharpScore + 0.24 * lumScore + 0.16 * contrastScore + 0.18 * framingScore + 0.08 * warmthScore
  );

  const inferredBlur = sharp < 0.85 ? 1 : 0;
  const inferredFocus = (sharp >= 1.45 && framing >= 1.08) ? 1 : 0;
  const inferredNear = framing >= 1.18 ? 1 : 0;
  const inferredEyesFace = (sharp >= 1.05 && lum >= 0.24 && lum <= 0.86) ? 1 : 0;
  const inferredOcclusion = (framing < 0.82 || lum < 0.18) ? 1 : 0;

  const coachTips = [];
  if (inferredBlur || sharp < 1.15) {{
    coachTips.push("Tap pet's eyes to lock focus and steady elbows; low sharpness triggers scroll-past.");
  }}
  if (lum < 0.32) {{
    coachTips.push("Face pet toward natural window/morning shade; dark coats lose facial detail below 0.32 luminance.");
  }} else if (lum > 0.82) {{
    coachTips.push("Avoid harsh midday backlight; reduce exposure slightly so fur texture stays visible.");
  }}
  if (framing < 1.02) {{
    coachTips.push("Crouch to pet eye-level so subject fills the center 50% of frame and clutter stays peripheral.");
  }}
  if (contrast < 0.11) {{
    coachTips.push("Use a contrasting clean background (e.g., warm mat or grass for dark-coated pets).");
  }}
  if (coachTips.length === 0) {{
    coachTips.push("Strong optical clarity and eye-level framing — add 3–4 angles + a short playful video!");
  }}

  return {{
    optical_quality_score: roundTo(opticalScore, 6),
    suggested_flags: {{
      "Subject Focus": inferredFocus,
      "Eyes": inferredEyesFace,
      "Face": inferredEyesFace,
      "Near": inferredNear,
      "Action": 0,
      "Accessory": 0,
      "Group": 0,
      "Collage": 0,
      "Human": 0,
      "Occlusion": inferredOcclusion,
      "Info": 0,
      "Blur": inferredBlur
    }},
    coach_tips: coachTips
  }};
}}

function computeMalaysianCareDeficit(rec, expectedDays, pUnadopted100d, conformalQ90DaysAdd = 42.0) {{
  const petType = safeInt(rec.Type ?? 1, 1);
  const size = Math.min(4, Math.max(1, safeInt(rec.MaturitySize ?? 2, 2)));
  const vacc = safeInt(rec.Vaccinated ?? 2, 2);
  const deworm = safeInt(rec.Dewormed ?? 2, 2);
  const steril = safeInt(rec.Sterilized ?? 2, 2);
  const health = Math.min(3, Math.max(1, safeInt(rec.Health ?? 1, 1)));
  const qty = Math.max(1, Math.min(10, safeInt(rec.Quantity ?? 1, 1)));
  const fee = Math.max(0.0, safeFloat(rec.Fee ?? 0.0, 0.0));

  const vaccFactor = vacc === 1 ? 0.0 : (vacc === 3 ? 0.65 : 1.0);
  const dewormFactor = deworm === 1 ? 0.0 : (deworm === 3 ? 0.65 : 1.0);
  const sterilFactor = steril === 1 ? 0.0 : (steril === 3 ? 0.65 : 1.0);

  const sterilUnitRm = petType === 2 ? 120.0 : (size <= 2 ? 150.0 : 180.0);
  const dailyFeedRm = petType === 2 ? 2.50 : (size === 1 ? 3.00 : (size === 2 ? 3.60 : 4.50));
  const injuryUnitRm = health === 1 ? 0.0 : (health === 2 ? 85.0 : 260.0);
  const groupScale = Math.pow(qty, 0.80);

  const vaccinationRm = 35.0 * vaccFactor * groupScale;
  const dewormingRm = 20.0 * dewormFactor * groupScale;
  const sterilizationRm = sterilUnitRm * sterilFactor * groupScale;
  const injuryTriageRm = injuryUnitRm * groupScale;
  const unmetVetRm = vaccinationRm + dewormingRm + sterilizationRm + injuryTriageRm;

  const expectedFeedRm = dailyFeedRm * Math.max(1.0, expectedDays) * groupScale;
  const grossCareCostRm = unmetVetRm + expectedFeedRm;
  const recoverableFeeOffsetRm = Math.min(fee, 120.0) * Math.max(0.0, 1.0 - pUnadopted100d) * 0.50;
  const expectedDeficitRm = Math.max(15.0, grossCareCostRm - recoverableFeeOffsetRm);

  const conformalUpperDays = Math.min(135.0, Math.max(expectedDays, expectedDays + conformalQ90DaysAdd));
  const conformalLowerDays = Math.max(0.0, expectedDays - 0.65 * conformalQ90DaysAdd);
  const conformalUpperDeficitRm = Math.max(
    expectedDeficitRm,
    unmetVetRm + dailyFeedRm * conformalUpperDays * groupScale - 0.5 * recoverableFeeOffsetRm
  );

  return {{
    vaccination_rm: roundTo(vaccinationRm, 6),
    deworming_rm: roundTo(dewormingRm, 6),
    sterilization_rm: roundTo(sterilizationRm, 6),
    sterilization_unit_rm: roundTo(sterilUnitRm, 6),
    injury_triage_rm: roundTo(injuryTriageRm, 6),
    unmet_vet_rm: roundTo(unmetVetRm, 6),
    daily_feed_rate_rm: roundTo(dailyFeedRm, 6),
    expected_feed_rm: roundTo(expectedFeedRm, 6),
    gross_care_cost_rm: roundTo(grossCareCostRm, 6),
    recoverable_fee_offset_rm: roundTo(recoverableFeeOffsetRm, 6),
    expected_deficit_rm: roundTo(expectedDeficitRm, 6),
    expected_deficit_usd: roundTo(expectedDeficitRm / FX_MYR_PER_USD, 6),
    conformal_90_lower_days: roundTo(conformalLowerDays, 6),
    conformal_90_upper_days: roundTo(conformalUpperDays, 6),
    conformal_90_upper_deficit_rm: roundTo(conformalUpperDeficitRm, 6),
    conformal_90_upper_deficit_usd: roundTo(conformalUpperDeficitRm / FX_MYR_PER_USD, 6)
  }};
}}

function predictCareRiskCore(rec, bundle) {{
  const feats = extractTabularFeatures(rec, bundle);
  const m1 = bundle.care_risk_model;
  const [wHgb, wRf, wLr] = m1.ensemble_weights;

  const p7Raw = evalSigmoid(evalJsonTrees(m1.stay_7d_hgb, feats));
  const p30Hgb = evalSigmoid(evalJsonTrees(m1.stay_30d_hgb, feats));
  const [p30Rf] = evalRfMeanAndStd(m1.stay_30d_rf, feats);
  const p30Lr = evalScaledLogisticProb(m1.stay_30d_lr, feats);
  const p30Raw = wHgb * p30Hgb + wRf * p30Rf + wLr * p30Lr;

  const hgbBags = m1.unadopted_100d_hgb_bags;
  const nBags = hgbBags.length;
  const bagPs = new Array(nBags);
  let bagSum = 0.0;
  for (let b = 0; b < nBags; b++) {{
    const bp = evalSigmoid(evalJsonTrees(hgbBags[b], feats));
    bagPs[b] = bp;
    bagSum += bp;
  }}
  const p100Hgb = bagSum / nBags;
  let bagVar = 0.0;
  for (let b = 0; b < nBags; b++) {{
    const d = bagPs[b] - p100Hgb;
    bagVar += d * d;
  }}
  const hgbJackStd = Math.sqrt(Math.max(0.0, bagVar / nBags));

  const [p100Rf, rfTreeStd] = evalRfMeanAndStd(m1.unadopted_100d_rf, feats);
  const p100Lr = evalScaledLogisticProb(m1.unadopted_100d_lr, feats);
  const p100Raw = wHgb * p100Hgb + wRf * p100Rf + wLr * p100Lr;

  const [parentK, fineK] = computeHebmcGroupKeys(rec);
  let p7d = evalIsotonic(m1.stay_7d_isotonic, p7Raw);
  let p30d = applyCvcbcCalibration(p30Raw, m1.stay_30d_cvcbc, parentK, fineK);
  let p100d = applyCvcbcCalibration(p100Raw, m1.unadopted_100d_cvcbc, parentK, fineK);

  p7d = Math.min(0.995, Math.max(0.005, p7d));
  p30d = Math.min(p7d, Math.max(0.003, p30d));
  p100d = Math.min(p30d, Math.max(0.001, p100d));

  let p90d = Math.exp((10.0 / 70.0) * Math.log(p30d) + (60.0 / 70.0) * Math.log(p100d));
  p90d = Math.min(p30d, Math.max(p100d, p90d));

  const survDays = 3.0 * (1.0 - p7d) + 19.0 * (p7d - p30d) + 60.0 * (p30d - p100d) + 120.0 * p100d;
  const regDays = Math.min(135.0, Math.max(1.0, evalJsonTrees(m1.expected_days_trees, feats)));
  const expectedDays = 0.65 * survDays + 0.35 * regDays;

  const confCfg = m1.cs_dcc_conformal_90;
  const rtPrefix = parentK.split("_")[0];
  const qStayMap = confCfg.stratum_q90_stay_norm;
  const qClsMap = confCfg.stratum_q90_cls_score;
  const qStayNorm = Object.prototype.hasOwnProperty.call(qStayMap, rtPrefix) ? Number(qStayMap[rtPrefix]) : Number(qStayMap.rtu);
  const qCls90 = Object.prototype.hasOwnProperty.call(qClsMap, rtPrefix) ? Number(qClsMap[rtPrefix]) : Number(qClsMap.rtu);

  const uncertFactor = Math.sqrt(Math.max(0.04, p30d * (1.0 - 0.5 * p100d)));
  const q90DaysAdd = qStayNorm * uncertFactor;

  const clsSet = [];
  if (p100d <= qCls90 + 1e-12) clsSet.push(0);
  if ((1.0 - p100d) <= qCls90 + 1e-12) clsSet.push(1);
  if (clsSet.length === 0) clsSet.push(p100d >= 0.5 ? 1 : 0);

  const lttCfg = bundle.submodular_allocator.cluster_ltt_certification;
  const lttThresh = Number(lttCfg.default_threshold_lambda);
  const lttQTarget = Number(lttCfg.default_q);
  const cMaxClusterRm = Number(lttCfg.c_max_cluster_rm);
  const lttCertified = p100d >= lttThresh;

  const epRaw = 0.60 * hgbJackStd + 0.40 * rfTreeStd;
  const [b0, b1, b2] = confCfg.epistemic_poly_beta;
  const epBaseline = Number(b0) + Number(b1) * p100d + Number(b2) * (p100d * p100d);
  const epExcess = Math.max(0.0, epRaw - epBaseline);
  const gammaLcb = Number(confCfg.gamma_lcb);
  const p100dLcb = Math.min(p100d, Math.max(0.001, p100d - gammaLcb * epExcess));

  const deficit = computeMalaysianCareDeficit(rec, expectedDays, p100d, q90DaysAdd);
  return {{
    features: feats,
    hebmc_stratum: fineK,
    cardinality_stratum: rtPrefix,
    p_stay_7d: p7d,
    p_stay_30d: p30d,
    p_stay_90d: p90d,
    p_unadopted_100d: p100d,
    p_unadopted_100d_lcb: p100dLcb,
    cluster_ltt_threshold: lttThresh,
    cluster_ltt_certified: lttCertified,
    cluster_ltt_q_target: lttQTarget,
    cluster_cap_rm: cMaxClusterRm,
    epistemic_sigma: epRaw,
    epistemic_excess: epExcess,
    cs_dcc_cls90_set: clsSet,
    expected_days: expectedDays,
    conformal_q90_days_margin: q90DaysAdd,
    care_deficit: deficit
  }};
}}

function predictAll(bundle, rec, options = {{}}) {{
  const flags = options.flags || null;
  const pixels = options.pixels || null;
  const pixelStride = options.pixelStride || 4;
  const origWidth = options.origWidth || 192;
  const origHeight = options.origHeight || 192;

  const isCat = safeInt(rec.Type ?? 1, 1) === 2 ? 1 : 0;
  const risk = predictCareRiskCore(rec, bundle);

  let opt = null;
  let optDiag = null;
  if (pixels) {{
    opt = extractOpticalFeaturesFromPixels(pixels, origWidth, origHeight, pixelStride);
    optDiag = computeOpticalDiagnostics(opt);
  }}

  const effectiveFlags = {{}};
  const baseSuggested = optDiag ? optDiag.suggested_flags : {{}};
  for (const fn of PAWPULARITY_FLAG_NAMES) {{
    if (flags && flags[fn] !== undefined && flags[fn] !== null) {{
      effectiveFlags[fn] = Number(flags[fn]) >= 0.5 ? 1.0 : 0.0;
    }} else {{
      effectiveFlags[fn] = Number(baseSuggested[fn] || 0);
    }}
  }}

  const aspect = opt ? opt.aspect_ratio : Math.min(2.5, Math.max(0.4, origWidth / Math.max(1.0, origHeight)));
  const isPortrait = aspect < 0.92 ? 1.0 : 0.0;
  const isLandscape = aspect > 1.15 ? 1.0 : 0.0;
  const logMp = Math.log(1.0 + (origWidth * origHeight) / 1e6);

  const pawFeats = PAWPULARITY_FLAG_NAMES.map((fn) => effectiveFlags[fn]).concat([
    isCat, aspect, isPortrait, isLandscape, logMp
  ]);
  const basePaw = evalJsonTrees(bundle.pawpularity_model.trees, pawFeats);
  const opticalDelta = optDiag ? 0.16 * (optDiag.optical_quality_score - 58.0) : 0.0;
  const pawScore = Math.min(100.0, Math.max(1.0, basePaw + opticalDelta));

  const sensCfg = bundle.counterfactual_uplift.within_rescuer_sensitivity;
  const petType = safeInt(rec.Type ?? 1, 1);
  const size = Math.min(4, Math.max(1, safeInt(rec.MaturitySize ?? 2, 2)));
  const vacc = safeInt(rec.Vaccinated ?? 2, 2);
  const deworm = safeInt(rec.Dewormed ?? 2, 2);
  const steril = safeInt(rec.Sterilized ?? 2, 2);
  const photoAmt = Math.max(0.0, safeFloat(rec.PhotoAmt ?? 1.0, 1.0));
  const p100 = risk.p_unadopted_100d;
  const p100Lcb = risk.p_unadopted_100d_lcb;
  const p30 = risk.p_stay_30d;
  const confUpRm = risk.care_deficit.conformal_90_upper_deficit_rm;
  const dailyFeed = risk.care_deficit.daily_feed_rate_rm;
  const optScore = optDiag ? optDiag.optical_quality_score : null;

  const cfs = [];
  const addItem = (actionId, label, costRm, coveredRm, interventionType, feDeltaDays, rvPct, rationDaysFunded) => {{
    const longStayWeight = 0.55 * p100Lcb + 0.45 * p30;
    const expectedLongstayCovered = coveredRm * longStayWeight;
    const pctConfCovered = 100.0 * Math.min(1.0, coveredRm / Math.max(15.0, confUpRm));
    cfs.push({{
      action_id: actionId,
      label: label,
      intervention_type: interventionType,
      cost_rm: roundTo(costRm, 6),
      cost_usd: roundTo(costRm / FX_MYR_PER_USD, 6),
      deficit_covered_rm: roundTo(coveredRm, 6),
      expected_longstay_liability_covered_rm: roundTo(expectedLongstayCovered, 6),
      liability_covered_per_rm: roundTo(expectedLongstayCovered / Math.max(1.0, costRm), 6),
      pct_conformal_90_deficit_covered: roundTo(pctConfCovered, 6),
      care_days_funded_equivalent: roundTo(rationDaysFunded, 6),
      within_rescuer_fe_delta_days: roundTo(feDeltaDays, 6),
      cinelli_hazlett_rv_pct: roundTo(rvPct, 6),
      causal_identification_status: "incurred_cost_coverage_non_causal"
    }});
  }};

  if (deworm !== 1) {{
    addItem("deworming", "Deworming Clinic Voucher (RM 20)", 20.0, 20.0, "mandatory_vet_deficit", Number(sensCfg.deworming_fe_delta_days), Number(sensCfg.deworming_rv_pct), 20.0 / dailyFeed);
  }}
  if (vacc !== 1) {{
    addItem("vaccination", "Core 5-in-1 / FVRCP Vaccine Voucher (RM 35)", 35.0, 35.0, "mandatory_vet_deficit", Number(sensCfg.vaccination_fe_delta_days), Number(sensCfg.vaccination_rv_pct), 35.0 / dailyFeed);
  }}
  if (steril !== 1) {{
    const sterilFull = petType === 2 ? 120.0 : (size <= 2 ? 150.0 : 180.0);
    addItem("sterilization_circle", `5-Guardian Spay/Neuter Circle (5x RM 16 = RM 80 Donor Share / RM ${{Math.round(sterilFull)}} Clinic Value)`, 80.0, sterilFull, "guardian_circle_vet_deficit", Number(sensCfg.sterilization_fe_delta_days), Number(sensCfg.sterilization_rv_pct), sterilFull / dailyFeed);
  }}
  addItem("kibble_ration", "Shelter Ration Micro-Basket (RM 45 Feed Coverage)", 45.0, 45.0, "physical_ration_coverage", 0.0, 0.0, 45.0 / dailyFeed);

  const needPhoto = (photoAmt < 5.0) || (optScore !== null && optScore < 68.0);
  if (needPhoto) {{
    cfs.push({{
      action_id: "ai_photo_profile_upgrade",
      label: "AI Photo Coach Reshoot (5 Clear Angles, RM 0 Client-Side)",
      intervention_type: "zero_cost_visibility_audit",
      cost_rm: 0.0,
      cost_usd: 0.0,
      deficit_covered_rm: 0.0,
      expected_longstay_liability_covered_rm: 0.0,
      liability_covered_per_rm: 0.0,
      pct_conformal_90_deficit_covered: 0.0,
      care_days_funded_equivalent: 0.0,
      within_rescuer_fe_delta_days: roundTo(Number(sensCfg.photo_fe_delta_days), 6),
      cinelli_hazlett_rv_pct: roundTo(Number(sensCfg.photo_rv_pct), 6),
      causal_identification_status: "observational_visibility_audit_non_identifiable"
    }});
  }}

  const afeats = extractAnomalyFeatures(rec, bundle);
  const am = bundle.anomaly_model;
  const hgbProb = evalIsotonic(am.isotonic, evalSigmoid(evalJsonTrees(am.trees, afeats)));
  const ocProb = computeGenuineOneClassScore(afeats, am.oneclass_ref);
  const wOc = Number(am.oneclass_blend_weight);
  const anomProb = (1.0 - wOc) * hgbProb + wOc * ocProb;
  const thresh = Number(am.threshold_lt_2pct_fpr);
  const feeZVal = afeats[2];
  const qtyZVal = afeats[3];
  const isFlagged = anomProb >= thresh;
  const reasons = [];
  if (afeats[4] > 0.5) reasons.push("Zero listing photos combined with elevated adoption fee (>= RM 160).");
  if (afeats[5] > 0.5) reasons.push("Zero-photo urgent/injury solicitation plea — vet photo & invoice verification required.");
  if (feeZVal > 3.5) reasons.push("Adjusted fee per pet exceeds Malaysian species/breed rescuer norm (fee_z > 3.5).");
  if (qtyZVal > 4.0 && afeats[10] < 0.55) reasons.push("Unusually large animal count paired with repetitive boilerplate text.");
  if (afeats[13] >= 1.0) reasons.push("Direct off-platform cash/deposit solicitation phrasing detected.");
  if (afeats[14] > 0.5) reasons.push("Biological contradiction: infant <=1 month marked sterilized with high/solicited fee.");
  if (afeats[15] > 0.5) reasons.push("High fee (>= RM 300/pet) despite zero completed vaccination, deworming, or sterilization.");
  if (isFlagged && reasons.length === 0) {{
    reasons.push("Elevated multi-signal anomaly pattern (one-class tail + HGB hybrid) — routed to vet-invoice escrow review.");
  }}

  const inj = (risk.features[21] - 1.0) / 2.0;
  const urgency = 0.55 * p100 + 0.30 * p30 + 0.15 * inj;
  const pawNorm = pawScore / 100.0;
  const isDark = risk.features[13];
  const isSen = risk.features[6];
  const isMix = risk.features[7];
  const neglectGap = Math.min(0.98, Math.max(0.10, (1.0 - 0.75 * pawNorm) + 0.12 * isDark + 0.15 * isSen + 0.08 * isMix));
  let bestLiabPerRm = 0.35;
  let hasPaid = false;
  for (const c of cfs) {{
    if (c.cost_rm > 0) {{
      if (!hasPaid || c.liability_covered_per_rm > bestLiabPerRm) {{
        bestLiabPerRm = c.liability_covered_per_rm;
        hasPaid = true;
      }}
    }}
  }}
  const allocCfg = bundle.submodular_allocator.lcb_submodular_params;
  const pi0 = Number(allocCfg.baseline_pi0);
  const lcbExcess = Math.max(0.002, p100 - pi0);
  const lttThresh = risk.cluster_ltt_threshold;
  const lttCert = risk.cluster_ltt_certified;
  const certMult = lttCert ? 1.25 : 0.65;
  const priorityScore = 100.0 * certMult * (0.65 * p100 + 0.35 * urgency) * (0.75 + 0.25 * neglectGap) * (0.65 + 0.55 * bestLiabPerRm);

  let roundedOpt = null;
  if (opt) {{
    roundedOpt = {{}};
    for (const [k, v] of Object.entries(opt)) roundedOpt[k] = roundTo(v, 6);
  }}

  return {{
    hebmc_stratum: risk.hebmc_stratum,
    cardinality_stratum: risk.cardinality_stratum,
    p_stay_7d: roundTo(risk.p_stay_7d, 6),
    p_stay_30d: roundTo(risk.p_stay_30d, 6),
    p_stay_90d: roundTo(risk.p_stay_90d, 6),
    p_unadopted_100d: roundTo(p100, 6),
    p_unadopted_100d_lcb: roundTo(p100Lcb, 6),
    cluster_ltt_threshold: roundTo(lttThresh, 6),
    cluster_ltt_certified: lttCert,
    cluster_ltt_q_target: roundTo(risk.cluster_ltt_q_target, 6),
    cluster_cap_rm: roundTo(risk.cluster_cap_rm, 6),
    epistemic_uncertainty_sigma: roundTo(risk.epistemic_sigma, 6),
    cs_dcc_cls90_set: risk.cs_dcc_cls90_set,
    expected_days: roundTo(risk.expected_days, 6),
    care_deficit: risk.care_deficit,
    pawpularity_score: roundTo(pawScore, 6),
    optical_metrics: roundedOpt,
    optical_diagnostics: optDiag,
    effective_flags: effectiveFlags,
    counterfactuals: cfs,
    submodular_ranking: {{
      urgency: roundTo(urgency, 6),
      neglect_gap: roundTo(neglectGap, 6),
      lcb_excess_risk: roundTo(lcbExcess, 6),
      cluster_ltt_margin: roundTo(p100 - lttThresh, 6),
      cluster_ltt_certified: lttCert,
      best_liability_covered_per_rm: roundTo(bestLiabPerRm, 6),
      priority_score: roundTo(priorityScore, 6)
    }},
    anomaly: {{
      anomaly_score: roundTo(anomProb, 6),
      oneclass_tail_score: roundTo(ocProb, 6),
      supervised_hgb_score: roundTo(hgbProb, 6),
      threshold_lt_2pct_fpr: roundTo(thresh, 6),
      fee_z: roundTo(feeZVal, 6),
      quantity_z: roundTo(qtyZVal, 6),
      flagged: isFlagged,
      route_to_escrow_review: isFlagged,
      risk_tier: isFlagged ? "escrow_review" : (anomProb >= 0.5 * thresh ? "watch" : "verified_normal"),
      reasons: reasons
    }}
  }};
}}

function heapLess(a, b) {{
  if (a[0] !== b[0]) return a[0] < b[0];
  if (a[1] !== b[1]) return a[1] < b[1];
  return a[2] > b[2];
}}

function heapPush(heap, node) {{
  heap.push(node);
  let i = heap.length - 1;
  while (i > 0) {{
    const p = (i - 1) >> 1;
    if (heapLess(heap[p], node)) {{
      heap[i] = heap[p];
      heap[p] = node;
      i = p;
    }} else {{
      break;
    }}
  }}
}}

function heapPop(heap) {{
  const top = heap[0];
  const last = heap.pop();
  const n = heap.length;
  if (n > 0) {{
    heap[0] = last;
    let i = 0;
    while (true) {{
      const l = (i << 1) + 1;
      const r = l + 1;
      let best = i;
      if (l < n && heapLess(heap[best], heap[l])) best = l;
      if (r < n && heapLess(heap[best], heap[r])) best = r;
      if (best !== i) {{
        const tmp = heap[i];
        heap[i] = heap[best];
        heap[best] = tmp;
        i = best;
      }} else {{
        break;
      }}
    }}
  }}
  return top;
}}

function allocateCohortSubmodular(bundle, cohortRecords, budgetRm = 10000.0, regime = "M2_itemized_vet_micro_baskets", qTarget = null) {{
  const cfg = bundle.submodular_allocator.lcb_submodular_params;
  const lttCfg = bundle.submodular_allocator.cluster_ltt_certification;
  const tauP = Number(cfg.tau_pet_rm);
  const tauR = Number(cfg.tau_resc_rm);
  const cMax = Number(lttCfg.c_max_cluster_rm);

  let qEff = Number(lttCfg.default_q);
  let lamCert = Number(lttCfg.default_threshold_lambda);
  if (qTarget !== null && qTarget !== undefined) {{
    const qNum = Number(qTarget);
    if (qNum >= 1.0) {{
      qEff = 1.0;
      lamCert = 0.0;
    }} else {{
      qEff = qNum;
      const qKey = qEff.toFixed(2);
      const tMap = lttCfg.thresholds_by_q;
      lamCert = Object.prototype.hasOwnProperty.call(tMap, qKey) ? Number(tMap[qKey]) : Number(lttCfg.default_threshold_lambda);
    }}
  }}

  const mC = cohortRecords.length;
  const rescMap = new Map();
  const petResc = new Int32Array(mC);
  const wPet = new Float64Array(mC);
  const petAdmitted = new Uint8Array(mC);
  const items = [];

  for (let locI = 0; locI < mC; locI++) {{
    const rec = cohortRecords[locI];
    const rid = String(rec.RescuerID ?? `solo_${{locI}}`);
    let rIdIdx = rescMap.get(rid);
    if (rIdIdx === undefined) {{
      rIdIdx = rescMap.size;
      rescMap.set(rid, rIdIdx);
    }}
    petResc[locI] = rIdIdx;

    const risk = predictCareRiskCore(rec, bundle);
    wPet[locI] = Math.max(0.001, risk.p_unadopted_100d);
    petAdmitted[locI] = risk.p_unadopted_100d >= lamCert ? 1 : 0;

    const petType = safeInt(rec.Type ?? 1, 1);
    const size = Math.min(4, Math.max(1, safeInt(rec.MaturitySize ?? 2, 2)));
    const sterilUnit = petType === 2 ? 120.0 : (size <= 2 ? 150.0 : 180.0);

    if (regime === "M1_lump_sum_full_deficit") {{
      const qty = Math.max(1, Math.min(10, safeInt(rec.Quantity ?? 1, 1)));
      const ask = Math.max(60.0, risk.care_deficit.unmet_vet_rm + risk.care_deficit.daily_feed_rate_rm * 45.0 * Math.pow(qty, 0.80));
      items.push([locI, "lump_sum", ask, ask]);
    }} else {{
      if (safeInt(rec.Sterilized ?? 2, 2) !== 1) {{
        const dCost = regime === "M2_itemized_vet_micro_baskets" ? sterilUnit : 80.0;
        items.push([locI, "sterilization", dCost, sterilUnit]);
      }}
      items.push([locI, "kibble_ration", 45.0, 45.0]);
      if (safeInt(rec.Vaccinated ?? 2, 2) !== 1) items.push([locI, "vaccination", 35.0, 35.0]);
      if (safeInt(rec.Dewormed ?? 2, 2) !== 1) items.push([locI, "deworming", 20.0, 20.0]);
    }}
  }}

  const nItems = items.length;
  const nResc = rescMap.size;
  const petV = new Float64Array(mC);
  const rescU = new Float64Array(nResc);
  const rescSpend = new Float64Array(nResc);
  const petVer = new Int32Array(mC);
  const rescVer = new Int32Array(nResc);

  const marginalDensity = (kIdx) => {{
    const it = items[kIdx];
    const pI = it[0];
    const cE = it[2];
    const vE = it[3];
    const rI = petResc[pI];
    const dh = wPet[pI] * (tauP * Math.log(1.0 + (petV[pI] + vE) / tauP) - tauP * Math.log(1.0 + petV[pI] / tauP));
    const dr = tauR * Math.log(1.0 + (rescU[rI] + dh) / tauR) - tauR * Math.log(1.0 + rescU[rI] / tauR);
    return (dr / cE) + 1e-7 * cE;
  }};

  const heap = [];
  const capLim = Math.min(Number(budgetRm), cMax);
  for (let k = 0; k < nItems; k++) {{
    const pI = items[k][0];
    const cE = items[k][2];
    if (petAdmitted[pI] === 1 && cE <= capLim + 1e-9) {{
      heapPush(heap, [marginalDensity(k), cE, k, 0, 0]);
    }}
  }}

  const nAdmittedItems = heap.length;
  let rem = Number(budgetRm);
  let nSelected = 0;
  const spendByPet = new Float64Array(mC);
  let lazyEvals = nAdmittedItems;
  let naiveEvals = 0;

  while (heap.length > 0 && rem >= 20.0) {{
    const node = heapPop(heap);
    const cE = node[1];
    const kIdx = node[2];
    const pI = items[kIdx][0];
    const rI = petResc[pI];
    if (cE > rem || rescSpend[rI] + cE > cMax + 1e-9) continue;
    if (node[3] !== petVer[pI] || node[4] !== rescVer[rI]) {{
      const newDens = marginalDensity(kIdx);
      lazyEvals += 1;
      heapPush(heap, [newDens, cE, kIdx, petVer[pI], rescVer[rI]]);
      continue;
    }}
    naiveEvals += (nAdmittedItems - nSelected);
    nSelected += 1;
    const vE = items[kIdx][3];
    const oldH = wPet[pI] * tauP * Math.log(1.0 + petV[pI] / tauP);
    petV[pI] += vE;
    const newH = wPet[pI] * tauP * Math.log(1.0 + petV[pI] / tauP);
    rescU[rI] += (newH - oldH);
    rescSpend[rI] += cE;
    petVer[pI] += 1;
    rescVer[rI] += 1;
    spendByPet[pI] += cE;
    rem -= cE;
  }}

  let objVal = 0.0;
  for (let r = 0; r < nResc; r++) objVal += tauR * Math.log(1.0 + rescU[r] / tauR);
  let nPetsFunded = 0;
  for (let i = 0; i < mC; i++) if (spendByPet[i] >= 20.0) nPetsFunded += 1;

  return {{
    n_listings: mC,
    n_candidate_items: nItems,
    n_admitted_items: nAdmittedItems,
    n_selected_items: nSelected,
    n_pets_funded: nPetsFunded,
    target_false_spend_q: roundTo(qEff, 6),
    certified_threshold_lambda: roundTo(lamCert, 6),
    cluster_cap_rm: roundTo(cMax, 6),
    total_spent_rm: roundTo(budgetRm - rem, 6),
    escrow_reserve_rm: roundTo(rem, 6),
    objective_value: roundTo(objVal, 6),
    lazy_heap_evals: lazyEvals,
    naive_quadratic_evals: naiveEvals
  }};
}}

if (typeof module !== "undefined" && module.exports) {{
  module.exports = {{
    FX_MYR_PER_USD,
    CANVAS_SIZE,
    extractTabularFeatures,
    extractAnomalyFeatures,
    computeGenuineOneClassScore,
    extractOpticalFeaturesFromPixels,
    computeOpticalDiagnostics,
    computeMalaysianCareDeficit,
    predictCareRiskCore,
    predictAll,
    allocateCohortSubmodular
  }};
}}
if (typeof globalThis !== "undefined") {{
  globalThis.PawBridgeML = {{
    FX_MYR_PER_USD,
    CANVAS_SIZE,
    extractTabularFeatures,
    extractAnomalyFeatures,
    computeGenuineOneClassScore,
    extractOpticalFeaturesFromPixels,
    computeOpticalDiagnostics,
    computeMalaysianCareDeficit,
    predictCareRiskCore,
    predictAll,
    allocateCohortSubmodular
  }};
}}
"""
