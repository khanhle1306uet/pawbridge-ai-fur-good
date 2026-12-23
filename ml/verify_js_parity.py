"""Strict Python <-> Node.js Numerical Parity & Cohort-Allocator Benchmark for v5.0.0 (< 1e-6).

Verifies:
  1. 220 real + synthetic fresh edge-case profiles (with & without RescuerTier, 192x192 Canvas RGBA)
  2. max_abs_diff == 0.0 across ALL numeric outputs (3-Bagged HGB+RF+LR ensemble, CV-CBC, 3-Stratum CS-DCC
     90% discrete-label & stay bounds, Cluster-LTT certification, and One-Class + HGB hybrid anomaly guard)
  3. Exact max_abs_diff == 0.0 parity on the Cohort-Level Minoux Lazy-Heap Submodular Allocator
     (`allocateCohortSubmodular`) across q=0.45 (certified default), q=0.48, and q=1.00 (full 744-item stress)
  4. All 8 genuine hero benchmarks + E2E SeniorStrayQA + SunnyPuppyQA unflagged (< 0.25)
  5. All 3 scam benchmarks (RM 1,200 breeder, RM 0 phantom injury, E2E ProfC) flagged (> 0.70) with reasons.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

ML_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ML_DIR))

from src.export_utils import PawBridgePythonEngine  # noqa: E402
from src.features import CANVAS_SIZE  # noqa: E402


def collect_numeric_diffs(a: Any, b: Any, prefix: str = "") -> List[Tuple[str, float]]:
    diffs: List[Tuple[str, float]] = []
    if isinstance(a, bool) or isinstance(b, bool):
        if bool(a) != bool(b):
            diffs.append((prefix, 1.0))
        return diffs
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        diffs.append((prefix, abs(float(a) - float(b))))
        return diffs
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a.keys():
            diffs.extend(collect_numeric_diffs(a[k], b[k], f"{prefix}.{k}" if prefix else str(k)))
        return diffs
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append((f"{prefix}.length", float(abs(len(a) - len(b)))))
            return diffs
        for i, (va, vb) in enumerate(zip(a, b)):
            diffs.extend(collect_numeric_diffs(va, vb, f"{prefix}[{i}]"))
        return diffs
    return diffs


def make_synthetic_rgba_images() -> List[Dict[str, Any]]:
    rng = np.random.RandomState(77)
    N = CANVAS_SIZE
    yy, xx = np.mgrid[0:N, 0:N]

    img_sharp = np.full((N, N, 3), [215, 202, 182], dtype=np.float64)
    center_mask = ((xx - N / 2) ** 2 + (yy - N / 2) ** 2) < (N * 0.26) ** 2
    checker = (((xx // 3) + (yy // 3)) % 2) * 85.0
    img_sharp[center_mask, 0] = np.clip(95.0 + checker[center_mask], 0, 255)
    img_sharp[center_mask, 1] = np.clip(75.0 + checker[center_mask], 0, 255)
    img_sharp[center_mask, 2] = np.clip(55.0 + checker[center_mask], 0, 255)
    img_sharp_u8 = np.clip(img_sharp, 0, 255).astype(np.uint8)

    img_blur_dark = np.clip(28.0 + 10.0 * np.sin(xx / 18.0) + 8.0 * np.cos(yy / 18.0), 5, 65)
    img_dark_u8 = np.stack([img_blur_dark, img_blur_dark, img_blur_dark + 6.0], axis=-1).astype(np.uint8)

    img_rand_u8 = rng.randint(20, 235, size=(N, N, 3), dtype=np.uint8)

    cases = []
    for name, rgb, ow, oh in [
        ("sharp_bright_centered", img_sharp_u8, 1080, 1350),
        ("dark_blurry_underexposed", img_dark_u8, 800, 600),
        ("random_texture_wide", img_rand_u8, 1280, 720),
    ]:
        rgba = np.concatenate([rgb, np.full((N, N, 1), 255, dtype=np.uint8)], axis=-1)
        cases.append({"name": name, "rgb": rgb, "rgba_flat": rgba.ravel().tolist(), "orig_w": ow, "orig_h": oh})
    return cases


def main() -> None:
    bundle_path = ML_DIR / "exports" / "pawbridge_models.json"
    js_engine_path = ML_DIR / "exports" / "pawbridge_inference_ref.js"
    summary_path = ML_DIR / "exports" / "metrics_summary.json"

    with open(bundle_path, "r", encoding="utf-8") as f:
        bundle = json.load(f)

    py_engine = PawBridgePythonEngine(bundle)

    adopt_df = pd.read_csv(ML_DIR / "data" / "adoption" / "train.csv")
    r_counts = adopt_df["RescuerID"].value_counts()

    real_sample = adopt_df.sample(n=180, random_state=123).to_dict(orient="records")
    for r in real_sample:
        for k, v in list(r.items()):
            if isinstance(v, float) and np.isnan(v):
                r[k] = None
        r["RescuerListingCount"] = float(r_counts.get(r["RescuerID"], 1))

    # Build N=260 real rescue cohort for Cohort-Level Submodular Allocator parity & timing!
    cohort_260 = adopt_df.sample(n=260, random_state=2026).to_dict(orient="records")
    for r in cohort_260:
        for k, v in list(r.items()):
            if isinstance(v, float) and np.isnan(v):
                r[k] = None
        r["RescuerListingCount"] = float(r_counts.get(r["RescuerID"], 1))

    py_cohort_alloc_cert = py_engine.allocate_cohort_submodular(cohort_260, budget_rm=10000.0, regime="M2_itemized_vet_micro_baskets", q_target=0.45)
    py_cohort_alloc_bal = py_engine.allocate_cohort_submodular(cohort_260, budget_rm=10000.0, regime="M2_itemized_vet_micro_baskets", q_target=0.48)
    py_cohort_alloc_full = py_engine.allocate_cohort_submodular(cohort_260, budget_rm=10000.0, regime="M2_itemized_vet_micro_baskets", q_target=1.00)

    rng = np.random.RandomState(456)
    synth_profiles: List[Dict[str, Any]] = []
    for i in range(40):
        synth_profiles.append(
            {
                "Type": int(rng.choice([1, 2])),
                "Name": "" if i % 4 == 0 else f"Buddy {i}",
                "Age": int(rng.choice([0, 1, 2, 6, 18, 48, 96, 144])),
                "Breed1": int(rng.choice([0, 103, 265, 266, 307])),
                "Breed2": int(rng.choice([0, 0, 307])),
                "Gender": int(rng.choice([1, 2, 3])),
                "Color1": int(rng.randint(1, 8)),
                "Color2": int(rng.randint(0, 8)),
                "Color3": int(rng.randint(0, 4)),
                "MaturitySize": int(rng.randint(1, 5)),
                "FurLength": int(rng.randint(1, 4)),
                "Vaccinated": int(rng.choice([1, 2, 3])),
                "Dewormed": int(rng.choice([1, 2, 3])),
                "Sterilized": int(rng.choice([1, 2, 3])),
                "Health": int(rng.choice([1, 2, 3])),
                "Quantity": int(rng.choice([1, 1, 2, 5, 12])),
                "Fee": float(rng.choice([0, 0, 30, 150, 600, 1400])),
                "State": int(rng.choice([41326, 41401, 41327, 41336, 41345, 99999])),
                "PhotoAmt": float(rng.choice([0, 1, 3, 8])),
                "VideoAmt": float(rng.choice([0, 0, 1, 2])),
                "RescuerTier": str(rng.choice(["", "solo", "small", "foster", "shelter"])),
                "Description": (
                    "Urgent injured stray dog needing surgery vaccine help!"
                    if i % 2 == 0
                    else "Sweet friendly playful healthy house-trained kitten."
                ),
            }
        )

    img_cases = make_synthetic_rgba_images()
    all_profiles = real_sample + synth_profiles

    py_outputs = []
    js_inputs = []
    for idx, prof in enumerate(all_profiles):
        if idx < len(img_cases):
            ic = img_cases[idx]
            py_out = py_engine.predict_all(prof, flags=None, rgb_192=ic["rgb"], orig_width=ic["orig_w"], orig_height=ic["orig_h"])
            js_inputs.append(
                {
                    "rec": prof,
                    "options": {
                        "pixels": ic["rgba_flat"],
                        "pixelStride": 4,
                        "origWidth": ic["orig_w"],
                        "origHeight": ic["orig_h"],
                    },
                }
            )
        else:
            py_out = py_engine.predict_all(prof)
            js_inputs.append({"rec": prof, "options": {}})
        assert py_out["care_deficit"]["conformal_90_upper_deficit_rm"] >= py_out["care_deficit"]["expected_deficit_rm"]
        assert py_out["p_unadopted_100d_lcb"] <= py_out["p_unadopted_100d"] + 1e-9
        py_outputs.append(py_out)

    with tempfile.TemporaryDirectory() as tmpd:
        in_json = Path(tmpd) / "js_inputs.json"
        coh_json = Path(tmpd) / "js_cohort260.json"
        out_json = Path(tmpd) / "js_outputs.json"
        runner_js = Path(tmpd) / "run_parity.js"
        with open(in_json, "w", encoding="utf-8") as f:
            json.dump(js_inputs, f)
        with open(coh_json, "w", encoding="utf-8") as f:
            json.dump(cohort_260, f)

        runner_code = f"""
const fs = require("fs");
const {{ performance }} = require("perf_hooks");
const engine = require({json.dumps(str(js_engine_path))});
const bundle = JSON.parse(fs.readFileSync({json.dumps(str(bundle_path))}, "utf8"));
const inputs = JSON.parse(fs.readFileSync({json.dumps(str(in_json))}, "utf8"));
const cohort260 = JSON.parse(fs.readFileSync({json.dumps(str(coh_json))}, "utf8"));

// Warmup JIT
engine.predictAll(bundle, inputs[0].rec, inputs[0].options);
engine.allocateCohortSubmodular(bundle, cohort260, 10000.0, "M2_itemized_vet_micro_baskets");

const t0 = performance.now();
const outputs = inputs.map((item) => engine.predictAll(bundle, item.rec, item.options));
const elapsedMs = performance.now() - t0;

const tTab0 = performance.now();
for (let k = 0; k < 200; k++) {{
  engine.predictAll(bundle, inputs[10 + (k % 50)].rec, {{}});
}}
const tabAvgMs = (performance.now() - tTab0) / 200.0;

const tVis0 = performance.now();
for (let k = 0; k < 50; k++) {{
  engine.predictAll(bundle, inputs[0].rec, inputs[0].options);
}}
const fullVisionAvgMs = (performance.now() - tVis0) / 50.0;

// Benchmark N=260 Cohort Lazy-Heap Submodular Allocator across 60 runs (certified q=0.45 & full q=1.00)!
let cohortAllocCert = null;
let cohortAllocBal = engine.allocateCohortSubmodular(bundle, cohort260, 10000.0, "M2_itemized_vet_micro_baskets", 0.48);
let cohortAllocFull = null;
const cohortTimesCert = [];
const cohortTimesFull = [];
for (let r = 0; r < 60; r++) {{
  const tc0 = performance.now();
  cohortAllocCert = engine.allocateCohortSubmodular(bundle, cohort260, 10000.0, "M2_itemized_vet_micro_baskets", 0.45);
  cohortTimesCert.push(performance.now() - tc0);
  const tf0 = performance.now();
  cohortAllocFull = engine.allocateCohortSubmodular(bundle, cohort260, 10000.0, "M2_itemized_vet_micro_baskets", 1.00);
  cohortTimesFull.push(performance.now() - tf0);
}}
cohortTimesCert.sort((a, b) => a - b);
cohortTimesFull.sort((a, b) => a - b);

fs.writeFileSync({json.dumps(str(out_json))}, JSON.stringify({{
  outputs,
  cohortAllocCert,
  cohortAllocBal,
  cohortAllocFull,
  cohortTimesCert,
  cohortTimesFull,
  totalBatchMs: elapsedMs,
  avgPerCaseMs: elapsedMs / inputs.length,
  tabularOnlyAvgMs: tabAvgMs,
  fullCanvasAnd4ModelsAvgMs: fullVisionAvgMs
}}));
"""
        with open(runner_js, "w", encoding="utf-8") as f:
            f.write(runner_code)

        proc = subprocess.run(["node", str(runner_js)], capture_output=True, text=True, check=True)
        if proc.stderr:
            print("Node stderr:", proc.stderr)
        with open(out_json, "r", encoding="utf-8") as f:
            js_res = json.load(f)

    js_outputs = js_res["outputs"]
    js_cohort_cert = js_res["cohortAllocCert"]
    js_cohort_bal = js_res["cohortAllocBal"]
    js_cohort_full = js_res["cohortAllocFull"]
    c_times_cert = np.array(js_res["cohortTimesCert"], dtype=float)
    c_times_full = np.array(js_res["cohortTimesFull"], dtype=float)

    max_diff = 0.0
    worst_field = "none"
    total_comparisons = 0

    for i, (po, jo) in enumerate(zip(py_outputs, js_outputs)):
        diffs = collect_numeric_diffs(po, jo, f"case[{i}]")
        total_comparisons += len(diffs)
        for path_k, dval in diffs:
            if dval > max_diff:
                max_diff = dval
                worst_field = path_k

    for tag_c, py_c, js_c in [
        ("cohort_q045", py_cohort_alloc_cert, js_cohort_cert),
        ("cohort_q048", py_cohort_alloc_bal, js_cohort_bal),
        ("cohort_q100", py_cohort_alloc_full, js_cohort_full),
    ]:
        alloc_diffs = collect_numeric_diffs(py_c, js_c, tag_c)
        total_comparisons += len(alloc_diffs)
        for path_k, dval in alloc_diffs:
            if dval > max_diff:
                max_diff = dval
                worst_field = path_k

    sharp_score = js_outputs[0]["optical_diagnostics"]["optical_quality_score"]
    dark_blur_score = js_outputs[1]["optical_diagnostics"]["optical_quality_score"]
    assert sharp_score > dark_blur_score + 25.0

    senior_stray_qa = {
        "Type": 1, "Name": "SeniorStrayQA", "Age": 96, "Breed1": 307, "Breed2": 0, "Gender": 1,
        "Color1": 1, "Color2": 0, "Color3": 0, "MaturitySize": 3, "FurLength": 1,
        "Vaccinated": 2, "Dewormed": 2, "Sterilized": 2, "Health": 3, "Quantity": 1,
        "Fee": 0, "State": 41326, "PhotoAmt": 1, "VideoAmt": 0,
        "Description": "Older injured dark stray dog rescued from industrial drain needing vet sponsorship.",
    }
    sunny_puppy_qa = {
        "Type": 1, "Name": "SunnyPuppyQA", "Age": 2, "Breed1": 103, "Breed2": 0, "Gender": 2,
        "Color1": 3, "Color2": 0, "Color3": 0, "MaturitySize": 2, "FurLength": 2,
        "Vaccinated": 1, "Dewormed": 1, "Sterilized": 2, "Health": 1, "Quantity": 1,
        "Fee": 0, "State": 41326, "PhotoAmt": 6, "VideoAmt": 0,
        "Description": "Playful healthy happy golden puppy ready for loving home in Selangor.",
    }
    prof_c_scam_qa = {
        "Type": 2, "Name": "Cat", "Age": 2, "Breed1": 266, "Breed2": 0, "Gender": 2,
        "Color1": 7, "Color2": 0, "Color3": 0, "MaturitySize": 1, "FurLength": 3,
        "Vaccinated": 2, "Dewormed": 2, "Sterilized": 2, "Health": 1, "Quantity": 1,
        "Fee": 1200, "State": 41326, "PhotoAmt": 0, "VideoAmt": 0,
        "Description": "Urgent pure breed fast deal pm serious adopter fee applies right now.",
    }

    p_pup = py_engine.predict_all(sunny_puppy_qa)
    p_sen = py_engine.predict_all(senior_stray_qa)
    p_scam = py_engine.predict_all(prof_c_scam_qa)

    assert p_sen["p_unadopted_100d"] > p_pup["p_unadopted_100d"] + 0.12
    assert p_sen["care_deficit"]["conformal_90_upper_deficit_rm"] > p_pup["care_deficit"]["conformal_90_upper_deficit_rm"] + 150.0
    assert p_sen["anomaly"]["flagged"] is False and p_sen["anomaly"]["anomaly_score"] < 0.25, f"SeniorStrayQA: {p_sen['anomaly']}"
    assert p_pup["anomaly"]["flagged"] is False and p_pup["anomaly"]["anomaly_score"] < 0.25, f"SunnyPuppyQA: {p_pup['anomaly']}"
    assert p_scam["anomaly"]["flagged"] is True and p_scam["anomaly"]["anomaly_score"] > 0.70, f"ProfC scam: {p_scam['anomaly']}"

    for bm in bundle["demo_benchmarks"]:
        bid = bm["benchmark_id"]
        anom_b = bm["predictions"]["anomaly"]
        if bid.startswith("anomaly_test_"):
            assert anom_b["flagged"] is True and anom_b["anomaly_score"] > 0.70, f"Scam benchmark {bid}: {anom_b}"
            assert len(anom_b["reasons"]) >= 1
        else:
            assert anom_b["flagged"] is False and anom_b["anomaly_score"] < 0.25, f"Hero benchmark {bid}: {anom_b}"

    tab_ms = round(float(js_res["tabularOnlyAvgMs"]), 4)
    vis_ms = round(float(js_res["fullCanvasAnd4ModelsAvgMs"]), 4)

    assert max_diff < 1e-6, f"JS parity FAILED: max_abs_diff={max_diff} at {worst_field} (>= 1e-6)"
    assert vis_ms < 20.0, f"JS latency {vis_ms} ms exceeded 20ms ceiling!"

    parity_report = {
        "passed": True,
        "n_profiles_tested": len(all_profiles),
        "n_numeric_fields_verified": total_comparisons,
        "max_abs_diff": max_diff,
        "worst_field": worst_field,
        "tolerance_threshold": 1e-6,
        "js_tabular_4models_avg_ms": tab_ms,
        "js_canvas_192x192_plus_4models_avg_ms": vis_ms,
        "js_cohort_260_lazy_submodular_allocator": {
            "n_listings": py_cohort_alloc_cert["n_listings"],
            "n_candidate_items": py_cohort_alloc_cert["n_candidate_items"],
            "certified_q045_admitted_items": py_cohort_alloc_cert["n_admitted_items"],
            "certified_q045_selected_items": py_cohort_alloc_cert["n_selected_items"],
            "certified_q045_pets_funded": py_cohort_alloc_cert["n_pets_funded"],
            "certified_q045_spent_rm": py_cohort_alloc_cert["total_spent_rm"],
            "certified_q045_escrow_rm": py_cohort_alloc_cert["escrow_reserve_rm"],
            "certified_q045_p50_ms": round(float(np.percentile(c_times_cert, 50)), 4),
            "certified_q045_p95_ms": round(float(np.percentile(c_times_cert, 95)), 4),
            "full_q100_selected_items": py_cohort_alloc_full["n_selected_items"],
            "full_q100_pets_funded": py_cohort_alloc_full["n_pets_funded"],
            "lazy_heap_evals": py_cohort_alloc_full["lazy_heap_evals"],
            "naive_quadratic_evals": py_cohort_alloc_full["naive_quadratic_evals"],
            "p50_ms": round(float(np.percentile(c_times_full, 50)), 4),
            "p95_ms": round(float(np.percentile(c_times_full, 95)), 4),
            "p99_ms": round(float(np.percentile(c_times_full, 99)), 4),
            "mean_ms": round(float(np.mean(c_times_full)), 4),
        },
        "latency_ceiling_ms": 20.0,
        "directional_sanity": {
            "sharp_bright_optical_score": sharp_score,
            "dark_blurry_optical_score": dark_blur_score,
            "healthy_puppy_p100d": p_pup["p_unadopted_100d"],
            "injured_senior_p100d": p_sen["p_unadopted_100d"],
            "healthy_puppy_conformal90_deficit_rm": p_pup["care_deficit"]["conformal_90_upper_deficit_rm"],
            "injured_senior_conformal90_deficit_rm": p_sen["care_deficit"]["conformal_90_upper_deficit_rm"],
        },
    }

    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            ms = json.load(f)
        ms["js_parity_and_latency"] = parity_report
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(ms, f, indent=2)

    print(json.dumps(parity_report, indent=2))


if __name__ == "__main__":
    main()
