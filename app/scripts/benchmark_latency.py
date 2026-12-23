"""
Deterministic Playwright Browser Latency & Heap Memory Benchmark (`app/scripts/benchmark_latency.py`).

Measures exact p50 / p95 / p99 latency (ms) and V8 JS Heap footprint (MB) across N=250 iterations on:
  1. Desktop Unthrottled (1440x900, 1x CPU)
  2. Mobile 4x CPU-Throttled (390x844, 4x CPU slowdown via Chromium CDP Emulation.setCPUThrottlingRate)

Separately profiles:
  - `tabular_mc_csw_ms`: Pure JS 4-model ensemble + multicalibration + conformal + anomaly evaluation
  - `canvas_192x192_vision_ms`: HTML5 <canvas> 192x192 drawImage + getImageData + Laplacian/gradient/luminance optical extraction
  - `end_to_end_vision_plus_ml_ms`: Complete fresh-image Canvas optical extraction + full 4-model inference
  - `sha256_pow_2zero_ms`: WebCrypto SHA-256 2-zero Proof-of-Work checkout guard

Writes synchronized JSON to `app/src/data/benchmark_latency.json` and `app/dist/benchmark_latency.json`.
"""
from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

SCRIPT_DIR = Path(__file__).resolve().parent
APP_DIR = SCRIPT_DIR.parent
DIST_DIR = APP_DIR / "dist"
SRC_DATA_DIR = APP_DIR / "src" / "data"
PORT = 4194
BASE_URL = f"http://127.0.0.1:{PORT}"


def summarize_samples(vals: list[float]) -> dict[str, float]:
    s = sorted(float(v) for v in vals)
    n = len(s)
    mean = sum(s) / max(1, n)
    var = sum((x - mean) ** 2 for x in s) / max(1, n)

    def pct(q: float) -> float:
        idx = min(n - 1, max(0, int(math.ceil((q / 100.0) * n)) - 1))
        return round(s[idx], 4)

    return {
        "n_runs": n,
        "mean_ms": round(mean, 4),
        "std_ms": round(math.sqrt(var), 4),
        "min_ms": round(s[0], 4),
        "p50_ms": pct(50.0),
        "p95_ms": pct(95.0),
        "p99_ms": pct(99.0),
        "max_ms": round(s[-1], 4),
    }


def measure_profile(browser, viewport: dict[str, int], cpu_throttle_rate: int, is_mobile: bool, n_iters: int = 250) -> dict:
    ctx = browser.new_context(
        viewport=viewport,
        is_mobile=is_mobile,
        has_touch=is_mobile,
        device_scale_factor=2 if is_mobile else 1,
    )
    page = ctx.new_page()
    cdp = ctx.new_cdp_session(page)
    cdp.send("Performance.enable")
    if cpu_throttle_rate > 1:
        cdp.send("Emulation.setCPUThrottlingRate", {"rate": cpu_throttle_rate})

    page.goto(f"{BASE_URL}/#ml-lab", wait_until="networkidle")
    page.wait_for_selector("#ml-lab-preview-canvas")

    raw = page.evaluate(
        """async (nIters) => {
            const eng = window.PawBridgeEngine;
            const ml = window.PawBridgeML;
            const bundle = window.__PAWBRIDGE_PRELOADED_MODELS__;
            const canvas = document.getElementById('ml-lab-preview-canvas');
            const catalog = eng.getState().catalog;

            // Warm-up JIT (35 iterations)
            for (let w = 0; w < 35; w++) {
                const p = catalog[w % catalog.length];
                const vis = eng.analyzeCanvasPixels(canvas);
                eng.runFullPawBridgeInference(p, vis);
            }

            const tabSamples = [];
            const visSamples = [];
            const e2eSamples = [];

            for (let i = 0; i < nIters; i++) {
                const prof = Object.assign({ Name: catalog[i % catalog.length].name }, catalog[i % catalog.length]);

                // 1. Tabular-only 4-model inference
                const t0 = performance.now();
                if (ml && bundle && bundle.care_risk_model) {
                    ml.predictAll(bundle, prof);
                } else {
                    eng.runFullPawBridgeInference(prof, null);
                }
                tabSamples.push(performance.now() - t0);

                // 2. 192x192 HTML5 Canvas optical extraction
                const t1 = performance.now();
                const vis = eng.analyzeCanvasPixels(canvas);
                visSamples.push(performance.now() - t1);

                // 3. Full End-to-End (192x192 Canvas + 4-model MC-CSW inference)
                const t2 = performance.now();
                const vis2 = eng.analyzeCanvasPixels(canvas);
                eng.runFullPawBridgeInference(prof, vis2);
                e2eSamples.push(performance.now() - t2);
            }

            // 4. N=260 Cohort Minoux Lazy-Heap Submodular Allocator (RM 10,000 M2)
            const bms = (bundle && bundle.demo_benchmarks) ? bundle.demo_benchmarks.map(b => b.profile) : catalog;
            const cohort260 = [];
            for (let idx = 0; idx < 260; idx++) {
                const base = bms[idx % bms.length];
                const tierCnt = idx < 110 ? 1 : (idx < 170 ? 2 : (idx < 225 ? 8 : 35));
                const rescId = idx < 110 ? `solo_${idx}` : (idx < 170 ? `small_${Math.floor(idx / 2)}` : (idx < 225 ? `med_${Math.floor(idx / 6)}` : `shelter_${Math.floor(idx / 25)}`));
                cohort260.push(Object.assign({}, base, {
                    Name: base.Name || base.name || `Pet_${idx}`,
                    RescuerID: rescId,
                    RescuerListingCount: tierCnt,
                    Age: Math.max(1, Number(base.Age || 12) + (idx % 7))
                }));
            }
            // Warm up cohort allocator (5 runs)
            let cohortMeta = null;
            let cohortLttMeta = null;
            for (let cw = 0; cw < 5; cw++) {
                cohortLttMeta = ml.allocateCohortSubmodular(bundle, cohort260, 10000.0, 'M2_itemized_vet_micro_baskets', 0.45);
                cohortMeta = ml.allocateCohortSubmodular(bundle, cohort260, 10000.0, 'M2_itemized_vet_micro_baskets', 1.0);
            }
            const cohortRuns = nIters >= 200 ? 50 : 30;
            const cohortSamples = [];
            const cohortLttSamples = [];
            for (let c = 0; c < cohortRuns; c++) {
                const tl = performance.now();
                cohortLttMeta = ml.allocateCohortSubmodular(bundle, cohort260, 10000.0, 'M2_itemized_vet_micro_baskets', 0.45);
                cohortLttSamples.push(performance.now() - tl);

                const tc = performance.now();
                cohortMeta = ml.allocateCohortSubmodular(bundle, cohort260, 10000.0, 'M2_itemized_vet_micro_baskets', 1.0);
                cohortSamples.push(performance.now() - tc);
            }

            // 5. SHA-256 2-zero Proof-of-Work (30 runs)
            const powSamples = [];
            for (let k = 0; k < 30; k++) {
                const tp = performance.now();
                await eng.solveProofOfWork(`bench-${k}`, 2, 25000);
                powSamples.push(performance.now() - tp);
            }

            return { tabSamples, visSamples, e2eSamples, cohortSamples, cohortLttSamples, cohortMeta, cohortLttMeta, powSamples };
        }""",
        n_iters,
    )

    perf_metrics = {m["name"]: m["value"] for m in cdp.send("Performance.getMetrics")["metrics"]}
    heap_used_mb = round(perf_metrics.get("JSHeapUsedSize", 0) / (1024 * 1024), 2)
    heap_total_mb = round(perf_metrics.get("JSHeapTotalSize", 0) / (1024 * 1024), 2)

    ctx.close()
    cohort_stats = summarize_samples(raw["cohortSamples"])
    if raw.get("cohortMeta"):
        cm = raw["cohortMeta"]
        cohort_stats["n_listings"] = cm["n_listings"]
        cohort_stats["n_candidate_items"] = cm["n_candidate_items"]
        cohort_stats["n_selected_items"] = cm["n_selected_items"]
        cohort_stats["n_pets_funded"] = cm["n_pets_funded"]
        cohort_stats["lazy_heap_evals"] = cm["lazy_heap_evals"]
        cohort_stats["naive_quadratic_evals"] = cm["naive_quadratic_evals"]
        cohort_stats["lazy_speedup_x"] = round(cm["naive_quadratic_evals"] / max(1, cm["lazy_heap_evals"]), 1)

    cohort_ltt_stats = summarize_samples(raw["cohortLttSamples"])
    if raw.get("cohortLttMeta"):
        cl = raw["cohortLttMeta"]
        cohort_ltt_stats["n_listings"] = cl["n_listings"]
        cohort_ltt_stats["n_admitted_items"] = cl["n_admitted_items"]
        cohort_ltt_stats["n_selected_items"] = cl["n_selected_items"]
        cohort_ltt_stats["n_pets_funded"] = cl["n_pets_funded"]
        cohort_ltt_stats["certified_threshold_lambda"] = cl["certified_threshold_lambda"]
        cohort_ltt_stats["total_spent_rm"] = cl["total_spent_rm"]
        cohort_ltt_stats["escrow_reserve_rm"] = cl["escrow_reserve_rm"]
        cohort_ltt_stats["lazy_heap_evals"] = cl["lazy_heap_evals"]
        cohort_ltt_stats["naive_quadratic_evals"] = cl["naive_quadratic_evals"]
        cohort_ltt_stats["lazy_speedup_x"] = round(cl["naive_quadratic_evals"] / max(1, cl["lazy_heap_evals"]), 1)

    return {
        "viewport": f"{viewport['width']}x{viewport['height']}",
        "cpu_throttling_rate": f"{cpu_throttle_rate}x",
        "js_heap_used_mb": heap_used_mb,
        "js_heap_total_mb": heap_total_mb,
        "tabular_mc_csw_ms": summarize_samples(raw["tabSamples"]),
        "canvas_192x192_vision_ms": summarize_samples(raw["visSamples"]),
        "end_to_end_vision_plus_ml_ms": summarize_samples(raw["e2eSamples"]),
        "cohort_260_cluster_ltt_q045_ms": cohort_ltt_stats,
        "cohort_260_lazy_submodular_ms": cohort_stats,
        "sha256_pow_2zero_ms": summarize_samples(raw["powSamples"]),
    }


def compute_bundle_sizes() -> dict[str, float]:
    models_p = DIST_DIR / "assets" / "pawbridge_models.json"
    widget_p = DIST_DIR / "pawbridge-widget.js"
    total_bytes = sum(f.stat().st_size for f in DIST_DIR.rglob("*") if f.is_file())
    return {
        "pawbridge_models_kb": round(models_p.stat().st_size / 1024.0, 2) if models_p.exists() else 0.0,
        "pawbridge_widget_kb": round(widget_p.stat().st_size / 1024.0, 2) if widget_p.exists() else 0.0,
        "total_static_dist_kb": round(total_bytes / 1024.0, 2),
    }


def main() -> None:
    proc = subprocess.Popen(
        ["node", str(APP_DIR / "scripts" / "serve.mjs"), str(PORT)],
        cwd=os.environ.get("TEMP", str(SCRIPT_DIR)),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready = False
        for _ in range(30):
            if "PAWBRIDGE_SERVER_READY" in proc.stdout.readline():
                ready = True
                break
            time.sleep(0.1)
        assert ready, "Static server failed to start for latency benchmark"

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            browser_ver = browser.version
            desktop = measure_profile(
                browser, {"width": 1440, "height": 900}, cpu_throttle_rate=1, is_mobile=False, n_iters=250
            )
            mobile_4x = measure_profile(
                browser, {"width": 390, "height": 844}, cpu_throttle_rate=4, is_mobile=True, n_iters=250
            )
            browser.close()

        report = {
            "benchmark_protocol": "Playwright Chromium CDP Performance + Emulation.setCPUThrottlingRate",
            "warmup_iterations": 35,
            "measured_iterations_per_tier": 250,
            "pow_iterations_per_tier": 30,
            "environment": {
                "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
                "chromium_version": browser_ver,
            },
            "bundle_footprint": compute_bundle_sizes(),
            "desktop_unthrottled_1440x900": desktop,
            "mobile_4x_cpu_throttled_390x844": mobile_4x,
        }

        out_json = json.dumps(report, indent=2)
        (SRC_DATA_DIR / "benchmark_latency.json").write_text(out_json, encoding="utf-8")
        (DIST_DIR / "benchmark_latency.json").write_text(out_json, encoding="utf-8")
        print("[Benchmark PASS] Wrote benchmark_latency.json:")
        print(
            json.dumps(
                {
                    "desktop_e2e_p50_p95_ms": [
                        desktop["end_to_end_vision_plus_ml_ms"]["p50_ms"],
                        desktop["end_to_end_vision_plus_ml_ms"]["p95_ms"],
                    ],
                    "mobile_4x_e2e_p50_p95_ms": [
                        mobile_4x["end_to_end_vision_plus_ml_ms"]["p50_ms"],
                        mobile_4x["end_to_end_vision_plus_ml_ms"]["p95_ms"],
                    ],
                    "desktop_tabular_p50_ms": desktop["tabular_mc_csw_ms"]["p50_ms"],
                    "mobile_4x_tabular_p50_ms": mobile_4x["tabular_mc_csw_ms"]["p50_ms"],
                    "desktop_cohort260_p50_p95_ms": [
                        desktop["cohort_260_lazy_submodular_ms"]["p50_ms"],
                        desktop["cohort_260_lazy_submodular_ms"]["p95_ms"],
                    ],
                    "mobile_4x_cohort260_p50_p95_ms": [
                        mobile_4x["cohort_260_lazy_submodular_ms"]["p50_ms"],
                        mobile_4x["cohort_260_lazy_submodular_ms"]["p95_ms"],
                    ],
                    "mobile_heap_used_mb": mobile_4x["js_heap_used_mb"],
                },
                indent=2,
            )
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
