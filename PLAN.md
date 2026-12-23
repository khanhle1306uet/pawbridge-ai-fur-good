# PawBridge — Master Execution Plan (Omega Edition)
**Competition:** PetFinder.my — AI Fur Good ($50,000 USD Hackathon)  
**Target Tracks:** Main Track 1st Place ($20,000) + Budget Deployment ($5,000) + Community Engagement ($5,000) + Premium Feature ($5,000)  
**Project Root:** `d:\Kaggle Competion\petfinder_ai_fur_good`  
**Reference FX Rate:** `1.00 USD = RM 4.45 MYR` (synchronized across `PLAN.md`, `WRITEUP.md`, and `ml/exports/metrics_summary.json`)  
**License Posture:** Code under MIT License (`app/LICENSE`, `submission/LICENSE.md`); Writeup, Documentation & Synthetic Media under CC BY 4.0 (`submission/LICENSE.md`)  

---

## 1. Executive Alignment & Core Thesis

PawBridge is a **100% Purely Digital Fundraising System**—with **zero physical merchandise, zero inventory warehousing, and zero shipping logistics**—purpose-built for Malaysian animal welfare.

Malaysian shelters and independent rescuers face two structural fundraising failures that generic "Donate Now" buttons and expensive LLM wrappers fail to solve:
1. **Cute-Pet Attention Cannibalization:** Photogenic puppies, kittens, and purebreds capture the overwhelming majority of organic clicks and adoptions within days, while senior, injured, unvaccinated, dark-coated, or mixed-breed strays (`AdoptionSpeed == 4`, 100+ days) silently accumulate thousands of Ringgit (`RM` / `USD`) in food and veterinary deficits.
2. **Recurring Tech & Gateway Burn:** Charities operate on razor-thin margins. Any AI fundraising tool that relies on `$0.01–$0.05` (`RM 0.04–0.22`) LLM/Vision API calls, GPU microservices, or high fixed-fee international card rails (e.g., `3.0%–3.4% + RM 1.00–2.00` on micro-donations) either drains shelter funds or collapses the moment a rescue post goes viral.

**PawBridge** is a **Zero-Backend-Cost, Browser-Native AI Rescue Sponsorship & Care-Pool System** + **1-Line `<pawbridge-widget>` Web Component** designed for PetFinder.my, Malaysian shelters, and independent rescuers. Every ML prediction—disjoint `CV-CBC` multicalibrated stay-duration risk, `90%` `3`-Stratum `CS-DCC` cluster-conformal Malaysian vet deficit bounds (`RM` & `USD`), pixel-level photo diagnostics, `Exposure-Bounded Cluster-LTT` certified submodular Care-Basket cohort ranking, and hybrid one-class + monotone tree anti-abuse scoring—executes **locally in the user's browser (`2.7 ms` desktop end-to-end `p50`; `$0.00 / RM 0.00` inference cost + `$0.00 / RM 0.00` static edge hosting per 1,000 active users)**.

**Split-Plane Zero-Cost Security Architecture:** `98.5%` of browsing, Care-Pool ranking, photo coaching, and ML inference runs 100% static client-side (`$0.00`). For the `~1.5%` production settlement and Sponsor Match unlock callbacks, a stateless edge verifier on **Cloudflare Pages Functions' Free Tier (`100,000 requests/day = $0.00 / RM 0.00 per month`)** validates both the client's `SHA-256` Proof-of-Work nonce and HMAC-signed ToyyibPay/DuitNow payment webhooks in `<0.1 ms`—so headless `curl` bots cannot bypass browser JS to drain matching pools.

---

## 2. Problem & Judge Panel Psychology Matrix

Every architectural, modeling, UX, and writeup decision is engineered directly for the priorities and failure-detectors of the evaluation panel:

| Judge / Persona | Domain Lens & Priorities | What Triggers Scepticism / Deductions | How PawBridge Wins Their 4/4 Score |
| :--- | :--- | :--- | :--- |
| **Andy Koh** *(Founder & CEO, PetFinder.my)* | 17+ years running Malaysia's core adoption platform; hyper-sensitive to server bills, maintainer burden, rescuer trust, and cute-pet cannibalization. | Backend SaaS dependencies, OpenAI/Cloud GPU bills, scraping `petfinder.my`, or requiring a full platform rewrite. | **Zero-cost `<pawbridge-widget>`** (`<script src="pawbridge-widget.js">` 1-line embed), `$0.00` static hosting, **Urgency × Neglect-Gap** Care-Pool ranking, and **DuitNow QR / ToyyibPay (RM 1 flat)** fee optimization. |
| **Martyna Plomecka** *(Research Scientist, Google DeepMind)* | Rigorous statistical validation, calibration theory, group leakage prevention, and honest causal vs. correlational framing. | Random KFold leaking `RescuerID` priors; uncalibrated GBDT scores multiplied by currency; claiming naive correlation equals causal intervention; bolted-on ML. | Mandatory **5-fold `GroupKFold(RescuerID)`** with an explicit **Leakage Ablation Study**, **Isotonic/Platt probability calibration** (reporting ECE & Brier), doubly-robust/regularized **Counterfactual Uplift** controlling for age/species/breed/health confounders, and **`<1e-6` Python-to-JS parity**. |
| **Kelvin Cheah** *(GM, SPCA Selangor)* & **Roots & Shoots Malaysia** | Ground-level Malaysian shelter unit costs, donor fatigue, youth micro-volunteering, and protecting honest street rescuers. | Fantasy USD donation assumptions ($50 average gifts), vague "general fund" black holes, or aggressive fraud filters blocking real rescuers. | Grounded **Malaysian vet fee schedule** (RM 15–20 deworming, RM 35 vaccination, RM 120–180 sterilization, RM 2.50–4.50/day kibble), **5-Guardian Circles** (5 youth/donors × RM 16 = RM 80 spay share + shareable Impact Receipt), and anomaly detection tuned at **`<2% FPR`** with human-in-the-loop escrow review. |
| **Benjamin Minixhofer** *(PetFinder AI Task Force / Kaggle GM)* | Reproducible Kaggle Notebooks, train-serve feature skew, browser runtime speed, and anti-bot adversarial resilience. | Features in the notebook that do not exist on fresh browser uploads; broken/unrunnable notebooks; trivial client-only counters easily gamed by bots. | Zero train-serve skew: models use **exact browser-computable tabular + Canvas pixel features** (Laplacian variance sharpness, luminance, contrast, warmth, center framing), verified **`COMPLETE` Kaggle Cloud Notebook**, and **SHA-256 Proof-of-Work + Behavioral Velocity + IsolationForest/GBDT Bot-Shield**. |

---

## 3. Four-Model Zero-Cost Architecture & Data Flow

All training runs offline in the reproducible Kaggle Notebook (`notebook/pawbridge_ai_fur_good.ipynb`) on official competition datasets (`petfinder-adoption-prediction`, `N = 14,993` profiles; `petfinder-pawpularity-score`, `N = 9,912` photo records) and exports a single compact (`<800 KB`) pure-JSON model artifact (`ml/exports/pawbridge_models.json`) evaluated identically in Python and browser JavaScript (`<1e-6` numerical parity).

```mermaid
flowchart LR
    subgraph Offline["Kaggle Cloud Notebook (Offline Training & GroupKFold Validation)"]
        D1["Adoption Dataset (14,993 Profiles, RescuerID Grouped)"] --> M1["Model 1: CareRisk & Deficit (CS-DCC + CV-CBC)"]
        D2["Pawpularity Dataset (9,912 Photos) + Optical Features"] --> M2["Model 2: Optical Vision & Non-Identifiability Audit"]
        M1 & M2 --> M3["Model 3: Exposure-Bounded Cluster-LTT Submodular Allocator"]
        D1 --> M4["Model 4: Hybrid One-Class + HGB Guard (<2% FPR)"]
        M1 & M2 & M3 & M4 --> J["pawbridge_models.json (426.76 KB) + metrics_summary.json"]
    end

    subgraph Browser["Zero-Cost Client & Edge Runtime (<20ms Browser JS + $0 Edge Webhook)"]
        U["Fresh Pet Photo + Profile (Rescuer / Judge / Owner)"] --> C["HTML5 Canvas 6 Optical Pixel Metrics + Checklist"]
        C & J --> E["Deterministic JS Inference Engine ($0.00 / RM 0.00 per 1k MAU)"]
        E --> F1["Care-Pool & 5-Guardian Circles"]
        E --> F2["Fresh-Input ML Testbench"]
        E --> F3["Twin-Pet RM 9.90 ($2.22) Pass"]
        E --> F4["1-Line <pawbridge-widget> + PoW Edge Shield"]
    end
```

### Model Specifications & Validation Contracts
1. **Model 1 — Calibrated CareRisk & Malaysian Shelter Deficit Model:**
   - **Split:** Strict `GroupKFold(n_splits=5)` grouped by `RescuerID` + explicit ungrouped KFold ablation quantifying rescuer-prior leakage inflation.
   - **Targets:** Calibrated probabilities `P(Stay >= 30d)`, `P(Stay >= 90d)`, `P(Unadopted 100d+ / AdoptionSpeed == 4)`, expected shelter stay `E[Days]`, and **Expected Care Cost Deficit in MYR & USD** (`1 USD = RM 4.45`) anchored to Malaysian shelter veterinary/feed rates: Vaccination `RM 35 ($7.87)`, Deworming `RM 20 ($4.49)`, Sterilization `RM 120–180 ($26.97–$40.45)` by species/size, Daily Feed `RM 2.50–4.50 ($0.56–$1.01)` × `E[Days]`.
   - **Progression:** Regularized Logistic/Ridge Baseline -> Random Forest -> Tuned HistGradientBoosting/LightGBM + Isotonic/Platt Calibration. Evaluated via **QWK, ROC-AUC, PR-AUC, Brier Score, and Expected Calibration Error (ECE)**.
2. **Model 2 — Visual Pawpularity & Confounder-Controlled Counterfactual Uplift Model:**
   - **Zero Train-Serve Skew Feature Separation:** Explicitly separates (a) **6 deterministic HTML5 Canvas optical pixel metrics** computed identically in Python and browser `192×192` Canvas (`3×3 Laplacian variance sharpness`, `ITU-R BT.601 luminance`, `RMS contrast`, `warm-to-cool chromatic ratio`, `center-vs-border gradient saliency framing`, `aspect ratio`) from (b) the **12 semantic binary composition indicators** in `petfinder-pawpularity-score` (human-annotated offline; exposed online as transparent, user-editable rescuer checklist toggles initialized from conservative optical heuristics such as `Blur` and `Subject_Focus`).
   - **Non-Identifiability of Snapshot Speedups (Simpson's Paradox & Time-at-Risk Audit):** In cross-sectional PetFinder listings lacking procedure timestamps, `Sterilized=Yes` and `Vaccinated=Yes` correlate with longer stays both across rescuers (puppy age & shelter selection) and within repeat rescuers (`RescuerID` FWL fixed effects + Cinelli-Hazlett $RV_{q=1}$ sensitivity bounds), reflecting the inseparable joint effect of post-intake time-at-risk procedure accumulation and unmeasured clinical triage severity. Consequently, PawBridge eschews circular causal speedup claims and optimizes pessimistic conformal care-liability relief on real held-out ground truth.
3. **Model 3 — Exposure-Bounded `Cluster-LTT` Submodular Care-Basket & Neglect-Gap Recommender:**
   - **Mechanism:** Replaces popularity-biased feeds with an operational per-cluster spend cap ($\bar{c}_{\max} = \text{RM } 220$) and **Exposure-Bounded Cluster Learn-Then-Test (`Cluster-LTT`)** false-spend certification over two-level nested log-concave submodular welfare (`Minoux` lazy max-heap, `>114x–149x` evaluation speedup), routing unallocated residual budget to Verified Emergency Vet Escrow and pairing itemized micro-baskets with **5-Guardian Circles** and **Twin-Pet Matching**.
   - **Validation:** Non-circular ex-post ground-truth `18`-cell (`3×6`) factorial + `9`-row ablation + `6`-point `2D` Pareto frontier across `50` disjoint `RescuerID` cohorts (`RM 10,000 / $2,247.19 USD` per cohort), strictly separating observed `AdoptionSpeed == 4` outcomes (`63.32%` Chronic RM Precision on `M2`, `+13.58 pp` vs. uncertified `S4`; `64.41%` on `M3`, `+18.78 pp`; `+430.7%` chronic animals vs. popularity at $q = 0.52$; `0 / 5` held-out fold FSR violations) from modeled care-schedule metrics.
4. **Model 4 — Campaign Anomaly & Anti-Abuse Detector + Split-Plane PoW Bot-Shield:**
   - **Mechanism:** Two-layer defense: (Layer A) listing/campaign statistical z-scores + IsolationForest/GBDT classifier trained on genuine PetFinder listing distributions vs. synthetic scam/fee-inflation/duplicate-farm anomalies; (Layer B) browser **SHA-256 Proof-of-Work challenge + behavioral velocity rate-limiter** paired with stateless `<0.1 ms` PoW nonce + signed webhook verification on Cloudflare Pages Functions' free tier (`$0.00/mo`) for settlement/match callbacks.
   - **Validation:** **ROC-AUC, PR-AUC, and Recall at `<2.0%` False Positive Rate**, ensuring honest grassroots rescuers with urgent multi-pet rescues are routed to milestone escrow rather than falsely banned.

---

## 4. Complete Mapping to Official Rubric (100 pts) & All 3 Category Awards ($15,000)

### A. 100-Point Main Track Rubric Mapping (`30 / 30 / 20 / 10 / 10`)

| Rubric Criterion | Weight | Concrete Evidence Delivered in PawBridge |
| :--- | :---: | :--- |
| **1. Data Science & Modeling** | **30%** | 4 core ML models driving ranking, pricing of itemized Care-Baskets, counterfactual uplift, photo coaching, and fraud defense; `GroupKFold(RescuerID)` leakage ablation; calibration curves (ECE/Brier); honest error analysis; `<1e-6` JS-Python parity; `COMPLETE` Kaggle Cloud Notebook. |
| **2. Fundraising Impact & Viability** | **30%** | Multi-payer Malaysian ecosystem: (1) Casual donors via RM 15–80 Care-Baskets & 5-Guardian Circles, (2) Pet owners via RM 9.90 Twin-Pet Pass, (3) Local vet/feed brands via verified Matching Pools. Transparent disbursement split to PetFinder.my sustainability, verified shelters, and milestone-verified independent rescuers. |
| **3. Functionality & User Experience** | **20%** | Fast, warm Malaysian editorial static web app (`#FAF7F2` / `#14532D` / `#D96B27`) + standalone `<pawbridge-widget>` custom element; 100% live fresh-photo & fresh-attribute testbench (`<20ms` inference); interactive Bot-Flood simulator; zero console/network errors across `1440x900` & `390x844`. |
| **4. Operating Cost & Sustainability** | **10%** | Exact `$0.00 / month` inference cost + `$0.00 / month` static hosting (Cloudflare Pages / GitHub Pages) per 1,000 active users; full Monte Carlo unit economics comparing DuitNow QR / ToyyibPay (RM 1 flat) vs. Stripe card fees across conservative (`0.5%`), base (`1.5%`), and optimistic (`3.5%`) conversion tiers. |
| **5. Writeup, Media & Video Clarity** | **10%** | Top-100 gate `<=180s` `1920x1080` real-browser walkthrough video showing live fresh-input ML inference & checkout within the first 30 seconds; `<1,500`-word Writeup with 100% verified `metrics_summary.json` numbers, explicit sandbox disclosures, `1600x900` editorial cover, and 5 `1440x900` gallery screenshots. |

### B. Category Award Targeting ($5,000 × 3 = $15,000)
1. **Budget Deployment Award ($5,000):** Classical GBDT/linear JSON trees + isotonic knots + HTML5 Canvas vision run 100% on the donor's CPU in `<20ms` (`<800 KB` gzipped/raw bundle). Zero GPUs, zero external API keys, zero database bills for read/inference traffic, deployable by any shelter in 60 seconds on free Cloudflare/GitHub Pages or embedded via 1 `<script>` tag.
2. **Community Engagement Award ($5,000):** **5-Guardian Circles** (social micro-co-sponsorship with shareable Impact Cards) + **Daily 30s Rescue Spotter** verified community micro-action that unlocks capped Corporate Vet/Feed Sponsor Matching Pool drops—protected end-to-end by **SHA-256 Proof-of-Work**, behavioral velocity checks, and Model 4 anomaly scoring.
3. **Premium Feature Award ($5,000):** **Twin-Pet Care Pass & AI Photo Coach**—pet owners upload their own pet's photo and profile to receive an instant client-side AI Photo Composition Audit, Printable Pet Wellness & Vaccination Reminder Card, and algorithmic matching to a high-neglect shelter "Twin" pet via a **RM 9.90 one-time / RM 15/mo Supporter Pass** whose net proceeds fund the twin's veterinary care basket.

---

## 5. Pre-Mortem Stress Test (Red-Team Failure Modes & Engineering Mitigations)

Before writing final code or prose, we assume a ruthless judge tries to disqualify or dock PawBridge on six fatal failure vectors:

| # | Failure Mode / Disqualification Risk | Severity | Root Cause if Unchecked | Mandatory Mitigation & Verification Gate |
| :-: | :--- | :---: | :--- | :--- |
| **FM-1** | **Live `petfinder.my` Scraping / Hotlinking Violation** | **FATAL (DQ)** | Embedding an `<img>`, `fetch()`, or `<iframe>` pointing to `petfinder.my` URLs in app, notebook, or tests. | Zero requests to `petfinder.my` anywhere in repo. Public UI uses 100% synthetic/SVG/Canvas-rendered/CC0 visuals + local browser `FileReader` uploads. Verified via repo-wide regex audit in `qa/`. |
| **FM-2** | **Rule 4b Competition Photo Redistribution Violation** | **FATAL (DQ)** | Copying raw Kaggle competition `.jpg` images into `app/public/` or GitHub repo assets. | Raw competition datasets stay strictly gitignored in `ml/data/` and attached natively via Kaggle Kernel data sources. `app/` ships ONLY synthetic/procedural/CC0 pet illustrations and anonymized summary benchmarks. |
| **FM-3** | **`RescuerID` Leakage, Simpson's Paradox & Feature Skew** | **HIGH (-12 pts)** | Standard KFold leaks high-volume rescuers; unstratified medical correlation inverts sterilization uplift due to puppy age confounding; conflating pixel metrics with human Pawpularity tags causes train-serve skew. | Enforce `GroupKFold(n_splits=5, groups=RescuerID)`; control for `Age × Species × Health × Rescuer-Volume` with monotonic uplift constraints; separate 6 deterministic Canvas pixel features from 12 editable checklist flags; verify `<1e-6` parity via `ml/verify_js_parity.py`. |
| **FM-4** | **Top-100 Video Shortlist Elimination** | **HIGH (Cut)** | Flashy slides, slow intros, or >180.0s runtime failing to prove a working system on fresh inputs. | Strict `135s–160s` (`<=180.0s` hard ceiling verified via `ffprobe`) `1920x1080` real Playwright browser capture: open directly on live working app, demonstrate fresh photo + profile ML inference in <20ms, show 5-Guardian Circle, `<pawbridge-widget>`, PoW Bot-Shield, and unit economics. |
| **FM-5** | **Writeup >1,500 Words or Hallucinated Metrics** | **HIGH (-10 pts)** |Exceeding Kaggle's 1,500-word limit, inventing numbers before ML finishes, or hiding sandbox payment status. | Target `1,380–1,470` words verified by automated Python word-count script; pull 100% of metrics programmatically from `ml/exports/metrics_summary.json`; explicitly label simulated DuitNow/ToyyibPay/Card & sponsor matching hooks as Sandbox. |
| **FM-6** | **Micro-Donation Fee Cannibalization Math Error** | **MED (-6 pts)** | Ignoring payment gateway fixed fees eating RM 5–10 donations. | Model Malaysian payment rails explicitly: batch/default micro-shares at **RM 15–16+** via **DuitNow QR / ToyyibPay (~RM 1.00 flat fee = 6.25% on RM 16, 1.25% on RM 80)** vs. Stripe card fees (`3.0% + RM 1.00`), showing exact net Ringgit reaching shelters/rescuers. |

---

## 6. Three-Round Improvement Loop, Ownership & Hard KPIs

### Strict File Ownership Boundaries
- **`@ml-engine`:** `ml/` and `notebook/` (`pawbridge_models.json`, `metrics_summary.json`, `verify_js_parity.py`, publication figures, `pawbridge_ai_fur_good.ipynb` verified `COMPLETE` on Kaggle Cloud).
- **`@web-app`:** `app/` (`app/dist/` static bundle + standalone `app/dist/pawbridge-widget.js`, 5 interactive flows, Canvas vision analyzer, SHA-256 PoW Bot-Shield).
- **`@media-docs`:** `PLAN.md` and `submission/` (`WRITEUP.md`, `cover_image.png`, `gallery/` 5×`1440x900` screenshots, `demo_walkthrough.mp4`, `SUBMISSION_GUIDE.md`, `README.md`).
- **`@judge-qa`:** `qa/` (`round1_audit.md`, `round2_final_audit.md`, `e2e_verify.py`, `final_certification.json`).

### Quantitative 3-Round Gate KPIs

| Round | Milestone Focus | Mandatory Pass Criteria / Exit KPIs |
| :---: | :--- | :--- |
| **Round 1** *(Foundation & Baseline Parity)* | Architecture lock, Baseline -> Tuned v1 ML export, Full 5-Tab App Shell + Widget, Pre-Mortem Audit | `PLAN.md` audited by `@judge-qa`; `pawbridge_models.json` (`<800 KB`) & `metrics_summary.json` exported; `GroupKFold(RescuerID)` leakage ablation complete; `verify_js_parity.py` max diff `<1e-6`; `app/dist/` builds cleanly with all 5 flows wired. |
| **Round 2** *(Calibration, E2E Polish & Media Production)* | Calibrated v2 ML + Kaggle Cloud Run, Red-Team UX/QA Fixes, Full Media & Writeup Assembly | Isotonic/Platt calibration cuts ECE vs. uncalibrated GBDT; Anomaly detector `<2% FPR`; Kaggle Cloud Kernel status == `COMPLETE` (0 errors); `WRITEUP.md` in `[1380, 1470]` words with 100% exact JSON metric match; `cover_image.png` (`1600x900`), 5×`1440x900` screenshots, and `demo_walkthrough.mp4` (`1920x1080`, `120s–175s`) rendered. |
| **Round 3** *(Zero-Defect Certification)* | Final Rubric Grading (`4/4` across all 5 categories) & Compliance Lock | `qa/e2e_verify.py` passes 100% (0 console errors, 0 failed requests, `<100ms` fresh-input E2E reactivity across desktop & mobile, 0 `petfinder.my` URLs, 0 raw competition photos, 0 secrets); `ffprobe` & word-count checks pass 100%; `qa/final_certification.json` signed off at `100/100`. |
