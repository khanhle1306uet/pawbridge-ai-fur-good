# PawBridge: Exposure-Bounded Cluster Conformal & Submodular AI Rescue Care-Pool

**Purely Digital Animal-Welfare Fundraising for PetFinder.my, Shelters & Rescuers** (`1.00 USD = RM 4.45 MYR` | Code: MIT | Docs & Media: CC BY 4.0)

- **Live Web App & Fresh-Input ML Lab:** `https://khanhle1306uet.github.io/pawbridge-ai-fur-good/` *(deployed static client-side bundle)*
- **1-Line `<pawbridge-widget>` Demo:** `https://khanhle1306uet.github.io/pawbridge-ai-fur-good/widget-demo.html`
- **Public GitHub Repo (MIT):** `https://github.com/khanhle1306uet/pawbridge-ai-fur-good` *(Theorems 1–2, Propositions 3–4 & `18`-cell ablations in `submission/TECHNICAL_PAPER.md`)*
- **Kaggle Notebook:** `https://www.kaggle.com/code/letuankhanhzz/pawbridge-ai-fur-good` *(attached in Project Files)*
- **Walkthrough Video (<=3m, 1080p):** `[INSERT_YOUTUBE_WALKTHROUGH_URL]` *(140s 1080p H.264 MP4 included in repo at `submission/demo_walkthrough.mp4`)*

---

## 1. The Fundraising Bottleneck: Popularity Cannibalization & Cloud API Burn

Across `14,993` Malaysian rescue profiles (`5,595` rescuers) in PetFinder.my's Adoption Prediction dataset, organic attention is severely skewed. Juvenile puppies and kittens (`<=3` months, `N=7,952`) face only an `18.46%` chronic 100-day unadopted rate (`AdoptionSpeed==4`), whereas adult animals (`4–83` months, `N=6,798`) experience **`38.89%`**, solo rescuers (`<=3` listings, `N=6,353`) face **`38.91%`**, and singleton street rescuers (`N_g=1`, `3,783` clusters) face **`43.67%`** (over `2.4x` institutional shelters `>=20` listings at `17.82%`). Under popularity-sorted feeds, photogenic puppies absorb clicks while injured, dark-coated, and senior strays accumulate steep `90%` conformal care liabilities (**`RM 1,102.50`/`$247.75`** injured senior vs **`RM 451.25`/`$101.40`** healthy puppy). Meanwhile, server-hosted multimodal APIs (**`$6.35`–`$79.00`** / `RM 28.26–RM 351.55` per `1,000` MAU; **`$35.00`–`$1,225.00`** on a `100k`-view zero-donor viral spike) drain charity reserves.

**PawBridge** is a **100% purely digital fundraising system** (zero physical merchandise, warehousing, or shipping; zero requests to `petfinder.my`; 100% synthetic Rule-4b-compliant visuals) powered by **Three-Stratum Disjoint Cluster Conformal (`CS-DCC`)**, **Cross-Validated Convex Brier Calibration (`CV-CBC`)**, and **Exposure-Bounded Cluster Learn-Then-Test (`Cluster-LTT`)** for certified nested submodular triage. Compiled into a **`426.76 KB`** pure-JSON bundle (`20.45 KB` standalone `<pawbridge-widget>` Web Component with English and Bahasa Malaysia support), all four models execute locally in the donor's browser (`0.2 ms` desktop tabular `p50`, `2.7 ms` end-to-end Vision+ML; `3.4 ms` tabular and `39.8 ms` end-to-end on `4x`-throttled mobile; `29.6 ms` desktop / `656.7 ms` `4x`-mobile `260`-listing cohort allocation; `3.92 MB` V8 heap) at **`$0.00` (`RM 0.00`) monthly hosting and inference cost**, embedding into any PetFinder.my or shelter page via one `<script src="pawbridge-widget.js">` tag.

---

## 2. Who Pays & How Money Reaches PetFinder.my, Shelters, and Rescuers

PawBridge diversifies digital funding across three real Malaysian payer segments:

1. **Casual Pet Lovers & Youth Communities (*Community Engagement Award*):** Donors fund itemized Malaysian veterinary Care-Baskets relieving verified clinical/ration deficits—Deworming **`RM 20` (`$4.49`)**, Core Vaccination **`RM 35` (`$7.87`)**, Ration Pack **`RM 45` (`$10.11`)**, and Spay/Neuter **`RM 120–180` (`$26.97–$40.45`)**. **5-Guardian Circles** let five friends or students chip in **`RM 16.00` (`$3.60`)** each to unlock an **`RM 80.00` (`$17.98`)** surgery pool and shareable Impact Receipt, while the **Daily 30-Second Rescue Spotter** unlocks capped sponsor matching drops via verified human triage.
2. **Pet Owners (*Premium Feature Award*):** Owners upload their pet's photo for the **`RM 9.90` (`$2.22`) or `RM 15.00/mo` (`$3.37/mo`) Twin-Pet Supporter Pass**, receiving a browser **AI Photo Composition Coach** (`192×192` Canvas sharpness/lighting diagnostics), printable **Pet Wellness Passport**, and pairing with a high-deficit shelter "Twin" whose care basket receives net proceeds.
3. **Local Vet Clinics & Pet-Feed Sponsors (*Matching Pools*):** Malaysian clinics and feed brands fund capped monthly pools (**`RM 300–750` / `$67.42–$168.54`** per `1,000` MAU) unlocked only upon verified Circle or Spotter completion.

**Transparent `92% / 5% / 3%` Disbursement & Escrow:** **`92.0%`** settles directly via DuitNow/FPX to **registered shelters** (e.g., SPCA Selangor) or **panel veterinary clinic voucher escrow** for **independent street rescuers** (redeemed against clinic invoice/vaccination-sticker proof, with unallocated `Cluster-LTT` cohort funds held in **Verified Emergency Vet Escrow**); **`5.0%`** optional tip sustains **PetFinder.my**; **`3.0%`** funds an **Emergency Medical Reserve**.

**Explicit Sandbox Disclosure:** All **4 models, `192×192` Canvas vision diagnostics, `CS-DCC` + `Cluster-LTT` risk certificates, Minoux lazy-heap submodular cohort ranking (`149.5x` browser evaluation speedup), `<pawbridge-widget>` Shadow DOM component, and WebCrypto `SHA-256` Proof-of-Work + velocity Bot-Shield execute 100% live**. Payment rails (**DuitNow QR, ToyyibPay FPX, Stripe Card**), **Sponsor Matching transfers**, and **clinic webhooks** are **simulated in Sandbox mode** (*Sandbox — Zero Real Charges*). In production, `98.5%` traffic stays static client-side (`$0.00`), while `~1.5%` webhook/PoW checks run in `<0.1 ms` on **Cloudflare Pages Functions' free tier (`100,000 req/day = $0.00/mo`)**.

---

## 3. Disjoint Validation, Certified False-Spend Ablations & Limitations (Kaggle Notebook)

Inside outer `5`-fold `GroupKFold(RescuerID)`, training clusters are partitioned into **three strictly disjoint sets** (`73%` base, `11%` closed-form convex Brier blend, `16%` untouched `3`-stratum `CS-DCC` & `Cluster-LTT` calibration), achieving **`max_abs_diff = 0.0` (`< 1e-6`)** Python-to-JS parity across `220` profiles plus `N=260` cohort allocation (`18,822` verified output fields; `p50 = 26.29 ms` certified `q=0.45` in Node v24).

| Model & Dataset | Disjoint `GroupKFold` Baseline Progression | Final Out-of-Fold Result |
|---|---|---|
| **1. `CS-DCC + CV-CBC` Risk** (`N=14,993`, `5,595` rescuers) | Logistic (`AUC 0.74575`) -> RF (`0.75074`) -> LGBM (`0.75163`) -> Disjoint Platt (`0.74893`, Solo ECE `0.07004`) | **`AUC=0.76919`** ($p\le 6.8\times 10^{-5}$), `PR-AUC=0.55439`, `QWK=0.38212`, `Brier=0.16411`, `ECE=0.00732`; Solo ECE **`0.01165` (`-83.37%`)** |
| **2. Optical Coach & FWL Audit** (`N=9,912` photos + FE) | Constant (`RMSE 20.5919`) -> Ridge (`20.2519`) -> HGB (`20.2340`); Mundlak `RescuerID` FE + Cinelli-Hazlett $RV_{q=1}$ | Clean optical `75.78` vs blur `42.39`/dark `31.70`; establishes snapshot speedup non-identifiability (`+10.17d` steril FE) |
| **3. `Cluster-LTT` Submodular** (`50` GT cohorts, `RM 10,000`, $\bar{c}_{\max}=220$) | `M2` Popularity (`13.68%` RM prec., `7.24` `100d+`) -> Uncert. Concave `S4` (`49.74%`) -> Stay-UCB `S5b` (`48.28%` RM / `43.44%` anim. prec.) | **`0/5` fold FSR violations**; `q=0.45` lifts Chronic RM Prec. **`+13.58 pp` (`63.32%` `M2`)** & **`+18.78 pp` (`64.41%` `M3`)**; `q=0.52` funds **`38.42` `100d+` (`+430.7%`)** at `54.18%` prec. |
| **4. Hybrid One-Class + HGB Guard** (`14,993` real + `LOAO` + adaptive) | IsolationForest (`PR-AUC 0.81925`) -> Genuine-Only One-Class (`0.83647`, `66.21%` `LOAO`) -> Supervised HGB (`62.83%` `LOAO`) | **`ROC-AUC=0.99818`**, **`PR-AUC=0.98690`**, **`96.08%` recall** (`1.534%` FPR, `0.0%` vet-recovery FPR), **`73.56%` zero-shot `LOAO`** |

**Leakage Proof, `3`-Stratum `CS-DCC` & `12`-State OOD Transfer:** `52.85%` of listings come from repeat rescuers (`>=5` pets; max=`459`); ungrouped `StratifiedKFold` inflates `100d+` AUC by **`+2.35 pp`** on identical features and **`+5.69 pp` (`0.80579`)** with rescuer priors. `CV-CBC` cuts senior (`>=84m`) debiased ECE by `-85.0%` vs unshrunk subgroup (`0.07490` to **`0.01121`**), while `3`-stratum `CS-DCC` achieves **`90.06%` equal-cluster** and **`90.38%` singleton (`N_g=1`)** discrete `90%` coverage (`91.76%` on `N_g>=4` shelters vs `85.00%` naive i.i.d. equal-cluster). Zero-shot transfer from `Selangor+KL` to `12` unseen regional states lifts OOD chronic Ringgit precision from `43.40%` to **`76.46%`** (`q=0.48`).

![Figure 1: Disjoint GroupKFold results, leakage proof, and matched CV-CBC calibration ablation.](figures/fig1_leakage_and_calibration.png)

**Snapshot Non-Identifiability, `2D` Pareto Governance & Candid Limitations:** Within-rescuer fixed effects remain positive across sterilization (`+10.17d`, $t=3.54$, $RV_{q=1}=9.65\%$), vaccination (`+6.12d`), and `5+` photos (`+3.00d`), reflecting inseparable post-intake exposure accumulation and clinical severity selection. Separating observed `AdoptionSpeed==4` outcomes from modeled MYR schedules across all `18` (`3×6`) cells, `Cluster-LTT` (`q=0.42..0.58`) lets shelters trade precision (`70.69% -> 54.18%`) against breadth (`4.98 -> 38.42` chronic pets), routing unallocated budget to emergency escrow (`131.75x` lazy-heap speedup). Candid limitations: tight $q=0.45$ abstains on `1/5` outer folds when active calibration clusters are small; non-CNN optical features explain modest click variance (`R²=0.03437`); and white-box evasion ($\epsilon_3$) lowers recall to `38.06%`—reinforcing mandatory clinic-voucher escrow.

![Figure 2: Cross-sectional non-identifiability audit and Cinelli-Hazlett sensitivity bounds.](figures/fig2_counterfactual_days_saved.png)

![Figure 3: Complete 18-cell chronic Ringgit precision factorial and 2D Cluster-LTT precision-breadth Pareto frontier.](figures/fig3_allocation_simulation.png)

---

## 4. Zero-Cost Unit Economics per 1,000 Active Users (*Budget Deployment Award*)

PawBridge's hosting + inference cost is **`$0.00 USD` (`RM 0.00`) per `1,000` MAU** (`4,500` views/mo) vs **`$6.35` (`RM 28.26`)** for a Flash VLM (`$5.00 + $0.0003 × Views`; **`$35.00`** on `100k` zero-donor views) and **`$79.00` (`RM 351.55`)** for a 3-Agent VLM (`$25.00 + $0.0120 × Views`; **`$1,225.00`** on `100k` zero-donor views). On `RM 16` shares, Stripe takes `9.25%` and unbatched FPX (`RM 1`) takes `6.25%`, whereas **batched `RM 80` Circle FPX drops fees to `1.25%`** and **DuitNow Charity QR costs `0.00%`**.

| Scenario / `1,000` MAU (`4,500` Views) | Tech Cost | Gross (`RM`/`USD`) | DuitNow QR Net (`0%`) | ToyyibPay FPX Net | Flash VLM (`$6.35`) + FPX | 3-Agent VLM (`$79.00`) + Card |
|---|---:|---:|---:|---:|---:|---:|
| **Conservative** (`0.75%` care, `0.25%` Pass) | **`$0.00`** | `RM 236.26` (`$53.09`) | **`RM 236.26` (`$53.09`)** | `RM 226.30` (`$50.85`) | `RM 198.04` (`$44.50`) | **`RM -132.34` (`$-29.74`)** |
| **Base** (`1.80%` care, `0.60%` Pass, `RM 300` cap) | **`$0.00`** | `RM 748.82` (`$168.28`) | **`RM 748.82` (`$168.28`)** | `RM 724.73` (`$162.86`) | `RM 696.47` (`$156.51`) | `RM 355.99` (`$80.00`) |
| **Optimistic** (`3.50%` care, `1.20%` Pass, `RM 750` cap) | **`$0.00`** | `RM 1454.24` (`$326.80`) | **`RM 1454.24` (`$326.80`)** | `RM 1407.26` (`$316.24`) | `RM 1379.00` (`$309.89`) | `RM 1022.33` (`$229.74`) |

![Figure 4: Leave-One-Attack-Out and adaptive evasion recall curves plus calculator-exact cloud VLM break-even economics.](figures/fig4_anomaly_and_economics.png)
