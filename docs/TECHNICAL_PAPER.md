# Exposure-Bounded Cluster Conformal Risk Control for Zero-Server Submodular Charitable Triage

## Abstract

Charitable micro-sponsorship platforms must allocate constrained budgets across clustered rescue providers under three coupled obstacles: (1) listings arrive grouped by shelters and solo rescuers whose cluster sizes $N_g \in [1, 459]$ correlate strongly with chronic non-adoption (*informative cluster size*), breaking observation exchangeability, pooled calibration, and monotone conformal risk assumptions; (2) cross-sectional registry snapshots confound clinical attributes with post-intake time-at-risk accumulation and unmeasured clinical triage severity; and (3) server-hosted vision-language APIs impose recurring inference bills that erode micro-donations during unmonetized viral spikes. We introduce a unified estimation, finite-sample risk-control, and allocation framework combining **Cross-Validated Convex Brier Calibration (`CV-CBC`, Proposition 3)**, **Three-Stratum Disjoint Cluster Conformal (`CS-DCC`, Theorem 1)**, and **Exposure-Bounded Cluster Learn-Then-Test (`Cluster-LTT`, Theorem 2)** for certified nested submodular triage (**Proposition 4**), compiled into a `426.76 KB` JSON bundle. Inside `5`-fold `GroupKFold(RescuerID)` (`N = 14,993`, `G = 5,595`), training clusters split into disjoint base (`73%`), Brier blend (`11%`), and untouched calibration (`16%`) sets. Pairing per-cluster cap $\bar{c}_{\max}$ with label-free active-cluster betting mixture e-values bounds linearized excess false spend in $[-q, 1-q]$ (width $1$) for all $N_g \ge 1$, certifying non-monotone $\operatorname{FSR}_{\text{adm}}(\hat{\lambda}_{q,\delta}) \le q$ with `0 / 5` fold violations across $q \in [0.42, 0.58]$ ($\delta = 0.05$). Out-of-fold, `CS-DCC + CV-CBC` improves `100d+` ROC-AUC (`0.76919`, $p \le 6.8 \times 10^{-5}$), PR-AUC (`0.55439`), QWK (`0.38212`), Brier (`0.16411`), and ECE (`0.00732`), cutting solo-rescuer (`<=3`) ECE by `83.37%` vs. Platt (`0.01165`) with `90.06%` equal-cluster and `90.38%` singleton discrete `90%` coverage. Across `50` cohorts (`RM 10,000`), `Cluster-LTT` ($q = 0.45$) lifts observed chronic Ringgit precision over uncertified exposure-capped submodular allocation (`S4`, $q = 1.00$) by `+13.58 pp` on `M2` (`49.74%` to `63.32%`, $p = 6.43 \times 10^{-8}$) and `+18.78 pp` on `M3` (`45.63%` to `64.41%`, $p = 5.41 \times 10^{-9}$), traces a `6`-point Pareto frontier (`+430.7%` chronic strays vs. popularity at $q = 0.52$), lifts `12`-state OOD precision from `43.40%` to `76.46%`, and runs in-browser (`2.7 ms` desktop, `39.8 ms` `4x`-mobile `p50`; `29.6 ms` cohort; `max_abs_diff = 0.0` across `18,822` fields).

## 1. Introduction

Across `N = 14,993` Malaysian rescue listings from `G = 5,595` providers, juvenile animals (`<= 3` months, `N = 7,952`) exhibit an `18.46%` chronic non-adoption rate (`AdoptionSpeed == 4`, `>= 100` days), whereas adults (`4–83` months, `N = 6,798`) suffer `38.89%`. Provider cardinality $N_g$ is strongly informative: singleton street rescuers (`N_g = 1`, `3,783` clusters) face `43.67%` chronicity (`38.91%` for `N_g <= 3`) versus `17.82%` at high-volume shelters (`N_g >= 20`). Four obstacles govern zero-server triage:
1. **Clustered Leakage & Subgroup Miscalibration:** `52.85%` of listings come from repeat providers (`>= 5` listings, max `459`). Ungrouped CV inflates `100d+` AUC by `+5.69 pp`; global Platt miscalibrates solo rescuers (`0.07004` ECE); unshrunk subgroup maps overfit seniors (`0.07490` debiased ECE); and row-pooled conformal undercovers clusters (`85.00%` discrete, `82.79%` singleton stay).
2. **Non-Monotone False-Spend Control Under Unbounded $N_g$:** Uncertified allocation (`S4`, $q = 1.00$) spends `50.26%` on non-chronic cases (`49.74%` RM precision), while optimistic `Stay-UCB` (`S5b`) drops animal precision to `43.44%`. Standard `CRC` fails because linearized false-spend residuals are non-monotone in $\lambda$ and uncapped cluster spend scales with $N_{\max} = 459$.
3. **Snapshot Non-Identifiability:** Without procedure timestamps, within-provider fixed effects stay positive (`+10.17d` sterilization, $t = 3.54$) due to time-at-risk accumulation and clinical severity selection.
4. **OOD Abuse & Cloud Burn:** Matching pools face zero-fee scams, while cloud VLMs (`USD 6.35`–`USD 79.00` / `1k` MAU; `USD 35.00`–`USD 1,225.00` per `100k` zero-donor views) risk budget depletion.

**Contributions.** (1) **Exposure-Bounded `Cluster-LTT` (Theorem 2)** uses $\bar{c}_{\max}$ to bound linearized excess false spend in $[-q, 1-q]$ for all $N_g \ge 1$ and certifies $\operatorname{FSR}_{\text{adm}}(\hat{\lambda}_{q,\delta}) \le q$ via label-free active-cluster mixture e-values without monotonicity, $\log J$, or $b_r / a_r$ penalties. (2) On a disjoint `73% / 11% / 16%` cluster split inside `5`-fold `GroupKFold`, we prove Brier regret bounds for **`CV-CBC` (Proposition 3)** and finite-sample coverage for **Three-Stratum `CS-DCC` (Theorem 1)** ($M_r \ge 92$ untouched clusters/fold in all strata). (3) We establish snapshot speedup non-identifiability (FWL + Cinelli-Hazlett) and `2`-knapsack lazy-heap equivalence (**Proposition 4**, **Algorithm 1**), evaluating all `18` (`3 × 6`) factorial cells, a `9`-row ablation, and a `6`-point Pareto frontier while separating **observed binary chronic metrics** from **modeled schedule metrics**. (4) We validate generality across informative-size stress tests ($\rho \in [0, 0.75]$), `12`-state geographic OOD transfer, `LOAO`/adaptive fraud (`73.56%`), and `max_abs_diff = 0.0` browser parity.

## 2. Related Work

**Conformal Risk Control, Learn-Then-Test, and Clustered Dependence.** Split-conformal prediction relies on observation exchangeability (Vovk et al., 2005; Lei et al., 2018; Romano et al., 2019), while two-layer hierarchical conformal inference addresses clustered dependence via single-representative subsampling (Dunn et al., 2022; Barber et al., 2023). Conformal Risk Control (`CRC`; Angelopoulos et al., 2024) generalizes set coverage to **monotone** bounded losses, whereas Learn-Then-Test (`LTT`; Bates et al., 2021) casts risk control as fixed-sequence hypothesis testing via concentration bounds or betting e-values (Bentkus, 2004; Waudby-Smith & Ramdas, 2024). Neither `CRC` nor observation-level `LTT` certifies **currency-weighted false-spend ratios under unbounded informative cluster sizes**: (i) linearized false-spend residuals are *non-monotone* in $\lambda$ (admitting $Y=1$ lowers excess loss while $Y=0$ raises it), violating `CRC`, and (ii) uncapped cluster spend scales with $N_{\max}$ (`459`), making cluster-level bounds vacuous. Our **Exposure-Bounded `Cluster-LTT` (Theorem 2)** pairs an operational per-cluster spend cap $\bar{c}_{\max}$ with label-free active-cluster conditioning and permutation-invariant mixture e-values bounded deterministically in $[-q, 1-q]$ (width $1$) for all $N_g \ge 1$.

**Grouped Validation, Calibration, and Constrained Submodular Triage.** Observation-level CV leaks provider baselines (Roberts et al., 2017), and tree ensembles require post-hoc calibration (Friedman, 2001; Niculescu-Mizil & Caruana, 2005; Platt, 1999; Zadrozny & Elkan, 2002; Guo et al., 2017). Extending multicalibration and empirical-Bayes shrinkage (Hébert-Johnson et al., 2018; Kim et al., 2019; Efron & Morris, 1973; Morris, 1983), `CV-CBC` solves closed-form convex Brier weights between nested coarse and fine calibrators on disjoint clusters without dropping covariance. Budgeted submodular maximization admits $(1 - e^{-1})$-type greedy guarantees and lazy-heap evaluation (Nemhauser et al., 1978; Minoux, 1978; Khuller et al., 1999; Sviridenko, 2004; Krause & Golovin, 2014). Unlike heuristic pessimism in offline RL (Jin et al., 2021), `Cluster-LTT` restricts optimization to a false-spend-certified pool and routes residual funds to escrow, complemented by Mundlak/sensitivity audits (Mundlak, 1978; Pearl, 2009; Robins et al., 1994; Chernozhukov et al., 2018; Rosenbaum, 2002; Cinelli & Hazlett, 2020), OOD screening (Liu et al., 2008), and client puzzles (Dwork & Naor, 1992).

## 3. Problem Formulation and Methodological Framework

### 3.1 Clustered Registry Setting and Disjoint Three-Way Cluster Split

Providers (clusters) $g \in \mathcal{G}$ contribute $N_g \ge 1$ listings $\mathcal{C}_g = \{(X_{g,j}, Y_{g,j})\}_{j=1}^{N_g}$ ($N = \sum_{g \in \mathcal{G}} N_g$), with listing-time covariates $X_{g,j} \in \mathcal{X}$ and chronic non-adoption indicator $Y_{g,j} = \mathbb{I}(\text{AdoptionSpeed}_{g,j} = 4) \in \{0, 1\}$ ($\ge 100$ days). **Theorems 1–2** assume clusters $\mathcal{C}_g \sim_{\text{i.i.d.}} \mathcal{P}_{\text{cl}}$ across calibration and test cohorts, allowing **arbitrary intra-cluster dependence** and **arbitrary joint dependence between $N_g$ and outcomes**. We partition $\mathcal{G} = \bigsqcup_{k=1}^{5} \mathcal{G}_{\text{test}}^{(k)}$ via `GroupKFold(RescuerID)`. Inside each outer training split $\mathcal{G}_{\text{train}}^{(k)}$ (and for export), we stratify clusters solely by observable $N_g$ into **three pairwise-disjoint sets**: $\mathcal{G}_{\text{base}}^{(k)}$ (`73%`, encoders, HGB/RF/LR learners, coarse/fine maps), $\mathcal{G}_{\text{blend}}^{(k)}$ (`11%`, convex Brier weights), and untouched $\mathcal{G}_{\text{cal}}^{(k)}$ (`16%`, conformal calibration of fixed $\mathcal{M}^{(k)}$).

### 3.2 Three-Stratum Disjoint Cluster Conformal (`CS-DCC`) and Convex Brier Calibration (`CV-CBC`)

Providers are partitioned by $N_g$ into $R = 3$ strata $N_g \in [a_r, b_r]$: `rt0` ($N_g = 1$), `rt1` ($N_g \in [2, 3]$), and `rt2` ($N_g \in [4, N_{\max}]$). Fine cells $h = (r, a, s)$ (`Stratum × LifeStage × Species`) nest in coarse cells $c(h) = (r, a)$. From $\mathcal{G}_{\text{base}}$ cluster-OOF logits $\ell(x)$, `CV-CBC` fits $\hat{g}_{c(h)}(x) = \sigma(a_{c(h)}\ell(x) + b_{c(h)})$ and $\hat{g}_h(x) = \sigma(a_h \ell(x) + b_h)$; on disjoint $\mathcal{G}_{\text{blend}, h}$ ($M_h$ clusters, $n_{\text{blend}, h} \ge n_{\min}$), it sets $\tilde{p}_h(x; \hat{\lambda}_h) = (1 - \hat{\lambda}_h)\hat{g}_{c(h)}(x) + \hat{\lambda}_h \hat{g}_h(x)$ via closed-form Brier minimization $\hat{\lambda}_h = \operatorname{clip}_{[0,1]}(-\sum_{g,j} E_{g,j}\Delta_{g,j} / \sum_{g,j} \Delta_{g,j}^2)$ ($\hat{\lambda}_h = 0$ if $n_{\text{blend}, h} < n_{\min}$), then clips $\tilde{p}_{100} \le \tilde{p}_{30} \le \tilde{p}_{7}$.

> **Proposition 3 (Quadratic Identity and Cluster-Bounded Regret of `CV-CBC`).** Given $\mathcal{G}_{\text{base}}$ fixing $\hat{g}_{c(h)}, \hat{g}_h: \mathcal{X} \to [0, 1]$ on cell $h = (r, a, s)$ ($1 \le N_{g,h} \le b_r$), let $E_{g,j} = \hat{g}_{c(h)}(X_{g,j}) - Y_{g,j}$, $\Delta_{g,j} = \hat{g}_h(X_{g,j}) - \hat{g}_{c(h)}(X_{g,j})$, $S_{g,h}(\lambda) = \sum_{j \in \mathcal{I}_{g,h}} (\tilde{p}_h(X_{g,j}; \lambda) - Y_{g,j})^2 \in [0, b_r]$, $\bar{N}_h = \mathbb{E}_h[N_{g,h}] \ge 1$, and $\mathcal{B}_h^{\text{obs}}(\lambda) = \mathbb{E}_h[S_{g,h}(\lambda)]/\bar{N}_h$ (pre-clipping). *(a)* $\mathcal{B}_h^{\text{obs}}(\lambda) = \mathcal{B}_h^{\text{obs}}(0) + \frac{2\lambda}{\bar{N}_h}\mathbb{E}_h[\sum_j E_{g,j}\Delta_{g,j}] + \frac{\lambda^2}{\bar{N}_h}\mathbb{E}_h[\sum_j \Delta_{g,j}^2]$ holds with zero dropped covariance, so $\lambda_h^* = \arg\min_{\lambda \in [0,1]} \mathcal{B}_h^{\text{obs}}(\lambda)$ satisfies $\mathcal{B}_h^{\text{obs}}(\lambda_h^*) \le \min\{\mathcal{B}_h^{\text{obs}}(0), \mathcal{B}_h^{\text{obs}}(1)\}$. *(b)* Across $M_h$ independent clusters ($n_{\text{blend}, h} \ge n_{\min}$), with probability $\ge 1 - \delta$, $\mathcal{B}_h^{\text{obs}}(\hat{\lambda}_h) \le \mathcal{B}_h^{\text{obs}}(\lambda_h^*) + \frac{b_r}{\bar{N}_h}\big(\sqrt{\frac{2\log(4\lceil\sqrt{M_h}\rceil / \delta)}{M_h}} + \frac{4}{\lceil\sqrt{M_h}\rceil}\big)$. *(Proof in Section 8.3.)*

On untouched $\mathcal{G}_{\text{cal}, r}$ ($M_r \ge 92$ clusters/fold in every stratum), **`CS-DCC`** draws $J_g \sim \operatorname{Uniform}(\{1, \dots, N_g\})$ per cluster (Dunn et al., 2022), evaluates $\tilde{R}_g = R_{g, J_g}$ for $R_{g,j}^{\text{cls}} = (1 - \tilde{p}_{100}(X_{g,j}))Y_{g,j} + \tilde{p}_{100}(X_{g,j})(1 - Y_{g,j})$ and $R_{g,j}^{\text{stay}} = \max(0, W_{g,j} - \hat{\mu}(X_{g,j}))/\hat{\sigma}(X_{g,j})$, and sets $\hat{q}_{r, 1-\alpha} = \tilde{R}_{(\lceil(M_r + 1)(1 - \alpha)\rceil)}$ ($+\infty$ if $\lceil(M_r+1)(1-\alpha)\rceil > M_r$).

> **Theorem 1 (Finite-Sample Coverage of Three-Stratum `CS-DCC`).** Given $\mathcal{G}_{\text{fit}} = \mathcal{G}_{\text{base}} \sqcup \mathcal{G}_{\text{blend}}$, suppose $\{\mathcal{C}_g\}_{g \in \mathcal{G}_{\text{cal}, r}} \cup \{\mathcal{C}_{\text{new}}\}$ in stratum $r$ ($1 \le a_r \le N_g \le b_r$) are exchangeable given $\mathcal{G}_{\text{fit}}$, with $L_{\text{new}}(q) = \frac{1}{N_{\text{new}}}\sum_{j=1}^{N_{\text{new}}} \mathbb{I}(R_{\text{new}, j} > q)$. Then: *(a)* $\mathbb{P}(R_{\text{new}, J_{\text{new}}} \le \hat{q}_{r, 1-\alpha} \mid \mathcal{G}_{\text{fit}}) \ge 1 - \alpha$ and $\mathbb{E}[L_{\text{new}}(\hat{q}_{r, 1-\alpha})] \le \alpha$; *(b)* on `rt0` ($a_0 = b_0 = 1$), $J_g \equiv 1$ gives exact listing coverage $\mathbb{P}(R_{\text{new}, 1} \le \hat{q}_{0, 1-\alpha}) \ge 1 - \alpha$; and *(c)* $\frac{\mathbb{E}[N_{\text{new}} L_{\text{new}}(\hat{q}_{r, 1-\alpha})]}{\mathbb{E}[N_{\text{new}}]} \le \frac{b_r}{\mathbb{E}[N_{\text{new}}]}\alpha \le \frac{b_r}{a_r}\alpha$. *(Proof in Section 8.1.)*

### 3.3 Exposure-Bounded Cluster Learn-Then-Test (`Cluster-LTT`) for False-Spend Certification

Theorem 1(c)'s $b_2 / a_2$ factor is loose on `rt2` ($N_g \in [4, 459]$) and set coverage does not control **currency-weighted false spend**. Let listing $(g, i)$ have observable unmet care cost $c_{g,i} = c(X_{g,i}) > 0$. Under an operational **per-cluster exposure cap** $\bar{c}_{\max} > 0$ (`RM 220`), sort listings within cluster $g$ by descending $(\tilde{p}_{100}(X_{g,i}), -i)$ (**label-free**). At threshold $\lambda \in [0, 1]$, greedily cap cluster $g$'s admitted spend at $\bar{c}_{\max}$: $\tilde{c}_{g,i}(\lambda) = \min\big(c_{g,i},\; \max(0, \bar{c}_{\max} - \sum_{r < i: \tilde{p}_{100}(X_{g,r}) \ge \lambda} \tilde{c}_{g,r}(\lambda))\big)\mathbb{I}(\tilde{p}_{100}(X_{g,i}) \ge \lambda)$, yielding **capped admitted spend** $D_g(\lambda) = \sum_{i=1}^{N_g} \tilde{c}_{g,i}(\lambda) \in [0, \bar{c}_{\max}]$ and **capped non-chronic spend** $W_g(\lambda) = \sum_{i=1}^{N_g} \tilde{c}_{g,i}(\lambda)\mathbb{I}(Y_{g,i} = 0) \in [0, D_g(\lambda)]$. Target risk is the **admitted-pool False-Spend Ratio** $\operatorname{FSR}_{\text{adm}}(\lambda) := \mathbb{E}[W_g(\lambda) \mid \mathcal{G}_{\text{fit}}] / \mathbb{E}[D_g(\lambda) \mid \mathcal{G}_{\text{fit}}]$ ($0$ when $\mathbb{E}[D_g(\lambda) \mid \mathcal{G}_{\text{fit}}] = 0$).

**Dual Role of $\bar{c}_{\max}$ and Non-Monotonicity.** Operationally $\bar{c}_{\max}$ prevents shelter monopolization; statistically the **linearized excess false-spend score** $U_g(\lambda) := (W_g(\lambda) - q\,D_g(\lambda))/\bar{c}_{\max} \in [-q,\, 1 - q]$ has **deterministic width $1$ for every $N_g \ge 1$—eliminating $b_r / a_r$ completely.** Because lowering $\lambda$ adds $-q\tilde{c}/\bar{c}_{\max}$ on $Y=1$ and $+(1-q)\tilde{c}/\bar{c}_{\max}$ on $Y=0$, $\lambda \mapsto U_g(\lambda)$ is **non-monotone**, invalidating `CRC` (Angelopoulos et al., 2024). Let $\mathcal{G}_{\text{cal}}^+(\lambda) = \{g \in \mathcal{G}_{\text{cal}} : D_g(\lambda) > 0\}$ be active calibration clusters (measurable solely w.r.t. $\{X_{g,i}\}$ and $\mathcal{G}_{\text{fit}}$). Setting $\xi_g(\lambda) = -U_g(\lambda)/(1 - q) \in [-1, q/(1-q)]$, over stake grid $\Theta = \{\theta_1, \dots, \theta_K\} \subset (0, 1)$ (`15` points in $[0.04, 0.60]$), define the **betting mixture e-value** and $p$-value (Waudby-Smith & Ramdas, 2024):

$$E_j = \frac{1}{K}\sum_{m=1}^{K} \min\!\left(e^{60},\; \prod_{g \in \mathcal{G}_{\text{cal}}^+(\lambda_j)} \big(1 + \theta_m \xi_g(\lambda_j)\big)\right), \qquad p_j = \min\!\big(1,\; 1/\max(1, E_j)\big),$$

($p_j = 1$ if $\mathcal{G}_{\text{cal}}^+(\lambda_j) = \emptyset$). Across descending $\lambda_1 > \dots > \lambda_J$, **`Cluster-LTT`** tests $H_{0,j}: \operatorname{FSR}_{\text{adm}}(\lambda_j) > q$ in fixed sequence at level $\delta \in (0, 1)$, stopping at the first $p_j > \delta$: $\hat{j} = \max\{j \le J : \max_{1 \le \ell \le j} p_\ell \le \delta\}$, returning $\hat{\lambda}_{q,\delta} = \lambda_{\hat{j}}$ (or abstention $\hat{\lambda}_{q,\delta} = 1.01 > 1$ if $p_1 > \delta$, routing `100%` to escrow).

> **Theorem 2 (Finite-Sample False-Spend Certification of Exposure-Bounded `Cluster-LTT`).** Given $\mathcal{G}_{\text{fit}}$ fixing $\tilde{p}_{100}$ and label-free costs, suppose $\{\mathcal{C}_g\}_{g \in \mathcal{G}_{\text{cal}}} \sim_{\text{i.i.d.}} \mathcal{P}_{\text{cl}}$ with arbitrary intra-cluster dependence and arbitrary unbounded $N_g \ge 1$. For any $q, \delta \in (0, 1)$, $\bar{c}_{\max} > 0$, $\lambda_1 > \dots > \lambda_J$, and $\Theta \subset (0, 1)$:
> *(a)* Whenever $H_{0,j}: \operatorname{FSR}_{\text{adm}}(\lambda_j) > q$ holds, $U_g(\lambda_j) \in [-q, 1-q]$, $\mathbb{E}[\xi_g(\lambda_j) \mid \mathcal{G}_{\text{fit}}, D_g(\lambda_j) > 0] < 0$, $\mathbb{E}[E_j \mid \mathcal{G}_{\text{fit}}, \mathcal{G}_{\text{cal}}^+(\lambda_j) \ne \emptyset] \le 1$, and $\mathbb{P}(p_j \le \delta \mid \mathcal{G}_{\text{fit}}) \le \delta$.
> *(b)* Without monotonicity of $\lambda \mapsto \operatorname{FSR}_{\text{adm}}(\lambda)$ and without $\log J$ or $b_r / a_r$ penalties, $\mathbb{P}\!\left(\operatorname{FSR}_{\text{adm}}(\hat{\lambda}_{q,\delta}) > q \mid \mathcal{G}_{\text{fit}}\right) \le \delta$, hence $\mathbb{P}\!\left(\operatorname{FSR}_{\text{adm}}(\hat{\lambda}_{q,\delta}) \le q\right) \ge 1 - \delta$. *(Proof in Section 8.2.)*

### 3.4 Certified Exposure-Capped Nested Submodular Allocation and Escrow Routing

On cohort $V$ with candidate tranches $e \in E = \bigsqcup_{u \in V} E_u$ (cost $c(e) > 0$, care value $v(e) > 0$), we gate $E_{\text{adm}}(\hat{\lambda}_{q,\delta}) = \{e \in E_u : \tilde{p}_{100}(u) \ge \hat{\lambda}_{q,\delta}\}$. With $w_u = \max(0.001, \tilde{p}_{100}(u))$ and $h_u(S) = w_u\,\tau_p \log(1 + \tau_p^{-1}\sum_{e \in S \cap E_u} v(e))$ ($\tau_p = 1200$, $\tau_r = 165$, $\epsilon_{\text{tb}} = 10^{-7}$), we maximize

$$F(S) = \sum_{g \in \mathcal{G}_V} \tau_r \log\!\left(1 + \frac{1}{\tau_r}\sum_{u \in V_g} h_u(S)\right) + \epsilon_{\text{tb}} \sum_{e \in S} c(e)^2 \quad \text{s.t.} \quad S \subseteq E_{\text{adm}}(\hat{\lambda}_{q,\delta}),\; \sum_{e \in S} c(e) \le B,\; \sum_{e \in S \cap E_g} c(e) \le \bar{c}_{\max}\;\forall g,$$

routing residual $B_{\text{escrow}} = B - \sum_{e \in S_{\text{alg}}} c(e) \ge 0$ to **Verified Emergency Vet Escrow**. *(Theorem 2 certifies $\operatorname{FSR}_{\text{adm}}(\hat{\lambda}_{q,\delta}) \le q$ on $E_{\text{adm}}$; finite-budget submodular selection within $E_{\text{adm}}$ reweights tranches, audited empirically in Section 5.5.)*

> **Proposition 4 (Nested Submodularity, `2`-Knapsack Packing, and Lazy-Heap Equivalence).** For $w_u, \tau_p, \tau_r, v(e), c(e) > 0$, $\epsilon_{\text{tb}} \ge 0$: *(a)* $F(\emptyset) = 0$ and $F$ is strictly monotone submodular on $2^E$. *(b)* If $\bar{c}_{\max} \ge B$ and $\kappa = \max_e c(e)/B < 1$, density-greedy achieves $F(S_{\text{mg}}) \ge (1 - e^{-(1-\kappa)})F(S^*)$ ($\ge 0.6254\,F(S^*)$ at $\kappa = 0.018$); if $\bar{c}_{\max} < B$, $\mathcal{I} = \{S \subseteq E_{\text{adm}} : c(S) \le B,\, c(S \cap E_g) \le \bar{c}_{\max}\,\forall g\}$ is a downward-closed $2$-knapsack packing family. *(c)* Discarding infeasible pops under $\mathcal{I}$, Minoux lazy max-heap returns the **exact same ordered solution** as full-scan density-greedy in $|E_{\text{adm}}| + K_{\text{re}}$ $O(1)$ evaluations ($K_{\text{re}} \le K_{\text{sel}}|E_{\text{adm}}|$) and $O((|E_{\text{adm}}| + K_{\text{re}})\log|E_{\text{adm}}|)$ heap operations. *(Proof in Section 8.4.)*

```algorithm
Algorithm 1: Disjoint Three-Stratum Calibration & Exposure-Bounded Cluster-LTT Triage
1: Input: Clustered registry {(X_{g,j}, Y_{g,j})}, K=5 folds, alpha=0.10, cap c_max=220, target q, level delta=0.05.
2: Partition clusters G into K=5 disjoint folds {G_test^(k)} via GroupKFold(RescuerID).
3: for k = 1 .. K do
4:   Split G_train^(k) by 3 strata (rt0: 1; rt1: [2,3]; rt2: >=4) into disjoint G_base (73%), G_blend (11%), G_cal (16%).
5:   Fit encoders, (HGB, RF, LR) ensemble, and (g_c, g_h) on G_base; solve convex Brier weights lambda_h on G_blend.
6:   On untouched G_cal, draw J_g ~ Unif({1..N_g}) for 3-stratum CS-DCC quantiles q_{r,1-alpha} (Theorem 1).
7:   Walk descending lambda_1 > .. > lambda_J on G_cal: compute capped (D_g, W_g), U_g = (W_g - q D_g)/c_max on D_g > 0,
8:     mixture e-value E_j over Theta, stop at first p_j = min(1, 1/max(1, E_j)) > delta -> lambda_hat_{q,delta} (Theorem 2).
9:   Evaluate untouched G_test^(k); export 3-way disjoint JSON bundle Theta (426.76 KB).
10: Client Runtime: Gate E_adm = {p_tilde_100 >= lambda_hat_{q,delta}}; run lazy max-heap under (B, c_max); route B_rem to Escrow.
```

## 4. Non-Identifiability of Snapshot Speedups Under Confounding and Time-at-Risk Bias

Cross-sectional registries record clinical/profile flags $T_{g,j} \in \{0, 1\}$ (vaccinated, dewormed, sterilized, `5+` photos) only as a static export snapshot without procedure timestamps. Applying the Mundlak (1978) decomposition,

$$W_{g,j} = \tau_{\text{within}}(T_{g,j} - \bar{T}_g) + \tau_{\text{between}}\bar{T}_g + \beta^\top X_{g,j} + \alpha_g + \varepsilon_{g,j},$$

absorbs provider fixed effects $\alpha_g$ via Frisch-Waugh-Lovell centering, yet Cinelli & Hazlett (2020) sensitivity bounds $|\text{Bias}(\hat{\tau}_{\text{FE}})| = \widehat{\text{SE}} \sqrt{\frac{R^2_{W \sim U \mid T, X, \mathcal{G}}\, R^2_{T \sim U \mid X, \mathcal{G}}}{1 - R^2_{T \sim U \mid X, \mathcal{G}}}\,\text{df}}$ (Section 5.4) show $\hat{\tau}_{\text{within}} > 0$ persists within providers. **Snapshot fixed effects cannot disentangle post-intake time-at-risk accumulation from unmeasured within-provider clinical severity selection**, invalidating simulated speedup evaluations and motivating evaluation on observed `AdoptionSpeed == 4` outcomes alongside separated schedule-indexed metrics.

## 5. Experimental Evaluation

### 5.1 Datasets, Reproducible Protocol, and Discrimination + Calibration (`Table 1`)

We evaluate on `N = 14,993` rescue profiles (`G = 5,595` `RescuerID` clusters) and `9,912` photo records, targeting observed $Y_{g,j} = \mathbb{I}(\text{AdoptionSpeed}_{g,j} = 4) \in \{0, 1\}$ (`>= 100` days). Schedule-indexed MYR metrics (`1.00 USD = RM 4.45 MYR`; `RM 20` deworming, `RM 35` vaccine, `RM 120–180` spay/neuter, `RM 85–260` injury, `RM 2.50–4.50/d` ration) separate censor-free lower bounds `DAYS_MIN_BOUND_MAP = {0:0, 1:1, 2:8, 3:31, 4:100}` from midpoints `{0:0.5, 1:4, 2:19, 3:60, 4:120}`. Inside `5` outer `GroupKFold` splits (`73%` $\mathcal{G}_{\text{base}}$ / `11%` $\mathcal{G}_{\text{blend}}$ / `16%` $\mathcal{G}_{\text{cal}}$), the ensemble blends `3`-bag HGB (`max_iter=155, leaves=31, min_leaf=30, lr=0.055`, `0.68`), grouped RF (`85` trees, `depth=8, min_leaf=22`, `0.17`), and $L_2$-logistic (`C=0.5`, `0.15`); `CV-CBC` uses $n_{\min} = 25$; `Cluster-LTT` tests $\Lambda = \{0.66, 0.65, \dots, 0.20\}$ ($J = 47$) over `15` stakes $\Theta = \operatorname{linspace}(0.04, 0.60, 15)$ at $\delta = 0.05$, $\bar{c}_{\max} = \text{RM } 220$ (`450` on `M1`). Ungrouped `StratifiedKFold` inflates `100d+` AUC by `+2.35 pp` (`0.77243`) on identical features and `+5.69 pp` (`0.80579`) with rescuer priors. Under `GroupKFold` (Table 1), `CS-DCC + CV-CBC` beats all baselines on QWK ($p \le 0.0025$), ROC-AUC ($p \le 6.8 \times 10^{-5}$), PR-AUC ($p \le 0.0129$), and Brier ($p \le 1.57 \times 10^{-4}$) with `0.00732` ECE (pooled ECE $p \in [0.23, 0.73]$ reflects canceling stratum biases; Table 2a).

**Table 1: Outer 5-Fold GroupKFold(RescuerID) progression with paired cluster-bootstrap p-values.**

| Model (`GroupKFold`) | `5-Class QWK` (`p`) | `100d+ ROC-AUC [95% CI]` (`p`) | `100d+ PR-AUC` (`p`) | `100d+ Brier` (`p`) | `100d+ ECE` (`p`) |
|---|---:|---:|---:|---:|---:|
| `L2 Logistic` | `0.35660` (`<1e-6`) | `0.74575` `[0.731,0.760]` (`1.00e-06`) | `0.53322` (`0.0037`) | `0.16979` (`3.00e-06`) | `0.01555` (`0.2510`) |
| `Grouped RF` | `0.35186` (`<1e-6`) | `0.75074` `[0.737,0.764]` (`1.30e-05`) | `0.53000` (`0.0013`) | `0.16915` (`1.00e-06`) | `0.01620` (`0.2282`) |
| `Bal. LGBM (Raw)` | `0.36601` (`0.0025`) | `0.74926` `[0.737,0.763]` (`1.10e-05`) | `0.53215` (`0.0018`) | `0.19762` (`<1e-6`) | `0.15679` (`<1e-6`) |
| `LightGBM` | `0.36601` (`0.0025`) | `0.75163` `[0.739,0.765]` (`6.80e-05`) | `0.53678` (`0.0129`) | `0.16844` (`1.57e-04`) | `0.00977` (`0.7260`) |
| `Single HGB` | `0.36345` (`5.50e-05`) | `0.74848` `[0.736,0.761]` (`2.00e-06`) | `0.53347` (`0.0021`) | `0.16917` (`<1e-6`) | `0.00887` (`0.5305`) |
| `Disjoint + Platt` | `0.36446` (`3.60e-05`) | `0.74893` `[0.737,0.762]` (`1.00e-06`) | `0.53265` (`2.78e-04`) | `0.16923` (`<1e-6`) | `0.01006` (`0.4446`) |
| **`CS-DCC+CV-CBC`** | **`0.38212`** `[Ref]` | **`0.76919`** `[0.755,0.784]` | **`0.55439`** `[Ref]` | **`0.16411`** `[Ref]` | **`0.00732`** (`0.00743`) |

### 5.2 Disjoint `CV-CBC` Multicalibration and Three-Stratum `CS-DCC` Coverage (`Tables 2a–2b`)

On the identical ensemble (Table 2a), Platt (`0.07004`) and Isotonic (`0.07111`) miscalibrate solo rescuers (`<=3`), while `Unshrunk Subgroup` ($\lambda_h \equiv 1$) attains slightly lower binned ECE on large `rt0` (`0.01676` vs. `0.02146`) but overfits sparse seniors (`0.07490` debiased ECE). `CV-CBC` achieves the best AUC, Brier, `10`-bin ECE (`0.00732`), debiased ECE (`0.00743`), Solo ECE (`0.01165`, `-83.37%` vs. Platt), Senior debiased ECE (`0.01121`, `-85.0%` vs. Unshrunk), and worst `|Bias|` (`0.02644`). In Table 2b, `3`-stratum `CS-DCC` (`M_r >= 92.0`) achieves `90.06%` equal-cluster (vs. `85.00%` i.i.d.) and `90.38%` singleton discrete `90%` coverage (`93.66%` on `N_g >= 20` shelters; width `109.65d` vs. `113.41d` i.i.d.).

**Table 2a: Matched same-backbone calibration ablation on disjoint cluster splits.**

| Calibration | `AUC` | `Brier` | `10-Bin ECE` | `Deb. ECE` | `Sing. ECE` | `Solo ECE` | `Senior Deb.` | `Worst |Bias|` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Raw Uncal.` | `0.74882` | `0.16944` | `0.01820` | `0.01933` | `0.10917` | `0.07199` | `0.03790` | `0.10917` |
| `Disjoint Platt` | `0.74893` | `0.16923` | `0.01006` | `0.01197` | `0.10602` | `0.07004` | `0.06868` | `0.10602` |
| `Disjoint Iso.` | `0.74660` | `0.16992` | `0.01001` | `0.01990` | `0.10573` | `0.07111` | `0.01831` | `0.10487` |
| `Unshrunk Sub.` | `0.76787` | `0.16452` | `0.00781` | `0.01074` | **`0.01676`** | `0.01327` | `0.07490` | `0.02811` |
| **`CV-CBC (Ours)`** | **`0.76919`** | **`0.16411`** | **`0.00732`** | **`0.00743`** | `0.02146` | **`0.01165`** | **`0.01121`** | **`0.02644`** |

**Table 2b: Three-stratum untouched `CS-DCC` empirical coverage (`90.0%` nominal target).**

| Stratum $r$ | Clusters ($N$) | $M_r$ | Discrete Cl./List. | Stay Mid Cl./List. | Censor-Free Min | i.i.d. Stay List. |
|---|---:|---:|---:|---:|---:|---:|
| **`rt0` (`1`)** | `3,783` (`3,783`) | `484.0` | **`90.38%`**/**`90.38%`** | `89.77%`/`89.77%` | **`97.54%`** | `82.79%` |
| `rt1` (`[2,3]`) | `1,126` (`2,570`) | `144.0` | `89.40%`/`89.69%` | `89.36%`/`89.57%` | `95.60%` | `87.59%` |
| `rt2` (`[4,459]`) | `686` (`8,640`) | `92.0` | `89.39%`/`91.76%` | `89.07%`/`91.75%` | `96.47%` | `92.55%` |
| **Pooled** | `5,595` (`14,993`) | `720.0` | **`90.06%`**/**`91.06%`** | **`89.60%`**/**`90.88%`** | **`96.80%`** | `89.23%` (`84.66%`) |

![Figure 1: Disjoint cluster-split results, rescuer-prior leakage ablation, and matched CV-CBC multicalibration comparison.](figures/fig1_leakage_and_calibration.png)

### 5.3 Held-Out `Cluster-LTT` Certificates and Cross-Regime Generality (`Tables 2c–2d`)

Across all `25` outer fold-target evaluations ($q \in [0.42, 0.58]$, $\delta = 0.05$; Table 2c), **`Cluster-LTT` incurs `0 / 5` false-spend violations**, cutting uncertified admitted-pool FSR (`0.6113`) monotonically to `0.1152` ($q=0.42$), abstaining ($\hat{\lambda}=1.01 \to$ escrow) when active calibration counts cannot certify tight $q$. Across informative-size shifts ($\rho \in [0, 0.75]$, Table 2d), Platt singleton ECE degrades to `0.2266` and i.i.d. singleton coverage drops to `80.49%`, while `CV-CBC + CS-DCC + Cluster-LTT` holds `<= 0.0160` ECE, `>= 90.03%` coverage, and `0/5` FSR violations. Under zero-shot transfer from `Selangor+KL` (`12,559` listings, `26.63%` `100d+`) to `12` unseen states (`2,434` listings, `926` unseen rescuers, `35.05%` `100d+`), `CV-CBC` improves OOD AUC (`0.7306 -> 0.7367`), Brier (`0.1995 -> 0.1985`), and ECE (`0.0719 -> 0.0669`), `CS-DCC` lifts OOD singleton coverage `81.45% -> 87.90%`, and `Cluster-LTT` ($q=0.48$, $\hat{\lambda}=0.66$) lifts OOD chronic RM precision from `43.40%` to **`76.46%`** (`+33.06 pp`, OOD FSR `0.2354 <= 0.48`; `74.52%` at $q=0.52$).

**Table 2c: Outer 5-fold held-out `Cluster-LTT` certificate audit ($\delta = 0.05$, $\bar{c}_{\max} = \text{RM } 220$).**

| Target $q$ | Min Prec. | Certified $\hat{\lambda}_{q,\delta}$ (Abst.) | Held-Out FSR | Held-Out RM Prec. | Violations |
|---|---:|---|---:|---:|---:|
| `q=0.42` | `58%` | `[0.66,0.63,1.01,1.01,1.01]` (`3/5`) | `0.1152` | `88.48%` | **`0/5`** |
| **`q=0.45`** | `55%` | `[0.45,0.63,0.66,0.66,1.01]` (`1/5`) | `0.2600` | **`74.00%`** | **`0/5`** |
| `q=0.48` | `52%` | `[0.39,0.46,0.62,0.62,0.43]` (`0/5`) | `0.3789` | `62.11%` | **`0/5`** |
| `q=0.52` | `48%` | `[0.36,0.42,0.35,0.55,0.37]` (`0/5`) | `0.4378` | `56.22%` | **`0/5`** |
| `q=0.58` | `42%` | `[0.26,0.32,0.23,0.34,0.28]` (`0/5`) | `0.5103` | `48.97%` | **`0/5`** |
| `q=1.00`(Unc) | `0%` | `[0.00,0.00,0.00,0.00,0.00]` (`0/5`) | `0.6113` | `38.87%` | `—` |

**Table 2d: Semi-synthetic informative-size stress test ($\rho \in [0, 0.75]$) across 5 outer folds.**

| Coupling | Sing./Shelter Rate | Platt->`CV-CBC` ECE | i.i.d.->`CS-DCC` Cov. | Uncert.->`LTT(0.45)` FSR |
|---|---:|---:|---:|---:|
| `rho=0.00` | `32.01%`/`26.60%` | `0.0183`->**`0.0160`** | `90.59%`->**`90.22%`** | `0.6731`->**`0.0000`** (**`0/5`**) |
| `rho=0.25` | `41.03%`/`21.33%` | `0.0872`->**`0.0043`** | `87.89%`->**`90.03%`** | `0.6120`->**`0.1417`** (**`0/5`**) |
| `rho=0.50` | `48.43%`/`17.27%` | `0.1592`->**`0.0090`** | `84.59%`->**`90.48%`** | `0.5632`->**`0.2949`** (**`0/5`**) |
| `rho=0.75` | `54.48%`/`13.19%` | `0.2266`->**`0.0116`** | `80.49%`->**`90.22%`** | `0.5235`->**`0.3608`** (**`0/5`**) |

### 5.4 Cross-Sectional Non-Identifiability Audit and Optical Diagnostics (`Table 3`)

In Table 3, `RescuerID` fixed effects halve raw sterilization differences (`+22.66d` to `+10.17d`), yet all within-provider FE coefficients stay positive—including `PhotoAmt >= 5` (`+3.00d` vs. `-9.83d` pooled AIPW)—confirming inseparable exposure accumulation and clinical severity selection. On `9,912` photos, HGB over `192×192` pixel metrics + `12` flags lowers 5-fold RMSE from `20.5919` to `20.2340` (`MAE = 15.1120`, Spearman $r = 0.1662$, $R^2 = 0.03437$), separating clean (`75.78`), blurred (`42.39`), and dark (`31.70`) uploads for defect coaching.

**Table 3: Cross-sectional non-identifiability decomposition and Cinelli-Hazlett sensitivity bounds.**

| Attribute | Clusters ($N$) | Naive $\Delta$ | Adult AIPW `[95% CI]` | Within FE `[95% CI]` | $t$ | Part. $R^2$ | $RV_{q=1}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Deworming` | `124` (`773`) | `+5.71` | `-3.95` `[-9.22,+1.50]` | `+5.13` `[-2.96,+13.22]` | `1.24` | `0.239%` | `4.78%` |
| `Vaccination` | `157` (`1,089`) | `+11.96` | `-1.24` `[-6.70,+3.27]` | `+6.12` `[+0.30,+11.93]` | `2.06` | `0.456%` | `6.54%` |
| `Sterilization` | `219` (`1,439`) | `+22.66` | `+7.34` `[+3.29,+11.11]` | `+10.17` `[+4.54,+15.80]` | `3.54` | `1.020%` | `9.65%` |
| `PhotoAmt>=5` | `339` (`3,303`) | `-10.87` | `-9.83` `[-13.24,-6.24]` | `+3.00` `[-1.70,+7.70]` | `1.25` | `0.053%` | `2.27%` |

![Figure 2: Cross-sectional non-identifiability decomposition and Cinelli-Hazlett sensitivity bounds.](figures/fig2_counterfactual_days_saved.png)

### 5.5 Complete `18`-Cell (`3 × 6`) Factorial, `9`-Row Ablation, and `2D` Pareto Frontier (`Tables 4a–4b`)

Across `50` disjoint `RescuerID` cohorts (`~299.9` listings; `RM 10,000` / `USD 2,247.19`, $\bar{c}_{\max} = \text{RM } 220$), Tables 4a–4b separate **observed binary outcomes** (`Obs. RM Prec.`, `Obs. 100d+ (Anim. Prec.)`, `100d+ Resc.`, `Escrow RM`) from **modeled schedule metrics** (`Modeled RM`, `Modeled Welfare`). Uncertified exposure-capped submodular (`S4`, $q=1.00$) yields `49.74%` RM precision (`48.11%` animal precision). **`Cluster-LTT` (`S6`, $q=0.45$) lifts observed Chronic RM Precision by `+13.58 pp` to `63.32%` ($p = 6.43 \times 10^{-8}$)** on `M2` and **`+18.78 pp` (`45.63% -> 64.41%`, $p = 5.41 \times 10^{-9}$)** on `M3`, deploying `RM 2,344.6` (`M2`) and preserving `RM 7,655.4` in Emergency Vet Escrow. Along the `6`-point Pareto curve (`Figure 3B`), $q=0.48$ funds `28.24` chronic pets at `59.08%` precision ($p = 3.26 \times 10^{-9}$ vs. `S4`) and $q=0.52$ funds **`38.42` chronic pets (`+430.7%` vs. Popularity `7.24`)** at `54.18%` precision ($p = 1.78 \times 10^{-7}$), whereas `Stay-UCB` (`S5b`) drops precision to `48.28%` RM / `43.44%` animal ($p = 8.01 \times 10^{-10}$). Lazy-heap evaluation gives a `131.75x` speedup on `S4` (`1,176.2` vs. `154,966.0`).

**Table 4a: Complete 18-cell (3x6) factorial separating observed binary metrics from modeled schedule metrics (`RM`).**

| Cell | Obs. RM Prec. | Obs. `100d+` (Anim.) | Resc. | Escrow | Modeled RM | Welfare | $p_{\text{RM}}/p_{\text{anim}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M1×A1 Rand` | `30.95%` | `7.78` (`30.33%`) | `6.82` | `37.3` | `4,822.2` | `2,097.6` | `2.62e-09`/`1.26e-09` |
| `M1×A2 Pop` | `15.74%` | `3.24` (`13.59%`) | `2.86` | `49.3` | `3,629.5` | `1,482.9` | `1.11e-09`/`1.11e-09` |
| `M1×A3 GBDT` | `62.72%` | `14.84` (`62.12%`) | `11.36` | `43.5` | `7,519.8` | `2,968.1` | `0.8109`/`0.8859` |
| `M1×A4 Mod` | `66.90%` | `16.62` (`64.41%`) | `14.52` | `49.5` | `7,703.8` | `3,372.2` | `0.1543`/`0.0858` |
| `M1×A4b 1Cap` | `66.90%` | `16.62` (`64.41%`) | `14.52` | `49.5` | `7,703.8` | `3,372.2` | `0.1543`/`0.0858` |
| **`M1×A5 LTT`** | **`64.35%`** | **`9.86`** (`62.54%`) | `9.44` | `6,195.9` | `2,849.8` | `1,738.4` | **Ref(M1)** |
| `M2×A1 Rand` | `26.68%` | `34.02` (`26.87%`) | `24.78` | `7.5` | `4,683.0` | `2,951.2` | `3.55e-15`/`3.55e-15` |
| `M2×A2 Pop` | `13.68%` | `7.24` (`14.17%`) | `6.06` | `6.2` | `3,525.3` | `1,882.9` | `3.55e-15`/`3.55e-15` |
| `M2×A3 GBDT` | `52.45%` | `35.26` (`52.75%`) | `24.78` | `5.4` | `7,016.6` | `3,943.2` | `6.51e-05`/`8.87e-06` |
| `M2×A4 Mod` | `56.64%` | `37.36` (`55.87%`) | `29.12` | `5.1` | `7,177.8` | `4,338.6` | `0.0137`/`0.0011` |
| `M2×A4b 1Cap` | `50.89%` | `50.08` (`51.02%`) | `36.36` | `7.0` | `6,812.7` | `4,424.2` | `1.86e-06`/`2.02e-07` |
| **`M2×A5 LTT`** | **`63.32%`** | **`14.18`** (`63.36%`) | `12.88` | `7,655.4` | `1,795.8` | `1,322.4` | **Ref(M2)** |
| `M3×A1 Rand` | `26.56%` | `42.56` (`27.21%`) | `29.90` | `6.3` | `6,362.6` | `3,769.0` | `3.55e-15`/`3.55e-15` |
| `M3×A2 Pop` | `14.46%` | `9.46` (`14.88%`) | `7.82` | `5.6` | `4,590.7` | `2,384.7` | `3.55e-15`/`3.55e-15` |
| `M3×A3 GBDT` | `45.03%` | `47.54` (`43.23%`) | `31.74` | `4.7` | `9,894.5` | `5,343.8` | `1.54e-11`/`5.45e-13` |
| `M3×A4 Mod` | `50.88%` | `49.76` (`48.44%`) | `37.12` | `6.1` | `9,887.0` | `5,824.8` | `1.40e-07`/`1.15e-10` |
| `M3×A4b 1Cap` | `42.83%` | `61.76` (`43.91%`) | `43.30` | `5.7` | `10,016.4` | `6,060.7` | `6.62e-12`/`2.43e-13` |
| **`M3×A5 LTT`** | **`64.41%`** | **`14.14`** (`63.33%`) | `12.88` | `7,510.9` | `2,523.4` | `1,691.4` | **Ref(M3)** |

**Table 4b: Stepwise component ablation and 6-point `Cluster-LTT` Pareto frontier on `M2` (`RM 10,000`, $\bar{c}_{\max} = 220$).**

| `M2` Variant / $q$ | Obs. RM Prec. | Obs. `100d+` (Anim.) | Resc. | Escrow | Modeled RM | Welfare | $p_{\text{RM}}$ vs. `0.45` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S1: Uncal. GBDT` | `52.45%` | `35.26` (`52.75%`) | `24.78` | `5.4` | `7,016.6` | `3,943.2` | `6.51e-05` |
| `S2: + CV-CBC Mod.` | `56.64%` | `37.36` (`55.87%`) | `29.12` | `5.1` | `7,177.8` | `4,338.6` | `0.0137` |
| `S3: + 1-Tranche Cap` | `50.89%` | `50.08` (`51.02%`) | `36.36` | `7.0` | `6,812.7` | `4,424.2` | `1.86e-06` |
| `S4: + Concave (q=1.00)` | `49.74%` | `49.06` (`48.11%`) | `41.70` | `396.5` | `6,314.8` | `4,665.8` | `6.43e-08` |
| `S5a: + Epistemic-UCB` | `49.53%` | `49.82` (`47.37%`) | `42.52` | `397.3` | `6,311.6` | `4,690.6` | `4.60e-08` |
| `S5b: + Stay-UCB` | `48.28%` | `60.14` (`43.44%`) | `46.36` | `5.2` | `6,545.1` | `4,780.5` | `8.01e-10` |
| `S6: LTT (q=0.58)` | `50.25%` | `47.62` (`49.52%`) | `40.20` | `531.1` | `6,294.0` | `4,619.1` | `0.1071`(S4) |
| `S6: LTT (q=0.52)` | `54.18%` | `38.42` (`54.42%`) | `32.40` | `2,439.2` | `5,249.3` | `3,793.7` | `2.48e-06` |
| `S6: LTT (q=0.48)` | `59.08%` | `28.24` (`59.21%`) | `24.52` | `4,965.7` | `3,677.8` | `2,678.7` | `0.0029` |
| **`S6: LTT (q=0.45, Ours)`** | **`63.32%`** | **`14.18`** (`63.36%`) | `12.88` | `7,655.4` | `1,795.8` | `1,322.4` | **Ref(0.45)** |
| `S6: LTT (q=0.42)` | `70.69%` | `4.98` (`69.42%`) | `4.62` | `9,250.4` | `595.0` | `438.4` | `3.43e-07`(S4) |

![Figure 3: Complete 18-cell chronic Ringgit precision comparison and 2D precision-breadth Pareto frontier including S5b Stay-UCB.](figures/fig3_allocation_simulation.png)

### 5.6 Out-of-Distribution (`LOAO`), One-Class, and Adaptive Fraud Evaluation (`Table 5`)

We audit natural `train.csv` outliers and `2,040` (`11.98%`) synthetic listings across `5` disjoint families (`F1` zero-fee injury `30%/612`, `F2` bot spam `20%/408`, `F3` fee inflation `25%/510`, `F4` bio-contradiction `10%/204`, `F5` zero-evidence `15%/306`). Blending genuine-only empirical tail scoring with monotone HGB (`w_oc = 0.35`, Table 5) captures `75.68%` of `37` real `Fee >= RM 400` and `44.44%` of `27` zero-photo `Fee >= RM 100` rows in the top `2%` tail (`0.00%` vet-recovery FPR), achieves `0.99818` ROC-AUC / `0.98690` PR-AUC (`92.58%` `RM 0` recall at `1.534%` FPR), raises `5`-family `LOAO` recall from `62.83%` (`Supervised HGB`) to **`73.56%`**, and retains `38.06%` vs. `23.30%` under white-box evasion ($\epsilon_3$).

**Table 5: Fraud generalization across GroupKFold, 5-family LOAO zero-shot splits, and white-box adaptive evasion.**

| Detector | `PR-AUC` | Recall (`<2%` FPR) | `LOAO` (`1.5%`) | $\epsilon_1$ | $\epsilon_2$ | $\epsilon_3$ |
|---|---:|---:|---:|---:|---:|---:|
| `IsolationForest` | `0.81925` | `53.73%` (`1.50%`) | `—` | `—` | `—` | `—` |
| `One-Class Tail` | `0.83647` | `63.33%` (`1.51%`) | `66.21%` | `45.44%` | `38.18%` | `23.30%` |
| `Supervised HGB` | `0.98886` | `95.05%` (`1.50%`) | `62.83%` | `—` | `—` | `—` |
| **`Hybrid (Ours)`** | **`0.98690`** | **`96.08%` (`1.53%`)** | **`73.56%`** | **`52.42%`** | **`52.31%`** | **`38.06%`** |

## 6. Client-Side Runtime Benchmarks and Calculator-Exact Cloud Economics

The `426.76 KB` JSON bundle (`20.45 KB` Web Component) achieves **`max_abs_diff = 0.0` (`< 10^{-6}`)** across `220` profiles plus `N = 260` cohort allocation (`18,822` fields; `0.0988 ms` Node tabular mean; `16.56 ms` certified `q=0.45` and `16.94 ms` full `|E|=744` `p50`). Table 6 reports Chromium (`v148.0.7778.96`) CDP latency (`N = 250` single-listing; `N = 50` browser `260`-listing cohort runs, `1,497` vs. `223,839` evals = **`149.5x` speedup**). For monthly views $V(U) = 4.5\,U$ (`4,500` views / `1k` MAU; `1 USD = RM 4.45 MYR`): (1) **Client-Native Edge (`USD 0.00 / RM 0.00`):** `98.5%` static browser CPU + `~1.5%` free-tier edge webhooks/PoW (`<0.1 ms`); (2) **Flash VLM (`USD 5.00 + 0.0003 × V`):** **`USD 6.35` (`RM 28.26`)** / `1k` MAU and **`USD 35.00` (`RM 155.75`)** per `100k` zero-donor views (`USD 140.00` at `100k` MAU); (3) **3-Agent Chain (`USD 25.00 + 0.0120 × V`):** **`USD 79.00` (`RM 351.55`)** / `1k` MAU (net **`-RM 132.34`** conservative; **`USD 1,225.00` / `RM 5,451.25`** per `100k` zero-donor views). On `RM 16` shares, Stripe takes `9.25%` and unbatched FPX `6.25%`, vs. **`1.25%` batched `RM 80` Circle FPX** and **`0.00%` DuitNow QR** (Table 7).

**Table 6: Chromium browser latency (ms) and V8 heap across Desktop, 4x-throttled Mobile, and N=260 cohort allocation.**

| Runtime (`N=250` / `50` Cohort) | Tabular `p50/p95/p99` | `192×192` Vis `p50/p95` | End-to-End `p50/p95/p99` | `N=260` `LTT`/`Full p50` | `SHA-256` PoW `p50/p95` | Heap |
|---|---:|---:|---:|---:|---:|---:|
| **Desktop (`1440×900`, `1x`)** | **`0.2`**/`1.0`/`2.2 ms` | `1.7`/`3.5 ms` | **`2.7 ms`** / `5.4` / `6.6` | `29.8` / **`29.6 ms`** | `3.2`/`20.1 ms` | `3.92 MB` |
| **Mobile (`390×844`, `4x` CPU)** | **`3.4`**/`11.8`/`15.7 ms` | `24.6`/`37.4 ms` | **`39.8 ms`** / `62.8` / `68.5` | `684.4` / **`656.7 ms`** | `30.9`/`175.6 ms` | `7.58 MB` |

**Table 7: Monthly unit economics per 1,000 MAU (`V = 4,500` views) across cloud equations and Malaysian rails.**

| Scenario / `1k` MAU | Gross (`RM`/`USD`) | DuitNow (`0%`) | Client FPX | Client Card | Flash+FPX | 3-Agent+Card |
|---|---:|---:|---:|---:|---:|---:|
| **Conservative** (`0.75%`) | `RM 236.26` (`$53.09`) | **`RM 236.26`** `[94.4,408.4]` | `RM 226.30` | `RM 219.21` | `RM 198.04` | **`RM -132.34`** |
| **Base** (`1.80%`, `RM 300`) | `RM 748.82` (`$168.28`) | **`RM 748.82`** `[433.1,1111.5]` | `RM 724.73` | `RM 707.54` | `RM 696.47` | `RM 355.99` |
| **Optimistic** (`3.50%`, `RM 750`) | `RM 1454.24` (`$326.80`) | **`RM 1454.24`** `[1012.7,1932.0]` | `RM 1407.26` | `RM 1373.88` | `RM 1379.00` | `RM 1022.33` |

![Figure 4: Leave-One-Attack-Out and white-box adaptive evasion curves alongside calculator-exact cloud VLM break-even economics.](figures/fig4_anomaly_and_economics.png)

## 7. Scope Conditions, Deployment Architecture, and Limitations

1. **Admitted-Pool Certification vs. Finite-Budget Reweighting:** **Theorem 2** certifies $\operatorname{FSR}_{\text{adm}}(\hat{\lambda}_{q,\delta}) \le q$ on $E_{\text{adm}}$, while finite-budget submodular selection reweights admitted tranches (realized cohort FSR `0.3668 <= 0.45` at $q=0.45$, `0.4092 <= 0.48` at $q=0.48$). Tight $q=0.42$ (`3/5` folds) or $q=0.45$ (`1/5` fold) triggers abstention ($\hat{\lambda}=1.01 \to$ escrow) when active calibration counts are small; broader reach uses $q \in [0.48, 0.52]$.
2. **Snapshot Non-Identifiability:** Separating post-intake exposure accumulation from clinical severity selection (Section 5.4) requires a prospective cluster-randomized encouragement trial with timestamped clinic redemptions.
3. **Visual Ceiling and Adaptive Fraud:** Omitting neural vision weights keeps the bundle at `426.76 KB` (`3.4 ms` tabular / `39.8 ms` Canvas+ML `p50` on `4x`-mobile), yielding modest click-variance fit ($R^2 = 0.03437$, Spearman $r = 0.1662$) restricted to physical defect flags. White-box evasion ($\epsilon_3$) lowers statistical recall to `38.06%`, motivating mandatory **verified shelter or panel clinic voucher escrow (`92%`)**, with live bank rails in sandbox mode pending charity onboarding.

## 8. Mathematical Proofs of Theorems 1–2 and Propositions 3–4

### 8.1 Proof of Theorem 1 (Three-Stratum `CS-DCC` Finite-Sample Coverage)

**Proof of Theorem 1.** Condition on $\mathcal{G}_{\text{fit}} = \mathcal{G}_{\text{base}} \sqcup \mathcal{G}_{\text{blend}}$ fixing $R$. In stratum $r \in \{\text{rt0}, \text{rt1}, \text{rt2}\}$ ($1 \le a_r \le N_g \le b_r$), $\mathcal{C}_1, \dots, \mathcal{C}_{M_r} \in \mathcal{G}_{\text{cal}, r}$ and $\mathcal{C}_{M_r+1} = \mathcal{C}_{\text{new}}$ are exchangeable given $\mathcal{G}_{\text{fit}}$. *(a)* Drawing independent $J_g \mid \mathcal{C}_g \sim \operatorname{Uniform}(\{1, \dots, N_g\})$ preserves exchangeability of $(\tilde{R}_1, \dots, \tilde{R}_{M_r+1})$ where $\tilde{R}_g = R_{g, J_g}$ (Dunn et al., 2022, Theorem 1). Let $k_r = \lceil(M_r + 1)(1 - \alpha)\rceil$; if $k_r > M_r$, $\hat{q}_{r, 1-\alpha} = +\infty$ gives coverage $1$. For $k_r \le M_r$, let $\tilde{R}'_{(k_r)}$ be the $k_r$-th order statistic of $\{\tilde{R}_1, \dots, \tilde{R}_{M_r+1}\}$; $\tilde{R}_{M_r+1} \le \tilde{R}_{(k_r)} \iff \tilde{R}_{M_r+1} \le \tilde{R}'_{(k_r)}$ (Lei et al., 2018, Lemma 1), so exchangeability yields $\mathbb{P}(\tilde{R}_{M_r+1} \le \hat{q}_{r, 1-\alpha} \mid \mathcal{G}_{\text{fit}}) \ge \frac{k_r}{M_r + 1} \ge 1 - \alpha$, and averaging over $J_{\text{new}}$ gives $\mathbb{E}[L_{\text{new}}(\hat{q}_{r, 1-\alpha})] = \mathbb{P}(\tilde{R}_{M_r+1} > \hat{q}_{r, 1-\alpha}) \le \alpha$. *(b)* On `rt0`, $a_0 = b_0 = 1 \implies N_g \equiv 1, J_g \equiv 1$, giving $\mathbb{P}(R_{\text{new}, 1} \le \hat{q}_{0, 1-\alpha}) \ge 1 - \alpha$. *(c)* Since $a_r \le N_{\text{new}} \le b_r$ and $L_{\text{new}} \ge 0$, $N_{\text{new}} L_{\text{new}}(\hat{q}_{r, 1-\alpha}) \le b_r L_{\text{new}}(\hat{q}_{r, 1-\alpha})$ and $\mathbb{E}[N_{\text{new}}] \ge a_r$, yielding $\frac{\mathbb{E}[N_{\text{new}} L_{\text{new}}(\hat{q}_{r, 1-\alpha})]}{\mathbb{E}[N_{\text{new}}]} \le \frac{b_r}{\mathbb{E}[N_{\text{new}}]}\alpha \le \frac{b_r}{a_r}\alpha$. $\square$

### 8.2 Proof of Theorem 2 (Exposure-Bounded `Cluster-LTT` False-Spend Certification)

**Proof of Theorem 2.** Condition on $\mathcal{G}_{\text{fit}}$ fixing $\tilde{p}_{100}$ and $c(X_{g,i})$, with $\mathcal{C}_1, \dots, \mathcal{C}_M \sim_{\text{i.i.d.}} \mathcal{P}_{\text{cl}}$ in $\mathcal{G}_{\text{cal}}$. *(a)* Fix $j$ ($\lambda = \lambda_j$). By the capped rule, $0 \le W_g(\lambda) \le D_g(\lambda) \le \bar{c}_{\max}$ point-wise for every $N_g \ge 1$, so $-q\bar{c}_{\max} \le W_g(\lambda) - q D_g(\lambda) \le (1 - q)\bar{c}_{\max}$, giving $U_g(\lambda) \in [-q, 1 - q]$, $\xi_g(\lambda) = -U_g(\lambda)/(1 - q) \in [-1, \frac{q}{1 - q}]$, and $1 + \theta_m \xi_g(\lambda) \ge 1 - \theta_m > 0$ for all $\theta_m \in \Theta \subset (0, 1)$. Under $H_{0,j}: \operatorname{FSR}_{\text{adm}}(\lambda) > q$, $\mathbb{E}[D_g(\lambda) \mid \mathcal{G}_{\text{fit}}] > 0$ ($\pi_+ := \mathbb{P}(D_g(\lambda) > 0 \mid \mathcal{G}_{\text{fit}}) > 0$) and $\mathbb{E}[U_g(\lambda) \mid \mathcal{G}_{\text{fit}}] > 0$. Since $D_g(\lambda) = 0 \implies U_g(\lambda) = 0$, $\mathbb{E}[U_g(\lambda) \mid \mathcal{G}_{\text{fit}}] = \pi_+\,\mathbb{E}[U_g(\lambda) \mid \mathcal{G}_{\text{fit}}, D_g(\lambda) > 0] > 0$, so $\mu_\xi := \mathbb{E}[\xi_g(\lambda) \mid \mathcal{G}_{\text{fit}}, D_g(\lambda) > 0] < 0$. Because $(\tilde{p}_{100}(X_{g,i}), -i)$ and $D_g(\lambda)$ depend only on $\{X_{g,i}\}$ and $\mathcal{G}_{\text{fit}}$ (**zero $\{Y_{g,i}\}$ dependence**), conditioning on $\mathcal{G}_{\text{cal}}^+(\lambda) = \{g \in \mathcal{G}_{\text{cal}} : D_g(\lambda) > 0\}$ preserves mutual independence of $\{\xi_g(\lambda)\}_{g \in \mathcal{G}_{\text{cal}}^+(\lambda)}$. If $\mathcal{G}_{\text{cal}}^+(\lambda) = \emptyset$, $p_j = 1 > \delta$. For any non-empty $\mathcal{G}_{\text{cal}}^+(\lambda) = A \ne \emptyset$, $\min(e^{60}, z) \le z$ gives

$$\mathbb{E}\!\left[E_j \;\middle|\; \mathcal{G}_{\text{fit}},\, \mathcal{G}_{\text{cal}}^+(\lambda) = A\right] \le \frac{1}{K}\sum_{m=1}^{K} \prod_{g \in A} \mathbb{E}\!\left[1 + \theta_m \xi_g(\lambda) \;\middle|\; \mathcal{G}_{\text{fit}},\, D_g(\lambda) > 0\right] = \frac{1}{K}\sum_{m=1}^{K} (1 + \theta_m \mu_\xi)^{|A|} < 1,$$

(and under proportional stratum-stratified $\mathcal{G}_{\text{cal}}$, concavity of $u \mapsto \log(1 + \theta_m u)$ likewise gives $\prod_r (1 + \theta_m \mu_{\xi,r})^{|A_r|} \le (1 + \theta_m \mu_\xi)^{|A|} < 1$). Since $1/\delta > 1$, $\{p_j \le \delta\} = \{\mathcal{G}_{\text{cal}}^+(\lambda) \ne \emptyset\} \cap \{E_j \ge 1/\delta\}$, so conditional Markov's inequality yields $\mathbb{P}(p_j \le \delta \mid \mathcal{G}_{\text{fit}}) \le \delta$.

*(b)* Let $\mathcal{I}_0 = \{j \in \{1, \dots, J\} : \operatorname{FSR}_{\text{adm}}(\lambda_j) > q\}$ (deterministic given $\mathcal{G}_{\text{fit}}$, possibly non-contiguous). If $\hat{j} = 0$, $\hat{\lambda}_{q,\delta} = 1.01 \implies D_g(1.01) \equiv 0 \implies \operatorname{FSR}_{\text{adm}}(1.01) = 0 \le q$. If $\mathcal{I}_0 = \emptyset$, violation probability is $0$. If $\mathcal{I}_0 \ne \emptyset$, let $j^* = \min \mathcal{I}_0$ be the first unsafe index. Any realization with $\operatorname{FSR}_{\text{adm}}(\hat{\lambda}_{q,\delta}) > q$ has $\hat{j} \in \mathcal{I}_0 \implies \hat{j} \ge j^* \implies p_{j^*} \le \delta$ by the stopping rule $\max_{1 \le \ell \le \hat{j}} p_\ell \le \delta$. Applying *(a)* at $j^*$ gives $\mathbb{P}(\operatorname{FSR}_{\text{adm}}(\hat{\lambda}_{q,\delta}) > q \mid \mathcal{G}_{\text{fit}}) \le \mathbb{P}(\hat{j} \ge j^* \mid \mathcal{G}_{\text{fit}}) \le \mathbb{P}(p_{j^*} \le \delta \mid \mathcal{G}_{\text{fit}}) \le \delta$; tower expectation yields $\mathbb{P}(\operatorname{FSR}_{\text{adm}}(\hat{\lambda}_{q,\delta}) \le q) \ge 1 - \delta$. $\square$

### 8.3 Proof of Proposition 3 (`CV-CBC` Quadratic Identity and Cluster-Bounded Regret)

**Proof of Proposition 3.** Conditional on $\mathcal{G}_{\text{base}}$ on cell $h = (r, a, s)$, expanding $\tilde{p}_h(X_{g,j}; \lambda) - Y_{g,j} = E_{g,j} + \lambda \Delta_{g,j}$ and summing squares over $j \in \mathcal{I}_{g,h}$ yields $S_{g,h}(\lambda) = S_{g,h}(0) + 2\lambda C_{g,h} + \lambda^2 Q_{g,h}$, proving *(a)*. For *(b)*, on $\mathcal{G}_{\text{blend}, h}$ ($M_h$ independent clusters), $\hat{S}_h(\lambda) = \frac{1}{M_h}\sum_{g \in \mathcal{G}_{\text{blend}, h}} S_{g,h}(\lambda) \in [0, b_r]$ is $2b_r$-Lipschitz. Hoeffding's inequality across grid $\{0, 1/K, \dots, 1\}$ ($K = \lceil\sqrt{M_h}\rceil$, $\le 2K$ points) plus Lipschitz interpolation gives $\sup_{\lambda \in [0,1]} |\hat{S}_h(\lambda) - \bar{N}_h \mathcal{B}_h^{\text{obs}}(\lambda)| \le b_r \sqrt{\frac{\log(4\lceil\sqrt{M_h}\rceil / \delta)}{2 M_h}} + \frac{2b_r}{\lceil\sqrt{M_h}\rceil}$ w.p. $\ge 1 - \delta$; ERM regret $2\sup_\lambda |\cdot| / \bar{N}_h$ proves *(b)*. $\square$

### 8.4 Proof of Proposition 4 (Nested Submodularity and Exact Lazy-Heap Equivalence)

**Proof of Proposition 4.** *(a)* $h_u(\emptyset) = F(\emptyset) = 0$. Composing strictly increasing concave $\phi_p(t) = w_u \tau_p \log(1 + t/\tau_p)$ with modular $\sum_{e \in S \cap E_u} v(e) \ge 0$, summing to $H_g(S) = \sum_{u \in V_g} h_u(S)$, composing strictly increasing concave $\phi_r(t) = \tau_r \log(1 + t/\tau_r)$ with monotone submodular $H_g$, and adding modular $\epsilon_{\text{tb}}\sum_{e \in S} c(e)^2$ preserves strict monotone submodularity. *(b)* For $\bar{c}_{\max} \ge B$, $F(S^*) - F(S_i) \le B \Delta_{e_{i+1}} F(S_i)/c(e_{i+1})$ yields $F(S_{\text{mg}}) \ge (1 - e^{-(1-\kappa)})F(S^*)$ (Khuller et al., 1999); for $\bar{c}_{\max} < B$, subsets remain feasible and disjoint $\{E_g\}$ places each item in at most two knapsacks. *(c)* By submodularity, cached densities upper-bound true densities ($\Delta_e F(S_t)/c(e) \le \Delta_e F(S_{t-1})/c(e)$), and items violating $c(e) > B_{\text{rem}}$ or $C_g(S_t) + c(e) > \bar{c}_{\max}$ remain infeasible for all $S_{t'} \supseteq S_t$, so lazy max-heap selects the exact same $(\Delta_e F(S_t)/c(e), c(e), -e)$ maximizer in $|E_{\text{adm}}| + K_{\text{re}}$ evaluations and $O((|E_{\text{adm}}| + K_{\text{re}})\log|E_{\text{adm}}|)$ heap ops. $\square$

## References

- Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., & Schuster, T. (2024). Conformal risk control. *International Conference on Learning Representations (ICLR)*.
- Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2023). Conformal prediction beyond exchangeability. *The Annals of Statistics*, 51(2), 816–845.
- Bates, S., Angelopoulos, A., Lei, L., Malik, J., & Jordan, M. (2021). Distribution-free, risk-controlling prediction sets. *Journal of the ACM*, 68(6), 1–34.
- Bentkus, V. (2004). On Hoeffding's inequalities. *The Annals of Probability*, 32(2), 1650–1673.
- Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*, 21(1), C1–C68.
- Cinelli, C., & Hazlett, C. (2020). Making sense of sensitivity: Extending omitted variable bias. *Journal of the Royal Statistical Society: Series B*, 82(1), 39–67.
- Dunn, R., Wasserman, L., & Ramdas, A. (2022). Distribution-free prediction sets for two-layer hierarchical models. *Journal of the American Statistical Association*, 118(544), 2491–2502.
- Dwork, C., & Naor, M. (1992). Pricing via processing or combatting junk mail. *Advances in Cryptology (CRYPTO)*, LNCS 740, 139–147.
- Efron, B., & Morris, C. (1973). Stein's estimation rule and its competitors—an empirical Bayes approach. *Journal of the American Statistical Association*, 68(341), 117–130.
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics*, 29(5), 1189–1232.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *Proceedings of ICML*, PMLR 70, 1321–1330.
- Hébert-Johnson, U., Kim, M. P., Reingold, O., & Rothblum, G. N. (2018). Multicalibration: Calibration for the (computationally-identifiable) masses. *Proceedings of ICML*, PMLR 80, 1939–1948.
- Jin, Y., Yang, Z., & Wang, Z. (2021). Is pessimism provably efficient for offline RL? *Proceedings of ICML*, PMLR 139, 5084–5096.
- Khuller, S., Moss, A., & Naor, J. S. (1999). The budgeted maximum coverage problem. *Information Processing Letters*, 70(1), 39–45.
- Kim, M. P., Ghorbani, A., & Zou, J. (2019). Multiaccuracy: Black-box post-processing for fairness in classification. *Proceedings of AAAI/ACM AIES*, 247–254.
- Krause, A., & Golovin, D. (2014). Submodular function maximization. In *Tractability: Practical Approaches to Hard Problems* (pp. 71–104). Cambridge University Press.
- Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). Distribution-free predictive inference for regression. *Journal of the American Statistical Association*, 113(523), 1094–1111.
- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. *Proceedings of IEEE ICDM*, 413–422.
- Minoux, M. (1978). Accelerated greedy algorithms for maximizing submodular set functions. *Optimization Techniques*, LNCS 7, 234–243.
- Morris, C. N. (1983). Parametric empirical Bayes inference: Theory and applications. *Journal of the American Statistical Association*, 78(381), 47–55.
- Mundlak, Y. (1978). On the pooling of time series and cross section data. *Econometrica*, 46(1), 69–85.
- Nemhauser, G. L., Wolsey, L. A., & Fisher, M. L. (1978). An analysis of approximations for maximizing submodular set functions—I. *Mathematical Programming*, 14(1), 265–294.
- Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. *Proceedings of ICML*, 625–632.
- Pearl, J. (2009). *Causality: Models, Reasoning, and Inference* (2nd ed.). Cambridge University Press.
- Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. *Advances in Large Margin Classifiers*, 61–74.
- Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929.
- Robins, J. M., Rotnitzky, A., & Zhao, L. P. (1994). Estimation of regression coefficients when some regressors are not always observed. *Journal of the American Statistical Association*, 89(427), 846–866.
- Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized quantile regression. *Advances in NeurIPS*, 32, 3543–3553.
- Rosenbaum, P. R. (2002). *Observational Studies* (2nd ed.). Springer.
- Sviridenko, M. (2004). A note on maximizing a submodular set function subject to a knapsack constraint. *Operations Research Letters*, 32(1), 41–43.
- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
- Waudby-Smith, I., & Ramdas, A. (2024). Estimating means of bounded random variables by betting. *Journal of the Royal Statistical Society: Series B*, 86(1), 1–27.
- Zadrozny, B., & Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. *Proceedings of ACM SIGKDD*, 694–699.
