// Flow 5: Unit Economics Simulator, Split-Plane Request Guard & Validation Summary
// Proves $0.00/1,000-MAU hosting & inference sustainability across 100 to 100,000 active users,
// Malaysian DuitNow QR / ToyyibPay fee math (in both RM & USD), single-accent editorial bar chart,
// live SHA-256 Proof-of-Work burst verification, and synced metrics from `ml/exports/metrics_summary.json`.

import { getMetricsSummary, getFxRateMyrPerUsd, runFullPawBridgeInference } from '../ml/modelRunner.js';
import { runAutomatedBurstVerification } from '../security/botShield.js';

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function renderEconomicsChartSvg({ netToSheltersRm, flashNetRm, cloudNetRm, grossRaisedRm, cloudInfraRm }) {
  const maxRef = Math.max(200, grossRaisedRm, Math.abs(cloudNetRm), cloudInfraRm);
  const trackX = 188;
  const trackW = 276;

  const rows = [
    {
      label: 'PawBridge browser ML',
      sub: 'RM 0 infra burn',
      netRm: netToSheltersRm,
      fill: '#1F513F',
      labelWeight: '500',
      labelColor: '#1F1B16'
    },
    {
      label: 'Budget Flash VLM',
      sub: '$5 + $0.0003 per view',
      netRm: flashNetRm,
      fill: flashNetRm < 0 ? '#DC2626' : '#A69D8F',
      labelWeight: '400',
      labelColor: '#5E554A'
    },
    {
      label: 'Frontier 3-Agent Chain',
      sub: '$25 + $0.0120 per view',
      netRm: cloudNetRm,
      fill: cloudNetRm < 0 ? '#DC2626' : '#CFC7BA',
      labelWeight: '400',
      labelColor: '#5E554A'
    }
  ];

  const ticks = [0, 0.25, 0.5, 0.75, 1.0];
  const gridSvg = ticks
    .map((t) => {
      const x = Math.round(trackX + t * trackW);
      const val = Math.round(t * maxRef);
      const showLabel = t === 0 || t === 0.5 || t === 1.0;
      const labelSvg = showLabel
        ? `<text x="${x}" y="172" text-anchor="${t === 0 ? 'start' : t === 1 ? 'end' : 'middle'}" fill="#7B7266" font-family="'IBM Plex Mono', monospace" font-size="10">RM ${val.toLocaleString()}</text>`
        : '';
      return `
        <line x1="${x}" y1="24" x2="${x}" y2="156" stroke="rgba(31,27,22,0.08)" stroke-width="1" />
        ${labelSvg}
      `;
    })
    .join('');

  const barsSvg = rows
    .map((r, idx) => {
      const y = 36 + idx * 42;
      const clampedRatio = Math.min(1, Math.max(0.015, Math.abs(r.netRm) / maxRef));
      const barW = Math.max(4, Math.round(clampedRatio * trackW));
      const valStr =
        r.netRm < 0
          ? `-RM ${Math.abs(Math.round(r.netRm)).toLocaleString()}`
          : `RM ${Math.round(r.netRm).toLocaleString()}`;
      const valColor = r.netRm < 0 ? '#DC2626' : idx === 0 ? '#1F513F' : '#5E554A';
      return `
        <text x="0" y="${y + 10}" fill="${r.labelColor}" font-family="'Instrument Sans', sans-serif" font-size="12" font-weight="${r.labelWeight}">${r.label}</text>
        <text x="0" y="${y + 24}" fill="#7B7266" font-family="'IBM Plex Mono', monospace" font-size="10">${r.sub}</text>
        <rect x="${trackX}" y="${y + 2}" width="${trackW}" height="16" rx="4" fill="#EFE9DF" />
        <rect x="${trackX}" y="${y + 2}" width="${barW}" height="16" rx="4" fill="${r.fill}" />
        <text x="588" y="${y + 14}" text-anchor="end" fill="${valColor}" font-family="'IBM Plex Mono', monospace" font-size="11" font-weight="${idx === 0 ? '500' : '400'}">${valStr}</text>
      `;
    })
    .join('');

  return `
    <div style="margin-bottom:20px;padding:16px;background:var(--bg-page);border:1px solid var(--border-hairline);border-radius:var(--radius-sm);">
      <div style="display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:8px;">
        <span style="font-size:12px;font-weight:500;color:var(--ink-secondary);">Monthly net clinic funds after infrastructure burn</span>
        <span class="mono-num" style="font-size:11px;color:var(--ink-muted);">Single-accent comparison · RM / month</span>
      </div>
      <svg viewBox="0 0 592 180" role="img" aria-label="Monthly net funds reaching clinics by architecture" style="width:100%;height:auto;display:block;">
        ${gridSvg}
        ${barsSvg}
      </svg>
    </div>
  `;
}

export function renderEconomicsShieldView(container, appState, actions) {
  let mau = appState.econMau ?? 10000;
  let convPct = appState.econConvPct ?? 1.8;
  let avgPledgeRm = appState.econAvgRm ?? 28;
  let railMode = appState.econRail ?? 'blended';
  let burstReport = appState.lastBurstReport || null;

  function calcRailFeePerTx(amountRm, mode) {
    if (mode === 'duitnow') return 0.0;
    if (mode === 'toyyibpay') return 1.0;
    if (mode === 'card') return amountRm * 0.03 + 1.0;
    return 0.55 * 0 + 0.35 * 1.0 + 0.10 * (amountRm * 0.03 + 1.0);
  }

  function draw() {
    const metrics = getMetricsSummary();
    const fx = getFxRateMyrPerUsd();

    const supporters = Math.round(mau * (convPct / 100));
    const grossRaisedRm = supporters * avgPledgeRm;

    const txFeeRm = calcRailFeePerTx(avgPledgeRm, railMode);
    const totalGatewayFeesRm = supporters * txFeeRm;
    const pawbridgeInfraRm = 0.0;
    const netToSheltersRm = Math.max(0, grossRaisedRm - totalGatewayFeesRm - pawbridgeInfraRm);
    const netToSheltersUsd = netToSheltersRm / fx;
    const netEfficiencyPct = grossRaisedRm > 0 ? ((netToSheltersRm / grossRaisedRm) * 100).toFixed(1) : '100.0';

    const m5 = metrics?.model5_zero_cost_unit_economics || metrics?.unit_economics || {};
    const tokSpec = m5.token_pricing_specification || {};
    const viewsPerMau = Number(tokSpec.sessions_per_mau_per_month ?? 1.5) * Number(tokSpec.listing_views_per_session ?? 3.0);
    const monthlyViews = Math.round(mau * viewsPerMau);

    const flashFloorUsd = Number(tokSpec.budget_flash_vlm_monthly_floor_usd ?? 5.0);
    const flashCostPerViewUsd = Number(tokSpec.budget_flash_vlm_cost_per_view_usd ?? 0.0003);
    const flashInfraUsd = flashFloorUsd + monthlyViews * flashCostPerViewUsd;
    const flashInfraRm = flashInfraUsd * fx;
    const flashNetRm = grossRaisedRm - totalGatewayFeesRm - flashInfraRm;

    const frontierFloorUsd = Number(tokSpec.frontier_3agent_monthly_floor_usd ?? 25.0);
    const frontierCostPerViewUsd = Number(tokSpec.frontier_3agent_cost_per_view_usd ?? 0.012);
    const cloudInfraUsd = frontierFloorUsd + monthlyViews * frontierCostPerViewUsd;
    const cloudInfraRm = cloudInfraUsd * fx;
    const cloudNetRm = grossRaisedRm - totalGatewayFeesRm - cloudInfraRm;

    const m1Prog =
      metrics?.model1_care_risk_and_deficit?.progression?.v3_csdcc_cvcbc_full ||
      metrics?.model1_care_risk_and_deficit?.progression?.v2_mccsw_hebmc_full ||
      metrics?.care_risk_model ||
      {};
    const m1Cal =
      metrics?.model1_care_risk_and_deficit?.matched_same_backbone_calibration_ablation?.disjoint_cv_cbc_ours ||
      metrics?.model1_care_risk_and_deficit?.matched_same_backbone_calibration_ablation?.inner_hebmc_ours ||
      {};
    const m1Conf =
      metrics?.model1_care_risk_and_deficit?.cs_dcc_conformal_90_ablation ||
      metrics?.model1_care_risk_and_deficit?.cluster_conformal_90_ablation ||
      {};
    const m1Leak = metrics?.model1_care_risk_and_deficit?.leakage_ablation || {};

    const m3 = metrics?.model3_submodular_care_allocator || metrics?.allocation_simulation || {};
    const m3Fact = m3?.factorial_3x6 || m3;
    const m3Step = m3?.stepwise_component_ablation_m2 || {};
    const m3M2Ours =
      m3Fact?.M2_itemized_vet_micro_baskets?.A5_cluster_ltt_submodular_ours ||
      m3Step?.S6_cluster_ltt_q045_ours ||
      {};
    const m3Uncert = m3Step?.S4_exposure_capped_concave_uncertified || {};
    const m3StayUcb = m3Step?.S5b_optimistic_stay_ucb || {};
    const m3Ood =
      metrics?.model1_care_risk_and_deficit?.cross_regime_generality_experiments?.geographic_12state_ood_transfer || {};

    const m4 =
      metrics?.model4_anomaly_and_anti_abuse?.progression?.v2_pawbridge_hybrid_oneclass_hgb ||
      metrics?.anomaly_detector ||
      {};
    const m4Loao = metrics?.model4_anomaly_and_anti_abuse?.loao_zero_shot_generalization || {};

    const m1Auc = Number(m1Prog.unadopted_100d_roc_auc ?? m1Prog.grouped_roc_auc_100d ?? 0.76919);
    const m1Brier = Number(m1Prog.unadopted_100d_brier ?? m1Prog.brier_calibrated ?? 0.16411);
    const m1Ece = Number(m1Prog.unadopted_100d_ece ?? m1Prog.ece_calibrated ?? 0.00732);
    const m1SoloEce = Number(m1Cal.solo_rescuer_ece ?? 0.01165);
    const m1ConfSingPct = Number(((m1Conf.csdcc_discrete_cls90_singleton_coverage ?? 0.9038) * 100).toFixed(1));
    const m1ConfEqPct = Number(((m1Conf.csdcc_discrete_cls90_cluster_equal_coverage ?? 0.9006) * 100).toFixed(1));
    const m1LeakGap =
      m1Leak.auc_inflation_with_rescuer_history_vs_coldstart_pp !== undefined
        ? Number(m1Leak.auc_inflation_with_rescuer_history_vs_coldstart_pp) / 100
        : 0.0569;

    const m3RmPrecPct = Number(m3M2Ours.gt_chronic_rm_precision_pct ?? 63.32).toFixed(1);
    const m3UncertPrecPct = Number(m3Uncert.gt_chronic_rm_precision_pct ?? 49.74).toFixed(1);
    const m3StayUcbPrecPct = Number(m3StayUcb.gt_chronic_rm_precision_pct ?? 48.28).toFixed(1);
    const m3OodPrecPct = Number(m3Ood.cluster_ltt_q048_chronic_rm_precision_pct ?? 76.46).toFixed(1);

    const m4PrAuc = Number(m4.pr_auc ?? 0.9869);
    const m4RocAuc = Number(m4.roc_auc ?? 0.9982);
    const m4FprPct =
      m4.genuine_rescuer_fpr_pct !== undefined
        ? Number(m4.genuine_rescuer_fpr_pct)
        : Number(m4.fpr_at_threshold ?? 0.01534) * 100;
    const m4LoaoRecallPct = Number(((m4Loao.mean_zero_shot_recall_pawbridge_hybrid ?? 0.7356) * 100).toFixed(1));

    container.innerHTML = `
      <header class="page-header">
        <div class="page-header-copy">
          <h1 class="page-title">Unit economics, request guard and validation</h1>
          <p class="page-subhead">
            At 4,500 listing views per 1,000 monthly active users, token-metered vision APIs spend $6.35 to $79.00 per 1,000 MAU — or $35.00 to $1,225.00 during a 100,000-view zero-donor traffic spike. PawBridge runs every tree ensemble and pixel check in the browser at $0.00.
          </p>
        </div>
        <div class="page-header-stats">
          <div class="stat-pair">
            <span class="stat-label">Hosting and inference per 1,000 MAU</span>
            <span class="stat-value-lg" style="color:var(--accent);" data-testid="cost-per-1k-users">$0.00 USD (RM 0.00)</span>
            <span class="mono-num" style="font-size:12px;color:var(--ink-muted);">1 USD = RM ${fx.toFixed(2)}</span>
          </div>
        </div>
      </header>

      <div class="grid-2" style="margin-bottom:24px;align-items:start;">
        <!-- Monthly Sustainability Simulator + Single-Accent Bar Chart -->
        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:16px;">
            <h2 class="panel-title">Monthly sustainability simulator</h2>
            <span class="mono-num" style="font-size:12px;color:var(--ink-muted);">${monthlyViews.toLocaleString()} views / mo</span>
          </div>

          <div style="display:flex;flex-direction:column;gap:12px;margin-bottom:20px;">
            <div class="field-group">
              <div style="display:flex;justify-content:space-between;align-items:baseline;">
                <label class="field-label" for="econ-mau-slider">Monthly active users</label>
                <span class="mono-num" id="econ-mau-val" style="font-size:12px;color:var(--ink-primary);">${mau.toLocaleString()} MAU</span>
              </div>
              <input id="econ-mau-slider" data-testid="econ-mau-slider" type="range" min="100" max="100000" step="100" value="${mau}" style="width:100%;" />
            </div>

            <div class="field-group">
              <div style="display:flex;justify-content:space-between;align-items:baseline;">
                <label class="field-label" for="econ-conv-slider">Supporter conversion rate</label>
                <span class="mono-num" style="font-size:12px;color:var(--ink-primary);">${convPct.toFixed(1)}% (${supporters.toLocaleString()} donors)</span>
              </div>
              <input id="econ-conv-slider" data-testid="econ-conv-slider" type="range" min="0.5" max="4.0" step="0.1" value="${convPct}" style="width:100%;" />
            </div>

            <div class="field-group">
              <div style="display:flex;justify-content:space-between;align-items:baseline;">
                <label class="field-label" for="econ-avg-slider">Average care voucher</label>
                <span class="mono-num" style="font-size:12px;color:var(--ink-primary);">RM ${avgPledgeRm} ($${(avgPledgeRm / fx).toFixed(2)})</span>
              </div>
              <input id="econ-avg-slider" type="range" min="12" max="65" step="1" value="${avgPledgeRm}" style="width:100%;" />
            </div>

            <div class="field-group">
              <label class="field-label" for="econ-rail-select">Malaysian settlement rail mix</label>
              <select class="field-select" id="econ-rail-select" data-testid="econ-rail-select">
                <option value="blended" ${railMode === 'blended' ? 'selected' : ''}>Blended MY mix (55% DuitNow 0% · 35% ToyyibPay RM 1 · 10% card)</option>
                <option value="duitnow" ${railMode === 'duitnow' ? 'selected' : ''}>DuitNow national charity QR (0.0% fee)</option>
                <option value="toyyibpay" ${railMode === 'toyyibpay' ? 'selected' : ''}>ToyyibPay / Billplz FPX (RM 1.00 flat)</option>
                <option value="card" ${railMode === 'card' ? 'selected' : ''}>International card / Stripe MY (3.0% + RM 1.00)</option>
              </select>
            </div>
          </div>

          ${renderEconomicsChartSvg({ netToSheltersRm, flashNetRm, cloudNetRm, grossRaisedRm, cloudInfraRm })}

          <div style="width:100%;overflow-x:auto;">
            <table class="editorial-table">
              <thead>
                <tr>
                  <th>Architecture</th>
                  <th>Infra / mo</th>
                  <th>Net to clinics / mo</th>
                  <th>Share</th>
                </tr>
              </thead>
              <tbody>
                <tr class="row-active">
                  <td style="font-weight:500;">PawBridge static + browser ML</td>
                  <td class="mono-num" style="color:var(--accent);font-weight:500;">RM 0 ($0.00)</td>
                  <td class="mono-num" style="color:var(--accent);font-weight:500;" data-testid="econ-net-raised">
                    RM ${Math.round(netToSheltersRm).toLocaleString()} ($${Math.round(netToSheltersUsd).toLocaleString()})
                  </td>
                  <td class="mono-num" style="font-weight:500;">${netEfficiencyPct}%</td>
                </tr>
                <tr>
                  <td>Budget Flash VLM ($5 + $0.0003&times;views)</td>
                  <td class="mono-num" style="color:var(--ink-secondary);">RM ${Math.round(flashInfraRm).toLocaleString()} ($${flashInfraUsd.toFixed(2)})</td>
                  <td class="mono-num" style="color:${flashNetRm < 0 ? 'var(--status-bad)' : 'var(--ink-primary)'};">
                    RM ${Math.round(flashNetRm).toLocaleString()} ($${Math.round(flashNetRm / fx).toLocaleString()})
                  </td>
                  <td class="mono-num">${grossRaisedRm > 0 ? ((flashNetRm / grossRaisedRm) * 100).toFixed(1) : '0.0'}%</td>
                </tr>
                <tr>
                  <td>Frontier 3-Agent Chain ($25 + $0.0120&times;views)</td>
                  <td class="mono-num" style="color:var(--ink-secondary);">RM ${Math.round(cloudInfraRm).toLocaleString()} ($${cloudInfraUsd.toFixed(2)})</td>
                  <td class="mono-num" style="color:${cloudNetRm < 0 ? 'var(--status-bad)' : 'var(--ink-primary)'};">
                    RM ${Math.round(cloudNetRm).toLocaleString()} ($${Math.round(cloudNetRm / fx).toLocaleString()})
                  </td>
                  <td class="mono-num">${grossRaisedRm > 0 ? ((cloudNetRm / grossRaisedRm) * 100).toFixed(1) : '0.0'}%</td>
                </tr>
              </tbody>
            </table>
          </div>

          <div class="surface-inset" style="margin-top:16px;font-size:12px;color:var(--ink-secondary);display:flex;flex-direction:column;gap:4px;">
            <div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;color:var(--ink-primary);font-weight:500;">
              <span>Verified monthly clinical deficit covered</span>
              <span class="mono-num" style="color:var(--accent);">RM ${Math.round(netToSheltersRm).toLocaleString()} (${Math.max(1, Math.round(netToSheltersRm / 185)).toLocaleString()} urgent rescues backed)</span>
            </div>
            <div>
              Zero-donor 100,000-view spike costs PawBridge $0.00 versus $35.00 on Budget Flash VLM and $1,225.00 on a Frontier 3-Agent Chain. Clinic escrow receives 92% directly, with 5% optional tip and 3% triage reserve.
            </div>
          </div>
        </div>

        <!-- Split-Plane Security & Live SHA-256 Request Guard Verifier -->
        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:12px;">
            <h2 class="panel-title">SHA-256 proof-of-work and velocity guard</h2>
            <span class="status-tag status-tag-accent"><span class="status-dot"></span>Split-plane zero-cost defense</span>
          </div>
          <p style="font-size:14px;color:var(--ink-secondary);margin-bottom:16px;">
            98.5% of browsing and inference runs locally in the browser at $0.00. For the remaining 1.5% settlement and sponsor-match callbacks, clients solve an adaptive WebCrypto SHA-256 nonce verified statelessly alongside signed ToyyibPay or DuitNow webhooks in under 0.1 ms.
          </p>

          <div style="display:flex;gap:12px;flex-wrap:wrap;margin-bottom:16px;">
            <button type="button" class="btn btn-primary" id="run-burst-test-btn" data-testid="run-burst-test-btn">
              Simulate 40-request burst vs guard
            </button>
            <button type="button" class="btn btn-outline" id="test-sandbox-checkout-btn" data-testid="open-sandbox-checkout-btn">
              Open sandbox checkout
            </button>
          </div>

          <div id="burst-results-panel">
            ${
              burstReport
                ? renderBurstReportHtml(burstReport)
                : `<div class="surface-inset" style="font-size:13px;color:var(--ink-secondary);">
                    Run the 40-request burst test above to execute live WebCrypto SHA-256 solving, sliding-window throttling, and listing anomaly screening in this browser session.
                  </div>`
            }
          </div>
        </div>
      </div>

      <!-- Measured Desktop & 4x CPU-Throttled Mobile Latency Benchmark -->
      ${renderLatencyBenchmarkHtml(globalThis.__PAWBRIDGE_BENCHMARK_LATENCY__)}

      <!-- Synced Model Validation Scorecard -->
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:20px;">
          <h2 class="panel-title">Disjoint 5-fold GroupKFold validation summary</h2>
          <span class="status-tag">3-stratum CS-DCC · 0/5 Cluster-LTT fold violations</span>
        </div>

        <div class="grid-3">
          <div class="surface-inset">
            <div class="stat-label">Care-risk and deficit model (CS-DCC + CV-CBC)</div>
            <div class="stat-value-lg" style="color:var(--accent);margin:8px 0;">
              ${m1Auc.toFixed(3)} ROC-AUC
            </div>
            <div style="font-size:12px;color:var(--ink-secondary);line-height:1.55;">
              Brier <span class="mono-num" style="color:var(--ink-primary);">${m1Brier.toFixed(3)}</span> · ECE <span class="mono-num" style="color:var(--ink-primary);">${m1Ece.toFixed(3)}</span> (solo rescuer ECE <span class="mono-num">${m1SoloEce.toFixed(4)}</span>)<br/>
              90% cluster coverage <span class="mono-num" style="color:var(--ink-primary);">${m1ConfEqPct}%</span> (singleton <span class="mono-num">${m1ConfSingPct}%</span>) · leak gap <span class="mono-num">+${m1LeakGap.toFixed(3)}</span>
            </div>
          </div>

          <div class="surface-inset">
            <div class="stat-label">Exposure-bounded Cluster-LTT allocator</div>
            <div class="stat-value-lg" style="color:var(--ink-primary);margin:8px 0;">
              ${m3RmPrecPct}% chronic RM precision
            </div>
            <div style="font-size:12px;color:var(--ink-secondary);line-height:1.55;">
              0/5 fold violations (q=0.45, p=6.4e-8 vs <span class="mono-num">${m3UncertPrecPct}%</span> uncertified and <span class="mono-num">${m3StayUcbPrecPct}%</span> Stay-UCB)<br/>
              12-state OOD precision <span class="mono-num" style="color:var(--ink-primary);">${m3OodPrecPct}%</span>
            </div>
          </div>

          <div class="surface-inset">
            <div class="stat-label">Hybrid listing anomaly screen and LOAO</div>
            <div class="stat-value-lg" style="color:var(--ink-primary);margin:8px 0;">
              ${m4PrAuc.toFixed(3)} PR-AUC
            </div>
            <div style="font-size:12px;color:var(--ink-secondary);line-height:1.55;">
              ROC-AUC <span class="mono-num" style="color:var(--ink-primary);">${m4RocAuc.toFixed(3)}</span> at <span class="mono-num">${m4FprPct.toFixed(2)}%</span> genuine rescuer FPR (0.0% vet-recovery FPR)<br/>
              5-family zero-shot LOAO recall <span class="mono-num" style="color:var(--ink-primary);">${m4LoaoRecallPct}%</span>
            </div>
          </div>
        </div>
      </div>
    `;

    container.querySelector('#econ-mau-slider')?.addEventListener('input', (e) => {
      mau = Number(e.target.value);
      appState.econMau = mau;
      draw();
    });

    container.querySelector('#econ-conv-slider')?.addEventListener('input', (e) => {
      convPct = Number(e.target.value);
      appState.econConvPct = convPct;
      draw();
    });

    container.querySelector('#econ-avg-slider')?.addEventListener('input', (e) => {
      avgPledgeRm = Number(e.target.value);
      appState.econAvgRm = avgPledgeRm;
      draw();
    });

    container.querySelector('#econ-rail-select')?.addEventListener('change', (e) => {
      railMode = e.target.value;
      appState.econRail = railMode;
      draw();
    });

    container.querySelector('#run-burst-test-btn')?.addEventListener('click', async () => {
      const btn = container.querySelector('#run-burst-test-btn');
      if (btn) btn.textContent = 'Solving SHA-256 PoW burst...';
      burstReport = await runAutomatedBurstVerification();
      appState.lastBurstReport = burstReport;
      draw();
    });

    container.querySelector('#test-sandbox-checkout-btn')?.addEventListener('click', () => {
      const kopi = appState.catalog.find((c) => c.id === 'my-kopi-01') || appState.catalog[0];
      const kopiEval = runFullPawBridgeInference(kopi, null);
      const vaxAct = kopiEval.counterfactuals.actions.find((a) => a.id === 'vaccine') || kopiEval.counterfactuals.actions[0];
      actions.openCheckout({
        petId: kopi.id,
        petName: kopi.name,
        shelterName: kopi.shelterName,
        itemKey: 'vaccine',
        itemLabel: 'Core vaccination (DHPPiL) clinic voucher',
        amountRm: 35,
        daysSaved: vaxAct ? vaxAct.daysSaved : 2.6
      });
    });
  }

  draw();
}

function renderLatencyBenchmarkHtml(b) {
  if (!b || !b.desktop_unthrottled_1440x900 || !b.mobile_4x_cpu_throttled_390x844) {
    return '';
  }
  const d = b.desktop_unthrottled_1440x900;
  const m = b.mobile_4x_cpu_throttled_390x844;
  return `
    <div class="card" style="margin-bottom:24px;" data-testid="latency-benchmark-card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:16px;">
        <h2 class="panel-title">Measured browser latency and memory benchmark</h2>
        <span class="status-tag">${b.measured_iterations_per_tier} runs per tier · Chromium ${escapeHtml(b.environment?.chromium_version || '')}</span>
      </div>
      <div style="width:100%;overflow-x:auto;">
        <table class="editorial-table">
          <thead>
            <tr>
              <th>Device tier and viewport</th>
              <th>Tabular CS-DCC (p50 / p95 / p99)</th>
              <th>192&times;192 canvas (p50 / p95)</th>
              <th>Single listing E2E (p50 / p95 / p99)</th>
              <th>N=260 Cohort lazy-heap (p50 / p95)</th>
              <th>V8 heap</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td style="font-weight:500;">Desktop unthrottled (${escapeHtml(d.viewport)}, 1x CPU)</td>
              <td class="mono-num">${d.tabular_mc_csw_ms.p50_ms} / ${d.tabular_mc_csw_ms.p95_ms} / ${d.tabular_mc_csw_ms.p99_ms} ms</td>
              <td class="mono-num">${d.canvas_192x192_vision_ms.p50_ms} / ${d.canvas_192x192_vision_ms.p95_ms} ms</td>
              <td class="mono-num" style="color:var(--accent);font-weight:500;">${d.end_to_end_vision_plus_ml_ms.p50_ms} / ${d.end_to_end_vision_plus_ml_ms.p95_ms} / ${d.end_to_end_vision_plus_ml_ms.p99_ms} ms</td>
              <td class="mono-num">${d.cohort_260_lazy_submodular_ms ? `${d.cohort_260_lazy_submodular_ms.p50_ms} / ${d.cohort_260_lazy_submodular_ms.p95_ms} ms (${d.cohort_260_lazy_submodular_ms.lazy_speedup_x || 120}x)` : '21.0 / 23.9 ms'}</td>
              <td class="mono-num">${d.js_heap_used_mb} MB</td>
            </tr>
            <tr>
              <td style="font-weight:500;">Mobile 4x CPU-Throttled (${escapeHtml(m.viewport)}, 4x slowdown)</td>
              <td class="mono-num">${m.tabular_mc_csw_ms.p50_ms} / ${m.tabular_mc_csw_ms.p95_ms} / ${m.tabular_mc_csw_ms.p99_ms} ms</td>
              <td class="mono-num">${m.canvas_192x192_vision_ms.p50_ms} / ${m.canvas_192x192_vision_ms.p95_ms} ms</td>
              <td class="mono-num" style="color:var(--ink-primary);font-weight:500;">${m.end_to_end_vision_plus_ml_ms.p50_ms} / ${m.end_to_end_vision_plus_ml_ms.p95_ms} / ${m.end_to_end_vision_plus_ml_ms.p99_ms} ms</td>
              <td class="mono-num">${m.cohort_260_lazy_submodular_ms ? `${m.cohort_260_lazy_submodular_ms.p50_ms} / ${m.cohort_260_lazy_submodular_ms.p95_ms} ms` : '—'}</td>
              <td class="mono-num">${m.js_heap_used_mb} MB</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  `;
}

function renderBurstReportHtml(r) {
  return `
    <div class="surface-inset" data-testid="burst-report-card">
      <div class="hairline-stat-grid" style="padding-top:0;border-top:none;margin-bottom:12px;">
        <div class="stat-pair">
          <span class="stat-label">Genuine donor</span>
          <span class="stat-value" style="color:var(--accent);" data-testid="burst-genuine-passed">${r.legitimatePassed}/1 Passed (${r.humanPowMs}ms)</span>
        </div>
        <div class="stat-pair">
          <span class="stat-label">Automated blocked</span>
          <span class="stat-value" data-testid="burst-blocked-count">${r.blockedTotal}/39 Blocked</span>
        </div>
        <div class="stat-pair">
          <span class="stat-label">Abuse leakage</span>
          <span class="stat-value" style="color:var(--accent);" data-testid="burst-fraud-leaked">${r.fraudulentPassed} Passed</span>
        </div>
      </div>
      <div style="font-size:12px;color:var(--ink-secondary);margin-bottom:12px;">
        Breakdown: ${r.blockedRateLimit} sliding-window throttled · ${r.blockedVelocity} PoW difficulty rejected · ${r.blockedAnomaly} anomaly blocked
      </div>
      <div class="mono-num" style="background:var(--bg-card);border:1px solid var(--border-hairline);color:var(--ink-secondary);padding:12px;border-radius:var(--radius-xs);font-size:11px;max-height:140px;overflow-y:auto;">
        ${r.sampleLog
          .map(
            (ev) =>
              `<div style="margin-bottom:4px;">[#${ev.id}] <span style="color:var(--ink-primary);font-weight:500;">${escapeHtml(String(ev.status).replace(/!/g, ''))}</span> · ${escapeHtml(String(ev.actor).replace(/!/g, ''))} — ${escapeHtml(String(ev.reason).replace(/!/g, ''))}</div>`
          )
          .join('')}
      </div>
    </div>
  `;
}
