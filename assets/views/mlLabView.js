// Tab 2: Live Fresh-Input ML Lab — Rescuer & Reviewer Testbench
// Real-time client-side inference (<20ms) on uploaded local photos or documentary rescue presets

import {
  MALAYSIA_STATES,
  BREED_OPTIONS,
  COLOR_OPTIONS,
  ML_LAB_PRESETS
} from '../data/petfinderCodes.js';
import { renderPetStudioCanvas } from '../graphics/petArtEngine.js';
import {
  getPetImageSrc,
  getPresetImageSrc,
  getLoadedImage,
  drawImageCover
} from '../graphics/assetStore.js';
import { analyzeCanvasPixels, loadFileToImage } from '../ml/visionAnalyzer.js';
import {
  runFullPawBridgeInference,
  evaluateSelectedInterventions,
  getFxRateMyrPerUsd,
  PAWPULARITY_FLAG_NAMES
} from '../ml/modelRunner.js';

function sanitizeText(str) {
  return String(str || '').replace(/!/g, '');
}

export function renderMlLabView(container, appState, actions) {
  if (!appState.mlLabProfile) {
    appState.mlLabProfile = { ...ML_LAB_PRESETS[0].profile };
    appState.mlLabVisual = { ...ML_LAB_PRESETS[0].visual };
    appState.mlLabPresetId = ML_LAB_PRESETS[0].id;
    appState.mlLabPetId = null;
    appState.mlLabUploadedImg = null;
    appState.mlLabUploadedName = '';
    appState.mlLabCustomFlags = null;
  }

  const selectedInterventions = new Set(['deworm', 'vaccine', 'spay', 'kibble', 'triage', 'photo_coach']);

  function renderInitialLayout() {
    const p = appState.mlLabProfile;
    const breeds = BREED_OPTIONS[Number(p.Type)] || BREED_OPTIONS[1];

    container.innerHTML = `
      <header class="page-header">
        <div class="page-header-copy">
          <h1 class="page-title">Live fresh-input ML testbench</h1>
          <p class="page-subhead">
            Upload any local pet photograph or select a benchmark profile to inspect CV-CBC stay-risk calibration, 3-stratum CS-DCC 90% conformal bounds, Cluster-LTT certification, Canvas optical metrics, and hybrid anomaly screening.
          </p>
        </div>
        <div class="page-header-stats">
          <div class="stat-pair">
            <span class="stat-label">Browser latency</span>
            <span class="stat-value" id="lab-latency-badge" data-testid="inference-ms">2.7 ms</span>
          </div>
          <div class="stat-pair">
            <span class="stat-label">Active model bundle</span>
            <span class="stat-value" id="lab-model-source" data-testid="model-source-badge">Loading</span>
          </div>
        </div>
      </header>

      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:24px;" id="preset-buttons-bar">
        <span class="stat-label" style="margin-right:4px;">Benchmark presets</span>
        ${ML_LAB_PRESETS.map((pr) => {
          const isAct = appState.mlLabPresetId === pr.id && !appState.mlLabUploadedImg;
          return `
            <button type="button" class="btn ${isAct ? 'btn-primary' : 'btn-outline'} btn-sm" data-preset-id="${pr.id}" data-testid="preset-${pr.id}">
              <span>${pr.title}</span>
            </button>
          `;
        }).join('')}
      </div>

      <div class="grid-sidebar-left">
        <div class="card">
          <h2 class="panel-title" style="margin-bottom:16px;">1. Photograph and listing attributes</h2>

          <div style="margin-bottom:16px;display:flex;flex-direction:column;gap:8px;">
            <canvas id="ml-lab-preview-canvas" width="380" height="260" style="width:100%;height:auto;border-radius:8px;border:1px solid var(--border-hairline);display:block;background:var(--bg-raised);"></canvas>
            <label class="upload-dropzone" for="ml-photo-upload" style="display:block;">
              <div style="display:flex;align-items:center;gap:8px;font-weight:500;color:var(--ink-primary);font-size:13px;">
                <svg class="icon-16" viewBox="0 0 24 24" aria-hidden="true">
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                  <polyline points="17 8 12 3 7 8"></polyline>
                  <line x1="12" y1="3" x2="12" y2="15"></line>
                </svg>
                <span>Upload fresh pet photo (PNG, JPG, WebP)</span>
              </div>
              <div style="font-size:12px;color:var(--ink-muted);margin-top:4px;" id="upload-status-label">
                ${appState.mlLabUploadedName ? `Loaded local file: ${appState.mlLabUploadedName}` : 'Processed locally on HTML5 Canvas with zero bytes sent to any server'}
              </div>
              <input id="ml-photo-upload" data-testid="ml-photo-upload" type="file" accept="image/*" style="margin-top:8px;max-width:100%;font-size:12px;" />
            </label>
          </div>

          <form id="ml-lab-form" class="form-grid" onsubmit="return false;">
            <div class="field-group">
              <label class="field-label" for="f-name">Pet name</label>
              <input class="field-input" id="f-name" name="Name" type="text" value="${escapeAttr(p.Name || 'Rescue Pet')}" />
            </div>
            <div class="field-group">
              <label class="field-label" for="f-type">Species</label>
              <select class="field-select" id="f-type" name="Type" data-testid="input-species">
                <option value="1" ${Number(p.Type) === 1 ? 'selected' : ''}>Dog (1)</option>
                <option value="2" ${Number(p.Type) === 2 ? 'selected' : ''}>Cat (2)</option>
              </select>
            </div>

            <div class="field-group">
              <label class="field-label" for="f-age">Age (months)</label>
              <input class="field-input mono-num" id="f-age" name="Age" data-testid="input-age" type="number" min="0" max="240" value="${Number(p.Age ?? 24)}" />
            </div>
            <div class="field-group">
              <label class="field-label" for="f-breed1">Primary breed</label>
              <select class="field-select" id="f-breed1" name="Breed1">
                ${breeds
                  .map((b) => `<option value="${b.id}" ${Number(p.Breed1) === b.id ? 'selected' : ''}>${b.name}</option>`)
                  .join('')}
              </select>
            </div>

            <div class="field-group">
              <label class="field-label" for="f-gender">Gender</label>
              <select class="field-select" id="f-gender" name="Gender">
                <option value="1" ${Number(p.Gender) === 1 ? 'selected' : ''}>Male (1)</option>
                <option value="2" ${Number(p.Gender) === 2 ? 'selected' : ''}>Female (2)</option>
                <option value="3" ${Number(p.Gender) === 3 ? 'selected' : ''}>Mixed litter (3)</option>
              </select>
            </div>
            <div class="field-group">
              <label class="field-label" for="f-color1">Primary coat color</label>
              <select class="field-select" id="f-color1" name="Color1">
                ${COLOR_OPTIONS.map(
                  (c) => `<option value="${c.id}" ${Number(p.Color1) === c.id ? 'selected' : ''}>${c.name}</option>`
                ).join('')}
              </select>
            </div>

            <div class="field-group">
              <label class="field-label" for="f-size">Maturity size</label>
              <select class="field-select" id="f-size" name="MaturitySize">
                <option value="1" ${Number(p.MaturitySize) === 1 ? 'selected' : ''}>Small (1)</option>
                <option value="2" ${Number(p.MaturitySize) === 2 ? 'selected' : ''}>Medium (2)</option>
                <option value="3" ${Number(p.MaturitySize) === 3 ? 'selected' : ''}>Large (3)</option>
                <option value="4" ${Number(p.MaturitySize) === 4 ? 'selected' : ''}>Extra large (4)</option>
              </select>
            </div>
            <div class="field-group">
              <label class="field-label" for="f-fur">Fur length</label>
              <select class="field-select" id="f-fur" name="FurLength">
                <option value="1" ${Number(p.FurLength) === 1 ? 'selected' : ''}>Short (1)</option>
                <option value="2" ${Number(p.FurLength) === 2 ? 'selected' : ''}>Medium (2)</option>
                <option value="3" ${Number(p.FurLength) === 3 ? 'selected' : ''}>Long (3)</option>
              </select>
            </div>

            <div class="field-group">
              <label class="field-label" for="f-vaccinated">Vaccinated</label>
              <select class="field-select" id="f-vaccinated" name="Vaccinated" data-testid="input-vaccinated">
                <option value="1" ${Number(p.Vaccinated) === 1 ? 'selected' : ''}>Yes (1)</option>
                <option value="2" ${Number(p.Vaccinated) === 2 ? 'selected' : ''}>No (2)</option>
                <option value="3" ${Number(p.Vaccinated) === 3 ? 'selected' : ''}>Not sure (3)</option>
              </select>
            </div>
            <div class="field-group">
              <label class="field-label" for="f-dewormed">Dewormed</label>
              <select class="field-select" id="f-dewormed" name="Dewormed" data-testid="input-dewormed">
                <option value="1" ${Number(p.Dewormed) === 1 ? 'selected' : ''}>Yes (1)</option>
                <option value="2" ${Number(p.Dewormed) === 2 ? 'selected' : ''}>No (2)</option>
                <option value="3" ${Number(p.Dewormed) === 3 ? 'selected' : ''}>Not sure (3)</option>
              </select>
            </div>

            <div class="field-group">
              <label class="field-label" for="f-sterilized">Sterilized</label>
              <select class="field-select" id="f-sterilized" name="Sterilized" data-testid="input-sterilized">
                <option value="1" ${Number(p.Sterilized) === 1 ? 'selected' : ''}>Yes (1)</option>
                <option value="2" ${Number(p.Sterilized) === 2 ? 'selected' : ''}>No (2)</option>
                <option value="3" ${Number(p.Sterilized) === 3 ? 'selected' : ''}>Not sure (3)</option>
              </select>
            </div>
            <div class="field-group">
              <label class="field-label" for="f-health">Health condition</label>
              <select class="field-select" id="f-health" name="Health" data-testid="input-health">
                <option value="1" ${Number(p.Health) === 1 ? 'selected' : ''}>Healthy (1)</option>
                <option value="2" ${Number(p.Health) === 2 ? 'selected' : ''}>Minor injury (2)</option>
                <option value="3" ${Number(p.Health) === 3 ? 'selected' : ''}>Serious injury (3)</option>
              </select>
            </div>

            <div class="field-group">
              <label class="field-label" for="f-qty">Animal count</label>
              <input class="field-input mono-num" id="f-qty" name="Quantity" type="number" min="1" max="20" value="${Number(p.Quantity ?? 1)}" />
            </div>
            <div class="field-group">
              <label class="field-label" for="f-fee">Adoption fee (RM)</label>
              <input class="field-input mono-num" id="f-fee" name="Fee" data-testid="input-fee" type="number" min="0" max="5000" value="${Number(p.Fee ?? 0)}" />
            </div>

            <div class="field-group">
              <label class="field-label" for="f-photos">Listing photo count</label>
              <input class="field-input mono-num" id="f-photos" name="PhotoAmt" type="number" min="0" max="30" value="${Number(p.PhotoAmt ?? 1)}" />
            </div>
            <div class="field-group">
              <label class="field-label" for="f-state">Malaysian state</label>
              <select class="field-select" id="f-state" name="State">
                ${MALAYSIA_STATES.map(
                  (s) => `<option value="${s.id}" ${Number(p.State) === s.id ? 'selected' : ''}>${s.name}</option>`
                ).join('')}
              </select>
            </div>

            <div class="field-group full">
              <label class="field-label" for="f-desc">Rescue story and clinical notes</label>
              <textarea class="field-textarea" id="f-desc" name="Description" data-testid="input-desc" rows="3">${escapeHtml(p.Description || '')}</textarea>
            </div>
          </form>
        </div>

        <div id="ml-lab-results-pane" style="display:flex;flex-direction:column;gap:24px;"></div>
      </div>
    `;

    paintPreviewCanvas();
    recomputeAndRenderResults();
    attachFormListeners();
  }

  function paintPreviewCanvas() {
    const canvas = container.querySelector('#ml-lab-preview-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');

    if (appState.mlLabUploadedImg) {
      drawImageCover(ctx, appState.mlLabUploadedImg, canvas.width, canvas.height);
      return;
    }

    const imgSrc = appState.mlLabPetId
      ? getPetImageSrc(appState.mlLabPetId)
      : appState.mlLabPresetId
      ? getPresetImageSrc(appState.mlLabPresetId)
      : null;
    const preloaded = getLoadedImage(imgSrc);
    if (preloaded && drawImageCover(ctx, preloaded, canvas.width, canvas.height)) {
      return;
    }

    renderPetStudioCanvas(canvas, {
      Type: appState.mlLabProfile.Type,
      seed: appState.mlLabProfile.Name || 'custom',
      visual: appState.mlLabVisual
    });
  }

  function recomputeAndRenderResults() {
    const canvas = container.querySelector('#ml-lab-preview-canvas');
    const resultsPane = container.querySelector('#ml-lab-results-pane');
    if (!canvas || !resultsPane) return;

    const vision = analyzeCanvasPixels(canvas);
    const activeFlags = appState.mlLabCustomFlags || vision.flags;
    const result = runFullPawBridgeInference(appState.mlLabProfile, vision, activeFlags);
    const cfSelected = evaluateSelectedInterventions(result, Array.from(selectedInterventions));
    const fx = getFxRateMyrPerUsd();

    if (globalThis.PawBridgeEngine) {
      globalThis.PawBridgeEngine.lastLabEvaluation = { vision, result, cfSelected };
    }

    const totalMs = Number((vision.visionMs + result.inferenceMs).toFixed(2));
    const latEl = container.querySelector('#lab-latency-badge');
    if (latEl) latEl.textContent = `${totalMs} ms (ML ${result.inferenceMs}ms + Vision ${vision.visionMs}ms)`;
    const srcEl = container.querySelector('#lab-model-source');
    if (srcEl) srcEl.textContent = result.modelSource;

    const p30Pct = (result.stayRisk.p30 * 100).toFixed(1);
    const p90Pct = (result.stayRisk.p90 * 100).toFixed(1);
    const p100Pct = (result.stayRisk.p100 * 100).toFixed(1);
    const lttCert = Boolean(result.clusterLtt?.certified);
    const lttThresh = (result.clusterLtt?.threshold ?? 0.56).toFixed(2);
    const coachTip = sanitizeText(vision.coachingTips?.[0]?.tip || 'Clear natural light and eye-level framing');

    resultsPane.innerHTML = `
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;margin-bottom:16px;">
          <h2 class="panel-title">2. CV-CBC stay-risk, 3-stratum CS-DCC and Cluster-LTT gate</h2>
          <span class="status-tag ${lttCert ? 'status-tag-accent' : ''}" data-testid="lab-ltt-badge">
            <span class="status-dot"></span>
            <span>${lttCert ? `Cluster-LTT certified · p ≥ ${lttThresh}` : `Escrow reserve tier · p < ${lttThresh}`} &middot; ${escapeHtml(result.conformal.stratumLabel)}</span>
          </span>
        </div>

        <div class="hairline-stat-grid" style="margin-bottom:16px;">
          <div class="stat-pair">
            <span class="stat-label">P(stay &ge; 30 days)</span>
            <span class="stat-value-lg" data-testid="risk-30d">${p30Pct}%</span>
            <span class="stat-label">Extended foster horizon</span>
          </div>
          <div class="stat-pair">
            <span class="stat-label">P(stay &ge; 90 days)</span>
            <span class="stat-value-lg" data-testid="risk-90d">${p90Pct}%</span>
            <span class="stat-label">Chronic shelter bottleneck</span>
          </div>
          <div class="stat-pair">
            <span class="stat-label">P(unadopted 100d+)</span>
            <span class="stat-value-lg" style="color:${result.stayRisk.p100 >= 0.56 ? 'var(--status-bad)' : 'var(--ink-primary)'};" data-testid="risk-100d">${p100Pct}%</span>
            <span class="stat-label mono-num">LTT λ=${lttThresh} (${lttCert ? 'Certified' : 'Escrow'}) &middot; 90% set {${(result.conformal.cls90Set || [0, 1]).join(',')}}</span>
          </div>
        </div>

        <div class="grid-2">
          <div class="stat-pair">
            <span class="stat-label">Expected shelter waiting duration</span>
            <span class="stat-value-lg" data-testid="expected-days">${result.stayRisk.expectedDays} days</span>
            <span class="stat-label mono-num">90% conformal upper stay: &le; ${result.conformal.daysUpper90} days</span>
          </div>
          <div class="stat-pair">
            <span class="stat-label">Expected unfunded care deficit (vet + feed)</span>
            <span class="stat-value-lg" style="color:var(--accent);" data-testid="care-deficit-rm">RM ${result.careDeficit.totalRm}</span>
            <span class="stat-label mono-num">~$${result.careDeficit.totalUsd} USD &middot; 90% bound RM ${result.conformal.deficitLower90Rm}&ndash;${result.conformal.deficitUpper90Rm} (vet RM ${result.careDeficit.medicalGapRm} + feed RM ${result.careDeficit.feedCareRm})</span>
          </div>
        </div>
      </div>

      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;margin-bottom:8px;">
          <h2 class="panel-title">3. Non-circular clinical deficit coverage and within-rescuer sensitivity</h2>
          <span class="status-tag">Zero circular stay assumptions &middot; 90% conformal</span>
        </div>
        <p style="font-size:13px;color:var(--ink-secondary);line-height:1.55;margin-bottom:16px;">
          Frisch-Waugh-Lovell RescuerID fixed effects and Cinelli-Hazlett sensitivity (RV_q) show positive within-rescuer coefficients (+10.17d sterilization, +6.12d vaccination, +3.00d 5+ photos), reflecting joint post-intake time-at-risk accumulation and unmeasured clinical severity selection. PawBridge gates spend via Exposure-Bounded Cluster-LTT (λ=0.56, q=0.45, RM 220 cluster cap) and accounts baskets strictly as incurred clinical deficit coverage.
        </p>

        <div style="width:100%;overflow-x:auto;-webkit-overflow-scrolling:touch;margin-bottom:16px;">
          <table class="editorial-table">
            <thead>
              <tr>
                <th>Include</th>
                <th>Care-basket or profile action</th>
                <th>Cost</th>
                <th>Identification basis</th>
                <th>Verified deficit or sensitivity bound</th>
              </tr>
            </thead>
            <tbody>
              ${result.counterfactuals.actions
                .map((act) => {
                  const checked = act.eligible && selectedInterventions.has(act.id);
                  return `
                    <tr style="${act.eligible ? '' : 'opacity:0.52;'}">
                      <td>
                        <input type="checkbox" data-cf-check="${act.id}" ${checked ? 'checked' : ''} ${act.eligible ? '' : 'disabled'} />
                      </td>
                      <td>
                        <span style="font-weight:500;">${sanitizeText(act.label)}</span>
                        ${act.eligible ? '' : '<span class="status-tag" style="margin-left:6px;">Already met</span>'}
                      </td>
                      <td class="mono-num">${act.costRm === 0 ? 'RM 0' : `RM ${act.costRm}`}</td>
                      <td><span class="status-tag">${escapeHtml(act.basisLabel || 'Incurred care-deficit coverage')}</span></td>
                      <td class="mono-num" style="color:${act.isClinicalDeficit ? 'var(--accent)' : 'var(--ink-secondary)'};">
                        ${act.eligible ? escapeHtml(sanitizeText(act.impactSummary) || `Covers RM ${act.costRm} Vet Deficit`) : 'Already covered'}
                      </td>
                    </tr>
                  `;
                })
                .join('')}
            </tbody>
          </table>
        </div>

        <div class="surface-inset" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:16px;">
          <div style="display:flex;flex-direction:column;gap:4px;">
            <div style="font-size:14px;font-weight:500;color:var(--ink-primary);">
              Selected coverage: RM ${cfSelected.deficitCoveredRm} (~$${(cfSelected.deficitCoveredRm / fx).toFixed(2)} USD) mandatory vet and ration deficit backed
            </div>
            <div style="font-size:13px;color:var(--ink-secondary);">
              90% conformal upper deficit drops <span class="mono-num" style="color:var(--ink-primary);font-weight:500;">RM ${result.conformal.deficitUpper90Rm} &rarr; RM ${cfSelected.afterConformalUpperRm}</span> &middot; <span class="mono-num" data-testid="counterfactual-days-saved">${cfSelected.daysSaved}d shelter ration equivalent</span>
            </div>
          </div>
          ${
            result.anomaly.flagged
              ? `<div style="display:flex;flex-direction:column;align-items:flex-end;gap:4px;">
                  <button type="button" class="btn btn-sm" disabled data-testid="escrow-hold-gate" style="background:var(--status-bad-tint);color:var(--status-bad);border-color:rgba(220,38,38,0.25);">
                    Escrow hold: vet invoice required
                  </button>
                  <span style="font-size:12px;color:var(--status-bad);">Direct checkout paused pending partner clinic verification</span>
                </div>`
              : cfSelected.costRm > 0
              ? `<button type="button" class="btn btn-primary" id="lab-sponsor-bundle-btn">
                  Sponsor bundle in sandbox (RM ${cfSelected.costRm})
                </button>`
              : ''
          }
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:12px;">
            <h2 class="panel-title">4. HTML5 Canvas pixel vision</h2>
            <span class="status-tag mono-num" data-testid="pawpularity-score">Pawpularity: ${result.pawpularity.score}/100</span>
          </div>
          <p style="font-size:12px;color:var(--ink-muted);margin-bottom:16px;">
            Deterministic pixel statistics computed on the 192&times;192 RGBA buffer
          </p>

          ${renderDiagnosticBar('Laplacian sharpness (focus)', vision.sharpnessScore, 'vision-sharpness')}
          ${renderDiagnosticBar('Luminance brightness (exposure)', vision.brightnessScore, 'vision-brightness')}
          ${renderDiagnosticBar('RMS contrast separation', vision.contrastScore, 'vision-contrast')}
          ${renderDiagnosticBar('Center subject framing', vision.framingScore, 'vision-framing')}
          ${renderDiagnosticBar('Color warmth balance', vision.warmthScore, 'vision-warmth')}

          <div style="margin-top:16px;border-top:1px solid var(--border-hairline);padding-top:12px;">
            <div class="stat-label" style="margin-bottom:8px;">
              12 semantic Pawpularity flags (auto-suggested from Canvas, click to override)
            </div>
            <div style="display:flex;flex-wrap:wrap;gap:6px;">
              ${PAWPULARITY_FLAG_NAMES.map((fn) => {
                const on = Number(activeFlags?.[fn] ?? 0) >= 0.5;
                return `<label style="display:inline-flex;align-items:center;gap:6px;font-size:12px;padding:4px 8px;border-radius:6px;cursor:pointer;border:1px solid ${
                  on ? 'var(--accent)' : 'var(--border-hairline)'
                };background:${on ? 'var(--accent-tint)' : 'var(--bg-card)'};color:var(--ink-primary);">
                  <input type="checkbox" data-paw-flag="${fn}" ${on ? 'checked' : ''} style="margin:0;accent-color:var(--accent);" />
                  <span>${fn}</span>
                </label>`;
              }).join('')}
            </div>
          </div>

          <div class="surface-inset" style="margin-top:16px;padding:12px;font-size:13px;color:var(--ink-secondary);">
            <strong style="color:var(--ink-primary);font-weight:500;">Photo coach note:</strong> ${escapeHtml(coachTip)}
          </div>
        </div>

        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:16px;">
            <h2 class="panel-title">5. Anti-abuse anomaly guard</h2>
            <span class="status-tag ${result.anomaly.flagged ? 'status-tag-bad' : 'status-tag-accent'}" data-testid="anomaly-status">
              <span class="status-dot"></span>
              <span>${escapeHtml(sanitizeText(result.anomaly.statusLabel))}</span>
            </span>
          </div>
          <div style="margin-bottom:16px;display:flex;flex-direction:column;gap:4px;">
            <span class="stat-label">Hybrid anomaly risk score (0.00 clean, 1.00 high risk)</span>
            <span class="stat-value-lg" style="color:${result.anomaly.flagged ? 'var(--status-bad)' : 'var(--accent)'};" data-testid="anomaly-score">
              ${result.anomaly.score.toFixed(3)}
            </span>
            <span class="stat-label mono-num">
              One-class tail: ${Number(result.anomaly.oneClassScore ?? 0).toFixed(3)} &middot; Supervised HGB: ${Number(result.anomaly.supervisedHgbScore ?? result.anomaly.score).toFixed(3)}
            </span>
            <span class="stat-label mono-num">
              Fee z-score: ${result.anomaly.feeZScore} &middot; Quantity z-score: ${result.anomaly.quantityZScore}
            </span>
          </div>
          <ul style="margin:0;padding-left:18px;font-size:13px;color:var(--ink-secondary);display:flex;flex-direction:column;gap:6px;line-height:1.5;">
            ${result.anomaly.reasons.map((r) => `<li>${escapeHtml(sanitizeText(r))}</li>`).join('')}
          </ul>
        </div>
      </div>
    `;

    resultsPane.querySelectorAll('[data-cf-check]').forEach((chk) => {
      chk.addEventListener('change', () => {
        const id = chk.getAttribute('data-cf-check');
        if (chk.checked) selectedInterventions.add(id);
        else selectedInterventions.delete(id);
        recomputeAndRenderResults();
      });
    });

    resultsPane.querySelectorAll('[data-paw-flag]').forEach((chk) => {
      chk.addEventListener('change', () => {
        const current = { ...(appState.mlLabCustomFlags || vision.flags) };
        const fn = chk.getAttribute('data-paw-flag');
        current[fn] = chk.checked ? 1 : 0;
        appState.mlLabCustomFlags = current;
        recomputeAndRenderResults();
      });
    });

    resultsPane.querySelector('#lab-sponsor-bundle-btn')?.addEventListener('click', () => {
      actions.openCheckout({
        petId: 'ml-lab-custom',
        petName: appState.mlLabProfile.Name || 'Custom Rescue Pet',
        shelterName: 'Verified Malaysian Shelter Partner',
        itemKey: 'custom_bundle',
        itemLabel: 'Custom care-pool clinic bundle',
        amountRm: cfSelected.costRm,
        daysSaved: cfSelected.daysSaved
      });
    });
  }

  function attachFormListeners() {
    const form = container.querySelector('#ml-lab-form');
    const typeSelect = container.querySelector('#f-type');
    const breedSelect = container.querySelector('#f-breed1');

    typeSelect?.addEventListener('change', () => {
      const nextType = Number(typeSelect.value);
      appState.mlLabProfile.Type = nextType;
      const nextBreeds = BREED_OPTIONS[nextType] || BREED_OPTIONS[1];
      appState.mlLabProfile.Breed1 = nextBreeds[0].id;
      if (breedSelect) {
        breedSelect.innerHTML = nextBreeds.map((b) => `<option value="${b.id}">${b.name}</option>`).join('');
      }
      if (!appState.mlLabUploadedImg && !appState.mlLabPresetId && !appState.mlLabPetId) paintPreviewCanvas();
      recomputeAndRenderResults();
    });

    form?.addEventListener('input', (e) => {
      const target = e.target;
      if (!target.name) return;
      const numericFields = new Set([
        'Type', 'Age', 'Breed1', 'Gender', 'Color1',
        'MaturitySize', 'FurLength', 'Vaccinated', 'Dewormed',
        'Sterilized', 'Health', 'Quantity', 'Fee', 'PhotoAmt', 'State'
      ]);
      appState.mlLabProfile[target.name] = numericFields.has(target.name)
        ? Number(target.value)
        : target.value;

      if (target.name === 'Color1' && !appState.mlLabUploadedImg && !appState.mlLabPresetId && !appState.mlLabPetId) {
        const col = COLOR_OPTIONS.find((c) => c.id === Number(target.value));
        if (col) appState.mlLabVisual.coat = col.hex;
        paintPreviewCanvas();
      }
      recomputeAndRenderResults();
    });

    container.querySelector('#ml-photo-upload')?.addEventListener('change', async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      try {
        const { img } = await loadFileToImage(file);
        appState.mlLabUploadedImg = img;
        appState.mlLabUploadedName = file.name;
        appState.mlLabCustomFlags = null;
        const lbl = container.querySelector('#upload-status-label');
        if (lbl) lbl.textContent = `Loaded fresh local file: ${file.name} (${img.naturalWidth}x${img.naturalHeight}px)`;
        paintPreviewCanvas();
        recomputeAndRenderResults();
      } catch (err) {
        actions.showToast(sanitizeText(err.message));
      }
    });

    container.querySelectorAll('[data-preset-id]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const pid = btn.getAttribute('data-preset-id');
        const preset = ML_LAB_PRESETS.find((pr) => pr.id === pid);
        if (!preset) return;
        appState.mlLabProfile = { ...preset.profile };
        appState.mlLabVisual = { ...preset.visual };
        appState.mlLabPresetId = preset.id;
        appState.mlLabPetId = null;
        appState.mlLabUploadedImg = null;
        appState.mlLabUploadedName = '';
        appState.mlLabCustomFlags = null;
        renderInitialLayout();
      });
    });
  }

  renderInitialLayout();
}

function renderDiagnosticBar(label, score, testId) {
  const color = score >= 68 ? 'var(--accent)' : score >= 42 ? 'var(--ink-secondary)' : 'var(--status-bad)';
  return `
    <div class="metric-bar-row">
      <div class="metric-bar-header">
        <span>${label}</span>
        <span class="mono-num" data-testid="${testId}">${score}/100</span>
      </div>
      <div class="metric-bar-track">
        <div class="metric-bar-fill" style="width:${score}%;background:${color};"></div>
      </div>
    </div>
  `;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function escapeAttr(str) {
  return escapeHtml(str).replace(/"/g, '&quot;');
}
