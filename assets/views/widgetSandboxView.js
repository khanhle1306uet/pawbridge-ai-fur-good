// Tab 4: One-Line Drop-In Web Component Sandbox (<pawbridge-widget>)
// Demonstrates zero-rewrite Shadow DOM embed onto an existing Malaysian rescue profile page

import { getStateName, getBreedName } from '../data/petfinderCodes.js';
import { renderPetStudioCanvas } from '../graphics/petArtEngine.js';
import { getPetImageSrc, getLoadedImage, drawImageCover } from '../graphics/assetStore.js';
import { analyzeCanvasPixels } from '../ml/visionAnalyzer.js';

export function renderWidgetSandboxView(container, appState, actions) {
  let selectedPetId = appState.widgetPetId || 'my-kopi-01';
  let lang = appState.widgetLang || 'en';
  let compact = appState.widgetCompact || false;
  const widgetEvents = [];

  function measureDefaultPhotoScore(pet) {
    const tmp = document.createElement('canvas');
    tmp.width = 240;
    tmp.height = 180;
    const ctx = tmp.getContext('2d');
    const preloaded = getLoadedImage(getPetImageSrc(pet.id));
    if (!preloaded || !drawImageCover(ctx, preloaded, 240, 180)) {
      renderPetStudioCanvas(tmp, { Type: pet.Type, seed: pet.id, visual: pet.visualPreset });
    }
    return analyzeCanvasPixels(tmp).compositeReadiness;
  }

  let customPhotoScore = measureDefaultPhotoScore(
    appState.catalog.find((p) => p.id === selectedPetId) || appState.catalog[0]
  );

  function draw() {
    const pet = appState.catalog.find((p) => p.id === selectedPetId) || appState.catalog[0];
    const speciesStr = Number(pet.Type) === 2 ? 'Cat' : 'Dog';
    const stateStr = getStateName(pet.State);
    const photoUrl = getPetImageSrc(pet.id);

    const embedSnippet = `<script src="./pawbridge-widget.js" defer></script>

<pawbridge-widget
  pet-id="${pet.id}"
  pet-name="${pet.name}"
  species="${speciesStr}"
  age-months="${pet.Age}"
  state="${stateStr}"
  vaccinated="${pet.Vaccinated}"
  dewormed="${pet.Dewormed}"
  sterilized="${pet.Sterilized}"
  health="${pet.Health}"
  photo-score="${customPhotoScore}"
  guardian-filled="${pet.guardianCircle.filledSlots}"
  photo-url="${photoUrl}"
  lang="${lang}"${compact ? '\n  compact="true"' : ''}
></pawbridge-widget>`;

    container.innerHTML = `
      <header class="page-header">
        <div class="page-header-copy">
          <h1 class="page-title">One-line shelter web component</h1>
          <p class="page-subhead">
            Existing rescue portals and shelter websites can mount itemized veterinary micro-baskets and 5-guardian circles with one static script tag and Shadow DOM style isolation.
          </p>
        </div>
        <div class="page-header-stats">
          <div class="stat-pair">
            <span class="stat-label">Standalone bundle</span>
            <span class="stat-value">~20 KB raw &middot; Zero deps</span>
          </div>
          <div class="stat-pair">
            <span class="stat-label">Style boundary</span>
            <span class="stat-value">Open Shadow DOM</span>
          </div>
        </div>
      </header>

      <div class="grid-sidebar-left">
        <div class="card">
          <h2 class="panel-title" style="margin-bottom:16px;">1. Live attribute controls</h2>
          <div class="form-grid" style="margin-bottom:16px;">
            <div class="field-group full">
              <label class="field-label" for="ws-pet-select">Host listing profile</label>
              <select class="field-select" id="ws-pet-select" data-testid="widget-pet-select">
                ${appState.catalog
                  .map(
                    (p) =>
                      `<option value="${p.id}" ${p.id === pet.id ? 'selected' : ''}>${p.name} (${getStateName(p.State)} · ${
                        Number(p.Type) === 2 ? 'Cat' : 'Dog'
                      }, ${p.Age}m)</option>`
                  )
                  .join('')}
              </select>
            </div>

            <div class="field-group">
              <label class="field-label" for="ws-lang-select">Widget language</label>
              <select class="field-select" id="ws-lang-select" data-testid="widget-lang-select">
                <option value="en" ${lang === 'en' ? 'selected' : ''}>English (EN)</option>
                <option value="bm" ${lang === 'bm' ? 'selected' : ''}>Bahasa Malaysia (BM)</option>
              </select>
            </div>

            <div class="field-group">
              <label class="field-label" for="ws-mode-select">Layout density</label>
              <select class="field-select" id="ws-mode-select">
                <option value="full" ${!compact ? 'selected' : ''}>Full card</option>
                <option value="compact" ${compact ? 'selected' : ''}>Compact sidebar</option>
              </select>
            </div>

            <div class="field-group full">
              <label class="field-label" for="ws-photo-range">
                Photo readiness attribute: <span class="mono-num" id="ws-photo-val">${customPhotoScore}/100</span>
              </label>
              <input type="range" id="ws-photo-range" min="15" max="95" value="${customPhotoScore}" style="width:100%;" />
            </div>
          </div>

          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
            <span class="field-label">Embed snippet</span>
            <button type="button" class="btn btn-outline btn-sm" id="copy-snippet-btn" data-testid="copy-snippet-btn">
              Copy snippet
            </button>
          </div>
          <pre style="background:#1F1B16;color:#EFE9DF;padding:12px 16px;border-radius:8px;font-size:12px;line-height:1.5;overflow-x:auto;margin:0 0 16px;font-family:var(--font-mono);">${escapeHtml(embedSnippet)}</pre>

          <div class="field-label" style="margin-bottom:6px;">CustomEvent log (<code>pawbridge-sponsor</code>)</div>
          <div id="widget-event-log" class="mono-num surface-inset" style="padding:12px;font-size:12px;min-height:48px;color:var(--ink-secondary);">
            ${
              widgetEvents.length === 0
                ? 'Select any micro-basket inside the widget preview to inspect the emitted event payload'
                : widgetEvents.map((ev) => `<div>${escapeHtml(ev)}</div>`).join('')
            }
          </div>
        </div>

        <div class="card" style="background:var(--bg-page);border-color:var(--border-strong);">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;padding-bottom:12px;margin-bottom:20px;border-bottom:1px solid var(--border-hairline);">
            <span class="stat-label">Simulated external shelter pet listing page</span>
            <span class="status-tag">Host CSS isolated via Shadow DOM</span>
          </div>

          <div style="display:grid;grid-template-columns:200px minmax(0,1fr);gap:20px;align-items:start;margin-bottom:20px;">
            <img
              src="${photoUrl}"
              alt="${pet.name} rescue listing portrait"
              width="400"
              height="300"
              style="width:100%;aspect-ratio:4/3;object-fit:cover;border-radius:8px;border:1px solid var(--border-hairline);display:block;"
            />
            <div style="display:flex;flex-direction:column;gap:6px;">
              <span class="stat-label">Adoptable rescue profile</span>
              <h2 class="pet-card-title">${pet.name}</h2>
              <div style="font-size:13px;color:var(--ink-secondary);">
                ${getBreedName(pet.Type, pet.Breed1)} &middot; ${stateStr} &middot; ${pet.shelterName}
              </div>
              <p style="font-size:14px;color:var(--ink-primary);line-height:1.55;">
                ${String(pet.Description || '').replace(/!/g, '.')}
              </p>
            </div>
          </div>

          <pawbridge-widget
            id="live-demo-widget"
            data-testid="live-demo-widget"
            pet-id="${pet.id}"
            pet-name="${pet.name}"
            species="${speciesStr}"
            age-months="${pet.Age}"
            state="${stateStr}"
            vaccinated="${pet.Vaccinated}"
            dewormed="${pet.Dewormed}"
            sterilized="${pet.Sterilized}"
            health="${pet.Health}"
            photo-score="${customPhotoScore}"
            guardian-filled="${pet.guardianCircle.filledSlots}"
            photo-url="${photoUrl}"
            lang="${lang}"
            compact="${compact ? 'true' : 'false'}"
          ></pawbridge-widget>
        </div>
      </div>
    `;

    const widgetEl = container.querySelector('#live-demo-widget');
    widgetEl?.addEventListener('pawbridge-sponsor', (ev) => {
      const d = ev.detail;
      const line = `[${new Date().toLocaleTimeString()}] pawbridge-sponsor pet="${d.petName}" item="${d.itemKey}" RM=${d.amountRm} (covers RM ${d.deficitCoveredRm ?? d.amountRm} vet deficit)`;
      widgetEvents.unshift(line);
      if (widgetEvents.length > 4) widgetEvents.pop();
      const logBox = container.querySelector('#widget-event-log');
      if (logBox) {
        logBox.innerHTML = widgetEvents.map((l) => `<div>${escapeHtml(l)}</div>`).join('');
      }
    });

    container.querySelector('#ws-pet-select')?.addEventListener('change', (e) => {
      selectedPetId = e.target.value;
      appState.widgetPetId = selectedPetId;
      const chosen = appState.catalog.find((p) => p.id === selectedPetId);
      customPhotoScore = chosen ? measureDefaultPhotoScore(chosen) : 46;
      draw();
    });

    container.querySelector('#ws-lang-select')?.addEventListener('change', (e) => {
      lang = e.target.value;
      appState.widgetLang = lang;
      draw();
    });

    container.querySelector('#ws-mode-select')?.addEventListener('change', (e) => {
      compact = e.target.value === 'compact';
      appState.widgetCompact = compact;
      draw();
    });

    container.querySelector('#ws-photo-range')?.addEventListener('input', (e) => {
      customPhotoScore = Number(e.target.value);
      const lbl = container.querySelector('#ws-photo-val');
      if (lbl) lbl.textContent = `${customPhotoScore}/100`;
      widgetEl?.setAttribute('photo-score', String(customPhotoScore));
    });

    container.querySelector('#copy-snippet-btn')?.addEventListener('click', async () => {
      if (navigator.clipboard?.writeText) {
        try {
          await navigator.clipboard.writeText(embedSnippet);
          actions.showToast('Copied pawbridge-widget embed snippet');
          return;
        } catch {
          // fallback below
        }
      }
      actions.showToast('Embed snippet ready to copy from code block');
    });
  }

  draw();
}

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}
