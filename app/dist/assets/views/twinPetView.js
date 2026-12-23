// Tab 3: Twin-Pet Wellness Pass & Photo Composition Coach
// Pairs domestic pet owners with a waiting Malaysian shelter twin and renders a cotton-paper emergency ID card

import { MALAYSIA_STATES, COLOR_OPTIONS, getStateName, getBreedName } from '../data/petfinderCodes.js';
import { renderPetStudioCanvas } from '../graphics/petArtEngine.js';
import {
  STATIC_ASSETS,
  getPetImageSrc,
  getLoadedImage,
  drawImageCover
} from '../graphics/assetStore.js';
import { analyzeCanvasPixels, loadFileToImage } from '../ml/visionAnalyzer.js';
import { runFullPawBridgeInference, getFxRateMyrPerUsd } from '../ml/modelRunner.js';

function sanitizeCopy(str) {
  return String(str || '').replace(/!/g, '');
}

function matchShelterTwin(ownerPet, catalog) {
  const candidates = catalog.filter((c) => c.Age >= 12 || c.Vaccinated !== 1 || c.Health > 1);
  let best = { pet: candidates[0] || catalog[0], matchPct: 82, reasons: ['Shared species kinship'] };
  let bestScore = -1;

  for (const cand of candidates) {
    let score = 48;
    const reasons = [];
    if (Number(cand.Type) === Number(ownerPet.Type)) {
      score += 24;
      reasons.push(Number(cand.Type) === 2 ? 'Shared feline kinship' : 'Shared canine kinship');
    }
    if (Number(cand.Color1) === Number(ownerPet.Color1)) {
      score += 14;
      reasons.push('Matching coat color');
    }
    if (Number(cand.State) === Number(ownerPet.State)) {
      score += 9;
      reasons.push(`Same state (${getStateName(cand.State)})`);
    }
    if (Math.abs(Number(cand.Age) - Number(ownerPet.Age)) <= 36) {
      score += 7;
      reasons.push('Matched life-stage ration tier');
    }
    if (cand.Health >= 2 || cand.Vaccinated !== 1) {
      score += 6;
      reasons.push('Active veterinary deficit');
    }

    if (score > bestScore) {
      bestScore = Math.min(98, score);
      best = { pet: cand, matchPct: Math.min(98, score), reasons };
    }
  }
  return best;
}

function drawOwnerPortraitToCanvas(canvas, owner) {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (owner.uploadedImg && drawImageCover(ctx, owner.uploadedImg, canvas.width, canvas.height)) {
    return;
  }
  if (!owner.customSynthetic) {
    const src = owner.sunlitRetake ? STATIC_ASSETS.ownerAfter : STATIC_ASSETS.ownerBefore;
    const preloaded = getLoadedImage(src);
    if (preloaded) {
      ctx.save();
      if (!owner.sunlitRetake) {
        ctx.filter = 'brightness(0.62) contrast(0.84) blur(1.5px)';
      }
      const ok = drawImageCover(ctx, preloaded, canvas.width, canvas.height);
      ctx.restore();
      if (ok) {
        return;
      }
    }
  }
  renderPetStudioCanvas(canvas, {
    Type: owner.Type,
    seed: owner.name,
    visual: owner.sunlitRetake
      ? { ...owner.visual, brightness: 0.84, blur: 0.12, framing: 0.92, warmth: 0.22 }
      : owner.visual
  });
}

function renderWellnessPassportCanvas(canvas, ownerPet, vision, twinMatch) {
  if (!canvas) return;
  canvas.width = 660;
  canvas.height = 360;
  const ctx = canvas.getContext('2d');

  // Cotton-paper background & crisp #1F513F clinic rule
  ctx.fillStyle = '#F7F4EE';
  ctx.fillRect(0, 0, 660, 360);

  ctx.fillStyle = '#FDFBF7';
  ctx.fillRect(14, 14, 632, 332);

  ctx.strokeStyle = '#1F513F';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(20, 20, 620, 320);

  ctx.fillStyle = '#1F513F';
  ctx.font = '400 22px Newsreader, Georgia, serif';
  ctx.fillText('PawBridge twin-pet wellness and emergency ID card', 38, 54);

  ctx.fillStyle = '#7B7266';
  ctx.font = '400 11.5px "IBM Plex Mono", Consolas, monospace';
  ctx.fillText('Digital owner credential · Save to phone or print for carrier', 38, 74);

  ctx.strokeStyle = 'rgba(31, 27, 22, 0.10)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(38, 88);
  ctx.lineTo(622, 88);
  ctx.stroke();

  // Pet portrait inset
  const subCanvas = document.createElement('canvas');
  subCanvas.width = 160;
  subCanvas.height = 160;
  drawOwnerPortraitToCanvas(subCanvas, ownerPet);
  ctx.drawImage(subCanvas, 38, 104, 152, 152);
  ctx.strokeStyle = 'rgba(31, 27, 22, 0.14)';
  ctx.lineWidth = 1;
  ctx.strokeRect(38, 104, 152, 152);

  ctx.fillStyle = '#1F1B16';
  ctx.font = '400 24px Newsreader, Georgia, serif';
  ctx.fillText(ownerPet.name || 'Teh Oyen', 212, 126);

  ctx.font = '400 13px "Instrument Sans", Segoe UI, sans-serif';
  ctx.fillStyle = '#5E554A';
  const spLabel = Number(ownerPet.Type) === 2 ? 'Cat' : 'Dog';
  ctx.fillText(`Species: ${spLabel}  ·  Age: ${ownerPet.Age} months  ·  State: ${getStateName(ownerPet.State)}`, 212, 152);
  ctx.fillText(`Emergency clinic: ${ownerPet.vetClinic || 'Subang Jaya 24h Companion Vet'}`, 212, 174);
  ctx.fillText(`Portrait readiness: ${vision.compositeReadiness}/100 (sharpness ${vision.sharpnessScore}, exposure ${vision.brightnessScore})`, 212, 196);

  // Paired shelter twin ledger box
  ctx.fillStyle = '#EFE9DF';
  ctx.fillRect(212, 212, 410, 62);

  ctx.fillStyle = '#1F513F';
  ctx.font = '500 13px "Instrument Sans", Segoe UI, sans-serif';
  ctx.fillText(`Paired shelter twin (${twinMatch.matchPct}% kinship): ${twinMatch.pet.name}`, 226, 235);
  ctx.fillStyle = '#5E554A';
  ctx.font = '400 12px "Instrument Sans", Segoe UI, sans-serif';
  ctx.fillText(`Sanctuary: ${twinMatch.pet.shelterName} (${getStateName(twinMatch.pet.State)})`, 226, 256);

  ctx.fillStyle = '#1F513F';
  ctx.font = '400 12px "IBM Plex Mono", Consolas, monospace';
  ctx.fillText(
    `Tier: ${ownerPet.selectedTier === 'guardian' ? 'RM 15/mo Guardian twin pass' : 'RM 9.90/mo Essential twin pass'} · Direct clinic voucher`,
    38,
    316
  );
}

export function renderTwinPetView(container, appState, actions) {
  if (!appState.ownerPet) {
    appState.ownerPet = {
      name: 'Teh Oyen',
      Type: 2,
      Age: 48,
      Color1: 3,
      State: 41326,
      vetClinic: 'Subang Jaya 24h Companion Vet',
      selectedTier: 'essential',
      sunlitRetake: false,
      customSynthetic: false,
      uploadedImg: null,
      uploadedName: '',
      visual: {
        coat: '#DC8533',
        secondaryCoat: '#F7EBD6',
        eyeColor: '#6BA353',
        brightness: 0.44,
        blur: 1.6,
        contrast: 0.8,
        warmth: 0.04,
        framing: 0.62,
        stripes: true,
        collar: true
      }
    };
  }

  function draw() {
    const owner = appState.ownerPet;
    const fx = getFxRateMyrPerUsd();
    const twinMatch = matchShelterTwin(owner, appState.catalog);

    const tempOwnerCanvas = document.createElement('canvas');
    tempOwnerCanvas.width = 320;
    tempOwnerCanvas.height = 240;
    drawOwnerPortraitToCanvas(tempOwnerCanvas, owner);

    const ownerVision = analyzeCanvasPixels(tempOwnerCanvas);
    const twinMl = runFullPawBridgeInference(twinMatch.pet, null);

    const passRm = owner.selectedTier === 'guardian' ? 15 : 9.9;
    const passRmLabel = owner.selectedTier === 'guardian' ? 'RM 15' : 'RM 9.90';
    const passUsd = (passRm / fx).toFixed(2);
    const netClinicRm = Number((passRm - 0.35).toFixed(2));

    container.innerHTML = `
      <header class="page-header">
        <div class="page-header-copy">
          <h1 class="page-title">Twin-pet wellness pass and photo coach</h1>
          <p class="page-subhead">
            Check your own pet’s portrait lighting and download a printable emergency ID card while pairing your companion with a waiting Malaysian shelter twin whose clinic deficit your monthly pass funds.
          </p>
        </div>
        <div class="page-header-stats">
          <div class="stat-pair">
            <span class="stat-label">Digital allocation share</span>
            <span class="stat-value">96.5% net to clinic</span>
          </div>
          <div class="stat-pair">
            <span class="stat-label">Fulfillment</span>
            <span class="stat-value">Zero physical shipping</span>
          </div>
        </div>
      </header>

      <div class="grid-sidebar-left">
        <div class="card">
          <h2 class="panel-title" style="margin-bottom:16px;">1. Your companion and photo coach</h2>
          <canvas id="owner-pet-canvas" width="360" height="240" style="width:100%;height:auto;border-radius:8px;border:1px solid var(--border-hairline);display:block;margin-bottom:12px;background:var(--bg-raised);"></canvas>

          <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:16px;">
            <label class="btn btn-outline btn-sm" for="twin-photo-upload" style="flex:1;cursor:pointer;">
              <span>Upload your pet photo</span>
              <input id="twin-photo-upload" data-testid="twin-photo-upload" type="file" accept="image/*" style="display:none;" />
            </label>
            <button type="button" class="btn ${owner.sunlitRetake ? 'btn-primary' : 'btn-outline'} btn-sm" id="toggle-retake-btn" data-testid="toggle-retake-btn">
              ${owner.sunlitRetake ? 'Sunlit window retake active' : 'Preview sunlit window retake'}
            </button>
          </div>

          <div class="form-grid" style="margin-bottom:16px;">
            <div class="field-group">
              <label class="field-label" for="tw-name">Pet name</label>
              <input class="field-input" id="tw-name" type="text" value="${escapeAttr(owner.name)}" />
            </div>
            <div class="field-group">
              <label class="field-label" for="tw-species">Species</label>
              <select class="field-select" id="tw-species" data-testid="twin-species-select">
                <option value="2" ${Number(owner.Type) === 2 ? 'selected' : ''}>Cat</option>
                <option value="1" ${Number(owner.Type) === 1 ? 'selected' : ''}>Dog</option>
              </select>
            </div>
            <div class="field-group">
              <label class="field-label" for="tw-age">Age (months)</label>
              <input class="field-input mono-num" id="tw-age" type="number" min="1" max="240" value="${owner.Age}" />
            </div>
            <div class="field-group">
              <label class="field-label" for="tw-color">Coat color</label>
              <select class="field-select" id="tw-color">
                ${COLOR_OPTIONS.map((c) => `<option value="${c.id}" ${Number(owner.Color1) === c.id ? 'selected' : ''}>${c.name}</option>`).join('')}
              </select>
            </div>
            <div class="field-group full">
              <label class="field-label" for="tw-state">Malaysian state</label>
              <select class="field-select" id="tw-state">
                ${MALAYSIA_STATES.slice(0, 10).map((s) => `<option value="${s.id}" ${Number(owner.State) === s.id ? 'selected' : ''}>${s.name}</option>`).join('')}
              </select>
            </div>
          </div>

          <div class="surface-inset">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
              <span style="font-size:13px;font-weight:500;color:var(--ink-primary);">Portrait readiness score</span>
              <span class="status-tag status-tag-accent mono-num" data-testid="owner-photo-score">${ownerVision.compositeReadiness}/100</span>
            </div>
            <ul style="margin:0;padding-left:18px;font-size:13px;color:var(--ink-secondary);display:flex;flex-direction:column;gap:6px;line-height:1.5;">
              ${ownerVision.coachingTips.map((t) => `<li><strong style="font-weight:500;color:var(--ink-primary);">${sanitizeCopy(t.metric)}:</strong> ${sanitizeCopy(t.tip)}</li>`).join('')}
            </ul>
          </div>
        </div>

        <div style="display:flex;flex-direction:column;gap:24px;">
          <div class="card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;margin-bottom:16px;">
              <h2 class="panel-title">2. ${escapeHtml(owner.name)}’s waiting shelter twin: ${twinMatch.pet.name}</h2>
              <span class="status-tag status-tag-accent mono-num" data-testid="twin-match-pct">${twinMatch.matchPct}% kinship match</span>
            </div>

            <div style="display:grid;grid-template-columns:180px minmax(0,1fr);gap:16px;align-items:center;margin-bottom:20px;">
              <canvas id="shelter-twin-canvas" width="240" height="180" style="width:100%;height:auto;border-radius:8px;border:1px solid var(--border-hairline);display:block;background:var(--bg-raised);"></canvas>
              <div style="display:flex;flex-direction:column;gap:8px;">
                <div style="font-size:13px;color:var(--ink-secondary);">
                  <strong style="font-weight:500;color:var(--ink-primary);">${twinMatch.pet.shelterName}</strong> (${getStateName(twinMatch.pet.State)}) &middot; ${getBreedName(twinMatch.pet.Type, twinMatch.pet.Breed1)}
                </div>
                <p style="font-size:14px;color:var(--ink-primary);line-height:1.5;">${sanitizeCopy(twinMatch.pet.tagline)}</p>
                <div style="display:flex;flex-wrap:wrap;gap:6px;">
                  ${twinMatch.reasons.map((r) => `<span class="status-tag">${r}</span>`).join('')}
                  <span class="status-tag status-tag-bad">Unfunded vet and feed gap: RM ${twinMl.careDeficit.totalRm}</span>
                </div>
              </div>
            </div>

            <div style="display:grid;grid-template-columns:140px minmax(0,1fr);gap:16px;align-items:center;padding:16px 0;border-top:1px solid var(--border-hairline);border-bottom:1px solid var(--border-hairline);margin-bottom:16px;">
              <img
                src="${STATIC_ASSETS.vetVoucher}"
                alt="Partner clinic voucher card and brass tag"
                width="280"
                height="210"
                loading="lazy"
                style="width:100%;height:auto;display:block;border-radius:8px;border:1px solid var(--border-hairline);object-fit:cover;"
              />
              <div class="grid-2" style="gap:12px;">
                <label style="padding:12px;border-radius:8px;cursor:pointer;background:${owner.selectedTier === 'essential' ? 'var(--accent-tint)' : 'var(--bg-page)'};border:1px solid ${owner.selectedTier === 'essential' ? 'var(--accent)' : 'var(--border-hairline)'};display:flex;flex-direction:column;gap:4px;">
                  <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                    <span style="font-size:13px;font-weight:500;"><input type="radio" name="twin-tier" value="essential" ${owner.selectedTier === 'essential' ? 'checked' : ''} style="accent-color:var(--accent);" /> Essential pass</span>
                    <span class="mono-num" style="font-size:13px;font-weight:500;color:var(--accent);">RM 9.90/mo</span>
                  </div>
                  <span style="font-size:12px;color:var(--ink-secondary);line-height:1.45;">
                    (~$${(9.9 / fx).toFixed(2)} USD) Covers 3.5 days of recovery ration and vaccine reserve for ${twinMatch.pet.name}
                  </span>
                </label>

                <label style="padding:12px;border-radius:8px;cursor:pointer;background:${owner.selectedTier === 'guardian' ? 'var(--accent-tint)' : 'var(--bg-page)'};border:1px solid ${owner.selectedTier === 'guardian' ? 'var(--accent)' : 'var(--border-hairline)'};display:flex;flex-direction:column;gap:4px;">
                  <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                    <span style="font-size:13px;font-weight:500;"><input type="radio" name="twin-tier" value="guardian" ${owner.selectedTier === 'guardian' ? 'checked' : ''} style="accent-color:var(--accent);" /> Guardian pass</span>
                    <span class="mono-num" style="font-size:13px;font-weight:500;color:var(--accent);">RM 15/mo</span>
                  </div>
                  <span style="font-size:12px;color:var(--ink-secondary);line-height:1.45;">
                    (~$${(15 / fx).toFixed(2)} USD) Co-funds monthly sterilization share and quarterly clinic checkups
                  </span>
                </label>
              </div>
            </div>

            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
              <span style="font-size:13px;color:var(--ink-secondary);">
                <strong class="mono-num" style="font-weight:500;color:var(--ink-primary);">RM ${netClinicRm.toFixed(2)}/mo</strong> (~$${passUsd} USD gross) credits ${twinMatch.pet.name}’s verified clinic ledger
              </span>
              <button type="button" class="btn btn-primary" id="activate-twin-pass-btn" data-testid="activate-twin-pass-btn">
                Activate twin-pet pass (${passRmLabel})
              </button>
            </div>
          </div>

          <div class="card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;margin-bottom:16px;">
              <h2 class="panel-title">3. Printable digital wellness and emergency ID card</h2>
              <button type="button" class="btn btn-outline btn-sm" id="download-passport-btn" data-testid="download-passport-btn">
                Download PNG card
              </button>
            </div>
            <canvas id="wellness-passport-canvas" style="width:100%;height:auto;border-radius:8px;border:1px solid var(--border-hairline);display:block;"></canvas>
          </div>
        </div>
      </div>
    `;

    const ownerCanvas = container.querySelector('#owner-pet-canvas');
    drawOwnerPortraitToCanvas(ownerCanvas, owner);

    const twinCanvas = container.querySelector('#shelter-twin-canvas');
    if (twinCanvas) {
      const tCtx = twinCanvas.getContext('2d');
      const twinImg = getLoadedImage(getPetImageSrc(twinMatch.pet.id));
      if (!twinImg || !drawImageCover(tCtx, twinImg, twinCanvas.width, twinCanvas.height)) {
        renderPetStudioCanvas(twinCanvas, {
          Type: twinMatch.pet.Type,
          seed: twinMatch.pet.id,
          visual: twinMatch.pet.visualPreset
        });
      }
    }

    const passportCanvas = container.querySelector('#wellness-passport-canvas');
    renderWellnessPassportCanvas(passportCanvas, owner, ownerVision, twinMatch);

    container.querySelector('#toggle-retake-btn')?.addEventListener('click', () => {
      owner.sunlitRetake = !owner.sunlitRetake;
      owner.uploadedImg = null;
      draw();
    });

    container.querySelector('#twin-photo-upload')?.addEventListener('change', async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      try {
        const { img } = await loadFileToImage(file);
        owner.uploadedImg = img;
        owner.uploadedName = file.name;
        draw();
      } catch (err) {
        actions.showToast(sanitizeCopy(err.message));
      }
    });

    container.querySelector('#tw-name')?.addEventListener('input', (e) => {
      owner.name = e.target.value;
      renderWellnessPassportCanvas(passportCanvas, owner, ownerVision, twinMatch);
    });

    container.querySelector('#tw-species')?.addEventListener('change', (e) => {
      owner.Type = Number(e.target.value);
      owner.customSynthetic = Number(owner.Type) !== 2;
      owner.uploadedImg = null;
      draw();
    });

    container.querySelector('#tw-age')?.addEventListener('change', (e) => {
      owner.Age = Number(e.target.value);
      draw();
    });

    container.querySelector('#tw-color')?.addEventListener('change', (e) => {
      owner.Color1 = Number(e.target.value);
      const col = COLOR_OPTIONS.find((c) => c.id === owner.Color1);
      if (col) owner.visual.coat = col.hex;
      owner.customSynthetic = !(Number(owner.Type) === 2 && Number(owner.Color1) === 3);
      owner.uploadedImg = null;
      draw();
    });

    container.querySelector('#tw-state')?.addEventListener('change', (e) => {
      owner.State = Number(e.target.value);
      draw();
    });

    container.querySelectorAll('input[name="twin-tier"]').forEach((r) => {
      r.addEventListener('change', (e) => {
        owner.selectedTier = e.target.value;
        draw();
      });
    });

    container.querySelector('#download-passport-btn')?.addEventListener('click', () => {
      const link = document.createElement('a');
      link.download = `pawbridge-wellness-card-${(owner.name || 'pet').toLowerCase().replace(/\s+/g, '-')}.png`;
      link.href = passportCanvas.toDataURL('image/png');
      link.click();
    });

    container.querySelector('#activate-twin-pass-btn')?.addEventListener('click', () => {
      actions.openCheckout({
        petId: twinMatch.pet.id,
        petName: twinMatch.pet.name,
        shelterName: twinMatch.pet.shelterName,
        itemKey: 'twin_pass',
        itemLabel: `${owner.selectedTier === 'guardian' ? 'Guardian' : 'Essential'} twin-pet monthly pass (paired with ${owner.name})`,
        amountRm: passRm,
        daysSaved: owner.selectedTier === 'guardian' ? 14.5 : 9.8
      });
    });
  }

  draw();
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
