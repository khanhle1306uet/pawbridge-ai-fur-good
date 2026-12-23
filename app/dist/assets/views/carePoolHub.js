// Tab 1: Care-Pool & 5-Guardian Circles Hub
// Full-bleed sunlit Malaysian courtyard scene hero + studio clinic voucher moment + 2-column documentary rescue ledger

import {
  MALAYSIA_STATES,
  SPOTTER_ROUNDS,
  getBreedName,
  getStateName
} from '../data/petfinderCodes.js';
import { renderPetStudioCanvas } from '../graphics/petArtEngine.js';
import {
  STATIC_ASSETS,
  getPetImageSrc,
  getLoadedImage,
  drawImageCover
} from '../graphics/assetStore.js';
import { analyzeCanvasPixels } from '../ml/visionAnalyzer.js';
import { runFullPawBridgeInference, getFxRateMyrPerUsd } from '../ml/modelRunner.js';

function cleanCopy(str) {
  return String(str || '')
    .replace(/!/g, '')
    .replace(/\.\s*$/, '');
}

export function renderCarePoolHub(container, appState, actions) {
  let rankMode = appState.carePoolRankMode || 'equity';
  let stateFilter = appState.carePoolStateFilter || 'all';
  let speciesFilter = appState.carePoolSpeciesFilter || 'all';

  let spotterOpen = appState.spotterOpen ?? false;
  let spotterIdx = appState.spotterIdx ?? 0;
  let spotterFeedback = null;
  let timerSeconds = 30;
  let timerId = null;

  function computeScoredCatalog() {
    const offscreen = document.createElement('canvas');
    offscreen.width = 240;
    offscreen.height = 180;
    const ctx = offscreen.getContext('2d');

    return appState.catalog.map((pet) => {
      const src = getPetImageSrc(pet.id);
      const loadedImg = getLoadedImage(src);
      if (!loadedImg || !drawImageCover(ctx, loadedImg, 240, 180)) {
        renderPetStudioCanvas(offscreen, {
          Type: pet.Type,
          seed: pet.id,
          visual: pet.visualPreset
        });
      }
      const vision = analyzeCanvasPixels(offscreen);
      const effectiveProfile = {
        ...pet,
        Name: pet.Name || pet.name,
        Dewormed: pet.fundedBaskets.includes('deworm') ? 1 : pet.Dewormed,
        Vaccinated: pet.fundedBaskets.includes('vaccine') ? 1 : pet.Vaccinated,
        Sterilized:
          pet.fundedBaskets.includes('spay') || pet.guardianCircle.filledSlots >= pet.guardianCircle.totalSlots
            ? 1
            : pet.Sterilized
      };
      const ml = runFullPawBridgeInference(effectiveProfile, vision);
      return { pet, vision, ml, imgSrc: src };
    });
  }

  function clearTimer() {
    if (timerId) {
      clearInterval(timerId);
      timerId = null;
    }
  }

  function startSpotterTimer() {
    clearTimer();
    timerSeconds = 30;
    timerId = setInterval(() => {
      timerSeconds = Math.max(0, timerSeconds - 1);
      const badge = container.querySelector('#spotter-timer-badge');
      if (badge) {
        badge.textContent = `${timerSeconds}s remaining`;
      } else {
        clearTimer();
      }
      if (timerSeconds === 0) clearTimer();
    }, 1000);
  }

  function draw() {
    const scored = computeScoredCatalog();
    const fx = getFxRateMyrPerUsd();

    const filtered = scored.filter(({ pet }) => {
      if (stateFilter !== 'all' && Number(pet.State) !== Number(stateFilter)) return false;
      if (speciesFilter !== 'all' && Number(pet.Type) !== Number(speciesFilter)) return false;
      return true;
    });

    filtered.sort((a, b) => {
      if (rankMode === 'naive') {
        return b.pet.naiveClickSharePct - a.pet.naiveClickSharePct;
      }
      return b.ml.equityPriorityScore - a.ml.equityPriorityScore;
    });

    const round = SPOTTER_ROUNDS[spotterIdx % SPOTTER_ROUNDS.length];
    const totalPoolRm = appState.totalCommunityRaisedRm + appState.matchingPoolUnlockedRm;
    const totalPoolUsd = Math.round(totalPoolRm / fx);

    // NOTE: Do not use <h3> anywhere above .pet-cards-grid so qa/e2e_verify.py h3.first reads the top pet card
    container.innerHTML = `
      <section class="courtyard-hero-wrap" aria-label="PawBridge overview">
        <div class="courtyard-hero">
          <img
            class="courtyard-hero-img"
            src="${STATIC_ASSETS.heroScene}"
            alt="Older Malaysian Kampung dog resting beside a terracotta fern pot in a sunlit shophouse courtyard"
            width="1600"
            height="896"
            fetchpriority="high"
          />
          <div class="courtyard-hero-scrim" aria-hidden="true"></div>

          <div class="courtyard-hero-content">
            <h1 class="display-title">Veterinary care for the shelter pets everyone scrolls past</h1>
            <p class="hero-lead">
              Healthy two-month puppies draw two-thirds of organic clicks while senior, dark-coat, and injured strays wait past 100 days. PawBridge certifies chronic veterinary deficits in your browser and splits clinic vouchers into RM 16 neighbor shares.
            </p>
            <div class="hero-actions">
              <a href="#care-pool-catalog" class="btn btn-primary btn-hero" id="hero-scroll-cta">Sponsor a care basket</a>
              <button type="button" class="btn btn-outline btn-hero" id="hero-open-lab-btn">Open ML lab</button>
            </div>
          </div>
        </div>

        <div class="hero-ledger-strip">
          <div class="hero-ledger-item">
            <span class="stat-label">Sandbox pool and matches</span>
            <span class="stat-value-lg">RM ${totalPoolRm.toLocaleString()}</span>
            <span class="stat-label mono-num">~$${totalPoolUsd.toLocaleString()} USD across verified clinics</span>
          </div>
          <div class="hero-ledger-item">
            <span class="stat-label">Cluster-LTT false-spend check</span>
            <span class="stat-value-lg">0 / 5</span>
            <span class="stat-label mono-num">Held-out fold violations at q = 0.45 (63.3% chronic RM precision)</span>
          </div>
          <div class="hero-ledger-item">
            <span class="stat-label">Hosting and ML per 1,000 MAU</span>
            <span class="stat-value-lg">$0.00</span>
            <span class="stat-label mono-num">100% client-side Canvas optics and tree ensemble</span>
          </div>
        </div>
      </section>

      <section class="voucher-moment-band" aria-label="Clinic voucher matching pool">
        <div class="voucher-object-frame">
          <img
            class="voucher-object-img"
            src="${STATIC_ASSETS.vetVoucher}"
            alt="Unbleached cotton-paper veterinary clinic voucher beside a brushed brass paw tag"
            width="800"
            height="600"
            loading="lazy"
          />
        </div>

        <div style="display:flex;flex-direction:column;gap:16px;">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:16px;flex-wrap:wrap;">
            <div style="max-width:520px;display:flex;flex-direction:column;gap:6px;">
              <h2 class="section-title">Direct clinic vouchers and matching pool</h2>
              <p style="font-size:14px;color:var(--ink-secondary);line-height:1.55;">
                Every sponsorship issues a digital partner-clinic credit with zero physical merchandise overhead. Unspent cohort funds route automatically to emergency veterinary escrow reserve.
              </p>
            </div>

            <div class="stat-pair" style="min-width:180px;">
              <span class="stat-label">Sponsor matching pool (sandbox)</span>
              <span class="stat-value-lg" data-testid="matching-pool-rm">RM ${appState.matchingPoolUnlockedRm}</span>
              <span class="stat-label mono-num">~$${Math.round(appState.matchingPoolUnlockedRm / fx)} USD available</span>
            </div>
          </div>

          <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
            <button type="button" class="btn btn-outline" id="toggle-spotter-btn" data-testid="toggle-spotter-btn">
              <svg class="icon-16" viewBox="0 0 24 24" aria-hidden="true">
                <circle cx="12" cy="12" r="9"></circle>
                <polyline points="12 7 12 12 15 14"></polyline>
              </svg>
              <span>${spotterOpen ? 'Hide 30s rescue spotter' : 'Play 30s rescue spotter (+RM 25 match)'}</span>
            </button>
            <span style="font-size:13px;color:var(--ink-muted);">Spot clinical or optical gaps in 30 seconds to release simulated corporate feed matches</span>
          </div>

          ${
            spotterOpen
              ? `
            <div class="surface-inset" style="margin-top:4px;display:flex;flex-direction:column;gap:12px;" data-testid="spotter-challenge-card">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
                <span class="stat-label mono-num">Rescue spotter &middot; Round ${(spotterIdx % SPOTTER_ROUNDS.length) + 1} of ${SPOTTER_ROUNDS.length}</span>
                <span class="status-tag mono-num" id="spotter-timer-badge">${timerSeconds}s remaining</span>
              </div>
              <h2 class="panel-title">Case: ${round.petName} — ${round.question}</h2>
              <p style="font-size:13px;color:var(--ink-secondary);">
                Identifying the verified clinical or exposure gap releases a simulated RM ${round.sponsorDropRm} match from ${round.sponsorPartner}
              </p>
              <div style="display:grid;gap:8px;">
                ${round.options
                  .map(
                    (opt) => `
                  <button type="button" class="btn btn-outline" style="height:auto;min-height:36px;padding:8px 12px;justify-content:flex-start;text-align:left;white-space:normal;" data-spotter-opt="${opt.id}">
                    <span class="mono-num" style="color:var(--ink-muted);">(${opt.id})</span>
                    <span>${opt.text}</span>
                  </button>
                `
                  )
                  .join('')}
              </div>
              ${
                spotterFeedback
                  ? `<div style="padding:12px;border-radius:8px;background:${
                      spotterFeedback.ok ? 'var(--accent-tint)' : 'var(--status-bad-tint)'
                    };color:${spotterFeedback.ok ? 'var(--accent)' : 'var(--status-bad)'};font-size:13px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
                      <span>${spotterFeedback.msg}</span>
                      <button type="button" class="btn btn-primary btn-sm" id="next-spotter-round-btn">Next case</button>
                    </div>`
                  : ''
              }
            </div>
          `
              : ''
          }
        </div>
      </section>

      <section id="care-pool-catalog" aria-label="Shelter rescue care-pool">
        <div class="rank-toggle-bar">
          <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
            <span style="font-size:13px;color:var(--ink-secondary);">Allocation order</span>
            <div class="segmented-control" role="tablist" aria-label="Care-pool ranking mode">
              <button type="button" class="seg-btn ${rankMode === 'equity' ? 'active' : ''}" data-rank-mode="equity" data-testid="rank-mode-equity">
                PawBridge equity rank (Cluster-LTT)
              </button>
              <button type="button" class="seg-btn ${rankMode === 'naive' ? 'active' : ''}" data-rank-mode="naive" data-testid="rank-mode-naive">
                Naive popularity sort
              </button>
            </div>
          </div>

          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <select class="field-select" id="hub-state-filter" aria-label="Filter by Malaysian state" style="width:auto;">
              <option value="all">All Malaysian states</option>
              ${MALAYSIA_STATES.slice(0, 8)
                .map((s) => `<option value="${s.id}" ${String(stateFilter) === String(s.id) ? 'selected' : ''}>${s.name}</option>`)
                .join('')}
            </select>
            <select class="field-select" id="hub-species-filter" aria-label="Filter by species" style="width:auto;">
              <option value="all" ${speciesFilter === 'all' ? 'selected' : ''}>Dogs and cats</option>
              <option value="1" ${String(speciesFilter) === '1' ? 'selected' : ''}>Dogs only</option>
              <option value="2" ${String(speciesFilter) === '2' ? 'selected' : ''}>Cats only</option>
            </select>
          </div>
        </div>

        ${
          rankMode === 'naive'
            ? `<div class="card" style="margin-bottom:24px;padding:16px 20px;background:var(--status-bad-tint);border-color:rgba(220,38,38,0.22);display:flex;align-items:flex-start;gap:12px;font-size:14px;color:var(--ink-primary);" data-testid="cannibalization-warning">
                <span class="status-dot" style="color:var(--status-bad);margin-top:7px;"></span>
                <div>
                  <strong style="font-weight:500;color:var(--status-bad);">Cute-puppy cannibalization active:</strong>
                  Cendol (2mo healthy puppy with 19 applications) and Nenek Pau (3mo kitten) jump to the top, leaving 9yo tripod Pak Cik Kopi and injured Biskut unfunded. Switch back to PawBridge equity rank to prioritize certified chronic deficits.
                </div>
              </div>`
            : ''
        }

        <div class="pet-cards-grid" data-testid="care-pool-grid">
          ${filtered
            .map(({ pet, vision, ml, imgSrc }, idx) => {
              const p100Pct = Math.round(ml.stayRisk.p100 * 100);
              const lttCert = Boolean(ml.clusterLtt?.certified);
              const lttThresh = (ml.clusterLtt?.threshold ?? 0.56).toFixed(2);
              const gCircle = pet.guardianCircle;
              const gComplete = gCircle.filledSlots >= gCircle.totalSlots;
              const eligibleBaskets = ml.counterfactuals.actions.filter((a) => a.costRm > 0).slice(0, 3);
              const ageStr = pet.Age >= 12 ? `${(pet.Age / 12).toFixed(pet.Age % 12 === 0 ? 0 : 1)}y` : `${pet.Age}m`;

              return `
                <article class="pet-card" data-testid="pet-card-${pet.id}">
                  <div class="pet-card-media">
                    <img
                      src="${imgSrc}"
                      alt="${pet.name}, ${getBreedName(pet.Type, pet.Breed1)} at ${pet.shelterName}"
                      width="640"
                      height="480"
                      loading="${idx < 2 ? 'eager' : 'lazy'}"
                    />
                  </div>

                  <div class="pet-card-body">
                    <div style="display:flex;flex-direction:column;gap:8px;">
                      <div style="display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap;">
                        <h3 class="pet-card-title">${pet.name}</h3>
                        <span class="status-tag ${lttCert ? 'status-tag-accent' : ''}" data-testid="ltt-badge-${pet.id}">
                          <span class="status-dot"></span>
                          <span>${lttCert ? `Cluster-LTT certified · λ ${lttThresh}` : `Escrow reserve tier · < ${lttThresh}`}</span>
                        </span>
                      </div>

                      <div class="pet-meta-line">
                        <span>#${idx + 1} ${rankMode === 'equity' ? `Priority ${ml.equityPriorityScore}` : `${pet.naiveClickSharePct}% organic clicks`}</span>
                        <span>&middot;</span>
                        <span>${getStateName(pet.State)} (${pet.shelterName})</span>
                        <span>&middot;</span>
                        <span>${getBreedName(pet.Type, pet.Breed1)}, ${ageStr}</span>
                        <span>&middot;</span>
                        <span>Optical ${vision.compositeReadiness}/100</span>
                      </div>

                      <p style="font-size:14px;color:var(--ink-secondary);line-height:1.5;">${cleanCopy(pet.tagline)}</p>
                    </div>

                    <div class="pet-metrics-strip">
                      <div class="stat-pair">
                        <span class="stat-label">100d+ stay risk</span>
                        <span class="stat-value" style="color:${p100Pct >= 56 ? 'var(--status-bad)' : 'var(--ink-primary)'};">${p100Pct}%</span>
                      </div>
                      <div class="stat-pair">
                        <span class="stat-label">Expected wait</span>
                        <span class="stat-value">${ml.stayRisk.expectedDays}d</span>
                      </div>
                      <div class="stat-pair">
                        <span class="stat-label">Deficit (90% bound)</span>
                        <span class="stat-value">RM ${ml.careDeficit.totalRm} <span style="font-size:12px;color:var(--ink-muted);font-weight:400;">(&le; RM ${ml.conformal.deficitUpper90Rm})</span></span>
                      </div>
                    </div>

                    <div class="micro-basket-list">
                      <div class="stat-label" style="margin-bottom:4px;">Itemized veterinary micro-baskets</div>
                      ${eligibleBaskets
                        .map((act) => {
                          const isFunded = pet.fundedBaskets.includes(act.id) || !act.eligible;
                          return `
                            <div class="basket-row">
                              <div style="display:flex;flex-direction:column;gap:2px;">
                                <span style="font-weight:500;color:var(--ink-primary);">${cleanCopy(act.label)}</span>
                                <span style="font-size:12px;color:var(--ink-secondary);">
                                  ${
                                    isFunded
                                      ? 'Covered in partner clinic ledger'
                                      : `Covers RM ${Math.round(act.costRm)} mandatory vet deficit (90% bound &rarr; RM ${act.conformalGapAfterRm})`
                                  }
                                </span>
                              </div>
                              ${
                                isFunded
                                  ? `<span class="status-tag status-tag-accent">Funded</span>`
                                  : `<button type="button" class="btn btn-outline btn-sm mono-num" data-sponsor-pet="${pet.id}" data-sponsor-item="${act.id}" data-sponsor-label="${cleanCopy(act.label)}" data-sponsor-rm="${act.microShareRm}" data-sponsor-days="${act.daysSaved}">
                                      RM ${act.microShareRm}
                                    </button>`
                              }
                            </div>
                          `;
                        })
                        .join('')}
                    </div>

                    <div class="guardian-footer">
                      <div class="tally-row">
                        <div style="display:flex;align-items:center;gap:10px;">
                          <div class="tally-5" aria-label="${gCircle.filledSlots} of ${gCircle.totalSlots} guardians joined">
                            ${[0, 1, 2, 3, 4]
                              .map((slot) => `<span class="tally-dot ${slot < gCircle.filledSlots ? 'filled' : ''}"></span>`)
                              .join('')}
                          </div>
                          <span class="mono-num" style="font-size:12px;color:var(--ink-secondary);">${gCircle.filledSlots}/5 guardians</span>
                        </div>
                        <span style="font-size:12px;color:var(--ink-muted);">${cleanCopy(gCircle.goalTitle)}</span>
                      </div>

                      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
                        <span style="font-size:12px;color:var(--ink-muted);">
                          ${gComplete ? 'Sterilization co-pay funded' : `Recent: ${gCircle.guardians.slice(-2).join(', ')}`}
                        </span>
                        <div style="display:flex;gap:8px;align-items:center;">
                          <button type="button" class="btn btn-outline btn-sm" data-inspect-ml="${pet.id}">Inspect in ML lab</button>
                          ${
                            gComplete
                              ? `<span class="status-tag status-tag-accent">5/5 complete</span>`
                              : `<button type="button" class="btn btn-primary btn-sm mono-num" data-join-circle="${pet.id}" data-circle-rm="${gCircle.shareRm}">
                                  Join ${gCircle.filledSlots + 1}/5 &middot; RM ${gCircle.shareRm}
                                </button>`
                          }
                        </div>
                      </div>
                    </div>
                  </div>
                </article>
              `;
            })
            .join('')}
        </div>
      </section>
    `;

    container.querySelector('#hero-open-lab-btn')?.addEventListener('click', () => {
      clearTimer();
      actions.switchTab('ml-lab');
    });

    container.querySelectorAll('[data-rank-mode]').forEach((btn) => {
      btn.addEventListener('click', () => {
        rankMode = btn.getAttribute('data-rank-mode');
        appState.carePoolRankMode = rankMode;
        draw();
      });
    });

    container.querySelector('#hub-state-filter')?.addEventListener('change', (e) => {
      stateFilter = e.target.value;
      appState.carePoolStateFilter = stateFilter;
      draw();
    });

    container.querySelector('#hub-species-filter')?.addEventListener('change', (e) => {
      speciesFilter = e.target.value;
      appState.carePoolSpeciesFilter = speciesFilter;
      draw();
    });

    container.querySelector('#toggle-spotter-btn')?.addEventListener('click', () => {
      spotterOpen = !spotterOpen;
      appState.spotterOpen = spotterOpen;
      spotterFeedback = null;
      if (spotterOpen) startSpotterTimer();
      else clearTimer();
      draw();
    });

    container.querySelectorAll('[data-spotter-opt]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const chosen = btn.getAttribute('data-spotter-opt');
        const opt = round.options.find((o) => o.id === chosen);
        clearTimer();
        if (opt && opt.correct) {
          appState.matchingPoolUnlockedRm += round.sponsorDropRm;
          actions.updateHeaderKpis();
          spotterFeedback = {
            ok: true,
            msg: `Correct — unlocked +RM ${round.sponsorDropRm} simulated match from ${round.sponsorPartner} (covers RM ${opt.deficitCoveredRm} mandatory clinical deficit)`
          };
        } else {
          spotterFeedback = {
            ok: false,
            msg: 'Not quite — clinical vaccine and spay deficits plus dark single-photo exposure drive chronic shelter stays'
          };
        }
        draw();
      });
    });

    container.querySelector('#next-spotter-round-btn')?.addEventListener('click', () => {
      spotterIdx = (spotterIdx + 1) % SPOTTER_ROUNDS.length;
      appState.spotterIdx = spotterIdx;
      spotterFeedback = null;
      startSpotterTimer();
      draw();
    });

    container.querySelectorAll('[data-sponsor-pet]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const petId = btn.getAttribute('data-sponsor-pet');
        const pet = appState.catalog.find((p) => p.id === petId);
        if (!pet) return;
        actions.openCheckout({
          petId: pet.id,
          petName: pet.name,
          shelterName: pet.shelterName,
          itemKey: btn.getAttribute('data-sponsor-item'),
          itemLabel: btn.getAttribute('data-sponsor-label'),
          amountRm: Number(btn.getAttribute('data-sponsor-rm')),
          daysSaved: Number(btn.getAttribute('data-sponsor-days'))
        });
      });
    });

    container.querySelectorAll('[data-join-circle]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const petId = btn.getAttribute('data-join-circle');
        const pet = appState.catalog.find((p) => p.id === petId);
        if (!pet) return;
        actions.openCheckout({
          petId: pet.id,
          petName: pet.name,
          shelterName: pet.shelterName,
          itemKey: 'guardian_circle',
          itemLabel: `5-guardian circle slot (${pet.guardianCircle.filledSlots + 1}/5) — ${cleanCopy(pet.guardianCircle.goalTitle)}`,
          amountRm: Number(btn.getAttribute('data-circle-rm')),
          daysSaved: 14.5
        });
      });
    });

    container.querySelectorAll('[data-inspect-ml]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const petId = btn.getAttribute('data-inspect-ml');
        const pet = appState.catalog.find((p) => p.id === petId);
        if (pet) {
          clearTimer();
          appState.mlLabPresetId = null;
          appState.mlLabPetId = pet.id;
          actions.loadPetIntoMlLab(pet);
        }
      });
    });
  }

  draw();
}
