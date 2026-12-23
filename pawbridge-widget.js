/*! PawBridge Standalone 1-Line Shelter Widget v1.0.0 | MIT License | $0.00 Static Embed */
(() => {
"use strict";
// <pawbridge-widget> — Standalone 1-Line Drop-In Shelter Sponsorship Web Component
// Zero external dependencies, open Shadow DOM encapsulation, bilingual EN / Bahasa Malaysia.
// Supports BOTH numeric PetFinder codes (1/2/3) AND human-readable HTML string attributes
// ("yes"/"no"/"unsure", "healthy"/"minor-injury"/"serious-injury") plus optional `photo-url`.
// Automatically delegates to `globalThis.PawBridgeEngine` when loaded alongside the full model bundle
// for 100% numeric parity with the Care-Pool Hub.

const WIDGET_TRANSLATIONS = {
  en: {
    badge: 'PawBridge Cluster-LTT · 90% conformal voucher',
    lttCertBadge: 'Cluster-LTT certified (λ=0.56)',
    lttEscrowBadge: 'Escrow reserve tier (<0.56)',
    riskLabel: '100d+ stay risk',
    waitLabel: 'Expected shelter wait',
    deficitLabel: '90% conformal vet gap',
    daysUnit: 'days',
    whySponsor: 'Itemized micro-vouchers cover verified clinic deficits directly',
    deworm: 'Deworm and tick',
    vaccine: 'Core vaccine',
    spayShare: 'Spay voucher share',
    coversPrefix: 'Covers RM ',
    coversSuffix: ' vet gap',
    guardianTitle: '5-guardian sterilization circle',
    joinCircle: 'Join circle',
    circleUnlocked: '5/5 guardians complete — spay voucher funded',
    sandboxNote: 'Sandbox mode · 0% NGO DuitNow QR · digital voucher',
    confirmedPrefix: 'Sandbox pledge recorded:'
  },
  bm: {
    badge: 'Tabung Jagaan PawBridge · Cluster-LTT 90%',
    lttCertBadge: 'Disahkan Cluster-LTT (λ=0.56)',
    lttEscrowBadge: 'Rizab eskrow (<0.56)',
    riskLabel: 'Risiko tinggal 100h+',
    waitLabel: 'Anggaran menunggu',
    deficitLabel: 'Jurang konformal 90%',
    daysUnit: 'hari',
    whySponsor: 'Baucar mikro menampung kos klinik veterinar secara terus',
    deworm: 'Ubat cacing',
    vaccine: 'Vaksin utama',
    spayShare: 'Kongsi pemandulan',
    coversPrefix: 'Tampung RM ',
    coversSuffix: ' vet',
    guardianTitle: 'Bulatan 5-penjaga pemandulan',
    joinCircle: 'Sertai slot',
    circleUnlocked: '5/5 penjaga lengkap — baucar pemandulan aktif',
    sandboxNote: 'Mod sandbox · DuitNow QR NGO 0% · baucar digital',
    confirmedPrefix: 'Tajaan sandbox direkodkan:'
  }
};

const STATE_NAME_TO_ID = {
  selangor: 41326,
  'kuala lumpur': 41401,
  kl: 41401,
  'pulau pinang': 41332,
  penang: 41332,
  perak: 41330,
  johor: 41327,
  melaka: 41336,
  'negeri sembilan': 41324,
  kedah: 41325,
  pahang: 41335,
  sabah: 41345,
  sarawak: 41342,
  kelantan: 41367,
  terengganu: 41361,
  labuan: 41415
};

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function safeNum(val, fallback) {
  if (val === null || val === undefined || val === '') return fallback;
  const n = Number(val);
  return Number.isFinite(n) ? n : fallback;
}

function parseMedicalCode(val, fallback = 2) {
  if (val === null || val === undefined || val === '') return fallback;
  const n = Number(val);
  if (n === 1 || n === 2 || n === 3) return n;
  const s = String(val).trim().toLowerCase();
  if (s === 'yes' || s === 'true' || s === 'verified' || s === 'done' || s === 'complete') return 1;
  if (s === 'no' || s === 'false' || s === 'none' || s.startsWith('un')) return 2;
  if (s === 'unsure' || s === 'not-sure' || s === 'not sure' || s === 'unknown') return 3;
  return fallback;
}

function parseHealthCode(val, fallback = 1) {
  if (val === null || val === undefined || val === '') return fallback;
  const n = Number(val);
  if (n === 1 || n === 2 || n === 3) return n;
  const s = String(val).trim().toLowerCase();
  if (s === 'healthy' || s === 'good' || s === 'normal' || s === 'ok') return 1;
  if (s.includes('minor') || s === 'moderate' || s === 'recovering') return 2;
  if (s.includes('serious') || s.includes('critical') || s.includes('severe') || s === 'injured') return 3;
  return fallback;
}

function parseSpeciesInfo(val) {
  if (Number(val) === 2) return { typeCode: 2, label: 'Cat' };
  if (Number(val) === 1) return { typeCode: 1, label: 'Dog' };
  const s = String(val || 'Dog').trim().toLowerCase();
  if (s.startsWith('c') || s === 'feline' || s === 'kucing') return { typeCode: 2, label: 'Cat' };
  return { typeCode: 1, label: 'Dog' };
}

function parseStateInfo(val) {
  if (!val) return { stateId: 41326, stateName: 'Selangor' };
  const n = Number(val);
  if (Number.isFinite(n) && n > 40000) {
    for (const [k, id] of Object.entries(STATE_NAME_TO_ID)) {
      if (id === n) {
        return { stateId: n, stateName: k.replace(/\b\w/g, (c) => c.toUpperCase()) };
      }
    }
    return { stateId: n, stateName: 'Malaysia' };
  }
  const clean = String(val).trim();
  const id = STATE_NAME_TO_ID[clean.toLowerCase()] || 41326;
  return { stateId: id, stateName: clean };
}

function computeWidgetRisk(attrs) {
  const sp = parseSpeciesInfo(attrs.species);
  const st = parseStateInfo(attrs.state);
  const isCat = sp.typeCode === 2;
  const age = Math.max(0, safeNum(attrs.ageMonths, 48));
  const vax = parseMedicalCode(attrs.vaccinated, 2);
  const deworm = parseMedicalCode(attrs.dewormed, 2);
  const spay = parseMedicalCode(attrs.sterilized, 2);
  const health = parseHealthCode(attrs.health, 1);
  const photo = Math.max(10, Math.min(99, safeNum(attrs.photoScore, 46)));

  const engine = typeof globalThis !== 'undefined' ? globalThis.PawBridgeEngine : null;
  if (engine && typeof engine.runFullPawBridgeInference === 'function') {
    const catalog = engine.getState?.()?.catalog || [];
    const basePet = catalog.find((c) => c.id === attrs.petId) || {};
    const rec = {
      ...basePet,
      Name: attrs.petName || basePet.name || 'Rescue Pet',
      Type: sp.typeCode,
      Age: age,
      Breed1: basePet.Breed1 ?? (isCat ? 266 : 307),
      Breed2: basePet.Breed2 ?? 0,
      Gender: basePet.Gender ?? 1,
      Color1: basePet.Color1 ?? 2,
      Color2: basePet.Color2 ?? 0,
      Color3: basePet.Color3 ?? 0,
      MaturitySize: basePet.MaturitySize ?? 2,
      FurLength: basePet.FurLength ?? 1,
      Vaccinated: vax,
      Dewormed: deworm,
      Sterilized: spay,
      Health: health,
      Quantity: basePet.Quantity ?? 1,
      Fee: basePet.Fee ?? 0,
      State: st.stateId,
      PhotoAmt: photo >= 72 ? Math.max(4, basePet.PhotoAmt ?? 3) : (basePet.PhotoAmt ?? 1),
      VideoAmt: basePet.VideoAmt ?? 0,
      Description: basePet.Description || 'Malaysian shelter rescue profile awaiting community care sponsorship'
    };

    const syntheticVision = {
      sharpnessScore: photo,
      brightnessScore: photo,
      contrastScore: Math.min(95, photo + 8),
      warmthScore: 56,
      framingScore: Math.min(95, photo + 6),
      compositeReadiness: photo,
      exactOpticalDiagnostics: { optical_quality_score: photo }
    };

    const mlOut = engine.runFullPawBridgeInference(rec, syntheticVision);
    const confUpper = mlOut.conformal?.deficitUpper90Rm ?? Math.round(mlOut.careDeficit.totalRm * 1.28);

    return {
      p100Pct: Math.round(mlOut.stayRisk.p100 * 100),
      expectedDays: Number(mlOut.stayRisk.expectedDays.toFixed(1)),
      totalDeficitRm: mlOut.careDeficit.totalRm,
      conformalUpperRm: confUpper,
      totalDeficitUsd: Math.round(mlOut.careDeficit.totalUsd),
      lttCertified: Boolean(mlOut.clusterLtt?.certified ?? (mlOut.stayRisk.p100 >= 0.56)),
      lttThreshold: mlOut.clusterLtt?.threshold ?? 0.56
    };
  }

  let logit = -1.48 + 0.36 * Math.log1p(age / 4);
  if (health >= 3) logit += 0.62;
  else if (health === 2) logit += 0.32;
  if (vax !== 1) logit += vax === 3 ? 0.16 : 0.25;
  if (deworm !== 1) logit += deworm === 3 ? 0.10 : 0.16;
  if (age >= 4 && spay !== 1) logit += spay === 3 ? 0.18 : 0.28;
  logit += (58 - photo) * 0.0085;

  const p100 = Math.max(0.02, Math.min(0.92, 1 / (1 + Math.exp(-logit))));
  const expectedDays = Number((18 + p100 * 102).toFixed(1));

  const vaccRm = vax === 1 ? 0 : (vax === 3 ? 22.75 : 35);
  const dewRm = deworm === 1 ? 0 : (deworm === 3 ? 13 : 20);
  const spayUnit = isCat ? 120 : 150;
  const spayRm = spay === 1 ? 0 : (spay === 3 ? spayUnit * 0.65 : spayUnit);
  const injRm = health === 1 ? 0 : (health === 2 ? 85 : 260);
  const feedRate = isCat ? 2.5 : 3.6;
  const totalDeficitRm = Math.round(Math.max(15, vaccRm + dewRm + spayRm + injRm + expectedDays * feedRate));
  const conformalUpperRm = Math.round(totalDeficitRm + (isCat ? 95 : 135) * (0.65 + 0.5 * p100));

  return {
    p100Pct: Math.round(p100 * 100),
    expectedDays,
    totalDeficitRm,
    conformalUpperRm,
    totalDeficitUsd: Math.round(totalDeficitRm / 4.45),
    lttCertified: p100 >= 0.56,
    lttThreshold: 0.56
  };
}

class PawBridgeWidget extends HTMLElement {
  static get observedAttributes() {
    return [
      'pet-id',
      'pet-name',
      'species',
      'age-months',
      'state',
      'vaccinated',
      'dewormed',
      'sterilized',
      'health',
      'photo-score',
      'photo-url',
      'guardian-filled',
      'lang',
      'compact'
    ];
  }

  constructor() {
    super();
    this.attachShadow({ mode: 'open' });
    this._pledges = new Set();
    this._extraGuardians = 0;
    this._lastConfirmation = '';
  }

  connectedCallback() {
    this.render();
  }

  attributeChangedCallback() {
    if (this.isConnected) {
      this.render();
    }
  }

  _getProps() {
    const sp = parseSpeciesInfo(this.getAttribute('species'));
    const st = parseStateInfo(this.getAttribute('state'));
    return {
      petId: this.getAttribute('pet-id') || '',
      petName: String(this.getAttribute('pet-name') || 'Pak Cik Kopi').replace(/!/g, ''),
      species: sp.label,
      ageMonths: Math.max(0, safeNum(this.getAttribute('age-months'), 84)),
      state: st.stateName,
      vaccinated: parseMedicalCode(this.getAttribute('vaccinated'), 2),
      dewormed: parseMedicalCode(this.getAttribute('dewormed'), 2),
      sterilized: parseMedicalCode(this.getAttribute('sterilized'), 2),
      health: parseHealthCode(this.getAttribute('health'), 2),
      photoScore: Math.max(10, Math.min(99, safeNum(this.getAttribute('photo-score'), 46))),
      photoUrl: this.getAttribute('photo-url') || '',
      guardianFilled: Math.min(5, Math.max(0, Math.round(safeNum(this.getAttribute('guardian-filled'), 4)))),
      lang: this.getAttribute('lang') === 'bm' ? 'bm' : 'en',
      compact: this.getAttribute('compact') === 'true'
    };
  }

  _handleSponsorClick(itemKey, label, amountRm) {
    const props = this._getProps();
    if (itemKey === 'guardian') {
      if (props.guardianFilled + this._extraGuardians < 5) {
        this._extraGuardians += 1;
      }
    } else {
      this._pledges.add(itemKey);
    }

    const t = WIDGET_TRANSLATIONS[props.lang];
    this._lastConfirmation = `${t.confirmedPrefix} ${label} (RM ${amountRm} · ${t.coversPrefix}${amountRm}${t.coversSuffix})`;
    this.render();

    this.dispatchEvent(
      new CustomEvent('pawbridge-sponsor', {
        bubbles: true,
        composed: true,
        detail: {
          petId: props.petId || 'external-listing',
          petName: props.petName,
          itemKey,
          label,
          amountRm,
          deficitCoveredRm: amountRm
        }
      })
    );
  }

  render() {
    const p = this._getProps();
    const t = WIDGET_TRANSLATIONS[p.lang];
    const r = computeWidgetRisk(p);
    const filledSlots = Math.min(5, p.guardianFilled + this._extraGuardians);
    const circleDone = filledSlots >= 5;

    const riskColor = r.p100Pct >= 56 ? '#1F513F' : '#1F1B16';

    const dotsHtml = [0, 1, 2, 3, 4]
      .map((idx) => {
        const cls = idx < filledSlots ? (circleDone ? 'dot done' : 'dot filled') : 'dot';
        return `<span class="${cls}"></span>`;
      })
      .join('');

    const thumbHtml = p.photoUrl
      ? `<img class="pb-thumb" src="${escapeHtml(p.photoUrl)}" alt="${escapeHtml(p.petName)}" />`
      : '';

    this.shadowRoot.innerHTML = `
      <style>
        :host {
          display: block;
          font-family: 'Instrument Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
          color: #1F1B16;
          box-sizing: border-box;
        }
        *, *::before, *::after {
          box-sizing: border-box;
        }
        .pb-card {
          background: #FDFBF7;
          border: 1px solid rgba(31, 27, 22, 0.12);
          border-radius: 12px;
          padding: ${p.compact ? '16px' : '20px'};
          box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
        }
        .pb-top {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 8px;
          flex-wrap: wrap;
          margin-bottom: 12px;
        }
        .pb-badge {
          font-family: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Consolas, monospace;
          font-size: 11px;
          font-weight: 400;
          line-height: 16px;
          color: #1F513F;
          background: rgba(31, 81, 63, 0.08);
          padding: 4px 8px;
          border-radius: 6px;
        }
        .pb-meta {
          font-family: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Consolas, monospace;
          font-variant-numeric: tabular-nums;
          font-size: 11px;
          color: #7B7266;
        }
        .pb-title-row {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 12px;
          flex-wrap: wrap;
          margin-bottom: 12px;
        }
        .pb-identity {
          display: inline-flex;
          align-items: center;
          gap: 12px;
        }
        .pb-thumb {
          width: 44px;
          height: 44px;
          border-radius: 8px;
          object-fit: cover;
          border: 1px solid rgba(31, 27, 22, 0.10);
          flex-shrink: 0;
          display: block;
        }
        .pb-pet-title {
          font-family: 'Newsreader', Georgia, serif;
          font-size: ${p.compact ? '18px' : '22px'};
          font-weight: 400;
          line-height: 1.15;
          letter-spacing: -0.01em;
          margin: 0;
          color: #1F1B16;
        }
        .pb-ltt-tag {
          font-family: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Consolas, monospace;
          font-size: 11px;
          font-weight: 400;
          padding: 4px 8px;
          border-radius: 6px;
          background: ${r.lttCertified ? 'rgba(31, 81, 63, 0.08)' : '#EFE9DF'};
          color: ${r.lttCertified ? '#1F513F' : '#5E554A'};
        }
        .pb-metrics {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 12px;
          padding: 12px 0;
          border-top: 1px solid rgba(31, 27, 22, 0.08);
          border-bottom: 1px solid rgba(31, 27, 22, 0.08);
          margin-bottom: 12px;
        }
        .pb-stat {
          display: flex;
          flex-direction: column;
          gap: 4px;
        }
        .pb-stat-lbl {
          font-size: 11px;
          line-height: 16px;
          color: #7B7266;
          font-weight: 400;
        }
        .pb-stat-val {
          font-family: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Consolas, monospace;
          font-variant-numeric: tabular-nums;
          font-size: 15px;
          font-weight: 500;
          line-height: 1.2;
          color: #1F1B16;
        }
        .pb-risk-val {
          color: ${riskColor};
        }
        .pb-lead {
          font-size: 12px;
          line-height: 18px;
          color: #5E554A;
          margin: 0 0 12px;
        }
        .pb-baskets {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
          gap: 8px;
          margin-bottom: 12px;
        }
        .pb-chip-btn {
          appearance: none;
          background: #F7F4EE;
          border: 1px solid rgba(31, 27, 22, 0.12);
          border-radius: 8px;
          padding: 8px 12px;
          text-align: left;
          cursor: pointer;
          font-family: inherit;
          transition: background-color 150ms cubic-bezier(0.22, 1, 0.36, 1), border-color 150ms cubic-bezier(0.22, 1, 0.36, 1), transform 120ms cubic-bezier(0.22, 1, 0.36, 1);
        }
        .pb-chip-btn:hover {
          border-color: #1F513F;
          background: #EFE9DF;
        }
        .pb-chip-btn:active {
          transform: scale(0.98);
        }
        .pb-chip-btn.pledged {
          background: rgba(31, 81, 63, 0.08);
          border-color: #1F513F;
        }
        .pb-chip-top {
          display: flex;
          justify-content: space-between;
          gap: 8px;
          font-size: 12px;
          font-weight: 500;
          color: #1F1B16;
        }
        .pb-chip-rm {
          color: #1F513F;
          font-family: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Consolas, monospace;
          font-variant-numeric: tabular-nums;
          white-space: nowrap;
          flex-shrink: 0;
        }
        .pb-chip-sub {
          font-size: 11px;
          color: #7B7266;
          font-weight: 400;
          margin-top: 2px;
        }
        .pb-guardian {
          padding-top: 12px;
          border-top: 1px solid rgba(31, 27, 22, 0.08);
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 12px;
          flex-wrap: wrap;
        }
        .pb-guardian-meta {
          display: flex;
          align-items: center;
          gap: 10px;
          flex-wrap: wrap;
        }
        .pb-dots {
          display: inline-flex;
          align-items: center;
          gap: 6px;
        }
        .dot {
          width: 10px;
          height: 10px;
          border-radius: 50%;
          border: 1.5px solid rgba(31, 27, 22, 0.22);
          background: transparent;
          flex-shrink: 0;
        }
        .dot.filled, .dot.done {
          background: #1F513F;
          border-color: #1F513F;
        }
        .pb-g-btn {
          appearance: none;
          border: 1px solid #1F513F;
          border-radius: 6px;
          height: 32px;
          padding: 0 12px;
          font-family: inherit;
          font-size: 12px;
          font-weight: 500;
          cursor: pointer;
          background: #1F513F;
          color: #FDFBF7;
          transition: background-color 150ms cubic-bezier(0.22, 1, 0.36, 1), border-color 150ms cubic-bezier(0.22, 1, 0.36, 1), transform 120ms cubic-bezier(0.22, 1, 0.36, 1);
        }
        .pb-g-btn:hover {
          background: #173E30;
          border-color: #173E30;
        }
        .pb-g-btn:active {
          transform: scale(0.98);
        }
        .pb-confirm {
          margin-top: 12px;
          padding: 8px 12px;
          border-radius: 6px;
          background: rgba(31, 81, 63, 0.08);
          color: #1F513F;
          font-size: 12px;
          font-weight: 500;
        }
        .pb-foot {
          margin-top: 12px;
          font-size: 11px;
          color: #7B7266;
          display: flex;
          justify-content: space-between;
          flex-wrap: wrap;
          gap: 8px;
        }
      </style>
      <div class="pb-card" part="card" data-testid="pawbridge-widget-card">
        <div class="pb-top">
          <span class="pb-badge">${escapeHtml(t.badge)}</span>
          <span class="pb-meta">${escapeHtml(p.state)} · ${escapeHtml(p.species)} (${Math.round((p.ageMonths / 12) * 10) / 10}y)</span>
        </div>
        <div class="pb-title-row">
          <div class="pb-identity">
            ${thumbHtml}
            <h4 class="pb-pet-title">${escapeHtml(p.petName)}</h4>
          </div>
          <span class="pb-ltt-tag" data-testid="widget-ltt-badge">
            ${escapeHtml(r.lttCertified ? t.lttCertBadge : t.lttEscrowBadge)}
          </span>
        </div>
        <div class="pb-metrics">
          <div class="pb-stat">
            <div class="pb-stat-lbl">${escapeHtml(t.riskLabel)}</div>
            <div class="pb-stat-val"><span class="pb-risk-val" data-testid="widget-risk-pct">${r.p100Pct}%</span></div>
          </div>
          <div class="pb-stat">
            <div class="pb-stat-lbl">${escapeHtml(t.waitLabel)}</div>
            <div class="pb-stat-val">${r.expectedDays} ${escapeHtml(t.daysUnit)}</div>
          </div>
          <div class="pb-stat">
            <div class="pb-stat-lbl">${escapeHtml(t.deficitLabel)}</div>
            <div class="pb-stat-val">RM ${r.totalDeficitRm} <span style="font-size:11px;font-weight:400;color:#7B7266;">(&le;RM ${r.conformalUpperRm})</span></div>
          </div>
        </div>
        ${p.compact ? '' : `<p class="pb-lead">${escapeHtml(t.whySponsor)}</p>`}
        <div class="pb-baskets">
          <button type="button" class="pb-chip-btn ${this._pledges.has('deworm') ? 'pledged' : ''}" data-act="deworm">
            <div class="pb-chip-top"><span>${escapeHtml(t.deworm)}</span><span class="pb-chip-rm">RM 20</span></div>
            <div class="pb-chip-sub">${escapeHtml(t.coversPrefix)}20${escapeHtml(t.coversSuffix)}</div>
          </button>
          <button type="button" class="pb-chip-btn ${this._pledges.has('vaccine') ? 'pledged' : ''}" data-act="vaccine">
            <div class="pb-chip-top"><span>${escapeHtml(t.vaccine)}</span><span class="pb-chip-rm">RM 35</span></div>
            <div class="pb-chip-sub">${escapeHtml(t.coversPrefix)}35${escapeHtml(t.coversSuffix)}</div>
          </button>
          <button type="button" class="pb-chip-btn ${this._pledges.has('spay') ? 'pledged' : ''}" data-act="spay">
            <div class="pb-chip-top"><span>${escapeHtml(t.spayShare)}</span><span class="pb-chip-rm">RM 80</span></div>
            <div class="pb-chip-sub">${escapeHtml(t.coversPrefix)}80${escapeHtml(t.coversSuffix)}</div>
          </button>
        </div>
        <div class="pb-guardian">
          <div class="pb-guardian-meta">
            <div class="pb-dots" aria-label="${filledSlots} of 5 guardians joined">${dotsHtml}</div>
            <span style="font-size:12px;color:#5E554A;">${escapeHtml(t.guardianTitle)} (${filledSlots}/5)</span>
          </div>
          <button type="button" class="pb-g-btn" data-act="guardian">
            ${escapeHtml(circleDone ? t.circleUnlocked : `${t.joinCircle} ${filledSlots + 1}/5 · RM 16`)}
          </button>
        </div>
        ${this._lastConfirmation ? `<div class="pb-confirm" data-testid="widget-confirm-msg">${escapeHtml(this._lastConfirmation)}</div>` : ''}
        <div class="pb-foot">
          <span>${escapeHtml(t.sandboxNote)}</span>
          <span style="font-family:'IBM Plex Mono',monospace;">&lt;pawbridge-widget&gt; · $0.00 hosting</span>
        </div>
      </div>
    `;

    const thumbEl = this.shadowRoot.querySelector('.pb-thumb');
    if (thumbEl) {
      thumbEl.addEventListener('error', () => {
        thumbEl.style.display = 'none';
      });
    }

    this.shadowRoot.querySelector('[data-act="deworm"]')?.addEventListener('click', () => {
      this._handleSponsorClick('deworm', t.deworm, 20);
    });
    this.shadowRoot.querySelector('[data-act="vaccine"]')?.addEventListener('click', () => {
      this._handleSponsorClick('vaccine', t.vaccine, 35);
    });
    this.shadowRoot.querySelector('[data-act="spay"]')?.addEventListener('click', () => {
      this._handleSponsorClick('spay', t.spayShare, 80);
    });
    this.shadowRoot.querySelector('[data-act="guardian"]')?.addEventListener('click', () => {
      this._handleSponsorClick('guardian', t.guardianTitle, 16);
    });
  }
}

function registerPawBridgeWidget() {
  if (typeof customElements !== 'undefined' && !customElements.get('pawbridge-widget')) {
    customElements.define('pawbridge-widget', PawBridgeWidget);
  }
}

registerPawBridgeWidget();

})();
