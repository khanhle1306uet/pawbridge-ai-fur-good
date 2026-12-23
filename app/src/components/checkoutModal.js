// Sandbox Digital Sponsorship Checkout & Cotton-Paper Care Voucher Generator
// Explicitly labeled Sandbox simulation — zero real charges, 100% digital clinic allocation.
// Integrates live SHA-256 Proof-of-Work verification + DuitNow QR / ToyyibPay FPX / Card fee comparison.

import { solveProofOfWork } from '../security/botShield.js';
import { getFxRateMyrPerUsd } from '../ml/modelRunner.js';

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function drawSandboxDuitNowQr(canvas, referenceStr) {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const size = canvas.width;
  ctx.fillStyle = '#FDFBF7';
  ctx.fillRect(0, 0, size, size);

  ctx.strokeStyle = '#1F513F';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(2, 2, size - 4, size - 4);

  const cells = 21;
  const pad = 14;
  const cellPx = (size - pad * 2) / cells;

  let seed = 987654321;
  for (let i = 0; i < referenceStr.length; i++) {
    seed = Math.imul(seed ^ referenceStr.charCodeAt(i), 2654435761) >>> 0;
  }

  const drawFinder = (gx, gy) => {
    ctx.fillStyle = '#1F1B16';
    ctx.fillRect(pad + gx * cellPx, pad + gy * cellPx, 7 * cellPx, 7 * cellPx);
    ctx.fillStyle = '#FDFBF7';
    ctx.fillRect(pad + (gx + 1) * cellPx, pad + (gy + 1) * cellPx, 5 * cellPx, 5 * cellPx);
    ctx.fillStyle = '#1F513F';
    ctx.fillRect(pad + (gx + 2) * cellPx, pad + (gy + 2) * cellPx, 3 * cellPx, 3 * cellPx);
  };

  drawFinder(0, 0);
  drawFinder(cells - 7, 0);
  drawFinder(0, cells - 7);

  ctx.fillStyle = '#1F1B16';
  for (let y = 0; y < cells; y++) {
    for (let x = 0; x < cells; x++) {
      const inFinder =
        (x < 8 && y < 8) ||
        (x >= cells - 8 && y < 8) ||
        (x < 8 && y >= cells - 8) ||
        (x >= 6 && x <= 14 && y >= 8 && y <= 12);
      if (inFinder) continue;
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      if ((seed & 3) >= 2) {
        ctx.fillRect(pad + x * cellPx, pad + y * cellPx, cellPx - 0.8, cellPx - 0.8);
      }
    }
  }

  ctx.fillStyle = '#F7F4EE';
  ctx.fillRect(size * 0.24, size * 0.41, size * 0.52, size * 0.18);
  ctx.strokeStyle = 'rgba(31, 27, 22, 0.18)';
  ctx.lineWidth = 1;
  ctx.strokeRect(size * 0.24, size * 0.41, size * 0.52, size * 0.18);
  ctx.fillStyle = '#1F513F';
  ctx.font = '500 10px "IBM Plex Mono", Consolas, monospace';
  ctx.textAlign = 'center';
  ctx.fillText('Sandbox QR', size * 0.5, size * 0.52);
}

export function renderImpactReceiptCanvas(canvas, receipt) {
  if (!canvas) return;
  canvas.width = 680;
  canvas.height = 380;
  const ctx = canvas.getContext('2d');

  ctx.fillStyle = '#F7F4EE';
  ctx.fillRect(0, 0, 680, 380);

  ctx.fillStyle = '#FDFBF7';
  ctx.fillRect(16, 16, 648, 348);

  ctx.strokeStyle = '#1F513F';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(16, 16, 648, 348);

  ctx.fillStyle = '#1F1B16';
  ctx.font = '400 22px "Newsreader", Georgia, serif';
  ctx.fillText('PawBridge digital care voucher', 36, 52);

  ctx.fillStyle = '#1F513F';
  ctx.font = '500 12px "IBM Plex Mono", Consolas, monospace';
  ctx.textAlign = 'right';
  ctx.fillText(receipt.refId, 644, 50);
  ctx.textAlign = 'left';

  ctx.fillStyle = '#7B7266';
  ctx.font = '400 12px "Instrument Sans", Segoe UI, sans-serif';
  ctx.fillText('Sandbox simulation · zero real charge · direct clinic ledger allocation', 36, 72);

  ctx.strokeStyle = 'rgba(31, 27, 22, 0.10)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(36, 86);
  ctx.lineTo(644, 86);
  ctx.stroke();

  ctx.fillStyle = '#1F1B16';
  ctx.font = '400 19px "Newsreader", Georgia, serif';
  ctx.fillText(`Beneficiary rescue: ${receipt.petName}`, 36, 118);

  // Signature 5-dot Guardian Circle ink tally (top right of voucher body)
  for (let i = 0; i < 5; i++) {
    const cx = 576 + i * 16;
    const cy = 112;
    ctx.beginPath();
    ctx.arc(cx, cy, 5, 0, Math.PI * 2);
    ctx.fillStyle = '#1F513F';
    ctx.fill();
  }

  ctx.font = '400 13.5px "Instrument Sans", Segoe UI, sans-serif';
  ctx.fillStyle = '#5E554A';
  ctx.fillText(`Partner sanctuary: ${receipt.shelterName || 'Verified Malaysian shelter partner'}`, 36, 146);
  ctx.fillText(`Sponsored care item: ${receipt.itemLabel}`, 36, 170);
  ctx.fillText(`Settlement rail: ${receipt.railLabel}`, 36, 194);

  ctx.fillStyle = '#EFE9DF';
  ctx.fillRect(36, 214, 608, 76);

  ctx.fillStyle = '#1F1B16';
  ctx.font = '500 15.5px "IBM Plex Mono", Consolas, monospace';
  ctx.fillText(
    `Pledge RM ${receipt.amountRm.toFixed(2)} ($${receipt.amountUsd}) · Net to clinic RM ${receipt.netRm.toFixed(2)} (${receipt.netPct}%)`,
    52,
    244
  );

  ctx.fillStyle = '#1F513F';
  ctx.font = '400 13px "Instrument Sans", Segoe UI, sans-serif';
  ctx.fillText(
    `Covers RM ${receipt.amountRm.toFixed(2)} verified clinical deficit under 90% conformal routing`,
    52,
    270
  );

  ctx.fillStyle = '#7B7266';
  ctx.font = '400 11px "IBM Plex Mono", Consolas, monospace';
  ctx.fillText(`SHA-256 PoW nonce #${receipt.powNonce} · ${receipt.powHash.slice(0, 36)}`, 36, 324);
  ctx.fillText(`Issued ${new Date().toISOString().slice(0, 19).replace('T', ' ')} UTC`, 36, 344);
}

export function createCheckoutController({ guard, onComplete }) {
  let currentOrder = null;
  let selectedRail = 'duitnow';
  let latestPow = null;

  const RAIL_CONFIG = {
    duitnow: {
      id: 'duitnow',
      label: 'DuitNow national charity QR (0.0% fee)',
      calcFee: () => 0
    },
    toyyibpay: {
      id: 'toyyibpay',
      label: 'ToyyibPay / Billplz FPX (RM 1.00 flat — 1.25% on RM 80 circle)',
      calcFee: () => 1.0
    },
    card: {
      id: 'card',
      label: 'International card / Stripe MY (3.0% + RM 1.00)',
      calcFee: (amt) => Number((amt * 0.03 + 1.0).toFixed(2))
    }
  };

  async function openCheckout(order) {
    currentOrder = {
      petId: order.petId || 'my-kopi-01',
      petName: String(order.petName || 'Pak Cik Kopi').replace(/!/g, ''),
      shelterName: String(order.shelterName || 'Subang Independent Foster Network').replace(/!/g, ''),
      itemKey: order.itemKey || 'vaccine',
      itemLabel: String(order.itemLabel || 'Core vet vaccination voucher').replace(/!/g, ''),
      amountRm: Number(order.amountRm || 35),
      daysSaved: Number(order.daysSaved || 12.4)
    };
    selectedRail = 'duitnow';

    const modal = document.getElementById('sandbox-checkout-modal');
    if (!modal) return;
    modal.hidden = false;

    const sessionEval = guard.evaluateSession();
    latestPow = await solveProofOfWork(
      `${currentOrder.petId}|${currentOrder.itemKey}|RM${currentOrder.amountRm}`,
      sessionEval.difficultyZeros
    );
    renderModalStep('form', sessionEval);
  }

  function closeCheckout() {
    const modal = document.getElementById('sandbox-checkout-modal');
    if (modal) modal.hidden = true;
  }

  function renderModalStep(step, sessionEval) {
    const modal = document.getElementById('sandbox-checkout-modal');
    if (!modal || !currentOrder) return;

    const fx = getFxRateMyrPerUsd();
    const rail = RAIL_CONFIG[selectedRail];
    const feeRm = Math.min(currentOrder.amountRm * 0.5, rail.calcFee(currentOrder.amountRm));
    const netRm = Math.max(0, currentOrder.amountRm - feeRm);
    const netPct = ((netRm / Math.max(1, currentOrder.amountRm)) * 100).toFixed(1);
    const amountUsd = (currentOrder.amountRm / fx).toFixed(2);

    if (step === 'receipt') {
      const refId = `PB-MY-${Math.floor(100000 + Math.random() * 899999)}`;
      const receiptData = {
        ...currentOrder,
        amountUsd,
        railLabel: rail.label,
        netRm,
        netPct,
        powNonce: latestPow?.nonce ?? 42,
        powHash: latestPow?.hash ?? '00a8f4c19d2b7e41008c3a9d',
        refId
      };

      modal.innerHTML = `
        <div class="modal-panel" role="dialog" aria-modal="true" aria-label="Digital care voucher receipt">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:16px;">
            <span class="status-tag status-tag-accent"><span class="status-dot"></span>Sandbox voucher issued · zero real charge</span>
            <button type="button" class="btn btn-outline btn-sm" id="close-receipt-btn">Close</button>
          </div>
          <h3 class="section-title" style="font-size:24px;margin-bottom:8px;">Terima kasih — digital care voucher recorded</h3>
          <p style="font-size:14px;color:var(--ink-secondary);margin-bottom:16px;">
            In production, ToyyibPay or DuitNow signs the settlement webhook to credit ${escapeHtml(currentOrder.shelterName)}'s verified veterinary clinic ledger directly.
          </p>
          <canvas id="impact-receipt-canvas" style="width:100%;height:auto;border-radius:var(--radius-sm);border:1px solid var(--border-hairline);margin-bottom:16px;display:block;"></canvas>
          <div style="display:flex;gap:12px;flex-wrap:wrap;justify-content:flex-end;">
            <button type="button" class="btn btn-outline" id="download-receipt-png-btn">Download PNG voucher</button>
            <button type="button" class="btn btn-primary" id="done-receipt-btn">Return to care pool</button>
          </div>
        </div>
      `;

      const rCanvas = modal.querySelector('#impact-receipt-canvas');
      renderImpactReceiptCanvas(rCanvas, receiptData);

      modal.querySelector('#download-receipt-png-btn')?.addEventListener('click', () => {
        const link = document.createElement('a');
        link.download = `pawbridge-voucher-${currentOrder.petId}.png`;
        link.href = rCanvas.toDataURL('image/png');
        link.click();
      });
      modal.querySelector('#close-receipt-btn')?.addEventListener('click', closeCheckout);
      modal.querySelector('#done-receipt-btn')?.addEventListener('click', closeCheckout);
      return;
    }

    modal.innerHTML = `
      <div class="modal-panel" role="dialog" aria-modal="true" aria-label="Sandbox digital sponsorship checkout">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:16px;">
          <span class="status-tag status-tag-accent" data-testid="sandbox-disclaimer-badge"><span class="status-dot"></span>Sandbox simulation · zero real charges</span>
          <button type="button" class="btn btn-outline btn-sm" id="checkout-cancel-btn">Cancel</button>
        </div>
        <h3 class="section-title" style="font-size:24px;margin-bottom:8px;">Sponsor ${escapeHtml(currentOrder.petName)} · ${escapeHtml(currentOrder.itemLabel)}</h3>
        <p style="font-size:14px;color:var(--ink-secondary);margin-bottom:16px;">
          100% digital veterinary care allocation for ${escapeHtml(currentOrder.shelterName)} with zero physical shipping. Covers RM ${currentOrder.amountRm.toFixed(0)} of mandatory clinical or feed care deficit under 90% conformal risk routing.
        </p>

        <div class="surface-inset" style="margin-bottom:16px;">
          <div style="font-size:12px;font-weight:500;color:var(--ink-secondary);margin-bottom:8px;">Select Malaysian low-fee settlement rail (simulated)</div>
          <div style="display:flex;flex-direction:column;gap:8px;">
            ${Object.values(RAIL_CONFIG)
              .map(
                (r) => `
              <label style="display:flex;align-items:center;gap:8px;padding:8px 12px;background:${
                selectedRail === r.id ? 'var(--bg-card)' : 'var(--bg-page)'
              };border:1px solid ${
                selectedRail === r.id ? 'var(--accent)' : 'var(--border-hairline)'
              };border-radius:var(--radius-sm);cursor:pointer;font-size:13px;color:var(--ink-primary);">
                <input type="radio" name="pay-rail" value="${r.id}" ${selectedRail === r.id ? 'checked' : ''} style="accent-color:var(--accent);" />
                <span style="font-weight:${selectedRail === r.id ? '500' : '400'};">${escapeHtml(r.label)}</span>
              </label>
            `
              )
              .join('')}
          </div>
        </div>

        <div style="display:grid;grid-template-columns:144px minmax(0,1fr);gap:16px;align-items:center;margin-bottom:20px;">
          <div style="text-align:center;">
            <canvas id="sandbox-qr-canvas" width="144" height="144" style="border-radius:var(--radius-sm);display:block;margin:0 auto;"></canvas>
            <span style="font-size:11px;color:var(--ink-muted);display:block;margin-top:4px;">Simulated DuitNow / FPX</span>
          </div>
          <div style="display:flex;flex-direction:column;gap:8px;font-size:13px;">
            <div style="display:flex;justify-content:space-between;gap:8px;">
              <span style="color:var(--ink-secondary);">Pledge amount</span>
              <span class="mono-num" style="font-weight:500;">RM ${currentOrder.amountRm.toFixed(2)} ($${amountUsd} USD)</span>
            </div>
            <div style="display:flex;justify-content:space-between;gap:8px;color:var(--ink-secondary);">
              <span>Gateway processing fee</span>
              <span class="mono-num">RM ${feeRm.toFixed(2)}</span>
            </div>
            <div style="display:flex;justify-content:space-between;gap:8px;color:var(--accent);font-size:14px;font-weight:500;border-top:1px solid var(--border-hairline);padding-top:8px;">
              <span>Net reaching clinic voucher</span>
              <span class="mono-num" data-testid="checkout-net-rm">RM ${netRm.toFixed(2)} (${netPct}%)</span>
            </div>
            <div style="margin-top:4px;padding:8px 12px;background:var(--accent-tint);border-radius:var(--radius-xs);font-size:11px;color:var(--accent);">
              SHA-256 request guard verified · nonce <span class="mono-num">#${latestPow?.nonce ?? 0}</span> (${latestPow?.elapsedMs ?? 1}ms)<br/>
              <span class="mono-num" data-testid="checkout-pow-hash" style="word-break:break-all;">${(latestPow?.hash || '').slice(0, 32)}...</span>
            </div>
          </div>
        </div>

        <div style="display:flex;justify-content:flex-end;gap:12px;">
          <button type="button" class="btn btn-primary" id="confirm-sandbox-pledge-btn" data-testid="confirm-sandbox-pledge-btn">
            Complete sandbox sponsorship · RM ${currentOrder.amountRm.toFixed(0)}
          </button>
        </div>
      </div>
    `;

    drawSandboxDuitNowQr(modal.querySelector('#sandbox-qr-canvas'), `${currentOrder.petId}-${selectedRail}`);

    modal.querySelectorAll('input[name="pay-rail"]').forEach((radio) => {
      radio.addEventListener('change', (e) => {
        selectedRail = e.target.value;
        renderModalStep('form', sessionEval);
      });
    });

    modal.querySelector('#checkout-cancel-btn')?.addEventListener('click', closeCheckout);
    modal.querySelector('#confirm-sandbox-pledge-btn')?.addEventListener('click', () => {
      guard.commitCheckoutTimestamp();
      if (onComplete) {
        onComplete({
          ...currentOrder,
          rail: selectedRail,
          netRm,
          powHash: latestPow?.hash || ''
        });
      }
      renderModalStep('receipt', sessionEval);
    });
  }

  return { openCheckout, closeCheckout };
}
