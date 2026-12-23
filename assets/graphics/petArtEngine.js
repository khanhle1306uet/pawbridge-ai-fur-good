// Procedural Studio Pet Portrait & Optical Condition Renderer (100% Rule 4b Safe, Zero External Images)
// Renders warm editorial illustrations of Malaysian dogs & cats onto HTML5 <canvas>, applying authentic
// pixel-level brightness, contrast, color warmth, center framing, kennel clutter, and Gaussian/box blur
// so that client-side computer vision diagnostics operate on real RGBA pixel buffers.

function hexToRgb(hex) {
  const clean = String(hex || '#C6823B').replace('#', '');
  const num = parseInt(clean.length === 3 ? clean.split('').map((c) => c + c).join('') : clean, 16);
  return {
    r: (num >> 16) & 255,
    g: (num >> 8) & 255,
    b: num & 255
  };
}

function rgbStr(r, g, b, a = 1) {
  const cr = Math.max(0, Math.min(255, Math.round(r)));
  const cg = Math.max(0, Math.min(255, Math.round(g)));
  const cb = Math.max(0, Math.min(255, Math.round(b)));
  return a < 1 ? `rgba(${cr},${cg},${cb},${a})` : `rgb(${cr},${cg},${cb})`;
}

// Deterministic pseudo-random generator for reproducible fur texture strokes per pet
function createRng(seedStr) {
  let h = 2166136261 >>> 0;
  const s = String(seedStr || 'pawbridge');
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return function next() {
    h += 0x6D2B79F5;
    let t = Math.imul(h ^ (h >>> 15), 1 | h);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Fast separable box blur on ImageData to create genuine Laplacian sharpness variation
function applyBoxBlur(ctx, width, height, radiusPx) {
  const r = Math.max(0, Math.min(8, Math.round(radiusPx)));
  if (r <= 0) return;
  const imgData = ctx.getImageData(0, 0, width, height);
  const src = imgData.data;
  const tmp = new Uint8ClampedArray(src.length);
  const dst = new Uint8ClampedArray(src.length);
  const diam = r * 2 + 1;

  // Horizontal pass
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let sr = 0, sg = 0, sb = 0;
      for (let k = -r; k <= r; k++) {
        const px = Math.min(width - 1, Math.max(0, x + k));
        const idx = (y * width + px) * 4;
        sr += src[idx];
        sg += src[idx + 1];
        sb += src[idx + 2];
      }
      const outIdx = (y * width + x) * 4;
      tmp[outIdx] = sr / diam;
      tmp[outIdx + 1] = sg / diam;
      tmp[outIdx + 2] = sb / diam;
      tmp[outIdx + 3] = 255;
    }
  }

  // Vertical pass
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let sr = 0, sg = 0, sb = 0;
      for (let k = -r; k <= r; k++) {
        const py = Math.min(height - 1, Math.max(0, y + k));
        const idx = (py * width + x) * 4;
        sr += tmp[idx];
        sg += tmp[idx + 1];
        sb += tmp[idx + 2];
      }
      const outIdx = (y * width + x) * 4;
      dst[outIdx] = sr / diam;
      dst[outIdx + 1] = sg / diam;
      dst[outIdx + 2] = sb / diam;
      dst[outIdx + 3] = 255;
    }
  }
  imgData.data.set(dst);
  ctx.putImageData(imgData, 0, 0);
}

export function renderPetStudioCanvas(canvas, options = {}) {
  if (!canvas) return;
  const width = canvas.width || 320;
  const height = canvas.height || 240;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return;

  const isCat = Number(options.Type || options.species || 1) === 2;
  const seed = options.seed || options.name || (isCat ? 'belang' : 'kopi');
  const rng = createRng(seed);

  const preset = options.visual || {};
  const brightness = preset.brightness !== undefined ? preset.brightness : 0.72; // 0.2..0.95
  const warmth = preset.warmth !== undefined ? preset.warmth : 0.12; // -0.25..0.3
  const framing = preset.framing !== undefined ? preset.framing : 0.85; // 0.42..0.96
  const blurRadius = preset.blur !== undefined ? preset.blur : 0.2;

  const coat = hexToRgb(preset.coat || (isCat ? '#D98A36' : '#B97A3D'));
  const sec = hexToRgb(preset.secondaryCoat || '#F4ECE0');
  const eye = hexToRgb(preset.eyeColor || (isCat ? '#6BA353' : '#422918'));

  // 1. Background Studio / Shelter Lighting Gradient
  const baseLum = 55 + brightness * 185;
  const warmR = warmth * 48;
  const warmB = -warmth * 44;

  const bgGrad = ctx.createLinearGradient(0, 0, width, height);
  bgGrad.addColorStop(0, rgbStr(baseLum + warmR + 12, baseLum + 6, baseLum + warmB - 8));
  bgGrad.addColorStop(1, rgbStr(baseLum * 0.76 + warmR, baseLum * 0.75, baseLum * 0.74 + warmB));
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, width, height);

  // Soft sunlit window bokeh if bright, or cluttered background shapes if cluttered
  if (preset.clutter) {
    ctx.strokeStyle = rgbStr(baseLum * 0.42, baseLum * 0.42, baseLum * 0.45, 0.55);
    ctx.lineWidth = Math.max(2, width * 0.012);
    for (let x = width * 0.08; x < width; x += width * 0.14) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
      ctx.stroke();
    }
    ctx.fillStyle = rgbStr(baseLum * 0.5, baseLum * 0.48, baseLum * 0.46, 0.45);
    ctx.fillRect(0, height * 0.74, width, height * 0.26);
  } else {
    const sunGrad = ctx.createRadialGradient(
      width * 0.24,
      height * 0.2,
      width * 0.04,
      width * 0.3,
      height * 0.28,
      width * 0.65
    );
    sunGrad.addColorStop(0, rgbStr(255, 248, 232, 0.42 * brightness));
    sunGrad.addColorStop(1, 'rgba(255,248,232,0)');
    ctx.fillStyle = sunGrad;
    ctx.fillRect(0, 0, width, height);

    // Warm cushion horizon
    ctx.fillStyle = rgbStr(baseLum * 0.88 + 10, baseLum * 0.83 + 4, baseLum * 0.74 - 6, 0.9);
    ctx.beginPath();
    ctx.ellipse(width * 0.5, height * 0.98, width * 0.68, height * 0.24, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  // 2. Subject Scale & Center Framing Transform
  // Lower framing pushes subject smaller & off-center (triggers real Framing diagnostics!)
  const scale = 0.52 + framing * 0.52;
  const offsetX = (1 - framing) * width * 0.24;
  const offsetY = (1 - framing) * height * 0.16;

  ctx.save();
  ctx.translate(width * 0.5 + offsetX, height * 0.56 + offsetY);
  ctx.scale(scale, scale);

  const unit = Math.min(width, height) * 0.36;
  const lightMul = 0.52 + brightness * 0.62;
  const mainFur = rgbStr(coat.r * lightMul + warmR * 0.35, coat.g * lightMul, coat.b * lightMul + warmB * 0.25);
  const darkFur = rgbStr(coat.r * lightMul * 0.68, coat.g * lightMul * 0.66, coat.b * lightMul * 0.65);
  const chestFur = rgbStr(sec.r * lightMul, sec.g * lightMul, sec.b * lightMul);

  // Body / Shoulders
  ctx.fillStyle = darkFur;
  ctx.beginPath();
  ctx.ellipse(0, unit * 0.86, unit * 0.78, unit * 0.66, 0, 0, Math.PI * 2);
  ctx.fill();

  // Chest Blaze
  ctx.fillStyle = chestFur;
  ctx.beginPath();
  ctx.ellipse(0, unit * 0.9, unit * 0.42, unit * 0.48, 0, 0, Math.PI * 2);
  ctx.fill();

  // Optional gentle vet bandage on shoulder/paw for injured rescues
  if (preset.bandage) {
    ctx.save();
    ctx.translate(-unit * 0.42, unit * 0.92);
    ctx.rotate(-0.22);
    ctx.fillStyle = rgbStr(242 * lightMul, 236 * lightMul, 224 * lightMul);
    ctx.fillRect(-unit * 0.22, -unit * 0.14, unit * 0.44, unit * 0.26);
    ctx.fillStyle = '#D96B27';
    ctx.fillRect(-unit * 0.05, -unit * 0.09, unit * 0.1, unit * 0.16);
    ctx.fillRect(-unit * 0.08, -unit * 0.06, unit * 0.16, unit * 0.1);
    ctx.restore();
  }

  // Optional warm terracotta rescue collar
  if (preset.collar) {
    ctx.strokeStyle = '#D96B27';
    ctx.lineWidth = unit * 0.12;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.arc(0, unit * 0.36, unit * 0.56, 0.28 * Math.PI, 0.72 * Math.PI);
    ctx.stroke();

    // Small brass ID tag
    ctx.fillStyle = '#F2C94C';
    ctx.beginPath();
    ctx.arc(0, unit * 0.94, unit * 0.09, 0, Math.PI * 2);
    ctx.fill();
  }

  // Ears
  if (isCat) {
    // Pointed cat ears
    for (const dir of [-1, 1]) {
      ctx.fillStyle = darkFur;
      ctx.beginPath();
      ctx.moveTo(dir * unit * 0.25, -unit * 0.58);
      ctx.lineTo(dir * unit * 0.86, -unit * 1.18);
      ctx.lineTo(dir * unit * 0.84, -unit * 0.22);
      ctx.closePath();
      ctx.fill();

      ctx.fillStyle = rgbStr(218 * lightMul, 152 * lightMul, 146 * lightMul);
      ctx.beginPath();
      ctx.moveTo(dir * unit * 0.36, -unit * 0.56);
      ctx.lineTo(dir * unit * 0.76, -unit * 1.02);
      ctx.lineTo(dir * unit * 0.74, -unit * 0.34);
      ctx.closePath();
      ctx.fill();
    }
  } else {
    // Expressive folded Kampung/Retriever dog ears
    for (const dir of [-1, 1]) {
      ctx.save();
      ctx.translate(dir * unit * 0.74, -unit * 0.36);
      ctx.rotate(dir * 0.32);
      ctx.fillStyle = darkFur;
      ctx.beginPath();
      ctx.ellipse(0, unit * 0.18, unit * 0.28, unit * 0.54, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }

  // Head
  ctx.fillStyle = mainFur;
  ctx.beginPath();
  ctx.ellipse(0, -unit * 0.14, isCat ? unit * 0.84 : unit * 0.78, unit * 0.72, 0, 0, Math.PI * 2);
  ctx.fill();

  // Procedural Fur Texture Strokes (creates genuine high-frequency edge detail when sharp!)
  ctx.lineWidth = Math.max(1.2, unit * 0.022);
  for (let i = 0; i < 95; i++) {
    const angle = rng() * Math.PI * 2;
    const rad = rng() * unit * 0.68;
    const fx = Math.cos(angle) * rad;
    const fy = -unit * 0.14 + Math.sin(angle) * rad * 0.85;
    const len = unit * (0.06 + rng() * 0.07);
    ctx.strokeStyle = i % 2 === 0
      ? rgbStr(coat.r * lightMul * 1.16, coat.g * lightMul * 1.14, coat.b * lightMul * 1.1, 0.55)
      : rgbStr(coat.r * lightMul * 0.75, coat.g * lightMul * 0.72, coat.b * lightMul * 0.7, 0.5);
    ctx.beginPath();
    ctx.moveTo(fx, fy);
    ctx.lineTo(fx + Math.cos(angle) * len, fy + Math.sin(angle) * len);
    ctx.stroke();
  }

  // Tabby forehead stripes if cat/belang
  if (preset.stripes || isCat) {
    ctx.strokeStyle = darkFur;
    ctx.lineWidth = unit * 0.055;
    ctx.lineCap = 'round';
    for (const dx of [-0.18, 0, 0.18]) {
      ctx.beginPath();
      ctx.moveTo(dx * unit, -unit * 0.68);
      ctx.lineTo(dx * unit * 0.7, -unit * 0.4);
      ctx.stroke();
    }
  }

  // Muzzle (with optional dignified grey muzzle for senior rescues)
  const muzzleTone = preset.seniorGrey
    ? rgbStr(212 * lightMul, 208 * lightMul, 202 * lightMul)
    : chestFur;
  ctx.fillStyle = muzzleTone;
  ctx.beginPath();
  ctx.ellipse(0, unit * 0.12, isCat ? unit * 0.36 : unit * 0.44, isCat ? unit * 0.26 : unit * 0.33, 0, 0, Math.PI * 2);
  ctx.fill();

  // Eyes with lifelike specular catchlights
  for (const dir of [-1, 1]) {
    const ex = dir * unit * 0.33;
    const ey = -unit * 0.2;
    ctx.fillStyle = '#191716';
    ctx.beginPath();
    ctx.ellipse(ex, ey, unit * 0.135, isCat ? unit * 0.145 : unit * 0.13, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = rgbStr(eye.r * (0.75 + brightness * 0.4), eye.g * (0.75 + brightness * 0.4), eye.b * (0.75 + brightness * 0.4));
    ctx.beginPath();
    ctx.arc(ex, ey, unit * 0.105, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#121212';
    ctx.beginPath();
    if (isCat) {
      ctx.ellipse(ex, ey, unit * 0.042, unit * 0.09, 0, 0, Math.PI * 2);
    } else {
      ctx.arc(ex, ey, unit * 0.06, 0, Math.PI * 2);
    }
    ctx.fill();

    // Specular catchlight
    ctx.fillStyle = `rgba(255,255,255,${0.45 + brightness * 0.5})`;
    ctx.beginPath();
    ctx.arc(ex - unit * 0.036, ey - unit * 0.038, unit * 0.034, 0, Math.PI * 2);
    ctx.fill();
  }

  // Nose & gentle mouth
  ctx.fillStyle = isCat ? rgbStr(208 * lightMul, 126 * lightMul, 122 * lightMul) : '#26201D';
  ctx.beginPath();
  if (isCat) {
    ctx.moveTo(-unit * 0.1, unit * 0.03);
    ctx.lineTo(unit * 0.1, unit * 0.03);
    ctx.lineTo(0, unit * 0.15);
    ctx.closePath();
  } else {
    ctx.ellipse(0, unit * 0.05, unit * 0.15, unit * 0.105, 0, 0, Math.PI * 2);
  }
  ctx.fill();

  ctx.strokeStyle = '#2B2420';
  ctx.lineWidth = unit * 0.035;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(0, unit * 0.14);
  ctx.quadraticCurveTo(-unit * 0.12, unit * 0.27, -unit * 0.22, unit * 0.2);
  ctx.moveTo(0, unit * 0.14);
  ctx.quadraticCurveTo(unit * 0.12, unit * 0.27, unit * 0.22, unit * 0.2);
  ctx.stroke();

  // Whiskers for cats
  if (isCat) {
    ctx.strokeStyle = `rgba(248,244,236,${0.45 + brightness * 0.4})`;
    ctx.lineWidth = Math.max(1, unit * 0.018);
    for (const dir of [-1, 1]) {
      for (const wy of [0.08, 0.15, 0.22]) {
        ctx.beginPath();
        ctx.moveTo(dir * unit * 0.22, unit * wy);
        ctx.lineTo(dir * unit * 0.78, unit * (wy - 0.04 + (wy - 0.15) * 0.7));
        ctx.stroke();
      }
    }
  }

  ctx.restore();

  // 3. Apply genuine optical blur when simulating out-of-focus shelter photos
  if (blurRadius >= 0.9) {
    applyBoxBlur(ctx, width, height, blurRadius);
  }
}

export function createPetPortraitDataUrl(options = {}, width = 320, height = 240) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  renderPetStudioCanvas(canvas, options);
  return canvas.toDataURL('image/png');
}
