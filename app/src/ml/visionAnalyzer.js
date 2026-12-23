// Client-Side HTML5 Canvas Computer Vision Analyzer (0ms Network, $0.00 Inference Cost)
// Computes deterministic pixel-level diagnostics on any uploaded File/Image/Canvas:
// - Discrete 3x3 Laplacian variance (optical focus / sharpness vs blur)
// - ITU-R BT.601 luminance mean (brightness), under/over-exposure clipping, RMS contrast
// - Warm-to-cool chromatic ratio ((R - B) / (R + G + B))
// - Center-subject rule-of-thirds saliency ratio vs border clutter
// - 12 Pawpularity readiness signals + actionable AI Photo Composition Coach guidance

import {
  extractOpticalFeaturesFromPixels,
  computeOpticalDiagnostics
} from './pawbridgeExactRef.js';

const WORK_SIZE = 192;

export function analyzeCanvasPixels(sourceCanvasOrImg) {
  const t0 = performance.now();
  const work = document.createElement('canvas');
  work.width = WORK_SIZE;
  work.height = WORK_SIZE;
  const ctx = work.getContext('2d', { willReadFrequently: true });

  const natW = sourceCanvasOrImg.naturalWidth || sourceCanvasOrImg.width || WORK_SIZE;
  const natH = sourceCanvasOrImg.naturalHeight || sourceCanvasOrImg.height || WORK_SIZE;
  const aspectRatio = natH > 0 ? natW / natH : 1.33;

  ctx.drawImage(sourceCanvasOrImg, 0, 0, WORK_SIZE, WORK_SIZE);
  const { data } = ctx.getImageData(0, 0, WORK_SIZE, WORK_SIZE);
  const exactOpt = extractOpticalFeaturesFromPixels(data, natW, natH, 4);
  const exactOptDiag = computeOpticalDiagnostics(exactOpt);

  const totalPx = WORK_SIZE * WORK_SIZE;
  const lum = new Float32Array(totalPx);

  let sumY = 0;
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let darkPixels = 0;
  let clippedPixels = 0;

  for (let i = 0; i < totalPx; i++) {
    const idx = i * 4;
    const r = data[idx];
    const g = data[idx + 1];
    const b = data[idx + 2];
    const y = 0.299 * r + 0.587 * g + 0.114 * b;
    lum[i] = y;
    sumY += y;
    sumR += r;
    sumG += g;
    sumB += b;
    if (y < 42) darkPixels++;
    if (y > 246) clippedPixels++;
  }

  const meanY = sumY / totalPx; // 0..255
  let varY = 0;
  for (let i = 0; i < totalPx; i++) {
    const d = lum[i] - meanY;
    varY += d * d;
  }
  const rmsContrast = Math.sqrt(varY / totalPx); // typically 18..78

  // 3x3 Discrete Laplacian Filter [0,1,0; 1,-4,1; 0,1,0] + Center vs Border Saliency
  let sumLap = 0;
  let sumLapSq = 0;
  let lapCount = 0;

  let centerEnergy = 0;
  let centerCount = 0;
  let borderEnergy = 0;
  let borderCount = 0;

  const cMin = Math.floor(WORK_SIZE * 0.21);
  const cMax = Math.ceil(WORK_SIZE * 0.79);

  for (let y = 1; y < WORK_SIZE - 1; y++) {
    for (let x = 1; x < WORK_SIZE - 1; x++) {
      const c = lum[y * WORK_SIZE + x];
      const top = lum[(y - 1) * WORK_SIZE + x];
      const bot = lum[(y + 1) * WORK_SIZE + x];
      const left = lum[y * WORK_SIZE + (x - 1)];
      const right = lum[y * WORK_SIZE + (x + 1)];

      const lap = top + bot + left + right - 4 * c;
      sumLap += lap;
      sumLapSq += lap * lap;
      lapCount++;

      const gradMag = Math.abs(right - left) + Math.abs(bot - top) + Math.abs(c - meanY) * 0.35;
      if (x >= cMin && x <= cMax && y >= cMin && y <= cMax) {
        centerEnergy += gradMag;
        centerCount++;
      } else {
        borderEnergy += gradMag;
        borderCount++;
      }
    }
  }

  const meanLap = sumLap / Math.max(1, lapCount);
  const laplacianVariance = sumLapSq / Math.max(1, lapCount) - meanLap * meanLap;

  // Normalize metrics onto intuitive 0..100 scales + raw continuous features for ML modelRunner
  // Sharp canvas/photo typically has laplacianVariance 140..900+; blurry has 8..65
  const sharpnessScore = Math.max(4, Math.min(99, Math.round(100 * (1 - Math.exp(-laplacianVariance / 155)))));
  const brightnessScore = Math.max(3, Math.min(99, Math.round((meanY / 230) * 100)));
  const contrastScore = Math.max(5, Math.min(99, Math.round((rmsContrast / 64) * 100)));

  const meanR = sumR / totalPx;
  const meanG = sumG / totalPx;
  const meanB = sumB / totalPx;
  const imgMeanRgb = (meanR + meanG + meanB) / 3;

  // RGB std & skewness (0..255 scale matching mergedtrain.csv img_mean, img_std, img_skew)
  let rgbVarSum = 0;
  let rgbSkewSum = 0;
  for (let i = 0; i < totalPx; i++) {
    const idx = i * 4;
    const dr = data[idx] - imgMeanRgb;
    const dg = data[idx + 1] - imgMeanRgb;
    const db = data[idx + 2] - imgMeanRgb;
    rgbVarSum += dr * dr + dg * dg + db * db;
    rgbSkewSum += dr * dr * dr + dg * dg * dg + db * db * db;
  }
  const nRgb = totalPx * 3;
  const imgStdRgb = Math.sqrt(rgbVarSum / nRgb);
  const imgSkewRgb = imgStdRgb > 1e-6 ? (rgbSkewSum / nRgb) / (imgStdRgb * imgStdRgb * imgStdRgb) : 0;

  const warmthRaw = (meanR - meanB) / (meanR + meanG + meanB + 1); // -0.25..+0.30
  const warmthScore = Math.max(5, Math.min(99, Math.round(50 + warmthRaw * 210)));

  const centerMean = centerEnergy / Math.max(1, centerCount);
  const borderMean = borderEnergy / Math.max(1, borderCount);
  const framingRatio = centerMean / Math.max(1, borderMean + 4); // > 1.25 means clean subject focus
  const framingScore = Math.max(12, Math.min(98, Math.round(Math.min(1.9, framingRatio) / 1.85 * 100)));

  const darkPct = Math.round((darkPixels / totalPx) * 100);
  const clippedPct = Math.round((clippedPixels / totalPx) * 100);

  // Derive 12 Pawpularity Readiness Flags from real pixel measurements (both space & underscore keys)
  const subjFocusVal = sharpnessScore >= 48 && framingScore >= 56 ? 1 : 0;
  const flags = {
    'Subject Focus': subjFocusVal,
    Subject_Focus: subjFocusVal,
    Eyes: sharpnessScore >= 42 && brightnessScore >= 40 ? 1 : 0,
    Face: framingScore >= 52 ? 1 : 0,
    Near: framingScore >= 64 ? 1 : 0,
    Action: contrastScore >= 55 && sharpnessScore >= 52 ? 1 : 0,
    Accessory: warmthScore >= 62 && contrastScore >= 54 ? 1 : 0,
    Group: 0,
    Collage: 0,
    Human: 0,
    Occlusion: framingScore < 46 || darkPct > 45 ? 1 : 0,
    Info: 0,
    Blur: sharpnessScore < 42 ? 1 : 0
  };

  // Overall Photo Readiness Composite (0..100)
  const brightnessPenalty = brightnessScore < 38 ? (38 - brightnessScore) * 0.85 : brightnessScore > 92 ? (brightnessScore - 92) * 1.1 : 0;
  const compositeReadiness = Math.max(
    12,
    Math.min(
      99,
      Math.round(
        0.34 * sharpnessScore +
        0.26 * Math.min(88, brightnessScore) +
        0.16 * contrastScore +
        0.16 * framingScore +
        0.08 * warmthScore -
        brightnessPenalty
      )
    )
  );

  // Actionable Coaching Tips for Rescuers & Pet Owners
  const coachingTips = [];
  if (sharpnessScore < 45) {
    coachingTips.push({
      severity: 'high',
      metric: `Sharpness ${sharpnessScore}/100 (Blur Detected)`,
      tip: 'Tap the pet’s eyes on your phone screen to lock focus and hold steady at eye level; blurry coats drop click-through by ~24%.'
    });
  }
  if (brightnessScore < 42 || darkPct > 38) {
    coachingTips.push({
      severity: 'high',
      metric: `Brightness ${brightnessScore}/100 (${darkPct}% Shadow)`,
      tip: 'Face the pet toward an open window or shaded morning porch (7:30–9:30 AM Malaysian daylight) especially for dark/black coats.'
    });
  }
  if (framingScore < 58) {
    coachingTips.push({
      severity: 'medium',
      metric: `Subject Framing ${framingScore}/100`,
      tip: 'Step half a meter closer and crouch below kennel bar height so your pet’s face and chest fill ~60% of the center frame.'
    });
  }
  if (warmthScore < 44) {
    coachingTips.push({
      severity: 'low',
      metric: `Color Warmth ${warmthScore}/100 (Cool Fluorescent Cast)`,
      tip: 'Place a warm beige towel or wooden mat underneath rather than cold grey concrete flooring.'
    });
  }
  if (coachingTips.length === 0) {
    coachingTips.push({
      severity: 'good',
      metric: `Studio-Ready (${compositeReadiness}/100)`,
      tip: 'Crisp eye-level focus, balanced natural daylight, and warm background separation — ready for top organic adopter engagement!'
    });
  }

  return {
    width: natW,
    height: natH,
    rows: natH,
    columns: natW,
    channels: 3,
    aspectRatio: Number(aspectRatio.toFixed(3)),
    img_mean: Number(imgMeanRgb.toFixed(4)),
    img_std: Number(imgStdRgb.toFixed(4)),
    img_skew: Number(imgSkewRgb.toFixed(4)),
    red_mean: Number(meanR.toFixed(4)),
    green_mean: Number(meanG.toFixed(4)),
    blue_mean: Number(meanB.toFixed(4)),
    laplacianVariance: Number(laplacianVariance.toFixed(2)),
    meanLuminance: Number(meanY.toFixed(2)),
    rmsContrast: Number(rmsContrast.toFixed(2)),
    warmthRaw: Number(warmthRaw.toFixed(4)),
    framingRatio: Number(framingRatio.toFixed(3)),
    darkPct,
    clippedPct,
    sharpnessScore,
    brightnessScore,
    contrastScore,
    warmthScore,
    framingScore,
    compositeReadiness: Math.round(exactOptDiag.optical_quality_score),
    rawPixels192: data,
    exactOptical: exactOpt,
    exactOpticalDiagnostics: exactOptDiag,
    flags: exactOptDiag.suggested_flags,
    coachingTips,
    visionMs: Number((performance.now() - t0).toFixed(2))
  };
}

export function loadFileToImage(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error('Failed to read uploaded image file.'));
    reader.onload = () => {
      const img = new Image();
      img.onload = () => resolve({ img, dataUrl: reader.result });
      img.onerror = () => reject(new Error('Uploaded file is not a valid browser image.'));
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  });
}
