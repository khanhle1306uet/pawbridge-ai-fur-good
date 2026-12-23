// Zero-Dependency Deterministic Static Builder for PawBridge (`app/` -> `app/dist/`)
// Produces:
// - dist/index.html
// - dist/favicon.svg & dist/favicon.ico (single-color #1F513F mark with #FDFBF7 paw)
// - dist/pawbridge-widget.js (Standalone single-file Web Component <script> bundle)
// - dist/widget-demo.html (Standalone external host page verifying 1-line <pawbridge-widget> embed)
// - dist/assets/pawbridge.css + ES modules + images/*.webp + fonts/*.woff2 + ML bundles

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { FALLBACK_METRICS_SUMMARY } from '../src/ml/modelRunner.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const APP_ROOT = path.resolve(__dirname, '..');
const SRC_DIR = path.join(APP_ROOT, 'src');
const DIST_DIR = path.join(APP_ROOT, 'dist');
const ASSETS_DIR = path.join(DIST_DIR, 'assets');
const ML_EXPORTS_DIR = path.resolve(APP_ROOT, '..', 'ml', 'exports');

function copyDirRecursive(src, dest) {
  fs.mkdirSync(dest, { recursive: true });
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    const srcPath = path.join(src, entry.name);
    const destPath = path.join(dest, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === 'styles' || entry.name === 'assets') continue;
      copyDirRecursive(srcPath, destPath);
    } else if (entry.isFile() && entry.name.endsWith('.js')) {
      fs.copyFileSync(srcPath, destPath);
    }
  }
}

function copyStaticMediaAndFonts() {
  const imgSrcDir = path.join(SRC_DIR, 'assets', 'images');
  const imgDestDir = path.join(ASSETS_DIR, 'images');
  if (fs.existsSync(imgSrcDir)) {
    fs.mkdirSync(imgDestDir, { recursive: true });
    for (const f of fs.readdirSync(imgSrcDir)) {
      if (f.endsWith('.webp') || f.endsWith('.svg') || f.endsWith('.png')) {
        fs.copyFileSync(path.join(imgSrcDir, f), path.join(imgDestDir, f));
      }
    }
  }

  const fontSrcDir = path.join(SRC_DIR, 'assets', 'fonts');
  const fontDestDir = path.join(ASSETS_DIR, 'fonts');
  if (fs.existsSync(fontSrcDir)) {
    fs.mkdirSync(fontDestDir, { recursive: true });
    for (const f of fs.readdirSync(fontSrcDir)) {
      if (f.endsWith('.woff2')) {
        fs.copyFileSync(path.join(fontSrcDir, f), path.join(fontDestDir, f));
      }
    }
  }
}

function buildStandaloneWidget() {
  const widgetSrc = fs.readFileSync(path.join(SRC_DIR, 'widget', 'pawbridgeWidget.js'), 'utf8');
  const stripped = widgetSrc
    .replace(/^export\s+class\s+/gm, 'class ')
    .replace(/^export\s+function\s+/gm, 'function ');

  const iife = `/*! PawBridge Standalone 1-Line Shelter Widget v1.0.0 | MIT License | $0.00 Static Embed */\n(() => {\n"use strict";\n${stripped}\n})();\n`;
  fs.writeFileSync(path.join(DIST_DIR, 'pawbridge-widget.js'), iife, 'utf8');
}

function buildFavicons() {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">
  <rect width="32" height="32" rx="8" fill="#1F513F"/>
  <circle cx="10.5" cy="12.2" r="2.4" fill="#FDFBF7"/>
  <circle cx="16" cy="9.8" r="2.4" fill="#FDFBF7"/>
  <circle cx="21.5" cy="12.2" r="2.4" fill="#FDFBF7"/>
  <path d="M10.4 21.2c0-3 2.5-5.2 5.6-5.2s5.6 2.2 5.6 5.2c0 1.8-1.4 2.8-3.2 2.8-.9 0-1.6-.35-2.4-.35s-1.5.35-2.4.35c-1.8 0-3.2-1-3.2-2.8z" fill="#FDFBF7"/>
</svg>`;
  fs.writeFileSync(path.join(DIST_DIR, 'favicon.svg'), svg, 'utf8');

  const minimalIcoHex =
    '0000010001001010000001002000680400001600000028000000100000002000000001002000000000000004000000000000000000000000000000000000';
  const pixelBytes = Buffer.alloc(16 * 16 * 4 + 64, 0);
  for (let i = 0; i < 16 * 16; i++) {
    pixelBytes[i * 4 + 0] = 0x3f; // B (#1F513F)
    pixelBytes[i * 4 + 1] = 0x51; // G
    pixelBytes[i * 4 + 2] = 0x1f; // R
    pixelBytes[i * 4 + 3] = 0xff; // A
  }
  const icoBuf = Buffer.concat([Buffer.from(minimalIcoHex, 'hex'), pixelBytes]);
  fs.writeFileSync(path.join(DIST_DIR, 'favicon.ico'), icoBuf);
}

function syncMlExports() {
  const mlModelPath = path.join(ML_EXPORTS_DIR, 'pawbridge_models.json');
  const mlMetricsPath = path.join(ML_EXPORTS_DIR, 'metrics_summary.json');
  const benchSrcPath = path.join(SRC_DIR, 'data', 'benchmark_latency.json');

  let modelsObj = { version: 'calibrated-ensemble-v1', models: null };
  let metricsObj = FALLBACK_METRICS_SUMMARY;
  let syncedRealModels = false;

  if (fs.existsSync(mlModelPath)) {
    try {
      modelsObj = JSON.parse(fs.readFileSync(mlModelPath, 'utf8'));
      syncedRealModels = true;
    } catch (e) {
      console.warn('Warning: Could not parse ml/exports/pawbridge_models.json:', e.message);
    }
  }

  if (fs.existsSync(mlMetricsPath)) {
    try {
      metricsObj = JSON.parse(fs.readFileSync(mlMetricsPath, 'utf8'));
    } catch (e) {
      console.warn('Warning: Could not parse ml/exports/metrics_summary.json:', e.message);
    }
  }

  let benchObj = null;
  if (fs.existsSync(benchSrcPath)) {
    try {
      benchObj = JSON.parse(fs.readFileSync(benchSrcPath, 'utf8'));
      fs.writeFileSync(path.join(DIST_DIR, 'benchmark_latency.json'), JSON.stringify(benchObj, null, 2), 'utf8');
    } catch (e) {
      console.warn('Warning: Could not parse benchmark_latency.json:', e.message);
    }
  }

  fs.writeFileSync(path.join(ASSETS_DIR, 'pawbridge_models.json'), JSON.stringify(modelsObj), 'utf8');
  fs.writeFileSync(path.join(ASSETS_DIR, 'metrics_summary.json'), JSON.stringify(metricsObj, null, 2), 'utf8');

  const preloadJs =
    `globalThis.__PAWBRIDGE_PRELOADED_MODELS__ = ${JSON.stringify(modelsObj)};\n` +
    `globalThis.__PAWBRIDGE_PRELOADED_METRICS__ = ${JSON.stringify(metricsObj)};\n` +
    `globalThis.__PAWBRIDGE_BENCHMARK_LATENCY__ = ${JSON.stringify(benchObj)};\n`;
  fs.writeFileSync(path.join(ASSETS_DIR, 'pawbridge-preload.js'), preloadJs, 'utf8');

  return { syncedRealModels, modelsSizeKb: (JSON.stringify(modelsObj).length / 1024).toFixed(1) };
}

function buildHtmlFiles() {
  const template = fs.readFileSync(path.join(SRC_DIR, 'index.template.html'), 'utf8');
  const finalHtml = template.replace(
    '<!--__PAWBRIDGE_PRELOAD_SCRIPT__-->',
    '<script src="./assets/pawbridge-preload.js"></script>'
  );
  fs.writeFileSync(path.join(DIST_DIR, 'index.html'), finalHtml, 'utf8');

  const widgetDemoHtml = `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>PawBridge — Standalone shelter widget demo</title>
  <link rel="icon" type="image/svg+xml" href="./favicon.svg" />
  <style>
    @font-face {
      font-family: 'Newsreader';
      src: url('./assets/fonts/newsreader-400.woff2') format('woff2');
      font-weight: 400;
      font-style: normal;
      font-display: swap;
    }
    @font-face {
      font-family: 'Instrument Sans';
      src: url('./assets/fonts/instrument-sans-400.woff2') format('woff2');
      font-weight: 400;
      font-style: normal;
      font-display: swap;
    }
    @font-face {
      font-family: 'Instrument Sans';
      src: url('./assets/fonts/instrument-sans-500.woff2') format('woff2');
      font-weight: 500;
      font-style: normal;
      font-display: swap;
    }
  </style>
  <script src="./pawbridge-widget.js" defer></script>
</head>
<body style="margin:0;padding:48px 24px;background:#F7F4EE;color:#1F1B16;font-family:'Instrument Sans',-apple-system,BlinkMacSystemFont,sans-serif;-webkit-font-smoothing:antialiased;">
  <div style="max-width:560px;margin:0 auto;">
    <p style="margin:0 0 8px;font-size:12px;color:#7B7266;">External shelter host preview</p>
    <h1 style="font-family:'Newsreader',Georgia,serif;font-weight:400;font-size:32px;line-height:1.15;letter-spacing:-0.02em;color:#1F1B16;margin:0 0 8px;">Subang foster listing embed</h1>
    <p style="color:#5E554A;margin:0 0 24px;font-size:14px;line-height:1.5;">Standalone custom element mounted with one script tag and Shadow DOM style isolation</p>
    <pawbridge-widget
      pet-id="my-kopi-01"
      pet-name="Pak Cik Kopi"
      species="Dog"
      age-months="108"
      state="Selangor"
      vaccinated="2"
      dewormed="1"
      sterilized="2"
      health="2"
      photo-score="34"
      guardian-filled="4"
      photo-url="./assets/images/pet_kopi.webp"
      lang="en"
    ></pawbridge-widget>
  </div>
</body>
</html>`;
  fs.writeFileSync(path.join(DIST_DIR, 'widget-demo.html'), widgetDemoHtml, 'utf8');
}

function main() {
  const t0 = performance.now();
  fs.rmSync(path.join(APP_ROOT, 'debug.log'), { force: true });
  fs.rmSync(DIST_DIR, { recursive: true, force: true });
  fs.mkdirSync(ASSETS_DIR, { recursive: true });

  copyDirRecursive(SRC_DIR, ASSETS_DIR);
  fs.renameSync(path.join(ASSETS_DIR, 'main.js'), path.join(ASSETS_DIR, 'pawbridge-app.js'));
  copyStaticMediaAndFonts();

  fs.copyFileSync(
    path.join(SRC_DIR, 'styles', 'editorial.css'),
    path.join(ASSETS_DIR, 'pawbridge.css')
  );

  buildStandaloneWidget();
  buildFavicons();
  const { syncedRealModels, modelsSizeKb } = syncMlExports();
  buildHtmlFiles();

  const elapsed = (performance.now() - t0).toFixed(1);
  console.log(
    `[PawBridge Build] Built app/dist/ in ${elapsed}ms | ML Export Synced: ${syncedRealModels} (${modelsSizeKb} KB)`
  );
}

main();
