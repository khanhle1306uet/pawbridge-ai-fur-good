// PawBridge Malaysia — Main SPA Orchestrator & Public Engine Hook
// Coordinates all 5 integrated rescue flows, Behavioral Request Guard, Sandbox Checkout Drawer,
// standalone <pawbridge-widget> custom element registration, and optional runtime loading of
// `assets/pawbridge_models.json` & `assets/metrics_summary.json`.

import { SHELTER_PROFILES } from './data/petfinderCodes.js';
import {
  setModelArtifacts,
  runFullPawBridgeInference,
  runCohortSubmodularAllocator,
  evaluateSelectedInterventions,
  getMetricsSummary,
  getFxRateMyrPerUsd
} from './ml/modelRunner.js';
import { analyzeCanvasPixels } from './ml/visionAnalyzer.js';
import { renderPetStudioCanvas } from './graphics/petArtEngine.js';
import { preloadPawBridgeImages } from './graphics/assetStore.js';
import { BehavioralGuard, solveProofOfWork, runAutomatedBurstVerification } from './security/botShield.js';
import { registerPawBridgeWidget } from './widget/pawbridgeWidget.js';
import { createCheckoutController } from './components/checkoutModal.js';

import { renderCarePoolHub } from './views/carePoolHub.js';
import { renderMlLabView } from './views/mlLabView.js';
import { renderTwinPetView } from './views/twinPetView.js';
import { renderWidgetSandboxView } from './views/widgetSandboxView.js';
import { renderEconomicsShieldView } from './views/economicsShieldView.js';

registerPawBridgeWidget();

const VALID_TABS = [
  'care-pool',
  'ml-lab',
  'twin-pet',
  'widget-sandbox',
  'economics-shield'
];

const appState = {
  activeTab: 'care-pool',
  catalog: structuredClone(SHELTER_PROFILES),
  totalCommunityRaisedRm: 410,
  totalWaitingDaysSaved: 118.4,
  matchingPoolUnlockedRm: 150,
  carePoolRankMode: 'equity'
};

const guard = new BehavioralGuard();
window.addEventListener('pointerdown', () => guard.recordInteraction('pointer'), { passive: true });
window.addEventListener('keydown', () => guard.recordInteraction('key'), { passive: true });

let toastTimer = null;
function showToast(msg) {
  const el = document.getElementById('app-toast');
  if (!el) return;
  el.textContent = msg;
  el.hidden = false;
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    el.hidden = true;
  }, 3600);
}

function updateHeaderKpis() {
  const raisedEl = document.getElementById('header-raised-val');
  const daysEl = document.getElementById('header-days-saved-val');
  if (raisedEl) {
    const tot = appState.totalCommunityRaisedRm + appState.matchingPoolUnlockedRm;
    raisedEl.textContent = `RM ${tot.toLocaleString()} pool`;
  }
  if (daysEl) {
    daysEl.textContent = `RM ${appState.totalCommunityRaisedRm.toLocaleString()} backed`;
  }
}

const checkout = createCheckoutController({
  guard,
  onComplete(order) {
    appState.totalCommunityRaisedRm += Number(order.amountRm || 0);
    appState.totalWaitingDaysSaved += Number(order.daysSaved || 0);

    const pet = appState.catalog.find((p) => p.id === order.petId);
    if (pet) {
      if (order.itemKey === 'guardian_circle') {
        if (pet.guardianCircle.filledSlots < pet.guardianCircle.totalSlots) {
          pet.guardianCircle.filledSlots += 1;
          pet.guardianCircle.guardians.push('You (Verified Sandbox)');
        }
      } else if (!pet.fundedBaskets.includes(order.itemKey)) {
        pet.fundedBaskets.push(order.itemKey);
      }
    }

    updateHeaderKpis();
    renderActiveTab();
    showToast(`Sandbox care voucher issued for ${order.petName} (RM ${order.amountRm} clinical deficit covered)`);
  }
});

const actions = {
  openCheckout: (order) => checkout.openCheckout(order),
  showToast,
  updateHeaderKpis,
  switchTab,
  loadPetIntoMlLab(pet) {
    appState.mlLabProfile = {
      Name: pet.name,
      Type: pet.Type,
      Age: pet.Age,
      Breed1: pet.Breed1,
      Breed2: pet.Breed2,
      Gender: pet.Gender,
      Color1: pet.Color1,
      Color2: pet.Color2,
      Color3: pet.Color3,
      MaturitySize: pet.MaturitySize,
      FurLength: pet.FurLength,
      Vaccinated: pet.Vaccinated,
      Dewormed: pet.Dewormed,
      Sterilized: pet.Sterilized,
      Health: pet.Health,
      Quantity: pet.Quantity,
      Fee: pet.Fee,
      State: pet.State,
      VideoAmt: pet.VideoAmt,
      PhotoAmt: pet.PhotoAmt,
      Description: pet.Description
    };
    appState.mlLabVisual = { ...pet.visualPreset };
    appState.mlLabUploadedImg = null;
    appState.mlLabUploadedName = '';
    switchTab('ml-lab');
  }
};

function renderActiveTab() {
  const viewRoot = document.getElementById('app-view-root');
  if (!viewRoot) return;
  viewRoot.classList.remove('view-enter');
  void viewRoot.offsetWidth;
  viewRoot.classList.add('view-enter');

  document.querySelectorAll('.nav-tab-btn').forEach((btn) => {
    const isAct = btn.getAttribute('data-tab') === appState.activeTab;
    btn.classList.toggle('active', isAct);
    btn.setAttribute('aria-selected', isAct ? 'true' : 'false');
  });

  switch (appState.activeTab) {
    case 'care-pool':
      renderCarePoolHub(viewRoot, appState, actions);
      break;
    case 'ml-lab':
      renderMlLabView(viewRoot, appState, actions);
      break;
    case 'twin-pet':
      renderTwinPetView(viewRoot, appState, actions);
      break;
    case 'widget-sandbox':
      renderWidgetSandboxView(viewRoot, appState, actions);
      break;
    case 'economics-shield':
      renderEconomicsShieldView(viewRoot, appState, actions);
      break;
    default:
      renderCarePoolHub(viewRoot, appState, actions);
  }
}

function switchTab(tabId) {
  if (!VALID_TABS.includes(tabId)) return;
  appState.activeTab = tabId;
  if (window.location.hash !== `#${tabId}`) {
    history.replaceState(null, '', `#${tabId}`);
  }
  renderActiveTab();
  window.scrollTo({ top: 0, behavior: 'instant' });
}

async function loadOptionalBundledModels() {
  // Check inline preloaded global first (zero-fetch offline support), then local static assets
  if (globalThis.__PAWBRIDGE_PRELOADED_MODELS__ || globalThis.__PAWBRIDGE_PRELOADED_METRICS__) {
    setModelArtifacts(
      globalThis.__PAWBRIDGE_PRELOADED_MODELS__ || null,
      globalThis.__PAWBRIDGE_PRELOADED_METRICS__ || null
    );
    return;
  }

  try {
    const [mRes, sRes] = await Promise.allSettled([
      fetch('./assets/pawbridge_models.json'),
      fetch('./assets/metrics_summary.json')
    ]);
    const modelJson =
      mRes.status === 'fulfilled' && mRes.value.ok ? await mRes.value.json() : null;
    const metricsJson =
      sRes.status === 'fulfilled' && sRes.value.ok ? await sRes.value.json() : null;
    setModelArtifacts(modelJson, metricsJson);
  } catch {
    // Offline file:// or fallback — uses built-in calibrated artifacts cleanly
  }
}

// Expose deterministic public engine API for judge-qa & parity verification
globalThis.PawBridgeEngine = {
  runFullPawBridgeInference,
  runCohortSubmodularAllocator,
  evaluateSelectedInterventions,
  analyzeCanvasPixels,
  renderPetStudioCanvas,
  solveProofOfWork,
  runAutomatedBurstVerification,
  getMetricsSummary,
  switchTab,
  getState: () => appState
};

async function initApp() {
  const hashTab = window.location.hash.replace('#', '').trim();
  if (VALID_TABS.includes(hashTab)) {
    appState.activeTab = hashTab;
  }

  document.querySelectorAll('.nav-tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      switchTab(btn.getAttribute('data-tab'));
    });
  });

  window.addEventListener('hashchange', () => {
    const next = window.location.hash.replace('#', '').trim();
    if (VALID_TABS.includes(next) && next !== appState.activeTab) {
      appState.activeTab = next;
      renderActiveTab();
    }
  });

  await Promise.all([loadOptionalBundledModels(), preloadPawBridgeImages()]);
  updateHeaderKpis();
  renderActiveTab();
}

initApp();
