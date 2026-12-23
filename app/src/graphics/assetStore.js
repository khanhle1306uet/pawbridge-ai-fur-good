// Preloaded Documentary & Studio WebP Asset Store for PawBridge
// Zero external runtime requests; relative `./assets/images/*.webp` paths for GitHub Pages subpath compatibility.

export const PET_IMAGE_MAP = {
  'my-kopi-01': './assets/images/pet_kopi.webp',
  'my-belang-02': './assets/images/pet_belang.webp',
  'my-biskut-03': './assets/images/pet_biskut.webp',
  'my-kaya-04': './assets/images/pet_kaya.webp',
  'my-mochi-05': './assets/images/pet_mochi_tehtarik.webp',
  'my-laksa-06': './assets/images/pet_laksa.webp',
  'my-cendol-07': './assets/images/pet_cendol.webp',
  'my-pau-08': './assets/images/pet_pau.webp'
};

export const PRESET_IMAGE_MAP = {
  'preset-senior-stray': './assets/images/pet_kopi.webp',
  'preset-healthy-puppy': './assets/images/pet_cendol.webp',
  'preset-injured-cat': './assets/images/pet_belang.webp',
  'preset-black-dog': './assets/images/pet_kaya.webp',
  'preset-bonded-cats': './assets/images/pet_mochi_tehtarik.webp',
  'preset-anomaly-scam': './assets/images/pet_pau.webp'
};

export const STATIC_ASSETS = {
  heroScene: './assets/images/hero_courtyard_scene.webp',
  ownerBefore: './assets/images/owner_teh_oyen_before.webp',
  ownerAfter: './assets/images/owner_teh_oyen_after.webp',
  vetVoucher: './assets/images/obj_vet_voucher_card.webp'
};

const loadedImages = new Map();
let preloadPromise = null;

export function getPetImageSrc(petId) {
  return PET_IMAGE_MAP[petId] || STATIC_ASSETS.heroScene;
}

export function getPresetImageSrc(presetId) {
  return PRESET_IMAGE_MAP[presetId] || PET_IMAGE_MAP['my-kopi-01'];
}

export function getLoadedImage(src) {
  if (!src) return null;
  const img = loadedImages.get(src);
  if (img && img.complete && img.naturalWidth > 0) {
    return img;
  }
  return null;
}

export function preloadPawBridgeImages() {
  if (preloadPromise) return preloadPromise;
  if (typeof Image === 'undefined') {
    preloadPromise = Promise.resolve();
    return preloadPromise;
  }

  const allUrls = Array.from(
    new Set([
      ...Object.values(STATIC_ASSETS),
      ...Object.values(PET_IMAGE_MAP),
      ...Object.values(PRESET_IMAGE_MAP)
    ])
  );

  preloadPromise = Promise.all(
    allUrls.map(
      (url) =>
        new Promise((resolve) => {
          const img = new Image();
          img.decoding = 'async';
          img.onload = () => {
            loadedImages.set(url, img);
            resolve(img);
          };
          img.onerror = () => {
            resolve(null);
          };
          img.src = url;
        })
    )
  );

  return preloadPromise;
}

// Aspect-preserving `object-fit: cover` crop onto a 2D Canvas context
export function drawImageCover(ctx, img, targetW, targetH, focusY = 0.5) {
  if (!ctx || !img) return false;
  const srcW = img.naturalWidth || img.width || targetW;
  const srcH = img.naturalHeight || img.height || targetH;
  if (!srcW || !srcH) return false;

  const targetAspect = targetW / targetH;
  const srcAspect = srcW / srcH;

  let sx = 0;
  let sy = 0;
  let sw = srcW;
  let sh = srcH;

  if (srcAspect > targetAspect) {
    sw = srcH * targetAspect;
    sx = (srcW - sw) * 0.5;
  } else if (srcAspect < targetAspect) {
    sh = srcW / targetAspect;
    sy = (srcH - sh) * Math.max(0, Math.min(1, focusY));
  }

  ctx.clearRect(0, 0, targetW, targetH);
  ctx.drawImage(img, sx, sy, sw, sh, 0, 0, targetW, targetH);
  return true;
}
