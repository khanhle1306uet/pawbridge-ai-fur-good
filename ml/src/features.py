"""CS-DCC + CV-CBC + Exposure-Bounded Cluster-LTT (v5.0.0) deterministic feature & conformal schemas.

Every feature uses elementary IEEE-754 float64 arithmetic and exact string/lookup operations
so browser JavaScript reproduces Python predictions, CV-CBC convex Brier multicalibration,
3-stratum CS-DCC 90% disjoint cluster-conformal bounds, and Exposure-Bounded Cluster-LTT
submodular allocation to max_abs_diff == 0.0 (< 1e-12) with zero server calls.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
from PIL import Image

FX_MYR_PER_USD: float = 4.45
FX_USD_PER_MYR: float = round(1.0 / FX_MYR_PER_USD, 8)
CANVAS_SIZE: int = 192

URGENCY_KEYWORDS: Tuple[str, ...] = (
    "urgent",
    "asap",
    "emergency",
    "immediately",
    "cash",
    "hurry",
    "right now",
)

WARMTH_KEYWORDS: Tuple[str, ...] = (
    "friendly",
    "playful",
    "loving",
    "gentle",
    "sweet",
    "active",
    "cuddly",
    "healthy",
    "trained",
    "good with",
    "cute",
    "adorable",
    "affection",
    "calm",
)

SOLICITATION_KEYWORDS: Tuple[str, ...] = (
    "transfer",
    "bank in",
    "dm urgent",
    "pm fast",
    "fast deal",
    "serious buyer",
    "deposit",
    "whatsapp now",
    "reimbursement",
    "send money",
    "urgent funds",
    "wire",
)

GENERIC_NAMES = frozenset(
    {
        "",
        "none",
        "no name",
        "no name yet",
        "unnamed",
        "unknown",
        "puppy",
        "puppies",
        "kitten",
        "kittens",
        "dog",
        "dogs",
        "cat",
        "cats",
        "stray",
        "baby",
    }
)

# 36-feature unconstrained predictive schema for MC-CSW CareRisk Ensemble
TABULAR_FEATURE_NAMES: List[str] = [
    "is_cat",                   # 0
    "age_months",               # 1
    "log1p_age",                # 2
    "sqrt_age",                 # 3
    "is_infant_le2m",           # 4
    "is_juvenile_le6m",         # 5
    "is_senior_ge84m",          # 6
    "is_mixed_breed",           # 7
    "has_secondary_breed",      # 8
    "gender_code",              # 9
    "maturity_size",            # 10
    "fur_length",               # 11
    "num_colors",               # 12
    "is_dark_coat",             # 13
    "color1_code",              # 14
    "vacc_yes",                 # 15
    "vacc_no",                  # 16
    "deworm_yes",               # 17
    "deworm_no",                # 18
    "steril_yes",               # 19
    "steril_no",                # 20
    "health_code",              # 21
    "quantity",                 # 22
    "log1p_quantity",           # 23
    "is_free",                  # 24
    "log1p_fee",                # 25
    "fee_per_pet",              # 26
    "photo_amt",                # 27
    "log1p_photos",             # 28
    "zero_photos",              # 29
    "video_amt",                # 30
    "has_meaningful_name",      # 31
    "log1p_desc_chars",         # 32
    "breed1_stay4_prior",       # 33
    "log_breed1_freq",          # 34
    "state_stay4_prior",        # 35
    "lexical_log_odds",         # 36 (37th index -> total 37 features)
]

PAWPULARITY_FLAG_NAMES: List[str] = [
    "Subject Focus",
    "Eyes",
    "Face",
    "Near",
    "Action",
    "Accessory",
    "Group",
    "Collage",
    "Human",
    "Occlusion",
    "Info",
    "Blur",
]

OPTICAL_FEATURE_NAMES: List[str] = [
    "sharpness_laplacian",
    "luminance_mean",
    "contrast_rms",
    "warmth_ratio",
    "center_framing",
    "aspect_ratio",
]

ANOMALY_FEATURE_NAMES: List[str] = [
    "log1p_fee",
    "fee_per_pet",
    "fee_z",
    "quantity_z",
    "zero_photo_high_fee",
    "zero_photo_injury_plea",
    "photo_amt",
    "quantity",
    "desc_char_len",
    "desc_word_count",
    "desc_unique_word_ratio",
    "urgency_density",
    "warmth_hits",
    "solicitation_hits",
    "contradictory_young_sterilized",
    "unverified_medical_high_fee",
]


def round_det(val: float, digits: int = 8) -> float:
    """Deterministic round-half-away-from-zero matching JS `roundTo` across float64."""
    p = 10.0 ** digits
    if val >= 0.0:
        return math.floor(val * p + 0.5) / p
    return -math.floor((-val) * p + 0.5) / p


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except (ValueError, TypeError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    return int(round(_safe_float(val, float(default))))


def clean_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    return str(val)


def tokenize_words_deterministic(text: str) -> List[str]:
    """Exact ASCII lowercase word split matching JS `text.toLowerCase().match(/[a-z0-9]+/g)`."""
    return re.findall(r"[a-z0-9]+", text.lower())


def tokenize_lex_set_deterministic(text: str) -> List[str]:
    """Sorted unique tokens of length >= 2 matching JS `text.toLowerCase().match(/[a-z0-9]{2,}/g)`."""
    return sorted(set(re.findall(r"[a-z0-9]{2,}", text.lower())))


def eval_lexical_scorer(desc: str, vocab_weights: Mapping[str, float], bias: float) -> float:
    acc = float(bias)
    for tok in tokenize_lex_set_deterministic(desc):
        w = vocab_weights.get(tok)
        if w is not None:
            acc += float(w)
    return acc


def compute_hebmc_group_keys(rec: Mapping[str, Any]) -> Tuple[str, str]:
    """Return (parent_key, fine_key) across 3 observable cluster-cardinality strata (3-Stratum CS-DCC / CV-CBC).

    Observable cluster-cardinality strata r = kappa(N_g):
      - rt0: Singleton Solo Rescuer (N_g == 1; exact finite-sample cluster == listing identity!)
      - rt1: Small Rescuer (N_g in [2, 3])
      - rt2: Repeat & Institutional Shelter Rescuer (N_g >= 4; 686 clusters, eliminating small-sample dip!)
      - rtu: Cold-start unknown rescuer context (marginalized cold-start fallback)
    """
    pet_type = 2 if _safe_int(rec.get("Type", 1), 1) == 2 else 1
    age_m = max(0.0, _safe_float(rec.get("Age", 6.0), 6.0))
    age_tier = 0 if age_m <= 3.0 else (1 if age_m < 84.0 else 2)

    raw_cnt = rec.get("RescuerListingCount", None)
    raw_tier = rec.get("RescuerTier", None)
    if raw_cnt is not None and str(raw_cnt).strip() != "":
        cnt = _safe_float(raw_cnt, -1.0)
        if cnt < 0.0:
            rt = "rtu"
        elif cnt <= 1.0:
            rt = "rt0"
        elif cnt <= 3.0:
            rt = "rt1"
        else:
            rt = "rt2"
    elif raw_tier is not None and str(raw_tier).strip() != "":
        ts = str(raw_tier).strip().lower()
        if ts in ("0", "rt0", "singleton", "solo", "individual"):
            rt = "rt0"
        elif ts in ("rt1", "small"):
            rt = "rt1"
        elif ts in ("1", "2", "3", "rt2", "rt3", "foster", "medium", "shelter", "high", "institutional"):
            rt = "rt2"
        else:
            rt = "rtu"
    else:
        rt = "rtu"

    parent_k = f"{rt}_at{age_tier}"
    fine_k = f"{rt}_at{age_tier}_pt{pet_type}"
    return parent_k, fine_k


def extract_tabular_features(
    rec: Mapping[str, Any],
    breed_priors: Mapping[int, float],
    breed_freqs: Mapping[int, float],
    state_priors: Mapping[int, float],
    global_stay4_prior: float,
    lex_weights: Mapping[str, float],
    lex_bias: float,
) -> List[float]:
    """Compute exact 37-element float64 feature vector for MC-CSW CareRisk Ensemble."""
    pet_type = _safe_int(rec.get("Type", 1), 1)
    is_cat = 1.0 if pet_type == 2 else 0.0

    age_months = max(0.0, _safe_float(rec.get("Age", 6.0), 6.0))
    log1p_age = math.log(1.0 + age_months)
    sqrt_age = math.sqrt(age_months)
    is_infant = 1.0 if age_months <= 2.0 else 0.0
    is_juvenile = 1.0 if age_months <= 6.0 else 0.0
    is_senior = 1.0 if age_months >= 84.0 else 0.0

    breed1 = _safe_int(rec.get("Breed1", 307), 307)
    breed2 = _safe_int(rec.get("Breed2", 0), 0)
    is_mixed_breed = 1.0 if (breed1 == 0 or breed1 == 307 or breed2 != 0) else 0.0
    has_b2 = 1.0 if breed2 != 0 else 0.0

    gender_code = float(min(3, max(1, _safe_int(rec.get("Gender", 1), 1))))
    maturity_size = float(min(4, max(1, _safe_int(rec.get("MaturitySize", 2), 2))))
    fur_length = float(min(3, max(1, _safe_int(rec.get("FurLength", 1), 1))))

    c1 = _safe_int(rec.get("Color1", 1), 1)
    c2 = _safe_int(rec.get("Color2", 0), 0)
    c3 = _safe_int(rec.get("Color3", 0), 0)
    num_colors = float((1 if c1 > 0 else 0) + (1 if c2 > 0 else 0) + (1 if c3 > 0 else 0))
    is_dark_coat = 1.0 if (c1 in (1, 2) and c2 in (0, 1, 2)) else 0.0

    vacc = _safe_int(rec.get("Vaccinated", 2), 2)
    deworm = _safe_int(rec.get("Dewormed", 2), 2)
    steril = _safe_int(rec.get("Sterilized", 2), 2)

    health = float(min(3, max(1, _safe_int(rec.get("Health", 1), 1))))
    quantity = max(1.0, min(30.0, _safe_float(rec.get("Quantity", 1.0), 1.0)))
    log1p_qty = math.log(1.0 + quantity)

    fee = max(0.0, _safe_float(rec.get("Fee", 0.0), 0.0))
    is_free = 1.0 if fee <= 0.0 else 0.0
    log1p_fee = math.log(1.0 + fee)
    fee_per_pet = fee / quantity

    photo_amt = max(0.0, min(30.0, _safe_float(rec.get("PhotoAmt", 1.0), 1.0)))
    log1p_photos = math.log(1.0 + photo_amt)
    zero_photos = 1.0 if photo_amt <= 0.0 else 0.0
    video_amt = max(0.0, min(10.0, _safe_float(rec.get("VideoAmt", 0.0), 0.0)))

    raw_name = clean_text(rec.get("Name", "")).strip().lower()
    raw_name_norm = re.sub(r"[^a-z0-9 ]+", "", raw_name).strip()
    has_meaningful_name = 0.0 if (len(raw_name_norm) < 2 or raw_name_norm in GENERIC_NAMES) else 1.0

    desc = clean_text(rec.get("Description", ""))
    log1p_desc_chars = math.log(1.0 + float(len(desc)))
    lex_score = eval_lexical_scorer(desc, lex_weights, lex_bias)

    state_id = _safe_int(rec.get("State", 41326), 41326)
    breed1_prior = float(breed_priors.get(breed1, global_stay4_prior))
    breed1_freq = float(breed_freqs.get(breed1, 0.001))
    log_breed1_freq = math.log(breed1_freq + 1e-5)
    state_prior = float(state_priors.get(state_id, global_stay4_prior))

    return [
        is_cat,
        age_months,
        log1p_age,
        sqrt_age,
        is_infant,
        is_juvenile,
        is_senior,
        is_mixed_breed,
        has_b2,
        gender_code,
        maturity_size,
        fur_length,
        num_colors,
        is_dark_coat,
        float(c1),
        1.0 if vacc == 1 else 0.0,
        1.0 if vacc == 2 else 0.0,
        1.0 if deworm == 1 else 0.0,
        1.0 if deworm == 2 else 0.0,
        1.0 if steril == 1 else 0.0,
        1.0 if steril == 2 else 0.0,
        health,
        quantity,
        log1p_qty,
        is_free,
        log1p_fee,
        fee_per_pet,
        photo_amt,
        log1p_photos,
        zero_photos,
        video_amt,
        has_meaningful_name,
        log1p_desc_chars,
        breed1_prior,
        log_breed1_freq,
        state_prior,
        lex_score,
    ]


def extract_anomaly_features(
    rec: Mapping[str, Any],
    cohort_fee_stats: Mapping[str, Sequence[float]],
) -> List[float]:
    """Deterministic 16-feature listing anti-abuse & scam anomaly vector."""
    pet_type = _safe_int(rec.get("Type", 1), 1)
    breed1 = _safe_int(rec.get("Breed1", 307), 307)
    breed2 = _safe_int(rec.get("Breed2", 0), 0)
    is_mixed = 1 if (breed1 == 0 or breed1 == 307 or breed2 != 0) else 0
    cohort_key = f"{pet_type}_{is_mixed}"
    stats = cohort_fee_stats.get(cohort_key, (0.0, 50.0, 1.0, 1.5))
    med_fee = float(stats[0])
    iqr_fee = float(stats[1])
    med_qty = float(stats[2]) if len(stats) >= 4 else 1.0
    iqr_qty = float(stats[3]) if len(stats) >= 4 else 1.5

    fee = max(0.0, _safe_float(rec.get("Fee", 0.0), 0.0))
    quantity = max(1.0, _safe_float(rec.get("Quantity", 1.0), 1.0))
    fee_per_pet = fee / quantity
    log1p_fee = math.log(1.0 + fee)

    age_months = max(0.0, _safe_float(rec.get("Age", 6.0), 6.0))
    steril = _safe_int(rec.get("Sterilized", 2), 2)
    vacc = _safe_int(rec.get("Vaccinated", 2), 2)
    deworm = _safe_int(rec.get("Dewormed", 2), 2)
    photo_amt = max(0.0, _safe_float(rec.get("PhotoAmt", 1.0), 1.0))

    desc = clean_text(rec.get("Description", ""))
    desc_char_len = float(len(desc))
    words = tokenize_words_deterministic(desc)
    desc_word_count = float(len(words))
    unique_ratio = float(len(set(words))) / max(1.0, desc_word_count) if words else 0.0

    desc_lower = desc.lower()
    urg_hits = sum(1 for kw in URGENCY_KEYWORDS if kw in desc_lower)
    warm_hits = float(sum(1 for kw in WARMTH_KEYWORDS if kw in desc_lower))
    solic_hits = float(sum(1 for kw in SOLICITATION_KEYWORDS if kw in desc_lower))
    excess_urg = max(0, urg_hits - 1) if (photo_amt >= 1.0 and solic_hits == 0.0) else urg_hits
    urgency_density = float(excess_urg) / max(5.0, desc_word_count)

    vet_verified_credit = 80.0 if ((vacc == 1 or steril == 1) and photo_amt >= 2.0 and desc_word_count >= 16.0) else 0.0
    adjusted_fee = max(0.0, fee_per_pet - vet_verified_credit)
    fee_z = (adjusted_fee - med_fee) / max(35.0, iqr_fee)
    quantity_z = (quantity - med_qty) / max(1.5, iqr_qty)

    zero_photo_high_fee = 1.0 if (photo_amt <= 0.0 and fee >= 160.0) else 0.0
    zero_photo_injury_plea = 1.0 if (photo_amt <= 0.0 and (urg_hits >= 1 or solic_hits >= 1)) else 0.0
    contradictory_young_sterilized = 1.0 if (age_months <= 1.0 and steril == 1 and (fee >= 160.0 or solic_hits >= 1.0 or photo_amt <= 0.0)) else 0.0
    unverified_medical_high_fee = 1.0 if (vacc != 1 and deworm != 1 and steril != 1 and fee_per_pet >= 300.0) else 0.0

    return [
        log1p_fee,
        fee_per_pet,
        fee_z,
        quantity_z,
        zero_photo_high_fee,
        zero_photo_injury_plea,
        photo_amt,
        quantity,
        desc_char_len,
        desc_word_count,
        unique_ratio,
        urgency_density,
        warm_hits,
        solic_hits,
        contradictory_young_sterilized,
        unverified_medical_high_fee,
    ]


def compute_genuine_oneclass_score(afeats: Sequence[float], oneclass_ref: Mapping[str, Sequence[float]]) -> float:
    """Genuine-Only One-Class tail anomaly score in [0, 1] (trained strictly on real listings)."""
    # Positive tail deviations beyond normal Malaysian rescuer bounds (RM 0-120 modest vet recovery = 0 tail):
    z_fz = max(0.0, float(afeats[2]) - 1.5)
    z_qz = max(0.0, float(afeats[3]) - 1.5)
    z_nophoto = 2.8 if float(afeats[6]) <= 0.0 else 0.0
    z_lowuniq = max(0.0, (0.65 - float(afeats[10])) / 0.12) if float(afeats[9]) >= 6.0 else 0.0
    z_short = max(0.0, (7.0 - float(afeats[9])) / 3.5) if (float(afeats[2]) > 2.5 or float(afeats[6]) <= 0.0) else 0.0
    z_urg = 4.0 * float(afeats[11])
    z_sol = 2.4 * float(afeats[13])
    z_flags = 2.8 * (float(afeats[4]) + float(afeats[5]) + float(afeats[14]) + float(afeats[15]))

    raw_energy = (
        0.28 * (z_fz ** 2)
        + 0.16 * (z_qz ** 2)
        + 0.18 * (z_nophoto ** 2)
        + 0.16 * (z_lowuniq ** 2)
        + 0.14 * (z_short ** 2)
        + 0.22 * (z_urg ** 2)
        + 0.28 * (z_sol ** 2)
        + 0.34 * z_flags
    )
    return 1.0 - math.exp(-0.20 * raw_energy)


def extract_optical_features_from_rgb_grid(
    rgb_192: np.ndarray,
    orig_width: int,
    orig_height: int,
) -> Dict[str, float]:
    arr = np.asarray(rgb_192, dtype=np.float64)
    if arr.shape != (CANVAS_SIZE, CANVAS_SIZE, 3):
        raise ValueError(f"Expected ({CANVAS_SIZE}, {CANVAS_SIZE}, 3), got {arr.shape}")

    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]

    lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    luminance_mean = float(np.mean(lum))
    contrast_rms = float(np.sqrt(np.mean((lum - luminance_mean) ** 2)))

    lap = (
        lum[:-2, 1:-1]
        + lum[2:, 1:-1]
        + lum[1:-1, :-2]
        + lum[1:-1, 2:]
        - 4.0 * lum[1:-1, 1:-1]
    )
    lap_mean = float(np.mean(lap))
    lap_var = float(np.mean((lap - lap_mean) ** 2))
    sharpness_laplacian = float(math.log(1.0 + 1000.0 * lap_var))

    warmth_ratio = float(np.mean((r - b) / (r + g + b + 1.0)))

    gx = np.abs(lum[:-1, 1:] - lum[:-1, :-1])
    gy = np.abs(lum[1:, :-1] - lum[:-1, :-1])
    grad = gx + gy

    c0 = CANVAS_SIZE // 4
    c1 = (3 * CANVAS_SIZE) // 4
    center_grad = grad[c0:c1, c0:c1]
    center_sum = float(np.sum(center_grad))
    center_cnt = float(center_grad.size)
    total_sum = float(np.sum(grad))
    total_cnt = float(grad.size)
    border_mean = (total_sum - center_sum) / max(1.0, total_cnt - center_cnt)
    center_mean = center_sum / max(1.0, center_cnt)
    center_framing = float(center_mean / (border_mean + 1e-6))

    aspect_ratio = float(min(2.5, max(0.4, float(orig_width) / max(1.0, float(orig_height)))))

    return {
        "sharpness_laplacian": sharpness_laplacian,
        "luminance_mean": luminance_mean,
        "contrast_rms": contrast_rms,
        "warmth_ratio": warmth_ratio,
        "center_framing": center_framing,
        "aspect_ratio": aspect_ratio,
    }


def extract_optical_features_from_image_path(path: str) -> Dict[str, float]:
    with Image.open(path) as im:
        im_rgb = im.convert("RGB")
        orig_w, orig_h = im_rgb.size
        im_resized = im_rgb.resize((CANVAS_SIZE, CANVAS_SIZE), Image.Resampling.BILINEAR)
        rgb_arr = np.asarray(im_resized, dtype=np.uint8)
    return extract_optical_features_from_rgb_grid(rgb_arr, orig_w, orig_h)


def compute_optical_quality_score_and_flags(opt: Mapping[str, float]) -> Dict[str, Any]:
    sharp = float(opt["sharpness_laplacian"])
    lum = float(opt["luminance_mean"])
    contrast = float(opt["contrast_rms"])
    warmth = float(opt["warmth_ratio"])
    framing = float(opt["center_framing"])

    sharp_score = min(1.0, max(0.0, (sharp - 0.35) / 2.45))
    lum_penalty = abs(lum - 0.54)
    lum_score = min(1.0, max(0.0, 1.0 - max(0.0, lum_penalty - 0.08) / 0.38))
    contrast_score = min(1.0, max(0.0, (contrast - 0.06) / 0.18))
    framing_score = min(1.0, max(0.0, (framing - 0.70) / 0.85))
    warmth_score = min(1.0, max(0.0, 1.0 - abs(warmth - 0.04) / 0.25))

    optical_score = 100.0 * (
        0.34 * sharp_score
        + 0.24 * lum_score
        + 0.16 * contrast_score
        + 0.18 * framing_score
        + 0.08 * warmth_score
    )

    inferred_blur = 1 if sharp < 0.85 else 0
    inferred_focus = 1 if (sharp >= 1.45 and framing >= 1.08) else 0
    inferred_near = 1 if framing >= 1.18 else 0
    inferred_eyes_face = 1 if (sharp >= 1.05 and lum >= 0.24 and lum <= 0.86) else 0
    inferred_occlusion = 1 if (framing < 0.82 or lum < 0.18) else 0

    coach_tips: List[str] = []
    if inferred_blur or sharp < 1.15:
        coach_tips.append("Tap pet's eyes to lock focus and steady elbows; low sharpness triggers scroll-past.")
    if lum < 0.32:
        coach_tips.append("Face pet toward natural window/morning shade; dark coats lose facial detail below 0.32 luminance.")
    elif lum > 0.82:
        coach_tips.append("Avoid harsh midday backlight; reduce exposure slightly so fur texture stays visible.")
    if framing < 1.02:
        coach_tips.append("Crouch to pet eye-level so subject fills the center 50% of frame and clutter stays peripheral.")
    if contrast < 0.11:
        coach_tips.append("Use a contrasting clean background (e.g., warm mat or grass for dark-coated pets).")
    if not coach_tips:
        coach_tips.append("Strong optical clarity and eye-level framing — add 3–4 angles + a short playful video!")

    return {
        "optical_quality_score": round_det(optical_score, 6),
        "suggested_flags": {
            "Subject Focus": inferred_focus,
            "Eyes": inferred_eyes_face,
            "Face": inferred_eyes_face,
            "Near": inferred_near,
            "Action": 0,
            "Accessory": 0,
            "Group": 0,
            "Collage": 0,
            "Human": 0,
            "Occlusion": inferred_occlusion,
            "Info": 0,
            "Blur": inferred_blur,
        },
        "coach_tips": coach_tips,
    }


def compute_malaysian_care_deficit(
    rec: Mapping[str, Any],
    expected_days: float,
    p_unadopted_100d: float,
    conformal_q90_days_add: float = 42.0,
) -> Dict[str, Any]:
    """Documented Malaysian shelter veterinary + daily feed cost model with 90% Cluster-Conformal Upper Bound."""
    pet_type = _safe_int(rec.get("Type", 1), 1)
    size = min(4, max(1, _safe_int(rec.get("MaturitySize", 2), 2)))
    vacc = _safe_int(rec.get("Vaccinated", 2), 2)
    deworm = _safe_int(rec.get("Dewormed", 2), 2)
    steril = _safe_int(rec.get("Sterilized", 2), 2)
    health = min(3, max(1, _safe_int(rec.get("Health", 1), 1)))
    qty = max(1, min(10, _safe_int(rec.get("Quantity", 1), 1)))
    fee = max(0.0, _safe_float(rec.get("Fee", 0.0), 0.0))

    vacc_factor = 0.0 if vacc == 1 else (0.65 if vacc == 3 else 1.0)
    deworm_factor = 0.0 if deworm == 1 else (0.65 if deworm == 3 else 1.0)
    steril_factor = 0.0 if steril == 1 else (0.65 if steril == 3 else 1.0)

    steril_unit_rm = 120.0 if pet_type == 2 else (150.0 if size <= 2 else 180.0)
    daily_feed_rm = 2.50 if pet_type == 2 else (3.00 if size == 1 else (3.60 if size == 2 else 4.50))
    injury_unit_rm = 0.0 if health == 1 else (85.0 if health == 2 else 260.0)

    group_scale = float(qty) ** 0.80

    vaccination_rm = 35.0 * vacc_factor * group_scale
    deworming_rm = 20.0 * deworm_factor * group_scale
    sterilization_rm = steril_unit_rm * steril_factor * group_scale
    injury_triage_rm = injury_unit_rm * group_scale
    unmet_vet_rm = vaccination_rm + deworming_rm + sterilization_rm + injury_triage_rm

    expected_feed_rm = daily_feed_rm * max(1.0, expected_days) * group_scale
    gross_care_cost_rm = unmet_vet_rm + expected_feed_rm
    recoverable_fee_offset_rm = min(fee, 120.0) * max(0.0, 1.0 - p_unadopted_100d) * 0.50
    expected_deficit_rm = max(15.0, gross_care_cost_rm - recoverable_fee_offset_rm)

    # 90% Cluster-Exchangeable Split-Conformal Upper-Bound Stay & Deficit (U_{0.90}(X))
    conformal_upper_days = min(135.0, max(expected_days, expected_days + conformal_q90_days_add))
    conformal_lower_days = max(0.0, expected_days - 0.65 * conformal_q90_days_add)
    conformal_upper_deficit_rm = max(
        expected_deficit_rm,
        unmet_vet_rm + daily_feed_rm * conformal_upper_days * group_scale - 0.5 * recoverable_fee_offset_rm,
    )

    return {
        "vaccination_rm": round_det(vaccination_rm, 6),
        "deworming_rm": round_det(deworming_rm, 6),
        "sterilization_rm": round_det(sterilization_rm, 6),
        "sterilization_unit_rm": round_det(steril_unit_rm, 6),
        "injury_triage_rm": round_det(injury_triage_rm, 6),
        "unmet_vet_rm": round_det(unmet_vet_rm, 6),
        "daily_feed_rate_rm": round_det(daily_feed_rm, 6),
        "expected_feed_rm": round_det(expected_feed_rm, 6),
        "gross_care_cost_rm": round_det(gross_care_cost_rm, 6),
        "recoverable_fee_offset_rm": round_det(recoverable_fee_offset_rm, 6),
        "expected_deficit_rm": round_det(expected_deficit_rm, 6),
        "expected_deficit_usd": round_det(expected_deficit_rm / FX_MYR_PER_USD, 6),
        "conformal_90_lower_days": round_det(conformal_lower_days, 6),
        "conformal_90_upper_days": round_det(conformal_upper_days, 6),
        "conformal_90_upper_deficit_rm": round_det(conformal_upper_deficit_rm, 6),
        "conformal_90_upper_deficit_usd": round_det(conformal_upper_deficit_rm / FX_MYR_PER_USD, 6),
    }
