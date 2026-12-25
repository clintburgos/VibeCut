"""Heavily-weighted Master Paper-Craft Aesthetic Judge scoring rendered cardstock previews for gallery-worthy craft."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import httpx
from PIL import Image

from contracts import SevereDefect

MIN_AESTHETIC_SCORE: float = 8.0
MIN_AESTHETIC_AXIS_SCORE: float = 6.0

AESTHETIC_AXIS_WEIGHTS: Dict[str, float] = {
    "silhouette_craftsmanship": 0.26,
    "composition_and_framing": 0.22,
    "color_harmony_and_figure_ground": 0.20,
    "communicative_cardstock_fidelity": 0.18,
    "gallery_appeal": 0.14,
}

CONTOUR_RELIEF_AXIS_WEIGHTS: Dict[str, float] = {
    "silhouette_craftsmanship": 0.21,
    "composition_and_framing": 0.17,
    "color_harmony_and_figure_ground": 0.16,
    "communicative_cardstock_fidelity": 0.12,
    "gallery_appeal": 0.12,
    "contour_stepping_and_lattice_craft": 0.22,
}

AESTHETIC_JUDGE_MODELS: Tuple[str, ...] = (
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-4-helium",
)
AESTHETIC_FALLBACK_MODELS: Tuple[str, ...] = (
    "gemini-4-carbon",
    "gemini-4-helium",
)
AESTHETIC_RETRY_BACKOFF_S: float = 1.5

PREVIEW_MAX_SIDE: int = 896
PREVIEW_JPEG_QUALITY: int = 88
CONTACT_SHEET_MAX_SIDE: int = 640
CONTACT_SHEET_JPEG_QUALITY: int = 86

_AESTHETIC_MODEL_CACHE: Dict[str, str] = {}
_API_KEY_RE = re.compile(r"^[\x21-\x7E]{8,256}$")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL)
_GEMINI_ENDPOINT_TMPL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

_AXIS_FALLBACK_FIXES: Dict[str, str] = {
    "silhouette_craftsmanship": (
        "Refine paper-cut contours into crisp, slender, intentional silhouettes; eliminate sausage-thickened "
        "masts/limbs and replace awkward open-space frame tethers with clean centered foam mounting."
    ),
    "composition_and_framing": (
        "Rebalance focal hierarchy with breathing negative space, confident framing poise, and cleaner "
        "front-to-back cast-shadow depth separation."
    ),
    "color_harmony_and_figure_ground": (
        "Sharpen figure-ground swatch contrast so the primary hero pops cleanly from its background with "
        "harmonious, well-separated tonal values."
    ),
    "communicative_cardstock_fidelity": (
        "Add purposeful cuttable cardstock storytelling details to focal shapes so the piece reads "
        "unmistakably on its own without featureless slabs or cryptic blotchy holes."
    ),
    "gallery_appeal": (
        "Elevate overall finish, proportion balance, and graphic poise to museum/gift-worthy paper-craft quality."
    ),
    "contour_stepping_and_lattice_craft": (
        "Build smooth, densely stepped 14-16L contour relief bands with crisp braided/lattice overlays, clean flush "
        "sub-stacks, and well-spaced Z-zones free of jagged stair-steps or broken geometric motifs."
    ),
}


def _resolve_axis_weights(style_profile: Optional[str] = "classic") -> Dict[str, float]:
    """Return canonical classic 5-axis weights or scoped contour_relief 6-axis weights."""
    if str(style_profile or "classic").strip().lower() == "contour_relief":
        return CONTOUR_RELIEF_AXIS_WEIGHTS
    return AESTHETIC_AXIS_WEIGHTS


def _validate_api_key(api_key: str) -> str:
    clean = (api_key or "").strip()
    if not _API_KEY_RE.match(clean):
        raise ValueError("Invalid Gemini API key format (must be printable ASCII without whitespace).")
    return clean


def _coerce_axis_score(value: Any) -> float:
    """Coerce a raw score into a finite float clamped to [0.0, 10.0]."""
    if isinstance(value, bool) or value is None:
        return 0.0
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(num):
        return 0.0
    return max(0.0, min(10.0, num))


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


def _clean_string_list(items: Any, limit: int) -> List[str]:
    if not isinstance(items, (list, tuple)):
        return []
    seen: set[str] = set()
    out: List[str] = []
    for raw in items:
        txt = " ".join(str(raw or "").split()).strip()
        if not txt or txt.lower() in ("none", "n/a", "null", "no flaws", "no defects"):
            continue
        key = txt.lower()
        if key not in seen:
            seen.add(key)
            out.append(txt)
            if len(out) >= limit:
                break
    return out


def _normalize_axes(raw_payload: Dict[str, Any], style_profile: str = "classic") -> Dict[str, float]:
    weights = _resolve_axis_weights(style_profile)
    raw_axes = raw_payload.get("axes")
    source = raw_axes if isinstance(raw_axes, dict) else {}
    normalized: Dict[str, float] = {}
    for axis_name in weights:
        raw_val = source.get(axis_name, raw_payload.get(axis_name))
        normalized[axis_name] = round(_coerce_axis_score(raw_val), 2)
    return normalized


def _has_axis_payload(raw_payload: Dict[str, Any], style_profile: str = "classic") -> bool:
    weights = _resolve_axis_weights(style_profile)
    raw_axes = raw_payload.get("axes")
    if isinstance(raw_axes, dict) and any(k in raw_axes for k in weights):
        return True
    return any(k in raw_payload for k in weights)


def compute_weighted_aesthetic_score(axes: Dict[str, Any], style_profile: str = "classic") -> float:
    """Compute the clamped weighted aesthetic score (0.0..10.0) across the calibrated craft axes."""
    if not isinstance(axes, dict) or not axes:
        return 0.0
    weights = _resolve_axis_weights(style_profile)
    weighted_sum = 0.0
    for axis_name, weight in weights.items():
        weighted_sum += weight * _coerce_axis_score(axes.get(axis_name))
    return round(max(0.0, min(10.0, weighted_sum)), 2)


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Extract a JSON object from raw or markdown-fenced Gemini model text."""
    txt = (raw_text or "").strip()
    if not txt:
        raise ValueError("Empty Gemini aesthetic judge response.")
    match = _JSON_FENCE_RE.search(txt)
    if match:
        txt = match.group(1)
    try:
        parsed = json.loads(txt)
    except json.JSONDecodeError:
        start = txt.find("{")
        end = txt.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Non-JSON Gemini aesthetic judge response.") from None
        parsed = json.loads(txt[start:end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Gemini aesthetic judge JSON payload must be an object.")
    return parsed


def _encode_image_jpeg_b64(
    image_path: Path,
    *,
    max_side: int,
    quality: int,
) -> str:
    """Encode an image file to a base64 JPEG resized within max_side with crisp Lanczos resampling."""
    with Image.open(image_path) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            canvas = Image.new("RGB", rgba.size, (248, 246, 242))
            canvas.paste(rgba, mask=rgba.getchannel("A"))
            rgb = canvas
        else:
            rgb = im.convert("RGB")
        w, h = rgb.size
        scale = min(1.0, float(max_side) / float(max(w, h, 1)))
        if scale < 1.0:
            rgb = rgb.resize(
                (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
                Image.Resampling.LANCZOS,
            )
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_mode_rubric(mode: str) -> Tuple[str, str]:
    """Return (craft_label, mode_specific_rubric) calibrated for the physical cardstock format."""
    norm_mode = str(mode or "shadowbox_framed").strip().lower()
    if norm_mode == "led_lightbox":
        return (
            "backlit monochrome ivory LED paper-cut lightbox",
            (
                "MODE CALIBRATION — LED LIGHTBOX (CRITICAL):\n"
                "- Backlit LED lightboxes are INTENTIONALLY MONOCHROME warm-ivory cardstock where tonal depth comes "
                "purely from stacked paper thickness attenuating warm rear light.\n"
                "- NEVER dock color_harmony_and_figure_ground or any other axis for being monochrome, ivory/amber/sepia, "
                "or single-hue!\n"
                "- Score color_harmony_and_figure_ground strictly on backlit luminous tonal progression (radiant bright "
                "glowing background stepping smoothly to crisp dark foreground silhouettes), clean value separation "
                "between planes, and unmistakable figure-ground pop.\n"
                "- Score composition_and_framing on backlit silhouette clarity, luminous negative-space drama, and clean "
                "aperture framing.\n"
            ),
        )
    if norm_mode == "diecut_ornament":
        return (
            "standalone unframed layered-cardstock die-cut ornament",
            (
                "MODE CALIBRATION — DIE-CUT ORNAMENT (CRITICAL):\n"
                "- This is a STANDALONE, UNFRAMED shaped die-cut paper ornament displayed on a studio backdrop with an "
                "intentional top circular hanging eyelet loop (and optional welded bottom text plaque).\n"
                "- NEVER dock composition_and_framing or any other axis for lacking an outer mat frame or rectangular border!\n"
                "- Score composition_and_framing on standalone outer silhouette poise, clean seamless top eyelet (and "
                "optional banner) integration, balanced layered color planes, and authentic drop-shadow relief.\n"
            ),
        )
    if norm_mode == "diecut_cake_topper":
        return (
            "standalone unframed layered-cardstock die-cut cake topper",
            (
                "MODE CALIBRATION — DIE-CUT CAKE TOPPER (CRITICAL):\n"
                "- This is a STANDALONE, UNFRAMED shaped die-cut paper cake topper displayed on a studio backdrop, "
                "commonly anchored by a welded bottom text banner plaque with layered cut lettering.\n"
                "- NEVER dock composition_and_framing or any other axis for lacking an outer mat frame or rectangular border!\n"
                "- Score composition_and_framing on standalone silhouette poise, clean banner and lettering integration, "
                "celebratory focal hierarchy, balanced color planes, and crisp stepped layer relief.\n"
            ),
        )
    return (
        "layered-cardstock framed shadowbox",
        (
            "MODE CALIBRATION — FRAMED SHADOWBOX:\n"
            "- Evaluate outer mat aperture framing, balanced focal hierarchy, generous breathing negative space, "
            "harmonious matte cardstock swatches, and authentic foam-spaced cast-shadow depth drama.\n"
            "- Note: Luminous sky or interior elements (crescent moon, stars, sun, aurora, lit windows) revealed "
            "cleanly through cutouts onto a bright recessed backing sheet are classic shadowbox craft, NOT defects.\n"
        ),
    )


def _resolve_stencil_cutout_text(
    custom_text: Optional[str],
    allow_multipiece_applique: Optional[bool],
    text_style: Optional[str],
) -> bool:
    """Return True when custom_text uses an intentional 1-piece stencil-cutout plaque (bridged counters)."""
    clean_text = " ".join(str(custom_text or "").split()).strip()
    if not clean_text:
        return False
    norm_style = str(text_style or "").strip().lower()
    if norm_style == "stencil_cutout":
        return True
    if norm_style == "loose_letters":
        return False
    return allow_multipiece_applique is False


def _build_aesthetic_prompt(
    *,
    mode: str,
    prompt: str,
    has_contact_sheet: bool,
    custom_text: Optional[str] = None,
    allow_multipiece_applique: Optional[bool] = None,
    text_style: Optional[str] = None,
    style_profile: str = "classic",
) -> str:
    craft_label, mode_rubric = _build_mode_rubric(mode)
    norm_style_prof = str(style_profile or "classic").strip().lower() or "classic"
    is_contour_relief = norm_style_prof == "contour_relief"
    clean_prompt = " ".join(str(prompt or "").split()).strip()[:500]
    clean_text = " ".join(str(custom_text or "").split()).strip()
    is_stencil_cutout = _resolve_stencil_cutout_text(
        clean_text, allow_multipiece_applique, text_style
    )
    brief_line = (
        f"Intended creative brief: {clean_prompt!r}\n"
        if clean_prompt
        else "Intended creative brief: (not specified — evaluate strictly on visual paper-craft artistry).\n"
    )
    text_line = (
        f"Intended exact banner/greeting text (inspect every letter, counter hole, and punctuation dot such as '!' or '?'): {clean_text!r}\n"
        if clean_text
        else ""
    )
    stencil_rule = (
        "STENCIL-CUTOUT TYPOGRAPHY CALIBRATION (CRITICAL FOR 1-PIECE CRICUT PLAQUES):\n"
        "- This greeting plaque intentionally uses a SINGLE-PIECE `stencil_cutout` sheet (zero loose drop-out counter islands without appliqué).\n"
        "- Enclosed-counter glyphs (O, 0, 8, A, B, D, P, Q, R, %, a, b, d, e, g, o, p, q) MUST have intentional thin (~1.2 mm) "
        "cardstock stencil bridges connecting their interior counters to the plaque face so the piece cuts cleanly as one sheet.\n"
        "- NEVER set fatal_aesthetic_flaw=true, NEVER emit SEVERE_TYPOGRAPHY_MISMATCH_VLM, NEVER dock gallery_appeal, and NEVER "
        "ask to 'remove stencil bridges' solely because O/0/8/A/B/D/P/Q/R use clean, legible stencil bridges!\n"
        "- DO still set fatal_aesthetic_flaw=true and score gallery_appeal <= 4.0 if glyphs are broken/unreadable, fused into "
        "blobs, or missing punctuation dots (e.g., '!' or '?' without its dot).\n"
        if is_stencil_cutout
        else ""
    )
    typo_penalty_rule = (
        "3. Broken typography / missing punctuation dots (e.g., '!' missing its dot turning into a random vertical line, "
        "fused/unreadable letters, or plugged non-bridged counters — clean, legible ~1.2 mm stencil bridges on O/0/8/A/B/D/P/Q/R "
        "are VALID 1-piece craft, NOT defects): MUST set fatal_aesthetic_flaw=true and score gallery_appeal <= 4.0.\n"
        if is_stencil_cutout
        else "3. Broken typography / missing punctuation dots (e.g., '!' missing its dot turning into a random vertical line, "
        "fused letters, plugged A/R/O/P counters): MUST set fatal_aesthetic_flaw=true and score gallery_appeal <= 4.0.\n"
    )
    img_desc = (
        "Image 1 is the final rendered 2.5D cardstock preview; Image 2 is the per-layer cut contact sheet "
        "showing individual paper sheets (inspect both for silhouette cleanliness, structural tethers, and layer poise).\n"
        if has_contact_sheet
        else "Image 1 is the final rendered 2.5D cardstock preview.\n"
    )
    symmetry_rule = (
        "4. Broken geometric/ornamental motif symmetry (missing petals, spokes, or lobes on intentionally symmetric "
        "flowers, snowflakes, starbursts, mandalas, wreaths, or medallions — NEVER penalize intentionally asymmetric "
        "organic animals, pine trees, landscapes, or castles): MUST score silhouette_craftsmanship <= 4.0 and set "
        'fatal_aesthetic_flaw=true (severe_defect_category="symmetry").\n'
    )
    if is_contour_relief:
        axes_block = (
            "STYLE CALIBRATION — 14-16L CONTOUR-RELIEF SHADOWBOX:\n"
            "- This piece intentionally uses tightly stepped 14-16L tonal iso-contour planes, clean wave/lattice cut "
            "overlays, and flush sub-stacks separated into 3-4 foam depth zones for sculptural gradient relief.\n"
            "- Do NOT penalize subtle tonal contour stepping across neighboring elevation bands; DO penalize jagged "
            "stair-stepping, collapsed flat slabs, broken lattices, or muddy Z-zones.\n"
            "SCORE THESE SIX AXES INDEPENDENTLY ON A STRICT 0.0 TO 10.0 SCALE:\n"
            "1. silhouette_craftsmanship (weight 0.21): Razor-clean, graceful paper-cut contours without melty blobs, "
            "broken lattices, or missing symmetric petals/spokes.\n"
            "2. composition_and_framing (weight 0.17): Balanced focal hierarchy, breathing negative space, mat framing, "
            "and coherent cast-shadow depth across Z-zones.\n"
            "3. color_harmony_and_figure_ground (weight 0.16): Harmonious intra-ramp tonal progression and crisp "
            "figure-ground separation so primary subjects pop cleanly.\n"
            "4. communicative_cardstock_fidelity (weight 0.12): Clear, recognizable layered subject storytelling without "
            "cryptic Rorschach holes or featureless slabs.\n"
            "5. gallery_appeal (weight 0.12): Museum/Etsy wall-worthy craft finish and sculptural poise.\n"
            "6. contour_stepping_and_lattice_craft (weight 0.22): Smooth concentric contour stepping, balanced relief "
            "terraces, and clean braided/slotted water or surface lattice craftsmanship.\n"
        )
        schema_axes_block = (
            '    "silhouette_craftsmanship": 8.5,\n'
            '    "composition_and_framing": 8.5,\n'
            '    "color_harmony_and_figure_ground": 8.5,\n'
            '    "communicative_cardstock_fidelity": 8.5,\n'
            '    "gallery_appeal": 8.5,\n'
            '    "contour_stepping_and_lattice_craft": 8.5\n'
        )
    else:
        axes_block = (
            "SCORE THESE FIVE AXES INDEPENDENTLY ON A STRICT 0.0 TO 10.0 SCALE:\n"
            "1. silhouette_craftsmanship (weight 0.26): Razor-clean, graceful, intentional paper-cut contours vs. blobby, "
            "melted, jittery, or sausage-thickened shapes, chunky masts/limbs, or awkward structural bridges.\n"
            "2. composition_and_framing (weight 0.22): Balanced focal hierarchy, breathing negative space, strong framing "
            "or standalone silhouette poise, and authentic cast-shadow depth drama between stacked planes.\n"
            "3. color_harmony_and_figure_ground (weight 0.20): Crisp swatch harmony, bold unmistakable hero pop, clean value "
            "separation across adjacent layers, and zero muddy tone-on-tone collisions (calibrated per mode above).\n"
            "4. communicative_cardstock_fidelity (weight 0.18): Stands unmistakably on its own as crafted layered paper art "
            "with balanced cuttable details — zero cryptic Rorschach holes, ragged blotches, or blank featureless slabs.\n"
            "5. gallery_appeal (weight 0.14): Museum/Etsy wall-worthy finish — would a discerning human proudly frame, "
            "gift, or hang this physical piece?\n"
        )
        schema_axes_block = (
            '    "silhouette_craftsmanship": 8.5,\n'
            '    "composition_and_framing": 8.5,\n'
            '    "color_harmony_and_figure_ground": 8.5,\n'
            '    "communicative_cardstock_fidelity": 8.5,\n'
            '    "gallery_appeal": 8.5\n'
        )
    return (
        f"You are a ruthless, world-class Master Paper-Craft Art Director and museum-shop curator judging a {craft_label}.\n"
        f"{brief_line}"
        f"{text_line}"
        f"{img_desc}"
        f"{mode_rubric}"
        f"{stencil_rule}"
        f"{axes_block}"
        "MANDATORY HARD PENALTIES (DO NOT GRADE ON A GENEROUS CURVE):\n"
        "- Bloated or sausage-thickened masts, rigging, stems, antlers, or limbs -> silhouette_craftsmanship <= 5.0.\n"
        "- Awkward downward or sideways frame tethers/struts slicing across open sky, snow, or water -> "
        "silhouette_craftsmanship <= 5.0.\n"
        "- Blank, featureless monochrome hero slabs lacking recognizable craft silhouette details -> "
        "communicative_cardstock_fidelity <= 5.0.\n"
        "- Muddy, low-contrast, or camouflaged hero-vs-background swatches where the focal subject blends in -> "
        "color_harmony_and_figure_ground <= 5.0.\n"
        "MANDATORY SEVERE PENALTY RULES (HARD-FAIL BLOCKERS — ZERO TOLERANCE):\n"
        "1. Gloopy / melted / mis-shapen hero silhouettes (e.g., round baubles turned lumpy, 6-point snowflakes melted "
        "into plain circles, candles turned into blobs, Nutcracker collapsed into a dark slab): MUST score "
        "silhouette_craftsmanship <= 4.0 and set fatal_aesthetic_flaw=true.\n"
        "2. Disappearing / camouflaged hero objects (any named focal hero blending into the background or reduced to "
        "floating scraps): MUST score color_harmony_and_figure_ground <= 4.0 and set fatal_aesthetic_flaw=true.\n"
        f"{typo_penalty_rule}"
        f"{symmetry_rule}"
        "- Set fatal_aesthetic_flaw=true if any severe craft eyesore makes the piece un-giftable regardless of other strengths.\n"
        "CALIBRATION ANCHORS: 9.0-10.0 = flagship gallery bestseller; 8.0-8.9 = proud to gift/frame; "
        "6.0-7.9 = visibly flawed draft needing upstream art-direction restaging; <= 5.5 = unacceptable craft defect.\n"
        "Return ONLY valid JSON with this exact schema:\n"
        "{\n"
        '  "axes": {\n'
        f"{schema_axes_block}"
        "  },\n"
        '  "fatal_aesthetic_flaw": false,\n'
        '  "severe_reason": "",\n'
        '  "severe_defect_category": "none|typography|gloopy_shape|low_contrast|missing|symmetry",\n'
        '  "strengths": ["up to 3 concise craft strengths"],\n'
        '  "art_direction_fixes": ["up to 4 concrete, actionable upstream restage fixes if score < 8.5 or flawed"],\n'
        '  "verdict_summary": "concise 1-2 sentence curator verdict"\n'
        "}"
    )


def _call_gemini_aesthetic_json(
    api_key: Optional[str],
    prompt_text: str,
    images_b64: Sequence[str],
    *,
    transport: Optional[Any] = None,
    timeout: float = 45.0,
    models_override: Optional[Sequence[str]] = None,
    style_profile: str = "classic",
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Invoke Gemini 4 vision models for structured JSON aesthetic critique with model memoization."""
    clean_key = (api_key or "").strip()
    if not clean_key and transport is None:
        return None, None
    if clean_key and transport is None:
        _validate_api_key(clean_key)

    parts: List[Dict[str, Any]] = [{"text": prompt_text}]
    for b64 in images_b64:
        if b64:
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": b64}})

    base_payload: Dict[str, Any] = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.15,
        },
    }
    headers = {"x-goog-api-key": clean_key or "test-key", "Content-Type": "application/json"}
    cache_key = hashlib.sha256(clean_key.encode("utf-8")).hexdigest()[:16] if clean_key else "mock"
    memo = _AESTHETIC_MODEL_CACHE.get(cache_key) if transport is None else None

    if models_override is not None:
        candidates = [str(m).strip() for m in models_override if str(m).strip()]
    elif transport is not None:
        candidates = [AESTHETIC_JUDGE_MODELS[0]]
    elif memo and memo in AESTHETIC_JUDGE_MODELS:
        candidates = [memo] + [m for m in AESTHETIC_JUDGE_MODELS if m != memo]
    else:
        candidates = list(AESTHETIC_JUDGE_MODELS)

    try:
        with httpx.Client(timeout=timeout, transport=transport) as client:
            for model_name in candidates:
                url = _GEMINI_ENDPOINT_TMPL.format(model=model_name)
                req_payload = base_payload
                if model_name.startswith("gemini-4-"):
                    req_payload = {
                        **base_payload,
                        "generationConfig": {
                            **base_payload["generationConfig"],
                            "thinkingConfig": {"thinkingBudget": 1024},
                        },
                    }
                try:
                    resp = client.post(url, json=req_payload, headers=headers)
                    if resp.status_code == 200:
                        data = resp.json()
                        txt = ""
                        for cand in (data.get("candidates") or []):
                            if not isinstance(cand, dict):
                                continue
                            for part in ((cand.get("content") or {}).get("parts") or []):
                                if isinstance(part, dict) and part.get("text") and not part.get("thought"):
                                    txt += str(part["text"])
                        if txt.strip():
                            parsed = _extract_json_object(txt)
                            if _has_axis_payload(parsed, style_profile=style_profile):
                                if transport is None:
                                    _AESTHETIC_MODEL_CACHE[cache_key] = model_name
                                return parsed, model_name
                except Exception:
                    if models_override is not None:
                        continue
                    break
                if models_override is not None or resp.status_code in (400, 404):
                    continue
                break
    except Exception:
        return None, None
    return None, None


def _classify_fatal_aesthetic_defect(
    obs: Dict[str, Any],
    axes: Dict[str, float],
    reason_txt: str,
    custom_text: Optional[str] = None,
) -> SevereDefect:
    """Map a fatal_aesthetic_flaw response into a structured SevereDefect contract."""
    cat_hint = str(obs.get("severe_defect_category") or "").strip().lower()
    low_reason = reason_txt.lower()
    clean_text = " ".join(str(custom_text or "").split()).strip()
    if (
        "symmetr" in cat_hint
        or "asymmetr" in cat_hint
        or any(tok in low_reason for tok in ("broken symmetry", "missing petal", "missing spoke", "asymmetric motif", "lopsided petal"))
    ):
        return SevereDefect(
            code="SEVERE_BROKEN_MOTIF_SYMMETRY",
            category="symmetry",
            target="motif_symmetry",
            measured=float(axes.get("silhouette_craftsmanship", 0.0)),
            threshold=4.0,
            message=f"Master Aesthetic Judge fatal motif symmetry flaw: {reason_txt}",
        )
    if (
        "typo" in cat_hint
        or "punct" in cat_hint
        or "text" in cat_hint
        or any(tok in low_reason for tok in ("punctuation", "exclamation", "missing dot", "fused letter", "typography", "plugged counter", "lettering"))
    ):
        return SevereDefect(
            code="SEVERE_TYPOGRAPHY_MISMATCH_VLM",
            category="typography",
            target=clean_text or "typography",
            message=f"Master Aesthetic Judge fatal typography flaw: {reason_txt}",
        )
    if (
        "gloop" in cat_hint
        or "shape" in cat_hint
        or "silhouette" in cat_hint
        or any(tok in low_reason for tok in ("gloopy", "melted", "lumpy", "blob", "mis-shapen", "misshapen", "slab"))
        or float(axes.get("silhouette_craftsmanship", 10.0)) <= 4.0
    ):
        return SevereDefect(
            code="SEVERE_HERO_GLOOPY_SHAPE",
            category="vlm_recognition",
            target="hero_silhouette",
            measured=float(axes.get("silhouette_craftsmanship", 0.0)),
            threshold=4.0,
            message=f"Master Aesthetic Judge fatal silhouette flaw: {reason_txt}",
        )
    if (
        "contrast" in cat_hint
        or "camouflag" in cat_hint
        or any(tok in low_reason for tok in ("camouflag", "blending", "low contrast", "low-contrast", "disappear"))
        or float(axes.get("color_harmony_and_figure_ground", 10.0)) <= 4.0
    ):
        return SevereDefect(
            code="SEVERE_HERO_LOW_CONTRAST",
            category="vlm_recognition",
            target="hero_contrast",
            measured=float(axes.get("color_harmony_and_figure_ground", 0.0)),
            threshold=4.0,
            message=f"Master Aesthetic Judge fatal figure-ground contrast flaw: {reason_txt}",
        )
    if (
        "missing" in cat_hint
        or "hole" in cat_hint
        or any(tok in low_reason for tok in ("missing", "sunken", "hole", "vanished", "occluded"))
    ):
        return SevereDefect(
            code="SEVERE_HERO_MISSING_OR_OCCLUDED",
            category="vlm_recognition",
            target="hero_object",
            message=f"Master Aesthetic Judge fatal missing/sunken hero flaw: {reason_txt}",
        )
    return SevereDefect(
        code="SEVERE_HERO_UNRECOGNIZABLE_VLM",
        category="vlm_recognition",
        target="aesthetic_judge",
        message=f"Master Aesthetic Judge fatal aesthetic flaw: {reason_txt}",
    )


def evaluate_aesthetic_quality(
    preview_path: Union[str, Path],
    *,
    contact_sheet_path: Optional[Union[str, Path]] = None,
    mode: str = "shadowbox_framed",
    prompt: str = "",
    custom_text: Optional[str] = None,
    allow_multipiece_applique: Optional[bool] = None,
    text_style: Optional[str] = None,
    style_profile: str = "classic",
    api_key: Optional[str] = None,
    transport: Optional[Any] = None,
    timeout: float = 45.0,
) -> Dict[str, Any]:
    """Score a rendered cardstock preview on five weighted gallery-craft axes using Gemini 4."""
    clean_key = (api_key or "").strip()
    if not clean_key and transport is None:
        return {
            "passed": True,
            "mode": "offline_skipped",
            "model_used": None,
            "aesthetic_score": None,
            "axes": {},
            "min_axis_score": None,
            "fatal_aesthetic_flaw": False,
            "severe_reason": "",
            "severe_defects": [],
            "strengths": [],
            "art_direction_fixes": [],
            "verdict_summary": "Master Aesthetic Judge skipped (offline keyless mode).",
        }

    p_str = str(preview_path or "").strip()
    p_path = Path(p_str) if p_str else None
    if p_path is None or not p_path.is_file():
        return {
            "passed": False,
            "mode": "missing_preview",
            "model_used": None,
            "aesthetic_score": 0.0,
            "axes": {},
            "min_axis_score": None,
            "fatal_aesthetic_flaw": True,
            "severe_reason": "Missing preview_25d.png for Master Aesthetic Judge.",
            "severe_defects": [],
            "strengths": [],
            "art_direction_fixes": ["Render a valid preview_25d.png before running aesthetic evaluation."],
            "verdict_summary": "Missing preview image for Master Paper-Craft Aesthetic Judge.",
        }

    try:
        images_b64 = [
            _encode_image_jpeg_b64(
                p_path,
                max_side=PREVIEW_MAX_SIDE,
                quality=PREVIEW_JPEG_QUALITY,
            )
        ]
    except Exception:
        return {
            "passed": False,
            "mode": "missing_preview",
            "model_used": None,
            "aesthetic_score": 0.0,
            "axes": {},
            "min_axis_score": None,
            "fatal_aesthetic_flaw": True,
            "severe_reason": "Unreadable preview_25d.png for Master Aesthetic Judge.",
            "severe_defects": [],
            "strengths": [],
            "art_direction_fixes": ["Regenerate a readable preview_25d.png before running aesthetic evaluation."],
            "verdict_summary": "Unreadable preview image for Master Paper-Craft Aesthetic Judge.",
        }

    has_contact_sheet = False
    if contact_sheet_path is not None and str(contact_sheet_path).strip():
        cs_path = Path(contact_sheet_path)
        if cs_path.is_file():
            try:
                images_b64.append(
                    _encode_image_jpeg_b64(
                        cs_path,
                        max_side=CONTACT_SHEET_MAX_SIDE,
                        quality=CONTACT_SHEET_JPEG_QUALITY,
                    )
                )
                has_contact_sheet = True
            except Exception:
                has_contact_sheet = False

    judge_prompt = _build_aesthetic_prompt(
        mode=mode,
        prompt=prompt,
        has_contact_sheet=has_contact_sheet,
        custom_text=custom_text,
        allow_multipiece_applique=allow_multipiece_applique,
        text_style=text_style,
        style_profile=style_profile,
    )

    obs, model_used = _call_gemini_aesthetic_json(
        api_key,
        judge_prompt,
        images_b64,
        transport=transport,
        timeout=timeout,
        style_profile=style_profile,
    )
    if not isinstance(obs, dict):
        time.sleep(AESTHETIC_RETRY_BACKOFF_S)
        obs, model_used = _call_gemini_aesthetic_json(
            api_key,
            judge_prompt,
            images_b64,
            transport=transport,
            timeout=timeout,
            models_override=AESTHETIC_FALLBACK_MODELS,
            style_profile=style_profile,
        )

    if not isinstance(obs, dict):
        return {
            "passed": False,
            "mode": "vlm_unavailable",
            "model_used": None,
            "aesthetic_score": None,
            "axes": {},
            "min_axis_score": None,
            "fatal_aesthetic_flaw": False,
            "severe_reason": "",
            "severe_defects": [],
            "strengths": [],
            "art_direction_fixes": [],
            "verdict_summary": (
                "Master Aesthetic Judge unavailable after fallback retry across "
                f"{list(AESTHETIC_FALLBACK_MODELS)} (vlm_unavailable)."
            ),
        }

    axes = _normalize_axes(obs, style_profile=style_profile)
    weighted_score = compute_weighted_aesthetic_score(axes, style_profile=style_profile)
    min_axis = round(min(axes.values()), 2)
    fatal_flaw = _coerce_bool(obs.get("fatal_aesthetic_flaw", False))
    passed = bool(
        weighted_score >= MIN_AESTHETIC_SCORE
        and min_axis >= MIN_AESTHETIC_AXIS_SCORE
        and not fatal_flaw
    )

    strengths = _clean_string_list(obs.get("strengths"), limit=3)
    fixes = _clean_string_list(obs.get("art_direction_fixes"), limit=4)
    if not passed and not fixes:
        weak_axes = sorted(axes.items(), key=lambda kv: kv[1])
        for ax_name, ax_val in weak_axes:
            if ax_val < MIN_AESTHETIC_SCORE or len(fixes) == 0:
                fixes.append(_AXIS_FALLBACK_FIXES[ax_name])
                if len(fixes) >= 2:
                    break

    verdict = " ".join(str(obs.get("verdict_summary") or "").split()).strip()
    if not verdict:
        status = "PASS" if passed else "FAIL"
        verdict = (
            f"Master Aesthetic Judge {status} ({weighted_score:.2f}/10, "
            f"min_axis={min_axis:.2f}/10, fatal_flaw={fatal_flaw})."
        )

    severe_reason = ""
    severe_defects: List[Dict[str, Any]] = []
    if fatal_flaw:
        raw_sr = " ".join(str(obs.get("severe_reason") or "").split()).strip()
        severe_reason = raw_sr or (fixes[0] if fixes else verdict)
        severe_defects.append(
            _classify_fatal_aesthetic_defect(obs, axes, severe_reason, custom_text=custom_text).to_dict()
        )

    return {
        "passed": passed,
        "mode": "live_aesthetic_judge",
        "model_used": model_used,
        "aesthetic_score": weighted_score,
        "axes": axes,
        "min_axis_score": min_axis,
        "fatal_aesthetic_flaw": fatal_flaw,
        "severe_reason": severe_reason,
        "severe_defects": severe_defects,
        "strengths": strengths,
        "art_direction_fixes": fixes,
        "verdict_summary": verdict,
        "style_profile": str(style_profile or "classic").strip().lower() or "classic",
    }


def format_aesthetic_restage_guidance(judge_result: Dict[str, Any]) -> str:
    """Format a failed aesthetic judge result into a crisp one-paragraph upstream restage directive."""
    if not isinstance(judge_result, dict):
        return ""
    mode = str(judge_result.get("mode") or "").strip().lower()
    if judge_result.get("passed") is True or mode == "offline_skipped":
        return ""
    if mode == "vlm_unavailable":
        return (
            "MASTER AESTHETIC JUDGE UNAVAILABLE (fail-closed): Ensure razor-clean non-bloated silhouettes, "
            "zero open-space frame tethers, bold figure-ground swatch contrast, and gallery-worthy detail poise."
        )

    score = judge_result.get("aesthetic_score")
    if score is not None:
        score_f = float(score)
        score_txt = (
            f"{score_f:.2f}/10 < {MIN_AESTHETIC_SCORE:.1f}"
            if score_f < MIN_AESTHETIC_SCORE
            else f"{score_f:.2f}/10 (vetoed)"
        )
    else:
        score_txt = "unscored"
    axes = judge_result.get("axes") if isinstance(judge_result.get("axes"), dict) else {}
    weights = _resolve_axis_weights(judge_result.get("style_profile") or ("contour_relief" if "contour_stepping_and_lattice_craft" in axes else "classic"))
    weak_parts: List[str] = []
    if axes:
        ordered = sorted(
            ((k, _coerce_axis_score(v)) for k, v in axes.items() if k in weights),
            key=lambda kv: kv[1],
        )
        for ax_name, ax_val in ordered[:2]:
            if ax_val < MIN_AESTHETIC_SCORE:
                flag = " [VETO < 6.0]" if ax_val < MIN_AESTHETIC_AXIS_SCORE else ""
                weak_parts.append(f"{ax_name}={ax_val:.1f}/10{flag}")

    header_bits = [score_txt]
    if weak_parts:
        header_bits.append("weakest axes: " + ", ".join(weak_parts))
    if judge_result.get("fatal_aesthetic_flaw"):
        header_bits.append("FATAL AESTHETIC FLAW flagged")

    fixes = _clean_string_list(judge_result.get("art_direction_fixes"), limit=4)
    if not fixes and axes:
        lowest_axis = min(
            (k for k in weights if k in axes),
            key=lambda k: _coerce_axis_score(axes[k]),
            default="gallery_appeal",
        )
        fixes = [_AXIS_FALLBACK_FIXES[lowest_axis]]
    if not fixes:
        verdict = " ".join(str(judge_result.get("verdict_summary") or "").split()).strip()
        fixes = [verdict or "Elevate silhouette craftsmanship, figure-ground contrast, and gallery finish."]

    numbered_fixes = "; ".join(f"({idx}) {fix.rstrip('.')}" for idx, fix in enumerate(fixes, start=1))
    strengths = _clean_string_list(judge_result.get("strengths"), limit=2)
    preserve = f" Preserve working strengths: {'; '.join(s.rstrip('.') for s in strengths)}." if strengths else ""

    return f"MASTER AESTHETIC JUDGE DIRECTIVE ({'; '.join(header_bits)}): {numbered_fixes}.{preserve}"
