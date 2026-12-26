"""Enforces Gentle-Hands arthritis/low-vision cardstock ergonomics and deterministic kitchen-table evening session time budgets."""
from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from contracts import (
    CARDSTOCK_72_SWATCHES,
    CONTOUR_MATTE_MIN_PEEL_NECK_MM,
    CraftSpec,
    GENTLE_HANDS_MAX_LAYERS,
    GENTLE_HANDS_MIN_DELTA_L_STAR,
    GENTLE_HANDS_MIN_PEEL_NECK_MM,
    GLITTER_MIN_PEEL_NECK_MM,
    MAX_LAYERS,
    MIN_LAYERS,
    VALID_ERGONOMIC_PRESETS,
    VALID_TIME_BUDGETS_MIN,
    normalize_hex_color,
    swatch_name_for_hex,
    validate_and_normalize_spec,
)

SETUP_PACKAWAY_MIN: float = 3.5
MAT_HANDLING_OVERHEAD_MIN: float = 0.6
FOAM_LAYER_ASSEMBLY_MIN: float = 1.35
MULTIPIECE_LAYER_PENALTY_MIN: float = 2.5
STANDARD_MIN_PEEL_NECK_MM: float = 1.20
STANDARD_MIN_DELTA_L_STAR: float = 9.5
STANDARD_TAPE_RAIL_MIN_MM: float = 3.0
GENTLE_HANDS_TAPE_RAIL_MIN_MM: float = 6.0

TIME_BUDGET_LAYER_CAPS: Dict[int, int] = {
    30: 7,
    45: 9,
    60: 11,
}


def _recommended_layer_cap_for_budget(norm_budget: int) -> int:
    """Return a strictly monotonically non-decreasing layer cap in [MIN_LAYERS, MAX_LAYERS] for any minute budget."""
    if norm_budget in TIME_BUDGET_LAYER_CAPS:
        return TIME_BUDGET_LAYER_CAPS[norm_budget]
    if norm_budget < 25:
        return MIN_LAYERS
    if norm_budget <= 34:
        return 7
    if norm_budget <= 40:
        return 8
    if norm_budget <= 52:
        return 9
    if norm_budget <= 57:
        return 10
    if norm_budget <= 67:
        return 11
    if norm_budget <= 78:
        return 12
    if norm_budget <= 90:
        return 13
    if norm_budget <= 102:
        return 14
    if norm_budget <= 114:
        return 15
    return MAX_LAYERS

_CIE_EPSILON: float = (6.0 / 29.0) ** 3
_CIE_KAPPA: float = (29.0 / 3.0) ** 3


def _srgb_channel_to_linear(c8: int) -> float:
    """Convert an 8-bit sRGB channel (0..255) to IEC 61966-2-1 linear intensity (0.0..1.0)."""
    s = max(0.0, min(1.0, float(c8) / 255.0))
    return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4


def _cie_f(t: float) -> float:
    """Apply the CIE 1976 Lab piecewise cube-root transfer function."""
    return t ** (1.0 / 3.0) if t > _CIE_EPSILON else ((_CIE_KAPPA * t) + 16.0) / 116.0


def srgb_to_cie_l_star(r: int, g: int, b: int) -> float:
    """Compute CIE 1976 L* lightness (0.0..100.0) from 8-bit sRGB D65 coordinates."""
    r_lin = _srgb_channel_to_linear(r)
    g_lin = _srgb_channel_to_linear(g)
    b_lin = _srgb_channel_to_linear(b)
    y = 0.2126 * r_lin + 0.7152 * g_lin + 0.0722 * b_lin
    l_star = (_CIE_KAPPA * y) if y <= _CIE_EPSILON else (116.0 * (y ** (1.0 / 3.0)) - 16.0)
    return max(0.0, min(100.0, l_star))


def _hex_to_rgb8(hex_color: str) -> Tuple[int, int, int]:
    """Parse '#RGB' or '#RRGGBB' into an (r, g, b) 8-bit integer tuple."""
    raw = str(hex_color or "").strip().lstrip("#")
    if len(raw) == 3 and all(ch in "0123456789ABCDEFabcdef" for ch in raw):
        raw = "".join(ch * 2 for ch in raw)
    norm = normalize_hex_color("#" + raw)
    return int(norm[1:3], 16), int(norm[3:5], 16), int(norm[5:7], 16)


def hex_to_cie_l_star(hex_color: str) -> float:
    """Compute CIE 1976 L* lightness (0.0..100.0) for a '#RRGGBB' cardstock swatch."""
    r, g, b = _hex_to_rgb8(hex_color)
    return srgb_to_cie_l_star(r, g, b)


def _hex_to_cielab(hex_color: str) -> Tuple[float, float, float]:
    """Compute D65 CIELAB (L*, a*, b*) for hue-preserving Colorplan swatch substitution."""
    r, g, b = _hex_to_rgb8(hex_color)
    rl = _srgb_channel_to_linear(r)
    gl = _srgb_channel_to_linear(g)
    bl = _srgb_channel_to_linear(b)
    x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047
    y = 0.2126 * rl + 0.7152 * gl + 0.0722 * bl
    z = (0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl) / 1.08883
    fx, fy, fz = _cie_f(x), _cie_f(y), _cie_f(z)
    l_star = srgb_to_cie_l_star(r, g, b)
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return l_star, a_star, b_star


_COLORPLAN_LAB_CATALOG: Tuple[Tuple[str, str, float, float, float], ...] = tuple(
    (name, hx.upper(), *_hex_to_cielab(hx)) for name, hx in CARDSTOCK_72_SWATCHES
)


def _normalize_preset_token(preset: Any) -> str:
    """Canonicalize ergonomic preset token ('standard' or 'gentle_hands') while preserving strict errors."""
    if preset is None:
        return "standard"
    if not isinstance(preset, str):
        raise ValueError(f"Unsupported ergonomic_preset: {preset!r} (expected one of {VALID_ERGONOMIC_PRESETS}).")
    norm = preset.strip().lower().replace("-", "_") or "standard"
    if norm not in VALID_ERGONOMIC_PRESETS:
        raise ValueError(f"Unsupported ergonomic_preset: {preset!r} (expected one of {VALID_ERGONOMIC_PRESETS}).")
    return norm


def _standard_target_neck_mm(spec: CraftSpec) -> float:
    """Return baseline peel-neck target in mm when Gentle-Hands is not active."""
    finishes = spec.palette_finishes or {}
    if any(str(v).strip().lower() == "glitter" for v in finishes.values()):
        return GLITTER_MIN_PEEL_NECK_MM
    if str(spec.style_profile or "").strip().lower() == "contour_relief":
        return CONTOUR_MATTE_MIN_PEEL_NECK_MM
    return STANDARD_MIN_PEEL_NECK_MM


def apply_ergonomic_and_time_constraints(spec: CraftSpec) -> Tuple[CraftSpec, Dict[str, Any]]:
    """Apply Gentle-Hands accessibility topology and kitchen-table evening time-budget caps to a CraftSpec."""
    if isinstance(spec, dict):
        spec = CraftSpec.from_dict(spec)
    if not isinstance(spec, CraftSpec):
        raise TypeError(f"Expected CraftSpec, got {type(spec).__name__}.")

    norm_preset = _normalize_preset_token(spec.ergonomic_preset)
    is_gentle = norm_preset == "gentle_hands"

    orig_max_layers = spec.max_layers
    orig_allow_mp = spec.allow_multipiece_applique
    orig_lettering = spec.lettering_mode

    candidate = replace(
        spec,
        ergonomic_preset=norm_preset,
        allow_multipiece_applique=False if is_gentle else spec.allow_multipiece_applique,
        lettering_mode="stencil_cutout" if is_gentle else spec.lettering_mode,
    )
    normalized = validate_and_normalize_spec(candidate)

    tb = normalized.time_budget_min
    tb_cap = TIME_BUDGET_LAYER_CAPS.get(tb) if tb is not None else None
    ergo_cap = GENTLE_HANDS_MAX_LAYERS if is_gentle else MAX_LAYERS
    target_min_neck_mm = GENTLE_HANDS_MIN_PEEL_NECK_MM if is_gentle else _standard_target_neck_mm(normalized)
    target_min_delta_l = GENTLE_HANDS_MIN_DELTA_L_STAR if is_gentle else STANDARD_MIN_DELTA_L_STAR
    tape_rail_mm = GENTLE_HANDS_TAPE_RAIL_MIN_MM if is_gentle else STANDARD_TAPE_RAIL_MIN_MM

    changed_fields: List[str] = []
    adaptations: List[str] = []

    if is_gentle:
        if bool(orig_allow_mp) is not False:
            changed_fields.append("allow_multipiece_applique")
        adaptations.append(
            "Enforced zero-tweezer single-piece sheet topology (allow_multipiece_applique=False)."
        )
        norm_orig_let = str(orig_lettering or "stencil_cutout").strip().lower()
        if norm_orig_let != "stencil_cutout":
            changed_fields.append("lettering_mode")
        adaptations.append(
            "Locked lettering_mode='stencil_cutout' so banner text cuts as one intact stencil plaque."
        )
        adaptations.append(
            f"Set target_min_neck_mm={GENTLE_HANDS_MIN_PEEL_NECK_MM:.2f} mm and adjacent ΔL*>={GENTLE_HANDS_MIN_DELTA_L_STAR:.1f}."
        )

    if normalized.max_layers != orig_max_layers:
        changed_fields.append("max_layers")
        reasons: List[str] = []
        if is_gentle:
            reasons.append(f"gentle_hands <= {GENTLE_HANDS_MAX_LAYERS}L")
        if tb_cap is not None:
            reasons.append(f"{tb}-min budget <= {tb_cap}L")
        reason_str = ", ".join(reasons) if reasons else "domain bounds"
        adaptations.append(
            f"Clamped max_layers from {orig_max_layers} to {normalized.max_layers} ({reason_str})."
        )
    elif tb_cap is not None:
        adaptations.append(
            f"Verified max_layers={normalized.max_layers} fits {tb}-min evening cap (<= {tb_cap}L)."
        )

    summary: Dict[str, Any] = {
        "ergonomic_preset": normalized.ergonomic_preset,
        "gentle_hands_active": is_gentle,
        "time_budget_min": tb,
        "target_min_neck_mm": round(float(target_min_neck_mm), 2),
        "target_min_delta_l_star": round(float(target_min_delta_l), 1),
        "recommended_tape_rail_mm": round(float(tape_rail_mm), 1),
        "zero_tweezer_single_piece": not normalized.allow_multipiece_applique,
        "lettering_mode": normalized.lettering_mode,
        "original_max_layers": int(orig_max_layers),
        "effective_max_layers": int(normalized.max_layers),
        "ergonomic_layer_cap": int(ergo_cap),
        "time_budget_layer_cap": tb_cap,
        "layers_clamped": normalized.max_layers < int(orig_max_layers),
        "multipiece_disabled": bool(is_gentle and bool(orig_allow_mp)),
        "lettering_coerced_to_stencil": bool(
            is_gentle and str(orig_lettering or "").strip().lower() not in ("", "stencil_cutout")
        ),
        "changed_fields": changed_fields,
        "adaptations_applied": adaptations,
    }
    return normalized, summary


def _pick_colorplan_contrast_swap(
    orig_hex: str,
    prev_l_star: float,
    prev_hex: str,
    next_l_star: Optional[float] = None,
    next_hex: Optional[str] = None,
    min_delta: float = GENTLE_HANDS_MIN_DELTA_L_STAR,
    candidate_catalog: Optional[Sequence[Tuple[str, str, float, float, float]]] = None,
) -> Optional[Tuple[str, str, float]]:
    """Select the hue-closest allowed swatch achieving >= min_delta CIE L* from adjacent neighbors."""
    _orig_l, orig_a, orig_b = _hex_to_cielab(orig_hex)
    forbidden_hexes = {prev_hex.upper(), orig_hex.upper()}
    if next_hex:
        forbidden_hexes.add(next_hex.upper())

    catalog = candidate_catalog if candidate_catalog is not None else _COLORPLAN_LAB_CATALOG
    best_dual: Optional[Tuple[float, str, str, float]] = None
    best_prev_only: Optional[Tuple[float, str, str, float]] = None

    for cand_name, cand_hex, cand_l, cand_a, cand_b in catalog:
        if cand_hex in forbidden_hexes:
            continue
        d_prev = abs(cand_l - prev_l_star)
        if d_prev < min_delta:
            continue
        chroma_dist = math.hypot(cand_a - orig_a, cand_b - orig_b)
        overshoot_penalty = max(0.0, d_prev - 42.0) * 0.35
        d_next = abs(cand_l - next_l_star) if next_l_star is not None else 100.0
        if d_next >= min_delta:
            # Prefer comfortable clearance above min_delta while keeping hue family intact.
            headroom_bonus = min(8.0, min(d_prev, d_next) - min_delta) * 0.5
            score = chroma_dist + overshoot_penalty - headroom_bonus
            if best_dual is None or score < best_dual[0]:
                best_dual = (score, cand_name, cand_hex, cand_l)
        else:
            score_prev = chroma_dist + (min_delta - d_next) * 2.0 + overshoot_penalty
            if best_prev_only is None or score_prev < best_prev_only[0]:
                best_prev_only = (score_prev, cand_name, cand_hex, cand_l)

    chosen = best_dual or best_prev_only
    if chosen is not None:
        return chosen[1], chosen[2], chosen[3]
    if candidate_catalog is not None:
        return None
    # Mathematically unreachable given CARDSTOCK_72_SWATCHES spans L* 8.66..100.00, kept as total guard.
    fallback = _COLORPLAN_LAB_CATALOG[0] if prev_l_star < 50.0 else _COLORPLAN_LAB_CATALOG[13]
    return fallback[0], fallback[1], fallback[2]


def _extract_swatch_row(raw: Dict[str, Any], fallback_idx: int) -> Tuple[int, str, str]:
    """Extract (layer_idx, swatch_name, normalized_hex) from any swatch dictionary shape."""
    if not isinstance(raw, dict):
        raise ValueError(f"Each swatch entry must be a dict, got {type(raw).__name__}.")
    raw_idx = raw.get("layer_idx", fallback_idx)
    if raw_idx is None:
        raw_idx = fallback_idx
    if isinstance(raw_idx, bool):
        raise ValueError("Swatch layer_idx cannot be a boolean.")
    try:
        if isinstance(raw_idx, float) and not math.isfinite(raw_idx):
            raise ValueError("Swatch layer_idx must be a finite integer.")
        layer_idx = int(raw_idx)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Swatch layer_idx must be an integer, got {raw_idx!r}.") from exc
    raw_hex = raw.get("swatch_hex") or raw.get("hex") or raw.get("color") or raw.get("hex_color")
    if not raw_hex or not isinstance(raw_hex, str):
        raise ValueError(f"Swatch at layer_idx={layer_idx} is missing a string 'swatch_hex'/'hex'.")
    r, g, b = _hex_to_rgb8(raw_hex)
    hx = f"#{r:02X}{g:02X}{b:02X}"
    raw_name = raw.get("swatch_name") or raw.get("name")
    name = str(raw_name).strip() if raw_name else (swatch_name_for_hex(hx) or hx)
    return layer_idx, name, hx


def _build_bench_rituals(gentle_hands_active: bool) -> List[Dict[str, Any]]:
    """Return canonical arthritis-safe & low-vision kitchen-table bench assembly rituals."""
    return [
        {
            "id": "pin_pen_zero_tweezer",
            "title": "Pin-Pen / Zero-Tweezer",
            "active": True,
            "recommended_for_gentle_hands": True,
            "detail": (
                "Single-piece intact sheets (>=1.60 mm bridges, 1-piece stencil plaques) eliminate fine-tip "
                "tweezers; pop waste chads with a broad-barrel Pin-Pen and drop framed sheets onto two 1.8 mm dowels."
            ),
        },
        {
            "id": "dry_tape_runner_6mm",
            "title": "6mm Dry Tape-Runner",
            "active": True,
            "recommended_for_gentle_hands": True,
            "min_rail_width_mm": GENTLE_HANDS_TAPE_RAIL_MIN_MM if gentle_hands_active else STANDARD_TAPE_RAIL_MIN_MM,
            "detail": (
                "Skip tiny 4 mm liner squares and squeeze-bottle hand cramps: glide a palm-grip >=6 mm dry "
                "adhesive tape-runner on flush layers and lay continuous >=6 mm peel-tab border foam rails."
            ),
        },
        {
            "id": "face_down_mat_roll",
            "title": "Face-Down Mat-Roll",
            "active": True,
            "recommended_for_gentle_hands": True,
            "detail": (
                "Flip the LightGrip mat face-down onto the flat table and curl the mat away from the cardstock "
                "so gravity keeps sheets flat with zero upward curl or bridge strain."
            ),
        },
        {
            "id": "warm_light_2700k_squint_check",
            "title": "Warm-Light 2700K/Squint Check",
            "active": True,
            "recommended_for_gentle_hands": True,
            "min_delta_l_star": GENTLE_HANDS_MIN_DELTA_L_STAR,
            "detail": (
                "Inspect adjacent strata under the Squint L* grayscale lens and 2700K warm evening raking light "
                "to confirm every step edge holds ΔL* >= 15.0 before cutting."
            ),
        },
    ]


def evaluate_gentle_hands_ergonomics(
    swatches: List[Dict[str, Any]],
    min_neck_mm: float = 1.2,
    multipiece_count: Union[int, List[Any], Tuple[Any, ...]] = 0,
    preset: str = "standard",
    *,
    palette_locked: bool = False,
    allowed_palette: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Audit ordered layer CIE L* contrast, peel-neck safety, zero-tweezer topology, and Colorplan swaps."""
    norm_preset = _normalize_preset_token(preset)
    gentle_active = norm_preset == "gentle_hands"
    if not isinstance(palette_locked, bool):
        raise ValueError("palette_locked must be a boolean.")

    if isinstance(min_neck_mm, bool):
        raise ValueError("min_neck_mm must be a finite number.")
    try:
        neck_val = float(min_neck_mm)
    except (TypeError, ValueError) as exc:
        raise ValueError("min_neck_mm must be a finite number.") from exc
    if not math.isfinite(neck_val) or neck_val < 0.0:
        raise ValueError("min_neck_mm must be a non-negative finite number.")

    if isinstance(multipiece_count, (list, tuple, set)):
        mp_count = len(multipiece_count)
    elif multipiece_count is None:
        mp_count = 0
    else:
        if isinstance(multipiece_count, bool):
            raise ValueError("multipiece_count must be an integer >= 0.")
        try:
            if isinstance(multipiece_count, float) and not math.isfinite(multipiece_count):
                raise ValueError("multipiece_count must be a finite integer >= 0.")
            mp_count = int(multipiece_count)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("multipiece_count must be an integer >= 0.") from exc
    if mp_count < 0:
        raise ValueError("multipiece_count must be >= 0.")

    if not isinstance(swatches, (list, tuple)):
        raise ValueError("swatches must be a list of layer swatch dicts.")

    parsed_rows: List[Tuple[int, int, str, str]] = []
    for pos, item in enumerate(swatches):
        l_idx, s_name, s_hex = _extract_swatch_row(item, pos)
        parsed_rows.append((l_idx, pos, s_name, s_hex))
    parsed_rows.sort(key=lambda row: (row[0], row[1]))

    layer_luminance: List[Dict[str, Any]] = []
    raw_l_stars: List[float] = []
    for l_idx, _pos, s_name, s_hex in parsed_rows:
        l_val = hex_to_cie_l_star(s_hex)
        raw_l_stars.append(l_val)
        layer_luminance.append({
            "layer_idx": l_idx,
            "swatch_name": s_name,
            "swatch_hex": s_hex,
            "l_star": round(l_val, 2),
        })

    adjacent_pairs: List[Dict[str, Any]] = []
    muddy_pairs: List[Dict[str, Any]] = []
    for idx in range(len(layer_luminance) - 1):
        lo = layer_luminance[idx]
        hi = layer_luminance[idx + 1]
        exact_delta = abs(raw_l_stars[idx] - raw_l_stars[idx + 1])
        delta_rounded = round(exact_delta, 2)
        passes_pair = exact_delta + 1e-9 >= GENTLE_HANDS_MIN_DELTA_L_STAR and delta_rounded >= GENTLE_HANDS_MIN_DELTA_L_STAR
        pair_entry: Dict[str, Any] = {
            "pair_idx": idx,
            "lower_layer_idx": lo["layer_idx"],
            "upper_layer_idx": hi["layer_idx"],
            "lower_name": lo["swatch_name"],
            "upper_name": hi["swatch_name"],
            "lower_hex": lo["swatch_hex"],
            "upper_hex": hi["swatch_hex"],
            "lower_l_star": lo["l_star"],
            "upper_l_star": hi["l_star"],
            "delta_l_star": delta_rounded,
            "min_required_delta_l_star": GENTLE_HANDS_MIN_DELTA_L_STAR,
            "passes": passes_pair,
            "is_muddy": not passes_pair,
        }
        adjacent_pairs.append(pair_entry)
        if not passes_pair:
            muddy_pairs.append(pair_entry)

    locked_catalog: Optional[List[Tuple[str, str, float, float, float]]] = None
    if palette_locked:
        raw_allowed: List[str] = []
        if allowed_palette is not None:
            if not isinstance(allowed_palette, (list, tuple, set)):
                raise ValueError("allowed_palette must be a sequence of hex color strings or None.")
            raw_allowed = [str(x) for x in allowed_palette if isinstance(x, str) and x.strip()]
        if not raw_allowed:
            raw_allowed = [row["swatch_hex"] for row in layer_luminance]
        seen_locked: set[str] = set()
        locked_catalog = []
        for hx_in in raw_allowed:
            r8, g8, b8 = _hex_to_rgb8(hx_in)
            hx_norm = f"#{r8:02X}{g8:02X}{b8:02X}"
            if hx_norm in seen_locked:
                continue
            seen_locked.add(hx_norm)
            locked_catalog.append((swatch_name_for_hex(hx_norm) or hx_norm, hx_norm, *_hex_to_cielab(hx_norm)))

    swap_recommendations: List[Dict[str, Any]] = []
    recommended_overrides: Dict[int, str] = {}
    if gentle_active and muddy_pairs:
        working_hex = [row["swatch_hex"] for row in layer_luminance]
        working_name = [row["swatch_name"] for row in layer_luminance]
        working_l = list(raw_l_stars)
        for idx in range(len(layer_luminance) - 1):
            cur_delta = abs(working_l[idx] - working_l[idx + 1])
            if round(cur_delta, 2) >= GENTLE_HANDS_MIN_DELTA_L_STAR and cur_delta + 1e-9 >= GENTLE_HANDS_MIN_DELTA_L_STAR:
                continue
            target_pos = idx + 1
            next_l = working_l[target_pos + 1] if (target_pos + 1) < len(working_l) else None
            next_hx = working_hex[target_pos + 1] if (target_pos + 1) < len(working_hex) else None
            picked = _pick_colorplan_contrast_swap(
                orig_hex=working_hex[target_pos],
                prev_l_star=working_l[idx],
                prev_hex=working_hex[idx],
                next_l_star=next_l,
                next_hex=next_hx,
                min_delta=GENTLE_HANDS_MIN_DELTA_L_STAR,
                candidate_catalog=locked_catalog,
            )
            if picked is None:
                continue
            cand_name, cand_hex, cand_l = picked
            prev_delta_round = round(cur_delta, 2)
            proj_delta_round = round(abs(cand_l - working_l[idx]), 2)
            target_layer_idx = layer_luminance[target_pos]["layer_idx"]
            orig_hex = layer_luminance[target_pos]["swatch_hex"]
            orig_name = layer_luminance[target_pos]["swatch_name"]
            orig_l_round = layer_luminance[target_pos]["l_star"]

            swap_recommendations.append({
                "pair_idx": idx,
                "layer_idx": target_layer_idx,
                "from_hex": orig_hex,
                "from_name": orig_name,
                "from_l_star": orig_l_round,
                "recommended_hex": cand_hex,
                "recommended_name": cand_name,
                "recommended_l_star": round(cand_l, 2),
                "neighbor_layer_idx": layer_luminance[idx]["layer_idx"],
                "neighbor_hex": working_hex[idx],
                "neighbor_name": working_name[idx],
                "neighbor_l_star": round(working_l[idx], 2),
                "previous_delta_l_star": prev_delta_round,
                "projected_delta_l_star": proj_delta_round,
                "direction": "lighter" if cand_l > orig_l_round else "darker",
                "reason": (
                    f"Swap L{target_layer_idx} from {orig_name} ({orig_hex}, L*={orig_l_round:.1f}) "
                    f"to Colorplan {cand_name} ({cand_hex}, L*={cand_l:.1f}) "
                    f"for ΔL* {proj_delta_round:.1f} (>= {GENTLE_HANDS_MIN_DELTA_L_STAR:.1f})."
                ),
            })
            working_hex[target_pos] = cand_hex
            working_name[target_pos] = cand_name
            working_l[target_pos] = cand_l
            recommended_overrides[target_layer_idx] = cand_hex

    contrast_pass = len(muddy_pairs) == 0
    neck_pass = neck_val + 1e-9 >= GENTLE_HANDS_MIN_PEEL_NECK_MM
    zero_tweezer_pass = mp_count == 0
    layer_cap_pass = len(layer_luminance) <= GENTLE_HANDS_MAX_LAYERS

    # Deterministic 0..100 ergonomic score: deducts for muddy adjacent contrast, thin necks, multipiece islands, and >8 layers.
    contrast_penalty = 0.0
    for mp in muddy_pairs:
        deficit = max(0.0, GENTLE_HANDS_MIN_DELTA_L_STAR - float(mp["delta_l_star"]))
        contrast_penalty += 11.0 + 11.0 * (deficit / GENTLE_HANDS_MIN_DELTA_L_STAR)
    contrast_penalty = min(48.0, contrast_penalty)

    neck_penalty = 0.0
    if not neck_pass:
        neck_penalty = min(24.0, max(8.0, (GENTLE_HANDS_MIN_PEEL_NECK_MM - neck_val) * 35.0))

    multipiece_penalty = min(20.0, float(mp_count) * 10.0)
    layer_penalty = min(8.0, max(0, len(layer_luminance) - GENTLE_HANDS_MAX_LAYERS) * 2.5)

    ergonomic_score = max(
        0,
        min(100, int(round(100.0 - (contrast_penalty + neck_penalty + multipiece_penalty + layer_penalty)))),
    )

    min_adj_delta = (
        min(p["delta_l_star"] for p in adjacent_pairs)
        if adjacent_pairs
        else 100.0
    )
    rituals = _build_bench_rituals(gentle_active)

    return {
        "preset": norm_preset,
        "gentle_hands_active": gentle_active,
        "palette_locked": bool(palette_locked),
        "ergonomic_score": ergonomic_score,
        "passes_gentle_hands": bool(contrast_pass and neck_pass and zero_tweezer_pass and layer_cap_pass),
        "checks": {
            "adjacent_contrast_ok": contrast_pass,
            "peel_neck_ok": neck_pass,
            "zero_tweezer_single_piece_ok": zero_tweezer_pass,
            "layer_count_ok": layer_cap_pass,
        },
        "min_neck_mm": round(neck_val, 2),
        "required_min_neck_mm": GENTLE_HANDS_MIN_PEEL_NECK_MM,
        "multipiece_count": mp_count,
        "layer_count": len(layer_luminance),
        "max_recommended_layers": GENTLE_HANDS_MAX_LAYERS,
        "min_required_delta_l_star": GENTLE_HANDS_MIN_DELTA_L_STAR,
        "min_adjacent_delta_l_star": round(float(min_adj_delta), 2),
        "muddy_pair_count": len(muddy_pairs),
        "layer_luminance": layer_luminance,
        "adjacent_pairs": adjacent_pairs,
        "muddy_pairs": muddy_pairs,
        "swap_recommendations": swap_recommendations,
        "recommended_layer_color_overrides": recommended_overrides,
        "bench_rituals": rituals,
        "bench_ritual_titles": [r["title"] for r in rituals],
    }


def compute_kitchen_table_time_budget(
    est_cut_min: float,
    layers: int,
    mats: int,
    budget_min: Optional[int] = None,
    multipiece_layers: Union[int, List[Any], Tuple[Any, ...]] = 0,
) -> Dict[str, Any]:
    """Compute realistic end-to-end kitchen-table evening session minutes, headroom, and budget-fit remedies."""
    if isinstance(est_cut_min, bool):
        raise ValueError("est_cut_min must be a finite non-negative number.")
    try:
        cut_val = float(est_cut_min)
    except (TypeError, ValueError) as exc:
        raise ValueError("est_cut_min must be a finite non-negative number.") from exc
    if not math.isfinite(cut_val) or cut_val < 0.0:
        raise ValueError("est_cut_min must be a finite non-negative number.")

    if isinstance(layers, bool):
        raise ValueError("layers must be an integer >= 0.")
    try:
        if isinstance(layers, float) and not math.isfinite(layers):
            raise ValueError("layers must be a finite integer >= 0.")
        n_layers = int(layers)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("layers must be an integer >= 0.") from exc
    if n_layers < 0:
        raise ValueError("layers must be >= 0.")

    if isinstance(mats, bool):
        raise ValueError("mats must be an integer >= 0.")
    try:
        if isinstance(mats, float) and not math.isfinite(mats):
            raise ValueError("mats must be a finite integer >= 0.")
        n_mats = int(mats)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("mats must be an integer >= 0.") from exc
    if n_mats < 0:
        raise ValueError("mats must be >= 0.")

    if isinstance(multipiece_layers, (list, tuple, set)):
        n_mp = len(multipiece_layers)
    elif multipiece_layers is None:
        n_mp = 0
    else:
        if isinstance(multipiece_layers, bool):
            raise ValueError("multipiece_layers must be an integer >= 0.")
        try:
            if isinstance(multipiece_layers, float) and not math.isfinite(multipiece_layers):
                raise ValueError("multipiece_layers must be a finite integer >= 0.")
            n_mp = int(multipiece_layers)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("multipiece_layers must be an integer >= 0.") from exc
    if n_mp < 0:
        raise ValueError("multipiece_layers must be >= 0.")

    norm_budget: Optional[int] = None
    if budget_min is not None:
        if isinstance(budget_min, bool):
            raise ValueError("budget_min must be a positive integer or None.")
        try:
            if isinstance(budget_min, float) and not math.isfinite(budget_min):
                raise ValueError("budget_min must be a finite positive integer or None.")
            norm_budget = int(budget_min)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("budget_min must be a positive integer or None.") from exc
        if norm_budget <= 0:
            raise ValueError("budget_min must be > 0 when specified.")

    setup_packaway_min = SETUP_PACKAWAY_MIN
    machine_cut_and_mat_min = round(cut_val + n_mats * MAT_HANDLING_OVERHEAD_MIN, 1)
    foam_assembly_min = round(
        max(1, n_layers - 1) * FOAM_LAYER_ASSEMBLY_MIN + n_mp * MULTIPIECE_LAYER_PENALTY_MIN,
        1,
    )
    total_evening_min = round(setup_packaway_min + machine_cut_and_mat_min + foam_assembly_min, 1)

    suggestions: List[str] = []
    if norm_budget is None:
        fits_budget = True
        headroom_min: Optional[float] = None
        over_budget_min = 0.0
        utilization_pct: Optional[float] = None
    else:
        fits_budget = bool(total_evening_min <= float(norm_budget))
        raw_headroom = round(float(norm_budget) - total_evening_min, 1)
        headroom_min = 0.0 if raw_headroom == 0.0 else raw_headroom
        over_budget_min = 0.0 if fits_budget else round(total_evening_min - float(norm_budget), 1)
        utilization_pct = round((total_evening_min / float(norm_budget)) * 100.0, 1)

        if not fits_budget:
            if n_mp > 0:
                saved_mp = round(n_mp * MULTIPIECE_LAYER_PENALTY_MIN, 1)
                suggestions.append(
                    f"Enable Gentle-Hands single-piece stencil topology (allow_multipiece_applique=False) "
                    f"to save ~{saved_mp:.1f} min of multi-piece appliqué placement."
                )
            target_cap = _recommended_layer_cap_for_budget(norm_budget)
            if n_layers > MIN_LAYERS:
                rec_layers = max(MIN_LAYERS, min(n_layers - 1, target_cap))
                saved_foam = round((n_layers - rec_layers) * FOAM_LAYER_ASSEMBLY_MIN, 1)
                suggestions.append(
                    f"Reduce max_layers from {n_layers} to {rec_layers} layers to save ~{saved_foam:.1f} min "
                    f"of foam stacking plus Joy Xtra cut and mat-unload time."
                )
            consolidated_mats = max(2, (max(MIN_LAYERS, n_layers) + 1) // 2)
            if n_mats > consolidated_mats:
                saved_mats = round((n_mats - consolidated_mats) * MAT_HANDLING_OVERHEAD_MIN, 1)
                suggestions.append(
                    f"Consolidate palette swatches from {n_mats} mats down to {consolidated_mats} shared Colorplan mats "
                    f"to save ~{saved_mats:.1f} min of mat brayering and face-down unloading."
                )
            if cut_val > 10.0:
                suggestions.append(
                    f"Set filigree_style='none' or step size down to 5x7 in to trim machine cut time from {cut_val:.1f} min."
                )
            if not suggestions:
                higher_tiers = [t for t in VALID_TIME_BUDGETS_MIN if t > norm_budget and t >= total_evening_min]
                next_label = f"{higher_tiers[0]} min" if higher_tiers else "60 min (or No Cap)"
                suggestions.append(
                    f"Raise evening time_budget_min from {norm_budget} min to {next_label} to accommodate "
                    f"the minimum {MIN_LAYERS}-layer physical build ({total_evening_min:.1f} min)."
                )

    return {
        "setup_packaway_min": setup_packaway_min,
        "machine_cut_and_mat_min": machine_cut_and_mat_min,
        "foam_assembly_min": foam_assembly_min,
        "total_evening_min": total_evening_min,
        "budget_min": norm_budget,
        "is_canonical_budget_tier": norm_budget in VALID_TIME_BUDGETS_MIN if norm_budget is not None else True,
        "fits_budget": fits_budget,
        "headroom_min": headroom_min,
        "over_budget_min": over_budget_min,
        "utilization_pct": utilization_pct,
        "recommended_max_layers": _recommended_layer_cap_for_budget(norm_budget) if norm_budget is not None else None,
        "inputs": {
            "est_cut_min": round(cut_val, 2),
            "layers": n_layers,
            "mats": n_mats,
            "multipiece_layers": n_mp,
        },
        "suggestions": suggestions,
        "time_saving_suggestions": list(suggestions),
    }
