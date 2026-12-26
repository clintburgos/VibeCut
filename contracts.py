"""Single pure source of truth for Cardstock Studio domain vocabulary, packs, errors, and interfaces."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, replace
import math
import os
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import unicodedata

WasmAuditFn = Callable[[str, int, float, float], Dict[str, Any]]

MIN_LAYERS = 6
MAX_LAYERS = 16
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_CUSTOM_PALETTE_COLORS = 16
MAX_CUSTOM_TEXT_LEN = 40
MAX_PROMPT_LEN = 2000
MIN_IMAGE_DIM_PX = 16


def resolve_env_gemini_api_key(explicit_key: Optional[str] = None) -> Optional[str]:
    """Resolve an API key from explicit input, GEMINI_API_KEY, or GOOGLE_API_KEY."""
    return (
        (explicit_key or "").strip()
        or os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GOOGLE_API_KEY", "").strip()
        or None
    )

# Single source of truth for Joy Xtra physical cut-time, payload, mat ceiling, and QA budget limits
PT_PER_MM = 72.0 / 25.4
MM_PER_PT = 25.4 / 72.0
JOY_XTRA_MAX_W_PT = 590.0
JOY_XTRA_MAX_H_PT = 770.0
JOY_XTRA_MAX_W_MM = math.floor(JOY_XTRA_MAX_W_PT * MM_PER_PT * 100.0) / 100.0  # 208.13 mm (<= 590.0 pt)
JOY_XTRA_MAX_H_MM = math.floor(JOY_XTRA_MAX_H_PT * MM_PER_PT * 100.0) / 100.0  # 271.63 mm (<= 770.0 pt)
SCALE_ERR_MAX_MM = 0.05
SVG_MAX_KB = 650.0
SVG_MAX_BYTES = int(SVG_MAX_KB * 1024)
CUT_TIME_MAX_MIN = 35.0
BLADE_LIFTS_MAX = 1200
CUT_SPEED_MM_S = 42.0
LIFT_OVERHEAD_S = 0.35
MAT_SWAP_MIN = 0.75
PLACEMENT_GUIDE_HEX: str = "#B8B0A4"

# --- Physical Cricut Joy Xtra Virtual Machine Constants ---
JOY_XTRA_MAT_W_MM = 215.90                 # 8.5 in (MARSMAT85X11 = 612 pt)
JOY_XTRA_MAT_H_MM = 279.40                 # 11.0 in (MARSMAT85X11 = 792 pt)
JOY_XTRA_ROLLER_MARGIN_MM = 3.175          # 9 pt (0.125 in) materialPadding on all 4 sides
JOY_XTRA_HARD_W_MM = 209.55                # 594 pt hard CriCanvas cuttable width
JOY_XTRA_HARD_H_MM = 273.05                # 774 pt hard CriCanvas cuttable height
JOY_XTRA_MAT_HEADROOM_WARN_MM = 0.70       # Warn if packed mat consumes > (hard - 0.70 mm)

VM_BLADE_OFFSET_MM = 0.25                  # Joy 45° Fine-Point trailing swivel blade offset
VM_SWIVEL_ACUTE_FAIL_DEG = 28.0            # Hard drag-blade tear floor (<28° interior)
VM_SWIVEL_ACUTE_WARN_DEG = 34.0            # Swivel torque warning band (28°..34°)
VM_SEAM_CORNER_WARN_DEG = 90.0             # Warn when M..Z plunge seam sits on sharp corner
VM_DRAG_LOOP_MIN_RADIUS_MM = 0.35          # Sustained tight loop radius threshold
VM_DRAG_LOOP_MIN_SWEEP_DEG = 90.0          # Min continuous turn to avoid micro-fillet false positives
VM_MICRO_STAB_MM = 0.25                    # Min spacing between plunges or cut primitive length
VM_KERF_OVERLAP_DIST_MM = 0.25             # Double-cut kerf overlap proximity
VM_KERF_OVERLAP_RUN_MM = 0.50              # Min overlap length for double-cut ERROR
VM_SLIT_PROXIMITY_WARN_MM = 0.45           # Narrow non-adjacent cut slit / peninsula warning
VM_CONFETTI_FAIL_AREA_MM2 = 1.00           # Severe roller/blade-housing chad ERROR
VM_CONFETTI_WARN_AREA_MM2 = 3.00           # Small waste confetti WARN
VM_SLIVER_FAIL_WIDTH_MM = 0.50             # Narrow cutout sliver ERROR (2 * inscribed radius)
VM_SLIVER_WARN_WIDTH_MM = 0.80             # Narrow cutout sliver WARN
VM_PEEL_NECK_FAIL_MM = 1.00                # Post-cut mat-peel fracture floor
VM_PEEL_NECK_WARN_MM = 1.05                # Post-cut mat-peel tight-neck warning
VM_PEN_EDGE_INSET_WARN_MM = 0.50           # Single-clamp pen-to-cut drift inset advisory
VM_PINHOLE_MIN_AREA_MM2 = 1.80             # 1.8 mm registration pinhole exemption window
VM_PINHOLE_MAX_AREA_MM2 = 3.80
VM_PINHOLE_MIN_CIRC = 0.80
VM_PINHOLE_CORNER_DIST_MM = 8.0

# --- Hero Object Guarantee & Typography / Punctuation Integrity Contracts ---
HERO_MIN_VISIBLE_COVERAGE = 0.65
HERO_MIN_LARGEST_CC_SHARE = 0.60
HERO_MIN_VISIBLE_AREA_MM2 = 25.0
HERO_MAX_RECESSED_HOLE_FRAC = 0.18
HERO_MIN_LOCAL_CONTRAST_DE = 24.0
HERO_MAX_LOW_CONTRAST_PERIM_FRAC = 0.30
HERO_MIN_SHAPE_IOU = 0.68
HERO_MAX_HAUSDORFF_P95_MM = 2.6
HERO_GEOM_CIRC_THRESHOLD = 0.72
HERO_MIN_CIRCULARITY_RETENTION = 0.78
HERO_MIN_SOLIDITY_RETENTION = 0.82
PUNCTUATION_MIN_DOT_DIAM_MM = 1.50
PUNCTUATION_MIN_DOT_AREA_MM2 = 1.40
PUNCTUATION_MIN_GAP_MM = 0.45
TYPOGRAPHY_MIN_COUNTER_AREA_MM2 = 1.15
TYPOGRAPHY_MIN_COUNTER_WIDTH_MM = 0.80
STENCIL_MIN_DOT_APERTURE_AREA_MM2 = 1.50
STENCIL_MIN_DOT_APERTURE_DIAM_MM = 1.25
STENCIL_MIN_WEB_GAP_MM = 0.50
STENCIL_MIN_BACKING_CONTRAST_DE = 30.0

MULTI_COMPONENT_GLYPHS: Dict[str, int] = {
    "!": 2,
    "?": 2,
    "i": 2,
    "j": 2,
    ":": 2,
    ";": 2,
    "=": 2,
    '"': 2,
    "%": 3,
}
DOT_PAIRED_GLYPHS: Dict[str, str] = {
    "!": "below",
    "?": "below",
    "i": "above",
    "j": "above",
    ":": "stacked",
    ";": "stacked",
}
GLYPH_COUNTER_HOLES: Dict[str, int] = {
    "A": 1,
    "B": 2,
    "D": 1,
    "O": 1,
    "P": 1,
    "Q": 1,
    "R": 1,
    "a": 1,
    "b": 1,
    "d": 1,
    "e": 1,
    "g": 1,
    "o": 1,
    "p": 1,
    "q": 1,
    "0": 1,
    "4": 1,
    "6": 1,
    "8": 2,
    "9": 1,
    "%": 2,
}
SEVERE_DEFECT_CODES: Tuple[str, ...] = (
    "SEVERE_HERO_MISSING_OR_OCCLUDED",
    "SEVERE_HERO_LOW_CONTRAST",
    "SEVERE_HERO_GLOOPY_SHAPE",
    "SEVERE_HERO_COLOR_COLLAPSE",
    "SEVERE_SWATCH_DROPPED",
    "SEVERE_HERO_UNRECOGNIZABLE_VLM",
    "SEVERE_MISSING_GLYPH_COMPONENT",
    "SEVERE_GLYPH_FUSION",
    "SEVERE_GLYPH_COUNTER_COLLAPSE",
    "SEVERE_TYPOGRAPHY_LOOSE_BITS",
    "SEVERE_TYPOGRAPHY_MISMATCH_VLM",
    "SEVERE_PALETTE_LOCK_VIOLATION",
    "SEVERE_BROKEN_MOTIF_SYMMETRY",
)

VM_OPCODES: Tuple[str, ...] = (
    "SELECT_TOOL",     # (tool: "BLADE"|"PEN", color_hex, width_mm)
    "MOVE_UP",         # (x_mm, y_mm)
    "PLUNGE",          # (x_mm, y_mm)
    "DRAG_CUT_LINE",   # (x0, y0, x1, y1)
    "DRAG_CUT_CUBIC",  # (x0, y0, cx1, cy1, cx2, cy2, x1, y1)
    "DRAW_PEN_LINE",   # (x0, y0, x1, y1)
    "DRAW_PEN_CUBIC",  # (x0, y0, cx1, cy1, cx2, cy2, x1, y1)
    "LIFT",            # (x_mm, y_mm)
    "EJECT_MAT",       # (mat_idx, color_hex)
)

# Exact IEEE-754 0.40 mm in pt (0.4 * 72 / 25.4) so CriCanvas.wasm resolves nibSize === 0.4 exactly.
JOY_XTRA_FINE_PEN_WIDTH_PT = "1.1338582677165354pt"

# Official Cricut Joy Xtra Fine Point (0.4 mm) Pen catalog extracted live from Design Space v10.15.111.
JOY_XTRA_FINE_PENS: Tuple[Tuple[str, str], ...] = (
    ("Black", "#000101"),
    ("Coffee", "#4E3629"),
    ("Armadillo", "#707373"),
    ("Moccasin", "#704A2B"),
    ("Tawny", "#AF7D58"),
    ("Wine", "#963030"),
    ("Brick", "#B24338"),
    ("Very Berry", "#E6212E"),
    ("Red", "#FF0000"),
    ("Coral", "#FF8772"),
    ("Pink Crystal", "#F58F73"),
    ("Cactus Pink", "#F9B6AD"),
    ("Adobe", "#ED7122"),
    ("Candy Corn", "#F2B31B"),
    ("Honeysuckle", "#F3E39C"),
    ("Yellow", "#FFFF00"),
    ("Turquoise", "#009483"),
    ("Sour Apple", "#6E933D"),
    ("Candy Crystal", "#35B99F"),
    ("Light Green", "#56C271"),
    ("Jade", "#9CC8B7"),
    ("Sage", "#C8D783"),
    ("Green", "#00FF00"),
    ("Geode", "#2C356D"),
    ("Blue", "#0000FF"),
    ("Blueberry", "#1F66B1"),
    ("Bluebonnet", "#999EB3"),
    ("Light Turquoise", "#20CBD4"),
    ("Gemstone Blue", "#C2DDE9"),
    ("Magenta", "#86339A"),
    ("Lavender", "#B08FC2"),
)


def snap_to_joy_xtra_pen_hex(hex_str: str) -> Tuple[str, str]:
    """Map any #RGB/#RRGGBB ink hex to the perceptually closest official Cricut Joy Xtra 0.4 mm Fine-Point Pen."""
    h = str(hex_str or "").strip().lstrip("#").upper()
    if len(h) == 3 and all(c in "0123456789ABCDEF" for c in h):
        h = "".join(c * 2 for c in h)
    if len(h) != 6 or not all(c in "0123456789ABCDEF" for c in h):
        return JOY_XTRA_FINE_PENS[0]
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    best = JOY_XTRA_FINE_PENS[0]
    best_dist = float("inf")
    for name, phex in JOY_XTRA_FINE_PENS:
        ph = phex[1:]
        pr, pg, pb = int(ph[0:2], 16), int(ph[2:4], 16), int(ph[4:6], 16)
        rmean = 0.5 * (r + pr)
        dr, dg, db = r - pr, g - pg, b - pb
        dist = ((2.0 + rmean / 256.0) * dr * dr) + (4.0 * dg * dg) + ((2.0 + (255.0 - rmean) / 256.0) * db * db)
        if dist < best_dist:
            best_dist = dist
            best = (name, phex)
    return best


def fmt_strip_mm(val_mm: float) -> str:
    """Format a millimeter strip length cleanly without banker-rounding halves (e.g., 2.5 -> '2.5', 98.0 -> '98')."""
    s = f"{float(val_mm):.1f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def read_svg_compiled_dims_mm(svg_path: Union[str, Path]) -> Optional[Tuple[float, float]]:
    """Return exact compiled outer (width_mm, height_mm) parsed from the SVG root header."""
    p = Path(svg_path)
    if not p.is_file():
        return None
    head = p.read_text(encoding="utf-8")[:1024]
    mw = re.search(r'\bwidth="([0-9.]+)mm"', head)
    mh = re.search(r'\bheight="([0-9.]+)mm"', head)
    if mw and mh:
        return round(float(mw.group(1)), 4), round(float(mh.group(1)), 4)
    return None


def estimate_cut_time_min_raw(cut_path_m: float, blade_lifts: int, mats: int) -> float:
    """Unrounded canonical Joy Xtra cut-time estimator for exact QA budget enforcement."""
    cut_s = float(cut_path_m) / (CUT_SPEED_MM_S / 1000.0)
    lift_s = int(blade_lifts) * LIFT_OVERHEAD_S
    return (cut_s + lift_s) / 60.0 + int(mats) * MAT_SWAP_MIN


def estimate_cut_time_min(cut_path_m: float, blade_lifts: int, mats: int) -> float:
    """Single canonical Joy Xtra cut-time estimator shared across Exporter, BOM, and QA Gate."""
    return round(estimate_cut_time_min_raw(cut_path_m, blade_lifts, mats), 1)

PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
# Cuttable Latin letters, digits, spaces, and standard banner punctuation supported by cardstock fonts
CUTTABLE_TEXT_RE = re.compile(r"^[\x20-\x7E\u00C0-\u00FF]+$")
_TYPO_PUNCT_TABLE = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
})


def normalize_typographic_punctuation(text: str) -> str:
    """Normalize standard typographic quotes, apostrophes, and dashes into cuttable ASCII."""
    return text.translate(_TYPO_PUNCT_TABLE)


def expected_text_component_spec(text: str) -> Dict[str, Any]:
    """Compute exact expected outer cardstock pieces, counter holes, and dot-paired glyphs for banner text."""
    norm = normalize_typographic_punctuation(str(text or ""))
    text_clean = " ".join(norm.strip().split())
    chars = [ch for ch in text_clean if not ch.isspace()]
    up_chars = [ch.upper() for ch in chars]
    dot_pairs = [
        {"char_idx": idx, "char": ch, "relation": DOT_PAIRED_GLYPHS[ch]}
        for idx, ch in enumerate(chars)
        if ch in DOT_PAIRED_GLYPHS
    ]
    uppercase_dot_pairs = [
        {"char_idx": idx, "char": ch, "relation": DOT_PAIRED_GLYPHS[ch]}
        for idx, ch in enumerate(up_chars)
        if ch in DOT_PAIRED_GLYPHS
    ]
    return {
        "text_clean": text_clean,
        "char_count": len(chars),
        "expected_outer_cc": sum(MULTI_COMPONENT_GLYPHS.get(ch, 1) for ch in chars),
        "expected_counter_holes": sum(GLYPH_COUNTER_HOLES.get(ch, 0) for ch in chars),
        "uppercase_expected_outer_cc": sum(MULTI_COMPONENT_GLYPHS.get(ch, 1) for ch in up_chars),
        "uppercase_expected_counter_holes": sum(GLYPH_COUNTER_HOLES.get(ch, 0) for ch in up_chars),
        "dot_pairs": dot_pairs,
        "uppercase_dot_pairs": uppercase_dot_pairs,
    }


_PEN_ACCENT_REQUEST_RE = re.compile(
    r"\b(joy\s*pen|pen\s+strokes?|pen\s+accents?|pen\s+lines?|pen\s+draw|inked?\s+lines?|drawn\s+lines?)\b",
    re.IGNORECASE,
)


def prompt_requests_pen_accents(prompt: str, notes: str = "") -> bool:
    """Return True when the prompt or adaptation notes explicitly request Joy Pen / drawn line accents."""
    return bool(_PEN_ACCENT_REQUEST_RE.search(f"{prompt or ''} {notes or ''}"))

VALID_MODES: Tuple[str, ...] = (
    "shadowbox_framed",
    "diecut_cake_topper",
    "diecut_ornament",
    "led_lightbox",
    "photo_shadowbox",
)
VALID_FRAMES: Tuple[str, ...] = ("arch", "oval", "scalloped", "none")
VALID_FILIGREE: Tuple[str, ...] = ("none", "botanical", "mandala", "art_deco")
VALID_ADAPTATION_LATITUDES: Tuple[str, ...] = ("faithful", "balanced", "bold")
VALID_RESUME_CHECKPOINTS: Tuple[str, ...] = ("source", "adapted", "layers")

VALID_PAPER_FINISHES: Tuple[str, ...] = ("matte", "glitter", "shimmer", "metallic_foil", "vellum")
GLITTER_MIN_PEEL_NECK_MM: float = 1.35
CONTOUR_MATTE_MIN_PEEL_NECK_MM: float = 1.15
RAMP_INTRA_MIN_DE: float = 4.5
MAX_STACK_HEIGHT_MM: float = 9.0
DEFAULT_FLUSH_SHEET_THICKNESS_MM: float = 0.28
DEFAULT_ADHESIVE_SHEET_THICKNESS_MM: float = 0.05
DEFAULT_ZONE_FOAM_MM: float = 0.80
VALID_STYLE_PROFILES: Tuple[str, ...] = ("classic", "contour_relief")
VALID_SUB_STACK_BONDINGS: Tuple[str, ...] = ("FLAT_GLUE", "ADHESIVE_SHEET", "FOAM_SPACER")
AMODAL_BG_SETBACK_MM: float = 0.45
VALID_SUPPORT_MODES: Tuple[str, ...] = (
    "amodal_base",
    "occluded_subpart",
    "overlay_detail",
    "enclosing_frame",
)
VALID_TRUE_APERTURE_KINDS: Tuple[str, ...] = (
    "window",
    "archway",
    "frame_opening",
    "inter_object_gap",
    "facial_cutout",
    "spoked_void",
)
SUB_STACK_TO_CANONICAL_BONDING: Dict[str, str] = {
    "FLAT_GLUE": "FLAT_GLUE",
    "ADHESIVE_SHEET": "FLAT_GLUE",
    "FOAM_SPACER": "FOAM_TAPE",
}
VALID_FONT_STYLES: Tuple[str, ...] = (
    "auto",
    "classic_serif",
    "storybook_display",
    "retro_rounded",
    "art_deco",
    "script_bold",
    "clean_sans",
)
VALID_LETTERING_MODES: Tuple[str, ...] = ("stencil_cutout", "applique_letters")
VALID_ERGONOMIC_PRESETS: Tuple[str, ...] = ("standard", "gentle_hands")
GENTLE_HANDS_MIN_PEEL_NECK_MM: float = 1.60
GENTLE_HANDS_MAX_LAYERS: int = 8
GENTLE_HANDS_MIN_DELTA_L_STAR: float = 15.0
VALID_TIME_BUDGETS_MIN: Tuple[int, ...] = (30, 45, 60)
MAX_HEIRLOOM_DEDICATION_LEN: int = 48
VALID_PERSONAL_INLAY_MOTIFS: Tuple[str, ...] = (
    "none",
    "family_dog",
    "sleeping_cat",
    "memorial_cardinal",
    "nursery_moon",
    "pine_crest",
)
US_LETTER_W_MM: float = 215.90
US_LETTER_H_MM: float = 279.40
TEST_COUPON_SIZE_MM: float = 20.0
CRICUT_FINISH_MATERIAL_MAP: Dict[str, str] = {
    "matte": "Medium Cardstock (80 lb)",
    "glitter": "Glitter Cardstock",
    "shimmer": "Shimmer Paper / Glitter Cardstock (Light)",
    "metallic_foil": "Foil Poster Board / Metallic Cardstock",
    "vellum": "Vellum",
}

JOY_XTRA_CARDSTOCK_MATERIALS: Dict[str, Dict[str, Any]] = {
    "light_matte_65lb": {
        "label": "Light Cardstock (65 lb)",
        "search_query": "Light Cardstock",
        "aliases": ("Light Cardstock (65 lb)", "Light Cardstock", "Light Cardstock - 65 lb"),
        "finish": "matte",
        "weight_lb": 65,
        "weight_gsm": 176,
    },
    "medium_matte_80lb": {
        "label": "Medium Cardstock (80 lb)",
        "search_query": "Medium Cardstock",
        "aliases": ("Medium Cardstock (80 lb)", "Medium Cardstock", "Medium Cardstock - 80 lb"),
        "finish": "matte",
        "weight_lb": 80,
        "weight_gsm": 216,
    },
    "heavy_matte_100lb": {
        "label": "Heavy Cardstock (100 lb)",
        "search_query": "Heavy Cardstock",
        "aliases": ("Heavy Cardstock (100 lb)", "Heavy Cardstock", "Heavy Cardstock - 100 lb"),
        "finish": "matte",
        "weight_lb": 100,
        "weight_gsm": 270,
    },
    "glitter": {
        "label": "Glitter Cardstock",
        "search_query": "Glitter Cardstock",
        "aliases": ("Glitter Cardstock",),
        "finish": "glitter",
        "weight_lb": 85,
        "weight_gsm": 250,
    },
    "shimmer": {
        "label": "Shimmer Paper / Glitter Cardstock (Light)",
        "search_query": "Shimmer Paper",
        "aliases": ("Shimmer Paper", "Glitter Cardstock (Light)", "Glitter Cardstock"),
        "finish": "shimmer",
        "weight_lb": 65,
        "weight_gsm": 180,
    },
    "metallic_foil": {
        "label": "Foil Poster Board / Metallic Cardstock",
        "search_query": "Foil Poster Board",
        "aliases": ("Foil Poster Board", "Metallic Cardstock"),
        "finish": "metallic_foil",
        "weight_lb": 100,
        "weight_gsm": 270,
    },
    "vellum": {
        "label": "Vellum",
        "search_query": "Vellum",
        "aliases": ("Vellum",),
        "finish": "vellum",
        "weight_lb": 40,
        "weight_gsm": 110,
    },
}


def resolve_cricut_material_query(
    material_query: Optional[str] = None,
    finish: Optional[str] = None,
    weight_gsm: Optional[Union[int, float]] = None,
) -> str:
    """Resolve finish, optional GSM cardstock weight, or explicit query to a Cricut Design Space material label."""
    raw = str(material_query or "").strip()
    norm_fin: Optional[str] = None
    if finish is not None and str(finish).strip():
        try:
            norm_fin = normalize_paper_finish(str(finish))
        except ValueError:
            norm_fin = None

    w_gsm: Optional[float] = None
    if weight_gsm is not None and not isinstance(weight_gsm, bool):
        try:
            fv = float(weight_gsm)
            if math.isfinite(fv) and fv > 0.0:
                w_gsm = fv
        except (TypeError, ValueError):
            w_gsm = None

    if raw:
        key_low = raw.lower().replace("-", "_").replace(" ", "_")
        if key_low in JOY_XTRA_CARDSTOCK_MATERIALS:
            return str(JOY_XTRA_CARDSTOCK_MATERIALS[key_low]["label"])
        if key_low in _FINISH_ALIASES:
            norm_fin = _FINISH_ALIASES[key_low]
        elif re.fullmatch(r"(?:65\s*lb|17[0-9]\s*gsm)", raw, re.IGNORECASE):
            return str(JOY_XTRA_CARDSTOCK_MATERIALS["light_matte_65lb"]["label"])
        elif re.fullmatch(r"(?:80\s*lb|21[0-9]\s*gsm)", raw, re.IGNORECASE):
            return str(JOY_XTRA_CARDSTOCK_MATERIALS["medium_matte_80lb"]["label"])
        elif re.fullmatch(r"(?:100\s*lb|270\s*gsm)", raw, re.IGNORECASE):
            return str(JOY_XTRA_CARDSTOCK_MATERIALS["heavy_matte_100lb"]["label"])
        else:
            return raw

    eff_fin = norm_fin or "matte"
    if eff_fin == "matte" and w_gsm is not None:
        if w_gsm <= 190.0:
            return str(JOY_XTRA_CARDSTOCK_MATERIALS["light_matte_65lb"]["label"])
        if w_gsm >= 246.0:
            return str(JOY_XTRA_CARDSTOCK_MATERIALS["heavy_matte_100lb"]["label"])
        return str(JOY_XTRA_CARDSTOCK_MATERIALS["medium_matte_80lb"]["label"])
    return CRICUT_FINISH_MATERIAL_MAP.get(eff_fin, CRICUT_FINISH_MATERIAL_MAP["matte"])


def expand_cricut_material_search_candidates(
    material_query: Optional[str] = None,
    finish: Optional[str] = None,
    weight_gsm: Optional[Union[int, float]] = None,
) -> List[str]:
    """Expand slash-separated aliases and parenthetical qualifiers into ordered search candidates.

    Splits '/' aliases ("A / B" -> ["A", "B"]), strips parenthetical weight/qualifiers while
    preserving exact-match priority, and deduplicates deterministically case-insensitively.
    """
    primary = resolve_cricut_material_query(
        material_query=material_query,
        finish=finish,
        weight_gsm=weight_gsm,
    )
    seed_strings = [primary]
    if material_query and (finish is not None or weight_gsm is not None):
        fallback = resolve_cricut_material_query(
            material_query=None,
            finish=finish,
            weight_gsm=weight_gsm,
        )
        if fallback.lower() != primary.lower():
            seed_strings.append(fallback)

    out: List[str] = []
    seen: set[str] = set()

    def _push(val: str) -> None:
        clean = " ".join(str(val or "").split()).strip()
        if not clean:
            return
        k = clean.lower()
        if k not in seen:
            seen.add(k)
            out.append(clean)

    for seed in seed_strings:
        parts = [p.strip() for p in re.split(r"\s*/\s*", seed) if p.strip()]
        for part in parts:
            _push(part)
            stripped = re.sub(r"\s*\([^)]*\)", "", part).strip(" -–—")
            _push(stripped)

    # Append preset aliases if resolved label matches a Joy Xtra cardstock preset
    prim_low = primary.lower()
    for preset in JOY_XTRA_CARDSTOCK_MATERIALS.values():
        if str(preset["label"]).lower() == prim_low:
            for alias in preset.get("aliases", ()):
                _push(str(alias))

    return out or ["Medium Cardstock"]

HEX_COLOR_RE = re.compile(r"^#?([0-9A-Fa-f]{6})$")
MAX_CUSTOM_PALETTE_COLORS = 16
MAX_ADAPTATION_NOTES_LEN = 1000

# Supported Gemini Image aspect ratios (matches semantic_adaptation_director.py without vendor imports)
GEMINI_ASPECT_RATIOS: Tuple[Tuple[str, float], ...] = (
    ("1:1", 1.0),
    ("3:4", 3.0 / 4.0),
    ("4:3", 4.0 / 3.0),
    ("2:3", 2.0 / 3.0),
    ("3:2", 3.0 / 2.0),
    ("4:5", 4.0 / 5.0),
    ("5:4", 5.0 / 4.0),
    ("9:16", 9.0 / 16.0),
    ("16:9", 16.0 / 9.0),
)


def pick_gemini_aspect_ratio(w_mm: float, h_mm: float) -> str:
    """Select the closest supported Gemini Image aspect ratio string for target (w_mm, h_mm)."""
    w = max(1e-3, float(w_mm))
    h = max(1e-3, float(h_mm))
    target = w / h
    best_label = "1:1"
    best_err = float("inf")
    for label, ratio in GEMINI_ASPECT_RATIOS:
        err = abs(math.log(target / ratio))
        if err < best_err:
            best_err = err
            best_label = label
    return best_label


def normalize_hex_color(value: Any) -> str:
    """Validate and canonicalize a CSS hex color string into uppercase '#RRGGBB'."""
    if not isinstance(value, str):
        raise ValueError(f"Expected hex color string '#RRGGBB', got {type(value).__name__}.")
    m = HEX_COLOR_RE.fullmatch(value.strip())
    if not m:
        raise ValueError(f"Invalid hex color: {value!r} (expected '#RRGGBB').")
    return "#" + m.group(1).upper()


def normalize_custom_palette(palette: Any) -> Optional[List[str]]:
    """Normalize an optional list of '#RRGGBB' hex swatches (deduped, order-preserving)."""
    if palette is None:
        return None
    if isinstance(palette, str):
        raw_items = [tok.strip() for tok in palette.split(",") if tok.strip()]
    elif isinstance(palette, (list, tuple)):
        raw_items = list(palette)
    else:
        raise ValueError("custom_palette must be a list of '#RRGGBB' hex strings.")
    if not raw_items:
        return None
    if len(raw_items) > MAX_CUSTOM_PALETTE_COLORS:
        raise ValueError(f"custom_palette may specify at most {MAX_CUSTOM_PALETTE_COLORS} colors.")
    seen = set()
    out: List[str] = []
    for item in raw_items:
        hx = normalize_hex_color(item)
        if hx not in seen:
            seen.add(hx)
            out.append(hx)
    if len(out) < 2:
        raise ValueError("custom_palette must contain at least 2 distinct valid '#RRGGBB' colors.")
    return out


def normalize_layer_color_overrides(overrides: Any) -> Optional[Dict[int, str]]:
    """Normalize 0-based layer index -> '#RRGGBB' hex overrides (coercing JSON string keys like '0' -> 0)."""
    if overrides is None:
        return None
    if not isinstance(overrides, dict):
        raise ValueError("layer_color_overrides must be a mapping of 0-based layer index -> '#RRGGBB'.")
    out: Dict[int, str] = {}
    for k, v in overrides.items():
        if v is None or (isinstance(v, str) and not v.strip()):
            continue
        if isinstance(k, bool):
            raise ValueError(f"Invalid layer index in layer_color_overrides: {k!r}")
        if isinstance(k, int):
            idx = k
        elif isinstance(k, str) and k.strip().isdigit():
            idx = int(k.strip())
        else:
            raise ValueError(f"Invalid 0-based layer index in layer_color_overrides: {k!r}")
        if not (0 <= idx < MAX_LAYERS):
            raise ValueError(f"Layer index {idx} out of range (0..{MAX_LAYERS - 1}).")
        out[idx] = normalize_hex_color(v)
    return out or None


_FINISH_ALIASES: Dict[str, str] = {
    "matte": "matte",
    "plain": "matte",
    "solid": "matte",
    "standard": "matte",
    "textured": "matte",
    "linen": "matte",
    "glitter": "glitter",
    "glittery": "glitter",
    "glittered": "glitter",
    "shimmer": "shimmer",
    "shimmering": "shimmer",
    "sparkle": "shimmer",
    "sparkling": "shimmer",
    "sparkly": "shimmer",
    "pearl": "shimmer",
    "pearlescent": "shimmer",
    "iridescent": "shimmer",
    "frosted": "shimmer",
    "metallic_foil": "metallic_foil",
    "metallic": "metallic_foil",
    "foil": "metallic_foil",
    "chrome": "metallic_foil",
    "brushed": "metallic_foil",
    "vellum": "vellum",
    "translucent": "vellum",
}


def normalize_paper_finish(finish: Any) -> str:
    """Validate and canonicalize a paper material finish into VALID_PAPER_FINISHES."""
    if not isinstance(finish, str):
        raise ValueError(f"Expected paper finish string, got {type(finish).__name__}.")
    key = finish.strip().lower().replace("-", "_").replace(" ", "_")
    if key in _FINISH_ALIASES:
        return _FINISH_ALIASES[key]
    if key in VALID_PAPER_FINISHES:
        return key
    raise ValueError(f"Unsupported paper finish: {finish!r} (expected one of {VALID_PAPER_FINISHES}).")


def normalize_palette_finishes(finishes: Any) -> Optional[Dict[str, str]]:
    """Normalize an optional mapping of '#RRGGBB' -> canonical paper finish in VALID_PAPER_FINISHES."""
    if finishes is None:
        return None
    if not isinstance(finishes, dict):
        raise ValueError("palette_finishes must be a mapping of '#RRGGBB' -> paper finish.")
    out: Dict[str, str] = {}
    for k, v in finishes.items():
        if v is None or (isinstance(v, str) and not v.strip()):
            continue
        hx = normalize_hex_color(k)
        out[hx] = normalize_paper_finish(v)
    return out or None


def map_sub_stack_to_canonical_bonding(sub_stack_bonding: Optional[str], fallback: str = "FLAT_GLUE") -> str:
    """Map contour-relief sub-stack bonding ('ADHESIVE_SHEET'/'FOAM_SPACER'/'FLAT_GLUE') or canonical bonding to canonical bonding."""
    key = str(sub_stack_bonding or "").strip().upper()
    if key in SUB_STACK_TO_CANONICAL_BONDING:
        return SUB_STACK_TO_CANONICAL_BONDING[key]
    if key in ("FOAM_TAPE", "BASE_SHEET", "SHAKER_WALL_2X"):
        return key
    if key == "BASE":
        return "BASE_SHEET"
    return str(fallback or "FLAT_GLUE").strip().upper()


def _coerce_optional_nonneg_int(val: Any) -> Optional[int]:
    """Coerce an optional scalar to a non-negative integer (rejecting booleans/NaN), else None."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, float) and (not math.isfinite(val) or not val.is_integer()):
        return None
    try:
        iv = int(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return iv if iv >= 0 else None


def _normalize_optional_bbox_1000(raw_bbox: Any) -> Optional[List[int]]:
    """Normalize an optional 0..1000 [y0, x0, y1, x1] bounding box without raising."""
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
        return None
    vals: List[int] = []
    for v in raw_bbox:
        if isinstance(v, bool):
            return None
        try:
            fv = float(v)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(fv):
            return None
        vals.append(max(0, min(1000, int(round(fv)))))
    y0, y1 = min(vals[0], vals[2]), max(vals[0], vals[2])
    x0, x1 = min(vals[1], vals[3]), max(vals[1], vals[3])
    return [y0, x0, y1, x1]


def normalize_object_assemblies(raw: Any) -> List[Dict[str, Any]]:
    """Validate and normalize object-native assembly graphs (pure stdlib, idempotent)."""
    if not isinstance(raw, (list, tuple)):
        return []
    out: List[Dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict) or not item:
            continue
        raw_id = str(item.get("assembly_id") or "").strip()
        raw_name = str(item.get("name") or "").strip()
        base_z = _coerce_optional_nonneg_int(item.get("base_z_idx"))
        bbox = _normalize_optional_bbox_1000(item.get("bbox_1000"))

        raw_parts = item.get("parts")
        norm_parts: List[Dict[str, Any]] = []
        if isinstance(raw_parts, (list, tuple)):
            for pt in raw_parts:
                if not isinstance(pt, dict):
                    continue
                z_idx = _coerce_optional_nonneg_int(pt.get("z_idx"))
                if z_idx is None:
                    continue
                raw_sm = pt.get("support_mode")
                sm_str = str(raw_sm).strip().lower() if isinstance(raw_sm, str) else ""
                if sm_str in VALID_SUPPORT_MODES:
                    support_mode = sm_str
                elif base_z is not None and z_idx == base_z:
                    support_mode = "amodal_base"
                else:
                    support_mode = "overlay_detail"
                part_role = str(pt.get("part_role") or "").strip() or f"part_{z_idx}"
                part_out: Dict[str, Any] = {
                    "z_idx": z_idx,
                    "part_role": part_role,
                    "support_mode": support_mode,
                }
                parent_z = _coerce_optional_nonneg_int(pt.get("parent_z_idx"))
                if parent_z is not None:
                    part_out["parent_z_idx"] = parent_z
                sup_layer = _coerce_optional_nonneg_int(pt.get("support_layer_idx"))
                if sup_layer is not None:
                    part_out["support_layer_idx"] = sup_layer
                l_idx = _coerce_optional_nonneg_int(pt.get("layer_idx"))
                if l_idx is not None:
                    part_out["layer_idx"] = l_idx
                pt_bbox = _normalize_optional_bbox_1000(pt.get("bbox_1000"))
                if pt_bbox is not None:
                    part_out["bbox_1000"] = pt_bbox
                norm_parts.append(part_out)

        if base_z is None and norm_parts:
            amodal_bases = [p["z_idx"] for p in norm_parts if p["support_mode"] == "amodal_base"]
            base_z = amodal_bases[0] if amodal_bases else min(p["z_idx"] for p in norm_parts)

        raw_aps = item.get("true_apertures")
        norm_aps: List[Dict[str, Any]] = []
        if isinstance(raw_aps, (list, tuple)):
            for ap in raw_aps:
                if not isinstance(ap, dict):
                    continue
                kind = str(ap.get("kind") or "").strip().lower()
                if kind not in VALID_TRUE_APERTURE_KINDS:
                    continue
                ap_out: Dict[str, Any] = {"kind": kind}
                rev_z = _coerce_optional_nonneg_int(ap.get("reveals_z_idx"))
                if rev_z is not None:
                    ap_out["reveals_z_idx"] = rev_z
                ap_bbox = _normalize_optional_bbox_1000(ap.get("bbox_1000"))
                if ap_bbox is not None:
                    ap_out["bbox_1000"] = ap_bbox
                for txt_k in ("label", "role"):
                    txt_v = str(ap.get(txt_k) or "").strip()
                    if txt_v:
                        ap_out[txt_k] = txt_v
                norm_aps.append(ap_out)

        if not (norm_parts or norm_aps or raw_id or raw_name):
            continue
        asm_id = raw_id or f"assembly_{len(out) + 1}"
        asm_name = raw_name or asm_id
        asm_out: Dict[str, Any] = {
            "assembly_id": asm_id,
            "name": asm_name,
        }
        if bbox is not None:
            asm_out["bbox_1000"] = bbox
        if base_z is not None:
            asm_out["base_z_idx"] = base_z
        asm_out["parts"] = norm_parts
        if norm_aps or isinstance(raw_aps, (list, tuple)):
            asm_out["true_apertures"] = norm_aps
        out.append(asm_out)
    return out


@dataclass
class LayerStackMetadata:
    """Optional contour-relief, tonal-ramp, sub-stack, and object-native amodal metadata attached per layer or z-plane."""

    ramp_group: Optional[str] = None
    texture_op: Optional[str] = None
    depth_zone_id: Optional[Union[int, str]] = None
    sub_stack_bonding: Optional[str] = None
    layer_thickness_mm: Optional[float] = None
    paper_finish: Optional[str] = None
    amodal_completed: Optional[bool] = None
    support_mode: Optional[str] = None
    parent_z_idx: Optional[int] = None
    support_layer_idx: Optional[int] = None
    assembly_ids: Optional[List[str]] = None
    part_role: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}

    @classmethod
    def from_dict(cls, data: Any) -> "LayerStackMetadata":
        if not isinstance(data, dict):
            return cls()
        raw_sub = data.get("sub_stack_bonding")
        norm_sub = str(raw_sub).strip().upper() if isinstance(raw_sub, str) and raw_sub.strip() else None
        if norm_sub is not None and norm_sub not in VALID_SUB_STACK_BONDINGS:
            norm_sub = None
        raw_fin = data.get("paper_finish")
        norm_fin: Optional[str] = None
        if isinstance(raw_fin, str) and raw_fin.strip():
            try:
                norm_fin = normalize_paper_finish(raw_fin)
            except ValueError:
                norm_fin = None
        raw_th = data.get("layer_thickness_mm")
        th_val = float(raw_th) if raw_th is not None else None
        raw_ac = data.get("amodal_completed")
        ac_val: Optional[bool] = bool(raw_ac) if raw_ac is not None else None
        raw_sm = data.get("support_mode")
        sm_val = str(raw_sm).strip().lower() if isinstance(raw_sm, str) and raw_sm.strip() else None
        if sm_val is not None and sm_val not in VALID_SUPPORT_MODES:
            sm_val = None
        parent_z = _coerce_optional_nonneg_int(data.get("parent_z_idx"))
        sup_l = _coerce_optional_nonneg_int(data.get("support_layer_idx"))
        raw_aids = data.get("assembly_ids")
        aids_val: Optional[List[str]] = None
        if isinstance(raw_aids, (list, tuple)):
            cleaned_aids = [str(x).strip() for x in raw_aids if x is not None and str(x).strip()]
            aids_val = cleaned_aids if cleaned_aids else None
        raw_pr = data.get("part_role")
        pr_val = str(raw_pr).strip() if isinstance(raw_pr, str) and raw_pr.strip() else None
        return cls(
            ramp_group=str(data["ramp_group"]).strip() if data.get("ramp_group") else None,
            texture_op=str(data["texture_op"]).strip() if data.get("texture_op") else None,
            depth_zone_id=data.get("depth_zone_id"),
            sub_stack_bonding=norm_sub,
            layer_thickness_mm=th_val,
            paper_finish=norm_fin,
            amodal_completed=ac_val,
            support_mode=sm_val,
            parent_z_idx=parent_z,
            support_layer_idx=sup_l,
            assembly_ids=aids_val,
            part_role=pr_val,
        )

# Single canonical cardstock pack definitions (used by recolor, MatFrame, AssemblyGuide, and validation)
CARDSTOCK_PACKS: Dict[str, List[Tuple[str, str]]] = {
    "Coastal_Breeze": [
        ("Midnight_Navy", "#1B2A4A"),
        ("Ocean_Teal", "#2B6E7D"),
        ("Seafoam_Mist", "#7FB3B0"),
        ("Sand_Cream", "#EFE5CF"),
        ("Coral_Sunset", "#D96B52"),
    ],
    "Autumn_Terracotta": [
        ("Espresso_Bark", "#3B2820"),
        ("Rust_Terracotta", "#B85233"),
        ("Ochre_Gold", "#D69B3A"),
        ("Sage_Eucalyptus", "#6F8F76"),
        ("Warm_Ivory", "#F4ECE0"),
    ],
    "Pastel_Nursery": [
        ("Dusty_Plum", "#5E4B63"),
        ("Blush_Rose", "#DF9DA4"),
        ("Buttercream", "#F2DA91"),
        ("Powder_Blue", "#8FB2C9"),
        ("Cloud_White", "#F9F7F2"),
    ],
    "Midnight_Gold": [
        ("Obsidian_Black", "#1E2026"),
        ("Royal_Navy", "#21375B"),
        ("Emerald_Velvet", "#1E6352"),
        ("Antique_Gold", "#D4A94E"),
        ("Champagne_Cream", "#F5EBD6"),
    ],
}

PACK_FRAME_HEXES: Dict[str, Tuple[str, str, str]] = {
    "Autumn_Terracotta": ("#F4ECE0", "#B85233", "#F4ECE0"),
    "Midnight_Gold": ("#D4A94E", "#21375B", "#F5EBD6"),
    "Coastal_Breeze": ("#7FB3B0", "#1B2A4A", "#EFE5CF"),
    "Pastel_Nursery": ("#DF9DA4", "#5E4B63", "#F9F7F2"),
}

VALID_PACKS: Tuple[str, ...] = ("Custom_72_Swatch",) + tuple(CARDSTOCK_PACKS.keys())

# Pure stdlib mirror of the 72-color physical cardstock library for zero-vendor swatch naming & catalog APIs
CARDSTOCK_72_SWATCHES: Tuple[Tuple[str, str], ...] = (
    ("Pure White", "#FFFFFF"), ("Warm Ivory", "#F6F1E3"), ("Cream Parchment", "#EFE3C8"),
    ("Sandstone", "#DFC9A6"), ("Kraft Tan", "#C49E72"), ("Warm Caramel", "#A77447"),
    ("Cinnamon Bark", "#864D2A"), ("Espresso Brown", "#4E2B18"), ("Dark Chocolate", "#2F1B12"),
    ("Silver Mist", "#D7DBDF"), ("Dove Grey", "#AEB5BC"), ("Slate Pewter", "#6F7882"),
    ("Charcoal", "#3A3F45"), ("Midnight Black", "#17191C"),
    ("Blush Pink", "#F4C9CE"), ("Dusty Rose", "#D99499"), ("Coral Peach", "#EE9B82"),
    ("Terracotta", "#C95D3E"), ("Brick Red", "#A62E2A"), ("Crimson", "#C8232C"),
    ("Burgundy Wine", "#6E1E29"), ("Magenta Berry", "#C7326C"),
    ("Apricot", "#F6B885"), ("Tangerine", "#EB7A2D"), ("Burnt Orange", "#C9551E"),
    ("Marigold", "#F2A922"), ("Mustard Gold", "#D4962A"), ("Buttercream", "#F7E49C"),
    ("Lemon Yellow", "#F4D43B"),
    ("Mint Whisper", "#CBE6D0"), ("Sage Leaf", "#8FAE8B"), ("Moss Olive", "#6C7D47"),
    ("Meadow Green", "#4F9A49"), ("Emerald", "#1D7344"), ("Forest Pine", "#1B432C"),
    ("Seafoam", "#92CFC5"), ("Turquoise", "#2BA8A5"), ("Deep Teal", "#156B70"),
    ("Ice Blue", "#CDE4F2"), ("Sky Blue", "#86BEE0"), ("Cerulean", "#3B82B8"),
    ("Cobalt Blue", "#235391"), ("Midnight Navy", "#1B2A4A"),
    ("Lilac Mist", "#D5CBE3"), ("Soft Lavender", "#B49AC9"), ("Plum Violet", "#6B427B"),
    ("Deep Eggplant", "#3B2246"), ("Copper Bronze", "#9B623B"),
    ("Warm Linen", "#EDE4D3"), ("Oatmeal Cream", "#DDD0B8"), ("Soft Peach", "#F5C9B0"),
    ("Warm Terracotta", "#B84D35"), ("Soft Coral", "#E87A70"), ("Petal Blush", "#F5D9DE"),
    ("Pale Butter", "#F9EBB2"), ("Honey Gold", "#E5B44B"), ("Amber Ochre", "#C67D24"),
    ("Pale Sage", "#B8CCB4"), ("Soft Eucalyptus", "#779F8A"), ("Moss Green", "#537345"),
    ("Deep Pine", "#183626"), ("Soft Sky Teal", "#7CC3C8"), ("Ocean Teal", "#227C88"),
    ("Deep Ocean Blue", "#154360"), ("Dusty Blue", "#6C8EAD"), ("Powder Blue", "#B5D0E6"),
    ("Slate Navy", "#28374E"), ("Pewter Mist", "#929BA3"), ("Warm Taupe", "#9E8D7F"),
    ("Mocha Clay", "#7A5B4B"), ("Mauve Berry", "#995770"), ("Dusty Plum", "#734B67"),
)

_CARDSTOCK_HEX_TO_NAME: Dict[str, str] = {
    **{hx.upper(): name.replace("_", " ") for items in CARDSTOCK_PACKS.values() for name, hx in items},
    **{hx.upper(): name for name, hx in CARDSTOCK_72_SWATCHES},
}


def swatch_name_for_hex(hex_color: str) -> Optional[str]:
    """Return the canonical human-friendly cardstock swatch name if hex matches CARDSTOCK_72 or CARDSTOCK_PACKS."""
    try:
        hx = normalize_hex_color(hex_color)
    except ValueError:
        return None
    return _CARDSTOCK_HEX_TO_NAME.get(hx)


_NL_COLOR_HEX_MAP: Dict[str, str] = {
    **{name.lower(): hx.upper() for name, hx in CARDSTOCK_72_SWATCHES},
    **{name.replace("_", " ").lower(): hx.upper() for items in CARDSTOCK_PACKS.values() for name, hx in items},
    # Natural-language everyday cardstock color aliases
    "white": "#FFFFFF",
    "snow white": "#FFFFFF",
    "bright white": "#FFFFFF",
    "ivory": "#F6F1E3",
    "off white": "#F6F1E3",
    "cream": "#EFE3C8",
    "linen": "#EDE4D3",
    "oatmeal": "#DDD0B8",
    "beige": "#DFC9A6",
    "tan": "#C49E72",
    "kraft": "#C49E72",
    "brown": "#4E2B18",
    "chocolate": "#2F1B12",
    "dark brown": "#2F1B12",
    "grey": "#6F7882",
    "gray": "#6F7882",
    "silver": "#D7DBDF",
    "black": "#17191C",
    "pink": "#F4C9CE",
    "rose": "#D99499",
    "red": "#C8232C",
    "christmas red": "#C8232C",
    "holiday red": "#C8232C",
    "ruby": "#C8232C",
    "scarlet": "#C8232C",
    "dark red": "#A62E2A",
    "burgundy": "#6E1E29",
    "wine": "#6E1E29",
    "maroon": "#6E1E29",
    "magenta": "#C7326C",
    "peach": "#F5C9B0",
    "coral": "#E87A70",
    "orange": "#EB7A2D",
    "rust": "#B85233",
    "gold": "#E5B44B",
    "yellow": "#F4D43B",
    "mustard": "#D4962A",
    "mint": "#CBE6D0",
    "sage": "#8FAE8B",
    "sage green": "#8FAE8B",
    "olive": "#6C7D47",
    "green": "#1D7344",
    "christmas green": "#1D7344",
    "holiday green": "#1D7344",
    "kelly green": "#1D7344",
    "bright green": "#4F9A49",
    "lime": "#4F9A49",
    "forest green": "#1B432C",
    "pine green": "#1B432C",
    "hunter green": "#1B432C",
    "dark green": "#183626",
    "eucalyptus": "#779F8A",
    "teal": "#227C88",
    "aqua": "#2BA8A5",
    "blue": "#235391",
    "royal blue": "#235391",
    "light blue": "#86BEE0",
    "navy": "#1B2A4A",
    "navy blue": "#1B2A4A",
    "dark blue": "#1B2A4A",
    "lavender": "#B49AC9",
    "lilac": "#D5CBE3",
    "purple": "#6B427B",
    "plum": "#734B67",
    "violet": "#6B427B",
    "eggplant": "#3B2246",
    "bronze": "#9B623B",
    "copper": "#9B623B",
}

_FINISH_TOKEN_RE = re.compile(
    r"\b("
    r"glittery|glittered|glitter|"
    r"sparkling|sparkly|sparkle|shimmering|shimmer|pearlescent|pearl|iridescent|frosted|"
    r"metallic\s+foil|metallic|foil|chrome|brushed|"
    r"translucent\s+vellum|vellum|translucent|"
    r"matte|plain|solid"
    r")\b",
    re.IGNORECASE,
)
_COLOR_TERM_RE = re.compile(
    r"(#[0-9A-Fa-f]{6}\b|\b(?:"
    + "|".join(re.escape(k) for k in sorted(_NL_COLOR_HEX_MAP.keys(), key=len, reverse=True))
    + r")\b)",
    re.IGNORECASE,
)
_PALETTE_LOCK_PREFIX_RE = re.compile(
    r"\b(?:"
    r"using\s+only|with\s+only|only\s+using|only\s+use|only\s+with|only\s+in|"
    r"limited\s+to|restricted\s+to|exclusively\s+(?:using|with|in)?|"
    r"stick(?:ing)?\s+to|strictly\s+(?:using|with|in)?|"
    r"(?:colors?|palette)\s*[:=]\s*|only"
    r")\b\s*([^.!?\n;]*)",
    re.IGNORECASE,
)
_LIST_FILLER_TAIL_RE = re.compile(
    r"\b(?:cardstock|paper|sheets?|layers?|colors?|swatches?|tones?|hues?|no\s+other.*|nothing\s+else.*)\b",
    re.IGNORECASE,
)


def _extract_finish_from_text(segment: str) -> str:
    """Resolve canonical paper finish from a single color clause; defaults to 'matte'."""
    for m in _FINISH_TOKEN_RE.finditer(segment or ""):
        tok = " ".join(m.group(1).lower().split())
        if tok in ("metallic foil", "metallic", "foil", "chrome", "brushed"):
            return "metallic_foil"
        if tok in ("translucent vellum", "vellum", "translucent"):
            return "vellum"
        if tok in ("glitter", "glittery", "glittered"):
            return "glitter"
        if tok in ("sparkling", "sparkly", "sparkle", "shimmering", "shimmer", "pearlescent", "pearl", "iridescent", "frosted"):
            return "shimmer"
        if tok in ("matte", "plain", "solid"):
            return "matte"
    return "matte"


def _parse_color_finish_items(segment: str) -> List[Dict[str, str]]:
    """Parse ordered color+finish tokens from a natural-language color list clause."""
    clean = re.sub(r"\band\b|&", ",", segment or "", flags=re.IGNORECASE)
    chunks = [c.strip() for c in clean.split(",") if c.strip()]
    items: List[Dict[str, str]] = []
    for chunk in chunks:
        c_matches = list(_COLOR_TERM_RE.finditer(chunk))
        if not c_matches:
            # Handle bare 'translucent vellum' / 'vellum' when mentioned as a sheet in a palette list
            if re.search(r"\bvellum\b", chunk, re.IGNORECASE):
                items.append({"token": chunk.strip(), "hex": "#F9F7F2", "finish": "vellum"})
            continue
        for idx_m, cm in enumerate(c_matches):
            raw_col = cm.group(1).strip()
            if raw_col.startswith("#"):
                hx = normalize_hex_color(raw_col)
            else:
                hx = _NL_COLOR_HEX_MAP.get(" ".join(raw_col.lower().split()), "")
            if not hx:
                continue
            start_win = c_matches[idx_m - 1].end() if idx_m > 0 else 0
            end_win = c_matches[idx_m + 1].start() if idx_m + 1 < len(c_matches) else len(chunk)
            local_seg = chunk[start_win:end_win]
            finish = _extract_finish_from_text(local_seg)
            if finish == "matte" and idx_m == 0:
                finish = _extract_finish_from_text(chunk)
            items.append({"token": local_seg.strip(), "hex": hx, "finish": finish})
    return items


def parse_limited_palette_and_finishes(prompt: str) -> Dict[str, Any]:
    """Pure-stdlib parser for constrained cardstock color & finish phrases.

    Recognizes explicit palette-lock phrases (e.g. "using only glitter red, forest green, and
    sparkling white") as well as standalone finish-tagged or comma-separated >= 2-color swatch
    lists (e.g. "glitter red, green, sparkling white, metallic gold") without false-locking
    ordinary prose scene descriptions.
    """
    text = str(prompt or "").strip()
    if not text:
        return {
            "custom_palette": None,
            "colors": [],
            "palette_locked": False,
            "palette_finishes": None,
            "matched_tokens": [],
        }

    has_explicit_lock = False
    parsed_items: List[Dict[str, str]] = []

    lock_matches = list(_PALETTE_LOCK_PREFIX_RE.finditer(text))
    for lm in lock_matches:
        tail = lm.group(1) or ""
        items = _parse_color_finish_items(tail)
        if items:
            has_explicit_lock = True
            parsed_items.extend(items)

    # Also detect finish-tagged multi-color lists ("with glitter red, green, and sparkling white cardstock")
    # or standalone comma/and color lists ("glitter red, green, sparkling white, metallic gold").
    if not parsed_items:
        # Check clauses separated by 'using' / 'with' / 'in' or whole prompt if it's a color list
        cand_items = _parse_color_finish_items(text)
        has_finish_mod = any(it["finish"] != "matte" for it in cand_items)
        # Verify standalone color-list structure (tokens remaining after stripping colors/finishes/filler are tiny)
        stripped = _COLOR_TERM_RE.sub("", text)
        stripped = _FINISH_TOKEN_RE.sub("", stripped)
        stripped = _LIST_FILLER_TAIL_RE.sub("", stripped)
        stripped = re.sub(r"\b(?:and|or|with|using|in|a|an|the|my|of|on|for)\b|[,&:/.\-]+", " ", stripped, flags=re.IGNORECASE)
        leftover_words = [w for w in stripped.split() if len(w) > 1]
        is_pure_color_list = len(cand_items) >= 2 and len(leftover_words) <= 1
        # If >= 2 colors appear and >= 1 has an explicit paper finish word inside a comma/and list
        comma_and_finish_list = False
        if len(cand_items) >= 2 and has_finish_mod:
            # Ensure color+finish terms appear adjacent in a list (no huge prose gap between finishes/colors)
            comma_parts = [p.strip() for p in re.sub(r"\band\b|&", ",", text, flags=re.IGNORECASE).split(",") if p.strip()]
            color_parts = [p for p in comma_parts if _COLOR_TERM_RE.search(p) or re.search(r"\bvellum\b", p, re.IGNORECASE)]
            if len(color_parts) >= 2 and any(_FINISH_TOKEN_RE.search(p) for p in color_parts):
                comma_and_finish_list = True
        if is_pure_color_list or comma_and_finish_list:
            parsed_items = cand_items
            has_explicit_lock = True

    seen_colors: set[str] = set()
    colors: List[str] = []
    finishes: Dict[str, str] = {}
    matched_tokens: List[Dict[str, str]] = []
    for it in parsed_items:
        hx = it["hex"]
        fin = it["finish"]
        matched_tokens.append(it)
        if hx not in seen_colors:
            seen_colors.add(hx)
            colors.append(hx)
            finishes[hx] = fin
        elif finishes.get(hx, "matte") == "matte" and fin != "matte":
            finishes[hx] = fin

    locked = bool(has_explicit_lock and len(colors) >= 2)
    return {
        "custom_palette": list(colors) if len(colors) >= 2 else None,
        "colors": colors,
        "palette_locked": locked,
        "palette_finishes": finishes if finishes else None,
        "matched_tokens": matched_tokens,
    }

SIZE_PRESETS_MM: Dict[str, Tuple[float, float]] = {
    "5x7": (127.0, 177.8),
    "6in": (152.4, 152.4),
    "8x8": (203.2, 203.2),
    "4in": (101.6, 101.6),
}

REQUIRED_BUNDLE_FILES: Tuple[str, ...] = (
    "cricut_joy_xtra.svg",
    "assembly_blueprint.png",
    "preview_25d.png",
    "3d_explorer.html",
    "CRICUT_INSTRUCTIONS.txt",
)

ALLOWED_ARTIFACT_FILES: Tuple[str, ...] = REQUIRED_BUNDLE_FILES + (
    "bundle.zip",
    "manifest.json",
    "source.png",
    "adapted.png",
    "adaptation_plan.json",
    "orchestration_trace.json",
    "layer_contact_sheet.png",
    "depth_map_viz.png",
    "perceptual_audit.json",
    "region_callout.png",
    "region_annotations.json",
    "test_cut_coupon.svg",
    "registration_jig.svg",
    "tsuri_heatmap.json",
)

PERSISTED_PROJECT_FILES: Tuple[str, ...] = REQUIRED_BUNDLE_FILES + (
    "bundle.zip",
    "state_masks.npz",
    "state_meta.json",
    "manifest.json",
    "adapted.png",
    "adaptation_plan.json",
    "orchestration_trace.json",
    "layer_contact_sheet.png",
    "depth_map_viz.png",
    "perceptual_audit.json",
    "region_callout.png",
    "region_annotations.json",
    "test_cut_coupon.svg",
    "registration_jig.svg",
    "tsuri_heatmap.json",
)

MAX_REGION_ANNOTATIONS = 8


def describe_region_bbox_1000(bbox_1000: Tuple[int, int, int, int] | List[int]) -> str:
    """Return a human-readable spatial label (e.g., 'Upper-Center') for a [ymin, xmin, ymax, xmax] 0..1000 box."""
    y0, x0, y1, x1 = int(bbox_1000[0]), int(bbox_1000[1]), int(bbox_1000[2]), int(bbox_1000[3])
    cy = 0.5 * (y0 + y1)
    cx = 0.5 * (x0 + x1)
    v_part = "Upper" if cy < 360.0 else ("Lower" if cy > 640.0 else "Middle")
    h_part = "Left" if cx < 360.0 else ("Right" if cx > 640.0 else "Center")
    if v_part == "Middle" and h_part == "Center":
        return "Center"
    return f"{v_part}-{h_part}"


def normalize_region_annotations(
    raw: Any,
    *,
    default_target_artifact: str = "source_img",
) -> List[Dict[str, Any]]:
    """Validate and normalize up to MAX_REGION_ANNOTATIONS spatial highlight + comment dicts (pure stdlib)."""
    if not isinstance(raw, (list, tuple)):
        return []
    fallback_art = (
        default_target_artifact
        if default_target_artifact in ("source_img", "adapted_img", "preview_25d")
        else "source_img"
    )
    out: List[Dict[str, Any]] = []
    for item in raw:
        if len(out) >= MAX_REGION_ANNOTATIONS:
            break
        if not isinstance(item, dict):
            continue
        bbox_raw = item.get("bbox_1000")
        if not isinstance(bbox_raw, (list, tuple)) or len(bbox_raw) != 4:
            continue
        vals: List[int] = []
        valid_bbox = True
        for v in bbox_raw:
            if isinstance(v, bool):
                valid_bbox = False
                break
            try:
                fv = float(v)
                if not math.isfinite(fv):
                    valid_bbox = False
                    break
                vals.append(int(round(fv)))
            except (TypeError, ValueError, OverflowError):
                valid_bbox = False
                break
        if not valid_bbox:
            continue
        y0 = max(0, min(985, min(vals[0], vals[2])))
        y1 = max(y0 + 15, min(1000, max(vals[0], vals[2])))
        x0 = max(0, min(985, min(vals[1], vals[3])))
        x1 = max(x0 + 15, min(1000, max(vals[1], vals[3])))
        bbox = [y0, x0, y1, x1]
        comment = re.sub(r"\s+", " ", str(item.get("comment") or "")).strip()[:400]
        raw_label = re.sub(r"\s+", " ", str(item.get("label") or "")).strip()[:48]
        label = raw_label or describe_region_bbox_1000(bbox)
        target_art = str(item.get("target_artifact") or fallback_art).strip()
        if target_art not in ("source_img", "adapted_img", "preview_25d"):
            target_art = fallback_art
        pin_id = len(out) + 1
        out.append({
            "id": pin_id,
            "bbox_1000": bbox,
            "label": label,
            "comment": comment,
            "target_artifact": target_art,
        })
    return out


def format_region_annotations_prompt(raw: Any) -> str:
    """Format validated spatial region highlights into Gemini / Nano Banana native [ymin, xmin, ymax, xmax] instructions."""
    pins = normalize_region_annotations(raw)
    commented = [p for p in pins if p.get("comment")]
    if not commented:
        return ""
    lines = [
        "LOCALIZED SPATIAL REGION EDITS (Gemini/Nano Banana 0..1000 [ymin, xmin, ymax, xmax] coordinates):"
    ]
    for p in commented:
        y0, x0, y1, x1 = p["bbox_1000"]
        lines.append(
            f"  - Region #{p['id']} ({p['label']}, bbox_1000=[{y0}, {x0}, {y1}, {x1}]): {p['comment']}"
        )
    lines.append(
        "Apply ONLY the requested changes inside each numbered highlighted region while preserving all unhighlighted areas, "
        "flat matte unshaded cardstock silhouettes, and overall composition intact. Emit ZERO callout boxes, borders, or numbers."
    )
    return "\n".join(lines)


class SampleNotFoundError(LookupError):
    """Raised when a requested starter sample is not in the catalog."""


class ProjectNotFoundError(LookupError):
    """Raised when a requested project or editable state does not exist."""


class UpstreamProviderError(RuntimeError):
    """Raised when an external image provider (e.g., Gemini API) fails."""


class GenerationCancelledError(RuntimeError):
    """Raised when an in-flight generation or edit job is cancelled by client disconnect."""


class SevereQualityDefectError(RuntimeError):
    """Raised when a bundle fails hard hero-object, typography, or VLM recognition severe-defect gates."""

    def __init__(
        self,
        message: str = "Severe quality defect detected.",
        severe_defects: Optional[List[Any]] = None,
        qa: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.severe_defects: List[Dict[str, Any]] = [
            d.to_dict() if hasattr(d, "to_dict") else (dict(d) if isinstance(d, dict) else {"message": str(d)})
            for d in (severe_defects or [])
        ]
        self.qa: Dict[str, Any] = dict(qa) if isinstance(qa, dict) else {}


def banner_layer_overhead(mode: str, custom_text: Optional[str]) -> int:
    """Number of welded greeting-plaque / text banner layers (+1 plaque backing +1 cut letters)."""
    if mode in ("diecut_cake_topper", "diecut_ornament", "shadowbox_framed") and bool((custom_text or "").strip()):
        return 2
    return 0


def frame_layer_overhead(
    mode: str,
    frame_shape: Optional[str],
    custom_text: Optional[str],
    *,
    include_framed_banner: bool = False,
) -> int:
    """Single source of truth for MatFrame or banner layers appended on top of interior layers.

    For framed ``shadowbox_framed`` builds with non-empty ``custom_text``, pass
    ``include_framed_banner=True`` (or call ``total_layer_overhead``) when computing the interior
    artwork layer budget so the 2 cut-only greeting-plaque layers stay strictly within ``max_layers``,
    while callers querying ``frame_tail`` / ``n_bevel`` continue to receive the exact MatFrame count.
    """
    has_fr = mode in ("shadowbox_framed", "photo_shadowbox", "led_lightbox") and bool(frame_shape) and frame_shape != "none"
    if has_fr:
        if mode == "led_lightbox":
            return 1
        mat_layers = 2 if mode == "photo_shadowbox" else 3
        if include_framed_banner and mode == "shadowbox_framed" and bool((custom_text or "").strip()):
            return mat_layers + 2
        return mat_layers
    return banner_layer_overhead(mode, custom_text)


def total_layer_overhead(mode: str, frame_shape: Optional[str], custom_text: Optional[str]) -> int:
    """Total structural MatFrame + welded greeting-plaque layers reserved within ``max_layers``."""
    return frame_layer_overhead(mode, frame_shape, custom_text, include_framed_banner=True)


@dataclass(frozen=True)
class GeminiSourcePayload:
    """Typed payload for Gemini API source-image acquisition with redacted repr for api_key."""

    prompt: str
    api_key: str = field(repr=False)
    w_mm: Optional[float] = None
    h_mm: Optional[float] = None
    aspect_ratio: Optional[str] = None


@dataclass
class AdaptationPlan:
    """Serializable Book-to-Movie Director plan produced by SceneAdapter before layer realization."""

    subject_essence: str = ""
    composition_strategy: str = ""
    adaptation_latitude: str = "balanced"
    allow_multipiece_applique: bool = False
    layer_roles: List[Dict[str, Any]] = field(default_factory=list)
    palette_hex: List[str] = field(default_factory=list)
    pen_accents: List[Dict[str, Any]] = field(default_factory=list)
    cut_simplifications: List[str] = field(default_factory=list)
    director_notes: str = ""
    aspect_ratio: str = "1:1"
    used_gemini: bool = False
    iterative_notes: str = ""
    raw_plan: Dict[str, Any] = field(default_factory=dict)
    object_assemblies: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AdaptationPlan":
        """Rehydrate from either a serialized AdaptationPlan dict or a raw Director plan dict."""
        if not isinstance(data, dict):
            return cls()
        raw = data.get("raw_plan") if isinstance(data.get("raw_plan"), dict) else dict(data)
        z_planes = data.get("layer_roles")
        if not isinstance(z_planes, list):
            z_planes = raw.get("z_planes") if isinstance(raw.get("z_planes"), list) else []
        palette_hex = data.get("palette_hex")
        if not isinstance(palette_hex, list):
            palette_hex = [
                str(p.get("swatch_hex", "")).upper()
                for p in z_planes
                if isinstance(p, dict) and p.get("swatch_hex")
            ]
        comp_moves = raw.get("composition_moves") if isinstance(raw.get("composition_moves"), list) else []
        strategy = str(
            data.get("composition_strategy")
            or raw.get("rationale")
            or ("; ".join(str(m) for m in comp_moves[:3]) if comp_moves else "")
        )
        cut_simps = data.get("cut_simplifications")
        if not isinstance(cut_simps, list):
            cut_simps = [str(m) for m in comp_moves]
        pen_accents = data.get("pen_accents")
        if not isinstance(pen_accents, list):
            pen_accents = raw.get("pen_accents") if isinstance(raw.get("pen_accents"), list) else []
        raw_oa = data.get("object_assemblies")
        if not isinstance(raw_oa, list):
            raw_oa = raw.get("object_assemblies") if isinstance(raw.get("object_assemblies"), list) else []
        norm_oa = normalize_object_assemblies(raw_oa)
        engine_used = str(raw.get("engine_used", ""))
        used_gemini = bool(
            data["used_gemini"]
            if "used_gemini" in data
            else (engine_used.startswith("gemini"))
        )
        lat = str(data.get("adaptation_latitude") or raw.get("adaptation_latitude") or "balanced")
        if lat not in VALID_ADAPTATION_LATITUDES:
            lat = "balanced"
        return cls(
            subject_essence=str(data.get("subject_essence") or raw.get("story_essence") or ""),
            composition_strategy=strategy,
            adaptation_latitude=lat,
            allow_multipiece_applique=bool(
                data.get("allow_multipiece_applique", raw.get("allow_multipiece_applique", False))
            ),
            layer_roles=[dict(p) for p in z_planes if isinstance(p, dict)],
            palette_hex=[str(h).upper() for h in palette_hex if isinstance(h, str) and h.strip()],
            pen_accents=[dict(p) for p in pen_accents if isinstance(p, dict)],
            cut_simplifications=[str(s) for s in cut_simps if str(s).strip()],
            director_notes=str(data.get("director_notes") or raw.get("director_notes") or ""),
            aspect_ratio=str(data.get("aspect_ratio") or raw.get("aspect_ratio") or "1:1"),
            used_gemini=used_gemini,
            iterative_notes=str(data.get("iterative_notes") or ""),
            raw_plan=dict(raw),
            object_assemblies=norm_oa,
        )


@dataclass
class OrchestrationRoundSummary:
    """Single round summary recorded by the LLM + deterministic physics orchestration loop."""

    round_idx: int = 0
    phase: str = ""
    personas_consulted: List[str] = field(default_factory=list)
    decisions: List[str] = field(default_factory=list)
    critic_score: float = 0.0
    critic_passed: bool = False
    physics_warnings: List[str] = field(default_factory=list)
    actions_taken: List[str] = field(default_factory=list)
    elapsed_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any) -> "OrchestrationRoundSummary":
        if not isinstance(data, dict):
            return cls()
        return cls(
            round_idx=int(data.get("round_idx", 0)),
            phase=str(data.get("phase") or ""),
            personas_consulted=[str(x) for x in (data.get("personas_consulted") or [])],
            decisions=[str(x) for x in (data.get("decisions") or [])],
            critic_score=float(data.get("critic_score", 0.0)),
            critic_passed=bool(data.get("critic_passed", False)),
            physics_warnings=[str(x) for x in (data.get("physics_warnings") or [])],
            actions_taken=[str(x) for x in (data.get("actions_taken") or [])],
            elapsed_ms=float(data.get("elapsed_ms", 0.0)),
            metadata=dict(data.get("metadata") or {}) if isinstance(data.get("metadata"), dict) else {},
        )


@dataclass
class OrchestrationTrace:
    """Full orchestration trace persisted alongside a generated/adapted shadowbox bundle."""

    project_id: str = ""
    swarm_personas: int = 3
    medium_autonomy: bool = True
    max_rounds: int = 4
    rounds: List[OrchestrationRoundSummary] = field(default_factory=list)
    final_status: str = "pending"
    final_score: float = 0.0
    autonomy_applied: List[str] = field(default_factory=list)
    notes: str = ""
    perceptual_audit: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "project_id": self.project_id,
            "swarm_personas": self.swarm_personas,
            "medium_autonomy": self.medium_autonomy,
            "max_rounds": self.max_rounds,
            "rounds": [r.to_dict() for r in self.rounds],
            "final_status": self.final_status,
            "final_score": self.final_score,
            "autonomy_applied": list(self.autonomy_applied),
            "notes": self.notes,
            "perceptual_audit": dict(self.perceptual_audit) if isinstance(self.perceptual_audit, dict) else None,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "OrchestrationTrace":
        if not isinstance(data, dict):
            return cls()
        raw_rounds = data.get("rounds") if isinstance(data.get("rounds"), list) else []
        raw_pa = data.get("perceptual_audit")
        return cls(
            project_id=str(data.get("project_id") or ""),
            swarm_personas=max(1, min(4, int(data.get("swarm_personas", 3)))),
            medium_autonomy=bool(data.get("medium_autonomy", True)),
            max_rounds=max(1, min(4, int(data.get("max_rounds", 4)))),
            rounds=[OrchestrationRoundSummary.from_dict(r) for r in raw_rounds],
            final_status=str(data.get("final_status") or "pending"),
            final_score=float(data.get("final_score", 0.0)),
            autonomy_applied=[str(x) for x in (data.get("autonomy_applied") or [])],
            notes=str(data.get("notes") or ""),
            perceptual_audit=dict(raw_pa) if isinstance(raw_pa, dict) else None,
        )


def _coerce_spec_float(value: Any, field_name: str, default: float) -> float:
    """Coerce an optional JSON scalar to a finite float or raise ValueError (never TypeError)."""
    if value is None:
        raise ValueError(f"{field_name} must be a finite number, got None.")
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite number, got bool.")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name} must be a finite number, got {value!r}.") from exc
    if not math.isfinite(out):
        raise ValueError(f"{field_name} must be a finite number, got {value!r}.")
    return out


def _coerce_spec_int(value: Any, field_name: str, default: int) -> int:
    """Coerce an optional JSON scalar to an integer or raise ValueError (never TypeError/OverflowError)."""
    if value is None:
        raise ValueError(f"{field_name} must be an integer, got None.")
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer, got bool.")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{field_name} must be an integer, got {value!r}.")
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name} must be an integer, got {value!r}.") from exc


@dataclass
class CraftSpec:
    """User craft specification data contract (w_mm/h_mm are requested bounding box dimensions in mm).

    Convention for ``layer_color_overrides``:
        0-based ``layer_idx -> "#RRGGBB"`` mapping (matching ``swatches[i]["layer_idx"]``,
        ``masks[i]``, and back-to-front ``z_idx``). JSON string keys like ``"0"`` are
        normalized to integer keys by ``from_dict()`` and ``validate_and_normalize_spec()``.
    """

    prompt: str
    mode: str = "shadowbox_framed"
    w_mm: float = 127.0
    h_mm: float = 177.8
    frame_shape: Optional[str] = "arch"
    filigree_style: str = "none"
    pack_theme: str = "Custom_72_Swatch"
    max_layers: int = 10
    custom_text: Optional[str] = None
    converter_id: str = "semantic_adaptation"
    adaptation_latitude: str = "balanced"
    allow_multipiece_applique: bool = False
    enable_pen_accents: bool = False
    use_semantic_adaptation: bool = True
    custom_palette: Optional[List[str]] = None
    layer_color_overrides: Optional[Dict[int, str]] = None
    adaptation_notes: str = ""
    swarm_personas: int = 3
    medium_autonomy: bool = True
    max_orchestration_rounds: int = 4
    palette_locked: bool = False
    palette_finishes: Optional[Dict[str, str]] = None
    style_profile: str = "classic"
    zone_foam_mm: float = DEFAULT_ZONE_FOAM_MM
    font_style: str = "auto"
    lettering_mode: str = "stencil_cutout"
    ergonomic_preset: str = "standard"
    time_budget_min: Optional[int] = None
    heirloom_dedication: Optional[str] = None
    heirloom_keepsake_pocket: bool = False
    personal_inlay_motif: str = "none"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CraftSpec":
        """Safely construct a CraftSpec from persisted manifest/state JSON (backward-compatible with legacy projects)."""
        if not isinstance(data, dict):
            raise ValueError("CraftSpec payload must be a dict.")
        raw_text = data.get("custom_text")
        if raw_text is not None and not isinstance(raw_text, str):
            raise ValueError("custom_text must be a string or null.")
        raw_prompt = data.get("prompt", "")
        if raw_prompt is not None and not isinstance(raw_prompt, str):
            raise ValueError("prompt must be a string.")
        raw_tb = data.get("time_budget_min")
        norm_tb: Optional[int] = None
        if raw_tb is not None and raw_tb != "":
            if isinstance(raw_tb, bool):
                raise ValueError("time_budget_min cannot be a boolean.")
            try:
                norm_tb = int(raw_tb)
            except (TypeError, ValueError, OverflowError):
                norm_tb = None
        return cls(
            prompt=str(raw_prompt or ""),
            mode=str(data.get("mode", "shadowbox_framed") or "shadowbox_framed"),
            w_mm=_coerce_spec_float(data["w_mm"], "w_mm", 127.0) if "w_mm" in data else 127.0,
            h_mm=_coerce_spec_float(data["h_mm"], "h_mm", 177.8) if "h_mm" in data else 177.8,
            frame_shape=data.get("frame_shape", "arch"),
            filigree_style=str(data.get("filigree_style") or "none"),
            pack_theme=str(data.get("pack_theme") or "Custom_72_Swatch"),
            max_layers=_coerce_spec_int(data["max_layers"], "max_layers", 10) if "max_layers" in data else 10,
            custom_text=raw_text,
            converter_id=str(data.get("converter_id") or "v8_peel_hardened"),
            adaptation_latitude=str(data.get("adaptation_latitude") or "balanced").strip().lower(),
            allow_multipiece_applique=bool(data.get("allow_multipiece_applique", False)),
            enable_pen_accents=bool(data.get("enable_pen_accents", False)),
            use_semantic_adaptation=bool(data.get("use_semantic_adaptation", True)),
            custom_palette=normalize_custom_palette(data.get("custom_palette")),
            layer_color_overrides=normalize_layer_color_overrides(data.get("layer_color_overrides")),
            adaptation_notes=str(data.get("adaptation_notes") or ""),
            swarm_personas=_coerce_spec_int(data["swarm_personas"], "swarm_personas", 3) if "swarm_personas" in data else 3,
            medium_autonomy=bool(data.get("medium_autonomy", True)),
            max_orchestration_rounds=(
                _coerce_spec_int(data["max_orchestration_rounds"], "max_orchestration_rounds", 4)
                if "max_orchestration_rounds" in data
                else 4
            ),
            palette_locked=bool(data.get("palette_locked", False)),
            palette_finishes=normalize_palette_finishes(data.get("palette_finishes")),
            style_profile=str(data.get("style_profile") or "classic").strip().lower() or "classic",
            zone_foam_mm=(
                _coerce_spec_float(data["zone_foam_mm"], "zone_foam_mm", DEFAULT_ZONE_FOAM_MM)
                if data.get("zone_foam_mm") is not None
                else DEFAULT_ZONE_FOAM_MM
            ),
            font_style=str(data.get("font_style") or "auto").strip().lower() or "auto",
            lettering_mode=str(data.get("lettering_mode") or "stencil_cutout").strip().lower() or "stencil_cutout",
            ergonomic_preset=str(data.get("ergonomic_preset") or "standard").strip().lower() or "standard",
            time_budget_min=norm_tb,
            heirloom_dedication=data.get("heirloom_dedication"),
            heirloom_keepsake_pocket=bool(data.get("heirloom_keepsake_pocket", False)),
            personal_inlay_motif=str(data.get("personal_inlay_motif") or "none").strip().lower() or "none",
        )


def validate_and_normalize_spec(spec: CraftSpec) -> CraftSpec:
    """Single domain validator & normalizer for CraftSpec shared by HTTP transport and direct callers."""
    raw_prompt = spec.prompt if isinstance(spec.prompt, str) else ""
    if len(raw_prompt) > MAX_PROMPT_LEN:
        raise ValueError(f"Prompt must be <= {MAX_PROMPT_LEN} characters.")
    prompt = raw_prompt.strip()
    if not prompt:
        raise ValueError("Prompt cannot be empty.")
    if spec.mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode: {spec.mode!r}")
    if isinstance(spec.w_mm, bool) or isinstance(spec.h_mm, bool):
        raise ValueError("w_mm and h_mm must be finite positive numbers.")
    try:
        w_mm = float(spec.w_mm)
        h_mm = float(spec.h_mm)
    except (TypeError, ValueError) as exc:
        raise ValueError("w_mm and h_mm must be finite positive numbers.") from exc
    if not (math.isfinite(w_mm) and math.isfinite(h_mm)):
        raise ValueError("w_mm and h_mm must be finite positive numbers.")
    if not (25.0 <= w_mm <= JOY_XTRA_MAX_W_MM and 25.0 <= h_mm <= JOY_XTRA_MAX_H_MM):
        raise ValueError(
            f"Dimensions {w_mm:.1f}x{h_mm:.1f} mm must fit within Joy Xtra bounds "
            f"(25.0..{JOY_XTRA_MAX_W_MM:.2f} x 25.0..{JOY_XTRA_MAX_H_MM:.2f} mm)."
        )
    raw_frame = spec.frame_shape if spec.frame_shape is not None else "none"
    if raw_frame not in (*VALID_FRAMES, ""):
        raise ValueError(f"Unsupported frame_shape: {spec.frame_shape!r}")
    raw_filigree = spec.filigree_style if spec.filigree_style is not None else "none"
    if raw_filigree not in (*VALID_FILIGREE, ""):
        raise ValueError(f"Unsupported filigree_style: {spec.filigree_style!r}")
    if spec.pack_theme not in VALID_PACKS:
        raise ValueError(f"Unsupported pack_theme: {spec.pack_theme!r}")
    if isinstance(spec.max_layers, bool) or not isinstance(spec.max_layers, int):
        raise ValueError(f"max_layers must be an integer between {MIN_LAYERS} and {MAX_LAYERS}.")
    if not (MIN_LAYERS <= spec.max_layers <= MAX_LAYERS):
        raise ValueError(f"max_layers must be between {MIN_LAYERS} and {MAX_LAYERS}.")
    if spec.custom_text is not None and not isinstance(spec.custom_text, str):
        raise ValueError("custom_text must be a string.")
    norm_text = (
        unicodedata.normalize("NFC", normalize_typographic_punctuation(spec.custom_text)).strip()
        if spec.custom_text
        else ""
    )
    clean_text = norm_text or None
    if clean_text is not None:
        if len(clean_text) > MAX_CUSTOM_TEXT_LEN:
            raise ValueError(f"custom_text must be <= {MAX_CUSTOM_TEXT_LEN} characters.")
        if not CUTTABLE_TEXT_RE.fullmatch(clean_text):
            raise ValueError("custom_text must use cuttable ASCII letters, numbers, and basic punctuation.")

    raw_lat = spec.adaptation_latitude if isinstance(spec.adaptation_latitude, str) else "balanced"
    norm_lat = raw_lat.strip().lower() or "balanced"
    if norm_lat not in VALID_ADAPTATION_LATITUDES:
        raise ValueError(
            f"Unsupported adaptation_latitude: {spec.adaptation_latitude!r} "
            f"(expected one of {VALID_ADAPTATION_LATITUDES})."
        )
    if not isinstance(spec.allow_multipiece_applique, bool):
        raise ValueError("allow_multipiece_applique must be a boolean.")
    if not isinstance(spec.enable_pen_accents, bool):
        raise ValueError("enable_pen_accents must be a boolean.")
    if not isinstance(spec.use_semantic_adaptation, bool):
        raise ValueError("use_semantic_adaptation must be a boolean.")
    norm_custom_palette = normalize_custom_palette(spec.custom_palette)
    norm_layer_overrides = normalize_layer_color_overrides(spec.layer_color_overrides)
    if not isinstance(spec.palette_locked, bool):
        raise ValueError("palette_locked must be a boolean.")
    if spec.palette_locked and not norm_custom_palette:
        raise ValueError("palette_locked=True requires custom_palette with at least 2 distinct '#RRGGBB' colors.")
    norm_palette_finishes = normalize_palette_finishes(spec.palette_finishes)
    if spec.adaptation_notes is not None and not isinstance(spec.adaptation_notes, str):
        raise ValueError("adaptation_notes must be a string.")
    norm_notes = (spec.adaptation_notes or "").strip()
    if len(norm_notes) > MAX_ADAPTATION_NOTES_LEN:
        raise ValueError(f"adaptation_notes must be <= {MAX_ADAPTATION_NOTES_LEN} characters.")
    if isinstance(spec.swarm_personas, bool) or not isinstance(spec.swarm_personas, int):
        raise ValueError("swarm_personas must be an integer between 1 and 4.")
    if not (1 <= spec.swarm_personas <= 4):
        raise ValueError("swarm_personas must be between 1 and 4.")
    if not isinstance(spec.medium_autonomy, bool):
        raise ValueError("medium_autonomy must be a boolean.")
    if isinstance(spec.max_orchestration_rounds, bool) or not isinstance(spec.max_orchestration_rounds, int):
        raise ValueError("max_orchestration_rounds must be an integer between 1 and 4.")
    if not (1 <= spec.max_orchestration_rounds <= 4):
        raise ValueError("max_orchestration_rounds must be between 1 and 4.")
    raw_style = spec.style_profile if isinstance(spec.style_profile, str) else "classic"
    norm_style = raw_style.strip().lower() or "classic"
    if norm_style not in VALID_STYLE_PROFILES:
        raise ValueError(f"Unsupported style_profile: {spec.style_profile!r} (expected one of {VALID_STYLE_PROFILES}).")
    if isinstance(spec.zone_foam_mm, bool):
        raise ValueError("zone_foam_mm must be a finite float between 0.25 and 2.50.")
    try:
        z_foam = float(spec.zone_foam_mm)
    except (TypeError, ValueError) as exc:
        raise ValueError("zone_foam_mm must be a finite float between 0.25 and 2.50.") from exc
    if not math.isfinite(z_foam) or not (0.25 <= z_foam <= 2.50):
        raise ValueError(f"zone_foam_mm ({z_foam}) must be between 0.25 and 2.50 mm.")
    raw_font = spec.font_style if isinstance(spec.font_style, str) else "auto"
    norm_font = raw_font.strip().lower() or "auto"
    if norm_font not in VALID_FONT_STYLES:
        raise ValueError(f"Unsupported font_style: {spec.font_style!r} (expected one of {VALID_FONT_STYLES}).")
    raw_let = spec.lettering_mode if isinstance(spec.lettering_mode, str) else "stencil_cutout"
    norm_let = raw_let.strip().lower() or "stencil_cutout"
    if norm_let not in VALID_LETTERING_MODES:
        raise ValueError(f"Unsupported lettering_mode: {spec.lettering_mode!r} (expected one of {VALID_LETTERING_MODES}).")
    if norm_let == "applique_letters" and not bool(spec.allow_multipiece_applique):
        raise ValueError("lettering_mode='applique_letters' requires allow_multipiece_applique=True.")

    raw_ergo = spec.ergonomic_preset if isinstance(spec.ergonomic_preset, str) else "standard"
    norm_ergo = raw_ergo.strip().lower() or "standard"
    if norm_ergo not in VALID_ERGONOMIC_PRESETS:
        raise ValueError(f"Unsupported ergonomic_preset: {spec.ergonomic_preset!r} (expected one of {VALID_ERGONOMIC_PRESETS}).")

    norm_tb: Optional[int] = None
    if spec.time_budget_min is not None:
        if isinstance(spec.time_budget_min, bool) or not isinstance(spec.time_budget_min, int):
            raise ValueError(f"time_budget_min must be one of {VALID_TIME_BUDGETS_MIN} or None.")
        if spec.time_budget_min not in VALID_TIME_BUDGETS_MIN:
            raise ValueError(f"Unsupported time_budget_min: {spec.time_budget_min!r} (expected one of {VALID_TIME_BUDGETS_MIN}).")
        norm_tb = int(spec.time_budget_min)

    if spec.heirloom_dedication is not None and not isinstance(spec.heirloom_dedication, str):
        raise ValueError("heirloom_dedication must be a string or None.")
    norm_ded_raw = (
        unicodedata.normalize("NFC", normalize_typographic_punctuation(spec.heirloom_dedication)).strip()
        if spec.heirloom_dedication
        else ""
    )
    clean_ded = norm_ded_raw or None
    if clean_ded is not None:
        if len(clean_ded) > MAX_HEIRLOOM_DEDICATION_LEN:
            raise ValueError(f"heirloom_dedication must be <= {MAX_HEIRLOOM_DEDICATION_LEN} characters.")
        if not CUTTABLE_TEXT_RE.fullmatch(clean_ded):
            raise ValueError("heirloom_dedication must use cuttable ASCII letters, numbers, and basic punctuation.")

    if not isinstance(spec.heirloom_keepsake_pocket, bool):
        raise ValueError("heirloom_keepsake_pocket must be a boolean.")

    raw_motif = spec.personal_inlay_motif if isinstance(spec.personal_inlay_motif, str) else "none"
    norm_motif = raw_motif.strip().lower() or "none"
    if norm_motif not in VALID_PERSONAL_INLAY_MOTIFS:
        raise ValueError(
            f"Unsupported personal_inlay_motif: {spec.personal_inlay_motif!r} "
            f"(expected one of {VALID_PERSONAL_INLAY_MOTIFS})."
        )

    eff_max_layers = int(spec.max_layers)
    if norm_ergo == "gentle_hands":
        eff_max_layers = min(eff_max_layers, GENTLE_HANDS_MAX_LAYERS)
    if norm_tb == 30:
        eff_max_layers = min(eff_max_layers, 7)
    elif norm_tb == 45:
        eff_max_layers = min(eff_max_layers, 9)
    elif norm_tb == 60:
        eff_max_layers = min(eff_max_layers, 11)
    eff_max_layers = max(MIN_LAYERS, eff_max_layers)

    is_diecut = spec.mode in ("diecut_cake_topper", "diecut_ornament")
    norm_frame = None if (is_diecut or raw_frame in ("", "none")) else raw_frame
    norm_filigree = (
        "none"
        if (is_diecut or spec.mode == "led_lightbox" or norm_frame is None)
        else (raw_filigree or "none")
    )
    norm_pack = "Custom_72_Swatch" if spec.mode == "led_lightbox" else spec.pack_theme
    return replace(
        spec,
        prompt=prompt,
        w_mm=w_mm,
        h_mm=h_mm,
        frame_shape=norm_frame,
        filigree_style=norm_filigree,
        pack_theme=norm_pack,
        max_layers=eff_max_layers,
        custom_text=clean_text,
        adaptation_latitude=norm_lat,
        allow_multipiece_applique=bool(spec.allow_multipiece_applique),
        enable_pen_accents=bool(spec.enable_pen_accents),
        use_semantic_adaptation=bool(spec.use_semantic_adaptation),
        custom_palette=norm_custom_palette,
        layer_color_overrides=norm_layer_overrides,
        adaptation_notes=norm_notes,
        swarm_personas=int(spec.swarm_personas),
        medium_autonomy=bool(spec.medium_autonomy),
        max_orchestration_rounds=int(spec.max_orchestration_rounds),
        palette_locked=bool(spec.palette_locked),
        palette_finishes=norm_palette_finishes,
        style_profile=norm_style,
        zone_foam_mm=round(z_foam, 3),
        font_style=norm_font,
        lettering_mode=norm_let,
        ergonomic_preset=norm_ergo,
        time_budget_min=norm_tb,
        heirloom_dedication=clean_ded,
        heirloom_keepsake_pocket=bool(spec.heirloom_keepsake_pocket),
        personal_inlay_motif=norm_motif,
    )


@dataclass(frozen=True)
class ToolpathOp:
    """Single Joy Xtra virtual machine instruction in exact millimeter coordinates."""

    opcode: str
    layer_id: str
    subpath_idx: int
    coords_mm: Tuple[float, ...] = ()
    meta: Tuple[Tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class VirtualCutFinding:
    """Single deterministic pass/warn/fail physical defect emitted by VirtualCricutVM."""

    code: str            # e.g. "VM_SWIVEL_ACUTE_FAIL", "VM_CUT_ORDER_COMPOUND_OUTER_FIRST"
    severity: str        # "ERROR" | "WARN" | "INFO"
    check_group: str     # "1_wasm_parity" | "2_blade_kinematics" | "3_sheet_physics" | "4_design_space_contract"
    layer_id: str
    x_mm: Optional[float] = None
    y_mm: Optional[float] = None
    measured: Optional[float] = None
    threshold: Optional[float] = None
    message: str = ""


@dataclass
class VirtualCutReport:
    """Complete serializable Virtual Cricut Machine simulation scorecard and telemetry."""

    svg_path: str
    passed: bool
    error_count: int = 0
    warn_count: int = 0
    info_count: int = 0
    checks: Dict[str, bool] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    findings: List[VirtualCutFinding] = field(default_factory=list)
    bytecode_op_count: int = 0
    elapsed_ms: float = 0.0
    trust_score: float = 100.0
    machine_stats: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SevereDefect:
    """Single hard-fail severe physical or perceptual defect blocking Ready-to-Cut certification."""

    code: str
    category: str        # "hero_object" | "typography" | "vlm_recognition"
    target: str
    message: str
    severity: str = "SEVERE"
    layer_idx: Optional[int] = None
    measured: Optional[float] = None
    threshold: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BundleResult:
    """Certified Cricut Joy Xtra craft bundle returned by generation and edit endpoints."""

    project_id: str
    version: int
    spec: Dict[str, Any]
    edit_history: List[str] = field(default_factory=list)
    layers: int = 0
    mats: int = 0
    pen_layers: int = 0
    svg_kb: float = 0.0
    est_cut_min: float = 0.0
    est_cost_usd: float = 0.0
    qa_score: str = "0/10"
    qa_overall: str = "FAIL"
    qa_checks: Dict[str, bool] = field(default_factory=dict)
    wasm_pass: bool = False
    swatches: List[Dict[str, Any]] = field(default_factory=list)
    files: Dict[str, str] = field(default_factory=dict)
    compiled_w_mm: Optional[float] = None
    compiled_h_mm: Optional[float] = None
    adapted_img: Optional[str] = None
    adaptation_plan: Optional[Dict[str, Any]] = None
    multipiece_layers: List[Dict[str, Any]] = field(default_factory=list)
    perceptual_audit: Optional[Dict[str, Any]] = None
    severe_defects: List[Dict[str, Any]] = field(default_factory=list)
    ready_to_cut: bool = False
    maker_suite: Optional[Dict[str, Any]] = None
    region_annotations: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BundleResult":
        """Rehydrate a BundleResult from persisted manifest JSON (backward-compatible with legacy manifests)."""
        if not isinstance(data, dict):
            raise ValueError("BundleResult payload must be a dict.")
        raw_defects = data.get("severe_defects")
        norm_defects = [
            d.to_dict() if hasattr(d, "to_dict") else dict(d)
            for d in (raw_defects or [])
            if hasattr(d, "to_dict") or isinstance(d, dict)
        ]
        return cls(
            project_id=str(data.get("project_id", "")),
            version=int(data.get("version", 1)),
            spec=dict(data.get("spec") or {}) if isinstance(data.get("spec"), dict) else {},
            edit_history=[str(x) for x in (data.get("edit_history") or [])],
            layers=int(data.get("layers", 0)),
            mats=int(data.get("mats", 0)),
            pen_layers=int(data.get("pen_layers", 0)),
            svg_kb=float(data.get("svg_kb", 0.0)),
            est_cut_min=float(data.get("est_cut_min", 0.0)),
            est_cost_usd=float(data.get("est_cost_usd", 0.0)),
            qa_score=str(data.get("qa_score", "0/10")),
            qa_overall=str(data.get("qa_overall", "FAIL")),
            qa_checks={str(k): bool(v) for k, v in (data.get("qa_checks") or {}).items()}
            if isinstance(data.get("qa_checks"), dict)
            else {},
            wasm_pass=bool(data.get("wasm_pass", False)),
            swatches=[dict(s) for s in (data.get("swatches") or []) if isinstance(s, dict)],
            files={str(k): str(v) for k, v in (data.get("files") or {}).items()}
            if isinstance(data.get("files"), dict)
            else {},
            compiled_w_mm=float(data["compiled_w_mm"]) if data.get("compiled_w_mm") is not None else None,
            compiled_h_mm=float(data["compiled_h_mm"]) if data.get("compiled_h_mm") is not None else None,
            adapted_img=str(data["adapted_img"]) if data.get("adapted_img") is not None else None,
            adaptation_plan=dict(data["adaptation_plan"]) if isinstance(data.get("adaptation_plan"), dict) else None,
            multipiece_layers=[dict(m) for m in (data.get("multipiece_layers") or []) if isinstance(m, dict)],
            perceptual_audit=dict(data["perceptual_audit"]) if isinstance(data.get("perceptual_audit"), dict) else None,
            severe_defects=norm_defects,
            ready_to_cut=bool(data.get("ready_to_cut", False)),
            maker_suite=dict(data["maker_suite"]) if isinstance(data.get("maker_suite"), dict) else None,
            region_annotations=[dict(r) for r in (data.get("region_annotations") or []) if isinstance(r, dict)],
        )


def clamp_diecut_bounds(
    w_px: int,
    h_px: int,
    ppm: float,
    pen_draw_paths: Optional[List[Dict[str, Any]]] = None,
    max_w_mm: Optional[float] = None,
    max_h_mm: Optional[float] = None,
) -> Tuple[float, List[Dict[str, Any]]]:
    """Clamp die-cut ppm and rescale mm-space pen polylines to fit Joy Xtra and requested bounds."""
    ppm_in = float(ppm)
    pens_in = list(pen_draw_paths or [])
    if ppm_in <= 0.0 or int(w_px) <= 0 or int(h_px) <= 0:
        return ppm_in, pens_in
    eff_w = (
        min(float(max_w_mm), JOY_XTRA_MAX_W_MM)
        if (max_w_mm is not None and math.isfinite(float(max_w_mm)) and float(max_w_mm) > 0.0)
        else float(JOY_XTRA_MAX_W_MM)
    )
    eff_h = (
        min(float(max_h_mm), JOY_XTRA_MAX_H_MM)
        if (max_h_mm is not None and math.isfinite(float(max_h_mm)) and float(max_h_mm) > 0.0)
        else float(JOY_XTRA_MAX_H_MM)
    )
    new_ppm = ppm_in
    for px, cap in ((int(w_px), eff_w), (int(h_px), eff_h)):
        mm = float(px) / new_ppm
        if mm > cap or round(mm, 3) > cap or round(mm, 2) > cap:
            cand = max(new_ppm, float(px) / cap)
            if float(px) / cand > cap:
                cand = math.nextafter(cand, math.inf)
            mm_c = float(px) / cand
            if round(mm_c, 3) > cap or round(mm_c, 2) > cap:
                cand = max(cand, float(px) / max(cap - 0.0049, 1e-6))
                if float(px) / cand > cap:
                    cand = math.nextafter(cand, math.inf)
                mm_c = float(px) / cand
                if round(mm_c, 3) > cap or round(mm_c, 2) > cap:
                    safe_cap = max(math.floor(cap * 100.0) / 100.0 + 0.0049, 1e-6)
                    if safe_cap > cap:
                        safe_cap = max(cap - 0.0051, 1e-6)
                    cand = max(cand, float(px) / safe_cap)
                    if float(px) / cand > cap:
                        cand = math.nextafter(cand, math.inf)
            new_ppm = cand
    if new_ppm <= ppm_in or not pens_in:
        return new_ppm, pens_in
    scale = ppm_in / new_ppm
    out_pens: List[Dict[str, Any]] = []
    for p in pens_in:
        pc = dict(p)
        if "polylines_mm" in pc and pc["polylines_mm"] is not None:
            pc["polylines_mm"] = [
                [(float(mx) * scale, float(my) * scale) for mx, my in poly]
                for poly in pc["polylines_mm"]
            ]
        out_pens.append(pc)
    return new_ppm, out_pens


class ConverterBackend(ABC):
    """Pluggable image-to-cardstock stack converter shared by studio and Track 2 tournaments."""

    id: str = "base"
    label: str = "Base Converter"
    description: str = "Base converter"
    supports_interior_relief: bool = False

    @abstractmethod
    def decompose(
        self,
        img_rgb: Any,
        mode: str,
        w_mm: float,
        h_mm: float,
        target_interior_layers: int,
        pad_mm: float = 5.0,
        ppm: float = 5.0,
    ) -> Dict[str, Any]:
        """Decompose RGB image into pure interior cardstock masks, colors, and text boxes."""
        raise NotImplementedError

    def finish_diecut_halo(
        self,
        masks: list[Any],
        colors: list[str],
        bondings: list[str],
        pen_draw_paths: list[dict[str, Any]],
        ppm: float,
        max_w_mm: Optional[float] = None,
        max_h_mm: Optional[float] = None,
    ) -> tuple[list[Any], list[str], list[str], list[dict[str, Any]], float, int, int]:
        """Apply optional die-cut halo finishing and clamp output dimensions and pen paths to Joy Xtra and requested bounds."""
        shape = getattr(masks[0], "shape", None) if masks else None
        h, w = (int(shape[0]), int(shape[1])) if (shape is not None and len(shape) >= 2) else (0, 0)
        new_ppm, out_pens = clamp_diecut_bounds(w, h, ppm, pen_draw_paths, max_w_mm=max_w_mm, max_h_mm=max_h_mm)
        return masks, colors, bondings, out_pens, new_ppm, 0, 0
