"""Own prompt optimization, edit parsing, and source image acquisition in isolation from geometry or export."""
from __future__ import annotations

import base64
import io
import math
import re
import struct
import time
import zlib
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
import numpy as np
from PIL import Image, UnidentifiedImageError

from contracts import (
    CUTTABLE_TEXT_RE,
    CraftSpec,
    GeminiSourcePayload,
    JOY_XTRA_MAX_H_MM,
    JOY_XTRA_MAX_W_MM,
    MAX_CUSTOM_TEXT_LEN,
    MAX_LAYERS,
    MAX_PROMPT_LEN,
    MAX_UPLOAD_BYTES,
    MIN_IMAGE_DIM_PX,
    MIN_LAYERS,
    SIZE_PRESETS_MM,
    SampleNotFoundError,
    UpstreamProviderError,
    VALID_FONT_STYLES,
    VALID_LETTERING_MODES,
    VALID_MODES,
    VALID_STYLE_PROFILES,
    normalize_custom_palette,
    normalize_palette_finishes,
    normalize_typographic_punctuation,
    parse_limited_palette_and_finishes,
    pick_gemini_aspect_ratio,
    swatch_name_for_hex,
    validate_and_normalize_spec,
)

_MAX_IMAGE_PIXELS = 25_000_000
_JPEG_SOF_MARKERS = frozenset(
    {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
)
_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = (_ROOT / "samples").resolve()
GEMINI_IMAGE_MODELS: Tuple[str, ...] = (
    "gemini-nano-banana-3",
    "gemini-3.1-flash-image",
    "gemini-3-pro-image",
    "gemini-2.5-flash-image",
)
GEMINI_IMAGE_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-nano-banana-3:generateContent"
)
_API_KEY_RE = re.compile(r"^[\x21-\x7E]{8,256}$")

_PACK_KEYWORDS = {
    "coastal": "Coastal_Breeze",
    "breeze": "Coastal_Breeze",
    "autumn": "Autumn_Terracotta",
    "terracotta": "Autumn_Terracotta",
    "pastel": "Pastel_Nursery",
    "nursery": "Pastel_Nursery",
    "midnight": "Midnight_Gold",
    "gold": "Midnight_Gold",
}
_PACK_KEYWORD_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf"\b{re.escape(kw)}\b"), pname) for kw, pname in _PACK_KEYWORDS.items()
)

# Word-bounded keyword patterns prevent substring collisions ("led" in "detailed"/"sled",
# "arch" in "monarch", "lace" in "replace", "deco" in "decorative", "gold" in "golden").
_MODE_LED_RE = re.compile(r"\b(?:light\s*box|led|back[\s-]?lit|night\s*light)\b")
_MODE_CAKE_TOPPER_RE = re.compile(r"\b(?:cake\s*toppers?|toppers?)\b")
_MODE_ORNAMENT_RE = re.compile(r"\b(?:tree\s+ornaments?|ornaments?|hanging|baubles?)\b")
_MODE_PHOTO_RE = re.compile(
    r"\b(?:photo\s+shadow\s*box|my\s+photo|from\s+(?:a\s+)?photo|photographs?|dslr|portrait\s+photo)\b"
)
_TIER_EXPRESS_RE = re.compile(r"\b(?:express|fast|quick|6[\s-]layers?)\b")
_TIER_DELUXE_RE = re.compile(r"\b(?:deluxe|detailed|intricate|14[\s-]layers?)\b")

_CONTRAST_DISCARD_RE = re.compile(
    r"(?:\b(?:instead\s+of|rather\s+than)\b|(?:,\s*|\(\s*)\bnot\b)"
    r"[^,;.!?]*?(?=\b(?:and|but)\b|[,;.!?)]|$)"
)
_ADD_HOST_DISCARD_RE = re.compile(
    r"(\b(?:add|put|apply)\b(?:(?!\b(?:and|but)\b)[^,;.!?])*?)\s+"
    r"\b(?:to|on|onto)\s+(?:(?:the|my|this|a|an)\s+)?"
    r"(?:frameless(?:\s+(?:shadow\s*box|photo|design|piece|craft))?|plain\s+(?:frame|border))\b"
)
_REMOVE_PREFIX_RE = (
    r"(?:no|without|remove|drop|delete|strip|clear|take\s+off)"
    r"\s+(?:(?:the|a|an|my|this|current|existing)\s+)?"
)

_FRAME_NONE_RE = re.compile(
    r"\b(?:"
    r"frameless"
    rf"|{_REMOVE_PREFIX_RE}"
    r"(?:(?:arch(?:ed|way)?|oval|circle|circular|scallop(?:ed|s)?|outer|mat)\s+)*"
    r"(?:frame|border)"
    r")\b"
)
_FRAME_SCALLOPED_RE = re.compile(r"\bscallop(?:ed|s)?\b")
_FRAME_OVAL_RE = re.compile(r"\b(?:oval|circle|circular)\b")
_FRAME_ARCH_RE = re.compile(r"\barch(?:ed|way)?\b")
_FRAME_SHAPE_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (_FRAME_SCALLOPED_RE, "scalloped"),
    (_FRAME_OVAL_RE, "oval"),
    (_FRAME_ARCH_RE, "arch"),
)

_FILIGREE_NONE_RE = re.compile(
    r"\b(?:"
    r"plain\s+(?:frame|border)"
    rf"|{_REMOVE_PREFIX_RE}"
    r"(?:(?:botanical|floral|scrollwork|vines?|leaf|leaves|mandalas?|lotus|lacework|lace|art[\s-]deco|deco|sunbursts?|ornate|interior)\s+)*"
    r"filigree"
    rf"|{_REMOVE_PREFIX_RE}"
    r"(?:botanical|floral|scrollwork|vines?|leaf|leaves|mandalas?|lotus|lacework|lace|art[\s-]deco|deco|sunbursts?)"
    r"(?:\s+(?:filigree|border|pattern|motif|trim|accent|lacework|lace|scrollwork))?"
    r")\b"
)
_FILIGREE_BOTANICAL_RE = re.compile(r"\b(?:botanical|floral|scrollwork|vines?|leaf|leaves)\b")
_FILIGREE_MANDALA_RE = re.compile(r"\b(?:mandalas?|lotus|lace|lacework)\b")
_FILIGREE_ART_DECO_RE = re.compile(r"\b(?:art[\s-]deco|deco|sunbursts?)\b")
_FILIGREE_STYLE_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (_FILIGREE_BOTANICAL_RE, "botanical"),
    (_FILIGREE_MANDALA_RE, "mandala"),
    (_FILIGREE_ART_DECO_RE, "art_deco"),
)

_ORNAMENT_LOOP_RE = re.compile(r"\b(?:ornaments?|hanging\s+loop|hanging\s+hole|eyelets?)\b")

# Extended follow-up edit patterns (kept separate from parse_user_prompt so subject words like
# "golden retriever" or casual "shadowbox" never misfire during initial prompt parsing).
_EDIT_FRAME_NONE_RE = re.compile(
    r"\b(?:"
    r"frameless|borderless|full[\s-]?bleed|edge[\s-]?to[\s-]?edge"
    rf"|{_REMOVE_PREFIX_RE}"
    r"(?:(?:arch(?:ed|way)?|oval|circle|circular|round(?:ed)?|scallop(?:ed|s)?|outer|mat)\s+)*"
    r"(?:frame|border)"
    r")\b"
)
_EDIT_FRAME_SHAPE_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:scallop(?:ed|s)?|wavy\s+(?:frame|border))\b"), "scalloped"),
    (re.compile(r"\b(?:oval|circle|circular|ellip(?:se|tical)|round(?:ed)?\s+(?:frame|border))\b"), "oval"),
    (re.compile(r"\b(?:arch(?:ed|way)?|cathedral|dome\s+(?:frame|arch))\b"), "arch"),
)

_EDIT_FILIGREE_STYLE_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (_FILIGREE_BOTANICAL_RE, "botanical"),
    (_FILIGREE_MANDALA_RE, "mandala"),
    (re.compile(r"\b(?:art[\s-]deco|deco|sunbursts?|gatsby|chevron|geometric\s+(?:filigree|lace|border|pattern))\b"), "art_deco"),
    (re.compile(r"\b(?:add|with|include|enable)\s+(?:some\s+)?(?:ornate\s+)?filigree\b"), "botanical"),
)

_EDIT_PACK_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(?:"
            r"custom[\s_]?72(?:[\s_]?swatch)?|72[\s-]?swatch"
            r"|(?:default|original|natural|standard|full)\s+(?:colors?|palette|pack|swatches?)"
            r"|(?:reset|restore|remove|clear)\s+(?:(?:the|my|this|current)\s+)?(?:color\s+)?(?:pack|palette|recolor|theme)"
            r")\b"
        ),
        "Custom_72_Swatch",
    ),
    (
        re.compile(
            r"\b(?:"
            r"autumn|terracotta"
            r"|(?:warm(?:er)?|earthy|fall|rust)\s+(?:colors?|palette|tones?|theme|pack|accents?)"
            r"|(?:make\s+(?:it|colors?)\s+warm(?:er)?)"
            r")\b"
        ),
        "Autumn_Terracotta",
    ),
    (
        re.compile(
            r"\b(?:"
            r"coastal|breeze|nautical"
            r"|(?:cool(?:er)?|ocean|beach|sea|teal|blue)\s+(?:colors?|palette|tones?|theme|pack|accents?)"
            r"|(?:make\s+(?:it|colors?)\s+cool(?:er)?)"
            r")\b"
        ),
        "Coastal_Breeze",
    ),
    (
        re.compile(
            r"\b(?:"
            r"pastel|nursery"
            r"|(?:soft|baby|blush|muted|pink)\s+(?:colors?|palette|tones?|theme|pack|pastels?)"
            r")\b"
        ),
        "Pastel_Nursery",
    ),
    (
        re.compile(
            r"\b(?:"
            r"midnight|gold|golden|gilded"
            r"|(?:dark\s+(?:gold|luxury|palette|theme)|noir\s+(?:palette|theme|colors?)|royal\s+(?:navy|gold|palette))"
            r")\b"
        ),
        "Midnight_Gold",
    ),
)

_EDIT_CONVERTER_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:v8_peel_hardened|v8(?:\s+peel)?|peel[\s-]hardened|(?:default|standard)\s+converter)\b"), "v8_peel_hardened"),
    (re.compile(r"\b(?:chroma_focal_lock|chroma(?:\s+focal)?|focal\s+lock|theory\s+d)\b"), "chroma_focal_lock"),
    (re.compile(r"\b(?:ornate_interior|ornate\s+interior|interior\s+relief|theory\s+b)\b"), "ornate_interior"),
    (re.compile(r"\b(?:object_first_saliency|object[\s-]first|saliency|depth\s+lock|theory\s+c|subject\s+focus)\b"), "object_first_saliency"),
)
_EDIT_VIVID_RE = re.compile(
    r"\b(?:vivid|vibrant|more\s+vibrant|richer\s+colors?|higher\s+contrast|punchier|pop\s+(?:the\s+)?colors?|boost\s+colors?|saturated)\b"
)
_EDIT_MODE_SHADOWBOX_RE = re.compile(
    r"(?:"
    r"\b(?:(?:switch|change|convert|turn|make\s+it|mode)\s+(?:(?:to|into)\s+)?|(?:to|into)\s+)(?:(?:a|an)\s+)?(?:framed\s+)?shadow\s*box\b"
    r"|\bframed\s+shadow\s*box\b"
    r"|(?<!\bthe\s)(?<!\bmy\s)(?<!\bthis\s)\bshadow\s*box(?=\s*(?:\bmode\b|$|[,;.!?]))"
    r")"
)
_EDIT_ORNAMENT_REMOVE_RE = re.compile(
    rf"\b{_REMOVE_PREFIX_RE}(?:(?:hanging|ornament)\s+(?:loop|hole)|eyelets?)\b"
)
_EDIT_CLEAR_TEXT_RE = re.compile(
    rf"\b{_REMOVE_PREFIX_RE}(?:banner\s+)?(?:text|banner|lettering|sign|words?)\b"
)
_EDIT_UNQUOTED_TEXT_RE = re.compile(
    r"\b(?:"
    r"(?:change|set|update|replace|add|put)\s+(?:(?:the|my)\s+)?(?:banner\s+)?(?:text|banner|sign)\s+"
    r"(?:(?:to|with|saying|reading)\s+|:\s*)"
    r"|(?:add|set|put)\s+(?:banner\s+)?(?:text|banner)\s+(?!(?:to|with|on|onto|for|saying|reading|from)\b)"
    r"|(?:banner\s+)?text\s*:\s*"
    r")([A-Za-z0-9][A-Za-z0-9\s!?.&'\-]{0,60}?)"
    r"(?=\s*(?:,|;|\band\s+(?:switch|change|use|make|add|remove|simplify|set|reset|frame|filigree|pack|mode|size|converter"
    r"|warm|cool|vivid|vibrant|pastel|gold|golden|midnight|coastal|autumn|terracotta|original|default"
    r"|oval|arch|scalloped|frameless|botanical|mandala|art\s+deco"
    r"|fewer|less|more|express|deluxe|\d+\s*(?:layers?|l\b|x\d|in\b|inch))|\Z))",
    re.IGNORECASE,
)
_EDIT_QUOTED_TARGET_BEFORE_RE = re.compile(
    r"(?:\b(?:to|with|into|saying|reads|reading|with\s+text|text|banner|sign|titled|labeled|labelled)\s*[:=-]?\s*)$",
    re.IGNORECASE,
)
_EDIT_FEWER_LAYERS_RE = re.compile(
    r"\b(?:(?:fewer|less|reduce|cut\s+down)\s+layers?|simpler|simplify)\b"
)
_EDIT_MORE_LAYERS_RE = re.compile(
    r"\b(?:(?:more|add|extra|increase)\s+layers?|more\s+detail(?:ed)?|higher\s+detail|intricate)\b"
)


def _match_edit_pack_theme(pl: str) -> Optional[str]:
    """Match cardstock pack or warm/cool/gold/original palette phrases in follow-up edits."""
    cleaned = _CONTRAST_DISCARD_RE.sub(" ", pl.replace("_", " "))
    best_end = -1
    best_pack: Optional[str] = None
    for pat, pname in _EDIT_PACK_PATTERNS:
        for m in pat.finditer(cleaned):
            if m.end() >= best_end:
                best_end = m.end()
                best_pack = pname
    return best_pack


def _match_edit_converter(pl: str) -> Tuple[Optional[str], bool]:
    """Match an explicit converter engine switch or a vivid/high-contrast chroma boost request."""
    cleaned = _CONTRAST_DISCARD_RE.sub(" ", pl.replace("_", " "))
    best_end = -1
    best_conv: Optional[str] = None
    for pat, cid in _EDIT_CONVERTER_PATTERNS:
        for m in pat.finditer(cleaned):
            if m.end() >= best_end:
                best_end = m.end()
                best_conv = cid
    vivid_hit = bool(_EDIT_VIVID_RE.search(cleaned))
    if best_conv is None and vivid_hit:
        best_conv = "chroma_focal_lock"
    return best_conv, vivid_hit


def _parse_edit_size(pl: str) -> Tuple[Optional[str], Optional[float], Optional[float]]:
    """Parse an explicit physical size preset or inch dimensions from an edit prompt."""
    cleaned = _CONTRAST_DISCARD_RE.sub(" ", pl.replace("_", " "))
    m_in = re.search(r'(?<!\d)(\d{1,4}(?:\.\d{1,2})?)\s*[x×]\s*(\d{1,4}(?:\.\d{1,2})?)\s*(?:inch(?:es)?|in|")?', cleaned)
    if m_in:
        w_in = float(m_in.group(1))
        h_in = float(m_in.group(2))
        w_mm = round(w_in * 25.4, 1)
        h_mm = round(h_in * 25.4, 1)
        if not (25.0 <= w_mm <= JOY_XTRA_MAX_W_MM and 25.0 <= h_mm <= JOY_XTRA_MAX_H_MM):
            raise ValueError(
                f"Requested size {m_in.group(1)}x{m_in.group(2)} in ({w_mm:.1f}x{h_mm:.1f} mm) "
                f"exceeds Cricut Joy Xtra bounds ({JOY_XTRA_MAX_W_MM:.1f}x{JOY_XTRA_MAX_H_MM:.1f} mm)."
            )
        preset = None
        for pname, (pw, ph) in SIZE_PRESETS_MM.items():
            if abs(pw - w_mm) < 1.5 and abs(ph - h_mm) < 1.5:
                preset = pname
                w_mm, h_mm = pw, ph
                break
        return preset, w_mm, h_mm
    m_sq = re.search(r'(?<!\d)(\d{1,4}(?:\.\d{1,2})?)\s*[-\s]?(?:inch(?:es)?|in|")\b', cleaned)
    if m_sq:
        s_mm = round(float(m_sq.group(1)) * 25.4, 1)
        if not (25.0 <= s_mm <= JOY_XTRA_MAX_W_MM):
            raise ValueError(
                f"Requested size {m_sq.group(1)} in ({s_mm:.1f} mm) exceeds Cricut Joy Xtra max width ({JOY_XTRA_MAX_W_MM:.1f} mm)."
            )
        preset = None
        for pname, (pw, ph) in SIZE_PRESETS_MM.items():
            if abs(pw - s_mm) < 1.5 and abs(ph - s_mm) < 1.5:
                preset = pname
                s_mm = pw
                break
        return preset, s_mm, s_mm
    return None, None, None


def _match_pack_theme(pl: str) -> Optional[str]:
    """Match a curated cardstock pack keyword on whole-word boundaries."""
    norm = pl.replace("_", " ")
    for pat, pname in _PACK_KEYWORD_PATTERNS:
        if pat.search(norm):
            return pname
    return None


def _resolve_choice_in_text(
    pl: str,
    none_re: re.Pattern[str],
    positive_patterns: Tuple[Tuple[re.Pattern[str], str], ...],
) -> Optional[str]:
    """Resolve the intended target choice across removals, 'from X to Y' replacements, and 'Y instead of X' contrasts."""
    cleaned = _CONTRAST_DISCARD_RE.sub(" ", pl.replace("_", " "))
    cleaned = _ADD_HOST_DISCARD_RE.sub(r"\1", cleaned)
    none_spans: List[Tuple[int, int]] = [(m.start(), m.end()) for m in none_re.finditer(cleaned)]
    best_end = -1
    best_val: Optional[str] = None
    for _ns, ne in none_spans:
        if ne >= best_end:
            best_end = ne
            best_val = "none"
    for pat, val in positive_patterns:
        for m in pat.finditer(cleaned):
            ms, me = m.start(), m.end()
            # Ignore positive nouns contained inside an explicit removal phrase (e.g. 'remove the arch frame')
            if any(ns <= ms and me <= ne for ns, ne in none_spans):
                continue
            if me >= best_end:
                best_end = me
                best_val = val
    return best_val

_RAW_SAMPLE_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "ramen_shop",
        "title": "Cozy Ramen Shop",
        "prompt": "5x7 shadowbox with scalloped frame of a cozy ramen shop at night with RAMEN HOUSE sign",
        "mode": "shadowbox_framed",
        "size_preset": "5x7",
        "frame_shape": "scalloped",
        "filename": "ramen_shop.jpg",
    },
    {
        "id": "astronaut_rocket",
        "title": "Astronaut & Rocket",
        "prompt": "6in die-cut cake topper of a cute astronaut waving next to a retro rocket and stars",
        "mode": "diecut_cake_topper",
        "size_preset": "6in",
        "frame_shape": "none",
        "filename": "astronaut_rocket.jpg",
    },
    {
        "id": "wolf_moon_led",
        "title": "Howling Wolf LED Lightbox",
        "prompt": "8x8 backlit LED lightbox of a howling wolf on a rocky cliff under a crescent moon and pines",
        "mode": "led_lightbox",
        "size_preset": "8x8",
        "frame_shape": "arch",
        "filename": "wolf_moon_led.jpg",
    },
    {
        "id": "mountain_cabin",
        "title": "Autumn Mountain Cabin",
        "prompt": "5x7 shadowbox with arch frame of an autumn mountain cabin by a lake with pine trees",
        "mode": "shadowbox_framed",
        "size_preset": "5x7",
        "frame_shape": "arch",
        "filename": "mountain_cabin.jpg",
    },
    {
        "id": "golden_retriever",
        "title": "Golden Retriever Portrait",
        "prompt": "8x8 photo shadowbox with oval frame of a happy golden retriever in a sunlit meadow",
        "mode": "photo_shadowbox",
        "size_preset": "8x8",
        "frame_shape": "oval",
        "filename": "golden_retriever.jpg",
    },
    {
        "id": "hummingbird_ornament",
        "title": "Hummingbird Ornament",
        "prompt": "4in die-cut ornament of a hummingbird hovering by a hibiscus flower",
        "mode": "diecut_ornament",
        "size_preset": "4in",
        "frame_shape": "none",
        "filename": "hummingbird_ornament.jpg",
    },
]

def _is_confined_sample_file(filename: str) -> bool:
    """Return True iff SAMPLES_DIR/filename is a non-symlink regular file strictly inside SAMPLES_DIR."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename or filename.startswith(".") or "\x00" in filename:
        return False
    raw = SAMPLES_DIR / filename
    if raw.is_symlink() or not raw.is_file():
        return False
    resolved = raw.resolve()
    return resolved.parent == SAMPLES_DIR and resolved.name == filename and resolved.is_file()


SAMPLE_CATALOG: List[Dict[str, Any]] = [
    entry for entry in _RAW_SAMPLE_CATALOG if _is_confined_sample_file(entry["filename"])
]
ALLOWED_SAMPLE_FILENAMES = frozenset(entry["filename"] for entry in SAMPLE_CATALOG)

_MODE_GUIDANCE: Dict[str, str] = {
    "shadowbox_framed": (
        "full-bleed edge-to-edge flat matte gouache shapes extending to all four canvas edges, "
        "distinct foreground, midground, and background depth planes with bold closed silhouettes, "
        "ZERO outer white margin or frame"
    ),
    "diecut_cake_topper": (
        "centered standalone die-cut silhouette on a solid pure white (#FFFFFF) background, "
        "chunky connected shapes with zero floating detached pieces"
    ),
    "diecut_ornament": (
        "centered circular-friendly die-cut ornament illustration on a solid pure white (#FFFFFF) "
        "background, sturdy connected bold simplified graphic shapes with a clean top silhouette "
        "(>= 3.5 mm chunky cut panes/panels at compact ornament sizes, ZERO thin stained-glass "
        "lead grids, hairline twigs, or micro-dots)"
    ),
    "led_lightbox": (
        "gallery-grade backlit cardstock paper-cut lightbox composition with 6 to 7 flat, posterized, "
        "noise-free monochrome warm-ivory-to-amber-brown tonal bands obeying an IRONCLAD Backlit Sky-First "
        "Luminance Monotonicity Rule: even for night, winter, forest, or underwater scenes, the upper sky "
        "or upper water backdrop (L00/L01) MUST ALWAYS be the BRIGHTEST glowing diffuser plane (luminous "
        "moonlit ivory sky glow #FFF9EB or sunlit water glow — NEVER a dark black, charcoal, or heavy gray "
        "upper sky dome hanging above a brighter snow, sand, or horizon floor); progress tonal bands "
        "monotonically darker from distant rear upper glow (L00/L01 brightest cream/ivory) -> distant misty "
        "hills, pale moon rim, or gentle sunlit water current bands (L02 pale amber) -> midground rolling "
        "hills, grounded trees, or mid-reef canyon walls (L03-L04 warm tan) -> frontmost dark silhouette "
        "framing trees, ground ledge, coral foreground, and hero subject (L05-L06 deepest amber-brown "
        "#181818); place the primary focal subject at its own crisp dark silhouette step backed by a bright "
        "luminous halo with clean single-piece grounding (for swimming/gliding creatures such as sea turtles, "
        "use a clean, slim 3-4 mm organic reef, kelp, or branch touch at one flipper/tail edge — NEVER a "
        "bulky wide weld or floating gap — so 85%+ of its iconic silhouette pops unmistakably); keep ALL "
        "vertical framing elements (birch trunks, trees, coral arches, kelp) as solid uniform-dark "
        "silhouettes fully grounded down into the snow hill, forest floor, or reef base (ZERO floating "
        "trunks or sky-ceiling stalactites hanging mid-air and ZERO trunks touching the focal animal's "
        "snout, head, or ears); subtly fuse small fish schools or floating secondary motifs into gentle "
        "wavy backlit current bands, kelp fronds, or upper canopy arcs so upper space stays artistically "
        "rich and 100% cuttable"
    ),
    "photo_shadowbox": (
        "flat-plane simplified gouache portrait with clear subject-background separation, "
        "bold color-blocked regions, and zero fine fur/hair noise"
    ),
}


_DOUBLE_QUOTED_RE = re.compile(r'(?<!\d)"([^"]+)"')
_CURLY_DOUBLE_QUOTED_RE = re.compile(r"\u201c([^\u201d]+)\u201d")
_SINGLE_QUOTED_RE = re.compile(r"(?:^|(?<=[\s:=(\[,;]))'([^']+)'(?=$|[\s.,!?;:\)\]])")
_CURLY_SINGLE_QUOTED_RE = re.compile(r"(?:^|(?<=[\s:=(\[,;]))\u2018([^\u2019]+)\u2019(?=$|[\s.,!?;:\)\]])")
_BANNER_VERB_BEFORE_QUOTE_RE = re.compile(
    r"(?:\b(?:saying|reads|reading|with\s+text|text|banner|titled|labeled|labelled)\s*[:=-]?\s*)$",
    re.IGNORECASE,
)


def _extract_quoted_detail(text: str) -> Tuple[Optional[str], bool, str]:
    """Extract normalized quoted text, whether an explicit banner verb preceded it, and quote-stripped command text."""
    cmd = text or ""
    verb_cand: Optional[str] = None
    first_cand: Optional[str] = None
    # Strip double-quoted spans first so inner apostrophes (e.g., "Dad's 50th") stay intact.
    for pattern in (_DOUBLE_QUOTED_RE, _CURLY_DOUBLE_QUOTED_RE, _SINGLE_QUOTED_RE, _CURLY_SINGLE_QUOTED_RE):
        for m in pattern.finditer(cmd):
            cand = normalize_typographic_punctuation(m.group(1)).strip()
            if not cand:
                continue
            if first_cand is None:
                first_cand = cand
            if verb_cand is None and _BANNER_VERB_BEFORE_QUOTE_RE.search(cmd[:m.start()]):
                verb_cand = cand
        cmd = pattern.sub(" ", cmd)
    if verb_cand is not None:
        return verb_cand, True, cmd
    return first_cand, False, cmd


def _extract_quoted_and_strip(text: str) -> Tuple[Optional[str], str]:
    """Extract first normalized quoted text span and strip all quoted spans from command text."""
    extracted, _, cmd = _extract_quoted_detail(text)
    return extracted, cmd


def _extract_quoted_text(text: str) -> Optional[str]:
    """Extract paired double-quoted (preserving inner apostrophes) or standalone single-quoted text."""
    extracted, _ = _extract_quoted_and_strip(text)
    return extracted


_STYLE_PROFILE_CONTOUR_RE = re.compile(
    r"\b(?:contour[\s_-]?relief|stepped[\s_-]?contour|layered[\s_-]?contour|mandala[\s_-]?landscape|tonal[\s_-]?ramp)\b",
    re.IGNORECASE,
)
_FONT_STYLE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("classic_serif", re.compile(r"\b(?:classic[\s_-]?serif|victorian[\s_-]?serif|serif(?:\s+font)?)\b", re.IGNORECASE)),
    ("storybook_display", re.compile(r"\b(?:storybook[\s_-]?display|storybook(?:\s+font)?|fairytale[\s_-]?font)\b", re.IGNORECASE)),
    ("retro_rounded", re.compile(r"\b(?:retro[\s_-]?rounded|retro(?:\s+font)?|typewriter(?:\s+font)?)\b", re.IGNORECASE)),
    ("art_deco", re.compile(r"\b(?:art[\s_-]?deco(?:\s+font)?|geometric[\s_-]?deco)\b", re.IGNORECASE)),
    ("script_bold", re.compile(r"\b(?:script[\s_-]?bold|bold[\s_-]?script|brush[\s_-]?script|calligraph\w*|cursive)\b", re.IGNORECASE)),
    ("clean_sans", re.compile(r"\b(?:clean[\s_-]?sans|sans[\s_-]?serif|modern[\s_-]?sans)\b", re.IGNORECASE)),
)
_LETTERING_MODE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("applique_letters", re.compile(r"\b(?:applique[\s_-]?letters|loose[\s_-]?letters|separate[\s_-]?letters|individual[\s_-]?letters)\b", re.IGNORECASE)),
    ("stencil_cutout", re.compile(r"\b(?:stencil[\s_-]?cutout|single[\s_-]?piece[\s_-]?stencil|stencil[\s_-]?plaque)\b", re.IGNORECASE)),
)


def _match_style_profile_in_text(pl: str) -> Optional[str]:
    if _STYLE_PROFILE_CONTOUR_RE.search(pl):
        return "contour_relief"
    if re.search(r"\bclassic[\s_-]?profile\b", pl):
        return "classic"
    return None


def _match_font_style_in_text(pl: str) -> Optional[str]:
    for key, pat in _FONT_STYLE_PATTERNS:
        if pat.search(pl):
            return key
    return None


def _match_lettering_mode_in_text(pl: str) -> Optional[str]:
    for key, pat in _LETTERING_MODE_PATTERNS:
        if pat.search(pl):
            return key
    return None


def parse_user_prompt(
    prompt_text: str,
    has_uploaded_photo: bool = False,
    mode_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Compile natural-language craft prompt into a structured spec dictionary with ambiguity notes."""
    t0 = time.time()
    p = (prompt_text or "").strip()[:MAX_PROMPT_LEN]
    quoted_text, has_banner_verb, cmd_text = _extract_quoted_detail(p)
    pl = cmd_text.lower()
    ambiguities: List[str] = []

    if mode_override is not None and mode_override != "":
        if mode_override not in VALID_MODES:
            raise ValueError(f"Unsupported mode: {mode_override!r}")
        mode = mode_override
    elif _MODE_LED_RE.search(pl):
        mode = "led_lightbox"
    elif _MODE_CAKE_TOPPER_RE.search(pl):
        mode = "diecut_cake_topper"
    elif _MODE_ORNAMENT_RE.search(pl):
        mode = "diecut_ornament"
    elif has_uploaded_photo or _MODE_PHOTO_RE.search(pl):
        mode = "photo_shadowbox"
    else:
        mode = "shadowbox_framed"

    m_in = re.search(r'(?<!\d)(\d{1,4}(?:\.\d{1,2})?)\s*[x×]\s*(\d{1,4}(?:\.\d{1,2})?)\s*(?:inch|in|")?', pl)
    m_single_in = None if m_in else re.search(r'(?<!\d)(\d{1,4}(?:\.\d{1,2})?)\s*[-\s]?(?:inch|in|")', pl)
    parsed_size_ok = False
    if m_in:
        try:
            w_cand = round(float(m_in.group(1)) * 25.4, 1)
            h_cand = round(float(m_in.group(2)) * 25.4, 1)
            if math.isfinite(w_cand) and math.isfinite(h_cand) and 25.0 <= w_cand <= JOY_XTRA_MAX_W_MM and 25.0 <= h_cand <= JOY_XTRA_MAX_H_MM:
                w_mm, h_mm = w_cand, h_cand
                parsed_size_ok = True
        except (ValueError, OverflowError):
            parsed_size_ok = False
    elif m_single_in:
        try:
            s_cand = round(float(m_single_in.group(1)) * 25.4, 1)
            if math.isfinite(s_cand) and 25.0 <= s_cand <= JOY_XTRA_MAX_W_MM:
                w_mm, h_mm = s_cand, s_cand
                parsed_size_ok = True
        except (ValueError, OverflowError):
            parsed_size_ok = False
    if not parsed_size_ok:
        ambiguities.append("Physical size unspecified or out of Joy Xtra range; defaulting to mode standard.")
        if mode == "diecut_cake_topper":
            w_mm, h_mm = 152.4, 152.4
        elif mode == "diecut_ornament":
            w_mm, h_mm = 101.6, 101.6
        elif mode == "shadowbox_framed":
            w_mm, h_mm = 127.0, 177.8
        else:
            w_mm, h_mm = 203.2, 203.2

    style_profile = _match_style_profile_in_text(pl) or "classic"
    font_style = _match_font_style_in_text(pl) or "auto"
    lettering_mode = _match_lettering_mode_in_text(pl) or "stencil_cutout"

    if _TIER_EXPRESS_RE.search(pl):
        tier, target_layers = "Express", 6
    elif _TIER_DELUXE_RE.search(pl):
        tier, target_layers = "Deluxe", (16 if style_profile == "contour_relief" else 14)
    else:
        tier, target_layers = "Standard", 10

    is_diecut = mode in ("diecut_cake_topper", "diecut_ornament")
    if is_diecut:
        frame_shape: Optional[str] = None
    else:
        resolved_frame = _resolve_choice_in_text(pl, _FRAME_NONE_RE, _FRAME_SHAPE_PATTERNS)
        if resolved_frame == "none":
            frame_shape = None
        elif resolved_frame is not None:
            frame_shape = resolved_frame
        else:
            frame_shape = "arch"
            ambiguities.append("Frame aperture shape unspecified; defaulting to 'arch'.")

    if is_diecut or mode == "led_lightbox" or frame_shape is None:
        filigree_style = "none"
    else:
        filigree_style = _resolve_choice_in_text(pl, _FILIGREE_NONE_RE, _FILIGREE_STYLE_PATTERNS) or "none"

    pal_info = parse_limited_palette_and_finishes(cmd_text)
    parsed_colors = list(pal_info.get("colors") or [])
    custom_palette: Optional[List[str]] = parsed_colors if len(parsed_colors) >= 2 else None
    palette_locked: bool = bool(pal_info.get("palette_locked")) if custom_palette else False
    palette_finishes: Optional[Dict[str, str]] = (
        dict(pal_info["palette_finishes"])
        if custom_palette and pal_info.get("palette_finishes")
        else None
    )

    pack_theme = "Custom_72_Swatch"
    if mode != "led_lightbox" and not palette_locked:
        matched_pack = _match_pack_theme(pl)
        if matched_pack is not None:
            pack_theme = matched_pack

    custom_text: Optional[str] = None
    if quoted_text is not None:
        if (
            (is_diecut or has_banner_verb)
            and len(quoted_text) <= MAX_CUSTOM_TEXT_LEN
            and CUTTABLE_TEXT_RE.fullmatch(quoted_text)
        ):
            custom_text = quoted_text
        elif is_diecut:
            ambiguities.append("Quoted text exceeds 40 characters or contains non-cuttable glyphs; omitted from plaque.")

    if is_diecut and not custom_text:
        m_for = re.search(r'\b(?:for|name(?:d)?)\s+([A-Z][A-Za-z0-9! ]{1,24})', cmd_text)
        if m_for:
            cand_for = m_for.group(1).strip()
            if cand_for and len(cand_for) <= MAX_CUSTOM_TEXT_LEN and CUTTABLE_TEXT_RE.fullmatch(cand_for):
                custom_text = cand_for

    return {
        "mode": mode,
        "w_mm": w_mm,
        "h_mm": h_mm,
        "tier": tier,
        "target_layers": target_layers,
        "frame_shape": frame_shape,
        "filigree_style": filigree_style,
        "pack_theme": pack_theme,
        "custom_text": custom_text,
        "custom_palette": custom_palette,
        "palette_locked": palette_locked,
        "palette_finishes": palette_finishes,
        "style_profile": style_profile,
        "font_style": font_style,
        "lettering_mode": lettering_mode,
        "ambiguities": ambiguities,
        "parse_ms": round((time.time() - t0) * 1000.0, 3),
    }


def _format_palette_guidance(
    custom_palette: Optional[Sequence[str]],
    *,
    palette_locked: bool = False,
    palette_finishes: Optional[Dict[str, str]] = None,
) -> str:
    """Format an optional user custom palette & paper finishes into explicit cardstock swatch instructions."""
    norm = normalize_custom_palette(custom_palette)
    if not norm:
        return ""
    fin_map = normalize_palette_finishes(palette_finishes) or {}
    entries: List[str] = []
    for hx in norm:
        name = swatch_name_for_hex(hx)
        fin = fin_map.get(hx)
        label = f"{name} ({hx})" if name else hx
        if fin:
            entries.append(f"{label} [{fin} finish]")
        else:
            entries.append(label)
    if palette_locked:
        return (
            "Color palette constraint (STRICT LOCK): compose the artwork using ONLY these exact owned cardstock colors "
            "with ZERO extra unrequested hues, creams, navys, browns, or shading tints: "
            + ", ".join(entries)
            + ". Repeat owned colors across separated depth planes if more silhouette layers are needed."
        )
    return (
        "Color palette constraint: strictly compose the artwork using ONLY these flat matte cardstock swatches: "
        + ", ".join(entries)
        + "."
    )


def _format_square_oval_circular_guidance(
    frame_shape: Optional[str],
    w_mm: Optional[float],
    h_mm: Optional[float],
) -> str:
    """Return explicit symmetrical-circle framing guidance when an oval aperture sits on a square canvas."""
    if str(frame_shape or "").strip().lower() != "oval":
        return ""
    if w_mm is None or h_mm is None:
        return ""
    try:
        wf = float(w_mm)
        hf = float(h_mm)
    except (TypeError, ValueError):
        return ""
    if not (math.isfinite(wf) and math.isfinite(hf) and wf > 0.0 and hf > 0.0):
        return ""
    if not (0.9 <= (wf / hf) <= 1.1):
        return ""
    return (
        "Circular aperture framing: compose the artwork inside a perfect symmetrical CIRCLE "
        "filling the full canvas width and height (equal horizontal and vertical diameter) — "
        "NEVER draw a narrow vertical oval, stretched ellipse, or empty side crescent gaps."
    )


def optimize_cardstock_prompt(
    user_prompt: str,
    mode: str = "shadowbox_framed",
    custom_text: Optional[str] = None,
    custom_palette: Optional[Sequence[str]] = None,
    frame_shape: Optional[str] = None,
    w_mm: Optional[float] = None,
    h_mm: Optional[float] = None,
    palette_locked: bool = False,
    palette_finishes: Optional[Dict[str, str]] = None,
    style_profile: str = "classic",
) -> str:
    """Build a flat-vector gouache, bold-silhouette, zero-gradient cardstock-native prompt."""
    base = (user_prompt or "").strip()
    mode_hint = _MODE_GUIDANCE.get(mode, _MODE_GUIDANCE["shadowbox_framed"])
    is_diecut = mode in ("diecut_cake_topper", "diecut_ornament")
    if is_diecut:
        lead = (
            f"Flat-vector matte gouache illustration of {base}."
            if base
            else "Flat-vector matte gouache illustration."
        )
        style = "Style: 6 to 10 solid matte cardstock color planes, bold closed silhouettes, crisp clean edges."
        strict = (
            "Strict constraints: solid pure white (#FFFFFF) outer background, ZERO faux 3D drop shadows, "
            "ZERO paper texture, ZERO gradients, ZERO photorealistic textures, ZERO halftones, "
            "ZERO tiny speckles or thin hairlines, ZERO lettering/text inside the image."
        )
    elif mode == "led_lightbox":
        lead = (
            f"Full-bleed gallery-grade backlit cardstock paper-cut lightbox illustration of {base}."
            if base
            else "Full-bleed gallery-grade backlit cardstock paper-cut lightbox illustration."
        )
        style = (
            "Style: 6 to 7 flat posterized monochrome warm-ivory-to-amber-brown tonal bands obeying strict "
            "Backlit Sky-First Luminance Monotonicity (L00/L01 brightest cream/ivory glowing upper sky or "
            "sunlit water diffuser -> L02 pale amber distant misty hills/moon rim/water currents -> L03-L04 "
            "warm tan midground hills/grounded trees/reef walls -> L05-L06 deepest amber-brown foreground "
            "framing trees, ground ledge, and hero silhouette), silky smooth vector paper-cut contours "
            "extending edge-to-edge, unified focal animal silhouette (unbroken head, neck, limbs, flippers, "
            "clean slim 3-4 mm reef/branch touch for swimming creatures, and crisp shell/tail detail), all "
            "tree trunks fully grounded into the terrain with breathing space around the focal animal, and "
            "small fish or secondary motifs subtly fused into gentle wavy backlit upper current or canopy bands."
        )
        strict = (
            "Strict constraints: NEVER invert night/winter/underwater sky brightness (ZERO dark black or "
            "charcoal upper sky dome above a brighter snow/sand floor; upper sky/water MUST always be the "
            "brightest backlit diffuser plane), ZERO outer white margin or painted black vignette frame, "
            "ZERO smooth gradients, ZERO isoluminant multi-hue colors (encode every depth plane strictly in "
            "distinct brightness bands), ZERO floating mid-air tree trunks or ceiling stalactites, ZERO tree "
            "trunks touching the focal animal's snout or head, ZERO chunky >7 mm swimming-creature tethers, "
            "ZERO disconnected floating micro-fish or specks, ZERO micro-texture or speckled noise (NO "
            "speckled birch bark dashes, NO fine reef gravel/sand grain, NO tiny snow twigs or thin bright "
            "snow rim strips along the bottom perimeter, NO tiny detached specks), ZERO diagonal striped "
            "sunbeams, ZERO faux 3D drop shadows, ZERO paper grain, ZERO halftones, ZERO lettering/text "
            "inside the image."
        )
    else:
        lead = (
            f"Full-bleed flat-vector matte gouache illustration of {base}."
            if base
            else "Full-bleed flat-vector matte gouache illustration."
        )
        style = "Style: 6 to 10 solid matte cardstock color planes, bold closed silhouettes extending to all four canvas edges, crisp clean edges."
        strict = (
            "Strict constraints: ZERO outer white margin/frame, ZERO faux 3D drop shadows, ZERO paper texture, "
            "ZERO gradients, ZERO photorealistic textures, ZERO halftones, ZERO tiny speckles or thin hairlines, "
            "ZERO lettering/text inside the image."
        )
    parts = [
        lead,
        f"Composition: {mode_hint}.",
        style,
        strict,
    ]
    if not is_diecut:
        circle_line = _format_square_oval_circular_guidance(frame_shape, w_mm, h_mm)
        if circle_line:
            parts.append(circle_line)
    pal_line = _format_palette_guidance(
        custom_palette,
        palette_locked=bool(palette_locked),
        palette_finishes=palette_finishes,
    )
    if pal_line:
        parts.append(pal_line)
    if str(style_profile or "").strip().lower() == "contour_relief" and not is_diecut and mode != "led_lightbox":
        parts.append(
            "Contour-relief style: compose 3-4 clean tonal depth zones with smooth stepped contour bands "
            "(aurora ribbons, layered wave geometry, clean geometric architectural lines), bold single-piece "
            "bridgeable silhouettes, and zero noisy micro-texture."
        )
    # Omit raster lettering even when custom_text is present so typography is synthesized as a clean vector plaque.
    _ = custom_text
    return " ".join(parts)


def optimize(
    prompt: str,
    mode: Optional[str] = "shadowbox_framed",
    custom_text: Optional[str] = None,
    parse_quoted_text: bool = True,
    custom_palette: Optional[Sequence[str]] = None,
    frame_shape: Optional[str] = None,
    w_mm: Optional[float] = None,
    h_mm: Optional[float] = None,
    palette_locked: Optional[bool] = None,
    palette_finishes: Optional[Dict[str, str]] = None,
    style_profile: Optional[str] = None,
    font_style: Optional[str] = None,
    lettering_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate inputs and produce a cardstock-native prompt and parsed natural-language CraftSpec."""
    raw_prompt = prompt if isinstance(prompt, str) else ""
    if len(raw_prompt) > MAX_PROMPT_LEN:
        raise ValueError(f"Prompt must be <= {MAX_PROMPT_LEN} characters.")
    clean_prompt = raw_prompt.strip()
    if not clean_prompt:
        raise ValueError("Prompt cannot be empty.")
    if mode is not None and mode != "" and mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode: {mode!r}")

    mode_override = mode if (mode in VALID_MODES) else None
    parsed = parse_user_prompt(clean_prompt, mode_override=mode_override)
    eff_mode = parsed["mode"] if parsed.get("mode") in VALID_MODES else "shadowbox_framed"
    if custom_text is not None and not isinstance(custom_text, str):
        raise ValueError("custom_text must be a string.")
    if parse_quoted_text:
        effective_text = custom_text if custom_text is not None else parsed.get("custom_text")
    else:
        effective_text = custom_text
    clean_text = (
        normalize_typographic_punctuation(effective_text).strip()
        if effective_text and effective_text.strip()
        else None
    )
    explicit_palette = normalize_custom_palette(custom_palette)
    parsed_palette = normalize_custom_palette(parsed.get("custom_palette"))
    norm_palette = explicit_palette if explicit_palette is not None else parsed_palette
    if palette_locked is not None:
        eff_locked = bool(palette_locked)
    elif norm_palette and parsed_palette and set(norm_palette) == set(parsed_palette):
        eff_locked = bool(parsed.get("palette_locked"))
    else:
        eff_locked = False
    norm_finishes = normalize_palette_finishes(palette_finishes)
    if norm_finishes is None and parsed.get("palette_finishes") and norm_palette:
        norm_finishes = {
            hx: fin for hx, fin in parsed["palette_finishes"].items() if hx in set(norm_palette)
        } or None
    eff_w_mm = parsed["w_mm"] if w_mm is None else float(w_mm)
    eff_h_mm = parsed["h_mm"] if h_mm is None else float(h_mm)
    eff_frame_shape = parsed["frame_shape"] if frame_shape is None else frame_shape
    eff_style_profile = (
        str(style_profile).strip().lower()
        if style_profile is not None and str(style_profile).strip()
        else str(parsed.get("style_profile") or "classic")
    )
    eff_font_style = (
        str(font_style).strip().lower()
        if font_style is not None and str(font_style).strip()
        else str(parsed.get("font_style") or "auto")
    )
    eff_lettering_mode = (
        str(lettering_mode).strip().lower()
        if lettering_mode is not None and str(lettering_mode).strip()
        else str(parsed.get("lettering_mode") or "stencil_cutout")
    )
    norm_spec = validate_and_normalize_spec(
        CraftSpec(
            prompt=clean_prompt,
            mode=eff_mode,
            w_mm=eff_w_mm,
            h_mm=eff_h_mm,
            frame_shape=eff_frame_shape,
            filigree_style=parsed["filigree_style"],
            pack_theme=parsed["pack_theme"],
            max_layers=parsed["target_layers"],
            custom_text=clean_text,
            allow_multipiece_applique=(eff_lettering_mode == "applique_letters"),
            custom_palette=norm_palette,
            palette_locked=eff_locked,
            palette_finishes=norm_finishes,
            style_profile=eff_style_profile,
            font_style=eff_font_style,
            lettering_mode=eff_lettering_mode,
        )
    )
    parsed["mode"] = norm_spec.mode
    parsed["w_mm"] = norm_spec.w_mm
    parsed["h_mm"] = norm_spec.h_mm
    parsed["frame_shape"] = norm_spec.frame_shape
    parsed["filigree_style"] = norm_spec.filigree_style
    parsed["pack_theme"] = norm_spec.pack_theme
    parsed["custom_text"] = norm_spec.custom_text
    if norm_spec.custom_palette is not None:
        parsed["custom_palette"] = norm_spec.custom_palette
    parsed["palette_locked"] = bool(norm_spec.palette_locked)
    parsed["palette_finishes"] = norm_spec.palette_finishes
    parsed["style_profile"] = norm_spec.style_profile
    parsed["font_style"] = norm_spec.font_style
    parsed["lettering_mode"] = norm_spec.lettering_mode
    return {
        "optimized_prompt": optimize_cardstock_prompt(
            clean_prompt,
            norm_spec.mode,
            norm_spec.custom_text,
            custom_palette=norm_spec.custom_palette,
            frame_shape=norm_spec.frame_shape,
            w_mm=norm_spec.w_mm,
            h_mm=norm_spec.h_mm,
            palette_locked=bool(norm_spec.palette_locked),
            palette_finishes=norm_spec.palette_finishes,
            style_profile=norm_spec.style_profile,
        ),
        "parsed_spec": parsed,
    }


def _extract_edit_quoted_and_strip(text: str) -> Tuple[Optional[str], str]:
    """Extract target quoted text for follow-up edits (handling 'replace "OLD" with "NEW"') and strip all quotes."""
    cmd = text or ""
    target_cand: Optional[str] = None
    last_cand: Optional[str] = None
    for pattern in (_DOUBLE_QUOTED_RE, _CURLY_DOUBLE_QUOTED_RE, _SINGLE_QUOTED_RE, _CURLY_SINGLE_QUOTED_RE):
        for m in pattern.finditer(cmd):
            cand = normalize_typographic_punctuation(m.group(1)).strip()
            if not cand:
                continue
            last_cand = cand
            if _EDIT_QUOTED_TARGET_BEFORE_RE.search(cmd[:m.start()]):
                target_cand = cand
        cmd = pattern.sub(" ", cmd)
    return (target_cand if target_cand is not None else last_cand), cmd


def _match_edit_mode(pl: str) -> Tuple[Optional[str], bool]:
    """Resolve target craft mode across 'from X to Y', 'Y instead of X', and loop removals (last-match-wins)."""
    cleaned = _CONTRAST_DISCARD_RE.sub(" ", pl.replace("_", " "))
    rm_spans: List[Tuple[int, int]] = [(m.start(), m.end()) for m in _EDIT_ORNAMENT_REMOVE_RE.finditer(cleaned)]
    mode_patterns: Tuple[Tuple[re.Pattern[str], str], ...] = (
        (_MODE_LED_RE, "led_lightbox"),
        (_MODE_PHOTO_RE, "photo_shadowbox"),
        (_MODE_CAKE_TOPPER_RE, "diecut_cake_topper"),
        (_EDIT_ORNAMENT_REMOVE_RE, "diecut_cake_topper"),
        (_ORNAMENT_LOOP_RE, "diecut_ornament"),
        (_EDIT_MODE_SHADOWBOX_RE, "shadowbox_framed"),
    )
    best_end = -1
    best_len = -1
    best_mode: Optional[str] = None
    for pat, mode_val in mode_patterns:
        for m in pat.finditer(cleaned):
            ms, me = m.start(), m.end()
            if pat is _ORNAMENT_LOOP_RE and any(rs <= ms and me <= re_ for rs, re_ in rm_spans):
                continue
            mlen = me - ms
            if me > best_end or (me == best_end and mlen > best_len):
                best_end = me
                best_len = mlen
                best_mode = mode_val
    add_ornament_loop = best_mode == "diecut_ornament"
    return best_mode, add_ornament_loop


def parse_edit(edit_prompt: str) -> Dict[str, Any]:
    """Deterministically parse a follow-up natural-language craft edit prompt into structured mutations."""
    bounded_edit = (edit_prompt or "")[:MAX_PROMPT_LEN]
    cand_txt, cmd_text = _extract_edit_quoted_and_strip(bounded_edit)

    clear_text = False
    replace_text = None
    if cand_txt:
        if len(cand_txt) > MAX_CUSTOM_TEXT_LEN:
            raise ValueError(f"Replacement banner text must be <= {MAX_CUSTOM_TEXT_LEN} characters.")
        if not CUTTABLE_TEXT_RE.fullmatch(cand_txt):
            raise ValueError(
                "Replacement banner text must use cuttable ASCII letters, numbers, and basic punctuation "
                "(emoji and non-Latin glyphs cannot be cut cleanly on cardstock)."
            )
        replace_text = cand_txt
    elif _EDIT_CLEAR_TEXT_RE.search(cmd_text.lower()):
        clear_text = True
    else:
        m_unq = _EDIT_UNQUOTED_TEXT_RE.search(cmd_text)
        if m_unq:
            raw_unq = normalize_typographic_punctuation(m_unq.group(1)).strip(" \t\r\n\"'")
            if raw_unq:
                if len(raw_unq) > MAX_CUSTOM_TEXT_LEN:
                    raise ValueError(f"Replacement banner text must be <= {MAX_CUSTOM_TEXT_LEN} characters.")
                if not CUTTABLE_TEXT_RE.fullmatch(raw_unq):
                    raise ValueError(
                        "Replacement banner text must use cuttable ASCII letters, numbers, and basic punctuation "
                        "(emoji and non-Latin glyphs cannot be cut cleanly on cardstock)."
                    )
                replace_text = raw_unq
                cmd_text = cmd_text[:m_unq.start(1)] + " " + cmd_text[m_unq.end(1):]

    pl = cmd_text.lower()

    frame_shape = _resolve_choice_in_text(pl, _EDIT_FRAME_NONE_RE, _EDIT_FRAME_SHAPE_PATTERNS)

    filigree_style = _resolve_choice_in_text(pl, _FILIGREE_NONE_RE, _EDIT_FILIGREE_STYLE_PATTERNS)

    pack_theme = _match_edit_pack_theme(pl)

    deluxe_requested = False
    max_layers_budget: Optional[int] = None
    layers_delta: Optional[int] = None
    m_lay = re.search(r'(?:simplify\s+to|under|max(?:imum)?|reduce\s+to|increase\s+to|bump\s+to|expand\s+to|set(?:\s+layers?)?\s+to|use|make(?:\s+it)?|change\s+to|switch\s+to|to)\s+(?<!\d)(\d+)\s*[-\s]?layers?\b', pl)
    if not m_lay:
        m_lay = re.search(r'(?<!\d)(\d+)\s*[-\s]?layers?\b', pl)
    if not m_lay:
        m_lay = re.search(r'\b(\d+)l\b', pl)
    if m_lay:
        raw_digits = m_lay.group(1)
        if len(raw_digits) > 4:
            raise ValueError(f"max_layers must be between {MIN_LAYERS} and {MAX_LAYERS}.")
        max_layers_budget = int(raw_digits)
    else:
        if re.search(r"\bexpress\b", pl):
            max_layers_budget = MIN_LAYERS
        elif re.search(r"\bdeluxe\b", pl):
            deluxe_requested = True
            max_layers_budget = 16 if _match_style_profile_in_text(pl) == "contour_relief" else 14
        elif _EDIT_FEWER_LAYERS_RE.search(pl):
            layers_delta = -2
        elif _EDIT_MORE_LAYERS_RE.search(pl):
            layers_delta = 2

    target_mode, add_ornament_loop = _match_edit_mode(pl)

    size_preset, w_mm, h_mm = _parse_edit_size(pl)
    converter_id, vivid_palette = _match_edit_converter(pl)
    edit_style_profile = _match_style_profile_in_text(pl)
    edit_font_style = _match_font_style_in_text(pl)
    edit_lettering_mode = _match_lettering_mode_in_text(pl)
    pal_info = parse_limited_palette_and_finishes(cmd_text)
    edit_colors = list(pal_info.get("colors") or [])
    edit_palette: Optional[List[str]] = edit_colors if len(edit_colors) >= 2 else None
    edit_palette_locked: Optional[bool] = (
        bool(pal_info.get("palette_locked")) if edit_palette is not None else None
    )
    edit_palette_finishes: Optional[Dict[str, str]] = (
        dict(pal_info["palette_finishes"])
        if edit_palette is not None and pal_info.get("palette_finishes")
        else None
    )

    return {
        "frame_shape": frame_shape,
        "filigree_style": filigree_style,
        "pack_theme": pack_theme,
        "max_layers_budget": max_layers_budget,
        "deluxe_requested": deluxe_requested,
        "layers_delta": layers_delta,
        "replace_text": replace_text,
        "clear_text": clear_text,
        "add_ornament_loop": add_ornament_loop,
        "mode": target_mode,
        "size_preset": size_preset,
        "w_mm": w_mm,
        "h_mm": h_mm,
        "converter_id": converter_id,
        "vivid_palette": vivid_palette,
        "custom_palette": edit_palette,
        "palette_locked": edit_palette_locked,
        "palette_finishes": edit_palette_finishes,
        "style_profile": edit_style_profile,
        "font_style": edit_font_style,
        "lettering_mode": edit_lettering_mode,
    }


def apply_edit_to_spec(
    current_spec: CraftSpec,
    muts: Dict[str, Any],
    valid_converter_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Apply parsed follow-up edit mutations to a CraftSpec and report exact diffs, notes, and re-decompose need."""
    old_sp = validate_and_normalize_spec(current_spec)
    sp = replace(old_sp)
    ignored_notes: List[str] = []

    recognized_any = any([
        muts.get("frame_shape") is not None,
        muts.get("filigree_style") is not None,
        muts.get("pack_theme") is not None,
        muts.get("max_layers_budget") is not None,
        muts.get("layers_delta") is not None,
        muts.get("replace_text") is not None,
        bool(muts.get("clear_text")),
        bool(muts.get("add_ornament_loop")),
        muts.get("mode") is not None,
        muts.get("w_mm") is not None,
        muts.get("converter_id") is not None,
        muts.get("custom_palette") is not None,
        muts.get("style_profile") is not None,
        muts.get("font_style") is not None,
        muts.get("lettering_mode") is not None,
    ])

    # 1. Mode switch (apply first so downstream mode-specific guards check the target mode)
    req_mode = muts.get("mode")
    if req_mode is not None:
        if req_mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode: {req_mode!r}")
        sp.mode = req_mode
    elif muts.get("add_ornament_loop") and sp.mode == "diecut_cake_topper":
        sp.mode = "diecut_ornament"

    is_diecut = sp.mode in ("diecut_cake_topper", "diecut_ornament")
    is_led = sp.mode == "led_lightbox"
    is_shadowbox = sp.mode in ("shadowbox_framed", "photo_shadowbox")
    supports_frame = is_shadowbox or is_led

    # 2. Dimensions
    if muts.get("w_mm") is not None and muts.get("h_mm") is not None:
        sp.w_mm = float(muts["w_mm"])
        sp.h_mm = float(muts["h_mm"])

    # 3. Converter engine
    req_conv = muts.get("converter_id")
    if req_conv is not None:
        if valid_converter_ids is not None and req_conv not in valid_converter_ids:
            raise ValueError(f"Unknown converter_id: {req_conv!r}")
        sp.converter_id = req_conv

    # 4. Frame shape
    if muts.get("frame_shape") is not None:
        if supports_frame:
            sp.frame_shape = None if muts["frame_shape"] == "none" else muts["frame_shape"]
        else:
            ignored_notes.append(f"frame shapes don't apply to {sp.mode.replace('_', ' ')} mode")
    elif supports_frame and old_sp.mode in ("diecut_cake_topper", "diecut_ornament") and sp.frame_shape is None:
        # Switching from a frameless die-cut into a shadowbox/lightbox defaults cleanly to an arch frame
        sp.frame_shape = "arch"

    # 5. Filigree style
    if muts.get("filigree_style") is not None:
        if is_shadowbox:
            if muts["filigree_style"] != "none" and not sp.frame_shape:
                ignored_notes.append("filigree requires a frame (try 'add arch frame and botanical filigree')")
            else:
                sp.filigree_style = muts["filigree_style"]
        else:
            ignored_notes.append(f"filigree is only available on framed shadowboxes (not {sp.mode.replace('_', ' ')})")

    # 6. Cardstock pack / color palette
    if muts.get("custom_palette"):
        if not is_led:
            sp.custom_palette = list(muts["custom_palette"])
            sp.palette_locked = bool(muts.get("palette_locked", False))
            sp.palette_finishes = dict(muts["palette_finishes"]) if muts.get("palette_finishes") else None
            sp.pack_theme = "Custom_72_Swatch"
        else:
            ignored_notes.append("LED lightboxes use monochrome Warm Ivory 65lb paper instead of color packs")
    elif muts.get("pack_theme"):
        if not is_led:
            sp.pack_theme = muts["pack_theme"]
            if sp.palette_locked:
                sp.custom_palette = None
                sp.palette_locked = False
                sp.palette_finishes = None
        else:
            ignored_notes.append("LED lightboxes use monochrome Warm Ivory 65lb paper instead of color packs")
    elif muts.get("vivid_palette") and not is_led and sp.pack_theme != "Custom_72_Swatch":
        sp.pack_theme = "Custom_72_Swatch"

    # 7. Layer budget & style profile
    if muts.get("style_profile") is not None:
        req_sp = str(muts["style_profile"]).strip().lower()
        if req_sp not in VALID_STYLE_PROFILES:
            raise ValueError(f"Unsupported style_profile: {req_sp!r}")
        sp.style_profile = req_sp

    if muts.get("deluxe_requested"):
        sp.max_layers = 16 if sp.style_profile == "contour_relief" else 14
    elif muts.get("max_layers_budget") is not None:
        val = int(muts["max_layers_budget"])
        if not (MIN_LAYERS <= val <= MAX_LAYERS):
            raise ValueError(f"max_layers must be between {MIN_LAYERS} and {MAX_LAYERS} (got {val}).")
        sp.max_layers = val
    elif muts.get("layers_delta") is not None:
        delta = int(muts["layers_delta"])
        new_layers = max(MIN_LAYERS, min(MAX_LAYERS, int(sp.max_layers) + delta))
        if new_layers == int(sp.max_layers):
            bound_word = "minimum" if delta < 0 else "maximum"
            ignored_notes.append(f"layer budget is already at the {bound_word} ({sp.max_layers} layers)")
        sp.max_layers = new_layers

    # 8. Custom banner / plaque text, font_style & lettering_mode
    supports_text_plaque = bool(is_diecut or sp.mode == "shadowbox_framed")
    if muts.get("clear_text"):
        if old_sp.custom_text:
            sp.custom_text = None
        else:
            ignored_notes.append("there is no custom banner text to remove")
    elif muts.get("replace_text") is not None:
        if supports_text_plaque:
            sp.custom_text = muts["replace_text"]
        else:
            ignored_notes.append(
                "welded banner/plaque text is supported on Die-Cut or Shadowbox Framed modes "
                "(try 'switch to cake topper or shadowbox with text \"...\"')"
            )
    if muts.get("font_style") is not None:
        req_font = str(muts["font_style"]).strip().lower()
        if req_font not in VALID_FONT_STYLES:
            raise ValueError(f"Unsupported font_style: {req_font!r}")
        if supports_text_plaque:
            sp.font_style = req_font
        else:
            ignored_notes.append(f"font_style does not apply to {sp.mode.replace('_', ' ')} mode")
    if muts.get("lettering_mode") is not None:
        req_let = str(muts["lettering_mode"]).strip().lower()
        if req_let not in VALID_LETTERING_MODES:
            raise ValueError(f"Unsupported lettering_mode: {req_let!r}")
        if supports_text_plaque:
            sp.lettering_mode = req_let
            if req_let == "applique_letters":
                sp.allow_multipiece_applique = True
        else:
            ignored_notes.append(f"lettering_mode does not apply to {sp.mode.replace('_', ' ')} mode")

    new_sp = validate_and_normalize_spec(sp)

    changes: List[str] = []
    if new_sp.mode != old_sp.mode:
        changes.append(f"mode: {old_sp.mode} → {new_sp.mode}")
    if abs(new_sp.w_mm - old_sp.w_mm) > 0.1 or abs(new_sp.h_mm - old_sp.h_mm) > 0.1:
        changes.append(f"size: {old_sp.w_mm:.0f}×{old_sp.h_mm:.0f}mm → {new_sp.w_mm:.0f}×{new_sp.h_mm:.0f}mm")
    if new_sp.converter_id != old_sp.converter_id:
        changes.append(f"converter: {old_sp.converter_id} → {new_sp.converter_id}")
    if new_sp.frame_shape != old_sp.frame_shape:
        changes.append(f"frame: {old_sp.frame_shape or 'none'} → {new_sp.frame_shape or 'none'}")
    if new_sp.filigree_style != old_sp.filigree_style:
        changes.append(f"filigree: {old_sp.filigree_style} → {new_sp.filigree_style}")
    if new_sp.pack_theme != old_sp.pack_theme:
        changes.append(f"palette: {old_sp.pack_theme} → {new_sp.pack_theme}")
    if (
        new_sp.custom_palette != old_sp.custom_palette
        or new_sp.palette_locked != old_sp.palette_locked
        or new_sp.palette_finishes != old_sp.palette_finishes
    ):
        lock_note = "locked " if new_sp.palette_locked else ""
        n_c = len(new_sp.custom_palette or [])
        changes.append(f"custom_palette: {lock_note}{n_c} colors")
    if new_sp.max_layers != old_sp.max_layers:
        changes.append(f"layers: {old_sp.max_layers} → {new_sp.max_layers}")
    if (new_sp.custom_text or None) != (old_sp.custom_text or None):
        changes.append(f"text: {old_sp.custom_text or 'none'} → {new_sp.custom_text or 'none'}")
    if new_sp.style_profile != old_sp.style_profile:
        changes.append(f"style_profile: {old_sp.style_profile} → {new_sp.style_profile}")
    if new_sp.font_style != old_sp.font_style:
        changes.append(f"font_style: {old_sp.font_style} → {new_sp.font_style}")
    if new_sp.lettering_mode != old_sp.lettering_mode:
        changes.append(f"lettering_mode: {old_sp.lettering_mode} → {new_sp.lettering_mode}")

    is_fast_eyelet_upgrade = (
        old_sp.mode == "diecut_cake_topper" and new_sp.mode == "diecut_ornament"
    )
    needs_redecompose = bool(
        new_sp.converter_id != old_sp.converter_id
        or new_sp.style_profile != old_sp.style_profile
        or abs(new_sp.w_mm - old_sp.w_mm) > 0.1
        or abs(new_sp.h_mm - old_sp.h_mm) > 0.1
        or (new_sp.mode != old_sp.mode and not is_fast_eyelet_upgrade)
        or (new_sp.max_layers > old_sp.max_layers)
        or (bool(new_sp.palette_locked) and (new_sp.custom_palette != old_sp.custom_palette or not old_sp.palette_locked))
    )

    return {
        "spec": new_sp,
        "changes": changes,
        "ignored_notes": ignored_notes,
        "recognized_any": recognized_any,
        "needs_redecompose": needs_redecompose,
    }


def format_noop_edit_error(plan: Dict[str, Any], old_spec: CraftSpec) -> str:
    """Produce a clear, actionable message whenever an iterate prompt produces zero effective changes."""
    notes = plan.get("ignored_notes") or []
    if notes:
        joined = "; ".join(notes)
        return (
            f"Couldn't apply that edit: {joined}. "
            "Use the Phase 2 controls on the left + 'Re-convert Raster' to change mode, converter, or size, "
            "or try another iterate command."
        )
    if plan.get("recognized_any"):
        return (
            f"No changes needed — this craft already matches those settings "
            f"(frame: {old_spec.frame_shape or 'none'}, filigree: {old_spec.filigree_style}, "
            f"palette: {old_spec.pack_theme}, {old_spec.max_layers} layers, {old_spec.converter_id}). "
            "Try a different setting or adjust Phase 2 controls and click 'Re-convert Raster'."
        )
    return (
        "Didn't recognize a cardstock build edit in that prompt. Iterate can change: "
        "frame (arch/oval/scalloped/frameless), filigree (botanical/mandala/art deco/none), "
        "colors (Midnight Gold, Coastal Breeze, Autumn Terracotta, Pastel Nursery, warm/cool/vivid/original), "
        "layers (6–14, simpler, more detailed), size (5x7/6in/8x8/4in), mode (shadowbox/LED lightbox/cake topper/ornament), "
        "converter engine, or die-cut banner text. For artwork content changes, edit the prompt on the left and generate new artwork."
    )


def _peek_image_dimensions(raw_bytes: bytes) -> Optional[Tuple[int, int]]:
    """Parse declared (width, height) from raw WEBP, PNG, or JPEG headers before Pillow opens them."""
    n = len(raw_bytes)
    if n >= 16 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        chunk = raw_bytes[12:16]
        if chunk == b"VP8X" and n >= 30:
            w = int.from_bytes(raw_bytes[24:27], "little") + 1
            h = int.from_bytes(raw_bytes[27:30], "little") + 1
            return w, h
        if chunk == b"VP8 " and n >= 30 and raw_bytes[23:26] == b"\x9d\x01\x2a":
            w = int.from_bytes(raw_bytes[26:28], "little") & 0x3FFF
            h = int.from_bytes(raw_bytes[28:30], "little") & 0x3FFF
            return w, h
        if chunk == b"VP8L" and n >= 25 and raw_bytes[20] == 0x2F:
            bits = int.from_bytes(raw_bytes[21:25], "little")
            w = (bits & 0x3FFF) + 1
            h = ((bits >> 14) & 0x3FFF) + 1
            return w, h
        return None
    if n >= 24 and raw_bytes[:8] == b"\x89PNG\r\n\x1a\n" and raw_bytes[12:16] == b"IHDR":
        w = int.from_bytes(raw_bytes[16:20], "big")
        h = int.from_bytes(raw_bytes[20:24], "big")
        return w, h
    if n >= 4 and raw_bytes[:2] == b"\xff\xd8":
        pos = 2
        for _ in range(1024):
            if pos >= n or raw_bytes[pos] != 0xFF:
                return None
            while pos < n and raw_bytes[pos] == 0xFF:
                pos += 1
            if pos >= n:
                return None
            marker = raw_bytes[pos]
            pos += 1
            if marker in (0xD9, 0xDA):
                return None
            if marker == 0x01 or (0xD0 <= marker <= 0xD8):
                continue
            if pos + 2 > n:
                return None
            seg_len = int.from_bytes(raw_bytes[pos:pos + 2], "big")
            if seg_len < 2 or pos + seg_len > n:
                return None
            if marker in _JPEG_SOF_MARKERS:
                if seg_len >= 7:
                    h = int.from_bytes(raw_bytes[pos + 3:pos + 5], "big")
                    w = int.from_bytes(raw_bytes[pos + 5:pos + 7], "big")
                    if w > 0 and h > 0:
                        return w, h
                return None
            pos += seg_len
    return None


def _validate_image_dimensions(w: int, h: int) -> None:
    """Enforce minimum dimensions and the 25 MP decompression-bomb ceiling."""
    if w * h > _MAX_IMAGE_PIXELS:
        raise ValueError("Image exceeds maximum allowed pixel count (25 MP).")
    if w < MIN_IMAGE_DIM_PX or h < MIN_IMAGE_DIM_PX:
        raise ValueError(
            f"Image dimensions {w}x{h} are too small (minimum {MIN_IMAGE_DIM_PX}x{MIN_IMAGE_DIM_PX} px)."
        )


_EXIF_ORIENTATION_TRANSPOSE: Dict[int, Image.Transpose] = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def _apply_exif_orientation(opened: Image.Image) -> Image.Image:
    """Apply EXIF Orientation (tag 274) directly without re-serializing arbitrary EXIF tags via tobytes()."""
    try:
        orientation = opened.getexif().get(274)
    except Exception:
        return opened
    if isinstance(orientation, int) and not isinstance(orientation, bool):
        method = _EXIF_ORIENTATION_TRANSPOSE.get(orientation)
        if method is not None:
            return opened.transpose(method)
    return opened


def decode_uploaded_image(raw_bytes: bytes) -> np.ndarray:
    """Decode uploaded PNG/JPEG/WEBP bytes (compositing RGBA onto white) thread-safely without leaking internals."""
    if not raw_bytes:
        raise ValueError("Empty image bytes.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Upload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")

    peeked = _peek_image_dimensions(raw_bytes)
    if peeked is not None:
        _validate_image_dimensions(*peeked)

    class _DomainImageError(ValueError):
        pass

    try:
        with Image.open(io.BytesIO(raw_bytes), formats=("PNG", "JPEG", "WEBP")) as opened:
            w, h = opened.size
            try:
                _validate_image_dimensions(w, h)
            except ValueError as exc:
                raise _DomainImageError(str(exc)) from None
            opened.load()
            im = _apply_exif_orientation(opened)
            try:
                if im.mode.startswith("I;16") or im.mode == "I":
                    arr = np.asarray(im, dtype=np.float32)
                    if im.mode.startswith("I;16"):
                        scaled = arr / 257.0
                    else:
                        lo = float(arr.min()) if arr.size else 0.0
                        hi = float(arr.max()) if arr.size else 0.0
                        if lo >= 0.0 and hi <= 255.0:
                            scaled = arr
                        elif lo >= 0.0 and hi <= 65535.0:
                            scaled = arr / 257.0
                        else:
                            scaled = (arr - lo) * (255.0 / max(hi - lo, 1.0))
                    u8 = np.clip(np.round(scaled), 0, 255).astype(np.uint8)
                    trns = im.info.get("transparency")
                    if isinstance(trns, int):
                        u8 = np.where(arr == float(trns), np.uint8(255), u8)
                    rgb = Image.fromarray(u8, mode="L").convert("RGB")
                elif im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
                    rgba = im.convert("RGBA")
                    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    rgb = Image.alpha_composite(bg, rgba).convert("RGB")
                else:
                    rgb = im.convert("RGB")
                return np.asarray(rgb, dtype=np.uint8)
            finally:
                if im is not opened:
                    im.close()
    except _DomainImageError as exc:
        raise ValueError(str(exc)) from None
    except Image.DecompressionBombError as exc:
        raise ValueError("Image exceeds maximum allowed pixel count (25 MP).") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, struct.error, EOFError, zlib.error) as exc:
        raise ValueError("Invalid or unsupported image file. Upload a valid PNG, JPEG, or WEBP image.") from exc


def resolve_catalog_sample_path(identifier: str, filename_only: bool = False) -> Path:
    """Resolve a starter sample ID or flat catalog filename strictly against confined non-symlink SAMPLE_CATALOG files."""
    if not identifier or "/" in identifier or "\\" in identifier or ".." in identifier or identifier.startswith(".") or "\x00" in identifier:
        raise SampleNotFoundError("Requested starter sample does not exist.")
    for entry in SAMPLE_CATALOG:
        matched = (entry["filename"] == identifier) if filename_only else (entry["id"] == identifier or entry["filename"] == identifier)
        if matched:
            raw = SAMPLES_DIR / entry["filename"]
            if raw.is_symlink() or not raw.is_file():
                raise SampleNotFoundError("Requested starter sample does not exist.")
            path = raw.resolve()
            if path.parent == SAMPLES_DIR and path.name == entry["filename"] and path.is_relative_to(SAMPLES_DIR) and path.is_file():
                return path
    raise SampleNotFoundError("Requested starter sample does not exist.")


def load_sample_image(sample_id: str) -> np.ndarray:
    """Load an allowlisted starter sample image safely from samples/."""
    path = resolve_catalog_sample_path(sample_id)
    with Image.open(path, formats=("PNG", "JPEG", "WEBP")) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def generate_with_gemini_api(
    prompt: str,
    api_key: str,
    timeout: float = 60.0,
    aspect_ratio: Optional[str] = None,
    w_mm: Optional[float] = None,
    h_mm: Optional[float] = None,
    custom_palette: Optional[Sequence[str]] = None,
    palette_locked: bool = False,
    palette_finishes: Optional[Dict[str, str]] = None,
) -> np.ndarray:
    """Generate an aspect-native RGB numpy array from Gemini 2.5 Flash Image via pure httpx REST without leaking keys."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise ValueError("Gemini API key is required.")
    if not _API_KEY_RE.match(clean_key):
        raise ValueError("Invalid Gemini API key format (must be printable ASCII without whitespace or control characters).")
    eff_prompt = str(prompt or "").strip()
    if custom_palette:
        pal_clause = _format_palette_guidance(
            custom_palette,
            palette_locked=bool(palette_locked),
            palette_finishes=palette_finishes,
        )
        if pal_clause and pal_clause not in eff_prompt:
            eff_prompt = f"{eff_prompt} {pal_clause}".strip()
    if (
        w_mm is not None
        and h_mm is not None
        and re.search(r"\boval\b", eff_prompt, re.IGNORECASE)
    ):
        circle_clause = _format_square_oval_circular_guidance("oval", w_mm, h_mm)
        if circle_clause and "perfect symmetrical CIRCLE" not in eff_prompt:
            eff_prompt = f"{eff_prompt} {circle_clause}".strip()
    eff_aspect = aspect_ratio
    if not eff_aspect and w_mm is not None and h_mm is not None:
        eff_aspect = pick_gemini_aspect_ratio(float(w_mm), float(h_mm))
    gen_cfg: Dict[str, Any] = {"responseModalities": ["IMAGE"]}
    if eff_aspect:
        gen_cfg["imageConfig"] = {"aspectRatio": str(eff_aspect)}
    payload = {
        "contents": [{"parts": [{"text": eff_prompt}]}],
        "generationConfig": gen_cfg,
    }
    headers = {"x-goog-api-key": clean_key, "Content-Type": "application/json"}
    data: Optional[Dict[str, Any]] = None
    last_status: Optional[int] = None
    try:
        with httpx.Client(timeout=timeout) as client:
            for model_name in GEMINI_IMAGE_MODELS:
                endpoint = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{model_name}:generateContent"
                )
                resp = client.post(endpoint, json=payload, headers=headers)
                if resp.status_code == 200:
                    data = resp.json()
                    break
                last_status = resp.status_code
                if resp.status_code in (400, 404):
                    continue
                raise UpstreamProviderError(f"Gemini API returned HTTP {resp.status_code}.") from None
    except UpstreamProviderError:
        raise
    except httpx.HTTPStatusError as exc:
        raise UpstreamProviderError(f"Gemini API returned HTTP {exc.response.status_code}.") from None
    except (httpx.HTTPError, ValueError):
        raise UpstreamProviderError("Gemini API request failed due to network or transport error.") from None
    if data is None:
        raise UpstreamProviderError(f"Gemini API returned HTTP {last_status or 404}.") from None

    if not isinstance(data, dict):
        raise UpstreamProviderError("Gemini API returned an invalid JSON payload.") from None
    try:
        for cand in data.get("candidates", []) or []:
            if not isinstance(cand, dict):
                continue
            content = cand.get("content") or {}
            if not isinstance(content, dict):
                continue
            for part in content.get("parts", []) or []:
                if not isinstance(part, dict):
                    continue
                inline = part.get("inlineData") or part.get("inline_data")
                if isinstance(inline, dict) and inline.get("data"):
                    raw_img = base64.b64decode(inline["data"], validate=True)
                    return decode_uploaded_image(raw_img)
    except Exception:
        raise UpstreamProviderError("Gemini API returned a malformed or unreadable image payload.") from None
    raise UpstreamProviderError("Gemini API response did not contain an image payload.")


def attach_image(source_kind: str, payload: Any) -> np.ndarray:
    """Resolve an RGB image array from sample_id, uploaded bytes, or Gemini API."""
    if source_kind == "sample":
        return load_sample_image(str(payload))
    if source_kind == "upload":
        return decode_uploaded_image(bytes(payload))
    if source_kind == "gemini_api":
        if isinstance(payload, GeminiSourcePayload):
            return generate_with_gemini_api(
                payload.prompt,
                payload.api_key,
                aspect_ratio=payload.aspect_ratio,
                w_mm=payload.w_mm,
                h_mm=payload.h_mm,
            )
        raise ValueError("gemini_api source requires a GeminiSourcePayload instance.")
    raise ValueError(f"Unsupported source_kind: {source_kind!r}")
