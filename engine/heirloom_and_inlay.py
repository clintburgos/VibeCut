"""Augment L00 rear backplates with Joy Fine-Point Pen heirloom colophons and keepsake tuck-slots, and weld single-piece personal story silhouette inlays onto foreground cardstock masks."""
from __future__ import annotations

import html
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
import unicodedata
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from contracts import (
    JOY_XTRA_FINE_PEN_WIDTH_PT,
    MAX_HEIRLOOM_DEDICATION_LEN,
    MM_PER_PT,
    PT_PER_MM,
    VALID_PERSONAL_INLAY_MOTIFS,
    normalize_typographic_punctuation,
    snap_to_joy_xtra_pen_hex,
)

CRICUT_NS_URI = "http://developer.cricut.com/schemas/svg/v1"
_BEZIER_QUARTER_CIRCLE_K = 4.0 * (math.sqrt(2.0) - 1.0) / 3.0

KEEPSAKE_SLOT_WIDTH_MM = 2.4
KEEPSAKE_SLOT_LENGTH_MM = 16.0
KEEPSAKE_HOLDER_W_MM = 64.0
KEEPSAKE_HOLDER_H_MM = 84.0
KEEPSAKE_MIN_EDGE_MARGIN_MM = 10.0
PEN_MIN_CUT_INSET_MM = 4.0

INLAY_MIN_FEATURE_MM = 1.25
INLAY_MIN_LIGAMENT_MM = 1.40

GlyphStroke = Tuple[Tuple[float, float], ...]
GlyphDef = Tuple[GlyphStroke, ...]

_DOT_LOW: GlyphStroke = ((0.43, 0.92), (0.50, 0.84), (0.57, 0.92), (0.50, 1.00), (0.43, 0.92))
_DOT_MID: GlyphStroke = ((0.43, 0.36), (0.50, 0.28), (0.57, 0.36), (0.50, 0.44), (0.43, 0.36))

# Single-stroke geometric uppercase & printable-ASCII vector engraving font in normalized [0, 1] x [0, 1] cells.
_SINGLE_STROKE_GLYPHS: Dict[str, GlyphDef] = {
    "A": (((0.10, 1.00), (0.50, 0.00), (0.90, 1.00)), ((0.24, 0.64), (0.76, 0.64))),
    "B": (
        ((0.14, 1.00), (0.14, 0.00), (0.64, 0.00), (0.84, 0.13), (0.84, 0.35), (0.64, 0.48), (0.14, 0.48)),
        ((0.64, 0.48), (0.88, 0.61), (0.88, 0.86), (0.66, 1.00), (0.14, 1.00)),
    ),
    "C": (((0.86, 0.18), (0.68, 0.00), (0.34, 0.00), (0.14, 0.22), (0.14, 0.78), (0.34, 1.00), (0.68, 1.00), (0.86, 0.82)),),
    "D": (((0.14, 1.00), (0.14, 0.00), (0.60, 0.00), (0.86, 0.24), (0.86, 0.76), (0.60, 1.00), (0.14, 1.00)),),
    "E": (((0.84, 0.00), (0.16, 0.00), (0.16, 1.00), (0.84, 1.00)), ((0.16, 0.48), (0.70, 0.48))),
    "F": (((0.84, 0.00), (0.16, 0.00), (0.16, 1.00)), ((0.16, 0.48), (0.70, 0.48))),
    "G": (
        (
            (0.86, 0.18),
            (0.68, 0.00),
            (0.34, 0.00),
            (0.14, 0.22),
            (0.14, 0.78),
            (0.34, 1.00),
            (0.72, 1.00),
            (0.86, 0.82),
            (0.86, 0.54),
            (0.54, 0.54),
        ),
    ),
    "H": (((0.16, 0.00), (0.16, 1.00)), ((0.84, 0.00), (0.84, 1.00)), ((0.16, 0.48), (0.84, 0.48))),
    "I": (((0.28, 0.00), (0.72, 0.00)), ((0.50, 0.00), (0.50, 1.00)), ((0.28, 1.00), (0.72, 1.00))),
    "J": (((0.32, 0.00), (0.84, 0.00)), ((0.68, 0.00), (0.68, 0.78), (0.50, 1.00), (0.28, 1.00), (0.14, 0.82))),
    "K": (((0.16, 0.00), (0.16, 1.00)), ((0.84, 0.00), (0.16, 0.56)), ((0.40, 0.36), (0.86, 1.00))),
    "L": (((0.16, 0.00), (0.16, 1.00), (0.84, 1.00)),),
    "M": (((0.10, 1.00), (0.10, 0.00), (0.50, 0.62), (0.90, 0.00), (0.90, 1.00)),),
    "N": (((0.14, 1.00), (0.14, 0.00), (0.86, 1.00), (0.86, 0.00)),),
    "O": (
        (
            (0.34, 0.00),
            (0.66, 0.00),
            (0.88, 0.22),
            (0.88, 0.78),
            (0.66, 1.00),
            (0.34, 1.00),
            (0.12, 0.78),
            (0.12, 0.22),
            (0.34, 0.00),
        ),
    ),
    "P": (((0.16, 1.00), (0.16, 0.00), (0.66, 0.00), (0.86, 0.14), (0.86, 0.38), (0.66, 0.52), (0.16, 0.52)),),
    "Q": (
        (
            (0.34, 0.00),
            (0.66, 0.00),
            (0.88, 0.22),
            (0.88, 0.76),
            (0.66, 0.98),
            (0.34, 0.98),
            (0.12, 0.76),
            (0.12, 0.22),
            (0.34, 0.00),
        ),
        ((0.56, 0.70), (0.90, 1.00)),
    ),
    "R": (
        ((0.16, 1.00), (0.16, 0.00), (0.66, 0.00), (0.86, 0.14), (0.86, 0.38), (0.66, 0.52), (0.16, 0.52)),
        ((0.52, 0.52), (0.86, 1.00)),
    ),
    "S": (
        (
            (0.84, 0.16),
            (0.66, 0.00),
            (0.32, 0.00),
            (0.14, 0.14),
            (0.14, 0.34),
            (0.32, 0.46),
            (0.68, 0.54),
            (0.86, 0.68),
            (0.86, 0.86),
            (0.68, 1.00),
            (0.30, 1.00),
            (0.12, 0.84),
        ),
    ),
    "T": (((0.10, 0.00), (0.90, 0.00)), ((0.50, 0.00), (0.50, 1.00))),
    "U": (((0.14, 0.00), (0.14, 0.78), (0.34, 1.00), (0.66, 1.00), (0.86, 0.78), (0.86, 0.00)),),
    "V": (((0.10, 0.00), (0.50, 1.00), (0.90, 0.00)),),
    "W": (((0.06, 0.00), (0.28, 1.00), (0.50, 0.38), (0.72, 1.00), (0.94, 0.00)),),
    "X": (((0.12, 0.00), (0.88, 1.00)), ((0.88, 0.00), (0.12, 1.00))),
    "Y": (((0.12, 0.00), (0.50, 0.50), (0.88, 0.00)), ((0.50, 0.50), (0.50, 1.00))),
    "Z": (((0.12, 0.00), (0.88, 0.00), (0.12, 1.00), (0.88, 1.00)),),
    "0": (
        (
            (0.34, 0.00),
            (0.66, 0.00),
            (0.86, 0.20),
            (0.86, 0.80),
            (0.66, 1.00),
            (0.34, 1.00),
            (0.14, 0.80),
            (0.14, 0.20),
            (0.34, 0.00),
        ),
        ((0.24, 0.82), (0.76, 0.18)),
    ),
    "1": (((0.28, 0.18), (0.52, 0.00), (0.52, 1.00)), ((0.24, 1.00), (0.80, 1.00))),
    "2": (((0.16, 0.20), (0.34, 0.00), (0.68, 0.00), (0.86, 0.18), (0.86, 0.38), (0.14, 1.00), (0.88, 1.00)),),
    "3": (
        ((0.16, 0.14), (0.34, 0.00), (0.68, 0.00), (0.86, 0.16), (0.86, 0.34), (0.66, 0.48), (0.40, 0.48)),
        ((0.66, 0.48), (0.88, 0.62), (0.88, 0.84), (0.68, 1.00), (0.32, 1.00), (0.14, 0.86)),
    ),
    "4": (((0.70, 1.00), (0.70, 0.00), (0.12, 0.66), (0.90, 0.66)),),
    "5": (
        (
            (0.82, 0.00),
            (0.20, 0.00),
            (0.16, 0.44),
            (0.66, 0.44),
            (0.86, 0.58),
            (0.86, 0.84),
            (0.66, 1.00),
            (0.30, 1.00),
            (0.14, 0.86),
        ),
    ),
    "6": (
        (
            (0.80, 0.12),
            (0.64, 0.00),
            (0.34, 0.00),
            (0.14, 0.24),
            (0.14, 0.80),
            (0.34, 1.00),
            (0.68, 1.00),
            (0.86, 0.82),
            (0.86, 0.60),
            (0.68, 0.46),
            (0.14, 0.46),
        ),
    ),
    "7": (((0.14, 0.00), (0.88, 0.00), (0.38, 1.00)),),
    "8": (
        (
            (0.34, 0.48),
            (0.16, 0.34),
            (0.16, 0.14),
            (0.34, 0.00),
            (0.66, 0.00),
            (0.84, 0.14),
            (0.84, 0.34),
            (0.66, 0.48),
            (0.34, 0.48),
            (0.12, 0.64),
            (0.12, 0.84),
            (0.32, 1.00),
            (0.68, 1.00),
            (0.88, 0.84),
            (0.88, 0.64),
            (0.66, 0.48),
        ),
    ),
    "9": (
        (
            (0.86, 0.52),
            (0.32, 0.52),
            (0.14, 0.38),
            (0.14, 0.18),
            (0.32, 0.00),
            (0.68, 0.00),
            (0.86, 0.20),
            (0.86, 0.78),
            (0.66, 1.00),
            (0.34, 1.00),
            (0.18, 0.88),
        ),
    ),
    "-": (((0.20, 0.50), (0.80, 0.50)),),
    ".": (_DOT_LOW,),
    "/": (((0.18, 1.00), (0.82, 0.00)),),
    "'": (((0.52, 0.00), (0.46, 0.30)),),
    "!": (((0.50, 0.00), (0.50, 0.68)), _DOT_LOW),
    "&": (
        (
            (0.86, 0.64),
            (0.56, 1.00),
            (0.26, 1.00),
            (0.12, 0.82),
            (0.12, 0.64),
            (0.68, 0.30),
            (0.68, 0.12),
            (0.52, 0.00),
            (0.32, 0.00),
            (0.20, 0.14),
            (0.20, 0.32),
            (0.88, 1.00),
        ),
    ),
    ":": (_DOT_MID, _DOT_LOW),
    '"': (((0.36, 0.00), (0.32, 0.28)), ((0.66, 0.00), (0.62, 0.28))),
    "#": (
        ((0.34, 0.08), (0.28, 0.92)),
        ((0.70, 0.08), (0.64, 0.92)),
        ((0.12, 0.36), (0.88, 0.36)),
        ((0.12, 0.64), (0.88, 0.64)),
    ),
    "$": (
        (
            (0.82, 0.18),
            (0.66, 0.06),
            (0.34, 0.06),
            (0.16, 0.18),
            (0.16, 0.36),
            (0.34, 0.46),
            (0.66, 0.54),
            (0.84, 0.66),
            (0.84, 0.84),
            (0.66, 0.94),
            (0.32, 0.94),
            (0.14, 0.82),
        ),
        ((0.50, 0.00), (0.50, 1.00)),
    ),
    "%": (
        ((0.16, 0.96), (0.84, 0.04)),
        ((0.20, 0.16), (0.30, 0.06), (0.40, 0.16), (0.30, 0.26), (0.20, 0.16)),
        ((0.60, 0.84), (0.70, 0.74), (0.80, 0.84), (0.70, 0.94), (0.60, 0.84)),
    ),
    "(": (((0.66, 0.00), (0.40, 0.24), (0.34, 0.50), (0.40, 0.76), (0.66, 1.00)),),
    ")": (((0.34, 0.00), (0.60, 0.24), (0.66, 0.50), (0.60, 0.76), (0.34, 1.00)),),
    "*": (((0.50, 0.18), (0.50, 0.74)), ((0.24, 0.32), (0.76, 0.60)), ((0.76, 0.32), (0.24, 0.60))),
    "+": (((0.50, 0.22), (0.50, 0.78)), ((0.20, 0.50), (0.80, 0.50))),
    ",": (((0.52, 0.82), (0.52, 0.94), (0.40, 1.08)),),
    ";": (_DOT_MID, ((0.52, 0.80), (0.52, 0.92), (0.40, 1.06))),
    "<": (((0.78, 0.18), (0.22, 0.50), (0.78, 0.82)),),
    "=": (((0.18, 0.36), (0.82, 0.36)), ((0.18, 0.64), (0.82, 0.64))),
    ">": (((0.22, 0.18), (0.78, 0.50), (0.22, 0.82)),),
    "?": (((0.20, 0.20), (0.36, 0.02), (0.66, 0.02), (0.82, 0.18), (0.82, 0.36), (0.50, 0.54), (0.50, 0.68)), _DOT_LOW),
    "@": (
        (
            (0.68, 0.62),
            (0.56, 0.72),
            (0.40, 0.72),
            (0.32, 0.58),
            (0.32, 0.42),
            (0.42, 0.30),
            (0.62, 0.30),
            (0.68, 0.42),
            (0.68, 0.72),
            (0.84, 0.72),
            (0.88, 0.50),
            (0.82, 0.20),
            (0.64, 0.04),
            (0.36, 0.04),
            (0.14, 0.24),
            (0.12, 0.54),
            (0.20, 0.82),
            (0.40, 0.96),
            (0.72, 0.96),
        ),
    ),
    "[": (((0.66, 0.00), (0.34, 0.00), (0.34, 1.00), (0.66, 1.00)),),
    "\\": (((0.18, 0.00), (0.82, 1.00)),),
    "]": (((0.34, 0.00), (0.66, 0.00), (0.66, 1.00), (0.34, 1.00)),),
    "^": (((0.22, 0.36), (0.50, 0.02), (0.78, 0.36)),),
    "_": (((0.10, 1.00), (0.90, 1.00)),),
    "`": (((0.42, 0.00), (0.56, 0.26)),),
    "{": (((0.66, 0.00), (0.46, 0.08), (0.46, 0.42), (0.28, 0.50), (0.46, 0.58), (0.46, 0.92), (0.66, 1.00)),),
    "|": (((0.50, 0.00), (0.50, 1.00)),),
    "}": (((0.34, 0.00), (0.54, 0.08), (0.54, 0.42), (0.72, 0.50), (0.54, 0.58), (0.54, 0.92), (0.34, 1.00)),),
    "~": (((0.14, 0.56), (0.34, 0.36), (0.66, 0.64), (0.86, 0.44)),),
}

_PERSONAL_INLAY_CATALOG: Tuple[Dict[str, Any], ...] = (
    {
        "id": "none",
        "motif_id": "none",
        "short_label": "NONE",
        "label": "No Personal Inlay",
        "story": "Unmodified foreground layer silhouette.",
        "anchor_kind": "none",
        "min_bridge_mm": 0.0,
        "view_box": "0 0 64 64",
        "svg_path": "M 8 52 L 56 52 L 56 58 L 8 58 Z",
    },
    {
        "id": "family_dog",
        "motif_id": "family_dog",
        "short_label": "DOG",
        "label": "Loyal Family Dog",
        "story": "Seated companion with perked ear and raised tail welded continuously to the foreground ground sill.",
        "anchor_kind": "ground_sill",
        "min_bridge_mm": 1.4,
        "view_box": "0 0 64 64",
        "svg_path": (
            "M 8 52 L 20 52 C 15 47 13 39 16 32 C 17 29 20 30 20 33 C 19 38 20 43 23 45 "
            "C 24 37 28 31 33 28 L 33 20 L 36 12 L 41 18 C 44 18 47 20 48 22 L 53 23 "
            "C 55 24 55 28 52 29 L 47 30 C 46 36 45 44 45 52 L 56 52 L 56 58 L 8 58 Z"
        ),
    },
    {
        "id": "sleeping_cat",
        "motif_id": "sleeping_cat",
        "short_label": "CAT",
        "label": "Sleeping Window Cat",
        "story": "Curled resting feline silhouette with twin pointed ears anchored broadly along the lower sill.",
        "anchor_kind": "ground_sill",
        "min_bridge_mm": 1.4,
        "view_box": "0 0 64 64",
        "svg_path": (
            "M 8 52 L 13 52 C 11 47 13 41 18 40 C 20 34 27 30 35 32 C 37 32 39 33 40 34 "
            "L 42 25 L 46 31 L 49 31 L 52 25 L 54 34 C 56 38 55 45 51 52 L 56 52 L 56 58 L 8 58 Z"
        ),
    },
    {
        "id": "memorial_cardinal",
        "motif_id": "memorial_cardinal",
        "short_label": "CARDINAL",
        "label": "Memorial Cardinal",
        "story": "Crested songbird perched on a sturdy bough ligament fused into the foreground sill.",
        "anchor_kind": "perch_bough",
        "min_bridge_mm": 1.4,
        "view_box": "0 0 64 64",
        "svg_path": (
            "M 8 52 L 24 52 L 25 46 L 15 50 L 13 46 L 23 39 C 23 32 27 26 32 23 L 34 11 "
            "L 40 19 C 43 20 45 22 46 24 L 52 26 L 46 29 C 46 35 42 40 37 43 L 37 46 "
            "L 51 45 L 52 49 L 38 50 L 38 52 L 56 52 L 56 58 L 8 58 Z"
        ),
    },
    {
        "id": "nursery_moon",
        "motif_id": "nursery_moon",
        "short_label": "MOON",
        "label": "Nursery Crescent Moon",
        "story": "Cradled crescent moon nested inside a cloud plinth anchored continuously to the horizon sill.",
        "anchor_kind": "cradle_plinth",
        "min_bridge_mm": 1.4,
        "view_box": "0 0 64 64",
        "svg_path": (
            "M 8 52 L 17 52 C 16 47 19 43 24 43 C 20 35 21 23 28 16 C 34 10 43 10 47 13 "
            "C 48 15 47 17 44 17 C 37 17 31 22 31 30 C 31 37 36 42 43 42 C 47 42 51 45 50 52 "
            "L 56 52 L 56 58 L 8 58 Z"
        ),
    },
    {
        "id": "pine_crest",
        "motif_id": "pine_crest",
        "short_label": "PINE",
        "label": "Evergreen Pine Crest",
        "story": "Three-tier alpine evergreen silhouette rooted via a broad trunk plinth into the ground sill.",
        "anchor_kind": "ground_sill",
        "min_bridge_mm": 1.4,
        "view_box": "0 0 64 64",
        "svg_path": (
            "M 8 52 L 26 52 L 26 45 L 15 45 L 25 34 L 19 34 L 28 23 L 23 23 L 32 10 "
            "L 41 23 L 36 23 L 45 34 L 39 34 L 49 45 L 38 45 L 38 52 L 56 52 L 56 58 L 8 58 Z"
        ),
    },
)

_PATH_TOKEN_RE = re.compile(r"[MLHVCSQTAZmlhvcsqtaz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")
_XML_ATTRS_PAT = r'(?:"[^"]*"|\'[^\']*\'|[^>\'"])*'


def _xml_attr_escape(val: str) -> str:
    """Escape an unescaped string for safe interpolation inside double-quoted XML attributes."""
    return (
        str(val)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _sanitize_svg_layer_id(raw_id: str) -> str:
    """Normalize an L00 SVG group ID into a valid XML/CriCanvas identifier matching cricut:displayName 1:1."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(raw_id or "").strip()).strip("_")
    if not cleaned.startswith("L00"):
        cleaned = f"L00_{cleaned}" if cleaned else "L00_Base"
    return cleaned


def _cricut_quoted(val: str) -> str:
    """Wrap a native Cricut SVG attribute string in inner single quotes inside XML attribute quotes."""
    clean = (
        str(val)
        .replace("'", "")
        .replace('"', "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    return f"'{clean}'"


def _normalize_dedication_ascii(raw_text: Optional[str]) -> str:
    """Normalize dedication text into clean printable uppercase ASCII capped at 48 characters."""
    if raw_text is None:
        return ""
    norm = normalize_typographic_punctuation(str(raw_text))
    decomposed = unicodedata.normalize("NFKD", norm)
    ascii_chars: List[str] = []
    for ch in decomposed:
        if unicodedata.combining(ch):
            continue
        code = ord(ch)
        if ch in ("\t", "\n", "\r"):
            ascii_chars.append(" ")
        elif 0x20 <= code <= 0x7E:
            ascii_chars.append(ch.upper())
    collapsed = " ".join("".join(ascii_chars).strip().split())
    return collapsed[:MAX_HEIRLOOM_DEDICATION_LEN]


def _lookup_glyph_strokes(ch: str) -> Optional[GlyphDef]:
    """Return normalized single-stroke polylines for a printable ASCII character, or None for space."""
    if ch == " ":
        return None
    up = ch.upper()
    if up in _SINGLE_STROKE_GLYPHS:
        return _SINGLE_STROKE_GLYPHS[up]
    return _SINGLE_STROKE_GLYPHS["-"]


def _wrap_dedication_lines(text: str, max_chars_per_line: int = 24) -> List[str]:
    """Split dedication text cleanly into 1 or 2 balanced centered lines without dropping characters."""
    if len(text) <= max_chars_per_line:
        return [text]
    mid = len(text) // 2
    best_split: Optional[int] = None
    best_dist = len(text) + 1
    for idx, ch in enumerate(text):
        if ch == " " and 4 <= idx <= len(text) - 4:
            left_len = idx
            right_len = len(text) - idx - 1
            if left_len <= max_chars_per_line + 4 and right_len <= max_chars_per_line + 4:
                dist = abs(idx - mid)
                if dist < best_dist:
                    best_dist = dist
                    best_split = idx
    if best_split is not None:
        return [text[:best_split].strip(), text[best_split + 1 :].strip()]
    cut = min(max_chars_per_line, max(1, (len(text) + 1) // 2))
    return [text[:cut], text[cut:]]


def _render_text_line_polylines_mm(
    line: str,
    cx_mm: float,
    top_y_mm: float,
    cap_h_mm: float,
    cell_w_mm: float,
    tracking_mm: float,
) -> List[List[Tuple[float, float]]]:
    """Convert a single uppercase ASCII line into centered millimeter polylines."""
    if not line:
        return []
    n = len(line)
    total_w = n * cell_w_mm + max(0, n - 1) * tracking_mm
    start_x = cx_mm - 0.5 * total_w
    polylines: List[List[Tuple[float, float]]] = []
    for idx, ch in enumerate(line):
        glyph = _lookup_glyph_strokes(ch)
        if glyph is None:
            continue
        gx0 = start_x + idx * (cell_w_mm + tracking_mm)
        for stroke in glyph:
            pts = [(gx0 + px * cell_w_mm, top_y_mm + py * cap_h_mm) for px, py in stroke]
            if len(pts) >= 2:
                polylines.append(pts)
    return polylines


def _build_colophon_polylines_mm(
    dedication: str,
    cx_mm: float,
    cy_mm: float,
    max_w_mm: float,
    max_h_mm: float,
) -> List[List[Tuple[float, float]]]:
    """Synthesize centered single-stroke dedication + double-hairline VIBECUT HEIRLOOM colophon polylines in mm."""
    lines = _wrap_dedication_lines(dedication, max_chars_per_line=24)
    header_text = "VIBECUT HEIRLOOM"

    ded_cap_h = 3.8 if len(lines) == 1 else 3.2
    ded_cell_w = ded_cap_h * 0.68
    ded_track = ded_cap_h * 0.26
    ded_line_gap = ded_cap_h * 0.52

    hdr_cap_h = 1.95
    hdr_cell_w = hdr_cap_h * 0.70
    hdr_track = hdr_cap_h * 0.36

    max_ded_chars = max(len(ln) for ln in lines)
    ded_span_w = max_ded_chars * ded_cell_w + max(0, max_ded_chars - 1) * ded_track
    hdr_span_w = len(header_text) * hdr_cell_w + (len(header_text) - 1) * hdr_track
    rule_w = max(ded_span_w + 6.0, hdr_span_w + 10.0, 38.0)
    rule_double_gap = 0.75

    ded_block_h = len(lines) * ded_cap_h + max(0, len(lines) - 1) * ded_line_gap
    gap_top_hdr = 1.6
    gap_hdr_ded = 2.2
    gap_ded_bot = 2.2
    total_h = rule_double_gap + gap_top_hdr + hdr_cap_h + gap_hdr_ded + ded_block_h + gap_ded_bot + rule_double_gap

    scale = min(1.0, max_w_mm / max(rule_w, 1e-3), max_h_mm / max(total_h, 1e-3))
    scale = max(scale, 0.15)

    ded_cap_h *= scale
    ded_cell_w *= scale
    ded_track *= scale
    ded_line_gap *= scale
    hdr_cap_h *= scale
    hdr_cell_w *= scale
    hdr_track *= scale
    rule_w *= scale
    rule_double_gap *= scale
    gap_top_hdr *= scale
    gap_hdr_ded *= scale
    gap_ded_bot *= scale
    total_h *= scale

    y_cursor = cy_mm - 0.5 * total_h
    rx0 = cx_mm - 0.5 * rule_w
    rx1 = cx_mm + 0.5 * rule_w

    polylines: List[List[Tuple[float, float]]] = []
    # Top double-hairline colophon rule
    polylines.append([(rx0, y_cursor), (rx1, y_cursor)])
    y_cursor += rule_double_gap
    polylines.append([(rx0 + 2.0 * scale, y_cursor), (rx1 - 2.0 * scale, y_cursor)])

    # Centered VIBECUT HEIRLOOM archival header
    y_cursor += gap_top_hdr
    polylines.extend(
        _render_text_line_polylines_mm(header_text, cx_mm, y_cursor, hdr_cap_h, hdr_cell_w, hdr_track)
    )
    y_cursor += hdr_cap_h + gap_hdr_ded

    # Centered user dedication engraving line(s)
    for idx, ln in enumerate(lines):
        polylines.extend(
            _render_text_line_polylines_mm(ln, cx_mm, y_cursor, ded_cap_h, ded_cell_w, ded_track)
        )
        y_cursor += ded_cap_h
        if idx + 1 < len(lines):
            y_cursor += ded_line_gap

    # Bottom double-hairline colophon rule with central diamond hallmark
    y_cursor += gap_ded_bot
    dm = 0.85 * scale
    gap_mid = 2.2 * scale
    polylines.append([(rx0 + 2.0 * scale, y_cursor), (cx_mm - gap_mid, y_cursor)])
    polylines.append([(cx_mm + gap_mid, y_cursor), (rx1 - 2.0 * scale, y_cursor)])
    polylines.append(
        [
            (cx_mm - dm, y_cursor + 0.5 * rule_double_gap),
            (cx_mm, y_cursor + 0.5 * rule_double_gap - dm),
            (cx_mm + dm, y_cursor + 0.5 * rule_double_gap),
            (cx_mm, y_cursor + 0.5 * rule_double_gap + dm),
            (cx_mm - dm, y_cursor + 0.5 * rule_double_gap),
        ]
    )
    y_cursor += rule_double_gap
    polylines.append([(rx0, y_cursor), (rx1, y_cursor)])
    return polylines


def _polylines_mm_to_svg_d_pt(polylines_mm: Sequence[Sequence[Tuple[float, float]]]) -> str:
    """Format millimeter polylines into a PostScript-point SVG path d attribute."""
    parts: List[str] = []
    for stroke in polylines_mm:
        if len(stroke) < 2:
            continue
        x0, y0 = stroke[0]
        parts.append(f"M {x0 * PT_PER_MM:.3f} {y0 * PT_PER_MM:.3f}")
        for x, y in stroke[1:]:
            parts.append(f"L {x * PT_PER_MM:.3f} {y * PT_PER_MM:.3f}")
    return " ".join(parts)


def _split_svg_subpaths_and_sample_mm(d_pt: str) -> List[Tuple[str, List[Tuple[float, float]], float]]:
    """Split an SVG path d string (in pt) into closed/open subpaths with sampled mm rings and signed shoelace area."""
    tokens = _PATH_TOKEN_RE.findall(d_pt or "")
    if not tokens:
        return []

    subpaths_tokens: List[List[str]] = []
    cur_toks: List[str] = []
    for tok in tokens:
        if tok in ("M", "m") and cur_toks:
            subpaths_tokens.append(cur_toks)
            cur_toks = [tok]
        else:
            cur_toks.append(tok)
    if cur_toks:
        subpaths_tokens.append(cur_toks)

    results: List[Tuple[str, List[Tuple[float, float]], float]] = []
    cx = 0.0
    cy = 0.0
    for stoks in subpaths_tokens:
        pts_pt: List[Tuple[float, float]] = []
        i = 0
        cmd = "M"
        sx = cx
        sy = cy
        prev_ctrl: Optional[Tuple[float, float]] = None

        def _next_float() -> float:
            nonlocal i
            val = float(stoks[i])
            i += 1
            return val

        while i < len(stoks):
            tok = stoks[i]
            if len(tok) == 1 and tok.isalpha():
                cmd = tok
                i += 1
                if cmd in ("Z", "z"):
                    if pts_pt and (abs(cx - sx) > 1e-6 or abs(cy - sy) > 1e-6):
                        pts_pt.append((sx, sy))
                    cx, cy = sx, sy
                    prev_ctrl = None
                    continue
            if cmd == "M":
                cx, cy = _next_float(), _next_float()
                sx, sy = cx, cy
                pts_pt.append((cx, cy))
                cmd = "L"
                prev_ctrl = None
            elif cmd == "m":
                cx += _next_float()
                cy += _next_float()
                sx, sy = cx, cy
                pts_pt.append((cx, cy))
                cmd = "l"
                prev_ctrl = None
            elif cmd == "L":
                cx, cy = _next_float(), _next_float()
                pts_pt.append((cx, cy))
                prev_ctrl = None
            elif cmd == "l":
                cx += _next_float()
                cy += _next_float()
                pts_pt.append((cx, cy))
                prev_ctrl = None
            elif cmd == "H":
                cx = _next_float()
                pts_pt.append((cx, cy))
                prev_ctrl = None
            elif cmd == "h":
                cx += _next_float()
                pts_pt.append((cx, cy))
                prev_ctrl = None
            elif cmd == "V":
                cy = _next_float()
                pts_pt.append((cx, cy))
                prev_ctrl = None
            elif cmd == "v":
                cy += _next_float()
                pts_pt.append((cx, cy))
                prev_ctrl = None
            elif cmd in ("C", "c"):
                rel = cmd == "c"
                x1 = (cx if rel else 0.0) + _next_float()
                y1 = (cy if rel else 0.0) + _next_float()
                x2 = (cx if rel else 0.0) + _next_float()
                y2 = (cy if rel else 0.0) + _next_float()
                x3 = (cx if rel else 0.0) + _next_float()
                y3 = (cy if rel else 0.0) + _next_float()
                p0x, p0y = cx, cy
                for step in range(1, 13):
                    t = step / 12.0
                    mt = 1.0 - t
                    bx = (mt ** 3) * p0x + 3 * (mt ** 2) * t * x1 + 3 * mt * (t ** 2) * x2 + (t ** 3) * x3
                    by = (mt ** 3) * p0y + 3 * (mt ** 2) * t * y1 + 3 * mt * (t ** 2) * y2 + (t ** 3) * y3
                    pts_pt.append((bx, by))
                cx, cy = x3, y3
                prev_ctrl = (x2, y2)
            elif cmd in ("S", "s"):
                rel = cmd == "s"
                if prev_ctrl is not None:
                    x1 = 2.0 * cx - prev_ctrl[0]
                    y1 = 2.0 * cy - prev_ctrl[1]
                else:
                    x1, y1 = cx, cy
                x2 = (cx if rel else 0.0) + _next_float()
                y2 = (cy if rel else 0.0) + _next_float()
                x3 = (cx if rel else 0.0) + _next_float()
                y3 = (cy if rel else 0.0) + _next_float()
                p0x, p0y = cx, cy
                for step in range(1, 13):
                    t = step / 12.0
                    mt = 1.0 - t
                    bx = (mt ** 3) * p0x + 3 * (mt ** 2) * t * x1 + 3 * mt * (t ** 2) * x2 + (t ** 3) * x3
                    by = (mt ** 3) * p0y + 3 * (mt ** 2) * t * y1 + 3 * mt * (t ** 2) * y2 + (t ** 3) * y3
                    pts_pt.append((bx, by))
                cx, cy = x3, y3
                prev_ctrl = (x2, y2)
            elif cmd in ("Q", "q"):
                rel = cmd == "q"
                x1 = (cx if rel else 0.0) + _next_float()
                y1 = (cy if rel else 0.0) + _next_float()
                x2 = (cx if rel else 0.0) + _next_float()
                y2 = (cy if rel else 0.0) + _next_float()
                p0x, p0y = cx, cy
                for step in range(1, 11):
                    t = step / 10.0
                    mt = 1.0 - t
                    bx = (mt ** 2) * p0x + 2 * mt * t * x1 + (t ** 2) * x2
                    by = (mt ** 2) * p0y + 2 * mt * t * y1 + (t ** 2) * y2
                    pts_pt.append((bx, by))
                cx, cy = x2, y2
                prev_ctrl = (x1, y1)
            elif cmd in ("T", "t"):
                rel = cmd == "t"
                x1 = (2.0 * cx - prev_ctrl[0]) if prev_ctrl is not None else cx
                y1 = (2.0 * cy - prev_ctrl[1]) if prev_ctrl is not None else cy
                x2 = (cx if rel else 0.0) + _next_float()
                y2 = (cy if rel else 0.0) + _next_float()
                p0x, p0y = cx, cy
                for step in range(1, 11):
                    t = step / 10.0
                    mt = 1.0 - t
                    bx = (mt ** 2) * p0x + 2 * mt * t * x1 + (t ** 2) * x2
                    by = (mt ** 2) * p0y + 2 * mt * t * y1 + (t ** 2) * y2
                    pts_pt.append((bx, by))
                cx, cy = x2, y2
                prev_ctrl = (x1, y1)
            elif cmd in ("A", "a"):
                rel = cmd == "a"
                for _ in range(5):
                    _ = _next_float()
                x2 = (cx if rel else 0.0) + _next_float()
                y2 = (cy if rel else 0.0) + _next_float()
                pts_pt.append((x2, y2))
                cx, cy = x2, y2
                prev_ctrl = None
            else:
                _ = _next_float()
                prev_ctrl = None

        pts_mm = [(x * MM_PER_PT, y * MM_PER_PT) for x, y in pts_pt]
        signed_area = _shoelace_signed_area(pts_mm)
        sub_str = " ".join(stoks)
        if stoks and stoks[0] == "m" and pts_pt:
            tail_prefix = "l " if (len(stoks) > 3 and not stoks[3].isalpha()) else ""
            sub_str = f"M {pts_pt[0][0]:.3f} {pts_pt[0][1]:.3f} {tail_prefix}" + " ".join(stoks[3:])
            sub_str = sub_str.strip()
        results.append((sub_str, pts_mm, signed_area))
    return results


def _shoelace_signed_area(pts: Sequence[Tuple[float, float]]) -> float:
    """Compute signed shoelace polygon area (>0 CW in +y-down SVG screen coords, <0 CCW)."""
    if len(pts) < 3:
        return 0.0
    acc = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        acc += x0 * y1 - x1 * y0
    return 0.5 * acc


def _build_valid_sheet_polygon(
    outer_ring_mm: Sequence[Tuple[float, float]],
    hole_rings_mm: Sequence[Sequence[Tuple[float, float]]],
) -> Polygon:
    """Construct a valid Shapely Polygon (or largest component) for L00 minus existing holes."""
    holes = [list(hr) for hr in hole_rings_mm if len(hr) >= 3]
    poly = Polygon(list(outer_ring_mm), holes=holes)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    return poly


def _build_capsule_hole_subpath_pt(
    cx_mm: float,
    cy_mm: float,
    ux: float,
    uy: float,
    width_mm: float = KEEPSAKE_SLOT_WIDTH_MM,
    length_mm: float = KEEPSAKE_SLOT_LENGTH_MM,
    target_area_sign: float = -1.0,
) -> Tuple[str, List[Tuple[float, float]]]:
    """Synthesize a smooth 45-degree stadium/capsule hole subpath in pt using quarter-circle cubic Beziers."""
    mag = math.hypot(ux, uy)
    ux, uy = ux / mag, uy / mag
    nx, ny = -uy, ux

    radius = 0.5 * float(width_mm)
    half_straight = max(0.5, 0.5 * (float(length_mm) - float(width_mm)))
    kr = _BEZIER_QUARTER_CIRCLE_K * radius

    if target_area_sign > 0:
        nx, ny = -nx, -ny

    p_start = (cx_mm - radius * nx, cy_mm - radius * ny)
    a1 = (cx_mm - half_straight * ux - radius * nx, cy_mm - half_straight * uy - radius * ny)
    a_tip = (cx_mm - (half_straight + radius) * ux, cy_mm - (half_straight + radius) * uy)
    a2 = (cx_mm - half_straight * ux + radius * nx, cy_mm - half_straight * uy + radius * ny)
    b1 = (cx_mm + half_straight * ux + radius * nx, cy_mm + half_straight * uy + radius * ny)
    b_tip = (cx_mm + (half_straight + radius) * ux, cy_mm + (half_straight + radius) * uy)
    b2 = (cx_mm + half_straight * ux - radius * nx, cy_mm + half_straight * uy - radius * ny)

    def _fmt_pt(p: Tuple[float, float]) -> str:
        return f"{p[0] * PT_PER_MM:.3f} {p[1] * PT_PER_MM:.3f}"

    def _straight_cubic(p0: Tuple[float, float], p1: Tuple[float, float]) -> str:
        c1 = (p0[0] + (p1[0] - p0[0]) / 3.0, p0[1] + (p1[1] - p0[1]) / 3.0)
        c2 = (p0[0] + 2.0 * (p1[0] - p0[0]) / 3.0, p0[1] + 2.0 * (p1[1] - p0[1]) / 3.0)
        return f"C {_fmt_pt(c1)} {_fmt_pt(c2)} {_fmt_pt(p1)}"

    cp_a1 = (a1[0] - kr * ux, a1[1] - kr * uy)
    cp_at1 = (a_tip[0] - kr * nx, a_tip[1] - kr * ny)
    cp_at2 = (a_tip[0] + kr * nx, a_tip[1] + kr * ny)
    cp_a2 = (a2[0] - kr * ux, a2[1] - kr * uy)

    cp_b1 = (b1[0] + kr * ux, b1[1] + kr * uy)
    cp_bt1 = (b_tip[0] + kr * nx, b_tip[1] + kr * ny)
    cp_bt2 = (b_tip[0] - kr * nx, b_tip[1] - kr * ny)
    cp_b2 = (b2[0] + kr * ux, b2[1] + kr * uy)

    d_parts = [
        f"M {_fmt_pt(p_start)}",
        _straight_cubic(p_start, a1),
        f"C {_fmt_pt(cp_a1)} {_fmt_pt(cp_at1)} {_fmt_pt(a_tip)}",
        f"C {_fmt_pt(cp_at2)} {_fmt_pt(cp_a2)} {_fmt_pt(a2)}",
        _straight_cubic(a2, b1),
        f"C {_fmt_pt(cp_b1)} {_fmt_pt(cp_bt1)} {_fmt_pt(b_tip)}",
        f"C {_fmt_pt(cp_bt2)} {_fmt_pt(cp_b2)} {_fmt_pt(b2)}",
        _straight_cubic(b2, p_start),
        "Z",
    ]
    d_subpath = " ".join(d_parts)
    _, sampled_mm, _ = _split_svg_subpaths_and_sample_mm(d_subpath)[0]
    return d_subpath, sampled_mm


def _plan_keepsake_pocket_slots(
    outer_ring_mm: Sequence[Tuple[float, float]],
    existing_holes_mm: Sequence[Sequence[Tuple[float, float]]],
    outer_area_sign: float,
) -> Tuple[List[str], List[List[Tuple[float, float]]], Tuple[float, float], float]:
    """Position 4 diagonal 45-degree corner capsule tuck-slots inside L00 with signed >= 10 mm edge margin."""
    outer_only_poly = _build_valid_sheet_polygon(outer_ring_mm, ())
    safe_outer_zone = outer_only_poly.buffer(-(KEEPSAKE_MIN_EDGE_MARGIN_MM + 0.05))
    if safe_outer_zone.is_empty:
        raise ValueError("L00 backplate lacks interior room for >= 10.0 mm keepsake pocket edge margins.")
    existing_hole_polys = [Polygon(hr).buffer(0) for hr in existing_holes_mm if len(hr) >= 3]

    x0, y0, x1, y1 = outer_only_poly.bounds
    w_mm = x1 - x0
    h_mm = y1 - y0
    rep_pt = safe_outer_zone.centroid
    if not safe_outer_zone.covers(rep_pt):
        rep_pt = safe_outer_zone.representative_point()
    cx0, cy0 = float(rep_pt.x), float(rep_pt.y)
    # Keep centered symmetry whenever L00 bbox center sits comfortably inside safe_outer_zone
    bbox_cx, bbox_cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    if safe_outer_zone.covers(Polygon([(bbox_cx - 1, bbox_cy - 1), (bbox_cx + 1, bbox_cy - 1), (bbox_cx + 1, bbox_cy + 1), (bbox_cx - 1, bbox_cy + 1)])):
        cx0, cy0 = bbox_cx, bbox_cy

    inv_rt2 = 1.0 / math.sqrt(2.0)
    radius = 0.5 * KEEPSAKE_SLOT_WIDTH_MM
    half_straight = 0.5 * (KEEPSAKE_SLOT_LENGTH_MM - KEEPSAKE_SLOT_WIDTH_MM)
    slot_ext_xy = half_straight * inv_rt2 + radius

    safe_margin_target = KEEPSAKE_MIN_EDGE_MARGIN_MM + 0.6
    max_dx = 0.5 * w_mm - safe_margin_target - slot_ext_xy
    max_dy = 0.5 * h_mm - safe_margin_target - slot_ext_xy
    if max_dx < slot_ext_xy + 1.5 or max_dy < slot_ext_xy + 1.5:
        raise ValueError(
            f"L00 backplate ({w_mm:.1f} x {h_mm:.1f} mm) is too small for 4 keepsake tuck-slots with >= 10 mm margins."
        )

    pref_holder_w = KEEPSAKE_HOLDER_W_MM
    pref_holder_h = KEEPSAKE_HOLDER_H_MM
    if w_mm > h_mm and (0.5 * h_mm - safe_margin_target) < 0.5 * KEEPSAKE_HOLDER_H_MM:
        pref_holder_w, pref_holder_h = KEEPSAKE_HOLDER_H_MM, KEEPSAKE_HOLDER_W_MM

    pref_dx = 0.5 * pref_holder_w - 3.0
    pref_dy = 0.5 * pref_holder_h - 3.0
    dx = min(pref_dx, max_dx)
    dy = min(pref_dy, max_dy)

    target_hole_sign = -1.0 if outer_area_sign >= 0.0 else 1.0
    corner_specs = (
        (-1.0, -1.0, inv_rt2, -inv_rt2),
        (1.0, -1.0, inv_rt2, inv_rt2),
        (1.0, 1.0, inv_rt2, -inv_rt2),
        (-1.0, 1.0, inv_rt2, inv_rt2),
    )

    slot_subpaths: List[str] = []
    slot_rings_mm: List[List[Tuple[float, float]]] = []
    min_edge_clear = 0.0
    certified = False
    for _ in range(22):
        slot_subpaths = []
        slot_rings_mm = []
        slot_polys: List[Polygon] = []
        for sx, sy, ux, uy in corner_specs:
            scx = cx0 + sx * dx
            scy = cy0 + sy * dy
            d_sub, ring_mm = _build_capsule_hole_subpath_pt(
                scx,
                scy,
                ux,
                uy,
                width_mm=KEEPSAKE_SLOT_WIDTH_MM,
                length_mm=KEEPSAKE_SLOT_LENGTH_MM,
                target_area_sign=target_hole_sign,
            )
            slot_subpaths.append(d_sub)
            slot_rings_mm.append(ring_mm)
            slot_polys.append(Polygon(ring_mm).buffer(0))

        all_inside_outer = all(safe_outer_zone.covers(sp) for sp in slot_polys)
        min_inter_slot = min(
            slot_polys[i].distance(slot_polys[j])
            for i in range(len(slot_polys))
            for j in range(i + 1, len(slot_polys))
        )
        min_hole_gap = (
            min(sp.distance(hp) for sp in slot_polys for hp in existing_hole_polys)
            if existing_hole_polys
            else float("inf")
        )
        if all_inside_outer and min_inter_slot >= 2.2 and min_hole_gap >= 2.2:
            min_edge_clear = min(outer_only_poly.exterior.distance(sp) for sp in slot_polys)
            certified = True
            break
        dx *= 0.90
        dy *= 0.90
        if dx < slot_ext_xy + 1.15 or dy < slot_ext_xy + 1.15:
            break

    if not certified:
        raise ValueError(
            "L00 silhouette cannot fit 4 keepsake tuck-slots with >= 10.0 mm outer margins and >= 2.2 mm peel necks."
        )

    holder_dims = (round(2.0 * (dx + 3.0), 2), round(2.0 * (dy + 3.0), 2))
    return slot_subpaths, slot_rings_mm, holder_dims, round(min_edge_clear, 3)


def _ensure_root_cricut_xmlns(svg_text: str) -> str:
    """Ensure root <svg> tag declares xmlns:cricut without touching width, height, or viewBox."""
    m = re.search(rf"<svg\b{_XML_ATTRS_PAT}>", svg_text, flags=re.DOTALL)
    if not m:
        raise ValueError("Input svg_text does not contain a root <svg> element.")
    svg_open = m.group(0)
    if "xmlns:cricut=" in svg_open:
        return svg_text
    close_idx = svg_open.rfind(">")
    insert_pos = close_idx - 1 if svg_open.endswith("/>") else close_idx
    upgraded_open = (
        svg_open[:insert_pos]
        + f' xmlns:cricut="{CRICUT_NS_URI}"'
        + svg_open[insert_pos:]
    )
    return svg_text[: m.start()] + upgraded_open + svg_text[m.end() :]


def _find_l00_group_span(svg_text: str) -> Tuple[int, int, str, str]:
    """Locate the exact character span [start, end) and unescaped group ID of the top-level L00 <g> block."""
    g_open_re = re.compile(
        rf'<g\b{_XML_ATTRS_PAT}\bid=(["\'])((?:L00).*?)\1{_XML_ATTRS_PAT}>',
        flags=re.DOTALL,
    )
    m = g_open_re.search(svg_text)
    if not m:
        raise ValueError("Could not locate an L00 <g id='L00...'> layer in svg_text.")
    gid = html.unescape(m.group(2))
    start_idx = m.start()
    if m.group(0).rstrip().endswith("/>"):
        raise ValueError(f"L00 group {gid!r} is self-closing and contains no cut <path>.")

    tag_re = re.compile(rf"</?g\b{_XML_ATTRS_PAT}>", flags=re.DOTALL)
    depth = 0
    end_idx = -1
    for tm in tag_re.finditer(svg_text, start_idx):
        tok = tm.group(0)
        if tok.startswith("</g"):
            depth -= 1
            if depth == 0:
                end_idx = tm.end()
                break
        elif not tok.rstrip().endswith("/>"):
            depth += 1
    if end_idx < 0:
        raise ValueError(f"Unclosed L00 <g id={gid!r}> element in svg_text.")
    return start_idx, end_idx, gid, svg_text[start_idx:end_idx]


def _extract_attr(tag_text: str, attr_name: str, default: str = "") -> str:
    """Extract and XML-unescape an attribute value from a single start/self-closing tag string."""
    m = re.search(rf'\b{re.escape(attr_name)}=(["\'])(.*?)\1', tag_text, flags=re.DOTALL)
    return html.unescape(m.group(2)) if m else default


def inject_heirloom_l00_backplate(
    svg_text: str,
    dedication_text: Optional[str] = None,
    keepsake_pocket: bool = False,
    pen_hex: str = "#000101",
) -> Tuple[str, Dict[str, Any]]:
    """Augment L00 of a 1:1 Joy Xtra SVG with a Fine-Point Pen colophon engraving and/or 4-corner keepsake pocket slots."""
    if not isinstance(svg_text, str) or "<svg" not in svg_text:
        raise ValueError("svg_text must be a valid compiled SVG string.")
    try:
        ET.fromstring(svg_text)
    except ET.ParseError as exc:
        raise ValueError(f"svg_text is not well-formed XML: {exc}") from exc

    svg_head_m = re.search(rf"<svg\b{_XML_ATTRS_PAT}>", svg_text, flags=re.DOTALL)
    if not svg_head_m:
        raise ValueError("Missing root <svg> tag.")
    svg_head = svg_head_m.group(0)
    vb_str = _extract_attr(svg_head, "viewBox")
    w_attr = _extract_attr(svg_head, "width")
    h_attr = _extract_attr(svg_head, "height")
    if vb_str:
        try:
            vb_nums = [float(x) for x in vb_str.replace(",", " ").split() if x]
        except ValueError as exc:
            raise ValueError(f"Malformed SVG viewBox: {vb_str!r}") from exc
        if len(vb_nums) != 4 or not all(math.isfinite(v) for v in vb_nums) or vb_nums[2] <= 0.0 or vb_nums[3] <= 0.0:
            raise ValueError(f"Malformed SVG viewBox: {vb_str!r}")
        compiled_w_mm = round(vb_nums[2] * MM_PER_PT, 4)
        compiled_h_mm = round(vb_nums[3] * MM_PER_PT, 4)
    elif w_attr.endswith("mm") and h_attr.endswith("mm"):
        try:
            w_f = float(w_attr[:-2])
            h_f = float(h_attr[:-2])
        except ValueError as exc:
            raise ValueError(f"Malformed SVG width/height: {w_attr!r}, {h_attr!r}") from exc
        if not (math.isfinite(w_f) and math.isfinite(h_f) and w_f > 0.0 and h_f > 0.0):
            raise ValueError(f"SVG width/height must be finite positive mm, got ({w_attr!r}, {h_attr!r}).")
        compiled_w_mm = round(w_f, 4)
        compiled_h_mm = round(h_f, 4)
    else:
        raise ValueError("SVG must specify a viewBox or millimeter width/height attributes.")

    if w_attr.endswith("mm") and h_attr.endswith("mm"):
        try:
            w_f2 = float(w_attr[:-2])
            h_f2 = float(h_attr[:-2])
        except ValueError as exc:
            raise ValueError(f"Malformed SVG width/height: {w_attr!r}, {h_attr!r}") from exc
        if not (math.isfinite(w_f2) and math.isfinite(h_f2) and w_f2 > 0.0 and h_f2 > 0.0):
            raise ValueError(f"SVG width/height must be finite positive mm, got ({w_attr!r}, {h_attr!r}).")
        compiled_dims_mm = (round(w_f2, 4), round(h_f2, 4))
    else:
        compiled_dims_mm = (compiled_w_mm, compiled_h_mm)

    clean_ded = _normalize_dedication_ascii(dedication_text)
    pen_name, snapped_pen_hex = snap_to_joy_xtra_pen_hex(pen_hex)
    want_dedication = bool(clean_ded)
    want_pocket = bool(keepsake_pocket)

    g_start, g_end, raw_gid, l00_block = _find_l00_group_span(svg_text)

    if not want_dedication and not want_pocket:
        return svg_text, {
            "applied": False,
            "l00_group_id": raw_gid,
            "dedication_applied": False,
            "dedication_text": None,
            "pen_name": pen_name,
            "pen_hex": snapped_pen_hex,
            "pen_stroke_width_pt": JOY_XTRA_FINE_PEN_WIDTH_PT,
            "pen_vertex_count": 0,
            "min_pen_cut_clearance_mm": None,
            "draw_before_cut": True,
            "keepsake_pocket_applied": False,
            "keepsake_slot_count": 0,
            "keepsake_slot_width_mm": KEEPSAKE_SLOT_WIDTH_MM,
            "keepsake_slot_length_mm": KEEPSAKE_SLOT_LENGTH_MM,
            "keepsake_holder_size_mm": (0.0, 0.0),
            "min_slot_edge_margin_mm": None,
            "inner_holes_before_outer": True,
            "compiled_dims_mm": compiled_dims_mm,
        }

    is_pen_group = raw_gid.endswith("_PenGroup")
    raw_base_id = raw_gid[: -len("_PenGroup")] if is_pen_group else raw_gid
    base_id = _sanitize_svg_layer_id(raw_base_id)

    path_re = re.compile(rf"<path\b{_XML_ATTRS_PAT}/?>", flags=re.DOTALL)
    path_tags = list(path_re.finditer(l00_block))
    if not path_tags:
        raise ValueError(f"L00 group {raw_gid!r} contains no <path> geometry.")

    cut_tag_text: Optional[str] = None
    existing_pen_subgroups: List[Tuple[str, str]] = []
    if is_pen_group:
        escaped_base_xml = _xml_attr_escape(raw_base_id)
        cut_g_m = re.search(
            rf'<g\b{_XML_ATTRS_PAT}\bid=["\'](?:{re.escape(raw_base_id)}|{re.escape(escaped_base_xml)}|{re.escape(base_id)})_Cut["\']{_XML_ATTRS_PAT}>(.*?)</g>',
            l00_block,
            flags=re.DOTALL,
        )
        if cut_g_m:
            pm = path_re.search(cut_g_m.group(1))
            if pm:
                cut_tag_text = pm.group(0)
        for pen_gm in re.finditer(
            rf'<g\b{_XML_ATTRS_PAT}\bid=["\'](?:{re.escape(raw_base_id)}|{re.escape(escaped_base_xml)}|{re.escape(base_id)})_Pen_#?([0-9A-Fa-f]{{6}})["\']{_XML_ATTRS_PAT}>(.*?)</g>',
            l00_block,
            flags=re.DOTALL,
        ):
            _, snapped_existing_hex = snap_to_joy_xtra_pen_hex(f"#{pen_gm.group(1).upper()}")
            p_hex_clean = snapped_existing_hex.lstrip("#").upper()
            p_ds = []
            for pm in path_re.finditer(pen_gm.group(2)):
                ptag = pm.group(0)
                # Skip previously injected heirloom colophon paths so re-invocation is strictly idempotent.
                if _extract_attr(ptag, "data-heirloom-colophon") == "1":
                    continue
                d_val = _extract_attr(ptag, "d").strip()
                if d_val:
                    p_ds.append(d_val)
            if p_ds:
                existing_pen_subgroups.append((p_hex_clean, " ".join(p_ds)))
    if cut_tag_text is None:
        for pm in path_tags:
            t_str = pm.group(0)
            out_t = _extract_attr(t_str, "cricut:layerOutputType").replace("'", "").strip().lower()
            fill_v = _extract_attr(t_str, "fill").strip().lower()
            if out_t == "draw" or (fill_v == "none" and _extract_attr(t_str, "stroke")):
                continue
            cut_tag_text = t_str
            break
    if cut_tag_text is None:
        raise ValueError(f"Could not locate L00 cut <path> inside {raw_gid!r}.")

    cut_fill = _extract_attr(cut_tag_text, "fill") or "#F6F1E3"
    cut_stroke = _extract_attr(cut_tag_text, "stroke")
    cut_stroke_w = _extract_attr(cut_tag_text, "stroke-width")
    cut_extra_stroke_attrs = ""
    if cut_stroke:
        cut_extra_stroke_attrs += f' stroke="{_xml_attr_escape(cut_stroke)}"'
    if cut_stroke_w:
        cut_extra_stroke_attrs += f' stroke-width="{_xml_attr_escape(cut_stroke_w)}"'

    prev_slot_count_str = _extract_attr(cut_tag_text, "data-heirloom-keepsake-slots")
    prev_slot_count = int(prev_slot_count_str) if prev_slot_count_str.isdigit() else 0

    cut_d_orig = _extract_attr(cut_tag_text, "d")
    parsed_subpaths = _split_svg_subpaths_and_sample_mm(cut_d_orig)
    if not parsed_subpaths:
        raise ValueError(f"L00 cut <path> in {raw_gid!r} has empty d attribute.")

    # Strip any previously injected keepsake capsule slots on re-invocation so L00 never accumulates 8+ slots.
    if prev_slot_count > 0 and len(parsed_subpaths) > prev_slot_count:
        parsed_subpaths = parsed_subpaths[prev_slot_count:]

    outer_idx = max(range(len(parsed_subpaths)), key=lambda idx: abs(parsed_subpaths[idx][2]))
    outer_sub_d, outer_ring_mm, outer_area = parsed_subpaths[outer_idx]
    outer_sign = 1.0 if outer_area >= 0.0 else -1.0
    existing_hole_subs = [parsed_subpaths[i][0] for i in range(len(parsed_subpaths)) if i != outer_idx]
    existing_hole_rings = [parsed_subpaths[i][1] for i in range(len(parsed_subpaths)) if i != outer_idx]

    slot_subpaths: List[str] = []
    slot_rings_mm: List[List[Tuple[float, float]]] = []
    holder_dims = (0.0, 0.0)
    min_slot_margin_mm: Optional[float] = None

    if want_pocket:
        slot_subpaths, slot_rings_mm, holder_dims, min_slot_margin_mm = _plan_keepsake_pocket_slots(
            outer_ring_mm=outer_ring_mm,
            existing_holes_mm=existing_hole_rings,
            outer_area_sign=outer_sign,
        )

    all_inner_hole_subs = slot_subpaths + existing_hole_subs
    final_cut_d = " ".join(all_inner_hole_subs + [outer_sub_d]) if all_inner_hole_subs else outer_sub_d
    slot_attr = f' data-heirloom-keepsake-slots="{len(slot_subpaths)}"' if slot_subpaths else ""

    pen_d_pt = ""
    pen_vertex_count = 0
    min_pen_clearance_mm: Optional[float] = None

    if want_dedication:
        sheet_poly = _build_valid_sheet_polygon(outer_ring_mm, list(existing_hole_rings) + slot_rings_mm)
        safe_pen_zone = sheet_poly.buffer(-(PEN_MIN_CUT_INSET_MM + 0.10))
        if safe_pen_zone.is_empty:
            raise ValueError("L00 safe rear zone is too small to maintain >= 4.0 mm pen-to-cut inset.")
        if safe_pen_zone.geom_type == "MultiPolygon":
            safe_pen_zone = max(safe_pen_zone.geoms, key=lambda g: g.area)

        sx0, sy0, sx1, sy1 = safe_pen_zone.bounds
        pt_center = safe_pen_zone.centroid
        if not safe_pen_zone.covers(pt_center):
            pt_center = safe_pen_zone.representative_point()
        cx_mm, cy_mm = float(pt_center.x), float(pt_center.y)
        # Prefer exact outer center when it sits safely inside safe_pen_zone
        ox0, oy0, ox1, oy1 = sheet_poly.bounds
        ocx, ocy = 0.5 * (ox0 + ox1), 0.5 * (oy0 + oy1)
        if safe_pen_zone.covers(Polygon([(ocx - 1, ocy - 1), (ocx + 1, ocy - 1), (ocx + 1, ocy + 1), (ocx - 1, ocy + 1)])):
            cx_mm, cy_mm = ocx, ocy

        avail_w = (sx1 - sx0) - 2.0
        avail_h = (sy1 - sy0) - 2.0
        if slot_rings_mm:
            top_ys = [p[1] for ring in slot_rings_mm for p in ring if p[1] < cy_mm]
            bot_ys = [p[1] for ring in slot_rings_mm for p in ring if p[1] >= cy_mm]
            if top_ys and bot_ys:
                between_slots_h = (min(bot_ys) - max(top_ys)) - 2.0 * (PEN_MIN_CUT_INSET_MM + 0.45)
                avail_h = min(avail_h, between_slots_h)

        if avail_w < 8.0 or avail_h < 5.0:
            raise ValueError("L00 safe rear zone is too narrow to maintain >= 4.0 mm pen-to-cut inset.")

        polylines_mm = _build_colophon_polylines_mm(
            dedication=clean_ded,
            cx_mm=cx_mm,
            cy_mm=cy_mm,
            max_w_mm=min(avail_w, 92.0),
            max_h_mm=min(avail_h, 30.0),
        )

        # Enforce strict signed 2D containment + >= 4.0 mm clearance along EVERY full stroke segment (including 92 mm rules).
        sheet_boundary = sheet_poly.boundary
        certified_pen = False
        for _ in range(18):
            stroke_lines = [LineString(stroke) for stroke in polylines_mm if len(stroke) >= 2]
            if all(safe_pen_zone.covers(ls) for ls in stroke_lines):
                min_d = min(sheet_boundary.distance(ls) for ls in stroke_lines)
                if min_d >= PEN_MIN_CUT_INSET_MM:
                    min_pen_clearance_mm = round(float(min_d), 3)
                    certified_pen = True
                    break
            polylines_mm = [
                [(cx_mm + 0.86 * (px - cx_mm), cy_mm + 0.86 * (py - cy_mm)) for px, py in stroke]
                for stroke in polylines_mm
            ]
        if not certified_pen:
            raise ValueError(
                f"Unable to place pen colophon inside L00 with >= {PEN_MIN_CUT_INSET_MM:.1f} mm cut clearance."
            )

        pen_vertex_count = sum(len(s) for s in polylines_mm)
        pen_d_pt = _polylines_mm_to_svg_d_pt(polylines_mm)

    has_any_pen = want_dedication or bool(existing_pen_subgroups)
    out_svg = _ensure_root_cricut_xmlns(svg_text)
    g_start, g_end, _, _ = _find_l00_group_span(out_svg)

    if has_any_pen:
        pen_group_id = f"{base_id}_PenGroup"
        cut_id = f"{base_id}_Cut"
        pen_group_id_attr = _xml_attr_escape(pen_group_id)
        cut_id_attr = _xml_attr_escape(cut_id)
        cut_fill_attr = _xml_attr_escape(cut_fill)
        snapped_clean = snapped_pen_hex.lstrip("#").upper()

        # Keep colophon path tagged separately via data-heirloom-colophon="1" for clean idempotent replacement.
        pen_entries_by_hex: Dict[str, List[Tuple[str, bool]]] = {}
        if want_dedication:
            pen_entries_by_hex.setdefault(snapped_clean, []).append((pen_d_pt, True))
        for hex_clean, d_existing in existing_pen_subgroups:
            pen_entries_by_hex.setdefault(hex_clean, []).append((d_existing, False))

        # Place L00's Cut subgroup strictly BEFORE Pen Draw subgroup(s) in XML DOM inside AttachedGraphic _PenGroup
        # so CriCanvas Canvas layerPanelItems renders _Pen above _Cut (visible on top of opaque cardstock).
        xml_lines = [
            f'  <g id="{pen_group_id_attr}" cricut:displayName="{_cricut_quoted(pen_group_id)}" '
            f'cricut:graphicContainerSubtypeName="{_cricut_quoted("AttachedGraphic")}">',
            f'    <g id="{cut_id_attr}">',
            f'      <path fill="{cut_fill_attr}"{cut_extra_stroke_attrs} fill-rule="nonzero"{slot_attr} d="{_xml_attr_escape(final_cut_d)}" '
            f'cricut:layerName="{_cricut_quoted(cut_id)}" '
            f'cricut:layerOutputType="{_cricut_quoted("Cut")}" '
            f'cricut:originalOutputType="{_cricut_quoted("Cut")}" '
            f'cricut:layerFillColorOriginal="{_cricut_quoted(cut_fill)}"/>',
            "    </g>",
        ]
        for hex_clean, path_items in pen_entries_by_hex.items():
            pen_id = f"{base_id}_Pen_{hex_clean}"
            pen_id_attr = _xml_attr_escape(pen_id)
            ink_hex = f"#{hex_clean}"
            xml_lines.append(f'    <g id="{pen_id_attr}" data-operation="draw" data-host-layer="{cut_id_attr}">')
            multi = len(path_items) > 1
            for idx_p, (d_part, is_colophon) in enumerate(path_items, start=1):
                lbl = f"{pen_id}_{idx_p}" if multi else pen_id
                col_attr = ' data-heirloom-colophon="1"' if is_colophon else ""
                xml_lines.append(
                    f'      <path fill="none" stroke="{ink_hex}" stroke-width="{JOY_XTRA_FINE_PEN_WIDTH_PT}" '
                    f'stroke-linecap="round" stroke-linejoin="round"{col_attr} d="{_xml_attr_escape(d_part)}" '
                    f'cricut:layerName="{_cricut_quoted(lbl)}" '
                    f'cricut:layerOutputType="{_cricut_quoted("Draw")}" '
                    f'cricut:originalOutputType="{_cricut_quoted("Draw")}" '
                    f'cricut:layerFillColorOriginal="{_cricut_quoted(ink_hex)}"/>'
                )
            xml_lines.append("    </g>")
        xml_lines.append("  </g>")
        replacement_block = "\n".join(xml_lines)
        final_gid = pen_group_id
    else:
        base_id_attr = _xml_attr_escape(base_id)
        cut_fill_attr = _xml_attr_escape(cut_fill)
        xml_lines = [
            f'  <g id="{base_id_attr}">',
            f'    <path fill="{cut_fill_attr}"{cut_extra_stroke_attrs} fill-rule="nonzero"{slot_attr} d="{_xml_attr_escape(final_cut_d)}" '
            f'cricut:layerName="{_cricut_quoted(base_id)}" '
            f'cricut:layerOutputType="{_cricut_quoted("Cut")}" '
            f'cricut:originalOutputType="{_cricut_quoted("Cut")}" '
            f'cricut:layerFillColorOriginal="{_cricut_quoted(cut_fill)}"/>',
            "  </g>",
        ]
        replacement_block = "\n".join(xml_lines)
        final_gid = base_id

    augmented_svg = out_svg[:g_start] + replacement_block + out_svg[g_end:]
    ET.fromstring(augmented_svg)

    return augmented_svg, {
        "applied": True,
        "l00_group_id": final_gid,
        "dedication_applied": want_dedication,
        "dedication_text": clean_ded if want_dedication else None,
        "pen_name": pen_name,
        "pen_hex": snapped_pen_hex,
        "pen_stroke_width_pt": JOY_XTRA_FINE_PEN_WIDTH_PT,
        "pen_vertex_count": pen_vertex_count,
        "min_pen_cut_clearance_mm": min_pen_clearance_mm,
        "draw_before_cut": True,
        "keepsake_pocket_applied": want_pocket,
        "keepsake_slot_count": len(slot_subpaths),
        "keepsake_slot_width_mm": KEEPSAKE_SLOT_WIDTH_MM,
        "keepsake_slot_length_mm": KEEPSAKE_SLOT_LENGTH_MM,
        "keepsake_holder_size_mm": holder_dims,
        "min_slot_edge_margin_mm": min_slot_margin_mm,
        "inner_holes_before_outer": True,
        "compiled_dims_mm": compiled_dims_mm,
    }


def list_personal_inlay_motifs() -> List[Dict[str, Any]]:
    """Return metadata and inline SVG preview path strings for all 6 personal story inlay motif selections."""
    return [dict(entry) for entry in _PERSONAL_INLAY_CATALOG]


def _euclidean_disk_kernel(radius_mm: float, ppm: float) -> np.ndarray:
    """Build an exact Euclidean disk structuring element (monotonic in L2 norm, unlike Bresenham MORPH_ELLIPSE)."""
    r_px = max(1.0, float(radius_mm) * float(ppm))
    rad = int(math.ceil(r_px))
    yy, xx = np.ogrid[-rad : rad + 1, -rad : rad + 1]
    return ((xx * xx + yy * yy) <= (r_px * r_px + 1e-6)).astype(np.uint8)


def _count_8cc(mask_bool: np.ndarray) -> int:
    """Count 8-connected foreground pieces on a 2D boolean cardstock mask."""
    if not mask_bool.any():
        return 0
    return int(cv2.connectedComponents(mask_bool.astype(np.uint8), connectivity=8)[0] - 1)


def _find_registration_pinhole_guard_mask(mask_bool: np.ndarray, ppm: float) -> np.ndarray:
    """Build a boolean keep-out mask around corner registration pinholes so inlay welds never occlude them."""
    h, w = mask_bool.shape
    guard = np.zeros((h, w), dtype=bool)
    inv_pad = np.pad((~mask_bool).astype(np.uint8), 1, mode="constant", constant_values=1)
    n_lbl, lbl, stats, centroids = cv2.connectedComponentsWithStats(inv_pad, connectivity=4)
    if n_lbl <= 2:
        return guard
    max_pin_area_px = max(9.0 * (ppm ** 2), 25.0)
    corner_dist_px = 10.0 * ppm
    corners = ((0.0, 0.0), (float(w - 1), 0.0), (0.0, float(h - 1)), (float(w - 1), float(h - 1)))
    for cid in range(1, n_lbl):
        if cid == lbl[0, 0]:
            continue
        area_px = float(stats[cid, cv2.CC_STAT_AREA])
        if area_px > max_pin_area_px:
            continue
        cx, cy = float(centroids[cid][0]) - 1.0, float(centroids[cid][1]) - 1.0
        if min(math.hypot(cx - kx, cy - ky) for kx, ky in corners) <= corner_dist_px:
            hole = lbl[1:-1, 1:-1] == cid
            r_guard = max(2, int(round(1.6 * ppm)))
            k_guard = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_guard + 1, 2 * r_guard + 1))
            guard |= cv2.dilate(hole.astype(np.uint8), k_guard) > 0
    return guard


def _rasterize_personal_motif_supersampled(
    motif_id: str,
    target_h_px: int,
    ppm: float,
) -> Tuple[np.ndarray, int]:
    """Rasterize a crisp, hole-free upright silhouette motif with structural base plinth at 4x supersampling."""
    ss = 4
    eff_ppm = float(ppm) * ss
    motif_h_mm = max(float(target_h_px) / float(ppm), 11.5)
    scale = motif_h_mm / 18.0
    min_r_mm = max(0.88, 0.85 * scale)
    plinth_depth_mm = max(2.4, 2.2 * scale)

    canvas_w_mm = 24.0 * scale + 4.0
    canvas_h_mm = motif_h_mm + plinth_depth_mm + 3.0
    cw = max(32, int(round(canvas_w_mm * eff_ppm)))
    ch = max(32, int(round(canvas_h_mm * eff_ppm)))
    sill_y_ss = int(round((motif_h_mm + 2.0) * eff_ppm))
    cx_ss = cw // 2

    img = np.zeros((ch, cw), dtype=np.uint8)

    def _px(dx_mm: float, dy_mm_above_sill: float) -> Tuple[int, int]:
        return (
            int(round(cx_ss + dx_mm * scale * eff_ppm)),
            int(round(sill_y_ss - dy_mm_above_sill * scale * eff_ppm)),
        )

    def _rad(r_mm: float) -> int:
        return max(2, int(round(max(r_mm * scale, min_r_mm) * eff_ppm)))

    def _capsule(p0_mm: Tuple[float, float], p1_mm: Tuple[float, float], r_mm: float) -> None:
        rad = _rad(r_mm)
        cv2.line(img, _px(*p0_mm), _px(*p1_mm), 255, thickness=2 * rad, lineType=cv2.LINE_AA)

    def _disk(c_mm: Tuple[float, float], r_mm: float) -> None:
        cv2.circle(img, _px(*c_mm), _rad(r_mm), 255, thickness=-1, lineType=cv2.LINE_AA)

    def _poly(pts_mm: Sequence[Tuple[float, float]], round_r_mm: float = 0.9) -> None:
        arr = np.array([_px(*p) for p in pts_mm], dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(img, [arr], 255)
        for i in range(len(pts_mm)):
            _capsule(pts_mm[i], pts_mm[(i + 1) % len(pts_mm)], round_r_mm)

    if motif_id == "family_dog":
        _poly([(-5.2, -2.4), (5.0, -2.4), (4.6, 1.2), (-4.8, 1.2)], round_r_mm=0.95)
        _disk((-1.6, 3.6), 3.3)
        _poly([(-3.6, 0.4), (3.4, 0.4), (3.2, 8.8), (-2.2, 8.2)], round_r_mm=1.15)
        _capsule((2.5, 0.2), (2.7, 8.6), 1.45)
        _disk((2.2, 11.4), 2.75)
        _capsule((2.8, 11.0), (5.5, 11.2), 1.45)
        _capsule((1.0, 12.2), (0.3, 15.6), 1.15)
        _capsule((1.8, 12.4), (0.5, 15.6), 1.05)
        _capsule((-3.8, 3.4), (-6.0, 6.8), 1.05)
        _capsule((-6.0, 6.8), (-5.4, 10.2), 1.05)

    elif motif_id == "sleeping_cat":
        _poly([(-7.4, -2.4), (7.2, -2.4), (6.8, 1.4), (-7.0, 1.4)], round_r_mm=0.95)
        cv2.ellipse(
            img,
            _px(-0.8, 3.4),
            (max(4, int(round(6.2 * scale * eff_ppm))), max(4, int(round(4.6 * scale * eff_ppm)))),
            0.0,
            0.0,
            360.0,
            255,
            thickness=-1,
        )
        _disk((4.2, 5.2), 2.95)
        # Wide ear separation preserves two distinct pointed cat ears even on compact 12 mm retries
        _capsule((2.1, 6.8), (1.2, 11.3), 1.02)
        _capsule((5.7, 6.8), (6.8, 11.3), 1.02)
        _capsule((-5.2, 2.2), (-7.4, 4.6), 1.05)
        _capsule((-7.4, 4.6), (-6.2, 7.2), 1.02)

    elif motif_id == "memorial_cardinal":
        _poly([(-4.4, -2.4), (4.8, -2.4), (4.2, 2.2), (-3.8, 2.2)], round_r_mm=0.95)
        _capsule((-5.4, 1.8), (7.0, 2.4), 1.15)
        _poly([(-2.2, 1.6), (2.8, 1.8), (3.4, 8.6), (-2.0, 7.4)], round_r_mm=1.25)
        _disk((0.8, 6.6), 3.2)
        _disk((2.2, 10.8), 2.55)
        _capsule((1.6, 11.8), (0.6, 15.8), 1.05)
        _capsule((2.4, 11.6), (0.8, 15.6), 1.02)
        _capsule((3.4, 10.7), (5.9, 10.4), 1.02)
        _capsule((-1.8, 5.4), (-6.8, 3.6), 1.20)

    elif motif_id == "nursery_moon":
        _poly([(-6.4, -2.4), (6.4, -2.4), (6.0, 2.0), (-6.0, 2.0)], round_r_mm=0.95)
        _disk((-4.2, 2.2), 2.3)
        _disk((0.0, 2.6), 2.7)
        _disk((4.2, 2.2), 2.3)

        moon_layer = np.zeros_like(img)
        r_outer = max(6, int(round(6.8 * scale * eff_ppm)))
        r_inner = max(4, int(round(4.7 * scale * eff_ppm)))
        cv2.circle(moon_layer, _px(-0.4, 9.2), r_outer, 255, thickness=-1)
        cv2.circle(moon_layer, _px(2.5, 9.6), r_inner, 0, thickness=-1)

        r_tip = _rad(1.02)
        k_tip = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_tip + 1, 2 * r_tip + 1))
        moon_layer = cv2.morphologyEx(moon_layer, cv2.MORPH_OPEN, k_tip)
        img = np.maximum(img, moon_layer)
        _poly([(-3.8, 1.4), (2.4, 1.4), (1.4, 4.6), (-4.2, 5.2)], round_r_mm=1.05)

    elif motif_id == "pine_crest":
        _poly([(-5.0, -2.4), (5.0, -2.4), (4.2, 1.2), (-4.2, 1.2)], round_r_mm=0.95)
        _poly([(-2.0, -1.6), (2.0, -1.6), (1.8, 5.0), (-1.8, 5.0)], round_r_mm=0.95)
        _poly([(-6.8, 3.8), (6.8, 3.8), (0.0, 10.6)], round_r_mm=1.02)
        _poly([(-5.3, 8.0), (5.3, 8.0), (0.0, 14.2)], round_r_mm=1.02)
        _poly([(-3.7, 11.8), (3.7, 11.8), (0.0, 16.8)], round_r_mm=1.02)
    else:
        raise ValueError(f"Unsupported personal inlay motif_id: {motif_id!r}")

    out_w = max(8, int(round(cw / float(ss))))
    out_h = max(8, int(round(ch / float(ss))))
    down = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA) >= 127
    sill_y = int(round(sill_y_ss / float(ss)))

    inv_pad = np.pad((~down).astype(np.uint8), 1, mode="constant", constant_values=1)
    n_v, lbl_v = cv2.connectedComponents(inv_pad, connectivity=4)
    if n_v > 2:
        ext_lbl = lbl_v[0, 0]
        down = lbl_v[1:-1, 1:-1] != ext_lbl

    # Trim tight bounding columns of down so motif_w_px reflects actual active silhouette span.
    active_cols = np.flatnonzero(down.any(axis=0))
    if active_cols.size >= 4:
        c0 = max(0, int(active_cols[0]) - 1)
        c1 = min(out_w, int(active_cols[-1]) + 2)
        down = down[:, c0:c1]

    return down, sill_y


def _locate_sill_anchor(
    host_cc: np.ndarray,
    motif_w_px: int,
    motif_above_px: int,
    keepout_guard: np.ndarray,
    ppm: float,
) -> Optional[Tuple[int, int, str]]:
    """Find the cleanest horizontal sill (cx_px, sill_y_px, anchor_kind) on host_cc with lateral & vertical clearance."""
    h, w = host_cc.shape
    min_support_px = max(3, int(round(2.0 * ppm)))
    need_void_px = motif_above_px + max(3, int(round(2.0 * ppm)))
    lat_clear_px = max(3, int(round(1.8 * ppm)))
    span_r = max(2, motif_w_px // 2) + lat_clear_px
    if w <= 2 * span_r + 2 or h <= need_void_px + min_support_px:
        return None

    inv_pad = np.pad((~host_cc).astype(np.uint8), 1, mode="constant", constant_values=1)
    n_v, lbl_v, stats_v, _ = cv2.connectedComponentsWithStats(inv_pad, connectivity=4)
    ext_lbl = int(lbl_v[0, 0])
    interior_best_id = -1
    interior_best_area = 0
    min_ap_px = int(round(140.0 * (ppm ** 2)))
    for vid in range(1, n_v):
        if vid == ext_lbl:
            continue
        area = int(stats_v[vid, cv2.CC_STAT_AREA])
        if area >= min_ap_px and area > interior_best_area:
            interior_best_area = area
            interior_best_id = vid

    candidates: List[Tuple[float, int, int, str]] = []

    def _scan_void_mask(void_mask: np.ndarray, kind: str, max_slope_px: float, pref_x_frac: float) -> None:
        usable_void = void_mask & (~keepout_guard)
        sill_y_by_x = np.full(w, -1, dtype=np.int32)
        for x in range(span_r, w - span_r):
            v_col = usable_void[:, x]
            if not v_col.any():
                continue
            # Evaluate all downward void-to-solid transitions (supports floating islands with empty bottom border).
            trans = np.flatnonzero(v_col[:-1] & host_cc[1:, x])
            for y_bot in trans[::-1]:
                y_bot_i = int(y_bot)
                sill_y = y_bot_i + 1
                if sill_y >= h - min_support_px + 1:
                    continue
                y_cur = y_bot_i
                while y_cur >= 0 and usable_void[y_cur, x]:
                    y_cur -= 1
                v_run = sill_y - (y_cur + 1)
                s_cur = sill_y
                while s_cur < h and host_cc[s_cur, x] and not keepout_guard[s_cur, x]:
                    s_cur += 1
                s_run = s_cur - sill_y
                if v_run >= need_void_px and s_run >= min_support_px:
                    sill_y_by_x[x] = sill_y
                    break

        pref_x = pref_x_frac * w
        for cx in range(span_r, w - span_r):
            win = sill_y_by_x[cx - span_r : cx + span_r + 1]
            if (win < 0).any():
                continue
            slope = float(int(win.max()) - int(win.min()))
            if slope > max_slope_px:
                continue
            # Anchor at 35th percentile so motif rises cleanly out of curved bowls while weld curtain bridges the dip.
            y_anchor = int(round(float(np.percentile(win, 35))))
            score = slope * 4.0 + abs(cx - pref_x) * 0.15
            candidates.append((score, cx, y_anchor, kind))

    flat_slope = max(5.0, 2.8 * ppm)
    bowl_slope = max(8.0, 6.5 * ppm)
    if interior_best_id > 0:
        ap_mask = lbl_v[1:-1, 1:-1] == interior_best_id
        _scan_void_mask(ap_mask, "aperture_sill", flat_slope, 0.60)
        if not candidates:
            _scan_void_mask(ap_mask, "aperture_sill", bowl_slope, 0.50)

    if not candidates:
        ext_void = ~host_cc
        _scan_void_mask(ext_void, "ground_sill", flat_slope, 0.60)
        if not candidates:
            _scan_void_mask(ext_void, "ground_sill", bowl_slope, 0.50)

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    _, best_cx, best_sy, best_kind = candidates[0]
    return best_cx, best_sy, best_kind


def _measure_inlay_min_feature_and_ligament_mm(
    before_host_bool: np.ndarray,
    after_host_bool: np.ndarray,
    roi_slice: Tuple[slice, slice],
    ppm: float,
) -> Tuple[float, float]:
    """Measure exact Hildebrand-Ruegsegger minimum local covering-ball thickness and base weld ligament in mm."""
    sy, sx = roi_slice
    local_after = after_host_bool[sy, sx]
    local_before = before_host_bool[sy, sx]
    local_added = local_after & (~local_before)
    if not local_added.any():
        return 0.0, 0.0

    h, w = after_host_bool.shape
    pad_u8 = np.pad(after_host_bool.astype(np.uint8), 1, mode="constant", constant_values=0)
    dt_full = cv2.distanceTransform(pad_u8, cv2.DIST_L2, 5)[1:-1, 1:-1]
    dt_local = dt_full[sy, sx]

    # Expand search window for covering-ball centers by max local radius so balls centered in the sill cover weld pixels.
    max_r = int(math.ceil(float(dt_local.max()))) + 2
    ey0 = max(0, sy.start - max_r)
    ey1 = min(h, sy.stop + max_r)
    ex0 = max(0, sx.start - max_r)
    ex1 = min(w, sx.stop + max_r)

    dt_ext = dt_full[ey0:ey1, ex0:ex1]
    # Keep local ridge / non-dominated ball centers (prune centers strictly dominated by a 3x3 neighbor ball).
    cy_arr, cx_arr = np.nonzero(dt_ext > 0.5)
    cr_arr = dt_ext[cy_arr, cx_arr]
    # Global coordinates of candidate centers and added inlay pixels
    cy_glob = (cy_arr + ey0).astype(np.float32)
    cx_glob = (cx_arr + ex0).astype(np.float32)

    ay_loc, ax_loc = np.nonzero(local_added)
    ay_glob = (ay_loc + sy.start).astype(np.float32)
    ax_glob = (ax_loc + sx.start).astype(np.float32)

    # Sort centers descending by radius and evaluate exact Euclidean ball coverage in compact chunks.
    order = np.argsort(-cr_arr)
    cy_glob = cy_glob[order]
    cx_glob = cx_glob[order]
    cr_sorted = cr_arr[order].astype(np.float32)

    # Prune strictly interior dominated centers where a larger ball already covers B(c, cr)
    best_diam_per_px = np.zeros(ay_glob.shape[0], dtype=np.float32)
    uncovered = np.ones(ay_glob.shape[0], dtype=bool)
    chunk = 256
    for start in range(0, cr_sorted.shape[0], chunk):
        if not uncovered.any():
            break
        u_idx = np.flatnonzero(uncovered)
        uy = ay_glob[u_idx][:, None]
        ux = ax_glob[u_idx][:, None]
        end = min(start + chunk, cr_sorted.shape[0])
        cy_c = cy_glob[start:end][None, :]
        cx_c = cx_glob[start:end][None, :]
        cr_c = cr_sorted[start:end][None, :]
        dist_sq = (uy - cy_c) ** 2 + (ux - cx_c) ** 2
        inside = dist_sq < ((cr_c - 0.05) ** 2)
        any_hit = inside.any(axis=1)
        if any_hit.any():
            # Because cr_c is sorted descending, argmax along axis=1 gives the exact largest covering ball!
            first_hit = np.argmax(inside[any_hit], axis=1)
            hit_radii = cr_sorted[start + first_hit]
            hit_diams = np.maximum(0.0, (2.0 * hit_radii - 1.0) / float(ppm))
            matched_u = u_idx[any_hit]
            best_diam_per_px[matched_u] = hit_diams
            uncovered[matched_u] = False

    min_feature_mm = float(best_diam_per_px.min()) if best_diam_per_px.size > 0 else 0.0

    # Measure conservative structural base/perch weld ligament along the contact interface with before_host_bool.
    k3 = np.ones((3, 3), dtype=np.uint8)
    dil_before = cv2.dilate(local_before.astype(np.uint8), k3) > 0
    weld_band = local_added & dil_before
    if weld_band.any():
        max_weld_dt = float(dt_local[weld_band].max())
        ligament_mm = max(0.0, (2.0 * max_weld_dt - 1.0) / float(ppm))
    else:
        ligament_mm = min_feature_mm
    return round(min_feature_mm, 3), round(ligament_mm, 3)


def apply_personal_inlay_to_mask(
    fg_mask: Any,
    motif_id: str,
    ppm: float = 5.0,
) -> Tuple[Any, Dict[str, Any]]:
    """Union a single-piece personal story silhouette motif onto a 2D foreground cardstock mask with >= 1.4 mm weld integrity."""
    arr = np.asarray(fg_mask)
    if arr.ndim != 2:
        raise ValueError(f"fg_mask must be a 2D array (H, W), got shape {arr.shape!r}.")
    if isinstance(ppm, bool):
        raise ValueError(f"ppm must be a positive finite float, got {ppm!r}.")
    try:
        ppm_f = float(ppm)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"ppm must be a positive finite float, got {ppm!r}.") from exc
    if not math.isfinite(ppm_f) or ppm_f <= 0.0:
        raise ValueError(f"ppm must be a positive finite float, got {ppm!r}.")

    norm_motif = str(motif_id or "none").strip().lower() or "none"
    if norm_motif not in VALID_PERSONAL_INLAY_MOTIFS:
        raise ValueError(
            f"Unsupported motif_id {motif_id!r} (expected one of {VALID_PERSONAL_INLAY_MOTIFS})."
        )

    orig_dtype = arr.dtype
    if np.issubdtype(orig_dtype, np.floating):
        before_bool = np.isfinite(arr) & (arr > 0)
    else:
        before_bool = arr > 0
    cc_before = _count_8cc(before_bool)

    def _restore_dtype(mask_b: np.ndarray) -> np.ndarray:
        if orig_dtype == np.bool_ or orig_dtype == bool:
            return mask_b.astype(bool)
        if before_bool.any():
            max_v = float(arr[before_bool].max())
            hi = int(max_v) if math.isfinite(max_v) and max_v >= 1.0 else 1
        else:
            hi = 255 if orig_dtype == np.uint8 else 1
        scale = hi if hi > 1 else 1
        return (mask_b.astype(orig_dtype) * scale).astype(orig_dtype)

    if norm_motif == "none" or not before_bool.any():
        return _restore_dtype(before_bool.copy()), {
            "applied": False,
            "motif_id": norm_motif,
            "ppm": ppm_f,
            "cc_before": cc_before,
            "cc_after": cc_before,
            "anchor_kind": "none",
            "anchor_xy_px": (0, 0),
            "added_pixels": 0,
            "added_area_mm2": 0.0,
            "base_ligament_mm": 0.0,
            "min_feature_thickness_mm": 0.0,
        }

    h, w = before_bool.shape
    pinhole_guard = _find_registration_pinhole_guard_mask(before_bool, ppm_f)

    # Isolate largest 8-connected host component so multi-component masks preserve secondary islands untouched.
    n_lbl, lbl_cc, stats_cc, _ = cv2.connectedComponentsWithStats(before_bool.astype(np.uint8), connectivity=8)
    best_cc_id = int(1 + np.argmax(stats_cc[1:, cv2.CC_STAT_AREA]))
    host_cc = lbl_cc == best_cc_id
    other_ccs = before_bool & (~host_cc)
    if other_ccs.any():
        r_sep = max(2, int(round(1.8 * ppm_f)))
        k_sep = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_sep + 1, 2 * r_sep + 1))
        other_guard = cv2.dilate(other_ccs.astype(np.uint8), k_sep) > 0
    else:
        other_guard = np.zeros((h, w), dtype=bool)
    keepout_guard = pinhole_guard | other_guard

    min_dim_mm = min(h, w) / ppm_f
    desired_h_mm = min(19.0, max(12.0, 0.20 * min_dim_mm))
    target_h_px = max(int(round(12.0 * ppm_f)), int(round(desired_h_mm * ppm_f)))

    motif_patch, motif_sill_y = _rasterize_personal_motif_supersampled(norm_motif, target_h_px, ppm_f)
    mh, mw = motif_patch.shape
    anchor = _locate_sill_anchor(host_cc, mw, motif_sill_y, keepout_guard, ppm_f)

    if anchor is None and desired_h_mm > 12.2:
        target_h_px = max(8, int(round(12.0 * ppm_f)))
        motif_patch, motif_sill_y = _rasterize_personal_motif_supersampled(norm_motif, target_h_px, ppm_f)
        mh, mw = motif_patch.shape
        anchor = _locate_sill_anchor(host_cc, mw, motif_sill_y, keepout_guard, ppm_f)

    carved_window = False
    if anchor is None:
        # Solid-island / full-bleed fallback: locate deepest interior solid point of host_cc via EDT before carving alcove.
        solid_avail = host_cc & (~keepout_guard)
        dt_solid = cv2.distanceTransform(np.pad(solid_avail.astype(np.uint8), 1, constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
        rim_px = max(4, int(round(3.5 * ppm_f)))
        win_w = mw + int(round(6.0 * ppm_f))
        win_h = motif_sill_y + int(round(4.5 * ppm_f))
        peak_idx = int(np.argmax(dt_solid))
        py_peak, px_peak = divmod(peak_idx, w)
        wx0 = max(rim_px, min(w - rim_px - win_w, px_peak - win_w // 2))
        wy0 = max(rim_px, min(h - rim_px - win_h, py_peak - win_h // 2))
        if (
            wx0 < rim_px
            or wy0 < rim_px
            or wx0 + win_w + rim_px > w
            or wy0 + win_h + rim_px > h
            or not solid_avail[wy0 - rim_px : wy0 + win_h + rim_px, wx0 - rim_px : wx0 + win_w + rim_px].all()
        ):
            raise ValueError(f"Foreground mask ({h}x{w} at {ppm_f} ppm) lacks room for motif {norm_motif!r}.")
        working_host = host_cc.copy()
        working_host[wy0 : wy0 + win_h, wx0 : wx0 + win_w] = False
        anchor = (wx0 + win_w // 2, wy0 + win_h, "carved_window")
        carved_window = True
    else:
        working_host = host_cc.copy()

    cx_px, sill_y_px, anchor_kind = anchor
    px0 = cx_px - mw // 2
    py0 = sill_y_px - motif_sill_y
    px1 = px0 + mw
    py1 = py0 + mh

    cx0 = max(0, px0)
    cy0 = max(0, py0)
    cx1 = min(w, px1)
    cy1 = min(h, py1)
    patch_crop = motif_patch[cy0 - py0 : cy1 - py0, cx0 - px0 : cx1 - px0]

    placed = np.zeros((h, w), dtype=bool)
    placed[cy0:cy1, cx0:cx1] = patch_crop
    sill_row_in_crop = min(h - 1, max(0, sill_y_px))
    base_cols = np.flatnonzero(placed[max(0, sill_row_in_crop - 2) : min(h, sill_row_in_crop + 3), :].any(axis=0))
    weld_depth_px = max(3, int(round(2.4 * ppm_f)))
    max_y_end = cy1
    for col in base_cols:
        y_hit = sill_row_in_crop
        while y_hit < h and not working_host[y_hit, col]:
            y_hit += 1
        if y_hit < h:
            y_end = min(h, y_hit + weld_depth_px)
            placed[max(0, sill_row_in_crop - 1) : y_end, col] = True
            if y_end > max_y_end:
                max_y_end = y_end
    placed[keepout_guard] = False

    pad_px = max(5, int(round(2.6 * ppm_f)))
    ry0 = max(0, cy0 - pad_px)
    ry1 = min(h, max_y_end + pad_px)
    rx0 = max(0, cx0 - pad_px)
    rx1 = min(w, cx1 + pad_px)

    roi_union = working_host[ry0:ry1, rx0:rx1] | placed[ry0:ry1, rx0:rx1]

    # Fill any small enclosed pockets (< 14 mm^2) trapped at the sill-weld foot.
    inv_roi = np.pad((~roi_union).astype(np.uint8), 1, mode="constant", constant_values=1)
    n_rv, lbl_rv, stats_rv, _ = cv2.connectedComponentsWithStats(inv_roi, connectivity=4)
    ext_rv = int(lbl_rv[0, 0])
    max_pocket_px = int(round(14.0 * (ppm_f ** 2)))
    for rvid in range(1, n_rv):
        if rvid == ext_rv:
            continue
        if int(stats_rv[rvid, cv2.CC_STAT_AREA]) <= max_pocket_px:
            hole_local = lbl_rv[1:-1, 1:-1] == rvid
            if not (hole_local & keepout_guard[ry0:ry1, rx0:rx1]).any():
                roi_union[hole_local] = True

    k_close = _euclidean_disk_kernel(0.65, ppm_f)
    k_open = _euclidean_disk_kernel(0.85, ppm_f)
    bpad = max(k_open.shape[0], k_close.shape[0]) + 2
    roi_padded = cv2.copyMakeBorder(
        roi_union.astype(np.uint8) * 255,
        bpad,
        bpad,
        bpad,
        bpad,
        borderType=cv2.BORDER_REPLICATE,
    )
    closed_pad = cv2.morphologyEx(roi_padded, cv2.MORPH_CLOSE, k_close)
    # Fill any tiny (< 3.2 mm^2) enclosed pockets inside closed_pad before Euclidean disk opening.
    closed_inner = closed_pad[bpad:-bpad, bpad:-bpad] > 0
    inv_post = np.pad((~closed_inner).astype(np.uint8), 1, mode="constant", constant_values=1)
    n_pv, lbl_pv, stats_pv, _ = cv2.connectedComponentsWithStats(inv_post, connectivity=4)
    ext_pv = int(lbl_pv[0, 0])
    confetti_px = int(round(3.2 * (ppm_f ** 2)))
    for pvid in range(1, n_pv):
        if pvid == ext_pv:
            continue
        if int(stats_pv[pvid, cv2.CC_STAT_AREA]) <= confetti_px:
            h_loc = lbl_pv[1:-1, 1:-1] == pvid
            if not (h_loc & keepout_guard[ry0:ry1, rx0:rx1]).any():
                closed_inner[h_loc] = True
    closed_pad[bpad:-bpad, bpad:-bpad] = closed_inner.astype(np.uint8) * 255
    opened_pad = cv2.morphologyEx(closed_pad, cv2.MORPH_OPEN, k_open)
    conditioned_roi = (opened_pad[bpad:-bpad, bpad:-bpad] > 0) & (~other_guard[ry0:ry1, rx0:rx1])

    after_host = working_host.copy()
    if carved_window:
        after_host[ry0:ry1, rx0:rx1] = conditioned_roi
    else:
        after_host[ry0:ry1, rx0:rx1] = working_host[ry0:ry1, rx0:rx1] | conditioned_roi
    after_host[pinhole_guard] = host_cc[pinhole_guard]

    # Keep strictly the single primary welded host component (never increasing connected components).
    n_hc, lbl_hc, stats_hc, _ = cv2.connectedComponentsWithStats(after_host.astype(np.uint8), connectivity=8)
    if n_hc > 2:
        main_hid = int(1 + np.argmax(stats_hc[1:, cv2.CC_STAT_AREA]))
        after_host = lbl_hc == main_hid

    after_bool = after_host | other_ccs
    cc_after = _count_8cc(after_bool)
    min_feat_mm, ligament_mm = _measure_inlay_min_feature_and_ligament_mm(
        working_host, after_host, (slice(ry0, ry1), slice(rx0, rx1)), ppm_f
    )
    added_px = int((after_host & (~working_host)).sum())
    added_area_mm2 = round(added_px / (ppm_f ** 2), 2)

    return _restore_dtype(after_bool), {
        "applied": added_px > 0,
        "motif_id": norm_motif,
        "ppm": ppm_f,
        "cc_before": cc_before,
        "cc_after": cc_after,
        "anchor_kind": anchor_kind,
        "anchor_xy_px": (int(cx_px), int(sill_y_px)),
        "added_pixels": added_px,
        "added_area_mm2": added_area_mm2,
        "base_ligament_mm": ligament_mm,
        "min_feature_thickness_mm": min_feat_mm,
    }
