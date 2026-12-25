"""Parse Cricut SVG transforms, paths, cut-path length, blade lifts, and Joy Xtra cut-time estimates."""
import math
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from contracts import MM_PER_PT, PT_PER_MM, estimate_cut_time_min

AffineMat = Tuple[float, float, float, float, float, float]
IDENTITY_MAT: AffineMat = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)

_SKIP_SVG_TAGS = frozenset({
    "defs",
    "clippath",
    "mask",
    "symbol",
    "pattern",
    "marker",
    "lineargradient",
    "radialgradient",
    "filter",
    "title",
    "desc",
    "metadata",
    "style",
})
_SHAPE_SVG_TAGS = frozenset({"path", "line", "polyline", "polygon", "rect", "circle", "ellipse"})
_HEX_FILL_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_SKIP_WS_RE = re.compile(r"[\s,]+")
_CMD_RE = re.compile(r"[MLHVCSQTAZmlhvcsqtaz]")
_NUM_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_VB_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
_VIEWBOX_VAL_RE = re.compile(rf"^\s*({_VB_NUM})[\s,]+({_VB_NUM})[\s,]+({_VB_NUM})[\s,]+({_VB_NUM})\s*$")
_SVG_LEN_RE = re.compile(rf"^\s*({_VB_NUM})\s*(pt|px|mm|cm|in)?\s*$", re.I)
_FLAG_RE = re.compile(r"[01]")
_TRANSFORM_FN_RE = re.compile(r"([a-zA-Z]+)\s*\(([^)]*)\)")
_PEN_ID_HOST_RE = re.compile(r"^(.*)_Pen_#?[0-9A-Fa-f]{6}$")
_MAX_USE_DEPTH = 16
_CSS_COMMENT_OR_STR_RE = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|(?:/\*[\s\S]*?(?:\*/|$))+')
_CSS_IMPORTANT_RE = re.compile(r"\s*!\s*important\s*$", re.I)
_CSS_NTH_INT_RE = re.compile(r"^[+-]?\d+$")
_CSS_NTH_ANB_RE = re.compile(r"^([+-]?\d*)n(?:[\s\x00]*([+-])[\s\x00]*(\d+))?$")
_CSS_RESOLVED_PROPS = frozenset({
    "display",
    "visibility",
    "opacity",
    "fill",
    "fill-rule",
    "fill-opacity",
    "stroke",
    "stroke-opacity",
    "stroke-width",
    "color",
})
_DEFAULT_SVG_PAINT: Dict[str, str] = {
    "fill": "black",
    "fill-opacity": "1",
    "stroke": "none",
    "stroke-opacity": "1",
    "stroke-width": "1",
    "color": "black",
}
_STRICT_NUM_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_ZERO_PAINT_FUNC_RE = re.compile(r"^(rgba?|hsla?|hwb|lab|lch|oklab|oklch|color)\((.*)\)$")
_STROKE_WIDTH_LEN_RE = re.compile(
    r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)(?:px|pt|mm|cm|in|pc|q|em|rem|ex|ch|vw|vh|vmin|vmax|%)?$"
)
_HEX4_RE = re.compile(r"^#[0-9a-f]{4}$")
_HEX8_RE = re.compile(r"^#[0-9a-f]{8}$")
_GL5_CUBIC: Tuple[Tuple[float, float], ...] = (
    (-0.9061798459386640, 0.2369268850561891),
    (-0.5384693101056831, 0.4786286704993665),
    (0.0, 0.5688888888888889),
    (0.5384693101056831, 0.4786286704993665),
    (0.9061798459386640, 0.2369268850561891),
)


def _svg_local_tag(el: ET.Element) -> str:
    return el.tag.rsplit("}", 1)[-1].lower() if isinstance(el.tag, str) else ""


def _fmt_svg_num(val: float) -> str:
    """Format a finite coordinate with 6-decimal precision and no trailing zeros."""
    if abs(val) < 1e-12:
        return "0"
    s = f"{float(val):.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def parse_svg_len_pt(raw: Optional[str]) -> float:
    """Convert an SVG length attribute (user units/pt/px/mm/cm/in) to SVG pt."""
    if raw is None or raw == "":
        return 0.0
    m = _SVG_LEN_RE.match(str(raw))
    if not m:
        return 0.0
    val = float(m.group(1))
    unit = (m.group(2) or "").lower()
    if unit == "mm":
        return val * PT_PER_MM
    if unit == "cm":
        return val * 10.0 * PT_PER_MM
    if unit == "in":
        return val * 72.0
    return val


def parse_svg_viewbox(el: ET.Element) -> Optional[Tuple[float, float, float, float]]:
    """Return (min_x, min_y, w_pt, h_pt) from an element's viewBox attribute if valid and positive."""
    m_vb = _VIEWBOX_VAL_RE.match(el.attrib.get("viewBox", ""))
    if not m_vb:
        return None
    min_x, min_y = float(m_vb.group(1)), float(m_vb.group(2))
    w_pt, h_pt = float(m_vb.group(3)), float(m_vb.group(4))
    if w_pt <= 0.0 or h_pt <= 0.0:
        return None
    return min_x, min_y, w_pt, h_pt


def _is_css_ident_char(ch: str) -> bool:
    """Return True if ch can continue a CSS identifier/number token."""
    return bool(ch) and (ch.isalnum() or ch in "_-" or ord(ch) >= 0x80)


def _is_css_hex_digit(ch: str) -> bool:
    """Return True if ch is an ASCII hexadecimal digit."""
    return bool(ch) and (("0" <= ch <= "9") or ("a" <= ch <= "f") or ("A" <= ch <= "F"))


def _is_css_ws(ch: str) -> bool:
    """Return True if ch is a CSS Syntax 3 whitespace character."""
    return ch in (" ", "\t", "\n", "\r", "\f")


def _advance_css_escape(s: str, pos: int) -> int:
    """Advance past one CSS backslash escape starting at s[pos] == '\\\\' per CSS Syntax 3 §4.3.7."""
    n = len(s)
    if pos >= n or s[pos] != "\\":
        return pos + 1
    p = pos + 1
    if p >= n:
        return n
    if _is_css_hex_digit(s[p]):
        hex_end = min(n, p + 6)
        while p < hex_end and _is_css_hex_digit(s[p]):
            p += 1
        if p < n:
            if s[p] == "\r" and p + 1 < n and s[p + 1] == "\n":
                p += 2
            elif _is_css_ws(s[p]):
                p += 1
        return p
    if s[p] == "\r" and p + 1 < n and s[p + 1] == "\n":
        return p + 2
    return p + 1


def _unescape_css(text: Optional[str], in_string: bool = False) -> str:
    """Decode CSS backslash escapes (hex code points with optional single whitespace, or literal chars)."""
    if not text or "\\" not in text:
        return text or ""
    n = len(text)
    out: List[str] = []
    i = 0
    while i < n:
        ch = text[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        i += 1
        if i >= n:
            out.append("\ufffd")
            break
        nxt = text[i]
        if nxt in ("\r", "\n", "\f"):
            if nxt == "\r" and i + 1 < n and text[i + 1] == "\n":
                i += 2
            else:
                i += 1
            if not in_string:
                out.append("\ufffd")
            continue
        if _is_css_hex_digit(nxt):
            start = i
            hex_end = min(n, i + 6)
            while i < hex_end and _is_css_hex_digit(text[i]):
                i += 1
            cp = int(text[start:i], 16)
            if i < n:
                if text[i] == "\r" and i + 1 < n and text[i + 1] == "\n":
                    i += 2
                elif _is_css_ws(text[i]):
                    i += 1
            if cp <= 0 or cp > 0x10FFFF or (0xD800 <= cp <= 0xDFFF):
                out.append("\ufffd")
            else:
                out.append(chr(cp))
            continue
        out.append(nxt)
        i += 1
    return "".join(out)


def _split_css_top_level(text: str, sep_char: str) -> List[str]:
    """Split CSS text on sep_char while ignoring occurrences inside quotes, brackets, parens, or escapes."""
    out: List[str] = []
    start = 0
    paren = 0
    bracket = 0
    quote: Optional[str] = None
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if quote is not None:
            if c == "\\":
                i = _advance_css_escape(text, i)
                continue
            if c == quote:
                quote = None
            i += 1
            continue
        if c == "\\":
            i = _advance_css_escape(text, i)
            continue
        if c in ('"', "'"):
            quote = c
            i += 1
            continue
        if c == "[":
            bracket += 1
            i += 1
            continue
        if c == "]":
            bracket = max(0, bracket - 1)
            i += 1
            continue
        if bracket == 0:
            if c == "(":
                paren += 1
                i += 1
                continue
            if c == ")":
                paren = max(0, paren - 1)
                i += 1
                continue
        if c == sep_char and paren == 0 and bracket == 0:
            out.append(text[start:i])
            start = i + 1
        i += 1
    out.append(text[start:])
    return out


def _strip_css_comments(css_text: Optional[str]) -> str:
    """Strip CSS /*...*/ comments without inserting whitespace, preserving token boundaries and quoted strings."""
    if not css_text:
        return ""
    src = str(css_text)
    n = len(src)

    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if not tok.startswith("/*"):
            return tok
        prev_ch = src[m.start() - 1] if m.start() > 0 else ""
        next_ch = src[m.end()] if m.end() < n else ""
        if (
            (_is_css_ident_char(prev_ch) and (_is_css_ident_char(next_ch) or next_ch == "\\"))
            or (prev_ch in ("#", "@") and (_is_css_ident_char(next_ch) or next_ch == "\\"))
            or (prev_ch.isdigit() and next_ch == "%")
        ):
            return "\x00"
        return ""

    return _CSS_COMMENT_OR_STR_RE.sub(_repl, src)


def _parse_css_decls(css_text: Optional[str]) -> Dict[str, Tuple[str, bool]]:
    """Parse comment-stripped CSS declarations into {prop: (value_lower, is_important)} honoring escapes and !important."""
    out: Dict[str, Tuple[str, bool]] = {}
    if not css_text:
        return out
    clean = _strip_css_comments(css_text)
    for decl in _split_css_top_level(clean, ";"):
        colon = -1
        quote: Optional[str] = None
        paren = 0
        bracket = 0
        i = 0
        dn = len(decl)
        while i < dn:
            c = decl[i]
            if quote is not None:
                if c == "\\":
                    i = _advance_css_escape(decl, i)
                    continue
                if c == quote:
                    quote = None
                i += 1
                continue
            if c == "\\":
                i = _advance_css_escape(decl, i)
                continue
            if c in ('"', "'"):
                quote = c
                i += 1
                continue
            if c == "[":
                bracket += 1
                i += 1
                continue
            if c == "]":
                bracket = max(0, bracket - 1)
                i += 1
                continue
            if bracket == 0:
                if c == "(":
                    paren += 1
                    i += 1
                    continue
                if c == ")":
                    paren = max(0, paren - 1)
                    i += 1
                    continue
            if c == ":" and paren == 0 and bracket == 0:
                colon = i
                break
            i += 1
        if colon == -1:
            continue
        raw_k = decl[:colon].strip()
        if not raw_k or "\x00" in raw_k:
            continue
        key = _unescape_css(raw_k, False).strip().lower()
        if not key or "\x00" in key:
            continue
        raw_v = decl[colon + 1:].strip()
        is_imp = False
        bang_idx = -1
        quote = None
        j = 0
        vn = len(raw_v)
        while j < vn:
            c = raw_v[j]
            if quote is not None:
                if c == "\\":
                    j = _advance_css_escape(raw_v, j)
                    continue
                if c == quote:
                    quote = None
                j += 1
                continue
            if c == "\\":
                j = _advance_css_escape(raw_v, j)
                continue
            if c in ('"', "'"):
                quote = c
                j += 1
                continue
            if c == "!":
                bang_idx = j
            j += 1
        if bang_idx != -1:
            after_bang = raw_v[bang_idx + 1:].strip()
            if "\x00" not in after_bang and _unescape_css(after_bang, False).lower() == "important":
                is_imp = True
                raw_v = raw_v[:bang_idx].strip()
        val = _unescape_css(raw_v, False).replace("\x00", " ").strip().lower()
        if not val:
            continue
        prev = out.get(key)
        if prev is None or is_imp or not prev[1]:
            out[key] = (val, is_imp)
    return out


def _parse_inline_style(style_str: Optional[str]) -> Dict[str, str]:
    """Parse inline CSS style declarations (with /*...*/ comments stripped) into lowercase {prop: value}."""
    return {k: v for k, (v, _imp) in _parse_css_decls(style_str).items()}


def _is_zero_opacity(val: Optional[str]) -> bool:
    """Return True if a CSS opacity value parses to a finite number <= 0."""
    if not val:
        return False
    s = str(val).strip().lower()
    if s.endswith("%"):
        s = s[:-1]
        if not s or s[-1].isspace():
            return False
    if not _STRICT_NUM_RE.match(s):
        return False
    try:
        num = float(s)
    except ValueError:
        return False
    return math.isfinite(num) and num <= 0.0


def _is_zero_paint_color(raw_color: Optional[str], inherited_color: str = "black", depth: int = 0) -> bool:
    """Return True if an SVG/CSS color renders 0 visible alpha (none, transparent, 0-alpha hex/rgba/CSS4)."""
    if not raw_color:
        return False
    s = str(raw_color).strip().lower()
    if not s:
        return False
    if s in ("none", "transparent"):
        return True
    if s == "currentcolor":
        if depth >= 2:
            return False
        return _is_zero_paint_color(inherited_color or "black", "black", depth + 1)
    if _HEX4_RE.match(s):
        return s[4] == "0"
    if _HEX8_RE.match(s):
        return s[7:9] == "00"
    fm = _ZERO_PAINT_FUNC_RE.match(s)
    if fm:
        fn = fm.group(1)
        inner = fm.group(2).strip()
        if "/" in inner:
            alpha = inner.rsplit("/", 1)[-1].strip()
            return _is_zero_opacity(alpha)
        if fn in ("rgba", "rgb", "hsla", "hsl"):
            parts = inner.split(",")
            if len(parts) == 4:
                return _is_zero_opacity(parts[3].strip())
    return False


def _is_zero_stroke_width(raw_width: Optional[str]) -> bool:
    """Return True if an SVG/CSS stroke-width parses to a finite length <= 0."""
    if not raw_width:
        return False
    s = str(raw_width).strip().lower()
    m = _STROKE_WIDTH_LEN_RE.match(s)
    if not m:
        return False
    try:
        num = float(m.group(1))
    except ValueError:
        return False
    return math.isfinite(num) and num <= 0.0


def _resolve_paint_state(css_props: Dict[str, str], parent_paint: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Update inherited SVG paint state (color, fill, fill-opacity, stroke, stroke-opacity, stroke-width)."""
    next_paint = dict(parent_paint) if parent_paint is not None else dict(_DEFAULT_SVG_PAINT)
    for prop in ("color", "fill", "fill-opacity", "stroke", "stroke-opacity", "stroke-width"):
        raw = css_props.get(prop)
        if not raw:
            continue
        lv = raw.strip().lower()
        if not lv or lv in ("inherit", "unset"):
            continue
        next_paint[prop] = _DEFAULT_SVG_PAINT[prop] if lv == "initial" else lv
    return next_paint


def _has_visible_fill(paint: Dict[str, str]) -> bool:
    return (not _is_zero_paint_color(paint.get("fill"), paint.get("color", "black"))) and (
        not _is_zero_opacity(paint.get("fill-opacity"))
    )


def _has_visible_stroke(paint: Dict[str, str]) -> bool:
    return (
        (not _is_zero_paint_color(paint.get("stroke"), paint.get("color", "black")))
        and (not _is_zero_opacity(paint.get("stroke-opacity")))
        and (not _is_zero_stroke_width(paint.get("stroke-width")))
    )


def _is_zero_paint_cut(paint: Dict[str, str]) -> bool:
    return (not _has_visible_fill(paint)) and (not _has_visible_stroke(paint))


def _is_zero_paint_pen(paint: Dict[str, str]) -> bool:
    return not _has_visible_stroke(paint)


def _parse_nth_expr(raw: str) -> Optional[Tuple[int, int]]:
    """Parse a CSS An+B expression (odd, even, N, An, An+B, An-B) into (a, b)."""
    s = (raw or "").strip().lower()
    if not s:
        return None
    if s == "odd":
        return (2, 1)
    if s == "even":
        return (2, 0)
    if _CSS_NTH_INT_RE.match(s):
        return (0, int(s))
    m = _CSS_NTH_ANB_RE.match(s)
    if not m:
        return None
    a_raw = m.group(1)
    if a_raw in ("", "+"):
        a = 1
    elif a_raw == "-":
        a = -1
    else:
        a = int(a_raw)
    b = 0
    if m.group(2) is not None:
        mag = int(m.group(3))
        b = -mag if m.group(2) == "-" else mag
    return (a, b)


def _matches_nth_expr(index1: int, expr: Tuple[int, int]) -> bool:
    """Return True if 1-based child index satisfies An+B for some integer n >= 0."""
    if index1 < 1:
        return False
    a, b = expr
    if a == 0:
        return index1 == b
    diff = index1 - b
    if diff % a != 0:
        return False
    return (diff // a) >= 0


def _parse_css_attr_selector(body: str) -> Optional[Tuple[str, Optional[str], Optional[str], bool, Optional[str]]]:
    """Parse CSS3/CSS4 attribute selector interior into (attr_name_lower, op, val, case_insensitive, ns)."""
    m = len(body)
    p = 0
    while p < m and _is_css_ws(body[p]):
        p += 1
    if p >= m:
        return None

    def _read_attr_ident() -> str:
        nonlocal p
        start = p
        while p < m:
            c = body[p]
            if c == "\\":
                p = _advance_css_escape(body, p)
                continue
            if _is_css_ws(c) or c in "=~|^$*\x00\"'":
                break
            p += 1
        return body[start:p]

    ns: Optional[str] = None
    if body[p] == "*":
        if p + 1 < m and body[p + 1] == "|":
            ns = "*"
            p += 2
            raw_name = _read_attr_ident()
        else:
            return None
    else:
        raw_name = _read_attr_ident()
        if p < m and body[p] == "|" and (p + 1 >= m or body[p + 1] != "="):
            if raw_name:
                if "\x00" in raw_name:
                    return None
                ns = _unescape_css(raw_name, False).lower()
                if not ns or "\x00" in ns:
                    return None
            p += 1
            raw_name = _read_attr_ident()
    if not raw_name or "\x00" in raw_name:
        return None
    name = _unescape_css(raw_name, False).lower()
    if not name or "\x00" in name:
        return None

    while p < m and _is_css_ws(body[p]):
        p += 1
    if p >= m:
        return (name, None, None, False, ns)

    if body[p] == "=":
        op = "="
        p += 1
    elif body[p] in "~|^$*" and p + 1 < m and body[p + 1] == "=":
        op = body[p:p + 2]
        p += 2
    else:
        return None

    while p < m and _is_css_ws(body[p]):
        p += 1
    if p >= m:
        return None

    if body[p] in ('"', "'"):
        q = body[p]
        p += 1
        v_start = p
        while p < m:
            c = body[p]
            if c == "\\":
                p = _advance_css_escape(body, p)
                continue
            if c == q:
                break
            p += 1
        if p >= m or body[p] != q:
            return None
        val = _unescape_css(body[v_start:p], True)
        p += 1
    else:
        v_start = p
        while p < m:
            c = body[p]
            if c == "\\":
                p = _advance_css_escape(body, p)
                continue
            if _is_css_ws(c) or c in "\x00\"'":
                break
            p += 1
        raw_val = body[v_start:p]
        if not raw_val or "\x00" in raw_val:
            return None
        val = _unescape_css(raw_val, False)

    while p < m and _is_css_ws(body[p]):
        p += 1
    ci = False
    if p < m:
        f_start = p
        while p < m:
            c = body[p]
            if c == "\\":
                p = _advance_css_escape(body, p)
                continue
            if _is_css_ws(c) or c == "\x00":
                break
            p += 1
        raw_flag = body[f_start:p]
        while p < m and _is_css_ws(body[p]):
            p += 1
        if p < m or not raw_flag or "\x00" in raw_flag:
            return None
        flag = _unescape_css(raw_flag, False).lower()
        if flag == "i":
            ci = True
        elif flag == "s":
            ci = False
        else:
            return None
    return (name, op, val, ci, ns)


def _split_nth_of(arg_str: str) -> Tuple[str, Optional[str]]:
    """Split CSS4 :nth-child(An+B of S) argument into (expr_str, of_selector_list_str_or_None)."""
    s = (arg_str or "").strip()
    n = len(s)
    quote: Optional[str] = None
    paren = 0
    bracket = 0
    i = 0
    while i < n:
        c = s[i]
        if quote is not None:
            if c == "\\":
                i = _advance_css_escape(s, i)
                continue
            if c == quote:
                quote = None
            i += 1
            continue
        if c == "\\":
            if paren == 0 and bracket == 0 and i > 0 and _is_css_ws(s[i - 1]):
                kw_start = i
                k = i
                while k < n:
                    if s[k] == "\\":
                        k = _advance_css_escape(s, k)
                        continue
                    if _is_css_ident_char(s[k]):
                        k += 1
                        continue
                    break
                if _unescape_css(s[kw_start:k], False).lower() == "of":
                    rest = s[k:].strip()
                    if rest:
                        return s[:kw_start].strip(), rest
                i = k
                continue
            i = _advance_css_escape(s, i)
            continue
        if c in ('"', "'"):
            quote = c
            i += 1
            continue
        if c == "[":
            bracket += 1
            i += 1
            continue
        if c == "]":
            bracket = max(0, bracket - 1)
            i += 1
            continue
        if bracket == 0:
            if c == "(":
                paren += 1
                i += 1
                continue
            if c == ")":
                paren = max(0, paren - 1)
                i += 1
                continue
        if paren == 0 and bracket == 0 and i > 0 and _is_css_ws(s[i - 1]) and c in ("o", "O"):
            kw_start = i
            k = i
            while k < n:
                if s[k] == "\\":
                    k = _advance_css_escape(s, k)
                    continue
                if _is_css_ident_char(s[k]):
                    k += 1
                    continue
                break
            if _unescape_css(s[kw_start:k], False).lower() == "of":
                rest = s[k:].strip()
                if rest:
                    return s[:kw_start].strip(), rest
            i = k
            continue
        i += 1
    return s, None


def _parse_compound_selector(raw: str, depth: int = 0) -> Optional[Dict[str, Any]]:
    """Parse a single CSS compound selector (tag, *, #id, .class, [attr], structural/:not pseudos) and specificity."""
    s = raw.strip()
    if not s:
        return None
    tag: Optional[str] = None
    ids: List[str] = []
    classes: List[str] = []
    attrs: List[Tuple[str, Optional[str], Optional[str], bool, Optional[str]]] = []
    pseudos: List[Tuple[str, Any]] = []
    spec0 = 0
    spec1 = 0
    spec2 = 0
    pos = 0
    n = len(s)

    def _read_type_ident() -> str:
        nonlocal pos
        start = pos
        while pos < n:
            if s[pos] == "\\":
                pos = _advance_css_escape(s, pos)
                continue
            if _is_css_ident_char(s[pos]):
                pos += 1
                continue
            break
        return s[start:pos]

    if pos < n and (s[pos] == "*" or s[pos] == "\\" or s[pos].isalpha() or s[pos] == "_" or ord(s[pos]) >= 0x80):
        if s[pos] == "*":
            pos += 1
            if pos < n and s[pos] == "|":
                pos += 1
                if pos < n and s[pos] == "*":
                    pos += 1
                    tag = "*"
                else:
                    raw_t = _read_type_ident()
                    tag = _unescape_css(raw_t, False).lower() if raw_t else None
            else:
                tag = "*"
        else:
            first_raw = _read_type_ident()
            if pos < n and s[pos] == "|":
                pos += 1
                if pos < n and s[pos] == "*":
                    pos += 1
                    tag = "*"
                else:
                    raw_t = _read_type_ident()
                    tag = _unescape_css(raw_t, False).lower() if raw_t else None
            else:
                tag = _unescape_css(first_raw, False).lower() if first_raw else None
    while pos < n:
        ch = s[pos]
        if ch in ("#", "."):
            pos += 1
            start = pos
            while pos < n:
                if s[pos] == "\\":
                    pos = _advance_css_escape(s, pos)
                    continue
                if s[pos].isspace() or s[pos] in "#.[]:>+~,\x00":
                    break
                pos += 1
            raw_ident = s[start:pos]
            if not raw_ident:
                return None
            ident = _unescape_css(raw_ident, False)
            if not ident:
                return None
            if ch == "#":
                ids.append(ident)
                spec0 += 1
            else:
                classes.append(ident)
                spec1 += 1
        elif ch == "[":
            end = pos + 1
            q_attr: Optional[str] = None
            while end < n:
                c = s[end]
                if q_attr is not None:
                    if c == "\\":
                        end = _advance_css_escape(s, end)
                        continue
                    if c == q_attr:
                        q_attr = None
                    end += 1
                    continue
                if c == "\\":
                    end = _advance_css_escape(s, end)
                    continue
                if c in ('"', "'"):
                    q_attr = c
                    end += 1
                    continue
                if c == "]":
                    break
                end += 1
            if end >= n or s[end] != "]":
                return None
            body = s[pos + 1:end].strip()
            parsed_attr = _parse_css_attr_selector(body)
            if parsed_attr is None:
                return None
            attrs.append(parsed_attr)
            spec1 += 1
            pos = end + 1
        elif ch == ":":
            if pos + 1 < n and s[pos + 1] == ":":
                return None
            pos += 1
            p_start = pos
            while pos < n:
                if s[pos] == "\\":
                    pos = _advance_css_escape(s, pos)
                    continue
                if _is_css_ident_char(s[pos]):
                    pos += 1
                    continue
                break
            raw_pname = s[p_start:pos]
            if not raw_pname:
                return None
            pname = _unescape_css(raw_pname, False).lower()
            if not pname:
                return None
            arg_str: Optional[str] = None
            if pos < n and s[pos] == "(":
                pos += 1
                a_start = pos
                p_depth = 1
                b_depth = 0
                quote: Optional[str] = None
                while pos < n and p_depth > 0:
                    c = s[pos]
                    if quote is not None:
                        if c == "\\":
                            pos = _advance_css_escape(s, pos)
                            continue
                        if c == quote:
                            quote = None
                        pos += 1
                        continue
                    if c == "\\":
                        pos = _advance_css_escape(s, pos)
                        continue
                    if c in ('"', "'"):
                        quote = c
                        pos += 1
                        continue
                    if c == "[":
                        b_depth += 1
                        pos += 1
                        continue
                    if c == "]":
                        b_depth = max(0, b_depth - 1)
                        pos += 1
                        continue
                    if b_depth == 0:
                        if c == "(":
                            p_depth += 1
                        elif c == ")":
                            p_depth -= 1
                    pos += 1
                if p_depth != 0:
                    return None
                arg_str = s[a_start:pos - 1]
            if pname in (
                "first-child",
                "last-child",
                "only-child",
                "first-of-type",
                "last-of-type",
                "only-of-type",
                "root",
                "empty",
            ):
                if arg_str is not None:
                    return None
                pseudos.append((pname, None))
                spec1 += 1
            elif pname in ("nth-child", "nth-last-child"):
                if arg_str is None:
                    return None
                expr_str, of_str = _split_nth_of(arg_str)
                expr = _parse_nth_expr(_unescape_css(expr_str, False))
                if expr is None:
                    return None
                of_selectors: Optional[Tuple[List[Tuple[Optional[str], Dict[str, Any]]], ...]] = None
                if of_str is not None:
                    if depth >= 8:
                        return None
                    sub_parsed: List[List[Tuple[Optional[str], Dict[str, Any]]]] = []
                    max_sub_spec = (0, 0, 0)
                    for sr in _split_css_selector_list(of_str):
                        ps = _parse_complex_selector(sr, depth=depth + 1)
                        if ps is None:
                            return None
                        sub_parts, sub_spec = ps
                        sub_parsed.append(sub_parts)
                        if sub_spec > max_sub_spec:
                            max_sub_spec = sub_spec
                    if not sub_parsed:
                        return None
                    of_selectors = tuple(sub_parsed)
                    spec0 += max_sub_spec[0]
                    spec1 += max_sub_spec[1]
                    spec2 += max_sub_spec[2]
                pseudos.append((pname, (expr, of_selectors)))
                spec1 += 1
            elif pname in ("nth-of-type", "nth-last-of-type"):
                if arg_str is None:
                    return None
                expr = _parse_nth_expr(_unescape_css(arg_str, False))
                if expr is None:
                    return None
                pseudos.append((pname, expr))
                spec1 += 1
            elif pname in ("not", "is", "where"):
                if arg_str is None or depth >= 8:
                    return None
                is_forgiving = pname in ("is", "where")
                sub_parsed = []
                max_sub_spec = (0, 0, 0)
                for sr in _split_css_selector_list(arg_str):
                    ps = _parse_complex_selector(sr, depth=depth + 1)
                    if ps is None:
                        if is_forgiving:
                            continue
                        return None
                    sub_parts, sub_spec = ps
                    sub_parsed.append(sub_parts)
                    if sub_spec > max_sub_spec:
                        max_sub_spec = sub_spec
                if (not is_forgiving) and (not sub_parsed):
                    return None
                pseudos.append((pname, tuple(sub_parsed)))
                if pname != "where":
                    spec0 += max_sub_spec[0]
                    spec1 += max_sub_spec[1]
                    spec2 += max_sub_spec[2]
            else:
                return None
        else:
            return None
    if tag is None and not ids and not classes and not attrs and not pseudos:
        return None
    if tag is not None and tag != "*":
        spec2 += 1
    return {
        "tag": tag,
        "ids": tuple(ids),
        "classes": tuple(classes),
        "attrs": tuple(attrs),
        "pseudos": tuple(pseudos),
        "spec": (spec0, spec1, spec2),
    }


def _parse_complex_selector(
    raw_sel: str,
    depth: int = 0,
) -> Optional[Tuple[List[Tuple[Optional[str], Dict[str, Any]]], Tuple[int, int, int]]]:
    """Parse a CSS selector with descendant (' '), child ('>'), adjacent ('+'), or general sibling ('~') combinators."""
    s = raw_sel.strip()
    if not s:
        return None
    parts: List[Tuple[Optional[str], Dict[str, Any]]] = []
    pos = 0
    n = len(s)
    pending_comb: Optional[str] = None
    while pos < n:
        while pos < n and s[pos].isspace():
            pos += 1
        if pos >= n:
            break
        if s[pos] in (">", "+", "~"):
            if not parts or pending_comb is not None:
                return None
            pending_comb = s[pos]
            pos += 1
            continue
        start = pos
        in_bracket = 0
        in_paren = 0
        quote: Optional[str] = None
        while pos < n:
            c = s[pos]
            if quote is not None:
                if c == "\\":
                    pos = _advance_css_escape(s, pos)
                    continue
                if c == quote:
                    quote = None
                pos += 1
                continue
            if c == "\\":
                pos = _advance_css_escape(s, pos)
                continue
            if c in ('"', "'"):
                quote = c
                pos += 1
                continue
            if c == "[":
                in_bracket += 1
                pos += 1
                continue
            if c == "]":
                in_bracket = max(0, in_bracket - 1)
                pos += 1
                continue
            if in_bracket == 0:
                if c == "(":
                    in_paren += 1
                    pos += 1
                    continue
                if c == ")":
                    in_paren = max(0, in_paren - 1)
                    pos += 1
                    continue
            if in_bracket == 0 and in_paren == 0 and (c.isspace() or c in ">+~"):
                break
            pos += 1
        comp = _parse_compound_selector(s[start:pos], depth=depth)
        if comp is None:
            return None
        parts.append((pending_comb or " " if parts else None, comp))
        pending_comb = None
    if not parts or pending_comb is not None:
        return None
    sp0 = sum(p[1]["spec"][0] for p in parts)
    sp1 = sum(p[1]["spec"][1] for p in parts)
    sp2 = sum(p[1]["spec"][2] for p in parts)
    return parts, (sp0, sp1, sp2)


def _split_css_selector_list(sel_text: str) -> List[str]:
    """Split a comma-separated CSS selector list while ignoring commas inside quotes, brackets, parens, or escapes."""
    return _split_css_top_level(sel_text, ",")


def _create_layer_node() -> Dict[str, Any]:
    return {"children": {}, "rank": 0}


def _parse_layer_name(raw: str) -> Optional[List[str]]:
    """Parse a CSS Cascade L5 <layer-name> (dot-separated non-empty idents) into unescaped segments."""
    s = (raw or "").strip()
    if not s or "\x00" in s:
        return None
    segs: List[str] = []
    start = 0
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c == "\\":
            i = _advance_css_escape(s, i)
            continue
        if _is_css_ws(c) or c in ",;{}()":
            return None
        if c == ".":
            raw_seg = s[start:i]
            if not raw_seg:
                return None
            seg = _unescape_css(raw_seg, False)
            if not seg or "\x00" in seg:
                return None
            segs.append(seg)
            i += 1
            start = i
            continue
        i += 1
    last_raw = s[start:]
    if not last_raw:
        return None
    last_seg = _unescape_css(last_raw, False)
    if not last_seg or "\x00" in last_seg:
        return None
    segs.append(last_seg)
    return segs


def _register_layer_path(base_node: Dict[str, Any], segments: List[str]) -> Dict[str, Any]:
    cur = base_node
    for seg in segments:
        nxt = cur["children"].get(seg)
        if nxt is None:
            nxt = _create_layer_node()
            cur["children"][seg] = nxt
        cur = nxt
    return cur


def _assign_layer_ranks(root_node: Dict[str, Any]) -> int:
    next_rank = [0]

    def _dfs(node: Dict[str, Any]) -> None:
        for child in node["children"].values():
            _dfs(child)
        node["rank"] = next_rank[0]
        next_rank[0] += 1

    _dfs(root_node)
    return int(root_node["rank"])


def _parse_at_header(header: str) -> Tuple[str, str]:
    rest = header[1:]
    i = 0
    n = len(rest)
    while i < n:
        c = rest[i]
        if c == "\\":
            i = _advance_css_escape(rest, i)
            continue
        if _is_css_ws(c) or c in ("(", "\x00"):
            break
        i += 1
    at_name = _unescape_css(rest[:i], False).lower()
    while i < n and (_is_css_ws(rest[i]) or rest[i] == "\x00"):
        i += 1
    at_args = rest[i:].strip()
    return at_name, at_args


def _parse_css_rules_from_text(
    css_text: str,
    out_rules: List[Dict[str, Any]],
    order_box: List[int],
    cur_layer_node: Optional[Dict[str, Any]] = None,
    anon_box: Optional[List[int]] = None,
) -> None:
    """Parse CSS stylesheet rules (supporting @media/@supports/@layer priority & statements) with /*...*/ comments stripped."""
    layer_node = cur_layer_node if cur_layer_node is not None else _create_layer_node()
    a_box = anon_box if anon_box is not None else [0]
    clean = _strip_css_comments(css_text)
    n = len(clean)
    pos = 0
    while pos < n:
        while pos < n and (clean[pos].isspace() or clean[pos] == ";"):
            pos += 1
        if pos >= n:
            break
        header_start = pos
        quote: Optional[str] = None
        while pos < n:
            c = clean[pos]
            if quote is not None:
                if c == "\\":
                    pos = _advance_css_escape(clean, pos)
                    continue
                if c == quote:
                    quote = None
                pos += 1
                continue
            if c == "\\":
                pos = _advance_css_escape(clean, pos)
                continue
            if c in ('"', "'"):
                quote = c
                pos += 1
                continue
            if c in ("{", ";"):
                break
            pos += 1
        if pos >= n:
            break
        header = clean[header_start:pos].strip()
        if clean[pos] == ";":
            if header.startswith("@"):
                at_name, at_args = _parse_at_header(header)
                if at_name == "layer" and at_args:
                    items = _split_css_top_level(at_args, ",")
                    parsed_paths: List[List[str]] = []
                    all_valid = len(items) > 0
                    for it in items:
                        segs = _parse_layer_name(it)
                        if segs is None:
                            all_valid = False
                            break
                        parsed_paths.append(segs)
                    if all_valid:
                        for segs in parsed_paths:
                            _register_layer_path(layer_node, segs)
            pos += 1
            continue
        pos += 1
        body_start = pos
        depth = 1
        quote = None
        while pos < n and depth > 0:
            c = clean[pos]
            if quote is not None:
                if c == "\\":
                    pos = _advance_css_escape(clean, pos)
                    continue
                if c == quote:
                    quote = None
                pos += 1
                continue
            if c == "\\":
                pos = _advance_css_escape(clean, pos)
                continue
            if c in ('"', "'"):
                quote = c
                pos += 1
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            pos += 1
        body = clean[body_start:max(body_start, pos - 1)]
        if not header:
            continue
        if header.startswith("@"):
            at_name, at_args = _parse_at_header(header)
            if at_name in ("media", "supports"):
                _parse_css_rules_from_text(body, out_rules, order_box, cur_layer_node=layer_node, anon_box=a_box)
            elif at_name == "layer":
                if not at_args:
                    anon_node = _create_layer_node()
                    layer_node["children"][f"\x00anon_{a_box[0]}"] = anon_node
                    a_box[0] += 1
                    _parse_css_rules_from_text(body, out_rules, order_box, cur_layer_node=anon_node, anon_box=a_box)
                else:
                    segs = _parse_layer_name(at_args)
                    if segs is not None:
                        target_node = _register_layer_path(layer_node, segs)
                        _parse_css_rules_from_text(
                            body, out_rules, order_box, cur_layer_node=target_node, anon_box=a_box
                        )
            continue
        decls = _parse_css_decls(body)
        if not decls:
            continue
        for raw_sel in _split_css_selector_list(header):
            parsed = _parse_complex_selector(raw_sel)
            if parsed is not None:
                parts, spec = parsed
                out_rules.append({
                    "order": order_box[0],
                    "spec": spec,
                    "parts": parts,
                    "decls": decls,
                    "layer_node": layer_node,
                })
                order_box[0] += 1


def _parse_svg_stylesheets(root: ET.Element) -> List[Dict[str, Any]]:
    """Extract and parse all CSS <style> blocks inside an SVG XML tree."""
    rules: List[Dict[str, Any]] = []
    order_box = [0]
    layer_root = _create_layer_node()
    anon_box = [0]
    for node in root.iter():
        if _svg_local_tag(node) != "style":
            continue
        type_val = (node.attrib.get("type") or "").strip().split(";", 1)[0].strip().lower()
        if type_val and type_val != "text/css":
            continue
        body = "".join(node.itertext())
        if body:
            _parse_css_rules_from_text(body, rules, order_box, cur_layer_node=layer_root, anon_box=anon_box)
    unlayered_rank = _assign_layer_ranks(layer_root)
    for r in rules:
        lnode = r.get("layer_node")
        r["layer_rank"] = int(lnode["rank"]) if lnode is not None else unlayered_rank
        r["unlayered_rank"] = unlayered_rank
    return rules


def _matches_compound_el(
    el: ET.Element,
    comp: Dict[str, Any],
    parent_map: Optional[Dict[ET.Element, ET.Element]] = None,
    sibling_map: Optional[Dict[ET.Element, Tuple[Optional[ET.Element], int, int]]] = None,
) -> bool:
    """Return True if an ET.Element satisfies all tag, id, class, attribute, and pseudo-class checks of comp."""
    req_tag = comp["tag"]
    el_tag = _svg_local_tag(el)
    if req_tag is not None and req_tag != "*" and el_tag != req_tag:
        return False
    if comp["ids"]:
        el_id = (el.attrib.get("id") or "").strip()
        for req_id in comp["ids"]:
            if el_id != req_id:
                return False
    if comp["classes"]:
        cls_raw = el.attrib.get("class") or ""
        if not cls_raw:
            return False
        cls_set = set(cls_raw.split())
        for req_cls in comp["classes"]:
            if req_cls not in cls_set:
                return False
    if comp["attrs"]:
        def _match_attr_op(raw_v: str, op: str, aval: str, ci: bool) -> bool:
            cur_v = raw_v.lower() if ci else raw_v
            target = aval.lower() if ci else aval
            if op == "=":
                return cur_v == target
            if op == "~=":
                return bool(target) and (not any(ch.isspace() for ch in target)) and (target in cur_v.split())
            if op == "^=":
                return bool(target) and cur_v.startswith(target)
            if op == "$=":
                return bool(target) and cur_v.endswith(target)
            if op == "*=":
                return bool(target) and (target in cur_v)
            if op == "|=":
                return cur_v == target or cur_v.startswith(f"{target}-")
            return False

        for attr_spec in comp["attrs"]:
            aname, op, aval, ci, ns = attr_spec
            if ns is None:
                vals = [v for k, v in el.attrib.items() if "}" not in k and k.lower() == aname]
            elif ns == "*":
                vals = [v for k, v in el.attrib.items() if k.rsplit("}", 1)[-1].lower() == aname]
            else:
                vals = [v for k, v in el.attrib.items() if "}" in k and k.rsplit("}", 1)[-1].lower() == aname]
            if not vals:
                return False
            if op is not None and aval is not None:
                if not any(_match_attr_op(raw_v, op, aval, ci) for raw_v in vals):
                    return False
    pseudos = comp.get("pseudos")
    if pseudos:
        pmap = parent_map if parent_map is not None else {}
        smap = sibling_map if sibling_map is not None else {}
        parent = pmap.get(el)
        sib_info = smap.get(el)
        type_stats: Optional[Tuple[int, int]] = None

        def _get_type_stats() -> Tuple[int, int]:
            nonlocal type_stats
            if type_stats is not None:
                return type_stats
            if parent is None:
                type_stats = (0, 0)
                return type_stats
            idx_t = 0
            tot_t = 0
            for sib in parent:
                if _svg_local_tag(sib) == el_tag:
                    tot_t += 1
                    if sib is el:
                        idx_t = tot_t
            type_stats = (idx_t, tot_t)
            return type_stats

        for pname, parg in pseudos:
            if pname == "first-child":
                if sib_info is None or sib_info[1] != 1:
                    return False
            elif pname == "last-child":
                if sib_info is None or sib_info[1] != sib_info[2]:
                    return False
            elif pname == "only-child":
                if sib_info is None or sib_info[2] != 1:
                    return False
            elif pname in ("nth-child", "nth-last-child"):
                expr, of_selectors = parg
                if of_selectors is not None:
                    if parent is None:
                        return False
                    idx_f = 0
                    tot_f = 0
                    for sib in parent:
                        if any(_matches_complex_el(sib, pmap, smap, sp, len(sp) - 1) for sp in of_selectors):
                            tot_f += 1
                            if sib is el:
                                idx_f = tot_f
                    if idx_f == 0:
                        return False
                    pos1 = idx_f if pname == "nth-child" else (tot_f - idx_f + 1)
                    if not _matches_nth_expr(pos1, expr):
                        return False
                else:
                    if sib_info is None:
                        return False
                    pos1 = sib_info[1] if pname == "nth-child" else (sib_info[2] - sib_info[1] + 1)
                    if not _matches_nth_expr(pos1, expr):
                        return False
            elif pname == "first-of-type":
                if parent is None or _get_type_stats()[0] != 1:
                    return False
            elif pname == "last-of-type":
                idx_t, tot_t = _get_type_stats()
                if parent is None or tot_t == 0 or idx_t != tot_t:
                    return False
            elif pname == "only-of-type":
                if parent is None or _get_type_stats()[1] != 1:
                    return False
            elif pname == "nth-of-type":
                if parent is None or not _matches_nth_expr(_get_type_stats()[0], parg):
                    return False
            elif pname == "nth-last-of-type":
                idx_t, tot_t = _get_type_stats()
                if parent is None or not _matches_nth_expr(tot_t - idx_t + 1, parg):
                    return False
            elif pname == "root":
                if parent is not None:
                    return False
            elif pname == "empty":
                if len(el) > 0 or bool(el.text):
                    return False
            elif pname == "not":
                for sub_parts in parg:
                    if _matches_complex_el(el, pmap, smap, sub_parts, len(sub_parts) - 1):
                        return False
            elif pname in ("is", "where"):
                if not any(_matches_complex_el(el, pmap, smap, sub_parts, len(sub_parts) - 1) for sub_parts in parg):
                    return False
            else:
                return False
    return True


def _matches_complex_el(
    el: Optional[ET.Element],
    parent_map: Dict[ET.Element, ET.Element],
    sibling_map: Dict[ET.Element, Tuple[Optional[ET.Element], int, int]],
    parts: List[Tuple[Optional[str], Dict[str, Any]]],
    part_idx: int,
) -> bool:
    """Match a complex CSS selector right-to-left against el, its XML ancestors, and preceding siblings."""
    if el is None:
        return False
    comb, comp = parts[part_idx]
    if not _matches_compound_el(el, comp, parent_map=parent_map, sibling_map=sibling_map):
        return False
    if part_idx == 0:
        return True
    if comb == ">":
        return _matches_complex_el(parent_map.get(el), parent_map, sibling_map, parts, part_idx - 1)
    if comb == "+":
        sib_info = sibling_map.get(el)
        prev_el = sib_info[0] if sib_info is not None else None
        return _matches_complex_el(prev_el, parent_map, sibling_map, parts, part_idx - 1)
    if comb == "~":
        sib_info = sibling_map.get(el)
        sib = sib_info[0] if sib_info is not None else None
        while sib is not None:
            if _matches_complex_el(sib, parent_map, sibling_map, parts, part_idx - 1):
                return True
            next_info = sibling_map.get(sib)
            sib = next_info[0] if next_info is not None else None
        return False
    anc = parent_map.get(el)
    while anc is not None:
        if _matches_complex_el(anc, parent_map, sibling_map, parts, part_idx - 1):
            return True
        anc = parent_map.get(anc)
    return False


def _resolve_element_css(
    el: ET.Element,
    parent_map: Dict[ET.Element, ET.Element],
    css_rules: List[Dict[str, Any]],
    sibling_map: Optional[Dict[ET.Element, Tuple[Optional[ET.Element], int, int]]] = None,
) -> Dict[str, str]:
    """Resolve effective CSS properties for el across XML presentation attrs, <style> rules, and inline style."""
    best: Dict[str, Tuple[str, Tuple[int, int, int, int, int, int, int]]] = {}
    smap = sibling_map if sibling_map is not None else {}
    max_layer_rank = int(css_rules[0].get("unlayered_rank", 0)) if css_rules else 0

    def _consider(prop: str, val: str, prio: Tuple[int, int, int, int, int, int, int]) -> None:
        prev = best.get(prop)
        if prev is None or prio >= prev[1]:
            best[prop] = (val, prio)

    for prop in _CSS_RESOLVED_PROPS:
        raw_a = (el.attrib.get(prop) or "").strip()
        if raw_a:
            _consider(prop, raw_a.lower() if prop != "fill" else raw_a, (-1, 0, 0, 0, 0, 0, -1))
    if css_rules:
        for rule in css_rules:
            parts = rule["parts"]
            if not _matches_complex_el(el, parent_map, smap, parts, len(parts) - 1):
                continue
            sp0, sp1, sp2 = rule["spec"]
            order = rule["order"]
            rank = int(rule.get("layer_rank", max_layer_rank))
            for prop, (val, is_imp) in rule["decls"].items():
                if prop not in _CSS_RESOLVED_PROPS:
                    continue
                prio = (1, -rank, 0, sp0, sp1, sp2, order) if is_imp else (0, rank, 0, sp0, sp1, sp2, order)
                _consider(prop, val, prio)
    for prop, (val, is_imp) in _parse_css_decls(el.attrib.get("style")).items():
        if prop not in _CSS_RESOLVED_PROPS:
            continue
        prio = (1, 1, 1, 0, 0, 0, 0) if is_imp else (0, max_layer_rank + 1, 1, 0, 0, 0, 0)
        _consider(prop, val, prio)
    return {k: v for k, (v, _p) in best.items()}


def is_svg_element_display_none(el: ET.Element, css_props: Optional[Dict[str, str]] = None) -> bool:
    """Return True if an SVG element declares display:none or opacity:0 via attrs, <style>, or inline style."""
    if css_props is not None:
        return css_props.get("display") == "none" or _is_zero_opacity(css_props.get("opacity"))
    style_map = _parse_inline_style(el.attrib.get("style"))
    disp = style_map.get("display", (el.attrib.get("display") or "").strip().lower())
    if disp == "none":
        return True
    op = style_map.get("opacity", (el.attrib.get("opacity") or "").strip().lower())
    return _is_zero_opacity(op)


def is_svg_element_visibility_hidden(el: ET.Element, css_props: Optional[Dict[str, str]] = None) -> bool:
    """Return True if an SVG element declares visibility:hidden/collapse via attrs, <style>, or inline style."""
    if css_props is not None:
        return css_props.get("visibility") in ("hidden", "collapse")
    style_map = _parse_inline_style(el.attrib.get("style"))
    vis = style_map.get("visibility", (el.attrib.get("visibility") or "").strip().lower())
    return vis in ("hidden", "collapse")


def is_svg_element_hidden(el: ET.Element, css_props: Optional[Dict[str, str]] = None) -> bool:
    """Return True if an SVG element declares display:none, opacity:0, or visibility:hidden/collapse."""
    return is_svg_element_display_none(el, css_props=css_props) or is_svg_element_visibility_hidden(el, css_props=css_props)


def _effective_svg_attr(
    el: ET.Element,
    name: str,
    inherited: str = "",
    css_props: Optional[Dict[str, str]] = None,
) -> str:
    """Resolve an SVG presentation attribute honoring inline style, <style> rules, XML attribute, and inheritance."""
    lname = name.lower()
    if css_props is not None and lname in _CSS_RESOLVED_PROPS:
        val = css_props.get(lname, "")
        return val if val else inherited
    style_map = _parse_inline_style(el.attrib.get("style"))
    val = style_map.get(lname)
    if not val:
        val = (el.attrib.get(name) or "").strip()
    return val if val else inherited


def _get_use_href(el: ET.Element) -> str:
    """Extract href / xlink:href target reference from a <use> element."""
    href = el.attrib.get("href")
    if href:
        return href.strip()
    for k, v in el.attrib.items():
        local_k = k.rsplit("}", 1)[-1].rsplit(":", 1)[-1].lower()
        if local_k == "href" and v:
            return str(v).strip()
    return ""


def svg_shape_to_path_d(el: ET.Element) -> str:
    """Convert any standard SVG shape (<path>/<line>/<polyline>/<polygon>/<rect>/<circle>/<ellipse>) to exact path d."""
    tag = _svg_local_tag(el)
    if tag == "path":
        return (el.attrib.get("d") or "").strip()
    if tag == "line":
        x1 = parse_svg_len_pt(el.attrib.get("x1"))
        y1 = parse_svg_len_pt(el.attrib.get("y1"))
        x2 = parse_svg_len_pt(el.attrib.get("x2"))
        y2 = parse_svg_len_pt(el.attrib.get("y2"))
        if x1 == x2 and y1 == y2:
            return ""
        return f"M {_fmt_svg_num(x1)} {_fmt_svg_num(y1)} L {_fmt_svg_num(x2)} {_fmt_svg_num(y2)}"
    if tag in ("polyline", "polygon"):
        nums = [float(m.group(0)) for m in _NUM_RE.finditer(el.attrib.get("points") or "")]
        n_pts = len(nums) // 2
        if n_pts < 2:
            return ""
        parts = [f"M {_fmt_svg_num(nums[0])} {_fmt_svg_num(nums[1])}"]
        for i in range(1, n_pts):
            parts.append(f"L {_fmt_svg_num(nums[2 * i])} {_fmt_svg_num(nums[2 * i + 1])}")
        if tag == "polygon":
            parts.append("Z")
        return " ".join(parts)
    if tag == "rect":
        x = parse_svg_len_pt(el.attrib.get("x"))
        y = parse_svg_len_pt(el.attrib.get("y"))
        w = parse_svg_len_pt(el.attrib.get("width"))
        h = parse_svg_len_pt(el.attrib.get("height"))
        if w <= 0.0 or h <= 0.0:
            return ""
        raw_rx = el.attrib.get("rx")
        raw_ry = el.attrib.get("ry")
        rx = parse_svg_len_pt(raw_rx) if raw_rx is not None and raw_rx.strip() != "" else None
        ry = parse_svg_len_pt(raw_ry) if raw_ry is not None and raw_ry.strip() != "" else None
        if rx is None and ry is None:
            rx, ry = 0.0, 0.0
        elif rx is None:
            ry = max(0.0, ry)
            rx = ry
        elif ry is None:
            rx = max(0.0, rx)
            ry = rx
        else:
            rx, ry = max(0.0, rx), max(0.0, ry)
        rx = min(rx, 0.5 * w)
        ry = min(ry, 0.5 * h)
        if rx <= 1e-9 or ry <= 1e-9:
            return (
                f"M {_fmt_svg_num(x)} {_fmt_svg_num(y)} "
                f"L {_fmt_svg_num(x + w)} {_fmt_svg_num(y)} "
                f"L {_fmt_svg_num(x + w)} {_fmt_svg_num(y + h)} "
                f"L {_fmt_svg_num(x)} {_fmt_svg_num(y + h)} Z"
            )
        parts = [f"M {_fmt_svg_num(x + rx)} {_fmt_svg_num(y)}"]
        if w - 2.0 * rx > 1e-9:
            parts.append(f"L {_fmt_svg_num(x + w - rx)} {_fmt_svg_num(y)}")
        parts.append(f"A {_fmt_svg_num(rx)} {_fmt_svg_num(ry)} 0 0 1 {_fmt_svg_num(x + w)} {_fmt_svg_num(y + ry)}")
        if h - 2.0 * ry > 1e-9:
            parts.append(f"L {_fmt_svg_num(x + w)} {_fmt_svg_num(y + h - ry)}")
        parts.append(f"A {_fmt_svg_num(rx)} {_fmt_svg_num(ry)} 0 0 1 {_fmt_svg_num(x + w - rx)} {_fmt_svg_num(y + h)}")
        if w - 2.0 * rx > 1e-9:
            parts.append(f"L {_fmt_svg_num(x + rx)} {_fmt_svg_num(y + h)}")
        parts.append(f"A {_fmt_svg_num(rx)} {_fmt_svg_num(ry)} 0 0 1 {_fmt_svg_num(x)} {_fmt_svg_num(y + h - ry)}")
        if h - 2.0 * ry > 1e-9:
            parts.append(f"L {_fmt_svg_num(x)} {_fmt_svg_num(y + ry)}")
        parts.append(f"A {_fmt_svg_num(rx)} {_fmt_svg_num(ry)} 0 0 1 {_fmt_svg_num(x + rx)} {_fmt_svg_num(y)}")
        parts.append("Z")
        return " ".join(parts)
    if tag == "circle":
        cx = parse_svg_len_pt(el.attrib.get("cx"))
        cy = parse_svg_len_pt(el.attrib.get("cy"))
        r = parse_svg_len_pt(el.attrib.get("r"))
        if r <= 0.0:
            return ""
        return (
            f"M {_fmt_svg_num(cx + r)} {_fmt_svg_num(cy)} "
            f"A {_fmt_svg_num(r)} {_fmt_svg_num(r)} 0 1 0 {_fmt_svg_num(cx - r)} {_fmt_svg_num(cy)} "
            f"A {_fmt_svg_num(r)} {_fmt_svg_num(r)} 0 1 0 {_fmt_svg_num(cx + r)} {_fmt_svg_num(cy)} Z"
        )
    if tag == "ellipse":
        cx = parse_svg_len_pt(el.attrib.get("cx"))
        cy = parse_svg_len_pt(el.attrib.get("cy"))
        rx = parse_svg_len_pt(el.attrib.get("rx"))
        ry = parse_svg_len_pt(el.attrib.get("ry"))
        if rx <= 0.0 or ry <= 0.0:
            return ""
        return (
            f"M {_fmt_svg_num(cx + rx)} {_fmt_svg_num(cy)} "
            f"A {_fmt_svg_num(rx)} {_fmt_svg_num(ry)} 0 1 0 {_fmt_svg_num(cx - rx)} {_fmt_svg_num(cy)} "
            f"A {_fmt_svg_num(rx)} {_fmt_svg_num(ry)} 0 1 0 {_fmt_svg_num(cx + rx)} {_fmt_svg_num(cy)} Z"
        )
    return ""


def _nested_viewport_mat(
    el: ET.Element,
    parent_mat: AffineMat,
    override_w: Optional[float] = None,
    override_h: Optional[float] = None,
) -> AffineMat:
    """Compose transform, x/y offset, and optional viewBox scale/offset for nested <svg> or <symbol>."""
    cur_mat = mul_affine(parent_mat, parse_svg_transform(el.attrib.get("transform")))
    sx_off = parse_svg_len_pt(el.attrib.get("x"))
    sy_off = parse_svg_len_pt(el.attrib.get("y"))
    if sx_off != 0.0 or sy_off != 0.0:
        cur_mat = mul_affine(cur_mat, (1.0, 0.0, 0.0, 1.0, sx_off, sy_off))
    n_vb = parse_svg_viewbox(el)
    if n_vb is not None:
        vx, vy, vw, vh = n_vb
        nw = override_w if (override_w is not None and override_w > 0.0) else parse_svg_len_pt(el.attrib.get("width"))
        nh = override_h if (override_h is not None and override_h > 0.0) else parse_svg_len_pt(el.attrib.get("height"))
        if nw > 0.0 and nh > 0.0:
            cur_mat = mul_affine(cur_mat, (nw / vw, 0.0, 0.0, nh / vh, 0.0, 0.0))
        if vx != 0.0 or vy != 0.0:
            cur_mat = mul_affine(cur_mat, (1.0, 0.0, 0.0, 1.0, -vx, -vy))
    return cur_mat


def _shape_to_path_element(
    el: ET.Element,
    inherited_fill: str = "",
    inherited_fill_rule: str = "nonzero",
    css_props: Optional[Dict[str, str]] = None,
) -> Optional[ET.Element]:
    """Normalize any rendered SVG shape into a <path>-compatible ET.Element carrying d, fill, and fill-rule."""
    d_str = svg_shape_to_path_d(el)
    if not d_str:
        return None
    eff_fill = _effective_svg_attr(el, "fill", inherited_fill, css_props=css_props)
    eff_fr = _effective_svg_attr(el, "fill-rule", inherited_fill_rule, css_props=css_props) or "nonzero"
    if (
        _svg_local_tag(el) == "path"
        and not el.attrib.get("style")
        and (el.attrib.get("fill") or "").strip().lower() == eff_fill.lower()
        and (el.attrib.get("fill-rule") or "nonzero").strip().lower() == eff_fr.lower()
    ):
        return el
    attrib: Dict[str, str] = {"d": d_str, "fill-rule": eff_fr}
    if eff_fill:
        attrib["fill"] = eff_fill
    for keep_k in ("id", "data-operation", "data-host-layer"):
        if keep_k in el.attrib:
            attrib[keep_k] = el.attrib[keep_k]
    return ET.Element("path", attrib)


def collect_svg_cut_and_pen_groups(
    root: ET.Element,
    base_mat: AffineMat = IDENTITY_MAT,
) -> Dict[str, Any]:
    """Canonical SVG DOM extractor for cut/pen groups, transforms, CSS/inline visibility, non-<path> shapes, and <use> refs."""
    cut_groups: List[Tuple[str, List[Tuple[ET.Element, AffineMat]]]] = []
    pen_groups: List[Tuple[str, str, List[Tuple[ET.Element, AffineMat]]]] = []
    cut_entries: List[Tuple[str, List[Tuple[ET.Element, AffineMat]], Optional[ET.Element]]] = []
    pen_entries: List[Tuple[str, str, List[Tuple[ET.Element, AffineMat]], Optional[ET.Element]]] = []
    display_none_cut_shapes: List[Tuple[ET.Element, AffineMat]] = []
    seen_ids: set[str] = set()
    dup_ids: set[str] = set()
    hidden_cut_count = 0
    hidden_pen_count = 0

    id_map: Dict[str, ET.Element] = {}
    parent_map: Dict[ET.Element, ET.Element] = {}
    sibling_map: Dict[ET.Element, Tuple[Optional[ET.Element], int, int]] = {}
    for node in root.iter():
        nid = (node.attrib.get("id") or "").strip()
        if nid and nid not in id_map:
            id_map[nid] = node
        children = list(node)
        total_ch = len(children)
        prev_ch: Optional[ET.Element] = None
        for idx_ch, ch in enumerate(children, start=1):
            parent_map[ch] = node
            sibling_map[ch] = (prev_ch, idx_ch, total_ch)
            prev_ch = ch

    css_rules = _parse_svg_stylesheets(root)
    css_cache: Dict[int, Dict[str, str]] = {}

    def _el_css(el: ET.Element) -> Dict[str, str]:
        key = id(el)
        cached = css_cache.get(key)
        if cached is None:
            cached = _resolve_element_css(el, parent_map, css_rules, sibling_map=sibling_map)
            css_cache[key] = cached
        return cached

    root_mat = mul_affine(base_mat, parse_svg_transform(root.attrib.get("transform")))
    root_css = _el_css(root)
    root_disp_none = is_svg_element_display_none(root, css_props=root_css)
    root_vis_hid = is_svg_element_visibility_hidden(root, css_props=root_css)
    root_fill = _effective_svg_attr(root, "fill", "", css_props=root_css)
    root_fr = _effective_svg_attr(root, "fill-rule", "nonzero", css_props=root_css) or "nonzero"
    root_paint = _resolve_paint_state(root_css, _DEFAULT_SVG_PAINT)

    def _record_id(raw_id: str) -> None:
        cid = (raw_id or "").strip()
        if not cid:
            return
        if cid in seen_ids:
            dup_ids.add(cid)
        else:
            seen_ids.add(cid)

    def _is_pen_el(el: ET.Element) -> bool:
        pid = (el.attrib.get("id") or "").strip()
        op = (el.attrib.get("data-operation") or "").strip().lower()
        return op == "draw" or ("_Pen_" in pid and not pid.endswith("_PenGroup"))

    def _resolve_pen_host(el: ET.Element, pid: str) -> str:
        host_id = (el.attrib.get("data-host-layer") or "").strip()
        if not host_id:
            m = _PEN_ID_HOST_RE.match(pid)
            host_id = f"{m.group(1)}_Cut" if m else ""
        return host_id

    def _expand_use_target(
        target: ET.Element,
        cur_mat: AffineMat,
        cur_disp_none: bool,
        cur_vis_hid: bool,
        cur_fill: str,
        cur_fr: str,
        cur_paint: Dict[str, str],
        use_stack: FrozenSet[str],
        use_depth: int,
        is_pen: bool = False,
        override_w: Optional[float] = None,
        override_h: Optional[float] = None,
    ) -> Tuple[List[Tuple[ET.Element, AffineMat]], List[Tuple[ET.Element, AffineMat]], int]:
        t_tag = _svg_local_tag(target)
        t_css = _el_css(target)
        t_disp_none = cur_disp_none or is_svg_element_display_none(target, css_props=t_css)
        t_vis_hid = cur_vis_hid or is_svg_element_visibility_hidden(target, css_props=t_css)
        t_fill = _effective_svg_attr(target, "fill", cur_fill, css_props=t_css)
        t_fr = _effective_svg_attr(target, "fill-rule", cur_fr, css_props=t_css) or "nonzero"
        t_paint = _resolve_paint_state(t_css, cur_paint)
        if t_tag in ("svg", "symbol"):
            t_mat = _nested_viewport_mat(target, cur_mat, override_w=override_w, override_h=override_h)
        else:
            t_mat = mul_affine(cur_mat, parse_svg_transform(target.attrib.get("transform")))
        if t_tag in _SHAPE_SVG_TAGS:
            pe = _shape_to_path_element(target, inherited_fill=t_fill, inherited_fill_rule=t_fr, css_props=t_css)
            if pe is None:
                return [], [], 0
            t_zero_paint = _is_zero_paint_pen(t_paint) if is_pen else _is_zero_paint_cut(t_paint)
            if t_vis_hid:
                return [], [], 1
            if t_disp_none or t_zero_paint:
                return [], [(pe, t_mat)], 1
            return [(pe, t_mat)], [], 0
        if t_tag == "use":
            return _expand_use_element(
                target,
                cur_mat,
                cur_disp_none,
                cur_vis_hid,
                cur_fill,
                cur_fr,
                cur_paint,
                use_stack=use_stack,
                use_depth=use_depth,
                is_pen=is_pen,
            )
        if t_tag in _SKIP_SVG_TAGS and t_tag != "symbol":
            return [], [], 0
        out_vis: List[Tuple[ET.Element, AffineMat]] = []
        out_disp: List[Tuple[ET.Element, AffineMat]] = []
        hid_cnt = 0
        for ch in target:
            c_tag = _svg_local_tag(ch)
            if c_tag in _SKIP_SVG_TAGS:
                continue
            sub_v, sub_d, sub_h = _expand_use_target(
                ch,
                t_mat,
                t_disp_none,
                t_vis_hid,
                t_fill,
                t_fr,
                t_paint,
                use_stack=use_stack,
                use_depth=use_depth,
                is_pen=is_pen,
            )
            out_vis.extend(sub_v)
            out_disp.extend(sub_d)
            hid_cnt += sub_h
        return out_vis, out_disp, hid_cnt

    def _expand_use_element(
        use_el: ET.Element,
        parent_mat: AffineMat,
        parent_disp_none: bool,
        parent_vis_hid: bool,
        parent_fill: str,
        parent_fr: str,
        parent_paint: Dict[str, str],
        use_stack: FrozenSet[str] = frozenset(),
        use_depth: int = 0,
        is_pen: bool = False,
    ) -> Tuple[List[Tuple[ET.Element, AffineMat]], List[Tuple[ET.Element, AffineMat]], int]:
        if use_depth >= _MAX_USE_DEPTH:
            return [], [], 0
        href = _get_use_href(use_el)
        if not href.startswith("#"):
            return [], [], 0
        target_id = href[1:].strip()
        if not target_id or target_id in use_stack:
            return [], [], 0
        target = id_map.get(target_id)
        if target is None:
            return [], [], 0
        u_mat = mul_affine(parent_mat, parse_svg_transform(use_el.attrib.get("transform")))
        ux = parse_svg_len_pt(use_el.attrib.get("x"))
        uy = parse_svg_len_pt(use_el.attrib.get("y"))
        if ux != 0.0 or uy != 0.0:
            u_mat = mul_affine(u_mat, (1.0, 0.0, 0.0, 1.0, ux, uy))
        u_w = parse_svg_len_pt(use_el.attrib.get("width"))
        u_h = parse_svg_len_pt(use_el.attrib.get("height"))
        u_css = _el_css(use_el)
        u_disp_none = parent_disp_none or is_svg_element_display_none(use_el, css_props=u_css)
        u_vis_hid = parent_vis_hid or is_svg_element_visibility_hidden(use_el, css_props=u_css)
        u_fill = _effective_svg_attr(use_el, "fill", parent_fill, css_props=u_css)
        u_fr = _effective_svg_attr(use_el, "fill-rule", parent_fr, css_props=u_css) or "nonzero"
        u_paint = _resolve_paint_state(u_css, parent_paint)
        return _expand_use_target(
            target,
            u_mat,
            u_disp_none,
            u_vis_hid,
            u_fill,
            u_fr,
            u_paint,
            use_stack=use_stack | {target_id},
            use_depth=use_depth + 1,
            is_pen=is_pen,
            override_w=u_w if u_w > 0.0 else None,
            override_h=u_h if u_h > 0.0 else None,
        )

    def _gather_desc_shapes(
        el: ET.Element,
        cur_mat: AffineMat,
        cur_disp_none: bool,
        cur_vis_hid: bool,
        cur_fill: str,
        cur_fr: str,
        cur_paint: Dict[str, str],
    ) -> Tuple[List[Tuple[ET.Element, AffineMat]], int]:
        """Collect descendant pen shapes (including display:none strokes drawn by CriCanvas) and count hidden/zero-paint pen shapes."""
        out: List[Tuple[ET.Element, AffineMat]] = []
        hid_pen = 0
        for ch in el:
            t = _svg_local_tag(ch)
            if t in _SKIP_SVG_TAGS:
                continue
            ch_css = _el_css(ch)
            ch_disp_none = cur_disp_none or is_svg_element_display_none(ch, css_props=ch_css)
            ch_vis_hid = cur_vis_hid or is_svg_element_visibility_hidden(ch, css_props=ch_css)
            ch_fill = _effective_svg_attr(ch, "fill", cur_fill, css_props=ch_css)
            ch_fr = _effective_svg_attr(ch, "fill-rule", cur_fr, css_props=ch_css) or "nonzero"
            ch_paint = _resolve_paint_state(ch_css, cur_paint)
            if t in _SHAPE_SVG_TAGS:
                _record_id(ch.attrib.get("id", ""))
                ch_mat = mul_affine(cur_mat, parse_svg_transform(ch.attrib.get("transform")))
                pe = _shape_to_path_element(ch, inherited_fill=ch_fill, inherited_fill_rule=ch_fr, css_props=ch_css)
                ch_zero_pen = _is_zero_paint_pen(ch_paint)
                if ch_disp_none or ch_vis_hid or (pe is not None and ch_zero_pen):
                    if pe is not None or is_svg_element_hidden(ch, css_props=ch_css):
                        hid_pen += 1
                    # CriCanvas.wasm ignores display:none/zero-stroke and physically draws it -> retain for pen-OOB audit!
                    if pe is not None and (not ch_vis_hid):
                        out.append((pe, ch_mat))
                elif pe is not None:
                    out.append((pe, ch_mat))
            elif t == "use":
                _record_id(ch.attrib.get("id", ""))
                exp_vis, exp_disp, exp_h = _expand_use_element(
                    ch, cur_mat, cur_disp_none, cur_vis_hid, cur_fill, cur_fr, cur_paint, is_pen=True
                )
                out.extend(exp_vis)
                out.extend(exp_disp)
                hid_pen += exp_h
            else:
                if t == "g":
                    _record_id(ch.attrib.get("id", ""))
                    ch_mat = mul_affine(cur_mat, parse_svg_transform(ch.attrib.get("transform")))
                elif t == "svg":
                    _record_id(ch.attrib.get("id", ""))
                    ch_mat = _nested_viewport_mat(ch, cur_mat)
                else:
                    ch_mat = mul_affine(cur_mat, parse_svg_transform(ch.attrib.get("transform")))
                sub_s, sub_h = _gather_desc_shapes(ch, ch_mat, ch_disp_none, ch_vis_hid, ch_fill, ch_fr, ch_paint)
                out.extend(sub_s)
                hid_pen += sub_h
                if (ch_disp_none or ch_vis_hid) and sub_h == 0 and is_svg_element_hidden(ch, css_props=ch_css):
                    hid_pen += 1
        return out, hid_pen

    def _collect_direct_shapes(
        parent_el: ET.Element,
        cur_mat: AffineMat,
        enc_pg: Optional[ET.Element],
        parent_disp_none: bool,
        parent_vis_hid: bool,
        parent_fill: str,
        parent_fr: str,
        parent_paint: Dict[str, str],
    ) -> Tuple[List[Tuple[ET.Element, AffineMat]], int]:
        """Split direct shape/<use> children into cut shapes vs bare pen/draw entries, tracking hidden/zero-paint shapes."""
        nonlocal hidden_pen_count
        cut_out: List[Tuple[ET.Element, AffineMat]] = []
        hid_cut = 0
        for ch in parent_el:
            t = _svg_local_tag(ch)
            if t not in _SHAPE_SVG_TAGS and t != "use":
                continue
            pid = (ch.attrib.get("id") or "").strip()
            _record_id(pid)
            is_pen = _is_pen_el(ch)
            if t == "use":
                exp_vis, exp_disp, exp_hid = _expand_use_element(
                    ch, cur_mat, parent_disp_none, parent_vis_hid, parent_fill, parent_fr, parent_paint, is_pen=is_pen
                )
                if is_pen:
                    host_id = _resolve_pen_host(ch, pid)
                    p_list = exp_vis + exp_disp
                    hidden_pen_count += exp_hid
                    pen_groups.append((pid, host_id, p_list))
                    pen_entries.append((pid, host_id, p_list, enc_pg))
                else:
                    cut_out.extend(exp_vis)
                    display_none_cut_shapes.extend(exp_disp)
                    hid_cut += exp_hid
                continue
            ch_css = _el_css(ch)
            ch_disp_none = parent_disp_none or is_svg_element_display_none(ch, css_props=ch_css)
            ch_vis_hid = parent_vis_hid or is_svg_element_visibility_hidden(ch, css_props=ch_css)
            ch_mat = mul_affine(cur_mat, parse_svg_transform(ch.attrib.get("transform")))
            ch_fill = _effective_svg_attr(ch, "fill", parent_fill, css_props=ch_css)
            ch_fr = _effective_svg_attr(ch, "fill-rule", parent_fr, css_props=ch_css) or "nonzero"
            ch_paint = _resolve_paint_state(ch_css, parent_paint)
            pe = _shape_to_path_element(ch, inherited_fill=ch_fill, inherited_fill_rule=ch_fr, css_props=ch_css)
            if is_pen:
                host_id = _resolve_pen_host(ch, pid)
                ch_zero_pen = _is_zero_paint_pen(ch_paint)
                if ch_disp_none or ch_vis_hid or (pe is not None and ch_zero_pen):
                    if pe is not None or is_svg_element_hidden(ch, css_props=ch_css):
                        hidden_pen_count += 1
                p_list = [(pe, ch_mat)] if (pe is not None and not ch_vis_hid) else []
                pen_groups.append((pid, host_id, p_list))
                pen_entries.append((pid, host_id, p_list, enc_pg))
            else:
                if pe is not None:
                    if ch_vis_hid:
                        hid_cut += 1
                    elif ch_disp_none or _is_zero_paint_cut(ch_paint):
                        hid_cut += 1
                        display_none_cut_shapes.append((pe, ch_mat))
                    else:
                        cut_out.append((pe, ch_mat))
        return cut_out, hid_cut

    def _walk(
        parent: ET.Element,
        parent_mat: AffineMat,
        enclosing_pg: Optional[ET.Element] = None,
        parent_disp_none: bool = False,
        parent_vis_hid: bool = False,
        parent_fill: str = "",
        parent_fr: str = "nonzero",
        parent_paint: Optional[Dict[str, str]] = None,
    ) -> None:
        nonlocal hidden_cut_count, hidden_pen_count
        p_paint = parent_paint if parent_paint is not None else _DEFAULT_SVG_PAINT
        for child in parent:
            tag = _svg_local_tag(child)
            if tag in _SKIP_SVG_TAGS or tag in _SHAPE_SVG_TAGS or tag == "use":
                continue
            if tag == "svg":
                _record_id(child.attrib.get("id", ""))
                s_mat = _nested_viewport_mat(child, parent_mat)
                s_css = _el_css(child)
                s_disp_none = parent_disp_none or is_svg_element_display_none(child, css_props=s_css)
                s_vis_hid = parent_vis_hid or is_svg_element_visibility_hidden(child, css_props=s_css)
                s_fill = _effective_svg_attr(child, "fill", parent_fill, css_props=s_css)
                s_fr = _effective_svg_attr(child, "fill-rule", parent_fr, css_props=s_css) or "nonzero"
                s_paint = _resolve_paint_state(s_css, p_paint)
                before_cuts = len(cut_groups)
                s_paths, s_hid = _collect_direct_shapes(
                    child, s_mat, enclosing_pg, s_disp_none, s_vis_hid, s_fill, s_fr, s_paint
                )
                if s_paths:
                    s_id = (child.attrib.get("id") or "").strip() or f"nested_svg_{len(cut_groups)}"
                    cut_groups.append((s_id, s_paths))
                    cut_entries.append((s_id, s_paths, enclosing_pg))
                    hidden_cut_count += s_hid
                _walk(
                    child,
                    s_mat,
                    enclosing_pg=enclosing_pg,
                    parent_disp_none=s_disp_none,
                    parent_vis_hid=s_vis_hid,
                    parent_fill=s_fill,
                    parent_fr=s_fr,
                    parent_paint=s_paint,
                )
                if len(cut_groups) == before_cuts and s_hid > 0:
                    s_id = (child.attrib.get("id") or "").strip() or f"hidden_svg_{len(cut_groups)}"
                    cut_groups.append((s_id, []))
                    cut_entries.append((s_id, [], enclosing_pg))
                continue
            if tag != "g":
                continue
            g_mat = mul_affine(parent_mat, parse_svg_transform(child.attrib.get("transform")))
            gid = (child.attrib.get("id") or "").strip()
            _record_id(gid)
            g_css = _el_css(child)
            g_disp_none = parent_disp_none or is_svg_element_display_none(child, css_props=g_css)
            g_vis_hid = parent_vis_hid or is_svg_element_visibility_hidden(child, css_props=g_css)
            g_fill = _effective_svg_attr(child, "fill", parent_fill, css_props=g_css)
            g_fr = _effective_svg_attr(child, "fill-rule", parent_fr, css_props=g_css) or "nonzero"
            g_paint = _resolve_paint_state(g_css, p_paint)
            op = (child.attrib.get("data-operation") or "").strip().lower()
            if op == "draw" or ("_Pen_" in gid and not gid.endswith("_PenGroup")):
                host_id = _resolve_pen_host(child, gid)
                p_paths, p_hid = _gather_desc_shapes(child, g_mat, g_disp_none, g_vis_hid, g_fill, g_fr, g_paint)
                if (g_disp_none or g_vis_hid) and p_hid == 0:
                    p_hid = 1
                hidden_pen_count += p_hid
                pen_groups.append((gid, host_id, p_paths))
                pen_entries.append((gid, host_id, p_paths, enclosing_pg))
                continue
            if gid.endswith("_PenGroup"):
                before_cuts = len(cut_groups)
                direct_paths, dir_hid = _collect_direct_shapes(
                    child, g_mat, child, g_disp_none, g_vis_hid, g_fill, g_fr, g_paint
                )
                if direct_paths:
                    dc_id = f"{gid}_DirectCut"
                    cut_groups.append((dc_id, direct_paths))
                    cut_entries.append((dc_id, direct_paths, child))
                    hidden_cut_count += dir_hid
                _walk(
                    child,
                    g_mat,
                    enclosing_pg=child,
                    parent_disp_none=g_disp_none,
                    parent_vis_hid=g_vis_hid,
                    parent_fill=g_fill,
                    parent_fr=g_fr,
                    parent_paint=g_paint,
                )
                if len(cut_groups) == before_cuts:
                    cut_groups.append((gid, []))
                    cut_entries.append((gid, [], child))
                elif not direct_paths and dir_hid > 0:
                    hidden_cut_count += dir_hid
                continue
            before_cuts = len(cut_groups)
            direct_paths, dir_hid = _collect_direct_shapes(
                child, g_mat, enclosing_pg, g_disp_none, g_vis_hid, g_fill, g_fr, g_paint
            )
            if direct_paths:
                cut_id = gid or f"cut_group_{len(cut_groups)}"
                cut_groups.append((cut_id, direct_paths))
                cut_entries.append((cut_id, direct_paths, enclosing_pg))
                hidden_cut_count += dir_hid
            if any(_svg_local_tag(c) in ("g", "svg") for c in child):
                _walk(
                    child,
                    g_mat,
                    enclosing_pg=enclosing_pg,
                    parent_disp_none=g_disp_none,
                    parent_vis_hid=g_vis_hid,
                    parent_fill=g_fill,
                    parent_fr=g_fr,
                    parent_paint=g_paint,
                )
            if len(cut_groups) == before_cuts:
                # Empty leaf <g>, visibility="hidden" / display="none" / zero-paint <g>, or container emitting zero visible cut geometry
                empty_id = gid or f"empty_group_{len(cut_groups)}"
                cut_groups.append((empty_id, []))
                cut_entries.append((empty_id, [], enclosing_pg))
            elif not direct_paths and dir_hid > 0:
                hidden_cut_count += dir_hid

    _walk(
        root,
        root_mat,
        enclosing_pg=None,
        parent_disp_none=root_disp_none,
        parent_vis_hid=root_vis_hid,
        parent_fill=root_fill,
        parent_fr=root_fr,
        parent_paint=root_paint,
    )
    top_paths, top_hid = _collect_direct_shapes(
        root, root_mat, None, root_disp_none, root_vis_hid, root_fill, root_fr, root_paint
    )
    if top_paths:
        top_id = (root.attrib.get("id") or "").strip() or "root_paths"
        cut_groups.append((top_id, top_paths))
        cut_entries.append((top_id, top_paths, None))
        hidden_cut_count += top_hid
    elif top_hid > 0:
        top_id = (root.attrib.get("id") or "").strip() or f"hidden_root_{len(cut_groups)}"
        cut_groups.append((top_id, []))
        cut_entries.append((top_id, [], None))
        hidden_cut_count += max(0, top_hid - 1)

    return {
        "cut_groups": cut_groups,
        "pen_groups": pen_groups,
        "cut_entries": cut_entries,
        "pen_entries": pen_entries,
        "duplicate_ids": sorted(dup_ids),
        "hidden_cut_count": int(hidden_cut_count),
        "hidden_pen_count": int(hidden_pen_count),
        "display_none_cut_shapes": display_none_cut_shapes,
    }


def mul_affine(m1: AffineMat, m2: AffineMat) -> AffineMat:
    """Compose two SVG 2D affine matrices [a, b, c, d, e, f] in SVG order (m1 applied after m2)."""
    return (
        m1[0] * m2[0] + m1[2] * m2[1],
        m1[1] * m2[0] + m1[3] * m2[1],
        m1[0] * m2[2] + m1[2] * m2[3],
        m1[1] * m2[2] + m1[3] * m2[3],
        m1[0] * m2[4] + m1[2] * m2[5] + m1[4],
        m1[1] * m2[4] + m1[3] * m2[5] + m1[5],
    )


def apply_affine(mat: AffineMat, x: float, y: float) -> Tuple[float, float]:
    """Transform a 2D point (x, y) by an SVG affine matrix."""
    return (mat[0] * x + mat[2] * y + mat[4], mat[1] * x + mat[3] * y + mat[5])


def invert_affine(mat: AffineMat) -> Optional[AffineMat]:
    """Return inverse of an SVG affine matrix, or None if singular."""
    a, b, c, d, e, f = mat
    det = a * d - b * c
    if abs(det) <= 1e-12:
        return None
    inv_det = 1.0 / det
    return (
        d * inv_det,
        -b * inv_det,
        -c * inv_det,
        a * inv_det,
        (c * f - d * e) * inv_det,
        (b * e - a * f) * inv_det,
    )


def parse_svg_transform(t_str: Optional[str]) -> AffineMat:
    """Parse an SVG transform attribute (matrix, translate, scale, rotate, skewX, skewY) into an affine matrix."""
    if not t_str or not t_str.strip():
        return IDENTITY_MAT
    cur = IDENTITY_MAT
    for m in _TRANSFORM_FN_RE.finditer(t_str):
        fn = m.group(1).strip()
        vals = [float(nm.group(0)) for nm in _NUM_RE.finditer(m.group(2))]
        if fn == "translate" and len(vals) >= 1:
            local = (1.0, 0.0, 0.0, 1.0, vals[0], vals[1] if len(vals) >= 2 else 0.0)
            cur = mul_affine(cur, local)
        elif fn == "scale" and len(vals) >= 1:
            local = (vals[0], 0.0, 0.0, vals[1] if len(vals) >= 2 else vals[0], 0.0, 0.0)
            cur = mul_affine(cur, local)
        elif fn == "rotate" and len(vals) >= 1:
            rad = math.radians(vals[0])
            ca, sa = math.cos(rad), math.sin(rad)
            rot = (ca, sa, -sa, ca, 0.0, 0.0)
            if len(vals) >= 3:
                cur = mul_affine(cur, (1.0, 0.0, 0.0, 1.0, vals[1], vals[2]))
                cur = mul_affine(cur, rot)
                cur = mul_affine(cur, (1.0, 0.0, 0.0, 1.0, -vals[1], -vals[2]))
            else:
                cur = mul_affine(cur, rot)
        elif fn == "skewX" and len(vals) >= 1:
            cur = mul_affine(cur, (1.0, 0.0, math.tan(math.radians(vals[0])), 1.0, 0.0, 0.0))
        elif fn == "skewY" and len(vals) >= 1:
            cur = mul_affine(cur, (1.0, math.tan(math.radians(vals[0])), 0.0, 1.0, 0.0, 0.0))
        elif fn == "matrix" and len(vals) >= 6:
            cur = mul_affine(cur, (vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]))
    return cur


def _read_num(d: str, pos: int):
    m_ws = _SKIP_WS_RE.match(d, pos)
    if m_ws:
        pos = m_ws.end()
    m = _NUM_RE.match(d, pos)
    if not m:
        return None
    return float(m.group(0)), m.end()


def _read_flag(d: str, pos: int):
    m_ws = _SKIP_WS_RE.match(d, pos)
    if m_ws:
        pos = m_ws.end()
    m = _FLAG_RE.match(d, pos)
    if not m:
        return None
    return int(m.group(0)), m.end()


def _cubic_len(x0: float, y0: float, x1: float, y1: float, x2: float, y2: float, x3: float, y3: float) -> float:
    """Measure cubic Bezier arc length via adaptive 5-point Gauss-Legendre quadrature on |B'(t)|."""
    poly = math.hypot(x1 - x0, y1 - y0) + math.hypot(x2 - x1, y2 - y1) + math.hypot(x3 - x2, y3 - y2)
    ch = math.hypot(x3 - x0, y3 - y0)
    if poly <= 1e-12 or (poly - ch) <= 1e-6 * poly:
        return 0.5 * (poly + ch)

    ax = 3.0 * (-x0 + 3.0 * x1 - 3.0 * x2 + x3)
    ay = 3.0 * (-y0 + 3.0 * y1 - 3.0 * y2 + y3)
    bx = 6.0 * (x0 - 2.0 * x1 + x2)
    by = 6.0 * (y0 - 2.0 * y1 + y2)
    cx = 3.0 * (x1 - x0)
    cy = 3.0 * (y1 - y0)

    def _gl5(t0: float, t1: float) -> float:
        half = 0.5 * (t1 - t0)
        mid = 0.5 * (t0 + t1)
        acc = 0.0
        for node, w in _GL5_CUBIC:
            t = mid + half * node
            acc += w * math.hypot((ax * t + bx) * t + cx, (ay * t + by) * t + cy)
        return half * acc

    def _sub(t0: float, t1: float, whole: float, tol: float, depth: int) -> float:
        tm = 0.5 * (t0 + t1)
        left = _gl5(t0, tm)
        right = _gl5(tm, t1)
        comb = left + right
        if depth <= 0 or abs(comb - whole) <= tol:
            return comb
        return _sub(t0, tm, left, 0.5 * tol, depth - 1) + _sub(tm, t1, right, 0.5 * tol, depth - 1)

    whole = _gl5(0.0, 1.0)
    tol = max(1e-7, 1e-5 * whole)
    return _sub(0.0, 1.0, whole, tol, 8)


def _quad_len(x0: float, y0: float, x1: float, y1: float, x2: float, y2: float, steps: int = 8) -> float:
    """Measure exact quadratic Bezier arc length via closed-form integral of |B'(t)| (with linear/collinear fallbacks)."""
    del steps
    bx = x1 - x0
    by = y1 - y0
    ax = x0 - 2.0 * x1 + x2
    ay = y0 - 2.0 * y1 + y2
    s0 = math.hypot(bx, by)
    s1 = math.hypot(x2 - x1, y2 - y1)
    poly = s0 + s1
    if poly <= 1e-12:
        return 0.0
    sqrt_a = math.hypot(ax, ay)
    if sqrt_a <= 1e-3 * poly:
        # Nearly linear quadratic (|a| << |b|): 5-point Gauss-Legendre on |B'(t)| is machine-exact
        acc = 0.0
        for node, w in _GL5_CUBIC:
            t = 0.5 * (1.0 + node)
            acc += w * math.hypot(bx + t * ax, by + t * ay)
        return acc
    u0 = (ax * bx + ay * by) / sqrt_a
    u1 = u0 + sqrt_a
    k = abs(ax * by - ay * bx) / sqrt_a
    if k <= 1e-12 * poly:
        # Collinear control points (monotonic segment or exact 180-deg foldback): lim_{k->0} k^2 asinh(u/k) == 0
        return (u1 * abs(u1) - u0 * abs(u0)) / sqrt_a
    return (u1 * s1 - u0 * s0 + k * k * (math.asinh(u1 / k) - math.asinh(u0 / k))) / sqrt_a


def _vec_angle(ux: float, uy: float, vx: float, vy: float) -> float:
    mag = math.hypot(ux, uy) * math.hypot(vx, vy)
    cos_v = max(-1.0, min(1.0, (ux * vx + uy * vy) / max(1e-12, mag)))
    ang = math.acos(cos_v)
    return -ang if (ux * vy - uy * vx) < 0.0 else ang


def _arc_center_params(
    x0: float,
    y0: float,
    rx: float,
    ry: float,
    x_rot_deg: float,
    large_arc: int,
    sweep: int,
    x1: float,
    y1: float,
):
    """Convert SVG endpoint arc parameterization to center parameterization (W3C SVG F.6.5/F.6.6)."""
    if x0 == x1 and y0 == y1:
        return None
    rx, ry = abs(rx), abs(ry)
    if rx < 1e-9 or ry < 1e-9:
        return None
    phi = math.radians(x_rot_deg % 360.0)
    cos_p, sin_p = math.cos(phi), math.sin(phi)
    dx2 = 0.5 * (x0 - x1)
    dy2 = 0.5 * (y0 - y1)
    x1p = cos_p * dx2 + sin_p * dy2
    y1p = -sin_p * dx2 + cos_p * dy2
    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1.0:
        s_lam = math.sqrt(lam)
        rx *= s_lam
        ry *= s_lam
    rx2, ry2 = rx * rx, ry * ry
    x1p2, y1p2 = x1p * x1p, y1p * y1p
    num = max(0.0, rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2)
    den = max(1e-12, rx2 * y1p2 + ry2 * x1p2)
    coef = math.sqrt(num / den)
    if large_arc == sweep:
        coef = -coef
    cxp = coef * (rx * y1p / ry)
    cyp = coef * (-ry * x1p / rx)
    cx = cos_p * cxp - sin_p * cyp + 0.5 * (x0 + x1)
    cy = sin_p * cxp + cos_p * cyp + 0.5 * (y0 + y1)
    ux, uy = (x1p - cxp) / rx, (y1p - cyp) / ry
    vx, vy = (-x1p - cxp) / rx, (-y1p - cyp) / ry
    theta1 = _vec_angle(1.0, 0.0, ux, uy)
    dtheta = _vec_angle(ux, uy, vx, vy)
    if sweep == 0 and dtheta > 0.0:
        dtheta -= 2.0 * math.pi
    elif sweep == 1 and dtheta < 0.0:
        dtheta += 2.0 * math.pi
    return cx, cy, rx, ry, cos_p, sin_p, theta1, dtheta


def _arc_len(
    x0: float,
    y0: float,
    rx: float,
    ry: float,
    x_rot_deg: float,
    large_arc: int,
    sweep: int,
    x1: float,
    y1: float,
    mat: AffineMat = IDENTITY_MAT,
) -> float:
    """Measure affine-transformed elliptical arc length via center parameterization and Simpson integration."""
    if x0 == x1 and y0 == y1:
        return 0.0
    params = _arc_center_params(x0, y0, rx, ry, x_rot_deg, large_arc, sweep, x1, y1)
    if params is None:
        tx0, ty0 = apply_affine(mat, x0, y0)
        tx1, ty1 = apply_affine(mat, x1, y1)
        return math.hypot(tx1 - tx0, ty1 - ty0)
    _cx, _cy, rx, ry, cos_p, sin_p, theta1, dtheta = params
    a, b, c, d, _e, _f = mat
    n_panels = max(16, min(128, int(math.ceil(abs(dtheta) / (math.pi / 16.0))) * 2))
    h = abs(dtheta) / float(n_panels)
    step = dtheta / float(n_panels)
    total = 0.0
    for k in range(n_panels + 1):
        t = theta1 + k * step
        st, ct = math.sin(t), math.cos(t)
        dxl = -cos_p * rx * st - sin_p * ry * ct
        dyl = -sin_p * rx * st + cos_p * ry * ct
        dxw = a * dxl + c * dyl
        dyw = b * dxl + d * dyl
        ds = math.hypot(dxw, dyw)
        w = 1.0 if (k == 0 or k == n_panels) else (4.0 if (k % 2 == 1) else 2.0)
        total += w * ds
    return total * h / 3.0


def sample_svg_path_rings(
    d: str,
    mat: AffineMat = IDENTITY_MAT,
    cubic_steps: int = 4,
    quad_steps: int = 4,
    arc_steps_per_90deg: int = 8,
) -> List[Tuple[List[Tuple[float, float]], bool]]:
    """Sample all standard SVG path commands (with affine transform) into [(pts, closed), ...] in SVG pt space."""
    if not d:
        return []
    subpaths: List[Tuple[List[Tuple[float, float]], bool]] = []
    cur: List[Tuple[float, float]] = []
    cx = cy = sx = sy = 0.0
    last_c2x = last_c2y = 0.0
    last_qx = last_qy = 0.0
    cmd = ""
    prev_cmd = ""
    pos = 0
    n = len(d)
    c_steps = max(1, int(cubic_steps))
    q_steps = max(1, int(quad_steps))
    a_per_90 = max(2, int(arc_steps_per_90deg))

    def _ensure_start() -> None:
        if not cur:
            cur.append(apply_affine(mat, cx, cy))

    while pos < n:
        m_ws = _SKIP_WS_RE.match(d, pos)
        if m_ws:
            pos = m_ws.end()
            if pos >= n:
                break
        m_cmd = _CMD_RE.match(d, pos)
        if m_cmd:
            cmd = m_cmd.group(0)
            pos = m_cmd.end()
            if cmd in ("Z", "z"):
                if cur:
                    subpaths.append((cur, True))
                    cur = []
                cx, cy = sx, sy
                prev_cmd = cmd
                cmd = ""
            continue
        if not cmd:
            pos += 1
            continue

        if cmd in ("M", "m"):
            r0 = _read_num(d, pos)
            if r0 is None:
                break
            r1 = _read_num(d, r0[1])
            if r1 is None:
                break
            vx, vy, pos = r0[0], r1[0], r1[1]
            nx, ny = (vx, vy) if cmd == "M" else (cx + vx, cy + vy)
            if cur:
                subpaths.append((cur, False))
            cx = sx = nx
            cy = sy = ny
            cur = [apply_affine(mat, cx, cy)]
            prev_cmd = cmd
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            r0 = _read_num(d, pos)
            if r0 is None:
                break
            r1 = _read_num(d, r0[1])
            if r1 is None:
                break
            vx, vy, pos = r0[0], r1[0], r1[1]
            _ensure_start()
            nx, ny = (vx, vy) if cmd == "L" else (cx + vx, cy + vy)
            cur.append(apply_affine(mat, nx, ny))
            cx, cy = nx, ny
            prev_cmd = cmd
        elif cmd in ("H", "h"):
            r0 = _read_num(d, pos)
            if r0 is None:
                break
            vx, pos = r0
            _ensure_start()
            nx = vx if cmd == "H" else cx + vx
            cur.append(apply_affine(mat, nx, cy))
            cx = nx
            prev_cmd = cmd
        elif cmd in ("V", "v"):
            r0 = _read_num(d, pos)
            if r0 is None:
                break
            vy, pos = r0
            _ensure_start()
            ny = vy if cmd == "V" else cy + vy
            cur.append(apply_affine(mat, cx, ny))
            cy = ny
            prev_cmd = cmd
        elif cmd in ("C", "c"):
            vals = []
            cur_p = pos
            for _ in range(6):
                r = _read_num(d, cur_p)
                if r is None:
                    vals = []
                    break
                vals.append(r[0])
                cur_p = r[1]
            if not vals:
                break
            pos = cur_p
            _ensure_start()
            x1, y1, x2, y2, nx, ny = vals
            if cmd == "c":
                x1 += cx; y1 += cy; x2 += cx; y2 += cy; nx += cx; ny += cy
            for k in range(1, c_steps + 1):
                st = k / float(c_steps)
                u = 1.0 - st
                bx = (u ** 3) * cx + 3.0 * (u ** 2) * st * x1 + 3.0 * u * (st ** 2) * x2 + (st ** 3) * nx
                by = (u ** 3) * cy + 3.0 * (u ** 2) * st * y1 + 3.0 * u * (st ** 2) * y2 + (st ** 3) * ny
                cur.append(apply_affine(mat, bx, by))
            last_c2x, last_c2y = x2, y2
            cx, cy = nx, ny
            prev_cmd = cmd
        elif cmd in ("S", "s"):
            vals = []
            cur_p = pos
            for _ in range(4):
                r = _read_num(d, cur_p)
                if r is None:
                    vals = []
                    break
                vals.append(r[0])
                cur_p = r[1]
            if not vals:
                break
            pos = cur_p
            _ensure_start()
            x2, y2, nx, ny = vals
            if cmd == "s":
                x2 += cx; y2 += cy; nx += cx; ny += cy
            if prev_cmd in ("C", "c", "S", "s"):
                x1, y1 = 2.0 * cx - last_c2x, 2.0 * cy - last_c2y
            else:
                x1, y1 = cx, cy
            for k in range(1, c_steps + 1):
                st = k / float(c_steps)
                u = 1.0 - st
                bx = (u ** 3) * cx + 3.0 * (u ** 2) * st * x1 + 3.0 * u * (st ** 2) * x2 + (st ** 3) * nx
                by = (u ** 3) * cy + 3.0 * (u ** 2) * st * y1 + 3.0 * u * (st ** 2) * y2 + (st ** 3) * ny
                cur.append(apply_affine(mat, bx, by))
            last_c2x, last_c2y = x2, y2
            cx, cy = nx, ny
            prev_cmd = cmd
        elif cmd in ("Q", "q"):
            vals = []
            cur_p = pos
            for _ in range(4):
                r = _read_num(d, cur_p)
                if r is None:
                    vals = []
                    break
                vals.append(r[0])
                cur_p = r[1]
            if not vals:
                break
            pos = cur_p
            _ensure_start()
            qx, qy, nx, ny = vals
            if cmd == "q":
                qx += cx; qy += cy; nx += cx; ny += cy
            for k in range(1, q_steps + 1):
                st = k / float(q_steps)
                u = 1.0 - st
                bx = (u ** 2) * cx + 2.0 * u * st * qx + (st ** 2) * nx
                by = (u ** 2) * cy + 2.0 * u * st * qy + (st ** 2) * ny
                cur.append(apply_affine(mat, bx, by))
            last_qx, last_qy = qx, qy
            cx, cy = nx, ny
            prev_cmd = cmd
        elif cmd in ("T", "t"):
            r0 = _read_num(d, pos)
            if r0 is None:
                break
            r1 = _read_num(d, r0[1])
            if r1 is None:
                break
            vx, vy, pos = r0[0], r1[0], r1[1]
            _ensure_start()
            nx, ny = (vx, vy) if cmd == "T" else (cx + vx, cy + vy)
            if prev_cmd in ("Q", "q", "T", "t"):
                qx, qy = 2.0 * cx - last_qx, 2.0 * cy - last_qy
            else:
                qx, qy = cx, cy
            for k in range(1, q_steps + 1):
                st = k / float(q_steps)
                u = 1.0 - st
                bx = (u ** 2) * cx + 2.0 * u * st * qx + (st ** 2) * nx
                by = (u ** 2) * cy + 2.0 * u * st * qy + (st ** 2) * ny
                cur.append(apply_affine(mat, bx, by))
            last_qx, last_qy = qx, qy
            cx, cy = nx, ny
            prev_cmd = cmd
        elif cmd in ("A", "a"):
            r_rx = _read_num(d, pos)
            if r_rx is None:
                break
            r_ry = _read_num(d, r_rx[1])
            if r_ry is None:
                break
            r_rot = _read_num(d, r_ry[1])
            if r_rot is None:
                break
            r_fa = _read_flag(d, r_rot[1])
            if r_fa is None:
                break
            r_fs = _read_flag(d, r_fa[1])
            if r_fs is None:
                break
            r_x = _read_num(d, r_fs[1])
            if r_x is None:
                break
            r_y = _read_num(d, r_x[1])
            if r_y is None:
                break
            pos = r_y[1]
            _ensure_start()
            nx, ny = (r_x[0], r_y[0]) if cmd == "A" else (cx + r_x[0], cy + r_y[0])
            params = _arc_center_params(cx, cy, r_rx[0], r_ry[0], r_rot[0], r_fa[0], r_fs[0], nx, ny)
            if params is None:
                if nx != cx or ny != cy:
                    cur.append(apply_affine(mat, nx, ny))
            else:
                acx, acy, arx, ary, cos_p, sin_p, theta1, dtheta = params
                n_seg = max(2, min(64, int(math.ceil(abs(dtheta) / (math.pi / (2.0 * a_per_90))))))
                for k in range(1, n_seg + 1):
                    if k == n_seg:
                        px, py = nx, ny
                    else:
                        t = theta1 + dtheta * (k / float(n_seg))
                        ct, st = math.cos(t), math.sin(t)
                        px = acx + cos_p * arx * ct - sin_p * ary * st
                        py = acy + sin_p * arx * ct + cos_p * ary * st
                    cur.append(apply_affine(mat, px, py))
            cx, cy = nx, ny
            prev_cmd = cmd
        else:
            pos += 1

    if cur:
        subpaths.append((cur, False))
    return subpaths


def _measure_path_d(d: str, mat: AffineMat = IDENTITY_MAT):
    """Parse one SVG path `d` string across all standard commands (with affine transform) and return (length_pt, lifts)."""
    total_pt = 0.0
    lifts = 0
    cx = cy = sx = sy = 0.0
    last_c2x = last_c2y = 0.0
    last_qx = last_qy = 0.0
    cmd = ""
    prev_cmd = ""
    pos = 0
    n = len(d)

    def _seg_len(x0: float, y0: float, x1: float, y1: float) -> float:
        tx0, ty0 = apply_affine(mat, x0, y0)
        tx1, ty1 = apply_affine(mat, x1, y1)
        return math.hypot(tx1 - tx0, ty1 - ty0)

    while pos < n:
        m_ws = _SKIP_WS_RE.match(d, pos)
        if m_ws:
            pos = m_ws.end()
            if pos >= n:
                break
        m_cmd = _CMD_RE.match(d, pos)
        if m_cmd:
            cmd = m_cmd.group(0)
            pos = m_cmd.end()
            if cmd in ("Z", "z"):
                total_pt += _seg_len(cx, cy, sx, sy)
                cx, cy = sx, sy
                prev_cmd = cmd
                cmd = ""
            continue
        if not cmd:
            pos += 1
            continue

        if cmd in ("M", "m"):
            r0 = _read_num(d, pos)
            if r0 is None:
                break
            r1 = _read_num(d, r0[1])
            if r1 is None:
                break
            vx, vy, pos = r0[0], r1[0], r1[1]
            nx, ny = (vx, vy) if cmd == "M" else (cx + vx, cy + vy)
            cx = sx = nx
            cy = sy = ny
            lifts += 1
            prev_cmd = cmd
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            r0 = _read_num(d, pos)
            if r0 is None:
                break
            r1 = _read_num(d, r0[1])
            if r1 is None:
                break
            vx, vy, pos = r0[0], r1[0], r1[1]
            nx, ny = (vx, vy) if cmd == "L" else (cx + vx, cy + vy)
            total_pt += _seg_len(cx, cy, nx, ny)
            cx, cy = nx, ny
            prev_cmd = cmd
        elif cmd in ("H", "h"):
            r0 = _read_num(d, pos)
            if r0 is None:
                break
            vx, pos = r0
            nx = vx if cmd == "H" else cx + vx
            total_pt += _seg_len(cx, cy, nx, cy)
            cx = nx
            prev_cmd = cmd
        elif cmd in ("V", "v"):
            r0 = _read_num(d, pos)
            if r0 is None:
                break
            vy, pos = r0
            ny = vy if cmd == "V" else cy + vy
            total_pt += _seg_len(cx, cy, cx, ny)
            cy = ny
            prev_cmd = cmd
        elif cmd in ("C", "c"):
            vals = []
            cur = pos
            for _ in range(6):
                r = _read_num(d, cur)
                if r is None:
                    vals = []
                    break
                vals.append(r[0])
                cur = r[1]
            if not vals:
                break
            pos = cur
            x1, y1, x2, y2, nx, ny = vals
            if cmd == "c":
                x1 += cx; y1 += cy; x2 += cx; y2 += cy; nx += cx; ny += cy
            tx0, ty0 = apply_affine(mat, cx, cy)
            tx1, ty1 = apply_affine(mat, x1, y1)
            tx2, ty2 = apply_affine(mat, x2, y2)
            tx3, ty3 = apply_affine(mat, nx, ny)
            total_pt += _cubic_len(tx0, ty0, tx1, ty1, tx2, ty2, tx3, ty3)
            last_c2x, last_c2y = x2, y2
            cx, cy = nx, ny
            prev_cmd = cmd
        elif cmd in ("S", "s"):
            vals = []
            cur = pos
            for _ in range(4):
                r = _read_num(d, cur)
                if r is None:
                    vals = []
                    break
                vals.append(r[0])
                cur = r[1]
            if not vals:
                break
            pos = cur
            x2, y2, nx, ny = vals
            if cmd == "s":
                x2 += cx; y2 += cy; nx += cx; ny += cy
            if prev_cmd in ("C", "c", "S", "s"):
                x1, y1 = 2.0 * cx - last_c2x, 2.0 * cy - last_c2y
            else:
                x1, y1 = cx, cy
            tx0, ty0 = apply_affine(mat, cx, cy)
            tx1, ty1 = apply_affine(mat, x1, y1)
            tx2, ty2 = apply_affine(mat, x2, y2)
            tx3, ty3 = apply_affine(mat, nx, ny)
            total_pt += _cubic_len(tx0, ty0, tx1, ty1, tx2, ty2, tx3, ty3)
            last_c2x, last_c2y = x2, y2
            cx, cy = nx, ny
            prev_cmd = cmd
        elif cmd in ("Q", "q"):
            vals = []
            cur = pos
            for _ in range(4):
                r = _read_num(d, cur)
                if r is None:
                    vals = []
                    break
                vals.append(r[0])
                cur = r[1]
            if not vals:
                break
            pos = cur
            qx, qy, nx, ny = vals
            if cmd == "q":
                qx += cx; qy += cy; nx += cx; ny += cy
            tx0, ty0 = apply_affine(mat, cx, cy)
            tqx, tqy = apply_affine(mat, qx, qy)
            tx2, ty2 = apply_affine(mat, nx, ny)
            total_pt += _quad_len(tx0, ty0, tqx, tqy, tx2, ty2)
            last_qx, last_qy = qx, qy
            cx, cy = nx, ny
            prev_cmd = cmd
        elif cmd in ("T", "t"):
            r0 = _read_num(d, pos)
            if r0 is None:
                break
            r1 = _read_num(d, r0[1])
            if r1 is None:
                break
            vx, vy, pos = r0[0], r1[0], r1[1]
            nx, ny = (vx, vy) if cmd == "T" else (cx + vx, cy + vy)
            if prev_cmd in ("Q", "q", "T", "t"):
                qx, qy = 2.0 * cx - last_qx, 2.0 * cy - last_qy
            else:
                qx, qy = cx, cy
            tx0, ty0 = apply_affine(mat, cx, cy)
            tqx, tqy = apply_affine(mat, qx, qy)
            tx2, ty2 = apply_affine(mat, nx, ny)
            total_pt += _quad_len(tx0, ty0, tqx, tqy, tx2, ty2)
            last_qx, last_qy = qx, qy
            cx, cy = nx, ny
            prev_cmd = cmd
        elif cmd in ("A", "a"):
            r_rx = _read_num(d, pos)
            if r_rx is None:
                break
            r_ry = _read_num(d, r_rx[1])
            if r_ry is None:
                break
            r_rot = _read_num(d, r_ry[1])
            if r_rot is None:
                break
            r_fa = _read_flag(d, r_rot[1])
            if r_fa is None:
                break
            r_fs = _read_flag(d, r_fa[1])
            if r_fs is None:
                break
            r_x = _read_num(d, r_fs[1])
            if r_x is None:
                break
            r_y = _read_num(d, r_x[1])
            if r_y is None:
                break
            pos = r_y[1]
            nx, ny = (r_x[0], r_y[0]) if cmd == "A" else (cx + r_x[0], cy + r_y[0])
            total_pt += _arc_len(cx, cy, r_rx[0], r_ry[0], r_rot[0], r_fa[0], r_fs[0], nx, ny, mat=mat)
            cx, cy = nx, ny
            prev_cmd = cmd
        else:
            pos += 1

    return total_pt, lifts


def _count_path_segs(d: str) -> Tuple[int, int]:
    """Count cubic Bezier segments (C/c/S/s) and line segments (L/l/H/h/V/v) in an SVG path d string."""
    c_segs = 0
    l_segs = 0
    if not d:
        return 0, 0
    tokens = re.findall(r"[MLHVCSQTAZmlhvcsqtaz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", d)
    cmd = ""
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if len(tok) == 1 and tok.isalpha():
            cmd = tok
            i += 1
            if cmd in ("Z", "z"):
                cmd = ""
            continue
        if cmd in ("C", "c"):
            c_segs += 1
            i += 6
        elif cmd in ("S", "s"):
            c_segs += 1
            i += 4
        elif cmd in ("L", "l", "M", "m"):
            if cmd in ("L", "l"):
                l_segs += 1
            else:
                # Subsequent coordinate pairs after M/m are implicit L/l
                cmd = "L" if cmd == "M" else "l"
            i += 2
        elif cmd in ("H", "h", "V", "v"):
            l_segs += 1
            i += 1
        elif cmd in ("Q", "q"):
            i += 4
        elif cmd in ("T", "t"):
            i += 2
        elif cmd in ("A", "a"):
            i += 7
        else:
            i += 1
    return c_segs, l_segs


def parse_svg_mfg(svg_path):
    """Return total cut path meters, blade lifts, unique-fill mat estimate, and Joy Xtra cut time."""
    with open(svg_path, encoding="utf-8") as f:
        raw = f.read()
    root = ET.fromstring(raw)
    svg_struct = collect_svg_cut_and_pen_groups(root, base_mat=IDENTITY_MAT)
    path_items = []
    fills = set()

    for _gid, shapes in svg_struct["cut_groups"]:
        for el, mat in shapes:
            fill = (el.attrib.get("fill") or "").strip()
            if _HEX_FILL_RE.match(fill):
                fills.add(fill)
            d = el.attrib.get("d")
            if d:
                path_items.append((d, mat))

    for el, mat in svg_struct.get("display_none_cut_shapes", []):
        fill = (el.attrib.get("fill") or "").strip()
        if _HEX_FILL_RE.match(fill):
            fills.add(fill)
        d = el.attrib.get("d")
        if d:
            path_items.append((d, mat))

    for _pid, _hid, shapes in svg_struct["pen_groups"]:
        for el, mat in shapes:
            fill = (el.attrib.get("fill") or "").strip()
            if _HEX_FILL_RE.match(fill):
                fills.add(fill)
            d = el.attrib.get("d")
            if d:
                path_items.append((d, mat))

    total_pt = 0.0
    lifts = 0
    cubic_bezier_segs = 0
    line_segs = 0
    for d, mat in path_items:
        seg_pt, seg_lifts = _measure_path_d(d, mat=mat)
        c_cnt, l_cnt = _count_path_segs(d)
        total_pt += seg_pt
        lifts += seg_lifts
        cubic_bezier_segs += c_cnt
        line_segs += l_cnt

    path_m = (total_pt * MM_PER_PT) / 1000.0
    mats_est = max(1, len(fills))
    cut_min = estimate_cut_time_min(path_m, lifts, mats_est)
    return {
        "cut_path_m": round(float(path_m), 2),
        "cut_path_m_raw": float(path_m),
        "blade_lifts": int(lifts),
        "est_cut_min": cut_min,
        "mat_swaps": mats_est,
        "cubic_bezier_segs": int(cubic_bezier_segs),
        "line_segs": int(line_segs),
    }
