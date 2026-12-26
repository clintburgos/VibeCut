"""Pure-stdlib Cricut Design Space SVG import structure, grouping, and layer-order validator."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import html
import io
from pathlib import Path
import re
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union
import xml.etree.ElementTree as ET

from contracts import (
    JOY_XTRA_MAX_H_MM,
    JOY_XTRA_MAX_W_MM,
    MM_PER_PT,
)

CRICUT_SVG_NS = "http://developer.cricut.com/schemas/svg/v1"
_CRICUT_NS_BRACED = f"{{{CRICUT_SVG_NS}}}"

_NON_RENDERED_TAGS = frozenset({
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
_SHAPE_TAGS = frozenset({
    "path",
    "use",
    "circle",
    "ellipse",
    "rect",
    "polygon",
    "polyline",
    "line",
})
_LAYER_ID_RE = re.compile(r"^L(\d{2})_(.+)$")
_HEX6_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_HEX3_RE = re.compile(r"^#[0-9A-Fa-f]{3}$")
_XML_ATTRS_PAT = r"(?:[^\"'>]|\"[^\"]*\"|'[^']*')*"
_SVG_XML_TOK_RE = re.compile(
    r"<!--[\s\S]*?-->|<\?[\s\S]*?\?>|<!\[CDATA\[[\s\S]*?\]\]>|<!DOCTYPE[\s\S]*?>"
    r"|<(\/?)([A-Za-z_][\w:.-]*)((?:[^\"'>]|\"[^\"]*\"|'[^']*')*)>",
    re.DOTALL,
)


@dataclass
class DesignSpaceSvgIssue:
    """Structured Cricut Design Space SVG import validation finding."""

    code: str
    severity: Literal["ERROR", "WARN"]
    layer_id: str
    message: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def joy_xtra_fit_normal(w_mm: float, h_mm: float) -> int:
    """Return how many non-rotated sheets of size (w_mm, h_mm) fit on one 8.5x11 Joy Xtra mat."""
    gap = 3.0
    w = max(1.0, float(w_mm))
    h = max(1.0, float(h_mm))
    fit = int((JOY_XTRA_MAX_W_MM + gap) // (w + gap)) * int((JOY_XTRA_MAX_H_MM + gap) // (h + gap))
    return max(1, fit)


def _normalize_hex(raw: Optional[str]) -> str:
    """Normalize '#RGB' or '#RRGGBB' to uppercase '#RRGGBB'; return '' if not a hex color."""
    s = str(raw or "").strip()
    if _HEX6_RE.match(s):
        return s.upper()
    if _HEX3_RE.match(s):
        return "#" + "".join(ch * 2 for ch in s[1:]).upper()
    return ""


def _hex_to_rgb(hex_str: str) -> Tuple[int, int, int]:
    h = hex_str.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def ensure_distinct_layer_hexes(
    colors_hex: Sequence[str],
    *,
    reserved_hexes: Sequence[str] = (),
) -> List[str]:
    """Deterministically disambiguate duplicate #RRGGBB hexes via minimal RGB-distance 1-LSB nudging."""
    seen = {_normalize_hex(h) for h in reserved_hexes if _normalize_hex(h)}
    out: List[str] = []
    offsets: List[Tuple[int, int, int, int]] = []
    for rad in range(1, 16):
        for dr in range(-rad, rad + 1):
            for dg in range(-rad, rad + 1):
                for db in range(-rad, rad + 1):
                    if max(abs(dr), abs(dg), abs(db)) == rad:
                        offsets.append((dr * dr + dg * dg + db * db, dr, dg, db))
    offsets.sort()

    for raw in colors_hex:
        cu = _normalize_hex(raw) or "#000000"
        if cu not in seen:
            seen.add(cu)
            out.append(cu)
            continue
        r0, g0, b0 = _hex_to_rgb(cu)
        found: Optional[str] = None
        for _, dr, dg, db in offsets:
            r1, g1, b1 = r0 + dr, g0 + dg, b0 + db
            if 0 <= r1 <= 255 and 0 <= g1 <= 255 and 0 <= b1 <= 255:
                cand = f"#{r1:02X}{g1:02X}{b1:02X}"
                if cand not in seen:
                    found = cand
                    break
        if found is None:
            val = (r0 << 16) | (g0 << 8) | b0
            while True:
                val = (val + 1) & 0xFFFFFF
                cand = f"#{val:06X}"
                if cand not in seen:
                    found = cand
                    break
        seen.add(found)
        out.append(found)
    return out


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1].lower()
    if ":" in tag:
        return tag.rsplit(":", 1)[1].lower()
    return tag.lower()


def _cricut_attr(el: ET.Element, name: str) -> str:
    val = el.attrib.get(f"{_CRICUT_NS_BRACED}{name}")
    if val is None:
        val = el.attrib.get(f"cricut:{name}", "")
    return str(val).strip().strip("'\"")


def _cricut_attr_present(el: ET.Element, name: str) -> bool:
    return bool(_cricut_attr(el, name))


def _style_prop(el: ET.Element, prop: str) -> str:
    style = el.attrib.get("style", "")
    if not style:
        return ""
    m = re.search(rf"(?:^|;)\s*{re.escape(prop)}\s*:\s*([^;]+)", style, flags=re.IGNORECASE)
    return m.group(1).strip() if m else ""


def _effective_fill(el: ET.Element, parent_fill: str = "") -> str:
    raw = el.attrib.get("fill")
    if raw is None or not str(raw).strip():
        raw = _style_prop(el, "fill")
    if not raw:
        raw = parent_fill
    return str(raw or "").strip()


def _effective_stroke(el: ET.Element) -> str:
    raw = el.attrib.get("stroke")
    if raw is None or not str(raw).strip():
        raw = _style_prop(el, "stroke")
    return str(raw or "").strip()


def _is_draw_shape(el: ET.Element, parent_g: Optional[ET.Element] = None) -> bool:
    out_t = _cricut_attr(el, "layerOutputType").lower()
    if out_t == "draw":
        return True
    if out_t == "cut":
        return False
    if parent_g is not None:
        if parent_g.attrib.get("data-operation", "").strip().lower() == "draw":
            return True
        pgid = parent_g.attrib.get("id", "")
        if "_Pen_" in pgid and not pgid.endswith("_PenGroup"):
            return True
    fill_v = _effective_fill(el, parent_g.attrib.get("fill", "") if parent_g is not None else "").lower()
    stroke_v = _effective_stroke(el).lower()
    if fill_v == "none" and stroke_v and stroke_v != "none":
        return True
    return False


def _parse_dim_mm(val: str) -> Optional[float]:
    s = str(val or "").strip()
    if not s:
        return None
    if s.endswith("mm"):
        try:
            v = float(s[:-2])
            return v if v > 0.0 else None
        except ValueError:
            return None
    if s.endswith("pt"):
        try:
            v = float(s[:-2]) * MM_PER_PT
            return v if v > 0.0 else None
        except ValueError:
            return None
    try:
        v = float(s) * MM_PER_PT
        return v if v > 0.0 else None
    except ValueError:
        return None


def _extract_svg_dims_mm(root: ET.Element) -> Tuple[float, float]:
    w_mm = _parse_dim_mm(root.attrib.get("width", ""))
    h_mm = _parse_dim_mm(root.attrib.get("height", ""))
    if w_mm is not None and h_mm is not None:
        return w_mm, h_mm
    vb = root.attrib.get("viewBox", "").replace(",", " ").split()
    if len(vb) == 4:
        try:
            vw = float(vb[2]) * MM_PER_PT
            vh = float(vb[3]) * MM_PER_PT
            if vw > 0.0 and vh > 0.0:
                return vw, vh
        except ValueError:
            pass
    return 0.0, 0.0


def _collect_rendered_shapes(node: ET.Element, parent_fill: str = "") -> List[Tuple[ET.Element, str]]:
    out: List[Tuple[ET.Element, str]] = []
    tag = _local_tag(node.tag)
    if tag in _NON_RENDERED_TAGS:
        return out
    if tag in _SHAPE_TAGS:
        out.append((node, parent_fill))
        return out
    cur_fill = _effective_fill(node, parent_fill)
    for child in node:
        out.extend(_collect_rendered_shapes(child, cur_fill))
    return out


def _empty_result(issues: List[DesignSpaceSvgIssue]) -> Dict[str, Any]:
    err_codes = {i.code for i in issues if i.severity == "ERROR"}
    return {
        "ok": len(err_codes) == 0,
        "error_count": sum(1 for i in issues if i.severity == "ERROR"),
        "warn_count": sum(1 for i in issues if i.severity == "WARN"),
        "checks": {
            "root_and_namespaces": False,
            "layer_sequence_order": False,
            "group_operation_separation": False,
            "pen_group_ordering": False,
            "cricut_attribute_completeness": False,
            "no_unintended_color_mixing": False,
        },
        "layers": [],
        "expected_panel_order": [],
        "duplicate_cut_hexes": {},
        "issues": [i.to_dict() for i in issues],
    }


def _read_svg_text(svg_input: Union[str, Path]) -> str:
    if isinstance(svg_input, Path):
        return svg_input.read_text(encoding="utf-8")
    s = str(svg_input)
    if "<" not in s:
        p = Path(s)
        if p.is_file():
            return p.read_text(encoding="utf-8")
    return s


def validate_svg_design_space_import(
    svg_input: Union[str, Path],
    *,
    expected_layer_count: Optional[int] = None,
    expected_pen_count: Optional[int] = None,
    allow_same_color_compact_mono: Optional[bool] = None,
    palette_locked: Optional[bool] = None,
    require_cricut_attrs: Optional[bool] = None,
) -> Dict[str, Any]:
    """Validate Cricut Design Space SVG import structure, layer ordering, PenGroup pairing, and mat color separation."""
    issues: List[DesignSpaceSvgIssue] = []

    def _add(code: str, layer_id: str, message: str, *, severity: Literal["ERROR", "WARN"] = "ERROR", details: Optional[Dict[str, Any]] = None) -> None:
        issues.append(DesignSpaceSvgIssue(
            code=code,
            severity=severity,
            layer_id=layer_id,
            message=message,
            details=details or {},
        ))

    try:
        svg_text = _read_svg_text(svg_input)
    except OSError as exc:
        _add("DS_SVG_PARSE_ERROR", "", f"Unable to read SVG input: {exc}")
        return _empty_result(issues)

    if not svg_text or "<svg" not in svg_text:
        _add("DS_SVG_PARSE_ERROR", "", "Empty or missing <svg> root element.")
        return _empty_result(issues)

    has_cricut_ns = False
    try:
        for _ev, ns_pair in ET.iterparse(io.StringIO(svg_text), events=("start-ns",)):
            if ns_pair[1] == CRICUT_SVG_NS:
                has_cricut_ns = True
                break
        root = ET.fromstring(svg_text)
    except ET.ParseError as exc:
        _add("DS_SVG_PARSE_ERROR", "", f"Malformed SVG XML: {exc}")
        return _empty_result(issues)

    if _local_tag(root.tag) != "svg":
        _add("DS_SVG_PARSE_ERROR", "", f"Root XML element must be <svg>, got <{root.tag}>.")
        return _empty_result(issues)

    if require_cricut_attrs is None:
        require_cricut_attrs = bool(has_cricut_ns)
    if palette_locked is None:
        palette_locked = root.attrib.get("data-palette-locked", "").strip().lower() in ("1", "true", "yes")
    if allow_same_color_compact_mono is None:
        allow_same_color_compact_mono = True

    if require_cricut_attrs and not has_cricut_ns:
        _add(
            "DS_MISSING_CRICUT_NS",
            "",
            f"Root <svg> is missing xmlns:cricut=\"{CRICUT_SVG_NS}\".",
        )

    # Check duplicate XML IDs across rendered DOM (skipping <defs>, <symbol>, <clipPath>, etc.)
    seen_rendered_ids: Dict[str, str] = {}

    def _scan_duplicate_ids(el: ET.Element) -> None:
        tag = _local_tag(el.tag)
        if tag in _NON_RENDERED_TAGS:
            return
        eid = el.attrib.get("id", "").strip()
        if eid:
            if eid in seen_rendered_ids:
                _add(
                    "DS_DUPLICATE_LAYER_ID",
                    eid,
                    f"Duplicate XML id '{eid}' in rendered SVG DOM.",
                    details={"id": eid},
                )
            else:
                seen_rendered_ids[eid] = tag
        for ch in el:
            _scan_duplicate_ids(ch)

    _scan_duplicate_ids(root)

    layers: List[Dict[str, Any]] = []
    prev_layer_idx: Optional[int] = None
    pen_count = 0

    for child in root:
        ctag = _local_tag(child.tag)
        if ctag in _NON_RENDERED_TAGS:
            continue
        if ctag != "g":
            if prev_layer_idx is not None:
                _add(
                    "DS_EXTRA_CUT_OUT_OF_ORDER",
                    child.attrib.get("id", ""),
                    f"Trailing ungrouped <{ctag}> directly under <svg> breaks Design Space layer order.",
                    details={"tag": ctag},
                )
            _add(
                "DS_UNGROUPED_ROOT_SHAPE",
                child.attrib.get("id", ""),
                f"Direct rendered child <{ctag}> under <svg> must be wrapped in a <g id=\"Lnn_...\"> layer group.",
                details={"tag": ctag},
            )
            continue

        gid = child.attrib.get("id", "").strip()
        m_id = _LAYER_ID_RE.match(gid)
        if not m_id:
            if prev_layer_idx is not None:
                _add(
                    "DS_EXTRA_CUT_OUT_OF_ORDER",
                    gid,
                    f"Top-level <g id=\"{gid}\"> after numbered Lnn_ layers lacks Lnn_ prefix.",
                    details={"id": gid},
                )
            _add(
                "DS_LAYER_ID_FORMAT",
                gid,
                f"Top-level <g> id '{gid}' must match '^L\\d{{2}}_'.",
                details={"id": gid},
            )
            layer_idx = -1
        else:
            layer_idx = int(m_id.group(1))
            if prev_layer_idx is not None and layer_idx <= prev_layer_idx:
                _add(
                    "DS_LAYER_ORDER_INVALID",
                    gid,
                    f"Top-level layer index L{layer_idx:02d} is not strictly greater than previous L{prev_layer_idx:02d}.",
                    details={"prev_idx": prev_layer_idx, "idx": layer_idx},
                )
            prev_layer_idx = layer_idx

        disp_name = _cricut_attr(child, "displayName")
        is_pen_group = gid.endswith("_PenGroup")

        if is_pen_group:
            subtype = _cricut_attr(child, "graphicContainerSubtypeName")
            if require_cricut_attrs and not disp_name:
                _add(
                    "DS_MISSING_CRICUT_ATTRS",
                    gid,
                    f"_PenGroup '{gid}' is missing cricut:displayName.",
                )
            if (require_cricut_attrs and subtype != "AttachedGraphic") or (subtype and subtype != "AttachedGraphic"):
                _add(
                    "DS_MIXED_CUT_DRAW_GROUP",
                    gid,
                    f"_PenGroup '{gid}' must carry cricut:graphicContainerSubtypeName=\"'AttachedGraphic'\".",
                    details={"subtype": subtype},
                )

            cut_subgroups: List[ET.Element] = []
            pen_subgroups: List[ET.Element] = []
            pen_ids: List[str] = []
            cut_fill_hex = ""
            cut_path_count = 0
            seen_pen_child = False
            pen_before_cut_flagged = False

            for sub in child:
                stag = _local_tag(sub.tag)
                if stag in _NON_RENDERED_TAGS:
                    continue
                if stag != "g":
                    _add(
                        "DS_MIXED_CUT_DRAW_GROUP",
                        gid,
                        f"_PenGroup '{gid}' contains direct <{stag}> outside _Cut/_Pen_* subgroups.",
                        details={"tag": stag},
                    )
                    continue
                sub_id = sub.attrib.get("id", "").strip()
                if sub_id.endswith("_Cut"):
                    if seen_pen_child and not pen_before_cut_flagged:
                        _add(
                            "DS_PEN_BEFORE_CUT_ORDER",
                            gid,
                            f"Inside '{gid}', _Pen_* subgroup precedes '{sub_id}' in XML DOM (causes Cut to cover Pen in Design Space Canvas).",
                            details={"cut_id": sub_id},
                        )
                        pen_before_cut_flagged = True
                    cut_subgroups.append(sub)
                    sub_shapes = _collect_rendered_shapes(sub, sub.attrib.get("fill", ""))
                    cut_path_count += len(sub_shapes)
                    if len(sub_shapes) != 1:
                        _add(
                            "DS_MULTIPATH_CUT_GROUP",
                            sub_id or gid,
                            f"Cut subgroup '{sub_id or gid}' must contain exactly 1 rendered shape, found {len(sub_shapes)}.",
                            details={"shape_count": len(sub_shapes)},
                        )
                    for shp, pfill in sub_shapes:
                        if _is_draw_shape(shp, sub):
                            _add(
                                "DS_MIXED_CUT_DRAW_GROUP",
                                sub_id or gid,
                                f"Cut subgroup '{sub_id or gid}' contains a Draw shape.",
                            )
                        else:
                            eff_fill = _effective_fill(shp, pfill)
                            if eff_fill.lower() == "transparent":
                                _add(
                                    "DS_TRANSPARENT_CUT_FILL",
                                    sub_id or gid,
                                    f"Cut path inside '{sub_id or gid}' has transparent fill (zero-paint hidden cut).",
                                    details={"fill": eff_fill},
                                )
                            hx = _normalize_hex(eff_fill)
                            if hx and not cut_fill_hex:
                                cut_fill_hex = hx
                        if require_cricut_attrs:
                            sub_disp = _cricut_attr(sub, "displayName")
                            lname = _cricut_attr(shp, "layerName")
                            ltype = _cricut_attr(shp, "layerOutputType")
                            otype = _cricut_attr(shp, "originalOutputType")
                            lfill = _cricut_attr(shp, "layerFillColorOriginal")
                            if (not sub_disp and not lname) or not lname or ltype != "Cut" or not otype or not lfill:
                                _add(
                                    "DS_MISSING_CRICUT_ATTRS",
                                    sub_id or gid,
                                    f"Cut path inside '{sub_id or gid}' is missing required cricut:* Cut attributes.",
                                )
                elif "_Pen_" in sub_id or sub.attrib.get("data-operation", "").strip().lower() == "draw":
                    seen_pen_child = True
                    pen_subgroups.append(sub)
                    if sub_id:
                        pen_ids.append(sub_id)
                    sub_shapes = _collect_rendered_shapes(sub, sub.attrib.get("fill", ""))
                    if not sub_shapes:
                        _add(
                            "DS_MIXED_CUT_DRAW_GROUP",
                            sub_id or gid,
                            f"Pen subgroup '{sub_id or gid}' contains no Draw paths.",
                        )
                    for shp, _pfill in sub_shapes:
                        if not _is_draw_shape(shp, sub):
                            _add(
                                "DS_MIXED_CUT_DRAW_GROUP",
                                sub_id or gid,
                                f"Pen subgroup '{sub_id or gid}' contains a non-Draw shape.",
                            )
                        if require_cricut_attrs:
                            lname = _cricut_attr(shp, "layerName")
                            ltype = _cricut_attr(shp, "layerOutputType")
                            otype = _cricut_attr(shp, "originalOutputType")
                            lfill = _cricut_attr(shp, "layerFillColorOriginal")
                            if not lname or ltype != "Draw" or otype != "Draw" or not lfill:
                                _add(
                                    "DS_MISSING_CRICUT_ATTRS",
                                    sub_id or gid,
                                    f"Draw path inside '{sub_id or gid}' is missing required cricut:* Draw attributes.",
                                )
                    pen_count += 1
                else:
                    _add(
                        "DS_MIXED_CUT_DRAW_GROUP",
                        sub_id or gid,
                        f"Unexpected subgroup '{sub_id}' inside _PenGroup '{gid}' (expected *_Cut or *_Pen_*).",
                    )

            if len(cut_subgroups) != 1 or len(pen_subgroups) < 1:
                _add(
                    "DS_MIXED_CUT_DRAW_GROUP",
                    gid,
                    f"_PenGroup '{gid}' must contain 1 *_Cut subgroup and >=1 *_Pen_* subgroup (got {len(cut_subgroups)} Cut, {len(pen_subgroups)} Pen).",
                )

            layers.append({
                "idx": layer_idx,
                "id": gid,
                "display_name": disp_name or gid,
                "operation": "AttachedPenCut",
                "fill_hex": cut_fill_hex,
                "pen_ids": pen_ids,
                "cut_path_count": cut_path_count,
            })
        else:
            nested_groups = [sc for sc in child if _local_tag(sc.tag) == "g"]
            shapes = _collect_rendered_shapes(child, child.attrib.get("fill", ""))
            if nested_groups:
                _add(
                    "DS_MULTIPATH_CUT_GROUP",
                    gid,
                    f"Cut layer group '{gid}' contains nested <g> subgroup(s) outside AttachedGraphic.",
                    details={"nested_groups": len(nested_groups)},
                )
            if len(shapes) != 1:
                _add(
                    "DS_MULTIPATH_CUT_GROUP",
                    gid,
                    f"Cut layer group '{gid}' must contain exactly 1 rendered shape, found {len(shapes)}.",
                    details={"shape_count": len(shapes)},
                )

            cut_fill_hex = ""
            resolved_name = disp_name
            for shp, pfill in shapes:
                if _is_draw_shape(shp, child):
                    _add(
                        "DS_MIXED_CUT_DRAW_GROUP",
                        gid,
                        f"Non-_PenGroup layer '{gid}' contains a Draw operation.",
                    )
                else:
                    eff_fill = _effective_fill(shp, pfill)
                    if eff_fill.lower() == "transparent":
                        _add(
                            "DS_TRANSPARENT_CUT_FILL",
                            gid,
                            f"Cut layer '{gid}' has transparent fill (zero-paint hidden cut).",
                            details={"fill": eff_fill},
                        )
                    hx = _normalize_hex(eff_fill)
                    if hx and not cut_fill_hex:
                        cut_fill_hex = hx
                lname = _cricut_attr(shp, "layerName")
                if not resolved_name and lname:
                    resolved_name = lname
                if require_cricut_attrs:
                    ltype = _cricut_attr(shp, "layerOutputType")
                    otype = _cricut_attr(shp, "originalOutputType")
                    lfill = _cricut_attr(shp, "layerFillColorOriginal")
                    if (not disp_name and not lname) or not lname or ltype != "Cut" or not otype or not lfill:
                        _add(
                            "DS_MISSING_CRICUT_ATTRS",
                            gid,
                            f"Cut layer '{gid}' is missing required cricut:* Cut/name attributes.",
                        )

            layers.append({
                "idx": layer_idx,
                "id": gid,
                "display_name": resolved_name or gid,
                "operation": "Cut",
                "fill_hex": cut_fill_hex,
                "pen_ids": [],
                "cut_path_count": len(shapes),
            })

    if expected_layer_count is not None and len(layers) != int(expected_layer_count):
        _add(
            "DS_LAYER_ORDER_INVALID",
            "",
            f"Expected {int(expected_layer_count)} top-level layers, found {len(layers)}.",
            details={"expected": int(expected_layer_count), "found": len(layers)},
        )

    if expected_pen_count is not None and pen_count != int(expected_pen_count):
        _add(
            "DS_MIXED_CUT_DRAW_GROUP",
            "",
            f"Expected {int(expected_pen_count)} Pen Draw subgroup(s), found {pen_count}.",
            details={"expected": int(expected_pen_count), "found": pen_count},
        )

    by_hex: Dict[str, List[str]] = {}
    for lyr in layers:
        hx = lyr["fill_hex"]
        if hx:
            by_hex.setdefault(hx, []).append(lyr["id"])
    duplicate_cut_hexes = {hx: lids for hx, lids in by_hex.items() if len(lids) >= 2}

    w_mm, h_mm = _extract_svg_dims_mm(root)
    distinct_cut_hexes = {lyr["fill_hex"] for lyr in layers if lyr["fill_hex"]}
    is_compact_mono = (
        len(distinct_cut_hexes) == 1
        and pen_count == 0
        and len(layers) >= 1
        and w_mm > 0.0
        and h_mm > 0.0
        and (joy_xtra_fit_normal(w_mm, h_mm) > 1 or (w_mm <= 105.0 and h_mm <= 137.0))
    )
    if duplicate_cut_hexes and not palette_locked and not (allow_same_color_compact_mono and is_compact_mono):
        for hx, lids in duplicate_cut_hexes.items():
            _add(
                "DS_SAME_COLOR_LAYER_MIXING",
                lids[0],
                f"Cut layers {lids} share fill hex {hx} and will mix mats / Color Sync in Design Space.",
                details={"fill_hex": hx, "layer_ids": lids},
            )

    err_codes = {i.code for i in issues if i.severity == "ERROR"}
    checks = {
        "root_and_namespaces": not bool(err_codes & {"DS_SVG_PARSE_ERROR", "DS_MISSING_CRICUT_NS", "DS_UNGROUPED_ROOT_SHAPE"}),
        "layer_sequence_order": not bool(err_codes & {"DS_LAYER_ID_FORMAT", "DS_DUPLICATE_LAYER_ID", "DS_LAYER_ORDER_INVALID", "DS_EXTRA_CUT_OUT_OF_ORDER"}),
        "group_operation_separation": not bool(err_codes & {"DS_MULTIPATH_CUT_GROUP", "DS_MIXED_CUT_DRAW_GROUP"}),
        "pen_group_ordering": "DS_PEN_BEFORE_CUT_ORDER" not in err_codes,
        "cricut_attribute_completeness": "DS_MISSING_CRICUT_ATTRS" not in err_codes,
        "no_unintended_color_mixing": "DS_SAME_COLOR_LAYER_MIXING" not in err_codes,
    }
    error_count = sum(1 for i in issues if i.severity == "ERROR")
    warn_count = sum(1 for i in issues if i.severity == "WARN")

    return {
        "ok": error_count == 0,
        "error_count": error_count,
        "warn_count": warn_count,
        "checks": checks,
        "layers": layers,
        "expected_panel_order": [lyr["id"] for lyr in reversed(layers)],
        "duplicate_cut_hexes": duplicate_cut_hexes,
        "issues": [i.to_dict() for i in issues],
    }


def _cricut_quoted(val: str) -> str:
    clean = str(val).replace("'", "").replace('"', "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f"'{clean}'"


def _reorder_pen_group_children(svg_text: str) -> str:
    """Reorder any *_PenGroup whose *_Pen_* subgroup precedes *_Cut without modifying path geometry."""
    out = svg_text
    pen_grp_re = re.compile(rf'<g\b{_XML_ATTRS_PAT}\bid=(["\'])([^"\']*_PenGroup)\1{_XML_ATTRS_PAT}>', re.DOTALL)
    tag_re = re.compile(rf"</?g\b{_XML_ATTRS_PAT}>", re.DOTALL)

    search_pos = 0
    while True:
        gm = pen_grp_re.search(out, search_pos)
        if not gm:
            break
        start_idx = gm.start()
        if gm.group(0).rstrip().endswith("/>"):
            search_pos = gm.end()
            continue
        depth = 0
        end_idx = -1
        direct_children: List[Tuple[int, int, str]] = []
        child_start = -1
        child_id = ""
        for tm in tag_re.finditer(out, start_idx):
            tok = tm.group(0)
            if tok.startswith("</g"):
                depth -= 1
                if depth == 1 and child_start >= 0:
                    direct_children.append((child_start, tm.end(), child_id))
                    child_start = -1
                    child_id = ""
                elif depth == 0:
                    end_idx = tm.end()
                    break
            elif not tok.rstrip().endswith("/>"):
                depth += 1
                if depth == 2:
                    child_start = tm.start()
                    idm = re.search(r'\bid=(["\'])([^"\']*)\1', tok)
                    child_id = html.unescape(idm.group(2)) if idm else ""
            else:
                if depth == 1:
                    idm = re.search(r'\bid=(["\'])([^"\']*)\1', tok)
                    cid = html.unescape(idm.group(2)) if idm else ""
                    direct_children.append((tm.start(), tm.end(), cid))

        if end_idx < 0:
            break

        if len(direct_children) >= 2:
            cut_children = [c for c in direct_children if c[2].endswith("_Cut")]
            pen_children = [c for c in direct_children if "_Pen_" in c[2] or c not in cut_children]
            first_pen_pos = min((c[0] for c in pen_children), default=end_idx)
            last_cut_pos = max((c[0] for c in cut_children), default=-1)
            if cut_children and pen_children and last_cut_pos > first_pen_pos:
                first_c_start = direct_children[0][0]
                last_c_end = direct_children[-1][1]
                ordered_blocks = [out[c[0]:c[1]] for c in cut_children] + [out[c[0]:c[1]] for c in pen_children]
                # Preserve original separator between children (usually "\n    ")
                sep = out[direct_children[0][1]:direct_children[1][0]]
                if not sep.strip():
                    rebuilt = sep.join(ordered_blocks)
                else:
                    rebuilt = "\n    ".join(ordered_blocks)
                out = out[:first_c_start] + rebuilt + out[last_c_end:]
                search_pos = end_idx + (len(rebuilt) - (last_c_end - first_c_start))
                continue

        search_pos = end_idx
    return out


def normalize_svg_for_design_space(
    svg_text: str,
    *,
    disambiguate_colors: bool = True,
    palette_locked: Optional[bool] = None,
    ensure_display_names: bool = True,
) -> str:
    """Normalize an SVG for clean Design Space import while preserving exact d=\"...\" geometry and viewBox."""
    if not isinstance(svg_text, str) or "<svg" not in svg_text:
        return svg_text
    try:
        ET.fromstring(svg_text)
    except ET.ParseError:
        return svg_text

    out = _reorder_pen_group_children(svg_text)
    if CRICUT_SVG_NS not in out:
        out = re.sub(
            r"<svg\b",
            f'<svg xmlns:cricut="{CRICUT_SVG_NS}"',
            out,
            count=1,
        )

    rep = validate_svg_design_space_import(
        out,
        palette_locked=palette_locked,
        require_cricut_attrs=True,
    )
    if palette_locked is None:
        root_tmp = ET.fromstring(out)
        eff_locked = root_tmp.attrib.get("data-palette-locked", "").strip().lower() in ("1", "true", "yes")
    else:
        eff_locked = bool(palette_locked)

    hex_override_by_layer: Dict[str, str] = {}
    if disambiguate_colors and not eff_locked and rep.get("duplicate_cut_hexes"):
        layers = rep.get("layers", [])
        root_tmp = ET.fromstring(out)
        w_mm, h_mm = _extract_svg_dims_mm(root_tmp)
        distinct_hexes = {l["fill_hex"] for l in layers if l.get("fill_hex")}
        pen_total = sum(len(l.get("pen_ids", [])) for l in layers)
        is_compact_mono = (
            len(distinct_hexes) == 1
            and pen_total == 0
            and w_mm > 0.0
            and h_mm > 0.0
            and (joy_xtra_fit_normal(w_mm, h_mm) > 1 or (w_mm <= 105.0 and h_mm <= 137.0))
        )
        if not is_compact_mono:
            cut_layers = [l for l in layers if l.get("fill_hex")]
            new_hexes = ensure_distinct_layer_hexes([l["fill_hex"] for l in cut_layers])
            for lyr, nhx in zip(cut_layers, new_hexes):
                if nhx != lyr["fill_hex"]:
                    hex_override_by_layer[lyr["id"]] = nhx

    group_stack: List[Tuple[str, str, bool, bool, str]] = []
    chunks: List[str] = []
    last = 0

    for m in _SVG_XML_TOK_RE.finditer(out):
        raw_tag = m.group(2)
        if raw_tag is None:
            continue
        is_close = m.group(1) == "/"
        tag = raw_tag.rsplit(":", 1)[-1].lower()
        attrs = m.group(3) or ""
        self_close = attrs.rstrip().endswith("/")

        if is_close:
            if group_stack and group_stack[-1][0] == tag:
                group_stack.pop()
            continue

        in_skip = any(sk for _, _, _, sk, _ in group_stack)
        if tag in _NON_RENDERED_TAGS:
            if not self_close:
                group_stack.append((tag, "", False, True, ""))
            continue

        if tag == "g":
            id_m = re.search(r'\bid=(["\'])([^"\']*)\1', attrs)
            gid = html.unescape(id_m.group(2)) if id_m else ""
            op_m = re.search(r'\bdata-operation=(["\'])([^"\']*)\1', attrs)
            is_draw = (op_m is not None and op_m.group(2).strip().lower() == "draw") or (
                "_Pen_" in gid and not gid.endswith("_PenGroup")
            )
            g_fill_m = re.search(r'\bfill=(["\'])([^"\']*)\1', attrs)
            g_fill = g_fill_m.group(2).strip() if g_fill_m else ""
            if not g_fill:
                st_m = re.search(r'\bstyle=(["\'])([^"\']*)\1', attrs)
                if st_m:
                    sf_m = re.search(r'(?:^|;)\s*fill\s*:\s*([^;]+)', st_m.group(2), flags=re.IGNORECASE)
                    if sf_m:
                        g_fill = sf_m.group(1).strip()
            if not g_fill and group_stack:
                g_fill = group_stack[-1][4]
            extra_g = ""
            if not in_skip and gid:
                if gid.endswith("_PenGroup"):
                    if "cricut:displayName" not in attrs:
                        extra_g += f' cricut:displayName="{_cricut_quoted(gid)}"'
                    if "cricut:graphicContainerSubtypeName" not in attrs:
                        extra_g += f' cricut:graphicContainerSubtypeName="{_cricut_quoted("AttachedGraphic")}"'
                elif ensure_display_names and "cricut:displayName" not in attrs:
                    extra_g += f' cricut:displayName="{_cricut_quoted(gid)}"'
            if extra_g:
                insert_at = m.end() - (2 if self_close else 1)
                chunks.append(out[last:insert_at])
                chunks.append(extra_g)
                last = insert_at
            if not self_close:
                group_stack.append((tag, gid, is_draw, in_skip, g_fill))
            continue

        if tag in _SHAPE_TAGS and not in_skip:
            host_gid = ""
            top_gid = ""
            host_g_fill = ""
            is_draw = False
            for gtag, ggid, gdraw, _, gfill in group_stack:
                if gtag == "g":
                    if gfill:
                        host_g_fill = gfill
                    if ggid:
                        if not top_gid:
                            top_gid = ggid
                        host_gid = ggid
                if gdraw:
                    is_draw = True
            if re.search(r'\bcricut:layerOutputType=(["\'])\'?Draw\'?\1', attrs, flags=re.IGNORECASE):
                is_draw = True
            elif not re.search(r'\bcricut:layerOutputType=(["\'])\'?Cut\'?\1', attrs, flags=re.IGNORECASE):
                if re.search(r'\bfill=(["\'])none\1', attrs, flags=re.IGNORECASE) and re.search(r'\bstroke=', attrs):
                    is_draw = True

            target_hex = hex_override_by_layer.get(top_gid, "") if not is_draw else ""
            new_attrs = attrs
            if target_hex:
                if re.search(r'\bfill=(["\'])[^"\']*\1', new_attrs):
                    new_attrs = re.sub(
                        r'(\bfill=)(["\'])[^"\']*\2',
                        rf'\1"{target_hex}"',
                        new_attrs,
                        count=1,
                    )
                if "cricut:layerFillColorOriginal" in new_attrs:
                    new_attrs = re.sub(
                        r'(\bcricut:layerFillColorOriginal=)(["\'])[^"\']*\2',
                        rf'\1"{_cricut_quoted(target_hex)}"',
                        new_attrs,
                        count=1,
                    )

            extra_p = ""
            if "cricut:layerName" not in new_attrs and host_gid:
                extra_p += f' cricut:layerName="{_cricut_quoted(host_gid)}"'
            op_lbl = "Draw" if is_draw else "Cut"
            if "cricut:layerOutputType" not in new_attrs:
                extra_p += f' cricut:layerOutputType="{_cricut_quoted(op_lbl)}"'
            if "cricut:originalOutputType" not in new_attrs:
                extra_p += f' cricut:originalOutputType="{_cricut_quoted(op_lbl)}"'
            if "cricut:layerFillColorOriginal" not in new_attrs:
                if is_draw:
                    sm = re.search(r'\bstroke=(["\'])(#[0-9A-Fa-f]{3,6})\1', new_attrs)
                    orig_hex = _normalize_hex(sm.group(2)) if sm else "#000101"
                else:
                    fm = re.search(r'\bfill=(["\'])(#[0-9A-Fa-f]{3,6})\1', new_attrs)
                    if fm:
                        orig_hex = _normalize_hex(fm.group(2))
                    else:
                        orig_hex = _normalize_hex(host_g_fill) if host_g_fill else "#FAF7F0"
                extra_p += f' cricut:layerFillColorOriginal="{_cricut_quoted(orig_hex or "#FAF7F0")}"'

            if new_attrs != attrs or extra_p:
                tag_prefix = f"<{raw_tag}"
                chunks.append(out[last:m.start()])
                if self_close and new_attrs.rstrip().endswith("/"):
                    trimmed = new_attrs.rstrip()[:-1].rstrip()
                    chunks.append(f"{tag_prefix}{trimmed}{extra_p}/>")
                else:
                    chunks.append(f"{tag_prefix}{new_attrs}{extra_p}>")
                last = m.end()

    chunks.append(out[last:])
    res = "".join(chunks)
    ET.fromstring(res)
    return res
