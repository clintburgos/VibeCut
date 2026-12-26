"""Declarative WYSIWID synchronization table mediating all 8 Cardstock Studio concepts."""
from __future__ import annotations

from dataclasses import replace
import inspect
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from concepts import (
    assembly_guide,
    cricut_exporter,
    layer_stack,
    mat_frame,
    peel_integrity,
    prompt_brief,
    quality_gate,
    scene_adapter,
)
from contracts import (
    CONTOUR_MATTE_MIN_PEEL_NECK_MM,
    CRICUT_FINISH_MATERIAL_MAP,
    DEFAULT_ADHESIVE_SHEET_THICKNESS_MM,
    DEFAULT_FLUSH_SHEET_THICKNESS_MM,
    DEFAULT_ZONE_FOAM_MM,
    GENTLE_HANDS_MIN_PEEL_NECK_MM,
    GeminiSourcePayload,
    LayerStackMetadata,
    MAX_LAYERS,
    MIN_LAYERS,
    VALID_FONT_STYLES,
    VALID_LETTERING_MODES,
    VALID_STYLE_PROFILES,
    frame_layer_overhead,
    map_sub_stack_to_canonical_bonding,
    normalize_hex_color,
    normalize_object_assemblies,
    normalize_palette_finishes,
    normalize_paper_finish,
    prompt_requests_pen_accents,
    snap_to_joy_xtra_pen_hex,
    total_layer_overhead,
    validate_and_normalize_spec,
)
from syncs.engine import SyncBus, SyncRule


def _filter_kwargs(fn: Any, candidates: Dict[str, Any]) -> Dict[str, Any]:
    """Filter optional keyword arguments against target function signature for cross-area safety."""
    params = inspect.signature(fn).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(candidates)
    return {k: v for k, v in candidates.items() if k in params}


def _resolve_frame_hexes(sp: Any, n_bevel: int) -> Tuple[str, ...]:
    """Call mat_frame.resolve_frame_hexes forwarding custom_palette & palette_locked when supported."""
    kw = _filter_kwargs(
        mat_frame.resolve_frame_hexes,
        {
            "custom_palette": sp.custom_palette,
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
        },
    )
    return mat_frame.resolve_frame_hexes(sp.pack_theme, n_bevel, sp.filigree_style, **kw)


def _normalize_vector_rings_mm(vrings: Any, n_layers: int) -> Optional[List[Any]]:
    """Normalize Dict[int, List] or List[Optional[List]] into a dense index-aligned list of length n_layers."""
    if vrings is None:
        return None
    out: List[Any] = [None] * max(0, int(n_layers))
    if isinstance(vrings, dict):
        for k, v in vrings.items():
            try:
                ki = int(k)
            except Exception:
                continue
            if 0 <= ki < len(out):
                out[ki] = list(v) if isinstance(v, (list, tuple)) else v
        return out
    if isinstance(vrings, (list, tuple)):
        for i in range(min(len(vrings), len(out))):
            v = vrings[i]
            out[i] = list(v) if isinstance(v, (list, tuple)) else v
        return out
    return None


_LAYER_META_CANONICAL_KEYS: Tuple[str, ...] = (
    "ramp_group",
    "texture_op",
    "depth_zone_id",
    "sub_stack_bonding",
    "layer_thickness_mm",
    "paper_finish",
    "amodal_completed",
    "support_mode",
    "parent_z_idx",
    "support_layer_idx",
    "assembly_ids",
    "part_role",
)


def _normalize_layer_meta_entry(entry: Any) -> Dict[str, Any]:
    """Normalize canonical LayerStackMetadata fields while preserving auxiliary layer keys (pure stdlib)."""
    if not isinstance(entry, dict):
        return {}
    out: Dict[str, Any] = {}
    for k, v in entry.items():
        if k in _LAYER_META_CANONICAL_KEYS:
            continue
        out[k] = list(v) if isinstance(v, list) else (dict(v) if isinstance(v, dict) else v)
    norm_meta = LayerStackMetadata.from_dict(entry).to_dict()
    for k, v in norm_meta.items():
        out[k] = list(v) if isinstance(v, list) else v
    return out


def _get_layer_metadata(ctx: Dict[str, Any]) -> Any:
    """Return canonical layer_metadata with fallback to legacy layer_meta."""
    lm = ctx.get("layer_metadata")
    return lm if lm is not None else ctx.get("layer_meta")


def _set_layer_metadata(ctx: Dict[str, Any], value: Any, *, interior: bool = False) -> None:
    """Write canonical layer_metadata and mirror legacy layer_meta for compatibility."""
    if value is None:
        ctx["layer_metadata"] = None
        ctx["layer_meta"] = None
        if interior:
            ctx["interior_layer_metadata"] = None
            ctx["interior_layer_meta"] = None
        return
    copied = [_normalize_layer_meta_entry(m) for m in value]
    ctx["layer_metadata"] = copied
    ctx["layer_meta"] = [_normalize_layer_meta_entry(m) for m in copied]
    if interior:
        ctx["interior_layer_metadata"] = [_normalize_layer_meta_entry(m) for m in copied]
        ctx["interior_layer_meta"] = [_normalize_layer_meta_entry(m) for m in copied]


def _derive_support_layer_indices(ctx: Dict[str, Any], n_layers: Optional[int] = None) -> Dict[int, int]:
    """Derive clean {child_layer_idx: support_layer_idx} mapping from ctx or layer_metadata."""
    n_m = int(n_layers) if n_layers is not None else len(ctx.get("masks") or [])
    if n_m <= 0:
        return {}
    out: Dict[int, int] = {}
    raw_sup = ctx.get("support_layer_indices")
    if isinstance(raw_sup, dict):
        for k, v in raw_sup.items():
            if v is None or isinstance(k, bool) or isinstance(v, bool):
                continue
            try:
                ki, vi = int(k), int(v)
            except (TypeError, ValueError):
                continue
            if 0 <= ki < n_m and 0 <= vi < n_m and ki != vi:
                out[ki] = vi
    elif isinstance(raw_sup, (list, tuple)):
        for ki, v in enumerate(raw_sup):
            if v is None or isinstance(v, bool) or ki >= n_m:
                continue
            try:
                vi = int(v)
            except (TypeError, ValueError):
                continue
            if 0 <= vi < n_m and ki != vi:
                out[ki] = vi

    lm = _get_layer_metadata(ctx)
    if isinstance(lm, list):
        z_to_layer: Dict[int, int] = {}
        for i, entry in enumerate(lm):
            if i >= n_m or not isinstance(entry, dict):
                continue
            raw_z = entry.get("z_idx")
            if raw_z is not None and not isinstance(raw_z, bool):
                try:
                    z_to_layer[int(raw_z)] = i
                except (TypeError, ValueError):
                    pass
        for i, entry in enumerate(lm):
            if i >= n_m or i in out or not isinstance(entry, dict):
                continue
            raw_sli = entry.get("support_layer_idx")
            if raw_sli is not None and not isinstance(raw_sli, bool):
                try:
                    sli = int(raw_sli)
                    if 0 <= sli < n_m and sli != i:
                        out[i] = sli
                        continue
                except (TypeError, ValueError):
                    pass
            raw_pz = entry.get("parent_z_idx")
            if raw_pz is not None and not isinstance(raw_pz, bool):
                try:
                    pz = int(raw_pz)
                except (TypeError, ValueError):
                    continue
                if pz in z_to_layer:
                    si = z_to_layer[pz]
                    if 0 <= si < n_m and si != i:
                        out[i] = si
                elif not z_to_layer and 0 <= pz < i and pz < n_m:
                    out[i] = pz
    return out


def _derive_amodal_protected_indices(ctx: Dict[str, Any], n_layers: Optional[int] = None) -> List[int]:
    """Derive sorted layer indices protected as active amodal bases/subparts."""
    n_m = int(n_layers) if n_layers is not None else len(ctx.get("masks") or [])
    if n_m <= 0:
        return []
    prot: set[int] = set()
    raw_ap = ctx.get("amodal_protected_indices")
    if isinstance(raw_ap, (list, tuple, set)):
        for x in raw_ap:
            if isinstance(x, bool):
                continue
            try:
                xi = int(x)
            except (TypeError, ValueError):
                continue
            if 0 <= xi < n_m:
                prot.add(xi)
    lm = _get_layer_metadata(ctx)
    if isinstance(lm, list):
        for i, entry in enumerate(lm):
            if i >= n_m or not isinstance(entry, dict):
                continue
            sm = str(entry.get("support_mode") or "").strip().lower()
            if entry.get("amodal_completed") is True or sm in ("amodal_base", "occluded_subpart"):
                prot.add(i)
    return sorted(prot)


def _normalize_true_aperture_bboxes_px(raw: Any) -> Optional[List[Any]]:
    """Normalize true-aperture pixel bboxes (4-tuples or dicts with bbox_px and coord_order) using pure stdlib."""
    if raw is None or not isinstance(raw, (list, tuple)):
        return None
    out: List[Any] = []
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) == 4:
            try:
                c0, c1, c2, c3 = (int(round(float(v))) for v in item)
            except (TypeError, ValueError):
                continue
            if c2 > c0 and c3 > c1:
                out.append((c0, c1, c2, c3))
        elif isinstance(item, dict):
            bb = item.get("bbox_px") if item.get("bbox_px") is not None else item.get("bbox")
            if not isinstance(bb, (list, tuple)) or len(bb) != 4:
                continue
            try:
                c0, c1, c2, c3 = (int(round(float(v))) for v in bb)
            except (TypeError, ValueError):
                continue
            if c2 > c0 and c3 > c1:
                ic = dict(item)
                raw_order = str(ic.get("coord_order") or "yxyx").strip().lower()
                ic["coord_order"] = "xyxy" if raw_order == "xyxy" else "yxyx"
                ic["bbox_px"] = (c0, c1, c2, c3)
                out.append(ic)
    return out


def _shift_true_aperture_bboxes_px(raw: Any, dx: int, dy: int) -> Any:
    """Translate true_aperture_bboxes_px by integer (dx, dy) respecting coord_order ('xyxy' vs default 'yxyx')."""
    norm = _normalize_true_aperture_bboxes_px(raw)
    if norm is None:
        return None
    idx_x, idx_y = int(dx), int(dy)
    if idx_x == 0 and idx_y == 0:
        return norm
    out: List[Any] = []
    for item in norm:
        if isinstance(item, tuple) and len(item) == 4:
            y0, x0, y1, x1 = item
            out.append((y0 + idx_y, x0 + idx_x, y1 + idx_y, x1 + idx_x))
        elif isinstance(item, dict) and isinstance(item.get("bbox_px"), tuple):
            c0, c1, c2, c3 = item["bbox_px"]
            ic = dict(item)
            coord_order = str(ic.get("coord_order") or "yxyx").strip().lower()
            if coord_order == "xyxy":
                ic["coord_order"] = "xyxy"
                ic["bbox_px"] = (c0 + idx_x, c1 + idx_y, c2 + idx_x, c3 + idx_y)
            else:
                ic["coord_order"] = "yxyx"
                ic["bbox_px"] = (c0 + idx_y, c1 + idx_x, c2 + idx_y, c3 + idx_x)
            out.append(ic)
    return out


def _resolve_remapped_parent_idx(
    old_child: int,
    raw_parent: Any,
    old_to_new: Dict[int, int],
    new_child: int,
    parent_chain: Dict[int, int],
) -> Optional[int]:
    """Resolve a parent layer index across pruning/remapping, walking surviving ancestors if needed."""
    if raw_parent is None or isinstance(raw_parent, bool):
        return None
    try:
        cur_p: Optional[int] = int(raw_parent)
    except (TypeError, ValueError):
        return None
    seen: set[int] = {int(old_child)}
    while cur_p is not None and cur_p not in seen:
        seen.add(cur_p)
        if cur_p in old_to_new:
            cand = int(old_to_new[cur_p])
            if 0 <= cand < new_child:
                return cand
        cur_p = parent_chain.get(cur_p)
    return None


def _remap_object_native_state(
    ctx: Dict[str, Any],
    mapped_old: Sequence[Optional[int]],
    *,
    pad_meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Remap layer_metadata (incl. parent_z_idx), support_layer_indices, amodal_protected_indices, object_assemblies, and true_aperture_bboxes_px 1:1 across mask index changes."""
    old_to_new: Dict[int, int] = {}
    for ni, oi in enumerate(mapped_old):
        if oi is not None and not isinstance(oi, bool):
            o_int = int(oi)
            if o_int not in old_to_new:
                old_to_new[o_int] = ni

    cur_lm = _get_layer_metadata(ctx)
    cur_sup = ctx.get("support_layer_indices")
    parent_chain: Dict[int, int] = {}
    z_to_old_layer: Dict[int, int] = {}
    if isinstance(cur_lm, list):
        for oi, entry in enumerate(cur_lm):
            if not isinstance(entry, dict):
                continue
            raw_z = entry.get("z_idx")
            if raw_z is not None and not isinstance(raw_z, bool):
                try:
                    z_to_old_layer[int(raw_z)] = oi
                except (TypeError, ValueError):
                    pass
    if isinstance(cur_sup, dict):
        for ok, ov in cur_sup.items():
            if ov is None or isinstance(ok, bool) or isinstance(ov, bool):
                continue
            try:
                parent_chain[int(ok)] = int(ov)
            except (TypeError, ValueError):
                pass
    elif isinstance(cur_sup, (list, tuple)):
        for ok, ov in enumerate(cur_sup):
            if ov is None or isinstance(ov, bool):
                continue
            try:
                parent_chain[int(ok)] = int(ov)
            except (TypeError, ValueError):
                pass
    if isinstance(cur_lm, list):
        for oi, entry in enumerate(cur_lm):
            if not isinstance(entry, dict) or oi in parent_chain:
                continue
            raw_s = entry.get("support_layer_idx")
            if raw_s is not None and not isinstance(raw_s, bool):
                try:
                    si = int(raw_s)
                    if 0 <= si < oi:
                        parent_chain[oi] = si
                        continue
                except (TypeError, ValueError):
                    pass
            raw_p = entry.get("parent_z_idx")
            if raw_p is not None and not isinstance(raw_p, bool):
                try:
                    pz = int(raw_p)
                except (TypeError, ValueError):
                    continue
                if 0 <= pz < oi and (not z_to_old_layer or z_to_old_layer.get(pz, pz) == pz):
                    parent_chain[oi] = pz
                elif pz in z_to_old_layer and 0 <= z_to_old_layer[pz] < oi:
                    parent_chain[oi] = z_to_old_layer[pz]

    if isinstance(cur_lm, list):
        remapped_lm = _remap_layer_seq(cur_lm, mapped_old, pad_value=pad_meta or {})
        for ni, entry in enumerate(remapped_lm):
            if not isinstance(entry, dict):
                continue
            oi_raw = mapped_old[ni] if ni < len(mapped_old) else None
            oi_int = int(oi_raw) if (oi_raw is not None and not isinstance(oi_raw, bool)) else ni
            if "layer_idx" in entry:
                entry["layer_idx"] = ni
            if "z_idx" in entry:
                entry["z_idx"] = ni
            old_sup = entry.get("support_layer_idx")
            new_sup = _resolve_remapped_parent_idx(oi_int, old_sup, old_to_new, ni, parent_chain)
            if new_sup is not None:
                entry["support_layer_idx"] = new_sup
                if "parent_z_idx" in entry:
                    entry["parent_z_idx"] = new_sup
            else:
                entry.pop("support_layer_idx", None)
                old_pz = entry.get("parent_z_idx")
                if old_pz is not None and not isinstance(old_pz, bool):
                    try:
                        pz_int = int(old_pz)
                    except (TypeError, ValueError):
                        pz_int = -1
                    mapped_pz_src = (
                        z_to_old_layer[pz_int]
                        if (
                            pz_int in z_to_old_layer
                            and z_to_old_layer.get(pz_int, pz_int) != pz_int
                            and pz_int not in old_to_new
                        )
                        else pz_int
                    )
                    new_pz = _resolve_remapped_parent_idx(oi_int, mapped_pz_src, old_to_new, ni, parent_chain)
                    if new_pz is not None:
                        entry["parent_z_idx"] = new_pz
                    else:
                        entry.pop("parent_z_idx", None)
        _set_layer_metadata(ctx, remapped_lm)

    if isinstance(cur_sup, dict):
        new_sup_map: Dict[int, int] = {}
        for ok, ov in cur_sup.items():
            if ov is None or isinstance(ok, bool) or isinstance(ov, bool):
                continue
            try:
                oki = int(ok)
            except (TypeError, ValueError):
                continue
            if oki not in old_to_new:
                continue
            nki = old_to_new[oki]
            nvi = _resolve_remapped_parent_idx(oki, ov, old_to_new, nki, parent_chain)
            if nvi is not None:
                new_sup_map[nki] = nvi
        ctx["support_layer_indices"] = new_sup_map
    elif isinstance(cur_sup, (list, tuple)):
        new_sup_map = {}
        for oki, ov in enumerate(cur_sup):
            if ov is None or isinstance(ov, bool) or oki not in old_to_new:
                continue
            nki = old_to_new[oki]
            nvi = _resolve_remapped_parent_idx(oki, ov, old_to_new, nki, parent_chain)
            if nvi is not None:
                new_sup_map[nki] = nvi
        ctx["support_layer_indices"] = new_sup_map

    cur_ap = ctx.get("amodal_protected_indices")
    if isinstance(cur_ap, (list, tuple, set)):
        ctx["amodal_protected_indices"] = sorted({
            old_to_new[int(i)]
            for i in cur_ap
            if not isinstance(i, bool) and int(i) in old_to_new
        })

    cur_oa = ctx.get("object_assemblies")
    if isinstance(cur_oa, list):
        remapped_asms: List[Dict[str, Any]] = []
        for asm in cur_oa:
            if not isinstance(asm, dict):
                continue
            raw_parts = asm.get("parts")
            new_parts: List[Dict[str, Any]] = []
            seen_pz: set[int] = set()
            if isinstance(raw_parts, (list, tuple)):
                for pt in raw_parts:
                    if not isinstance(pt, dict) or pt.get("z_idx") is None or isinstance(pt.get("z_idx"), bool):
                        continue
                    try:
                        oz = int(pt["z_idx"])
                    except (TypeError, ValueError):
                        continue
                    if oz not in old_to_new:
                        continue
                    nz = int(old_to_new[oz])
                    if nz in seen_pz:
                        continue
                    seen_pz.add(nz)
                    np_dict = dict(pt)
                    np_dict["z_idx"] = nz
                    if "layer_idx" in np_dict:
                        np_dict["layer_idx"] = nz
                    old_pt_sup = np_dict.get("support_layer_idx")
                    new_pt_sup = _resolve_remapped_parent_idx(oz, old_pt_sup, old_to_new, nz, parent_chain)
                    if new_pt_sup is not None:
                        np_dict["support_layer_idx"] = new_pt_sup
                    else:
                        np_dict.pop("support_layer_idx", None)
                    old_pt_pz = np_dict.get("parent_z_idx")
                    new_pt_pz = _resolve_remapped_parent_idx(oz, old_pt_pz, old_to_new, nz, parent_chain)
                    if new_pt_pz is not None:
                        np_dict["parent_z_idx"] = new_pt_pz
                    else:
                        np_dict.pop("parent_z_idx", None)
                    new_parts.append(np_dict)
            if raw_parts and not new_parts:
                continue
            asm_c = dict(asm)
            asm_c["parts"] = new_parts
            raw_bz = asm_c.get("base_z_idx")
            if raw_bz is not None and not isinstance(raw_bz, bool):
                try:
                    ob = int(raw_bz)
                except (TypeError, ValueError):
                    ob = -1
                if ob in old_to_new:
                    asm_c["base_z_idx"] = int(old_to_new[ob])
                elif new_parts:
                    amodal_bases = [
                        int(p["z_idx"]) for p in new_parts
                        if str(p.get("support_mode") or "").strip().lower() == "amodal_base"
                    ]
                    asm_c["base_z_idx"] = amodal_bases[0] if amodal_bases else min(int(p["z_idx"]) for p in new_parts)
            elif new_parts:
                amodal_bases = [
                    int(p["z_idx"]) for p in new_parts
                    if str(p.get("support_mode") or "").strip().lower() == "amodal_base"
                ]
                asm_c["base_z_idx"] = amodal_bases[0] if amodal_bases else min(int(p["z_idx"]) for p in new_parts)
            raw_aps = asm_c.get("true_apertures")
            if isinstance(raw_aps, (list, tuple)):
                new_aps: List[Dict[str, Any]] = []
                for ap in raw_aps:
                    if not isinstance(ap, dict):
                        continue
                    ap_c = dict(ap)
                    raw_rz = ap_c.get("reveals_z_idx")
                    if raw_rz is not None and not isinstance(raw_rz, bool):
                        try:
                            orz = int(raw_rz)
                        except (TypeError, ValueError):
                            orz = 0
                        if orz in old_to_new:
                            ap_c["reveals_z_idx"] = int(old_to_new[orz])
                        else:
                            low_cands = [int(old_to_new[ok]) for ok in old_to_new if ok <= orz]
                            ap_c["reveals_z_idx"] = max(low_cands) if low_cands else 0
                    new_aps.append(ap_c)
                asm_c["true_apertures"] = new_aps
            remapped_asms.append(asm_c)
        ctx["object_assemblies"] = normalize_object_assemblies(remapped_asms)

    cur_tap = ctx.get("true_aperture_bboxes_px")
    if isinstance(cur_tap, list):
        remapped_tap: List[Any] = []
        for rec in cur_tap:
            if isinstance(rec, dict):
                rec_c = dict(rec)
                raw_rz = rec_c.get("reveals_z_idx")
                if raw_rz is not None and not isinstance(raw_rz, bool):
                    try:
                        orz = int(raw_rz)
                    except (TypeError, ValueError):
                        orz = 0
                    if orz in old_to_new:
                        rec_c["reveals_z_idx"] = int(old_to_new[orz])
                    else:
                        low_cands = [int(old_to_new[ok]) for ok in old_to_new if ok <= orz]
                        rec_c["reveals_z_idx"] = max(low_cands) if low_cands else 0
                remapped_tap.append(rec_c)
            else:
                remapped_tap.append(rec)
        ctx["true_aperture_bboxes_px"] = _normalize_true_aperture_bboxes_px(remapped_tap)


def _shift_object_native_indices(
    ctx: Dict[str, Any],
    delta: int,
    *,
    n_new: Optional[int] = None,
    pad_front_meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Shift layer_metadata, support_layer_indices, and amodal_protected_indices when front layers are inserted/removed."""
    d_int = int(delta)
    if d_int == 0:
        return
    tot = int(n_new) if n_new is not None else len(ctx.get("masks") or [])
    if tot <= 0:
        return
    if d_int > 0:
        mapped_old: List[Optional[int]] = ([None] * min(d_int, tot)) + list(range(max(0, tot - d_int)))
    else:
        mapped_old = list(range(-d_int, tot - d_int))
    _remap_object_native_state(ctx, mapped_old, pad_meta=pad_front_meta or {})


def _point_in_ring_mm(px: float, py: float, ring: Sequence[Tuple[float, float]]) -> bool:
    """Pure-Python ray-casting point-in-polygon check in millimeter coordinates."""
    n = len(ring)
    if n < 3:
        return False
    inside = False
    x1, y1 = float(ring[-1][0]), float(ring[-1][1])
    for pt in ring:
        x2, y2 = float(pt[0]), float(pt[1])
        if ((y2 > py) != (y1 > py)) and (px < (x1 - x2) * (py - y2) / ((y1 - y2) or 1e-12) + x2):
            inside = not inside
        x1, y1 = x2, y2
    return inside


def _punch_pinholes_into_rings_mm(
    rings_entry: Any,
    pin_centers_mm: Sequence[Tuple[float, float]],
    hole_d_mm: float = 1.8,
) -> Any:
    """Append analytical circular registration pinholes to exterior rings containing pin_centers_mm."""
    if not isinstance(rings_entry, list) or not rings_entry or not pin_centers_mm:
        return rings_entry
    r_mm = max(0.35, 0.5 * float(hole_d_mm))
    n_seg = 32
    out_rings: List[Any] = []
    for item in rings_entry:
        if isinstance(item, dict):
            ext = list(item.get("exterior") or item.get("outer") or [])
            holes = [list(h) for h in (item.get("holes") or item.get("interiors") or [])]
        elif isinstance(item, (list, tuple)):
            ext = list(item)
            holes = []
        else:
            out_rings.append(item)
            continue
        if len(ext) >= 3:
            for cx, cy in pin_centers_mm:
                fcx, fcy = float(cx), float(cy)
                if not _point_in_ring_mm(fcx, fcy, ext):
                    continue
                if any(_point_in_ring_mm(fcx, fcy, hr) for hr in holes if len(hr) >= 3):
                    continue
                circle_ccw = [
                    (
                        round(fcx + r_mm * math.cos(2.0 * math.pi * k / n_seg), 4),
                        round(fcy + r_mm * math.sin(2.0 * math.pi * k / n_seg), 4),
                    )
                    for k in range(n_seg)
                ]
                holes.append(circle_ccw)
        out_rings.append({"exterior": ext, "holes": holes})
    return out_rings


def _remap_layer_seq(seq: Any, mapped_old_idxs: Sequence[Optional[int]], *, pad_value: Any = None) -> Any:
    """Remap per-layer metadata/bonding sequences cleanly after dedup/pruning or frame append."""
    if not isinstance(seq, list):
        return seq
    out: List[Any] = []
    for oi in mapped_old_idxs:
        if oi is not None and 0 <= oi < len(seq):
            val = seq[oi]
            out.append(dict(val) if isinstance(val, dict) else val)
        else:
            out.append(dict(pad_value) if isinstance(pad_value, dict) else pad_value)
    return out


def _derive_sub_stack_bondings_from_meta(
    raw_meta: Any,
    n_layers: int,
    fallback_bondings: Optional[Sequence[Any]] = None,
) -> Optional[List[str]]:
    """Derive per-layer sub_stack_bondings from layer_metadata when explicit sub_stack_bonding fields exist."""
    if not isinstance(raw_meta, list) or len(raw_meta) != int(n_layers) or int(n_layers) <= 0:
        return None
    has_explicit = any(
        isinstance(entry, dict) and bool(str(entry.get("sub_stack_bonding") or entry.get("bonding") or "").strip())
        for entry in raw_meta
    )
    if not has_explicit:
        return None
    out: List[str] = []
    for idx, entry in enumerate(raw_meta):
        fb_b = (
            str(fallback_bondings[idx]).strip().upper()
            if isinstance(fallback_bondings, Sequence) and not isinstance(fallback_bondings, (str, bytes)) and idx < len(fallback_bondings)
            else ""
        )
        default_b = "BASE" if idx == 0 else ("FOAM_SPACER" if fb_b in ("FOAM_TAPE", "FOAM_SPACER") else "FLAT_GLUE")
        if isinstance(entry, dict):
            raw_v = entry.get("sub_stack_bonding") or ("BASE" if idx == 0 else entry.get("bonding") or default_b)
            out.append(str(raw_v).strip().upper() or default_b)
        else:
            out.append(default_b)
    return out


def _apply_layer_color_overrides_to_plan(plan: Any, overrides: Any) -> Any:
    """Return a shallow-copied adaptation_plan with z_planes/layer_roles updated for explicit layer_color_overrides."""
    if not isinstance(plan, dict) or not isinstance(overrides, dict) or not overrides:
        return plan
    ov_norm: Dict[int, str] = {}
    for raw_k, raw_v in overrides.items():
        k_str = str(raw_k).strip().upper()
        if k_str.startswith("L"):
            k_str = k_str[1:]
        try:
            k_idx = int(k_str)
            ov_norm[k_idx] = normalize_hex_color(str(raw_v))
        except (TypeError, ValueError):
            continue
    if not ov_norm:
        return plan

    def _patch_planes(planes: Any) -> Any:
        if not isinstance(planes, list):
            return planes
        patched: List[Any] = []
        for entry in planes:
            if isinstance(entry, dict) and entry.get("z_idx") is not None:
                try:
                    zi = int(entry["z_idx"])
                except (TypeError, ValueError):
                    zi = -1
                if zi in ov_norm:
                    ec = dict(entry)
                    ec["swatch_hex"] = ov_norm[zi]
                    ec["swatch_name"] = ov_norm[zi]
                    patched.append(ec)
                    continue
            patched.append(entry)
        return patched

    out = dict(plan)
    if "z_planes" in out:
        out["z_planes"] = _patch_planes(out.get("z_planes"))
    if "layer_roles" in out:
        out["layer_roles"] = _patch_planes(out.get("layer_roles"))
    if isinstance(out.get("raw_plan"), dict):
        rp = dict(out["raw_plan"])
        if "z_planes" in rp:
            rp["z_planes"] = _patch_planes(rp.get("z_planes"))
        if "layer_roles" in rp:
            rp["layer_roles"] = _patch_planes(rp.get("layer_roles"))
        out["raw_plan"] = rp
    return out


def _remap_frame_sub_stack_bondings(
    cur_ssb: Any,
    mapped_old_idxs: Sequence[Optional[int]],
    style_profile: Any,
) -> Any:
    """Remap sub_stack_bondings across MatFrame append; contour_relief stacks flush-laminate outer bevels on ADHESIVE_SHEET."""
    if not isinstance(cur_ssb, list):
        return cur_ssb
    remapped = _remap_layer_seq(cur_ssb, mapped_old_idxs, pad_value="FOAM_SPACER")
    if str(style_profile or "classic").strip().lower() == "contour_relief":
        added_indices = [idx_a for idx_a, oi in enumerate(mapped_old_idxs) if oi is None]
        for k_add, idx_a in enumerate(added_indices):
            remapped[idx_a] = "FOAM_SPACER" if k_add == 0 else "ADHESIVE_SHEET"
    return remapped


def _preserve_unmodified_vector_state(
    old_masks: Sequence[Any],
    new_masks: Sequence[Any],
    old_vrings: Any,
    old_vpaths: Any = None,
    *,
    pad_px: int = 0,
    pin_centers_mm: Optional[Sequence[Tuple[float, float]]] = None,
    hole_d_mm: float = 1.8,
    kept_indices: Optional[Sequence[int]] = None,
    return_mapping: bool = False,
) -> Any:
    """Preserve & remap vector_rings_mm and vector_layer_paths_pt across dedup pruning and margin pinholes."""
    n_new = len(new_masks)
    n_old = len(old_masks)
    vr_norm = _normalize_vector_rings_mm(old_vrings, n_old)
    vp_ok = isinstance(old_vpaths, list) and len(old_vpaths) >= 1
    vr_ok = vr_norm is not None

    mapped_old: List[Optional[int]] = [None] * n_new
    mapped_kind: List[str] = [""] * n_new
    used_old: set[int] = set()
    p_px = max(0, int(pad_px))

    def _match_pair(om: Any, nm: Any) -> str:
        try:
            om_shape = getattr(om, "shape", None)
            nm_shape = getattr(nm, "shape", None)
            if om_shape != nm_shape or not om_shape or len(om_shape) < 2:
                return ""
            om_b = om > 0
            nm_b = nm > 0
            if om_b.tobytes() == nm_b.tobytes():
                return "exact"
            if p_px > 0 and (pin_centers_mm or n_new >= n_old):
                hh, ww = int(om_shape[0]), int(om_shape[1])
                if hh > 2 * p_px and ww > 2 * p_px:
                    int_same = (
                        om_b[p_px : hh - p_px, p_px : ww - p_px].tobytes()
                        == nm_b[p_px : hh - p_px, p_px : ww - p_px].tobytes()
                    )
                    subset_only = (om_b | nm_b).tobytes() == om_b.tobytes()
                    if int_same and subset_only:
                        return "pinhole"
        except Exception:
            return ""
        return ""

    if kept_indices is not None and len(kept_indices) == n_new:
        for ni, oi_raw in enumerate(kept_indices):
            oi = int(oi_raw)
            if 0 <= oi < n_old:
                mapped_old[ni] = oi
                mapped_kind[ni] = _match_pair(old_masks[oi], new_masks[ni])
                used_old.add(oi)
    else:
        for ni in range(n_new):
            nm = new_masks[ni]
            if ni < n_old and ni not in used_old:
                mk = _match_pair(old_masks[ni], nm)
                if mk:
                    mapped_old[ni] = ni
                    mapped_kind[ni] = mk
                    used_old.add(ni)
                    continue
            for oi in range(n_old):
                if oi in used_old:
                    continue
                mk = _match_pair(old_masks[oi], nm)
                if mk:
                    mapped_old[ni] = oi
                    mapped_kind[ni] = mk
                    used_old.add(oi)
                    break

    if not vr_ok and not vp_ok:
        res = (None, None)
        return (*res, mapped_old) if return_mapping else res

    out_vr: Optional[List[Any]] = ([None] * n_new) if vr_ok else None
    out_vp: Optional[List[Any]] = ([""] * n_new) if vp_ok else None
    for ni, (oi, kind) in enumerate(zip(mapped_old, mapped_kind)):
        if oi is None or not kind:
            continue
        if out_vr is not None and vr_norm is not None and vr_norm[oi] is not None:
            if kind == "pinhole" and pin_centers_mm:
                out_vr[ni] = _punch_pinholes_into_rings_mm(vr_norm[oi], pin_centers_mm, hole_d_mm=hole_d_mm)
            else:
                out_vr[ni] = list(vr_norm[oi]) if isinstance(vr_norm[oi], list) else vr_norm[oi]
        if out_vp is not None and vp_ok and oi < len(old_vpaths) and kind == "exact":
            out_vp[ni] = old_vpaths[oi]
    res = (out_vr, out_vp)
    return (*res, mapped_old) if return_mapping else res


def _sync_multipiece_and_swatches(ctx: Dict[str, Any]) -> None:
    """Filter multipiece_layers strictly to active FLAT_GLUE multi-piece (>1 CC) masks and build swatch_rows."""
    sp = ctx["spec"]
    masks = ctx.get("masks") or []
    placements = ctx.get("placements") or []
    bondings = ctx.get("bondings") or []
    swatches = ctx.get("swatches") or []
    allowed_mp_idxs = (
        {int(i) for i in (ctx.get("multipiece_layer_indices") or []) if 0 <= int(i) < len(masks)}
        if sp.allow_multipiece_applique
        else set()
    )
    mp_by_idx = {
        int(m["layer_idx"]): m
        for m in (ctx.get("multipiece_layers") or [])
        if isinstance(m, dict) and m.get("layer_idx") is not None
    }
    swatches_out: List[Dict[str, Any]] = []
    valid_mp_counts: Dict[int, int] = {}
    layer_meta_list = _get_layer_metadata(ctx)
    layer_meta_list = layer_meta_list if isinstance(layer_meta_list, list) else []
    sub_stack_list = ctx.get("sub_stack_bondings") if isinstance(ctx.get("sub_stack_bondings"), list) else []
    for idx, s in enumerate(swatches):
        lidx = int(s.get("layer_idx", idx))
        pl = placements[lidx] if 0 <= lidx < len(placements) else {}
        bond = str((pl.get("bonding") if isinstance(pl, dict) else None) or (bondings[lidx] if 0 <= lidx < len(bondings) else "FOAM_TAPE")).upper()
        actual_cc = quality_gate.count_layer_pieces(masks[lidx]) if 0 <= lidx < len(masks) else 0
        is_active_mp = bool(
            sp.allow_multipiece_applique
            and lidx in allowed_mp_idxs
            and bond == "FLAT_GLUE"
            and actual_cc > 1
        )
        if isinstance(pl, dict):
            if is_active_mp:
                pl["is_multipiece_applique"] = True
                pl["applique_piece_count"] = int(actual_cc)
            else:
                if pl.get("is_multipiece_applique"):
                    pl["is_multipiece_applique"] = False
                if "applique_piece_count" in pl:
                    pl["applique_piece_count"] = int(actual_cc)
        try:
            fin_map = normalize_palette_finishes(getattr(sp, "palette_finishes", None)) or {}
        except ValueError:
            fin_map = {}
        try:
            hx_norm = normalize_hex_color(s.get("swatch_hex"))
        except ValueError:
            hx_norm = str(s.get("swatch_hex") or "").strip().upper()
        raw_fin = s.get("finish") or fin_map.get(hx_norm) or "matte"
        try:
            fin_val = normalize_paper_finish(raw_fin)
        except ValueError:
            fin_val = "matte"
        mat_val = str(
            s.get("cricut_material")
            or CRICUT_FINISH_MATERIAL_MAP.get(fin_val, CRICUT_FINISH_MATERIAL_MAP["matte"])
        )
        row: Dict[str, Any] = {
            "layer_idx": lidx,
            "swatch_name": s["swatch_name"],
            "swatch_hex": s["swatch_hex"],
            "finish": fin_val,
            "cricut_material": mat_val,
            "bonding": bond,
            "mount_type": "FLAT_GLUE" if bond == "FLAT_GLUE" else ("BASE" if bond == "BASE_SHEET" else "FOAM_TAPE"),
            "spacer_layers": int(pl.get("spacer_layers", 0)) if isinstance(pl, dict) else 0,
        }
        l_meta = layer_meta_list[lidx] if (0 <= lidx < len(layer_meta_list) and isinstance(layer_meta_list[lidx], dict)) else {}
        for opt_k in _LAYER_META_CANONICAL_KEYS:
            val = s.get(opt_k) if s.get(opt_k) is not None else l_meta.get(opt_k)
            if val is not None:
                row[opt_k] = list(val) if isinstance(val, (list, tuple)) else val
        if "sub_stack_bonding" not in row and 0 <= lidx < len(sub_stack_list) and sub_stack_list[lidx]:
            row["sub_stack_bonding"] = str(sub_stack_list[lidx])
        if is_active_mp:
            row["is_multipiece_applique"] = True
            row["piece_count"] = int(actual_cc)
            valid_mp_counts[lidx] = int(actual_cc)
        swatches_out.append(row)

    sw_by_idx = {int(r["layer_idx"]): r for r in swatches_out}
    synced_mp: List[Dict[str, Any]] = []
    if sp.allow_multipiece_applique:
        for lidx in sorted(valid_mp_counts.keys()):
            ec = dict(mp_by_idx.get(lidx, {}))
            ec["layer_idx"] = lidx
            if lidx in sw_by_idx:
                ec["swatch_hex"] = sw_by_idx[lidx]["swatch_hex"]
                ec["swatch_name"] = sw_by_idx[lidx]["swatch_name"]
                ec["bonding"] = sw_by_idx[lidx]["bonding"]
                ec["mount_type"] = sw_by_idx[lidx]["mount_type"]
            ec["piece_count"] = int(valid_mp_counts[lidx])
            ec["is_multipiece_applique"] = True
            synced_mp.append(ec)
    ctx["multipiece_layers"] = synced_mp
    ctx["multipiece_layer_indices"] = [int(e["layer_idx"]) for e in synced_mp]
    ctx["swatch_rows"] = swatches_out


def _always(_ctx: Dict[str, Any]) -> bool:
    return True


def _is_shadowbox(ctx: Dict[str, Any]) -> bool:
    return ctx["spec"].mode in ("shadowbox_framed", "photo_shadowbox")


def _is_led(ctx: Dict[str, Any]) -> bool:
    return ctx["spec"].mode == "led_lightbox"


def _supports_frame(ctx: Dict[str, Any]) -> bool:
    return _is_shadowbox(ctx) or _is_led(ctx)


def _has_frame(ctx: Dict[str, Any]) -> bool:
    return _supports_frame(ctx) and bool(ctx["spec"].frame_shape) and ctx["spec"].frame_shape != "none"


def _is_diecut(ctx: Dict[str, Any]) -> bool:
    return ctx["spec"].mode in ("diecut_cake_topper", "diecut_ornament")


def _needs_eyelet(ctx: Dict[str, Any]) -> bool:
    return ctx["spec"].mode == "diecut_ornament"


def _needs_banner(ctx: Dict[str, Any]) -> bool:
    return (
        ctx["spec"].mode in ("diecut_cake_topper", "diecut_ornament", "shadowbox_framed")
        and bool((ctx["spec"].custom_text or "").strip())
    )


def _needs_diecut_banner(ctx: Dict[str, Any]) -> bool:
    return _is_diecut(ctx) and _needs_banner(ctx)


def _needs_shadowbox_banner(ctx: Dict[str, Any]) -> bool:
    return (
        ctx["spec"].mode == "shadowbox_framed"
        and _needs_banner(ctx)
        and int(ctx.get("pinned_tail", 0)) == 0
    )


def _needs_pinholes_only(ctx: Dict[str, Any]) -> bool:
    return _supports_frame(ctx) and not _has_frame(ctx)


def _is_plain_diecut(ctx: Dict[str, Any]) -> bool:
    return _is_diecut(ctx) and not _needs_diecut_banner(ctx)


def _needs_filigree(ctx: Dict[str, Any]) -> bool:
    return _is_shadowbox(ctx) and _has_frame(ctx) and ctx["spec"].filigree_style not in ("", "none", None) and len(ctx.get("masks", [])) > 0


def _needs_recolor(ctx: Dict[str, Any]) -> bool:
    sp = ctx["spec"]
    if _is_led(ctx):
        return False
    if sp.converter_id == "semantic_adaptation" and bool(sp.custom_palette):
        return False
    has_pack = bool(sp.pack_theme) and sp.pack_theme != "Custom_72_Swatch"
    has_custom = bool(sp.custom_palette)
    return has_pack or has_custom


def _should_adapt_scene(ctx: Dict[str, Any]) -> bool:
    """Return True when Book-to-Movie SceneAdapter should run before layer decomposition."""
    if ctx.get("skip_adapt"):
        return False
    sp = ctx["spec"]
    if not getattr(sp, "use_semantic_adaptation", True):
        return False
    if _is_led(ctx):
        return False
    # If resuming from an already-persisted "adapted" checkpoint, skip re-running SceneAdapter!
    if ctx.get("adapted_rgb") is not None and ctx.get("adaptation_plan") is not None:
        return False
    if sp.converter_id == "semantic_adaptation":
        return True
    if ctx.get("force_adapt"):
        return True
    if (getattr(sp, "adaptation_notes", "") or "").strip() or (ctx.get("iterative_notes") or "").strip():
        return True
    return False


def _needs_interior_relief(ctx: Dict[str, Any]) -> bool:
    sp = ctx["spec"]
    return (
        _is_shadowbox(ctx)
        and _has_frame(ctx)
        and sp.filigree_style not in ("", "none", None)
        and layer_stack.supports_interior_relief(sp.converter_id)
        and len(ctx.get("masks", [])) >= 2
    )


def _needs_cut_time_remediation(ctx: Dict[str, Any]) -> bool:
    # Run cut-time smoothing BEFORE peel-fracture patching so we never burn patch passes on unsmoothed masks!
    qa = ctx.get("qa", {})
    if qa.get("overall") == "PASS":
        return False
    checks = qa.get("checks", {})
    over_budget = (not checks.get("8_cut_time_budget", True)) or (not checks.get("4_svg_payload", True))
    return over_budget and ctx.get("cut_time_pass", 0) < 2


def _needs_svg_patch(ctx: Dict[str, Any]) -> bool:
    qa = ctx.get("qa", {})
    if qa.get("overall") == "PASS" or _needs_cut_time_remediation(ctx):
        return False
    metrics = qa.get("metrics", {})
    checks = qa.get("checks", {})
    frags = ctx.get("failing_layer_fragments", {})
    needs_heal = (
        metrics.get("peel_fractures", 0) > 0
        or metrics.get("ring_pinch_tears", 0) > 0
        or metrics.get("vanished_parts", 0) > 0
        or not checks.get("3_single_piece", True)
    )
    return needs_heal and bool(frags) and ctx.get("patch_pass", 0) < 3


def _ready_to_package(ctx: Dict[str, Any]) -> bool:
    return (not _needs_cut_time_remediation(ctx)) and (not _needs_svg_patch(ctx))


def _shifted_protect_boxes(ctx: Dict[str, Any]) -> List[tuple]:
    pad_px = int(ctx.get("pad_px", 0))
    return [
        (tb["bbox_px"][0] + pad_px, tb["bbox_px"][1] + pad_px, tb["bbox_px"][2] + pad_px, tb["bbox_px"][3] + pad_px)
        for tb in ctx.get("text_boxes", []) if "bbox_px" in tb
    ]


_SYNC_TEXT_LAYER_RE = re.compile(
    r"(?:^|_)(?:bannerstencil|greetingstencil|stenciltext|stencil|banner|greeting|text|letters?)(?:_|$)",
    re.IGNORECASE,
)


def _resolve_text_layer_idx(ctx: Dict[str, Any]) -> Optional[int]:
    """Resolve the 0-based text/stencil layer index from ctx metadata, pinned_tail, or layer_names."""
    masks = ctx.get("masks") or []
    n_m = len(masks)
    if n_m <= 0:
        return None
    explicit = ctx.get("text_layer_idx")
    if explicit is not None:
        idx = int(explicit)
        if 0 <= idx < n_m:
            return idx
    if int(ctx.get("pinned_tail", 0)) > 0:
        return n_m - 1
    for mp in (ctx.get("multipiece_layers") or []):
        if isinstance(mp, dict) and mp.get("layer_idx") is not None:
            role_nm = f"{mp.get('role') or ''} {mp.get('name') or ''}".lower()
            if any(tok in role_nm for tok in ("text", "greeting", "banner", "stencil", "letter")):
                idx = int(mp["layer_idx"])
                if 0 <= idx < n_m:
                    return idx
    lnames = ctx.get("layer_names") or []
    for i in range(min(n_m, len(lnames)) - 1, -1, -1):
        if _SYNC_TEXT_LAYER_RE.search(str(lnames[i] or "")):
            return i
    return None


def _resolve_hero_bboxes_px(ctx: Dict[str, Any]) -> Optional[List[Tuple[int, int, int, int]]]:
    """Return hero (x1, y1, x2, y2) mask-pixel bounding boxes from ctx['hero_bboxes_px'] or peeler focal_heroes."""
    explicit = ctx.get("hero_bboxes_px")
    if isinstance(explicit, (list, tuple)) and explicit:
        out_ex: List[Tuple[int, int, int, int]] = []
        for bb in explicit:
            if isinstance(bb, (list, tuple)) and len(bb) == 4:
                x1, y1, x2, y2 = (int(round(float(v))) for v in bb)
                if x2 > x1 and y2 > y1:
                    out_ex.append((x1, y1, x2, y2))
        return out_ex or None

    masks = ctx.get("masks") or []
    peeler_res = ctx.get("peeler_result")
    if not masks or not isinstance(peeler_res, dict):
        return None
    heroes = peeler_res.get("focal_heroes")
    if not isinstance(heroes, list) or not heroes:
        return None

    m_shape = getattr(masks[0], "shape", None)
    if not m_shape or len(m_shape) < 2:
        return None
    H, W = int(m_shape[0]), int(m_shape[1])
    pad_px = int(ctx.get("pad_px", 0))
    dx = int(ctx.get("hero_shift_dx_px", 0))
    dy = int(ctx.get("hero_shift_dy_px", 0))

    int_masks = ctx.get("interior_masks") or []
    if _is_diecut(ctx) and int_masks and getattr(int_masks[0], "shape", None):
        int_h, int_w = int(int_masks[0].shape[0]), int(int_masks[0].shape[1])
    else:
        int_h = max(1, H - 2 * pad_px)
        int_w = max(1, W - 2 * pad_px)

    ref_shape = None
    ref_depth = peeler_res.get("reference_depth_map")
    if ref_depth is not None and getattr(ref_depth, "shape", None):
        ref_shape = (int(ref_depth.shape[0]), int(ref_depth.shape[1]))
    elif ctx.get("adapted_rgb") is not None and getattr(ctx["adapted_rgb"], "shape", None):
        ref_shape = (int(ctx["adapted_rgb"].shape[0]), int(ctx["adapted_rgb"].shape[1]))

    out_boxes: List[Tuple[int, int, int, int]] = []
    for hr in heroes:
        if not isinstance(hr, dict):
            continue
        bb = hr.get("bbox_px")
        if not (isinstance(bb, (list, tuple)) and len(bb) == 4):
            continue
        hm = hr.get("mask")
        src_hw = (
            (int(hm.shape[0]), int(hm.shape[1]))
            if (hm is not None and getattr(hm, "shape", None) and len(hm.shape) >= 2)
            else ref_shape
        )
        if not src_hw or src_hw[0] <= 0 or src_hw[1] <= 0:
            continue
        # peeler_result['focal_heroes'][i]['bbox_px'] uses [y0, x0, y1, x1] in peeler pixels
        y0_s, x0_s, y1_s, x1_s = (float(v) for v in bb)
        x1 = max(0, min(W, int(round(x0_s * float(int_w) / float(src_hw[1]))) + pad_px + dx))
        y1 = max(0, min(H, int(round(y0_s * float(int_h) / float(src_hw[0]))) + pad_px + dy))
        x2 = max(0, min(W, int(round(x1_s * float(int_w) / float(src_hw[1]))) + pad_px + dx))
        y2 = max(0, min(H, int(round(y1_s * float(int_h) / float(src_hw[0]))) + pad_px + dy))
        if x2 > x1 and y2 > y1:
            out_boxes.append((x1, y1, x2, y2))
    return out_boxes or None


def _store_banner_text_meta(ctx: Dict[str, Any], b_res: Dict[str, Any]) -> None:
    """Persist LayerStack banner/stencil text metadata cleanly into ctx."""
    t_idx = b_res.get("text_layer_idx")
    if t_idx is not None and int(t_idx) >= 0:
        ctx["text_layer_idx"] = int(t_idx)
    p_idx = b_res.get("plaque_layer_idx")
    if p_idx is not None and int(p_idx) >= 0:
        ctx["plaque_layer_idx"] = int(p_idx)
    if b_res.get("text_style"):
        ctx["text_style"] = str(b_res["text_style"])
    if b_res.get("text_layer_name"):
        ctx["text_layer_name"] = str(b_res["text_layer_name"])
    if b_res.get("expected_text_apertures") is not None:
        ctx["expected_text_apertures"] = int(b_res["expected_text_apertures"])
    if b_res.get("expected_text_holes") is not None:
        ctx["expected_text_holes"] = int(b_res["expected_text_holes"])


def _on_attach_image(ctx: Dict[str, Any]) -> str:
    sp = replace(ctx["spec"])
    ctx["spec"] = sp
    if ctx.get("img_rgb") is None:
        source_kind = ctx["source_kind"]
        source_payload = ctx["source_payload"]
        if source_kind == "gemini_api":
            opt_kw = _filter_kwargs(
                prompt_brief.optimize,
                {
                    "custom_palette": sp.custom_palette,
                    "palette_locked": bool(getattr(sp, "palette_locked", False)),
                    "palette_finishes": getattr(sp, "palette_finishes", None),
                    "style_profile": getattr(sp, "style_profile", "classic"),
                    "font_style": getattr(sp, "font_style", "auto"),
                    "lettering_mode": getattr(sp, "lettering_mode", "stencil_cutout"),
                },
            )
            prompt_meta = prompt_brief.optimize(
                sp.prompt,
                sp.mode,
                sp.custom_text,
                parse_quoted_text=False,
                **opt_kw,
            )
            ctx["prompt_meta"] = prompt_meta
            if isinstance(source_payload, GeminiSourcePayload):
                if not ctx.get("api_key") and source_payload.api_key:
                    ctx["api_key"] = source_payload.api_key
                source_payload = GeminiSourcePayload(
                    prompt=prompt_meta["optimized_prompt"],
                    api_key=source_payload.api_key,
                    w_mm=sp.w_mm,
                    h_mm=sp.h_mm,
                )
        ctx["img_rgb"] = prompt_brief.attach_image(source_kind, source_payload)
    return "PromptBrief.image_attached"


def _on_guard_source_frequency(ctx: Dict[str, Any]) -> str:
    """Single-concept SyncRule: reject extreme sub-millimeter checkerboards/pixel noise before heavy vectorization."""
    sp = ctx["spec"]
    quality_gate.assert_cuttable_source_frequency(ctx.get("img_rgb"), sp.w_mm, sp.h_mm)
    return "QualityGate.source_verified"


def _on_adapt_scene(ctx: Dict[str, Any]) -> str:
    """Single-concept SyncRule: translate source artwork into an AdaptationPlan and flat-swatch adapted_rgb."""
    sp = ctx["spec"]
    adapt_sp = (
        replace(sp, allow_multipiece_applique=True)
        if (
            sp.medium_autonomy
            and sp.converter_id == "semantic_adaptation"
            and not sp.allow_multipiece_applique
            and not _is_diecut(ctx)
        )
        else sp
    )
    ai_drv = ctx.get("ai_driver")
    use_external_driver = ai_drv is not None and getattr(ai_drv, "driver_name", "") != "gemini_api"
    is_host_driver = getattr(ai_drv, "driver_name", "") == "host_artifact"
    iter_notes = str(ctx.get("iterative_notes") or "")
    if use_external_driver:
        raw_plan = ai_drv.plan_director(ctx["img_rgb"], adapt_sp, iterative_notes=iter_notes)
        adapted_rgb = ai_drv.realize_image("", ctx["img_rgb"], adapt_sp, raw_plan, iterative_notes=iter_notes)
        plan_dict = dict(raw_plan) if isinstance(raw_plan, dict) else {}
        plan_dict.setdefault("mode", adapt_sp.mode)
        plan_dict.setdefault("style_profile", getattr(adapt_sp, "style_profile", "classic"))
        plan_dict.setdefault("palette_locked", bool(getattr(adapt_sp, "palette_locked", False)))
        if getattr(adapt_sp, "palette_finishes", None) and "palette_finishes" not in plan_dict:
            plan_dict["palette_finishes"] = dict(adapt_sp.palette_finishes)
        if "story_essence" in plan_dict and "subject_essence" not in plan_dict:
            plan_dict["subject_essence"] = str(plan_dict["story_essence"] or "")
        if "rationale" in plan_dict and "composition_strategy" not in plan_dict:
            plan_dict["composition_strategy"] = str(plan_dict["rationale"] or "")
        if "raw_plan" not in plan_dict:
            plan_dict["raw_plan"] = dict(raw_plan) if isinstance(raw_plan, dict) else {}
        if isinstance(plan_dict.get("object_assemblies"), list):
            plan_dict["object_assemblies"] = normalize_object_assemblies(plan_dict["object_assemblies"])
    else:
        adapted_rgb, plan_dict = scene_adapter.adapt_scene(
            ctx["img_rgb"],
            adapt_sp,
            api_key=ctx.get("api_key"),
            iterative_notes=iter_notes,
        )
    ctx["adapted_rgb"] = adapted_rgb
    ctx["adaptation_plan"] = plan_dict
    peel_kw = _filter_kwargs(
        scene_adapter.peel_scene,
        {
            "custom_palette": sp.custom_palette,
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
            "palette_finishes": getattr(sp, "palette_finishes", None),
        },
    )
    peeler_res = scene_adapter.peel_scene(
        adapted_rgb,
        plan_dict,
        mode=sp.mode,
        api_key=None if is_host_driver else ctx.get("api_key"),
        transport=None if is_host_driver else ctx.get("transport"),
        **peel_kw,
    )
    ctx["peeler_result"] = peeler_res
    if isinstance(peeler_res, dict) and isinstance(peeler_res.get("peeler_meta"), dict):
        plan_dict["peeler_meta"] = dict(peeler_res["peeler_meta"])
    return "SceneAdapter.adapted"


def _on_skip_adapt_scene(ctx: Dict[str, Any]) -> str:
    sp = ctx["spec"]
    if (
        sp.converter_id == "semantic_adaptation"
        and not _is_led(ctx)
        and ctx.get("adapted_rgb") is not None
        and ctx.get("adaptation_plan") is not None
        and ctx.get("peeler_result") is None
    ):
        plan = ctx["adaptation_plan"]
        saved_meta = (
            dict(plan["peeler_meta"])
            if isinstance(plan, dict) and isinstance(plan.get("peeler_meta"), dict) and plan.get("peeler_meta")
            else None
        )
        if isinstance(saved_meta, dict) and isinstance(saved_meta.get("hero_summaries"), list):
            saved_meta["hero_summaries"] = [
                dict(h) if isinstance(h, dict) else h for h in saved_meta["hero_summaries"]
            ]
        saved_hero_summaries = (
            [dict(h) if isinstance(h, dict) else h for h in plan["hero_summaries"]]
            if isinstance(plan, dict) and isinstance(plan.get("hero_summaries"), list)
            else None
        )
        saved_focal_heroes = (
            [dict(h) if isinstance(h, dict) else h for h in plan["focal_heroes"]]
            if isinstance(plan, dict) and isinstance(plan.get("focal_heroes"), list)
            else None
        )
        saved_object_assemblies = (
            normalize_object_assemblies(plan["object_assemblies"])
            if isinstance(plan, dict) and isinstance(plan.get("object_assemblies"), list)
            else None
        )
        peeler_res = scene_adapter.peel_scene(
            ctx["adapted_rgb"],
            plan,
            mode=sp.mode,
            api_key=ctx.get("api_key"),
            transport=ctx.get("transport"),
        )
        ctx["peeler_result"] = peeler_res
        if isinstance(plan, dict):
            if saved_meta is not None:
                plan["peeler_meta"] = saved_meta
            elif isinstance(peeler_res, dict) and isinstance(peeler_res.get("peeler_meta"), dict):
                plan["peeler_meta"] = dict(peeler_res["peeler_meta"])
            if saved_hero_summaries is not None:
                plan["hero_summaries"] = saved_hero_summaries
            if saved_focal_heroes is not None:
                plan["focal_heroes"] = saved_focal_heroes
            if saved_object_assemblies is not None:
                plan["object_assemblies"] = saved_object_assemblies
    return "SceneAdapter.adapted"


def _on_decompose(ctx: Dict[str, Any]) -> str:
    sp = replace(ctx["spec"])
    ctx["spec"] = sp
    target_int = max(3, int(sp.max_layers) - total_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text))
    src_img = ctx["adapted_rgb"] if ctx.get("adapted_rgb") is not None else ctx["img_rgb"]
    eff_allow_mp = bool(
        sp.allow_multipiece_applique
        or (sp.medium_autonomy and sp.converter_id == "semantic_adaptation" and not _is_diecut(ctx))
    )
    eff_pen = bool(
        sp.enable_pen_accents
        or prompt_requests_pen_accents(sp.prompt, f"{sp.adaptation_notes or ''} {ctx.get('iterative_notes') or ''}")
    )
    dec_kw = _filter_kwargs(
        layer_stack.decompose,
        {
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
            "palette_finishes": getattr(sp, "palette_finishes", None),
            "style_profile": getattr(sp, "style_profile", "classic"),
            "zone_foam_mm": float(getattr(sp, "zone_foam_mm", DEFAULT_ZONE_FOAM_MM)),
        },
    )
    dec = layer_stack.decompose(
        src_img,
        mode=sp.mode,
        w_mm=sp.w_mm,
        h_mm=sp.h_mm,
        target_interior_layers=target_int,
        converter_id=sp.converter_id,
        adaptation_plan=ctx.get("adaptation_plan"),
        allow_multipiece_applique=eff_allow_mp,
        enable_pen_accents=eff_pen,
        custom_palette=sp.custom_palette,
        prompt=sp.prompt,
        peeler_result=ctx.get("peeler_result"),
        **dec_kw,
    )
    if eff_allow_mp and not sp.allow_multipiece_applique and dec.get("multipiece_layers"):
        sp = replace(sp, allow_multipiece_applique=True)
        ctx["spec"] = sp
    ctx.update(dec)
    n_dec = len(dec["masks"])
    raw_dec_lm = dec.get("layer_metadata") if dec.get("layer_metadata") is not None else dec.get("layer_meta")
    _set_layer_metadata(ctx, raw_dec_lm if isinstance(raw_dec_lm, list) else None, interior=True)
    ctx["support_layer_indices"] = _derive_support_layer_indices(ctx, n_dec)
    ctx["interior_support_layer_indices"] = dict(ctx["support_layer_indices"])
    ctx["amodal_protected_indices"] = _derive_amodal_protected_indices(ctx, n_dec)
    ctx["interior_amodal_protected_indices"] = list(ctx["amodal_protected_indices"])
    raw_tap = (
        dec.get("true_aperture_bboxes_px")
        if dec.get("true_aperture_bboxes_px") is not None
        else dec.get("true_aperture_boxes")
    )
    norm_tap = _normalize_true_aperture_bboxes_px(raw_tap)
    ctx["true_aperture_bboxes_px"] = norm_tap
    ctx["interior_true_aperture_bboxes_px"] = _normalize_true_aperture_bboxes_px(norm_tap)
    if isinstance(dec.get("object_assemblies"), list):
        norm_oa = normalize_object_assemblies(dec["object_assemblies"])
        ctx["object_assemblies"] = norm_oa
        ctx["interior_object_assemblies"] = normalize_object_assemblies(norm_oa)
    raw_ssb = dec.get("sub_stack_bondings")
    if isinstance(raw_ssb, list) and len(raw_ssb) == n_dec:
        ctx["sub_stack_bondings"] = [str(b) for b in raw_ssb]
        ctx["interior_sub_stack_bondings"] = list(ctx["sub_stack_bondings"])
    else:
        derived_ssb = _derive_sub_stack_bondings_from_meta(raw_dec_lm, n_dec, dec.get("bondings"))
        ctx["sub_stack_bondings"] = derived_ssb
        ctx["interior_sub_stack_bondings"] = list(derived_ssb) if derived_ssb is not None else None
    norm_dec_vr = _normalize_vector_rings_mm(dec.get("vector_rings_mm"), n_dec)
    ctx["vector_rings_mm"] = norm_dec_vr
    ctx["interior_vector_rings_mm"] = list(norm_dec_vr) if isinstance(norm_dec_vr, list) else None
    dec_b = dec.get("bondings")
    if isinstance(dec_b, list) and len(dec_b) == n_dec:
        bondings = [
            "BASE_SHEET" if idx == 0 or str(b).strip().upper() == "BASE_SHEET" else map_sub_stack_to_canonical_bonding(b)
            for idx, b in enumerate(dec_b)
        ]
    elif ctx["sub_stack_bondings"] is not None:
        bondings = [
            "BASE_SHEET" if idx == 0 else map_sub_stack_to_canonical_bonding(b)
            for idx, b in enumerate(ctx["sub_stack_bondings"])
        ]
    else:
        bondings = layer_stack.assign_physical_bondings(dec["masks"], float(dec["ppm"]), sp.mode)
    ctx["bondings"] = list(bondings)
    ctx["desired_bondings"] = list(bondings)
    ctx["interior_bondings"] = list(bondings)
    ctx["interior_ppm"] = float(dec["ppm"])
    if _is_diecut(ctx):
        ctx["target_w_mm"] = round(float(dec["target_w_mm"]), 2)
        ctx["target_h_mm"] = round(float(dec["target_h_mm"]), 2)
    ctx["interior_masks"] = [m.copy() for m in dec["masks"]]
    ctx["interior_colors"] = list(dec["colors"])
    ctx["interior_pens"] = [dict(p) for p in dec.get("pen_draw_paths", [])]
    mp_layers = [dict(m) for m in (dec.get("multipiece_layers") or [])]
    ctx["interior_multipiece_layers"] = [dict(m) for m in mp_layers]
    ctx["multipiece_layers"] = mp_layers
    ctx["multipiece_layer_indices"] = (
        sorted({int(m["layer_idx"]) for m in mp_layers if m.get("layer_idx") is not None})
        if sp.allow_multipiece_applique
        else []
    )
    ctx["pin_centers"] = []
    ctx["pin_centers_mm"] = []
    ctx["pinned_tail"] = int(dec.get("banner_layers_pinned") or 0)
    plan_z_planes = (ctx.get("adaptation_plan") or {}).get("z_planes") or []
    plan_z_swatches = {
        str(p.get("swatch_hex") or "").strip().upper()
        for p in plan_z_planes
        if isinstance(p, dict) and str(p.get("swatch_hex") or "").strip()
    }
    ctx["budget_compressed"] = bool(
        dec.get("budget_compressed")
        or dec.get("compressed")
        or (plan_z_swatches and n_dec < len(plan_z_swatches))
        or (plan_z_planes and target_int < len(plan_z_planes) and n_dec < len(plan_z_planes))
    )
    ctx["hero_shift_dx_px"] = 0
    ctx["hero_shift_dy_px"] = 0
    for _tk in (
        "text_layer_idx",
        "plaque_layer_idx",
        "text_style",
        "text_layer_name",
        "expected_text_apertures",
        "expected_text_holes",
    ):
        if _tk not in dec:
            ctx[_tk] = None
    return "LayerStack.ready"


def _on_parse_edit(ctx: Dict[str, Any]) -> str:
    """Single-concept SyncRule: parse edit prompt via PromptBrief and normalize via CraftSpec contract."""
    muts = prompt_brief.parse_edit(ctx["edit_prompt"])
    plan = prompt_brief.apply_edit_to_spec(ctx["spec"], muts)
    ctx["spec"] = validate_and_normalize_spec(plan["spec"])
    return "PromptBrief.edit_parsed"


def _on_prepare_edit_stack(ctx: Dict[str, Any]) -> str:
    """Single-concept SyncRule: prepare & budget-compress persisted interior masks via LayerStack."""
    sp = ctx["spec"]
    raw_masks = [m.copy() for m in ctx["interior_masks"]]
    masks = list(raw_masks)
    cols = list(ctx["interior_colors"])
    pens = [dict(p) for p in ctx.get("interior_pens", [])]

    base_ppm = float(ctx.get("interior_ppm", ctx["ppm"]))
    ctx["ppm"] = base_ppm
    ctx["interior_ppm"] = base_ppm
    persisted_b = ctx.get("interior_bondings")
    valid_b = {"BASE_SHEET", "FOAM_TAPE", "FLAT_GLUE"}
    full_interior_bondings = (
        list(persisted_b)
        if (
            isinstance(persisted_b, list)
            and len(persisted_b) == len(raw_masks)
            and all(b in valid_b for b in persisted_b)
        )
        else layer_stack.assign_physical_bondings(raw_masks, base_ppm, sp.mode)
    )
    ctx["interior_bondings"] = list(full_interior_bondings)

    int_lm = ctx.get("interior_layer_metadata") if ctx.get("interior_layer_metadata") is not None else ctx.get("interior_layer_meta")
    int_sup = ctx.get("interior_support_layer_indices")
    int_ap = ctx.get("interior_amodal_protected_indices")
    int_tap = ctx.get("interior_true_aperture_bboxes_px")
    int_oa = ctx.get("interior_object_assemblies")
    if isinstance(int_lm, list) and len(int_lm) == len(raw_masks):
        _set_layer_metadata(ctx, int_lm)
    if int_sup is not None:
        ctx["support_layer_indices"] = dict(int_sup) if isinstance(int_sup, dict) else int_sup
    if int_ap is not None:
        ctx["amodal_protected_indices"] = list(int_ap)
    if int_tap is not None:
        ctx["true_aperture_bboxes_px"] = _normalize_true_aperture_bboxes_px(int_tap)
    if isinstance(int_oa, list):
        ctx["object_assemblies"] = normalize_object_assemblies(int_oa)
    raw_amodal_prot = _derive_amodal_protected_indices(ctx, len(raw_masks))

    target_int = max(
        3,
        min(int(MAX_LAYERS), int(sp.max_layers)) - total_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text),
    )
    mp_persisted = [dict(m) for m in (ctx.get("interior_multipiece_layers") or [])] if sp.allow_multipiece_applique else []
    compressed = False
    comp_kept_idxs: Optional[List[int]] = None
    bondings = list(full_interior_bondings)
    if len(masks) > target_int:
        if mp_persisted:
            comp_kw = _filter_kwargs(
                layer_stack.compress_preserving_multipiece,
                {
                    "protected_indices": raw_amodal_prot or None,
                    "amodal_protected_indices": raw_amodal_prot or None,
                    "return_kept_indices": True,
                },
            )
            comp_res = layer_stack.compress_preserving_multipiece(
                masks, cols, pens, mp_persisted, target_int, ppm=base_ppm, mode=sp.mode, **comp_kw
            )
            if isinstance(comp_res, tuple) and len(comp_res) >= 6:
                masks, cols, pens, mp_persisted, bondings, comp_kept_idxs = comp_res[:6]
            else:
                masks, cols, pens, mp_persisted, bondings = comp_res[:5]
        else:
            comp_kw = _filter_kwargs(
                layer_stack.compress,
                {
                    "protected_indices": raw_amodal_prot or None,
                    "amodal_protected_indices": raw_amodal_prot or None,
                    "return_kept_indices": True,
                },
            )
            comp_res = layer_stack.compress(
                masks, cols, pens, target_int, ppm=base_ppm, mode=sp.mode, **comp_kw
            )
            if isinstance(comp_res, tuple) and len(comp_res) >= 4:
                masks, cols, pens, comp_kept_idxs = comp_res[:4]
            else:
                masks, cols, pens = comp_res[:3]
            bondings = layer_stack.assign_physical_bondings(masks, base_ppm, sp.mode)
        compressed = True

    plan_z_swatches = {
        str(p.get("swatch_hex") or "").strip().upper()
        for p in ((ctx.get("adaptation_plan") or {}).get("z_planes") or [])
        if isinstance(p, dict) and str(p.get("swatch_hex") or "").strip()
    }
    ctx["budget_compressed"] = bool(compressed or (plan_z_swatches and len(masks) < len(plan_z_swatches)))
    ctx["masks"] = masks
    ctx["colors"] = cols
    ctx["pen_draw_paths"] = pens
    ctx["bondings"] = bondings
    ctx["desired_bondings"] = list(bondings)
    int_ssb = ctx.get("interior_sub_stack_bondings")
    if not compressed:
        _set_layer_metadata(
            ctx,
            int_lm if (isinstance(int_lm, list) and len(int_lm) == len(masks)) else None,
        )
        ctx["support_layer_indices"] = _derive_support_layer_indices(ctx, len(masks))
        ctx["amodal_protected_indices"] = _derive_amodal_protected_indices(ctx, len(masks))
        if int_tap is not None:
            ctx["true_aperture_bboxes_px"] = _normalize_true_aperture_bboxes_px(int_tap)
        if isinstance(int_ssb, list) and len(int_ssb) == len(masks):
            ctx["sub_stack_bondings"] = list(int_ssb)
        else:
            derived_edit_ssb = _derive_sub_stack_bondings_from_meta(int_lm, len(masks), bondings)
            ctx["sub_stack_bondings"] = derived_edit_ssb
            if derived_edit_ssb is not None:
                ctx["interior_sub_stack_bondings"] = list(derived_edit_ssb)
    else:
        mapped_comp: Optional[List[Optional[int]]] = None
        if isinstance(comp_kept_idxs, (list, tuple)) and len(comp_kept_idxs) == len(masks):
            mapped_comp = [int(i) for i in comp_kept_idxs]
        else:
            _, _, cand_mapped = _preserve_unmodified_vector_state(
                raw_masks, masks, None, None, return_mapping=True
            )
            if isinstance(cand_mapped, list) and len(cand_mapped) == len(masks) and any(x is not None for x in cand_mapped):
                mapped_comp = cand_mapped
        if mapped_comp is not None:
            has_valid_lm = isinstance(int_lm, list) and len(int_lm) == len(raw_masks)
            if has_valid_lm:
                ctx["support_layer_indices"] = _derive_support_layer_indices(ctx, len(raw_masks))
                ctx["amodal_protected_indices"] = list(raw_amodal_prot)
            else:
                _set_layer_metadata(ctx, None)
                ctx["support_layer_indices"] = {}
                ctx["amodal_protected_indices"] = []
            _remap_object_native_state(ctx, mapped_comp)
            if has_valid_lm:
                ctx["support_layer_indices"] = _derive_support_layer_indices(ctx, len(masks))
                ctx["amodal_protected_indices"] = _derive_amodal_protected_indices(ctx, len(masks))
                if isinstance(int_ssb, list) and len(int_ssb) == len(raw_masks):
                    ctx["sub_stack_bondings"] = _remap_layer_seq(int_ssb, mapped_comp, pad_value="FLAT_GLUE")
                else:
                    ctx["sub_stack_bondings"] = _derive_sub_stack_bondings_from_meta(_get_layer_metadata(ctx), len(masks), bondings)
            else:
                ctx["sub_stack_bondings"] = None
        else:
            _set_layer_metadata(ctx, None)
            ctx["support_layer_indices"] = {}
            ctx["amodal_protected_indices"] = []
            ctx["sub_stack_bondings"] = None
    int_vr = _normalize_vector_rings_mm(ctx.get("interior_vector_rings_mm"), len(masks))
    ctx["vector_rings_mm"] = list(int_vr) if (not compressed and isinstance(int_vr, list)) else None
    ctx["vector_layer_paths_pt"] = None
    ctx["multipiece_layers"] = mp_persisted
    ctx["multipiece_layer_indices"] = (
        sorted({int(m["layer_idx"]) for m in mp_persisted if m.get("layer_idx") is not None and int(m["layer_idx"]) < len(masks)})
        if sp.allow_multipiece_applique
        else []
    )
    ctx["pin_centers"] = []
    ctx["pin_centers_mm"] = []
    ctx["pinned_tail"] = 0
    ctx["patch_pass"] = 0
    ctx["cut_time_pass"] = 0
    ctx["hero_shift_dx_px"] = 0
    ctx["hero_shift_dy_px"] = 0
    for _tk in (
        "text_layer_idx",
        "plaque_layer_idx",
        "text_style",
        "text_layer_name",
        "expected_text_apertures",
        "expected_text_holes",
    ):
        ctx[_tk] = None
    if _is_diecut(ctx) and masks:
        ctx["target_w_mm"] = round(float(masks[0].shape[1]) / base_ppm, 2)
        ctx["target_h_mm"] = round(float(masks[0].shape[0]) / base_ppm, 2)
    return "LayerStack.ready"


def _remap_plan_assemblies_to_interior(
    plan_assemblies: Any,
    int_lm: Any,
    n_int: int,
) -> List[Dict[str, Any]]:
    """Remap or filter uncompressed plan object_assemblies to persisted interior layer indices."""
    norm_asms = normalize_object_assemblies(plan_assemblies)
    if not norm_asms or n_int <= 0:
        return norm_asms if n_int <= 0 else []

    old_to_new: Dict[int, int] = {}
    role_to_new: Dict[Tuple[str, str], int] = {}
    if isinstance(int_lm, list) and len(int_lm) == n_int:
        for li, entry in enumerate(int_lm):
            if not isinstance(entry, dict):
                continue
            raw_z = entry.get("z_idx")
            if raw_z is not None and not isinstance(raw_z, bool):
                try:
                    zi = int(raw_z)
                    if zi >= 0 and zi not in old_to_new:
                        old_to_new[zi] = li
                except (TypeError, ValueError):
                    pass
            prole = str(entry.get("part_role") or "").strip()
            aids = entry.get("assembly_ids")
            if prole and isinstance(aids, (list, tuple)):
                for aid in aids:
                    aid_s = str(aid or "").strip()
                    if aid_s:
                        role_to_new.setdefault((aid_s, prole), li)

    has_meta_map = bool(old_to_new or role_to_new)
    out: List[Dict[str, Any]] = []
    for asm in norm_asms:
        aid = str(asm.get("assembly_id") or "").strip()
        raw_parts = asm.get("parts") or []
        new_parts: List[Dict[str, Any]] = []
        seen_pz: set[int] = set()
        part_old_to_new: Dict[int, int] = {}
        for pt in raw_parts:
            if not isinstance(pt, dict) or pt.get("z_idx") is None or isinstance(pt.get("z_idx"), bool):
                continue
            oz = int(pt["z_idx"])
            prole = str(pt.get("part_role") or "").strip()
            if has_meta_map:
                nz = old_to_new.get(oz)
                if nz is None and aid and prole:
                    nz = role_to_new.get((aid, prole))
            else:
                nz = oz if 0 <= oz < n_int else None
            if nz is None or not (0 <= nz < n_int):
                continue
            part_old_to_new.setdefault(oz, nz)
            if nz in seen_pz:
                continue
            seen_pz.add(nz)
            pt_c = dict(pt)
            pt_c["z_idx"] = nz
            if "layer_idx" in pt_c:
                pt_c["layer_idx"] = nz
            for pk in ("support_layer_idx", "parent_z_idx"):
                raw_p = pt_c.get(pk)
                if raw_p is None or isinstance(raw_p, bool):
                    pt_c.pop(pk, None)
                    continue
                op = int(raw_p)
                if has_meta_map:
                    np_idx = part_old_to_new.get(op, old_to_new.get(op))
                else:
                    np_idx = op if 0 <= op < n_int else None
                if np_idx is not None and 0 <= np_idx < nz:
                    pt_c[pk] = np_idx
                else:
                    pt_c.pop(pk, None)
            new_parts.append(pt_c)
        if raw_parts and not new_parts:
            continue
        asm_c = dict(asm)
        asm_c["parts"] = new_parts
        raw_bz = asm_c.get("base_z_idx")
        if raw_bz is not None and not isinstance(raw_bz, bool):
            ob = int(raw_bz)
            nb = part_old_to_new.get(ob, old_to_new.get(ob) if has_meta_map else (ob if 0 <= ob < n_int else None))
            if nb is not None and 0 <= nb < n_int:
                asm_c["base_z_idx"] = nb
            elif new_parts:
                amodal_bases = [int(p["z_idx"]) for p in new_parts if p.get("support_mode") == "amodal_base"]
                asm_c["base_z_idx"] = amodal_bases[0] if amodal_bases else min(int(p["z_idx"]) for p in new_parts)
            else:
                asm_c.pop("base_z_idx", None)
        raw_aps = asm_c.get("true_apertures")
        if isinstance(raw_aps, list):
            new_aps: List[Dict[str, Any]] = []
            for ap in raw_aps:
                if not isinstance(ap, dict):
                    continue
                ap_c = dict(ap)
                raw_rz = ap_c.get("reveals_z_idx")
                if raw_rz is not None and not isinstance(raw_rz, bool):
                    orz = int(raw_rz)
                    if has_meta_map:
                        if orz in old_to_new and 0 <= old_to_new[orz] < n_int:
                            ap_c["reveals_z_idx"] = old_to_new[orz]
                        else:
                            low = [old_to_new[k] for k in old_to_new if k <= orz and 0 <= old_to_new[k] < n_int]
                            ap_c["reveals_z_idx"] = max(low) if low else 0
                    else:
                        ap_c["reveals_z_idx"] = orz if 0 <= orz < n_int else 0
                new_aps.append(ap_c)
            asm_c["true_apertures"] = new_aps
        out.append(asm_c)
    return normalize_object_assemblies(out)


def _on_prepare_layers_resume(ctx: Dict[str, Any]) -> str:
    """Single-concept SyncRule: resume directly from persisted interior layers (zero raster regen or decomposition)."""
    ctx["spec"] = validate_and_normalize_spec(ctx["spec"])
    raw_masks = ctx.get("interior_masks") or []
    n_int = len(raw_masks)
    int_oa = ctx.get("interior_object_assemblies")
    norm_int_oa = normalize_object_assemblies(int_oa) if isinstance(int_oa, list) else []
    cur_oa = ctx.get("object_assemblies")
    norm_cur_oa = normalize_object_assemblies(cur_oa) if isinstance(cur_oa, list) else []
    if norm_int_oa:
        ctx["object_assemblies"] = norm_int_oa
    elif norm_cur_oa:
        ctx["object_assemblies"] = norm_cur_oa
    elif not isinstance(int_oa, list):
        plan = ctx.get("adaptation_plan")
        if isinstance(plan, dict) and isinstance(plan.get("object_assemblies"), list) and plan["object_assemblies"]:
            int_lm = (
                ctx.get("interior_layer_metadata")
                if ctx.get("interior_layer_metadata") is not None
                else ctx.get("interior_layer_meta")
            )
            ctx["object_assemblies"] = _remap_plan_assemblies_to_interior(
                plan["object_assemblies"], int_lm, n_int
            )
    int_tap = ctx.get("interior_true_aperture_bboxes_px")
    if int_tap is not None:
        ctx["true_aperture_bboxes_px"] = _normalize_true_aperture_bboxes_px(int_tap)
    return _on_prepare_edit_stack(ctx)


def _on_weld_eyelet(ctx: Dict[str, Any]) -> str:
    sp = ctx["spec"]
    masks, pens, new_w_mm, new_h_mm, new_ppm, dx, dy = layer_stack.weld_eyelet(
        ctx["masks"],
        float(ctx["ppm"]),
        ctx.get("pen_draw_paths", []),
        return_shift=True,
        max_w_mm=sp.w_mm,
        max_h_mm=sp.h_mm,
    )
    ctx["masks"] = masks
    ctx["pen_draw_paths"] = pens
    ctx["ppm"] = new_ppm
    ctx["target_w_mm"] = new_w_mm
    ctx["target_h_mm"] = new_h_mm
    ctx["hero_shift_dx_px"] = int(ctx.get("hero_shift_dx_px", 0)) + int(dx)
    ctx["hero_shift_dy_px"] = int(ctx.get("hero_shift_dy_px", 0)) + int(dy)
    if (int(dx) != 0 or int(dy) != 0) and ctx.get("true_aperture_bboxes_px") is not None:
        ctx["true_aperture_bboxes_px"] = _shift_true_aperture_bboxes_px(
            ctx["true_aperture_bboxes_px"], int(dx), int(dy)
        )
    return "LayerStack.shaped"


def _on_skip_eyelet(_ctx: Dict[str, Any]) -> str:
    return "LayerStack.shaped"


def _on_carve_interior_relief(ctx: Dict[str, Any]) -> str:
    sp = ctx["spec"]
    n_bevel = max(0, frame_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text) - 1)
    ctx["masks"] = mat_frame.carve_interior_relief(
        ctx["masks"],
        ctx.get("img_rgb"),
        float(ctx["ppm"]),
        pad_px=int(ctx.get("pad_px", 0)),
        style=sp.filigree_style,
        text_boxes=ctx.get("text_boxes", []),
        frame_shape=sp.frame_shape,
        colors=ctx.get("colors"),
        n_bevel_steps=n_bevel,
        text_margin_mm=5.5,
    )
    return "InteriorRelief.ready"


def _on_skip_interior_relief(_ctx: Dict[str, Any]) -> str:
    return "InteriorRelief.ready"


def _on_harden_stack(ctx: Dict[str, Any]) -> str:
    sp = ctx["spec"]
    prot = _shifted_protect_boxes(ctx) if _is_shadowbox(ctx) else None
    style_prof = str(getattr(sp, "style_profile", "classic") or "classic").strip().lower()
    neck_mm = (
        1.2
        if _is_led(ctx)
        else (float(CONTOUR_MATTE_MIN_PEEL_NECK_MM) if style_prof == "contour_relief" else 1.4)
    )
    if str(getattr(sp, "ergonomic_preset", "standard") or "standard").strip().lower() == "gentle_hands":
        neck_mm = max(neck_mm, float(GENTLE_HANDS_MIN_PEEL_NECK_MM) + 0.12)
    old_masks = list(ctx.get("masks") or [])
    old_vrings = ctx.get("vector_rings_mm")
    old_vpaths = ctx.get("vector_layer_paths_pt")
    t_idx_pre = _resolve_text_layer_idx(ctx)
    matte_text_snapshot = None
    if (
        t_idx_pre is not None
        and 0 <= t_idx_pre < len(old_masks)
        and str(getattr(sp, "lettering_mode", "stencil_cutout") or "stencil_cutout") != "applique_letters"
    ):
        cols_pre = ctx.get("colors") or []
        t_col = str(cols_pre[t_idx_pre]) if t_idx_pre < len(cols_pre) else ""
        try:
            fin_map = normalize_palette_finishes(getattr(sp, "palette_finishes", None)) or {}
            t_hx = normalize_hex_color(t_col) if t_col else ""
            t_fin = fin_map.get(t_hx, "matte")
        except Exception:
            t_fin = "matte"
        if t_fin != "glitter":
            matte_text_snapshot = old_masks[t_idx_pre]
    mp_in = list(ctx.get("multipiece_layer_indices") or []) if sp.allow_multipiece_applique else None
    sup_map = _derive_support_layer_indices(ctx, len(old_masks))
    amodal_prot = _derive_amodal_protected_indices(ctx, len(old_masks))
    eff_lm_h = _get_layer_metadata(ctx)
    tap_boxes = _normalize_true_aperture_bboxes_px(ctx.get("true_aperture_bboxes_px"))
    hard_kw = _filter_kwargs(
        peel_integrity.harden_stack,
        {
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
            "palette_finishes": getattr(sp, "palette_finishes", None),
            "style_profile": style_prof,
            "lettering_mode": str(getattr(sp, "lettering_mode", "stencil_cutout") or "stencil_cutout"),
            "support_layer_indices": sup_map or None,
            "amodal_protected_indices": amodal_prot or None,
            "true_aperture_bboxes_px": tap_boxes,
            "layer_metadata": eff_lm_h,
            "layer_meta": eff_lm_h,
        },
    )
    masks, cols, bondings, pens, hard_log = peel_integrity.harden_stack(
        old_masks,
        ctx["colors"],
        ctx["bondings"],
        float(ctx["ppm"]),
        pen_draw_paths=ctx.get("pen_draw_paths", []),
        min_neck_mm=neck_mm,
        protect_bboxes_px=prot,
        multipiece_layer_indices=mp_in,
        hero_bboxes_px=_resolve_hero_bboxes_px(ctx),
        text_layer_idx=t_idx_pre,
        **hard_kw,
    )
    if (
        matte_text_snapshot is not None
        and len(masks) == len(old_masks)
        and t_idx_pre is not None
        and 0 <= t_idx_pre < len(masks)
        and getattr(masks[t_idx_pre], "shape", None) == getattr(matte_text_snapshot, "shape", None)
    ):
        masks[t_idx_pre] = matte_text_snapshot
    ctx["masks"], ctx["colors"], ctx["bondings"], ctx["pen_draw_paths"] = masks, cols, bondings, pens
    ctx["desired_bondings"] = list(bondings)
    kept_idxs = (
        hard_log.get("kept_indices")
        if isinstance(hard_log, dict) and isinstance(hard_log.get("kept_indices"), list)
        else None
    )
    if kept_idxs is None and isinstance(hard_log, dict) and isinstance(hard_log.get("pruned_ghost_layers"), list):
        pruned_set = {
            int(p["orig_idx"])
            for p in hard_log["pruned_ghost_layers"]
            if isinstance(p, dict) and p.get("orig_idx") is not None
        }
        cand_kept = [idx_k for idx_k in range(len(old_masks)) if idx_k not in pruned_set]
        if len(cand_kept) == len(masks):
            kept_idxs = cand_kept
    if style_prof == "contour_relief":
        norm_old_vr = _normalize_vector_rings_mm(old_vrings, len(old_masks))
        if isinstance(norm_old_vr, list):
            map_src = kept_idxs if (kept_idxs is not None and len(kept_idxs) == len(masks)) else (
                list(range(len(masks))) if len(masks) == len(old_masks) else None
            )
            if map_src is not None:
                for ni, oi in enumerate(map_src):
                    if 0 <= oi < len(norm_old_vr) and norm_old_vr[oi]:
                        om_i = old_masks[oi]
                        nm_i = masks[ni]
                        if getattr(om_i, "shape", None) == getattr(nm_i, "shape", None):
                            masks[ni] = om_i
    ctx["masks"] = masks
    new_vr, new_vp, mapped_old = _preserve_unmodified_vector_state(
        old_masks,
        masks,
        old_vrings,
        old_vpaths,
        pad_px=int(ctx.get("pad_px", 0)),
        pin_centers_mm=ctx.get("pin_centers_mm") or ctx.get("pin_centers"),
        kept_indices=kept_idxs,
        return_mapping=True,
    )
    ctx["vector_rings_mm"] = new_vr
    if new_vp is not None:
        ctx["vector_layer_paths_pt"] = new_vp
    non_identity_keep = bool(
        isinstance(kept_idxs, list)
        and len(kept_idxs) == len(masks)
        and list(kept_idxs) != list(range(len(old_masks)))
    )
    if len(masks) != len(old_masks) or non_identity_keep:
        ctx["support_layer_indices"] = sup_map
        ctx["amodal_protected_indices"] = amodal_prot
        _remap_object_native_state(ctx, mapped_old)
        ctx["support_layer_indices"] = _derive_support_layer_indices(ctx, len(masks))
        ctx["amodal_protected_indices"] = _derive_amodal_protected_indices(ctx, len(masks))
        cur_ssb = ctx.get("sub_stack_bondings")
        if isinstance(cur_ssb, list):
            ctx["sub_stack_bondings"] = _remap_layer_seq(cur_ssb, mapped_old, pad_value="FLAT_GLUE")
    else:
        ctx["support_layer_indices"] = sup_map
        ctx["amodal_protected_indices"] = amodal_prot
    if sp.allow_multipiece_applique and isinstance(hard_log, dict) and "multipiece_layer_indices" in hard_log:
        remapped_mp = sorted({int(i) for i in hard_log["multipiece_layer_indices"] if 0 <= int(i) < len(masks)})
        ctx["multipiece_layer_indices"] = remapped_mp
        old_mp = sorted(
            [
                dict(e)
                for e in (ctx.get("multipiece_layers") or [])
                if isinstance(e, dict) and e.get("layer_idx") is not None
            ],
            key=lambda e: int(e["layer_idx"]),
        )
        if len(old_mp) == len(remapped_mp):
            updated_mp = []
            for entry, new_idx in zip(old_mp, remapped_mp):
                entry["layer_idx"] = new_idx
                updated_mp.append(entry)
            ctx["multipiece_layers"] = updated_mp
        else:
            remapped_set = set(remapped_mp)
            kept = [e for e in old_mp if int(e["layer_idx"]) in remapped_set]
            kept_idxs = {int(e["layer_idx"]) for e in kept}
            for new_idx in remapped_mp:
                if new_idx not in kept_idxs:
                    kept.append({"layer_idx": new_idx})
            ctx["multipiece_layers"] = sorted(kept, key=lambda e: int(e["layer_idx"]))
    return "PeelIntegrity.hardened"


def _on_weld_banner(ctx: Dict[str, Any]) -> str:
    sp = ctx["spec"]
    eff_pen = bool(
        sp.enable_pen_accents
        or prompt_requests_pen_accents(
            sp.prompt,
            f"{sp.adaptation_notes or ''} {ctx.get('iterative_notes') or ''}".strip(),
        )
    )
    wb_kwargs: Dict[str, Any] = {
        "max_w_mm": sp.w_mm,
        "max_h_mm": sp.h_mm,
    }
    wb_kwargs.update(
        _filter_kwargs(
            layer_stack.weld_banner,
            {
                "enable_pen_accents": eff_pen,
                "custom_palette": sp.custom_palette,
                "palette_locked": bool(getattr(sp, "palette_locked", False)),
                "palette_finishes": getattr(sp, "palette_finishes", None),
                "allow_multipiece_applique": bool(sp.allow_multipiece_applique),
                "prompt": sp.prompt,
                "font_style": str(getattr(sp, "font_style", "auto") or "auto"),
                "lettering_mode": str(getattr(sp, "lettering_mode", "stencil_cutout") or "stencil_cutout"),
                "style_profile": str(getattr(sp, "style_profile", "classic") or "classic"),
                "layer_metadata": _get_layer_metadata(ctx),
                "support_layer_indices": _derive_support_layer_indices(ctx),
                "amodal_protected_indices": _derive_amodal_protected_indices(ctx),
                "true_aperture_bboxes_px": ctx.get("true_aperture_bboxes_px"),
            },
        )
    )
    b_res = layer_stack.weld_banner(
        ctx["masks"],
        ctx["colors"],
        ctx["bondings"],
        float(ctx["ppm"]),
        float(ctx["target_w_mm"]),
        float(ctx["target_h_mm"]),
        str(sp.custom_text),
        **wb_kwargs,
    )
    ctx["masks"] = b_res["masks"]
    ctx["colors"] = b_res["colors"]
    ctx["bondings"] = b_res["bondings"]
    ctx["desired_bondings"] = list(ctx["bondings"])
    n_pin_sb = int(b_res.get("banner_layers_pinned", 2))
    mapped_wb: Optional[List[int]] = None
    if isinstance(b_res.get("kept_indices"), list):
        mapped_wb = [int(i) for i in b_res["kept_indices"]]
        _remap_object_native_state(ctx, mapped_wb)
    is_contour_sb = str(getattr(sp, "style_profile", "classic") or "classic").strip().lower() == "contour_relief"
    cur_ssb_sb = ctx.get("sub_stack_bondings")
    if isinstance(cur_ssb_sb, list):
        if mapped_wb is not None and len(mapped_wb) == len(ctx["masks"]) and len(cur_ssb_sb) + n_pin_sb != len(ctx["masks"]):
            ssb_ext = _remap_layer_seq(cur_ssb_sb, mapped_wb, pad_value="FLAT_GLUE")
            for bi_pos in range(max(0, len(ctx["masks"]) - n_pin_sb), len(ctx["masks"])):
                bi_add = ctx["bondings"][bi_pos]
                ssb_ext[bi_pos] = (
                    "FOAM_SPACER"
                    if str(bi_add).strip().upper() == "FOAM_TAPE"
                    else ("ADHESIVE_SHEET" if is_contour_sb else "FLAT_GLUE")
                )
            ctx["sub_stack_bondings"] = ssb_ext
        elif len(cur_ssb_sb) + n_pin_sb == len(ctx["masks"]):
            ssb_ext = list(cur_ssb_sb)
            for bi_add in ctx["bondings"][-n_pin_sb:]:
                ssb_ext.append(
                    "FOAM_SPACER"
                    if str(bi_add).strip().upper() == "FOAM_TAPE"
                    else ("ADHESIVE_SHEET" if is_contour_sb else "FLAT_GLUE")
                )
            ctx["sub_stack_bondings"] = ssb_ext
    cur_lm_sb = _get_layer_metadata(ctx)
    if isinstance(cur_lm_sb, list) and n_pin_sb > 0:
        if len(cur_lm_sb) + n_pin_sb == len(ctx["masks"]):
            lm_ext = list(cur_lm_sb)
            for k_pin in range(n_pin_sb):
                li_pin = len(lm_ext)
                b_pin = str(ctx["bondings"][li_pin]).strip().upper()
                ssb_pin = "FOAM_SPACER" if b_pin == "FOAM_TAPE" else ("ADHESIVE_SHEET" if is_contour_sb else "FLAT_GLUE")
                lm_ext.append({
                    "layer_idx": li_pin,
                    "role": "greeting_plaque" if k_pin == 0 else "greeting_stencil_text",
                    "sub_stack_bonding": ssb_pin,
                })
            _set_layer_metadata(ctx, lm_ext)
        elif len(cur_lm_sb) == len(ctx["masks"]):
            lm_ext = list(cur_lm_sb)
            pin_start = max(0, len(lm_ext) - n_pin_sb)
            for k_pin in range(n_pin_sb):
                li_pin = pin_start + k_pin
                b_pin = str(ctx["bondings"][li_pin]).strip().upper()
                ssb_pin = "FOAM_SPACER" if b_pin == "FOAM_TAPE" else ("ADHESIVE_SHEET" if is_contour_sb else "FLAT_GLUE")
                lm_ext[li_pin] = {
                    "layer_idx": li_pin,
                    "role": "greeting_plaque" if k_pin == 0 else "greeting_stencil_text",
                    "sub_stack_bonding": ssb_pin,
                }
            _set_layer_metadata(ctx, lm_ext)
    wb_dx = int(b_res.get("shift_dx_px", 0))
    wb_dy = int(b_res.get("shift_dy_px", 0))
    if (wb_dx != 0 or wb_dy != 0) and ctx.get("true_aperture_bboxes_px") is not None:
        ctx["true_aperture_bboxes_px"] = _shift_true_aperture_bboxes_px(ctx["true_aperture_bboxes_px"], wb_dx, wb_dy)
    ctx["support_layer_indices"] = _derive_support_layer_indices(ctx, len(ctx["masks"]))
    ctx["amodal_protected_indices"] = _derive_amodal_protected_indices(ctx, len(ctx["masks"]))
    ctx["pen_draw_paths"] = b_res.get("pen_draw_paths", ctx.get("pen_draw_paths", []))
    ctx["pinned_tail"] = int(b_res.get("banner_layers_pinned", 2))
    _store_banner_text_meta(ctx, b_res)
    ctx["hero_shift_dx_px"] = int(ctx.get("hero_shift_dx_px", 0)) + int(b_res.get("shift_dx_px", 0))
    ctx["hero_shift_dy_px"] = int(ctx.get("hero_shift_dy_px", 0)) + int(b_res.get("shift_dy_px", 0))
    if b_res.get("ppm"):
        ctx["ppm"] = float(b_res["ppm"])
    if b_res.get("target_w_mm"):
        ctx["target_w_mm"] = round(float(b_res["target_w_mm"]), 2)
    if b_res.get("target_h_mm"):
        ctx["target_h_mm"] = round(float(b_res["target_h_mm"]), 2)
    if sp.allow_multipiece_applique or str(getattr(sp, "lettering_mode", "stencil_cutout") or "stencil_cutout") == "applique_letters":
        max_int_idx = max(0, len(ctx["masks"]) - int(ctx["pinned_tail"]))
        kept_mp_idxs = [
            i for i in (ctx.get("multipiece_layer_indices") or []) if 0 <= int(i) < max_int_idx
        ]
        kept_mp_layers = [
            m for m in (ctx.get("multipiece_layers") or [])
            if isinstance(m, dict) and m.get("layer_idx") is not None and 0 <= int(m["layer_idx"]) < max_int_idx
        ]
        text_idx = b_res.get("text_layer_idx")
        text_cc = int(b_res.get("text_piece_count", 0))
        if (
            text_idx is not None
            and text_cc > 1
            and str(getattr(sp, "lettering_mode", "stencil_cutout") or "stencil_cutout") == "applique_letters"
        ):
            if not sp.allow_multipiece_applique:
                sp = replace(sp, allow_multipiece_applique=True)
                ctx["spec"] = sp
            if int(text_idx) not in kept_mp_idxs:
                kept_mp_idxs.append(int(text_idx))
            kept_mp_layers.append({
                "layer_idx": int(text_idx),
                "role": "custom_text_greeting_letters",
                "swatch_hex": ctx["colors"][int(text_idx)],
                "bonding": "FLAT_GLUE",
                "piece_count": text_cc,
                "is_multipiece_applique": True,
            })
        ctx["multipiece_layer_indices"] = sorted(set(kept_mp_idxs))
        ctx["multipiece_layers"] = kept_mp_layers
    return "DiecutBanner.ready"


def _on_skip_banner(_ctx: Dict[str, Any]) -> str:
    return "DiecutBanner.ready"


def _on_weld_shadowbox_banner(ctx: Dict[str, Any]) -> str:
    sp = ctx["spec"]
    eff_pen = bool(
        sp.enable_pen_accents
        or prompt_requests_pen_accents(
            sp.prompt,
            f"{sp.adaptation_notes or ''} {ctx.get('iterative_notes') or ''}".strip(),
        )
    )
    sb_wb_kw = _filter_kwargs(
        layer_stack.weld_banner,
        {
            "custom_palette": sp.custom_palette,
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
            "palette_finishes": getattr(sp, "palette_finishes", None),
            "allow_multipiece_applique": bool(sp.allow_multipiece_applique),
            "prompt": sp.prompt,
            "font_style": str(getattr(sp, "font_style", "auto") or "auto"),
            "lettering_mode": str(getattr(sp, "lettering_mode", "stencil_cutout") or "stencil_cutout"),
            "style_profile": str(getattr(sp, "style_profile", "classic") or "classic"),
            "layer_metadata": _get_layer_metadata(ctx),
            "support_layer_indices": _derive_support_layer_indices(ctx),
            "amodal_protected_indices": _derive_amodal_protected_indices(ctx),
            "true_aperture_bboxes_px": ctx.get("true_aperture_bboxes_px"),
        },
    )
    b_res = layer_stack.weld_banner(
        ctx["masks"],
        ctx["colors"],
        ctx["bondings"],
        float(ctx["ppm"]),
        float(ctx["target_w_mm"]),
        float(ctx["target_h_mm"]),
        str(sp.custom_text),
        enable_pen_accents=eff_pen,
        mode=sp.mode,
        frame_shape=sp.frame_shape,
        pad_px=int(ctx.get("pad_px", 25)),
        **sb_wb_kw,
    )
    ctx["masks"] = b_res["masks"]
    ctx["colors"] = b_res["colors"]
    ctx["bondings"] = b_res["bondings"]
    ctx["desired_bondings"] = list(ctx["bondings"])
    n_pin_sb = int(b_res.get("banner_layers_pinned", 2))
    mapped_sb_wb: Optional[List[int]] = None
    if isinstance(b_res.get("kept_indices"), list):
        mapped_sb_wb = [int(i) for i in b_res["kept_indices"]]
        _remap_object_native_state(ctx, mapped_sb_wb)
    is_contour_sb = str(getattr(sp, "style_profile", "classic") or "classic").strip().lower() == "contour_relief"
    cur_ssb_sb = ctx.get("sub_stack_bondings")
    if isinstance(cur_ssb_sb, list):
        if mapped_sb_wb is not None and len(mapped_sb_wb) == len(ctx["masks"]) and len(cur_ssb_sb) + n_pin_sb != len(ctx["masks"]):
            ssb_ext = _remap_layer_seq(cur_ssb_sb, mapped_sb_wb, pad_value="FLAT_GLUE")
            for bi_pos in range(max(0, len(ctx["masks"]) - n_pin_sb), len(ctx["masks"])):
                bi_add = ctx["bondings"][bi_pos]
                ssb_ext[bi_pos] = (
                    "FOAM_SPACER"
                    if str(bi_add).strip().upper() == "FOAM_TAPE"
                    else ("ADHESIVE_SHEET" if is_contour_sb else "FLAT_GLUE")
                )
            ctx["sub_stack_bondings"] = ssb_ext
        elif len(cur_ssb_sb) + n_pin_sb == len(ctx["masks"]):
            ssb_ext = list(cur_ssb_sb)
            for bi_add in ctx["bondings"][-n_pin_sb:]:
                ssb_ext.append(
                    "FOAM_SPACER"
                    if str(bi_add).strip().upper() == "FOAM_TAPE"
                    else ("ADHESIVE_SHEET" if is_contour_sb else "FLAT_GLUE")
                )
            ctx["sub_stack_bondings"] = ssb_ext
    cur_lm_sb = _get_layer_metadata(ctx)
    if isinstance(cur_lm_sb, list) and n_pin_sb > 0:
        if len(cur_lm_sb) + n_pin_sb == len(ctx["masks"]):
            lm_ext = list(cur_lm_sb)
            for k_pin in range(n_pin_sb):
                li_pin = len(lm_ext)
                b_pin = str(ctx["bondings"][li_pin]).strip().upper()
                ssb_pin = "FOAM_SPACER" if b_pin == "FOAM_TAPE" else ("ADHESIVE_SHEET" if is_contour_sb else "FLAT_GLUE")
                lm_ext.append({
                    "layer_idx": li_pin,
                    "role": "greeting_plaque" if k_pin == 0 else "greeting_stencil_text",
                    "sub_stack_bonding": ssb_pin,
                })
            _set_layer_metadata(ctx, lm_ext)
        elif len(cur_lm_sb) == len(ctx["masks"]):
            lm_ext = list(cur_lm_sb)
            pin_start = max(0, len(lm_ext) - n_pin_sb)
            for k_pin in range(n_pin_sb):
                li_pin = pin_start + k_pin
                b_pin = str(ctx["bondings"][li_pin]).strip().upper()
                ssb_pin = "FOAM_SPACER" if b_pin == "FOAM_TAPE" else ("ADHESIVE_SHEET" if is_contour_sb else "FLAT_GLUE")
                lm_ext[li_pin] = {
                    "layer_idx": li_pin,
                    "role": "greeting_plaque" if k_pin == 0 else "greeting_stencil_text",
                    "sub_stack_bonding": ssb_pin,
                }
            _set_layer_metadata(ctx, lm_ext)
    wb_sb_dx = int(b_res.get("shift_dx_px", 0))
    wb_sb_dy = int(b_res.get("shift_dy_px", 0))
    if (wb_sb_dx != 0 or wb_sb_dy != 0) and ctx.get("true_aperture_bboxes_px") is not None:
        ctx["true_aperture_bboxes_px"] = _shift_true_aperture_bboxes_px(ctx["true_aperture_bboxes_px"], wb_sb_dx, wb_sb_dy)
    ctx["support_layer_indices"] = _derive_support_layer_indices(ctx, len(ctx["masks"]))
    ctx["amodal_protected_indices"] = _derive_amodal_protected_indices(ctx, len(ctx["masks"]))
    norm_vr_sb = _normalize_vector_rings_mm(ctx.get("vector_rings_mm"), len(ctx["masks"]))
    if isinstance(norm_vr_sb, list):
        ctx["vector_rings_mm"] = norm_vr_sb
    else:
        n_pin = int(b_res.get("banner_layers_pinned", 2))
        if isinstance(ctx.get("vector_rings_mm"), list):
            vr = list(ctx["vector_rings_mm"])
            if len(vr) + n_pin == len(ctx["masks"]):
                vr.extend([b_res.get("plaque_rings_mm") or None, b_res.get("letters_rings_mm") or None][:n_pin])
                ctx["vector_rings_mm"] = vr
            elif len(vr) != len(ctx["masks"]):
                ctx["vector_rings_mm"] = None
    if b_res.get("pen_draw_paths"):
        ctx["pen_draw_paths"] = list(ctx.get("pen_draw_paths") or []) + list(b_res["pen_draw_paths"])
    ctx["pinned_tail"] = int(b_res.get("banner_layers_pinned", 2))
    _store_banner_text_meta(ctx, b_res)
    text_idx = b_res.get("text_layer_idx")
    text_cc = int(b_res.get("text_piece_count", 0))
    is_applique_text = (
        str(getattr(sp, "lettering_mode", "stencil_cutout") or "stencil_cutout").strip().lower() == "applique_letters"
        and bool(sp.allow_multipiece_applique)
    )
    if text_idx is not None and text_cc > 1 and is_applique_text:
        mp_idxs = sorted(set(list(ctx.get("multipiece_layer_indices") or []) + [int(text_idx)]))
        ctx["multipiece_layer_indices"] = mp_idxs
        mp_layers = list(ctx.get("multipiece_layers") or [])
        mp_layers.append({
            "layer_idx": int(text_idx),
            "role": "custom_text_greeting_letters",
            "swatch_hex": ctx["colors"][int(text_idx)],
            "bonding": "FLAT_GLUE",
            "piece_count": text_cc,
            "is_multipiece_applique": True,
        })
        ctx["multipiece_layers"] = mp_layers
    return "FramedBanner.ready"


def _on_skip_shadowbox_banner(_ctx: Dict[str, Any]) -> str:
    return "FramedBanner.ready"


def _on_finish_diecut_halo(ctx: Dict[str, Any]) -> str:
    if ctx.get("masks"):
        sp = ctx["spec"]
        cur_ppm = float(ctx["ppm"])
        old_len = len(ctx["masks"])
        new_masks, new_colors, new_bondings, new_pen_paths, new_ppm, dx, dy = (
            layer_stack.finish_diecut_halo(
                sp.converter_id,
                ctx["masks"],
                ctx["colors"],
                ctx.get("bondings", []),
                ctx.get("pen_draw_paths", []),
                cur_ppm,
                max_w_mm=sp.w_mm,
                max_h_mm=sp.h_mm,
            )
        )
        new_ppm_f = float(new_ppm)
        delta_len = len(new_masks) - old_len
        ctx["masks"] = new_masks
        ctx["colors"] = new_colors
        ctx["bondings"] = list(new_bondings)
        ctx["desired_bondings"] = list(new_bondings)
        ctx["pen_draw_paths"] = new_pen_paths
        ctx["ppm"] = new_ppm_f
        if delta_len != 0:
            if ctx.get("text_layer_idx") is not None:
                ctx["text_layer_idx"] = int(ctx["text_layer_idx"]) + delta_len
            if ctx.get("plaque_layer_idx") is not None:
                ctx["plaque_layer_idx"] = int(ctx["plaque_layer_idx"]) + delta_len
            _shift_object_native_indices(
                ctx,
                delta_len,
                n_new=len(new_masks),
                pad_front_meta={"role": "diecut_halo_base"},
            )
            ctx["support_layer_indices"] = _derive_support_layer_indices(ctx, len(new_masks))
            ctx["amodal_protected_indices"] = _derive_amodal_protected_indices(ctx, len(new_masks))
        ctx["hero_shift_dx_px"] = int(ctx.get("hero_shift_dx_px", 0)) + int(dx)
        ctx["hero_shift_dy_px"] = int(ctx.get("hero_shift_dy_px", 0)) + int(dy)
        if (int(dx) != 0 or int(dy) != 0) and ctx.get("true_aperture_bboxes_px") is not None:
            ctx["true_aperture_bboxes_px"] = _shift_true_aperture_bboxes_px(
                ctx["true_aperture_bboxes_px"], int(dx), int(dy)
            )
        if new_masks and new_ppm_f > 0.0:
            ctx["target_w_mm"] = round(float(new_masks[0].shape[1]) / new_ppm_f, 3)
            ctx["target_h_mm"] = round(float(new_masks[0].shape[0]) / new_ppm_f, 3)
    return "DiecutHalo.ready"


def _on_apply_frame(ctx: Dict[str, Any]) -> str:
    sp = ctx["spec"]
    pad_px = int(ctx.get("pad_px", 25))
    old_masks = list(ctx.get("masks") or [])
    old_vrings = ctx.get("vector_rings_mm")
    old_vpaths = ctx.get("vector_layer_paths_pt")
    if _is_led(ctx):
        paper_hex = ctx["colors"][0] if ctx.get("colors") else "#FAF7F0"
        masks, cols, bondings, pins = mat_frame.apply_frame(
            old_masks,
            ctx["colors"],
            ctx["bondings"],
            float(ctx["ppm"]),
            pad_px,
            shape=sp.frame_shape or "arch",
            n_bevel_steps=0,
            frame_swatch_hexes=(paper_hex,),
            text_boxes=None,
            clamp_interior=True,
        )
    else:
        n_bevel = max(0, frame_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text) - 1)
        f_hex = _resolve_frame_hexes(sp, n_bevel)
        masks, cols, bondings, pins = mat_frame.apply_frame(
            old_masks,
            ctx["colors"],
            ctx["bondings"],
            float(ctx["ppm"]),
            pad_px,
            shape=sp.frame_shape or "arch",
            n_bevel_steps=n_bevel,
            frame_swatch_hexes=f_hex,
            text_boxes=ctx.get("text_boxes", []),
            text_margin_mm=5.5,
            protect_tail=int(ctx.get("pinned_tail") or 0),
        )
    ctx["masks"], ctx["colors"], ctx["bondings"] = masks, cols, bondings
    ctx["desired_bondings"] = list(bondings)
    ctx["pin_centers"] = list(pins)
    ctx["pin_centers_mm"] = list(pins)
    new_vr, new_vp, mapped_old = _preserve_unmodified_vector_state(
        old_masks,
        masks,
        old_vrings,
        old_vpaths,
        pad_px=pad_px,
        pin_centers_mm=pins,
        hole_d_mm=1.8,
        return_mapping=True,
    )
    ctx["vector_rings_mm"] = new_vr
    if new_vp is not None:
        ctx["vector_layer_paths_pt"] = new_vp
    if len(masks) != len(old_masks):
        cur_lm = _get_layer_metadata(ctx)
        cur_ssb = ctx.get("sub_stack_bondings")
        if not isinstance(cur_ssb, list) and str(getattr(sp, "style_profile", "classic") or "classic").strip().lower() == "contour_relief":
            cur_ssb = _derive_sub_stack_bondings_from_meta(cur_lm, len(old_masks), ctx.get("bondings"))
            if not isinstance(cur_ssb, list) and len(ctx.get("bondings") or []) >= len(old_masks):
                cur_ssb = [
                    "BASE" if idx == 0 else ("FOAM_SPACER" if str(b).upper() == "FOAM_TAPE" else "ADHESIVE_SHEET")
                    for idx, b in enumerate(list(ctx.get("bondings") or [])[:len(old_masks)])
                ]
        n_frame_f = 1 if _is_led(ctx) else max(1, frame_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text))
        obj_mapped_old = (
            list(range(len(old_masks))) + [None] * n_frame_f
            if (not _is_led(ctx) and len(masks) == len(old_masks) + n_frame_f)
            else mapped_old
        )
        _remap_object_native_state(ctx, obj_mapped_old)
        ctx["support_layer_indices"] = _derive_support_layer_indices(ctx, len(masks))
        ctx["amodal_protected_indices"] = _derive_amodal_protected_indices(ctx, len(masks))
        if isinstance(cur_ssb, list):
            ctx["sub_stack_bondings"] = _remap_frame_sub_stack_bondings(
                cur_ssb, obj_mapped_old, getattr(sp, "style_profile", "classic")
            )
    return "MatFrame.applied"


def _on_apply_pinholes(ctx: Dict[str, Any]) -> str:
    pad_px = int(ctx.get("pad_px", 25))
    old_masks = list(ctx.get("masks") or [])
    old_vrings = ctx.get("vector_rings_mm")
    old_vpaths = ctx.get("vector_layer_paths_pt")
    masks, pins = mat_frame.apply_pinholes_only(old_masks, pad_px, float(ctx["ppm"]), hole_d_mm=1.8)
    ctx["masks"] = masks
    ctx["pin_centers"] = list(pins)
    ctx["pin_centers_mm"] = list(pins)
    new_vr, new_vp = _preserve_unmodified_vector_state(
        old_masks,
        masks,
        old_vrings,
        old_vpaths,
        pad_px=pad_px,
        pin_centers_mm=pins,
        hole_d_mm=1.8,
    )
    ctx["vector_rings_mm"] = new_vr
    if new_vp is not None:
        ctx["vector_layer_paths_pt"] = new_vp
    return "LayerStack.shaped"


def _on_carve_filigree(ctx: Dict[str, Any]) -> str:
    style = ctx["spec"].filigree_style
    rim_m = 3.2 if style == "botanical" else 4.6
    web_m = 1.8 if style == "botanical" else 2.2
    carved, f_info = mat_frame.carve_filigree(
        ctx["masks"][-1],
        float(ctx["ppm"]),
        style=style,
        pin_centers_mm=ctx.get("pin_centers_mm") or ctx.get("pin_centers") or [],
        rim_margin_mm=rim_m,
        min_web_mm=web_m,
    )
    ctx["masks"][-1] = carved
    if isinstance(ctx.get("vector_rings_mm"), list) and ctx["vector_rings_mm"]:
        ctx["vector_rings_mm"][-1] = None
    ctx["filigree_info"] = f_info
    return "LayerStack.shaped"


def _on_skip_filigree(_ctx: Dict[str, Any]) -> str:
    return "LayerStack.shaped"


def _on_recolor(ctx: Dict[str, Any]) -> str:
    sp = ctx["spec"]
    frame_tail = frame_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text) if _has_frame(ctx) else 0
    pinned_tail = int(ctx.get("pinned_tail", 0)) + frame_tail
    rec_kw = _filter_kwargs(
        layer_stack.recolor,
        {
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
            "palette_finishes": getattr(sp, "palette_finishes", None),
        },
    )
    ctx["colors"] = layer_stack.recolor(
        ctx["masks"],
        ctx["colors"],
        sp.pack_theme,
        pinned_tail=pinned_tail,
        custom_palette=sp.custom_palette,
        **rec_kw,
    )
    if sp.layer_color_overrides:
        ctx["colors"] = layer_stack.apply_layer_color_overrides(ctx["colors"], sp.layer_color_overrides)
    return "LayerStack.finalized"


def _on_skip_recolor(ctx: Dict[str, Any]) -> str:
    sp = ctx["spec"]
    if sp.layer_color_overrides:
        ctx["colors"] = layer_stack.apply_layer_color_overrides(ctx["colors"], sp.layer_color_overrides)
    return "LayerStack.finalized"


def _on_plan_foam(ctx: Dict[str, Any]) -> str:
    sp = ctx["spec"]
    desired = ctx.get("desired_bondings")
    if desired is None or len(desired) != len(ctx["masks"]):
        ctx["desired_bondings"] = list(ctx["bondings"])
    preserve = bool(
        (sp.pack_theme and sp.pack_theme != "Custom_72_Swatch")
        or _is_led(ctx)
        or bool(sp.custom_palette)
        or bool(getattr(sp, "palette_locked", False))
        or bool(sp.layer_color_overrides)
    )
    mp_idxs = list(ctx.get("multipiece_layer_indices") or []) if sp.allow_multipiece_applique else None
    eff_lm = _get_layer_metadata(ctx)
    sup_map_pf = _derive_support_layer_indices(ctx, len(ctx["masks"]))
    amodal_prot_pf = _derive_amodal_protected_indices(ctx, len(ctx["masks"]))
    foam_kw = _filter_kwargs(
        assembly_guide.plan_foam,
        {
            "palette_finishes": getattr(sp, "palette_finishes", None),
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
            "style_profile": str(getattr(sp, "style_profile", "classic") or "classic"),
            "zone_foam_mm": float(getattr(sp, "zone_foam_mm", DEFAULT_ZONE_FOAM_MM)),
            "sub_stack_bondings": ctx.get("sub_stack_bondings"),
            "layer_metadata": eff_lm,
            "layer_meta": eff_lm,
            "support_layer_indices": sup_map_pf or None,
            "amodal_protected_indices": amodal_prot_pf or None,
            "true_aperture_bboxes_px": ctx.get("true_aperture_bboxes_px"),
        },
    )
    placements, eff_bond, swatches, cols_72, lnames = assembly_guide.plan_foam(
        ctx["masks"],
        ctx["colors"],
        list(ctx["desired_bondings"]),
        float(ctx["ppm"]),
        max_dots=20,
        preserve_colors=preserve,
        pack_theme=sp.pack_theme,
        is_led=_is_led(ctx),
        has_frame=(sp.frame_shape not in (None, "", "none")),
        multipiece_layer_indices=mp_idxs,
        **foam_kw,
    )
    ctx["placements"] = placements
    ctx["bondings"] = eff_bond
    ctx["swatches"] = swatches
    ctx["colors"] = cols_72
    lnames_out = list(lnames)
    raw_tname = str(ctx.get("text_layer_name") or "").strip()
    t_idx_name = _resolve_text_layer_idx(ctx)
    if raw_tname and t_idx_name is not None and 0 <= t_idx_name < len(lnames_out):
        suffix = re.sub(r"^L\d{2}_", "", raw_tname)
        lnames_out[t_idx_name] = f"L{t_idx_name:02d}_{suffix}" if suffix else raw_tname
    plq_idx = ctx.get("plaque_layer_idx")
    if plq_idx is not None and 0 <= int(plq_idx) < len(lnames_out):
        pi = int(plq_idx)
        cur_p_low = str(lnames_out[pi] or "").lower()
        if "plaque" not in cur_p_low and "banner" not in cur_p_low:
            lnames_out[pi] = f"L{pi:02d}_Greeting_Plaque"
    ctx["layer_names"] = lnames_out
    return "AssemblyGuide.planned"


def _on_compile_svg(ctx: Dict[str, Any]) -> str:
    pdir = Path(ctx["project_dir"])
    masks = ctx.get("masks") or []
    text_idx = _resolve_text_layer_idx(ctx)
    vec_paths = ctx.get("vector_layer_paths_pt")
    ppm = float(ctx.get("ppm", 5.0) or 5.0)
    if text_idx is not None and 0 <= text_idx < len(masks) and ppm > 0.0:
        cur_entry = vec_paths[text_idx] if (isinstance(vec_paths, list) and len(vec_paths) == len(masks)) else None
        has_entry = bool(
            (isinstance(cur_entry, str) and cur_entry.strip())
            or (isinstance(cur_entry, dict) and cur_entry.get("d"))
        )
        if not has_entry:
            m_shape = getattr(masks[text_idx], "shape", None)
            if m_shape and len(m_shape) >= 2:
                mask_w_mm = float(m_shape[1]) / ppm
                mask_h_mm = float(m_shape[0]) / ppm
                if mask_w_mm > 0.0 and mask_h_mm > 0.0:
                    colors = ctx.get("colors") or []
                    col_i = str(colors[text_idx]) if text_idx < len(colors) else "#F6F1E3"
                    cubic_kw: Dict[str, Any] = {
                        "ppm": ppm,
                        "fill_hex": col_i,
                        "min_neck_mm": 0.0,
                    }
                    if "is_text_layer" in inspect.signature(layer_stack.mask_to_cubic_d_pt).parameters:
                        cubic_kw["is_text_layer"] = True
                    try:
                        d_txt = layer_stack.mask_to_cubic_d_pt(masks[text_idx], mask_w_mm, mask_h_mm, **cubic_kw)
                    except Exception:
                        d_txt = ""
                    if d_txt and d_txt.strip():
                        exp_out, exp_hol = quality_gate.count_mask_outer_and_hole_cc(masks[text_idx], mask_w_mm, mask_h_mm)
                        exp_meta = ctx.get("expected_text_apertures")
                        if exp_meta is None:
                            exp_meta = ctx.get("expected_text_holes")
                        if exp_meta is not None and int(exp_meta) > 0:
                            exp_hol = max(exp_hol, int(exp_meta))
                        got_out, got_hol = quality_gate.count_svg_outer_and_hole_components(d_txt)
                        if got_out >= exp_out and got_hol >= exp_hol:
                            vec_paths = list(vec_paths) if (isinstance(vec_paths, list) and len(vec_paths) == len(masks)) else ([""] * len(masks))
                            vec_paths[text_idx] = d_txt
                            ctx["vector_layer_paths_pt"] = vec_paths
    sp = ctx["spec"]
    norm_vrings = _normalize_vector_rings_mm(ctx.get("vector_rings_mm"), len(masks))
    if norm_vrings is not None:
        ctx["vector_rings_mm"] = norm_vrings
    comp_kw = _filter_kwargs(
        cricut_exporter.compile_svg,
        {
            "style_profile": str(getattr(sp, "style_profile", "classic") or "classic"),
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
        },
    )
    res = cricut_exporter.compile_svg(
        masks,
        ctx["colors"],
        ctx["layer_names"],
        ctx["bondings"],
        ctx.get("pen_draw_paths", []),
        ppm,
        float(ctx["target_w_mm"]),
        float(ctx["target_h_mm"]),
        pdir / "_raw.svg",
        pdir / "cricut_joy_xtra.svg",
        min_mats=int(ctx.get("wasm", {}).get("mats", 0)),
        vector_layer_paths_pt=vec_paths,
        vector_rings_mm=norm_vrings,
        text_layer_indices=([text_idx] if text_idx is not None else None),
        **comp_kw,
    )
    ctx["svg_path"] = Path(res["svg_path"])
    ctx["mfg"] = res["mfg"]
    return "CricutExporter.compiled"


def _on_certify(ctx: Dict[str, Any]) -> str:
    sp = ctx["spec"]
    masks = ctx["masks"]
    pinned_tail = int(ctx.get("pinned_tail", 0))
    frame_tail = frame_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text) if _has_frame(ctx) else 0
    mp_idxs = list(ctx.get("multipiece_layer_indices") or []) if sp.allow_multipiece_applique else None
    max_p = quality_gate.count_max_pieces(
        masks, pinned_tail=pinned_tail, allowed_multipiece_indices=mp_idxs
    )
    pen_paths = ctx.get("pen_draw_paths", [])
    expect_pen = len({
        (int(p.get("host_layer_idx", -1)), snap_to_joy_xtra_pen_hex(str(p.get("color", "#000101")))[1])
        for p in pen_paths
        if p.get("host_layer_idx") is not None
    })
    peeler_res = ctx.get("peeler_result")
    focal_heroes = peeler_res.get("focal_heroes") if isinstance(peeler_res, dict) else None
    eff_lm_c = _get_layer_metadata(ctx)
    sup_map_c = _derive_support_layer_indices(ctx, len(masks))
    amodal_prot_c = _derive_amodal_protected_indices(ctx, len(masks))
    cert_kw = _filter_kwargs(
        quality_gate.certify,
        {
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
            "palette_finishes": getattr(sp, "palette_finishes", None),
            "custom_palette": sp.custom_palette,
            "style_profile": str(getattr(sp, "style_profile", "classic") or "classic"),
            "font_style": str(getattr(sp, "font_style", "auto") or "auto"),
            "lettering_mode": str(getattr(sp, "lettering_mode", "stencil_cutout") or "stencil_cutout"),
            "zone_foam_mm": float(getattr(sp, "zone_foam_mm", DEFAULT_ZONE_FOAM_MM)),
            "sub_stack_bondings": ctx.get("sub_stack_bondings"),
            "layer_metadata": eff_lm_c,
            "layer_meta": eff_lm_c,
            "support_layer_indices": sup_map_c or None,
            "amodal_protected_indices": amodal_prot_c or None,
            "true_aperture_bboxes_px": ctx.get("true_aperture_bboxes_px"),
            "object_assemblies": ctx.get("object_assemblies"),
            "budget_compressed": bool(ctx.get("budget_compressed", False)),
        },
    )
    cert = quality_gate.certify(
        ctx["svg_path"],
        ctx["placements"],
        max_p,
        float(ctx["target_w_mm"]),
        float(ctx["target_h_mm"]),
        len(masks),
        expect_pen,
        ctx.get("wasm_audit_fn"),
        masks=masks,
        pen_draw_paths=pen_paths,
        ppm=float(ctx["ppm"]),
        pinned_tail=pinned_tail,
        frame_tail=frame_tail,
        colors=ctx.get("colors"),
        is_led=_is_led(ctx),
        source_rgb=ctx.get("img_rgb"),
        adapted_rgb=ctx.get("adapted_rgb"),
        pad_px=int(ctx.get("pad_px", 0)),
        allow_color_shift=bool(
            _needs_recolor(ctx)
            or _is_led(ctx)
            or bool(sp.layer_color_overrides)
            or bool(sp.custom_palette)
            or bool(getattr(sp, "palette_locked", False))
        ),
        mode=sp.mode,
        max_layers=int(sp.max_layers),
        allow_multipiece_applique=bool(sp.allow_multipiece_applique),
        multipiece_layer_indices=mp_idxs,
        custom_text=sp.custom_text,
        adaptation_plan=_apply_layer_color_overrides_to_plan(
            ctx.get("adaptation_plan"), getattr(sp, "layer_color_overrides", None)
        ),
        focal_heroes=focal_heroes,
        text_layer_idx=_resolve_text_layer_idx(ctx),
        text_style=ctx.get("text_style"),
        expected_text_apertures=ctx.get("expected_text_apertures"),
        expected_text_holes=ctx.get("expected_text_holes"),
        **cert_kw,
    )
    ctx["wasm"] = cert["wasm"]
    ctx["qa"] = cert["qa"]
    ctx["failing_layer_fragments"] = cert["failing_layer_fragments"]
    return "QualityGate.certified"


def _on_patch_fractures(ctx: Dict[str, Any]) -> str:
    ctx["patch_pass"] = ctx.get("patch_pass", 0) + 1
    old_masks = list(ctx.get("masks") or [])
    old_vrings = ctx.get("vector_rings_mm")
    old_vpaths = ctx.get("vector_layer_paths_pt")
    patch_kw = _filter_kwargs(
        peel_integrity.patch_svg_fractures,
        {
            "layer_metadata": _get_layer_metadata(ctx),
            "support_layer_indices": _derive_support_layer_indices(ctx, len(old_masks)) or None,
            "amodal_protected_indices": _derive_amodal_protected_indices(ctx, len(old_masks)) or None,
            "true_aperture_bboxes_px": ctx.get("true_aperture_bboxes_px"),
        },
    )
    new_masks = peel_integrity.patch_svg_fractures(
        old_masks,
        float(ctx["ppm"]),
        ctx["failing_layer_fragments"],
        protect_bboxes_px=_shifted_protect_boxes(ctx),
        pass_idx=int(ctx["patch_pass"]),
        skip_top_layers=1 if int(ctx.get("pinned_tail", 0)) > 0 else 0,
        is_led=_is_led(ctx),
        hero_bboxes_px=_resolve_hero_bboxes_px(ctx),
        text_layer_idx=_resolve_text_layer_idx(ctx),
        **patch_kw,
    )
    ctx["masks"] = new_masks
    new_vr, new_vp = _preserve_unmodified_vector_state(
        old_masks,
        new_masks,
        old_vrings,
        old_vpaths,
        pad_px=int(ctx.get("pad_px", 0)),
        pin_centers_mm=ctx.get("pin_centers_mm") or ctx.get("pin_centers"),
    )
    ctx["vector_rings_mm"] = new_vr
    if new_vp is not None:
        ctx["vector_layer_paths_pt"] = new_vp
    return "LayerStack.finalized"


def _on_remediate_cut_time(ctx: Dict[str, Any]) -> str:
    ctx["cut_time_pass"] = ctx.get("cut_time_pass", 0) + 1
    # Reset peel patch budget after smoothing so any newly narrowed necks get full healing passes!
    ctx["patch_pass"] = 0
    sp = ctx["spec"]
    frame_tail = frame_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text) if _has_frame(ctx) else 0
    protect_top = int(ctx.get("pinned_tail", 0)) + frame_tail
    mp_idxs = list(ctx.get("multipiece_layer_indices") or []) if sp.allow_multipiece_applique else None
    old_masks = list(ctx.get("masks") or [])
    old_vrings = ctx.get("vector_rings_mm")
    old_vpaths = ctx.get("vector_layer_paths_pt")
    smooth_kw = _filter_kwargs(
        peel_integrity.smooth_for_cut_budget,
        {
            "layer_metadata": _get_layer_metadata(ctx),
            "support_layer_indices": _derive_support_layer_indices(ctx, len(old_masks)) or None,
            "amodal_protected_indices": _derive_amodal_protected_indices(ctx, len(old_masks)) or None,
            "true_aperture_bboxes_px": ctx.get("true_aperture_bboxes_px"),
        },
    )
    new_masks = peel_integrity.smooth_for_cut_budget(
        old_masks,
        float(ctx["ppm"]),
        pass_idx=int(ctx["cut_time_pass"]),
        protect_top_layers=protect_top,
        protect_bboxes_px=_shifted_protect_boxes(ctx),
        pen_draw_paths=ctx.get("pen_draw_paths"),
        multipiece_layer_indices=mp_idxs,
        **smooth_kw,
    )
    ctx["masks"] = new_masks
    new_vr, new_vp = _preserve_unmodified_vector_state(
        old_masks,
        new_masks,
        old_vrings,
        old_vpaths,
        pad_px=int(ctx.get("pad_px", 0)),
        pin_centers_mm=ctx.get("pin_centers_mm") or ctx.get("pin_centers"),
    )
    ctx["vector_rings_mm"] = new_vr
    if new_vp is not None:
        ctx["vector_layer_paths_pt"] = new_vp
    return "LayerStack.finalized"


def _on_enforce_certification(ctx: Dict[str, Any]) -> str:
    """Single-concept SyncRule: enforce QualityGate certification before rendering or raise typed error."""
    quality_gate.assert_certified_or_raise(ctx["qa"])
    return "QualityGate.passed"


def _on_render_previews(ctx: Dict[str, Any]) -> str:
    pdir = Path(ctx["project_dir"])
    sp = ctx["spec"]
    _sync_multipiece_and_swatches(ctx)

    eff_lm_rp = _get_layer_metadata(ctx)
    sup_map_rp = _derive_support_layer_indices(ctx, len(ctx["masks"]))
    amodal_prot_rp = _derive_amodal_protected_indices(ctx, len(ctx["masks"]))
    rp_kw = _filter_kwargs(
        assembly_guide.render_previews,
        {
            "palette_finishes": getattr(sp, "palette_finishes", None),
            "layer_metadata": eff_lm_rp,
            "layer_meta": eff_lm_rp,
            "support_layer_indices": sup_map_rp or None,
            "amodal_protected_indices": amodal_prot_rp or None,
        },
    )
    rendered = assembly_guide.render_previews(
        ctx["project_id"],
        ctx["masks"],
        ctx["colors"],
        ctx["bondings"],
        ctx["swatches"],
        ctx["placements"],
        ctx.get("pen_draw_paths", []),
        float(ctx["ppm"]),
        ctx["mfg"],
        ctx["svg_path"],
        pdir,
        mats=int(ctx["wasm"].get("mats", len(ctx["masks"]))),
        is_led=_is_led(ctx),
        pin_centers_mm=ctx.get("pin_centers_mm") or ctx.get("pin_centers") or [],
        multipiece_layers=ctx.get("multipiece_layers") if sp.allow_multipiece_applique else None,
        **rp_kw,
    )
    ctx["bom"] = rendered["bom"]
    return "AssemblyGuide.rendered"


def _on_package_zip(ctx: Dict[str, Any]) -> str:
    pdir = Path(ctx["project_dir"])
    sp = ctx["spec"]
    qa = ctx["qa"]
    bom = ctx["bom"]
    _sync_multipiece_and_swatches(ctx)
    swatches_out = ctx["swatch_rows"]
    pkg_kw = _filter_kwargs(
        cricut_exporter.package_zip,
        {
            "palette_finishes": getattr(sp, "palette_finishes", None),
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
        },
    )
    cricut_exporter.package_zip(
        pdir,
        ctx["project_id"],
        sp.to_dict(),
        layers=len(ctx["masks"]),
        mats=int(ctx["wasm"].get("mats", len(ctx["masks"]))),
        pen_layers=int(ctx["wasm"].get("pen", 0)),
        est_cut_min=float(bom["total_est_min"]),
        est_cost_usd=float(bom["total_material_cost_usd"]),
        qa_score=qa["score"],
        qa_overall=qa["overall"],
        swatches=swatches_out,
        placements=ctx["placements"],
        has_pinholes=bool(ctx.get("pin_centers_mm") or ctx.get("pin_centers")),
        text_style=ctx.get("text_style"),
        **pkg_kw,
    )
    return "Bundle.packaged"


STUDIO_BUS = SyncBus([
    SyncRule("attach_image", "Studio.generate_requested", _always, _on_attach_image),
    SyncRule("guard_source_frequency", "PromptBrief.image_attached", _always, _on_guard_source_frequency),
    SyncRule("adapt_scene", "QualityGate.source_verified", _should_adapt_scene, _on_adapt_scene),
    SyncRule("skip_adapt_scene", "QualityGate.source_verified", lambda c: not _should_adapt_scene(c), _on_skip_adapt_scene),
    SyncRule("decompose_layers", "SceneAdapter.adapted", _always, _on_decompose),
    SyncRule("parse_edit", "Studio.edit_requested", _always, _on_parse_edit),
    SyncRule("prepare_edit_stack", "PromptBrief.edit_parsed", _always, _on_prepare_edit_stack),
    SyncRule("prepare_layers_resume", "Studio.resume_layers_requested", _always, _on_prepare_layers_resume),
    SyncRule("harden_stack", "LayerStack.ready", _always, _on_harden_stack),
    SyncRule("weld_banner", "PeelIntegrity.hardened", _needs_diecut_banner, _on_weld_banner),
    SyncRule("skip_banner", "PeelIntegrity.hardened", _is_plain_diecut, _on_skip_banner),
    SyncRule("finish_diecut_halo", "DiecutBanner.ready", _always, _on_finish_diecut_halo),
    SyncRule("weld_eyelet", "DiecutHalo.ready", _needs_eyelet, _on_weld_eyelet),
    SyncRule("skip_eyelet", "DiecutHalo.ready", lambda c: not _needs_eyelet(c), _on_skip_eyelet),
    SyncRule("carve_interior_relief", "PeelIntegrity.hardened", _needs_interior_relief, _on_carve_interior_relief),
    SyncRule("skip_interior_relief", "PeelIntegrity.hardened", lambda c: _supports_frame(c) and not _needs_interior_relief(c), _on_skip_interior_relief),
    SyncRule("weld_banner", "InteriorRelief.ready", _needs_shadowbox_banner, _on_weld_shadowbox_banner),
    SyncRule("skip_banner", "InteriorRelief.ready", lambda c: not _needs_shadowbox_banner(c), _on_skip_shadowbox_banner),
    SyncRule("apply_frame", "FramedBanner.ready", _has_frame, _on_apply_frame),
    SyncRule("apply_pinholes", "FramedBanner.ready", _needs_pinholes_only, _on_apply_pinholes),
    SyncRule("carve_filigree", "MatFrame.applied", _needs_filigree, _on_carve_filigree),
    SyncRule("skip_filigree", "MatFrame.applied", lambda c: not _needs_filigree(c), _on_skip_filigree),
    SyncRule("recolor_pack", "LayerStack.shaped", _needs_recolor, _on_recolor),
    SyncRule("skip_recolor", "LayerStack.shaped", lambda c: not _needs_recolor(c), _on_skip_recolor),
    SyncRule("plan_foam", "LayerStack.finalized", _always, _on_plan_foam),
    SyncRule("compile_svg", "AssemblyGuide.planned", _always, _on_compile_svg),
    SyncRule("certify_qa", "CricutExporter.compiled", _always, _on_certify),
    SyncRule("remediate_cut_time", "QualityGate.certified", _needs_cut_time_remediation, _on_remediate_cut_time),
    SyncRule("patch_fractures", "QualityGate.certified", _needs_svg_patch, _on_patch_fractures),
    SyncRule("enforce_certification", "QualityGate.certified", _ready_to_package, _on_enforce_certification),
    SyncRule("render_previews", "QualityGate.passed", _always, _on_render_previews),
    SyncRule("package_zip", "AssemblyGuide.rendered", _always, _on_package_zip),
])
