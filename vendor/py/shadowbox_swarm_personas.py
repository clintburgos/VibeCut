"""Sliding-scale (1..4) LLM swarm personas, Gemini REST client, contact-sheet renderer, and hybrid plane mutations."""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import httpx
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Polygon
from shapely.ops import unary_union

from contracts import (
    JOY_XTRA_FINE_PEN_WIDTH_PT,
    MAX_LAYERS,
    MIN_LAYERS,
    PLACEMENT_GUIDE_HEX,
    RAMP_INTRA_MIN_DE,
    CraftSpec,
    frame_layer_overhead,
    prompt_requests_pen_accents,
    snap_to_joy_xtra_pen_hex,
    total_layer_overhead,
)
from .hybrid_plane_csg import (
    architectural_elements,
    build_plane_artifact,
    condition_organic_silhouette_16ppm,
    rasterize_svg_d_to_mask,
    shapely_geom_to_cubic_d_pt,
    typography_plaque,
)
from .layered_text_welder_v2 import extract_placement_guide_polylines
from .object_native_amodal import remap_layer_metadata_and_assemblies, resolve_support_layer_indices
from .r19_core import hershey_text_to_polylines
from .semantic_adaptation_director import _extract_json_object, _validate_api_key
from .semantic_plane_realizer import _hex_to_lab, realize_semantic_layers


_GEMINI_CAPABILITIES_CACHE: Dict[str, Dict[str, Any]] = {}

PREFERRED_TEXT_VISION_MODELS: Tuple[str, ...] = (
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-4-helium",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.1-pro-preview",
    "gemini-flash-latest",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
)
PREFERRED_FAST_VISION_MODELS: Tuple[str, ...] = (
    "gemini-4-helium",
    "gemini-4-hydrogen",
    "gemini-4-carbon",
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-flash-latest",
    "gemini-2.5-flash",
)
PREFERRED_IMAGE_MODELS: Tuple[str, ...] = (
    "gemini-nano-banana-3",
    "gemini-3.1-flash-image",
    "gemini-3-pro-image",
    "gemini-2.5-flash-image",
)

SWARM_TOOL_NAMES: Tuple[str, ...] = (
    "plan_hybrid_storyboard",
    "update_plane_csg_or_silhouette",
    "punch_backed_window",
    "promote_to_flat_glue_applique",
    "move_detail_to_joy_pen",
    "reinforce_hidden_foam_pad",
    "adjust_layer_count",
    "re_stage_adaptation",
)
_LED_BLOCKED_TOOLS = frozenset({
    "promote_to_flat_glue_applique",
    "punch_backed_window",
    "update_plane_csg_or_silhouette",
})


def active_personas_for_scale(swarm_personas: int) -> List[str]:
    """Return ordered persona names for the UI sliding scale (1..4)."""
    n = max(1, min(4, int(swarm_personas or 3)))
    names = ["director"]
    if n >= 2:
        names.append("spirit_critic")
    if n >= 3:
        names.append("craft_architect")
    if n >= 4:
        names.append("cricut_specialist")
    return names


# ---------------------------------------------------------------------------
# Pure httpx Gemini REST Client + Memoized /v1beta/models Capability Detection
# ---------------------------------------------------------------------------

def detect_gemini_capabilities(
    api_key: Optional[str],
    transport: Optional[Any] = None,
) -> Dict[str, Any]:
    """Query and memoize /v1beta/models to select best text/vision/image models and inspect Gemini Omni/Live."""
    clean_key = (api_key or "").strip()
    if not clean_key and transport is None:
        return {
            "online": False,
            "text_vision_model": None,
            "fast_critic_model": None,
            "image_model": None,
            "omni_live_models": [],
            "omni_note": "offline_deterministic_fallback",
        }
    if clean_key and transport is None:
        _validate_api_key(clean_key)

    cache_key = hashlib.sha256(clean_key.encode("utf-8")).hexdigest()[:16] if clean_key else "mock_transport"
    if transport is None and cache_key in _GEMINI_CAPABILITIES_CACHE:
        return dict(_GEMINI_CAPABILITIES_CACHE[cache_key])

    url = "https://generativelanguage.googleapis.com/v1beta/models"
    params = {"key": clean_key or "test-key"}
    caps: Dict[str, Any] = {
        "online": False,
        "text_vision_model": PREFERRED_TEXT_VISION_MODELS[0],
        "fast_critic_model": PREFERRED_FAST_VISION_MODELS[0],
        "image_model": None,
        "omni_live_models": [],
        "omni_note": "unverified",
    }
    try:
        with httpx.Client(timeout=15.0, transport=transport) as client:
            resp = client.get(url, params=params)
            if resp.status_code == 200:
                data = resp.json()
                models = data.get("models") or []
                gen_models: List[str] = []
                img_models: List[str] = []
                omni_models: List[str] = []
                for m in models:
                    name = str(m.get("name", "")).removeprefix("models/")
                    methods = set(m.get("supportedGenerationMethods") or [])
                    if "bidiGenerateContent" in methods or "live" in name.lower() or "omni" in name.lower():
                        omni_models.append(name)
                    if "generateContent" in methods:
                        nl = name.lower()
                        if "image" in nl or "imagen" in nl or "banana" in nl:
                            img_models.append(name)
                        elif "tts" in nl or "transcribe" in nl or "argon" in nl:
                            continue
                        else:
                            gen_models.append(name)
                preferred_tv = next(
                    (cand for cand in PREFERRED_TEXT_VISION_MODELS if cand in gen_models),
                    gen_models[0] if gen_models else PREFERRED_TEXT_VISION_MODELS[0],
                )
                preferred_fast = next(
                    (cand for cand in PREFERRED_FAST_VISION_MODELS if cand in gen_models),
                    preferred_tv,
                )
                preferred_img = next(
                    (cand for cand in PREFERRED_IMAGE_MODELS if cand in img_models),
                    img_models[0] if img_models else None,
                )
                has_omni = any("omni" in n.lower() for n in omni_models)
                caps = {
                    "online": True,
                    "text_vision_model": preferred_tv,
                    "fast_critic_model": preferred_fast,
                    "image_model": preferred_img,
                    "omni_live_models": omni_models,
                    "omni_note": (
                        "interactions_api_v1beta_only_not_generateContent"
                        if has_omni
                        else (
                            "bidiGenerateContent_realtime_stream_only"
                            if omni_models
                            else "not_present_in_v1beta_rest_catalog"
                        )
                    ),
                }
    except Exception as exc:
        caps["omni_note"] = f"probe_failed:{type(exc).__name__}"

    if transport is None:
        _GEMINI_CAPABILITIES_CACHE[cache_key] = dict(caps)
    return caps


def _encode_png_or_rgb_b64(img_path: Optional[Path] = None, img_rgb: Optional[np.ndarray] = None, max_dim: int = 768) -> Optional[str]:
    """Encode an image path or RGB array to compact base64 JPEG for Gemini VLM inspection."""
    try:
        if img_rgb is not None and isinstance(img_rgb, np.ndarray) and img_rgb.ndim == 3:
            im = Image.fromarray(np.asarray(img_rgb[:, :, :3], dtype=np.uint8), mode="RGB")
        elif img_path is not None and Path(img_path).is_file():
            im = Image.open(img_path).convert("RGB")
        else:
            return None
        with im:
            w, h = im.size
            longest = max(w, h)
            if longest > max_dim and longest > 0:
                scale = float(max_dim) / float(longest)
                im = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=84)
            return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


def _call_gemini_json(
    api_key: Optional[str],
    model: str,
    prompt_text: str,
    images_b64: Sequence[str] = (),
    system_instruction: str = "",
    transport: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """Call Gemini REST generateContent and parse JSON output cleanly."""
    clean_key = (api_key or "").strip()
    if not clean_key and transport is None:
        return None
    parts: List[Dict[str, Any]] = [{"text": prompt_text}]
    for b64 in images_b64:
        if b64:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})
    payload: Dict[str, Any] = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": 0.25,
            "responseMimeType": "application/json",
        },
    }
    if system_instruction:
        payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

    candidates = (
        [model]
        if transport is not None
        else [model] + [m for m in PREFERRED_TEXT_VISION_MODELS if m != model]
    )
    cache_key = hashlib.sha256(clean_key.encode("utf-8")).hexdigest()[:16] if clean_key else ""
    try:
        with httpx.Client(timeout=60.0, transport=transport) as client:
            for cand_model in candidates:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{cand_model}:generateContent"
                req_payload = payload
                if cand_model.startswith("gemini-4-"):
                    req_payload = {
                        **payload,
                        "generationConfig": {
                            **payload["generationConfig"],
                            "thinkingConfig": {"thinkingBudget": 1024},
                        },
                    }
                resp = client.post(url, params={"key": clean_key or "test-key"}, json=req_payload)
                if resp.status_code == 200:
                    if transport is None and cache_key and cand_model != model:
                        cached = _GEMINI_CAPABILITIES_CACHE.get(cache_key)
                        if isinstance(cached, dict):
                            cached["text_vision_model"] = cand_model
                    data = resp.json()
                    cands = data.get("candidates") or []
                    if not cands:
                        return None
                    text_out = ""
                    for part in (cands[0].get("content") or {}).get("parts") or []:
                        if isinstance(part, dict) and "text" in part and not part.get("thought"):
                            text_out += str(part["text"])
                    return _extract_json_object(text_out)
                if resp.status_code in (400, 404):
                    continue
                return None
        return None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Layer Contact Sheet Renderer (for VLM Critique & UI Inspection)
# ---------------------------------------------------------------------------

def _rgb_cie_lightness(rgb: Tuple[int, int, int]) -> float:
    """Compute exact CIE L* (0..100) lightness for an (R, G, B) 0..255 tuple."""
    def _lin(u: float) -> float:
        c = u / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    y = 0.2126 * _lin(rgb[0]) + 0.7152 * _lin(rgb[1]) + 0.0722 * _lin(rgb[2])
    return (116.0 * (y ** (1.0 / 3.0)) - 16.0) if y > 0.008856 else (903.3 * y)


def render_layer_contact_sheet(
    masks: Sequence[np.ndarray],
    colors: Sequence[str],
    bondings: Sequence[str],
    out_path: Path,
    layer_names: Optional[Sequence[str]] = None,
    pen_draw_paths: Optional[Sequence[Dict[str, Any]]] = None,
    multipiece_indices: Optional[Sequence[int]] = None,
) -> Path:
    """Render a multi-tile per-layer cardstock contact sheet PNG atomically."""
    n = len(masks)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if n == 0:
        blank = Image.new("RGB", (320, 240), (246, 243, 236))
        tmp = out_p.with_suffix(".tmp.png")
        blank.save(tmp, format="PNG")
        tmp.replace(out_p)
        return out_p

    cols = min(4, max(1, n))
    rows = int(math.ceil(n / float(cols)))
    tile_w, tile_h = 220, 260
    pad = 14
    sheet_w = cols * tile_w + (cols + 1) * pad
    sheet_h = rows * tile_h + (rows + 1) * pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (242, 238, 230))
    draw = ImageDraw.Draw(sheet)
    mp_set = {int(i) for i in (multipiece_indices or ())}

    # Pre-index pen strokes by host layer
    pens_by_layer: Dict[int, List[Dict[str, Any]]] = {}
    for p in (pen_draw_paths or ()):
        hi = p.get("host_layer_idx")
        if hi is not None:
            pens_by_layer.setdefault(int(hi), []).append(p)

    H0, W0 = masks[0].shape[:2]
    inner_w, inner_h = tile_w - 16, tile_h - 48
    scale = min(inner_w / max(1.0, float(W0)), inner_h / max(1.0, float(H0)))
    rw = max(1, int(round(W0 * scale)))
    rh = max(1, int(round(H0 * scale)))

    for idx, m in enumerate(masks):
        r = idx // cols
        c = idx % cols
        tx0 = pad + c * (tile_w + pad)
        ty0 = pad + r * (tile_h + pad)
        draw.rectangle([tx0, ty0, tx0 + tile_w, ty0 + tile_h], fill=(252, 250, 246), outline=(210, 204, 194), width=1)

        hx = str(colors[idx] if idx < len(colors) else "#D8CFC0").lstrip("#")
        rgb = (
            (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))
            if len(hx) == 6
            else (216, 207, 192)
        )
        m_res = cv2.resize((m > 0).astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
        backdrop_rgb = (42, 46, 54) if _rgb_cie_lightness(rgb) > 85.0 else (235, 232, 224)
        tile_arr = np.full((rh, rw, 3), backdrop_rgb, dtype=np.uint8)
        tile_arr[m_res] = rgb
        ox = tx0 + (tile_w - rw) // 2
        oy = ty0 + 8 + (inner_h - rh) // 2
        sheet.paste(Image.fromarray(tile_arr, mode="RGB"), (ox, oy))

        # Overlay Joy Pen paths if present
        for pen in pens_by_layer.get(idx, ()):
            p_hx = str(pen.get("color", "#000101")).lstrip("#")
            p_rgb = (
                (int(p_hx[0:2], 16), int(p_hx[2:4], 16), int(p_hx[4:6], 16))
                if len(p_hx) == 6
                else (0, 1, 1)
            )
            for poly in (pen.get("polylines_px") or ()):
                if len(poly) >= 2:
                    pts = [(ox + float(px) * scale, oy + float(py) * scale) for px, py in poly]
                    draw.line(pts, fill=p_rgb, width=2)

        b_lbl = str(bondings[idx] if idx < len(bondings) else "FOAM")
        short_b = {"BASE_SHEET": "BASE", "FOAM_TAPE": "FOAM", "FLAT_GLUE": "GLUE"}.get(b_lbl, b_lbl[:6])
        mp_tag = " MP" if idx in mp_set else ""
        lname = str(layer_names[idx])[:18] if (layer_names and idx < len(layer_names)) else f"L{idx:02d}"
        draw.text((tx0 + 8, ty0 + tile_h - 32), f"{lname}", fill=(40, 38, 35))
        draw.text((tx0 + 8, ty0 + tile_h - 17), f"#{hx.upper()} [{short_b}{mp_tag}]", fill=(95, 90, 82))

    tmp = out_p.with_suffix(".tmp.png")
    sheet.save(tmp, format="PNG")
    tmp.replace(out_p)
    return out_p


# ---------------------------------------------------------------------------
# Hybrid Plane Realizer (CSG + 16-ppm Organic Silhouettes + Vector Plaque)
# ---------------------------------------------------------------------------

def _prompt_tokens(spec: CraftSpec) -> str:
    return f"{spec.prompt} {spec.adaptation_notes} {spec.custom_text or ''}".lower()


def _extract_hybrid_hero_boxes_full(
    plan: Dict[str, Any],
    sem: Dict[str, Any],
    full_h: int,
    full_w: int,
    pad_px: int,
) -> Tuple[List[Tuple[int, int, int, int]], set[str]]:
    """Extract declared non-backdrop focal hero boxes (in full padded coords) and their target swatch hexes."""
    in_h = max(1, int(full_h) - 2 * int(pad_px))
    in_w = max(1, int(full_w) - 2 * int(pad_px))
    in_area = float(max(1, in_h * in_w))
    z_hex_by_idx: Dict[int, str] = {}
    z_planes = list(plan.get("z_planes") or [])
    if not z_planes and isinstance(plan.get("raw_plan"), dict):
        z_planes = list(plan["raw_plan"].get("z_planes") or [])
    for idx, zp in enumerate(z_planes):
        if isinstance(zp, dict) and zp.get("swatch_hex"):
            z_hex_by_idx[int(zp.get("z_idx", idx))] = str(zp["swatch_hex"]).strip().upper()

    boxes: List[Tuple[int, int, int, int]] = []
    seen: set[Tuple[int, int, int, int]] = set()
    hero_hexes: set[str] = set()

    sources: List[Sequence[Any]] = []
    if isinstance(plan.get("focal_heroes"), list) and plan["focal_heroes"]:
        sources.append(plan["focal_heroes"])
    raw_in = plan.get("raw_plan")
    if isinstance(raw_in, dict) and isinstance(raw_in.get("focal_heroes"), list) and raw_in["focal_heroes"]:
        sources.append(raw_in["focal_heroes"])
    peel_res = sem.get("peeler_result")
    if isinstance(peel_res, dict) and isinstance(peel_res.get("focal_heroes"), list) and peel_res["focal_heroes"]:
        sources.append(peel_res["focal_heroes"])

    for seq in sources:
        for hr in seq:
            if not isinstance(hr, dict) or bool(hr.get("is_backdrop", False)):
                continue
            tz = hr.get("target_z_idx")
            if isinstance(tz, int) and tz in z_hex_by_idx:
                hero_hexes.add(z_hex_by_idx[tz])
            bb1000 = hr.get("bbox_1000")
            if isinstance(bb1000, (list, tuple)) and len(bb1000) == 4:
                try:
                    y0, x0, y1, x1 = [float(v) for v in bb1000]
                except (TypeError, ValueError):
                    continue
                if y1 < y0:
                    y0, y1 = y1, y0
                if x1 < x0:
                    x0, x1 = x1, x0
                fy0 = max(0, min(full_h - 1, pad_px + int(round(y0 * float(in_h) / 1000.0))))
                fx0 = max(0, min(full_w - 1, pad_px + int(round(x0 * float(in_w) / 1000.0))))
                fy1 = max(fy0 + 1, min(full_h, pad_px + int(round(y1 * float(in_h) / 1000.0))))
                fx1 = max(fx0 + 1, min(full_w, pad_px + int(round(x1 * float(in_w) / 1000.0))))
                if (fy1 - fy0) >= 4 and (fx1 - fx0) >= 4 and float((fy1 - fy0) * (fx1 - fx0)) / in_area < 0.60:
                    k = (fy0, fx0, fy1, fx1)
                    if k not in seen:
                        seen.add(k)
                        boxes.append(k)
        if boxes:
            break
    return boxes, hero_hexes


def synthesize_hybrid_interior_planes(
    img_rgb: np.ndarray,
    adapted_rgb: Optional[np.ndarray],
    adaptation_plan: Optional[Dict[str, Any]],
    spec: CraftSpec,
    target_w_mm: float,
    target_h_mm: float,
    ppm: float = 5.0,
    peeler_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Synthesize hybrid interior planes combining 16-ppm SDF organic silhouettes with analytical mm CSG."""
    src = adapted_rgb if (isinstance(adapted_rgb, np.ndarray) and adapted_rgb.ndim == 3) else img_rgb
    plan = dict(adaptation_plan or {})
    overhead = total_layer_overhead(spec.mode, spec.frame_shape, spec.custom_text)
    frame_only_overhead = frame_layer_overhead(spec.mode, spec.frame_shape, None)
    banner_already_reserved = max(0, int(overhead) - int(frame_only_overhead))
    target_interior = max(4, min(16, int(spec.max_layers) - int(overhead)))

    # Base semantic realization provides clean depth-ordered organic/scenic silhouettes
    is_framed_mode = spec.mode in ("shadowbox_framed", "photo_shadowbox", "led_lightbox")
    is_diecut_mode = spec.mode in ("diecut_ornament", "diecut_cake_topper")
    eff_allow_mp = (
        bool(spec.allow_multipiece_applique)
        if is_diecut_mode
        else bool(spec.allow_multipiece_applique or spec.medium_autonomy)
    )
    eff_pen = bool(spec.enable_pen_accents or prompt_requests_pen_accents(spec.prompt, spec.adaptation_notes))
    sem_ppm = float(ppm)
    sem = realize_semantic_layers(
        src,
        plan,
        w_mm=target_w_mm,
        h_mm=target_h_mm,
        ppm=sem_ppm,
        mode=spec.mode,
        allow_multipiece_applique=eff_allow_mp,
        enable_pen_accents=eff_pen,
        peeler_result=peeler_result,
        style_profile=str(plan.get("style_profile") or getattr(spec, "style_profile", "classic") or "classic"),
    )
    raw_masks = list(sem.get("masks") or [])
    raw_colors = list(sem.get("colors") or [])
    raw_bondings = list(sem.get("bondings") or [])
    raw_pens = []
    px_scale = float(ppm) / max(sem_ppm, 1e-6)
    for pp_raw in (sem.get("pen_draw_paths") or []):
        pc_raw = dict(pp_raw)
        if abs(px_scale - 1.0) > 1e-4 and pc_raw.get("polylines_px") is not None:
            pc_raw["polylines_px"] = [
                [(float(px) * px_scale, float(py) * px_scale) for px, py in poly]
                for poly in pc_raw["polylines_px"]
            ]
        raw_pens.append(pc_raw)
    raw_mp_layers = list(sem.get("multipiece_layers") or [])
    raw_pad_px = int(sem.get("pad_px", 0))
    mp_indices = sorted({
        int(m["layer_idx"])
        for m in raw_mp_layers
        if isinstance(m, dict) and m.get("layer_idx") is not None and int(m.get("piece_count", 0)) > 1
    })

    # Extract declared focal hero boxes and build primary_hero_idxs + hero_protected_idxs so hero layers are NEVER dropped!
    hero_boxes_hyb: List[Tuple[int, int, int, int]] = []
    hero_target_hexes: set[str] = set()
    hero_zone_full = np.zeros_like(raw_masks[0], dtype=bool) if raw_masks else np.zeros((1, 1), dtype=bool)
    amodal_raw_prot = {int(i) for i in (sem.get("amodal_protected_indices") or ()) if 0 < int(i) < len(raw_masks)}
    hero_protected_idxs: set[int] = set(amodal_raw_prot)
    primary_hero_idxs: set[int] = set(amodal_raw_prot)
    if raw_masks:
        fh_m, fw_m = raw_masks[0].shape[:2]
        hero_boxes_hyb, hero_target_hexes = _extract_hybrid_hero_boxes_full(plan, sem, fh_m, fw_m, raw_pad_px)
        for ry0, rx0, ry1, rx1 in hero_boxes_hyb:
            hero_zone_full[ry0:ry1, rx0:rx1] = True
        for m_ent in raw_mp_layers:
            if isinstance(m_ent, dict) and m_ent.get("layer_idx") is not None and bool(m_ent.get("contains_declared_hero", False)):
                li_h = int(m_ent["layer_idx"])
                hero_protected_idxs.add(li_h)
                primary_hero_idxs.add(li_h)
        p2_hyb = max(float(sem_ppm) * float(sem_ppm), 1e-6)
        for idx_h in range(1, len(raw_masks)):
            hx_i = str(raw_colors[idx_h]).strip().upper() if idx_h < len(raw_colors) else ""
            if hx_i and hx_i in hero_target_hexes:
                hero_protected_idxs.add(idx_h)
                primary_hero_idxs.add(idx_h)
                continue
            if hero_boxes_hyb:
                mk_h = raw_masks[idx_h] > 0
                for ry0, rx0, ry1, rx1 in hero_boxes_hyb:
                    ov_px = int(mk_h[ry0:ry1, rx0:rx1].sum())
                    b_area = max(1, (ry1 - ry0) * (rx1 - rx0))
                    if ov_px >= max(25, int(round(0.15 * float(b_area)))) or (float(ov_px) / p2_hyb) >= 100.0:
                        hero_protected_idxs.add(idx_h)
                        break

    # Upgrade interior layers to 16-ppm SDF cubic Bezier planes
    planes: List[Dict[str, Any]] = []
    # Reserve slot(s) ONLY for explicit programmatic typography plaque (custom_text); NEVER inject unplanned
    # generic CSG hanging baubles or stars on top of semantic adaptation_plan z_planes (drops focal accents like Marigold).
    clean_custom_txt = (spec.custom_text or "").strip()
    add_plaque = (
        spec.mode in ("shadowbox_framed", "photo_shadowbox")
        and bool(clean_custom_txt)
        and target_interior >= 5
    )
    plaque_slots = (1 if len(clean_custom_txt) > 10 else 2) if add_plaque else 0

    reserved_csg = max(0, plaque_slots - banner_already_reserved)
    keep_sem = max(3, min(len(raw_masks), target_interior - min(reserved_csg, max(0, target_interior - 3))))

    # Preserve frontmost structural foreground layer, hero-protected layers, AND unique-swatch planned planes when over budget:
    # NEVER drop a hero_protected_idx before non-hero layers!
    mp_set_raw = set(mp_indices)
    all_applique_raw = (
        mp_set_raw
        | {
            int(m["layer_idx"])
            for m in raw_mp_layers
            if isinstance(m, dict) and m.get("layer_idx") is not None
        }
        | {i for i, b in enumerate(raw_bondings) if str(b).upper() == "FLAT_GLUE" and i > 0}
    )
    selected_idxs = list(range(len(raw_masks)))
    if len(selected_idxs) > keep_sem:
        # Compute visible pixel area of each layer to drop least-significant non-hero layers first
        occ_sel = np.zeros_like(raw_masks[0], dtype=bool)
        vis_px_by_i: Dict[int, int] = {}
        for idx_r in range(len(raw_masks) - 1, -1, -1):
            mk_r = raw_masks[idx_r] > 0
            vis_px_by_i[idx_r] = int((mk_r & (~occ_sel)).sum())
            occ_sel |= mk_r
        # Never drop index 0 (base) or the highest structural (non-applique) layer
        top_struct_idx = max(
            (i for i in selected_idxs if i not in all_applique_raw),
            default=len(raw_masks) - 1,
        )
        while len(selected_idxs) > keep_sem:
            color_counts: Dict[str, int] = {}
            for i_cc in selected_idxs:
                hx_cc = str(raw_colors[i_cc]).upper() if i_cc < len(raw_colors) else ""
                color_counts[hx_cc] = color_counts.get(hx_cc, 0) + 1
            unique_color_idxs = {
                i for i in selected_idxs
                if i != 0 and color_counts.get(str(raw_colors[i]).upper() if i < len(raw_colors) else "", 0) == 1
            }
            canvas_px_sel = max(1, int(raw_masks[0].size))
            minor_dup_lim_px = int(round(0.08 * float(canvas_px_sel)))
            dup_app_cands = [
                i for i in selected_idxs
                if i in all_applique_raw
                and i != 0
                and color_counts.get(str(raw_colors[i]).upper(), 0) > 1
                and vis_px_by_i.get(i, 0) <= minor_dup_lim_px
            ]
            any_dup_cands = [
                i for i in selected_idxs
                if i not in (0, top_struct_idx)
                and color_counts.get(str(raw_colors[i]).upper(), 0) > 1
                and vis_px_by_i.get(i, 0) <= minor_dup_lim_px
            ]
            app_cands = [i for i in selected_idxs if i in all_applique_raw and i != 0]
            mid_cands = [i for i in selected_idxs if i not in (0, top_struct_idx)]

            # Strictly prefer dropping duplicate splits and non-hero layers BEFORE dropping ANY unique planned swatch!
            # Dropping a duplicate split of an existing swatch preserves every distinct hero accent swatch (e.g. Warm Ivory #F6F1E3).
            tot_px_by_i = {i_t: int((raw_masks[i_t] > 0).sum()) for i_t in selected_idxs}
            non_hero_pools = [
                [i for i in dup_app_cands if i not in hero_protected_idxs],
                [i for i in any_dup_cands if i not in hero_protected_idxs],
                [i for i in app_cands if i not in hero_protected_idxs and i not in unique_color_idxs],
                [i for i in mid_cands if i not in hero_protected_idxs and i not in unique_color_idxs],
                [i for i in dup_app_cands if i not in primary_hero_idxs],
                dup_app_cands,
                [i for i in any_dup_cands if i not in primary_hero_idxs],
                any_dup_cands,
                [i for i in app_cands if i not in hero_protected_idxs],
                [i for i in mid_cands if i not in hero_protected_idxs],
                [i for i in app_cands if i not in primary_hero_idxs],
                [i for i in mid_cands if i not in primary_hero_idxs],
                app_cands,
                mid_cands,
            ]
            chosen_pool = next((pool for pool in non_hero_pools if pool), [])
            if not chosen_pool:
                break
            # Rank primary hero backings by total area (so covered hero base silhouettes aren't penalized by accents on top!)
            if all(i in hero_protected_idxs for i in chosen_pool):
                drop_i = min(chosen_pool, key=lambda i: (tot_px_by_i.get(i, 0), vis_px_by_i.get(i, 0), i))
            else:
                drop_i = min(chosen_pool, key=lambda i: (vis_px_by_i.get(i, 0), tot_px_by_i.get(i, 0), i))
            selected_idxs.remove(drop_i)

    plane_roles_hyb = list((sem.get("adaptation_metrics") or {}).get("plane_roles") or [])
    eff_style_hyb = str(
        sem.get("style_profile") or (plan or {}).get("style_profile") or getattr(spec, "style_profile", "classic") or "classic"
    ).strip().lower()
    zp_list_hyb = list((plan or {}).get("z_planes") or [])
    sem_meta_hyb = list(sem.get("layer_metadata") or [])
    sem_sub_hyb = list(sem.get("sub_stack_bondings") or []) if sem.get("sub_stack_bondings") is not None else []
    sem_rings_hyb = list(sem.get("vector_rings_mm") or [])
    raw_meta_by_old: Dict[int, Dict[str, Any]] = {}
    spec_finishes_hyb = {
        str(hx).strip().upper(): str(fn).strip().lower()
        for hx, fn in (getattr(spec, "palette_finishes", None) or {}).items()
    }
    for old_idx_m in range(len(raw_masks)):
        role_m = str(plane_roles_hyb[old_idx_m]).strip() if old_idx_m < len(plane_roles_hyb) else ""
        col_m = str(raw_colors[old_idx_m]).strip().upper() if old_idx_m < len(raw_colors) else ""
        matched_zp = None
        for zp in zp_list_hyb:
            if not isinstance(zp, dict):
                continue
            if role_m and str(zp.get("role") or "").strip() == role_m:
                matched_zp = zp
                break
        if matched_zp is None:
            for zp in zp_list_hyb:
                if isinstance(zp, dict) and str(zp.get("swatch_hex") or "").strip().upper() == col_m:
                    matched_zp = zp
                    break
        row_meta: Dict[str, Any] = {}
        if old_idx_m < len(sem_meta_hyb) and isinstance(sem_meta_hyb[old_idx_m], dict):
            row_meta.update({k: v for k, v in sem_meta_hyb[old_idx_m].items() if v is not None})
        if old_idx_m < len(sem_sub_hyb) and sem_sub_hyb[old_idx_m] and not row_meta.get("sub_stack_bonding"):
            row_meta["sub_stack_bonding"] = str(sem_sub_hyb[old_idx_m])
        if isinstance(matched_zp, dict):
            for mk in (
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
            ):
                if mk not in row_meta and matched_zp.get(mk) is not None:
                    row_meta[mk] = matched_zp[mk]
        if col_m in spec_finishes_hyb:
            row_meta["paper_finish"] = spec_finishes_hyb[col_m]
            if spec_finishes_hyb[col_m] == "glitter":
                row_meta["layer_thickness_mm"] = 0.34
        raw_meta_by_old[old_idx_m] = row_meta
    _crisp_role_re = re.compile(
        r"(snowflake|bauble|ornament|candle|pine|holly|bow|nutcracker|cardinal|peacock|balloon|wreath|starburst|filigree"
        r"|castle|turret|keep|rampart|gateway|spire|crenellation|cloud|star|starry|camper|van|vehicle|surfboard|wave|palm|cactus|sun"
        r"|stocking|fireplace|hearth|garland|bird|branch|ribbon|medallion|gift|present|face"
        r"|stag|deer|elk|reindeer|buck|moose|antler|cabin|cottage|chalet|cathedral|chapel|rose_window|tracery|lantern|arch|gothic|mandala)",
        re.IGNORECASE,
    )
    old_to_new_hyb: Dict[int, int] = {}
    new_mp_indices: List[int] = []
    out_layer_metadata: List[Dict[str, Any]] = []
    for new_i, old_i in enumerate(selected_idxs):
        old_to_new_hyb[old_i] = new_i
        m = raw_masks[old_i]
        col = raw_colors[old_i] if old_i < len(raw_colors) else "#3B4A54"
        bond = raw_bondings[old_i] if old_i < len(raw_bondings) else ("BASE_SHEET" if new_i == 0 else "FOAM_TAPE")
        meta_old = dict(raw_meta_by_old.get(old_i) or {})
        tex_op_i = meta_old.get("texture_op") if eff_style_hyb == "contour_relief" else None
        fin_i = meta_old.get("paper_finish") or "matte"
        rings_i = list(sem_rings_hyb[old_i]) if old_i < len(sem_rings_hyb) and sem_rings_hyb[old_i] else None
        m_b = m > 0
        role_i = str(plane_roles_hyb[old_i]) if old_i < len(plane_roles_hyb) else ""
        if _crisp_role_re.search(role_i) and m_b.any():
            crisp_mask_i: Optional[np.ndarray] = m_b
        elif hero_zone_full.shape == m_b.shape and (hero_zone_full & m_b).any():
            crisp_mask_i = (hero_zone_full & m_b)
        else:
            crisp_mask_i = None
        if new_i == 0 and (not is_framed_mode) and m_b.any():
            # Match base die-cut outer SDF sharpness to L01 so L00 never peeks asymmetrically past rounded cloud edges
            next_role = str(plane_roles_hyb[selected_idxs[1]]) if len(selected_idxs) > 1 and selected_idxs[1] < len(plane_roles_hyb) else ""
            if _crisp_role_re.search(role_i) or _crisp_role_re.search(next_role) or (hero_zone_full.shape == m_b.shape and hero_zone_full.any()):
                crisp_mask_i = m_b

        if new_i == 0:
            if is_framed_mode:
                # Base sheet is a crisp analytical rectangle for framed/LED shadowboxes
                canvas_poly = Polygon([(0.0, 0.0), (target_w_mm, 0.0), (target_w_mm, target_h_mm), (0.0, target_h_mm)])
                pl = build_plane_artifact("L00_Base_Sheet", canvas_poly, col, target_w_mm, target_h_mm, ppm=ppm, bonding="BASE_SHEET")
            else:
                # Preserve the organic die-cut outer silhouette on diecut_ornament / diecut_cake_topper
                pl = condition_organic_silhouette_16ppm(
                    m,
                    w_mm=target_w_mm,
                    h_mm=target_h_mm,
                    src_ppm=ppm,
                    target_ppm=16.0,
                    min_neck_mm=0.80,
                    anchor_to_bottom_or_frame=False,
                    allow_applique_islands=False,
                    fill_hex=col,
                    name="L00_Base_Silhouette",
                    crisp_hero_mask=crisp_mask_i,
                )
                if not np.any(pl["mask"] > 0) and np.any(m > 0):
                    pl["mask"] = (m > 0).copy()
                pl["bonding"] = "BASE_SHEET"
        else:
            is_mp = old_i in mp_set_raw
            touches_any_edge = bool(m_b[0, :].any() or m_b[-1, :].any() or m_b[:, 0].any() or m_b[:, -1].any())
            is_centered_piece = (not is_mp) and (not touches_any_edge)
            hyb_neck_mm = (
                1.44
                if str(fin_i).strip().lower() == "glitter"
                else (1.22 if (eff_style_hyb == "contour_relief" and not is_mp) else 1.12)
            )
            vis_region_i: Optional[np.ndarray] = None
            if tex_op_i and not is_mp:
                occ_lat_ab = np.zeros_like(m_b, dtype=bool)
                for uj_l in selected_idxs:
                    if uj_l > old_i and uj_l < len(raw_masks):
                        occ_lat_ab |= (raw_masks[uj_l] > 0)
                if occ_lat_ab.any():
                    r_lat_o = max(2, int(round(1.6 * float(ppm))))
                    k_lat_o = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_lat_o + 1, 2 * r_lat_o + 1))
                    occ_lat_ab = cv2.dilate(occ_lat_ab.astype(np.uint8), k_lat_o) > 0
                vis_cand = m_b & (~occ_lat_ab)
                if is_framed_mode:
                    rab_l = max(4, int(round(5.4 * float(ppm))))
                    if vis_cand.shape[0] > 2 * rab_l + 16 and vis_cand.shape[1] > 2 * rab_l + 16:
                        ap_l = np.zeros_like(vis_cand, dtype=bool)
                        ap_l[rab_l : vis_cand.shape[0] - rab_l, rab_l : vis_cand.shape[1] - rab_l] = True
                        vis_cand = vis_cand & ap_l
                if int(vis_cand.sum()) >= max(48, int(round(8.0 * float(ppm) * float(ppm)))):
                    vis_region_i = vis_cand
            pl = condition_organic_silhouette_16ppm(
                m,
                w_mm=target_w_mm,
                h_mm=target_h_mm,
                src_ppm=ppm,
                target_ppm=16.0,
                min_neck_mm=hyb_neck_mm,
                anchor_to_bottom_or_frame=(not is_diecut_mode) and (not is_centered_piece),
                allow_applique_islands=is_mp,
                fill_hex=col,
                name=f"L{new_i:02d}_Hybrid_Organic",
                crisp_hero_mask=crisp_mask_i,
                rings_mm_override=None if tex_op_i else rings_i,
                texture_op=tex_op_i,
                paper_finish=fin_i,
                region_mask=vis_region_i,
                phase_offset=0.95 * float(new_i),
            )
            pl["bonding"] = bond
            if is_mp and float((pl["mask"] > 0).sum()) / max(float(ppm) ** 2, 1e-6) < 28.0:
                # Skip ghost applique mats (< 28 mm^2 total area) that fail Gate #10
                old_to_new_hyb.pop(old_i, None)
                continue
            if is_mp:
                new_mp_indices.append(len(planes))
        old_to_new_hyb[old_i] = len(planes)
        planes.append(pl)
        out_layer_metadata.append(meta_old)

    # Recess purely-hidden cumulative structural backing 0.25 mm inside upper foreground silhouettes (preserving 100% of
    # visible interior apertures via RETR_CCOMP holes!) and open hidden backing by peel-neck radius so lower sheets never
    # peek out as unintended edge halos around upper pine treetops or hero antlers.
    if is_framed_mode and len(planes) >= 3 and raw_masks:
        mp_new_set_pre = set(new_mp_indices)
        new_to_old_pre = {nv: ok for ok, nv in old_to_new_hyb.items()}
        r_keep_px = max(2, int(round(1.45 * float(ppm))))
        k_keep_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_keep_px + 1, 2 * r_keep_px + 1))
        rab_px = max(4, int(round(5.4 * float(ppm))))
        rab_am_px = max(2, int(round(4.6 * float(ppm))))
        occ_geom_above: Optional[Any] = None
        occ_raw_above = np.zeros_like(raw_masks[0], dtype=bool)
        occ_geom_above_all: Optional[Any] = None
        occ_raw_above_all = np.zeros_like(raw_masks[0], dtype=bool)
        for ni_b in range(len(planes) - 1, 0, -1):
            g_cur = planes[ni_b].get("geom_mm")
            oi_b = new_to_old_pre.get(ni_b)
            meta_b = out_layer_metadata[ni_b] if (ni_b < len(out_layer_metadata) and isinstance(out_layer_metadata[ni_b], dict)) else {}
            is_amodal_plateau_b = (
                bool(meta_b.get("amodal_completed"))
                or str(meta_b.get("support_mode") or "") in ("amodal_base", "occluded_subpart")
            )
            eff_occ_geom = occ_geom_above_all if is_amodal_plateau_b else occ_geom_above
            eff_occ_raw = occ_raw_above_all if is_amodal_plateau_b else occ_raw_above
            if (
                ni_b not in mp_new_set_pre
                and eff_occ_geom is not None
                and not getattr(eff_occ_geom, "is_empty", True)
                and isinstance(g_cur, Polygon)
                and not g_cur.is_empty
                and oi_b is not None
                and 0 <= oi_b < len(raw_masks)
            ):
                tex_b = str(meta_b.get("texture_op") or "")
                if tex_b not in ("wave_lattice", "aurora_comb", "arch_mullions", "arch_pickets"):
                    own_vis = (raw_masks[oi_b] > 0) & (~eff_occ_raw)
                    keep_m = (cv2.dilate(own_vis.astype(np.uint8), k_keep_el) > 0) if own_vis.any() else np.zeros_like(own_vis)
                    eff_rab_px = rab_am_px if is_amodal_plateau_b else rab_px
                    keep_m[:eff_rab_px, :] = keep_m[-eff_rab_px:, :] = True
                    keep_m[:, :eff_rab_px] = keep_m[:, -eff_rab_px:] = True
                    back_only_m = (planes[ni_b]["mask"] > 0) & (~keep_m)
                    if back_only_m.any():
                        bh_m, bw_m = keep_m.shape[:2]
                        sx_b = float(target_w_mm) / float(max(bw_m, 1))
                        sy_b = float(target_h_mm) / float(max(bh_m, 1))
                        cnts_kp, hier_kp = cv2.findContours(keep_m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                        kp_polys: List[Polygon] = []
                        if cnts_kp and hier_kp is not None:
                            h_arr = hier_kp[0]
                            for idx_kp, c_kp in enumerate(cnts_kp):
                                if int(h_arr[idx_kp][3]) != -1 or len(c_kp) < 3:
                                    continue
                                ext_pts = [(float(pt[0][0]) * sx_b, float(pt[0][1]) * sy_b) for pt in c_kp]
                                holes_pts: List[List[Tuple[float, float]]] = []
                                ch_i = int(h_arr[idx_kp][2])
                                while ch_i != -1:
                                    if len(cnts_kp[ch_i]) >= 3:
                                        holes_pts.append([(float(pt[0][0]) * sx_b, float(pt[0][1]) * sy_b) for pt in cnts_kp[ch_i]])
                                    ch_i = int(h_arr[ch_i][0])
                                try:
                                    p_kp = Polygon(ext_pts, holes_pts).buffer(0.18, quad_segs=2)
                                    if not p_kp.is_empty and float(p_kp.area) >= 0.4:
                                        kp_polys.append(p_kp)
                                except Exception:
                                    pass
                        if kp_polys:
                            try:
                                keep_union = unary_union(kp_polys).simplify(0.06, preserve_topology=True)
                                if is_amodal_plateau_b:
                                    # Recess occ_geom_above_all by -0.35 mm so amodal_base (L02) stays cleanly tucked
                                    # behind upper foreground borders (L03 hill horizon, L04 coat/hat) with zero peeking sliver,
                                    # while keep_union preserves all visible L02 pixels.
                                    rec_occ_am = eff_occ_geom.buffer(-0.35, quad_segs=3)
                                    allowed_env_am = keep_union if rec_occ_am.is_empty else unary_union([keep_union, rec_occ_am])
                                    cand_clean = g_cur.intersection(allowed_env_am).simplify(0.035, preserve_topology=True)
                                    if not cand_clean.is_valid:
                                        cand_clean = cand_clean.buffer(0)
                                    if not isinstance(cand_clean, Polygon) and hasattr(cand_clean, "geoms"):
                                        cand_parts_am = [gp for gp in cand_clean.geoms if isinstance(gp, Polygon) and not gp.is_empty]
                                        if cand_parts_am:
                                            cand_clean = max(cand_parts_am, key=lambda gp: float(gp.area))
                                    if isinstance(cand_clean, Polygon) and not cand_clean.is_empty and float(g_cur.area - cand_clean.area) >= 0.15:
                                        cand_pl = build_plane_artifact(
                                            planes[ni_b]["name"],
                                            cand_clean,
                                            planes[ni_b]["color"],
                                            target_w_mm,
                                            target_h_mm,
                                            ppm=ppm,
                                            bonding=planes[ni_b].get("bonding", "FLAT_GLUE"),
                                        )
                                        vis_lost = int((own_vis & (planes[ni_b]["mask"] > 0) & (~(cand_pl["mask"] > 0))).sum())
                                        if vis_lost <= max(12, int(round(0.008 * float(max(1, int(own_vis.sum())))))):
                                            planes[ni_b] = cand_pl
                                            g_cur = planes[ni_b]["geom_mm"]
                                else:
                                    rec_occ = eff_occ_geom.buffer(-0.25, quad_segs=3)
                                    allowed_env = keep_union if rec_occ.is_empty else unary_union([keep_union, rec_occ])
                                    cand_g = g_cur.intersection(allowed_env).simplify(0.035, preserve_topology=True)
                                    if not cand_g.is_valid:
                                        cand_g = cand_g.buffer(0)
                                    fin_b = str(meta_b.get("paper_finish") or "matte").lower()
                                    r_open_b = 0.70 if fin_b == "glitter" else 0.53
                                    er_g = cand_g.buffer(-r_open_b, quad_segs=3)
                                    er_parts = (
                                        [er_g]
                                        if isinstance(er_g, Polygon) and not er_g.is_empty
                                        else [gp for gp in getattr(er_g, "geoms", ()) if isinstance(gp, Polygon) and float(gp.area) >= 1.0]
                                    )
                                    if er_parts:
                                        c0_b = max(er_parts, key=lambda gp: float(gp.area))
                                        # Anti-extensive opening trims narrow hidden pine/antler backing tips while preserving visible keep_union
                                        opened_b = c0_b.buffer(r_open_b, quad_segs=3)
                                        cand_clean = unary_union([opened_b, cand_g.intersection(keep_union)]).simplify(0.03, preserve_topology=True)
                                        if not cand_clean.is_valid:
                                            cand_clean = cand_clean.buffer(0)
                                        if isinstance(cand_clean, Polygon) and not cand_clean.is_empty and float(g_cur.area - cand_clean.area) >= 0.15:
                                            er_chk = cand_clean.buffer(-(0.69 if fin_b == "glitter" else 0.53), quad_segs=3)
                                            chk_parts = (
                                                [er_chk]
                                                if isinstance(er_chk, Polygon) and not er_chk.is_empty
                                                else [gp for gp in getattr(er_chk, "geoms", ()) if isinstance(gp, Polygon) and float(gp.area) >= 1.0]
                                            )
                                            if len(chk_parts) == 1:
                                                cand_pl = build_plane_artifact(
                                                    planes[ni_b]["name"],
                                                    cand_clean,
                                                    planes[ni_b]["color"],
                                                    target_w_mm,
                                                    target_h_mm,
                                                    ppm=ppm,
                                                    bonding=planes[ni_b].get("bonding", "FLAT_GLUE"),
                                                )
                                                vis_lost = int((own_vis & (planes[ni_b]["mask"] > 0) & (~(cand_pl["mask"] > 0))).sum())
                                                if vis_lost <= max(12, int(round(0.008 * float(max(1, int(own_vis.sum())))))):
                                                    planes[ni_b] = cand_pl
                                                    g_cur = planes[ni_b]["geom_mm"]
                            except Exception:
                                pass
            if oi_b is not None and 0 <= oi_b < len(raw_masks):
                occ_raw_above_all |= (raw_masks[oi_b] > 0)
                if ni_b not in mp_new_set_pre:
                    occ_raw_above |= (raw_masks[oi_b] > 0)
            if g_cur is not None and not getattr(g_cur, "is_empty", True):
                try:
                    g_s = g_cur.simplify(0.05, preserve_topology=True)
                    occ_geom_above_all = g_s if occ_geom_above_all is None else unary_union([occ_geom_above_all, g_s])
                    if ni_b not in mp_new_set_pre:
                        occ_geom_above = g_s if occ_geom_above is None else unary_union([occ_geom_above, g_s])
                except Exception:
                    pass

    def _meta_is_amodal_hyb(idx_m: int) -> bool:
        if not (0 <= idx_m < len(out_layer_metadata)) or not isinstance(out_layer_metadata[idx_m], dict):
            return False
        md = out_layer_metadata[idx_m]
        return bool(md.get("amodal_completed")) or str(md.get("support_mode") or "") in ("amodal_base", "occluded_subpart")

    # Deduplicate any consecutive identical masks produced by 16-ppm conditioning so duplicate_layers == 0 always holds
    # (exempting active amodal_completed / amodal_base / occluded_subpart assembly layers).
    dedup_changed = True
    while dedup_changed and len(planes) > 2:
        dedup_changed = False
        for di in range(1, len(planes)):
            m_prev = planes[di - 1]["mask"] > 0
            m_cur = planes[di]["mask"] > 0
            if m_prev.shape == m_cur.shape and not np.any(m_prev ^ m_cur):
                if _meta_is_amodal_hyb(di) or _meta_is_amodal_hyb(di - 1):
                    continue
                drop_pos = (di - 1) if (di - 1) > 0 else di
                planes.pop(drop_pos)
                if 0 <= drop_pos < len(out_layer_metadata):
                    out_layer_metadata.pop(drop_pos)
                new_mp_indices = [
                    (idx if idx < drop_pos else idx - 1)
                    for idx in new_mp_indices
                    if idx != drop_pos
                ]
                remapped_o2n: Dict[int, int] = {}
                for ok, nv in old_to_new_hyb.items():
                    if nv == drop_pos:
                        continue
                    remapped_o2n[ok] = nv if nv < drop_pos else nv - 1
                old_to_new_hyb = remapped_o2n
                dedup_changed = True
                break

    mp_indices = new_mp_indices
    mp_set_final = set(mp_indices)
    remapped_raw_pens: List[Dict[str, Any]] = []
    for p in raw_pens:
        hi = p.get("host_layer_idx")
        if hi is None or int(hi) not in old_to_new_hyb:
            continue
        # Drop orphaned applique placement guides whenever their target applique sheet was dropped or non-FLAT_GLUE;
        # remap amodal occluded registration cues whenever both parent and child survive!
        is_am_cue = bool(p.get("is_amodal_registration_cue"))
        app_src = p.get("applique_layer_idx")
        is_pg = bool(p.get("is_placement_guide"))
        if (not is_am_cue) and app_src is None:
            m_lbl = re.match(r"^applique_(\d+)_placement_guide$", str(p.get("label") or ""))
            if m_lbl:
                app_src = int(m_lbl.group(1))
                is_pg = True
        pc = dict(p)
        if is_am_cue:
            ch_old = p.get("child_layer_idx")
            if ch_old is not None:
                if int(ch_old) not in old_to_new_hyb:
                    continue
                pc["child_layer_idx"] = old_to_new_hyb[int(ch_old)]
        elif is_pg:
            if app_src is None or int(app_src) not in old_to_new_hyb:
                continue
            new_app_idx = old_to_new_hyb[int(app_src)]
            if new_app_idx not in mp_set_final or planes[new_app_idx].get("bonding") != "FLAT_GLUE":
                continue
            pc["applique_layer_idx"] = new_app_idx
            pc["is_placement_guide"] = True
        pc["host_layer_idx"] = old_to_new_hyb[int(hi)]
        remapped_raw_pens.append(pc)
    raw_pens = remapped_raw_pens
    remapped_mp_layers: List[Dict[str, Any]] = []
    for m_ent in raw_mp_layers:
        if isinstance(m_ent, dict) and m_ent.get("layer_idx") is not None and int(m_ent["layer_idx"]) in old_to_new_hyb:
            mc = dict(m_ent)
            mc["layer_idx"] = old_to_new_hyb[int(m_ent["layer_idx"])]
            remapped_mp_layers.append(mc)
    raw_mp_layers = remapped_mp_layers

    raw_meta_seq = [raw_meta_by_old.get(i, {}) for i in range(len(raw_masks))]
    hyb_assemblies_raw = list(sem.get("object_assemblies") or plan.get("object_assemblies") or [])
    hyb_sup_raw = dict(sem.get("support_layer_indices") or {})
    r_meta_hyb, remapped_assemblies_hyb, remapped_sup_hyb = remap_layer_metadata_and_assemblies(
        raw_meta_seq,
        hyb_assemblies_raw,
        old_to_new_hyb,
        support_layer_indices=hyb_sup_raw,
    )
    for ni_m in range(len(out_layer_metadata)):
        if isinstance(out_layer_metadata[ni_m], dict) and ni_m < len(r_meta_hyb) and isinstance(r_meta_hyb[ni_m], dict):
            for mk in ("amodal_completed", "support_mode", "parent_z_idx", "support_layer_idx", "assembly_ids", "part_role"):
                if mk in r_meta_hyb[ni_m]:
                    out_layer_metadata[ni_m][mk] = r_meta_hyb[ni_m][mk]
                elif mk in ("support_layer_idx", "parent_z_idx"):
                    out_layer_metadata[ni_m].pop(mk, None)
    if not remapped_sup_hyb and eff_style_hyb == "object_native":
        remapped_sup_hyb = resolve_support_layer_indices(
            out_layer_metadata, object_assemblies=remapped_assemblies_hyb
        )
    remapped_true_ap_hyb: List[Dict[str, Any]] = []
    for ap_rec in (sem.get("true_aperture_bboxes_px") or ()):
        if not isinstance(ap_rec, dict):
            continue
        ap_c = dict(ap_rec)
        old_rz = int(ap_c.get("reveals_z_idx", 0))
        if old_rz in old_to_new_hyb:
            ap_c["reveals_z_idx"] = int(old_to_new_hyb[old_rz])
        else:
            low_cands = [old_to_new_hyb[ok] for ok in old_to_new_hyb if ok <= old_rz]
            ap_c["reveals_z_idx"] = max(low_cands) if low_cands else 0
        remapped_true_ap_hyb.append(ap_c)

    # Analytical rabbet-cradled vector typography plaque for shadowbox_framed / photo_shadowbox
    # Placed last among interior planes so its hidden 5 mm rabbet supports upper frame bezels with 0 overhang
    if add_plaque:
        clean_txt = str(spec.custom_text).strip()
        plaque_style = "joy_pen" if len(clean_txt) > 10 else "cut_welded"
        p_fill = "#EFE3C8"
        l_fill = "#1B2A4A"
        if bool(getattr(spec, "palette_locked", False)) and getattr(spec, "custom_palette", None):
            owned_hexes = [str(hx).strip().upper() for hx in spec.custom_palette if isinstance(hx, str) and hx.strip()]
            if len(owned_hexes) >= 2:
                owned_labs = [_hex_to_lab(hx) for hx in owned_hexes]
                best_pair = max(
                    (
                        (float(np.linalg.norm(owned_labs[i] - owned_labs[j])), i, j)
                        for i in range(len(owned_hexes))
                        for j in range(len(owned_hexes))
                        if i != j
                    ),
                    key=lambda item: (item[0], float(owned_labs[item[1]][0]) - float(owned_labs[item[2]][0])),
                )
                _, idx_p, idx_l = best_pair
                if float(owned_labs[idx_p][0]) < float(owned_labs[idx_l][0]):
                    idx_p, idx_l = idx_l, idx_p
                p_fill = owned_hexes[idx_p]
                l_fill = owned_hexes[idx_l]
            elif len(owned_hexes) == 1:
                p_fill = l_fill = owned_hexes[0]
        plaque_res = typography_plaque(
            text=clean_txt,
            w_mm=target_w_mm,
            h_mm=target_h_mm,
            mode=spec.mode,
            style=plaque_style,
            frame_inset_mm=10.0,
            plaque_fill_hex=p_fill,
            letter_fill_hex=l_fill,
            ppm=ppm,
            host_layer_idx=len(planes),
        )
        plaque_plane = plaque_res.get("plaque")
        if plaque_plane is not None:
            # Union a hidden 5.0 mm outer rabbet perimeter ring when framed so upper frame bezels sit with 0 overhang
            if spec.frame_shape not in (None, "", "none") and plaque_plane.get("geom_mm") is not None:
                rab = 5.0
                outer_r = Polygon([(0.0, 0.0), (target_w_mm, 0.0), (target_w_mm, target_h_mm), (0.0, target_h_mm)])
                inner_r = Polygon([
                    (rab, rab), (target_w_mm - rab, rab),
                    (target_w_mm - rab, target_h_mm - rab), (rab, target_h_mm - rab),
                ])
                rabbet_ring = outer_r.difference(inner_r)
                comb_geom = unary_union([plaque_plane["geom_mm"], rabbet_ring])
                plaque_plane = build_plane_artifact(
                    plaque_plane["name"],
                    comb_geom,
                    plaque_plane["color"],
                    target_w_mm,
                    target_h_mm,
                    ppm=ppm,
                    bonding="FOAM_TAPE",
                )
            plaque_plane["bonding"] = "FOAM_TAPE"
            planes.append(plaque_plane)
            out_layer_metadata.append({"sub_stack_bonding": "FOAM_SPACER"})
            host_idx = len(planes) - 1
            letters_plane = plaque_res.get("letters")
            if letters_plane is not None and not getattr(letters_plane.get("geom_mm"), "is_empty", True):
                letters_plane["bonding"] = "FLAT_GLUE"
                planes.append(letters_plane)
                out_layer_metadata.append({"sub_stack_bonding": "FLAT_GLUE"})
                mp_indices.append(len(planes) - 1)
            for pp in plaque_res.get("pen_draw_paths") or []:
                p_copy = dict(pp)
                p_copy["host_layer_idx"] = host_idx
                if "polylines_mm" in p_copy and "polylines_px" not in p_copy:
                    p_copy["polylines_px"] = [
                        [(x * ppm, y * ppm) for x, y in poly] for poly in p_copy.get("polylines_mm", [])
                    ]
                raw_pens.append(p_copy)

    # Convert planes to standard masks, colors, bondings, and vector_layer_paths_pt
    out_masks = [pl["mask"] for pl in planes]
    out_colors = [pl["color"] for pl in planes]
    out_bondings = [pl.get("bonding", "FOAM_TAPE") for pl in planes]
    out_d_pt = [pl.get("d_pt", "") for pl in planes]
    out_rings_mm = [pl.get("rings_mm", []) for pl in planes]

    # Clamp pen_draw_paths host_layer_idx to valid range
    valid_pens = [
        p for p in raw_pens
        if p.get("host_layer_idx") is not None and 0 <= int(p["host_layer_idx"]) < len(planes)
    ]

    out_meta_trimmed = list(out_layer_metadata[:len(planes)])
    while len(out_meta_trimmed) < len(planes):
        out_meta_trimmed.append({})
    # Sanitize ramp_group across spatial same-swatch splits or < RAMP_INTRA_MIN_DE cv2-Lab neighbors
    for li_rg in range(1, min(len(out_colors), len(out_meta_trimmed))):
        m_prev_rg = out_meta_trimmed[li_rg - 1] if isinstance(out_meta_trimmed[li_rg - 1], dict) else {}
        m_cur_rg = out_meta_trimmed[li_rg] if isinstance(out_meta_trimmed[li_rg], dict) else {}
        rg_a = m_prev_rg.get("ramp_group")
        rg_b = m_cur_rg.get("ramp_group")
        if rg_a and rg_b and str(rg_a).strip() == str(rg_b).strip():
            ca = str(out_colors[li_rg - 1]).lstrip("#")
            cb = str(out_colors[li_rg]).lstrip("#")
            if len(ca) == 6 and len(cb) == 6:
                rgb_pair = np.array(
                    [[[int(ca[0:2], 16), int(ca[2:4], 16), int(ca[4:6], 16)],
                      [int(cb[0:2], 16), int(cb[2:4], 16), int(cb[4:6], 16)]]],
                    dtype=np.float32,
                ) / 255.0
                lab_pair = cv2.cvtColor(rgb_pair, cv2.COLOR_RGB2Lab)[0]
                if float(np.linalg.norm(lab_pair[0] - lab_pair[1])) < float(RAMP_INTRA_MIN_DE) + 0.15:
                    m_cur_rg = dict(m_cur_rg)
                    m_cur_rg.pop("ramp_group", None)
                    out_meta_trimmed[li_rg] = m_cur_rg
    has_sub_stack_hyb = bool(
        eff_style_hyb == "contour_relief"
        or sem.get("sub_stack_bondings") is not None
        or any(isinstance(m, dict) and m.get("sub_stack_bonding") is not None for m in out_meta_trimmed)
    )
    out_sub_stack_bondings: Optional[List[str]] = None
    if has_sub_stack_hyb and planes:
        if eff_style_hyb == "contour_relief":
            # Deterministic contour_relief Z-budget (<= 8.90 mm) & zero-straddle FOAM_SPACER planner:
            # prevents LLM Director FOAM_SPACER hallucinations from exceeding 9.0 mm or creating interior foam-over-air cliffs.
            zf_mm = max(0.40, float(getattr(spec, "zone_foam_mm", 0.80) or 0.80))
            n_fr = max(0, int(frame_only_overhead))
            extra_banner = 2 if (is_framed_mode and (len(planes) + n_fr) <= 14) else 0
            paper_sum_mm = sum(
                0.34 if str((out_meta_trimmed[i] or {}).get("paper_finish") or "").strip().lower() == "glitter" else 0.28
                for i in range(len(planes))
            ) + float(n_fr + extra_banner) * 0.28
            n_tot_est = len(planes) + n_fr + extra_banner
            base_no_foam_mm = paper_sum_mm + float(max(0, n_tot_est - 1)) * 0.05
            max_total_foam = max(0, int((8.90 - base_no_foam_mm) // max(zf_mm - 0.05, 0.20)))
            max_int_foam = max(0, max_total_foam - (1 if n_fr > 0 else 0))

            from itertools import combinations

            min_foam_area_px = max(64, int(round(180.0 * max(float(ppm) ** 2, 1e-6))))
            cand_indices = [
                k_f for k_f in range(1, len(planes))
                if k_f not in mp_set_final and int((out_masks[k_f] > 0).sum()) >= min_foam_area_px
            ]
            dir_want_set = {
                k_f for k_f in cand_indices
                if (
                    str((out_meta_trimmed[k_f] or {}).get("sub_stack_bonding") or "").upper() == "FOAM_SPACER"
                    or str(out_bondings[k_f]).upper() == "FOAM_TAPE"
                )
            }
            # Downsample masks to 128x128 for <2ms exact multi-zone z_foam_floor subset search, then verify winner at full res
            ds_masks = [
                cv2.resize((m > 0).astype(np.uint8), (128, 128), interpolation=cv2.INTER_NEAREST) > 0
                for m in out_masks
            ]

            def _subset_zero_straddle(f_set: set[int], full_res: bool = False) -> bool:
                ms_use = out_masks if full_res else ds_masks
                tol_px = 12 if full_res else 0
                zf_sim = np.zeros(ms_use[0].shape[:2], dtype=np.int16)
                for idx_s in range(1, len(ms_use)):
                    m_s = (ms_use[idx_s] > 0) if full_res else ms_use[idx_s]
                    if not m_s.any():
                        continue
                    if idx_s in f_set:
                        zf_sim[m_s] = idx_s
                    elif idx_s not in mp_set_final:
                        vals_s, cnts_s = np.unique(zf_sim[m_s], return_counts=True)
                        if len(vals_s) > 1:
                            non_dom = int(cnts_s.sum()) - int(cnts_s.max())
                            if non_dom > tol_px:
                                return False
                return True

            chosen_int_foam: set[int] = set()
            for sz_try in range(min(max_int_foam, len(cand_indices), 3), 0, -1):
                ranked_subs: List[Tuple[Tuple[int, int, int], Tuple[int, ...]]] = []
                for comb in combinations(cand_indices, sz_try):
                    c_set = set(comb)
                    if not _subset_zero_straddle(c_set, full_res=False):
                        continue
                    dir_hits = sum(1 for x in comb if x in dir_want_set)
                    spread = (comb[-1] - comb[0]) if len(comb) >= 2 else (10 if comb[0] in (1, len(planes) - 1) else comb[0])
                    ranked_subs.append(((dir_hits, spread, sum(comb)), comb))
                ranked_subs.sort(reverse=True)
                found_full = False
                for _sc, comb_win in ranked_subs[:12]:
                    c_win_set = set(comb_win)
                    if _subset_zero_straddle(c_win_set, full_res=True):
                        chosen_int_foam = c_win_set
                        found_full = True
                        break
                if found_full:
                    break

            cur_zone_hyb = 0
            for i_z in range(len(planes)):
                meta_z = dict(out_meta_trimmed[i_z] if isinstance(out_meta_trimmed[i_z], dict) else {})
                if i_z == 0:
                    ssb_z = "FLAT_GLUE"
                    bond_z = "BASE_SHEET"
                elif i_z in chosen_int_foam:
                    cur_zone_hyb += 1
                    ssb_z = "FOAM_SPACER"
                    bond_z = "FOAM_TAPE"
                elif i_z in mp_set_final:
                    ssb_z = "FLAT_GLUE"
                    bond_z = "FLAT_GLUE"
                else:
                    ssb_z = "ADHESIVE_SHEET"
                    bond_z = "FLAT_GLUE"
                meta_z["sub_stack_bonding"] = ssb_z
                meta_z["depth_zone_id"] = cur_zone_hyb
                out_meta_trimmed[i_z] = meta_z
                out_bondings[i_z] = bond_z
                planes[i_z]["bonding"] = bond_z

        out_sub_stack_bondings = [
            str(
                (out_meta_trimmed[i] if isinstance(out_meta_trimmed[i], dict) else {}).get("sub_stack_bonding")
                or ("FOAM_SPACER" if out_bondings[i] == "FOAM_TAPE" else ("ADHESIVE_SHEET" if i == 0 else "FLAT_GLUE"))
            )
            for i in range(len(planes))
        ]

    hyb_amodal_prot = [
        idx_m for idx_m, md in enumerate(out_meta_trimmed)
        if isinstance(md, dict) and (bool(md.get("amodal_completed")) or str(md.get("support_mode") or "") in ("amodal_base", "occluded_subpart"))
    ]
    return {
        "planes": planes,
        "masks": out_masks,
        "colors": out_colors,
        "bondings": out_bondings,
        "pen_draw_paths": valid_pens,
        "multipiece_layer_indices": sorted(set(i for i in mp_indices if 0 <= i < len(planes))),
        "multipiece_layers": [
            m for m in raw_mp_layers
            if isinstance(m, dict) and m.get("layer_idx") is not None and 0 <= int(m["layer_idx"]) < len(planes)
        ],
        "vector_layer_paths_pt": out_d_pt,
        "vector_rings_mm": out_rings_mm,
        "style_profile": eff_style_hyb,
        "layer_metadata": out_meta_trimmed,
        "support_layer_indices": remapped_sup_hyb,
        "amodal_protected_indices": hyb_amodal_prot,
        "true_aperture_bboxes_px": remapped_true_ap_hyb,
        "true_aperture_mask": sem.get("true_aperture_mask"),
        "object_assemblies": remapped_assemblies_hyb,
        "sub_stack_bondings": out_sub_stack_bondings,
        "text_boxes": list(sem.get("text_boxes") or []),
        "peeler_result": sem.get("peeler_result"),
    }


# ---------------------------------------------------------------------------
# Sliding-Scale Swarm Personas (1..4) + Surgical Director Tool Mutations
# ---------------------------------------------------------------------------

def _run_spirit_critic(
    spec: CraftSpec,
    round_idx: int,
    preview_png: Optional[Path],
    contact_sheet_png: Optional[Path],
    stack_adv: Dict[str, Any],
    cut_adv: Dict[str, Any],
    api_key: Optional[str],
    model: Optional[str],
    transport: Optional[Any],
) -> Dict[str, Any]:
    """Persona 2: VLM / deterministic spirit critic evaluating visual fidelity and smoothness."""
    if (api_key or transport is not None) and model:
        imgs = [
            b for b in (
                _encode_png_or_rgb_b64(img_path=preview_png),
                _encode_png_or_rgb_b64(img_path=contact_sheet_png),
            ) if b
        ]
        if spec.mode == "led_lightbox":
            mode_note = (
                "IMPORTANT LED LIGHTBOX RULE: This craft is an INTENTIONALLY MONOCHROME warm-ivory "
                "backlit LED shadowbox (Beer-Lambert transmittance stack where depth comes from backlit "
                "luminance progression across stacked ivory sheets). Judge silhouette clarity, backlit "
                "depth progression, and subject recognizability — NEVER dock the score for its monochrome "
                "palette, and NEVER suggest recoloring, flat-glue appliques, or arbitrary window cutouts!\n"
            )
        elif spec.mode in ("diecut_ornament", "diecut_cake_topper"):
            mode_note = (
                "IMPORTANT DIE-CUT CRAFT RULE: This craft is a standalone unframed shaped layered die-cut "
                "(no outer mat frame; ornaments carry a top hanging eyelet and cake toppers may carry a "
                "welded bottom text banner plaque). Judge silhouette clarity, clean layering, and recognizability.\n"
            )
        else:
            mode_note = ""
        prompt = (
            f"You are the Cardstock Shadowbox Spirit Critic (round {round_idx}).\n"
            f"Original prompt: {spec.prompt!r}\nCustom text: {spec.custom_text!r}\nMode: {spec.mode}\n"
            f"{mode_note}"
            f"Cubic bezier ratio: {cut_adv.get('cubic_bezier_ratio', 0.0):.2f}, "
            f"Pinches: {stack_adv.get('total_pinches', 0)}.\n"
            "Inspect preview_25d.png and layer_contact_sheet.png. Return JSON with keys: "
            "score (float 0..10), passed (bool), critique (str), suggested_moves (list of str)."
        )
        res = _call_gemini_json(api_key, model, prompt, images_b64=imgs, transport=transport)
        if isinstance(res, dict) and "score" in res:
            raw_score = res.get("score")
            try:
                score_val = float(8.0 if raw_score is None else raw_score)
            except (TypeError, ValueError):
                score_val = 8.0
            raw_passed = bool(res.get("passed", score_val >= 8.0))
            return {
                "persona": "spirit_critic",
                "score": score_val,
                "passed": bool(raw_passed and score_val >= 7.0),
                "critique": str(res.get("critique", "")),
                "suggested_moves": list(res.get("suggested_moves") or []),
                "used_llm": True,
            }

    # Deterministic fallback spirit critique
    bez_ratio = float(cut_adv.get("cubic_bezier_ratio", 0.0))
    pinches = int(stack_adv.get("total_pinches", 0))
    occluded = len(stack_adv.get("occluded_layers") or [])
    score = 9.0 - min(2.0, 0.5 * pinches) - min(1.5, 0.4 * occluded)
    if bez_ratio < 0.05 and cut_adv.get("line_segs", 0) > 200:
        score -= 0.8
    score = round(max(1.0, min(10.0, score)), 2)
    eff_pen = bool(spec.enable_pen_accents or prompt_requests_pen_accents(spec.prompt, spec.adaptation_notes))
    moves: List[str] = []
    if pinches > 0:
        moves.append("widen_pinches_or_move_to_joy_pen" if eff_pen else "widen_pinches_or_simplify_silhouette")
    if occluded > 0:
        moves.append("punch_backed_window_or_adjust_layers")
    return {
        "persona": "spirit_critic",
        "score": score,
        "passed": score >= 8.0 and pinches == 0,
        "critique": f"Bezier ratio {bez_ratio:.2f}, {pinches} pinches, {occluded} occluded layers.",
        "suggested_moves": moves,
        "used_llm": False,
    }


def _run_craft_architect(
    spec: CraftSpec,
    foam_adv: Dict[str, Any],
    stack_adv: Dict[str, Any],
    api_key: Optional[str],
    model: Optional[str],
    transport: Optional[Any],
) -> Dict[str, Any]:
    """Persona 3: Grounded on advise_foam + advise_stack physical cardstock reality."""
    if (api_key or transport is not None) and model:
        prompt = (
            "You are the Cardstock Craft Architect grounded in millimeter physics.\n"
            f"Foam Advisor: {json.dumps(foam_adv)}\n"
            f"Stack Advisor: {json.dumps({'peel_ok': stack_adv.get('peel_ok'), 'total_pinches': stack_adv.get('total_pinches'), 'floating_island_layers': stack_adv.get('floating_island_layers'), 'recommendations': stack_adv.get('recommendations', [])[:6]})}\n"
            "Return JSON: {parallax_ok: bool, peel_ok: bool, critique: str, actions: list[str]}."
        )
        res = _call_gemini_json(api_key, model, prompt, transport=transport)
        if isinstance(res, dict) and "critique" in res:
            return {
                "persona": "craft_architect",
                "parallax_ok": bool(foam_adv.get("parallax_ok", False)),
                "peel_ok": bool(stack_adv.get("peel_ok", False)),
                "critique": str(res.get("critique", "")),
                "actions": list(res.get("actions") or []),
                "used_llm": True,
            }

    eff_pen = bool(spec.enable_pen_accents or prompt_requests_pen_accents(spec.prompt, spec.adaptation_notes))
    is_led = spec.mode == "led_lightbox"
    actions: List[str] = []
    if not foam_adv.get("parallax_ok", True):
        actions.append("reinforce_hidden_foam_pad")
    if (not is_led) and stack_adv.get("floating_island_layers"):
        actions.append("promote_to_flat_glue_applique")
    if int(stack_adv.get("total_pinches", 0)) > 0:
        if eff_pen:
            actions.append("move_detail_to_joy_pen")
        elif not is_led:
            actions.append("update_plane_csg_or_silhouette")
    return {
        "persona": "craft_architect",
        "parallax_ok": bool(foam_adv.get("parallax_ok", False)),
        "peel_ok": bool(stack_adv.get("peel_ok", False)),
        "critique": (
            f"Z-levels={foam_adv.get('distinct_foam_z_levels')}, "
            f"demotions={len(foam_adv.get('demotions') or [])}, "
            f"pinches={stack_adv.get('total_pinches', 0)}."
        ),
        "actions": actions,
        "used_llm": False,
    }


def _run_cricut_specialist(
    cut_adv: Dict[str, Any],
    api_key: Optional[str],
    model: Optional[str],
    transport: Optional[Any],
) -> Dict[str, Any]:
    """Persona 4: Grounded on advise_cut Joy Xtra blade/payload/cut-time reality."""
    if (api_key or transport is not None) and model:
        prompt = (
            "You are the Cricut Joy Xtra Specialist.\n"
            f"Cut Advisor: {json.dumps(cut_adv)}\n"
            "Return JSON: {cut_ok: bool, critique: str, actions: list[str]}."
        )
        res = _call_gemini_json(api_key, model, prompt, transport=transport)
        if isinstance(res, dict) and "critique" in res:
            return {
                "persona": "cricut_specialist",
                "cut_ok": bool(res.get("cut_ok", True)),
                "critique": str(res.get("critique", "")),
                "actions": list(res.get("actions") or []),
                "used_llm": True,
            }

    actions: List[str] = []
    if float(cut_adv.get("est_cut_min", 0.0)) > 30.0 or int(cut_adv.get("blade_lifts", 0)) > 1000:
        actions.append("adjust_layer_count")
    if int(cut_adv.get("hairpin_corners", 0)) > 0 or int(cut_adv.get("micro_jitter_segs", 0)) > 0:
        actions.append("update_plane_csg_or_silhouette")
    return {
        "persona": "cricut_specialist",
        "cut_ok": (
            float(cut_adv.get("est_cut_min", 0.0)) <= 35.0
            and int(cut_adv.get("blade_lifts", 0)) <= 1200
            and int(cut_adv.get("hairpin_corners", 0)) == 0
        ),
        "critique": (
            f"cut={cut_adv.get('est_cut_min')}min, lifts={cut_adv.get('blade_lifts')}, "
            f"bezier_ratio={cut_adv.get('cubic_bezier_ratio')}."
        ),
        "actions": actions,
        "used_llm": False,
    }


def _director_synthesize_mutations(
    spec: CraftSpec,
    round_idx: int,
    critiques: List[Dict[str, Any]],
    foam_adv: Dict[str, Any],
    stack_adv: Dict[str, Any],
    cut_adv: Dict[str, Any],
    api_key: Optional[str],
    model: Optional[str],
    transport: Optional[Any],
    *,
    masks: Optional[Sequence[np.ndarray]] = None,
    colors: Optional[Sequence[str]] = None,
    bondings: Optional[Sequence[str]] = None,
    multipiece_indices: Optional[Sequence[int]] = None,
    ppm: float = 5.0,
    protect_top_layers: int = 0,
    preview_png: Optional[Path] = None,
    contact_sheet_png: Optional[Path] = None,
    enable_pen_accents: bool = False,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Director synthesizes specialist critiques + physics advisors into surgical tool mutations."""
    is_led = spec.mode == "led_lightbox"
    n_layers = len(masks) if masks is not None else 0
    max_editable = max(1, n_layers - int(protect_top_layers) - 1) if n_layers > 0 else 0
    if (api_key or transport is not None) and model:
        mp_set = {int(i) for i in (multipiece_indices or ())}
        layer_summary: List[Dict[str, Any]] = []
        if masks is not None:
            px_area_div = max(float(ppm) ** 2, 1e-6)
            for li, m in enumerate(masks):
                layer_summary.append({
                    "layer_idx": li,
                    "color": str(colors[li]) if (colors and li < len(colors)) else "",
                    "bonding": str(bondings[li]) if (bondings and li < len(bondings)) else "",
                    "area_mm2": round(float((m > 0).sum()) / px_area_div, 1),
                    "multipiece": li in mp_set,
                    "protected_frame": bool(n_layers > 0 and li > max_editable),
                })
        imgs = [
            b for b in (
                _encode_png_or_rgb_b64(img_path=preview_png, max_dim=640),
                _encode_png_or_rgb_b64(img_path=contact_sheet_png, max_dim=640),
            ) if b
        ]
        allowed_tools = [
            t for t in SWARM_TOOL_NAMES
            if (enable_pen_accents or t != "move_detail_to_joy_pen")
            and ((not is_led) or t not in _LED_BLOCKED_TOOLS)
        ]
        pen_tool_doc = (
            "move_detail_to_joy_pen(layer_idx, params={text?:str}), "
            if enable_pen_accents
            else ""
        )
        pen_policy_note = (
            ""
            if enable_pen_accents
            else " Joy Pen accents are DISABLED (cut-only cardstock); do NOT add drawn pen strokes."
        )
        led_policy_note = (
            " LED LIGHTBOX INVARIANT: Monochrome backlit Beer-Lambert stack with monotonic nested masks, "
            "clamped aperture interiors, and perimeter-only foam. NEVER call promote_to_flat_glue_applique, "
            "punch_backed_window, or update_plane_csg_or_silhouette; return [] when silhouettes and depth are clean."
            if is_led
            else ""
        )
        if is_led:
            tool_docs = (
                "Tool params: "
                f"{pen_tool_doc}"
                "reinforce_hidden_foam_pad(), "
                "plan_hybrid_storyboard(params={promote_layers:[int]}), "
                "adjust_layer_count(params={delta:-1})."
                f"{pen_policy_note}{led_policy_note}"
            )
        else:
            tool_docs = (
                "Tool params: "
                "punch_backed_window(layer_idx, params={cx_frac:0.2..0.8, cy_frac:0.18..0.75, rx_frac:0.05..0.18, ry_frac:0.05..0.18}), "
                "promote_to_flat_glue_applique(layer_idx), "
                f"{pen_tool_doc}"
                "reinforce_hidden_foam_pad(), "
                "update_plane_csg_or_silhouette(layer_idx), "
                "plan_hybrid_storyboard(params={promote_layers:[int]}), "
                "adjust_layer_count(params={delta:-1}), "
                "re_stage_adaptation(params={notes:str}) — USE THIS whenever a primary hero is sunken/inverted/fragmented "
                "or background/foreground colors collided instead of eroding masks."
                f"{pen_policy_note}"
            )
        prompt = (
            f"You are the Cardstock Director (round {round_idx}, medium_autonomy={spec.medium_autonomy}).\n"
            f"Prompt: {spec.prompt!r} | Mode: {spec.mode} | total_layers={n_layers} | "
            f"editable_interior_layer_range={[1, max_editable]}.\n"
            f"Allowed tools: {allowed_tools}\n"
            f"{tool_docs}\n"
            f"Layers: {json.dumps(layer_summary)}\n"
            f"Critiques: {json.dumps(critiques)}\n"
            f"Foam: {json.dumps({'distinct_foam_z_levels': foam_adv.get('distinct_foam_z_levels'), 'parallax_ok': foam_adv.get('parallax_ok'), 'demotions': foam_adv.get('demotions', [])})}\n"
            f"Stack: {json.dumps({'floating_island_layers': stack_adv.get('floating_island_layers'), 'occluded_layers': stack_adv.get('occluded_layers'), 'total_pinches': stack_adv.get('total_pinches')})}\n"
            f"Cut: {json.dumps({'est_cut_min': cut_adv.get('est_cut_min'), 'blade_lifts': cut_adv.get('blade_lifts'), 'cubic_bezier_ratio': cut_adv.get('cubic_bezier_ratio')})}\n"
            "Return ONLY JSON: {mutations: [{tool: str, layer_idx?: int, params?: dict, reason: str}]} "
            "(empty list [] is preferred if stack is already clean and converged). "
            "NEVER target protected_frame layers or layer_idx=0."
        )
        res = _call_gemini_json(api_key, model, prompt, images_b64=imgs, transport=transport)
        if isinstance(res, dict) and isinstance(res.get("mutations"), list):
            valid_muts: List[Dict[str, Any]] = []
            for m in res["mutations"]:
                if not isinstance(m, dict) or m.get("tool") not in SWARM_TOOL_NAMES:
                    continue
                if is_led and m.get("tool") in _LED_BLOCKED_TOOLS:
                    continue
                if m.get("tool") == "move_detail_to_joy_pen" and not enable_pen_accents:
                    m_params = m.get("params") if isinstance(m.get("params"), dict) else {}
                    if not str(m_params.get("text") or "").strip():
                        continue
                li_raw = m.get("layer_idx")
                if li_raw is not None and n_layers > 0:
                    try:
                        li_int = int(li_raw)
                    except (TypeError, ValueError):
                        continue
                    if li_int < 1 or li_int > max_editable:
                        continue
                valid_muts.append(m)
            return valid_muts, True

    # Deterministic surgical repair mutations from physics advisors
    muts: List[Dict[str, Any]] = []
    if spec.medium_autonomy:
        if not is_led:
            for lidx in (stack_adv.get("floating_island_layers") or []):
                if int(lidx) > 0:
                    muts.append({
                        "tool": "promote_to_flat_glue_applique",
                        "layer_idx": int(lidx),
                        "reason": (
                            "Promote floating island layer to FLAT_GLUE applique with 0.40 mm Joy Pen placement guides."
                            if enable_pen_accents
                            else "Promote floating island layer to FLAT_GLUE applique (cut-only)."
                        ),
                    })
        if (
            not foam_adv.get("parallax_ok", True)
            and float(foam_adv.get("total_stack_height_mm") or 0.0)
            + float(getattr(spec, "zone_foam_mm", 0.80) or 0.80)
            <= 8.95
        ):
            muts.append({
                "tool": "reinforce_hidden_foam_pad",
                "reason": "Ensure >= 3 distinct FOAM_TAPE Z-levels for shadowbox parallax.",
            })
        if not is_led:
            for lidx in (stack_adv.get("occluded_layers") or [])[:1]:
                if int(lidx) > 0:
                    muts.append({
                        "tool": "punch_backed_window",
                        "layer_idx": int(lidx),
                        "reason": f"Open backed window in occluded layer L{int(lidx):02d} to reveal deeper Z-planes.",
                    })
    if float(cut_adv.get("est_cut_min", 0.0)) > 32.0 or int(cut_adv.get("blade_lifts", 0)) > 1100:
        muts.append({
            "tool": "adjust_layer_count",
            "params": {"delta": -1},
            "reason": "Reduce layer count slightly to keep Joy Xtra cut time/lifts comfortably under ceiling.",
        })
    return muts, False


def apply_director_mutations(
    mutations: Sequence[Dict[str, Any]],
    masks: List[np.ndarray],
    colors: List[str],
    bondings: List[str],
    pen_draw_paths: List[Dict[str, Any]],
    multipiece_indices: List[int],
    ppm: float,
    w_mm: float,
    h_mm: float,
    medium_autonomy: bool = True,
    protect_top_layers: int = 0,
    enable_pen_accents: bool = False,
    mode: str = "shadowbox_framed",
    style_profile: str = "classic",
    zone_foam_mm: float = 0.80,
) -> Dict[str, Any]:
    """Apply surgical director tool mutations to the cardstock stack and record autonomy_applied."""
    is_led = str(mode or "").strip() == "led_lightbox"
    is_contour = str(style_profile or "").strip().lower() == "contour_relief"
    eff_foam_mm = max(0.80, float(zone_foam_mm or (1.50 if is_contour else 0.80)))
    out_m = [m.copy() for m in masks]
    out_c = list(colors)
    out_b = list(bondings)
    out_p = list(pen_draw_paths)
    out_mp = set(int(i) for i in multipiece_indices)
    autonomy_applied: List[str] = []
    actions_taken: List[str] = []
    max_editable_idx = len(out_m) - int(protect_top_layers) - 1

    def _est_stack_h_mm(b_seq: Sequence[str]) -> float:
        if not b_seq:
            return 0.0
        h_tot = 0.22
        for bi_chk in range(1, len(b_seq)):
            b_u = str(b_seq[bi_chk] or "").strip().upper()
            if b_u == "FOAM_TAPE":
                h_tot += (0.27 if is_contour else 0.22) + eff_foam_mm
            else:
                h_tot += 0.27
        return h_tot

    def _can_safely_promote_foam(cand_i: int, b_seq: Sequence[str]) -> bool:
        if cand_i <= 0 or cand_i >= len(out_m) or cand_i in out_mp:
            return False
        if _est_stack_h_mm(b_seq) + eff_foam_mm > 8.90:
            return False
        m_cand = out_m[cand_i] > 0
        for u_chk in range(cand_i + 1, len(out_m)):
            if u_chk in out_mp:
                continue
            if str(b_seq[u_chk] or "").strip().upper() != "FOAM_TAPE":
                if bool(((out_m[u_chk] > 0) & (~m_cand)).any()):
                    return False
        return True

    for mut in mutations:
        tool = str(mut.get("tool", ""))
        if tool not in SWARM_TOOL_NAMES:
            continue
        if is_led and tool in _LED_BLOCKED_TOOLS:
            continue
        lidx = mut.get("layer_idx")
        params = dict(mut.get("params") or {})
        if lidx is not None and tool in (
            "promote_to_flat_glue_applique",
            "punch_backed_window",
            "move_detail_to_joy_pen",
            "update_plane_csg_or_silhouette",
        ):
            try:
                li_chk = int(lidx)
            except (TypeError, ValueError):
                continue
            if li_chk < 1 or li_chk > max_editable_idx:
                continue

        if tool == "promote_to_flat_glue_applique" and medium_autonomy and lidx is not None:
            li = int(lidx)
            if 1 <= li <= max_editable_idx:
                m_li = out_m[li] > 0
                n_cc_li = int(cv2.connectedComponents(m_li.astype(np.uint8), connectivity=8)[0] - 1)
                touches_li = bool(m_li[0, :].any() or m_li[-1, :].any() or m_li[:, 0].any() or m_li[:, -1].any())
                area_li_mm2 = float(m_li.sum()) / max(float(ppm) ** 2, 1e-6)
                # Preserve valid single-piece centered foam heroes (>= 240 mm^2, 1 piece) on FOAM_TAPE;
                # only promote genuinely fragmented (n_cc > 1) or small (< 240 mm^2) layers to FLAT_GLUE applique!
                if out_b[li] == "FOAM_TAPE" and (not touches_li) and n_cc_li <= 1 and area_li_mm2 >= 240.0:
                    continue
                out_b[li] = "FLAT_GLUE"
                out_mp.add(li)
                host_idx = max(0, li - 1)
                # Replace any previous placement guide for this applique layer instead of stacking duplicates
                out_p = [
                    p for p in out_p
                    if not (bool(p.get("is_placement_guide")) and p.get("applique_layer_idx") == li)
                ]
                if enable_pen_accents:
                    r_in_g = max(2, int(round(0.8 * float(ppm))))
                    k_in_g = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_in_g + 1, 2 * r_in_g + 1))
                    clipped_guide_m = (cv2.erode(m_li.astype(np.uint8), k_in_g) > 0) & (out_m[host_idx] > 0)
                    guides = extract_placement_guide_polylines(clipped_guide_m, float(ppm), host_layer_idx=host_idx) if clipped_guide_m.any() else []
                    for g in guides:
                        g["width_mm"] = 0.40
                        g["stroke_width_pt"] = JOY_XTRA_FINE_PEN_WIDTH_PT
                        g["applique_layer_idx"] = li
                        g["is_placement_guide"] = True
                        out_p.append(g)
                    autonomy_applied.append(f"promote_to_flat_glue_applique(L{li:02d}->host L{host_idx:02d})")
                    actions_taken.append(f"Promoted L{li:02d} to FLAT_GLUE applique with 0.40 mm Joy Pen guides")
                else:
                    autonomy_applied.append(f"promote_to_flat_glue_applique(L{li:02d}->host L{host_idx:02d})")
                    actions_taken.append(f"Promoted L{li:02d} to FLAT_GLUE applique (cut-only)")

        elif tool == "reinforce_hidden_foam_pad" and medium_autonomy and len(out_m) >= 3:
            promoted = 0
            for i in range(1, max(1, max_editable_idx + 1)):
                if out_b[i] == "FLAT_GLUE" and i not in out_mp and _can_safely_promote_foam(i, out_b):
                    # Only promote back to FOAM_TAPE if layer has enough area to hide a 4x4 mm pad
                    area_mm2 = float((out_m[i] > 0).sum()) / max(float(ppm) ** 2, 1e-6)
                    if area_mm2 >= 180.0:
                        out_b[i] = "FOAM_TAPE"
                        promoted += 1
                        if promoted >= 2:
                            break
            if promoted > 0:
                autonomy_applied.append(f"reinforce_hidden_foam_pad({promoted}_layers)")
                actions_taken.append(f"Reinforced {promoted} layer(s) to FOAM_TAPE for 3D Z-parallax")

        elif tool == "punch_backed_window" and medium_autonomy and lidx is not None:
            li = int(lidx)
            if 1 <= li <= max_editable_idx:
                H, W = out_m[li].shape[:2]
                cx_frac = max(0.20, min(0.80, float(params.get("cx_frac", 0.50))))
                cy_frac = max(0.18, min(0.75, float(params.get("cy_frac", 0.32))))
                rx_frac = max(0.05, min(0.18, float(params.get("rx_frac", 0.10))))
                ry_frac = max(0.05, min(0.18, float(params.get("ry_frac", 0.10))))
                cx = int(round(cx_frac * W))
                cy = int(round(cy_frac * H))
                rx = max(6, int(round(rx_frac * W)))
                ry = max(6, int(round(ry_frac * H)))
                win = np.zeros((H, W), dtype=np.uint8)
                cv2.ellipse(win, (cx, cy), (rx, ry), 0, 0, 360, 1, -1)
                margin_px = max(3, int(round(3.0 * float(ppm))))
                kernel_3mm = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin_px + 1, 2 * margin_px + 1))
                safe_interior = cv2.erode((out_m[li] > 0).astype(np.uint8), kernel_3mm) > 0
                backed_ok = out_m[li - 1] > 0
                safe_win = (win > 0) & safe_interior & backed_ok
                if safe_win.any():
                    cand = (out_m[li] > 0) & (~safe_win)
                    if cand.any() and np.any(cand ^ (out_m[li] > 0)):
                        out_m[li] = cand
                        autonomy_applied.append(f"punch_backed_window(L{li:02d})")
                        actions_taken.append(f"Punched backed window in L{li:02d}")

        elif tool == "move_detail_to_joy_pen" and medium_autonomy and lidx is not None:
            li = int(lidx)
            has_explicit_text = bool(str(params.get("text") or "").strip())
            if not enable_pen_accents and not has_explicit_text:
                continue
            if 1 <= li < len(out_m):
                host_idx = max(0, li - 1)
                _, pen_hex = snap_to_joy_xtra_pen_hex(out_c[li])
                added_pen = False
                if params.get("text"):
                    polylines_mm = hershey_text_to_polylines(
                        params.get("text", "*"),
                        x0_mm=0.45 * w_mm,
                        y0_mm=0.18 * h_mm,
                        box_w_mm=0.10 * w_mm,
                        box_h_mm=0.06 * h_mm,
                    )
                    if polylines_mm:
                        out_p.append({
                            "host_layer_idx": host_idx,
                            "color": pen_hex,
                            "width_mm": 0.40,
                            "stroke_width_pt": JOY_XTRA_FINE_PEN_WIDTH_PT,
                            "polylines_mm": polylines_mm,
                            "polylines_px": [[(x * ppm, y * ppm) for x, y in poly] for poly in polylines_mm],
                        })
                        added_pen = True
                else:
                    clipped_m = (out_m[li] > 0) & (out_m[host_idx] > 0)
                    guides = extract_placement_guide_polylines(clipped_m, float(ppm), host_layer_idx=host_idx) if clipped_m.any() else []
                    for g in guides[:2]:
                        g["color"] = pen_hex
                        g["width_mm"] = 0.40
                        g["stroke_width_pt"] = JOY_XTRA_FINE_PEN_WIDTH_PT
                        out_p.append(g)
                        added_pen = True
                if added_pen:
                    autonomy_applied.append(f"move_detail_to_joy_pen(L{li:02d}->host L{host_idx:02d})")
                    actions_taken.append(f"Moved fine detail on L{li:02d} to 0.40 mm Joy Pen")

        elif tool == "update_plane_csg_or_silhouette" and medium_autonomy and lidx is not None:
            li = int(lidx)
            if 1 <= li < len(out_m) and np.any(out_m[li] > 0):
                m_cur_b = out_m[li] > 0
                orig_area = float(m_cur_b.sum())
                # Skip redundant re-smoothing when layer already has zero thin <0.85 mm peel pinches
                # (prevents repeated morphological passes from turning crisp cabin/shoji windows into rounded blobs!).
                r_chk = max(1, int(round(0.42 * float(ppm))))
                k_chk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_chk + 1, 2 * r_chk + 1))
                opened_chk = cv2.morphologyEx(m_cur_b.astype(np.uint8), cv2.MORPH_OPEN, k_chk) > 0
                pinch_frac = float((m_cur_b & (~opened_chk)).sum()) / max(orig_area, 1.0)
                min_pinch_frac = 0.035 if float(ppm) <= 6.0 else 0.008
                if pinch_frac < min_pinch_frac:
                    continue
                touches_any = bool(
                    m_cur_b[0, :].any() or m_cur_b[-1, :].any() or m_cur_b[:, 0].any() or m_cur_b[:, -1].any()
                )
                is_centered_piece = (li not in out_mp) and (not touches_any)
                cond = condition_organic_silhouette_16ppm(
                    m_cur_b,
                    w_mm=w_mm,
                    h_mm=h_mm,
                    src_ppm=float(ppm),
                    target_ppm=16.0,
                    min_neck_mm=0.95,
                    anchor_to_bottom_or_frame=(not is_centered_piece),
                    allow_applique_islands=(li in out_mp),
                    fill_hex=out_c[li],
                    name=f"L{li:02d}_Reconditioned",
                )
                new_mask = cond.get("mask")
                if (
                    isinstance(new_mask, np.ndarray)
                    and new_mask.shape == out_m[li].shape
                    and new_mask.any()
                    and float(new_mask.sum()) >= 0.82 * orig_area
                ):
                    out_m[li] = new_mask
                    autonomy_applied.append(f"update_plane_csg_or_silhouette(L{li:02d})")
                    actions_taken.append(f"Reconditioned L{li:02d} via 16-ppm SDF cubic Bezier smoothing")

        elif tool == "plan_hybrid_storyboard" and medium_autonomy:
            promote_idxs = params.get("promote_layers") or []
            if isinstance(promote_idxs, list):
                prom_cnt = 0
                for pi in promote_idxs:
                    if (
                        isinstance(pi, int)
                        and 1 <= pi <= max_editable_idx
                        and out_b[pi] == "FLAT_GLUE"
                        and _can_safely_promote_foam(pi, out_b)
                    ):
                        out_b[pi] = "FOAM_TAPE"
                        prom_cnt += 1
                if prom_cnt > 0:
                    autonomy_applied.append(f"plan_hybrid_storyboard({prom_cnt}_layers)")
                    actions_taken.append(f"Updated hybrid storyboard depth plan for {prom_cnt} layer(s)")

        elif tool == "adjust_layer_count" and medium_autonomy and len(out_m) > MIN_LAYERS:
            delta = int(params.get("delta", -1))
            if delta < 0 and len(out_m) > MIN_LAYERS and max_editable_idx >= 2:
                # Prefer dropping duplicate-swatch or non-hero middle/background layers (smallest visible area);
                # NEVER drop an unframed centered focal hero sheet (not touching edges, FOAM_TAPE, non-MP).
                color_counts: Dict[str, int] = {}
                for i_cc in range(0, max_editable_idx + 1):
                    hx_cc = str(out_c[i_cc]).upper() if i_cc < len(out_c) else ""
                    color_counts[hx_cc] = color_counts.get(hx_cc, 0) + 1
                occ = np.zeros_like(out_m[0], dtype=bool)
                dup_cands: List[Tuple[int, int, int]] = []
                non_hero_cands: List[Tuple[int, int]] = []
                for idx_c in range(len(out_m) - 1, 0, -1):
                    mk_c = out_m[idx_c] > 0
                    va = int((mk_c & (~occ)).sum())
                    occ |= mk_c
                    if 1 <= idx_c <= max(1, max_editable_idx - 1):
                        touches_any_edge = bool(
                            mk_c[0, :].any()
                            or mk_c[-1, :].any()
                            or mk_c[:, 0].any()
                            or mk_c[:, -1].any()
                        )
                        is_centered_hero = bool(
                            mk_c.any()
                            and (not touches_any_edge)
                            and out_b[idx_c] == "FOAM_TAPE"
                            and idx_c not in out_mp
                        )
                        if is_centered_hero:
                            continue
                        hx_c = str(out_c[idx_c]).upper() if idx_c < len(out_c) else ""
                        if color_counts.get(hx_c, 0) > 1:
                            prio = 0 if (out_b[idx_c] == "FLAT_GLUE" or idx_c in out_mp) else 1
                            dup_cands.append((prio, va, idx_c))
                        else:
                            non_hero_cands.append((va, idx_c))
                drop_idx: Optional[int] = None
                if dup_cands:
                    drop_idx = min(dup_cands)[2]
                elif non_hero_cands:
                    drop_idx = min(non_hero_cands)[1]
                if drop_idx is None:
                    continue
                out_m.pop(drop_idx)
                out_c.pop(drop_idx)
                out_b.pop(drop_idx)
                out_mp = {i if i < drop_idx else i - 1 for i in out_mp if i != drop_idx}
                new_out_p: List[Dict[str, Any]] = []
                for p in out_p:
                    if p.get("host_layer_idx") is None or int(p["host_layer_idx"]) == drop_idx:
                        continue
                    app_li = p.get("applique_layer_idx")
                    if bool(p.get("is_placement_guide")) and app_li is not None:
                        if int(app_li) == drop_idx:
                            continue
                        app_li = int(app_li) - 1 if int(app_li) > drop_idx else int(app_li)
                    pc = dict(p)
                    pc["host_layer_idx"] = int(p["host_layer_idx"]) - 1 if int(p["host_layer_idx"]) > drop_idx else int(p["host_layer_idx"])
                    if app_li is not None:
                        pc["applique_layer_idx"] = app_li
                    new_out_p.append(pc)
                out_p = new_out_p
                max_editable_idx = len(out_m) - int(protect_top_layers) - 1
                autonomy_applied.append(f"adjust_layer_count(dropped_L{drop_idx:02d})")
                actions_taken.append(f"Adjusted layer count to {len(out_m)} layers")

        elif tool == "re_stage_adaptation" and medium_autonomy:
            note_txt = str(params.get("notes") or mut.get("reason") or "Re-stage solid hero silhouettes and depth ordering.").strip()
            autonomy_applied.append("re_stage_adaptation")
            actions_taken.append(f"Requested upstream adaptation re-stage: {note_txt[:140]}")

    return {
        "masks": out_m,
        "colors": out_c,
        "bondings": out_b,
        "pen_draw_paths": out_p,
        "multipiece_layer_indices": sorted(out_mp),
        "autonomy_applied": autonomy_applied,
        "actions_taken": actions_taken,
    }


def run_swarm_round(
    spec: CraftSpec,
    round_idx: int,
    masks: List[np.ndarray],
    colors: List[str],
    bondings: List[str],
    pen_draw_paths: List[Dict[str, Any]],
    multipiece_indices: List[int],
    foam_adv: Dict[str, Any],
    stack_adv: Dict[str, Any],
    cut_adv: Dict[str, Any],
    preview_png: Optional[Path] = None,
    contact_sheet_png: Optional[Path] = None,
    ppm: float = 5.0,
    w_mm: float = 127.0,
    h_mm: float = 177.8,
    api_key: Optional[str] = None,
    transport: Optional[Any] = None,
    protect_top_layers: int = 0,
) -> Dict[str, Any]:
    """Run active sliding-scale personas (1..4) concurrently, then Director surgical mutations."""
    t0 = time.perf_counter()
    personas = active_personas_for_scale(spec.swarm_personas)
    caps = detect_gemini_capabilities(api_key, transport=transport)
    is_live = bool(caps.get("online") or transport is not None)
    director_model = caps.get("text_vision_model") if is_live else None
    fast_model = (caps.get("fast_critic_model") or director_model) if is_live else None

    critiques: List[Dict[str, Any]] = []
    futures = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        if "spirit_critic" in personas:
            futures.append(pool.submit(
                _run_spirit_critic, spec, round_idx, preview_png, contact_sheet_png,
                stack_adv, cut_adv, api_key, director_model, transport,
            ))
        if "craft_architect" in personas:
            futures.append(pool.submit(
                _run_craft_architect, spec, foam_adv, stack_adv, api_key, fast_model, transport,
            ))
        if "cricut_specialist" in personas:
            futures.append(pool.submit(
                _run_cricut_specialist, cut_adv, api_key, fast_model, transport,
            ))
        for fut in futures:
            critiques.append(fut.result())

    eff_pen = bool(spec.enable_pen_accents or prompt_requests_pen_accents(spec.prompt, spec.adaptation_notes))
    mutations, director_llm = _director_synthesize_mutations(
        spec, round_idx, critiques, foam_adv, stack_adv, cut_adv, api_key, director_model, transport,
        masks=masks, colors=colors, bondings=bondings,
        multipiece_indices=multipiece_indices, ppm=ppm,
        protect_top_layers=protect_top_layers,
        preview_png=preview_png, contact_sheet_png=contact_sheet_png,
        enable_pen_accents=eff_pen,
    )
    mut_res = apply_director_mutations(
        mutations, masks, colors, bondings, pen_draw_paths, multipiece_indices,
        ppm=ppm, w_mm=w_mm, h_mm=h_mm, medium_autonomy=bool(spec.medium_autonomy),
        protect_top_layers=protect_top_layers,
        enable_pen_accents=eff_pen,
        mode=spec.mode,
        style_profile=str(getattr(spec, "style_profile", "classic") or "classic"),
        zone_foam_mm=float(getattr(spec, "zone_foam_mm", 0.80) or 0.80),
    )

    spirit = next((c for c in critiques if c.get("persona") == "spirit_critic"), None)
    critic_score = float(spirit["score"]) if spirit is not None else (9.0 if stack_adv.get("peel_ok") and foam_adv.get("parallax_ok") else 7.5)
    critic_passed = bool(spirit["passed"]) if spirit is not None else bool(stack_adv.get("peel_ok") and foam_adv.get("parallax_ok"))
    critic_passed = bool(critic_passed and critic_score >= 7.0)

    physics_warnings: List[str] = []
    if not foam_adv.get("parallax_ok", True):
        physics_warnings.append(f"parallax_z_levels={foam_adv.get('distinct_foam_z_levels')}")
    if not stack_adv.get("peel_ok", True):
        physics_warnings.append(f"peel_pinches={stack_adv.get('total_pinches')},floating={stack_adv.get('floating_island_layers')}")
    if float(cut_adv.get("est_cut_min", 0.0)) > 35.0:
        physics_warnings.append(f"est_cut_min={cut_adv.get('est_cut_min')}")

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
    return {
        "personas_consulted": personas,
        "critiques": critiques,
        "mutations": mutations,
        "critic_score": critic_score,
        "critic_passed": critic_passed,
        "physics_warnings": physics_warnings,
        "elapsed_ms": elapsed_ms,
        "gemini_capabilities": caps,
        "used_llm": director_llm or any(c.get("used_llm") for c in critiques),
        **mut_res,
    }
