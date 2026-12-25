"""Track 2 Parallel Image-to-Cardstock Conversion Tournament Benchmark (100% production ConverterBackend parity)."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts import CraftSpec, frame_layer_overhead  # noqa: E402
from engine.pipeline import generate_project  # noqa: E402
from qa.gate import run_wasm_single  # noqa: E402
from vendor.py.custom_frames_v2 import (  # noqa: E402
    _make_aperture_mask_v2,
    resolve_frame_aperture_params,
    resolve_min_rail_px,
)
from vendor.py.exact_frame_fit import fit_image_to_interior  # noqa: E402
from vendor.py.organic_bridge_preserver import extract_organic_hero_mask_v2  # noqa: E402
from vendor.py.universal_text_protection import detect_all_vision_text_boxes  # noqa: E402

VISION_CLI = str(REPO_ROOT / "vendor" / "bin" / "vision_saliency_cli")
SAMPLES_DIR = str(REPO_ROOT / "samples")
RESULTS_DIR = str(Path(__file__).resolve().parent / "results")
BUNDLES_DIR = os.path.join(RESULTS_DIR, "bundles")

BENCHMARK_CASES: List[Tuple[str, str, CraftSpec]] = [
    (
        "ramen_shop",
        "ramen_shop.jpg",
        CraftSpec(
            prompt="5x7 shadowbox with scalloped frame of a cozy ramen shop at night with glowing lanterns and RAMEN HOUSE sign",
            mode="shadowbox_framed",
            w_mm=127.0,
            h_mm=177.8,
            frame_shape="scalloped",
            filigree_style="botanical",
            max_layers=14,
        ),
    ),
    (
        "astronaut_rocket",
        "astronaut_rocket.jpg",
        CraftSpec(
            prompt='6 inch astronaut riding a rocket cake topper reading "LEO IS 8!"',
            mode="diecut_cake_topper",
            w_mm=152.4,
            h_mm=152.4,
            frame_shape=None,
            filigree_style="none",
            pack_theme="Custom_72_Swatch",
            max_layers=12,
            custom_text="LEO IS 8!",
        ),
    ),
    (
        "wolf_moon_led",
        "wolf_moon_led.jpg",
        CraftSpec(
            prompt="8x8 arch LED lightbox of a howling wolf under a glowing full moon",
            mode="led_lightbox",
            w_mm=203.2,
            h_mm=203.2,
            frame_shape="arch",
            filigree_style="none",
            max_layers=7,
        ),
    ),
    (
        "mountain_cabin",
        "mountain_cabin.jpg",
        CraftSpec(
            prompt="8x8 oval photo shadowbox of a mountain cabin at sunset",
            mode="photo_shadowbox",
            w_mm=203.2,
            h_mm=203.2,
            frame_shape="oval",
            filigree_style="mandala",
            max_layers=9,
        ),
    ),
]

THEORY_SPECS = [
    ("v8_peel_hardened", "Theory A (V8 Baseline)"),
    ("chroma_focal_lock", "Theory D (Chroma Focal Lock)"),
    ("ornate_interior", "Theory B (Ornate Interior)"),
    ("object_first_saliency", "Theory C (Object-First Saliency)"),
]


_ALNUM_TOKEN_RE = re.compile(r"[A-Z0-9]+")
_VISION_MIN_CONF = 0.50


def _tokenize_ocr(texts: List[str]) -> List[str]:
    """Extract uppercase alphanumeric whole tokens [A-Z0-9]+ from OCR strings."""
    tokens: List[str] = []
    for t in texts:
        if not t:
            continue
        tokens.extend(_ALNUM_TOKEN_RE.findall(str(t).upper()))
    return tokens


def _filter_vision_texts(text_items: List[Dict[str, Any]], min_conf: float = _VISION_MIN_CONF) -> List[str]:
    """Filter Vision OCR detections by confidence (>= min_conf) and non-empty alphanumeric content."""
    out: List[str] = []
    for it in text_items:
        if not isinstance(it, dict):
            continue
        txt = str(it.get("text", "")).strip()
        if not txt or not _ALNUM_TOKEN_RE.search(txt.upper()):
            continue
        try:
            conf = float(it.get("confidence", 0.0))
        except (TypeError, ValueError):
            conf = 0.0
        if conf < float(min_conf):
            continue
        out.append(txt)
    return out


def run_vision_metrics(
    img_rgb: np.ndarray,
    *,
    min_conf: float = _VISION_MIN_CONF,
) -> Tuple[np.ndarray, List[str]]:
    """Return [0,1] Apple Vision attention map and blind, confidence-filtered full-image OCR strings."""
    H, W = img_rgb.shape[:2]
    attn = np.zeros((H, W), dtype=np.float32)
    texts: List[str] = []
    if sys.platform != "darwin" or not os.path.isfile(VISION_CLI):
        return attn, texts
    img_u8 = np.asarray(img_rgb, dtype=np.uint8)
    with tempfile.TemporaryDirectory() as td:
        p_in = os.path.join(td, "in.png")
        p_att = os.path.join(td, "att.png")
        p_js = os.path.join(td, "out.json")
        img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)
        cv2.imwrite(p_in, img_bgr)
        try:
            subprocess.run([VISION_CLI, p_in, p_att, p_js], check=True, capture_output=True, timeout=30)
            if os.path.exists(p_att):
                am = cv2.imread(p_att, cv2.IMREAD_GRAYSCALE)
                if am is not None:
                    attn = cv2.resize(am, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            if os.path.exists(p_js):
                with open(p_js, "r", encoding="utf-8") as f:
                    data = json.load(f)
                raw_items = list(data.get("text_items", data.get("ocr", [])))
                texts = _filter_vision_texts(raw_items, min_conf=min_conf)
            if not texts and max(H, W) > 0:
                scale = min(1.5, 1600.0 / float(max(H, W)))
                if scale > 1.05:
                    up_w = max(1, int(round(W * scale)))
                    up_h = max(1, int(round(H * scale)))
                    p_up = os.path.join(td, "in_up.png")
                    p_att_up = os.path.join(td, "att_up.png")
                    p_js_up = os.path.join(td, "out_up.json")
                    cv2.imwrite(p_up, cv2.resize(img_bgr, (up_w, up_h), interpolation=cv2.INTER_CUBIC))
                    subprocess.run([VISION_CLI, p_up, p_att_up, p_js_up], check=True, capture_output=True, timeout=30)
                    if os.path.exists(p_js_up):
                        with open(p_js_up, "r", encoding="utf-8") as f:
                            data_up = json.load(f)
                        raw_up = list(data_up.get("text_items", data_up.get("ocr", [])))
                        texts = _filter_vision_texts(raw_up, min_conf=min_conf)
        except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.CalledProcessError, OSError, ValueError):
            pass
    return attn, texts


def _extract_non_bg_bbox(img_rgb: np.ndarray) -> Tuple[int, int, int, int]:
    """Locate tight bounding box of non-background foreground artwork."""
    H, W = img_rgb.shape[:2]
    corner = np.median(np.vstack([img_rgb[0, :8], img_rgb[0, -8:], img_rgb[-1, :8], img_rgb[-1, -8:]]), axis=0)
    dist = np.linalg.norm(img_rgb.astype(np.float32) - corner.astype(np.float32), axis=2)
    fg = dist > 18.0
    ys, xs = np.where(fg)
    if len(ys) < 32:
        return 0, 0, W, H
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def build_shared_aperture_mask(
    src_rgb: np.ndarray,
    spec: CraftSpec,
    H: int,
    W: int,
    pad_px: int,
    ppm: float,
    erode_mm: float = 2.0,
) -> Optional[np.ndarray]:
    """Compute ONE deterministic analytical frame aperture mask eroded safely inward (0% frame cardstock bleed)."""
    if spec.mode not in ("shadowbox_framed", "photo_shadowbox", "led_lightbox"):
        return None
    if not spec.frame_shape or spec.frame_shape == "none":
        return None
    in_h, in_w = max(1, H - 2 * pad_px), max(1, W - 2 * pad_px)
    tbs: List[Dict[str, Any]] = []
    if spec.mode in ("shadowbox_framed", "photo_shadowbox"):
        fitted = fit_image_to_interior(src_rgb, float(in_w) / float(ppm), float(in_h) / float(ppm), ppm=ppm)
        tbs = detect_all_vision_text_boxes(fitted, [])
    n_bevel = 0 if spec.mode == "led_lightbox" else max(
        0, frame_layer_overhead(spec.mode, spec.frame_shape, spec.custom_text) - 1
    )
    base_expand_mm, _ = resolve_frame_aperture_params(
        H, W, pad_px, ppm, shape=spec.frame_shape,
        n_bevel_steps=n_bevel, bevel_step_mm=2.2,
        clamp_interior=(spec.mode == "led_lightbox"),
    )
    ap = _make_aperture_mask_v2(
        H, W, pad_px, ppm, shape=spec.frame_shape, expand_mm=base_expand_mm,
        text_boxes=tbs if tbs else None, text_margin_mm=5.5,
    )
    min_rail_px = resolve_min_rail_px(H, W, pad_px, ppm)
    ap[:min_rail_px, :] = False
    ap[H - min_rail_px:, :] = False
    ap[:, :min_rail_px] = False
    ap[:, W - min_rail_px:] = False
    if erode_mm > 0.0:
        r_px = max(1, int(round(erode_mm * float(ppm))))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))
        ap = cv2.erode(ap.astype(np.uint8), ker) > 0
    return ap


def compute_de_metrics(
    src_rgb: np.ndarray,
    r25_img: np.ndarray,
    src_attn: np.ndarray,
    pad_px: int = 0,
    mode: str = "shadowbox_framed",
    eval_mask: Optional[np.ndarray] = None,
    ppm: float = 5.0,
    diecut_inner_halo_mask: Optional[np.ndarray] = None,
    has_custom_banner: bool = False,
    hero_shift_dx_px: int = 0,
    hero_shift_dy_px: int = 0,
    interior_ppm: Optional[float] = None,
    eyelet_shift_y_px: int = 0,
) -> Tuple[float, float, int]:
    """Compute strictly aligned, mode-appropriate artwork fidelity and exact scored pixel count (0% bias/bleed)."""
    if mode == "led_lightbox":
        # Align source and render on the exact same fitted interior coordinates strictly inside the arch aperture!
        H, W = r25_img.shape[:2]
        in_h = max(1, H - 2 * pad_px)
        in_w = max(1, W - 2 * pad_px)
        r_in = r25_img[pad_px:pad_px + in_h, pad_px:pad_px + in_w] if pad_px > 0 else r25_img
        s_in = fit_image_to_interior(src_rgb, float(in_w) / float(ppm), float(in_h) / float(ppm), ppm=ppm)
        if s_in.shape[:2] != (in_h, in_w):
            s_in = cv2.resize(s_in, (in_w, in_h), interpolation=cv2.INTER_AREA)

        # Aspect-preserving attention alignment matching fit_image_to_interior exactly
        ih, iw = src_rgb.shape[:2]
        sc = min(in_w / float(iw), in_h / float(ih))
        nw, nh = max(1, int(round(iw * sc))), max(1, int(round(ih * sc)))
        ox, oy = (in_w - nw) // 2, (in_h - nh) // 2
        a_in = np.zeros((in_h, in_w), dtype=np.float32)
        a_in[oy:oy + nh, ox:ox + nw] = cv2.resize(src_attn, (nw, nh), interpolation=cv2.INTER_LINEAR)

        if eval_mask is not None and eval_mask.shape == (H, W):
            roi = eval_mask[pad_px:pad_px + in_h, pad_px:pad_px + in_w]
        else:
            roi = np.ones((in_h, in_w), dtype=bool)
        if int(roi.sum()) < 64:
            roi = np.ones((in_h, in_w), dtype=bool)

        g_src = cv2.cvtColor(s_in, cv2.COLOR_RGB2GRAY).astype(np.float32)
        g_ren = cv2.cvtColor(r_in, cv2.COLOR_RGB2GRAY).astype(np.float32)
        s_lo, s_hi = float(np.percentile(g_src[roi], 2)), float(np.percentile(g_src[roi], 98))
        r_lo, r_hi = float(np.percentile(g_ren[roi], 2)), float(np.percentile(g_ren[roi], 98))
        g_src_n = 100.0 * (g_src - s_lo) / max(1.0, s_hi - s_lo)
        g_ren_n = 100.0 * (g_ren - r_lo) / max(1.0, r_hi - r_lo)
        diff = np.abs(np.clip(g_src_n, 0, 100) - np.clip(g_ren_n, 0, 100))
        weights = (1.0 + 3.0 * np.clip(a_in, 0.0, 1.0)) * roi.astype(np.float32)
        return (
            round(float(diff[roi].mean()), 2),
            round(float((diff * weights).sum() / max(float(weights.sum()), 1e-6)), 2),
            int(roi.sum()),
        )

    if mode in ("diecut_cake_topper", "diecut_ornament"):
        # Shared deterministic source-foreground ROI (identical canonical grid & pixel count across all theories!)
        fg_src, _, _, _ = extract_organic_hero_mask_v2(src_rgb)
        ys_s, xs_s = np.where(fg_src)
        sx1, sy1, sx2, sy2 = int(xs_s.min()), int(ys_s.min()), int(xs_s.max()) + 1, int(ys_s.max()) + 1
        src_c = src_rgb[sy1:sy2, sx1:sx2]
        att_c = src_attn[sy1:sy2, sx1:sx2]
        fg_c = fg_src[sy1:sy2, sx1:sx2]

        # Locate pre-banner/pre-halo hero artwork rectangle inside r25_img from the invariant 2.2mm inner halo m1:
        # assembly_guide.render_previews pads all 4 sides equally by spad = max(12, int(round(5.0 * ppm))), while
        # weld_banner / finish_diecut_halo / weld_eyelet translate interior pixels by exact (hero_shift_dx_px, hero_shift_dy_px).
        Hr, Wr = r25_img.shape[:2]
        if diecut_inner_halo_mask is not None and diecut_inner_halo_mask.any():
            spad = max(12, int(round(5.0 * float(ppm))))
            eff_dy = (
                int(hero_shift_dy_px)
                if (hero_shift_dy_px != 0 or hero_shift_dx_px != 0)
                else int(eyelet_shift_y_px)
            )
            off_x = spad + int(hero_shift_dx_px)
            off_y = spad + eff_dy
            ys_m, xs_m = np.where(diecut_inner_halo_mask)
            inset_ppm = float(ppm if interior_ppm is None else interior_ppm)
            inset_px = int(round(2.2 * inset_ppm))
            rx1 = max(0, off_x + int(xs_m.min()) + inset_px)
            ry1 = max(0, off_y + int(ys_m.min()) + inset_px)
            rx2 = min(Wr, max(rx1 + 8, off_x + int(xs_m.max()) + 1 - inset_px))
            ry2 = min(Hr, max(ry1 + 8, off_y + int(ys_m.max()) + 1 - inset_px))
            ren_c = r25_img[ry1:ry2, rx1:rx2]
        else:
            rx1, ry1, rx2, ry2 = _extract_non_bg_bbox(r25_img)
            halo_px = int(round(4.2 * float(ppm)))
            art_x1 = max(0, rx1 + halo_px)
            art_x2 = min(Wr, max(art_x1 + 8, rx2 - halo_px))
            art_y1 = max(0, ry1 + halo_px)
            art_h = max(8, int(round((art_x2 - art_x1) * (float(sy2 - sy1) / max(1.0, float(sx2 - sx1))))))
            art_y2 = min(Hr, art_y1 + art_h)
            ren_c = r25_img[art_y1:art_y2, art_x1:art_x2]

        # Canonical shared evaluation grid (fixed height=500px, exact source aspect ratio -> identical pixel count!)
        H_eval = 500
        W_eval = max(16, int(round(H_eval * float(sx2 - sx1) / max(1.0, float(sy2 - sy1)))))
        src_r = cv2.resize(src_c, (W_eval, H_eval), interpolation=cv2.INTER_AREA)
        att_r = cv2.resize(att_c, (W_eval, H_eval), interpolation=cv2.INTER_LINEAR)
        ren_r = cv2.resize(ren_c, (W_eval, H_eval), interpolation=cv2.INTER_AREA)
        hero_roi = cv2.resize(fg_c.astype(np.uint8), (W_eval, H_eval), interpolation=cv2.INTER_NEAREST) > 0
        # Slight 2px inward erosion prevents halo anti-aliasing edge from leaking into foreground score
        hero_roi = cv2.erode(hero_roi.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if has_custom_banner:
            # Exclude bottom 15% uniformly where welded banner bridge touches the bottom of the artwork
            cut_y = int(round(H_eval * 0.85))
            hero_roi[cut_y:, :] = False
        if int(hero_roi.sum()) < 64:
            hero_roi = np.ones((H_eval, W_eval), dtype=bool)

        la = cv2.cvtColor(src_r, cv2.COLOR_RGB2LAB).astype(np.float32)
        lb = cv2.cvtColor(ren_r, cv2.COLOR_RGB2LAB).astype(np.float32)
        la[..., 0] *= 100.0 / 255.0
        lb[..., 0] *= 100.0 / 255.0
        de_map = np.linalg.norm(la - lb, axis=2)
        weights = (1.0 + 3.0 * np.clip(att_r, 0.0, 1.0)) * hero_roi.astype(np.float32)
        return (
            round(float(de_map[hero_roi].mean()), 2),
            round(float((de_map * weights).sum() / max(float(weights.sum()), 1e-6)), 2),
            int(hero_roi.sum()),
        )

    # Framed shadowbox / photo_shadowbox: score strictly inside eroded shared analytical frame aperture (0% frame bleed!)
    if pad_px > 0 and r25_img.shape[0] > 2 * pad_px and r25_img.shape[1] > 2 * pad_px:
        r_work = r25_img[pad_px:-pad_px, pad_px:-pad_px]
        em = eval_mask[pad_px:-pad_px, pad_px:-pad_px] if (eval_mask is not None and eval_mask.shape == r25_img.shape[:2]) else None
    else:
        r_work = r25_img
        em = eval_mask if (eval_mask is not None and eval_mask.shape == r25_img.shape[:2]) else None

    H, W = r_work.shape[:2]
    ppm_f = max(float(ppm), 1e-6)
    src_crop = fit_image_to_interior(src_rgb, float(W) / ppm_f, float(H) / ppm_f, ppm=ppm_f)
    if src_crop.shape[:2] != (H, W):
        src_crop = cv2.resize(src_crop, (W, H), interpolation=cv2.INTER_AREA)

    # Aspect-preserving attention alignment matching fit_image_to_interior across the full visible frame aperture
    sh, sw = src_rgb.shape[:2]
    scale = min(W / float(sw), H / float(sh))
    nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    ox, oy = (W - nw) // 2, (H - nh) // 2
    att_crop = np.zeros((H, W), dtype=np.float32)
    att_crop[oy:oy + nh, ox:ox + nw] = cv2.resize(src_attn, (nw, nh), interpolation=cv2.INTER_LINEAR)
    r25_crop = r_work

    if em is not None:
        roi = em
    else:
        my, mx = max(2, int(round(H * 0.12))), max(2, int(round(W * 0.12)))
        roi = np.zeros((H, W), dtype=bool)
        roi[my:H - my, mx:W - mx] = True
    if int(roi.sum()) < 64:
        roi = np.ones((H, W), dtype=bool)

    la = cv2.cvtColor(src_crop, cv2.COLOR_RGB2LAB).astype(np.float32)
    lb = cv2.cvtColor(r25_crop, cv2.COLOR_RGB2LAB).astype(np.float32)
    la[..., 0] *= 100.0 / 255.0
    lb[..., 0] *= 100.0 / 255.0
    de_map = np.linalg.norm(la - lb, axis=2)
    weights = (1.0 + 3.0 * np.clip(att_crop, 0.0, 1.0)) * roi.astype(np.float32)
    mean_de = float(de_map[roi].mean())
    hero_de = float((de_map * weights).sum() / max(float(weights.sum()), 1e-6))
    return round(mean_de, 2), round(hero_de, 2), int(roi.sum())


def compute_ocr_preserved(expected_texts: List[str], render_texts: List[str]) -> Optional[float]:
    """Compute fraction of expected alphanumeric whole tokens preserved in render OCR (None if no expected text)."""
    expected_tokens = _tokenize_ocr(expected_texts)
    if not expected_tokens:
        return None
    remaining = Counter(_tokenize_ocr(render_texts))
    hits = 0
    for tok in expected_tokens:
        if remaining[tok] > 0:
            remaining[tok] -= 1
            hits += 1
    return round(hits / float(len(expected_tokens)), 3)


def _run_one_cell(args: Tuple[str, str, str, CraftSpec, np.ndarray, List[str]]) -> Tuple[str, str, Dict[str, Any]]:
    theory_id, cid, fname, spec_in, src_attn, expected_ocr = args
    src_rgb = cv2.cvtColor(cv2.imread(os.path.join(SAMPLES_DIR, fname)), cv2.COLOR_BGR2RGB)
    spec = CraftSpec(**{**spec_in.to_dict(), "converter_id": theory_id})

    theory_root = Path(BUNDLES_DIR) / theory_id
    cell_dir = theory_root / cid
    if cell_dir.exists():
        shutil.rmtree(cell_dir)
    theory_root.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    bundle = generate_project(
        img_rgb=src_rgb,
        spec=spec,
        projects_dir=theory_root,
        wasm_audit_fn=run_wasm_single,
        project_id=cid,
    )
    elapsed_s = round(time.time() - t0, 2)

    png_25d = str(cell_dir / "preview_25d.png")
    hard_svg = str(cell_dir / "cricut_joy_xtra.svg")
    r25_img = cv2.cvtColor(cv2.imread(png_25d), cv2.COLOR_BGR2RGB)

    pad_px = 0
    ppm_eff = 5.0
    interior_ppm = 5.0
    hero_shift_dx = 0
    hero_shift_dy = 0
    diecut_inner_halo_mask = None
    meta_p = cell_dir / "state_meta.json"
    if meta_p.is_file():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        pad_px = int(meta.get("pad_px", 0))
        ppm_eff = float(meta.get("ppm", 5.0))
        interior_ppm = float(meta.get("interior_ppm", ppm_eff))
        hero_shift_dx = int(meta.get("hero_shift_dx_px", 0))
        hero_shift_dy = int(meta.get("hero_shift_dy_px", 0))
        npz_p = cell_dir / "state_masks.npz"
        if spec.mode in ("diecut_cake_topper", "diecut_ornament") and npz_p.is_file():
            with np.load(npz_p) as npz:
                if "m1" in npz.files:
                    diecut_inner_halo_mask = npz["m1"] > 0

    # Analytical shared aperture mask eroded safely inward (identical pixels across all theories; 0% frame bleed!)
    H, W = r25_img.shape[:2]
    eval_mask = build_shared_aperture_mask(src_rgb, spec, H, W, pad_px, ppm_eff, erode_mm=2.0)

    mean_de, hero_de, scored_px = compute_de_metrics(
        src_rgb, r25_img, src_attn,
        pad_px=pad_px, mode=spec.mode, eval_mask=eval_mask, ppm=ppm_eff,
        diecut_inner_halo_mask=diecut_inner_halo_mask,
        has_custom_banner=bool((spec.custom_text or "").strip()),
        hero_shift_dx_px=hero_shift_dx,
        hero_shift_dy_px=hero_shift_dy,
        interior_ppm=interior_ppm,
    )
    _, render_ocr = run_vision_metrics(r25_img)
    ocr_pres = compute_ocr_preserved(expected_ocr, render_ocr)

    if spec.mode == "led_lightbox":
        metric_kind = "normalized_dL"
    elif spec.mode in ("diecut_cake_topper", "diecut_ornament"):
        metric_kind = "shared_source_fg_CIELAB_dE"
    else:
        metric_kind = "interior_CIELAB_dE"

    row = {
        "layers": int(bundle.layers),
        "max_layers_budget": int(spec.max_layers),
        "within_budget": int(bundle.layers) <= int(spec.max_layers),
        "mean_dE_all": mean_de,
        "hero_dE": hero_de,
        "metric_kind": metric_kind,
        "scored_pixels": int(scored_px),
        "ocr_applicable": ocr_pres is not None,
        "vision_ocr_preserved": ocr_pres,
        "source_ocr": expected_ocr,
        "render_ocr": render_ocr,
        "cut_time_min": float(bundle.est_cut_min),
        "svg_kb": float(bundle.svg_kb),
        "qa_score": bundle.qa_score,
        "qa_pass": bundle.qa_overall == "PASS",
        "wasm_pass": bool(bundle.wasm_pass),
        "runtime_s": elapsed_s,
        "svg_path": hard_svg,
        "preview_png": png_25d,
    }
    (cell_dir / "metrics.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    return theory_id, cid, row


def _load_font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_tournament_plate(
    leaderboard: Dict[str, Any],
    source_images: Dict[str, np.ndarray],
    out_path: str,
) -> None:
    """Render visual comparison contact sheet (Source vs all production ConverterBackends + fair separated metrics)."""
    col_w, img_h, cap_h, pad, header_h, row_lbl_w = 340, 340, 84, 16, 96, 180
    cell_h = img_h + cap_h
    theories = leaderboard["theories"]
    col_titles = ["Source"] + [t["label"] for t in theories]
    n_rows = len(BENCHMARK_CASES)
    n_cols = len(col_titles)

    canvas_w = row_lbl_w + n_cols * (col_w + pad) + pad
    canvas_h = header_h + n_rows * (cell_h + pad) + pad
    plate = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 24))
    draw = ImageDraw.Draw(plate)
    f_title, f_sub, f_bold, f_sm = _load_font(22), _load_font(13), _load_font(15), _load_font(12)

    draw.text((pad, 14), "Cardstock Studio — Track 2 Production Converter Tournament (Analytical Fair Scoring)", fill=(245, 247, 250), font=f_title)
    summary_parts = [
        f"{t['id']}: QA {t['qa_10_10_pass_rate']*100:.0f}% | color dE {t['mean_color_dE']:.1f} | LED dL {t['led_luminance_dL']:.1f} | OCR {t['mean_ocr_preserved']:.2f}"
        for t in theories
    ]
    draw.text((pad, 48), "   ||   ".join(summary_parts), fill=(160, 215, 255), font=f_sub)

    for ci, title in enumerate(col_titles):
        x0 = row_lbl_w + pad + ci * (col_w + pad)
        draw.text((x0 + 4, header_h - 24), title, fill=(235, 238, 245), font=f_bold)

    for ri, (cid, _, spec) in enumerate(BENCHMARK_CASES):
        y0 = header_h + ri * (cell_h + pad)
        draw.text((pad, y0 + 18), f"{cid}\n{spec.mode}\nbudget <= {spec.max_layers}L", fill=(225, 230, 240), font=f_sub)
        src_im = Image.fromarray(source_images[cid])
        src_im.thumbnail((col_w - 8, img_h - 8))
        plate.paste(src_im, (row_lbl_w + pad + (col_w - src_im.width) // 2, y0 + (img_h - src_im.height) // 2))

        for ti, t in enumerate(theories):
            row = t["per_sample"][cid]
            x0 = row_lbl_w + pad + (ti + 1) * (col_w + pad)
            im = Image.open(row["preview_png"]).convert("RGB")
            im.thumbnail((col_w - 8, img_h - 8))
            plate.paste(im, (x0 + (col_w - im.width) // 2, y0 + (img_h - im.height) // 2))
            ok = row["qa_pass"] and row["wasm_pass"]
            col = (105, 238, 158) if ok else (255, 110, 110)
            ocr_txt = f"OCR={row['vision_ocr_preserved']}" if row["vision_ocr_preserved"] is not None else "OCR=N/A"
            unit = "dL" if row["metric_kind"] == "normalized_dL" else "dE"
            draw.text((x0 + 4, y0 + img_h + 6), f"QA:{row['qa_score']} WASM:{'PASS' if row['wasm_pass'] else 'FAIL'} L={row['layers']}/{row['max_layers_budget']}", fill=col, font=f_sm)
            draw.text((x0 + 4, y0 + img_h + 24), f"{unit}={row['mean_dE_all']} hero={row['hero_dE']} {ocr_txt}", fill=(205, 212, 224), font=f_sm)
            draw.text((x0 + 4, y0 + img_h + 42), f"cut={row['cut_time_min']}m | {row['svg_kb']}KB | {row['runtime_s']}s", fill=(165, 175, 190), font=f_sm)

    plate.save(out_path, optimize=True)


def main() -> None:
    os.makedirs(BUNDLES_DIR, exist_ok=True)
    valid_ids = {tid for tid, _ in THEORY_SPECS}
    for child in Path(BUNDLES_DIR).iterdir():
        if child.is_dir() and child.name not in valid_ids:
            shutil.rmtree(child, ignore_errors=True)

    source_images: Dict[str, np.ndarray] = {}
    src_cache: Dict[str, Tuple[np.ndarray, List[str]]] = {}
    for cid, fname, spec in BENCHMARK_CASES:
        rgb = cv2.cvtColor(cv2.imread(os.path.join(SAMPLES_DIR, fname)), cv2.COLOR_BGR2RGB)
        source_images[cid] = rgb
        attn, ocr = run_vision_metrics(rgb)
        if spec.custom_text and spec.custom_text not in ocr:
            ocr = list(ocr) + [spec.custom_text]
        src_cache[cid] = (attn, ocr)

    tasks = [
        (tid, cid, fname, spec, src_cache[cid][0], src_cache[cid][1])
        for tid, _ in THEORY_SPECS
        for cid, fname, spec in BENCHMARK_CASES
    ]
    print(f"Running {len(tasks)} production-parity tournament tasks across 2 workers...", flush=True)
    results: Dict[str, Dict[str, Any]] = {tid: {} for tid, _ in THEORY_SPECS}
    with ProcessPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_run_one_cell, t) for t in tasks]
        for fut in as_completed(futs):
            tid, cid, row = fut.result()
            results[tid][cid] = row
            ocr_s = f"{row['vision_ocr_preserved']:.2f}" if row["vision_ocr_preserved"] is not None else "N/A"
            print(
                f"  [{tid} | {cid}] QA={row['qa_score']} WASM={'PASS' if row['wasm_pass'] else 'FAIL'} "
                f"L={row['layers']}/{row['max_layers_budget']} | {row['metric_kind']}={row['mean_dE_all']:.2f} "
                f"hero={row['hero_dE']:.2f} OCR={ocr_s} | cut={row['cut_time_min']}m {row['svg_kb']}KB ({row['runtime_s']}s)",
                flush=True,
            )

    summary = []
    for tid, tlabel in THEORY_SPECS:
        rows = [results[tid][cid] for cid, _, _ in BENCHMARK_CASES]
        color_rows = [r for r in rows if r["metric_kind"] != "normalized_dL"]
        led_rows = [r for r in rows if r["metric_kind"] == "normalized_dL"]
        ocr_rows = [r for r in rows if r["vision_ocr_preserved"] is not None]
        mean_color_de = round(sum(r["mean_dE_all"] for r in color_rows) / max(1, len(color_rows)), 2)
        mean_color_hero = round(sum(r["hero_dE"] for r in color_rows) / max(1, len(color_rows)), 2)
        led_dl = round(sum(r["mean_dE_all"] for r in led_rows) / max(1, len(led_rows)), 2)
        led_hero_dl = round(sum(r["hero_dE"] for r in led_rows) / max(1, len(led_rows)), 2)
        mean_ocr = round(sum(float(r["vision_ocr_preserved"]) for r in ocr_rows) / max(1, len(ocr_rows)), 3)

        summary.append({
            "id": tid,
            "label": tlabel,
            "mean_color_dE": mean_color_de,
            "mean_color_hero_dE": mean_color_hero,
            "led_luminance_dL": led_dl,
            "led_hero_dL": led_hero_dl,
            "mean_ocr_preserved": mean_ocr,
            "ocr_sample_count": len(ocr_rows),
            "mean_cut_time_min": round(sum(r["cut_time_min"] for r in rows) / len(rows), 2),
            "mean_svg_kb": round(sum(r["svg_kb"] for r in rows) / len(rows), 1),
            "qa_10_10_pass_rate": round(sum(1 for r in rows if r["qa_pass"]) / len(rows), 3),
            "wasm_pass_rate": round(sum(1 for r in rows if r["wasm_pass"]) / len(rows), 3),
            "budget_compliance_rate": round(sum(1 for r in rows if r["within_budget"]) / len(rows), 3),
            "per_sample": results[tid],
        })
    leaderboard = {
        "tournament": "Track 2 Production Converter Tournament (Analytical Fair Scoring)",
        "scoring_notes": {
            "shadowbox_framed": "Interior CIELAB dE strictly inside shared analytical frame aperture (0% frame/filigree bleed)",
            "photo_shadowbox": "Interior CIELAB dE strictly inside shared analytical frame aperture (0% frame/filigree bleed)",
            "diecut_cake_topper": "Foreground-bbox-aligned CIELAB dE over pre-banner artwork silhouette (banner plaque excluded)",
            "led_lightbox": "Normalized luminance dL (0..100 scale) aligned 1:1 to fitted interior inside shared arch aperture (reported separately from color CIELAB dE)",
            "ocr": "Mean OCR token preservation computed strictly over text-bearing samples (non-text samples marked N/A)",
        },
        "theories": summary,
    }
    lb_path = os.path.join(RESULTS_DIR, "leaderboard.json")
    with open(lb_path, "w", encoding="utf-8") as f:
        json.dump(leaderboard, f, indent=2)
    plate_path = os.path.join(RESULTS_DIR, "tournament_plate.png")
    render_tournament_plate(leaderboard, source_images, plate_path)
    print(f"Saved leaderboard: {lb_path}", flush=True)
    print(f"Saved contact sheet: {plate_path}", flush=True)


if __name__ == "__main__":
    main()
