"""Track 2 Round 3 Continuous R&D Tournament: Control vs Theories G (Hybrid), H (Bold Stencil), I (Art-Nouveau Sunburst)."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts import CraftSpec  # noqa: E402
from qa.gate import certify_bundle_10point, run_wasm_single  # noqa: E402
from research_tournament.benchmark import (  # noqa: E402
    BENCHMARK_CASES,
    SAMPLES_DIR,
    compute_de_metrics,
    compute_ocr_preserved,
    run_vision_metrics,
)
from vendor.py.assembly_guide_v2 import compute_human_foam_placements  # noqa: E402
from vendor.py.cardstock_swatches_v2 import match_real_cardstock_72  # noqa: E402
from vendor.py.converters import (  # noqa: E402
    ChromaFocalLockConverter,
    V8PeelHardenedConverter,
    _chroma_boosted_prequantize,
    compress_stack_detail_preserving,
)
from vendor.py.custom_frames_v2 import apply_shadowbox_frame_v2  # noqa: E402
from vendor.py.geom_ops import _keep_largest_cc  # noqa: E402
from vendor.py.exact_frame_fit_v2 import compile_exact_scale_svg_v2  # noqa: E402
from vendor.py.layer_budget_optimizer import compute_saliency_weights  # noqa: E402
from vendor.py.preview_renderer import render_led_backlight_v2  # noqa: E402
from vendor.py.ornate_frame_filigree import inject_frame_filigree  # noqa: E402
from vendor.py.peel_integrity_hardener import compile_and_certify_peel_safe_svg, harden_stack_for_mat_peel  # noqa: E402
from vendor.py.r19_certifier_v8 import render_25d_cardstock_v8  # noqa: E402
from vendor.py.registration_and_export import add_registration_pinholes, format_cricut_layer_names  # noqa: E402
from vendor.py.svg_drag_blade_hardener import harden_svg_for_drag_blade  # noqa: E402
from vendor.py.universal_text_protection import weld_unified_banner_onto_craft  # noqa: E402

RESULTS_R3_DIR = REPO_ROOT / "research_tournament" / "results_r3"
BUNDLES_R3_DIR = RESULTS_R3_DIR / "bundles"

R3_THEORIES = [
    ("control_v8", "Control (V8 Peel-Hardened)"),
    ("theory_g_chroma_contour", "Theory G (Chroma + Stepped Contour)"),
    ("theory_h_vivid_rim_boost", "Theory H (Warm-Glow Rim & Highlight)"),
    ("theory_i_art_nouveau_sky", "Theory I (Art-Nouveau Sunburst Sky)"),
]


def _carve_art_nouveau_sunburst(
    masks: List[np.ndarray],
    img_rgb: np.ndarray,
    ppm: float,
    pad_px: int,
    text_boxes: List[Dict[str, Any]],
) -> List[np.ndarray]:
    """Carve a symmetrical radiating Art-Nouveau sunburst arc lattice into quiet upper sky planes."""
    out = [m.copy() for m in masks]
    H, W = out[0].shape
    in_h, in_w = max(1, H - 2 * pad_px), max(1, W - 2 * pad_px)
    gray = cv2.cvtColor(cv2.resize(img_rgb, (in_w, in_h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    low_grad = np.zeros((H, W), dtype=bool)
    low_grad[pad_px:pad_px + in_h, pad_px:pad_px + in_w] = cv2.GaussianBlur(grad, (11, 11), 0) < 12.0

    margin = max(12, int(round(16.0 * ppm)) + pad_px)
    roi = np.zeros((H, W), dtype=bool)
    sky_end = min(H - margin, int(round(0.42 * H)))
    if sky_end > margin and W > 2 * margin:
        roi[margin:sky_end, margin:W - margin] = True
    tpad = int(round(6.0 * ppm))
    for tb in text_boxes or []:
        if "bbox_px" in tb:
            x1, y1, x2, y2 = tb["bbox_px"]
            roi[max(0, y1 + pad_px - tpad):min(H, y2 + pad_px + tpad), max(0, x1 + pad_px - tpad):min(W, x2 + pad_px + tpad)] = False

    web_px = max(3, int(round(2.4 * ppm)))
    k_web = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * web_px + 1, 2 * web_px + 1))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(1.1 * ppm)) | 1),) * 2)
    occ = np.zeros((H, W), dtype=bool)

    for k in range(len(out) - 1, 0, -1):
        vis = out[k] & (~occ) & roi & low_grad
        occ |= out[k]
        if float(vis.sum()) / (ppm * ppm) < 320.0:
            continue
        safe = cv2.erode(vis.astype(np.uint8), k_web, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        if not safe.any():
            continue
        cx, cy = W * 0.5, H * 0.44
        placed = np.zeros((H, W), dtype=bool)
        count = 0
        # Radiating symmetrical rays at 2 concentric arc rings
        for ring_mm in (22.0, 34.0):
            r_px = ring_mm * ppm
            for deg in (-60, -40, -20, 0, 20, 40, 60):
                rad = np.deg2rad(deg - 90.0)
                px = int(round(cx + r_px * np.cos(rad)))
                py = int(round(cy + r_px * np.sin(rad)))
                if not (0 <= px < W and 0 <= py < H) or not safe[py, px]:
                    continue
                motif = np.zeros((H, W), dtype=np.uint8)
                ax = max(3, int(round(3.2 * ppm)))
                ay = max(2, int(round(1.25 * ppm)))
                cv2.ellipse(motif, (px, py), (ax, ay), float(deg - 90.0), 0, 360, 1, -1)
                mb = motif > 0
                if (mb & (~safe)).any():
                    continue
                if placed.any() and ((cv2.dilate(placed.astype(np.uint8), k_web) > 0) & mb).any():
                    continue
                cand = out[k] & (~(placed | mb))
                if cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)[0] != 2:
                    continue
                if cv2.connectedComponents(cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, k_open), connectivity=8)[0] != 2:
                    continue
                placed |= mb
                count += 1
        if count > 0:
            out[k] = out[k] & (~placed)
            break
    return out


def _apply_stepped_contour_offset(masks: List[np.ndarray], ppm: float, step_mm: float = 0.75) -> List[np.ndarray]:
    """Add crisp stepped contour-offset relief on midground shadowbox/diecut silhouettes (Theory G)."""
    out = [m.copy() for m in masks]
    if len(out) < 4:
        return out
    r_px = max(1, int(round(step_mm * ppm)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))
    # Expand L01 slightly beneath L02..end inside L00 for crisp stepped shadowband depth
    for i in (1, 2):
        if i < len(out) - 1:
            dil = cv2.dilate(out[i].astype(np.uint8), k) > 0
            out[i] = _keep_largest_cc(dil & out[0])
    return out


def _boost_warm_highlights(img_rgb: np.ndarray) -> np.ndarray:
    """Boost warm glowing highlights (lanterns, sunset, cabin windows) while keeping dark ink crisp (Theory H)."""
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_star = lab[..., 0] * (100.0 / 255.0)
    a_c = lab[..., 1] - 128.0
    b_c = lab[..., 2] - 128.0
    warm_mask = np.clip((b_c - 6.0) / 30.0, 0.0, 1.0) * np.clip((l_star - 45.0) / 45.0, 0.0, 1.0)
    lab[..., 0] = np.clip(lab[..., 0] + 10.0 * warm_mask, 0.0, 255.0)
    lab[..., 1] = np.clip(128.0 + a_c * (1.0 + 0.18 * warm_mask), 0.0, 255.0)
    lab[..., 2] = np.clip(128.0 + b_c * (1.0 + 0.22 * warm_mask), 0.0, 255.0)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def _run_r3_cell(args: Tuple[str, str, str, CraftSpec, np.ndarray, List[str]]) -> Tuple[str, str, Dict[str, Any]]:
    tid, cid, fname, spec, src_attn, expected_ocr = args
    src_rgb = cv2.cvtColor(cv2.imread(os.path.join(SAMPLES_DIR, fname)), cv2.COLOR_BGR2RGB)
    t0 = time.time()

    has_fr = spec.mode in ("shadowbox_framed", "photo_shadowbox", "led_lightbox") and bool(spec.frame_shape) and spec.frame_shape != "none"
    overhead = (1 if spec.mode == "led_lightbox" else (2 if spec.mode == "photo_shadowbox" else 3)) if has_fr else (2 if spec.custom_text else 0)
    target_int = max(3, int(spec.max_layers) - overhead)

    if tid == "control_v8":
        dec = V8PeelHardenedConverter().decompose(src_rgb, spec.mode, spec.w_mm, spec.h_mm, target_int)
    elif tid == "theory_g_chroma_contour":
        dec = ChromaFocalLockConverter().decompose(src_rgb, spec.mode, spec.w_mm, spec.h_mm, target_int)
        if spec.mode in ("shadowbox_framed", "photo_shadowbox", "diecut_cake_topper", "diecut_ornament"):
            dec["masks"] = _apply_stepped_contour_offset(dec["masks"], float(dec["ppm"]), step_mm=0.7)
    elif tid == "theory_h_vivid_rim_boost":
        work_rgb = _boost_warm_highlights(src_rgb) if spec.mode != "led_lightbox" else src_rgb
        dec = ChromaFocalLockConverter().decompose(work_rgb, spec.mode, spec.w_mm, spec.h_mm, target_int)
    elif tid == "theory_i_art_nouveau_sky":
        dec = ChromaFocalLockConverter().decompose(src_rgb, spec.mode, spec.w_mm, spec.h_mm, target_int)
        if spec.mode in ("shadowbox_framed", "photo_shadowbox", "led_lightbox"):
            dec["masks"] = _carve_art_nouveau_sunburst(dec["masks"], src_rgb, float(dec["ppm"]), int(dec.get("pad_px", 0)), dec.get("text_boxes", []))
    else:
        raise ValueError(tid)

    ppm = float(dec["ppm"])
    pad_px = int(dec.get("pad_px", 0))
    masks, cols, bondings, pens = dec["masks"], dec["colors"], dec["bondings"], dec.get("pen_draw_paths", [])
    prot = [
        (tb["bbox_px"][0] + pad_px, tb["bbox_px"][1] + pad_px, tb["bbox_px"][2] + pad_px, tb["bbox_px"][3] + pad_px)
        for tb in dec.get("text_boxes", []) if "bbox_px" in tb
    ]
    masks, cols, bondings, pens, _ = harden_stack_for_mat_peel(
        masks, cols, bondings, ppm, pen_draw_paths=pens,
        min_neck_mm=(1.2 if spec.mode == "led_lightbox" else 1.4),
        protect_bboxes_px=(prot if spec.mode in ("shadowbox_framed", "photo_shadowbox") else None),
    )

    pinned = 0
    pin_centers = []
    tw, th = float(dec["target_w_mm"]), float(dec["target_h_mm"])
    if spec.mode in ("diecut_cake_topper", "diecut_ornament") and spec.custom_text:
        b = weld_unified_banner_onto_craft(
            {"masks": masks, "colors": cols, "bondings": bondings, "ppm": ppm, "target_w_mm": tw, "target_h_mm": th},
            spec.custom_text,
        )
        masks, cols, bondings, pens = b["masks"], b["colors"], b["bondings"], b.get("pen_draw_paths", pens)
        pinned = int(b.get("banner_layers_pinned", 2))
    elif has_fr:
        if spec.mode == "led_lightbox":
            masks, cols, bondings, pin_centers = apply_shadowbox_frame_v2(
                masks, cols, bondings, ppm, pad_px, shape=spec.frame_shape or "arch",
                n_bevel_steps=0, frame_swatch_hexes=(cols[0],),
            )
        else:
            n_bevel = 1 if spec.mode == "photo_shadowbox" else 2
            f_hex = ("#DDD0B8", "#1B3644", "#EFE3C8") if (spec.filigree_style not in ("", "none", None) and n_bevel >= 2) else ("#1B3644", "#EFE3C8") if spec.filigree_style not in ("", "none", None) else ("#EFE3C8", "#DDD0B8", "#EDE4D3")
            masks, cols, bondings, pin_centers = apply_shadowbox_frame_v2(
                masks, cols, bondings, ppm, pad_px, shape=spec.frame_shape or "arch",
                n_bevel_steps=n_bevel, frame_swatch_hexes=f_hex, text_boxes=dec.get("text_boxes", []), text_margin_mm=5.5,
            )
            if spec.filigree_style not in ("", "none", None):
                masks[-1], _ = inject_frame_filigree(
                    masks[-1], ppm, style=spec.filigree_style, pin_centers_mm=pin_centers,
                    rim_margin_mm=(3.2 if spec.filigree_style == "botanical" else 4.6),
                    min_web_mm=(1.8 if spec.filigree_style == "botanical" else 2.2),
                )

    is_led = spec.mode == "led_lightbox"
    if is_led:
        swatches = [{"layer_idx": i, "orig_hex": cols[0], "swatch_name": "65lb_Warm_Ivory_LED", "swatch_hex": cols[0], "swatch_dE": 0.0} for i in range(len(masks))]
        cols_72 = [cols[0]] * len(masks)
        placements, eff_bond = compute_human_foam_placements(masks, bondings, ppm, max_dots=20)
        lnames = [f"L{i:02d}_{'Base' if i==0 else 'LED'}_Warm_Ivory" for i in range(len(masks))]
    else:
        swatches = match_real_cardstock_72(cols)
        cols_72 = [s["swatch_hex"] for s in swatches]
        placements, eff_bond = compute_human_foam_placements(masks, bondings, ppm, max_dots=20)
        lnames = format_cricut_layer_names(swatches, eff_bond)

    bdir = BUNDLES_R3_DIR / tid / cid
    bdir.mkdir(parents=True, exist_ok=True)
    raw_svg = str(bdir / "_raw.svg")
    hard_svg = str(bdir / "cricut_joy_xtra.svg")
    png_25d = str(bdir / "preview_25d.png")

    stack_stub = {
        "masks": masks, "colors": cols_72, "layer_names": lnames, "bondings": eff_bond,
        "pen_draw_paths": pens, "ppm": ppm,
    }
    _, fb = compile_and_certify_peel_safe_svg(stack_stub, raw_svg, hard_svg, tw, th, min_neck_mm=1.0, max_feedback_passes=2, protect_bboxes_px=prot)
    masks = stack_stub["masks"]
    if fb > 0:
        placements, eff_bond = compute_human_foam_placements(masks, eff_bond, ppm, max_dots=20)
        lnames = [f"L{i:02d}_{'Base' if i==0 else 'LED'}_Warm_Ivory" for i in range(len(masks))] if is_led else format_cricut_layer_names(swatches, eff_bond)
        stack_stub["bondings"] = eff_bond
        stack_stub["layer_names"] = lnames
        compile_exact_scale_svg_v2(stack_stub, raw_svg, tw, th)
        harden_svg_for_drag_blade(raw_svg, hard_svg)

    expect_pen = len({(int(p.get("host_layer_idx", -1)), str(p.get("color", "")).upper()) for p in pens})
    check_m = masks[:-1] if (pinned > 0 and len(masks) > 1) else masks
    max_p = max(int(cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), connectivity=8)[0] - 1) for m in check_m)
    wasm_row = run_wasm_single(hard_svg, expect_pen, target_w_mm=tw, target_h_mm=th)
    qa10 = certify_bundle_10point(
        hard_svg, placements, max_p, tw, th, layers=len(masks), expect_pen=expect_pen,
        wasm_row=wasm_row, masks=masks, pen_draw_paths=pens, ppm=ppm, pinned_tail=pinned,
    )

    # Seal display pinholes before rendering 2.5D preview
    disp_m = [m.copy() for m in masks]
    if pin_centers:
        r_s = max(2, int(round(1.3 * ppm)))
        H_m, W_m = disp_m[0].shape
        for dm in disp_m:
            for px_mm, py_mm in pin_centers:
                cx_p, cy_p = int(round(px_mm * ppm)), int(round(py_mm * ppm))
                if 0 <= cx_p < W_m and 0 <= cy_p < H_m:
                    cv2.circle(dm.view(np.uint8), (cx_p, cy_p), r_s, 1, -1)

    r25_img = render_led_backlight_v2(disp_m, ppm, led_rgb=(255, 205, 125)) if is_led else render_25d_cardstock_v8(disp_m, cols_72, eff_bond, ppm, pen_draw_paths=pens, include_pen=True)
    cv2.imwrite(png_25d, cv2.cvtColor(r25_img, cv2.COLOR_RGB2BGR))
    elapsed_s = round(time.time() - t0, 2)

    eval_mask = None
    if spec.mode in ("shadowbox_framed", "photo_shadowbox") and has_fr:
        c_rgb = np.median(r25_img[:8, :8].reshape(-1, 3), axis=0)
        H_r, W_r = r25_img.shape[:2]
        bg_l = (np.linalg.norm(r25_img.astype(np.float32) - c_rgb.astype(np.float32), axis=2) < 28.0).astype(np.uint8)
        ff = bg_l.copy()
        cv2.floodFill(ff, np.zeros((H_r + 2, W_r + 2), np.uint8), (0, 0), 2)
        eval_mask = ff != 2

    mean_de, hero_de, _ = compute_de_metrics(src_rgb, r25_img, src_attn, pad_px=pad_px, mode=spec.mode, eval_mask=eval_mask)
    _, render_ocr = run_vision_metrics(r25_img)
    ocr_pres = compute_ocr_preserved(expected_ocr, render_ocr)

    return tid, cid, {
        "layers": len(masks),
        "max_layers_budget": int(spec.max_layers),
        "mean_dE_all": mean_de,
        "hero_dE": hero_de,
        "vision_ocr_preserved": ocr_pres,
        "cut_time_min": float(qa10["metrics"]["total_est_min"]),
        "svg_kb": float(qa10["metrics"]["svg_kb"]),
        "qa_score": qa10["score"],
        "qa_pass": qa10["overall"] == "PASS",
        "wasm_pass": bool(wasm_row["pass"]),
        "runtime_s": elapsed_s,
        "preview_png": png_25d,
    }


def _build_r3_plate(results: Dict[str, Dict[str, Any]], out_png: str) -> None:
    cw, ch, pad, hdr_h, lbl_w = 340, 396, 16, 92, 175
    cols = 1 + len(R3_THEORIES)
    rows = len(BENCHMARK_CASES)
    canvas = Image.new("RGB", (lbl_w + cols * (cw + pad) + pad, hdr_h + rows * (ch + pad) + pad), (20, 22, 28))
    d = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
        fs = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 13)
        fm = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 12)
    except Exception:
        ft = fs = fm = ImageFont.load_default()
    d.text((16, 16), "Cardstock Studio — Track 2 Round 3 Continuous Theory R&D (Control vs Theories G, H, I)", fill=(245, 248, 252), font=ft)
    d.text((lbl_w + pad, 62), "Source", fill=(200, 206, 218), font=fs)
    for ti, (_, tlabel) in enumerate(R3_THEORIES):
        d.text((lbl_w + pad + (ti + 1) * (cw + pad), 62), tlabel, fill=(235, 240, 248), font=fs)
    for ri, (cid, fname, spec) in enumerate(BENCHMARK_CASES):
        y0 = hdr_h + ri * (ch + pad)
        d.text((16, y0 + 18), f"{cid}\n{spec.mode}", fill=(225, 232, 242), font=fs)
        sim = Image.open(os.path.join(SAMPLES_DIR, fname)).convert("RGB")
        sim.thumbnail((cw - 10, cw - 10))
        canvas.paste(sim, (lbl_w + pad + (cw - sim.width) // 2, y0 + (cw - sim.height) // 2))
        for ti, (tid, _) in enumerate(R3_THEORIES):
            row = results[tid][cid]
            x0 = lbl_w + pad + (ti + 1) * (cw + pad)
            im = Image.open(row["preview_png"]).convert("RGB")
            im.thumbnail((cw - 10, cw - 10))
            canvas.paste(im, (x0 + (cw - im.width) // 2, y0 + (cw - im.height) // 2))
            ok = row["qa_pass"] and row["wasm_pass"]
            d.text((x0 + 4, y0 + cw + 4), f"QA:{row['qa_score']} WASM:{'PASS' if row['wasm_pass'] else 'FAIL'} L={row['layers']}/{row['max_layers_budget']}", fill=((110, 238, 162) if ok else (255, 110, 110)), font=fm)
            d.text((x0 + 4, y0 + cw + 22), f"err={row['mean_dE_all']} hero={row['hero_dE']} OCR={row['vision_ocr_preserved']} {row['cut_time_min']}m", fill=(205, 212, 222), font=fm)
    canvas.save(out_png, optimize=True)


def main() -> None:
    RESULTS_R3_DIR.mkdir(parents=True, exist_ok=True)
    src_cache: Dict[str, Tuple[np.ndarray, List[str]]] = {}
    for cid, fname, spec in BENCHMARK_CASES:
        rgb = cv2.cvtColor(cv2.imread(os.path.join(SAMPLES_DIR, fname)), cv2.COLOR_BGR2RGB)
        attn, ocr = run_vision_metrics(rgb)
        if spec.custom_text and spec.custom_text not in ocr:
            ocr = list(ocr) + [spec.custom_text]
        src_cache[cid] = (attn, ocr)

    tasks = [(tid, cid, fname, spec, src_cache[cid][0], src_cache[cid][1]) for tid, _ in R3_THEORIES for cid, fname, spec in BENCHMARK_CASES]
    print(f"Launching {len(tasks)} Round-3 R&D tournament tasks across 2 workers...", flush=True)
    results: Dict[str, Dict[str, Any]] = {tid: {} for tid, _ in R3_THEORIES}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for fut in as_completed([pool.submit(_run_r3_cell, t) for t in tasks]):
            tid, cid, row = fut.result()
            results[tid][cid] = row
            print(f"  [{tid} | {cid}] QA={row['qa_score']} WASM={'PASS' if row['wasm_pass'] else 'FAIL'} L={row['layers']} | err={row['mean_dE_all']} hero={row['hero_dE']} OCR={row['vision_ocr_preserved']} ({row['runtime_s']}s)", flush=True)

    summary = []
    for tid, tlabel in R3_THEORIES:
        rows = [results[tid][cid] for cid, _, _ in BENCHMARK_CASES]
        ocr_rows = [r for r in rows if r["vision_ocr_preserved"] is not None]
        summary.append({
            "id": tid,
            "label": tlabel,
            "mean_dE_all": round(sum(r["mean_dE_all"] for r in rows) / len(rows), 2),
            "mean_hero_dE": round(sum(r["hero_dE"] for r in rows) / len(rows), 2),
            "mean_ocr_preserved": round(sum(float(r["vision_ocr_preserved"]) for r in ocr_rows) / max(1, len(ocr_rows)), 3),
            "mean_cut_time_min": round(sum(r["cut_time_min"] for r in rows) / len(rows), 2),
            "mean_svg_kb": round(sum(r["svg_kb"] for r in rows) / len(rows), 1),
            "qa_10_10_pass_rate": round(sum(1 for r in rows if r["qa_pass"]) / len(rows), 3),
            "wasm_pass_rate": round(sum(1 for r in rows if r["wasm_pass"]) / len(rows), 3),
            "per_sample": results[tid],
        })
    (RESULTS_R3_DIR / "leaderboard_r3.json").write_text(json.dumps({"tournament": "Track 2 Round 3", "theories": summary}, indent=2), encoding="utf-8")
    _build_r3_plate(results, str(RESULTS_R3_DIR / "tournament_r3_plate.png"))
    print("Saved Round 3 leaderboard & plate cleanly!", flush=True)


if __name__ == "__main__":
    main()
