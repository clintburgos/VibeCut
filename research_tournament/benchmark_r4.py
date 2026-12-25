"""Track 2 Round 4 Continuous R&D Tournament: Control vs Theories J (Multi-Scale Focal), K (Native 72-Swatch Medoids), L (Art-Nouveau Dual-Plane)."""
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

from contracts import CraftSpec, frame_layer_overhead  # noqa: E402
from qa.gate import run_wasm_single  # noqa: E402
from research_tournament.benchmark import (  # noqa: E402
    BENCHMARK_CASES,
    SAMPLES_DIR,
    build_shared_aperture_mask,
    compute_de_metrics,
    compute_ocr_preserved,
    run_vision_metrics,
)
from syncs.studio_syncs import STUDIO_BUS  # noqa: E402
from vendor.py.cardstock_swatches_v2 import _SW72_LAB  # noqa: E402
from vendor.py.converters import (  # noqa: E402
    V8PeelHardenedConverter,
    _chroma_boosted_prequantize,
)
from vendor.py.ornate_frame_filigree import carve_safe_interior_motifs  # noqa: E402
from vendor.py.geom_ops import _keep_largest_cc, kmeans_deterministic  # noqa: E402
from vendor.py.layer_budget_optimizer import compute_saliency_weights  # noqa: E402

RESULTS_R4_DIR = REPO_ROOT / "research_tournament" / "results_r4"
BUNDLES_R4_DIR = RESULTS_R4_DIR / "bundles"

R4_THEORIES = [
    ("control_v8", "Control (V8 Peel-Hardened)"),
    ("theory_j_multiscale_focal", "Theory J (Multi-Scale Focal Chroma)"),
    ("theory_k_native_72_medoids", "Theory K (Native 72-Swatch Medoids)"),
    ("theory_l_art_nouveau_dual", "Theory L (Focal + Art-Nouveau Relief)"),
]


def _multiscale_focal_preprocess(img_rgb: np.ndarray, k_colors: int) -> np.ndarray:
    """Apply coarse bilateral smoothing to quiet backdrop while preserving fine details on salient foreground."""
    w_sal = compute_saliency_weights(img_rgb)
    sal_norm = np.clip((w_sal - 1.0) / 3.0, 0.0, 1.0).astype(np.float32)
    sal_soft = cv2.GaussianBlur(sal_norm, (0, 0), sigmaX=12.0)[..., None]

    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    bg_smooth = cv2.cvtColor(cv2.bilateralFilter(bgr, d=13, sigmaColor=42, sigmaSpace=24), cv2.COLOR_BGR2RGB)
    fg_crisp = cv2.cvtColor(cv2.bilateralFilter(bgr, d=5, sigmaColor=16, sigmaSpace=8), cv2.COLOR_BGR2RGB)
    blended = np.clip(sal_soft * fg_crisp.astype(np.float32) + (1.0 - sal_soft) * bg_smooth.astype(np.float32), 0, 255).astype(np.uint8)
    return _chroma_boosted_prequantize(blended, k_colors=k_colors, weights=w_sal, chroma_scale=1.50)


def _native_72_swatch_quantize(img_rgb: np.ndarray, k_colors: int) -> np.ndarray:
    """Quantize directly onto K optimal physical CARDSTOCK_72 swatches in true CIELAB to eliminate snap drift."""
    H, W = img_rgb.shape[:2]
    w_sal = compute_saliency_weights(img_rgb)
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    rgb_s = cv2.cvtColor(cv2.bilateralFilter(bgr, d=7, sigmaColor=22, sigmaSpace=12), cv2.COLOR_BGR2RGB)

    lab_u8 = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_true = lab_u8[..., 0] * (100.0 / 255.0)
    a_c = lab_u8[..., 1] - 128.0
    b_c = lab_u8[..., 2] - 128.0
    chroma = np.hypot(a_c, b_c)

    feat = np.stack([l_true, a_c, b_c], axis=2).reshape(-1, 3)
    w_flat = np.maximum((w_sal.reshape(-1).astype(np.float64)) * (1.0 + 0.04 * chroma.reshape(-1)), 0.05)
    probs = w_flat / w_flat.sum()
    rng = np.random.default_rng(42)
    idx = rng.choice(len(feat), size=min(14000, len(feat)), replace=False, p=probs)
    samples = feat[idx]

    k_eff = max(2, min(int(k_colors), len(samples), len(np.unique(np.round(samples, 1), axis=0))))
    centers = kmeans_deterministic(samples, k_eff, seed=42, max_iter=25, eps=0.4)

    # Snap each learned cluster center directly to its unique closest physical CARDSTOCK_72 swatch BEFORE region assignment!
    sw_lab = _SW72_LAB.astype(np.float32)
    chosen_sw: List[int] = []
    used = set()
    for c in centers:
        dists = np.linalg.norm(sw_lab - c[None, :], axis=1)
        for sw_i in np.argsort(dists):
            si = int(sw_i)
            if si not in used:
                used.add(si)
                chosen_sw.append(si)
                break
    pal_lab = sw_lab[chosen_sw]  # (k_eff, 3) in true CIELAB
    assign = np.argmin(((feat[:, None, :] - pal_lab[None, :, :]) ** 2).sum(axis=2), axis=1)
    mapped = pal_lab[assign]
    out_u8 = np.column_stack([
        np.clip(mapped[:, 0] * (255.0 / 100.0), 0.0, 255.0),
        np.clip(mapped[:, 1] + 128.0, 0.0, 255.0),
        np.clip(mapped[:, 2] + 128.0, 0.0, 255.0),
    ]).reshape(H, W, 3).astype(np.uint8)
    return cv2.cvtColor(out_u8, cv2.COLOR_LAB2RGB)


class TheoryJMultiscaleFocal(V8PeelHardenedConverter):
    id = "theory_j_multiscale_focal"

    def decompose(self, img_rgb, mode, w_mm, h_mm, target_interior_layers, pad_mm=5.0, ppm=5.0):
        if mode == "led_lightbox":
            # Smooth rear haze while preserving sharp foreground silhouette edges
            bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            enh = cv2.cvtColor(cv2.bilateralFilter(bgr, d=9, sigmaColor=30, sigmaSpace=16), cv2.COLOR_BGR2RGB)
            return super().decompose(enh, mode, w_mm, h_mm, target_interior_layers, pad_mm, ppm)
        k_q = max(7, min(12, target_interior_layers + 1))
        if mode in ("diecut_cake_topper", "diecut_ornament"):
            corner = np.median(np.vstack([img_rgb[0, :8], img_rgb[0, -8:], img_rgb[-1, :8], img_rgb[-1, -8:]]), axis=0)
            fg = np.linalg.norm(img_rgb.astype(np.float32) - corner.astype(np.float32), axis=2) > 18.0
            q_rgb = _multiscale_focal_preprocess(img_rgb, k_q)
            return super().decompose(np.where(fg[..., None], q_rgb, img_rgb), mode, w_mm, h_mm, target_interior_layers, pad_mm, ppm)
        return super().decompose(_multiscale_focal_preprocess(img_rgb, k_q), mode, w_mm, h_mm, target_interior_layers, pad_mm, ppm)


class TheoryKNative72Medoids(V8PeelHardenedConverter):
    id = "theory_k_native_72_medoids"

    def decompose(self, img_rgb, mode, w_mm, h_mm, target_interior_layers, pad_mm=5.0, ppm=5.0):
        if mode == "led_lightbox":
            bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            sm = cv2.cvtColor(cv2.bilateralFilter(bgr, d=9, sigmaColor=28, sigmaSpace=14), cv2.COLOR_BGR2RGB)
            led_enh = np.clip(((sm.astype(np.float32) / 255.0) ** 0.90) * 255.0, 0, 255).astype(np.uint8)
            return super().decompose(led_enh, mode, w_mm, h_mm, target_interior_layers, pad_mm, ppm)
        k_q = max(7, min(12, target_interior_layers + 1))
        if mode in ("diecut_cake_topper", "diecut_ornament"):
            corner = np.median(np.vstack([img_rgb[0, :8], img_rgb[0, -8:], img_rgb[-1, :8], img_rgb[-1, -8:]]), axis=0)
            fg = np.linalg.norm(img_rgb.astype(np.float32) - corner.astype(np.float32), axis=2) > 18.0
            q_rgb = _native_72_swatch_quantize(img_rgb, k_q)
            return super().decompose(np.where(fg[..., None], q_rgb, img_rgb), mode, w_mm, h_mm, target_interior_layers, pad_mm, ppm)
        return super().decompose(_native_72_swatch_quantize(img_rgb, k_q), mode, w_mm, h_mm, target_interior_layers, pad_mm, ppm)


class TheoryLArtNouveauDual(TheoryJMultiscaleFocal):
    id = "theory_l_art_nouveau_dual"

    def decompose(self, img_rgb, mode, w_mm, h_mm, target_interior_layers, pad_mm=5.0, ppm=5.0):
        res = super().decompose(img_rgb, mode, w_mm, h_mm, target_interior_layers, pad_mm, ppm)
        if mode in ("shadowbox_framed", "photo_shadowbox", "led_lightbox"):
            res["masks"] = carve_safe_interior_motifs(
                res["masks"], img_rgb, float(res["ppm"]),
                pad_px=int(res.get("pad_px", 0)),
                style="art_deco",
                text_boxes=res.get("text_boxes", []),
                frame_shape="arch",
            )
        return res


def _make_r4_backend(theory_id: str) -> V8PeelHardenedConverter:
    return {
        "control_v8": V8PeelHardenedConverter(),
        "theory_j_multiscale_focal": TheoryJMultiscaleFocal(),
        "theory_k_native_72_medoids": TheoryKNative72Medoids(),
        "theory_l_art_nouveau_dual": TheoryLArtNouveauDual(),
    }[theory_id]


def _run_r4_cell(args: Tuple[str, str, str, CraftSpec, np.ndarray, List[str]]) -> Tuple[str, str, Dict[str, Any]]:
    theory_id, cid, fname, spec_in, src_attn, expected_ocr = args
    src_rgb = cv2.cvtColor(cv2.imread(os.path.join(SAMPLES_DIR, fname)), cv2.COLOR_BGR2RGB)
    spec = CraftSpec(**spec_in.to_dict())
    bdir = BUNDLES_R4_DIR / theory_id / cid
    if bdir.exists():
        shutil.rmtree(bdir)
    bdir.mkdir(parents=True, exist_ok=True)

    backend = _make_r4_backend(theory_id)
    target_int = max(3, int(spec.max_layers) - frame_layer_overhead(spec.mode, spec.frame_shape, spec.custom_text))

    t0 = time.time()
    dec = backend.decompose(
        src_rgb, mode=spec.mode, w_mm=spec.w_mm, h_mm=spec.h_mm,
        target_interior_layers=target_int,
    )
    if spec.mode in ("diecut_cake_topper", "diecut_ornament"):
        spec.w_mm = round(float(dec["target_w_mm"]), 2)
        spec.h_mm = round(float(dec["target_h_mm"]), 2)
    ctx: Dict[str, Any] = {
        "project_id": f"r4_{theory_id}_{cid}",
        "project_dir": str(bdir),
        "spec": spec,
        "img_rgb": src_rgb,
        "wasm_audit_fn": run_wasm_single,
        "patch_pass": 0,
        "interior_masks": [m.copy() for m in dec["masks"]],
        "interior_colors": list(dec["colors"]),
        "interior_pens": [dict(p) for p in dec.get("pen_draw_paths", [])],
        "pin_centers": [],
        "pinned_tail": 0,
        **dec,
    }
    STUDIO_BUS.run("LayerStack.ready", ctx)
    elapsed_s = round(time.time() - t0, 2)

    png_25d = str(bdir / "preview_25d.png")
    r25_img = cv2.cvtColor(cv2.imread(png_25d), cv2.COLOR_BGR2RGB)
    pad_px = int(ctx.get("pad_px", 0))
    ppm_eff = float(ctx.get("ppm", 5.0))
    eval_mask = build_shared_aperture_mask(src_rgb, spec, r25_img.shape[0], r25_img.shape[1], pad_px, ppm_eff)

    diecut_inner = (
        ctx["interior_masks"][1] > 0
        if (spec.mode in ("diecut_cake_topper", "diecut_ornament") and len(ctx["interior_masks"]) >= 2)
        else None
    )

    mean_de, hero_de, scored_px = compute_de_metrics(
        src_rgb, r25_img, src_attn, pad_px=pad_px, mode=spec.mode, eval_mask=eval_mask, ppm=ppm_eff,
        diecut_inner_halo_mask=diecut_inner, has_custom_banner=bool((spec.custom_text or "").strip()),
        eyelet_shift_y_px=int(ctx.get("eyelet_shift_y_px", 0)),
    )
    _, render_ocr = run_vision_metrics(r25_img)
    ocr_pres = compute_ocr_preserved(expected_ocr, render_ocr)

    metric_kind = (
        "normalized_dL"
        if spec.mode == "led_lightbox"
        else ("foreground_bbox_CIELAB_dE" if spec.mode in ("diecut_cake_topper", "diecut_ornament") else "interior_CIELAB_dE")
    )
    qa10 = ctx["qa"]
    wasm_row = ctx["wasm"]
    row = {
        "layers": len(ctx["masks"]),
        "max_layers_budget": int(spec.max_layers),
        "within_budget": len(ctx["masks"]) <= int(spec.max_layers),
        "mean_dE_all": mean_de,
        "hero_dE": hero_de,
        "metric_kind": metric_kind,
        "ocr_applicable": ocr_pres is not None,
        "vision_ocr_preserved": ocr_pres,
        "source_ocr": expected_ocr,
        "render_ocr": render_ocr,
        "cut_time_min": float(ctx["bom"]["total_est_min"]),
        "svg_kb": float(qa10["metrics"]["svg_kb"]),
        "qa_score": qa10["score"],
        "qa_pass": qa10["overall"] == "PASS",
        "wasm_pass": bool(wasm_row["pass"]),
        "runtime_s": elapsed_s,
        "preview_png": png_25d,
    }
    (bdir / "metrics.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    return theory_id, cid, row


def _load_font(size: int) -> ImageFont.ImageFont:
    for path in ("/System/Library/Fonts/Helvetica.ttc", "/Library/Fonts/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _render_plate(leaderboard: Dict[str, Any], source_images: Dict[str, np.ndarray], out_path: Path) -> None:
    col_w, img_h, cap_h, pad, header_h, row_lbl_w = 340, 340, 84, 16, 96, 180
    cell_h = img_h + cap_h
    theories = leaderboard["theories"]
    col_titles = ["Source"] + [t["label"] for t in theories]
    canvas = Image.new("RGB", (row_lbl_w + len(col_titles) * (col_w + pad) + pad, header_h + len(BENCHMARK_CASES) * (cell_h + pad) + pad), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    f_title, f_sub, f_bold, f_sm = _load_font(22), _load_font(13), _load_font(14), _load_font(12)

    draw.text((pad, 14), "Cardstock Studio — Track 2 Round 4 R&D Tournament (Control vs Theories J, K, L)", fill=(245, 247, 250), font=f_title)
    summary_parts = [
        f"{t['id']}: QA {t['qa_10_10_pass_rate']*100:.0f}% | color dE {t['mean_color_dE']:.1f} | LED dL {t['led_luminance_dL']:.1f} | OCR {t['mean_ocr_preserved']:.2f}"
        for t in theories
    ]
    draw.text((pad, 48), "   ||   ".join(summary_parts), fill=(160, 215, 255), font=f_sub)

    for ci, title in enumerate(col_titles):
        draw.text((row_lbl_w + pad + ci * (col_w + pad) + 4, header_h - 24), title, fill=(235, 238, 245), font=f_bold)

    for ri, (cid, _, spec) in enumerate(BENCHMARK_CASES):
        y0 = header_h + ri * (cell_h + pad)
        draw.text((pad, y0 + 18), f"{cid}\n{spec.mode}\nbudget <= {spec.max_layers}L", fill=(225, 230, 240), font=f_sub)
        src_im = Image.fromarray(source_images[cid])
        src_im.thumbnail((col_w - 8, img_h - 8))
        canvas.paste(src_im, (row_lbl_w + pad + (col_w - src_im.width) // 2, y0 + (img_h - src_im.height) // 2))
        for ti, t in enumerate(theories):
            row = t["per_sample"][cid]
            x0 = row_lbl_w + pad + (ti + 1) * (col_w + pad)
            im = Image.open(row["preview_png"]).convert("RGB")
            im.thumbnail((col_w - 8, img_h - 8))
            canvas.paste(im, (x0 + (col_w - im.width) // 2, y0 + (img_h - im.height) // 2))
            ok = row["qa_pass"] and row["wasm_pass"]
            col = (105, 238, 158) if ok else (255, 110, 110)
            ocr_txt = f"OCR={row['vision_ocr_preserved']}" if row["vision_ocr_preserved"] is not None else "OCR=N/A"
            unit = "dL" if row["metric_kind"] == "normalized_dL" else "dE"
            draw.text((x0 + 4, y0 + img_h + 6), f"QA:{row['qa_score']} WASM:{'PASS' if row['wasm_pass'] else 'FAIL'} L={row['layers']}/{row['max_layers_budget']}", fill=col, font=f_sm)
            draw.text((x0 + 4, y0 + img_h + 24), f"{unit}={row['mean_dE_all']} hero={row['hero_dE']} {ocr_txt}", fill=(205, 212, 224), font=f_sm)
            draw.text((x0 + 4, y0 + img_h + 42), f"cut={row['cut_time_min']}m | {row['svg_kb']}KB | {row['runtime_s']}s", fill=(165, 175, 190), font=f_sm)
    canvas.save(out_path, optimize=True)


def main() -> None:
    BUNDLES_R4_DIR.mkdir(parents=True, exist_ok=True)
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
        for tid, _ in R4_THEORIES
        for cid, fname, spec in BENCHMARK_CASES
    ]
    print(f"Running {len(tasks)} Track 2 Round 4 R&D tasks across 2 workers...", flush=True)
    results: Dict[str, Dict[str, Any]] = {tid: {} for tid, _ in R4_THEORIES}
    with ProcessPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_run_r4_cell, t) for t in tasks]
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
    for tid, tlabel in R4_THEORIES:
        rows = [results[tid][cid] for cid, _, _ in BENCHMARK_CASES]
        color_rows = [r for r in rows if r["metric_kind"] != "normalized_dL"]
        led_rows = [r for r in rows if r["metric_kind"] == "normalized_dL"]
        ocr_rows = [r for r in rows if r["vision_ocr_preserved"] is not None]
        summary.append({
            "id": tid,
            "label": tlabel,
            "mean_color_dE": round(sum(r["mean_dE_all"] for r in color_rows) / max(1, len(color_rows)), 2),
            "mean_color_hero_dE": round(sum(r["hero_dE"] for r in color_rows) / max(1, len(color_rows)), 2),
            "led_luminance_dL": round(sum(r["mean_dE_all"] for r in led_rows) / max(1, len(led_rows)), 2),
            "led_hero_dL": round(sum(r["hero_dE"] for r in led_rows) / max(1, len(led_rows)), 2),
            "mean_ocr_preserved": round(sum(float(r["vision_ocr_preserved"]) for r in ocr_rows) / max(1, len(ocr_rows)), 3),
            "ocr_sample_count": len(ocr_rows),
            "mean_cut_time_min": round(sum(r["cut_time_min"] for r in rows) / len(rows), 2),
            "mean_svg_kb": round(sum(r["svg_kb"] for r in rows) / len(rows), 1),
            "qa_10_10_pass_rate": round(sum(1 for r in rows if r["qa_pass"]) / len(rows), 3),
            "wasm_pass_rate": round(sum(1 for r in rows if r["wasm_pass"]) / len(rows), 3),
            "budget_compliance_rate": round(sum(1 for r in rows if r["within_budget"]) / len(rows), 3),
            "per_sample": results[tid],
        })
    leaderboard = {"tournament": "Track 2 Round 4 R&D (J, K, L)", "theories": summary}
    lb_path = RESULTS_R4_DIR / "leaderboard_r4.json"
    lb_path.write_text(json.dumps(leaderboard, indent=2), encoding="utf-8")
    plate_path = RESULTS_R4_DIR / "tournament_r4_plate.png"
    _render_plate(leaderboard, source_images, plate_path)
    print(f"Saved Round 4 leaderboard: {lb_path}", flush=True)
    print(f"Saved Round 4 contact sheet: {plate_path}", flush=True)


if __name__ == "__main__":
    main()
