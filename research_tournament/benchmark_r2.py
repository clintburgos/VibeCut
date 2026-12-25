"""Track 2 Round 2 Conversion Tournament: V8 Baseline vs Theories D, E, and F (results_r2/)."""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from contracts import CraftSpec, frame_layer_overhead  # noqa: E402
from qa.gate import run_wasm_single  # noqa: E402
from research_tournament.benchmark import (  # noqa: E402
    BENCHMARK_CASES as SAMPLES,
    SAMPLES_DIR,
    build_shared_aperture_mask,
    compute_de_metrics,
    compute_ocr_preserved,
    run_vision_metrics,
)
from research_tournament.theories.theory_chroma_focal_lock import ChromaFocalLockTheory  # noqa: E402
from research_tournament.theories.theory_contour_offset_depth import ContourOffsetDepthTheory  # noqa: E402
from research_tournament.theories.theory_ornate_mandala_backdrop import OrnateMandalaBackdropTheory  # noqa: E402
from research_tournament.theories.theory_v8_baseline import V8BaselineTheory  # noqa: E402
from syncs.studio_syncs import STUDIO_BUS  # noqa: E402

RESULTS_R2_DIR = os.path.join(REPO_ROOT, "research_tournament", "results_r2")
BUNDLES_R2_DIR = os.path.join(RESULTS_R2_DIR, "bundles")

R2_THEORIES = [
    ("v8_peel_hardened", "Control (V8 Baseline)"),
    ("chroma_focal_lock", "Theory D (Chroma Focal Lock)"),
    ("contour_offset_depth", "Theory E (Contour Offset + Seam Seal)"),
    ("ornate_mandala_backdrop", "Theory F (Mandala Backdrop)"),
]


def _make_r2_backend(theory_id: str):
    if theory_id == "v8_peel_hardened":
        return V8BaselineTheory()
    if theory_id == "chroma_focal_lock":
        return ChromaFocalLockTheory()
    if theory_id == "contour_offset_depth":
        return ContourOffsetDepthTheory()
    if theory_id == "ornate_mandala_backdrop":
        return OrnateMandalaBackdropTheory()
    raise ValueError(f"Unknown R2 theory_id: {theory_id}")


def _run_cell(args: Tuple[str, str, str, CraftSpec, np.ndarray, List[str]]) -> Tuple[str, str, Dict[str, Any]]:
    theory_id, cid, fname, spec, src_attn, expected_ocr = args
    backend = _make_r2_backend(theory_id)
    src_rgb = cv2.cvtColor(cv2.imread(os.path.join(SAMPLES_DIR, fname)), cv2.COLOR_BGR2RGB)

    bdir = os.path.join(BUNDLES_R2_DIR, theory_id, cid)
    os.makedirs(bdir, exist_ok=True)
    target_int = max(3, int(spec.max_layers) - frame_layer_overhead(spec.mode, spec.frame_shape, spec.custom_text))

    t0 = time.time()
    dec = backend.decompose(
        src_rgb, mode=spec.mode, w_mm=spec.w_mm, h_mm=spec.h_mm,
        target_interior_layers=target_int,
    )
    ctx: Dict[str, Any] = {
        "project_id": f"r2_{theory_id}_{cid}",
        "project_dir": bdir,
        "spec": CraftSpec(**spec.to_dict()),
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

    png_25d = os.path.join(bdir, "preview_25d.png")
    r25_img = cv2.cvtColor(cv2.imread(png_25d), cv2.COLOR_BGR2RGB)
    pad_px = int(ctx.get("pad_px", 0))
    ppm_eff = float(ctx.get("ppm", 5.0))
    eval_mask = build_shared_aperture_mask(src_rgb, spec, r25_img.shape[0], r25_img.shape[1], pad_px, ppm_eff)

    mean_de, hero_de, scored_px = compute_de_metrics(
        src_rgb, r25_img, src_attn, pad_px=pad_px, mode=spec.mode, eval_mask=eval_mask, ppm=ppm_eff,
        diecut_inner_halo_mask=(ctx["interior_masks"][1] > 0) if (spec.mode in ("diecut_cake_topper", "diecut_ornament") and len(ctx["interior_masks"]) >= 2) else None,
        has_custom_banner=bool((spec.custom_text or "").strip()),
        eyelet_shift_y_px=int(ctx.get("eyelet_shift_y_px", 0)),
    )
    _, render_ocr = run_vision_metrics(r25_img)
    ocr_pres = compute_ocr_preserved(expected_ocr, render_ocr)
    ocr_val = 1.0 if ocr_pres is None else ocr_pres
    qa10 = ctx["qa"]
    wasm_row = ctx["wasm"]

    row = {
        "layers": len(ctx["masks"]),
        "mean_dE_all": mean_de,
        "hero_dE": hero_de,
        "vision_ocr_preserved": ocr_val,
        "cut_time_min": float(qa10["metrics"]["total_est_min"]),
        "svg_kb": float(qa10["metrics"]["svg_kb"]),
        "peel_fractures": int(qa10["metrics"]["peel_fractures"]),
        "hairpins": int(qa10["metrics"]["hairpins"]),
        "qa_score": qa10["score"],
        "qa_pass": qa10["overall"] == "PASS",
        "wasm_pass": bool(wasm_row["pass"]),
        "runtime_s": elapsed_s,
        "preview_png": png_25d,
    }
    return theory_id, cid, row


def _build_plate(results: Dict[str, Dict[str, Any]], out_png: str) -> None:
    cw, ch = 360, 400
    pad, hdr_h, label_w = 18, 96, 170
    cols = 1 + len(R2_THEORIES)
    rows = len(SAMPLES)
    W = label_w + cols * (cw + pad) + pad
    H = hdr_h + rows * (ch + pad) + pad
    canvas = Image.new("RGB", (W, H), (22, 24, 30))
    d = ImageDraw.Draw(canvas)
    try:
        f_title = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
        f_sub = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
        f_sm = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 13)
    except Exception:
        f_title = f_sub = f_sm = ImageFont.load_default()

    d.text((20, 16), "Cardstock Studio — Track 2 Round 2 Tournament (Control vs Theories D, E, F)", fill=(242, 245, 250), font=f_title)
    d.text((label_w + pad, 62), "Source Reference", fill=(195, 200, 212), font=f_sub)
    for ti, (tid, tlabel) in enumerate(R2_THEORIES):
        x0 = label_w + pad + (ti + 1) * (cw + pad)
        d.text((x0, 62), tlabel, fill=(235, 238, 245), font=f_sub)

    for ri, (cid, fname, spec) in enumerate(SAMPLES):
        y0 = hdr_h + ri * (ch + pad)
        d.text((18, y0 + 14), f"{cid}\n{spec.mode}", fill=(225, 230, 240), font=f_sub)
        src_im = Image.open(os.path.join(SAMPLES_DIR, fname)).convert("RGB")
        src_im.thumbnail((cw - 12, cw - 12))
        canvas.paste(src_im, (label_w + pad + (cw - src_im.width) // 2, y0 + (cw - src_im.height) // 2))
        for ti, (tid, _) in enumerate(R2_THEORIES):
            row = results[tid][cid]
            x0 = label_w + pad + (ti + 1) * (cw + pad)
            im = Image.open(row["preview_png"]).convert("RGB")
            im.thumbnail((cw - 12, cw - 12))
            canvas.paste(im, (x0 + (cw - im.width) // 2, y0 + (cw - im.height) // 2))
            ok = row["qa_pass"] and row["wasm_pass"]
            col = (110, 235, 160) if ok else (255, 110, 110)
            d.text((x0 + 6, y0 + cw + 4), f"QA:{row['qa_score']} WASM:{'PASS' if row['wasm_pass'] else 'FAIL'} L={row['layers']}", fill=col, font=f_sm)
            d.text((x0 + 6, y0 + cw + 22), f"dE={row['mean_dE_all']} hero={row['hero_dE']} OCR={row['vision_ocr_preserved']} {row['cut_time_min']}m", fill=(200, 206, 216), font=f_sm)

    canvas.save(out_png, optimize=True)


def main() -> None:
    os.makedirs(RESULTS_R2_DIR, exist_ok=True)
    src_cache: Dict[str, Tuple[np.ndarray, List[str]]] = {}
    for cid, fname, spec in SAMPLES:
        rgb = cv2.cvtColor(cv2.imread(os.path.join(SAMPLES_DIR, fname)), cv2.COLOR_BGR2RGB)
        attn, ocr = run_vision_metrics(rgb)
        if spec.custom_text and spec.custom_text not in ocr:
            ocr = list(ocr) + [spec.custom_text]
        src_cache[cid] = (attn, ocr)

    tasks = [
        (tid, cid, fname, spec, src_cache[cid][0], src_cache[cid][1])
        for tid, _ in R2_THEORIES
        for cid, fname, spec in SAMPLES
    ]
    print(f"Launching {len(tasks)} Round-2 tournament tasks across 2 parallel workers...", flush=True)
    results: Dict[str, Dict[str, Any]] = {tid: {} for tid, _ in R2_THEORIES}
    with ProcessPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_run_cell, t) for t in tasks]
        for fut in as_completed(futs):
            tid, cid, row = fut.result()
            results[tid][cid] = row
            print(
                f"  [{tid} | {cid}] QA={row['qa_score']} WASM={'PASS' if row['wasm_pass'] else 'FAIL'} "
                f"| dE={row['mean_dE_all']:.2f} hero={row['hero_dE']:.2f} OCR={row['vision_ocr_preserved']:.2f} "
                f"| cut={row['cut_time_min']}m {row['svg_kb']}KB ({row['runtime_s']}s)",
                flush=True,
            )

    summary = []
    for tid, tlabel in R2_THEORIES:
        rows = [results[tid][cid] for cid, _, _ in SAMPLES]
        summary.append({
            "id": tid,
            "label": tlabel,
            "mean_dE_all": round(sum(r["mean_dE_all"] for r in rows) / len(rows), 2),
            "mean_hero_dE": round(sum(r["hero_dE"] for r in rows) / len(rows), 2),
            "mean_ocr_preserved": round(sum(r["vision_ocr_preserved"] for r in rows) / len(rows), 3),
            "mean_cut_time_min": round(sum(r["cut_time_min"] for r in rows) / len(rows), 2),
            "mean_svg_kb": round(sum(r["svg_kb"] for r in rows) / len(rows), 1),
            "qa_10_10_pass_rate": round(sum(1 for r in rows if r["qa_pass"]) / len(rows), 3),
            "wasm_pass_rate": round(sum(1 for r in rows if r["wasm_pass"]) / len(rows), 3),
            "per_sample": results[tid],
        })
    lb_path = os.path.join(RESULTS_R2_DIR, "leaderboard_r2.json")
    with open(lb_path, "w", encoding="utf-8") as f:
        json.dump({"tournament": "Track 2 Round 2", "theories": summary}, f, indent=2)
    plate_path = os.path.join(RESULTS_R2_DIR, "tournament_r2_plate.png")
    _build_plate(results, plate_path)
    print(f"Saved Round 2 leaderboard: {lb_path}", flush=True)
    print(f"Saved Round 2 contact sheet: {plate_path}", flush=True)


if __name__ == "__main__":
    main()
