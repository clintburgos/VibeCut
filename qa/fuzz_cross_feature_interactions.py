"""Unified Cross-Feature Interaction & Multi-Subsystem Lifecycle Adversarial Fuzz Suite.

Hunts interaction defects where multiple subsystems combine on the same project across:
  1. Combined Stack Matrix: simultaneous 6-font typography (`classic_serif`, `storybook_display`,
     `retro_rounded`, `art_deco`, `script_bold`, `clean_sans`) x (`stencil_cutout` / `applique_letters`)
     x punctuated phrases (`"Let's Go!"`, `"Baby's 1st?"`, `"PEACE & JOY!"`) + `heirloom_dedication`
     (`L00` `0.40 mm` Joy Pen colophon with `enable_pen_accents=False` on scene layers) +
     `heirloom_keepsake_pocket=True` (`55x55 mm` small-ornament graceful fallback vs `5x7"` / `8x8"`
     4-corner tuck slots) + `personal_inlay_motif` (canonical IDs & friendly aliases) +
     `ergonomic_preset` (`standard` vs `gentle_hands` `>= 1.60 mm`) + `time_budget_min` (`30`/`45`/`60`) +
     `palette_locked=True` with `custom_palette` & `palette_finishes` (`matte`, `glitter`, `metallic`,
     `pearlescent`, `textured`, `vellum`) + `region_annotations` (`bbox_1000` reticle pins across
     `source_img` / `adapted_img` / `preview_25d`).
  2. Full HTTP Lifecycle Mutation Sequences: `stage(source)` -> `annotations` -> `stage(build)` ->
     `/maker-suite` -> `bundle.zip` & `CRICUT_INSTRUCTIONS.txt` & finite RFC-8259 `manifest.json` audit ->
     `/recolor` & `/recolor-layers` (locked-palette violation 422 + valid recolor preserving heirloom L00
     & spatial annotations) -> `/resume` (`resume_from="layers"` mutating `heirloom_dedication`,
     `personal_inlay_motif`, `ergonomic_preset`, `font_style`, `time_budget_min`, `layer_color_overrides`)
     -> real `CriCanvas.wasm` + `VirtualCricutVM` audit across all 3 SVGs (`cricut_joy_xtra.svg`,
     `test_cut_coupon.svg`, `registration_jig.svg`).
  3. MCP Multi-Feature Parity: stdio-clean JSON-RPC (`vibecut_create_or_update_draft`,
     `vibecut_ingest_artwork`, `vibecut_compile_and_audit`, `vibecut_recolor_or_resume`,
     `vibecut_app_studio_action`, `vibecut_app_get_state`, `vibecut_app_read_artifact`) verifying
     `<= 1,048,576` bytes, `allow_nan=False`, zero stdout noise, locked-palette 422 parity, and identical
     on-disk + ZIP + WASM + VirtualCricutVM invariants.

Usage:
    .venv/bin/python3 -u qa/fuzz_cross_feature_interactions.py --quick
    .venv/bin/python3 -u qa/fuzz_cross_feature_interactions.py --soak --seed 20261226
    .venv/bin/python3 -u qa/fuzz_cross_feature_interactions.py --soak --seed 777777
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager, redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from PIL import Image, ImageDraw
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from concepts import layer_stack, quality_gate
from contracts import (
    CARDSTOCK_72_SWATCHES,
    CraftSpec,
    GENTLE_HANDS_MAX_LAYERS,
    GENTLE_HANDS_MIN_PEEL_NECK_MM,
    JOY_XTRA_FINE_PENS,
    JOY_XTRA_FINE_PEN_WIDTH_PT,
    JOY_XTRA_MAX_H_MM,
    JOY_XTRA_MAX_W_MM,
    SCALE_ERR_MAX_MM,
    SIZE_PRESETS_MM,
    VALID_PERSONAL_INLAY_MOTIFS,
    normalize_paper_finish,
)
from engine.pipeline import generate_project, resolve_sample
import mcp_server.vibecut_mcp as mcp_mod
from qa.wasm_runner import run_wasm_single
import server.app as srv_mod


def _wasm_runtime_available() -> bool:
    wasm_dir = ROOT / "qa" / "wasm"
    return (wasm_dir / "CriCanvas.wasm").is_file() and (wasm_dir / "audit_joy_xtra.mjs").is_file()

MAX_MCP_RESULT_BYTES = 1_048_576
CURATED_FONT_FAMILIES: Tuple[str, ...] = (
    "classic_serif",
    "storybook_display",
    "retro_rounded",
    "art_deco",
    "script_bold",
    "clean_sans",
)
PUNCTUATED_PHRASES: Tuple[str, ...] = (
    "Let's Go!",
    "Baby's 1st?",
    "PEACE & JOY!",
)
FINISH_INPUTS: Tuple[str, ...] = (
    "matte",
    "glitter",
    "metallic",
    "pearlescent",
    "textured",
    "vellum",
)
CANONICAL_ACTIVE_INLAYS: Tuple[str, ...] = tuple(
    m for m in VALID_PERSONAL_INLAY_MOTIFS if m != "none"
)
FRIENDLY_INLAY_ALIASES: Dict[str, str] = {
    "heart": "memorial_cardinal",
    "star": "nursery_moon",
    "paw": "family_dog",
    "cat": "sleeping_cat",
    "mountain": "pine_crest",
    "pine_tree": "pine_crest",
    "snowflake": "pine_crest",
    "crown": "nursery_moon",
}
OFFICIAL_PEN_HEXES = frozenset(hx.upper() for _, hx in JOY_XTRA_FINE_PENS)
SWATCH_HEX_POOL: Tuple[str, ...] = tuple(hx.upper() for _, hx in CARDSTOCK_72_SWATCHES)

# High-contrast 4-swatch palettes (guarantee crisp backing/letter Delta-E >= 30 & Gentle-Hands Delta-L* >= 15)
CURATED_LOCKED_PALETTES: Tuple[Tuple[str, ...], ...] = (
    ("#1B2A4A", "#1B432C", "#C8232C", "#F6F1E3"),
    ("#17191C", "#235391", "#D4962A", "#FFFFFF"),
    ("#2F1B12", "#864D2A", "#E5B44B", "#FAF7F0" if "#FAF7F0" in SWATCH_HEX_POOL else "#F6F1E3"),
    ("#3B2246", "#6B427B", "#DF9DA4" if "#DF9DA4" in SWATCH_HEX_POOL else "#F4C9CE", "#FFFFFF"),
    ("#183626", "#156B70", "#92CFC5", "#EFE3C8"),
)


@contextmanager
def _offline_deterministic_env() -> Iterator[None]:
    """Ensure fuzz builds & resumes run deterministically offline without live external VLM latency."""
    saved_gem = os.environ.pop("GEMINI_API_KEY", None)
    saved_goo = os.environ.pop("GOOGLE_API_KEY", None)
    try:
        yield
    finally:
        if saved_gem is not None:
            os.environ["GEMINI_API_KEY"] = saved_gem
        if saved_goo is not None:
            os.environ["GOOGLE_API_KEY"] = saved_goo


def _strict_json_loads(raw_text: str, context: str) -> Any:
    """Parse strict RFC-8259 JSON rejecting NaN, Infinity, and -Infinity."""
    def _ban_const(tok: str) -> Any:
        raise AssertionError(f"Non-finite JSON constant {tok!r} emitted in {context}")

    return json.loads(raw_text, parse_constant=_ban_const)


def _assert_finite_json_obj(obj: Any, context: str) -> str:
    """Verify obj serializes with allow_nan=False and round-trips through strict RFC-8259 JSON."""
    dumped = json.dumps(obj, allow_nan=False)
    _strict_json_loads(dumped, context)
    return dumped


def _make_synthetic_flat_artwork(
    palette: Sequence[str],
    w_px: int = 360,
    h_px: int = 480,
    variant: int = 0,
) -> np.ndarray:
    """Synthesize clean multi-plane flat cardstock concept artwork using the exact locked palette."""
    cols = [
        (int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16))
        for h in palette
    ]
    while len(cols) < 4:
        cols.append(cols[len(cols) % len(cols)])
    im = Image.new("RGB", (w_px, h_px), cols[0])
    dr = ImageDraw.Draw(im)
    # Moon / sun disc in upper sky
    r_m = min(w_px, h_px) // 6
    mx = int(w_px * (0.34 if variant % 2 == 0 else 0.64))
    my = int(h_px * 0.24)
    dr.ellipse([mx - r_m, my - r_m, mx + r_m, my + r_m], fill=cols[3])
    # Midground mountain ridge
    dr.polygon(
        [
            (0, int(h_px * 0.58)),
            (int(w_px * 0.34), int(h_px * 0.38)),
            (int(w_px * 0.68), int(h_px * 0.46)),
            (w_px, int(h_px * 0.55)),
            (w_px, h_px),
            (0, h_px),
        ],
        fill=cols[1],
    )
    # Foreground sill & bold evergreen / cabin silhouette
    cx = w_px // 2
    dr.polygon(
        [
            (cx, int(h_px * 0.36)),
            (int(w_px * 0.24), int(h_px * 0.76)),
            (int(w_px * 0.76), int(h_px * 0.76)),
        ],
        fill=cols[2],
    )
    dr.rectangle([0, int(h_px * 0.72), w_px, h_px], fill=cols[2])
    return np.asarray(im, dtype=np.uint8)


def _audit_three_project_svgs(
    pdir: Path,
    manifest: Dict[str, Any],
    *,
    context: str,
    require_wasm: bool,
) -> int:
    """Audit cricut_joy_xtra.svg, test_cut_coupon.svg, and registration_jig.svg via CriCanvas.wasm & VirtualCricutVM."""
    maker = manifest.get("maker_suite")
    assert isinstance(maker, dict), f"{context}: missing maker_suite in manifest"
    spec = manifest.get("spec") or {}
    has_frame = spec.get("mode") in ("shadowbox_framed", "photo_shadowbox", "led_lightbox") and str(
        spec.get("frame_shape") or "none"
    ).strip().lower() not in ("", "none")
    has_banner = bool((spec.get("custom_text") or "").strip()) and spec.get("mode") in (
        "shadowbox_framed",
        "diecut_cake_topper",
        "diecut_ornament",
    )
    mp_idxs = [
        int(m["layer_idx"])
        for m in (manifest.get("multipiece_layers") or [])
        if isinstance(m, dict) and m.get("layer_idx") is not None
    ]

    svg_targets: Tuple[Tuple[str, int, float, float, int, List[int]], ...] = (
        (
            "cricut_joy_xtra.svg",
            int(manifest.get("pen_layers", 0)),
            float(manifest["compiled_w_mm"]),
            float(manifest["compiled_h_mm"]),
            2 if (has_banner and not has_frame) else 0,
            mp_idxs,
        ),
        (
            "test_cut_coupon.svg",
            0,
            float(maker["test_coupon"]["coupon_w_mm"]),
            float(maker["test_coupon"]["coupon_h_mm"]),
            0,
            [],
        ),
        (
            "registration_jig.svg",
            0,
            float(maker["registration_jig"]["jig_w_mm"]),
            float(maker["registration_jig"]["jig_h_mm"]),
            0,
            [],
        ),
    )

    wasm_by_fname: Dict[str, Dict[str, Any]] = {}
    if require_wasm:
        for fname, _, _, _, _, _ in svg_targets:
            assert (pdir / fname).is_file(), f"{context}: missing {fname} on disk"
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = {
                fname: pool.submit(run_wasm_single, str(pdir / fname), exp_pen, exp_w, exp_h)
                for fname, exp_pen, exp_w, exp_h, _, _ in svg_targets
            }
            wasm_by_fname = {fn: fut.result() for fn, fut in futs.items()}

    audits_done = 0
    for fname, exp_pen, exp_w, exp_h, pin_tail, allow_mp in svg_targets:
        fpath = pdir / fname
        assert fpath.is_file(), f"{context}: missing {fname} on disk"
        svg_txt = fpath.read_text(encoding="utf-8")
        root = ET.fromstring(svg_txt)
        assert exp_w <= JOY_XTRA_MAX_W_MM + 1e-3 and exp_h <= JOY_XTRA_MAX_H_MM + 1e-3, (
            f"{context}: {fname} ({exp_w}x{exp_h} mm) exceeded Joy Xtra bounds"
        )
        # Verify every Draw path uses official 0.40 mm Joy Fine-Point Pen width & snapped hex
        for el in root.iter():
            if isinstance(el.tag, str) and el.tag.endswith("path") and el.attrib.get("fill") == "none":
                assert el.attrib.get("stroke") in OFFICIAL_PEN_HEXES, (
                    f"{context}: {fname} unsnapped pen stroke {el.attrib}"
                )
                assert el.attrib.get("stroke-width") == JOY_XTRA_FINE_PEN_WIDTH_PT, (
                    f"{context}: {fname} pen width drift {el.attrib}"
                )

        if require_wasm:
            w_res = wasm_by_fname[fname]
            assert w_res.get("pass") is True, f"{context}: CriCanvas.wasm failed on {fname}: {w_res}"
            assert float(w_res.get("scale_err_mm", 99.0)) <= SCALE_ERR_MAX_MM, (
                f"{context}: scale_err_mm > {SCALE_ERR_MAX_MM} on {fname}: {w_res}"
            )
            assert int(w_res.get("malformed_pen", 0)) == 0, f"{context}: malformed_pen on {fname}: {w_res}"
            assert int(w_res.get("unclosed_cut", 0)) == 0, f"{context}: unclosed_cut on {fname}: {w_res}"
            assert float(w_res.get("inner_pct", 100.0)) == 100.0, (
                f"{context}: inner_cut_order_pct != 100.0 on {fname}: {w_res}"
            )

        vm_rep = quality_gate.simulate_virtual_cricut(
            fpath,
            target_w_mm=exp_w,
            target_h_mm=exp_h,
            expect_pen=exp_pen,
            allow_multipiece_layers=allow_mp,
            pinned_tail=pin_tail,
            run_wasm=False,
        )
        assert vm_rep.passed is True and vm_rep.error_count == 0, (
            f"{context}: VirtualCricutVM failed on {fname}: {vm_rep.to_dict()}"
        )
        audits_done += 1
    return audits_done


def _assert_bundle_zip_and_heirloom_consistency(
    pdir: Path,
    manifest: Dict[str, Any],
    *,
    expect_dedication: bool,
    expect_pocket_applied: Optional[bool],
    expect_locked_palette: Optional[Sequence[str]] = None,
    expect_region_count: Optional[int] = None,
    context: str,
) -> None:
    """Verify bundle.zip, CRICUT_INSTRUCTIONS.txt, cricut_joy_xtra.svg, and manifest.json cross-feature parity."""
    _assert_finite_json_obj(manifest, f"{context}:manifest")
    man_disk_raw = (pdir / "manifest.json").read_text(encoding="utf-8")
    man_disk = _strict_json_loads(man_disk_raw, f"{context}:manifest.json")
    assert man_disk["project_id"] == manifest["project_id"]

    svg_disk = (pdir / "cricut_joy_xtra.svg").read_text(encoding="utf-8")
    coupon_disk = (pdir / "test_cut_coupon.svg").read_text(encoding="utf-8")
    jig_disk = (pdir / "registration_jig.svg").read_text(encoding="utf-8")
    instr_disk = (pdir / "CRICUT_INSTRUCTIONS.txt").read_text(encoding="utf-8")
    hm_disk = _strict_json_loads((pdir / "tsuri_heatmap.json").read_text(encoding="utf-8"), f"{context}:tsuri")
    assert float(hm_disk["elapsed_ms"]) < 500.0

    if expect_dedication:
        assert 'data-heirloom-colophon="1"' in svg_disk, f"{context}: missing L00 heirloom colophon in SVG"
        assert int(manifest["pen_layers"]) >= 1, f"{context}: expected pen_layers >= 1 with heirloom dedication"
        assert f"Pen Layers: {int(manifest['pen_layers'])}" in instr_disk, (
            f"{context}: CRICUT_INSTRUCTIONS.txt pen count out of sync:\n{instr_disk}"
        )
        assert "Pen Layers Detected: none" not in instr_disk, (
            f"{context}: CRICUT_INSTRUCTIONS.txt falsely claims cut-only:\n{instr_disk}"
        )
        assert "Heirloom L00 Backplate:" in instr_disk, (
            f"{context}: CRICUT_INSTRUCTIONS.txt missing Heirloom L00 Backplate note"
        )
    else:
        assert 'data-heirloom-colophon="1"' not in svg_disk, f"{context}: unexpected colophon when dedication empty"

    bt = ((manifest.get("maker_suite") or {}).get("heirloom") or {}).get("backplate_telemetry") or {}
    if expect_pocket_applied is True:
        assert bt.get("keepsake_pocket_applied") is True, f"{context}: expected keepsake_pocket_applied=True: {bt}"
        assert int(bt.get("keepsake_slot_count", 0)) == 4
        assert 'data-heirloom-keepsake-slots="4"' in svg_disk
    elif expect_pocket_applied is False:
        assert bt.get("keepsake_pocket_applied") is False, f"{context}: expected graceful pocket fallback: {bt}"
        assert 'data-heirloom-keepsake-slots="4"' not in svg_disk

    if expect_locked_palette is not None:
        allowed_set = {hx.upper() for hx in expect_locked_palette}
        for sw in manifest.get("swatches") or []:
            assert str(sw.get("swatch_hex") or "").upper() in allowed_set, (
                f"{context}: swatch {sw} leaked outside locked palette {allowed_set}"
            )
        root = ET.fromstring(svg_disk)
        for el in root.iter():
            if isinstance(el.tag, str) and el.tag.endswith("path"):
                fill = (el.attrib.get("fill") or "").strip().upper()
                if fill and fill != "NONE":
                    assert fill in allowed_set, (
                        f"{context}: SVG path fill {fill} leaked outside locked palette {allowed_set}"
                    )
        ergo = ((manifest.get("maker_suite") or {}).get("ergonomics") or {})
        for rec in ergo.get("swap_recommendations") or []:
            assert str(rec.get("recommended_hex") or "").upper() in allowed_set, (
                f"{context}: ergonomics swap leaked unowned color {rec}"
            )

    if expect_region_count is not None:
        regs = manifest.get("region_annotations") or []
        assert len(regs) == expect_region_count, (
            f"{context}: expected {expect_region_count} region_annotations, got {len(regs)}"
        )
        if expect_region_count > 0:
            files_map = manifest.get("files") or {}
            assert "region_annotations" in files_map and "region_callout" in files_map, (
                f"{context}: region_annotations/region_callout missing from files map: {files_map}"
            )
            assert (pdir / "region_annotations.json").is_file()
            assert (pdir / "region_callout.png").is_file()

    zip_path = pdir / "bundle.zip"
    assert zip_path.is_file(), f"{context}: missing bundle.zip"
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.testzip() is None, f"{context}: corrupt bundle.zip"
        names = set(zf.namelist())
        required = {
            "cricut_joy_xtra.svg",
            "test_cut_coupon.svg",
            "registration_jig.svg",
            "CRICUT_INSTRUCTIONS.txt",
            "preview_25d.png",
            "assembly_blueprint.png",
            "3d_explorer.html",
        }
        assert required.issubset(names), f"{context}: bundle.zip missing entries: {required - names}"
        assert zf.read("cricut_joy_xtra.svg").decode("utf-8") == svg_disk, (
            f"{context}: bundle.zip cricut_joy_xtra.svg out of sync with disk (heirloom L00 overwritten?)"
        )
        assert zf.read("test_cut_coupon.svg").decode("utf-8") == coupon_disk
        assert zf.read("registration_jig.svg").decode("utf-8") == jig_disk
        assert zf.read("CRICUT_INSTRUCTIONS.txt").decode("utf-8") == instr_disk, (
            f"{context}: bundle.zip CRICUT_INSTRUCTIONS.txt out of sync with disk"
        )


# ---------------------------------------------------------------------------
# Target 1: Combined Multi-Feature Stack Matrix (6 Fonts x Modes x Finishes x Maker-Suite)
# ---------------------------------------------------------------------------
def fuzz_target_1_combined_stack_matrix(
    rng: random.Random,
    *,
    is_soak: bool,
    n_builds: int,
    require_wasm: bool,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cases_run = 0
    svg_audits = 0

    # 1a. Verify paper-finish aliases (matte, glitter, metallic, pearlescent, textured, vellum)
    expected_finish_map = {
        "matte": "matte",
        "glitter": "glitter",
        "metallic": "metallic_foil",
        "pearlescent": "shimmer",
        "textured": "matte",
        "vellum": "vellum",
    }
    for raw_fin, canon_fin in expected_finish_map.items():
        assert normalize_paper_finish(raw_fin) == canon_fin
        cases_run += 1

    # 1b. Verify friendly personal_inlay_motif aliases via server._normalize_draft_spec_dict
    for alias_name, canon_motif in FRIENDLY_INLAY_ALIASES.items():
        sp_obj, sp_dict = srv_mod._normalize_draft_spec_dict({
            "prompt": "Winter pine cabin",
            "personal_inlay_motif": alias_name,
        })
        assert sp_obj.personal_inlay_motif == canon_motif, f"Alias {alias_name!r} -> {sp_obj.personal_inlay_motif!r}"
        assert sp_dict["personal_inlay_motif"] == canon_motif
        cases_run += 1

    # 1c. Weld-banner typography x punctuation x finish matrix across shadowbox_framed & diecut_cake_topper
    h_sb, w_sb = int(round(177.8 * 5.0)) + 50, int(round(127.0 * 5.0)) + 50
    sb_m0 = np.ones((h_sb, w_sb), dtype=bool)
    sb_m1 = np.zeros((h_sb, w_sb), dtype=bool)
    sb_m1[int(h_sb * 0.55) :, :] = True
    sb_m2 = np.zeros((h_sb, w_sb), dtype=bool)
    sb_m2[int(h_sb * 0.68) :, :] = True
    sb_masks = [sb_m0, sb_m1, sb_m2]

    h_dc, w_dc = 520, 420
    yy_d, xx_d = np.ogrid[:h_dc, :w_dc]
    dc_m0 = ((xx_d - 210) ** 2 + (yy_d - 240) ** 2) <= 170 ** 2
    dc_m1 = ((xx_d - 210) ** 2 + (yy_d - 240) ** 2) <= 145 ** 2
    dc_m2 = ((xx_d - 210) ** 2 + (yy_d - 255) ** 2) <= 115 ** 2
    dc_masks = [dc_m0, dc_m1, dc_m2]

    all_combos: List[Tuple[str, str, str, str, str]] = [
        (craft_mode, fam, lmode, fin, phrase)
        for craft_mode in ("shadowbox_framed", "diecut_cake_topper")
        for fam in CURATED_FONT_FAMILIES
        for lmode in ("stencil_cutout", "applique_letters")
        for fin in ("matte", "glitter")
        for phrase in PUNCTUATED_PHRASES
    ]
    if is_soak:
        selected_combos = all_combos  # All 144 combinations!
    else:
        # Orthogonal 6-combo covering array hitting all 6 fonts, both craft modes, both lettering modes, both finishes & all 3 phrases
        selected_combos = [
            (
                "shadowbox_framed" if idx_c % 2 == 0 else "diecut_cake_topper",
                fam,
                "stencil_cutout" if idx_c % 2 == 0 else "applique_letters",
                "matte" if (idx_c // 2) % 2 == 0 else "glitter",
                PUNCTUATED_PHRASES[idx_c % len(PUNCTUATED_PHRASES)],
            )
            for idx_c, fam in enumerate(CURATED_FONT_FAMILIES)
        ]

    pal_4 = ["#1B2A4A", "#1B432C", "#D4962A", "#F6F1E3"]

    def _check_one_banner_combo(combo: Tuple[str, str, str, str, str]) -> None:
        craft_mode, fam, lmode, fin, phrase = combo
        allow_mp = lmode == "applique_letters"
        is_sb = craft_mode == "shadowbox_framed"
        res_wb = layer_stack.weld_banner(
            sb_masks if is_sb else dc_masks,
            ["#1B2A4A", "#1B432C", "#D4962A"],
            ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE"],
            5.0,
            127.0 if is_sb else (w_dc / 5.0),
            177.8 if is_sb else (h_dc / 5.0),
            phrase,
            mode=craft_mode,
            frame_shape="arch" if is_sb else None,
            pad_px=25 if is_sb else 0,
            custom_palette=pal_4,
            palette_locked=True,
            palette_finishes={hx: fin for hx in pal_4},
            font_style=fam,
            lettering_mode=lmode,
            allow_multipiece_applique=allow_mp,
            enable_pen_accents=False,
        )
        assert res_wb["font_style"] == fam
        assert res_wb["lettering_mode"] == lmode
        assert res_wb["pen_draw_paths"] == []
        for col_hx in res_wb["colors"]:
            assert col_hx.upper() in pal_4
        if lmode == "stencil_cutout":
            assert int(res_wb["text_piece_count"]) == 1
            assert int(res_wb["expected_text_apertures"]) >= 5
        else:
            assert int(res_wb["text_piece_count"]) >= 4

    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(_check_one_banner_combo, selected_combos):
            cases_run += 1

    # 1d. Full Orchestrator + Store + Maker-Suite + WASM + VirtualCricutVM multi-feature builds
    # Always include:
    #   Case 0: 55x55 mm small diecut_ornament with keepsake_pocket=True graceful fallback + L00 pen colophon + inlay
    #   Case 1: 5x7" arch shadowbox_framed with applique_letters + locked glitter/pearlescent/textured palette + 4-slot pocket + L00 pen + inlay
    #   Case 2: 8x8" oval shadowbox_framed with gentle_hands (>=1.60mm) + 30/45/60m time budget + stencil_cutout + 4-slot pocket + L00 pen + inlay
    with tempfile.TemporaryDirectory(prefix="vibecut_xf_mat_") as tmp_str:
        pbase = Path(tmp_str)
        for b_idx in range(n_builds):
            pal = list(CURATED_LOCKED_PALETTES[b_idx % len(CURATED_LOCKED_PALETTES)])
            fin_a = FINISH_INPUTS[b_idx % len(FINISH_INPUTS)]
            fin_b = FINISH_INPUTS[(b_idx + 1) % len(FINISH_INPUTS)]
            fin_map = {pal[0]: fin_a, pal[2]: "glitter" if b_idx % 2 == 1 else fin_b, pal[3]: "pearlescent"}
            fam = CURATED_FONT_FAMILIES[b_idx % len(CURATED_FONT_FAMILIES)]
            phrase = PUNCTUATED_PHRASES[b_idx % len(PUNCTUATED_PHRASES)]
            motif = CANONICAL_ACTIVE_INLAYS[b_idx % len(CANONICAL_ACTIVE_INLAYS)]
            t_budget = (30, 45, 60)[b_idx % 3]

            if b_idx == 0:
                # 55x55 mm small ornament graceful keepsake pocket fallback + L00 dedication + eyelet
                sp = CraftSpec(
                    prompt="Compact winter pine ornament",
                    mode="diecut_ornament",
                    w_mm=55.0,
                    h_mm=55.0,
                    frame_shape="none",
                    max_layers=7,
                    converter_id="v8_peel_hardened",
                    use_semantic_adaptation=False,
                    custom_palette=pal,
                    palette_locked=True,
                    palette_finishes=fin_map,
                    ergonomic_preset="gentle_hands",
                    time_budget_min=30,
                    heirloom_dedication="JOY 2026!",
                    heirloom_keepsake_pocket=True,
                    personal_inlay_motif=motif,
                    enable_pen_accents=False,
                    swarm_personas=1,
                    max_orchestration_rounds=1,
                )
                art_rgb = _make_synthetic_flat_artwork(pal, 260, 260, variant=b_idx)
                exp_pocket: Optional[bool] = False
            else:
                preset_key = ("5x7", "8x8", "6in")[(b_idx - 1) % 3]
                w_mm, h_mm = SIZE_PRESETS_MM[preset_key]
                is_gentle = (b_idx % 2 == 0)
                lmode = "stencil_cutout" if is_gentle else rng.choice(("applique_letters", "stencil_cutout"))
                if b_idx == 1:
                    lmode = "applique_letters"
                    is_gentle = False
                sp = CraftSpec(
                    prompt=f"Layered mountain pine sanctuary {b_idx}",
                    mode="shadowbox_framed",
                    w_mm=w_mm,
                    h_mm=h_mm,
                    frame_shape=("arch", "oval", "scalloped")[b_idx % 3],
                    max_layers=10,
                    custom_text=phrase,
                    font_style=fam,
                    lettering_mode=lmode,
                    allow_multipiece_applique=(lmode == "applique_letters"),
                    converter_id="v8_peel_hardened",
                    use_semantic_adaptation=False,
                    custom_palette=pal,
                    palette_locked=True,
                    palette_finishes=fin_map,
                    ergonomic_preset="gentle_hands" if is_gentle else "standard",
                    time_budget_min=t_budget,
                    heirloom_dedication=f"FOR FAMILY #{b_idx} - 2026!",
                    heirloom_keepsake_pocket=True,
                    personal_inlay_motif=motif,
                    enable_pen_accents=False,
                    swarm_personas=1,
                    max_orchestration_rounds=1,
                )
                art_rgb = _make_synthetic_flat_artwork(
                    pal,
                    360,
                    int(round(360 * h_mm / w_mm)),
                    variant=b_idx,
                )
                exp_pocket = True

            pid = f"proj_xf_mat_{b_idx:03d}"
            bundle = generate_project(
                art_rgb,
                sp,
                pbase,
                run_wasm_single,
                project_id=pid,
            )
            b_dict = bundle.to_dict()
            pdir = pbase / pid
            assert bundle.qa_overall == "PASS" and bundle.ready_to_cut is True, (
                f"matrix_build[{b_idx}] failed QA: {b_dict.get('severe_defects')} {b_dict.get('qa_checks')}"
            )
            if sp.ergonomic_preset == "gentle_hands":
                assert bundle.layers <= GENTLE_HANDS_MAX_LAYERS
                assert bundle.spec["allow_multipiece_applique"] is False
                assert bundle.spec["lettering_mode"] == "stencil_cutout"
                hm = (b_dict.get("maker_suite") or {}).get("tsuri_heatmap") or {}
                ergo = (b_dict.get("maker_suite") or {}).get("ergonomics") or {}
                assert float(hm.get("overall_min_neck_mm", 0.0)) >= GENTLE_HANDS_MIN_PEEL_NECK_MM, (
                    f"Gentle-Hands neck < 1.60mm on {pid}: {hm}"
                )
                assert ergo.get("checks", {}).get("peel_neck_ok") is True, (
                    f"Gentle-Hands peel_neck_ok=False on {pid}: {ergo}"
                )

            _assert_bundle_zip_and_heirloom_consistency(
                pdir,
                b_dict,
                expect_dedication=True,
                expect_pocket_applied=exp_pocket,
                expect_locked_palette=pal,
                context=f"matrix_build[{b_idx}]",
            )
            svg_audits += _audit_three_project_svgs(
                pdir,
                b_dict,
                context=f"matrix_build[{b_idx}]",
                require_wasm=require_wasm,
            )
            cases_run += 1

    return {"cases": cases_run, "svg_audits": svg_audits, "elapsed_s": round(time.perf_counter() - t0, 3)}


# ---------------------------------------------------------------------------
# Target 2: Full HTTP Lifecycle Mutation Sequences (Stage -> Reticle -> Build -> Recolor -> Resume)
# ---------------------------------------------------------------------------
def fuzz_target_2_http_lifecycle_sequences(
    rng: random.Random,
    *,
    is_soak: bool,
    n_sequences: int,
    require_wasm: bool,
    phase: str = "all",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cases_run = 0
    svg_audits = 0

    sample_img = np.asarray(Image.open(resolve_sample("mountain_cabin")).convert("RGB"))
    buf_png = io.BytesIO()
    Image.fromarray(sample_img).save(buf_png, format="PNG")
    sample_png_bytes = buf_png.getvalue()

    with tempfile.TemporaryDirectory(prefix="vibecut_xf_http_") as tmp_str:
        pbase = Path(tmp_str)
        orig_srv = srv_mod.PROJECTS_DIR
        srv_mod.PROJECTS_DIR = pbase
        try:
            client = TestClient(srv_mod.app, raise_server_exceptions=False)

            for seq_i in range(n_sequences):
                pal = list(CURATED_LOCKED_PALETTES[seq_i % len(CURATED_LOCKED_PALETTES)])
                fin_map = {
                    pal[0]: FINISH_INPUTS[seq_i % len(FINISH_INPUTS)],
                    pal[1]: "textured",
                    pal[2]: "glitter",
                    pal[3]: "pearlescent",
                }
                alias_key = tuple(FRIENDLY_INLAY_ALIASES.keys())[seq_i % len(FRIENDLY_INLAY_ALIASES)]
                expected_canon_motif = FRIENDLY_INLAY_ALIASES[alias_key]
                init_font = CURATED_FONT_FAMILIES[seq_i % len(CURATED_FONT_FAMILIES)]
                init_phrase = PUNCTUATED_PHRASES[seq_i % len(PUNCTUATED_PHRASES)] if is_soak else ""
                init_lmode = "applique_letters" if seq_i % 2 == 0 else "stencil_cutout"
                preset = "5x7" if seq_i % 2 == 0 else "8x8"
                max_l_seq = 9 if is_soak else 6
                size_spec_fields: Dict[str, Any] = (
                    {"size_preset": preset}
                    if is_soak
                    else {"w_mm": 100.0, "h_mm": 124.0}
                )

                # Step 1: Stage source project with spatial reticle annotations & friendly motif alias
                init_pins = [
                    {
                        "bbox_1000": [120, 180, 420, 620],
                        "label": "Upper-Center",
                        "comment": "Keep winter moon bold and crisp",
                        "target_artifact": "source_img",
                    },
                    {
                        "bbox_1000": [540, 220, 860, 780],
                        "label": "Lower-Center",
                        "comment": "Clean cabin roof silhouette",
                        "target_artifact": "adapted_img",
                    },
                ]
                art_w = 360 if is_soak else 200
                art_h = (int(round(art_w * (177.8 / 127.0))) if preset == "5x7" else art_w) if is_soak else 248
                art_rgb = _make_synthetic_flat_artwork(pal, art_w, art_h, variant=seq_i)
                art_buf = io.BytesIO()
                Image.fromarray(art_rgb).save(art_buf, format="PNG")
                r_up = client.post(
                    "/api/chat/upload",
                    files={"file": (f"art_{seq_i}.png", art_buf.getvalue(), "image/png")},
                    data={
                        "prompt": f"Winter cabin heirloom shadowbox {seq_i}",
                        "spec_json": json.dumps({
                            "mode": "shadowbox_framed",
                            **size_spec_fields,
                            "frame_shape": ("arch", "oval", "scalloped")[seq_i % 3],
                            "max_layers": max_l_seq,
                            "converter_id": "v8_peel_hardened",
                            "use_semantic_adaptation": False,
                            "custom_text": init_phrase,
                            "font_style": init_font,
                            "lettering_mode": init_lmode,
                            "allow_multipiece_applique": (init_lmode == "applique_letters"),
                            "enable_pen_accents": False,
                            "custom_palette": pal,
                            "palette_locked": True,
                            "palette_finishes": fin_map,
                            "ergonomic_preset": "standard",
                            "time_budget_min": 60,
                            "heirloom_dedication": f"HEIRLOOM SEQ {seq_i} - 2026!",
                            "heirloom_keepsake_pocket": True,
                            "personal_inlay_motif": alias_key,
                            "swarm_personas": 1,
                            "max_orchestration_rounds": 1,
                        }),
                    },
                )
                assert r_up.status_code == 200, r_up.text
                pid = r_up.json()["project_id"]
                assert r_up.json()["draft_spec"]["personal_inlay_motif"] == expected_canon_motif
                cases_run += 1

                # Attach spatial reticle pins across source_img / adapted_img
                r_ann = client.post(
                    f"/api/projects/{pid}/annotations",
                    json={"region_annotations": init_pins, "target_artifact": "source_img"},
                )
                assert r_ann.status_code == 200, r_ann.text
                assert len(r_ann.json()["region_annotations"]) == 2
                cases_run += 1

                # Step 2: Build physical bundle & attach preview_25d spatial reticle pin
                preview_pins = init_pins + [
                    {
                        "bbox_1000": [620, 180, 900, 820],
                        "label": "Greeting-Plaque",
                        "comment": "Verify greeting plaque centering",
                        "target_artifact": "preview_25d",
                    }
                ]
                r_bld = client.post(
                    "/api/projects/stage",
                    json={
                        "stage": "build",
                        "project_id": pid,
                        "region_annotations": preview_pins,
                    },
                )
                assert r_bld.status_code == 200, r_bld.text
                proj_bld = _strict_json_loads(r_bld.text, f"http_build[{seq_i}]")["project"]
                assert proj_bld["ready_to_cut"] is True, proj_bld
                pdir = pbase / pid

                # Materialize / verify GET /api/projects/{id}/maker-suite
                if phase in ("all", "recolor"):
                    r_ms = client.get(f"/api/projects/{pid}/maker-suite")
                    assert r_ms.status_code == 200, r_ms.text
                    ms_body = _strict_json_loads(r_ms.text, f"http_maker_suite[{seq_i}]")
                    assert ms_body["maker_suite"]["heirloom"]["backplate_telemetry"]["dedication_applied"] is True
                    assert ms_body["maker_suite"]["heirloom"]["backplate_telemetry"]["keepsake_pocket_applied"] is True

                _assert_bundle_zip_and_heirloom_consistency(
                    pdir,
                    proj_bld,
                    expect_dedication=True,
                    expect_pocket_applied=True,
                    expect_locked_palette=pal,
                    expect_region_count=3,
                    context=f"http_build[{seq_i}]",
                )
                if is_soak:
                    svg_audits += _audit_three_project_svgs(
                        pdir, proj_bld, context=f"http_build[{seq_i}]", require_wasm=require_wasm
                    )
                cases_run += 1

                if phase in ("all", "recolor"):
                    # Step 3a: Adversarial unowned color on /recolor MUST return 422 without corrupting project!
                    unowned_hex = "#FF00FF"
                    assert unowned_hex not in pal
                    ver_before = int(proj_bld["version"])
                    r_bad_rec = client.post(
                        f"/api/projects/{pid}/recolor",
                        json={"layer_color_overrides": {"1": unowned_hex}},
                    )
                    assert r_bad_rec.status_code == 422, f"Expected 422 on locked palette breach: {r_bad_rec.status_code} {r_bad_rec.text}"
                    bad_payload = _strict_json_loads(r_bad_rec.text, f"http_bad_recolor[{seq_i}]")
                    assert any(
                        d.get("code") == "SEVERE_PALETTE_LOCK_VIOLATION"
                        for d in (bad_payload.get("severe_defects") or [])
                    ), bad_payload
                    r_check_intact = client.get(f"/api/projects/{pid}")
                    assert r_check_intact.status_code == 200
                    assert int(r_check_intact.json()["version"]) == ver_before
                    assert r_check_intact.json()["ready_to_cut"] is True
                    cases_run += 1

                    # Step 3b: Valid owned color on /recolor (and /recolor-layers) MUST preserve L00 heirloom & reticle pins!
                    recolor_route = "/recolor" if seq_i % 2 == 0 else "/recolor-layers"
                    r_rec = client.post(
                        f"/api/projects/{pid}{recolor_route}",
                        json={"layer_color_overrides": {"1": pal[(seq_i + 2) % len(pal)]}},
                    )
                    assert r_rec.status_code == 200, r_rec.text
                    proj_rec = _strict_json_loads(r_rec.text, f"http_recolor[{seq_i}]")
                    assert proj_rec["ready_to_cut"] is True
                    _assert_bundle_zip_and_heirloom_consistency(
                        pdir,
                        proj_rec,
                        expect_dedication=True,
                        expect_pocket_applied=True,
                        expect_locked_palette=pal,
                        expect_region_count=3,
                        context=f"http_recolor[{seq_i}]",
                    )
                    cases_run += 1

                if phase in ("all", "resume"):
                    # Step 4: POST /api/projects/{id}/resume (resume_from="layers") mutating multiple subsystems at once!
                    next_font = CURATED_FONT_FAMILIES[(seq_i + 3) % len(CURATED_FONT_FAMILIES)]
                    next_motif = CANONICAL_ACTIVE_INLAYS[(seq_i + 2) % len(CANONICAL_ACTIVE_INLAYS)]
                    next_ded = f"UPDATED HEIRLOOM #{seq_i} & CO!"
                    resume_body: Dict[str, Any] = {
                        "resume_from": "layers",
                        "ergonomic_preset": "gentle_hands",
                        "time_budget_min": 45,
                        "personal_inlay_motif": next_motif,
                        "heirloom_dedication": next_ded,
                        "font_style": next_font,
                        "layer_color_overrides": {"2": pal[(seq_i + 1) % len(pal)]},
                    }
                    if not is_soak:
                        resume_body["custom_text"] = "JOY!"
                    r_res = client.post(
                        f"/api/projects/{pid}/resume",
                        json=resume_body,
                    )
                    assert r_res.status_code == 200, r_res.text
                    proj_res = _strict_json_loads(r_res.text, f"http_resume_layers[{seq_i}]")
                    assert proj_res["ready_to_cut"] is True, proj_res
                    assert proj_res["spec"]["ergonomic_preset"] == "gentle_hands"
                    assert proj_res["spec"]["allow_multipiece_applique"] is False
                    assert proj_res["spec"]["lettering_mode"] == "stencil_cutout"
                    assert proj_res["spec"]["personal_inlay_motif"] == next_motif
                    assert proj_res["spec"]["heirloom_dedication"] == next_ded
                    assert proj_res["layers"] <= GENTLE_HANDS_MAX_LAYERS

                    hm_res = proj_res["maker_suite"]["tsuri_heatmap"]
                    ergo_res = proj_res["maker_suite"]["ergonomics"]
                    assert float(hm_res["overall_min_neck_mm"]) >= GENTLE_HANDS_MIN_PEEL_NECK_MM, hm_res
                    assert hm_res["anti_scam_verdict"] == "CERTIFIED_PHYSICAL_STRATA", hm_res
                    assert ergo_res["checks"]["peel_neck_ok"] is True, ergo_res

                    _assert_bundle_zip_and_heirloom_consistency(
                        pdir,
                        proj_res,
                        expect_dedication=True,
                        expect_pocket_applied=True,
                        expect_locked_palette=pal,
                        expect_region_count=3,
                        context=f"http_resume_layers[{seq_i}]",
                    )
                    svg_audits += _audit_three_project_svgs(
                        pdir, proj_res, context=f"http_resume_layers[{seq_i}]", require_wasm=require_wasm
                    )
                    cases_run += 1

            if is_soak:
                # Also verify multipart POST /api/generate directly accepts Maker-Suite Form parameters!
                r_gen = client.post(
                    "/api/generate",
                    files={"file": ("cabin.png", sample_png_bytes, "image/png")},
                    data={
                        "prompt": "Multipart generate Maker-Suite parity check",
                        "mode": "shadowbox_framed",
                        "size_preset": "5x7",
                        "frame_shape": "arch",
                        "max_layers": "10",
                        "converter_id": "v8_peel_hardened",
                        "use_semantic_adaptation": "false",
                        "ergonomic_preset": "gentle_hands",
                        "time_budget_min": "30",
                        "heirloom_dedication": "MULTIPART JOY 2026!",
                        "heirloom_keepsake_pocket": "true",
                        "personal_inlay_motif": "pine_crest",
                        "swarm_personas": "1",
                        "max_orchestration_rounds": "1",
                    },
                )
                assert r_gen.status_code == 200, r_gen.text
                gen_proj = _strict_json_loads(r_gen.text, "http_multipart_generate")
                assert gen_proj["ready_to_cut"] is True
                assert gen_proj["pen_layers"] == 1
                assert gen_proj["layers"] <= 7  # 30-min budget caps max_layers <= 7
                _assert_bundle_zip_and_heirloom_consistency(
                    pbase / gen_proj["project_id"],
                    gen_proj,
                    expect_dedication=True,
                    expect_pocket_applied=True,
                    context="http_multipart_generate",
                )
                svg_audits += _audit_three_project_svgs(
                    pbase / gen_proj["project_id"],
                    gen_proj,
                    context="http_multipart_generate",
                    require_wasm=require_wasm,
                )
                cases_run += 1
        finally:
            srv_mod.PROJECTS_DIR = orig_srv

    return {"cases": cases_run, "svg_audits": svg_audits, "elapsed_s": round(time.perf_counter() - t0, 3)}


# ---------------------------------------------------------------------------
# Target 3: MCP Multi-Feature Parity (<= 1 MiB, allow_nan=False, Zero Stdout Noise)
# ---------------------------------------------------------------------------
def _call_mcp_checked(
    req_id: int,
    tool_name: str,
    arguments: Dict[str, Any],
    *,
    expect_error: bool = False,
) -> Dict[str, Any]:
    """Invoke mcp_mod.handle_jsonrpc_message asserting zero stdout pollution and <= 1 MiB strict JSON."""
    stdout_capture = io.StringIO()
    with redirect_stdout(stdout_capture):
        resp = mcp_mod.handle_jsonrpc_message({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        })
    leaked = stdout_capture.getvalue()
    assert leaked == "", f"MCP tool {tool_name} polluted stdout with {len(leaked)} bytes: {leaked[:160]!r}"
    assert isinstance(resp, dict) and "result" in resp, f"Malformed MCP JSON-RPC response on {tool_name}: {resp}"
    res = resp["result"]
    encoded = json.dumps(res, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    assert len(encoded) <= MAX_MCP_RESULT_BYTES, (
        f"MCP {tool_name} exceeded 1 MiB ({len(encoded)} bytes)"
    )
    _strict_json_loads(encoded.decode("utf-8"), f"MCP[{tool_name}]")
    assert bool(res.get("isError", False)) is expect_error, (
        f"MCP {tool_name} expected isError={expect_error}, got {res}"
    )
    return res


def fuzz_target_3_mcp_multi_feature_parity(
    rng: random.Random,
    *,
    is_soak: bool,
    n_cycles: int,
    require_wasm: bool,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cases_run = 0
    svg_audits = 0
    rpc_id = 1

    with tempfile.TemporaryDirectory(prefix="vibecut_xf_mcp_") as tmp_str:
        base_dir = Path(tmp_str)
        pbase = base_dir / "projects"
        art_staging = base_dir / "staged_inputs"
        pbase.mkdir(parents=True, exist_ok=True)
        art_staging.mkdir(parents=True, exist_ok=True)

        orig_srv = srv_mod.PROJECTS_DIR
        orig_mcp_pdir = mcp_mod.PROJECTS_DIR
        orig_mcp_data = mcp_mod.DATA_DIR
        srv_mod.PROJECTS_DIR = pbase
        mcp_mod.PROJECTS_DIR = pbase
        mcp_mod.DATA_DIR = base_dir / ".vibecut_mcp_data"
        try:
            for cyc in range(n_cycles):
                pal = list(CURATED_LOCKED_PALETTES[(cyc + 1) % len(CURATED_LOCKED_PALETTES)])
                fin_map = {
                    pal[0]: "textured",
                    pal[1]: "metallic",
                    pal[2]: "glitter",
                    pal[3]: "pearlescent",
                }
                pid = f"proj_mcp_xf_{cyc:03d}"
                fam = CURATED_FONT_FAMILIES[(cyc + 2) % len(CURATED_FONT_FAMILIES)]
                phrase = PUNCTUATED_PHRASES[(cyc + 1) % len(PUNCTUATED_PHRASES)]
                alias_inlay = tuple(FRIENDLY_INLAY_ALIASES.keys())[(cyc + 3) % len(FRIENDLY_INLAY_ALIASES)]
                canon_inlay = FRIENDLY_INLAY_ALIASES[alias_inlay]

                # 1. vibecut_create_or_update_draft
                mcp_mode = "shadowbox_framed" if is_soak else "diecut_ornament"
                mcp_size_args: Dict[str, Any] = (
                    {"size_preset": "5x7" if cyc % 2 == 0 else "8x8"}
                    if is_soak
                    else {"w_mm": 64.0, "h_mm": 64.0}
                )
                res_draft = _call_mcp_checked(
                    rpc_id,
                    "vibecut_create_or_update_draft",
                    {
                        "project_id": pid,
                        "prompt": f"MCP unified multi-feature lantern {cyc}",
                        "mode": mcp_mode,
                        **mcp_size_args,
                        "frame_shape": ("arch", "oval", "scalloped")[cyc % 3] if is_soak else "none",
                        "max_layers": 9 if is_soak else 5,
                        "converter_id": "v8_peel_hardened",
                        "use_semantic_adaptation": False,
                        "custom_text": phrase if is_soak else "",
                        "font_style": fam,
                        "lettering_mode": "applique_letters" if is_soak else "stencil_cutout",
                        "allow_multipiece_applique": bool(is_soak),
                        "enable_pen_accents": False,
                        "custom_palette": pal,
                        "palette_locked": True,
                        "palette_finishes": fin_map,
                        "ergonomic_preset": "standard",
                        "time_budget_min": 60,
                        "heirloom_dedication": f"MCP HEIRLOOM {cyc}!",
                        "heirloom_keepsake_pocket": True,
                        "personal_inlay_motif": alias_inlay,
                    },
                )
                rpc_id += 1
                cases_run += 1
                assert res_draft["structuredContent"]["spec"]["personal_inlay_motif"] == canon_inlay

                # 2. vibecut_ingest_artwork
                src_img_path = art_staging / f"src_{cyc}.png"
                art_w_m = 360 if is_soak else 180
                art_h_m = (504 if cyc % 2 == 0 else 360) if is_soak else 180
                art_rgb = _make_synthetic_flat_artwork(pal, art_w_m, art_h_m, variant=cyc)
                Image.fromarray(art_rgb).save(src_img_path, format="PNG")
                _call_mcp_checked(
                    rpc_id,
                    "vibecut_ingest_artwork",
                    {
                        "project_id": pid,
                        "source_image_path": str(src_img_path),
                    },
                )
                rpc_id += 1
                cases_run += 1

                # 3. vibecut_app_studio_action (save_annotations + maker_suite_preview)
                mcp_pins = [
                    {
                        "bbox_1000": [140, 200, 440, 660],
                        "label": "Focal-Moon",
                        "comment": "Preserve crisp moon contrast",
                        "target_artifact": "source_img",
                    }
                ]
                res_ann = _call_mcp_checked(
                    rpc_id,
                    "vibecut_app_studio_action",
                    {
                        "action": "save_annotations",
                        "project_id": pid,
                        "payload": {"region_annotations": mcp_pins, "target_artifact": "source_img"},
                    },
                )
                rpc_id += 1
                cases_run += 1
                assert len(res_ann["structuredContent"]["region_annotations"]) == 1

                _call_mcp_checked(
                    rpc_id,
                    "vibecut_app_studio_action",
                    {
                        "action": "maker_suite_preview",
                        "payload": {
                            "spec": res_draft["structuredContent"]["spec"],
                            "include_svgs": True,
                        },
                    },
                )
                rpc_id += 1
                cases_run += 1

                # 4. vibecut_compile_and_audit
                res_comp = _call_mcp_checked(
                    rpc_id,
                    "vibecut_compile_and_audit",
                    {
                        "project_id": pid,
                        "spec_updates": {"swarm_personas": 1, "max_orchestration_rounds": 1},
                        "use_host_driver": True,
                    },
                )
                rpc_id += 1
                cases_run += 1
                sc_comp = res_comp["structuredContent"]
                assert sc_comp["ready_to_cut"] is True, sc_comp
                assert sc_comp["virtual_cricut_vm"]["passed"] is True

                pdir = pbase / pid
                man_comp = _strict_json_loads((pdir / "manifest.json").read_text(encoding="utf-8"), f"mcp_comp[{cyc}]")
                exp_mcp_pocket: Optional[bool] = True if is_soak else None
                _assert_bundle_zip_and_heirloom_consistency(
                    pdir,
                    man_comp,
                    expect_dedication=True,
                    expect_pocket_applied=exp_mcp_pocket,
                    expect_locked_palette=pal,
                    expect_region_count=1,
                    context=f"mcp_compile[{cyc}]",
                )

                # 5. vibecut_recolor_or_resume: unowned hex MUST return isError=True (422) without corrupting project!
                res_bad = _call_mcp_checked(
                    rpc_id,
                    "vibecut_recolor_or_resume",
                    {
                        "project_id": pid,
                        "recolor_only": True,
                        "layer_color_overrides": {"1": "#00FFAA"},
                    },
                    expect_error=True,
                )
                rpc_id += 1
                cases_run += 1
                assert res_bad["structuredContent"]["status_code"] == 422
                assert any(
                    d.get("code") == "SEVERE_PALETTE_LOCK_VIOLATION"
                    for d in (res_bad["structuredContent"].get("severe_defects") or [])
                )

                # 6. vibecut_recolor_or_resume: valid resume_from="layers" mutating Gentle-Hands, inlay & dedication
                next_motif = CANONICAL_ACTIVE_INLAYS[(cyc + 1) % len(CANONICAL_ACTIVE_INLAYS)]
                res_upd = _call_mcp_checked(
                    rpc_id,
                    "vibecut_recolor_or_resume",
                    {
                        "project_id": pid,
                        "resume_from": "layers",
                        "layer_color_overrides": {"1": pal[(cyc + 2) % len(pal)]},
                        "spec_updates": {
                            "ergonomic_preset": "gentle_hands",
                            "time_budget_min": 45,
                            "personal_inlay_motif": next_motif,
                            "heirloom_dedication": f"MCP RESUMED {cyc}!",
                            "font_style": CURATED_FONT_FAMILIES[(cyc + 4) % len(CURATED_FONT_FAMILIES)],
                        },
                    },
                )
                rpc_id += 1
                cases_run += 1
                assert res_upd["structuredContent"]["ready_to_cut"] is True

                # 7. vibecut_app_get_state & vibecut_app_read_artifact across all Maker-Suite & Reticle artifacts
                for st_act in ("project", "readiness", "maker_suite", "projects"):
                    _call_mcp_checked(
                        rpc_id,
                        "vibecut_app_get_state",
                        {"action": st_act, "project_id": pid},
                    )
                    rpc_id += 1
                    cases_run += 1

                for art_fn, art_mode in (
                    ("cricut_joy_xtra.svg", "text"),
                    ("test_cut_coupon.svg", "text"),
                    ("registration_jig.svg", "text"),
                    ("tsuri_heatmap.json", "json"),
                    ("region_annotations.json", "json"),
                    ("region_callout.png", "data_uri"),
                    ("bundle.zip", "base64"),
                ):
                    _call_mcp_checked(
                        rpc_id,
                        "vibecut_app_read_artifact",
                        {"kind": "project", "project_id": pid, "filename": art_fn, "mode": art_mode},
                    )
                    rpc_id += 1
                    cases_run += 1

                man_after = _strict_json_loads((pdir / "manifest.json").read_text(encoding="utf-8"), f"mcp_after[{cyc}]")
                _assert_bundle_zip_and_heirloom_consistency(
                    pdir,
                    man_after,
                    expect_dedication=True,
                    expect_pocket_applied=exp_mcp_pocket,
                    expect_locked_palette=pal,
                    expect_region_count=1,
                    context=f"mcp_resumed[{cyc}]",
                )
                svg_audits += _audit_three_project_svgs(
                    pdir,
                    man_after,
                    context=f"mcp_resumed[{cyc}]",
                    require_wasm=require_wasm,
                )
        finally:
            srv_mod.PROJECTS_DIR = orig_srv
            mcp_mod.PROJECTS_DIR = orig_mcp_pdir
            mcp_mod.DATA_DIR = orig_mcp_data

    return {"cases": cases_run, "svg_audits": svg_audits, "elapsed_s": round(time.perf_counter() - t0, 3)}


def _worker_target_1(seed: int, is_soak: bool, n_builds: int, require_wasm: bool) -> Dict[str, Any]:
    with _offline_deterministic_env():
        return fuzz_target_1_combined_stack_matrix(
            random.Random(seed), is_soak=is_soak, n_builds=n_builds, require_wasm=require_wasm
        )


def _worker_target_2(
    seed: int, is_soak: bool, n_sequences: int, require_wasm: bool, phase: str = "all"
) -> Dict[str, Any]:
    with _offline_deterministic_env():
        return fuzz_target_2_http_lifecycle_sequences(
            random.Random(seed), is_soak=is_soak, n_sequences=n_sequences, require_wasm=require_wasm, phase=phase
        )


def _worker_target_3(seed: int, is_soak: bool, n_cycles: int, require_wasm: bool) -> Dict[str, Any]:
    with _offline_deterministic_env():
        return fuzz_target_3_mcp_multi_feature_parity(
            random.Random(seed), is_soak=is_soak, n_cycles=n_cycles, require_wasm=require_wasm
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Unified Cross-Feature Interaction & Multi-Subsystem Lifecycle Fuzz Suite."
    )
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--quick", action="store_true", help="Fast deterministic CI fuzz pass (< 35s).")
    mode_grp.add_argument("--soak", action="store_true", help="Deep deterministic multi-seed soak campaign.")
    parser.add_argument("--seed", type=int, default=20261226, help="Deterministic PRNG seed.")
    args = parser.parse_args()

    is_soak = bool(args.soak) or not bool(args.quick)
    if args.quick:
        is_soak = False
    mode_name = "SOAK" if is_soak else "QUICK"

    rng = random.Random(args.seed)
    seed_t1 = rng.randrange(0, 2**31 - 1)
    seed_t2 = rng.randrange(0, 2**31 - 1)
    seed_t3 = rng.randrange(0, 2**31 - 1)
    has_wasm = _wasm_runtime_available()
    n_builds = 6 if is_soak else 1
    n_http_seq = 2 if is_soak else 1
    n_mcp_cyc = 2 if is_soak else 1

    t_start = time.perf_counter()
    print(
        f"[fuzz_cross_feature_interactions] Starting {mode_name} campaign "
        f"(seed={args.seed}, wasm={has_wasm}, builds={n_builds}, http_seq={n_http_seq}, mcp_cyc={n_mcp_cyc})..."
    )

    with _offline_deterministic_env():
        if is_soak:
            with ProcessPoolExecutor(max_workers=3) as pool:
                f1 = pool.submit(_worker_target_1, seed_t1, is_soak, n_builds, has_wasm)
                f2 = pool.submit(_worker_target_2, seed_t2, is_soak, n_http_seq, has_wasm, "all")
                f3 = pool.submit(_worker_target_3, seed_t3, is_soak, n_mcp_cyc, has_wasm)
                r1 = f1.result()
                print(f"  [PASS] Target 1 (Combined Multi-Feature Stack Matrix): {r1}")
                r2 = f2.result()
                print(f"  [PASS] Target 2 (HTTP Lifecycle Stage -> Reticle -> Recolor -> Resume): {r2}")
                r3 = f3.result()
                print(f"  [PASS] Target 3 (MCP Multi-Feature Parity <= 1 MiB & Zero Stdout): {r3}")
        else:
            with ProcessPoolExecutor(max_workers=4) as pool:
                f1 = pool.submit(_worker_target_1, seed_t1, False, n_builds, has_wasm)
                f2a = pool.submit(_worker_target_2, seed_t2, False, n_http_seq, has_wasm, "recolor")
                f2b = pool.submit(_worker_target_2, seed_t2 ^ 0x5A5A, False, n_http_seq, has_wasm, "resume")
                f3 = pool.submit(_worker_target_3, seed_t3, False, n_mcp_cyc, has_wasm)
                r1 = f1.result()
                print(f"  [PASS] Target 1 (Combined Multi-Feature Stack Matrix): {r1}")
                r2a, r2b = f2a.result(), f2b.result()
                r2 = {
                    "cases": r2a["cases"] + r2b["cases"],
                    "svg_audits": r2a["svg_audits"] + r2b["svg_audits"],
                    "elapsed_s": round(max(r2a["elapsed_s"], r2b["elapsed_s"]), 3),
                }
                print(f"  [PASS] Target 2 (HTTP Lifecycle Stage -> Reticle -> Recolor -> Resume): {r2}")
                r3 = f3.result()
                print(f"  [PASS] Target 3 (MCP Multi-Feature Parity <= 1 MiB & Zero Stdout): {r3}")

    total_cases = r1["cases"] + r2["cases"] + r3["cases"]
    total_svg_audits = r1["svg_audits"] + r2["svg_audits"] + r3["svg_audits"]
    elapsed = time.perf_counter() - t_start

    if is_soak:
        assert total_cases >= 200, f"Expected >= 200 soak cases, ran {total_cases}"
    else:
        assert elapsed < 35.0, f"--quick exceeded 35s budget ({elapsed:.2f}s)"

    print(
        f"[fuzz_cross_feature_interactions] ALL 3 TARGETS PASSED ({mode_name}): "
        f"total_cases={total_cases}, svg_wasm_vm_audits={total_svg_audits}, "
        f"seed={args.seed}, elapsed={elapsed:.2f}s."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
