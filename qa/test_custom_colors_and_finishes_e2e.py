"""E2E and unit verification suite for limited-palette locking and cardstock paper finishes (SPEC.md Section 9.4)."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest.mock
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts import (
    CRICUT_FINISH_MATERIAL_MAP,
    GLITTER_MIN_PEEL_NECK_MM,
    SEVERE_DEFECT_CODES,
    SevereQualityDefectError,
    VALID_PAPER_FINISHES,
    normalize_hex_color,
    parse_limited_palette_and_finishes,
)
from concepts import cricut_exporter, layer_stack, prompt_brief, quality_gate
from qa.wasm_runner import run_wasm_single
from server import app as server_app
from vendor.py.peel_integrity_hardener import audit_svg_peel_integrity

SCENARIO_A_PROMPT = (
    "a Christmas tree & star shadow box using only glitter red, forest green, and sparkling white"
)
SCENARIO_A_COLORS: Tuple[str, ...] = ("#C8232C", "#1B432C", "#FFFFFF")
SCENARIO_A_FINISHES: Dict[str, str] = {
    "#C8232C": "glitter",
    "#1B432C": "matte",
    "#FFFFFF": "shimmer",
}

SCENARIO_B_PROMPT = (
    "a holiday ornament shadow box using only glitter red, green, sparkling white, metallic gold"
)
SCENARIO_B_COLORS: Tuple[str, ...] = ("#C8232C", "#1D7344", "#FFFFFF", "#E5B44B")
SCENARIO_B_FINISHES: Dict[str, str] = {
    "#C8232C": "glitter",
    "#1D7344": "matte",
    "#FFFFFF": "shimmer",
    "#E5B44B": "metallic_foil",
}


def _collect_all_svg_cut_fills(svg_text: str) -> List[Tuple[int, str, str]]:
    """Extract (layer_idx, group_id, normalized_fill_hex) across all SVG cut layers."""
    root = ET.fromstring(svg_text)
    with tempfile.NamedTemporaryFile(suffix=".svg", mode="w", encoding="utf-8", delete=True) as tf:
        tf.write(svg_text)
        tf.flush()
        extracted = quality_gate._extract_svg_cut_layer_fills(Path(tf.name))
    out: List[Tuple[int, str, str]] = []
    for idx, gid, fills in extracted:
        for hx in fills:
            out.append((idx, gid, hx))
    assert len(extracted) >= 1 and root.tag.lower().endswith("svg")
    return out


def _make_synthetic_box_svg(
    svg_path: Path,
    layer_colors: Sequence[str],
    *,
    w_mm: float = 127.0,
    h_mm: float = 177.8,
    neck_mm: Optional[float] = None,
    neck_layer_idx: int = 1,
) -> None:
    """Create a clean 1:1 Joy Xtra test SVG with optional controlled hourglass neck on one layer."""
    pt_per_mm = 72.0 / 25.4
    w_pt = w_mm * pt_per_mm
    h_pt = h_mm * pt_per_mm

    def _rect_d(x0_mm: float, y0_mm: float, x1_mm: float, y1_mm: float) -> str:
        x0, y0, x1, y1 = x0_mm * pt_per_mm, y0_mm * pt_per_mm, x1_mm * pt_per_mm, y1_mm * pt_per_mm
        return f"M {x0:.2f} {y0:.2f} L {x1:.2f} {y0:.2f} L {x1:.2f} {y1:.2f} L {x0:.2f} {y1:.2f} Z"

    def _dumbbell_d(neck_w_mm: float) -> str:
        # Two solid squares connected by an exact vertical bridge of width neck_w_mm.
        cx = w_mm * 0.5
        half_n = neck_w_mm * 0.5
        pts_mm = [
            (cx - 18.0, 25.0),
            (cx + 18.0, 25.0),
            (cx + 18.0, 55.0),
            (cx + half_n, 55.0),
            (cx + half_n, 63.0),
            (cx + 18.0, 63.0),
            (cx + 18.0, 95.0),
            (cx - 18.0, 95.0),
            (cx - 18.0, 63.0),
            (cx - half_n, 63.0),
            (cx - half_n, 55.0),
            (cx - 18.0, 55.0),
        ]
        coords = " ".join(f"{'M' if i == 0 else 'L'} {x * pt_per_mm:.3f} {y * pt_per_mm:.3f}" for i, (x, y) in enumerate(pts_mm))
        return coords + " Z"

    groups: List[str] = []
    for i, hx in enumerate(layer_colors):
        norm_hx = normalize_hex_color(hx)
        if neck_mm is not None and i == neck_layer_idx:
            d = _dumbbell_d(float(neck_mm))
        else:
            inset = min(14.0, 2.5 * i)
            d = _rect_d(10.0 + inset, 10.0 + inset, w_mm - 10.0 - inset, h_mm - 10.0 - inset)
        groups.append(
            f'  <g id="L{i:02d}_Layer" data-layer-idx="{i}">\n'
            f'    <path d="{d}" fill="{norm_hx}" fill-rule="evenodd" stroke="none"/>\n'
            f'  </g>'
        )

    svg_xml = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" '
        f'viewBox="0 0 {w_pt:.4f} {h_pt:.4f}">\n'
        + "\n".join(groups)
        + "\n</svg>\n"
    )
    svg_path.write_text(svg_xml, encoding="utf-8")


def test_nl_extraction_and_prompt_brief() -> None:
    """Verify Scenario A & B NL extraction, finishes, PromptBrief optimize(), parse_edit(), and quote guard."""
    assert VALID_PAPER_FINISHES == ("matte", "glitter", "shimmer", "metallic_foil", "vellum")
    assert abs(GLITTER_MIN_PEEL_NECK_MM - 1.35) < 1e-6
    assert "SEVERE_PALETTE_LOCK_VIOLATION" in SEVERE_DEFECT_CODES

    # Scenario A: 3 locked colors + finishes
    pa_contracts = parse_limited_palette_and_finishes(SCENARIO_A_PROMPT)
    assert pa_contracts["palette_locked"] is True, pa_contracts
    assert tuple(pa_contracts["colors"]) == SCENARIO_A_COLORS, pa_contracts
    assert pa_contracts["palette_finishes"] == SCENARIO_A_FINISHES, pa_contracts

    pa_prompt = prompt_brief.parse_user_prompt(SCENARIO_A_PROMPT)
    assert pa_prompt["palette_locked"] is True, pa_prompt
    assert tuple(pa_prompt["custom_palette"] or []) == SCENARIO_A_COLORS, pa_prompt
    assert pa_prompt["palette_finishes"] == SCENARIO_A_FINISHES, pa_prompt

    opt_a = prompt_brief.optimize(SCENARIO_A_PROMPT)
    sp_a = opt_a["parsed_spec"]
    assert sp_a["palette_locked"] is True, sp_a
    assert tuple(sp_a["custom_palette"]) == SCENARIO_A_COLORS, sp_a
    assert sp_a["palette_finishes"] == SCENARIO_A_FINISHES, sp_a
    assert "STRICT LOCK" in opt_a["optimized_prompt"]
    for hx in SCENARIO_A_COLORS:
        assert hx in opt_a["optimized_prompt"], f"Missing {hx} in optimized_prompt: {opt_a['optimized_prompt']}"

    # Scenario B: 4 locked colors + metallic gold
    pb_contracts = parse_limited_palette_and_finishes(SCENARIO_B_PROMPT)
    assert pb_contracts["palette_locked"] is True, pb_contracts
    assert tuple(pb_contracts["colors"]) == SCENARIO_B_COLORS, pb_contracts
    assert pb_contracts["palette_finishes"] == SCENARIO_B_FINISHES, pb_contracts

    opt_b = prompt_brief.optimize(SCENARIO_B_PROMPT)
    sp_b = opt_b["parsed_spec"]
    assert sp_b["palette_locked"] is True, sp_b
    assert tuple(sp_b["custom_palette"]) == SCENARIO_B_COLORS, sp_b
    assert sp_b["palette_finishes"] == SCENARIO_B_FINISHES, sp_b

    # Quoted banner words must never falsely trigger limited-palette lock
    pq = prompt_brief.parse_user_prompt('5x7 shadowbox saying "GOLD LEAF WHITE CHRISTMAS"')
    assert pq["palette_locked"] is False, pq
    assert pq["custom_palette"] is None, pq

    # Follow-up edit parsing
    pe = prompt_brief.parse_edit("use only glitter red, green, sparkling white, metallic gold")
    assert pe["palette_locked"] is True, pe
    assert tuple(pe["custom_palette"] or []) == SCENARIO_B_COLORS, pe
    assert pe["palette_finishes"] == SCENARIO_B_FINISHES, pe


def test_quality_gate_palette_lock_and_glitter_peel() -> None:
    """Verify QualityGate fails unowned SVG fills (SEVERE_PALETTE_LOCK_VIOLATION) and <1.35mm glitter necks."""
    with tempfile.TemporaryDirectory(prefix="qg_pal_lock_") as td:
        pdir = Path(td)
        w_mm, h_mm = 127.0, 177.8
        placements = [
            {"layer_idx": 0, "bonding": "BASE_SHEET", "spacer_layers": 0},
            {"layer_idx": 1, "bonding": "FOAM_TAPE", "mount_host_layer": 0, "spacer_layers": 1, "strips": [{"side": "Top", "width_mm": 4.0, "len_mm": 60.0}]},
            {"layer_idx": 2, "bonding": "FOAM_TAPE", "mount_host_layer": 0, "spacer_layers": 1, "strips": [{"side": "Top", "width_mm": 4.0, "len_mm": 60.0}]},
        ]

        # 1) All 3 fills belong strictly to SCENARIO_A_COLORS -> PASS
        good_svg = pdir / "good.svg"
        _make_synthetic_box_svg(good_svg, ["#1B432C", "#C8232C", "#FFFFFF"], w_mm=w_mm, h_mm=h_mm)
        wasm_ok = {"id": "good", "layers": 3, "mats": 3, "pen": 0, "scale_err_mm": 0.0, "svg_kb": 2.0, "pass": True}
        cert_ok = quality_gate.certify(
            good_svg,
            placements,
            1,
            w_mm,
            h_mm,
            3,
            0,
            wasm_row=wasm_ok,
            colors=["#1B432C", "#C8232C", "#FFFFFF"],
            allow_color_shift=True,
            palette_locked=True,
            palette_finishes=SCENARIO_A_FINISHES,
            custom_palette=SCENARIO_A_COLORS,
        )
        assert cert_ok["qa"]["checks"]["9_palette_swatches"] is True, cert_ok["qa"]
        assert cert_ok["qa"]["checks"]["10_peel_integrity"] is True, cert_ok["qa"]
        assert not cert_ok["qa"].get("severe_defects"), cert_ok["qa"]["severe_defects"]

        # 2) Leaked Warm Ivory (#EFE3C8) mat frame -> SEVERE_PALETTE_LOCK_VIOLATION + Check 9 FAIL
        leaked_svg = pdir / "leaked.svg"
        _make_synthetic_box_svg(leaked_svg, ["#1B432C", "#C8232C", "#EFE3C8"], w_mm=w_mm, h_mm=h_mm)
        cert_leak = quality_gate.certify(
            leaked_svg,
            placements,
            1,
            w_mm,
            h_mm,
            3,
            0,
            wasm_row=wasm_ok,
            colors=["#1B432C", "#C8232C", "#EFE3C8"],
            allow_color_shift=True,
            palette_locked=True,
            palette_finishes=SCENARIO_A_FINISHES,
            custom_palette=SCENARIO_A_COLORS,
        )
        assert cert_leak["qa"]["checks"]["9_palette_swatches"] is False, cert_leak["qa"]
        assert cert_leak["qa"]["overall"] == "FAIL", cert_leak["qa"]
        codes = [str(d.get("code") or "") for d in (cert_leak["qa"].get("severe_defects") or [])]
        assert "SEVERE_PALETTE_LOCK_VIOLATION" in codes, codes
        try:
            quality_gate.assert_certified_or_raise(cert_leak["qa"])
            raise AssertionError("Expected SevereQualityDefectError for palette lock leak")
        except SevereQualityDefectError:
            pass

        # 3) Glitter peel floor: 1.15 mm neck passes matte min_neck_mm=1.0, MUST FAIL when #C8232C is glitter (>=1.35mm)
        neck_svg = pdir / "glitter_neck.svg"
        _make_synthetic_box_svg(
            neck_svg,
            ["#1B432C", "#C8232C", "#FFFFFF"],
            w_mm=w_mm,
            h_mm=h_mm,
            neck_mm=1.15,
            neck_layer_idx=1,
        )
        cert_matte = quality_gate.certify(
            neck_svg,
            placements,
            1,
            w_mm,
            h_mm,
            3,
            0,
            wasm_row=wasm_ok,
            colors=["#1B432C", "#C8232C", "#FFFFFF"],
            min_neck_mm=1.0,
            allow_color_shift=True,
            palette_locked=True,
            palette_finishes={"#1B432C": "matte", "#C8232C": "matte", "#FFFFFF": "shimmer"},
            custom_palette=SCENARIO_A_COLORS,
        )
        assert cert_matte["qa"]["checks"]["10_peel_integrity"] is True, cert_matte["qa"]

        cert_glitter = quality_gate.certify(
            neck_svg,
            placements,
            1,
            w_mm,
            h_mm,
            3,
            0,
            wasm_row=wasm_ok,
            colors=["#1B432C", "#C8232C", "#FFFFFF"],
            min_neck_mm=1.0,
            allow_color_shift=True,
            palette_locked=True,
            palette_finishes=SCENARIO_A_FINISHES,
            custom_palette=SCENARIO_A_COLORS,
        )
        assert cert_glitter["qa"]["checks"]["10_peel_integrity"] is False, cert_glitter["qa"]
        assert cert_glitter["qa"]["overall"] == "FAIL", cert_glitter["qa"]
        g_fails = cert_glitter["qa"]["metrics"].get("glitter_peel_failures") or []
        assert any(int(f["layer_idx"]) == 1 for f in g_fails), cert_glitter["qa"]["metrics"]


def test_chat_turn_locked_palette_and_finishes(client: TestClient) -> None:
    """Verify /api/chat/turn extracts locked palettes + finishes, reveals 'palette', and acknowledges them."""
    for prompt, exp_colors, exp_finishes, expected_words in [
        (SCENARIO_A_PROMPT, SCENARIO_A_COLORS, SCENARIO_A_FINISHES, ("glitter", "white")),
        (SCENARIO_B_PROMPT, SCENARIO_B_COLORS, SCENARIO_B_FINISHES, ("glitter", "gold")),
    ]:
        r = client.post("/api/chat/turn", json={"message": prompt})
        assert r.status_code == 200, f"/api/chat/turn failed: {r.status_code} {r.text}"
        data = r.json()
        spec = data["draft_spec"]
        assert spec["palette_locked"] is True, data
        assert tuple(spec.get("custom_palette") or []) == exp_colors, data
        assert spec.get("palette_finishes") == exp_finishes, data
        assert "palette" in (data.get("revealed_controls") or []), data
        msg_low = str(data.get("assistant_message") or "").lower()
        for w in expected_words:
            assert w in msg_low, f"Expected {w!r} acknowledged in assistant_message: {data['assistant_message']!r}"


def _run_staged_scenario_and_verify(
    client: TestClient,
    *,
    prompt: str,
    allowed_colors: Tuple[str, ...],
    expected_finishes: Dict[str, str],
    custom_text: Optional[str] = None,
    mode: str = "shadowbox_framed",
    frame_shape: str = "arch",
    max_layers: int = 8,
) -> Dict[str, Any]:
    """Run full staged source -> adapted -> build via FastAPI + CriCanvas.wasm + VirtualCricutVM."""
    pal_res = parse_limited_palette_and_finishes(prompt)
    spec_payload: Dict[str, Any] = {
        "prompt": prompt,
        "mode": mode,
        "size_preset": "5x7",
        "frame_shape": frame_shape,
        "filigree_style": "none",
        "pack_theme": "Custom_72_Swatch",
        "max_layers": int(max_layers),
        "converter_id": "semantic_adaptation",
        "custom_palette": list(pal_res["colors"]),
        "palette_locked": True,
        "palette_finishes": dict(pal_res["palette_finishes"] or {}),
    }
    if custom_text:
        spec_payload["custom_text"] = custom_text

    # Stage 1: source
    s1 = client.post("/api/projects/stage", json={"stage": "source", "spec": spec_payload})
    assert s1.status_code == 200, f"stage=source failed: {s1.status_code} {s1.text}"
    pid = s1.json()["project_id"]

    # Stage 2: adapted
    s2 = client.post(f"/api/projects/{pid}/stage", json={"stage": "adapted"})
    assert s2.status_code == 200, f"stage=adapted failed: {s2.status_code} {s2.text}"

    # Stage 3: build
    s3 = client.post(f"/api/projects/{pid}/stage", json={"stage": "build"})
    assert s3.status_code == 200, f"stage=build failed: {s3.status_code} {s3.text}"
    built = s3.json()["project"]
    assert built["qa_overall"] == "PASS", f"Expected QA PASS, got {built.get('qa_score')} {built.get('qa_checks')} {built.get('severe_defects')}"
    assert built["qa_score"] == "10/10", built
    assert built["wasm_pass"] is True, built

    pdir = server_app.PROJECTS_DIR / pid
    svg_path = pdir / "cricut_joy_xtra.svg"
    svg_text = svg_path.read_text(encoding="utf-8")

    # Assert 100% of compiled SVG cut-layer fills belong strictly to allowed_colors
    allowed_set: Set[str] = {normalize_hex_color(c) for c in allowed_colors}
    fills = _collect_all_svg_cut_fills(svg_text)
    assert len(fills) >= 3, f"Expected >=3 SVG cut layer fills, got {fills}"
    unowned = [(idx, gid, hx) for idx, gid, hx in fills if hx not in allowed_set]
    assert not unowned, f"Unowned color(s) leaked into SVG: {unowned} (allowed={sorted(allowed_set)})"

    # Assert glitter layers survive >= 1.35 mm peel neck audit
    glitter_hexes = {hx for hx, fin in expected_finishes.items() if fin == "glitter"}
    if glitter_hexes:
        peel_g = audit_svg_peel_integrity(str(svg_path), min_neck_mm=GLITTER_MIN_PEEL_NECK_MM)
        g_details = peel_g.get("layers_detail") or []
        for idx, _gid, hx in fills:
            if hx in glitter_hexes and idx < len(g_details):
                gd = g_details[idx]
                assert gd["peel_fractures"] == 0 and gd["ring_pinch_tears"] == 0 and gd["vanished_parts"] == 0, (
                    f"Glitter layer L{idx:02d} ({hx}) failed >= {GLITTER_MIN_PEEL_NECK_MM}mm peel audit: {gd}"
                )

    # Assert CRICUT_INSTRUCTIONS.txt lists finish-matched Cricut Joy Xtra materials
    instr_text = (pdir / "CRICUT_INSTRUCTIONS.txt").read_text(encoding="utf-8")
    present_finishes = {expected_finishes[hx] for _, _, hx in fills if hx in expected_finishes}
    for fin in present_finishes:
        mat_label = CRICUT_FINISH_MATERIAL_MAP[fin]
        assert mat_label in instr_text, (
            f"Missing Cricut material {mat_label!r} for finish {fin!r} in CRICUT_INSTRUCTIONS.txt:\n{instr_text}"
        )

    # Assert CriCanvas.wasm live audit (0.000 mm scale error, pen=0)
    w_mm = float(built["spec"]["w_mm"])
    h_mm = float(built["spec"]["h_mm"])
    wasm_live = run_wasm_single(str(svg_path), 0, w_mm, h_mm)
    assert wasm_live.get("pass") is True, wasm_live
    assert float(wasm_live.get("scale_err_mm", 999.0)) <= 0.05, wasm_live
    assert int(wasm_live.get("pen", -1)) == 0, wasm_live

    # Assert VirtualCricutVM PASS including strict inner-first cut order
    manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
    allow_mp = [
        int(m["layer_idx"])
        for m in (manifest.get("multipiece_layers") or [])
        if isinstance(m, dict) and m.get("layer_idx") is not None
    ]
    t_idx_raw = manifest.get("text_layer_idx")
    vm_report = quality_gate.simulate_virtual_cricut(
        svg_path,
        target_w_mm=w_mm,
        target_h_mm=h_mm,
        expect_pen=0,
        wasm_row=wasm_live,
        allow_multipiece_layers=allow_mp,
        strict_cut_order=True,
        run_wasm=False,
        text_layer_indices=([int(t_idx_raw)] if t_idx_raw is not None else None),
        expected_text=custom_text,
    )
    assert vm_report.passed is True, f"VirtualCricutVM failed: {vm_report.to_dict()}"
    return {"project": built, "fills": fills, "wasm": wasm_live, "vm": vm_report}


def test_scenario_a_e2e_locked_3color_shadowbox(client: TestClient) -> None:
    """Scenario A: 3-color locked Christmas tree & star shadowbox (glitter red, forest green, sparkling white)."""
    _run_staged_scenario_and_verify(
        client,
        prompt=SCENARIO_A_PROMPT,
        allowed_colors=SCENARIO_A_COLORS,
        expected_finishes=SCENARIO_A_FINISHES,
        mode="shadowbox_framed",
        frame_shape="arch",
        max_layers=8,
    )


def test_scenario_b_e2e_locked_4color_ornament_stencil(client: TestClient) -> None:
    """Scenario B: 4-color locked ornament shadowbox with metallic gold & stencil greeting plaque."""
    _run_staged_scenario_and_verify(
        client,
        prompt=SCENARIO_B_PROMPT,
        allowed_colors=SCENARIO_B_COLORS,
        expected_finishes=SCENARIO_B_FINISHES,
        custom_text="NOEL",
        mode="shadowbox_framed",
        frame_shape="arch",
        max_layers=8,
    )


def test_locked_stencil_plaque_luminance_contrast() -> None:
    """Regression: locked chromatic palettes with white must pick high-|ΔL*| stencil plaques, and 1-color must not crash."""
    for pal in (("#C8232C", "#1D7344", "#FFFFFF"), SCENARIO_B_COLORS):
        bg, fg = layer_stack._choose_stencil_plaque_colors(pal, custom_palette=pal, palette_locked=True)
        assert bg in pal and fg in pal, (bg, fg, pal)
        l_bg = layer_stack._hex_cie_lightness(bg)
        l_fg = layer_stack._hex_cie_lightness(fg)
        assert abs(l_fg - l_bg) >= 35.0, (
            f"Locked stencil plaque picked low-luminance pair ({bg} L*={l_bg:.1f}, {fg} L*={l_fg:.1f}, "
            f"|ΔL*|={abs(l_fg - l_bg):.1f}) instead of using high-contrast white/light swatch from {pal}"
        )
        assert fg == "#FFFFFF", f"Expected #FFFFFF stencil foreground from {pal}, got {(bg, fg)}"

    bg1, fg1 = layer_stack._choose_stencil_plaque_colors(["#C8232C"], custom_palette=["#C8232C"], palette_locked=True)
    assert (bg1, fg1) == ("#C8232C", "#C8232C"), (bg1, fg1)


def test_sync_orchestrator_finish_and_hybrid_regression() -> None:
    """Verify STUDIO_BUS decompose/parse_edit, Orchestrator 1.35mm glitter peel, and hybrid custom_text+palette_locked."""
    import numpy as np
    from PIL import Image
    from contracts import CraftSpec
    from concepts import peel_integrity
    from engine.orchestrator import _peel_palette_kwargs
    from syncs import studio_syncs
    from vendor.py import shadowbox_swarm_personas

    # 1. STUDIO_BUS._on_decompose forwards palette_locked & palette_finishes to layer_stack.decompose
    sp_lock = CraftSpec(
        prompt="tree shadowbox using only glitter red, forest green, and sparkling white",
        mode="shadowbox_framed",
        w_mm=127.0,
        h_mm=177.8,
        max_layers=8,
        frame_shape="arch",
        custom_palette=["#C8232C", "#1D7344", "#FFFFFF"],
        palette_locked=True,
        palette_finishes={"#C8232C": "glitter", "#1D7344": "matte", "#FFFFFF": "shimmer"},
    )
    img_stub = np.full((64, 64, 3), (255, 255, 255), dtype=np.uint8)
    img_stub[16:48, 16:48] = (200, 35, 44)
    seen_dec_kw: Dict[str, Any] = {}
    orig_dec = layer_stack.decompose

    def _spy_decompose(*_args: Any, **kwargs: Any) -> Dict[str, Any]:
        seen_dec_kw.update(kwargs)
        m_full = np.ones((64, 64), dtype=bool)
        return {
            "masks": [m_full, m_full.copy()],
            "colors": ["#FFFFFF", "#C8232C"],
            "bondings": ["BASE_SHEET", "FOAM_TAPE"],
            "ppm": 4.0,
            "target_w_mm": 127.0,
            "target_h_mm": 177.8,
        }

    layer_stack.decompose = _spy_decompose  # type: ignore[assignment]
    try:
        ctx_d: Dict[str, Any] = {"spec": sp_lock, "img_rgb": img_stub, "adapted_rgb": img_stub}
        assert studio_syncs._on_decompose(ctx_d) == "LayerStack.ready"
        assert seen_dec_kw.get("palette_locked") is True, seen_dec_kw
        assert seen_dec_kw.get("palette_finishes") == sp_lock.palette_finishes, seen_dec_kw
    finally:
        layer_stack.decompose = orig_dec  # type: ignore[assignment]

    # 1b. STUDIO_BUS._on_parse_edit forwards palette, clear_text, layers_delta, size_preset, converter_id, mode
    ctx_e: Dict[str, Any] = {
        "spec": CraftSpec(prompt="snowy forest", mode="shadowbox_framed", custom_text="NOEL", max_layers=8),
        "edit_prompt": "remove text, more layers, 8x10, use only glitter red, forest green, and sparkling white",
    }
    assert studio_syncs._on_parse_edit(ctx_e) == "PromptBrief.edit_parsed"
    sp_ed = ctx_e["spec"]
    assert sp_ed.custom_text is None, sp_ed
    assert sp_ed.max_layers == 10, sp_ed
    assert abs(sp_ed.w_mm - 203.2) < 0.5 and abs(sp_ed.h_mm - 254.0) < 0.5, sp_ed
    assert sp_ed.palette_locked is True and sp_ed.palette_finishes is not None, sp_ed

    # 2. Orchestrator _peel_palette_kwargs passes palette_finishes -> harden_stack & advise_stack enforce 1.35mm on glitter
    ppm = 10.0
    m_base = np.ones((200, 200), dtype=bool)
    m_neck = np.zeros((200, 200), dtype=bool)
    m_neck[40:95, 40:90] = True
    m_neck[107:162, 40:90] = True
    m_neck[95:107, 58:70] = True  # 1.2 mm neck (valid for matte 1.0mm, fractures under glitter 1.35mm!)
    kw_adv = _peel_palette_kwargs(sp_lock, peel_integrity.advise_stack)
    assert kw_adv.get("palette_finishes") == sp_lock.palette_finishes, kw_adv
    adv_g = peel_integrity.advise_stack([m_base, m_neck], ["#FFFFFF", "#C8232C"], ["BASE_SHEET", "FOAM_TAPE"], ppm, **kw_adv)
    assert any("glitter" in str(n).lower() or "1.35" in str(n) for n in (adv_g.get("notes") or [])) or adv_g.get("status") != "PASS", adv_g

    kw_h = _peel_palette_kwargs(sp_lock, peel_integrity.harden_stack)
    assert kw_h.get("palette_finishes") == sp_lock.palette_finishes, kw_h
    res_h = peel_integrity.harden_stack([m_base, m_neck], ["#FFFFFF", "#C8232C"], ["BASE_SHEET", "FOAM_TAPE"], ppm, min_neck_mm=1.0, **kw_h)
    hardened_neck = res_h[0][1]
    neck_w_mm = float(hardened_neck[97:105, :].sum(axis=1).min()) / ppm
    assert neck_w_mm >= GLITTER_MIN_PEEL_NECK_MM - 0.10, f"Expected glitter neck >= 1.35mm, got {neck_w_mm:.2f}mm"

    # 3. Direct shadowbox_swarm_personas.synthesize_hybrid_interior_planes with custom_text + palette_locked=True (zero NameError)
    img_hyb = np.full((180, 128, 3), (255, 255, 255), dtype=np.uint8)
    img_hyb[90:, :] = (29, 115, 68)
    img_hyb[30:110, 35:95] = (200, 35, 44)
    sp_hyb = CraftSpec(
        prompt="tree with star using only glitter red, forest green, and sparkling white",
        mode="shadowbox_framed",
        w_mm=127.0,
        h_mm=177.8,
        max_layers=8,
        frame_shape="arch",
        custom_text="NOEL",
        custom_palette=["#C8232C", "#1D7344", "#FFFFFF"],
        palette_locked=True,
        palette_finishes={"#C8232C": "glitter", "#1D7344": "matte", "#FFFFFF": "shimmer"},
    )
    plan_hyb = {
        "mode": "shadowbox_framed",
        "palette_hex": ["#FFFFFF", "#1D7344", "#C8232C"],
        "z_planes": [
            {"z_idx": 0, "swatch_hex": "#FFFFFF", "depth": 0.0, "role": "sky"},
            {"z_idx": 1, "swatch_hex": "#1D7344", "depth": 0.5, "role": "tree"},
            {"z_idx": 2, "swatch_hex": "#C8232C", "depth": 1.0, "role": "star"},
        ],
        "layer_roles": [
            {"z_idx": 0, "swatch_hex": "#FFFFFF", "role": "sky"},
            {"z_idx": 1, "swatch_hex": "#1D7344", "role": "tree"},
            {"z_idx": 2, "swatch_hex": "#C8232C", "role": "star"},
        ],
    }
    hyb_out = shadowbox_swarm_personas.synthesize_hybrid_interior_planes(
        img_hyb, img_hyb, plan_hyb, sp_hyb, 127.0, 177.8, ppm=2.0
    )
    assert isinstance(hyb_out, dict) and hyb_out.get("masks"), hyb_out


def test_architecture_isolation() -> None:
    """Verify qa/check_architecture.py stays 100% passing."""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "qa" / "check_architecture.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"check_architecture.py failed:\n{proc.stdout}\n{proc.stderr}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Limited-palette & paper finishes verification suite")
    parser.add_argument("--unit", action="store_true", help="Run unit + /api/chat/turn + architecture checks only.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    passed = 0
    total = 0

    with tempfile.TemporaryDirectory(prefix="cardstock_finishes_e2e_") as td:
        orig_projects_dir = server_app.PROJECTS_DIR
        server_app.PROJECTS_DIR = Path(td)
        try:
            with unittest.mock.patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}):
                with TestClient(server_app.app) as client:
                    unit_cases = [
                        ("NL extraction & PromptBrief lock/finish propagation", lambda: test_nl_extraction_and_prompt_brief()),
                        ("Locked stencil plaque luminance contrast & 1-color fallback", lambda: test_locked_stencil_plaque_luminance_contrast()),
                        ("STUDIO_BUS / Orchestrator 1.35mm glitter peel & hybrid custom_text+palette_locked", lambda: test_sync_orchestrator_finish_and_hybrid_regression()),
                        ("QualityGate SEVERE_PALETTE_LOCK_VIOLATION & 1.35mm glitter peel floor", lambda: test_quality_gate_palette_lock_and_glitter_peel()),
                        ("/api/chat/turn locked palette emergence & acknowledgment", lambda: test_chat_turn_locked_palette_and_finishes(client)),
                        ("qa/check_architecture.py 7/7 isolation checks", lambda: test_architecture_isolation()),
                    ]
                    e2e_cases = [
                        ("Scenario A E2E (3-color locked Christmas tree & star shadowbox)", lambda: test_scenario_a_e2e_locked_3color_shadowbox(client)),
                        ("Scenario B E2E (4-color locked ornament shadowbox + metallic gold + stencil plaque)", lambda: test_scenario_b_e2e_locked_4color_ornament_stencil(client)),
                    ]
                    cases = unit_cases if args.unit else (unit_cases + e2e_cases)
                    total = len(cases)
                    for name, fn in cases:
                        ts = time.perf_counter()
                        fn()
                        passed += 1
                        print(f"[PASS] {name} ({time.perf_counter() - ts:.2f}s)")
        finally:
            server_app.PROJECTS_DIR = orig_projects_dir

    mode_tag = "UNIT" if args.unit else "E2E"
    print(f"CUSTOM COLORS & FINISHES ({mode_tag}) PASS: {passed}/{total} checks passed in {time.perf_counter() - t0:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
