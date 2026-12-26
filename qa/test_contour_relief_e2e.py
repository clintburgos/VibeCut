"""Deterministic offline E2E regression tests for §11 Contour-Relief and §14 Dual-Driver AI Boundary."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from concepts import assembly_guide, cricut_exporter, layer_stack, peel_integrity, quality_gate
from contracts import (
    CONTOUR_MATTE_MIN_PEEL_NECK_MM,
    CraftSpec,
    DEFAULT_ADHESIVE_SHEET_THICKNESS_MM,
    DEFAULT_FLUSH_SHEET_THICKNESS_MM,
    DEFAULT_ZONE_FOAM_MM,
    GLITTER_MIN_PEEL_NECK_MM,
    MAX_LAYERS,
    MAX_STACK_HEIGHT_MM,
    RAMP_INTRA_MIN_DE,
    validate_and_normalize_spec,
)
from engine.ai_driver import (
    AI_SCHEMAS,
    GeminiApiDriver,
    HostAgentArtifactDriver,
    HostArtifactPendingError,
    resolve_ai_driver,
)
from engine.editor import resume_project
from engine.store import persist_project
from syncs import studio_syncs
from vendor.py.aesthetic_judge import (
    AESTHETIC_AXIS_WEIGHTS,
    CONTOUR_RELIEF_AXIS_WEIGHTS,
    compute_weighted_aesthetic_score,
    evaluate_aesthetic_quality,
)
from vendor.py.contour_lattices import mask_to_shapely_geom_mm, synthesize_contour_lattice_overlay


def _stub_wasm_row(svg_path: str, expect_pen: int, target_w_mm: float, target_h_mm: float) -> Dict[str, Any]:
    from contracts import MM_PER_PT, PT_PER_MM, read_svg_compiled_dims_mm
    import xml.etree.ElementTree as ET

    root = ET.parse(svg_path).getroot()
    n_cut = sum(1 for el in root.iter() if el.tag.endswith("g") and str(el.attrib.get("id", "")).startswith("L") and "_Pen_" not in str(el.attrib.get("id", "")))
    cw, ch = read_svg_compiled_dims_mm(svg_path)
    return {
        "id": Path(svg_path).stem,
        "layers": n_cut,
        "mats": n_cut,
        "pen": int(expect_pen),
        "pen_paired": int(expect_pen),
        "pen_attached_on_mat": int(expect_pen),
        "malformed_pen": 0,
        "w_pt": float(cw) * PT_PER_MM,
        "h_pt": float(ch) * PT_PER_MM,
        "scale_err_mm": round(max(abs(cw - target_w_mm), abs(ch - target_h_mm)), 4),
        "svg_kb": round(Path(svg_path).stat().st_size / 1024.0, 1),
        "pass": True,
    }


def _make_16l_contour_masks_and_meta(w_mm: float = 203.2, h_mm: float = 203.2, ppm: float = 5.0):
    """Create a 16-layer concentric stepped contour-relief stack (13 interior + 3 MatFrame) with 4 depth zones."""
    W = int(round(w_mm * ppm))
    H = int(round(h_mm * ppm))
    # 13 interior colors: 3 tonal ramps across 3 zones + 3 bevel MatFrame layers = 16 total <= MAX_LAYERS (16)
    colors = [
        "#0E1A2B", "#182D49", "#244369", "#345C8C",  # sky ramp (zone 0, >= 4.5 dE)
        "#486B5A", "#5B826D", "#729982", "#8AB098",  # forest ramp (zone 1, >= 4.5 dE)
        "#9CB8C9", "#B6CDD9", "#D2E3EC", "#F2F7FA",  # snow ridge ramp (zone 2, >= 4.5 dE)
        "#C97A40",                                   # warm cabin focal (zone 2)
        "#F6F1E3", "#E8DFC8", "#D6CBB2",             # 3 bevel MatFrame sheets (zone 3)
    ]
    sub_stack_bondings = [
        "FLAT_GLUE", "ADHESIVE_SHEET", "ADHESIVE_SHEET", "ADHESIVE_SHEET",
        "FOAM_SPACER", "ADHESIVE_SHEET", "ADHESIVE_SHEET", "ADHESIVE_SHEET",
        "FOAM_SPACER", "ADHESIVE_SHEET", "ADHESIVE_SHEET", "ADHESIVE_SHEET",
        "FLAT_GLUE",
        "FOAM_SPACER", "ADHESIVE_SHEET", "ADHESIVE_SHEET",
    ]
    bondings = [
        "BASE_SHEET" if i == 0 else ("FOAM_TAPE" if b == "FOAM_SPACER" else "FLAT_GLUE")
        for i, b in enumerate(sub_stack_bondings)
    ]
    layer_meta: List[Dict[str, Any]] = []
    masks: List[np.ndarray] = []
    for i in range(16):
        m = np.zeros((H, W), dtype=bool)
        if i == 0:
            m[:, :] = True
        elif i < 12:
            inset_y = int(round((0.12 + 0.045 * i) * H))
            m[inset_y:, :] = True
        elif i == 12:
            m[int(round(0.72 * H)):int(round(0.92 * H)), int(round(0.40 * W)):int(round(0.60 * W))] = True
        else:
            rim = max(25, int(round(12.0 * ppm)) - (i - 13) * 8)
            m[:, :] = True
            m[rim:H - rim, rim:W - rim] = False
        masks.append(m)
        zone = 0 if i < 4 else (1 if i < 8 else (2 if i < 13 else 3))
        rg = "sky_ramp" if i < 4 else ("forest_ramp" if i < 8 else ("snow_ramp" if i < 12 else None))
        layer_meta.append({
            "layer_idx": i,
            "ramp_group": rg,
            "depth_zone_id": zone,
            "sub_stack_bonding": sub_stack_bondings[i],
            "layer_thickness_mm": 0.28,
            "paper_finish": "matte",
        })
    return masks, colors, bondings, sub_stack_bondings, layer_meta


def test_1_16l_ramp_zone_z_math_and_vm() -> None:
    """Verify §11 16L ramp contrast, <= 9.0 mm Z-math, flush frame exemption, contour 1.15 mm peel, WASM, and VirtualCricutVM."""
    sp = validate_and_normalize_spec(
        CraftSpec(
            prompt="8x8 contour relief aurora cabin shadow box",
            mode="shadowbox_framed",
            w_mm=203.2,
            h_mm=203.2,
            max_layers=16,
            style_profile="contour_relief",
            zone_foam_mm=0.80,
        )
    )
    assert sp.max_layers == MAX_LAYERS == 16
    masks, colors, bondings, ss_bond, lmeta = _make_16l_contour_masks_and_meta()
    ppm = 5.0
    placements = [
        {
            "layer_idx": i,
            "bonding": bondings[i],
            "sub_stack_bonding": ss_bond[i],
            "spacer_layers": 1 if ss_bond[i] == "FOAM_SPACER" else 0,
            "foam_over_air_px": 0,
            "edge_bleed_px": 0,
            "exposed_edge_violations": 0,
            "total_pieces": 1,
            "footprint_pieces": 1,
        }
        for i in range(16)
    ]
    lnames = [f"L{i:02d}_{'Frame' if i >= 13 else 'Contour'}" for i in range(16)]
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        res_c = cricut_exporter.compile_svg(
            masks, colors, lnames, bondings, [], ppm, 203.2, 203.2,
            tdp / "raw.svg", tdp / "cut.svg",
        )
        cert = quality_gate.certify(
            Path(res_c["svg_path"]),
            placements,
            1,
            203.2,
            203.2,
            16,
            0,
            _stub_wasm_row,
            masks=masks,
            ppm=ppm,
            colors=colors,
            frame_tail=3,
            mode="shadowbox_framed",
            max_layers=16,
            min_neck_mm=CONTOUR_MATTE_MIN_PEEL_NECK_MM,
            style_profile="contour_relief",
            zone_foam_mm=DEFAULT_ZONE_FOAM_MM,
            sub_stack_bondings=ss_bond,
            layer_meta=lmeta,
            run_virtual_vm=True,
        )
        qa = cert["qa"]
        assert qa["overall"] == "PASS", f"16L contour_relief certification failed: {qa}"
        assert qa["metrics"]["frame_downgraded_flat_glue"] == 0, qa["metrics"]
        assert float(qa["metrics"]["total_stack_height_mm"]) <= MAX_STACK_HEIGHT_MM, qa["metrics"]
        assert float(qa["metrics"]["min_intra_ramp_dE"]) >= RAMP_INTRA_MIN_DE, qa["metrics"]
        assert qa["metrics"]["virtual_cricut_vm"]["passed"] is True, qa["metrics"]["virtual_cricut_vm"]

        # Negative 1: Exceeding 9.0 mm stack Z-height fails 6_foam_zero_defect
        tall_pl = [dict(p, bonding="FOAM_TAPE", sub_stack_bonding="FOAM_SPACER", spacer_layers=2) for p in placements]
        cert_tall = quality_gate.certify(
            Path(res_c["svg_path"]),
            tall_pl,
            1,
            203.2,
            203.2,
            16,
            0,
            _stub_wasm_row,
            masks=masks,
            ppm=ppm,
            colors=colors,
            frame_tail=3,
            mode="shadowbox_framed",
            max_layers=16,
            style_profile="contour_relief",
            zone_foam_mm=DEFAULT_ZONE_FOAM_MM,
        )
        assert cert_tall["qa"]["checks"]["6_foam_zero_defect"] is False, (
            f"Over-height >9mm contour stack escaped Check 6: {cert_tall['qa']['metrics']}"
        )

        # Negative 2: Two layers sharing ramp_group with < RAMP_INTRA_MIN_DE (4.5 dE) fail 9_palette_swatches
        bad_colors = list(colors)
        bad_colors[1] = "#0F1B2C"  # near-identical to #0E1A2B (< 2 dE)
        cert_ramp = quality_gate.certify(
            Path(res_c["svg_path"]),
            placements,
            1,
            203.2,
            203.2,
            16,
            0,
            _stub_wasm_row,
            masks=masks,
            ppm=ppm,
            colors=bad_colors,
            frame_tail=3,
            mode="shadowbox_framed",
            max_layers=16,
            style_profile="contour_relief",
            sub_stack_bondings=ss_bond,
            layer_meta=lmeta,
        )
        assert cert_ramp["qa"]["checks"]["9_palette_swatches"] is False, (
            f"Sub-threshold intra-ramp dE escaped Check 9: {cert_ramp['qa']['metrics']}"
        )

        # Negative 3: Classic frame downgraded to FLAT_GLUE without sub_stack_bonding MUST still flag
        classic_downgraded_pl = [dict(p) for p in placements]
        for fi in (13, 14, 15):
            classic_downgraded_pl[fi] = {
                "layer_idx": fi,
                "bonding": "FLAT_GLUE",
                "foam_over_air_px": 0,
                "edge_bleed_px": 0,
                "exposed_edge_violations": 0,
                "total_pieces": 1,
                "footprint_pieces": 1,
            }
        cert_classic_dg = quality_gate.certify(
            Path(res_c["svg_path"]),
            classic_downgraded_pl,
            1,
            203.2,
            203.2,
            16,
            0,
            _stub_wasm_row,
            masks=masks,
            ppm=ppm,
            colors=colors,
            frame_tail=3,
            mode="shadowbox_framed",
            max_layers=16,
            style_profile="classic",
        )
        assert cert_classic_dg["qa"]["metrics"]["frame_downgraded_flat_glue"] == 3
        assert cert_classic_dg["qa"]["checks"]["6_foam_zero_defect"] is False

    print("[PASS] Test 1 §11 16L ramp contrast, <=9.0mm Z-math, flush frame exemption & VM verified")


def test_2_braided_lattice_and_vector_rings_continuity() -> None:
    """Verify braided wave lattice cuttability (>=1.15mm matte / >=1.35mm glitter) and vector_rings_mm continuity in STUDIO_BUS."""
    ppm = 5.0
    w_mm, h_mm = 160.0, 160.0
    W, H = int(round(w_mm * ppm)), int(round(h_mm * ppm))
    base_band = np.zeros((H, W), dtype=bool)
    base_band[int(0.55 * H):int(0.88 * H), int(0.10 * W):int(0.90 * W)] = True

    host_geom_mm = mask_to_shapely_geom_mm(base_band, w_mm, h_mm)
    res_lat = synthesize_contour_lattice_overlay(
        "wave_lattice",
        host_geom_mm,
        w_mm=w_mm,
        h_mm=h_mm,
        paper_finish="matte",
    )
    assert res_lat["rings_mm"] and int(res_lat["max_pieces"]) == 1, f"wave_lattice failed single-piece: {res_lat}"
    assert float(res_lat["min_web_mm"]) >= CONTOUR_MATTE_MIN_PEEL_NECK_MM
    res_lat_glit = synthesize_contour_lattice_overlay(
        "wave_lattice",
        host_geom_mm,
        w_mm=w_mm,
        h_mm=h_mm,
        paper_finish="glitter",
    )
    assert int(res_lat_glit["max_pieces"]) == 1 and float(res_lat_glit["min_web_mm"]) >= GLITTER_MIN_PEEL_NECK_MM

    # Rasterize rings_mm cleanly via SVG compile/rasterize and test STUDIO_BUS vector_rings_mm continuity
    with tempfile.TemporaryDirectory() as td_l:
        svg_lat = cricut_exporter.compile_svg(
            [], ["#1B2A4A", "#2B6E7D"], ["L00_Base", "L01_Wave"], ["BASE_SHEET", "FOAM_TAPE"], [],
            ppm, w_mm, h_mm, Path(td_l) / "r.svg", Path(td_l) / "c.svg",
            vector_rings_mm=[
                [{"exterior": [(0.0, 0.0), (w_mm, 0.0), (w_mm, h_mm), (0.0, h_mm)], "holes": []}],
                res_lat["rings_mm"],
            ],
        )
        m_lat_list = quality_gate.rasterize_svg_layers_at_ppm(Path(svg_lat["svg_path"]), ppm=ppm)
        assert len(m_lat_list) == 2 and quality_gate.count_max_pieces(m_lat_list) == 1
        m0 = np.ones((H, W), dtype=bool)
        m1 = m_lat_list[1] > 0
    m2_u8 = np.zeros((H, W), dtype=np.uint8)
    cv2.circle(m2_u8, (W // 2, int(0.32 * H)), int(0.14 * H), 255, -1)
    m2 = m2_u8 > 0
    r2 = [{"exterior": [(80.0, 30.0), (102.0, 52.0), (80.0, 74.0), (58.0, 52.0)], "holes": []}]
    vr_in = [[{"exterior": [(0.0, 0.0), (w_mm, 0.0), (w_mm, h_mm), (0.0, h_mm)], "holes": []}], res_lat["rings_mm"], r2]
    # Test Dict[int, List] normalization, harden_stack dedup remapping, & framed pad_px>0 + pinholes continuity
    vr_dict_in = {0: [{"exterior": [(0.0, 0.0), (w_mm, 0.0), (w_mm, h_mm), (0.0, h_mm)], "holes": []}], 1: res_lat["rings_mm"], 3: r2}
    ghost_m = np.zeros((H, W), dtype=bool)
    ghost_m[10:14, 10:14] = True  # < 25 mm^2 -> pruned during harden_stack (n_new < n_old)
    ctx_dedup: Dict[str, Any] = {
        "spec": CraftSpec(
            prompt="wave lattice dedup check",
            mode="shadowbox_framed",
            w_mm=w_mm,
            h_mm=h_mm,
            style_profile="contour_relief",
            max_layers=8,
            frame_shape="none",
        ),
        "masks": [m0, m1, ghost_m, m2],
        "colors": ["#1B2A4A", "#2B6E7D", "#DDEEFF", "#F6F1E3"],
        "bondings": ["BASE_SHEET", "FOAM_TAPE", "FLAT_GLUE", "FOAM_TAPE"],
        "sub_stack_bondings": ["FLAT_GLUE", "ADHESIVE_SHEET", "FLAT_GLUE", "FOAM_SPACER"],
        "layer_metadata": [
            {"layer_idx": 0, "depth_zone_id": 0},
            {"layer_idx": 1, "depth_zone_id": 0, "texture_op": "wave_lattice"},
            {"layer_idx": 2, "depth_zone_id": 1},
            {"layer_idx": 3, "depth_zone_id": 1},
        ],
        "ppm": ppm,
        "vector_rings_mm": vr_dict_in,
        "vector_layer_paths_pt": ["", "M 1 1 L 2 2 Z", "M 9 9 Z", "M 3 3 L 4 4 Z"],
        "pad_px": 25,
    }
    ev_hd = studio_syncs._on_harden_stack(ctx_dedup)
    assert ev_hd == "PeelIntegrity.hardened" and len(ctx_dedup["masks"]) == 3
    assert isinstance(ctx_dedup.get("vector_rings_mm"), list) and len(ctx_dedup["vector_rings_mm"]) == 3
    assert ctx_dedup["vector_rings_mm"][2] == r2, "harden_stack dedup lost surviving layer vector_rings_mm"
    assert isinstance(ctx_dedup.get("layer_metadata"), list) and len(ctx_dedup["layer_metadata"]) == 3
    assert ctx_dedup["layer_metadata"][2]["depth_zone_id"] == 1
    assert ctx_dedup["sub_stack_bondings"] == ["FLAT_GLUE", "ADHESIVE_SHEET", "FOAM_SPACER"]

    sp = validate_and_normalize_spec(
        CraftSpec(
            prompt="wave lattice contour relief",
            mode="shadowbox_framed",
            w_mm=w_mm,
            h_mm=h_mm,
            style_profile="contour_relief",
            max_layers=8,
            frame_shape="none",
        )
    )
    ctx: Dict[str, Any] = {
        "spec": sp,
        "masks": [m0, m1, m2],
        "colors": ["#1B2A4A", "#2B6E7D", "#F6F1E3"],
        "bondings": ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE"],
        "ppm": ppm,
        "vector_rings_mm": list(vr_in),
        "vector_layer_paths_pt": ["", "M 1 1 L 2 2 Z", "M 3 3 L 4 4 Z"],
        "pad_px": 25,
    }
    ev_h = studio_syncs._on_harden_stack(ctx)
    assert ev_h == "PeelIntegrity.hardened"
    assert isinstance(ctx.get("vector_rings_mm"), list) and len(ctx["vector_rings_mm"]) == 3
    assert ctx["vector_rings_mm"][2] == r2, "Unmodified contour layer vector_rings_mm lost during harden_stack"

    # Full framed STUDIO_BUS pass WITH pad_px=25 + pinholes preserves interior vector_rings_mm, punches pinholes into L00, & compiles rdp_eps=0.0
    sp_framed = validate_and_normalize_spec(
        CraftSpec(
            prompt="wave lattice framed contour relief",
            mode="shadowbox_framed",
            w_mm=w_mm,
            h_mm=h_mm,
            style_profile="contour_relief",
            max_layers=8,
            frame_shape="arch",
        )
    )
    with tempfile.TemporaryDirectory() as td_f:
        ctx_f: Dict[str, Any] = {
            "project_dir": str(td_f),
            "spec": sp_framed,
            "masks": [m0, m1],
            "colors": ["#1B2A4A", "#2B6E7D"],
            "bondings": ["BASE_SHEET", "FOAM_TAPE"],
            "desired_bondings": ["BASE_SHEET", "FOAM_TAPE"],
            "sub_stack_bondings": ["FLAT_GLUE", "ADHESIVE_SHEET"],
            "layer_metadata": [
                {"layer_idx": 0, "depth_zone_id": 0, "sub_stack_bonding": "FLAT_GLUE"},
                {"layer_idx": 1, "depth_zone_id": 0, "texture_op": "wave_lattice", "sub_stack_bonding": "ADHESIVE_SHEET"},
            ],
            "layer_names": ["L00_Base", "L01_Wave"],
            "ppm": ppm,
            "target_w_mm": w_mm,
            "target_h_mm": h_mm,
            "vector_rings_mm": list(vr_in[:2]),
            "pad_px": 25,
            "wasm": {"mats": 0},
        }
        ev_f = studio_syncs._on_apply_frame(ctx_f)
        assert ev_f == "MatFrame.applied"
        assert len(ctx_f["pin_centers_mm"]) == 2
        assert isinstance(ctx_f.get("vector_rings_mm"), list) and len(ctx_f["vector_rings_mm"]) == len(ctx_f["masks"])
        assert ctx_f["vector_rings_mm"][1] == res_lat["rings_mm"], "Unmodified interior vector_rings_mm lost during framed apply_frame(pad_px=25)"
        assert len(ctx_f["vector_rings_mm"][0][0]["holes"]) == 2, "Pinhole holes not added to full-sheet L00 rings_mm"
        ctx_f["layer_names"] = [f"L{i:02d}_Layer" for i in range(len(ctx_f["masks"]))]
        from unittest.mock import patch as _patch_ce
        seen_ce_kwargs: List[Dict[str, Any]] = []
        orig_compile_svg = cricut_exporter.compile_svg
        def _spy_compile(*a: Any, **kw: Any) -> Dict[str, Any]:
            seen_ce_kwargs.append(dict(kw))
            return orig_compile_svg(*a, **kw)
        with _patch_ce.object(cricut_exporter, "compile_svg", side_effect=_spy_compile):
            ev_c = studio_syncs._on_compile_svg(ctx_f)
        assert ev_c == "CricutExporter.compiled"
        assert seen_ce_kwargs and seen_ce_kwargs[-1].get("style_profile") == "contour_relief"
        assert float(ctx_f["mfg"].get("cut_path_m_raw", 0.0)) > 1.0
        assert Path(ctx_f["svg_path"]).is_file()
        assert len(quality_gate.rasterize_svg_layers_at_ppm(Path(ctx_f["svg_path"]), ppm=ppm)) == len(ctx_f["masks"])

    print("[PASS] Test 2 §11 braided wave_lattice & vector_rings_mm continuity verified")


def test_3_dual_driver_aesthetic_contour_and_layers_resume() -> None:
    """Verify §14 AiDriver host roundtrip, §11.2 contour_relief Aesthetic rubric, §12.2 symmetry aesthetic fail, and §13 layers resume."""
    for req_key in ("director_plan", "blind_eye_step1", "blind_eye_step2b", "aesthetic_judge"):
        assert req_key in AI_SCHEMAS
    dir_req = set(AI_SCHEMAS["director_plan"]["required"])
    assert {"mood", "story_essence", "focal_subjects", "focal_heroes", "z_planes", "frame_recommendation", "rationale"} <= dir_req
    assert "expected_symmetry" in AI_SCHEMAS["director_plan"]["properties"]["focal_heroes"]["items"]["properties"]

    # Scoped contour_relief 6-axis score vs classic 5-axis score untouched
    assert round(sum(AESTHETIC_AXIS_WEIGHTS.values()), 6) == 1.0
    assert round(sum(CONTOUR_RELIEF_AXIS_WEIGHTS.values()), 6) == 1.0
    assert CONTOUR_RELIEF_AXIS_WEIGHTS["contour_stepping_and_lattice_craft"] == 0.22
    sc_contour = compute_weighted_aesthetic_score(
        {
            "silhouette_craftsmanship": 8.0,
            "composition_and_framing": 8.0,
            "color_harmony_and_figure_ground": 8.0,
            "communicative_cardstock_fidelity": 8.0,
            "gallery_appeal": 8.0,
            "contour_stepping_and_lattice_craft": 9.5,
        },
        style_profile="contour_relief",
    )
    assert sc_contour > 8.2

    with tempfile.TemporaryDirectory() as td:
        pdir = Path(td) / "proj_host"
        pdir.mkdir(parents=True, exist_ok=True)
        src_rgb = np.full((128, 128, 3), (30, 50, 90), dtype=np.uint8)
        sp = validate_and_normalize_spec(
            CraftSpec(
                prompt="8x8 contour relief lotus mandala",
                mode="shadowbox_framed",
                w_mm=203.2,
                h_mm=203.2,
                max_layers=12,
                style_profile="contour_relief",
                custom_text="PEACE!",
            )
        )
        # HostAgentArtifactDriver raises typed HostArtifactPendingError when artifacts absent
        drv_pending = HostAgentArtifactDriver(pdir, pending_on_missing=True)
        try:
            drv_pending.plan_director(src_rgb, sp)
            raise AssertionError("Expected HostArtifactPendingError when director_plan is missing")
        except HostArtifactPendingError as err:
            assert err.step == "director_plan" and err.schema == AI_SCHEMAS["director_plan"]

        # Stage host artifacts and verify clean roundtrip
        from PIL import Image
        Image.fromarray(src_rgb).save(pdir / "adapted.png")
        (pdir / "adaptation_plan.json").write_text(json.dumps({"z_planes": [], "focal_subjects": ["lotus"]}), encoding="utf-8")
        (pdir / "aesthetic_judge.json").write_text(
            json.dumps({
                "axes": {
                    "silhouette_craftsmanship": 3.5,
                    "composition_and_framing": 8.0,
                    "color_harmony_and_figure_ground": 8.0,
                    "communicative_cardstock_fidelity": 8.0,
                    "gallery_appeal": 8.0,
                    "contour_stepping_and_lattice_craft": 8.0,
                },
                "fatal_aesthetic_flaw": True,
                "severe_reason": "Missing petal on 8-petal floral mandala",
                "severe_defect_category": "symmetry",
                "verdict_summary": "Broken motif symmetry.",
            }),
            encoding="utf-8",
        )
        drv_host = resolve_ai_driver("host", project_dir=pdir, pending_on_missing=True)
        assert isinstance(drv_host, HostAgentArtifactDriver)
        plan_out = drv_host.plan_director(src_rgb, sp)
        assert plan_out["focal_subjects"] == ["lotus"]
        ad_out = drv_host.realize_image("", src_rgb, sp, plan_out)
        assert ad_out.shape == src_rgb.shape
        aes_host = drv_host.visual_judge("aesthetic_judge", {"style_profile": "contour_relief"})
        assert aes_host["fatal_aesthetic_flaw"] is True
        assert aes_host["passed"] is False and any(
            d.get("code") == "SEVERE_BROKEN_MOTIF_SYMMETRY" for d in aes_host.get("severe_defects", [])
        )

        # Verify HostAgentArtifactDriver makes ZERO Gemini HTTP calls even when GEMINI_API_KEY is set in env
        import os
        from unittest.mock import patch
        from concepts import quality_gate as _qg
        prev_png_h = pdir / "preview_25d.png"
        Image.fromarray(src_rgb).save(prev_png_h)
        (pdir / "blind_eye_step1.json").write_text(json.dumps({
            "observed_scene": "layered lotus mandala",
            "observed_objects": ["lotus"],
            "crop_observations": [],
            "has_recessed_hole_subject": False,
            "has_shredded_or_floating_subject": False,
            "has_depth_inversion": False,
            "visual_craft_score": 8.6,
            "defect_notes": [],
        }), encoding="utf-8")
        (pdir / "blind_eye_step2b.json").write_text(json.dumps({
            "hero_verdicts": [{"hero_name": "lotus", "present": True, "recognizable": True, "shape_crisp": True, "distinct_from_background": True, "symmetry_intact": True, "defect_type": "none", "evidence": "ok"}],
            "typography_verdict": {"expected_text": "PEACE!", "observed_text": "PEACE!", "exact_match_including_punctuation": True, "missing_or_merged_glyphs": []},
        }), encoding="utf-8")
        with patch.dict(os.environ, {"GEMINI_API_KEY": "AIzaSyDummyKeyNeverCallNetwork"}), \
             patch("vendor.py.perceptual_validation_gate._call_gemini_json_blind", side_effect=AssertionError("Must not call Gemini in host mode!")), \
             patch("vendor.py.aesthetic_judge.evaluate_aesthetic_quality", side_effect=AssertionError("Must not call Gemini aesthetic_judge in host mode!")):
            gate_host = _qg.audit_perceptual_fidelity(
                [np.ones((64, 64), dtype=bool)],
                prev_png_h,
                adaptation_plan={"focal_subjects": ["lotus"]},
                adapted_rgb=src_rgb,
                prompt="lotus mandala",
                api_key="AIzaSyDummyKeyNeverCallNetwork",
                custom_text="PEACE!",
                style_profile="contour_relief",
                ai_driver=drv_host,
            )
            assert gate_host["checks"]["3_blind_eye_recognition"] is True
            assert gate_host["checks"]["4_aesthetic_judge"] is False
            assert any(d.get("code") == "SEVERE_BROKEN_MOTIF_SYMMETRY" for d in gate_host["severe_defects"])

        # Verify Aesthetic Judge symmetry defect classification via mock transport
        import httpx
        prev_png = pdir / "preview_25d.png"
        Image.fromarray(src_rgb).save(prev_png)
        def _sym_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={
                "candidates": [{"content": {"parts": [{"text": (pdir / "aesthetic_judge.json").read_text(encoding="utf-8")}]}}]
            })
        aes_eval = evaluate_aesthetic_quality(
            prev_png, mode="shadowbox_framed", style_profile="contour_relief",
            transport=httpx.MockTransport(_sym_handler),
        )
        assert aes_eval["passed"] is False and any(
            d.get("code") == "SEVERE_BROKEN_MOTIF_SYMMETRY" for d in aes_eval["severe_defects"]
        ), f"Expected SEVERE_BROKEN_MOTIF_SYMMETRY from aesthetic judge: {aes_eval}"

        # Verify §13 resume_project(..., "layers") permits toggling font_style, lettering_mode & allow_multipiece_applique
        proj_parent = Path(td) / "projects"
        proj_id = "proj_layers_font_test"
        proj_dir = proj_parent / proj_id
        proj_dir.mkdir(parents=True, exist_ok=True)
        w_l, h_l, ppm_l = 127.0, 177.8, 5.0
        pad_px_l = 25
        Wl_f, Hl_f = int(round(w_l * ppm_l)), int(round(h_l * ppm_l))
        src_img_l = np.full((Hl_f, Wl_f, 3), (27, 42, 74), dtype=np.uint8)
        src_img_l[int(0.45 * Hl_f):, :] = (43, 110, 125)
        src_img_l[int(0.68 * Hl_f):, :] = (239, 227, 200)
        dec_init = layer_stack.decompose(
            src_img_l,
            mode="shadowbox_framed",
            w_mm=w_l,
            h_mm=h_l,
            target_interior_layers=3,
            converter_id="v8_peel_hardened",
            ppm=ppm_l,
        )
        masks_b = [m.copy() for m in dec_init["masks"]]
        cols_b = list(dec_init["colors"])
        bonds_b = list(dec_init.get("bondings") or ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE"][:len(masks_b)])
        sp_init = validate_and_normalize_spec(
            CraftSpec(
                prompt="5x7 framed shadowbox greeting",
                mode="shadowbox_framed",
                converter_id="v8_peel_hardened",
                w_mm=w_l,
                h_mm=h_l,
                frame_shape="arch",
                max_layers=10,
                custom_text="HAPPY!",
                font_style="classic_serif",
                lettering_mode="stencil_cutout",
                allow_multipiece_applique=False,
            )
        )
        res_comp = cricut_exporter.compile_svg(
            masks_b, cols_b, [f"L{i:02d}_L" for i in range(len(masks_b))],
            bonds_b, [],
            float(dec_init["ppm"]), w_l, h_l, proj_dir / "raw.svg", proj_dir / "cricut_joy_xtra.svg",
        )
        Image.fromarray(src_img_l).save(proj_dir / "source.png")
        pl_stub = [
            {"layer_idx": i, "bonding": b, "foam_over_air_px": 0, "edge_bleed_px": 0, "exposed_edge_violations": 0, "total_pieces": 1}
            for i, b in enumerate(bonds_b)
        ]
        sw_stub = [
            {"layer_idx": i, "swatch_name": f"S{i}", "swatch_hex": c, "finish": "matte", "cricut_material": "Medium Cardstock (80 lb)", "bonding": b, "mount_type": b, "spacer_layers": 0}
            for i, (c, b) in enumerate(zip(cols_b, bonds_b))
        ]
        ctx_p = {
            "project_id": proj_id,
            "project_dir": str(proj_dir),
            "spec": sp_init,
            "img_rgb": src_img_l,
            "masks": masks_b,
            "colors": cols_b,
            "bondings": bonds_b,
            "interior_masks": [m.copy() for m in masks_b],
            "interior_colors": list(cols_b),
            "interior_bondings": list(bonds_b),
            "interior_pens": [],
            "interior_multipiece_layers": [],
            "text_boxes": [],
            "pad_px": int(dec_init.get("pad_px", pad_px_l)),
            "ppm": float(dec_init["ppm"]),
            "interior_ppm": float(dec_init["ppm"]),
            "target_w_mm": w_l,
            "target_h_mm": h_l,
            "layer_names": [f"L{i:02d}_L" for i in range(len(masks_b))],
            "placements": pl_stub,
            "swatches": sw_stub,
            "swatch_rows": sw_stub,
            "mfg": res_comp["mfg"],
            "svg_path": Path(res_comp["svg_path"]),
            "wasm": _stub_wasm_row(res_comp["svg_path"], 0, w_l, h_l),
            "qa": {
                "overall": "PASS",
                "score": "10/10",
                "checks": {"1_wasm_fit": True},
                "metrics": {"svg_kb": 1.0, "blade_lifts": 3, "cut_path_m": 1.0, "scale_err_mm": 0.0},
            },
            "bom": {"total_est_min": 1.0, "total_material_cost_usd": 1.0},
        }
        persist_project(proj_dir, proj_id, 1, sp_init, ["initial"], ctx_p)
        resumed = resume_project(
            proj_dir,
            "layers",
            _stub_wasm_row,
            spec_updates={
                "font_style": "storybook_display",
                "lettering_mode": "stencil_cutout",
                "allow_multipiece_applique": True,
            },
            ai_driver=GeminiApiDriver(api_key=None),
        )
        assert resumed.spec["font_style"] == "storybook_display"
        assert resumed.spec["lettering_mode"] == "stencil_cutout"
        assert resumed.spec["allow_multipiece_applique"] is True

    print("[PASS] Test 3 §14 AiDriver, §11.2 contour_relief rubric, §12.2 symmetry fail & §13 layers resume verified")


def test_4_15l_studio_bus_framed_contour_relief() -> None:
    """Verify full 15L 8x8 STUDIO_BUS framed contour_relief pipeline preserves lattice vector_rings_mm through harden_stack & passes QA + VM."""
    from vendor.py.virtual_cricut_vm import simulate_virtual_cricut

    def _rings_to_mask(rings_mm: List[Dict[str, Any]], w_mm: float, h_mm: float, ppm: float) -> np.ndarray:
        W_r, H_r = int(round(w_mm * ppm)), int(round(h_mm * ppm))
        out = np.zeros((H_r, W_r), dtype=bool)
        for rec in rings_mm:
            ext = rec.get("exterior") or []
            if len(ext) < 3:
                continue
            pts_ext = np.array([[[int(round(x * ppm)), int(round(y * ppm))]] for x, y in ext], dtype=np.int32)
            u8 = np.zeros((H_r, W_r), dtype=np.uint8)
            cv2.fillPoly(u8, [pts_ext], 255)
            for h in (rec.get("holes") or []):
                if len(h) >= 3:
                    pts_h = np.array([[[int(round(x * ppm)), int(round(y * ppm))]] for x, y in h], dtype=np.int32)
                    cv2.fillPoly(u8, [pts_h], 0)
            out |= (u8 > 0)
        return out

    w_mm, h_mm, ppm = 203.2, 203.2, 5.0
    pad_px = int(round(6.0 * ppm))
    W, H = int(round(w_mm * ppm)), int(round(h_mm * ppm))
    sp = validate_and_normalize_spec(
        CraftSpec(
            prompt="8x8 contour relief aurora cabin with braided river and sparkling white glitter snow",
            mode="shadowbox_framed",
            w_mm=w_mm,
            h_mm=h_mm,
            frame_shape="arch",
            filigree_style="none",
            max_layers=15,
            style_profile="contour_relief",
            zone_foam_mm=0.80,
            enable_pen_accents=False,
            palette_finishes={"#F6F1E3": "glitter"},
        )
    )

    def _rabbet_sheet(y0f: float, x0f: float = 0.0, x1f: float = 1.0) -> np.ndarray:
        m = np.zeros((H, W), dtype=bool)
        m[int(round(y0f * H)):, int(round(x0f * W)):int(round(x1f * W))] = True
        b = pad_px + int(round(2.5 * ppm))
        m[:b, :] = True
        m[-b:, :] = True
        m[:, :b] = True
        m[:, -b:] = True
        return m

    def _sub_band(y0f: float, y1f: float = 0.92, x0f: float = 0.12, x1f: float = 0.88) -> np.ndarray:
        m = np.zeros((H, W), dtype=bool)
        m[int(round(y0f * H)):int(round(y1f * H)), int(round(x0f * W)):int(round(x1f * W))] = True
        return m

    # 12 interior layers across 3 zones (non-bridging stepped contour relief + braided wave_lattice overlays; total stack <= 9.0 mm)
    layer_defs = [
        ("#0D1B2A", "FLAT_GLUE", 0, "sky_ramp", "matte", None, np.ones((H, W), dtype=bool)),
        ("#144552", "FLAT_GLUE", 0, "sky_ramp", "matte", "wave_lattice", _sub_band(0.08, 0.24)),
        ("#1B7A6E", "FLAT_GLUE", 0, "sky_ramp", "matte", None, _rabbet_sheet(0.25)),
        ("#38A38C", "ADHESIVE_SHEET", 0, "sky_ramp", "matte", "wave_lattice", _sub_band(0.26, 0.38)),
        ("#2D4659", "FOAM_SPACER", 1, "mtn_ramp", "matte", None, _rabbet_sheet(0.39)),
        ("#1E4D3B", "FLAT_GLUE", 1, "forest_ramp", "matte", "wave_lattice", _sub_band(0.40, 0.52)),
        ("#205966", "ADHESIVE_SHEET", 1, "river_ramp", "matte", None, _rabbet_sheet(0.53)),
        ("#2B6E7D", "FLAT_GLUE", 1, "river_ramp", "matte", "wave_lattice", _sub_band(0.54, 0.66)),
        ("#6E472B", "FOAM_SPACER", 2, "cabin_ramp", "matte", None, _rabbet_sheet(0.67)),
        ("#8C5E3C", "FLAT_GLUE", 2, "cabin_ramp", "matte", "wave_lattice", _sub_band(0.68, 0.80)),
        ("#543824", "FLAT_GLUE", 2, "cabin_ramp", "matte", None, _rabbet_sheet(0.81)),
        ("#F6F1E3", "FLAT_GLUE", 2, None, "glitter", "wave_lattice", _sub_band(0.82, 0.95)),
    ]
    masks, colors, bondings, ss_bondings, layer_meta, vrings = [], [], [], [], [], []
    lattice_indices: List[int] = []
    for idx, (hx, ssb, zone, rg, fin, tex_op, raw_m) in enumerate(layer_defs):
        m = raw_m.copy()
        rings = None
        if tex_op is not None:
            geom_mm = mask_to_shapely_geom_mm(m, w_mm, h_mm)
            lat = synthesize_contour_lattice_overlay(tex_op, geom_mm, w_mm=w_mm, h_mm=h_mm, paper_finish=fin)
            if lat.get("rings_mm"):
                rings = lat["rings_mm"]
                m = _rings_to_mask(rings, w_mm, h_mm, ppm)
                lattice_indices.append(idx)
        masks.append(m)
        colors.append(hx)
        bondings.append("BASE_SHEET" if idx == 0 else ("FOAM_TAPE" if ssb == "FOAM_SPACER" else "FLAT_GLUE"))
        ss_bondings.append(ssb)
        vrings.append(rings)
        layer_meta.append({
            "layer_idx": idx,
            "ramp_group": rg,
            "depth_zone_id": zone,
            "sub_stack_bonding": ssb,
            "layer_thickness_mm": 0.25,
            "paper_finish": fin,
            "texture_op": tex_op,
        })

    assert len(lattice_indices) == 6
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ctx: Dict[str, Any] = {
            "project_dir": str(tdp),
            "project_id": "test_15l_framed_bus",
            "spec": sp,
            "masks": masks,
            "colors": colors,
            "bondings": bondings,
            "desired_bondings": list(bondings),
            "sub_stack_bondings": ss_bondings,
            "layer_metadata": layer_meta,
            "vector_rings_mm": vrings,
            "pen_draw_paths": [],
            "ppm": ppm,
            "pad_px": pad_px,
            "target_w_mm": w_mm,
            "target_h_mm": h_mm,
            "wasm_audit_fn": _stub_wasm_row,
            "run_virtual_vm": True,
        }
        assert studio_syncs._on_apply_frame(ctx) == "MatFrame.applied"
        assert len(ctx["masks"]) == 15 and len(ctx["pin_centers_mm"]) == 2
        assert studio_syncs._on_harden_stack(ctx) == "PeelIntegrity.hardened"
        vr_after_h = ctx.get("vector_rings_mm") or []
        survived = [i for i in lattice_indices if i < len(vr_after_h) and vr_after_h[i]]
        assert survived == lattice_indices, f"Bug §11-R1: harden_stack wiped lattice vector_rings_mm: {survived} vs {lattice_indices}"
        assert studio_syncs._on_plan_foam(ctx) == "AssemblyGuide.planned"
        assert studio_syncs._on_compile_svg(ctx) == "CricutExporter.compiled"
        assert studio_syncs._on_certify(ctx) == "QualityGate.certified"

        qa = ctx["qa"]
        assert qa["overall"] == "PASS", f"15L STUDIO_BUS QA failed: {qa}"
        assert qa["score"] == "10/10", qa["checks"]
        assert float(qa["metrics"]["total_stack_height_mm"]) <= MAX_STACK_HEIGHT_MM, qa["metrics"]
        assert int(qa["metrics"].get("peel_fractures", 0)) == 0, qa["metrics"]
        assert qa["metrics"].get("frame_rim_intact") is True, qa["metrics"]
        vm_rep = simulate_virtual_cricut(
            Path(ctx["svg_path"]),
            target_w_mm=w_mm,
            target_h_mm=h_mm,
            expect_pen=0,
            wasm_row=ctx["wasm"],
            strict_cut_order=True,
            run_wasm=False,
        )
        assert vm_rep.passed is True and vm_rep.error_count == 0, f"VirtualCricutVM failed: {vm_rep.findings}"

    print("[PASS] Test 4 §11-R1 full 15L 8x8 STUDIO_BUS framed contour_relief QA & VM verified")


def test_5_r4_frame_guard_colorimetry_and_loop_preservation() -> None:
    """Verify R4 15L contour_relief frame foam guard (<=9.0mm, 0 air), winter-snow pink rejection, and 16-ppm bow-loop preservation."""
    import time
    from engine import orchestrator
    from vendor.py.hybrid_plane_csg import condition_organic_silhouette_16ppm
    from vendor.py.cardstock_swatches_v2 import CARDSTOCK_72
    from vendor.py.semantic_adaptation_director import (
        _hex_to_lab,
        _validate_and_enforce_plan,
    )
    from vendor.py.stepped_contour_relief import _pick_midpoint_swatch

    def _is_pink_lab(hx: str) -> bool:
        lv, av, bv = [float(x) for x in _hex_to_lab(hx)]
        return bool(lv >= 62.0 and (av >= 4.0 or (av >= 2.6 and av > 0.60 * max(0.0, bv))))

    # 1. Colorimetric winter-white guard: Petal Blush (#F5D9DE) & Blush Pink rejected on snow/frost/cloud ramps
    assert _is_pink_lab("#F5D9DE") is True
    assert _is_pink_lab("#FFFFFF") is False
    assert _is_pink_lab("#CDE4F2") is False
    assert _is_pink_lab("#F6F1E3") is False

    raw_plan = {
        "style_profile": "contour_relief",
        "z_planes": [
            {"z_idx": 0, "role": "midnight_sky", "swatch_hex": "#1B2A4A", "ramp_group": "sky_ramp"},
            {"z_idx": 1, "role": "shaded_snowbank", "swatch_hex": "#CDE4F2", "ramp_group": "snow_ramp"},
            {"z_idx": 2, "role": "mid_snow_terrace", "swatch_hex": "#F5D9DE", "ramp_group": "snow_ramp"},
            {"z_idx": 3, "role": "foreground_snow_drift", "swatch_hex": "#FFFFFF", "ramp_group": "snow_ramp"},
        ],
    }
    enforced_plan = _validate_and_enforce_plan(
        raw_plan,
        catalog=list(CARDSTOCK_72),
        palette_locked=False,
        max_layers=8,
        mode="shadowbox_framed",
        adaptation_latitude="balanced",
        allow_multipiece_applique=True,
        iterative_notes="",
        engine_used="unit_test",
        style_profile="contour_relief",
    )
    snow_hexes = [zp["swatch_hex"] for zp in enforced_plan["z_planes"][1:]]
    assert len(snow_hexes) == 3 and all(not _is_pink_lab(hx) for hx in snow_hexes), snow_hexes

    mid_hx = _pick_midpoint_swatch("#F6F1E3", "#FFFFFF", used_colors={"#F6F1E3", "#FFFFFF"})
    assert mid_hx is not None and not _is_pink_lab(mid_hx), f"Midpoint picked pink swatch: {mid_hx}"

    # 2. Orchestrator 15L contour_relief frame guard: zone_foam_mm=2.0 (1 interior FOAM_SPACER + 1 frame FOAM_SPACER)
    # stays [FOAM_SPACER, ADHESIVE_SHEET, ADHESIVE_SHEET] on L12..L14 with total_stack_height_mm = 8.80 <= 9.00 mm!
    masks16, cols16, bonds16, ssb16, meta16 = _make_16l_contour_masks_and_meta()
    masks15 = [m.copy() for m in (masks16[:12] + masks16[13:])]
    # Give interior FOAM_SPACER L04 a hidden 5mm outer rabbet border (matching converters.py rabbet continuity)
    masks15[4][:25, :] = True
    masks15[4][-25:, :] = True
    masks15[4][:, :25] = True
    masks15[4][:, -25:] = True
    cols15 = cols16[:12] + cols16[13:]
    ssb15 = [
        "FLAT_GLUE" if idx == 0 else ("FOAM_SPACER" if idx in (4, 12) else "ADHESIVE_SHEET")
        for idx in range(15)
    ]
    bonds15 = [
        "BASE_SHEET" if idx == 0 else ("FOAM_TAPE" if ssb15[idx] == "FOAM_SPACER" else "FLAT_GLUE")
        for idx in range(15)
    ]
    meta15 = [
        dict(m, layer_idx=idx, sub_stack_bonding=ssb15[idx], depth_zone_id=(0 if idx < 4 else (1 if idx < 12 else 2)))
        for idx, m in enumerate(meta16[:12] + meta16[13:])
    ]
    sp15 = validate_and_normalize_spec(
        CraftSpec(
            prompt="8x8 contour relief aurora cabin",
            mode="shadowbox_framed",
            w_mm=203.2,
            h_mm=203.2,
            frame_shape="arch",
            max_layers=15,
            style_profile="contour_relief",
            zone_foam_mm=2.0,
        )
    )
    ctx15: Dict[str, Any] = {
        "spec": sp15,
        "masks": masks15,
        "colors": cols15,
        "bondings": list(bonds15),
        "desired_bondings": list(bonds15),
        "sub_stack_bondings": list(ssb15),
        "layer_metadata": meta15,
        "ppm": 5.0,
        "pad_px": 25,
    }
    orchestrator._plan_foam_with_frame_guard(ctx15, preserve=False, is_led=False, has_frame=True)
    assert ctx15["bondings"][-3:] == ["FOAM_TAPE", "FLAT_GLUE", "FLAT_GLUE"], ctx15["bondings"][-3:]
    assert ctx15["sub_stack_bondings"][-3:] == ["FOAM_SPACER", "ADHESIVE_SHEET", "ADHESIVE_SHEET"], ctx15["sub_stack_bondings"][-3:]
    assert orchestrator._has_frame_foam_defect(ctx15) is False
    assert all(int(pl.get("foam_over_air_px", 0)) == 0 for pl in ctx15["placements"]), ctx15["placements"]
    with tempfile.TemporaryDirectory() as td15:
        tdp15 = Path(td15)
        res15 = cricut_exporter.compile_svg(
            ctx15["masks"], ctx15["colors"], [f"L{i:02d}_R4" for i in range(15)],
            ctx15["bondings"], [], 5.0, 203.2, 203.2, tdp15 / "r.svg", tdp15 / "c.svg",
        )
        cert15 = quality_gate.certify(
            Path(res15["svg_path"]),
            ctx15["placements"],
            1,
            203.2,
            203.2,
            15,
            0,
            _stub_wasm_row,
            masks=ctx15["masks"],
            ppm=5.0,
            colors=ctx15["colors"],
            frame_tail=3,
            mode="shadowbox_framed",
            max_layers=15,
            min_neck_mm=CONTOUR_MATTE_MIN_PEEL_NECK_MM,
            style_profile="contour_relief",
            zone_foam_mm=2.0,
            sub_stack_bondings=ctx15["sub_stack_bondings"],
            layer_meta=ctx15["layer_metadata"],
        )
        assert cert15["qa"]["overall"] == "PASS", cert15["qa"]
        assert cert15["qa"]["checks"]["6_foam_zero_defect"] is True
        assert float(cert15["qa"]["metrics"]["total_stack_height_mm"]) <= MAX_STACK_HEIGHT_MM

    # 3. 16-ppm outward loop-ribbon reinforcement preserves open bow-loop apertures with thin 0.8mm drawn ribbons in < 5s
    bow_m = np.zeros((400, 400), dtype=np.uint8)
    cv2.ellipse(bow_m, (165, 200), (36, 22), -12, 0, 360, 255, -1)
    cv2.ellipse(bow_m, (235, 200), (36, 22), 12, 0, 360, 255, -1)
    cv2.circle(bow_m, (200, 200), 14, 255, -1)
    # Carve two open loop holes leaving ~0.8mm (8px at 10ppm) outer ribbon walls
    cv2.ellipse(bow_m, (162, 200), (20, 13), -12, 0, 360, 0, -1)
    cv2.ellipse(bow_m, (238, 200), (20, 13), 12, 0, 360, 0, -1)
    t0 = time.perf_counter()
    bow_art = condition_organic_silhouette_16ppm(
        bow_m > 0,
        w_mm=40.0,
        h_mm=40.0,
        src_ppm=5.0,
        target_ppm=16.0,
        min_neck_mm=1.05,
        allow_applique_islands=True,
        fill_hex="#C8232C",
        name="L01_Bow_Test",
        crisp_hero_mask=(bow_m > 0),
    )
    dt = time.perf_counter() - t0
    g_bow = bow_art["geom_mm"]
    bow_polys = [g_bow] if g_bow.geom_type == "Polygon" else list(getattr(g_bow, "geoms", ()))
    n_bow_holes = sum(len(p.interiors) for p in bow_polys)
    assert dt < 5.0 and n_bow_holes == 2, f"Expected 2 preserved bow loop holes in <5s, got holes={n_bow_holes} in {dt:.2f}s"

    print("[PASS] Test 5 R4 15L frame foam guard (<=9.0mm), winter-snow pink rejection & 16-ppm bow-loop preservation verified")


def main() -> None:
    test_1_16l_ramp_zone_z_math_and_vm()
    test_2_braided_lattice_and_vector_rings_continuity()
    test_3_dual_driver_aesthetic_contour_and_layers_resume()
    test_4_15l_studio_bus_framed_contour_relief()
    test_5_r4_frame_guard_colorimetry_and_loop_preservation()
    print("\nALL CONTOUR-RELIEF & DUAL-DRIVER E2E TESTS PASSED (5/5)!")


if __name__ == "__main__":
    main()
