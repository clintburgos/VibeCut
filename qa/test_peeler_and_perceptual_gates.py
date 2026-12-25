"""Focused unit and adversarial regression tests for LayerPeeler, pairwise swatch separation, and 4-gate perceptual/aesthetic audit."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import httpx
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from concepts import quality_gate
from contracts import CraftSpec, prompt_requests_pen_accents, validate_and_normalize_spec
from vendor.py.semantic_adaptation_director import (
    _build_director_prompt,
    _build_reillustrator_prompt,
    _validate_and_enforce_plan,
    _resolve_swatch_catalog,
    delta_e_hex,
)
from vendor.py.semantic_layer_peeler import peel_semantic_depth_map
from vendor.py.semantic_plane_realizer import realize_semantic_layers


def test_global_pairwise_delta_e_prevents_sky_foreground_collision() -> None:
    """Ensure z=1 Slate Navy (#28374E) and z=6 Midnight Navy (#1B2A4A) cannot both be selected."""
    catalog, locked = _resolve_swatch_catalog("Custom_72_Swatch", None)
    assert not locked
    raw_plan = {
        "mood": "coastal twilight",
        "story_essence": "Lighthouse on cliff",
        "focal_subjects": ["lighthouse", "keeper cottage"],
        "z_planes": [
            {"z_idx": 0, "role": "glow", "swatch_hex": "#F9EBB2", "anchor_mode": "base_full", "allow_multipiece": False},
            {"z_idx": 1, "role": "sky", "swatch_hex": "#28374E", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 2, "role": "clouds", "swatch_hex": "#734B67", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 3, "role": "ocean", "swatch_hex": "#227C88", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 4, "role": "foam", "swatch_hex": "#F6F1E3", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
            {"z_idx": 5, "role": "lighthouse", "swatch_hex": "#7A5B4B", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 6, "role": "foreground", "swatch_hex": "#1B2A4A", "anchor_mode": "frame_anchored", "allow_multipiece": False},
        ],
    }
    enforced = _validate_and_enforce_plan(
        raw_plan,
        catalog=catalog,
        palette_locked=False,
        max_layers=7,
        mode="shadowbox_framed",
        adaptation_latitude="balanced",
        allow_multipiece_applique=True,
        iterative_notes="",
        engine_used="test",
    )
    hexes = [p["swatch_hex"] for p in enforced["z_planes"]]
    assert not ("#28374E" in hexes and "#1B2A4A" in hexes), f"Colliding navies both kept: {hexes}"
    min_pw = min(
        delta_e_hex(hexes[i], hexes[j])
        for i in range(len(hexes))
        for j in range(i + 1, len(hexes))
    )
    assert min_pw >= 20.0, f"Expected global pairwise Delta-E >= 20.0, got {min_pw:.2f} ({hexes})"
    print(f"[PASS] Global pairwise Delta-E enforced: min_pw={min_pw:.2f}, hexes={hexes}")


def test_layer_peeler_heals_two_tone_lighthouse_and_respects_allow_multipiece_false() -> None:
    """Verify LayerPeeler unifies shaded lighthouse tower + dome onto z=5 while preserving z=0 lantern glow."""
    H, W = 240, 180
    # Synthetic scene with sky (#28374E), ocean (#227C88), two-tone lighthouse (left shaded #28374E, right #7A5B4B, dome #1B2A4A), glow lantern (#F9EBB2)
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:130, :] = (40, 55, 78)      # z=1 Slate Navy sky
    img[130:200, :] = (34, 124, 136)  # z=3 Ocean Teal
    img[200:, :] = (27, 42, 74)       # z=6 foreground cliff
    # Lighthouse tower rising from y=50..205, x=55..95
    img[70:205, 55:75] = (40, 55, 78)   # shaded left wall accidentally matches sky!
    img[70:205, 75:95] = (122, 91, 75)  # sunlit right wall (z=5 Mocha Clay)
    img[50:70, 62:88] = (27, 42, 74)    # dark lantern dome accidentally matches z=6!
    img[74:88, 69:81] = (249, 235, 178) # glowing z=0 Pale Butter lantern window!

    plan = {
        "focal_subjects": ["coastal lighthouse"],
        "z_planes": [
            {"z_idx": 0, "role": "glowing_backing", "swatch_name": "Pale Butter", "swatch_hex": "#F9EBB2", "anchor_mode": "base_full", "allow_multipiece": False},
            {"z_idx": 1, "role": "twilight_sky", "swatch_name": "Slate Navy", "swatch_hex": "#28374E", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 2, "role": "clouds", "swatch_name": "Dusty Plum", "swatch_hex": "#734B67", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 3, "role": "ocean", "swatch_name": "Ocean Teal", "swatch_hex": "#227C88", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 4, "role": "gulls", "swatch_name": "Warm Ivory", "swatch_hex": "#F6F1E3", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
            {"z_idx": 5, "role": "lighthouse_tower", "swatch_name": "Mocha Clay", "swatch_hex": "#7A5B4B", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 6, "role": "foreground_cliff", "swatch_name": "Midnight Navy", "swatch_hex": "#1B2A4A", "anchor_mode": "frame_anchored", "allow_multipiece": False},
        ],
    }

    peeler_payload = {
        "horizon_y_1000": 540,
        "focal_heroes": [
            {
                "name": "coastal lighthouse",
                "target_z_idx": 5,
                "bbox_1000": [208, 305, 854, 528],
                "polygon_1000": [[344, 208], [489, 208], [528, 292], [528, 854], [305, 854], [305, 292]],
                "keep_z0_glow_cutouts": True,
                "anchor_edge": "bottom",
            }
        ],
        "depth_regions": [
            {"role": "sky", "target_z_idx": 1, "region_kind": "sky", "bbox_1000": [0, 0, 540, 1000], "polygon_1000": [[0, 0], [1000, 0], [1000, 540], [0, 540]]},
            {"role": "foreground", "target_z_idx": 6, "region_kind": "foreground", "bbox_1000": [833, 0, 1000, 1000], "polygon_1000": [[0, 833], [1000, 833], [1000, 1000], [0, 1000]]},
        ],
    }

    def _mock_peeler_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps(peeler_payload)}]}}]},
        )

    transport = httpx.MockTransport(_mock_peeler_handler)
    peeled = peel_semantic_depth_map(img, plan, api_key="test-key-1234", transport=transport)
    z_map = peeled["z_map"]
    # Shaded left wall (y=120, x=65) and dark dome (y=60, x=75) MUST now be unified onto z=5!
    assert int(z_map[120, 65]) == 5, f"Shaded left lighthouse wall leaked to z={z_map[120, 65]} instead of 5"
    assert int(z_map[60, 75]) == 5, f"Dark lighthouse dome leaked to z={z_map[60, 75]} instead of 5"
    # Glowing lantern window (y=80, x=75) MUST remain z=0!
    assert int(z_map[80, 75]) == 0, f"Glowing lantern window overwritten to z={z_map[80, 75]} instead of 0"
    # Foreground bottom cliff (y=220, x=20) MUST be z=6, NOT z=1 sky!
    assert int(z_map[220, 20]) == 6, f"Foreground cliff aliased to z={z_map[220, 20]} instead of 6"

    # Realize layers and verify z=5 (allow_multipiece=False) was NOT hijacked into FLAT_GLUE multi-piece applique!
    realized = realize_semantic_layers(
        img,
        plan,
        w_mm=127.0,
        h_mm=177.8,
        ppm=5.0,
        mode="shadowbox_framed",
        allow_multipiece_applique=True,
        peeler_result=peeled,
    )
    mp_roles = [m.get("role") for m in realized.get("multipiece_layers", [])]
    assert "lighthouse_tower" not in mp_roles, f"Structural lighthouse hijacked into applique: {mp_roles}"

    # Perceptual Gate 1 & 2 MUST PASS on the peeled solid lighthouse!
    with tempfile.TemporaryDirectory() as td:
        viz_p = Path(td) / "depth_map_viz.png"
        audit_ok = quality_gate.audit_perceptual_fidelity(
            realized["masks"],
            None,
            peeler_result=peeled,
            adaptation_plan=plan,
            adapted_rgb=img,
            pad_px=realized["pad_px"],
            frame_tail=0,
            api_key=None,
            depth_viz_out_path=viz_p,
        )
        assert audit_ok["overall"] == "PASS", f"Peeled solid lighthouse failed perceptual gate: {audit_ok}"
        assert viz_p.is_file() and viz_p.stat().st_size > 1000
    print(f"[PASS] LayerPeeler unified two-tone lighthouse & passed perceptual audit ({audit_ok['score']})")


def test_perceptual_gates_catch_sunken_lighthouse_and_enforce_zero_prior_blind_eye() -> None:
    """Adversarial test: a sunken/inverted lighthouse MUST FAIL Gates 1, 2, and 3, with zero prompt leakage."""
    H, W = 240, 180
    # Build broken stack where hero region (y=50..200, x=55..95) is carved as a z=1 hole behind z=3 ocean!
    m0 = np.ones((H, W), dtype=bool)
    m1 = np.ones((H, W), dtype=bool)
    m2 = np.zeros((H, W), dtype=bool)
    m2[40:140, :] = True
    m2[50:200, 55:95] = False  # hero carved out!
    m3 = np.zeros((H, W), dtype=bool)
    m3[130:, :] = True
    m3[50:200, 55:95] = False  # hero carved out!
    m4 = np.zeros((H, W), dtype=bool)
    m4[170:195, 82:94] = True  # tiny floating stub!
    masks_broken = [m0, m1, m2, m3, m4]

    hero_m = np.zeros((H, W), dtype=bool)
    hero_m[50:200, 55:95] = True
    ref_depth = np.broadcast_to(np.linspace(0.15, 0.85, H, dtype=np.float32)[:, None], (H, W)).copy()
    ref_depth[hero_m] = 0.90

    peeler_ref = {
        "reference_depth_map": ref_depth,
        "focal_heroes": [{
            "name": "coastal lighthouse",
            "target_z_idx": 4,
            "bbox_px": [50, 55, 200, 95],
            "mask": hero_m,
            "glow_mask": np.zeros((H, W), dtype=bool),
        }],
    }
    plan = {"focal_subjects": ["coastal lighthouse with glowing lantern beam"]}
    seen_blind_prompts: list[str] = []

    def _mock_blind_vlm(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        txt = "".join(p.get("text", "") for c in body.get("contents", []) for p in c.get("parts", []))
        if "silhouette_craftsmanship" in txt:
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps({
                "axes": {
                    "silhouette_craftsmanship": 4.2,
                    "composition_and_framing": 5.0,
                    "color_harmony_and_figure_ground": 5.5,
                    "communicative_cardstock_fidelity": 4.0,
                    "gallery_appeal": 4.5,
                },
                "fatal_aesthetic_flaw": True,
                "strengths": [],
                "art_direction_fixes": ["Restore solid raised coastal lighthouse silhouette in front of ocean waves."],
                "verdict_summary": "Sunken lighthouse hole makes piece un-giftable.",
            })}]}}]})
        if "Intended primary focal subjects" in txt:
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps({
                "primary_subject_recognized": False,
                "matched_subjects": [],
                "reason": "Blind viewer saw only a sunken hole and brown stub, not a lighthouse.",
            })}]}}]})
        # Zero-prior Blind-Eye Step 1 call MUST have zero mention of 'lighthouse' or prompt!
        seen_blind_prompts.append(txt)
        assert "lighthouse" not in txt.lower(), "PROMPT LEAKAGE detected in zero-prior Blind-Eye prompt!"
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps({
            "observed_scene": "Abstract dark recessed silhouette gap in blue waves with a small brown rectangle.",
            "observed_objects": ["teal waves", "brown stub"],
            "crop_observations": [{"crop": 1, "looks_like": "sunken hole with brown sliver", "is_solid_object": False, "defect": "recessed_hole"}],
            "has_recessed_hole_subject": True,
            "has_shredded_or_floating_subject": True,
            "has_depth_inversion": True,
            "visual_craft_score": 4.2,
            "defect_notes": ["Central vertical object is carved as a sunken hole behind waves."],
        })}]}}]})

    with tempfile.TemporaryDirectory() as td:
        prv_p = Path(td) / "preview_25d.png"
        Image.fromarray(np.full((240, 180, 3), 120, dtype=np.uint8)).save(prv_p)
        audit_bad = quality_gate.audit_perceptual_fidelity(
            masks_broken,
            prv_p,
            peeler_result=peeler_ref,
            adaptation_plan=plan,
            prompt="cozy coastal lighthouse on cliffs at twilight",
            pad_px=0,
            frame_tail=0,
            api_key="test-key-1234",
            transport=httpx.MockTransport(_mock_blind_vlm),
        )
    assert audit_bad["overall"] == "FAIL", f"Broken sunken lighthouse was NOT caught: {audit_bad}"
    assert audit_bad["score"] == "0/4", f"Expected 0/4 on sunken lighthouse, got {audit_bad['score']}"
    assert audit_bad["checks"]["1_depth_order_consistency"] is False
    assert audit_bad["checks"]["2_focal_hero_integrity"] is False
    assert audit_bad["checks"]["3_blind_eye_recognition"] is False
    assert audit_bad["checks"]["4_aesthetic_judge"] is False
    assert len(seen_blind_prompts) == 1
    print(f"[PASS] Adversarial sunken lighthouse caught on ALL 4/4 perceptual gates: {audit_bad['score']} | defects={len(audit_bad['defects'])}")


def test_centered_foam_hero_bridge_free_and_open_gap_preserved() -> None:
    """Verify large center sailboat uses bridge-free centered_foam_hero (no sky tether) and preserves sky gap between sails."""
    from concepts import assembly_guide
    H, W = 500, 500  # 100x100 mm at 5 ppm
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:260, :] = (235, 122, 45)    # z=1 Tangerine sky (#EB7A2D)
    img[260:, :] = (21, 107, 112)    # z=2 Deep Teal ocean (#156B70)
    # Large crisp Warm Ivory sailboat centered at x=140..360, y=100..360 with an open sky gap between jib and mainsail!
    pts_main = np.array([[250, 110], [355, 290], [250, 290]], dtype=np.int32)
    pts_jib = np.array([[230, 145], [230, 290], [150, 290]], dtype=np.int32)
    pts_hull = np.array([[140, 290], [360, 290], [335, 355], [165, 355]], dtype=np.int32)
    cv2.fillPoly(img, [pts_main, pts_jib, pts_hull], (246, 241, 227))  # z=3 Warm Ivory (#F6F1E3)

    plan = {
        "focal_subjects": ["classic sailboat"],
        "z_planes": [
            {"z_idx": 0, "role": "sun_glow", "swatch_name": "Pale Butter", "swatch_hex": "#F9EBB2", "anchor_mode": "base_full", "allow_multipiece": False},
            {"z_idx": 1, "role": "sunset_sky", "swatch_name": "Tangerine", "swatch_hex": "#EB7A2D", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 2, "role": "ocean_swells", "swatch_name": "Deep Teal", "swatch_hex": "#156B70", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 3, "role": "sailboat_hero", "swatch_name": "Warm Ivory", "swatch_hex": "#F6F1E3", "anchor_mode": "centered_foam_hero", "allow_multipiece": False},
        ],
    }
    peeler_payload = {
        "horizon_y_1000": 520,
        "focal_heroes": [{
            "name": "classic sailboat",
            "target_z_idx": 3,
            "bbox_1000": [210, 270, 720, 730],
            "polygon_1000": [[500, 210], [720, 580], [670, 720], [330, 720], [280, 580]],
            "keep_z0_glow_cutouts": False,
            "anchor_edge": "floating",
        }],
        "depth_regions": [
            {"role": "sky", "target_z_idx": 1, "region_kind": "sky", "bbox_1000": [0, 0, 520, 1000], "polygon_1000": [[0, 0], [1000, 0], [1000, 520], [0, 520]]},
            {"role": "ocean", "target_z_idx": 2, "region_kind": "water", "bbox_1000": [520, 0, 1000, 1000], "polygon_1000": [[0, 520], [1000, 520], [1000, 1000], [0, 1000]]},
        ],
    }
    transport = httpx.MockTransport(lambda _r: httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps(peeler_payload)}]}}]}))
    peeled = peel_semantic_depth_map(img, plan, api_key="test-key-1234", transport=transport)
    # High-contrast sunset sky gap between jib and mainsail (y=240, x=240) MUST stay open sky (z=1), NOT filled solid white!
    assert int(peeled["z_map"][240, 240]) == 1, f"Sky gap between sails was wrongly filled to z={peeled['z_map'][240, 240]}"

    realized = realize_semantic_layers(
        img, plan, w_mm=110.0, h_mm=110.0, ppm=5.0, mode="shadowbox_framed",
        allow_multipiece_applique=True, peeler_result=peeled,
    )
    # Sailboat sheet (topmost interior layer) MUST NOT touch outer canvas edges (NO sky-crossing bridge!) and MUST be 1 piece!
    boat_m = realized["masks"][-1] > 0
    assert not (boat_m[0, :].any() or boat_m[-1, :].any() or boat_m[:, 0].any() or boat_m[:, -1].any()), (
        "Centered foam hero grew an outer border or sky-crossing bridge!"
    )
    assert int(cv2.connectedComponents(boat_m.astype(np.uint8), connectivity=8)[0] - 1) == 1
    assert realized["bondings"][-1] == "FOAM_TAPE"

    placements, eff_bond, _, _, _ = assembly_guide.plan_foam(
        realized["masks"], realized["colors"], realized["bondings"], 5.0, has_frame=True,
    )
    assert eff_bond[-1] == "FOAM_TAPE", f"Centered hero demoted from FOAM_TAPE: {eff_bond}"
    assert placements[-1].get("is_centered_foam_hero") is True, f"Missing is_centered_foam_hero tag: {placements[-1]}"
    pads_last = placements[-1].get("pads") or []
    strips_last = placements[-1].get("strips") or []
    assert len(pads_last) >= 2 or (len(strips_last) >= 1 and float(placements[-1].get("min_pad_mm", 0.0)) >= 2.5), (
        f"Expected >=2 anti-spin foam pads or >=2.5mm concealed center strip, got {placements[-1]}"
    )
    assert int(placements[-1].get("foam_over_air_px", 1)) == 0
    assert int(placements[-1].get("edge_bleed_px", 1)) == 0
    print(
        f"[PASS] Centered foam hero bridge-free, sky-gap intact, "
        f"{len(strips_last)} strip(s) + {len(pads_last)} pad(s), 0 air/bleed"
    )


def test_sky_wire_exemptions_and_tightened_80_blind_eye_cutoff() -> None:
    """Verify aurora/wire exemptions in Gates 1-2 and that Blind-Eye 7.6 fails while 8.3 passes the tightened 8.0 bar."""
    H, W = 200, 160
    m0 = np.ones((H, W), dtype=bool)
    m1 = np.ones((H, W), dtype=bool)
    m2 = np.zeros((H, W), dtype=bool); m2[20:90, :] = True   # aurora sky band
    m3 = np.zeros((H, W), dtype=bool); m3[70:, :] = True     # snowy mountains in front of aurora
    m4 = np.zeros((H, W), dtype=bool); m4[110:, 40:120] = True  # foreground cabin
    masks = [m0, m1, m2, m3, m4]
    aurora_m = np.zeros((H, W), dtype=bool); aurora_m[20:70, 20:140] = True
    wire_m = np.zeros((H, W), dtype=bool); wire_m[35:60, 10:150] = True
    cabin_m = np.zeros((H, W), dtype=bool); cabin_m[110:180, 40:120] = True
    ref_depth = np.broadcast_to(np.linspace(0.15, 0.90, H, dtype=np.float32)[:, None], (H, W)).copy()
    peeler_ref = {
        "reference_depth_map": ref_depth,
        "focal_heroes": [
            {"name": "swirling_aurora_borealis", "target_z_idx": 2, "bbox_px": [20, 20, 70, 140], "mask": aurora_m},
            {"name": "overhead_hanging_lanterns_and_wires", "target_z_idx": 4, "bbox_px": [35, 10, 60, 150], "mask": wire_m},
            {"name": "wooden_a_frame_cabin", "target_z_idx": 4, "bbox_px": [110, 40, 180, 120], "mask": cabin_m},
        ],
    }

    # Also verify hanging lanterns beneath an overhanging foreground eave (z=3 behind eave z=4) are exempted in BOTH Gate 1 & Gate 2!
    lantern_m = np.zeros((H, W), dtype=bool); lantern_m[110:145, 70:95] = True
    peeler_ref["focal_heroes"].append(
        {"name": "lantern_center", "target_z_idx": 3, "bbox_px": [110, 70, 145, 95], "mask": lantern_m}
    )

    def _make_vlm(score_val: float) -> httpx.MockTransport:
        def _handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            txt = "".join(p.get("text", "") for c in body.get("contents", []) for p in c.get("parts", []))
            if "silhouette_craftsmanship" in txt:
                return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps({
                    "axes": {
                        "silhouette_craftsmanship": 8.6,
                        "composition_and_framing": 8.5,
                        "color_harmony_and_figure_ground": 8.7,
                        "communicative_cardstock_fidelity": 8.5,
                        "gallery_appeal": 8.6,
                    },
                    "fatal_aesthetic_flaw": False,
                    "strengths": ["Crisp layered cabin silhouette and balanced aurora framing."],
                    "art_direction_fixes": [],
                    "verdict_summary": "Gallery-worthy alpine cabin shadowbox.",
                })}]}}]})
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps({
                "observed_scene": "A crisp cabin nestled beneath snowy mountains and aurora sky.",
                "observed_objects": ["wooden cabin", "snowy mountains", "aurora"],
                "crop_observations": [],
                "has_recessed_hole_subject": False,
                "has_shredded_or_floating_subject": False,
                "has_depth_inversion": False,
                "visual_craft_score": score_val,
                "defect_notes": [],
            })}]}}]})
        return httpx.MockTransport(_handler)

    with tempfile.TemporaryDirectory() as td:
        prv_p = Path(td) / "preview_25d.png"
        Image.fromarray(np.full((H, W, 3), 128, dtype=np.uint8)).save(prv_p)
        a_76 = quality_gate.audit_perceptual_fidelity(
            masks, prv_p, peeler_result=peeler_ref, adaptation_plan={"focal_subjects": ["wooden cabin"]},
            prompt="wooden cabin under aurora", api_key="test-key-1234", transport=_make_vlm(7.6),
        )
        assert a_76["checks"]["1_depth_order_consistency"] is True
        assert a_76["checks"]["2_focal_hero_integrity"] is True
        assert a_76["checks"]["3_blind_eye_recognition"] is False, "7.6/10 should FAIL tightened 8.0 cutoff!"
        assert a_76["checks"]["4_aesthetic_judge"] is True
        assert a_76["overall"] == "FAIL" and a_76["score"] == "3/4"

        a_83 = quality_gate.audit_perceptual_fidelity(
            masks, prv_p, peeler_result=peeler_ref, adaptation_plan={"focal_subjects": ["wooden cabin"]},
            prompt="wooden cabin under aurora", api_key="test-key-1234", transport=_make_vlm(8.3),
        )
        assert a_83["overall"] == "PASS" and a_83["score"] == "4/4"
    print("[PASS] Sky/wire exemptions PASS Gates 1-2 & tightened 8.0 Blind-Eye rejects 7.6 / accepts 8.3 (4/4)")


def test_centered_sailboat_straddling_sky_and_ocean_passes_gate6_and_prunes_orphan_guides() -> None:
    """Verify multi-Z straddling centered hero picks sp=1 ocean plateau (passes Gate 6) & dropped appliques never leave orphan pen guides."""
    from concepts import assembly_guide
    from vendor.py.shadowbox_swarm_personas import apply_director_mutations

    ppm = 5.0
    H, W = 550, 550  # 110 x 110 mm
    pad = 25
    border = np.zeros((H, W), dtype=bool)
    border[:pad, :] = border[-pad:, :] = border[:, :pad] = border[:, -pad:] = True

    # L00 Base sky (z=0.25), L01 Sunset sky frame (z=1.30), L02 Distant headlands (z=2.35), L03 Harbor ocean lower half (z=3.40)
    m0 = np.ones((H, W), dtype=bool)
    m1 = np.ones((H, W), dtype=bool)
    m2 = border.copy(); m2[260:, :] = True
    m3 = border.copy(); m3[320:, :] = True

    # L04 Centered Sailboat: tall sail extends UP over L01 sky (larger area!) while wide hull sits over L03 ocean (smaller area, higher Z!)
    boat = np.zeros((H, W), dtype=bool)
    cv2.fillPoly(boat.view(np.uint8), [np.array([[275, 110], [360, 315], [190, 315]], dtype=np.int32)], 1)  # tall sail over sky/headlands
    cv2.fillPoly(boat.view(np.uint8), [np.array([[185, 315], [365, 315], [340, 415], [210, 415]], dtype=np.int32)], 1)  # sturdy hull over ocean
    # L05 Outer frame bezel
    frame = border.copy()
    frame[:45, :] = frame[-45:, :] = frame[:, :45] = frame[:, -45:] = True

    masks = [m0, m1, m2, m3, boat, frame]
    colors = ["#F7E49C", "#EB7A2D", "#734B67", "#227C88", "#F6F1E3", "#EFE3C8"]
    bondings = ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE"]

    placements, eff_bond, _, _, _ = assembly_guide.plan_foam(masks, colors, bondings, ppm, has_frame=True)
    assert eff_bond[4] == "FOAM_TAPE", f"Straddling sailboat was demoted to FLAT_GLUE: {eff_bond}"
    assert int(placements[4]["spacer_layers"]) == 1, f"Expected sp=1 on highest ocean plateau, got sp={placements[4]['spacer_layers']}"
    assert int(placements[4]["foam_over_air_px"]) == 0 and int(placements[4]["edge_bleed_px"]) == 0
    assert placements[4].get("is_centered_foam_hero") is True

    post_foam = quality_gate._audit_post_svg_foam_physics(
        [m.astype(np.uint8) * 255 for m in masks], placements, is_led=False, ppm=ppm, has_frame=True,
    )
    assert post_foam["post_svg_z_collision_px"] == 0, f"Unexpected Z-collision: {post_foam}"
    assert post_foam["framed_interior_pads"] == 0, f"Valid centered hero triggered framed_interior_pads: {post_foam}"

    # Verify dropping an applique layer in apply_director_mutations also prunes its placement guide (no orphaned grey outlines!)
    tiny_app = np.zeros((H, W), dtype=bool)
    tiny_app[220:260, 240:280] = True
    fake_pens = [{
        "host_layer_idx": 3,
        "applique_layer_idx": 4,
        "is_placement_guide": True,
        "color": "#B8B0A4",
        "width_mm": 0.4,
        "polylines_px": [[(245.0, 230.0), (275.0, 230.0)]],
        "label": "applique_4_placement_guide",
    }]
    mut = apply_director_mutations(
        [{"tool": "adjust_layer_count", "params": {"delta": -1}}],
        masks=[m0, m1, m2, m3, tiny_app, boat, frame],
        colors=colors + ["#17191C"],
        bondings=["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE", "FLAT_GLUE", "FOAM_TAPE", "FOAM_TAPE"],
        pen_draw_paths=fake_pens,
        multipiece_indices=[4],
        ppm=ppm, w_mm=110.0, h_mm=110.0, protect_top_layers=1,
    )
    # L04 (smallest visible interior layer) was dropped -> its placement guide on L03 MUST also be pruned!
    assert len(mut["masks"]) == 6
    assert not any(p.get("is_placement_guide") for p in mut["pen_draw_paths"]), (
        f"Orphaned placement guide survived dropped applique: {mut['pen_draw_paths']}"
    )
    print(f"[PASS] Multi-Z sailboat mounted sp=1 on ocean plateau (Gate 6 0-defect) & orphan guides pruned cleanly")


def test_opt_in_joy_pen_accents_gating_and_prompt_detection() -> None:
    """Verify opt-in Joy Pen strokes stay disabled by default, activate when opted in, and match explicit pen prompts."""
    from scipy.ndimage import distance_transform_edt
    from vendor.py.shadowbox_swarm_personas import apply_director_mutations

    # (c) Pure-stdlib prompt detection & CraftSpec defaults
    assert prompt_requests_pen_accents("cozy cabin with Joy Pen accents") is True
    assert prompt_requests_pen_accents("ocean wave scene", "add pen strokes on sails") is True
    assert prompt_requests_pen_accents("illustrated cottage with inked lines") is True
    assert prompt_requests_pen_accents("sunset sailboat") is False
    assert prompt_requests_pen_accents("penguin on ice in open ocean") is False

    sp_default = validate_and_normalize_spec(CraftSpec(prompt="sunset sailboat"))
    assert sp_default.enable_pen_accents is False
    assert CraftSpec.from_dict({"prompt": "legacy project"}).enable_pen_accents is False
    sp_optin = validate_and_normalize_spec(CraftSpec(prompt="sunset sailboat", enable_pen_accents=True))
    assert sp_optin.enable_pen_accents is True

    # Director plan enforcement & prompts
    catalog, _ = _resolve_swatch_catalog("Custom_72_Swatch", None)
    raw_plan = {
        "mood": "crisp coastal",
        "story_essence": "Sailboat under sky",
        "focal_subjects": ["sailboat"],
        "z_planes": [
            {"z_idx": 0, "role": "backing", "swatch_hex": "#F9EBB2", "anchor_mode": "base_full", "allow_multipiece": False},
            {"z_idx": 1, "role": "sky_host", "swatch_hex": "#EFE3C8", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 2, "role": "ocean", "swatch_hex": "#227C88", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 3, "role": "buoys", "swatch_hex": "#C8232C", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
        ],
        "pen_accents": [{"target": "rigging line", "color_hex": "#17191C", "stroke_mm": 0.4, "plane_z_idx": 1}],
    }
    plan_off = _validate_and_enforce_plan(
        raw_plan,
        catalog=catalog,
        palette_locked=False,
        max_layers=4,
        mode="shadowbox_framed",
        adaptation_latitude="balanced",
        allow_multipiece_applique=True,
        enable_pen_accents=False,
        iterative_notes="",
        engine_used="test",
    )
    assert plan_off["pen_accents"] == [], f"Expected empty pen_accents when disabled, got {plan_off['pen_accents']}"
    plan_on = _validate_and_enforce_plan(
        raw_plan,
        catalog=catalog,
        palette_locked=False,
        max_layers=4,
        mode="shadowbox_framed",
        adaptation_latitude="balanced",
        allow_multipiece_applique=True,
        enable_pen_accents=True,
        iterative_notes="",
        engine_used="test",
    )
    assert len(plan_on["pen_accents"]) == 1

    dir_off = _build_director_prompt(
        "sunset sailboat", mode="shadowbox_framed", w_mm=90.0, h_mm=90.0, max_layers=4,
        catalog=catalog, palette_locked=False, adaptation_latitude="balanced",
        allow_multipiece_applique=True, enable_pen_accents=False, iterative_notes="",
    )
    assert '"pen_accents": []' in dir_off
    reill_off = _build_reillustrator_prompt(plan_off, "")
    assert "ZERO thin dark stroke" in reill_off
    reill_on = _build_reillustrator_prompt(plan_on, "")
    assert "rigging line" in reill_on

    # Build synthetic 80x80 mm interior (400x400 px at 5 ppm) with:
    # - z=1 light Cream Parchment (#EFE3C8) upper sky containing a 3px dark thin rigging stroke
    # - z=2 Ocean Teal (#227C88) lower band
    # - z=3 Crimson (#C8232C) 2-piece multipiece_applique (two 44x44 px = 8.8x8.8 mm squares) over z=1
    ppm = 5.0
    H, W = 400, 400
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:270, :] = (239, 227, 200)   # z=1 Cream Parchment (#EFE3C8)
    img[270:, :] = (34, 124, 136)    # z=2 Ocean Teal (#227C88)
    # Glowing z=0 Pale Butter sun cutout so z=0 backing is genuinely revealed through z=1 sky
    cv2.circle(img, (200, 92), 26, color=(249, 235, 178), thickness=-1)
    # Two sturdy Crimson applique pieces over z=1 (each 44x44 px = 77.4 mm^2, 8.8 mm wide)
    img[70:114, 90:134] = (200, 35, 44)
    img[70:114, 266:310] = (200, 35, 44)
    # Crisp thin dark rigging line (thickness 3px = 0.6mm <= 1.45mm, length 180px = 36mm) safely inside z=1
    cv2.line(img, (110, 195), (290, 195), color=(15, 15, 18), thickness=3, lineType=cv2.LINE_8)

    plan_with_pens = {
        "focal_subjects": ["coastal buoys"],
        "z_planes": [
            {"z_idx": 0, "role": "glow_backing", "swatch_name": "Pale Butter", "swatch_hex": "#F9EBB2", "anchor_mode": "base_full", "allow_multipiece": False},
            {"z_idx": 1, "role": "sky_host", "swatch_name": "Cream Parchment", "swatch_hex": "#EFE3C8", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 2, "role": "ocean", "swatch_name": "Ocean Teal", "swatch_hex": "#227C88", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 3, "role": "buoys", "swatch_name": "Crimson", "swatch_hex": "#C8232C", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
        ],
        "pen_accents": [{"target": "rigging line", "color_hex": "#17191C", "stroke_mm": 0.4, "plane_z_idx": 1}],
    }

    # (a) Default enable_pen_accents=False MUST emit 0 pen_draw_paths even with dark thin strokes + pen_accents + applique!
    res_off = realize_semantic_layers(
        img,
        plan_with_pens,
        w_mm=90.0,
        h_mm=90.0,
        ppm=ppm,
        mode="shadowbox_framed",
        allow_multipiece_applique=True,
    )
    assert res_off["pen_draw_paths"] == [], f"Expected 0 pen paths by default, got {res_off['pen_draw_paths']}"
    assert len(res_off["multipiece_layers"]) == 1, "Applique layer should still realize cleanly without pen guides"

    # (b) Opt-in enable_pen_accents=True MUST extract BOTH safe pen accents AND 0.8 mm-inset placement guides!
    res_on = realize_semantic_layers(
        img,
        plan_with_pens,
        w_mm=90.0,
        h_mm=90.0,
        ppm=ppm,
        mode="shadowbox_framed",
        allow_multipiece_applique=True,
        enable_pen_accents=True,
    )
    pens_on = res_on["pen_draw_paths"]
    accent_groups = [p for p in pens_on if not p.get("is_placement_guide")]
    guide_groups = [p for p in pens_on if p.get("is_placement_guide")]
    assert len(accent_groups) >= 1, f"Expected extracted safe pen accent, got {pens_on}"
    assert len(guide_groups) >= 1, f"Expected 0.8 mm-inset placement guides, got {pens_on}"
    assert int(res_on["adaptation_metrics"]["pen_oob_vertices"]) == 0

    # Verify placement guide vertices sit >= 0.65 mm (~0.8 mm inset) strictly inside the applique silhouette
    app_idx = int(guide_groups[0]["applique_layer_idx"])
    app_edt_mm = distance_transform_edt(res_on["masks"][app_idx] > 0) / ppm
    guide_pts = [pt for g in guide_groups for poly in g.get("polylines_px", []) for pt in poly]
    assert len(guide_pts) >= 4
    min_inset_mm = min(float(app_edt_mm[int(round(y)), int(round(x))]) for x, y in guide_pts)
    assert min_inset_mm >= 0.65, f"Expected ~0.8 mm inset inside applique, got min inset {min_inset_mm:.2f} mm"

    # Also verify swarm apply_director_mutations gates non-text pen moves & applique placement guides when disabled,
    # while still honoring explicit params['text']
    m0 = np.ones((200, 200), dtype=bool)
    m1 = np.ones((200, 200), dtype=bool)
    m2 = np.zeros((200, 200), dtype=bool)
    m2[40:75, 40:75] = True
    m2[40:75, 125:160] = True
    mut_off = apply_director_mutations(
        [
            {"tool": "promote_to_flat_glue_applique", "layer_idx": 2},
            {"tool": "move_detail_to_joy_pen", "layer_idx": 2},
        ],
        masks=[m0, m1, m2],
        colors=["#F9EBB2", "#EFE3C8", "#C8232C"],
        bondings=["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE"],
        pen_draw_paths=[],
        multipiece_indices=[],
        ppm=ppm,
        w_mm=40.0,
        h_mm=40.0,
        enable_pen_accents=False,
    )
    assert mut_off["bondings"][2] == "FLAT_GLUE"
    assert mut_off["pen_draw_paths"] == [], f"Expected 0 pen paths when disabled in swarm, got {mut_off['pen_draw_paths']}"

    mut_text = apply_director_mutations(
        [{"tool": "move_detail_to_joy_pen", "layer_idx": 2, "params": {"text": "HI"}}],
        masks=[m0, m1, m2],
        colors=["#F9EBB2", "#EFE3C8", "#C8232C"],
        bondings=["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE"],
        pen_draw_paths=[],
        multipiece_indices=[],
        ppm=ppm,
        w_mm=40.0,
        h_mm=40.0,
        enable_pen_accents=False,
    )
    assert len(mut_text["pen_draw_paths"]) == 1, "Explicit text move_detail_to_joy_pen must still be permitted"
    print(
        f"[PASS] Opt-in Joy Pen gating verified: default=0 pens, opt-in={len(accent_groups)} accent(s) + "
        f"{len(guide_groups)} guide(s) (min inset {min_inset_mm:.2f} mm), prompt regex PASS"
    )


def test_behind_centered_hero_solid_behind_front_spar_zero_slot() -> None:
    """Verify a behind centered-hero sheet stays solid & unbroken behind a front crossing spar with 0 foam/glue defects."""
    from concepts import assembly_guide
    from scipy.ndimage import binary_fill_holes

    ppm = 5.0
    H, W = 550, 550  # 110x110 mm interior at 5 ppm (120x120 mm framed)
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:220, :] = (235, 122, 45)    # z=1 Tangerine sky (#EB7A2D)
    img[220:300, :] = (247, 228, 156)  # z=0 Buttercream horizon (#F7E49C)
    img[300:, :] = (34, 124, 136)    # z=2 Ocean Teal water (#227C88)

    # White sail triangle (z=3) spanning x=120..380, y=90..355
    sail_poly = np.array([[245, 95], [375, 355], [125, 355]], dtype=np.int32)
    cv2.fillPoly(img, [sail_poly], (255, 255, 255))

    # Front Espresso Brown (z=4) mast + diagonal gaff crossing right through the white sail + sturdy hull below!
    cv2.line(img, (245, 85), (245, 375), color=(78, 43, 24), thickness=12)       # 2.4mm vertical mast
    cv2.line(img, (185, 175), (245, 215), color=(78, 43, 24), thickness=10)      # 2.0mm diagonal gaff
    hull_poly = np.array([[115, 360], [385, 360], [355, 420], [145, 420]], dtype=np.int32)
    cv2.fillPoly(img, [hull_poly], (78, 43, 24))
    # Plant a realistic warm-tan cast shadow sliver (~1.6 mm wide) right alongside the mast inside the right sail
    # (high Lab Delta-E to Buttercream z=0 -> must NOT punch a ragged cutout hole through the white sail!)
    cv2.line(img, (256, 175), (264, 315), color=(198, 162, 95), thickness=8)

    plan = {
        "focal_subjects": ["wooden gaff-rigged sailboat"],
        "z_planes": [
            {"z_idx": 0, "role": "glowing_horizon", "swatch_name": "Buttercream", "swatch_hex": "#F7E49C", "anchor_mode": "base_full", "allow_multipiece": False},
            {"z_idx": 1, "role": "sunset_sky", "swatch_name": "Tangerine", "swatch_hex": "#EB7A2D", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 2, "role": "harbor_water", "swatch_name": "Ocean Teal", "swatch_hex": "#227C88", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 3, "role": "hero_sailboat_sails", "swatch_name": "Pure White", "swatch_hex": "#FFFFFF", "anchor_mode": "centered_foam_hero", "allow_multipiece": False},
            {"z_idx": 4, "role": "hero_wooden_hull_and_spars", "swatch_name": "Espresso Brown", "swatch_hex": "#4E2B18", "anchor_mode": "centered_foam_hero", "allow_multipiece": False},
        ],
    }

    res = realize_semantic_layers(
        img,
        plan,
        w_mm=120.0,
        h_mm=120.0,
        ppm=ppm,
        mode="shadowbox_framed",
        allow_multipiece_applique=True,
        enable_pen_accents=False,
    )
    pad = int(res["pad_px"])
    white_idx = res["colors"].index("#FFFFFF")
    brown_idx = res["colors"].index("#4E2B18")
    white_m = res["masks"][white_idx] > 0
    brown_m = res["masks"][brown_idx] > 0

    # Both hero layers must stay 1-piece and completely bridge-free (touches == 0)
    for name, m in (("White Sails", white_m), ("Espresso Hull+Spars", brown_m)):
        cc = int(cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[0] - 1)
        touches = int(m[0, :].any()) + int(m[-1, :].any()) + int(m[:, 0].any()) + int(m[:, -1].any())
        assert cc == 1, f"{name} fragmented into {cc} pieces"
        assert touches == 0, f"{name} grew a frame bridge (touches={touches})"

    # Behind white sail sheet MUST stay solid behind the crossing mast & shadow sliver (zero ragged hole/slot!)
    white_holes = binary_fill_holes(white_m) & (~white_m)
    assert not white_holes.any(), f"White sail still has {int(white_holes.sum())} px of internal cutout holes!"
    # Sample mast centerline inside the sail (y=150..340, x=245 in interior -> +pad)
    mast_probe = white_m[pad + 150:pad + 340, pad + 243:pad + 248]
    assert float(mast_probe.mean()) >= 0.98, f"White sail carved a slot behind mast: coverage={mast_probe.mean():.3f}"
    # Sample right-sail shadow sliver probe (y=200..300, x=258..262 in interior -> +pad)
    slit_probe = white_m[pad + 200:pad + 300, pad + 258:pad + 263]
    assert float(slit_probe.mean()) >= 0.98, f"Shadow sliver beside mast carved a hole in right sail: {slit_probe.mean():.3f}"

    # Verify foam/glue 3D coplanar lamination passes with 0 air/bleed defects
    placements, eff_bond, _, _, _ = assembly_guide.plan_foam(
        res["masks"], res["colors"], res["bondings"], ppm, has_frame=True,
    )
    assert int(placements[white_idx]["foam_over_air_px"]) == 0
    assert int(placements[white_idx]["edge_bleed_px"]) == 0
    assert int(placements[brown_idx]["foam_over_air_px"]) == 0, f"Front hull/spar air defect: {placements[brown_idx]}"
    assert int(placements[brown_idx]["edge_bleed_px"]) == 0
    print(
        f"[PASS] Behind centered hero solid behind front spar (0 holes, 0 slot) & "
        f"both heroes touches=0, 0 air/bleed ({eff_bond[white_idx]}/{eff_bond[brown_idx]})"
    )


def test_centered_hero_ignores_stray_edge_shadows_without_frame_tether() -> None:
    """Verify explicit centered_foam_hero stays bridge-free (touches==0) even with stray edge shadows & 6.5 mm slender hull."""
    ppm = 5.0
    H, W = 500, 500  # 100x100 mm interior (110x110 mm framed)
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:260, :] = (235, 122, 45)   # z=1 Tangerine sky
    img[260:, :] = (34, 124, 136)   # z=2 Ocean Teal water

    # Centered Espresso Brown slender wooden hull (height 34 px = 6.8 mm, area ~700 mm^2) + mast in open center
    hull = np.array([[130, 315], [370, 315], [345, 349], [155, 349]], dtype=np.int32)
    cv2.fillPoly(img, [hull], (78, 43, 24))
    cv2.line(img, (250, 120), (250, 325), color=(78, 43, 24), thickness=12)
    cv2.line(img, (185, 175), (250, 215), color=(78, 43, 24), thickness=10)
    # Plant stray Espresso Brown edge shadows touching BOTH the left and right outer canvas borders!
    img[280:315, 0:18] = (78, 43, 24)
    img[250:310, W - 22:W] = (78, 43, 24)

    plan = {
        "focal_subjects": ["wooden boat hull and mast"],
        "z_planes": [
            {"z_idx": 0, "role": "sun_glow", "swatch_name": "Buttercream", "swatch_hex": "#F7E49C", "anchor_mode": "base_full", "allow_multipiece": False},
            {"z_idx": 1, "role": "sunset_sky", "swatch_name": "Tangerine", "swatch_hex": "#EB7A2D", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 2, "role": "ocean_water", "swatch_name": "Ocean Teal", "swatch_hex": "#227C88", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 3, "role": "hero_hull_and_spars", "swatch_name": "Espresso Brown", "swatch_hex": "#4E2B18", "anchor_mode": "centered_foam_hero", "allow_multipiece": False},
        ],
    }

    res = realize_semantic_layers(
        img,
        plan,
        w_mm=110.0,
        h_mm=110.0,
        ppm=ppm,
        mode="shadowbox_framed",
        allow_multipiece_applique=True,
        enable_pen_accents=False,
    )
    brown_idx = res["colors"].index("#4E2B18")
    brown_m = res["masks"][brown_idx] > 0
    cc = int(cv2.connectedComponents(brown_m.astype(np.uint8), connectivity=8)[0] - 1)
    touches = int(brown_m[0, :].any()) + int(brown_m[-1, :].any()) + int(brown_m[:, 0].any()) + int(brown_m[:, -1].any())
    assert cc == 1, f"Expected 1 connected centered hero piece, got {cc}"
    assert touches == 0, f"Centered hero grew a sideways frame tether or absorbed stray edge shadows (touches={touches})"
    pad = int(res["pad_px"])
    # Hull and upper mast must remain intact!
    assert bool(brown_m[pad + 332, pad + 250]), "Centered hull body was dropped"
    assert bool(brown_m[pad + 150, pad + 250]), "Centered mast was dropped"
    print("[PASS] Explicit centered_foam_hero ignored stray edge shadows and stayed bridge-free (touches=0, cc=1)")


def test_non_glow_hairline_slits_sealed_while_glowing_windows_preserved() -> None:
    """Verify <=1.2 mm non-glow slits & <2.5 mm^2 non-glow pinholes seal cleanly without touching z=0 glowing windows or occluded chimneys."""
    ppm = 5.0
    H, W = 600, 480  # 96x120 mm interior (106x130 mm framed)
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:170, :] = (27, 42, 74)        # z=1 Midnight Navy sky (#1B2A4A)
    img[170:320, :] = (108, 142, 173)  # z=2 Dusty Blue mountain (#6C8EAD)
    img[320:460, :] = (27, 67, 44)     # z=3 Forest Pine valley (#1B432C)
    img[460:, :] = (255, 255, 255)     # z=5 Pure White foreground snow (#FFFFFF)

    # A-frame Warm Caramel cabin gable (z=4) centered at x=120..310, y=310..480
    gable = np.array([[215, 310], [310, 480], [120, 480]], dtype=np.int32)
    cv2.fillPoly(img, [gable], (167, 116, 71))
    # Pure White snow roof slope (z=5) sweeping down the right side of the cabin (x=215..365, y=300..480)
    roof = np.array([[215, 300], [295, 330], [365, 480], [310, 480]], dtype=np.int32)
    cv2.fillPoly(img, [roof], (255, 255, 255))
    # Solid Warm Caramel chimney (z=4, 24x44 px = 42.2 mm^2) rising out of the right snow roof!
    img[292:336, 268:292] = (167, 116, 71)
    # Two legitimate backed-through z=0 Buttercream glowing windows inside the cabin gable (each 25x35 px = 35 mm^2)
    img[410:445, 165:190] = (247, 228, 156)
    img[410:445, 240:265] = (247, 228, 156)

    # Plant stray non-glow hairline slit (4x30 px = 0.8mm wide, 4.8 mm^2, Forest Pine) in the Pure White snow (z=5)
    img[515:519, 360:390] = (27, 67, 44)
    # Plant stray non-glow hairline slit (4x28 px = 0.8mm wide, Navy) and micro-pinhole (6x6 px = 1.44 mm^2) in Dusty Blue mountain (z=2)
    img[230:234, 80:108] = (27, 42, 74)
    img[260:266, 140:146] = (27, 42, 74)

    plan = {
        "focal_subjects": ["snow-dusted A-frame cabin with chimney and glowing windows"],
        "z_planes": [
            {"z_idx": 0, "role": "glowing_windows", "swatch_name": "Buttercream", "swatch_hex": "#F7E49C", "anchor_mode": "base_full", "allow_multipiece": False},
            {"z_idx": 1, "role": "night_sky", "swatch_name": "Midnight Navy", "swatch_hex": "#1B2A4A", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 2, "role": "alpine_peaks", "swatch_name": "Dusty Blue", "swatch_hex": "#6C8EAD", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 3, "role": "pine_forest", "swatch_name": "Forest Pine", "swatch_hex": "#1B432C", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 4, "role": "hero_aframe_cabin", "swatch_name": "Warm Caramel", "swatch_hex": "#A77447", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 5, "role": "snow_roof_and_drifts", "swatch_name": "Pure White", "swatch_hex": "#FFFFFF", "anchor_mode": "frame_anchored", "allow_multipiece": False},
        ],
    }

    res = realize_semantic_layers(
        img,
        plan,
        w_mm=106.0,
        h_mm=130.0,
        ppm=ppm,
        mode="shadowbox_framed",
        allow_multipiece_applique=True,
        enable_pen_accents=False,
    )
    pad = int(res["pad_px"])
    m_mtn = res["masks"][res["colors"].index("#6C8EAD")] > 0
    m_cabin = res["masks"][res["colors"].index("#A77447")] > 0
    m_snow = res["masks"][res["colors"].index("#FFFFFF")] > 0

    # 1. Stray non-glow hairline slit in snow & hairline slit + pinhole in mountain MUST be sealed cleanly!
    assert bool(np.all(m_snow[pad + 515:pad + 519, pad + 360:pad + 390])), "Hairline slit in snow sheet was NOT sealed!"
    assert bool(np.all(m_mtn[pad + 230:pad + 234, pad + 80:pad + 108])), "Hairline slit in mountain sheet was NOT sealed!"
    assert bool(np.all(m_mtn[pad + 260:pad + 266, pad + 140:pad + 146])), "Non-glow pinhole in mountain sheet was NOT sealed!"

    # 2. Both legitimate backed-through z=0 glowing windows MUST remain 100% open down to L00!
    for win_x in (177, 252):
        for li in range(1, len(res["masks"])):
            assert not bool(res["masks"][li][pad + 427, pad + win_x]), (
                f"Legitimate glowing window at x={win_x} was wrongly sealed on L{li:02d}!"
            )

    # 3. Solid Warm Caramel chimney (42.2 mm^2) MUST stay preserved via hidden occluded corridor behind snow roof!
    assert bool(m_cabin[pad + 310, pad + 280]), "Cabin chimney was dropped instead of bridging behind the snow roof!"
    assert int(cv2.connectedComponents(m_cabin.astype(np.uint8), connectivity=8)[0] - 1) == 1
    print("[PASS] Non-glow hairline slits & pinholes sealed, z=0 glowing windows preserved, & occluded chimney retained")


def test_online_vlm_unavailable_fails_after_fallback_retry_and_offline_stays_pass() -> None:
    """Verify online vlm_unavailable retries across fallback vision models and returns FAIL (not vacuous 4/4 PASS), while offline keyless stays PASS."""
    H, W = 200, 160
    m0 = np.ones((H, W), dtype=bool)
    m1 = np.ones((H, W), dtype=bool)
    m2 = np.zeros((H, W), dtype=bool); m2[45:, :] = True
    m3 = np.zeros((H, W), dtype=bool); m3[95:, :] = True
    m4 = np.zeros((H, W), dtype=bool); m4[110:, 40:120] = True
    masks = [m0, m1, m2, m3, m4]
    cabin_m = np.zeros((H, W), dtype=bool); cabin_m[110:185, 40:120] = True
    ref_depth = np.broadcast_to(np.linspace(0.15, 0.92, H, dtype=np.float32)[:, None], (H, W)).copy()
    peeler_ref = {
        "reference_depth_map": ref_depth,
        "focal_heroes": [{"name": "wooden_cabin", "target_z_idx": 4, "bbox_px": [110, 40, 185, 120], "mask": cabin_m}],
    }
    plan = {"focal_subjects": ["wooden cabin"]}

    seen_models_503: list[str] = []

    def _mock_503(req: httpx.Request) -> httpx.Response:
        seen_models_503.append(str(req.url))
        return httpx.Response(503, json={"error": {"message": "Service temporarily unavailable"}})

    seen_models_fallback: list[str] = []

    def _mock_fallback_helium(req: httpx.Request) -> httpx.Response:
        url_s = str(req.url)
        seen_models_fallback.append(url_s)
        if "gemini-4-helium" in url_s:
            body = json.loads(req.content.decode("utf-8"))
            txt = "".join(p.get("text", "") for c in body.get("contents", []) for p in c.get("parts", []))
            if "silhouette_craftsmanship" in txt:
                return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps({
                    "axes": {
                        "silhouette_craftsmanship": 8.7,
                        "composition_and_framing": 8.6,
                        "color_harmony_and_figure_ground": 8.8,
                        "communicative_cardstock_fidelity": 8.6,
                        "gallery_appeal": 8.7,
                    },
                    "fatal_aesthetic_flaw": False,
                    "strengths": ["Crisp layered cabin silhouette."],
                    "art_direction_fixes": [],
                    "verdict_summary": "Museum-quality cabin shadowbox.",
                })}]}}]})
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps({
                "observed_scene": "A crisp layered wooden cabin framed against layered hills.",
                "observed_objects": ["wooden cabin", "layered hills"],
                "crop_observations": [],
                "has_recessed_hole_subject": False,
                "has_shredded_or_floating_subject": False,
                "has_depth_inversion": False,
                "visual_craft_score": 8.5,
                "defect_notes": [],
            })}]}}]})
        return httpx.Response(503, json={"error": {"message": "Model overloaded"}})

    with tempfile.TemporaryDirectory() as td:
        prv_p = Path(td) / "preview_25d.png"
        Image.fromarray(np.full((H, W, 3), 128, dtype=np.uint8)).save(prv_p)

        # 1. Online HTTP 503 -> retries across gemini-4-carbon & gemini-4-helium, then FAILS Gates 3 & 4 (NEVER vacuous 4/4 PASS!)
        audit_503 = quality_gate.audit_perceptual_fidelity(
            masks,
            prv_p,
            peeler_result=peeler_ref,
            adaptation_plan=plan,
            prompt="cozy wooden cabin in mountains",
            api_key="test-key-1234",
            transport=httpx.MockTransport(_mock_503),
        )
        assert audit_503["checks"]["1_depth_order_consistency"] is True
        assert audit_503["checks"]["2_focal_hero_integrity"] is True
        assert audit_503["checks"]["3_blind_eye_recognition"] is False, (
            f"Online vlm_unavailable returned vacuous PASS: {audit_503}"
        )
        assert audit_503["checks"]["4_aesthetic_judge"] is False, (
            f"Online Aesthetic Judge vlm_unavailable returned vacuous PASS: {audit_503}"
        )
        assert audit_503["overall"] == "FAIL" and audit_503["score"] == "2/4"
        assert audit_503["re_stage_recommended"] is True
        assert audit_503["metrics"]["blind_eye"]["mode"] == "vlm_unavailable"
        assert audit_503["metrics"]["blind_eye"].get("retry_attempted") is True
        assert audit_503["metrics"]["aesthetic_judge"]["mode"] == "vlm_unavailable"
        assert any("gemini-4-carbon" in u for u in seen_models_503), f"Did not retry gemini-4-carbon: {seen_models_503}"
        assert any("gemini-4-helium" in u for u in seen_models_503), f"Did not retry gemini-4-helium: {seen_models_503}"

        # 2. Online transient failure on neon + carbon recovers cleanly on gemini-4-helium fallback for BOTH Gate 3 & Gate 4
        audit_rec = quality_gate.audit_perceptual_fidelity(
            masks,
            prv_p,
            peeler_result=peeler_ref,
            adaptation_plan=plan,
            prompt="cozy wooden cabin in mountains",
            api_key="test-key-1234",
            transport=httpx.MockTransport(_mock_fallback_helium),
        )
        assert audit_rec["overall"] == "PASS" and audit_rec["score"] == "4/4", f"Fallback failed: {audit_rec}"
        assert audit_rec["metrics"]["blind_eye"]["mode"] == "live_zero_prior"
        assert audit_rec["metrics"]["blind_eye"]["model_used"] == "gemini-4-helium"
        assert audit_rec["metrics"]["aesthetic_judge"]["mode"] == "live_aesthetic_judge"
        assert audit_rec["metrics"]["aesthetic_judge"]["model_used"] == "gemini-4-helium"

        # 3. Keyless offline mode (api_key=None, transport=None) remains offline_skipped 4/4 PASS
        audit_off = quality_gate.audit_perceptual_fidelity(
            masks,
            prv_p,
            peeler_result=peeler_ref,
            adaptation_plan=plan,
            prompt="cozy wooden cabin in mountains",
            api_key=None,
            transport=None,
        )
        assert audit_off["overall"] == "PASS" and audit_off["score"] == "4/4"
        assert audit_off["checks"]["3_blind_eye_recognition"] is True
        assert audit_off["checks"]["4_aesthetic_judge"] is True
        assert audit_off["metrics"]["blind_eye"]["mode"] == "offline_skipped"
        assert audit_off["metrics"]["aesthetic_judge"]["mode"] == "offline_skipped"
        assert audit_off["re_stage_recommended"] is False

    print(
        f"[PASS] Online vlm_unavailable fails cleanly ({audit_503['score']}) after fallback retry "
        f"(neon->carbon->helium), fallback recovers to {audit_rec['score']}, offline stays offline_skipped 4/4 PASS"
    )


def test_orchestrator_rank_and_final_status_honor_live_blind_eye() -> None:
    """Verify Orchestrator ranks live Blind-Eye + Aesthetic Judge strictly above vlm_unavailable and requires BOTH >= 8.0 for online PASS."""
    from engine.orchestrator import _candidate_rank, _resolve_final_status

    qa_pass = {"overall": "PASS", "checks": {f"c{i}": True for i in range(10)}}
    qa_fail = {"overall": "FAIL", "checks": {**{f"c{i}": True for i in range(9)}, "c9": False}}
    wasm_pass = {"pass": True}
    foam_ok = {"parallax_ok": True}
    stack_ok = {"peel_ok": True}

    live_pass = {
        "overall": "PASS",
        "checks": {
            "1_depth_order_consistency": True,
            "2_focal_hero_integrity": True,
            "3_blind_eye_recognition": True,
            "4_aesthetic_judge": True,
        },
        "metrics": {
            "blind_eye": {"mode": "live_zero_prior", "visual_craft_score": 8.6},
            "aesthetic_judge": {"mode": "live_aesthetic_judge", "aesthetic_score": 8.7, "passed": True},
        },
    }
    live_aes_fail = {
        "overall": "FAIL",
        "checks": {
            "1_depth_order_consistency": True,
            "2_focal_hero_integrity": True,
            "3_blind_eye_recognition": True,
            "4_aesthetic_judge": False,
        },
        "metrics": {
            "blind_eye": {"mode": "live_zero_prior", "visual_craft_score": 8.6},
            "aesthetic_judge": {"mode": "live_aesthetic_judge", "aesthetic_score": 7.2, "passed": False},
        },
    }
    live_fail = {
        "overall": "FAIL",
        "checks": {
            "1_depth_order_consistency": True,
            "2_focal_hero_integrity": True,
            "3_blind_eye_recognition": False,
            "4_aesthetic_judge": False,
        },
        "metrics": {
            "blind_eye": {"mode": "live_zero_prior", "visual_craft_score": 7.4},
            "aesthetic_judge": {"mode": "live_aesthetic_judge", "aesthetic_score": 7.4, "passed": False},
        },
    }
    unavail_fail = {
        "overall": "FAIL",
        "checks": {
            "1_depth_order_consistency": True,
            "2_focal_hero_integrity": True,
            "3_blind_eye_recognition": False,
            "4_aesthetic_judge": False,
        },
        "metrics": {
            "blind_eye": {"mode": "vlm_unavailable", "visual_craft_score": None},
            "aesthetic_judge": {"mode": "vlm_unavailable", "aesthetic_score": None, "passed": False},
        },
    }
    offline_pass = {
        "overall": "PASS",
        "checks": {
            "1_depth_order_consistency": True,
            "2_focal_hero_integrity": True,
            "3_blind_eye_recognition": True,
            "4_aesthetic_judge": True,
        },
        "metrics": {
            "blind_eye": {"mode": "offline_skipped", "visual_craft_score": None},
            "aesthetic_judge": {"mode": "offline_skipped", "aesthetic_score": None, "passed": True},
        },
    }

    r_live_pass = _candidate_rank(qa_pass, wasm_pass, foam_ok, stack_ok, 8.6, live_pass)
    r_live_fail = _candidate_rank(qa_pass, wasm_pass, foam_ok, stack_ok, 7.4, live_fail)
    r_unavail = _candidate_rank(qa_pass, wasm_pass, foam_ok, stack_ok, 8.5, unavail_fail)
    assert r_live_pass > r_unavail, f"Live PASS did not outrank vlm_unavailable: {r_live_pass} vs {r_unavail}"
    assert r_live_fail > r_unavail, f"Live visual judges did not outrank vlm_unavailable at equal QA: {r_live_fail} vs {r_unavail}"

    # Live Blind-Eye >= 8.0 AND live Aesthetic >= 8.0 + QA/WASM/Perceptual 4/4 PASS -> final_status == "PASS"
    assert _resolve_final_status(qa_pass, wasm_pass, live_pass, last_critic_passed=False, has_llm=True) == "PASS"
    # Live Aesthetic FAIL MUST yield NEEDS_REVIEW even if Blind-Eye >= 8.0 and Spirit Critic passed
    assert _resolve_final_status(qa_pass, wasm_pass, live_aes_fail, last_critic_passed=True, has_llm=True) == "NEEDS_REVIEW"
    # vlm_unavailable MUST NOT pass final_status even if Spirit Critic passed
    assert _resolve_final_status(qa_pass, wasm_pass, unavail_fail, last_critic_passed=True, has_llm=True) == "NEEDS_REVIEW"
    # Keyless offline mode stays PASS
    assert _resolve_final_status(qa_pass, wasm_pass, offline_pass, last_critic_passed=False, has_llm=False) == "PASS"
    # Physical QA failure stays FAIL
    assert _resolve_final_status(qa_fail, wasm_pass, live_pass, last_critic_passed=True, has_llm=True) == "FAIL"
    print("[PASS] Orchestrator ranks live Blind-Eye+Aesthetic strictly above vlm_unavailable & requires BOTH >= 8.0 for online PASS")


def test_adapted_rgb_insufficient_layer_budget_raises_runtime_error_not_value_error() -> None:
    """Verify adapted_rgb tight-budget Check 9 failure raises recoverable RuntimeError while raw upload still raises ValueError."""
    from concepts import assembly_guide, cricut_exporter

    # 1. Direct assert_certified_or_raise contract check
    qa_adapted_direct = {
        "overall": "FAIL",
        "score": "9/10",
        "checks": {**{f"c{i}": True for i in range(9)}, "9_palette_swatches": False},
        "metrics": {"insufficient_layer_budget": True, "check9_reference": "adapted_rgb"},
    }
    try:
        quality_gate.assert_certified_or_raise(qa_adapted_direct)
        raise AssertionError("Expected RuntimeError for adapted_rgb insufficient_layer_budget")
    except ValueError as exc:
        raise AssertionError(f"adapted_rgb raised unrecoverable ValueError instead of RuntimeError: {exc}") from exc
    except RuntimeError as exc:
        assert "QA certification failed" in str(exc)

    qa_raw_direct = {
        "overall": "FAIL",
        "score": "9/10",
        "checks": {**{f"c{i}": True for i in range(9)}, "9_palette_swatches": False},
        "metrics": {"insufficient_layer_budget": True, "check9_reference": "source_rgb"},
    }
    try:
        quality_gate.assert_certified_or_raise(qa_raw_direct)
        raise AssertionError("Expected ValueError for raw upload insufficient_layer_budget")
    except ValueError as exc:
        assert "more distinct colors" in str(exc)

    # 2. End-to-end quality_gate.certify -> assert_certified_or_raise with a real compiled tight-budget SVG
    ppm = 5.0
    H, W = 300, 300  # 60 x 60 mm
    m0 = np.ones((H, W), dtype=bool)
    m1 = np.zeros((H, W), dtype=bool); m1[100:, :] = True
    m2 = np.zeros((H, W), dtype=bool); m2[200:, :] = True
    masks = [m0, m1, m2]
    colors = ["#F6F1E3", "#28374E", "#7A5B4B"]
    bondings = ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE"]

    # Bold 6-block high-chroma image whose vivid hues exceed a 3-layer tight budget (Check 9 gamut fails cleanly!)
    rainbow = np.zeros((H, W, 3), dtype=np.uint8)
    rainbow[:150, :100] = (230, 30, 30)     # Vivid Red
    rainbow[:150, 100:200] = (30, 195, 60)  # Vivid Green
    rainbow[:150, 200:] = (245, 220, 30)    # Vivid Yellow
    rainbow[150:, :100] = (40, 80, 235)     # Vivid Blue
    rainbow[150:, 100:200] = (210, 40, 210) # Vivid Magenta
    rainbow[150:, 200:] = (30, 205, 215)    # Vivid Cyan

    with tempfile.TemporaryDirectory() as td:
        pdir = Path(td)
        placements, eff_bond, _, cols_72, lnames = assembly_guide.plan_foam(
            masks, colors, bondings, ppm, has_frame=False,
        )
        comp = cricut_exporter.compile_svg(
            masks, cols_72, lnames, eff_bond, [], ppm, 60.0, 60.0,
            pdir / "_raw.svg", pdir / "cricut_joy_xtra.svg",
        )
        svg_p = Path(comp["svg_path"])
        mock_wasm = {
            "id": "tight_budget_test",
            "layers": 3,
            "mats": 3,
            "pen": 0,
            "scale_err_mm": 0.0,
            "svg_kb": round(svg_p.stat().st_size / 1024.0, 1),
            "pass": True,
        }

        cert_adapted = quality_gate.certify(
            svg_p, placements, 1, 60.0, 60.0, 3, 0,
            wasm_row=mock_wasm, masks=masks, ppm=ppm, colors=cols_72,
            source_rgb=rainbow, adapted_rgb=rainbow, mode="diecut_cake_topper", max_layers=6,
        )
        assert cert_adapted["qa"]["checks"]["9_palette_swatches"] is False
        assert cert_adapted["qa"]["metrics"]["check9_reference"] == "adapted_rgb"
        assert cert_adapted["qa"]["metrics"]["insufficient_layer_budget"] is False
        try:
            quality_gate.assert_certified_or_raise(cert_adapted["qa"])
            raise AssertionError("Expected RuntimeError on adapted_rgb Check 9 fail")
        except ValueError as exc:
            raise AssertionError(f"certify(adapted_rgb=...) raised ValueError instead of RuntimeError: {exc}") from exc
        except RuntimeError as exc:
            assert "QA certification failed" in str(exc)

        cert_raw = quality_gate.certify(
            svg_p, placements, 1, 60.0, 60.0, 3, 0,
            wasm_row=mock_wasm, masks=masks, ppm=ppm, colors=cols_72,
            source_rgb=rainbow, adapted_rgb=None, mode="diecut_cake_topper", max_layers=6,
        )
        assert cert_raw["qa"]["checks"]["9_palette_swatches"] is False
        assert cert_raw["qa"]["metrics"]["check9_reference"] == "source_rgb"
        assert cert_raw["qa"]["metrics"]["insufficient_layer_budget"] is True
        try:
            quality_gate.assert_certified_or_raise(cert_raw["qa"])
            raise AssertionError("Expected ValueError on raw upload insufficient_layer_budget")
        except ValueError as exc:
            assert "more distinct colors" in str(exc)

    print("[PASS] adapted_rgb tight-budget fails with recoverable RuntimeError; raw upload preserves ValueError")


def test_gate4_aesthetic_judge_thresholds_axis_veto_and_led_mode() -> None:
    """Verify Gate 4 Aesthetic Judge fails on <8.0 or single-axis <6.0 even if Gates 1-3 pass, passes on >=8.0 -> 4/4, and runs in LED mode."""
    H, W = 200, 160
    m0 = np.ones((H, W), dtype=bool)
    m1 = np.ones((H, W), dtype=bool)
    m2 = np.zeros((H, W), dtype=bool); m2[45:, :] = True
    m3 = np.zeros((H, W), dtype=bool); m3[95:, :] = True
    m4 = np.zeros((H, W), dtype=bool); m4[110:, 40:120] = True
    masks = [m0, m1, m2, m3, m4]
    cabin_m = np.zeros((H, W), dtype=bool); cabin_m[110:185, 40:120] = True
    ref_depth = np.broadcast_to(np.linspace(0.15, 0.92, H, dtype=np.float32)[:, None], (H, W)).copy()
    peeler_ref = {
        "reference_depth_map": ref_depth,
        "focal_heroes": [{"name": "wooden_cabin", "target_z_idx": 4, "bbox_px": [110, 40, 185, 120], "mask": cabin_m}],
    }
    plan = {"focal_subjects": ["wooden cabin"]}

    def _make_dual_transport(aes_axes: dict[str, float], seen_aes_reqs: list[dict[str, object]]) -> httpx.MockTransport:
        def _handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            parts = [p for c in body.get("contents", []) for p in c.get("parts", [])]
            txt = "".join(p.get("text", "") for p in parts)
            if "silhouette_craftsmanship" in txt:
                n_imgs = sum(1 for p in parts if isinstance(p, dict) and "inlineData" in p)
                seen_aes_reqs.append({"txt": txt, "n_imgs": n_imgs})
                return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps({
                    "axes": aes_axes,
                    "fatal_aesthetic_flaw": False,
                    "strengths": ["Crisp shadow spacing"],
                    "art_direction_fixes": ["Refine silhouette contours and remove chunky struts."],
                    "verdict_summary": "Evaluated cardstock piece.",
                })}]}}]})
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps({
                "observed_scene": "A crisp wooden cabin in snowy hills.",
                "observed_objects": ["wooden cabin", "snowy hills"],
                "crop_observations": [],
                "has_recessed_hole_subject": False,
                "has_shredded_or_floating_subject": False,
                "has_depth_inversion": False,
                "visual_craft_score": 8.5,
                "defect_notes": [],
            })}]}}]})
        return httpx.MockTransport(_handler)

    with tempfile.TemporaryDirectory() as td:
        prv_p = Path(td) / "preview_25d.png"
        cs_p = Path(td) / "layer_contact_sheet.png"
        viz_p = Path(td) / "depth_map_viz.png"
        Image.fromarray(np.full((H, W, 3), 128, dtype=np.uint8)).save(prv_p)
        Image.fromarray(np.full((H, W, 3), 210, dtype=np.uint8)).save(cs_p)

        # (1) Weighted score < 8.0 fails Gate 4 even though Gates 1-3 pass
        seen_low: list[dict[str, object]] = []
        a_low = quality_gate.audit_perceptual_fidelity(
            masks, prv_p, peeler_result=peeler_ref, adaptation_plan=plan,
            prompt="wooden cabin", api_key="test-key-1234",
            transport=_make_dual_transport({
                "silhouette_craftsmanship": 7.5,
                "composition_and_framing": 7.5,
                "color_harmony_and_figure_ground": 7.5,
                "communicative_cardstock_fidelity": 7.5,
                "gallery_appeal": 7.5,
            }, seen_low),
            depth_viz_out_path=viz_p,
        )
        assert a_low["checks"]["1_depth_order_consistency"] is True
        assert a_low["checks"]["2_focal_hero_integrity"] is True
        assert a_low["checks"]["3_blind_eye_recognition"] is True
        assert a_low["checks"]["4_aesthetic_judge"] is False
        assert a_low["score"] == "3/4" and a_low["overall"] == "FAIL"
        assert a_low["re_stage_recommended"] is True
        assert any("Aesthetic Judge score" in d for d in a_low["defects"])
        assert len(seen_low) == 1 and seen_low[0]["n_imgs"] == 2, "Expected preview + contact sheet passed to Aesthetic Judge"
        assert viz_p.is_file() and viz_p.stat().st_size > 1000

        # (2) Weighted score >= 8.0 (8.24) BUT single-axis < 6.0 (5.5) STILL fails Gate 4!
        seen_veto: list[dict[str, object]] = []
        a_veto = quality_gate.audit_perceptual_fidelity(
            masks, prv_p, peeler_result=peeler_ref, adaptation_plan=plan,
            prompt="wooden cabin", api_key="test-key-1234",
            transport=_make_dual_transport({
                "silhouette_craftsmanship": 5.5,
                "composition_and_framing": 9.2,
                "color_harmony_and_figure_ground": 9.2,
                "communicative_cardstock_fidelity": 9.2,
                "gallery_appeal": 9.2,
            }, seen_veto),
        )
        assert a_veto["metrics"]["aesthetic_judge"]["aesthetic_score"] >= 8.0
        assert a_veto["metrics"]["aesthetic_judge"]["min_axis_score"] == 5.5
        assert a_veto["checks"]["4_aesthetic_judge"] is False
        assert a_veto["score"] == "3/4" and a_veto["overall"] == "FAIL"
        assert a_veto["re_stage_recommended"] is True

        # (3) Weighted score >= 8.0 with all axes >= 6.0 -> 4/4 PASS
        seen_ok: list[dict[str, object]] = []
        a_ok = quality_gate.audit_perceptual_fidelity(
            masks, prv_p, peeler_result=peeler_ref, adaptation_plan=plan,
            prompt="wooden cabin", api_key="test-key-1234",
            transport=_make_dual_transport({
                "silhouette_craftsmanship": 8.6,
                "composition_and_framing": 8.5,
                "color_harmony_and_figure_ground": 8.8,
                "communicative_cardstock_fidelity": 8.4,
                "gallery_appeal": 8.7,
            }, seen_ok),
            depth_viz_out_path=viz_p,
        )
        assert a_ok["overall"] == "PASS" and a_ok["score"] == "4/4"
        assert a_ok["checks"]["4_aesthetic_judge"] is True
        assert a_ok["re_stage_recommended"] is False

        # (4) LED Lightbox mode runs Gate 4 concurrently with LED calibration rubric
        seen_led: list[dict[str, object]] = []
        a_led = quality_gate.audit_perceptual_fidelity(
            masks, prv_p, adaptation_plan=plan,
            prompt="wooden cabin", api_key="test-key-1234",
            transport=_make_dual_transport({
                "silhouette_craftsmanship": 8.8,
                "composition_and_framing": 8.6,
                "color_harmony_and_figure_ground": 8.7,
                "communicative_cardstock_fidelity": 8.5,
                "gallery_appeal": 8.6,
            }, seen_led),
            depth_viz_out_path=viz_p,
            is_led=True,
        )
        assert a_led["overall"] == "PASS" and a_led["score"] == "4/4"
        assert len(seen_led) == 1 and "LED LIGHTBOX" in str(seen_led[0]["txt"])

    print("[PASS] Gate 4 Aesthetic Judge enforces <8.0 & single-axis <6.0 cutoffs, passes >=8.0 (4/4), and calibrates LED mode")


def test_orchestrator_heavily_weights_aesthetic_judge_and_preserves_live_fail() -> None:
    """Verify 65%/35% Aesthetic+Blind-Eye weighting outranks minor advisories and offline audits preserve live Aesthetic FAIL."""
    from engine.orchestrator import _candidate_rank, _combined_visual_score, _run_perceptual_audit

    qa_pass = {"overall": "PASS", "checks": {f"c{i}": True for i in range(10)}}
    wasm_pass = {"pass": True}

    gorgeous_pa = {
        "overall": "PASS",
        "score": "4/4",
        "checks": {
            "1_depth_order_consistency": True,
            "2_focal_hero_integrity": True,
            "3_blind_eye_recognition": True,
            "4_aesthetic_judge": True,
        },
        "metrics": {
            "blind_eye": {"mode": "live_zero_prior", "visual_craft_score": 8.2},
            "aesthetic_judge": {"mode": "live_aesthetic_judge", "aesthetic_score": 8.6, "passed": True},
        },
    }
    ugly_pa = {
        "overall": "FAIL",
        "score": "2/4",
        "checks": {
            "1_depth_order_consistency": True,
            "2_focal_hero_integrity": True,
            "3_blind_eye_recognition": False,
            "4_aesthetic_judge": False,
        },
        "metrics": {
            "blind_eye": {"mode": "live_zero_prior", "visual_craft_score": 6.0},
            "aesthetic_judge": {"mode": "live_aesthetic_judge", "aesthetic_score": 5.4, "passed": False},
        },
    }
    assert _combined_visual_score(gorgeous_pa) == 8.46, f"Expected 8.46, got {_combined_visual_score(gorgeous_pa)}"
    assert _combined_visual_score(ugly_pa) == 5.61, f"Expected 5.61, got {_combined_visual_score(ugly_pa)}"
    assert _combined_visual_score({"metrics": {"blind_eye": {"mode": "vlm_unavailable"}, "aesthetic_judge": {"mode": "vlm_unavailable"}}}) == 0.0
    assert _combined_visual_score({"metrics": {"blind_eye": {"mode": "offline_skipped"}, "aesthetic_judge": {"mode": "offline_skipped"}}}) == 7.5

    # Even with parallax_ok=False, peel_ok=False, low critic=6.8, gorgeous 8.6/8.2 MUST strictly beat ugly 5.4/6.0 with all advisories passing!
    r_gorgeous = _candidate_rank(qa_pass, wasm_pass, {"parallax_ok": False}, {"peel_ok": False}, 6.8, gorgeous_pa)
    r_ugly = _candidate_rank(qa_pass, wasm_pass, {"parallax_ok": True}, {"peel_ok": True}, 9.5, ugly_pa)
    assert r_gorgeous > r_ugly, f"Gorgeous candidate lost to ugly candidate: {r_gorgeous} vs {r_ugly}"

    # Also test equal perc_ok=0: high Aesthetic (8.6) + slightly lower Blind-Eye (7.8) -> 8.32 beats low Aesthetic (5.4) + high Blind-Eye (8.2) -> 6.38
    gorgeous_fail_g3 = {
        "overall": "FAIL",
        "checks": {"1_depth_order_consistency": True, "2_focal_hero_integrity": True, "3_blind_eye_recognition": False, "4_aesthetic_judge": True},
        "metrics": {
            "blind_eye": {"mode": "live_zero_prior", "visual_craft_score": 7.8},
            "aesthetic_judge": {"mode": "live_aesthetic_judge", "aesthetic_score": 8.6, "passed": True},
        },
    }
    ugly_fail_g4 = {
        "overall": "FAIL",
        "checks": {"1_depth_order_consistency": True, "2_focal_hero_integrity": True, "3_blind_eye_recognition": True, "4_aesthetic_judge": False},
        "metrics": {
            "blind_eye": {"mode": "live_zero_prior", "visual_craft_score": 8.2},
            "aesthetic_judge": {"mode": "live_aesthetic_judge", "aesthetic_score": 5.4, "passed": False},
        },
    }
    assert _combined_visual_score(gorgeous_fail_g3) == 8.32
    assert _combined_visual_score(ugly_fail_g4) == 6.38
    r_gf3 = _candidate_rank(qa_pass, wasm_pass, {"parallax_ok": False}, {"peel_ok": False}, 6.5, gorgeous_fail_g3)
    r_uf4 = _candidate_rank(qa_pass, wasm_pass, {"parallax_ok": True}, {"peel_ok": True}, 9.5, ugly_fail_g4)
    assert r_gf3 > r_uf4, f"65%-weighted Aesthetic winner lost to ugly candidate with extra advisories: {r_gf3} vs {r_uf4}"

    # Verify _run_perceptual_audit(use_vlm=False) preserves a prior live Aesthetic FAIL instead of falsely upgrading to 4/4 PASS!
    H, W = 120, 120
    m0 = np.ones((H, W), dtype=bool)
    m1 = np.ones((H, W), dtype=bool)
    m2 = np.zeros((H, W), dtype=bool); m2[50:, :] = True
    with tempfile.TemporaryDirectory() as td:
        ctx = {
            "spec": CraftSpec(prompt="sunset sailboat", mode="shadowbox_framed"),
            "project_dir": td,
            "masks": [m0, m1, m2],
            "pad_px": 0,
            "pinned_tail": 0,
            "perceptual_audit": {
                "overall": "FAIL",
                "score": "3/4",
                "checks": {
                    "1_depth_order_consistency": True,
                    "2_focal_hero_integrity": True,
                    "3_blind_eye_recognition": True,
                    "4_aesthetic_judge": False,
                },
                "metrics": {
                    "blind_eye": {"mode": "live_zero_prior", "visual_craft_score": 8.4},
                    "aesthetic_judge": {
                        "mode": "live_aesthetic_judge",
                        "aesthetic_score": 5.4,
                        "passed": False,
                        "axes": {"silhouette_craftsmanship": 4.8},
                        "art_direction_fixes": ["Eliminate sausage-thickened mast."],
                    },
                },
                "defects": ["Aesthetic Judge score 5.4/10 < 8.0/10", "Aesthetic fix: Eliminate sausage-thickened mast."],
            },
        }
        preserved = _run_perceptual_audit(ctx, has_frame=False, use_vlm=False)
        assert preserved["checks"]["4_aesthetic_judge"] is False, f"Offline audit wiped live Aesthetic FAIL: {preserved}"
        assert preserved["overall"] == "FAIL" and preserved["score"] == "3/4"
        assert preserved["metrics"]["aesthetic_judge"].get("stale_after_mutation") is True
        assert any("Aesthetic" in d for d in preserved["defects"])

    guidance = quality_gate.format_aesthetic_restage_guidance(
        {
            "passed": False,
            "mode": "live_aesthetic_judge",
            "aesthetic_score": 5.4,
            "axes": {
                "silhouette_craftsmanship": 4.8,
                "composition_and_framing": 6.2,
                "color_harmony_and_figure_ground": 5.9,
                "communicative_cardstock_fidelity": 5.5,
                "gallery_appeal": 5.0,
            },
            "art_direction_fixes": ["Replace chunky mast with crisp slender silhouette."],
        }
    )
    assert "MASTER AESTHETIC JUDGE DIRECTIVE" in guidance and "chunky mast" in guidance
    print("[PASS] Orchestrator 65/35 Aesthetic weighting outranks minor advisories & offline audit preserves live Aesthetic FAIL")


def test_gate1_distant_landform_exemption_vs_foreground_hero_at_z2() -> None:
    """Verify Gate 1 exempts distant landforms (coastal_headlands_and_lighthouse) at z=2 while failing inverted foreground hero (ruby_throated_hummingbird) at z=2."""
    H, W = 200, 160
    m0 = np.ones((H, W), dtype=bool)
    m1 = np.ones((H, W), dtype=bool)
    m2 = np.zeros((H, W), dtype=bool); m2[55:, :] = True
    m3 = np.zeros((H, W), dtype=bool); m3[65:, :] = True
    # Carve a window in m3 around (y=75..115, x=40..120) so hero sits at z=2 behind surrounding z=3 collar (delta_z = -1.0!)
    m3[75:115, 40:120] = False
    m4 = np.zeros((H, W), dtype=bool); m4[140:, :] = True
    masks = [m0, m1, m2, m3, m4]

    z_vis = np.ones((H, W), dtype=np.int32)
    for k, mk in enumerate(masks):
        z_vis = np.where(mk, k, z_vis)
    ref_depth = (z_vis.astype(np.float32) / 4.0).copy()
    hero_m = np.zeros((H, W), dtype=bool)
    hero_m[75:115, 40:120] = True

    audit_headlands = quality_gate.audit_perceptual_fidelity(
        masks,
        None,
        peeler_result={
            "reference_depth_map": ref_depth,
            "focal_heroes": [{
                "name": "coastal_headlands_and_lighthouse",
                "target_z_idx": 2,
                "bbox_px": [75, 40, 115, 120],
                "mask": hero_m,
            }],
        },
        api_key=None,
    )
    assert audit_headlands["checks"]["1_depth_order_consistency"] is True, (
        f"Distant landform at z=2 should be exempted in Gate 1: {audit_headlands}"
    )
    assert audit_headlands["metrics"]["depth_order"]["inverted_heroes"] == 0

    audit_bird = quality_gate.audit_perceptual_fidelity(
        masks,
        None,
        peeler_result={
            "reference_depth_map": ref_depth,
            "focal_heroes": [{
                "name": "ruby_throated_hummingbird",
                "target_z_idx": 2,
                "bbox_px": [75, 40, 115, 120],
                "mask": hero_m,
            }],
        },
        api_key=None,
    )
    assert audit_bird["checks"]["1_depth_order_consistency"] is False, (
        f"Foreground hummingbird inverted at z=2 should FAIL Gate 1: {audit_bird}"
    )
    assert audit_bird["metrics"]["depth_order"]["inverted_heroes"] == 1
    print("[PASS] Gate 1 exempts distant coastal_headlands_and_lighthouse at z=2 while catching inverted ruby_throated_hummingbird at z=2")


def test_diecut_pure_white_mask_preserves_warm_ivory_foreground() -> None:
    """Verify die-cut pure-white mask masks #FFFFFF exterior while preserving #F6F1E3 Warm Ivory foreground pixels."""
    from vendor.py.semantic_plane_realizer import _detect_diecut_subject_mask

    H, W = 240, 240
    img = np.full((H, W, 3), 255, dtype=np.uint8)  # Pure White #FFFFFF exterior
    # Warm Ivory (#F6F1E3 = RGB 246, 241, 227) foreground silhouette touching the bottom border + center disc
    cv2.circle(img, (120, 120), 78, color=(246, 241, 227), thickness=-1)
    img[180:240, 95:145] = (246, 241, 227)  # Border-touching Warm Ivory base!
    # Slate Navy (#28374E) interior focal accent inside the Warm Ivory body
    cv2.circle(img, (120, 115), 40, color=(40, 55, 78), thickness=-1)

    fg = _detect_diecut_subject_mask(img)
    # Pure white exterior corners MUST be masked out
    assert not bool(fg[5, 5]) and not bool(fg[5, W - 6]) and not bool(fg[H - 6, 5]) and not bool(fg[H - 6, W - 6]), (
        "Pure-white #FFFFFF exterior corners were not masked out!"
    )
    # 100% of Warm Ivory #F6F1E3 foreground pixels (including border-touching base!) MUST be preserved!
    ivory_px = (img[:, :, 0] == 246) & (img[:, :, 1] == 241) & (img[:, :, 2] == 227)
    assert bool(np.all(fg[ivory_px])), (
        f"Warm Ivory #F6F1E3 foreground was eroded by pure-white mask: preserved={fg[ivory_px].mean():.3f}"
    )

    # End-to-end diecut_ornament realization preserves Warm Ivory base while carving #FFFFFF exterior
    plan = {
        "focal_subjects": ["ivory barn owl medallion"],
        "z_planes": [
            {"z_idx": 0, "role": "ivory_base", "swatch_name": "Warm Ivory", "swatch_hex": "#F6F1E3", "anchor_mode": "base_full", "allow_multipiece": False},
            {"z_idx": 1, "role": "navy_emblem", "swatch_name": "Slate Navy", "swatch_hex": "#28374E", "anchor_mode": "frame_anchored", "allow_multipiece": False},
        ],
    }
    res = realize_semantic_layers(
        img,
        plan,
        w_mm=80.0,
        h_mm=80.0,
        ppm=3.0,
        mode="diecut_ornament",
        allow_multipiece_applique=False,
    )
    base_m = res["masks"][0] > 0
    assert not bool(base_m[5, 5]), "Realized die-cut base kept #FFFFFF exterior corner!"
    assert bool(base_m[65, 120]) and bool(base_m[210, 120]), "Realized die-cut base lost Warm Ivory #F6F1E3 foreground!"
    print("[PASS] Die-cut pure-white mask preserves 100% of #F6F1E3 Warm Ivory foreground while masking #FFFFFF exterior")


def test_w11a_frame_shape_lock_and_zero_text_eyelet_directives() -> None:
    """W11-A: Verify forced frame_shape lock (arch/oval) and ironclad zero-text/eyelet prompt directives."""
    catalog, _ = _resolve_swatch_catalog("Custom_72_Swatch", None)
    raw_planes = [
        {"z_idx": 0, "role": "glow_sky", "swatch_hex": "#F9EBB2", "anchor_mode": "base_full", "allow_multipiece": False},
        {"z_idx": 1, "role": "mid_hills", "swatch_hex": "#227C88", "anchor_mode": "frame_anchored", "allow_multipiece": False},
        {"z_idx": 2, "role": "hero_fox", "swatch_hex": "#C85A32", "anchor_mode": "centered_foam_hero", "allow_multipiece": False},
        {"z_idx": 3, "role": "fg_pines", "swatch_hex": "#1B2A4A", "anchor_mode": "frame_anchored", "allow_multipiece": False},
    ]
    for locked_shape in ("arch", "oval"):
        raw_override = {
            "mood": "crisp storybook",
            "story_essence": "Fox in winter woods",
            "focal_subjects": ["fox"],
            "z_planes": raw_planes,
            "frame_recommendation": {"shape": "none", "style": "clean", "rationale": "LLM tried to clear frame"},
        }
        enforced = _validate_and_enforce_plan(
            raw_override,
            catalog=catalog,
            palette_locked=False,
            max_layers=4,
            mode="shadowbox_framed",
            adaptation_latitude="balanced",
            allow_multipiece_applique=False,
            iterative_notes="",
            engine_used="test",
            frame_shape=locked_shape,
            frame_border_mm=12.0,
        )
        assert enforced["frame_recommendation"]["shape"] == locked_shape, (
            f"Locked frame_shape={locked_shape!r} was overridden: {enforced['frame_recommendation']}"
        )
        assert enforced["active_frame_shape"] == locked_shape
        assert enforced["frame_border_mm"] == 12.0
        dir_p = _build_director_prompt(
            "winter fox", mode="shadowbox_framed", w_mm=127.0, h_mm=177.8, max_layers=4,
            catalog=catalog, palette_locked=False, adaptation_latitude="balanced",
            allow_multipiece_applique=False, iterative_notes="",
            frame_shape=locked_shape, frame_border_mm=12.0,
        )
        assert f"LOCKED frame_shape='{locked_shape}'" in dir_p
        reill_p = _build_reillustrator_prompt(
            enforced, "", mode="shadowbox_framed", w_mm=127.0, h_mm=177.8,
            frame_shape=locked_shape, frame_border_mm=12.0,
        )
        assert f"frame_shape={locked_shape.upper()}" in reill_p
        assert "ZERO PAINTED HANGING EYELET" not in dir_p
        assert "ZERO PAINTED HANGING EYELET" not in reill_p

    # Zero-text + zero-eyelet directives when custom_text and include_hanging_eyelet are set
    orn_plan = _validate_and_enforce_plan(
        {"mood": "retro coastal", "story_essence": "Camper van", "focal_subjects": ["camper van"], "z_planes": raw_planes},
        catalog=catalog,
        palette_locked=False,
        max_layers=4,
        mode="diecut_ornament",
        adaptation_latitude="balanced",
        allow_multipiece_applique=False,
        iterative_notes="",
        engine_used="test",
        custom_text="ROAD TRIP",
        include_hanging_eyelet=True,
    )
    assert orn_plan["has_custom_text"] is True and orn_plan["include_hanging_eyelet"] is True
    dir_orn = _build_director_prompt(
        "retro camper van", mode="diecut_ornament", w_mm=101.6, h_mm=101.6, max_layers=4,
        catalog=catalog, palette_locked=False, adaptation_latitude="balanced",
        allow_multipiece_applique=False, iterative_notes="",
        custom_text="ROAD TRIP", include_hanging_eyelet=True,
    )
    reill_orn = _build_reillustrator_prompt(
        orn_plan, "", mode="diecut_ornament", w_mm=101.6, h_mm=101.6,
        custom_text="ROAD TRIP", include_hanging_eyelet=True,
    )
    for txt_p in (dir_orn, reill_orn):
        assert "ZERO EMBEDDED TEXT" in txt_p, f"Missing zero-text directive: {txt_p[:240]}"
        assert "ZERO PAINTED HANGING EYELET" in txt_p, f"Missing zero-eyelet directive: {txt_p[:240]}"
    assert "ZERO painted hanging holes" in reill_orn
    print("[PASS] W11-A forced frame_shape lock (arch/oval) & zero-text/eyelet prompt directives verified")


def test_w11b_hero_aware_cc_cumulative_backing_and_applique_cap() -> None:
    """W11-B: Verify hero-aware CC retention, cumulative solid hero backing, and applique <= 8 piece hygiene cap."""
    from vendor.py.converters import (
        _apply_applique_piece_hygiene,
        _apply_hero_backing_masks,
        _keep_hero_aware_cc,
    )
    from vendor.py.semantic_layer_peeler import _compute_hero_backing_masks

    # 1. Hero-aware CC retention keeps hero-bbox CC (1600 px) over larger non-hero scrap (3600 px)
    cc_mask = np.zeros((200, 200), dtype=bool)
    cc_mask[10:70, 10:70] = True      # 3600 px non-hero scrap in corner
    cc_mask[115:155, 115:155] = True  # 1600 px hero inside declared hero bbox
    kept_cc = _keep_hero_aware_cc(cc_mask, hero_boxes=[(110, 110, 160, 160)])
    assert bool(kept_cc[135, 135]) is True, "Hero CC inside declared hero bbox was dropped!"
    assert bool(kept_cc[40, 40]) is False, "Larger non-hero corner scrap beat hero CC!"

    # 2. Cumulative solid hero backing extends koi body (z=2) solidly under touching orange calico spot (z=3)
    H, W = 200, 200
    z_map = np.zeros((H, W), dtype=np.int32)
    z_map[120:, :] = 1
    z_map[60:140, 60:140] = 2   # white koi body
    z_map[85:115, 85:115] = 3   # orange calico marking on top of koi body
    z_planes = [
        {"z_idx": 0, "role": "pond_water", "swatch_hex": "#154360", "anchor_mode": "base_full", "allow_multipiece": False},
        {"z_idx": 1, "role": "ripples", "swatch_hex": "#2BA8A5", "anchor_mode": "frame_anchored", "allow_multipiece": False},
        {"z_idx": 2, "role": "koi_fish_body", "swatch_hex": "#F6F1E3", "anchor_mode": "centered_foam_hero", "allow_multipiece": False},
        {"z_idx": 3, "role": "koi_calico_spots", "swatch_hex": "#EB7A2D", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
    ]
    koi_roi = np.zeros((H, W), dtype=bool)
    koi_roi[55:145, 55:145] = True
    heroes_by_z = {2: [{"name": "koi_fish", "bbox_px": (55, 55, 145, 145), "mask": koi_roi}]}
    _, backing_masks = _compute_hero_backing_masks(
        z_map, z_planes, heroes_by_z, bg_plane_ids=[0, 1], glow_z0_mask=None, is_framed=True,
    )
    assert 2 in backing_masks and bool(backing_masks[2][100, 100]) is True, (
        "Cumulative hero backing did not fill beneath touching z=3 calico spot!"
    )
    m0 = np.ones((H, W), dtype=bool)
    m1 = np.zeros((H, W), dtype=bool); m1[120:, :] = True
    m2_hollow = (z_map == 2)  # jagged hole where z=3 sits!
    m3_spot = (z_map == 3)
    assert bool(m2_hollow[100, 100]) is False
    backed_masks, _ = _apply_hero_backing_masks(
        [m0, m1, m2_hollow, m3_spot],
        ["#154360", "#2BA8A5", "#F6F1E3", "#EB7A2D"],
        [{"layer_idx": 3, "piece_count": 1, "pieces": []}],
        {"hero_backing_masks": backing_masks},
        z_to_layer={0: 0, 1: 1, 2: 2, 3: 3},
        pad_px=0,
        ppm=5.0,
        plan={"z_planes": z_planes},
    )
    assert bool(backed_masks[2][100, 100]) is True, "Hero base sheet kept a cutout hole under its calico spot!"
    assert quality_gate.count_layer_pieces(backed_masks[2]) == 1

    # 3. Applique piece-count hygiene cap enforces <= 8 pieces while prioritizing hero-overlapping motifs
    ppm = 5.0
    ah, aw = 400, 400  # 80x80 mm
    app_m = np.zeros((ah, aw), dtype=bool)
    # 4 hero pieces (24x24 px = 23 mm^2, 4.8 mm wide) inside hero bbox (10, 10, 150, 150)
    hero_coords = [(20, 20), (20, 90), (90, 20), (90, 90)]
    for hy, hx in hero_coords:
        app_m[hy:hy + 24, hx:hx + 24] = True
    # 10 larger non-hero pieces (54x54 px = 116.6 mm^2) across the lower/right region
    non_hero_coords = [
        (20, 200), (20, 270), (20, 335),
        (100, 200), (100, 270), (100, 335),
        (210, 20), (210, 110), (210, 200), (210, 290),
    ]
    for ny, nx in non_hero_coords:
        app_m[ny:ny + 54, nx:nx + 54] = True
    assert quality_gate.count_layer_pieces(app_m) == 14
    hyg_masks, hyg_mp = _apply_applique_piece_hygiene(
        [np.ones((ah, aw), dtype=bool), np.ones((ah, aw), dtype=bool), app_m],
        [{"layer_idx": 2, "piece_count": 14, "pieces": []}],
        ppm=ppm,
        w_mm=80.0,
        h_mm=80.0,
        hero_boxes_by_layer={2: [(10, 10, 150, 150)]},
        all_hero_boxes=[(10, 10, 150, 150)],
    )
    final_cc = quality_gate.count_layer_pieces(hyg_masks[2])
    assert final_cc <= 8 and hyg_mp[0]["piece_count"] == final_cc, f"Expected <=8 applique pieces, got {final_cc}"
    for hy, hx in hero_coords:
        assert bool(hyg_masks[2][hy + 12, hx + 12]) is True, f"Hero applique motif at ({hy},{hx}) was pruned!"
    print(f"[PASS] W11-B hero-aware CC, cumulative solid hero backing, and applique hygiene cap (14 -> {final_cc} <= 8) verified")


def test_w11c_smooth_cubic_bezier_and_l00_only_eyelet_gate() -> None:
    """W11-C + W11.5: Verify smooth mask_to_cubic_d_pt (>=0.30 Bezier ratio), L00-only eyelet gate, and orchestrator population."""
    import xml.etree.ElementTree as ET
    from concepts import cricut_exporter, layer_stack
    from engine.orchestrator import _populate_cubic_vector_paths_pt

    ppm = 5.0
    H, W = 450, 450  # 90x90 mm
    # Build smooth organic double-lobe cloud / ornament silhouette + inner accent
    m0 = np.zeros((H, W), dtype=bool)
    cv2.circle(m0.view(np.uint8), (225, 240), 150, 1, -1)
    cv2.circle(m0.view(np.uint8), (145, 215), 95, 1, -1)
    cv2.circle(m0.view(np.uint8), (305, 215), 95, 1, -1)
    m1 = np.zeros((H, W), dtype=bool)
    cv2.circle(m1.view(np.uint8), (225, 255), 108, 1, -1)

    # Weld L00-only single-backplate eyelet via W11-C
    masks_e, pens_e, w_mm, h_mm, ppm_e = layer_stack.weld_eyelet([m0, m1], ppm, [])
    eh, ew = masks_e[0].shape
    ctx_stub = {
        "masks": masks_e,
        "colors": ["#1B3644", "#EFE3C8"],
        "ppm": ppm_e,
        "pinned_tail": 0,
        "vector_layer_paths_pt": None,
        "vector_rings_mm": None,
    }
    _populate_cubic_vector_paths_pt(ctx_stub)
    vec_d = ctx_stub["vector_layer_paths_pt"]
    assert isinstance(vec_d, list) and len(vec_d) == 2 and all(isinstance(d, str) and "C " in d for d in vec_d)

    # Preserve already-populated slot when re-running _populate_cubic_vector_paths_pt
    ctx_stub["vector_layer_paths_pt"] = [vec_d[0], ""]
    _populate_cubic_vector_paths_pt(ctx_stub)
    assert ctx_stub["vector_layer_paths_pt"][0] == vec_d[0] and "C " in ctx_stub["vector_layer_paths_pt"][1]

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        comp = cricut_exporter.compile_svg(
            masks_e,
            ["#1B3644", "#EFE3C8"],
            ["L00_Base", "L01_Top"],
            ["BASE_SHEET", "FOAM_TAPE"],
            pens_e,
            ppm_e,
            w_mm,
            h_mm,
            td_p / "_raw.svg",
            td_p / "cricut_joy_xtra.svg",
            vector_layer_paths_pt=ctx_stub["vector_layer_paths_pt"],
        )
        svg_p = Path(comp["svg_path"])
        adv = cricut_exporter.advise_cut(svg_p, ["#1B3644", "#EFE3C8"], w_mm, h_mm)
        assert adv["cubic_bezier_ratio"] >= 0.30, f"Expected cubic_bezier_ratio >= 0.30, got {adv}"
        assert adv["hairpin_corners"] == 0 and adv["micro_jitter_segs"] == 0, f"Blade hazards: {adv}"

        cut_groups, _, _ = quality_gate._inspect_svg_layers_at_ppm(svg_p, ppm=4.0)
        assert quality_gate._check_svg_ornament_eyelet(cut_groups) is True, (
            "L00-only single-backplate eyelet failed _check_svg_ornament_eyelet!"
        )
        _, holes1 = quality_gate._extract_svg_interior_holes_mm(cut_groups[1][1])
        assert len(holes1) == 0, f"Expected L00-only eyelet with 0 holes on L01, got {holes1}"

    # Adversarial SVG eyelet unit checks (circle helper in pt: 1 mm = 2.83464567 pt)
    pt = 72.0 / 25.4

    def _ring_d(cx_mm: float, cy_mm: float, r_mm: float, ccw: bool = False) -> str:
        n = 24
        pts_xy = [
            (
                (cx_mm + r_mm * np.cos((-1 if ccw else 1) * 2.0 * np.pi * k / n)) * pt,
                (cy_mm + r_mm * np.sin((-1 if ccw else 1) * 2.0 * np.pi * k / n)) * pt,
            )
            for k in range(n)
        ]
        return f"M {pts_xy[0][0]:.2f} {pts_xy[0][1]:.2f} " + " ".join(f"L {x:.2f} {y:.2f}" for x, y in pts_xy[1:]) + " Z"

    def _parse_cg(svg_txt: str):
        root = ET.fromstring(svg_txt)
        cg, _ = quality_gate._collect_svg_cut_and_pen_groups(root)
        return cg

    vb = f'width="80.00mm" height="80.00mm" viewBox="0 0 {80.0 * pt:.2f} {80.0 * pt:.2f}"'
    body_l0 = _ring_d(40.0, 44.0, 32.0, ccw=False)
    tab_l0 = _ring_d(40.0, 8.0, 4.2, ccw=False)
    bore_l0 = _ring_d(40.0, 8.0, 1.6, ccw=True)
    body_l1_clear = _ring_d(40.0, 44.0, 28.0, ccw=False)
    # 1. Missing eyelet on L00 -> False
    assert quality_gate._check_svg_ornament_eyelet(
        _parse_cg(f'<svg xmlns="http://www.w3.org/2000/svg" {vb}><g id="L00_Base"><path d="{body_l0}"/></g><g id="L01_Mid"><path d="{body_l1_clear}"/></g></svg>')
    ) is False
    # 2. Clipped paper-thin rim on L00 (outer r=2.0 mm, bore r=1.6 mm -> 0.4 mm rim < 0.95 mm) -> False
    thin_tab_l0 = _ring_d(40.0, 8.0, 2.0, ccw=False)
    assert quality_gate._check_svg_ornament_eyelet(
        _parse_cg(f'<svg xmlns="http://www.w3.org/2000/svg" {vb}><g id="L00_Base"><path d="{thin_tab_l0} {bore_l0}"/></g></svg>')
    ) is False
    # 3. L01 plugs L00's bore solid (no hole in L01 covering bore) -> False
    l1_plug = _ring_d(40.0, 8.0, 4.2, ccw=False)
    assert quality_gate._check_svg_ornament_eyelet(
        _parse_cg(f'<svg xmlns="http://www.w3.org/2000/svg" {vb}><g id="L00_Base"><path d="{tab_l0} {bore_l0}"/></g><g id="L01_Mid"><path d="{l1_plug}"/></g></svg>')
    ) is False
    # 4. Corrupted paper-thin bore rim on L01 (0.35 mm wall) overlapping L00 bore -> False
    l1_thin_tab = _ring_d(40.0, 8.0, 1.95, ccw=False)
    assert quality_gate._check_svg_ornament_eyelet(
        _parse_cg(f'<svg xmlns="http://www.w3.org/2000/svg" {vb}><g id="L00_Base"><path d="{tab_l0} {bore_l0}"/></g><g id="L01_Mid"><path d="{l1_thin_tab} {bore_l0}"/></g></svg>')
    ) is False
    # 5. Valid legacy dual-layer aligned L00+L01 bore -> True
    assert quality_gate._check_svg_ornament_eyelet(
        _parse_cg(f'<svg xmlns="http://www.w3.org/2000/svg" {vb}><g id="L00_Base"><path d="{tab_l0} {bore_l0}"/></g><g id="L01_Mid"><path d="{tab_l0} {bore_l0}"/></g></svg>')
    ) is True
    print(f"[PASS] W11-C + W11.5 smooth cubic Bezier (ratio={adv['cubic_bezier_ratio']}) & L00-only eyelet gate verified")


def test_w11d_anti_dot_filigree_guard_arch_art_deco_and_oval_mandala() -> None:
    """W11-D: Verify 5x7 arch+art_deco & 6x6 oval+mandala emit zero <12 mm^2 dots and symmetrical multi-cutout spandrels."""
    from concepts import mat_frame

    ppm = 5.0
    p2 = ppm * ppm
    cases = (
        ("5x7_arch_art_deco", 127.0, 177.8, "arch", "art_deco"),
        ("6x6_oval_mandala", 152.4, 152.4, "oval", "mandala"),
    )
    summary = []
    for label, w_mm, h_mm, shape, style in cases:
        H, W = int(round(h_mm * ppm)), int(round(w_mm * ppm))
        base = [np.ones((H, W), dtype=bool), np.ones((H, W), dtype=bool)]
        ms, _, _, pins = mat_frame.apply_frame(
            base, ["#F6F1E3", "#28374E"], ["BASE_SHEET", "FOAM_TAPE"], ppm, pad_px=25, shape=shape, n_bevel_steps=2,
        )
        orig_fr = ms[-1] > 0
        carved, info = mat_frame.carve_filigree(
            orig_fr, ppm, style=style, pin_centers_mm=pins, rim_margin_mm=4.6, min_web_mm=2.2,
        )
        diff = orig_fr & (~(carved > 0))
        n_cc, _, st, _ = cv2.connectedComponentsWithStats(diff.astype(np.uint8), connectivity=8)
        areas = [float(st[c, cv2.CC_STAT_AREA]) / p2 for c in range(1, n_cc)]
        assert len(areas) >= 4 and int(info["cutout_count"]) == len(areas), (
            f"{label}: expected >=4 multi-cutout spandrel motifs, got {len(areas)} ({info})"
        )
        assert min(areas) >= 12.0, f"{label}: found sub-12 mm^2 dot ({min(areas):.2f} mm^2)"
        assert bool(np.array_equal(diff, np.fliplr(diff))), f"{label}: filigree spandrels are not mirror-symmetric!"
        assert quality_gate.count_layer_pieces(carved) == 1, f"{label}: filigree fractured outer frame!"
        summary.append(f"{label}={len(areas)} cutouts (min={min(areas):.1f}mm^2)")
    print(f"[PASS] W11-D anti-dot filigree guard verified: {', '.join(summary)}")


def test_w11e_qa_failure_diagnostics_and_cut_only_instructions() -> None:
    """W11-E: Verify format_qa_failure_diagnostics emits failing metrics and cut-only CRICUT_INSTRUCTIONS omits pen guide text."""
    from concepts import cricut_exporter
    from contracts import REQUIRED_BUNDLE_FILES

    qa_bad = {
        "overall": "FAIL",
        "score": "7/10",
        "checks": {
            "1_wasm_fit": True,
            "2_exact_scale": True,
            "3_single_piece": True,
            "4_svg_payload": False,
            "5_blade_hardened": True,
            "6_foam_zero_defect": False,
            "7_pen_attached": True,
            "8_cut_time_budget": True,
            "9_palette_swatches": True,
            "10_peel_integrity": False,
        },
        "metrics": {
            "svg_kb": 712.4,
            "svg_bytes": 729500,
            "foam_over_air_px": 18,
            "peel_fractures": 2,
            "ornament_eyelet_ok": False,
            "scale_err_mm": 0.0,
        },
    }
    diag = quality_gate.format_qa_failure_diagnostics(qa_bad)
    for tok in ("4_svg_payload", "svg_kb=712.4", "6_foam_zero_defect", "foam_over_air_px=18", "10_peel_integrity", "peel_fractures=2", "ornament_eyelet_ok=False"):
        assert tok in diag, f"Missing expected diagnostic token {tok!r} in {diag!r}"
    assert "2_exact_scale" not in diag and "scale_err_mm" not in diag, f"Passing check leaked into diag: {diag!r}"

    # Verify cut-only CRICUT_INSTRUCTIONS.txt (pen_layers=0) omits "pen-drawn guide" even with custom_text + FLAT_GLUE!
    swatches = [
        {"layer_idx": 0, "swatch_name": "Navy", "swatch_hex": "#1B2A4A", "bonding": "BASE_SHEET", "spacer_layers": 0},
        {"layer_idx": 1, "swatch_name": "Ivory", "swatch_hex": "#F6F1E3", "bonding": "FLAT_GLUE", "spacer_layers": 0},
    ]
    spec_dict = {"mode": "diecut_ornament", "w_mm": 80.0, "h_mm": 90.0, "custom_text": "ROAD TRIP"}
    with tempfile.TemporaryDirectory() as td:
        pdir = Path(td)
        for fname in REQUIRED_BUNDLE_FILES:
            if fname == "cricut_joy_xtra.svg":
                (pdir / fname).write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="80.00mm" height="90.00mm" viewBox="0 0 226.77 255.12">'
                    '<g id="L00_Base"><path d="M 0 0 L 100 0 L 100 100 Z"/></g></svg>',
                    encoding="utf-8",
                )
            elif fname != "CRICUT_INSTRUCTIONS.txt":
                (pdir / fname).write_bytes(b"stub")
        cricut_exporter.package_zip(
            pdir, "w11e_cut_only", spec_dict, layers=2, mats=2, pen_layers=0,
            est_cut_min=2.1, est_cost_usd=1.25, qa_score="10/10", qa_overall="PASS", swatches=swatches,
        )
        instr_cut = (pdir / "CRICUT_INSTRUCTIONS.txt").read_text(encoding="utf-8")
        assert "pen-drawn guide" not in instr_cut.lower(), f"Cut-only instructions mentioned pen-drawn guide:\n{instr_cut}"
        assert "all layers are Basic Cut" in instr_cut

        # Contrast: pen_layers=1 includes pen-drawn guide instruction
        cricut_exporter.package_zip(
            pdir, "w11e_with_pen", spec_dict, layers=2, mats=2, pen_layers=1,
            est_cut_min=2.4, est_cost_usd=1.25, qa_score="10/10", qa_overall="PASS", swatches=swatches,
        )
        instr_pen = (pdir / "CRICUT_INSTRUCTIONS.txt").read_text(encoding="utf-8")
        assert "pen-drawn guide" in instr_pen.lower(), "Pen-enabled instructions missing pen-drawn guide note!"
    print("[PASS] W11-E format_qa_failure_diagnostics & cut-only CRICUT_INSTRUCTIONS verified")


def test_w13a_peeler_skips_moon_preserves_upper_markings_and_non_sky_apertures() -> None:
    """W13-A: Peeler skips z=0 moon hero, preserves upper-z markings with solid backing, and keeps >=2.4mm non-sky apertures."""
    H, W = 320, 320  # 80x80 mm at 4.0 ppm
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:, :] = (40, 55, 78)  # z=1 Slate Navy night sky (#28374E)
    cv2.circle(img, (250, 56), 24, color=(249, 235, 178), thickness=-1)  # z=0 Pale Butter moon (#F9EBB2)
    img[120:280, 80:240] = (27, 107, 70)  # z=3 Emerald hero body (#1B6B46)
    img[145:185, 140:180] = (200, 35, 44)  # z=4 Crimson foreground crest marking (#C8232C)
    cv2.circle(img, (120, 225), 11, color=(212, 155, 39), thickness=-1)  # z=2 Antique Gold 5.5mm contrast aperture
    cv2.circle(img, (200, 225), 11, color=(40, 55, 78), thickness=-1)  # z=1 enclosed hollow sky hole (must heal!)

    plan = {
        "w_mm": 80.0,
        "h_mm": 80.0,
        "focal_subjects": ["emerald peacock"],
        "z_planes": [
            {"z_idx": 0, "role": "moon_glow", "swatch_name": "Pale Butter", "swatch_hex": "#F9EBB2", "anchor_mode": "base_full", "allow_multipiece": False},
            {"z_idx": 1, "role": "night_sky", "swatch_name": "Slate Navy", "swatch_hex": "#28374E", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 2, "role": "gold_feather_backing", "swatch_name": "Antique Gold", "swatch_hex": "#D49B27", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 3, "role": "emerald_peacock_hero", "swatch_name": "Emerald Green", "swatch_hex": "#1B6B46", "anchor_mode": "centered_foam_hero", "allow_multipiece": False},
            {"z_idx": 4, "role": "crimson_crest_markings", "swatch_name": "Crimson", "swatch_hex": "#C8232C", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
        ],
    }
    peeler_payload = {
        "horizon_y_1000": 900,
        "focal_heroes": [
            {
                "name": "glowing_full_moon",
                "target_z_idx": 0,
                "bbox_1000": [40, 640, 310, 920],
                "polygon_1000": [[640, 40], [920, 40], [920, 310], [640, 310]],
                "keep_z0_glow_cutouts": True,
                "anchor_edge": "floating",
            },
            {
                "name": "emerald_peacock",
                "target_z_idx": 3,
                "bbox_1000": [375, 250, 875, 750],
                "polygon_1000": [[250, 375], [750, 375], [750, 875], [250, 875]],
                "keep_z0_glow_cutouts": True,
                "anchor_edge": "floating",
            },
        ],
        "depth_regions": [
            {"role": "night_sky", "target_z_idx": 1, "region_kind": "sky", "bbox_1000": [0, 0, 1000, 1000], "polygon_1000": [[0, 0], [1000, 0], [1000, 1000], [0, 1000]]},
        ],
    }
    transport = httpx.MockTransport(
        lambda _r: httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps(peeler_payload)}]}}]})
    )
    peeled = peel_semantic_depth_map(img, plan, api_key="test-key-1234", transport=transport)
    z_map = peeled["z_map"]
    hero_names = [hr["name"] for hr in peeled["focal_heroes"]]
    assert "glowing_full_moon" not in hero_names, f"z=0 luminous moon was not skipped: {hero_names}"
    assert int(z_map[56, 250]) == 0 and int(z_map[28, 220]) == 1, "Moon or surrounding z=1 night sky corrupted!"
    assert int(z_map[165, 160]) == 4, f"Upper-z crimson marking overwritten to z={z_map[165, 160]}"
    backing = peeled.get("hero_backing_masks") or {}
    assert 3 in backing and bool(backing[3][165, 160]) is True, "Lower hero z=3 was not backed solid under z=4 marking!"
    assert int(z_map[225, 120]) == 2, f"Enclosed >=2.4mm non-sky gold aperture healed away to z={z_map[225, 120]}"
    assert int(z_map[225, 200]) == 3, f"Enclosed hollow sky hole was not healed solid (z={z_map[225, 200]})"
    print("[PASS] W13-A peeler skips z=0 moon, backs upper-z marking solid, keeps >=2.4mm gold aperture & heals sky hole")


def test_w13b_frame_flat_glue_gate6_and_snapshot_vector_paths_clone() -> None:
    """W13-B: Check 6 fails with frame_downgraded_flat_glue and _snapshot/_restore deep-clone vector_layer_paths_pt."""
    from concepts import assembly_guide, cricut_exporter
    from engine.orchestrator import _restore_best_state, _snapshot_best_state

    ppm = 4.0
    w_mm, h_mm = 90.0, 90.0
    H, W = int(round(h_mm * ppm)), int(round(w_mm * ppm))
    pad = int(round(12.0 * ppm))
    border = np.zeros((H, W), dtype=bool)
    border[:pad, :] = border[-pad:, :] = border[:, :pad] = border[:, -pad:] = True
    m0 = np.ones((H, W), dtype=bool)
    m1 = border.copy()
    m1[H // 2:, :] = True
    m2 = border.copy()
    masks = [m0, m1, m2]
    colors = ["#F9EBB2", "#227C88", "#EFE3C8"]
    bondings = ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE"]
    placements, _, _, _, _ = assembly_guide.plan_foam(masks, colors, bondings, ppm, has_frame=True)
    assert placements[2]["bonding"] == "FOAM_TAPE"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        comp = cricut_exporter.compile_svg(
            masks, colors, ["L00_Base", "L01_Scene", "L02_Frame"], bondings, [],
            ppm, w_mm, h_mm, td_p / "_raw.svg", td_p / "cricut_joy_xtra.svg",
        )
        svg_p = Path(comp["svg_path"])
        wasm_row = {
            "id": "w13b", "layers": 3, "mats": 3, "pen": 0,
            "scale_err_mm": 0.0, "svg_kb": round(svg_p.stat().st_size / 1024.0, 2), "pass": True,
        }
        qa_ok = quality_gate.certify(
            svg_p, placements, maxP=1, target_w_mm=w_mm, target_h_mm=h_mm, layers=3, expect_pen=0,
            masks=masks, pen_draw_paths=[], ppm=ppm, pinned_tail=0, wasm_row=wasm_row,
            colors=colors, frame_tail=1,
        )["qa"]
        assert qa_ok["metrics"]["frame_downgraded_flat_glue"] == 0
        assert qa_ok["checks"]["6_foam_zero_defect"] is True, f"Valid FOAM_TAPE frame failed Check 6: {qa_ok['metrics']}"

        placements_bad = [dict(p) for p in placements]
        placements_bad[2]["bonding"] = "FLAT_GLUE"
        qa_bad = quality_gate.certify(
            svg_p, placements_bad, maxP=1, target_w_mm=w_mm, target_h_mm=h_mm, layers=3, expect_pen=0,
            masks=masks, pen_draw_paths=[], ppm=ppm, pinned_tail=0, wasm_row=wasm_row,
            colors=colors, frame_tail=1,
        )["qa"]
        assert qa_bad["metrics"]["frame_downgraded_flat_glue"] == 1
        assert qa_bad["checks"]["6_foam_zero_defect"] is False
        assert "frame_downgraded_flat_glue=1" in quality_gate.format_qa_failure_diagnostics(qa_bad)

        # Verify _snapshot_best_state / _restore_best_state deep-clone vector_layer_paths_pt cleanly
        from unittest.mock import patch

        snap_dir = td_p / "snap_only"
        snap_dir.mkdir()
        orig_vec = ["M 0 0 C 10 0 20 10 20 20 Z", "M 5 5 C 15 5 25 15 25 25 Z"]
        ctx = {
            "project_dir": snap_dir,
            "spec": CraftSpec(prompt="w13b"),
            "masks": [m0.copy(), m1.copy()],
            "colors": colors[:2],
            "bondings": bondings[:2],
            "vector_layer_paths_pt": list(orig_vec),
        }
        snap = _snapshot_best_state(ctx)
        ctx["vector_layer_paths_pt"][0] = "MUTATED_AFTER_SNAP"
        ctx["vector_layer_paths_pt"].append("EXTRA")
        assert snap["vector_layer_paths_pt"] == orig_vec, "Snapshot aliased ctx vector_layer_paths_pt!"
        with patch("engine.orchestrator._recompile_certify_and_render"):
            _restore_best_state(ctx, snap)
        assert ctx["vector_layer_paths_pt"] == orig_vec, "Restore failed to recover vector_layer_paths_pt!"
        ctx["vector_layer_paths_pt"][0] = "MUTATED_AFTER_RESTORE"
        assert snap["vector_layer_paths_pt"] == orig_vec, "Restore aliased snap vector_layer_paths_pt!"
    print("[PASS] W13-B Check 6 catches frame_downgraded_flat_glue & snapshot/restore deep-clones vector_layer_paths_pt")


def test_w13c_diecut_cumulative_aperture_owl_and_applique_cap_8() -> None:
    """W13-C: Frameless die-cut cumulative aperture keeps max_pieces==1 & fg_cov>=70% on owl; _MAX_APPLIQUE_PIECES==8 caps sheets."""
    from vendor.py.semantic_plane_realizer import _MAX_APPLIQUE_PIECES, _filter_applique_sheet

    assert _MAX_APPLIQUE_PIECES == 8, f"Expected _MAX_APPLIQUE_PIECES == 8, got {_MAX_APPLIQUE_PIECES}"

    ppm = 3.0
    H, W = 300, 300  # 100x100 mm
    img = np.full((H, W, 3), 255, dtype=np.uint8)  # Pure-white #FFFFFF exterior
    # Symmetric stained-glass barn owl: Dark Charcoal leadwork enclosing disconnected left/right multi-color panels
    cv2.ellipse(img, (150, 152), (108, 122), 0, 0, 360, color=(27, 34, 44), thickness=-1)  # #1B222C Charcoal leadwork
    cv2.circle(img, (110, 108), 26, color=(246, 241, 227), thickness=-1)  # Left Warm Ivory facial disc (#F6F1E3)
    cv2.circle(img, (190, 108), 26, color=(246, 241, 227), thickness=-1)  # Right Warm Ivory facial disc
    cv2.circle(img, (110, 108), 15, color=(27, 34, 44), thickness=-1)     # Leadwork eye rim (left)
    cv2.circle(img, (190, 108), 15, color=(27, 34, 44), thickness=-1)     # Leadwork eye rim (right)
    cv2.circle(img, (110, 108), 10, color=(230, 165, 50), thickness=-1)   # Left Amber Gold eye (#E6A532)
    cv2.circle(img, (190, 108), 10, color=(230, 165, 50), thickness=-1)   # Right Amber Gold eye
    img[150:214, 66:104] = (31, 122, 140)   # Left Ocean Teal wing panel (#1F7A8C)
    img[150:214, 196:234] = (31, 122, 140)  # Right Ocean Teal wing panel
    img[156:240, 114:144] = (200, 90, 50)   # Left Terracotta belly panel (#C85A32)
    img[156:240, 156:186] = (200, 90, 50)   # Right Terracotta belly panel

    # Natural back-to-front plan (leadwork at z=0, symmetric glass panels above) -> triggers cumulative aperture reorder!
    plan = {
        "focal_subjects": ["stained-glass barn owl"],
        "z_planes": [
            {"z_idx": 0, "role": "charcoal_leadwork", "swatch_name": "Charcoal", "swatch_hex": "#1B222C", "anchor_mode": "base_full", "allow_multipiece": False},
            {"z_idx": 1, "role": "ivory_face", "swatch_name": "Warm Ivory", "swatch_hex": "#F6F1E3", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 2, "role": "teal_wings", "swatch_name": "Ocean Teal", "swatch_hex": "#1F7A8C", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 3, "role": "terracotta_belly", "swatch_name": "Terracotta", "swatch_hex": "#C85A32", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 4, "role": "gold_eyes", "swatch_name": "Amber Gold", "swatch_hex": "#E6A532", "anchor_mode": "frame_anchored", "allow_multipiece": False},
        ],
    }
    res = realize_semantic_layers(
        img, plan, w_mm=100.0, h_mm=100.0, ppm=ppm, mode="diecut_ornament", allow_multipiece_applique=False,
    )
    assert res["adaptation_metrics"].get("diecut_cumulative_aperture_stack") is True, (
        f"Expected cumulative aperture mode on stained-glass owl: {res['adaptation_metrics']}"
    )
    max_pieces = max(quality_gate.count_layer_pieces(m) for m in res["masks"])
    assert max_pieces == 1, f"Expected single-piece sheets (max_pieces==1), got {max_pieces}"

    # Verify visible painted multi-color foreground coverage >= 70%
    def _hex_rgb(hx: str) -> tuple[int, int, int]:
        s = hx.lstrip("#")
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)

    fg_owl = ~((img[:, :, 0] == 255) & (img[:, :, 1] == 255) & (img[:, :, 2] == 255))
    rendered = np.full((H, W, 3), 255, dtype=np.uint8)
    for m_k, hx_k in zip(res["masks"], res["colors"]):
        rendered[m_k > 0] = _hex_rgb(hx_k)
    fg_cov = float(np.all(rendered == img, axis=2)[fg_owl].mean())
    assert fg_cov >= 0.70, f"Expected multi-color owl fg_cov >= 70%, got {fg_cov:.1%}"

    # Verify unified _MAX_APPLIQUE_PIECES == 8 strictly caps a 12-piece sturdy applique sheet to <= 8 pieces
    app_ppm = 4.0
    app_mask = np.zeros((int(round(177.8 * app_ppm)), int(round(127.0 * app_ppm))), dtype=bool)
    for r in range(4):
        for c in range(3):
            y0, x0 = 40 + r * 140, 40 + c * 140
            app_mask[y0:y0 + 38, x0:x0 + 38] = True  # 9.5x9.5 mm = 90.25 mm^2 each (> 65 mm^2 floor)
    assert quality_gate.count_layer_pieces(app_mask) == 12
    capped_m, pieces = _filter_applique_sheet(app_mask, app_ppm, w_mm=127.0, h_mm=177.8)
    capped_cc = quality_gate.count_layer_pieces(capped_m)
    assert capped_cc <= _MAX_APPLIQUE_PIECES and len(pieces) == capped_cc == 8, (
        f"Applique cap failed: cc={capped_cc}, pieces={len(pieces)}"
    )
    print(f"[PASS] W13-C die-cut cumulative owl max_pieces={max_pieces}, fg_cov={fg_cov:.1%} >= 70% & applique capped 12->{capped_cc}<=8")


def test_w13d_aperture_hero_clipping_detects_and_clamps_oval_and_arch() -> None:
    """W13-D: _check_aperture_hero_clipping catches corner-clipped oval/arch heroes and clamps to 0% outside aperture."""
    from vendor.py.semantic_adaptation_director import _check_aperture_hero_clipping

    for shape, w_mm, h_mm in (("oval", 152.4, 152.4), ("arch", 127.0, 177.8)):
        plan_dict = {
            "focal_heroes": [
                {"name": "corner_hero", "target_z_idx": 3, "bbox_1000": [30, 30, 260, 260]},
                {"name": "centered_hero", "target_z_idx": 4, "bbox_1000": [360, 360, 640, 640]},
            ]
        }
        rep = _check_aperture_hero_clipping(
            plan_dict, shape, frame_border_mm=10.0, width_mm=w_mm, height_mm=h_mm,
        )
        assert rep["any_clipped"] is True, f"{shape}: failed to catch corner-clipped hero: {rep}"
        assert len(rep["clipped_heroes"]) == 1 and rep["clipped_heroes"][0]["name"] == "corner_hero"
        c_row = rep["clipped_heroes"][0]
        assert float(c_row["clipped_frac"]) > float(rep["threshold"])
        assert float(c_row["clamped_clipped_frac"]) == 0.0, f"{shape}: clamped hero still outside aperture: {c_row}"
        assert bool(rep["warning"])
        # Confirm re-checking clamped bbox reports 0% clipping
        recheck = _check_aperture_hero_clipping(
            {"focal_heroes": [{"name": "corner_hero", "target_z_idx": 3, "bbox_1000": c_row["clamped_bbox_1000"]}]},
            shape, frame_border_mm=10.0, width_mm=w_mm, height_mm=h_mm,
        )
        assert recheck["any_clipped"] is False and float(recheck["max_clipped_frac"]) == 0.0
    print("[PASS] W13-D _check_aperture_hero_clipping catches & clamps corner-clipped oval/arch heroes to 0% outside")


def test_w13e_botanical_arch_laurel_spandrels_distinct_and_peel_safe() -> None:
    """W13-E: botanical arch spandrel emits pointed laurel leaves distinct from mandala/art_deco, >=16 mm^2, 0 peel fractures."""
    from concepts import cricut_exporter, mat_frame
    from vendor.py.peel_integrity_hardener import audit_svg_peel_integrity

    ppm = 5.0
    p2 = ppm * ppm
    w_mm, h_mm = 127.0, 177.8
    H, W = int(round(h_mm * ppm)), int(round(w_mm * ppm))
    base = [np.ones((H, W), dtype=bool), np.ones((H, W), dtype=bool)]
    ms, _, _, pins = mat_frame.apply_frame(
        base, ["#F6F1E3", "#28374E"], ["BASE_SHEET", "FOAM_TAPE"], ppm, pad_px=25, shape="arch", n_bevel_steps=2,
    )
    orig_fr = ms[-1] > 0

    carved_bot, info_bot = mat_frame.carve_filigree(
        orig_fr, ppm, style="botanical", pin_centers_mm=pins, rim_margin_mm=3.2, min_web_mm=1.8,
    )
    carved_man, _ = mat_frame.carve_filigree(
        orig_fr, ppm, style="mandala", pin_centers_mm=pins, rim_margin_mm=4.6, min_web_mm=2.2,
    )
    carved_dec, _ = mat_frame.carve_filigree(
        orig_fr, ppm, style="art_deco", pin_centers_mm=pins, rim_margin_mm=4.6, min_web_mm=2.2,
    )
    diff_bot = orig_fr & (~(carved_bot > 0))
    diff_man = orig_fr & (~(carved_man > 0))
    diff_dec = orig_fr & (~(carved_dec > 0))

    n_cc, lbls, st, _ = cv2.connectedComponentsWithStats(diff_bot.astype(np.uint8), connectivity=8)
    areas = [float(st[c, cv2.CC_STAT_AREA]) / p2 for c in range(1, n_cc)]
    assert len(areas) >= 4 and int(info_bot["cutout_count"]) == len(areas), f"Expected >=4 laurel leaves, got {info_bot}"
    assert min(areas) >= 16.0, f"Found sub-16 mm^2 botanical cutout: min={min(areas):.2f} mm^2"
    assert bool(np.array_equal(diff_bot, np.fliplr(diff_bot))), "Botanical arch spandrels are not mirror-symmetric!"
    assert quality_gate.count_layer_pieces(carved_bot) == 1, "Botanical filigree fractured outer arch frame!"

    # Verify elongated pointed laurel geometry (aspect >= 1.8) and distinctness vs mandala & art_deco
    aspects = []
    for c in range(1, n_cc):
        cnts, _ = cv2.findContours((lbls == c).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cnts:
            _, (rw, rh), _ = cv2.minAreaRect(cnts[0])
            aspects.append(max(rw, rh) / max(min(rw, rh), 1e-6))
    assert float(np.median(aspects)) >= 1.8, f"Expected elongated pointed laurel leaves (aspect>=1.8), got {aspects}"

    def _iou(a: np.ndarray, b: np.ndarray) -> float:
        return float((a & b).sum()) / float(max(int((a | b).sum()), 1))

    iou_man = _iou(diff_bot, diff_man)
    iou_dec = _iou(diff_bot, diff_dec)
    assert iou_man < 0.55 and iou_dec < 0.55, f"Botanical not distinct: iou_man={iou_man:.2f}, iou_dec={iou_dec:.2f}"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        comp = cricut_exporter.compile_svg(
            [carved_bot], ["#28374E"], ["L00_Frame"], ["BASE_SHEET"], [],
            ppm, w_mm, h_mm, td_p / "_raw.svg", td_p / "botanical_frame.svg",
        )
        peel = audit_svg_peel_integrity(str(comp["svg_path"]), min_neck_mm=1.0)
        assert int(peel["total_peel_fractures"]) == 0, f"Botanical arch filigree had peel fractures: {peel}"
    print(
        f"[PASS] W13-E botanical arch laurel leaves ({len(areas)} cutouts, min={min(areas):.1f}mm^2, "
        f"med_aspect={np.median(aspects):.2f}, iou_man={iou_man:.2f}, iou_dec={iou_dec:.2f}, 0 peel fractures)"
    )


def test_w13f_gate2_exempts_verified_glowing_archway_and_fails_unintended_holes() -> None:
    """W13-F: Gate 2 exempts color-verified glowing z=0 archways while strictly failing genuine unintended hero holes."""
    from vendor.py.perceptual_validation_gate import _evaluate_focal_hero_integrity

    H, W = 200, 200
    plan = {
        "z_planes": [
            {"z_idx": 0, "role": "glowing_archway_backing", "swatch_hex": "#F9EBB2", "anchor_mode": "base_full"},
            {"z_idx": 1, "role": "twilight_sky", "swatch_hex": "#28374E", "anchor_mode": "frame_anchored"},
            {"z_idx": 2, "role": "distant_hills", "swatch_hex": "#227C88", "anchor_mode": "frame_anchored"},
            {"z_idx": 3, "role": "castle_gateway", "swatch_hex": "#4A3F55", "anchor_mode": "frame_anchored"},
        ]
    }
    hm = np.zeros((H, W), dtype=bool)
    hm[40:160, 40:160] = True  # 120x120 = 14,400 px hero
    archway = np.zeros((H, W), dtype=bool)
    archway[80:160, 70:130] = True  # 4,800 px = 33.3% (>28% auto-glow ceiling, <=45% cap, 3-side framed)
    hero_spec = [{"name": "castle_gateway", "target_z_idx": 3, "mask": hm, "glow_mask": np.zeros((H, W), dtype=bool)}]

    # 1. Color-verified glowing z=0 archway -> PASS via intentional contrast aperture verification
    z_vis_glow = np.ones((H, W), dtype=np.int32)
    z_vis_glow[hm] = 3
    z_vis_glow[archway] = 0
    rgb_verified = np.full((H, W, 3), (40, 55, 78), dtype=np.uint8)
    rgb_verified[hm] = (74, 63, 85)
    rgb_verified[archway] = (249, 235, 178)  # matches z=0 #F9EBB2 Pale Butter
    ok_pass, met_pass, def_pass, _ = _evaluate_focal_hero_integrity(
        z_vis_glow, 4, hero_spec, adapted_rgb_aligned=rgb_verified, adaptation_plan=plan,
    )
    assert ok_pass is True and not def_pass, f"Color-verified glowing archway failed Gate 2: {def_pass} | {met_pass}"
    assert float(met_pass["heroes"][0]["intentional_aperture_fraction"]) >= 0.30

    # 2. Unintended z=0 cutout where adapted_rgb shows hero wall color (fails color verification) -> FAIL
    rgb_mismatch = rgb_verified.copy()
    rgb_mismatch[archway] = (74, 63, 85)  # artwork had solid castle wall, NOT glowing archway!
    ok_bad_z0, met_bad_z0, def_bad_z0, _ = _evaluate_focal_hero_integrity(
        z_vis_glow, 4, hero_spec, adapted_rgb_aligned=rgb_mismatch, adaptation_plan=plan,
    )
    assert ok_bad_z0 is False and len(def_bad_z0) >= 1, f"Unverified z=0 hero hole escaped Gate 2: {met_bad_z0}"
    assert float(met_bad_z0["heroes"][0]["intentional_aperture_fraction"]) == 0.0

    # 3. Genuine unintended z=1 ambient sky hole inside hero -> FAIL even if sky-colored in adapted_rgb
    z_vis_sky_hole = z_vis_glow.copy()
    z_vis_sky_hole[archway] = 1
    rgb_sky_hole = rgb_verified.copy()
    rgb_sky_hole[archway] = (40, 55, 78)
    ok_bad_sky, met_bad_sky, def_bad_sky, _ = _evaluate_focal_hero_integrity(
        z_vis_sky_hole, 4, hero_spec, adapted_rgb_aligned=rgb_sky_hole, adaptation_plan=plan,
    )
    assert ok_bad_sky is False and len(def_bad_sky) >= 1, f"Ambient z=1 sky hole escaped Gate 2: {met_bad_sky}"
    assert float(met_bad_sky["heroes"][0]["recessed_hole_fraction"]) >= 0.30
    print("[PASS] W13-F Gate 2 exempts color-verified glowing z=0 archway & strictly fails unverified z=0 and z=1 sky holes")


def test_w17_cumulative_diecut_aperture_gates_pass_owl_and_fail_collapsed() -> None:
    """W17-B: Reordered stained-glass cumulative die-cut passes Gates 1-2; collapsed 1-color & missing-owl die-cuts fail Gate 2."""
    from vendor.py.perceptual_validation_gate import _hex_to_lab_vec

    ppm = 3.0
    H, W = 300, 300
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    cv2.ellipse(img, (150, 152), (108, 122), 0, 0, 360, color=(27, 34, 44), thickness=-1)  # #1B222C Charcoal leadwork
    cv2.circle(img, (110, 108), 26, color=(246, 241, 227), thickness=-1)  # #F6F1E3 Warm Ivory face
    cv2.circle(img, (190, 108), 26, color=(246, 241, 227), thickness=-1)
    cv2.circle(img, (110, 108), 15, color=(27, 34, 44), thickness=-1)
    cv2.circle(img, (190, 108), 15, color=(27, 34, 44), thickness=-1)
    cv2.circle(img, (110, 108), 10, color=(230, 165, 50), thickness=-1)   # #E6A532 Amber Gold eyes
    cv2.circle(img, (190, 108), 10, color=(230, 165, 50), thickness=-1)
    img[150:214, 66:104] = (31, 122, 140)   # #1F7A8C Ocean Teal wings
    img[150:214, 196:234] = (31, 122, 140)
    img[156:240, 114:144] = (200, 90, 50)   # #C85A32 Terracotta belly
    img[156:240, 156:186] = (200, 90, 50)

    plan = {
        "mode": "diecut_ornament",
        "focal_subjects": ["stained-glass barn owl"],
        "z_planes": [
            {"z_idx": 0, "role": "charcoal_leadwork", "swatch_name": "Charcoal", "swatch_hex": "#1B222C", "anchor_mode": "base_full", "allow_multipiece": False},
            {"z_idx": 1, "role": "ivory_face", "swatch_name": "Warm Ivory", "swatch_hex": "#F6F1E3", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 2, "role": "teal_wings", "swatch_name": "Ocean Teal", "swatch_hex": "#1F7A8C", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 3, "role": "terracotta_belly", "swatch_name": "Terracotta", "swatch_hex": "#C85A32", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 4, "role": "gold_eyes", "swatch_name": "Amber Gold", "swatch_hex": "#E6A532", "anchor_mode": "frame_anchored", "allow_multipiece": False},
        ],
    }
    res = realize_semantic_layers(
        img, plan, w_mm=100.0, h_mm=100.0, ppm=ppm, mode="diecut_ornament", allow_multipiece_applique=False,
    )
    assert res["adaptation_metrics"].get("diecut_cumulative_aperture_stack") is True

    # Build pre-reorder LayerPeeler reference depth map (old z_planes order) + full barn_owl hero mask
    ad_lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    zp_lab = np.stack([_hex_to_lab_vec(zp["swatch_hex"]) for zp in plan["z_planes"]], axis=0)
    pre_z = np.argmin(np.linalg.norm(ad_lab[:, :, None, :] - zp_lab[None, None, :, :], axis=3), axis=2)
    owl_m = ~((img[:, :, 0] == 255) & (img[:, :, 1] == 255) & (img[:, :, 2] == 255))
    peeler_ref = {
        "reference_depth_map": pre_z.astype(np.float32) / 4.0,
        "z_map": pre_z,
        "focal_heroes": [{
            "name": "barn_owl",
            "target_z_idx": 4,
            "bbox_px": [30, 42, 274, 258],
            "mask": owl_m,
            "glow_mask": np.zeros((H, W), dtype=bool),
        }],
    }

    # 1. Valid reordered cumulative stained-glass owl MUST PASS Gates 1 & 2 (auto-detected without explicit colors!)
    audit_ok = quality_gate.audit_perceptual_fidelity(
        res["masks"], None, peeler_result=peeler_ref, adaptation_plan=plan, adapted_rgb=img,
        mode="diecut_ornament", api_key=None,
    )
    assert audit_ok["metrics"].get("diecut_cumulative_aperture_stack") is True, audit_ok
    assert audit_ok["checks"]["1_depth_order_consistency"] is True, f"Cumulative owl failed Gate 1: {audit_ok}"
    assert audit_ok["checks"]["2_focal_hero_integrity"] is True, f"Cumulative owl failed Gate 2: {audit_ok}"
    assert audit_ok["metrics"]["depth_order"]["order_consistency"] >= 0.90

    # 2. Adversarial collapsed 1-color blank silhouette (all sheets identical -> 1 visible color) MUST FAIL Gate 2 & Gate 1
    collapsed_masks = [res["masks"][0].copy() for _ in res["masks"]]
    plan_cum = dict(plan, diecut_cumulative_aperture_stack=True)
    audit_col = quality_gate.audit_perceptual_fidelity(
        collapsed_masks, None, peeler_result=peeler_ref, adaptation_plan=plan_cum, adapted_rgb=img,
        mode="diecut_ornament", api_key=None,
    )
    assert audit_col["checks"]["2_focal_hero_integrity"] is False, f"Collapsed 1-color die-cut escaped Gate 2: {audit_col}"
    assert audit_col["checks"]["1_depth_order_consistency"] is False, f"Collapsed 1-color die-cut escaped Gate 1: {audit_col}"

    # 3. Adversarial missing/carved-out owl interior MUST FAIL Gate 2
    missing_masks = [m.copy() for m in res["masks"]]
    for m in missing_masks:
        m[75:235, 70:230] = False
    audit_miss = quality_gate.audit_perceptual_fidelity(
        missing_masks, None, peeler_result=peeler_ref, adaptation_plan=plan_cum, adapted_rgb=img,
        mode="diecut_ornament", api_key=None,
    )
    assert audit_miss["checks"]["2_focal_hero_integrity"] is False, f"Missing-owl die-cut escaped Gate 2: {audit_miss}"
    print(
        f"[PASS] W17-B cumulative die-cut owl PASSES Gates 1-2 (order={audit_ok['metrics']['depth_order']['order_consistency']}) "
        f"& collapsed/missing-owl variants FAIL Gate 2"
    )


def test_w17_square_canvas_oval_led_circular_framing_guidance() -> None:
    """W17-B: Square-canvas oval LED & general prompts include symmetrical CIRCLE guidance; rectangular/arch omit it."""
    from concepts import prompt_brief

    sq_led = prompt_brief.optimize_cardstock_prompt(
        "A graceful sea turtle gliding over a layered coral reef canyon",
        mode="led_lightbox",
        frame_shape="oval",
        w_mm=152.4,
        h_mm=152.4,
    )
    assert "perfect symmetrical CIRCLE" in sq_led and "narrow vertical oval" in sq_led, sq_led

    opt_sq = prompt_brief.optimize(
        "6x6 backlit LED lightbox with oval frame of a graceful sea turtle over a coral reef",
        mode="led_lightbox",
    )
    assert opt_sq["parsed_spec"]["frame_shape"] == "oval"
    assert "perfect symmetrical CIRCLE" in opt_sq["optimized_prompt"], opt_sq["optimized_prompt"]

    # Square framed shadowbox with oval frame also receives circular framing guidance
    sq_sb = prompt_brief.optimize_cardstock_prompt(
        "Golden retriever in sunlit meadow",
        mode="shadowbox_framed",
        frame_shape="oval",
        w_mm=203.2,
        h_mm=203.2,
    )
    assert "perfect symmetrical CIRCLE" in sq_sb

    # Negative contrasts: 5x7 rectangular oval (aspect 0.714) and square arch must NOT emit square-circle guidance
    rect_oval = prompt_brief.optimize_cardstock_prompt(
        "Sea turtle over coral reef",
        mode="led_lightbox",
        frame_shape="oval",
        w_mm=127.0,
        h_mm=177.8,
    )
    assert "perfect symmetrical CIRCLE" not in rect_oval
    sq_arch = prompt_brief.optimize_cardstock_prompt(
        "Sea turtle over coral reef",
        mode="led_lightbox",
        frame_shape="arch",
        w_mm=152.4,
        h_mm=152.4,
    )
    assert "perfect symmetrical CIRCLE" not in sq_arch
    print("[PASS] W17-B square-canvas oval LED/shadowbox prompts enforce symmetrical CIRCLE framing (rectangular/arch unaffected)")


def test_w17_gate1_micro_accent_filter_and_gate2_fg_occluded_hero_contiguity() -> None:
    """W17-B: Verify W15-D Gate 1 micro-accent (<0.35% seabird_*) filter and Gate 2 foreground-occluded hero contiguity."""
    from vendor.py.perceptual_validation_gate import (
        _evaluate_depth_order_consistency,
        _evaluate_focal_hero_integrity,
    )

    H, W = 200, 200  # 40,000 px interior canvas; 0.35% = 140 px
    m0 = np.ones((H, W), dtype=bool)
    m1 = np.ones((H, W), dtype=bool)
    m2 = np.zeros((H, W), dtype=bool)
    m2[60:, :] = True
    m3 = np.zeros((H, W), dtype=bool)
    m3[95:165, 35:165] = True  # Solid 1-piece mid-layer cottage hero on L3 (unbroken behind L4!)
    m4 = np.zeros((H, W), dtype=bool)
    m4[155:, :] = True
    m4[85:175, 86:114] = True  # Closer foreground L4 tree/wall cleanly bisecting visible L3 hero into left & right halves!
    layer_masks = [m0, m1, m2, m3, m4]
    z_vis = np.zeros((H, W), dtype=np.int32)
    for k, mk in enumerate(layer_masks):
        z_vis = np.where(mk, k, z_vis)
    ref_depth = z_vis.astype(np.float32) / 4.0

    # Part A: Gate 1 micro-accent filter (< 0.35% seabird_1 inverted behind z=2, plus 0.6% distant_seabirds) -> PASS
    tiny_bird = np.zeros((H, W), dtype=bool)
    tiny_bird[65:75, 20:30] = True  # 100 px = 0.25% < 0.35%
    z_vis_g1 = z_vis.copy()
    z_vis_g1[tiny_bird] = 1  # inverted behind surrounding z=2 collar!
    ambient_flock = np.zeros((H, W), dtype=bool)
    ambient_flock[65:80, 140:156] = True  # 240 px = 0.60% (< 1.5% + matches _AMBIENT_MICRO_ACCENT_RE)
    z_vis_g1[ambient_flock] = 1
    ok_g1, met_g1, def_g1 = _evaluate_depth_order_consistency(
        z_vis_g1,
        5,
        ref_depth,
        [
            {"name": "seabird_1", "target_z_idx": 3, "mask": tiny_bird},
            {"name": "seabird_flock", "target_z_idx": 3, "mask": ambient_flock},
            {"name": "meadow_cottage", "target_z_idx": 3, "mask": m3},
        ],
    )
    assert ok_g1 is True and met_g1["inverted_heroes"] == 0, f"Micro-accents falsely tripped Gate 1: {met_g1} | {def_g1}"

    # Contrast: substantial non-micro hero (>= 0.35%) inverted behind collar MUST still FAIL Gate 1
    big_boat = np.zeros((H, W), dtype=bool)
    big_boat[65:95, 10:50] = True  # 1,200 px = 3.0% >= 0.35%
    z_vis_inv = z_vis.copy()
    z_vis_inv[big_boat] = 1
    ok_inv, met_inv, _ = _evaluate_depth_order_consistency(
        z_vis_inv, 5, ref_depth, [{"name": "wooden_sailboat", "target_z_idx": 3, "mask": big_boat}],
    )
    assert ok_inv is False and met_inv["inverted_heroes"] == 1, f"Substantial inverted hero escaped Gate 1: {met_inv}"

    # Part B: Gate 2 valid foreground-occluded hero contiguity (L3 hero unbroken behind closer L4 occluder) -> PASS
    cottage_hero = [{"name": "meadow_cottage", "target_z_idx": 3, "mask": m3}]
    ok_g2, met_g2, def_g2, _ = _evaluate_focal_hero_integrity(
        z_vis, 5, cottage_hero, layer_masks=layer_masks,
    )
    assert ok_g2 is True and not def_g2, f"Valid L4-occluded solid L3 hero failed Gate 2: {def_g2} | {met_g2}"
    assert met_g2["heroes"][0]["fragment_count"] == 1 and met_g2["heroes"][0]["largest_component_share"] == 1.0

    # Contrast: physically fractured L3 hero split into 2 pieces by a z=1 sky gap MUST FAIL Gate 2
    m3_broken = m3.copy()
    m3_broken[:, 86:114] = False
    z_vis_broken = z_vis.copy()
    z_vis_broken[95:165, 86:114] = 1  # recessed sky gap instead of closer L4 occluder!
    ok_g2_bad, met_g2_bad, _, _ = _evaluate_focal_hero_integrity(
        z_vis_broken, 5, cottage_hero, layer_masks=[m0, m1, m2, m3_broken, m4],
    )
    assert ok_g2_bad is False, f"Physically split hero with sky gap escaped Gate 2: {met_g2_bad}"
    print("[PASS] W17-B W15-D Gate 1 micro-accent (<0.35% seabird_*) filter & Gate 2 L4-occluded hero contiguity verified")


def test_w20_orphan_snow_window_guard_and_sharp_pine_vertex() -> None:
    """W20: punch_backed_windows_multi_layer skips unhosted snow windows while punching enclosed walls; sharp pine apices stay crisp."""
    from shapely.geometry import Polygon
    from vendor.py.hybrid_plane_csg import _condition_peel_necks_mm, punch_backed_windows_multi_layer

    ppm = 5.0
    H, W = 300, 300  # 60x60 mm
    m0 = np.ones((H, W), dtype=bool)
    m1 = np.ones((H, W), dtype=bool)  # Cool winter snow sheet (#C5D5E4)
    m2 = np.zeros((H, W), dtype=bool)
    # Only the lower cabin wall exists on L02; upper dormer wall dropped off L02 leaving bare L01 snow!
    m2[160:270, 60:240] = True

    rgb = np.full((H, W, 3), (0xC5, 0xD5, 0xE4), dtype=np.uint8)
    rgb[42:110, 112:180] = (0x4E, 0x2B, 0x18)   # Dormer trim painted in adapted_rgb (unhosted on L02)
    rgb[60:92, 130:162] = (0xF9, 0xEB, 0xB2)    # Orphan glowing window (6.4x6.4 mm) over bare L01 snow
    rgb[160:270, 60:240] = (0x4E, 0x2B, 0x18)   # Enclosed lower cabin wall (solid on L02)
    rgb[195:227, 130:162] = (0xF9, 0xEB, 0xB2)  # Hosted glowing window (6.4x6.4 mm) enclosed 100% by L02

    plan = {
        "z_planes": [
            {"z_idx": 0, "role": "glowing_windows", "swatch_hex": "#F9EBB2", "anchor_mode": "backed_window"},
            {"z_idx": 1, "role": "winter_snow", "swatch_hex": "#C5D5E4", "anchor_mode": "frame_anchored"},
            {"z_idx": 2, "role": "cabin_wall", "swatch_hex": "#4E2B18", "anchor_mode": "frame_anchored"},
        ]
    }
    punched, log = punch_backed_windows_multi_layer(
        [m0, m1, m2], ["#F9EBB2", "#C5D5E4", "#4E2B18"], rgb, plan, ppm=ppm, pad_px=0,
    )
    assert len(log) == 1, f"Expected exactly 1 enclosed architectural window punched, got {log}"
    assert bool(punched[1][211, 146]) is False and bool(punched[2][211, 146]) is False, (
        "Enclosed architectural cabin window was not punched through L01+L02!"
    )
    assert bool(punched[1][76, 146]) is True, "Unhosted orphan snow window was wrongly punched through bare snow!"

    # Sharp ~47 deg convex pine apex on broad base stays crisp while thin 0.4mm dangling whisker is pruned
    pine = Polygon([
        (0.0, 0.0), (14.0, 0.0), (14.0, 4.8), (17.5, 4.8), (17.5, 5.2), (14.0, 5.2),
        (14.0, 10.0), (7.0, 26.0), (0.0, 10.0),
    ])
    plain_opened = pine.buffer(-0.6).buffer(0.6)
    cond = _condition_peel_necks_mm(pine, min_neck_mm=1.2, min_island_mm2=2.0, allow_applique_islands=False)
    assert (26.0 - float(plain_opened.bounds[3])) > 0.85, "Plain opening should significantly blunt sharp pine apex"
    assert (26.0 - float(cond.bounds[3])) <= 0.15, f"Sharp pine apex was blunted: ymax={cond.bounds[3]:.2f}"
    assert float(cond.bounds[2]) <= 14.2, f"Thin 0.4mm dangling whisker survived conditioning: xmax={cond.bounds[2]:.2f}"
    print(
        f"[PASS] W20 orphan snow window skipped & enclosed cabin window punched; "
        f"sharp pine apex retained (ymax={cond.bounds[3]:.2f}mm, whisker pruned xmax={cond.bounds[2]:.2f}mm)"
    )


def test_w20_diecut_eyelet_neck_gate1_and_dual_balloon_retention() -> None:
    """W20: 06-style L00-only eyelet-neck trims cleanly for Gate 1 (>=0.85) & dual floating heroes retain both pieces on allow_multipiece=True."""
    from vendor.py.perceptual_validation_gate import _trim_ornament_top_eyelet

    # Part A: 06-style die-cut ornament with L00-only welded top hanging eyelet + solid neck
    H_art, W_art = 240, 240
    art_rgb = np.full((H_art, W_art, 3), 255, dtype=np.uint8)
    cv2.circle(art_rgb, (120, 120), 105, color=(27, 42, 74), thickness=-1)      # z=0 Midnight Navy base (top y=15)
    cv2.circle(art_rgb, (120, 120), 96, color=(34, 124, 136), thickness=-1)     # z=1 Ocean Teal mid (top y=24)
    cv2.circle(art_rgb, (120, 135), 48, color=(235, 122, 45), thickness=-1)     # z=2 Tangerine hero

    pad_top = 24
    H_full, W_full = H_art + pad_top, W_art
    m0 = np.zeros((H_full, W_full), dtype=bool)
    m1 = np.zeros((H_full, W_full), dtype=bool)
    m2 = np.zeros((H_full, W_full), dtype=bool)
    cv2.circle(m0.view(np.uint8), (120, 120 + pad_top), 105, 1, -1)             # top y=39
    cv2.circle(m1.view(np.uint8), (120, 120 + pad_top), 96, 1, -1)              # top y=48 (upper_y0=48)
    cv2.circle(m2.view(np.uint8), (120, 135 + pad_top), 48, 1, -1)
    # Weld L00-only top eyelet boss (r_out=12, bore r=5 at y=16 -> bore bottom y=21) + solid neck y=21..42
    cv2.circle(m0.view(np.uint8), (120, 16), 12, 1, -1)
    m0[21:42, 113:127] = True
    cv2.circle(m0.view(np.uint8), (120, 16), 5, 0, -1)

    upper_m = m1 | m2
    trimmed = _trim_ornament_top_eyelet(m0, upper_mask=upper_m)
    assert not trimmed[:38, :].any(), "Top eyelet boss + solid neck were not trimmed!"
    ref_z = np.zeros((H_art, W_art), dtype=np.int32)
    ref_z[np.all(art_rgb == (34, 124, 136), axis=2)] = 1
    ref_z[np.all(art_rgb == (235, 122, 45), axis=2)] = 2
    hero_m = (ref_z == 2)
    peeler_orn = {
        "reference_depth_map": ref_z.astype(np.float32) / 2.0,
        "z_map": ref_z,
        "focal_heroes": [{"name": "sun_emblem", "target_z_idx": 2, "mask": hero_m, "glow_mask": np.zeros_like(hero_m)}],
    }
    plan_orn = {
        "mode": "diecut_ornament",
        "focal_subjects": ["sun emblem ornament"],
        "z_planes": [
            {"z_idx": 0, "role": "base_halo", "swatch_hex": "#1B2A4A", "anchor_mode": "base_full"},
            {"z_idx": 1, "role": "mid_horizon", "swatch_hex": "#227C88", "anchor_mode": "frame_anchored"},
            {"z_idx": 2, "role": "sun_emblem", "swatch_hex": "#EB7A2D", "anchor_mode": "frame_anchored"},
        ],
    }
    audit_orn = quality_gate.audit_perceptual_fidelity(
        [m0, m1, m2], None, peeler_result=peeler_orn, adaptation_plan=plan_orn,
        adapted_rgb=art_rgb, mode="diecut_ornament", api_key=None,
    )
    ord_cons = float(audit_orn["metrics"]["depth_order"]["order_consistency"])
    assert audit_orn["checks"]["1_depth_order_consistency"] is True and ord_cons >= 0.85, (
        f"06-style eyelet-neck Gate 1 failed alignment: {audit_orn}"
    )

    # Part B: Dual floating hot-air balloons retained on allow_multipiece_applique=True (2 pieces, touches==0)
    ppm_b = 5.0
    Hb, Wb = 500, 500
    img_b = np.zeros((Hb, Wb, 3), dtype=np.uint8)
    img_b[:350, :] = (124, 195, 200)   # z=1 Soft Sky Teal (#7CC3C8)
    img_b[350:, :] = (79, 154, 73)     # z=2 Meadow Green hills (#4F9A49)
    cv2.circle(img_b, (150, 170), 48, color=(200, 35, 44), thickness=-1)  # Left balloon (#C8232C)
    cv2.circle(img_b, (350, 190), 44, color=(200, 35, 44), thickness=-1)  # Right balloon (#C8232C)

    plan_b = {
        "focal_subjects": ["two floating hot-air balloons"],
        "z_planes": [
            {"z_idx": 0, "role": "sun_backing", "swatch_name": "Pale Butter", "swatch_hex": "#F9EBB2", "anchor_mode": "base_full", "allow_multipiece": False},
            {"z_idx": 1, "role": "sky", "swatch_name": "Soft Sky Teal", "swatch_hex": "#7CC3C8", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 2, "role": "rolling_hills", "swatch_name": "Meadow Green", "swatch_hex": "#4F9A49", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 3, "role": "dual_balloons", "swatch_name": "Crimson", "swatch_hex": "#C8232C", "anchor_mode": "centered_foam_hero", "allow_multipiece": False},
        ],
    }
    peeler_b_payload = {
        "horizon_y_1000": 700,
        "focal_heroes": [
            {
                "name": "left_hot_air_balloon", "target_z_idx": 3,
                "bbox_1000": [220, 180, 460, 420],
                "polygon_1000": [[180, 220], [420, 220], [420, 460], [180, 460]],
                "keep_z0_glow_cutouts": False, "anchor_edge": "floating",
            },
            {
                "name": "right_hot_air_balloon", "target_z_idx": 3,
                "bbox_1000": [270, 580, 490, 820],
                "polygon_1000": [[580, 270], [820, 270], [820, 490], [580, 490]],
                "keep_z0_glow_cutouts": False, "anchor_edge": "floating",
            },
        ],
        "depth_regions": [
            {"role": "sky", "target_z_idx": 1, "region_kind": "sky", "bbox_1000": [0, 0, 700, 1000], "polygon_1000": [[0, 0], [1000, 0], [1000, 700], [0, 700]]},
            {"role": "hills", "target_z_idx": 2, "region_kind": "foreground", "bbox_1000": [700, 0, 1000, 1000], "polygon_1000": [[0, 700], [1000, 700], [1000, 1000], [0, 1000]]},
        ],
    }
    tr_b = httpx.MockTransport(
        lambda _r: httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps(peeler_b_payload)}]}}]})
    )
    peeled_b = peel_semantic_depth_map(img_b, plan_b, api_key="test-key-1234", transport=tr_b)
    res_mp = realize_semantic_layers(
        img_b, plan_b, w_mm=110.0, h_mm=110.0, ppm=ppm_b,
        mode="shadowbox_framed", allow_multipiece_applique=True, peeler_result=peeled_b,
    )
    c_idx = res_mp["colors"].index("#C8232C")
    c_mask = res_mp["masks"][c_idx] > 0
    assert quality_gate.count_layer_pieces(c_mask) == 2, f"Expected both balloons retained (2 pieces), got {quality_gate.count_layer_pieces(c_mask)}"
    assert res_mp["bondings"][c_idx] == "FLAT_GLUE"
    assert not (c_mask[0, :].any() or c_mask[-1, :].any() or c_mask[:, 0].any() or c_mask[:, -1].any()), (
        "Dual floating balloons grew an outer border bridge!"
    )
    res_single = realize_semantic_layers(
        img_b, plan_b, w_mm=110.0, h_mm=110.0, ppm=ppm_b,
        mode="shadowbox_framed", allow_multipiece_applique=False, peeler_result=peeled_b,
    )
    c_idx_s = res_single["colors"].index("#C8232C")
    assert quality_gate.count_layer_pieces(res_single["masks"][c_idx_s]) == 1
    print(f"[PASS] W20 die-cut eyelet-neck Gate 1 (order={ord_cons:.3f}>=0.85) & dual floating balloons retained (2 pcs vs 1)")


def test_w20_led_dark_sky_hanging_stub_eliminated() -> None:
    """W20: led_lightbox_v2 eliminates upper dark-sky hanging ceiling stubs & dark upper-sky overhangs cleanly."""
    from vendor.py.led_lightbox_v2 import _ground_or_prune_hanging_vertical_stalks, decompose_led_lightbox_v2

    # Part A: Direct stalk-pruner eliminates mid-air ceiling hanging stub while keeping grounded lower terrain intact
    ppm = 5.0
    pad = 25
    H, W = 600, 600  # 120x120 mm
    rim = pad + 23
    m_stub = np.zeros((H, W), dtype=bool)
    m_stub[:rim, :] = m_stub[H - rim:, :] = m_stub[:, :rim] = m_stub[:, W - rim:] = True
    m_stub[460:, :] = True                # Solid grounded lower terrain
    m_stub[rim:105, rim:W - rim] = True   # Upper dark-sky canopy mass attached to top rim
    m_stub[105:175, 290:310] = True       # 4.0mm wide x 14.0mm tall hanging mid-air stub (terminates 57mm above ground)

    fixed_m = _ground_or_prune_hanging_vertical_stalks(m_stub, ppm=ppm, pad_px=pad)
    assert not fixed_m[120:170, 290:310].any(), "Upper dark-sky hanging stub survived stalk pruning!"
    assert bool(fixed_m[500, 300]) is True, "Grounded lower terrain was damaged!"

    # Part B: End-to-end decompose_led_lightbox_v2 clears upper dark-sky overhang/stub above full moon on foreground sheets
    Hi, Wi = 480, 480
    img = np.full((Hi, Wi, 3), 185, dtype=np.uint8)
    img[:170, :] = 62                                     # Dark upper twilight sky (score ~0.75 < 0.80)
    img[110:215, 232:248] = 56                            # Narrow hanging dark-sky stalactite stub
    cv2.circle(img, (240, 125), 54, (248, 248, 248), -1)  # Bright circular full moon in upper sky
    img[275:370, :] = 112                                 # Midground ridge
    img[365:, :] = 18                                     # Dark foreground hills
    # Grounded foreground conifer spire on left rising from bottom hills
    cv2.fillPoly(img, [np.array([[100, 200], [150, 380], [50, 380]], dtype=np.int32)], (16, 16, 16))

    out = decompose_led_lightbox_v2(
        img, outer_w_mm=120.0, outer_h_mm=120.0, max_interior_layers=5, pad_mm=5.0, ppm=4.0,
    )
    masks_led = out["masks"]
    assert len(masks_led) >= 4, f"Expected >=4 LED luminance strata, got {len(masks_led)}"
    top_m = masks_led[-1]
    p_l = int(out["pad_px"])
    # Upper-sky interior above moon center MUST stay clear on foreground sheet (no dark-sky hanging overhang/stub!)
    assert not top_m[p_l + 55:p_l + 145, p_l + 200:p_l + 280].any(), (
        "Foreground LED sheet retained a dark-sky hanging stub/overhang above the moon!"
    )
    assert bool(top_m[p_l + 410, p_l + 240]) is True, "Foreground LED bottom hills lost!"
    print(f"[PASS] W20 LED dark-sky hanging stub pruned & {len(masks_led)}-layer moon lightbox cleared upper sky cleanly")


def test_w22_flat_glue_never_buries_behind_intermediate_foam_layer() -> None:
    """W22: FLAT_GLUE L04/L05 never picks L01 behind overlapping L02/L03 FOAM_TAPE (0 buried px) & oval inset floor >=0.84."""
    from concepts import assembly_guide, scene_adapter

    ppm = 5.0
    H, W = 500, 500  # 100x100 mm
    pad = 50         # 10.0 mm outer frame rabbet so all framed sheets stay genuine FOAM_TAPE
    border = np.zeros((H, W), dtype=bool)
    border[:pad, :] = border[-pad:, :] = border[:, :pad] = border[:, -pad:] = True

    m0 = np.ones((H, W), dtype=bool)                      # L00 Base (z=0.25)
    m1 = np.ones((H, W), dtype=bool)                      # L01 Foam sky (z=1.30, host=0)
    m1[70:115, 225:275] = False                           # Small luminous sun aperture
    m2 = border.copy(); m2[140:, :] = True                # L02 Foam foliage (z=2.35, host=1)
    m3 = border.copy(); m3[220:, 220:] = True             # L03 Foam hero body (z=3.40, host=2)

    # L04 (08-style): L01 covers 100% (>=80%), L02 covers ~75% (>=15%), L03 covers 0% -> MUST pick host=L02 (NEVER L01!)
    m4 = np.zeros((H, W), dtype=bool)
    m4[75:115, 85:130] = True                             # Small bloom over L01-only
    m4[175:265, 80:165] = True                            # Large hibiscus over L02
    m4[295:375, 90:175] = True                            # Second hibiscus over L02

    # L05 (11-style): L01 covers 100%, L02 covers 100%, L03 covers ~68% (>=15%) -> MUST pick host=L03 (NEVER L01 or L02!)
    m5 = np.zeros((H, W), dtype=bool)
    m5[155:195, 85:125] = True                            # Medallion on L02
    m5[155:195, 345:385] = True                           # Medallion on L02
    m5[245:330, 265:350] = True                           # Central crest medallion on L03
    m5[345:410, 290:360] = True                           # Lower crest medallion on L03

    m6 = border.copy()                                    # L06 Outer frame bezel
    masks = [m0, m1, m2, m3, m4, m5, m6]
    colors = ["#F9EBB2", "#92CFC5", "#1B432C", "#156B70", "#C8232C", "#D4A94E", "#EFE3C8"]
    bondings = ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE", "FLAT_GLUE", "FLAT_GLUE", "FOAM_TAPE"]

    placements, eff_bond, _, _, _ = assembly_guide.plan_foam(
        masks, colors, bondings, ppm=ppm, has_frame=True, multipiece_layer_indices=[4, 5],
    )
    z_mm = assembly_guide._extract_layer_z_mm(placements, eff_bond, len(masks))
    assert eff_bond[1] == "FOAM_TAPE" and eff_bond[2] == "FOAM_TAPE" and eff_bond[3] == "FOAM_TAPE", (
        f"Expected L01-L03 FOAM_TAPE, got {eff_bond}"
    )

    h4 = placements[4]["mount_host_layer"]
    h5 = placements[5]["mount_host_layer"]
    assert h4 == 2 and z_mm[h4] >= z_mm[2] and z_mm[4] > z_mm[2], (
        f"L04 FLAT_GLUE buried behind L02! host={h4}, z_mm={z_mm}"
    )
    assert h5 == 3 and z_mm[h5] >= z_mm[3] >= z_mm[2] and z_mm[5] > z_mm[3] > z_mm[2], (
        f"L05 FLAT_GLUE buried behind L02/L03! host={h5}, z_mm={z_mm}"
    )
    assert int(placements[4]["foam_over_air_px"]) == 0 and int(placements[5]["foam_over_air_px"]) == 0
    buried_4 = sum(int((m4 & masks[j]).sum()) for j in range(4) if z_mm[j] > z_mm[4])
    buried_5 = sum(int((m5 & masks[j]).sum()) for j in range(5) if z_mm[j] > z_mm[5])
    assert buried_4 == 0 and buried_5 == 0, f"Found buried FLAT_GLUE px: L04={buried_4}, L05={buried_5}"

    # Verify W22 oval safe-inset floor (0.84) & 5% breathing margin preserve perimeter lily pads
    assert abs(scene_adapter.APERTURE_OVAL_BREATHING_FRAC - 0.05) <= 1e-6
    im_ov = np.full((256, 256, 3), (21, 67, 96), dtype=np.uint8)
    cv2.circle(im_ov, (44, 44), 26, (200, 50, 108), -1)  # Corner lotus straddling oval rim
    _, _, info_ov = scene_adapter._apply_aperture_safe_inset_if_clipped(
        im_ov,
        {"z_planes": [{"z_idx": 0, "swatch_hex": "#154360"}, {"z_idx": 1, "swatch_hex": "#C8326C"}]},
        frame_shape="oval",
        frame_border_mm=13.2,
        w_mm=152.4,
        h_mm=152.4,
    )
    assert info_ov["applied"] is True and float(info_ov["scale"]) >= 0.84, f"Oval inset fell below 0.84 floor: {info_ov}"
    print(
        f"[PASS] W22 FLAT_GLUE anti-Z-inversion verified (L04->L{h4:02d} z={z_mm[4]:.2f}mm, "
        f"L05->L{h5:02d} z={z_mm[5]:.2f}mm, 0 buried px) & oval inset floor={info_ov['scale']}"
    )


def test_w23a_edit_preserves_cubic_bezier_baseline_and_svg_parity() -> None:
    """W23-A [R2#4]: Fast follow-up edits share the cubic Bezier baseline upgrade -> 0-byte SVG parity with fresh generate."""
    import threading
    from unittest.mock import patch

    from concepts import cricut_exporter
    from contracts import GenerationCancelledError
    from engine.editor import apply_followup_edit
    from engine.orchestrator import upgrade_cubic_baseline_ctx
    from engine.pipeline import generate_project
    from qa.wasm_runner import run_wasm_single

    # 1) Verify cancellation propagates out of upgrade_cubic_baseline_ctx without being swallowed
    ev_cancel = threading.Event()
    ev_cancel.set()
    try:
        upgrade_cubic_baseline_ctx({"masks": [np.ones((20, 20), dtype=bool)]}, cancel_event=ev_cancel)
        raise AssertionError("Expected GenerationCancelledError when cancel_event is set!")
    except GenerationCancelledError:
        pass

    # 2) Compact 100x120 mm organic-curve cardstock scene: edited scalloped/mandala -> arch/botanical == fresh arch/botanical (0-byte diff)
    H, W = 360, 300
    img = np.full((H, W, 3), (27, 42, 74), dtype=np.uint8)  # #1B2A4A Midnight Navy sky
    cv2.circle(img, (150, 130), 48, (229, 180, 75), -1)     # #E5B44B Honey Gold moon
    cv2.ellipse(img, (85, 310), (170, 125), 0, 0, 360, (34, 124, 136), -1)   # #227C88 Teal mid hill
    cv2.ellipse(img, (235, 345), (175, 115), 0, 0, 360, (217, 107, 82), -1)  # #D96B52 Terracotta fore hill

    with tempfile.TemporaryDirectory(prefix="cs_w23a_parity_") as td:
        orn_sc = generate_project(
            img_rgb=img,
            spec=CraftSpec(
                prompt="100x120mm scalloped mandala hills shadowbox",
                mode="shadowbox_framed",
                w_mm=100.0,
                h_mm=120.0,
                frame_shape="scalloped",
                filigree_style="mandala",
                max_layers=6,
                converter_id="ornate_interior",
            ),
            projects_dir=td,
            wasm_audit_fn=run_wasm_single,
        )
        assert orn_sc.qa_overall == "PASS" and orn_sc.wasm_pass, f"orn_sc failed: {orn_sc}"
        svg_sc = (Path(td) / orn_sc.project_id / "cricut_joy_xtra.svg").read_text(encoding="utf-8")

        orn_ed = apply_followup_edit(
            Path(td) / orn_sc.project_id,
            "Change to arch frame, add botanical filigree",
            run_wasm_single,
        )
        assert orn_ed.qa_overall == "PASS" and orn_ed.wasm_pass and orn_ed.qa_score == "10/10", f"orn_ed failed: {orn_ed}"
        assert orn_ed.spec["frame_shape"] == "arch" and orn_ed.spec["filigree_style"] == "botanical"

        orn_fr = generate_project(
            img_rgb=img,
            spec=CraftSpec(
                prompt="100x120mm arch botanical hills shadowbox",
                mode="shadowbox_framed",
                w_mm=100.0,
                h_mm=120.0,
                frame_shape="arch",
                filigree_style="botanical",
                max_layers=6,
                converter_id="ornate_interior",
            ),
            projects_dir=td,
            wasm_audit_fn=run_wasm_single,
        )
        assert orn_fr.qa_overall == "PASS" and orn_fr.wasm_pass and orn_fr.qa_score == "10/10", f"orn_fr failed: {orn_fr}"

        p_ed = Path(td) / orn_ed.project_id / "cricut_joy_xtra.svg"
        p_fr = Path(td) / orn_fr.project_id / "cricut_joy_xtra.svg"
        svg_ed = p_ed.read_text(encoding="utf-8")
        svg_fr = p_fr.read_text(encoding="utf-8")
        assert svg_ed != svg_sc, "Edit SVG did not reflect arch/botanical change!"
        assert svg_ed == svg_fr, f"Edited ornate_interior SVG diverged from fresh ({len(svg_ed)} vs {len(svg_fr)} bytes)!"

        adv_ed = cricut_exporter.advise_cut(p_ed, [s["swatch_hex"] for s in orn_ed.swatches], 100.0, 120.0)
        deg_ed = quality_gate.inspect_svg_cubic_degradation(p_ed, min_line_segs=60, min_ratio=0.35)
        assert adv_ed["cubic_bezier_ratio"] >= 0.35 and not deg_ed, (
            f"Expected smooth cubic Bezier edit SVG, got ratio={adv_ed['cubic_bezier_ratio']}, deg={deg_ed}"
        )

        # 3) Verify monotonic rollback guard preserves pre-upgrade SVG when cubic vectorization raises
        with patch("engine.orchestrator._populate_cubic_vector_paths_pt", side_effect=RuntimeError("boom")):
            orn_rb = apply_followup_edit(
                Path(td) / orn_fr.project_id,
                "Switch to Midnight Gold pack",
                run_wasm_single,
            )
            assert orn_rb.qa_overall == "PASS" and orn_rb.wasm_pass, f"Rollback failed QA: {orn_rb}"

    print(
        f"[PASS] W23-A [R2#4] edit/fresh 0-byte SVG parity ({len(svg_ed)} bytes, "
        f"cubic_ratio={adv_ed['cubic_bezier_ratio']}, deg={deg_ed}) & rollback verified"
    )


def test_w28_5_shadowbox_greeting_plaque_excluded_from_check9_gamut() -> None:
    """W28.5-B: Welded shadowbox greeting plaque + letters do not inflate Check 9 dE while mismatched/collapsed scenes still fail."""
    from concepts import assembly_guide, cricut_exporter, layer_stack, mat_frame

    ppm = 4.0
    w_mm, h_mm = 127.0, 177.8
    H, W = int(round(h_mm * ppm)), int(round(w_mm * ppm))
    pad = int(round(5.0 * ppm))
    ih, iw = H - 2 * pad, W - 2 * pad

    # Paint crisp flat-swatch adapted_rgb (Deep Pine backdrop with blank lower 22% reserved for greeting plaque)
    c_bg = (0x18, 0x36, 0x26)    # #183626 Deep Pine
    c_pine = (0x4F, 0x9A, 0x49)  # #4F9A49 Meadow Green
    c_red = (0xC8, 0x23, 0x2C)   # #C8232C Crimson
    c_gold = (0xE5, 0xB4, 0x4B)  # #E5B44B Honey Gold
    c_ivo = (0xF6, 0xF1, 0xE3)   # #F6F1E3 Warm Ivory

    adapted = np.full((ih, iw, 3), c_bg, dtype=np.uint8)
    # Upper arching pine boughs
    adapted[:int(0.24 * ih), :] = c_pine
    # Three bold Christmas baubles in upper-middle 65% (leaving bottom 25% pure blank Deep Pine!)
    baubles = [
        (int(0.26 * iw), int(0.45 * ih), int(0.11 * iw)),
        (int(0.50 * iw), int(0.42 * ih), int(0.14 * iw)),
        (int(0.74 * iw), int(0.45 * ih), int(0.11 * iw)),
    ]
    for cx, cy, r in baubles:
        cv2.circle(adapted, (cx, cy), r, c_red, -1)
        cv2.circle(adapted, (cx, cy), max(6, int(0.55 * r)), c_gold, -1)
        cv2.circle(adapted, (cx, cy), max(4, int(0.28 * r)), c_ivo, -1)

    # Build matching 5-layer interior cardstock stack (L00..L04) on padded (H, W) canvas
    m0 = np.ones((H, W), dtype=bool)
    m1 = np.zeros((H, W), dtype=bool)
    m1[:pad, :] = m1[-pad:, :] = m1[:, :pad] = m1[:, -pad:] = True
    m1[pad:pad + int(0.24 * ih), pad:pad + iw] = True
    m2 = np.zeros((H, W), dtype=bool)
    m3 = np.zeros((H, W), dtype=bool)
    m4 = np.zeros((H, W), dtype=bool)
    for cx, cy, r in baubles:
        cv2.circle(m2.view(np.uint8), (pad + cx, pad + cy), r, 1, -1)
        cv2.circle(m3.view(np.uint8), (pad + cx, pad + cy), max(6, int(0.55 * r)), 1, -1)
        cv2.circle(m4.view(np.uint8), (pad + cx, pad + cy), max(4, int(0.28 * r)), 1, -1)

    art_masks = [m0, m1, m2, m3, m4]
    art_colors = ["#183626", "#4F9A49", "#C8232C", "#E5B44B", "#F6F1E3"]
    art_bondings = ["BASE_SHEET", "FOAM_TAPE", "FLAT_GLUE", "FLAT_GLUE", "FLAT_GLUE"]

    # Baseline framed stack WITHOUT greeting plaque (3 scalloped MatFrame layers -> frame_tail=3)
    f_hex = mat_frame.resolve_frame_hexes("Custom_72_Swatch", 2, "none")
    base_f_masks, base_f_cols, _, _ = mat_frame.apply_frame(
        art_masks, art_colors, art_bondings, ppm, pad,
        shape="scalloped", n_bevel_steps=2, frame_swatch_hexes=f_hex,
    )
    de_base = quality_gate._compute_source_fg_de(
        base_f_masks, base_f_cols, adapted, pad_px=pad, frame_tail=3, ppm=ppm, mode="shadowbox_framed",
    )
    assert de_base is not None
    assert de_base["focal_gamut_dE"] < 2.0 and de_base["n_interior"] == 5

    # Weld high-contrast synthetic "MERRY CHRISTMAS" plaque + cut letters onto the blank lower dark-green zone
    b_res = layer_stack.weld_banner(
        art_masks, art_colors, art_bondings, ppm, w_mm, h_mm, "MERRY CHRISTMAS",
        enable_pen_accents=False, mode="shadowbox_framed", frame_shape="scalloped", pad_px=pad,
    )
    plq_idx = int(b_res["plaque_layer_idx"])
    txt_idx = int(b_res["text_layer_idx"])
    assert (plq_idx, txt_idx) == (5, 6)

    f_masks, f_cols, f_bonds, _ = mat_frame.apply_frame(
        b_res["masks"], b_res["colors"], b_res["bondings"], ppm, pad,
        shape="scalloped", n_bevel_steps=2, frame_swatch_hexes=f_hex,
    )
    mp_idxs = [2, 3, 4, txt_idx]
    placements, eff_bond, _, cols_72, lnames = assembly_guide.plan_foam(
        f_masks, f_cols, f_bonds, ppm, has_frame=True, multipiece_layer_indices=mp_idxs,
    )

    # 1) Control with exclusion disabled (custom_text=""): proves synthetic plaque WOULD heavily inflate focal_gamut_dE!
    de_unexcl = quality_gate._compute_source_fg_de(
        f_masks, cols_72, adapted, pad_px=pad, frame_tail=3, ppm=ppm,
        mode="shadowbox_framed", placements=placements, custom_text="",
    )
    assert de_unexcl is not None
    assert de_unexcl["shadowbox_banner_excluded_layers"] == []
    assert float(de_unexcl["focal_gamut_dE"]) >= float(de_base["focal_gamut_dE"]) + 1.5, (
        f"Expected synthetic plaque to inflate unexcluded focal_gamut_dE, got base={de_base['focal_gamut_dE']} vs {de_unexcl['focal_gamut_dE']}"
    )
    assert float(de_unexcl["source_gamut_dE"]) >= float(de_base["source_gamut_dE"]) + 4.0, (
        f"Expected synthetic plaque to inflate unexcluded source_gamut_dE, got base={de_base['source_gamut_dE']} vs {de_unexcl['source_gamut_dE']}"
    )

    # 2) Auto-detect (live pipeline signature) + explicit custom_text + banner_layers + is_text_banner metadata all exclude [5, 6]
    de_auto = quality_gate._compute_source_fg_de(
        f_masks, cols_72, adapted, pad_px=pad, frame_tail=3, ppm=ppm,
        mode="shadowbox_framed", placements=placements,
    )
    de_expl = quality_gate._compute_source_fg_de(
        f_masks, cols_72, adapted, pad_px=pad, frame_tail=3, ppm=ppm,
        mode="shadowbox_framed", placements=placements, custom_text="MERRY CHRISTMAS",
    )
    de_bl = quality_gate._compute_source_fg_de(
        f_masks, cols_72, adapted, pad_px=pad, frame_tail=3, ppm=ppm,
        mode="shadowbox_framed", banner_layers=[plq_idx, txt_idx],
    )
    pl_meta = [dict(pl) for pl in placements]
    pl_meta[plq_idx]["is_text_banner"] = True
    pl_meta[txt_idx]["is_text_banner"] = True
    de_meta = quality_gate._compute_source_fg_de(
        f_masks, cols_72, adapted, pad_px=pad, frame_tail=3, ppm=ppm,
        mode="shadowbox_framed", placements=pl_meta,
    )
    for tag, res in (("auto", de_auto), ("explicit", de_expl), ("banner_layers", de_bl), ("metadata", de_meta)):
        assert res is not None, f"{tag} returned None"
        assert res["shadowbox_banner_excluded_layers"] == [5, 6], f"{tag} excluded={res['shadowbox_banner_excluded_layers']}"
        assert res["n_interior"] == 5, f"{tag} n_interior={res['n_interior']}"
        assert float(res["focal_gamut_dE"]) <= float(de_base["focal_gamut_dE"]) + 0.5, (
            f"{tag} focal_gamut_dE inflated: {res['focal_gamut_dE']} vs base {de_base['focal_gamut_dE']}"
        )
        assert float(res["source_gamut_dE"]) <= float(de_base["source_gamut_dE"]) + 0.5

    # 3) Full quality_gate.certify: matched scene PASSES Check 9; mismatched scene & collapsed scene STILL FAIL Check 9!
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        comp = cricut_exporter.compile_svg(
            f_masks, cols_72, lnames, eff_bond, [], ppm, w_mm, h_mm,
            tdp / "_raw.svg", tdp / "cricut_joy_xtra.svg",
        )
        svg_p = Path(comp["svg_path"])
        mock_wasm = {
            "id": "w28_5_plaque",
            "layers": len(f_masks),
            "mats": len(f_masks),
            "pen": 0,
            "scale_err_mm": 0.0,
            "svg_kb": round(svg_p.stat().st_size / 1024.0, 1),
            "pass": True,
        }
        qa_ok = quality_gate.certify(
            svg_p, placements, maxP=1, target_w_mm=w_mm, target_h_mm=h_mm,
            layers=len(f_masks), expect_pen=0, wasm_row=mock_wasm, masks=f_masks,
            ppm=ppm, pinned_tail=0, frame_tail=3, colors=cols_72,
            source_rgb=adapted, adapted_rgb=adapted, pad_px=pad,
            mode="shadowbox_framed", max_layers=10,
            allow_multipiece_applique=True, multipiece_layer_indices=mp_idxs,
        )["qa"]
        assert qa_ok["checks"]["9_palette_swatches"] is True, f"Matched plaque scene failed Check 9: {qa_ok['metrics']}"
        assert qa_ok["metrics"]["shadowbox_banner_excluded_layers"] == [5, 6]
        assert qa_ok["metrics"]["n_interior_layers"] == 5
        assert float(qa_ok["metrics"]["eff_focal_de"]) <= 2.5

        # Mismatched scene colors (plaque still excluded, scene artwork badly mismatched -> MUST FAIL Check 9!)
        bad_cols = list(cols_72)
        bad_cols[0] = "#F9EBB2"  # Pale Butter instead of Deep Pine
        bad_cols[1] = "#C8326C"  # Magenta instead of Meadow Green
        bad_cols[2] = "#1B2A4A"  # Midnight Navy instead of Crimson
        qa_bad = quality_gate.certify(
            svg_p, placements, maxP=1, target_w_mm=w_mm, target_h_mm=h_mm,
            layers=len(f_masks), expect_pen=0, wasm_row=mock_wasm, masks=f_masks,
            ppm=ppm, pinned_tail=0, frame_tail=3, colors=bad_cols,
            source_rgb=adapted, adapted_rgb=adapted, pad_px=pad,
            mode="shadowbox_framed", max_layers=10,
            allow_multipiece_applique=True, multipiece_layer_indices=mp_idxs,
        )["qa"]
        assert qa_bad["checks"]["9_palette_swatches"] is False, f"Mismatched scene escaped Check 9: {qa_bad['metrics']}"
        assert qa_bad["metrics"]["shadowbox_banner_excluded_layers"] == [5, 6]
        assert float(qa_bad["metrics"]["eff_focal_de"]) > 38.0

        # Collapsed single-color scene WITH synthetic plaque -> interior_unique_colors == 1 & MUST FAIL Check 9!
        collapsed_cols = ["#183626"] * 5 + list(cols_72[5:])
        qa_col = quality_gate.certify(
            svg_p, placements, maxP=1, target_w_mm=w_mm, target_h_mm=h_mm,
            layers=len(f_masks), expect_pen=0, wasm_row=mock_wasm, masks=f_masks,
            ppm=ppm, pinned_tail=0, frame_tail=3, colors=collapsed_cols,
            source_rgb=adapted, adapted_rgb=adapted, pad_px=pad,
            mode="shadowbox_framed", max_layers=10,
            allow_multipiece_applique=True, multipiece_layer_indices=mp_idxs,
        )["qa"]
        assert qa_col["checks"]["9_palette_swatches"] is False, f"Collapsed scene escaped Check 9: {qa_col['metrics']}"
        assert qa_col["metrics"]["interior_unique_colors"] == 1

    print(
        f"[PASS] W28.5-B shadowbox greeting plaque excluded from Check 9 "
        f"(unexcl focal={de_unexcl['focal_gamut_dE']} -> excl={de_auto['focal_gamut_dE']}, "
        f"mismatched={qa_bad['metrics']['eff_focal_de']} FAIL, collapsed uniq=1 FAIL)"
    )


def test_flat_art_diecut_gate1_and_stencil_cutout_vlm_context() -> None:
    """Verify flat-art v8_peel_hardened die-cut excludes L00/L01 halos in Gate 1 & propagates stencil_cutout rules to VLMs."""
    H, W = 240, 200
    # L00 + L01 offset halos + L02..L05 support-ordered color layers (light upper rocket/face, dark/warm lower flame)
    m0 = np.zeros((H, W), dtype=bool)
    cv2.circle(m0.view(np.uint8), (100, 100), 82, 1, -1)
    m0[180:220, 40:160] = True  # welded bottom banner skirt
    m1 = np.zeros((H, W), dtype=bool)
    cv2.circle(m1.view(np.uint8), (100, 100), 74, 1, -1)
    m1[185:215, 45:155] = True  # inner banner backing
    m2 = np.zeros((H, W), dtype=bool)
    m2[120:175, 65:135] = True  # lower dark rocket flame (#E5B44B) -> bottom y, low z
    m3 = np.zeros((H, W), dtype=bool)
    m3[45:130, 70:130] = True   # upper light silver fuselage (#D7DBDF) -> top y, higher z
    m4 = np.zeros((H, W), dtype=bool)
    m4[35:85, 80:120] = True    # top pale peach helmet/face (#F5C9B0) -> top y, highest art z
    m_ban = np.zeros((H, W), dtype=bool)
    m_ban[185:215, 45:155] = True  # stencil banner plaque

    # Mock source_rgb (white background, bright top face, dark lower flame — worst case for y_grad heuristic)
    src_rgb = np.full((H, W, 3), 255, dtype=np.uint8)
    src_rgb[120:175, 65:135] = (40, 55, 78)
    src_rgb[45:130, 70:130] = (215, 219, 223)
    src_rgb[35:85, 80:120] = (245, 201, 176)

    seen_aes_prompts: list[str] = []
    seen_s2b_prompts: list[str] = []

    def _mock_stencil_vlm(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        txt = "".join(p.get("text", "") for c in body.get("contents", []) for p in c.get("parts", []))
        if "silhouette_craftsmanship" in txt:
            seen_aes_prompts.append(txt)
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps({
                "axes": {
                    "silhouette_craftsmanship": 8.6,
                    "composition_and_framing": 8.5,
                    "color_harmony_and_figure_ground": 8.7,
                    "communicative_cardstock_fidelity": 8.6,
                    "gallery_appeal": 8.6,
                },
                "fatal_aesthetic_flaw": False,
                "strengths": ["Crisp 1-piece stencil bridges on O and 8."],
                "art_direction_fixes": [],
                "verdict_summary": "Clean die-cut cake topper with legible stencil lettering.",
            })}]}}]})
        if "Intended primary focal subjects" in txt:
            seen_s2b_prompts.append(txt)
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps({
                "hero_verdicts": [],
                "typography_verdict": {
                    "expected_text": "LEO IS 8!",
                    "observed_text": "LEO IS 8!",
                    "exact_match_including_punctuation": True,
                    "missing_or_merged_glyphs": [],
                },
            })}]}}]})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps({
            "observed_scene": "A layered cartoon rocket cake topper with a welded LEO IS 8! stencil banner.",
            "observed_objects": ["rocket", "astronaut", "LEO IS 8! banner"],
            "crop_observations": [],
            "has_recessed_hole_subject": False,
            "has_shredded_or_floating_subject": False,
            "has_depth_inversion": False,
            "visual_craft_score": 8.7,
            "defect_notes": [],
        })}]}}]})

    with tempfile.TemporaryDirectory() as td:
        prv_p = Path(td) / "preview_25d.png"
        Image.fromarray(src_rgb).save(prv_p)
        audit_ok = quality_gate.audit_perceptual_fidelity(
            [m0, m1, m2, m3, m4, m_ban],
            prv_p,
            peeler_result=None,
            adaptation_plan=None,
            adapted_rgb=None,
            source_rgb=src_rgb,
            prompt="6in diecut cake topper of an astronaut rocket with LEO IS 8!",
            pinned_tail=1,
            mode="diecut_cake_topper",
            custom_text="LEO IS 8!",
            allow_multipiece_applique=False,
            text_style="stencil_cutout",
            api_key="test-key-1234",
            transport=httpx.MockTransport(_mock_stencil_vlm),
        )
        assert audit_ok["checks"]["1_depth_order_consistency"] is True, (
            f"Flat-art die-cut Gate 1 failed: {audit_ok}"
        )
        assert audit_ok["metrics"]["depth_order"].get("flat_art_support_ordered") is True
        assert audit_ok["overall"] == "PASS" and audit_ok["score"] == "4/4", audit_ok
        assert len(seen_aes_prompts) == 1 and "STENCIL-CUTOUT TYPOGRAPHY CALIBRATION" in seen_aes_prompts[0]
        assert "NEVER set fatal_aesthetic_flaw=true" in seen_aes_prompts[0]
        assert len(seen_s2b_prompts) == 1 and "STENCIL-CUTOUT PLAQUE RULE" in seen_s2b_prompts[0]

        # Negative check: flat-art die-cut whose L01 offset halo swallows all interior layers MUST fail Gate 1!
        m1_swallow = m0.copy()
        m1_swallow[185:215, 45:155] = True
        audit_bad = quality_gate.audit_perceptual_fidelity(
            [m0, m1_swallow, np.zeros_like(m0), np.zeros_like(m0), np.zeros_like(m0), m_ban],
            None,
            peeler_result=None,
            adaptation_plan=None,
            adapted_rgb=None,
            source_rgb=src_rgb,
            pinned_tail=1,
            mode="diecut_cake_topper",
            api_key=None,
        )
        assert audit_bad["checks"]["1_depth_order_consistency"] is False, (
            f"Halo-occluded flat-art die-cut escaped Gate 1: {audit_bad}"
        )

    # Verify loose_letters explicitly suppresses the stencil-cutout prompt block
    from vendor.py.aesthetic_judge import _build_aesthetic_prompt
    loose_p = _build_aesthetic_prompt(
        mode="shadowbox_framed",
        prompt="Christmas baubles",
        has_contact_sheet=False,
        custom_text="MERRY CHRISTMAS",
        allow_multipiece_applique=True,
        text_style="loose_letters",
    )
    assert "STENCIL-CUTOUT TYPOGRAPHY CALIBRATION" not in loose_p
    print("[PASS] Flat-art v8_peel_hardened die-cut Gate 1 & stencil_cutout VLM calibration verified")


def test_open_frame_arch_surround_and_wreath_gate2_and_gate11() -> None:
    """Gate 1, Gate 2 & Gate 11 evaluate open arch-surround/wreath heroes against their adapted rim, failing only if missing/occluded."""
    from vendor.py.hero_typography_audit import audit_hero_object_guarantee
    from vendor.py.perceptual_validation_gate import (
        _evaluate_depth_order_consistency,
        _evaluate_focal_hero_integrity,
    )

    # 1. Gate 1 & Gate 2: Open U-arch surround (`foreground_arch_surround`, 44% rim + 56% cream doorway)
    H, W = 240, 240
    plan_a = {
        "z_planes": [
            {"z_idx": 0, "role": "cream_doorway_backing", "swatch_hex": "#F7E49C", "anchor_mode": "base_full"},
            {"z_idx": 1, "role": "sage_clouds", "swatch_hex": "#779F8A", "anchor_mode": "frame_anchored"},
            {"z_idx": 2, "role": "navy_castle", "swatch_hex": "#1B2A4A", "anchor_mode": "frame_anchored"},
            {"z_idx": 3, "role": "terracotta_wall", "swatch_hex": "#B84D35", "anchor_mode": "frame_anchored"},
            {"z_idx": 4, "role": "marigold_arch_surround", "swatch_hex": "#F2A922", "anchor_mode": "frame_anchored"},
        ]
    }
    hm_arch = np.zeros((H, W), dtype=bool)
    cv2.rectangle(hm_arch.view(np.uint8), (70, 100), (170, 210), 1, -1)
    cv2.circle(hm_arch.view(np.uint8), (120, 100), 50, 1, -1)
    door = np.zeros((H, W), dtype=bool)
    cv2.rectangle(door.view(np.uint8), (88, 105), (152, 210), 1, -1)
    cv2.circle(door.view(np.uint8), (120, 105), 32, 1, -1)
    arch_rim = hm_arch & (~door)

    z_vis_arch = np.ones((H, W), dtype=np.int32)
    z_vis_arch[40:215, 20:220] = 3
    z_vis_arch[hm_arch] = 0
    z_vis_arch[arch_rim] = 4
    ad_arch = np.full((H, W, 3), (119, 159, 138), dtype=np.uint8)
    ad_arch[40:215, 20:220] = (184, 77, 53)
    ad_arch[hm_arch] = (247, 228, 156)
    ad_arch[arch_rim] = (242, 169, 34)
    hero_arch = [{"name": "foreground_arch_surround", "target_z_idx": 4, "mask": hm_arch}]

    ok_g2_arch, met_g2_arch, defs_g2_arch, _ = _evaluate_focal_hero_integrity(
        z_vis_arch, 5, hero_arch, adapted_rgb_aligned=ad_arch, adaptation_plan=plan_a,
    )
    assert ok_g2_arch is True and not defs_g2_arch, f"Intact foreground_arch_surround failed Gate 2: {defs_g2_arch} | {met_g2_arch}"
    assert float(met_g2_arch["heroes"][0]["solid_foreground_coverage"]) >= 0.90
    assert met_g2_arch["heroes"][0]["open_frame_rim"] is True

    z_vis_arch_missing = z_vis_arch.copy()
    z_vis_arch_missing[arch_rim] = 3  # Arch missing, only z=3 terracotta wall behind remains
    ok_g2_arch_bad, _, defs_g2_arch_bad, _ = _evaluate_focal_hero_integrity(
        z_vis_arch_missing, 5, hero_arch, adapted_rgb_aligned=ad_arch, adaptation_plan=plan_a,
    )
    assert ok_g2_arch_bad is False and defs_g2_arch_bad, "Missing foreground_arch_surround escaped Gate 2!"

    # 2. Gate 1 & Gate 2: Hollow holly_wreath enclosing >50% z=1 midnight sky
    plan_w = {
        "z_planes": [
            {"z_idx": 0, "role": "cream_backing", "swatch_hex": "#F7E49C", "anchor_mode": "base_full"},
            {"z_idx": 1, "role": "midnight_sky", "swatch_hex": "#1B2A4A", "anchor_mode": "frame_anchored"},
            {"z_idx": 2, "role": "distant_boughs", "swatch_hex": "#28374E", "anchor_mode": "frame_anchored"},
            {"z_idx": 3, "role": "holly_wreath", "swatch_hex": "#1D7344", "anchor_mode": "frame_anchored"},
        ]
    }
    hm_w = np.zeros((H, W), dtype=bool)
    cv2.circle(hm_w.view(np.uint8), (120, 120), 75, 1, -1)
    hole_w = np.zeros((H, W), dtype=bool)
    cv2.circle(hole_w.view(np.uint8), (120, 120), 54, 1, -1)
    rim_w = hm_w & (~hole_w)
    z_vis_w = np.ones((H, W), dtype=np.int32)
    z_vis_w[rim_w] = 3
    ad_w = np.full((H, W, 3), (27, 42, 74), dtype=np.uint8)
    ad_w[rim_w] = (29, 115, 68)
    ref_d_w = np.where(z_vis_w >= 3, 0.9, 0.25).astype(np.float32)
    hero_w = [{"name": "holly_wreath", "target_z_idx": 3, "mask": hm_w}]

    g1_ok_w, g1_met_w, g1_defs_w = _evaluate_depth_order_consistency(
        z_vis_w, 4, ref_d_w, hero_w, adapted_rgb_aligned=ad_w, adaptation_plan=plan_w,
    )
    assert g1_ok_w is True and not g1_defs_w, f"Intact holly_wreath failed Gate 1: {g1_defs_w} | {g1_met_w}"

    g2_ok_w, g2_met_w, g2_defs_w, _ = _evaluate_focal_hero_integrity(
        z_vis_w, 4, hero_w, adapted_rgb_aligned=ad_w, adaptation_plan=plan_w,
    )
    assert g2_ok_w is True and not g2_defs_w, f"Intact holly_wreath failed Gate 2: {g2_defs_w} | {g2_met_w}"

    z_vis_w_broken = z_vis_w.copy()
    z_vis_w_broken[:, 120:] = 1  # Right half occluded by sky
    g2_ok_w_bad, _, _, _ = _evaluate_focal_hero_integrity(
        z_vis_w_broken, 4, hero_w, adapted_rgb_aligned=ad_w, adaptation_plan=plan_w,
    )
    assert g2_ok_w_bad is False, "Half-occluded holly_wreath escaped Gate 2!"

    # 3. Gate 11 (`audit_hero_object_guarantee`): U-shaped foreground_arch_surround intact vs missing
    w_mm, h_mm = 100.0, 100.0
    s_pt = 72.0 / 25.4
    vw, vh = w_mm * s_pt, h_mm * s_pt

    def _rect(x0: float, y0: float, x1: float, y1: float) -> str:
        return f"M {x0:.2f} {y0:.2f} L {x1:.2f} {y0:.2f} L {x1:.2f} {y1:.2f} L {x0:.2f} {y1:.2f} Z"

    outer_pts = [(30 * s_pt, 85 * s_pt), (30 * s_pt, 40 * s_pt)]
    for th in np.linspace(np.pi, 0, 24):
        outer_pts.append(((50 + 20 * np.cos(th)) * s_pt, (40 - 20 * np.sin(th)) * s_pt))
    outer_pts.extend([(70 * s_pt, 40 * s_pt), (70 * s_pt, 85 * s_pt), (62 * s_pt, 85 * s_pt), (62 * s_pt, 42 * s_pt)])
    for th in np.linspace(0, np.pi, 24):
        outer_pts.append(((50 + 12 * np.cos(th)) * s_pt, (42 - 12 * np.sin(th)) * s_pt))
    outer_pts.extend([(38 * s_pt, 42 * s_pt), (38 * s_pt, 85 * s_pt)])
    arch_d = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in outer_pts) + " Z"

    svg_arch_ok = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm:.2f}mm" height="{h_mm:.2f}mm" viewBox="0 0 {vw:.2f} {vh:.2f}">'
        f'<g id="L00_Base_Cream" fill="#F7E49C"><path d="{_rect(0, 0, vw, vh)}"/></g>'
        f'<g id="L01_Foam_Sage" fill="#779F8A"><path d="{_rect(0, 0, vw, vh)}"/></g>'
        f'<g id="L02_Foam_Navy" fill="#1B2A4A"><path d="{_rect(10 * s_pt, 10 * s_pt, 90 * s_pt, 90 * s_pt)}"/></g>'
        f'<g id="L03_Foam_Terracotta" fill="#B84D35"><path d="{_rect(20 * s_pt, 15 * s_pt, 80 * s_pt, 85 * s_pt)}"/></g>'
        f'<g id="L04_FlatGlue_Marigold" fill="#F2A922"><path d="{arch_d}"/></g>'
        "</svg>"
    )
    S_H, S_W = 400, 400
    ad_svg = np.full((S_H, S_W, 3), (119, 159, 138), dtype=np.uint8)
    ad_svg[40:360, 40:360] = (27, 42, 74)
    ad_svg[60:340, 80:320] = (184, 77, 53)
    arch_solid_svg = np.zeros((S_H, S_W), dtype=bool)
    cv2.rectangle(arch_solid_svg.view(np.uint8), (120, 160), (280, 340), 1, -1)
    cv2.circle(arch_solid_svg.view(np.uint8), (200, 160), 80, 1, -1)
    door_svg = np.zeros((S_H, S_W), dtype=bool)
    cv2.rectangle(door_svg.view(np.uint8), (152, 168), (248, 340), 1, -1)
    cv2.circle(door_svg.view(np.uint8), (200, 168), 48, 1, -1)
    ad_svg[arch_solid_svg] = (242, 169, 34)
    ad_svg[door_svg] = (247, 228, 156)

    g11_ok = audit_hero_object_guarantee(
        svg_arch_ok, w_mm, h_mm, ad_svg, plan_a,
        focal_heroes=[{"name": "foreground_arch_surround", "target_z_idx": 4, "mask": arch_solid_svg}],
        mode="diecut_cake_topper",
    )
    assert g11_ok["passed"] is True, f"Intact open U-arch failed Gate 11: {g11_ok}"
    assert float(g11_ok["heroes"][0]["iou"]) >= 0.90
    assert float(g11_ok["heroes"][0]["solidity_retention"]) >= 0.90

    svg_arch_miss = svg_arch_ok.replace(arch_d, _rect(0, 0, 2 * s_pt, 2 * s_pt))
    g11_bad = audit_hero_object_guarantee(
        svg_arch_miss, w_mm, h_mm, ad_svg, plan_a,
        focal_heroes=[{"name": "foreground_arch_surround", "target_z_idx": 4, "mask": arch_solid_svg}],
        mode="diecut_cake_topper",
    )
    assert g11_bad["passed"] is False and any(
        d.get("code") == "SEVERE_HERO_MISSING_OR_OCCLUDED" for d in (g11_bad.get("severe_defects") or [])
    ), f"Missing open U-arch escaped Gate 11: {g11_bad}"
    print("[PASS] Open-frame arch_surround & holly_wreath Gate 1, Gate 2 & Gate 11 verified")


def main() -> None:
    test_global_pairwise_delta_e_prevents_sky_foreground_collision()
    test_layer_peeler_heals_two_tone_lighthouse_and_respects_allow_multipiece_false()
    test_perceptual_gates_catch_sunken_lighthouse_and_enforce_zero_prior_blind_eye()
    test_centered_foam_hero_bridge_free_and_open_gap_preserved()
    test_sky_wire_exemptions_and_tightened_80_blind_eye_cutoff()
    test_centered_sailboat_straddling_sky_and_ocean_passes_gate6_and_prunes_orphan_guides()
    test_opt_in_joy_pen_accents_gating_and_prompt_detection()
    test_behind_centered_hero_solid_behind_front_spar_zero_slot()
    test_centered_hero_ignores_stray_edge_shadows_without_frame_tether()
    test_non_glow_hairline_slits_sealed_while_glowing_windows_preserved()
    test_online_vlm_unavailable_fails_after_fallback_retry_and_offline_stays_pass()
    test_orchestrator_rank_and_final_status_honor_live_blind_eye()
    test_adapted_rgb_insufficient_layer_budget_raises_runtime_error_not_value_error()
    test_gate4_aesthetic_judge_thresholds_axis_veto_and_led_mode()
    test_orchestrator_heavily_weights_aesthetic_judge_and_preserves_live_fail()
    test_gate1_distant_landform_exemption_vs_foreground_hero_at_z2()
    test_diecut_pure_white_mask_preserves_warm_ivory_foreground()
    test_w11a_frame_shape_lock_and_zero_text_eyelet_directives()
    test_w11b_hero_aware_cc_cumulative_backing_and_applique_cap()
    test_w11c_smooth_cubic_bezier_and_l00_only_eyelet_gate()
    test_w11d_anti_dot_filigree_guard_arch_art_deco_and_oval_mandala()
    test_w11e_qa_failure_diagnostics_and_cut_only_instructions()
    test_w13a_peeler_skips_moon_preserves_upper_markings_and_non_sky_apertures()
    test_w13b_frame_flat_glue_gate6_and_snapshot_vector_paths_clone()
    test_w13c_diecut_cumulative_aperture_owl_and_applique_cap_8()
    test_w13d_aperture_hero_clipping_detects_and_clamps_oval_and_arch()
    test_w13e_botanical_arch_laurel_spandrels_distinct_and_peel_safe()
    test_w13f_gate2_exempts_verified_glowing_archway_and_fails_unintended_holes()
    test_w17_cumulative_diecut_aperture_gates_pass_owl_and_fail_collapsed()
    test_w17_square_canvas_oval_led_circular_framing_guidance()
    test_w17_gate1_micro_accent_filter_and_gate2_fg_occluded_hero_contiguity()
    test_w20_orphan_snow_window_guard_and_sharp_pine_vertex()
    test_w20_diecut_eyelet_neck_gate1_and_dual_balloon_retention()
    test_w20_led_dark_sky_hanging_stub_eliminated()
    test_w22_flat_glue_never_buries_behind_intermediate_foam_layer()
    test_w23a_edit_preserves_cubic_bezier_baseline_and_svg_parity()
    test_w28_5_shadowbox_greeting_plaque_excluded_from_check9_gamut()
    test_flat_art_diecut_gate1_and_stencil_cutout_vlm_context()
    test_open_frame_arch_surround_and_wreath_gate2_and_gate11()
    print("ALL PEELER & PERCEPTUAL GATE TESTS PASSED!")


if __name__ == "__main__":
    main()
