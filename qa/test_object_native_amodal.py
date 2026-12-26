"""Programmatic & adversarial black-box acceptance tests for Object-Native Amodal Cardstock Conversion."""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import shutil
import sys
import tempfile
import unittest.mock
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from scipy.ndimage import binary_fill_holes

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from concepts import assembly_guide, cricut_exporter, layer_stack, peel_integrity, quality_gate, scene_adapter
from contracts import (
    AMODAL_BG_SETBACK_MM,
    AdaptationPlan,
    CraftSpec,
    LayerStackMetadata,
    VALID_SUPPORT_MODES,
    VALID_TRUE_APERTURE_KINDS,
    normalize_object_assemblies,
    validate_and_normalize_spec,
)
from engine.ai_driver import HostAgentArtifactDriver
from engine.orchestrator import orchestrate_project_ctx
from engine.pipeline import generate_project
from engine.store import persist_project
from qa.wasm_runner import run_wasm_single
from syncs.studio_syncs import STUDIO_BUS, _shift_true_aperture_bboxes_px
from vendor.py.converters import SemanticAdaptationConverter, _apply_applique_piece_hygiene
from vendor.py.object_native_amodal import (
    apply_object_native_amodal,
    build_true_aperture_mask,
    classify_occlusion_and_apertures,
    complete_amodal_part_mask,
    is_object_native_mode_enabled,
    remap_layer_metadata_and_assemblies,
    resolve_support_layer_indices,
    verify_adhesive_overlap,
)
from vendor.py.semantic_plane_realizer import _filter_applique_sheet, realize_semantic_layers


def _hex_to_rgb(hx: str) -> Tuple[int, int, int]:
    s = hx.strip().lstrip("#")
    return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)


def _paint_z_map_rgb(z_map: np.ndarray, z_planes: Sequence[Dict[str, Any]]) -> np.ndarray:
    h, w = z_map.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for idx, zp in enumerate(z_planes):
        r, g, b = _hex_to_rgb(str(zp["swatch_hex"]))
        rgb[z_map == idx] = (r, g, b)
    return rgb


def _build_coated_person_scene(
    ppm: float = 5.0,
    w_mm: float = 127.0,
    h_mm: float = 177.8,
) -> Dict[str, Any]:
    """Construct a coated-person scene with coat/scarf/gloves/hair/hat occluding body/head/hands."""
    w = int(round(w_mm * ppm))
    h = int(round(h_mm * ppm))
    z_planes = [
        {"z_idx": 0, "role": "glowing_sky_backdrop", "swatch_name": "Pale Butter", "swatch_hex": "#F9EBB2", "anchor_mode": "base_full", "allow_multipiece": False},
        {"z_idx": 1, "role": "twilight_sky", "swatch_name": "Slate Navy", "swatch_hex": "#28374E", "anchor_mode": "frame_anchored", "allow_multipiece": False},
        {"z_idx": 2, "role": "body_silhouette", "swatch_name": "Ocean Teal", "swatch_hex": "#227C88", "anchor_mode": "frame_anchored", "allow_multipiece": False},
        {"z_idx": 3, "role": "head_and_hands", "swatch_name": "Apricot", "swatch_hex": "#F1C49F", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
        {"z_idx": 4, "role": "coat", "swatch_name": "Crimson Rose", "swatch_hex": "#B23A48", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
        {"z_idx": 5, "role": "hair_and_gloves", "swatch_name": "Espresso", "swatch_hex": "#3D2B1F", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
        {"z_idx": 6, "role": "scarf", "swatch_name": "Marigold", "swatch_hex": "#D99B26", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
        {"z_idx": 7, "role": "hat", "swatch_name": "Berry Plum", "swatch_hex": "#6D3B5E", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
    ]

    z_map = np.ones((h, w), dtype=np.int32)
    # Soft sunlit upper arch sky at z=0 inside upper center, ground at z=2 along bottom
    cv2.ellipse(z_map, (w // 2, int(0.32 * h)), (int(0.24 * w), int(0.18 * h)), 0, 0, 360, 0, -1)
    z_map[int(0.84 * h):, :] = 2

    # Ground-truth underlying object parts (before upper layers paint over them)
    body_gt = np.zeros((h, w), dtype=bool)
    # Torso + neck + legs grounded onto z=2 floor (single constructive silhouette)
    cx = w // 2
    torso_u8 = np.zeros((h, w), dtype=np.uint8)
    # Neck
    cv2.rectangle(torso_u8, (cx - int(0.055 * w), int(0.26 * h)), (cx + int(0.055 * w), int(0.36 * h)), 1, -1)
    # Torso + sleeves seated cleanly inside coat shoulders (0.09*w < coat 0.11*w)
    cv2.rectangle(torso_u8, (cx - int(0.09 * w), int(0.35 * h)), (cx + int(0.09 * w), int(0.68 * h)), 1, -1)
    # Left & right arms originating under coat shoulders and sloping outward to hands
    cv2.line(torso_u8, (cx - int(0.08 * w), int(0.41 * h)), (cx - int(0.25 * w), int(0.58 * h)), 1, max(18, int(round(9.0 * ppm))))
    cv2.line(torso_u8, (cx + int(0.08 * w), int(0.41 * h)), (cx + int(0.25 * w), int(0.58 * h)), 1, max(18, int(round(9.0 * ppm))))
    # Legs connecting down to bottom ground z=2
    cv2.rectangle(torso_u8, (cx - int(0.13 * w), int(0.64 * h)), (cx - int(0.03 * w), int(0.86 * h)), 1, -1)
    cv2.rectangle(torso_u8, (cx + int(0.03 * w), int(0.64 * h)), (cx + int(0.13 * w), int(0.86 * h)), 1, -1)
    body_gt = torso_u8 > 0

    head_hands_gt = np.zeros((h, w), dtype=np.uint8)
    # Head centered above neck
    head_cy = int(0.23 * h)
    head_r = max(18, int(round(12.5 * ppm)))
    cv2.circle(head_hands_gt, (cx, head_cy), head_r, 1, -1)
    # Left & right hands at ends of sleeves
    hand_r = max(12, int(round(6.0 * ppm)))
    lh_c = (cx - int(0.26 * w), int(0.59 * h))
    rh_c = (cx + int(0.26 * w), int(0.59 * h))
    cv2.circle(head_hands_gt, lh_c, hand_r, 1, -1)
    cv2.circle(head_hands_gt, rh_c, hand_r, 1, -1)
    head_hands_gt_b = head_hands_gt > 0

    # Coat (z=4) covers torso + upper sleeves + upper thighs so arms/legs look separated in 2D z_map!
    coat_u8 = np.zeros((h, w), dtype=np.uint8)
    coat_pts = np.array([
        [cx - int(0.11 * w), int(0.35 * h)],
        [cx + int(0.11 * w), int(0.35 * h)],
        [cx + int(0.19 * w), int(0.73 * h)],
        [cx - int(0.19 * w), int(0.73 * h)],
    ], dtype=np.int32)
    cv2.fillPoly(coat_u8, [coat_pts], 1)
    cv2.line(coat_u8, (cx - int(0.10 * w), int(0.39 * h)), (cx - int(0.20 * w), int(0.52 * h)), 1, max(24, int(round(12.0 * ppm))))
    cv2.line(coat_u8, (cx + int(0.10 * w), int(0.39 * h)), (cx + int(0.20 * w), int(0.52 * h)), 1, max(24, int(round(12.0 * ppm))))
    coat_b = coat_u8 > 0

    # Hair & gloves (z=5) cover top/back of head + outer arc/fingers of hands (leaving only an inner wrist cuff)
    hair_gloves_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(hair_gloves_u8, (cx, head_cy - int(0.02 * h)), (head_r + 2, int(0.95 * head_r)), 0, 175, 365, 1, -1)
    glove_r = hand_r + max(2, int(round(0.4 * ppm)))
    glove_ox = max(8, int(round(2.0 * ppm)))
    cv2.circle(hair_gloves_u8, (lh_c[0] - glove_ox, lh_c[1]), glove_r, 1, -1)
    cv2.circle(hair_gloves_u8, (rh_c[0] + glove_ox, rh_c[1]), glove_r, 1, -1)
    hair_gloves_b = hair_gloves_u8 > 0

    # Scarf (z=6) across coat/collar, Hat (z=7) atop hair/head
    scarf_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(scarf_u8, (cx - int(0.09 * w), int(0.35 * h)), (cx + int(0.09 * w), int(0.42 * h)), 1, -1)
    cv2.rectangle(scarf_u8, (cx + int(0.01 * w), int(0.40 * h)), (cx + int(0.08 * w), int(0.55 * h)), 1, -1)
    scarf_b = scarf_u8 > 0

    hat_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(hat_u8, (cx, head_cy - int(0.055 * h)), (int(head_r * 1.15), max(7, int(round(4.0 * ppm)))), 0, 0, 360, 1, -1)
    cv2.rectangle(hat_u8, (cx - int(0.75 * head_r), head_cy - int(0.115 * h)), (cx + int(0.75 * head_r), head_cy - int(0.055 * h)), 1, -1)
    hat_b = hat_u8 > 0

    # Paint visible-only 2D partition z_map (back to front)
    z_map[body_gt] = 2
    z_map[head_hands_gt_b] = 3
    z_map[coat_b] = 4
    z_map[hair_gloves_b] = 5
    z_map[scarf_b] = 6
    z_map[hat_b] = 7

    all_person = body_gt | head_hands_gt_b | coat_b | hair_gloves_b | scarf_b | hat_b
    ys_p, xs_p = np.where(all_person)
    bbox_1000 = [
        max(0, int(round(1000.0 * int(ys_p.min()) / h))),
        max(0, int(round(1000.0 * int(xs_p.min()) / w))),
        min(1000, int(round(1000.0 * (int(ys_p.max()) + 1) / h))),
        min(1000, int(round(1000.0 * (int(xs_p.max()) + 1) / w))),
    ]

    object_assemblies = [
        {
            "assembly_id": "coated_character",
            "name": "Coated Person",
            "bbox_1000": bbox_1000,
            "base_z_idx": 2,
            "parts": [
                {"z_idx": 2, "part_role": "body_silhouette", "support_mode": "amodal_base"},
                {"z_idx": 3, "part_role": "head_and_hands", "support_mode": "occluded_subpart", "parent_z_idx": 2},
                {"z_idx": 4, "part_role": "coat", "support_mode": "occluded_subpart", "parent_z_idx": 2},
                {"z_idx": 5, "part_role": "hair_and_gloves", "support_mode": "occluded_subpart", "parent_z_idx": 3},
                {"z_idx": 6, "part_role": "scarf", "support_mode": "overlay_detail", "parent_z_idx": 4},
                {"z_idx": 7, "part_role": "hat", "support_mode": "overlay_detail", "parent_z_idx": 5},
            ],
            "true_apertures": [],
        }
    ]
    focal_heroes = [
        {"name": "coated person body", "target_z_idx": 2, "bbox_1000": bbox_1000},
        {"name": "coated person coat", "target_z_idx": 4, "bbox_1000": bbox_1000},
    ]
    img_rgb = _paint_z_map_rgb(z_map, z_planes)
    plan = {
        "mode": "shadowbox_framed",
        "mood": "cozy winter storybook",
        "story_essence": "A warmly dressed person in a crimson coat, golden scarf, hat, hair, and gloves",
        "focal_subjects": ["coated person", "crimson winter coat", "golden scarf"],
        "focal_heroes": focal_heroes,
        "z_planes": z_planes,
        "object_assemblies": object_assemblies,
        "composition_moves": ["Keep full constructive body behind coat and head/hands behind hair/gloves"],
        "frame_recommendation": {"shape": "arch", "style": "clean", "rationale": "Frames tall standing character."},
        "rationale": "Layered character assembly.",
    }
    return {
        "z_map": z_map,
        "z_planes": z_planes,
        "img_rgb": img_rgb,
        "plan": plan,
        "object_assemblies": object_assemblies,
        "focal_heroes": focal_heroes,
        "body_gt": body_gt,
        "head_hands_gt": head_hands_gt_b,
        "coat_b": coat_b,
        "hair_gloves_b": hair_gloves_b,
        "scarf_hat_b": scarf_b | hat_b,
        "ppm": ppm,
        "w_mm": w_mm,
        "h_mm": h_mm,
    }


def _build_cottage_aperture_scene(
    ppm: float = 5.0,
    w_mm: float = 127.0,
    h_mm: float = 177.8,
) -> Dict[str, Any]:
    """Construct an architectural cottage with glowing z=0 windows, open z=1 archway, and eave-occluded solid wall."""
    w = int(round(w_mm * ppm))
    h = int(round(h_mm * ppm))
    z_planes = [
        {"z_idx": 0, "role": "glowing_windows_and_lantern", "swatch_name": "Pale Butter", "swatch_hex": "#F9EBB2", "anchor_mode": "base_full", "allow_multipiece": False},
        {"z_idx": 1, "role": "twilight_sky_and_archway", "swatch_name": "Midnight Navy", "swatch_hex": "#1B2A4A", "anchor_mode": "frame_anchored", "allow_multipiece": False},
        {"z_idx": 2, "role": "cottage_walls", "swatch_name": "Dusty Blue", "swatch_hex": "#6C8EAD", "anchor_mode": "frame_anchored", "allow_multipiece": False},
        {"z_idx": 3, "role": "archway_surround_and_hill", "swatch_name": "Forest Pine", "swatch_hex": "#2E5A44", "anchor_mode": "frame_anchored", "allow_multipiece": False},
        {"z_idx": 4, "role": "roof_eaves_and_shutters", "swatch_name": "Terracotta", "swatch_hex": "#9E4735", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
    ]

    z_map = np.ones((h, w), dtype=np.int32)
    z_map[int(0.80 * h):, :] = 3  # rolling foreground hill

    # Cottage walls (z=2) spanning central rectangle + grounded onto foreground
    wx0, wx1 = int(0.22 * w), int(0.78 * w)
    wy0, wy1 = int(0.42 * h), int(0.82 * h)
    cottage_solid = np.zeros((h, w), dtype=bool)
    cottage_solid[wy0:wy1, wx0:wx1] = True
    # Gable triangle under roof
    gable_pts = np.array([[wx0, wy0], [w // 2, int(0.25 * h)], [wx1, wy0]], dtype=np.int32)
    wall_u8 = cottage_solid.astype(np.uint8)
    cv2.fillPoly(wall_u8, [gable_pts], 1)
    cottage_solid = wall_u8 > 0
    z_map[cottage_solid] = 2

    # Two glowing z=0 windows (large enough to stay > 2.5 mm wide)
    win_l_box = [int(0.50 * h), int(0.28 * w), int(0.62 * h), int(0.39 * w)]
    win_r_box = [int(0.50 * h), int(0.61 * w), int(0.62 * h), int(0.72 * w)]
    win_mask = np.zeros((h, w), dtype=bool)
    win_mask[win_l_box[0]:win_l_box[2], win_l_box[1]:win_l_box[3]] = True
    win_mask[win_r_box[0]:win_r_box[2], win_r_box[1]:win_r_box[3]] = True
    z_map[win_mask] = 0

    # Open z=1 archway doorway in center-bottom of wall
    arch_box = [int(0.58 * h), int(0.44 * w), int(0.78 * h), int(0.56 * w)]
    arch_u8 = np.zeros((h, w), dtype=np.uint8)
    ay0, ax0, ay1, ax1 = arch_box
    acx = (ax0 + ax1) // 2
    arx = max(8, (ax1 - ax0) // 2)
    arch_top_y = ay0 + arx
    cv2.rectangle(arch_u8, (ax0, arch_top_y), (ax1, ay1), 1, -1)
    cv2.circle(arch_u8, (acx, arch_top_y), arx, 1, -1)
    arch_mask = arch_u8 > 0
    z_map[arch_mask] = 1

    # Archway timber surround (z=3) around the archway doorway
    arch_surr_u8 = cv2.dilate(arch_mask.astype(np.uint8), np.ones((max(9, int(round(3.0 * ppm))), max(9, int(round(3.0 * ppm)))), dtype=np.uint8))
    arch_surr = (arch_surr_u8 > 0) & (~arch_mask)
    z_map[arch_surr] = 3

    # Overhanging terracotta roof eaves (z=4) covering the upper gable wall (eave-occluded wall region!)
    roof_u8 = np.zeros((h, w), dtype=np.uint8)
    roof_poly = np.array([
        [int(0.16 * w), int(0.44 * h)],
        [w // 2, int(0.20 * h)],
        [int(0.84 * w), int(0.44 * h)],
        [int(0.80 * w), int(0.48 * h)],
        [w // 2, int(0.29 * h)],
        [int(0.20 * w), int(0.48 * h)],
    ], dtype=np.int32)
    cv2.fillPoly(roof_u8, [roof_poly], 1)
    roof_b = roof_u8 > 0
    z_map[roof_b] = 4
    eave_occluded_wall = cottage_solid & roof_b & (~win_mask) & (~arch_mask)

    def _to_1000(b: List[int]) -> List[int]:
        return [
            int(round(1000.0 * b[0] / h)),
            int(round(1000.0 * b[1] / w)),
            int(round(1000.0 * b[2] / h)),
            int(round(1000.0 * b[3] / w)),
        ]

    cottage_bbox_1000 = [int(round(1000.0 * 0.18)), int(round(1000.0 * 0.14)), int(round(1000.0 * 0.86)), int(round(1000.0 * 0.86))]
    object_assemblies = [
        {
            "assembly_id": "storybook_cottage",
            "name": "Storybook Cottage",
            "bbox_1000": cottage_bbox_1000,
            "base_z_idx": 2,
            "parts": [
                {"z_idx": 2, "part_role": "cottage_walls", "support_mode": "amodal_base"},
                {"z_idx": 3, "part_role": "archway_surround", "support_mode": "enclosing_frame", "parent_z_idx": 2},
                {"z_idx": 4, "part_role": "roof_eaves", "support_mode": "overlay_detail", "parent_z_idx": 2},
            ],
            "true_apertures": [
                {"kind": "window", "reveals_z_idx": 0, "bbox_1000": _to_1000(win_l_box)},
                {"kind": "window", "reveals_z_idx": 0, "bbox_1000": _to_1000(win_r_box)},
                {"kind": "archway", "reveals_z_idx": 1, "bbox_1000": _to_1000(arch_box)},
            ],
        }
    ]
    img_rgb = _paint_z_map_rgb(z_map, z_planes)
    plan = {
        "mode": "shadowbox_framed",
        "mood": "warm cozy twilight",
        "story_essence": "Storybook cottage with glowing windows and an open archway beneath terracotta roof eaves",
        "focal_subjects": ["storybook cottage", "glowing windows", "open archway"],
        "focal_heroes": [{"name": "storybook cottage", "target_z_idx": 2, "bbox_1000": cottage_bbox_1000}],
        "z_planes": z_planes,
        "object_assemblies": object_assemblies,
        "composition_moves": ["Keep windows glowing z=0 and archway open z=1 while keeping walls solid under eaves"],
        "frame_recommendation": {"shape": "arch", "style": "clean", "rationale": "Classic shadowbox cottage frame."},
        "rationale": "Architectural assembly with true apertures.",
    }
    return {
        "z_map": z_map,
        "z_planes": z_planes,
        "img_rgb": img_rgb,
        "plan": plan,
        "object_assemblies": object_assemblies,
        "win_mask": win_mask,
        "arch_mask": arch_mask,
        "eave_occluded_wall": eave_occluded_wall,
        "ppm": ppm,
        "w_mm": w_mm,
        "h_mm": h_mm,
    }


def _make_mock_peeler_transport(z_map: np.ndarray, plan: Dict[str, Any]) -> Any:
    """Create a deterministic httpx.MockTransport returning focal_heroes matching plan."""
    import httpx

    payload = {
        "horizon_y_1000": 800,
        "focal_heroes": list(plan.get("focal_heroes") or []),
        "depth_regions": [],
    }

    def _handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]},
        )

    return httpx.MockTransport(_handler)


def _run_host_driver_generate(
    scene: Dict[str, Any],
    spec: CraftSpec,
    projects_dir: Path,
    project_id: str,
) -> Tuple[Any, Path]:
    """Run full orchestrate_project_ctx + HostAgentArtifactDriver + persist_project + CriCanvas WASM."""
    pdir = projects_dir / project_id
    stage_dir = projects_dir / f"._stage_{project_id}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    host_dir = stage_dir / "host_artifacts"
    host_dir.mkdir(parents=True, exist_ok=True)
    (host_dir / "adaptation_plan.json").write_text(json.dumps(scene["plan"], indent=2), encoding="utf-8")
    Image.fromarray(scene["img_rgb"]).save(host_dir / "adapted.png")

    drv = HostAgentArtifactDriver(stage_dir, pending_on_missing=False)
    ctx: Dict[str, Any] = {
        "project_id": project_id,
        "project_dir": str(stage_dir),
        "spec": validate_and_normalize_spec(spec),
        "img_rgb": scene["img_rgb"],
        "source_kind": "rgb",
        "source_payload": scene["img_rgb"],
        "wasm_audit_fn": run_wasm_single,
        "api_key": None,
        "ai_driver": drv,
        "iterative_notes": "",
        "patch_pass": 0,
        "cut_time_pass": 0,
    }
    orchestrate_project_ctx(ctx, bus_event="Studio.generate_requested")
    Image.fromarray(ctx["img_rgb"]).save(stage_dir / "source.png")
    res = persist_project(stage_dir, project_id, 1, ctx["spec"], [], ctx)
    stage_dir.replace(pdir)
    return res, pdir


def test_1_coated_person_layered_character() -> None:
    """Scenario 1: Coated person underlying body/head/hands form whole constructive silhouettes with 0 outside bleed and >=85% overlap."""
    sc = _build_coated_person_scene(ppm=5.0)
    z_map = sc["z_map"]
    z_planes = sc["z_planes"]
    img_rgb = sc["img_rgb"]
    ppm = sc["ppm"]

    # 1a. Explicit object_assemblies amodal completion
    res_exp = apply_object_native_amodal(
        z_map,
        z_planes,
        object_assemblies=sc["object_assemblies"],
        focal_heroes=sc["focal_heroes"],
        adapted_rgb=img_rgb,
        is_framed=True,
        ppm=ppm,
    )
    assert res_exp["enabled"] is True
    assert res_exp["outside_bleed_px"] == 0, f"Expected 0 outside bleed px, got {res_exp['outside_bleed_px']}"

    comp = res_exp["completed_masks"]
    # Body (z=2) must be 1 CC and fill >= 85% of the coat-occluded torso/body region
    body_m = comp[2] > 0
    n_cc_body = int(cv2.connectedComponents(body_m.astype(np.uint8), connectivity=8)[0] - 1)
    assert n_cc_body == 1, f"Expected body silhouette cc == 1, got {n_cc_body}"

    coat_occluding_body = sc["coat_b"] & sc["body_gt"]
    body_occ_ratio = float((body_m & coat_occluding_body).sum()) / float(max(1, int(coat_occluding_body.sum())))
    assert body_occ_ratio >= 0.85, f"Body occluded support fill ratio {body_occ_ratio:.3f} < 0.85"

    # Head & hands (z=3) must fill >= 85% underneath hair_and_gloves (z=5)
    hh_m = comp[3] > 0
    hh_occ_region = sc["hair_gloves_b"] & sc["head_hands_gt"]
    hh_occ_ratio = float((hh_m & hh_occ_region).sum()) / float(max(1, int(hh_occ_region.sum())))
    assert hh_occ_ratio >= 0.85, f"Head/hands occluded support fill ratio {hh_occ_ratio:.3f} < 0.85"

    # Verify zero outside halo bleed into sky (z=0/z=1 outside entire person silhouette)
    person_union = sc["body_gt"] | sc["head_hands_gt"] | sc["coat_b"] | sc["hair_gloves_b"] | sc["scarf_hat_b"]
    bleed_body = int((body_m & (z_map != 2) & (~person_union)).sum())
    bleed_hh = int((hh_m & (z_map != 3) & (~person_union)).sum())
    assert bleed_body == 0 and bleed_hh == 0, f"Halo bleed outside silhouette: body={bleed_body}, hh={bleed_hh}"

    # Verify >= 85% adhesive overlap across every child/parent garment pair
    masks_list = [comp[i] for i in range(len(z_planes))]
    ov_res = verify_adhesive_overlap(
        masks_list,
        layer_metadata=res_exp["layer_metadata"],
        support_layer_indices=res_exp["support_layer_indices"],
        true_aperture_mask=res_exp["true_aperture_mask"],
        ppm=ppm,
    )
    assert ov_res["passed"] is True, f"Adhesive overlap failed: {ov_res['violations']}"
    assert ov_res["min_overlap_frac"] >= 0.85, ov_res

    # 1b. Offline inference fallback (object_assemblies=None) must also recover constructive body support
    res_inf = apply_object_native_amodal(
        z_map,
        z_planes,
        object_assemblies=None,
        focal_heroes=sc["focal_heroes"],
        adapted_rgb=img_rgb,
        is_framed=True,
        ppm=ppm,
    )
    assert res_inf["enabled"] is True and res_inf["outside_bleed_px"] == 0
    assert len(res_inf["object_assemblies"]) >= 1
    inf_body_ratio = float(((res_inf["completed_masks"][2] > 0) & coat_occluding_body).sum()) / float(max(1, int(coat_occluding_body.sum())))
    assert inf_body_ratio >= 0.85, f"Inferred assembly body fill ratio {inf_body_ratio:.3f} < 0.85"

    # 1c. Realize through SemanticAdaptationConverter + AssemblyGuide.plan_foam
    conv = SemanticAdaptationConverter()
    dec = conv.decompose(
        img_rgb,
        mode="shadowbox_framed",
        w_mm=sc["w_mm"],
        h_mm=sc["h_mm"],
        target_interior_layers=8,
        ppm=ppm,
        adaptation_plan=sc["plan"],
        allow_multipiece_applique=True,
        enable_pen_accents=True,
        peeler_result={"z_map": z_map, "focal_heroes": sc["focal_heroes"]},
    )
    pad_px = int(dec["pad_px"])
    dec_masks = dec["masks"]
    assert dec["support_layer_indices"], "Expected non-empty support_layer_indices from SemanticAdaptationConverter"
    mp_idxs_dec = [
        int(ec["layer_idx"])
        for ec in (dec.get("multipiece_layers") or [])
        if ec.get("is_multipiece_applique") and ec.get("layer_idx") is not None
    ]
    placements, _, _, _, _ = assembly_guide.plan_foam(
        dec_masks,
        dec["colors"],
        dec["bondings"],
        float(dec["ppm"]),
        has_frame=True,
        multipiece_layer_indices=mp_idxs_dec,
        layer_metadata=dec["layer_metadata"],
        support_layer_indices=dec["support_layer_indices"],
        amodal_protected_indices=dec["amodal_protected_indices"],
        true_aperture_bboxes_px=dec["true_aperture_bboxes_px"],
    )
    for pl in placements:
        assert int(pl.get("foam_over_air_px", 0)) == 0, f"foam_over_air_px != 0 on layer {pl}"
        assert int(pl.get("exposed_edge_violations", 0)) == 0, f"exposed_edge_violations != 0 on layer {pl}"
    print(f"[PASS] Test 1 (Coated Person): body_occ={body_occ_ratio:.3f}, hh_occ={hh_occ_ratio:.3f}, min_ov={ov_res['min_overlap_frac']:.3f}, foam_over_air=0")


def test_2_true_lower_z_apertures_and_open_frames() -> None:
    """Scenario 2: Glowing z=0 windows, open archway, U-arch/wreath, and inter-limb gaps remain >=95% open while shaded walls stay solid."""
    sc = _build_cottage_aperture_scene(ppm=5.0)
    z_map = sc["z_map"]
    z_planes = sc["z_planes"]
    ppm = sc["ppm"]

    # 2a. Architectural cottage apertures + eave-occluded wall
    res = apply_object_native_amodal(
        z_map,
        z_planes,
        object_assemblies=sc["object_assemblies"],
        focal_heroes=sc["plan"]["focal_heroes"],
        adapted_rgb=sc["img_rgb"],
        glow_z0_in=sc["win_mask"],
        is_framed=True,
        ppm=ppm,
    )
    t_ap = res["true_aperture_mask"]
    assert (t_ap & sc["win_mask"]).sum() >= 0.95 * sc["win_mask"].sum()
    assert (t_ap & sc["arch_mask"]).sum() >= 0.95 * sc["arch_mask"].sum()

    # Every wall/frame/roof layer above reveals_z_idx must keep >= 95% of window & archway area open
    for zi in (2, 3, 4):
        m_zi = res["completed_masks"][zi] > 0
        win_open_frac = 1.0 - float((m_zi & sc["win_mask"]).sum()) / float(max(1, int(sc["win_mask"].sum())))
        assert win_open_frac >= 0.95, f"Layer {zi} filled z=0 windows: open_frac={win_open_frac:.3f}"
        arch_open_frac = 1.0 - float((m_zi & sc["arch_mask"]).sum()) / float(max(1, int(sc["arch_mask"].sum())))
        assert arch_open_frac >= 0.95, f"Layer {zi} filled z=1 archway: open_frac={arch_open_frac:.3f}"

    # Shaded/eave-occluded wall region on layer 2 MUST remain solid (>= 95%)
    wall_m = res["completed_masks"][2] > 0
    eave_solid_frac = float((wall_m & sc["eave_occluded_wall"]).sum()) / float(max(1, int(sc["eave_occluded_wall"].sum())))
    assert eave_solid_frac >= 0.95, f"Eave-occluded wall was not completed solidly: {eave_solid_frac:.3f}"

    # Verify full converter + PeelIntegrity preserve apertures end-to-end
    conv = SemanticAdaptationConverter()
    dec = conv.decompose(
        sc["img_rgb"],
        mode="shadowbox_framed",
        w_mm=sc["w_mm"],
        h_mm=sc["h_mm"],
        target_interior_layers=5,
        ppm=ppm,
        adaptation_plan=sc["plan"],
        allow_multipiece_applique=True,
        peeler_result={"z_map": z_map, "focal_heroes": sc["plan"]["focal_heroes"]},
    )
    pad_px = int(dec["pad_px"])
    wall_idx = next(
        (i for i, md in enumerate(dec["layer_metadata"]) if md.get("part_role") == "cottage_walls"),
        2,
    )
    wall_dec = dec["masks"][wall_idx][pad_px:dec["masks"][wall_idx].shape[0] - pad_px, pad_px:dec["masks"][wall_idx].shape[1] - pad_px]
    win_rs = cv2.resize(sc["win_mask"].astype(np.uint8), (wall_dec.shape[1], wall_dec.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    arch_rs = cv2.resize(sc["arch_mask"].astype(np.uint8), (wall_dec.shape[1], wall_dec.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    dec_win_open = 1.0 - float((wall_dec & win_rs).sum()) / float(max(1, int(win_rs.sum())))
    dec_arch_open = 1.0 - float((wall_dec & arch_rs).sum()) / float(max(1, int(arch_rs.sum())))
    assert dec_win_open >= 0.95, f"Converted wall filled z=0 windows: open={dec_win_open:.3f}"
    assert dec_arch_open >= 0.95, f"Converted wall filled z=1 archway: open={dec_arch_open:.3f}"

    # 2b. Open-frame U-arch / wreath + exterior-connected inter-limb high-contrast bg_set gap
    H2, W2 = 240, 240
    z_planes_2 = [
        {"z_idx": 0, "role": "sky_backdrop", "swatch_name": "Ice Grey", "swatch_hex": "#F4F6F8", "anchor_mode": "base_full", "allow_multipiece": False},
        {"z_idx": 1, "role": "arch_surround", "swatch_name": "Deep Forest", "swatch_hex": "#1B4332", "anchor_mode": "frame_anchored", "allow_multipiece": False},
        {"z_idx": 2, "role": "figure_legs_and_body", "swatch_name": "Crimson", "swatch_hex": "#9E2A2B", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
        {"z_idx": 3, "role": "cloak_overlay", "swatch_name": "Gold", "swatch_hex": "#E09F3E", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
    ]
    z2 = np.zeros((H2, W2), dtype=np.int32)
    # Wreath/U-arch frame around border leaving open central circular void
    u_arch = np.zeros((H2, W2), dtype=np.uint8)
    cv2.circle(u_arch, (120, 120), 95, 1, -1)
    cv2.circle(u_arch, (120, 120), 65, 0, -1)
    z2[u_arch > 0] = 1
    wreath_void = np.zeros((H2, W2), dtype=bool)
    cv2_v = np.zeros((H2, W2), dtype=np.uint8)
    cv2.circle(cv2_v, (120, 120), 60, 1, -1)
    wreath_void = cv2_v > 0

    # Two-legged figure inside lower-right with clear exterior-connected high-contrast sky gap between legs
    fig_u8 = np.zeros((H2, W2), dtype=np.uint8)
    cv2.rectangle(fig_u8, (100, 90), (140, 130), 1, -1)  # upper body
    cv2.rectangle(fig_u8, (100, 130), (112, 180), 1, -1)  # left leg
    cv2.rectangle(fig_u8, (128, 130), (140, 180), 1, -1)  # right leg
    z2[fig_u8 > 0] = 2
    z2[95:132, 102:138] = 3  # cloak over upper body
    inter_leg_gap = np.zeros((H2, W2), dtype=bool)
    inter_leg_gap[132:178, 114:126] = True

    res2 = apply_object_native_amodal(
        z2,
        z_planes_2,
        adapted_rgb=_paint_z_map_rgb(z2, z_planes_2),
        is_framed=False,
        ppm=5.0,
    )
    # Wreath ring (z=1) must keep >=95% of central void open
    ring_m = res2["completed_masks"][1] > 0
    wreath_void_only = wreath_void & (z2 == 0)
    wreath_open_frac = 1.0 - float((ring_m & wreath_void_only).sum()) / float(max(1, int(wreath_void_only.sum())))
    assert wreath_open_frac >= 0.95, f"Enclosing wreath filled central void: {wreath_open_frac:.3f}"
    # Inter-leg gap must stay >= 95% open on figure layer (z=2)
    fig_m = res2["completed_masks"][2] > 0
    gap_open_frac = 1.0 - float((fig_m & inter_leg_gap).sum()) / float(max(1, int(inter_leg_gap.sum())))
    assert gap_open_frac >= 0.95, f"Inter-limb gap filled on layer 2: {gap_open_frac:.3f}"
    print(f"[PASS] Test 2 (True Apertures): win_open={dec_win_open:.3f}, arch_open={dec_arch_open:.3f}, eave_solid={eave_solid_frac:.3f}, gap_open={gap_open_frac:.3f}")


def _extract_non_pinhole_holes(
    mask: np.ndarray,
    *,
    ppm: float,
    pad_px: int = 0,
) -> List[Dict[str, Any]]:
    """Return connected hole components excluding < 15 mm^2 corner registration pinholes."""
    holes_u8 = (binary_fill_holes(mask) & (~mask)).astype(np.uint8)
    n_cc, _lbl, stats, cents = cv2.connectedComponentsWithStats(holes_u8, connectivity=8)
    h_m, w_m = mask.shape
    pinhole_max_px = 15.0 * (ppm ** 2)
    corner_lim_px = max(float(pad_px) + 2.0 * ppm, 8.0 * ppm)
    corners = ((0.0, 0.0), (float(w_m), 0.0), (0.0, float(h_m)), (float(w_m), float(h_m)))
    out: List[Dict[str, Any]] = []
    for k in range(1, n_cc):
        area = int(stats[k, cv2.CC_STAT_AREA])
        cx, cy = float(cents[k][0]), float(cents[k][1])
        if area < pinhole_max_px and any(math.hypot(cx - kx, cy - ky) <= corner_lim_px for kx, ky in corners):
            continue
        out.append({"area": area, "cx": cx, "cy": cy})
    return out


def _assert_coated_person_visual_halos(pdir: Path, label: str = "coated_person") -> None:
    """Assert L02 (body_silhouette) has 0 hand/hat cutouts and L01 keeps 1-2 smooth z=0 sky aperture holes."""
    sm = json.loads((pdir / "state_meta.json").read_text(encoding="utf-8"))
    ppm_state = float(sm.get("interior_ppm", sm.get("ppm", 5.0)))
    pad_px = int(sm.get("pad_px", 0))
    with np.load(pdir / "state_masks.npz") as npz:
        masks = [npz[f"m{i}"] > 0 for i in range(int(sm["n_interior_masks"]))]
    assert len(masks) >= 3, f"[{label}] Expected >= 3 interior masks, got {len(masks)}"

    def _check_pair(src_name: str, m_l01: np.ndarray, m_l02: np.ndarray, cur_ppm: float) -> None:
        l01_holes = _extract_non_pinhole_holes(m_l01, ppm=cur_ppm, pad_px=pad_px)
        assert 1 <= len(l01_holes) <= 2, (
            f"[{label}] {src_name} L01 expected 1 or 2 smooth z=0 sky aperture holes, got {len(l01_holes)}: {l01_holes}"
        )
        l01_area_px = sum(h["area"] for h in l01_holes)
        max_l01_area_px = 33000.0 * ((cur_ppm / 5.0) ** 2)
        assert l01_area_px <= max_l01_area_px, (
            f"[{label}] {src_name} L01 z=0 aperture area bloated ({l01_area_px} px > {max_l01_area_px:.0f} px): {l01_holes}"
        )

        l02_holes = _extract_non_pinhole_holes(m_l02, ppm=cur_ppm, pad_px=pad_px)
        h_m, w_m = m_l02.shape
        outer_sky_min_px = 4000.0 * (cur_ppm ** 2)
        outer_sky_holes = [h for h in l02_holes if h["area"] >= outer_sky_min_px]
        internal_holes = [h for h in l02_holes if h["area"] < outer_sky_min_px]
        assert len(outer_sky_holes) <= 1, (
            f"[{label}] {src_name} L02 (body_silhouette) has {len(outer_sky_holes)} outer sky holes (>1): {outer_sky_holes}"
        )
        assert len(internal_holes) <= 1, (
            f"[{label}] {src_name} L02 (body_silhouette) has {len(internal_holes)} internal cutouts "
            f"(expected <=1 inter-leg gap, 0 hand/hat cutouts): {internal_holes}"
        )
        for ih in internal_holes:
            is_inter_leg_gap = (0.60 * h_m <= ih["cy"] <= 0.90 * h_m) and (abs(ih["cx"] - 0.5 * w_m) <= 0.12 * w_m)
            assert is_inter_leg_gap, (
                f"[{label}] {src_name} L02 (body_silhouette) has C-shaped hand cutout or hat notch: {ih}"
            )

    _check_pair("state_masks", masks[1], masks[2], ppm_state)

    svg_masks = quality_gate.rasterize_svg_layers_at_ppm(pdir / "cricut_joy_xtra.svg", ppm=5.0)
    if len(svg_masks) >= 3:
        _check_pair("compiled_svg", svg_masks[1], svg_masks[2], 5.0)


def _assert_cottage_horizon_halos(pdir: Path, label: str = "cottage_apertures") -> None:
    """Assert L02 (cottage_walls) has 0 visible pixels peeking above L03 (hill) along left/right horizon into L01 sky."""
    sm = json.loads((pdir / "state_meta.json").read_text(encoding="utf-8"))
    pad_px = int(sm.get("pad_px", 0))
    ppm = float(sm.get("interior_ppm", sm.get("ppm", 5.0)))
    with np.load(pdir / "state_masks.npz") as npz:
        masks = [npz[f"m{i}"] > 0 for i in range(int(sm["n_interior_masks"]))]
    assert len(masks) >= 4, f"[{label}] Expected >= 4 interior masks, got {len(masks)}"
    h_m, w_m = masks[2].shape
    y0, y1 = (pad_px, h_m - pad_px) if pad_px > 0 else (0, h_m)
    x0, x1 = (pad_px, w_m - pad_px) if pad_px > 0 else (0, w_m)
    m2_in = masks[2][y0:y1, x0:x1]
    m3_in = masks[3][y0:y1, x0:x1]
    _, w_i = m2_in.shape
    bezel_inset_px = int(math.ceil(5.4 * ppm))
    flank = np.zeros_like(m2_in, dtype=bool)
    left_end = int(0.15 * w_i)
    right_start = int(0.85 * w_i)
    if bezel_inset_px < left_end:
        flank[:, bezel_inset_px:left_end] = True
    if right_start < w_i - bezel_inset_px:
        flank[:, right_start:w_i - bezel_inset_px] = True
    assert bool(flank.any()), f"[{label}] Empty horizon flank mask (w_i={w_i}, bezel_inset_px={bezel_inset_px})"
    peek_px = int((m2_in & (~m3_in) & flank).sum())
    assert peek_px == 0, f"[{label}] L02 (cottage_walls) has {peek_px} visible px peeking above L03 (hill) along horizon"


def test_3_e2e_generate_wasm_and_virtual_vm() -> None:
    """Scenario 3: Full E2E generation + CriCanvas.wasm (audit_joy_xtra.mjs) + VirtualCricutVM (0 errors) + physical limits."""
    sc_person = _build_coated_person_scene(ppm=5.0)
    sc_cottage = _build_cottage_aperture_scene(ppm=5.0)

    with tempfile.TemporaryDirectory(prefix="amodal_e2e_") as td:
        td_path = Path(td)
        for label, sc, spec_kw in (
            (
                "coated_person_e2e",
                sc_person,
                {
                    "prompt": "5x7 shadowbox with arch frame of a coated person with scarf hat and gloves",
                    "mode": "shadowbox_framed",
                    "w_mm": 127.0,
                    "h_mm": 177.8,
                    "frame_shape": "arch",
                    "max_layers": 12,
                    "allow_multipiece_applique": True,
                    "enable_pen_accents": True,
                    "converter_id": "semantic_adaptation",
                },
            ),
            (
                "cottage_aperture_e2e",
                sc_cottage,
                {
                    "prompt": "5x7 shadowbox with arch frame of a storybook cottage with glowing windows and open archway",
                    "mode": "shadowbox_framed",
                    "w_mm": 127.0,
                    "h_mm": 177.8,
                    "frame_shape": "arch",
                    "max_layers": 8,
                    "allow_multipiece_applique": True,
                    "converter_id": "semantic_adaptation",
                },
            ),
        ):
            spec = CraftSpec(**spec_kw)
            bundle, pdir = _run_host_driver_generate(sc, spec, td_path, label)
            assert bundle.qa_score == "10/10", f"[{label}] qa_score={bundle.qa_score}: {bundle.qa_checks}"
            assert bundle.qa_overall == "PASS", f"[{label}] qa_overall={bundle.qa_overall}"
            assert bundle.wasm_pass is True, f"[{label}] wasm_pass=False"
            assert bundle.est_cut_min <= 35.0, f"[{label}] est_cut_min={bundle.est_cut_min}"

            svg_path = pdir / "cricut_joy_xtra.svg"
            assert svg_path.is_file()
            svg_kb = svg_path.stat().st_size / 1024.0
            assert svg_kb <= 650.0, f"[{label}] svg_kb={svg_kb:.1f} > 650"

            wasm_row = run_wasm_single(str(svg_path), expect_pen=0, target_w_mm=spec.w_mm, target_h_mm=spec.h_mm)
            assert wasm_row.get("pass") is True, f"[{label}] WASM failed: {wasm_row}"
            assert float(wasm_row.get("scale_err_mm", 99.0)) <= 0.05, f"[{label}] scale_err_mm={wasm_row.get('scale_err_mm')}"

            manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
            mp_idxs = sorted({
                int(s["layer_idx"])
                for s in (manifest.get("swatches") or [])
                if s.get("is_multipiece_applique") and s.get("layer_idx") is not None
            })
            vm_rep = quality_gate.simulate_virtual_cricut(
                svg_path,
                target_w_mm=spec.w_mm,
                target_h_mm=spec.h_mm,
                wasm_row=wasm_row,
                allow_multipiece_layers=mp_idxs,
                run_wasm=False,
            )
            assert vm_rep.passed and vm_rep.error_count == 0, (
                f"[{label}] VirtualCricutVM failed: {[f for f in vm_rep.findings if f.severity == 'ERROR']}"
            )
            # Verify max_pieces == 1 on all non-multipiece structural sheets
            cut_groups, _, _ = quality_gate._inspect_svg_layers_at_ppm(svg_path, ppm=4.0)
            for l_i, (_gid, paths_g) in enumerate(cut_groups):
                if l_i not in mp_idxs:
                    geom_i, _ = quality_gate._extract_svg_hole_details_mm(paths_g)
                    if geom_i is not None and not geom_i.is_empty:
                        n_geoms = len(geom_i.geoms) if hasattr(geom_i, "geoms") else 1
                        assert n_geoms == 1, f"[{label}] Structural layer L{l_i:02d} has {n_geoms} pieces != 1"
            if label == "coated_person_e2e":
                _assert_coated_person_visual_halos(pdir, label=label)
            elif label == "cottage_aperture_e2e":
                _assert_cottage_horizon_halos(pdir, label=label)

        # Also exercise pure offline generate_project(..., api_key=None) on coated person
        spec_off = CraftSpec(
            prompt="5x7 shadowbox with arch frame of a coated person",
            mode="shadowbox_framed",
            w_mm=127.0,
            h_mm=177.8,
            frame_shape="arch",
            max_layers=8,
            allow_multipiece_applique=False,
            converter_id="semantic_adaptation",
        )
        res_off = generate_project(
            sc_person["img_rgb"],
            spec_off,
            td_path,
            run_wasm_single,
            project_id="coated_offline_e2e",
            api_key=None,
        )
        assert res_off.qa_score == "10/10" and res_off.qa_overall == "PASS" and res_off.wasm_pass is True
    print("[PASS] Test 3 (Full E2E + CriCanvas.wasm + VirtualCricutVM): 10/10 PASS, 0 VM errors, scale_err <= 0.05")


def test_4_legacy_converter_backward_compatibility() -> None:
    """Scenario 4: Default CraftSpec is semantic_adaptation, legacy missing converter_id maps to v8_peel_hardened, and all 4 legacy converters pass."""
    assert CraftSpec(prompt="test").converter_id == "semantic_adaptation"
    assert CraftSpec.from_dict({"prompt": "legacy"}).converter_id == "v8_peel_hardened"

    # Build a clean multi-band sample image suitable for all 4 legacy converters
    H, W = 350, 250
    img = np.full((H, W, 3), 245, dtype=np.uint8)
    img[:140, :] = (28, 45, 78)
    img[140:250, :] = (46, 110, 118)
    img[250:, :] = (32, 68, 48)
    cv2.circle(img, (125, 130), 55, (195, 65, 58), -1)
    cv2.rectangle(img, (95, 175), (155, 295), (218, 165, 62), -1)

    with tempfile.TemporaryDirectory(prefix="amodal_legacy_") as td:
        td_path = Path(td)
        for cid in ("v8_peel_hardened", "chroma_focal_lock", "ornate_interior", "object_first_saliency"):
            sp = CraftSpec(
                prompt="5x7 shadowbox of a sunlit lantern tower over pine hills",
                mode="shadowbox_framed",
                w_mm=127.0,
                h_mm=177.8,
                frame_shape="arch",
                max_layers=8,
                converter_id=cid,
                use_semantic_adaptation=False,
            )
            res = generate_project(img, sp, td_path, run_wasm_single, project_id=f"legacy_{cid}")
            assert res.qa_score == "10/10" and res.qa_overall == "PASS", f"[{cid}] failed: {res.qa_checks}"
            assert res.wasm_pass is True, f"[{cid}] wasm_pass=False"
            vm_rep = quality_gate.simulate_virtual_cricut(
                td_path / f"legacy_{cid}" / "cricut_joy_xtra.svg",
                target_w_mm=127.0,
                target_h_mm=177.8,
                run_wasm=False,
            )
            assert vm_rep.passed and vm_rep.error_count == 0, f"[{cid}] VM errors: {vm_rep.findings}"
    print("[PASS] Test 4 (Legacy Backward Compatibility): all 4 legacy converters pass 10/10 + WASM + VM")


def test_5_adversarial_100pct_occluded_subparts_and_identical_bases() -> None:
    """Scenario 5: 100%-occluded subparts (hands under gloves, head under hair) and identical-silhouette supporting bases survive all pruning/dedup passes."""
    ppm = 5.0
    H, W = 300, 300
    # Canvas with base (L0), identical-silhouette amodal_base (L1), 100%-occluded subpart (L2), covering overlay (L3)
    base_m = np.ones((H, W), dtype=bool)
    ident_base_m = np.zeros((H, W), dtype=bool)
    ident_base_m[40:260, 40:260] = True  # L1: identical silhouette to L2 or L1/L2 pair
    ident_base_clone = ident_base_m.copy()  # L2: identical silhouette supporting base!

    subpart_100pct = np.zeros((H, W), dtype=bool)
    subpart_100pct[90:160, 100:200] = True  # L3: 100% occluded by L4 (hands under gloves)

    overlay_m = np.zeros((H, W), dtype=bool)
    overlay_m[75:180, 85:215] = True  # L4: completely covers L3!

    # 5a. _filter_applique_sheet must NOT prune L3 as color-mismatched bleed shard inside other hero bbox
    lab_full = np.zeros((H, W, 3), dtype=np.float32)
    lab_full[:, :] = (25.0, 5.0, -25.0)  # dark blue everywhere in adapted_rgb (gloves/coat color!)
    own_lab = np.array([78.0, 15.0, 22.0], dtype=np.float32)  # warm peach skin
    hero_boxes_by_z = {4: [(70, 80, 185, 220)]}  # other hero owns this region!
    hero_labs_by_z = {4: np.array([25.0, 5.0, -25.0], dtype=np.float32)}
    valid_full = np.ones((H, W), dtype=bool)

    filt_m, filt_pcs = _filter_applique_sheet(
        subpart_100pct,
        ppm,
        is_framed=True,
        w_mm=60.0,
        h_mm=60.0,
        plane_z_idx=3,
        hero_boxes_by_z=hero_boxes_by_z,
        lab_full=lab_full,
        own_lab=own_lab,
        hero_labs_by_z=hero_labs_by_z,
        valid_in_full=valid_full,
        occ_above_mask=overlay_m,
        is_amodal_assembly=True,
    )
    assert int(filt_m.sum()) > 0 and len(filt_pcs) == 1, (
        f"100%-occluded subpart pruned by _filter_applique_sheet: sum={filt_m.sum()}, pcs={filt_pcs}"
    )

    # 5b. _apply_applique_piece_hygiene must preserve 100%-occluded subpart when layer_metadata marks it amodal
    hyg_masks = [base_m, ident_base_m, subpart_100pct, overlay_m]
    hyg_colors = ["#1B2A4A", "#227C88", "#F1C49F", "#3D2B1F"]
    hyg_bondings = ["BASE_SHEET", "FOAM_TAPE", "FLAT_GLUE", "FLAT_GLUE"]
    hyg_meta = [
        {"layer_idx": 0, "support_mode": None},
        {"layer_idx": 1, "support_mode": "amodal_base", "amodal_completed": True, "assembly_ids": ["char_1"], "part_role": "body"},
        {"layer_idx": 2, "support_mode": "occluded_subpart", "amodal_completed": True, "parent_z_idx": 1, "support_layer_idx": 1, "assembly_ids": ["char_1"], "part_role": "hands"},
        {"layer_idx": 3, "support_mode": "overlay_detail", "parent_z_idx": 2, "support_layer_idx": 2, "assembly_ids": ["char_1"], "part_role": "gloves"},
    ]
    hyg_mp = [
        {
            "layer_idx": 2,
            "role": "hands",
            "piece_count": 1,
            "is_multipiece_applique": True,
            "pieces": [{"centroid_px": [150.0, 125.0], "area_mm2": float(subpart_100pct.sum()) / (ppm * ppm)}],
        }
    ]
    adapted_rgb_mismatch = np.full((H, W, 3), (30, 40, 80), dtype=np.uint8)
    out_hm, out_hmp = _apply_applique_piece_hygiene(
        hyg_masks,
        hyg_mp,
        ppm,
        60.0,
        60.0,
        hero_boxes_by_layer={3: [(70, 80, 185, 220)]},
        all_hero_boxes=[(70, 80, 185, 220)],
        bondings=hyg_bondings,
        adapted_rgb=adapted_rgb_mismatch,
        colors=hyg_colors,
        layer_metadata=hyg_meta,
        support_layer_indices={2: 1, 3: 2},
    )
    assert int(out_hm[2].sum()) > 0 and out_hmp[0]["piece_count"] >= 1, (
        f"100%-occluded subpart pruned by _apply_applique_piece_hygiene: sum={out_hm[2].sum()}, mp={out_hmp}"
    )

    # 5c. PeelIntegrity.harden_stack must preserve BOTH identical-silhouette base (L1==L2) AND 100%-occluded subpart (L3 under L4)
    peel_masks = [base_m, ident_base_m, ident_base_clone, subpart_100pct, overlay_m]
    peel_colors = ["#1B2A4A", "#227C88", "#2B6CB0", "#F1C49F", "#3D2B1F"]
    peel_bondings = ["BASE_SHEET", "FOAM_TAPE", "FLAT_GLUE", "FLAT_GLUE", "FLAT_GLUE"]
    peel_meta = [
        {"layer_idx": 0},
        {"layer_idx": 1, "support_mode": "amodal_base", "amodal_completed": True, "assembly_ids": ["char_1"], "part_role": "back_body"},
        {"layer_idx": 2, "support_mode": "amodal_base", "amodal_completed": True, "parent_z_idx": 1, "support_layer_idx": 1, "assembly_ids": ["char_1"], "part_role": "torso_base"},
        {"layer_idx": 3, "support_mode": "occluded_subpart", "amodal_completed": True, "parent_z_idx": 2, "support_layer_idx": 2, "assembly_ids": ["char_1"], "part_role": "hands"},
        {"layer_idx": 4, "support_mode": "overlay_detail", "parent_z_idx": 3, "support_layer_idx": 3, "assembly_ids": ["char_1"], "part_role": "gloves"},
    ]
    h_masks, h_cols, h_bonds, _, h_log = peel_integrity.harden_stack(
        peel_masks,
        peel_colors,
        peel_bondings,
        ppm,
        multipiece_layer_indices=[3, 4],
        support_layer_indices={2: 1, 3: 2, 4: 3},
        amodal_protected_indices=[1, 2, 3],
        layer_metadata=peel_meta,
    )
    assert len(h_masks) == 5, f"Expected all 5 layers (including identical silhouette & 100% occluded subpart) to survive harden_stack, got {len(h_masks)}: {h_log}"
    assert int(h_masks[3].sum()) > 0 and int(h_masks[2].sum()) > 0
    print("[PASS] Test 5 (100%-Occluded Subparts & Identical-Silhouette Bases): survived all pruning & dedup passes")


def test_6_adversarial_compact_budget_compression() -> None:
    """Scenario 6: Compact budget compression (max_layers=6, gentle_hands, time_budget_min=30) keeps 1:1 index alignment and protects amodal parents."""
    ppm = 5.0
    H, W = 360, 300
    # Build 8 interior layers (1 base + 3 non-assembly scenic layers + 4 coated-person assembly layers)
    # and compress to target_interior_layers=4 / max_layers=6
    z_planes = [
        {"z_idx": 0, "role": "sky_glow", "swatch_name": "Pale Butter", "swatch_hex": "#F9EBB2", "anchor_mode": "base_full", "allow_multipiece": False},
        {"z_idx": 1, "role": "distant_haze", "swatch_name": "Powder Blue", "swatch_hex": "#8BAAC8", "anchor_mode": "frame_anchored", "allow_multipiece": False},
        {"z_idx": 2, "role": "far_hills", "swatch_name": "Slate Teal", "swatch_hex": "#4E748A", "anchor_mode": "frame_anchored", "allow_multipiece": False},
        {"z_idx": 3, "role": "mid_meadow", "swatch_name": "Sage", "swatch_hex": "#6E8B74", "anchor_mode": "frame_anchored", "allow_multipiece": False},
        {"z_idx": 4, "role": "body_silhouette", "swatch_name": "Ocean Teal", "swatch_hex": "#227C88", "anchor_mode": "frame_anchored", "allow_multipiece": False},
        {"z_idx": 5, "role": "head_and_hands", "swatch_name": "Apricot", "swatch_hex": "#F1C49F", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
        {"z_idx": 6, "role": "coat", "swatch_name": "Crimson", "swatch_hex": "#B23A48", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
        {"z_idx": 7, "role": "hair_and_gloves", "swatch_name": "Espresso", "swatch_hex": "#3D2B1F", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
    ]
    z_map = np.ones((H, W), dtype=np.int32)
    z_map[:80, :] = 0
    z_map[180:240, :] = 2
    z_map[240:, :] = 3
    # Coated person assembly
    z_map[110:320, 105:195] = 4  # body
    cv2.circle(z_map, (150, 82), 28, 5, -1)  # head
    cv2.circle(z_map, (85, 200), 16, 5, -1)  # left hand
    cv2.circle(z_map, (215, 200), 16, 5, -1)  # right hand
    z_map[125:255, 95:205] = 6  # coat covering torso
    cv2.ellipse(z_map, (150, 74), (30, 26), 0, 180, 360, 7, -1)  # hair over head
    cv2.circle(z_map, (83, 202), 13, 7, -1)  # glove
    cv2.circle(z_map, (217, 202), 13, 7, -1)  # glove

    assemblies = [
        {
            "assembly_id": "coated_character",
            "name": "Coated Person",
            "bbox_1000": [120, 210, 900, 790],
            "base_z_idx": 4,
            "parts": [
                {"z_idx": 4, "part_role": "body_silhouette", "support_mode": "amodal_base"},
                {"z_idx": 5, "part_role": "head_and_hands", "support_mode": "occluded_subpart", "parent_z_idx": 4},
                {"z_idx": 6, "part_role": "coat", "support_mode": "overlay_detail", "parent_z_idx": 4},
                {"z_idx": 7, "part_role": "hair_and_gloves", "support_mode": "overlay_detail", "parent_z_idx": 5},
            ],
            "true_apertures": [],
        }
    ]
    plan = {
        "mode": "shadowbox_framed",
        "focal_subjects": ["coated person"],
        "focal_heroes": [{"name": "coated person", "target_z_idx": 4, "bbox_1000": [120, 210, 900, 790]}],
        "z_planes": z_planes,
        "object_assemblies": assemblies,
        "frame_recommendation": {"shape": "none", "style": "clean"},
    }
    img_rgb = _paint_z_map_rgb(z_map, z_planes)

    # 6a. Compress inside SemanticAdaptationConverter.decompose to target_interior_layers=5
    conv = SemanticAdaptationConverter()
    dec = conv.decompose(
        img_rgb,
        mode="shadowbox_framed",
        w_mm=100.0,
        h_mm=120.0,
        target_interior_layers=5,
        ppm=ppm,
        adaptation_plan=plan,
        allow_multipiece_applique=True,
        peeler_result={"z_map": z_map, "focal_heroes": plan["focal_heroes"]},
    )
    masks = dec["masks"]
    meta = dec["layer_metadata"]
    sup = dec["support_layer_indices"]
    rem_asms = dec["object_assemblies"]
    assert len(masks) <= 5, f"Expected <= 5 compressed layers, got {len(masks)}"
    assert len(meta) == len(masks), f"Metadata length {len(meta)} != masks {len(masks)}"
    for c_i, p_i in sup.items():
        assert 0 <= p_i < c_i < len(masks), f"Invalid support mapping {c_i}->{p_i} for {len(masks)} masks"
        assert meta[c_i].get("support_layer_idx") == p_i
    # Active amodal parents must have survived ahead of non-assembly filler layers
    roles_kept = {m.get("part_role") for m in meta if m.get("part_role")}
    assert "body_silhouette" in roles_kept and "head_and_hands" in roles_kept, (
        f"Amodal parent layers were merged away before non-assembly layers: {roles_kept}"
    )
    assert rem_asms and all(0 <= int(p["z_idx"]) < len(masks) for p in rem_asms[0]["parts"]), (
        f"object_assemblies indices out of bounds after compression: {rem_asms}"
    )

    # 6b. Full compact-budget pipeline with max_layers=6, ergonomic_preset="gentle_hands", time_budget_min=30
    with tempfile.TemporaryDirectory(prefix="amodal_compact_") as td:
        spec_compact = CraftSpec(
            prompt="6in diecut cake topper of a rounded winter cottage at twilight",
            mode="diecut_cake_topper",
            w_mm=152.4,
            h_mm=152.4,
            frame_shape="none",
            max_layers=6,
            ergonomic_preset="gentle_hands",
            time_budget_min=30,
            allow_multipiece_applique=True,
            converter_id="semantic_adaptation",
        )
        # Clean 6-layer rounded-contour cottage (no acute <45 deg tips, pad_px=0 in diecut_cake_topper)
        # so gentle_hands (>= 1.60 mm peel necks) + max_layers=6 + 30 min budget passes 10/10 PASS + WASM!
        hc6, wc6 = 762, 762
        zm_6 = np.full((hc6, wc6), -1, dtype=np.int32)
        fg_6 = np.zeros((hc6, wc6), dtype=np.uint8)
        cv2.circle(fg_6, (381, 390), 270, 1, -1)
        zm_6[fg_6 > 0] = 1
        zm_6[520:660, 110:652] = 2
        zm_6[fg_6 == 0] = -1
        # Rounded cottage body (z=2)
        cv2.rectangle(zm_6, (215, 340), (547, 610), 2, -1)
        cv2.ellipse(zm_6, (381, 340), (166, 120), 0, 180, 360, 2, -1)
        # Glowing z=0 circular window
        cv2.circle(zm_6, (381, 320), 38, 0, -1)
        # Open z=1 rounded doorway arch
        cv2.rectangle(zm_6, (338, 465), (424, 595), 1, -1)
        cv2.circle(zm_6, (381, 465), 43, 1, -1)
        # Archway surround (z=3) — thick >= 12 mm surround cleanly below the window
        surr_u8 = np.zeros((hc6, wc6), dtype=np.uint8)
        cv2.rectangle(surr_u8, (295, 465), (467, 605), 1, -1)
        cv2.circle(surr_u8, (381, 465), 86, 1, -1)
        zm_6[(surr_u8 > 0) & (zm_6 != 1)] = 3
        # Rounded dome roof cap (z=4) overlapping upper wall
        cv2.ellipse(zm_6, (381, 335), (185, 130), 0, 180, 360, 4, -1)
        # Finial accent (z=5) atop roof
        cv2.ellipse(zm_6, (381, 205), (42, 32), 0, 0, 360, 5, -1)

        zp_6 = [
            {"z_idx": 0, "role": "glowing_window", "swatch_name": "Pale Butter", "swatch_hex": "#F9EBB2", "anchor_mode": "base_full", "allow_multipiece": False},
            {"z_idx": 1, "role": "night_sky_and_archway", "swatch_name": "Midnight Navy", "swatch_hex": "#1B2A4A", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 2, "role": "cottage_walls", "swatch_name": "Dusty Blue", "swatch_hex": "#6C8EAD", "anchor_mode": "frame_anchored", "allow_multipiece": False},
            {"z_idx": 3, "role": "archway_surround", "swatch_name": "Forest Pine", "swatch_hex": "#2E5A44", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
            {"z_idx": 4, "role": "dome_roof", "swatch_name": "Terracotta", "swatch_hex": "#9E4735", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
            {"z_idx": 5, "role": "roof_finial", "swatch_name": "Marigold", "swatch_hex": "#F2A922", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
        ]
        asms_6 = [
            {
                "assembly_id": "dome_cottage",
                "name": "Dome Cottage",
                "bbox_1000": [150, 150, 880, 850],
                "base_z_idx": 2,
                "parts": [
                    {"z_idx": 2, "part_role": "cottage_walls", "support_mode": "amodal_base"},
                    {"z_idx": 3, "part_role": "archway_surround", "support_mode": "enclosing_frame", "parent_z_idx": 2},
                    {"z_idx": 4, "part_role": "dome_roof", "support_mode": "occluded_subpart", "parent_z_idx": 2},
                    {"z_idx": 5, "part_role": "roof_finial", "support_mode": "overlay_detail", "parent_z_idx": 4},
                ],
                "true_apertures": [
                    {"kind": "window", "reveals_z_idx": 0, "bbox_1000": [400, 435, 530, 565]},
                    {"kind": "archway", "reveals_z_idx": 1, "bbox_1000": [540, 435, 775, 565]},
                ],
            }
        ]
        rgb_6 = np.full((hc6, wc6, 3), 255, dtype=np.uint8)
        for zi_6, zp_item in enumerate(zp_6):
            rgb_6[zm_6 == zi_6] = _hex_to_rgb(zp_item["swatch_hex"])
        sc_6b = {
            "img_rgb": rgb_6,
            "plan": {
                "mode": "diecut_cake_topper",
                "mood": "cozy twilight",
                "story_essence": "Rounded dome cottage with glowing window and open archway",
                "focal_subjects": ["dome cottage", "glowing window"],
                "focal_heroes": [{"name": "dome cottage", "target_z_idx": 2, "bbox_1000": [150, 150, 880, 850]}],
                "z_planes": zp_6,
                "object_assemblies": asms_6,
                "frame_recommendation": {"shape": "none", "style": "clean"},
            },
        }
        bundle, pdir = _run_host_driver_generate(sc_6b, spec_compact, Path(td), "compact_gentle_30m")
        assert bundle.qa_score == "10/10" and bundle.qa_overall == "PASS", f"{bundle.qa_checks} {bundle.severe_defects}"
        assert bundle.wasm_pass is True
        assert bundle.est_cut_min <= 30.0, f"Exceeded 30 min budget: {bundle.est_cut_min}"
        man = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
        assert len(man["swatches"]) <= 6, f"Exceeded 6 layers: {len(man['swatches'])}"
        # Every swatch row with support_layer_idx must point to a strictly lower layer index
        for sw in man["swatches"]:
            if sw.get("support_layer_idx") is not None:
                assert 0 <= int(sw["support_layer_idx"]) < int(sw["layer_idx"]) < len(man["swatches"])
        assert any(s.get("support_layer_idx") is not None for s in man["swatches"]), man["swatches"]
    print(f"[PASS] Test 6 (Compact Compression): len={len(masks)}, roles={sorted(roles_kept)}, gentle_30m={bundle.est_cut_min:.1f}m")


def test_7_adversarial_sibling_non_bleed_and_narrow_occluders() -> None:
    """Scenario 7: Non-ancestor sibling coat pixels do NOT bloat head_and_hands U_k, and <1.10 mm narrow occluders survive via geodesic fallback with 0 outside bleed."""
    ppm = 10.0  # 10 px/mm so 0.45 mm setback = 4-5 px, 0.80 mm strap = 8 px (< 1.10 mm!)
    H, W = 240, 240
    z_planes = [
        {"z_idx": 0, "role": "sky", "swatch_hex": "#E8F1F8", "anchor_mode": "base_full"},
        {"z_idx": 1, "role": "backdrop", "swatch_hex": "#28374E", "anchor_mode": "frame_anchored"},
        {"z_idx": 2, "role": "body_silhouette", "swatch_hex": "#227C88", "anchor_mode": "frame_anchored"},
        {"z_idx": 3, "role": "head_and_hands", "swatch_hex": "#F1C49F", "anchor_mode": "multipiece_applique"},
        {"z_idx": 4, "role": "coat", "swatch_hex": "#B23A48", "anchor_mode": "multipiece_applique"},
        {"z_idx": 5, "role": "gloves_and_straps", "swatch_hex": "#3D2B1F", "anchor_mode": "multipiece_applique"},
    ]
    z_map = np.ones((H, W), dtype=np.int32)
    z_map[40:210, 120:190] = 2  # body base
    # head_and_hands (z=3): two hand lobes separated by a 7-px (0.70 mm < 1.10 mm) wrist strap at z=5
    z_map[60:95, 115:155] = 3     # head
    z_map[120:150, 30:58] = 3     # wrist/arm lobe A
    z_map[120:150, 88:116] = 3    # hand lobe B
    # Narrow 0.70 mm (7 px tall x 34 px wide) strap/cuff at z=5 bridging lobe A and lobe B (width < 1.10 mm so 0.45 mm erosion drops its core!)
    z_map[131:138, 56:90] = 5
    # Sibling coat (z=4, parent=2 — NOT descendant of z=3!) adjacent to z=3 head & hand lobe B
    z_map[96:185, 116:195] = 4

    assemblies = [
        {
            "assembly_id": "char_sib",
            "name": "Character",
            "bbox_1000": [150, 100, 900, 850],
            "base_z_idx": 2,
            "parts": [
                {"z_idx": 2, "part_role": "body_silhouette", "support_mode": "amodal_base"},
                {"z_idx": 3, "part_role": "head_and_hands", "support_mode": "occluded_subpart", "parent_z_idx": 2},
                {"z_idx": 4, "part_role": "coat", "support_mode": "overlay_detail", "parent_z_idx": 2},
                {"z_idx": 5, "part_role": "gloves_and_straps", "support_mode": "overlay_detail", "parent_z_idx": 3},
            ],
            "true_apertures": [],
        }
    ]
    t_ap = np.zeros((H, W), dtype=bool)
    res_3 = complete_amodal_part_mask(3, z_map, z_planes, assemblies, t_ap, ppm=ppm)
    assert res_3["outside_bleed_px"] == 0, f"Outside bleed detected: {res_3['outside_bleed_px']}"

    coat_only = (z_map == 4)
    assert not (res_3["U_k"] & coat_only).any(), "Sibling coat pixels leaked into head_and_hands U_k!"
    assert not (res_3["mask"] & coat_only).any(), "Sibling coat pixels bloated head_and_hands mask!"

    # Verify the < 1.10 mm narrow strap (0.70 mm) was dropped from U_k_core by 0.45 mm setback
    # yet survived via narrow_fallback and bridged lobe A to lobe B!
    strap_region = np.zeros((H, W), dtype=bool)
    strap_region[131:138, 65:81] = True
    assert not (res_3["U_k_core"] & strap_region).any(), "0.70 mm strap unexpectedly survived raw 0.45 mm U_k_core erosion"
    assert res_3["narrow_fallback_px"] > 0, "Expected narrow_fallback_px > 0 for < 1.10 mm strap"
    assert (res_3["mask"] & strap_region).any(), "Narrow < 1.10 mm strap failed to survive in completed mask!"
    # Check lobe A (135, 45) and lobe B (135, 102) are in the same connected component of res_3['mask']!
    _, lbl3 = cv2.connectedComponents(res_3["mask"].astype(np.uint8), connectivity=8)
    assert lbl3[135, 45] > 0 and lbl3[135, 45] == lbl3[135, 102], "Narrow strap bridge failed to connect split hand lobes"
    print(f"[PASS] Test 7 (Sibling Non-Bleed & <1.10 mm Narrow Occluder): narrow_fallback_px={res_3['narrow_fallback_px']}, bleed=0")


def test_8_adversarial_checkpoint_resume() -> None:
    """Scenario 8: AdaptationPlan.from_dict and POST /api/projects/{id}/resume ('adapted' & 'layers') preserve object_assemblies, layer_metadata, and support_layer_indices."""
    sc = _build_coated_person_scene(ppm=5.0)

    # 8a. AdaptationPlan.from_dict round-trip
    ap_obj = AdaptationPlan.from_dict(sc["plan"])
    ap_dict = ap_obj.to_dict()
    assert len(ap_dict["object_assemblies"]) == 1
    assert ap_dict["object_assemblies"][0]["parts"][1]["support_mode"] == "occluded_subpart"
    assert ap_dict["object_assemblies"][0]["parts"][1]["parent_z_idx"] == 2

    # 8b. FastAPI TestClient resume_from='adapted' and resume_from='layers' on isolated temp PROJECTS_DIR
    import server.app as server_app

    orig_dir = server_app.PROJECTS_DIR
    with tempfile.TemporaryDirectory(prefix="amodal_resume_") as td:
        td_path = Path(td)
        server_app.PROJECTS_DIR = td_path
        try:
            spec = CraftSpec(
                prompt="5x7 shadowbox with arch frame of a coated person",
                mode="shadowbox_framed",
                w_mm=127.0,
                h_mm=177.8,
                frame_shape="arch",
                max_layers=12,
                allow_multipiece_applique=True,
                converter_id="semantic_adaptation",
            )
            b1, pdir = _run_host_driver_generate(sc, spec, td_path, "resume_coated_01")
            assert b1.qa_score == "10/10"
            src_bytes_v1 = (pdir / "source.png").read_bytes()
            adapted_bytes_v1 = (pdir / "adapted.png").read_bytes()
            plan_v1 = json.loads((pdir / "adaptation_plan.json").read_text(encoding="utf-8"))
            assert len(plan_v1.get("object_assemblies") or []) == 1

            client = TestClient(server_app.app)
            with unittest.mock.patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}):
                # Resume from 'adapted' (change frame_shape arch -> oval)
                r_ad = client.post(
                    "/api/projects/resume_coated_01/resume",
                    json={
                        "resume_from": "adapted",
                        "spec_updates": {"frame_shape": "oval"},
                    },
                )
                assert r_ad.status_code == 200, f"resume_from='adapted' failed: {r_ad.status_code} {r_ad.text}"
                b2 = r_ad.json()
                assert b2["version"] == 2 and b2["qa_score"] == "10/10" and b2["qa_overall"] == "PASS"
                assert b2["wasm_pass"] is True
                assert (pdir / "source.png").read_bytes() == src_bytes_v1
                assert (pdir / "adapted.png").read_bytes() == adapted_bytes_v1
                plan_v2 = json.loads((pdir / "adaptation_plan.json").read_text(encoding="utf-8"))
                assert plan_v2.get("object_assemblies") == plan_v1.get("object_assemblies"), (
                    "object_assemblies lost or mutated across resume_from='adapted'"
                )
                sw_v2 = b2.get("swatches") or []
                assert any(s.get("amodal_completed") is True for s in sw_v2), f"amodal_completed missing after adapted resume: {sw_v2}"
                assert any(s.get("support_layer_idx") is not None for s in sw_v2), f"support_layer_idx missing after adapted resume: {sw_v2}"

                # Resume from 'layers' (recolor a layer without touching source.png/adapted.png/interior_masks)
                r_ly = client.post(
                    "/api/projects/resume_coated_01/resume",
                    json={
                        "resume_from": "layers",
                        "layer_color_overrides": {"4": "#8C2F39"},
                    },
                )
                assert r_ly.status_code == 200, f"resume_from='layers' failed: {r_ly.status_code} {r_ly.text}"
                b3 = r_ly.json()
                assert b3["version"] == 3 and b3["qa_score"] == "10/10" and b3["qa_overall"] == "PASS"
                assert b3["wasm_pass"] is True
                assert (pdir / "source.png").read_bytes() == src_bytes_v1
                assert (pdir / "adapted.png").read_bytes() == adapted_bytes_v1
                plan_v3 = json.loads((pdir / "adaptation_plan.json").read_text(encoding="utf-8"))
                assert plan_v3.get("object_assemblies") == plan_v1.get("object_assemblies")
                sw_v3 = b3.get("swatches") or []
                assert any(s.get("amodal_completed") is True for s in sw_v3), f"amodal_completed lost on layers resume: {sw_v3}"
                assert any(s.get("support_layer_idx") is not None for s in sw_v3), f"support_layer_idx lost on layers resume: {sw_v3}"
                sm_v3 = json.loads((pdir / "state_meta.json").read_text(encoding="utf-8"))
                int_lm = sm_v3.get("interior_layer_meta") or []
                assert any(isinstance(m, dict) and m.get("amodal_completed") is True for m in int_lm), (
                    f"interior_layer_meta lost amodal_completed on layers resume: {int_lm}"
                )
        finally:
            server_app.PROJECTS_DIR = orig_dir
    print("[PASS] Test 8 (Checkpoint Resume adapted & layers): object_assemblies, layer_metadata, support_layer_indices preserved")


def test_9_adversarial_contour_relief_and_cumulative_non_regression() -> None:
    """Scenario 9: object_native_amodal stays cleanly scoped out of contour_relief, diecut_cumulative_aperture_stack, and led_lightbox."""
    assert is_object_native_mode_enabled(style_profile="classic", diecut_cumulative_aperture_stack=False, mode="shadowbox_framed") is True
    assert is_object_native_mode_enabled(style_profile="contour_relief", diecut_cumulative_aperture_stack=False, mode="shadowbox_framed") is False
    assert is_object_native_mode_enabled(style_profile="classic", diecut_cumulative_aperture_stack=True, mode="diecut_ornament") is False
    assert is_object_native_mode_enabled(style_profile="classic", diecut_cumulative_aperture_stack=False, mode="led_lightbox") is False

    sc = _build_coated_person_scene(ppm=5.0)
    for kw in (
        {"style_profile": "contour_relief"},
        {"diecut_cumulative_aperture_stack": True},
        {"mode": "led_lightbox"},
    ):
        res = apply_object_native_amodal(sc["z_map"], sc["z_planes"], object_assemblies=sc["object_assemblies"], **kw)
        assert res["enabled"] is False and res["completed_masks"] == {} and res["support_layer_indices"] == {}

    # 9a. contour_relief decompose must not emit amodal_completed metadata or suppress contour ramps
    conv = SemanticAdaptationConverter()
    dec_cr = conv.decompose(
        sc["img_rgb"],
        mode="shadowbox_framed",
        w_mm=152.4,
        h_mm=152.4,
        target_interior_layers=10,
        ppm=5.0,
        adaptation_plan=dict(sc["plan"], style_profile="contour_relief"),
        allow_multipiece_applique=False,
        style_profile="contour_relief",
        peeler_result={"z_map": sc["z_map"], "focal_heroes": sc["focal_heroes"]},
    )
    assert dec_cr["style_profile"] == "contour_relief"
    assert not dec_cr.get("amodal_protected_indices"), f"Unexpected amodal_protected_indices in contour_relief: {dec_cr.get('amodal_protected_indices')}"

    # 9b. diecut_cumulative_aperture_stack stained-glass ornament preserves stained-glass apertures open
    H_sg, W_sg = 320, 320
    zp_sg = [
        {"z_idx": 0, "role": "leadwork_tracery", "swatch_name": "Charcoal", "swatch_hex": "#264653", "anchor_mode": "base_full"},
        {"z_idx": 1, "role": "teal_glass", "swatch_name": "Teal", "swatch_hex": "#2A9D8F", "anchor_mode": "frame_anchored"},
        {"z_idx": 2, "role": "rose_glass", "swatch_name": "Rose", "swatch_hex": "#E76F51", "anchor_mode": "frame_anchored"},
        {"z_idx": 3, "role": "sunlit_stained_glass", "swatch_name": "Amber", "swatch_hex": "#F4A261", "anchor_mode": "frame_anchored"},
    ]
    z_sg = np.full((H_sg, W_sg), -1, dtype=np.int32)
    fg_sg = np.zeros((H_sg, W_sg), dtype=np.uint8)
    cv2.circle(fg_sg, (160, 160), 130, 1, -1)
    z_sg[fg_sg > 0] = 0
    # Separated stained-glass panes enclosed by Charcoal leadwork (triggers cumulative aperture reordering!)
    z_sg[75:130, 80:135] = 1
    z_sg[185:240, 185:240] = 1
    z_sg[75:130, 185:240] = 2
    z_sg[185:240, 80:135] = 2
    z_sg[135:180, 135:185] = 3
    img_sg = np.full((H_sg, W_sg, 3), 255, dtype=np.uint8)
    for zi, zp in enumerate(zp_sg):
        img_sg[z_sg == zi] = _hex_to_rgb(zp["swatch_hex"])
    plan_sg = {
        "mode": "diecut_ornament",
        "focal_subjects": ["stained glass medallion ornament"],
        "focal_heroes": [{"name": "stained glass medallion", "target_z_idx": 0, "bbox_1000": [90, 90, 910, 910]}],
        "z_planes": zp_sg,
        "frame_recommendation": {"shape": "none", "style": "clean"},
    }
    res_sg = realize_semantic_layers(
        img_sg,
        plan_sg,
        w_mm=80.0,
        h_mm=80.0,
        ppm=4.0,
        mode="diecut_ornament",
        allow_multipiece_applique=False,
        peeler_result={"z_map": z_sg, "fg_mask": fg_sg > 0, "focal_heroes": plan_sg["focal_heroes"]},
    )
    assert res_sg["adaptation_metrics"].get("diecut_cumulative_aperture_stack") is True
    assert not res_sg.get("amodal_protected_indices"), "object_native_amodal ran on cumulative stained-glass stack!"
    # Top leadwork sheet (reordered to top by cumulative mode) must leave lower stained-glass cells open (>= 85% open)
    top_lead = res_sg["masks"][-1]
    pad_sg = int(res_sg["pad_px"])
    top_in = top_lead[pad_sg:pad_sg + H_sg, pad_sg:pad_sg + W_sg]
    teal_cell = (z_sg == 1)
    teal_open = 1.0 - float((top_in & teal_cell).sum()) / float(max(1, int(teal_cell.sum())))
    assert teal_open >= 0.85, f"Stained glass cell sealed by leadwork: open={teal_open:.3f}"
    print(f"[PASS] Test 9 (contour_relief & diecut_cumulative_aperture_stack Non-Regression): teal_open={teal_open:.3f}")


def test_10_reviewer_regressions() -> None:
    """Scenario 10: Targeted regressions for Cold-Start Reviewer Findings 1-4."""
    # Finding 1: QualityGate.audit_perceptual_fidelity + QualityGate.certify accept layer_metadata/object_assemblies
    # and exempt identical-silhouette amodal_completed layers from duplicate_layers.
    apf_params = inspect.signature(quality_gate.audit_perceptual_fidelity).parameters
    assert "layer_metadata" in apf_params and "object_assemblies" in apf_params, (
        f"audit_perceptual_fidelity missing amodal params: {list(apf_params)}"
    )
    h_r, w_r, ppm_r = 400, 400, 4.0
    m0 = np.zeros((h_r, w_r), dtype=bool)
    cv2.circle(m0.view(np.uint8), (200, 200), 170, 1, -1)
    m_ident = np.zeros((h_r, w_r), dtype=bool)
    cv2.circle(m_ident.view(np.uint8), (200, 200), 110, 1, -1)
    masks_dup = [m0, m_ident, m_ident.copy()]
    colors_dup = ["#1B2A4A", "#227C88", "#B23A48"]
    bondings_dup = ["BASE_SHEET", "FOAM_TAPE", "FLAT_GLUE"]
    names_dup = ["L00_Base", "L01_AmodalBase", "L02_IdenticalAmodalBase"]
    amodal_meta = [
        {"layer_idx": 0},
        {"layer_idx": 1, "support_mode": "amodal_base", "amodal_completed": True, "assembly_ids": ["box_1"]},
        {
            "layer_idx": 2,
            "support_mode": "amodal_base",
            "amodal_completed": True,
            "parent_z_idx": 1,
            "support_layer_idx": 1,
            "assembly_ids": ["box_1"],
        },
    ]
    plain_meta = [{"layer_idx": 0}, {"layer_idx": 1}, {"layer_idx": 2}]
    asms_dup = [
        {
            "assembly_id": "box_1",
            "name": "Box",
            "bbox_1000": [200, 200, 800, 800],
            "base_z_idx": 1,
            "parts": [
                {"z_idx": 1, "part_role": "base_body", "support_mode": "amodal_base"},
                {"z_idx": 2, "part_role": "outer_shell", "support_mode": "amodal_base", "parent_z_idx": 1},
            ],
            "true_apertures": [],
        }
    ]
    adapted_dup = np.full((h_r, w_r, 3), (27, 42, 74), dtype=np.uint8)
    adapted_dup[m_ident] = (178, 58, 72)
    with unittest.mock.patch.object(
        quality_gate, "run_perceptual_validation_gate", wraps=quality_gate.run_perceptual_validation_gate
    ) as spy_pvg:
        pvg_res = quality_gate.audit_perceptual_fidelity(
            masks_dup,
            None,
            adaptation_plan={"focal_subjects": ["Box"], "object_assemblies": asms_dup},
            adapted_rgb=adapted_dup,
            colors=colors_dup,
            layer_metadata=amodal_meta,
            object_assemblies=asms_dup,
            api_key=None,
        )
        assert spy_pvg.called, "audit_perceptual_fidelity did not delegate to run_perceptual_validation_gate"
        assert spy_pvg.call_args.kwargs.get("layer_metadata") == amodal_meta
        assert spy_pvg.call_args.kwargs.get("object_assemblies") == asms_dup
        assert "checks" in pvg_res and "1_depth_order_consistency" in pvg_res["checks"]

    with tempfile.TemporaryDirectory(prefix="amodal_reg_") as td:
        td_p = Path(td)
        raw_svg = td_p / "raw_dup.svg"
        hard_svg = td_p / "hard_dup.svg"
        cricut_exporter.compile_svg(
            masks_dup,
            colors_dup,
            names_dup,
            bondings_dup,
            [],
            ppm_r,
            100.0,
            100.0,
            raw_svg,
            hard_svg,
        )
        wasm_dup = run_wasm_single(str(hard_svg), expect_pen=0, target_w_mm=100.0, target_h_mm=100.0)
        assert wasm_dup.get("pass") is True, wasm_dup
        placements_dup = [
            {"layer_idx": 0, "bonding": "BASE_SHEET", "foam_over_air_px": 0, "exposed_edge_violations": 0},
            {"layer_idx": 1, "bonding": "FOAM_TAPE", "mount_host_layer": 0, "foam_over_air_px": 0, "exposed_edge_violations": 0},
            {"layer_idx": 2, "bonding": "FLAT_GLUE", "mount_host_layer": 1, "foam_over_air_px": 0, "exposed_edge_violations": 0},
        ]
        cert_params = inspect.signature(quality_gate.certify).parameters
        extra_cert_kw: Dict[str, Any] = {}
        if "object_assemblies" in cert_params:
            extra_cert_kw["object_assemblies"] = asms_dup
        qa_amodal = quality_gate.certify(
            hard_svg,
            placements_dup,
            1,
            100.0,
            100.0,
            layers=3,
            expect_pen=0,
            wasm_row=wasm_dup,
            masks=masks_dup,
            ppm=ppm_r,
            colors=colors_dup,
            adapted_rgb=adapted_dup,
            layer_metadata=amodal_meta,
            **extra_cert_kw,
        )
        assert qa_amodal["qa"]["metrics"]["duplicate_layers"] == 0, (
            f"amodal_completed identical layers flagged as duplicate_layers: {qa_amodal['qa']['metrics']}"
        )
        assert qa_amodal["qa"]["checks"]["10_peel_integrity"] is True, qa_amodal["qa"]["checks"]

        qa_plain = quality_gate.certify(
            hard_svg,
            placements_dup,
            1,
            100.0,
            100.0,
            layers=3,
            expect_pen=0,
            wasm_row=wasm_dup,
            masks=masks_dup,
            ppm=ppm_r,
            colors=colors_dup,
            adapted_rgb=adapted_dup,
            layer_metadata=plain_meta,
        )
        assert qa_plain["qa"]["metrics"]["duplicate_layers"] >= 1, (
            f"Non-amodal identical layers were not flagged as duplicate_layers: {qa_plain['qa']['metrics']}"
        )
        assert qa_plain["qa"]["checks"]["10_peel_integrity"] is False

    # Finding 2: _shift_true_aperture_bboxes_px handles both coord_order='yxyx' and coord_order='xyxy' without swapping dx/dy
    raw_aps = [
        {"bbox_px": (30, 50, 90, 140), "coord_order": "yxyx", "kind": "window", "reveals_z_idx": 0},
        {"bbox_px": (50, 30, 140, 90), "coord_order": "xyxy", "kind": "archway", "reveals_z_idx": 1},
    ]
    shifted_aps = _shift_true_aperture_bboxes_px(raw_aps, dx=15, dy=-6)
    assert isinstance(shifted_aps, list) and len(shifted_aps) == 2
    assert tuple(shifted_aps[0]["bbox_px"]) == (24, 65, 84, 155), f"yxyx shift swapped dx/dy: {shifted_aps[0]}"
    assert tuple(shifted_aps[1]["bbox_px"]) == (65, 24, 155, 84), f"xyxy shift swapped dx/dy: {shifted_aps[1]}"

    # Finding 3: _filter_applique_sheet preserves < 180 mm^2 occluded assembly subparts outside own_hero_mask
    H_f, W_f, ppm_f = 300, 300, 5.0
    m_f = np.zeros((H_f, W_f), dtype=bool)
    m_f[45:95, 45:95] = True      # 100 mm^2 inside own_hero_mask
    m_f[185:220, 200:240] = True  # 56 mm^2 (< 180 mm^2) occluded hand subpart OUTSIDE own_hero_mask
    occ_f = np.zeros((H_f, W_f), dtype=bool)
    occ_f[175:230, 190:250] = True
    out_am, pcs_am = _filter_applique_sheet(
        m_f,
        ppm_f,
        is_framed=True,
        w_mm=60.0,
        h_mm=60.0,
        plane_z_idx=3,
        hero_boxes_by_z={3: [(30, 30, 110, 110)]},
        occ_above_mask=occ_f,
        is_amodal_assembly=True,
    )
    assert len(pcs_am) == 2 and bool(out_am[185:220, 200:240].all()), (
        f"Occluded <180 mm^2 subpart outside own_hero_mask was pruned: len={len(pcs_am)}, sum={int(out_am[185:220, 200:240].sum())}"
    )
    out_non, _pcs_non = _filter_applique_sheet(
        m_f,
        ppm_f,
        is_framed=True,
        w_mm=60.0,
        h_mm=60.0,
        plane_z_idx=3,
        hero_boxes_by_z={3: [(30, 30, 110, 110)]},
        occ_above_mask=None,
        is_amodal_assembly=False,
    )
    assert not bool(out_non[185:220, 200:240].any()), "Non-amodal <180 mm^2 stray blotch outside hero unexpectedly survived"

    # Finding 4: concepts/layer_stack.decompose() updates or clears vector_rings_mm after punch_backed_windows_multi_layer
    H_d, W_d, ppm_d = 300, 300, 5.0
    pad_d = 25
    m_d0 = np.ones((H_d, W_d), dtype=bool)
    m_d1 = np.ones((H_d, W_d), dtype=bool)
    m_d2 = np.zeros((H_d, W_d), dtype=bool)
    m_d2[40:260, 40:260] = True  # Solid wall covering central luminous window before punch
    rgb_d = np.full((H_d - 2 * pad_d, W_d - 2 * pad_d, 3), (108, 142, 173), dtype=np.uint8)
    rgb_d[95:155, 95:155] = (249, 235, 178)  # Warm Pale Butter backed window
    plan_d = {
        "mode": "shadowbox_framed",
        "z_planes": [
            {"z_idx": 0, "role": "glowing_window", "swatch_hex": "#F9EBB2", "anchor_mode": "backed_window"},
            {"z_idx": 1, "role": "sky", "swatch_hex": "#1B2A4A", "anchor_mode": "frame_anchored"},
            {"z_idx": 2, "role": "cottage_wall", "swatch_hex": "#6C8EAD", "anchor_mode": "frame_anchored"},
        ],
    }
    stale_ring = [[{"x": 8.0, "y": 8.0}, {"x": 52.0, "y": 8.0}, {"x": 52.0, "y": 52.0}, {"x": 8.0, "y": 52.0}]]
    stub_res = {
        "masks": [m_d0, m_d1, m_d2],
        "colors": ["#F9EBB2", "#1B2A4A", "#6C8EAD"],
        "bondings": ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE"],
        "ppm": ppm_d,
        "pad_px": pad_d,
        "multipiece_layers": [],
        "vector_rings_mm": [stale_ring, stale_ring, stale_ring],
        "vector_layer_paths_pt": ["M 0 0 Z", "M 0 0 Z", "M 0 0 Z"],
    }
    fake_backend = unittest.mock.MagicMock()
    fake_backend.decompose.return_value = stub_res
    with unittest.mock.patch.object(layer_stack, "get_converter", return_value=fake_backend):
        dec_ls = layer_stack.decompose(
            rgb_d,
            mode="shadowbox_framed",
            w_mm=60.0,
            h_mm=60.0,
            target_interior_layers=3,
            converter_id="semantic_adaptation",
            ppm=ppm_d,
            adaptation_plan=plan_d,
        )
    punched_center = dec_ls["masks"][2][pad_d + 115:pad_d + 135, pad_d + 115:pad_d + 135]
    assert not bool(punched_center.any()), "punch_backed_windows_multi_layer did not punch window in layer_stack.decompose"
    vr_after = dec_ls.get("vector_rings_mm")
    vp_after = dec_ls.get("vector_layer_paths_pt")
    assert vr_after is None or len(vr_after) <= 2 or vr_after[2] != stale_ring, (
        f"Stale vector_rings_mm[2] retained after punch_backed_windows_multi_layer: {vr_after}"
    )
    assert vp_after is None or len(vp_after) <= 2 or vp_after[2] != "M 0 0 Z", (
        f"Stale vector_layer_paths_pt[2] retained after punch_backed_windows_multi_layer: {vp_after}"
    )
    print("[PASS] Test 10 (Reviewer Regressions 1-4): QualityGate amodal dup exemption, yxyx/xyxy shift, <180mm2 subpart, vector_rings_mm post-punch")


def render_judge_visual_artifacts(render_dir: Path) -> Dict[str, Dict[str, str]]:
    """Render preview_25d.png, layer_contact_sheet.png, and assembly_blueprint.png for multi-part hero scenes."""
    render_dir = Path(render_dir)
    render_dir.mkdir(parents=True, exist_ok=True)
    rendered_paths: Dict[str, Dict[str, str]] = {}

    sc_person = _build_coated_person_scene(ppm=5.0)
    sc_cottage = _build_cottage_aperture_scene(ppm=5.0)

    with tempfile.TemporaryDirectory(prefix="amodal_renders_") as td:
        td_path = Path(td)
        for name, sc, spec_kw in (
            (
                "coated_person",
                sc_person,
                {
                    "prompt": "5x7 shadowbox with arch frame of a coated person with scarf hat hair and gloves",
                    "mode": "shadowbox_framed",
                    "w_mm": 127.0,
                    "h_mm": 177.8,
                    "frame_shape": "arch",
                    "max_layers": 12,
                    "allow_multipiece_applique": True,
                    "enable_pen_accents": True,
                    "converter_id": "semantic_adaptation",
                },
            ),
            (
                "cottage_apertures",
                sc_cottage,
                {
                    "prompt": "5x7 shadowbox with arch frame of a storybook cottage with glowing windows and open archway",
                    "mode": "shadowbox_framed",
                    "w_mm": 127.0,
                    "h_mm": 177.8,
                    "frame_shape": "arch",
                    "max_layers": 8,
                    "allow_multipiece_applique": True,
                    "converter_id": "semantic_adaptation",
                },
            ),
        ):
            spec = CraftSpec(**spec_kw)
            bundle, pdir = _run_host_driver_generate(sc, spec, td_path, f"judge_{name}")
            assert bundle.qa_score == "10/10" and bundle.wasm_pass is True
            if name == "coated_person":
                _assert_coated_person_visual_halos(pdir, label="judge_coated_person")
            elif name == "cottage_apertures":
                _assert_cottage_horizon_halos(pdir, label="judge_cottage_apertures")
            # Ensure layer_contact_sheet.png exists in pdir
            sheet_p = pdir / "layer_contact_sheet.png"
            if not sheet_p.is_file():
                sm = json.loads((pdir / "state_meta.json").read_text(encoding="utf-8"))
                with np.load(pdir / "state_masks.npz") as npz:
                    m_list = [npz[f"m{i}"] > 0 for i in range(int(sm["n_interior_masks"]))]
                scene_adapter.render_contact_sheet(
                    m_list,
                    sm["interior_colors"],
                    sm["interior_bondings"],
                    sheet_p,
                    title=f"{name} ({len(m_list)}L interior)",
                )
            out_scene = render_dir / name
            out_scene.mkdir(parents=True, exist_ok=True)
            scene_map: Dict[str, str] = {}
            for fn in ("preview_25d.png", "layer_contact_sheet.png", "assembly_blueprint.png"):
                src_f = pdir / fn
                assert src_f.is_file(), f"Missing rendered artifact {src_f}"
                dst_f = out_scene / fn
                shutil.copy2(src_f, dst_f)
                scene_map[fn] = str(dst_f)
            rendered_paths[name] = scene_map
    return rendered_paths


def test_11_challenger_boundary_and_regressions() -> None:
    """Scenario 11: Gate 2 boundary probes & permanent regressions for compression/budget, raw-tuple yxyx, and compressed resume."""
    from engine.orchestrator import _certify_current_svg
    from engine.store import load_confined_adaptation_plan, load_editable_state
    from syncs.studio_syncs import _on_certify, _on_prepare_layers_resume
    from vendor.py.hero_typography_audit import audit_hero_object_guarantee
    from vendor.py.hybrid_plane_csg import punch_backed_windows_multi_layer

    # 11a. Adjacent separate objects in different object_assemblies separated by a 1.5 mm sky gap
    ppm_a = 10.0
    Ha, Wa = 240, 260
    zp_a = [
        {"z_idx": 0, "role": "sky_glow", "swatch_hex": "#F9EBB2", "anchor_mode": "base_full"},
        {"z_idx": 1, "role": "night_sky", "swatch_hex": "#1B2A4A", "anchor_mode": "frame_anchored"},
        {"z_idx": 2, "role": "left_body", "swatch_hex": "#227C88", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
        {"z_idx": 3, "role": "left_cloak", "swatch_hex": "#B23A48", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
        {"z_idx": 4, "role": "right_body", "swatch_hex": "#2E5A44", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
        {"z_idx": 5, "role": "right_vest", "swatch_hex": "#D99B26", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
    ]
    zm_a = np.ones((Ha, Wa), dtype=np.int32)
    zm_a[50:190, 30:120] = 2
    zm_a[70:170, 38:116] = 3
    zm_a[50:190, 135:225] = 4  # 15 px = 1.5 mm sky gap [120, 135)
    zm_a[70:170, 139:217] = 5
    gap_m = np.zeros((Ha, Wa), dtype=bool)
    gap_m[55:185, 120:135] = True
    asms_a = [
        {
            "assembly_id": "left_obj",
            "name": "Left Figure",
            "bbox_1000": [180, 100, 820, 470],
            "base_z_idx": 2,
            "parts": [
                {"z_idx": 2, "part_role": "left_body", "support_mode": "amodal_base"},
                {"z_idx": 3, "part_role": "left_cloak", "support_mode": "overlay_detail", "parent_z_idx": 2},
            ],
            "true_apertures": [{"kind": "inter_object_gap", "reveals_z_idx": 1, "bbox_1000": [200, 460, 800, 520]}],
        },
        {
            "assembly_id": "right_obj",
            "name": "Right Figure",
            "bbox_1000": [180, 515, 820, 890],
            "base_z_idx": 4,
            "parts": [
                {"z_idx": 4, "part_role": "right_body", "support_mode": "amodal_base"},
                {"z_idx": 5, "part_role": "right_vest", "support_mode": "overlay_detail", "parent_z_idx": 4},
            ],
            "true_apertures": [],
        },
    ]
    res_a = apply_object_native_amodal(
        zm_a, zp_a, object_assemblies=asms_a, adapted_rgb=_paint_z_map_rgb(zm_a, zp_a), is_framed=True, ppm=ppm_a
    )
    m2_a = res_a["completed_masks"][2] > 0
    m4_a = res_a["completed_masks"][4] > 0
    gap_open_a = 1.0 - float(((m2_a | m4_a) & gap_m).sum()) / float(gap_m.sum())
    assert gap_open_a >= 0.95, f"1.5 mm inter-object sky gap bridged: gap_open={gap_open_a:.3f}"
    assert float((m2_a & (zm_a == 3)).sum()) / float((zm_a == 3).sum()) >= 0.85
    assert float((m4_a & (zm_a == 5)).sum()) / float((zm_a == 5).sum()) >= 0.85
    assert res_a["outside_bleed_px"] == 0

    # 11b. Multi-aperture architectural scene (reveals_z_idx == 0, 1, 2)
    ppm_b = 5.0
    Hb, Wb = 320, 320
    zp_b = [
        {"z_idx": 0, "role": "glowing_lantern_bg", "swatch_hex": "#F9EBB2", "anchor_mode": "base_full"},
        {"z_idx": 1, "role": "twilight_sky", "swatch_hex": "#1B2A4A", "anchor_mode": "frame_anchored"},
        {"z_idx": 2, "role": "inner_courtyard", "swatch_hex": "#2E5A44", "anchor_mode": "frame_anchored"},
        {"z_idx": 3, "role": "facade_wall", "swatch_hex": "#6C8EAD", "anchor_mode": "frame_anchored"},
        {"z_idx": 4, "role": "balcony_eaves", "swatch_hex": "#9E4735", "anchor_mode": "multipiece_applique", "allow_multipiece": True},
    ]
    zm_b = np.ones((Hb, Wb), dtype=np.int32)
    zm_b[90:290, 40:280] = 2
    zm_b[70:280, 60:260] = 3
    ap0_box, ap1_box, ap2_box = [100, 85, 145, 130], [100, 190, 145, 235], [180, 135, 260, 185]
    zm_b[ap0_box[0]:ap0_box[2], ap0_box[1]:ap0_box[3]] = 0
    zm_b[ap1_box[0]:ap1_box[2], ap1_box[1]:ap1_box[3]] = 1
    zm_b[ap2_box[0]:ap2_box[2], ap2_box[1]:ap2_box[3]] = 2
    zm_b[70:95, 55:265] = 4

    def _b1000(b: List[int]) -> List[int]:
        return [int(round(1000 * b[0] / Hb)), int(round(1000 * b[1] / Wb)), int(round(1000 * b[2] / Hb)), int(round(1000 * b[3] / Wb))]

    asms_b = [{
        "assembly_id": "arch_multi",
        "name": "Multi Aperture Facade",
        "bbox_1000": [180, 150, 920, 850],
        "base_z_idx": 3,
        "parts": [
            {"z_idx": 3, "part_role": "facade_wall", "support_mode": "amodal_base"},
            {"z_idx": 4, "part_role": "balcony_eaves", "support_mode": "overlay_detail", "parent_z_idx": 3},
        ],
        "true_apertures": [
            {"kind": "window", "reveals_z_idx": 0, "bbox_1000": _b1000(ap0_box)},
            {"kind": "archway", "reveals_z_idx": 1, "bbox_1000": _b1000(ap1_box)},
            {"kind": "frame_opening", "reveals_z_idx": 2, "bbox_1000": _b1000(ap2_box)},
        ],
    }]
    rgb_b = _paint_z_map_rgb(zm_b, zp_b)
    res_b = apply_object_native_amodal(zm_b, zp_b, object_assemblies=asms_b, adapted_rgb=rgb_b, is_framed=True, ppm=ppm_b)
    masks_cov = [
        np.ones((Hb, Wb), dtype=bool),
        (zm_b >= 1) | (zm_b == 0),
        (zm_b >= 2) | (np.arange(Hb)[:, None] >= 90),
        np.ones((Hb, Wb), dtype=bool),
        res_b["completed_masks"][4] > 0,
    ]
    masks_cov[2][ap0_box[0]:ap0_box[2], ap0_box[1]:ap0_box[3]] = True
    masks_cov[2][ap1_box[0]:ap1_box[2], ap1_box[1]:ap1_box[3]] = True
    punched_b, _ = punch_backed_windows_multi_layer(
        masks_cov,
        [zp["swatch_hex"] for zp in zp_b],
        rgb_b,
        {"z_planes": zp_b},
        ppm_b,
        pad_px=0,
        true_aperture_bboxes_px=res_b["true_aperture_bboxes_px"],
        true_aperture_mask=res_b["true_aperture_mask"],
    )
    for rz, box in ((0, ap0_box), (1, ap1_box), (2, ap2_box)):
        y0, x0, y1, x1 = box
        for li in range(len(punched_b) - 1):
            cov = float(punched_b[li][y0:y1, x0:x1].mean())
            if li <= rz:
                assert cov >= 0.99, f"Aperture reveals_z_idx={rz} leaked into lower/host layer L{li}: cov={cov:.3f}"
            else:
                assert cov <= 0.05, f"Aperture reveals_z_idx={rz} failed to punch layer L{li}: cov={cov:.3f}"

    # 11c. Post-compression & diecut_halo_base (+1 shift) in audit_hero_object_guarantee without double-mapping
    Hc, Wc, ppm_c = 300, 300, 5.0
    m_halo = np.zeros((Hc, Wc), dtype=bool)
    cv2.circle(m_halo.view(np.uint8), (150, 150), 125, 1, -1)
    m_sky_c = np.zeros((Hc, Wc), dtype=bool)
    cv2.circle(m_sky_c.view(np.uint8), (150, 150), 115, 1, -1)
    m_body_c = np.zeros((Hc, Wc), dtype=bool)
    m_body_c[70:240, 110:190] = True
    m_coat_c = np.zeros((Hc, Wc), dtype=bool)
    m_coat_c[95:235, 102:198] = True
    ad_c = np.full((Hc, Wc, 3), 255, dtype=np.uint8)
    ad_c[m_sky_c] = _hex_to_rgb("#F9EBB2")
    ad_c[m_body_c] = _hex_to_rgb("#227C88")
    ad_c[m_coat_c] = _hex_to_rgb("#B23A48")
    plan_c = {
        "mode": "diecut_cake_topper",
        "z_planes": [
            {"z_idx": 0, "role": "sky", "swatch_hex": "#F9EBB2"},
            {"z_idx": 1, "role": "haze", "swatch_hex": "#8BAAC8"},
            {"z_idx": 2, "role": "hills", "swatch_hex": "#4E748A"},
            {"z_idx": 3, "role": "body", "swatch_hex": "#227C88"},
            {"z_idx": 4, "role": "coat", "swatch_hex": "#B23A48"},
        ],
        "focal_heroes": [{"name": "coated person", "target_z_idx": 3, "bbox_1000": [160, 340, 800, 660]}],
        "object_assemblies": [{
            "assembly_id": "char",
            "name": "Coated Person",
            "bbox_1000": [160, 340, 800, 660],
            "base_z_idx": 3,
            "parts": [
                {"z_idx": 3, "part_role": "body", "support_mode": "amodal_base"},
                {"z_idx": 4, "part_role": "coat", "support_mode": "overlay_detail", "parent_z_idx": 3},
            ],
        }],
    }
    remapped_asms_c = [{
        "assembly_id": "char",
        "name": "Coated Person",
        "bbox_1000": [160, 340, 800, 660],
        "base_z_idx": 2,
        "parts": [
            {"z_idx": 2, "part_role": "body", "support_mode": "amodal_base"},
            {"z_idx": 3, "part_role": "coat", "support_mode": "overlay_detail", "parent_z_idx": 2},
        ],
    }]
    with tempfile.TemporaryDirectory(prefix="amodal_c11_") as td:
        td_p = Path(td)
        raw_c, out_c = td_p / "raw_c.svg", td_p / "out_c.svg"
        cricut_exporter.compile_svg(
            [m_halo, m_sky_c, m_body_c, m_coat_c],
            ["#FFFFFF", "#F9EBB2", "#227C88", "#B23A48"],
            ["L00_Halo", "L01_Sky", "L02_Body", "L03_Coat"],
            ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE", "FLAT_GLUE"],
            [],
            ppm_c,
            60.0,
            60.0,
            raw_c,
            out_c,
        )
        res_ha = audit_hero_object_guarantee(
            out_c.read_text(encoding="utf-8"),
            60.0,
            60.0,
            ad_c,
            plan_c,
            mode="diecut_cake_topper",
            budget_compressed=True,
            layer_metadata=None,
            object_assemblies=remapped_asms_c,
        )
        assert res_ha["passed"] is True, f"Remapped object_assemblies failed hero audit: {res_ha['severe_defects']}"

    # 11d. Regression: raw 4-tuple true_aperture_bboxes_px (yxyx) must agree between syncs and peel_integrity
    raw_tuple_yxyx = (20, 110, 45, 150)
    shifted_t = _shift_true_aperture_bboxes_px([raw_tuple_yxyx], dx=5, dy=3)
    ap_from_tup = peel_integrity._ap_open_mask_for_layer((120, 180), 1, np.zeros((120, 180), dtype=bool), shifted_t)
    ap_from_dict = peel_integrity._ap_open_mask_for_layer(
        (120, 180),
        1,
        np.zeros((120, 180), dtype=bool),
        [{"bbox_px": shifted_t[0], "coord_order": "yxyx", "reveals_z_idx": 0}],
    )
    assert ap_from_tup is not None and ap_from_dict is not None and bool((ap_from_tup == ap_from_dict).all()), (
        "Coordinate-order mismatch on raw 4-tuple true_aperture_bboxes_px between syncs (yxyx) and peel_integrity (xyxy)"
    )

    # 11e. Regression: _certify_current_svg must preserve ctx['budget_compressed']=True and compressed build must set budget_compressed
    sc_8 = _build_coated_person_scene(ppm=5.0)
    with tempfile.TemporaryDirectory(prefix="amodal_comp_reg_") as td:
        td_path = Path(td)
        spec_9 = CraftSpec(
            prompt="5x7 shadowbox with arch frame of a coated person",
            mode="shadowbox_framed",
            w_mm=127.0,
            h_mm=177.8,
            frame_shape="arch",
            max_layers=9,  # 8-plane scene -> 6 interior + 3 frame (budget compressed)
            allow_multipiece_applique=True,
            converter_id="semantic_adaptation",
        )
        bundle_9, pdir_9 = _run_host_driver_generate(sc_8, spec_9, td_path, "comp_9l")
        assert bundle_9.qa_overall == "PASS" and not bundle_9.severe_defects, (
            f"Budget-compressed 9L build failed qa_overall due to dropped budget_compressed flag: {bundle_9.severe_defects}"
        )
        # Also verify _certify_current_svg honors ctx['budget_compressed']=True identically to _on_certify
        st_9 = load_editable_state(pdir_9)
        st_9["adaptation_plan"] = load_confined_adaptation_plan(pdir_9)
        _on_prepare_layers_resume(st_9)
        n_m9 = len(st_9["masks"])
        for asm in st_9.get("object_assemblies") or []:
            for pt in asm.get("parts") or []:
                assert 0 <= int(pt["z_idx"]) < n_m9, (
                    f"_on_prepare_layers_resume loaded stale uncompressed z_idx={pt['z_idx']} >= n_masks={n_m9}"
                )
        st_9["svg_path"] = pdir_9 / "cricut_joy_xtra.svg"
        st_9["placements"] = [{"layer_idx": i, "bonding": b, "foam_over_air_px": 0, "exposed_edge_violations": 0} for i, b in enumerate(st_9["bondings"])]
        st_9["adapted_rgb"] = sc_8["img_rgb"]
        st_9["img_rgb"] = sc_8["img_rgb"]
        st_9["wasm_audit_fn"] = run_wasm_single
        st_9["budget_compressed"] = True
        _on_certify(st_9)
        cert_9 = _certify_current_svg(st_9, has_frame=True, is_led=False, preserve=False)
        assert cert_9["qa"]["overall"] == st_9["qa"]["overall"], (
            f"_certify_current_svg diverged from _on_certify on budget_compressed=True: {cert_9['qa'].get('severe_defects')}"
        )

    print("[PASS] Test 11 (Challenger Boundary & Regressions)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Object-Native Amodal Cardstock Conversion Tests")
    parser.add_argument("--render-dir", type=str, default="", help="Optional output directory for rendered visual PNGs")
    args = parser.parse_args()

    test_1_coated_person_layered_character()
    test_2_true_lower_z_apertures_and_open_frames()
    test_3_e2e_generate_wasm_and_virtual_vm()
    test_4_legacy_converter_backward_compatibility()
    test_5_adversarial_100pct_occluded_subparts_and_identical_bases()
    test_6_adversarial_compact_budget_compression()
    test_7_adversarial_sibling_non_bleed_and_narrow_occluders()
    test_8_adversarial_checkpoint_resume()
    test_9_adversarial_contour_relief_and_cumulative_non_regression()
    test_10_reviewer_regressions()
    test_11_challenger_boundary_and_regressions()

    if args.render_dir:
        rendered = render_judge_visual_artifacts(Path(args.render_dir))
        print("RENDERED_VISUALS:", json.dumps(rendered))

    print("ALL 11 OBJECT-NATIVE AMODAL TESTS PASSED.")


if __name__ == "__main__":
    main()
