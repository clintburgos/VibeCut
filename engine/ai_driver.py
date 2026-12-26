"""Dual-driver AI boundary (GeminiApiDriver + HostAgentArtifactDriver) and single-source schemas/prompts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

import numpy as np
from PIL import Image, ImageDraw

from contracts import (
    CraftSpec,
    DEFAULT_ZONE_FOAM_MM,
    VALID_STYLE_PROFILES,
    VALID_SUPPORT_MODES,
    VALID_TRUE_APERTURE_KINDS,
    format_region_annotations_prompt,
    normalize_region_annotations,
    resolve_env_gemini_api_key,
    validate_and_normalize_spec,
)
from vendor.py.aesthetic_judge import (
    AESTHETIC_AXIS_WEIGHTS,
    CONTOUR_RELIEF_AXIS_WEIGHTS,
    MIN_AESTHETIC_AXIS_SCORE,
    MIN_AESTHETIC_SCORE,
    _build_aesthetic_prompt,
    _classify_fatal_aesthetic_defect,
    compute_weighted_aesthetic_score,
    evaluate_aesthetic_quality,
)
from vendor.py.perceptual_validation_gate import (
    _run_blind_eye_vlm_audit,
    build_blind_eye_step1_prompt as _canonical_blind_eye_step1_prompt,
    build_blind_eye_step2b_prompt as _canonical_blind_eye_step2b_prompt,
    run_perceptual_validation_gate,
)
from vendor.py.semantic_adaptation_director import (
    _build_director_prompt,
    _build_reillustrator_prompt,
    _resolve_swatch_catalog,
    build_adaptation_plan,
    realize_adapted_artwork,
)

# ---------------------------------------------------------------------------
# Single-Source-of-Truth JSON Schemas (shared with MCP subagents & tests)
# ---------------------------------------------------------------------------

DIRECTOR_PLAN_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": [
        "mood",
        "story_essence",
        "focal_subjects",
        "focal_heroes",
        "z_planes",
        "composition_moves",
        "frame_recommendation",
        "rationale",
    ],
    "properties": {
        "mood": {"type": "string"},
        "story_essence": {"type": "string"},
        "focal_subjects": {"type": "array", "items": {"type": "string"}},
        "focal_heroes": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "target_z_idx", "bbox_1000"],
                "properties": {
                    "name": {"type": "string"},
                    "role": {"type": "string"},
                    "target_z_idx": {"type": "integer"},
                    "expected_symmetry": {
                        "type": "string",
                        "enum": ["none", "bilateral", "rotational"],
                    },
                    "allow_multipiece": {"type": "boolean"},
                    "bbox_1000": {
                        "type": "array",
                        "minItems": 4,
                        "maxItems": 4,
                        "items": {"type": "integer"},
                    },
                },
            },
        },
        "hero_objects": {"type": "array"},
        "z_planes": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["z_idx", "role", "swatch_name", "swatch_hex", "anchor_mode"],
                "properties": {
                    "z_idx": {"type": "integer"},
                    "role": {"type": "string"},
                    "swatch_name": {"type": "string"},
                    "swatch_hex": {"type": "string"},
                    "anchor_mode": {
                        "type": "string",
                        "enum": [
                            "base_full",
                            "backed_window",
                            "frame_anchored",
                            "centered_foam_hero",
                            "multipiece_applique",
                        ],
                    },
                    "allow_multipiece": {"type": "boolean"},
                    "ramp_group": {"type": ["string", "null"]},
                    "texture_op": {"type": ["string", "null"]},
                    "depth_zone_id": {"type": ["integer", "null"]},
                    "sub_stack_bonding": {
                        "type": ["string", "null"],
                        "enum": ["FLAT_GLUE", "ADHESIVE_SHEET", "FOAM_SPACER", None],
                    },
                    "paper_finish": {"type": ["string", "null"]},
                },
            },
        },
        "composition_moves": {"type": "array", "items": {"type": "string"}},
        "object_assemblies": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["assembly_id", "name", "base_z_idx", "parts"],
                "properties": {
                    "assembly_id": {"type": "string"},
                    "name": {"type": "string"},
                    "bbox_1000": {
                        "type": "array",
                        "minItems": 4,
                        "maxItems": 4,
                        "items": {"type": "integer"},
                    },
                    "base_z_idx": {"type": "integer"},
                    "parts": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["z_idx", "part_role", "support_mode"],
                            "properties": {
                                "z_idx": {"type": "integer"},
                                "part_role": {"type": "string"},
                                "support_mode": {
                                    "type": "string",
                                    "enum": list(VALID_SUPPORT_MODES),
                                },
                                "parent_z_idx": {"type": ["integer", "null"]},
                            },
                        },
                    },
                    "true_apertures": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["kind"],
                            "properties": {
                                "kind": {
                                    "type": "string",
                                    "enum": list(VALID_TRUE_APERTURE_KINDS),
                                },
                                "reveals_z_idx": {"type": ["integer", "null"]},
                                "bbox_1000": {
                                    "type": "array",
                                    "minItems": 4,
                                    "maxItems": 4,
                                    "items": {"type": "integer"},
                                },
                            },
                        },
                    },
                },
            },
        },
        "pen_accents": {"type": "array"},
        "frame_recommendation": {
            "type": "object",
            "properties": {
                "shape": {"type": "string", "enum": ["arch", "oval", "scalloped", "none"]},
                "style": {"type": "string", "enum": ["clean", "botanical", "mandala", "art_deco"]},
                "rationale": {"type": "string"},
            },
        },
        "text_layer": {"type": ["object", "string", "null"]},
        "lighting_note": {"type": ["string", "null"]},
        "rationale": {"type": "string"},
        "director_notes": {"type": "string"},
    },
}

BLIND_EYE_STEP1_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": [
        "observed_scene",
        "observed_objects",
        "crop_observations",
        "has_recessed_hole_subject",
        "has_shredded_or_floating_subject",
        "has_depth_inversion",
        "visual_craft_score",
        "defect_notes",
    ],
    "properties": {
        "observed_scene": {"type": "string"},
        "observed_objects": {"type": "array", "items": {"type": "string"}},
        "crop_observations": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["crop", "looks_like", "is_solid_object", "defect"],
                "properties": {
                    "crop": {"type": "integer"},
                    "looks_like": {"type": "string"},
                    "is_solid_object": {"type": "boolean"},
                    "defect": {
                        "type": "string",
                        "enum": [
                            "none",
                            "recessed_hole",
                            "shredded",
                            "depth_inverted",
                            "unrecognizable",
                        ],
                    },
                },
            },
        },
        "has_recessed_hole_subject": {"type": "boolean"},
        "has_shredded_or_floating_subject": {"type": "boolean"},
        "has_depth_inversion": {"type": "boolean"},
        "visual_craft_score": {"type": "number", "minimum": 0.0, "maximum": 10.0},
        "defect_notes": {"type": "array", "items": {"type": "string"}},
    },
}

BLIND_EYE_STEP2B_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["hero_verdicts", "typography_verdict"],
    "properties": {
        "hero_verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "hero_name",
                    "present",
                    "recognizable",
                    "shape_crisp",
                    "distinct_from_background",
                    "symmetry_intact",
                    "defect_type",
                    "evidence",
                ],
                "properties": {
                    "hero_name": {"type": "string"},
                    "present": {"type": "boolean"},
                    "recognizable": {"type": "boolean"},
                    "shape_crisp": {"type": "boolean"},
                    "distinct_from_background": {"type": "boolean"},
                    "symmetry_intact": {"type": "boolean"},
                    "defect_type": {
                        "type": "string",
                        "enum": [
                            "none",
                            "missing",
                            "unrecognizable",
                            "gloopy_shape",
                            "low_contrast",
                            "broken_symmetry",
                        ],
                    },
                    "evidence": {"type": "string"},
                },
            },
        },
        "typography_verdict": {
            "type": "object",
            "required": [
                "expected_text",
                "observed_text",
                "exact_match_including_punctuation",
                "missing_or_merged_glyphs",
            ],
            "properties": {
                "expected_text": {"type": "string"},
                "observed_text": {"type": "string"},
                "exact_match_including_punctuation": {"type": "boolean"},
                "missing_or_merged_glyphs": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
}

AESTHETIC_JUDGE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": [
        "axes",
        "fatal_aesthetic_flaw",
        "severe_reason",
        "severe_defect_category",
        "strengths",
        "art_direction_fixes",
        "verdict_summary",
    ],
    "properties": {
        "axes": {
            "type": "object",
            "required": list(AESTHETIC_AXIS_WEIGHTS.keys()),
            "properties": {
                k: {"type": "number", "minimum": 0.0, "maximum": 10.0}
                for k in sorted(set(AESTHETIC_AXIS_WEIGHTS.keys()) | set(CONTOUR_RELIEF_AXIS_WEIGHTS.keys()))
            },
        },
        "fatal_aesthetic_flaw": {"type": "boolean"},
        "severe_reason": {"type": "string"},
        "severe_defect_category": {
            "type": "string",
            "enum": ["none", "typography", "gloopy_shape", "low_contrast", "missing", "symmetry"],
        },
        "strengths": {"type": "array", "items": {"type": "string"}},
        "art_direction_fixes": {"type": "array", "items": {"type": "string"}},
        "verdict_summary": {"type": "string"},
    },
}

AI_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "director_plan": DIRECTOR_PLAN_SCHEMA,
    "blind_eye_step1": BLIND_EYE_STEP1_SCHEMA,
    "blind_eye_step2b": BLIND_EYE_STEP2B_SCHEMA,
    "aesthetic_judge": AESTHETIC_JUDGE_SCHEMA,
}


# ---------------------------------------------------------------------------
# Single-Source Prompt Builders
# ---------------------------------------------------------------------------

def render_region_callout_image(
    base_rgb: np.ndarray,
    region_annotations: Sequence[Dict[str, Any]],
) -> np.ndarray:
    """Render a crisp visual-prompting callout overlay image (`region_callout.png`) for Nano Banana / Gemini Image."""
    arr = np.ascontiguousarray(base_rgb[:, :, :3], dtype=np.uint8)
    pins = normalize_region_annotations(region_annotations)
    if not pins:
        return arr.copy()

    h, w = arr.shape[:2]
    if h < 4 or w < 4:
        return arr.copy()
    # Dim unhighlighted background slightly (76%) while keeping highlighted windows at 100% full brightness
    dimmed = np.clip((arr.astype(np.float32) * 0.76), 0, 255).astype(np.uint8)
    focus_mask = np.zeros((h, w), dtype=bool)
    pixel_boxes: List[Tuple[int, int, int, int, Dict[str, Any]]] = []
    for p in pins:
        y0_n, x0_n, y1_n, x1_n = p["bbox_1000"]
        x0 = max(0, min(w - 2, int(round(x0_n * w / 1000.0))))
        y0 = max(0, min(h - 2, int(round(y0_n * h / 1000.0))))
        x1 = max(x0 + 2, min(w, int(round(x1_n * w / 1000.0))))
        y1 = max(y0 + 2, min(h, int(round(y1_n * h / 1000.0))))
        focus_mask[y0:y1, x0:x1] = True
        pixel_boxes.append((x0, y0, x1 - 1, y1 - 1, p))

    comp = np.where(focus_mask[:, :, None], arr, dimmed)
    im = Image.fromarray(comp, mode="RGB")
    draw = ImageDraw.Draw(im)
    stroke_w = max(2, int(round(min(w, h) * 0.006)))
    for x0, y0, x1, y1, p in pixel_boxes:
        draw.rectangle([x0, y0, x1, y1], outline=(255, 45, 85), width=stroke_w + 2)
        draw.rectangle(
            [min(x1, x0 + stroke_w), min(y1, y0 + stroke_w), max(x0, x1 - stroke_w), max(y0, y1 - stroke_w)],
            outline=(255, 214, 10),
            width=max(1, stroke_w // 2),
        )
        tag = f"#{p['id']}"
        tag_w = max(22, 10 + 8 * len(tag))
        tag_h = 20
        ty0 = y0 - tag_h if y0 >= tag_h + 2 else y0 + 2
        tx0 = x0
        draw.rectangle([tx0, ty0, min(w - 1, tx0 + tag_w), min(h - 1, ty0 + tag_h)], fill=(255, 45, 85), outline=(255, 214, 10), width=1)
        draw.text((tx0 + 5, ty0 + 4), tag, fill=(255, 255, 255))
    return np.asarray(im, dtype=np.uint8)


def build_nano_banana_region_edit_prompt(
    spec: CraftSpec,
    region_annotations: Sequence[Dict[str, Any]],
    *,
    extra_notes: str = "",
    style_clause: str = "",
) -> str:
    """Build a dual-image visual-prompting edit prompt for Nano Banana (`gemini-nano-banana-3` / `image-generator`)."""
    reg_block = format_region_annotations_prompt(region_annotations)
    extra = (extra_notes or "").strip()
    parts = [
        "Edit this flat-vector matte gouache paper-craft concept illustration using BOTH reference images:",
        "- Image 1 is the clean original illustration.",
        "- Image 2 is the visual region-callout guide highlighting exact numbered target area(s) (#1, #2, ...) to modify.",
    ]
    if reg_block:
        parts.append(reg_block)
    if extra:
        parts.append(f"Additional maker direction: {extra}")
    if style_clause:
        parts.append(f"Cardstock style invariants: {style_clause}")
    else:
        parts.append(
            f"Keep flat unshaded matte cardstock shapes suitable for {spec.mode.replace('_', ' ')} cutting; "
            "preserve all unhighlighted areas of Image 1 and render ZERO red/yellow annotation boxes or numbers."
        )
    return "\n\n".join(parts)


def build_director_prompt(
    spec: CraftSpec,
    *,
    iterative_notes: str = "",
    frame_border_mm: float = 0.0,
    include_hanging_eyelet: Optional[bool] = None,
) -> str:
    """Build the authoritative AdaptationPlan prompt for both GeminiApiDriver and Host subagents."""
    sp = validate_and_normalize_spec(spec)
    catalog, eff_locked = _resolve_swatch_catalog(
        sp.pack_theme, sp.custom_palette, palette_locked=sp.palette_locked
    )
    eff_eyelet = (
        bool(include_hanging_eyelet)
        if include_hanging_eyelet is not None
        else bool(getattr(sp, "include_hanging_eyelet", False) or sp.mode == "diecut_ornament")
    )
    eff_notes = (iterative_notes or "").strip() or (sp.adaptation_notes or "").strip()
    return _build_director_prompt(
        sp.prompt,
        mode=sp.mode,
        w_mm=sp.w_mm,
        h_mm=sp.h_mm,
        max_layers=sp.max_layers,
        catalog=catalog,
        palette_locked=eff_locked,
        adaptation_latitude=sp.adaptation_latitude,
        allow_multipiece_applique=sp.allow_multipiece_applique,
        enable_pen_accents=sp.enable_pen_accents,
        iterative_notes=eff_notes,
        frame_shape=sp.frame_shape,
        frame_border_mm=float(frame_border_mm),
        custom_text=sp.custom_text,
        include_hanging_eyelet=eff_eyelet,
        style_profile=getattr(sp, "style_profile", "classic"),
    )


def build_reillustrator_prompt(
    spec: CraftSpec,
    plan: Dict[str, Any],
    *,
    iterative_notes: str = "",
    frame_border_mm: float = 0.0,
    include_hanging_eyelet: Optional[bool] = None,
) -> str:
    """Build the authoritative flat-matte cardstock image prompt from a CraftSpec and AdaptationPlan."""
    sp = validate_and_normalize_spec(spec)
    eff_eyelet = (
        bool(include_hanging_eyelet)
        if include_hanging_eyelet is not None
        else bool(getattr(sp, "include_hanging_eyelet", False) or sp.mode == "diecut_ornament")
    )
    eff_notes = (iterative_notes or "").strip() or (sp.adaptation_notes or "").strip()
    return _build_reillustrator_prompt(
        plan,
        eff_notes,
        mode=sp.mode,
        w_mm=sp.w_mm,
        h_mm=sp.h_mm,
        frame_shape=sp.frame_shape,
        frame_border_mm=float(frame_border_mm),
        custom_text=sp.custom_text,
        include_hanging_eyelet=eff_eyelet,
        style_profile=getattr(sp, "style_profile", "classic"),
    )


def build_blind_eye_step1_prompt(
    *,
    mode: str = "shadowbox_framed",
    style_profile: str = "classic",
) -> str:
    """Build the canonical zero-prior Blind-Eye Step 1 prompt (single source in perceptual_validation_gate)."""
    return _canonical_blind_eye_step1_prompt(mode=mode, style_profile=style_profile)


def build_blind_eye_step2b_prompt(
    target_hero_names: Sequence[str],
    *,
    mode: str = "shadowbox_framed",
    custom_text: Optional[str] = None,
    allow_multipiece_applique: Optional[bool] = None,
    text_style: Optional[str] = None,
) -> str:
    """Build the canonical Step 2B targeted per-hero, symmetry, and punctuation prompt."""
    return _canonical_blind_eye_step2b_prompt(
        target_hero_names,
        mode=mode,
        custom_text=custom_text,
        allow_multipiece_applique=allow_multipiece_applique,
        text_style=text_style,
    )


def build_aesthetic_judge_prompt(
    *,
    mode: str = "shadowbox_framed",
    prompt: str = "",
    has_contact_sheet: bool = False,
    custom_text: Optional[str] = None,
    allow_multipiece_applique: Optional[bool] = None,
    text_style: Optional[str] = None,
    style_profile: str = "classic",
) -> str:
    """Build the authoritative Master Aesthetic Judge prompt."""
    return _build_aesthetic_prompt(
        mode=mode,
        prompt=prompt,
        has_contact_sheet=has_contact_sheet,
        custom_text=custom_text,
        allow_multipiece_applique=allow_multipiece_applique,
        text_style=text_style,
        style_profile=style_profile,
    )


# ---------------------------------------------------------------------------
# Dual-Driver Protocol & Concrete Implementations
# ---------------------------------------------------------------------------

class HostArtifactPendingError(RuntimeError):
    """Raised in host-checkpoint mode when a required host-generated AI artifact is not staged yet."""

    def __init__(
        self,
        step: str,
        expected_path: Path,
        *,
        prompt: str = "",
        schema: Optional[Dict[str, Any]] = None,
        message: Optional[str] = None,
    ) -> None:
        self.step = str(step)
        self.expected_path = Path(expected_path)
        self.prompt = str(prompt or "")
        self.schema = schema
        msg = message or f"Pending host artifact for step '{self.step}' at {self.expected_path}."
        super().__init__(msg)


@runtime_checkable
class AiDriver(Protocol):
    """3-port AI boundary isolating planning, realization, and visual critique from geometry/QA."""

    def plan_director(
        self,
        source_rgb: np.ndarray,
        spec: CraftSpec,
        *,
        iterative_notes: str = "",
        **kwargs: Any,
    ) -> Dict[str, Any]: ...

    def realize_image(
        self,
        prompt: str,
        source_rgb: np.ndarray,
        spec: CraftSpec,
        plan: Dict[str, Any],
        *,
        iterative_notes: str = "",
        **kwargs: Any,
    ) -> np.ndarray: ...

    def visual_judge(
        self,
        step: str,
        payload: Dict[str, Any],
        images: Sequence[Union[str, Path]] = (),
        **kwargs: Any,
    ) -> Dict[str, Any]: ...


class GeminiApiDriver:
    """API-key driver preserving standalone Gemini Director, Nano Banana image, and VLM judge behavior."""

    driver_name = "gemini_api"

    def __init__(self, api_key: Optional[str] = None, transport: Optional[Any] = None) -> None:
        self.api_key = resolve_env_gemini_api_key(api_key)
        self.transport = transport

    def plan_director(
        self,
        source_rgb: np.ndarray,
        spec: CraftSpec,
        *,
        iterative_notes: str = "",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        sp = validate_and_normalize_spec(spec)
        eff_key = resolve_env_gemini_api_key(kwargs.get("api_key") or self.api_key)
        return build_adaptation_plan(
            source_rgb,
            sp.prompt,
            mode=sp.mode,
            w_mm=sp.w_mm,
            h_mm=sp.h_mm,
            max_layers=int(kwargs.get("max_layers", sp.max_layers)),
            pack_theme=sp.pack_theme,
            custom_palette=sp.custom_palette,
            palette_locked=sp.palette_locked,
            palette_finishes=sp.palette_finishes,
            adaptation_latitude=sp.adaptation_latitude,
            allow_multipiece_applique=sp.allow_multipiece_applique,
            enable_pen_accents=sp.enable_pen_accents,
            iterative_notes=iterative_notes or sp.adaptation_notes,
            frame_shape=sp.frame_shape,
            frame_border_mm=float(kwargs.get("frame_border_mm", 0.0)),
            custom_text=sp.custom_text,
            include_hanging_eyelet=kwargs.get("include_hanging_eyelet"),
            style_profile=getattr(sp, "style_profile", "classic"),
            api_key=eff_key,
        )

    def realize_image(
        self,
        prompt: str,
        source_rgb: np.ndarray,
        spec: CraftSpec,
        plan: Dict[str, Any],
        *,
        iterative_notes: str = "",
        **kwargs: Any,
    ) -> np.ndarray:
        del prompt  # build/prompt inputs derive cleanly from plan & spec via realize_adapted_artwork
        sp = validate_and_normalize_spec(spec)
        eff_key = resolve_env_gemini_api_key(kwargs.get("api_key") or self.api_key)
        adapted_rgb, _meta = realize_adapted_artwork(
            source_rgb,
            plan,
            w_mm=sp.w_mm,
            h_mm=sp.h_mm,
            mode=sp.mode,
            frame_shape=sp.frame_shape,
            frame_border_mm=float(kwargs.get("frame_border_mm", 0.0)),
            custom_text=sp.custom_text,
            include_hanging_eyelet=kwargs.get("include_hanging_eyelet"),
            palette_locked=sp.palette_locked,
            palette_finishes=sp.palette_finishes,
            style_profile=getattr(sp, "style_profile", "classic"),
            api_key=eff_key,
            iterative_notes=iterative_notes or sp.adaptation_notes,
            region_callout_rgb=kwargs.get("region_callout_rgb"),
            region_annotations=kwargs.get("region_annotations"),
        )
        return np.ascontiguousarray(adapted_rgb[:, :, :3], dtype=np.uint8)

    def visual_judge(
        self,
        step: str,
        payload: Dict[str, Any],
        images: Sequence[Union[str, Path]] = (),
        **kwargs: Any,
    ) -> Dict[str, Any]:
        eff_step = str(step or "aesthetic_judge").strip().lower()
        eff_key = resolve_env_gemini_api_key(kwargs.get("api_key") or self.api_key)
        eff_transport = kwargs.get("transport", self.transport)
        if eff_step == "aesthetic_judge":
            if not images:
                raise ValueError("aesthetic_judge requires preview_path in images[0].")
            cs = images[1] if len(images) > 1 else payload.get("contact_sheet_path")
            return evaluate_aesthetic_quality(
                images[0],
                contact_sheet_path=cs,
                mode=str(payload.get("mode", "shadowbox_framed")),
                prompt=str(payload.get("prompt", "")),
                custom_text=payload.get("custom_text"),
                allow_multipiece_applique=payload.get("allow_multipiece_applique"),
                text_style=payload.get("text_style"),
                style_profile=str(payload.get("style_profile", "classic") or "classic"),
                api_key=eff_key,
                transport=eff_transport,
            )
        if eff_step in ("blind_eye", "blind_eye_step1", "blind_eye_step2b"):
            masks = payload.get("masks")
            preview_p = Path(images[0]) if images else payload.get("preview_25d_path")
            if masks is not None:
                return run_perceptual_validation_gate(
                    masks,
                    preview_p,
                    peeler_result=payload.get("peeler_result"),
                    adaptation_plan=payload.get("adaptation_plan"),
                    adapted_rgb=payload.get("adapted_rgb"),
                    source_rgb=payload.get("source_rgb"),
                    prompt=str(payload.get("prompt", "")),
                    pad_px=int(payload.get("pad_px", 0)),
                    frame_tail=int(payload.get("frame_tail", 0)),
                    pinned_tail=int(payload.get("pinned_tail", 0)),
                    api_key=eff_key,
                    transport=eff_transport,
                    is_led=bool(payload.get("is_led", False)),
                    mode=payload.get("mode"),
                    colors=payload.get("colors"),
                    custom_text=payload.get("custom_text"),
                    allow_multipiece_applique=payload.get("allow_multipiece_applique"),
                    text_style=payload.get("text_style"),
                    style_profile=str(payload.get("style_profile", "classic") or "classic"),
                )
            ok, metrics, defs = _run_blind_eye_vlm_audit(
                Path(images[0]),
                payload.get("focal_heroes") or [],
                tuple(payload.get("interior_shape") or (512, 512)),
                int(payload.get("pad_px", 0)),
                tuple(payload.get("full_shape") or (512, 512)),
                payload.get("expected_subjects") or [],
                str(payload.get("prompt", "")),
                eff_key,
                transport=eff_transport,
                craft_mode=str(payload.get("mode", "shadowbox_framed")),
                adaptation_plan=payload.get("adaptation_plan"),
                custom_text=payload.get("custom_text"),
                allow_multipiece_applique=payload.get("allow_multipiece_applique"),
                text_style=payload.get("text_style"),
                style_profile=str(payload.get("style_profile", "classic") or "classic"),
            )
            return {"passed": ok, "metrics": metrics, "defects": defs}
        raise ValueError(f"Unsupported visual_judge step: {step!r}")


class HostAgentArtifactDriver:
    """$0-key host/Ultra artifact driver consuming staged PNG/JSON files or emitting clean checkpoints."""

    driver_name = "host_artifact"

    def __init__(
        self,
        project_dir: Union[str, Path],
        *,
        pending_on_missing: bool = True,
        step1_override: Optional[Dict[str, Any]] = None,
        step2b_override: Optional[Dict[str, Any]] = None,
        aesthetic_override: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.project_dir = Path(project_dir)
        self.pending_on_missing = bool(pending_on_missing)
        self._overrides: Dict[str, Optional[Dict[str, Any]]] = {
            "blind_eye_step1": dict(step1_override) if isinstance(step1_override, dict) else None,
            "blind_eye_step2b": dict(step2b_override) if isinstance(step2b_override, dict) else None,
            "aesthetic_judge": dict(aesthetic_override) if isinstance(aesthetic_override, dict) else None,
        }

    def _find_json_artifact(self, names: Sequence[str]) -> Optional[Path]:
        for base in (self.project_dir, self.project_dir / "host_artifacts"):
            for nm in names:
                cand = base / nm
                if cand.is_file():
                    return cand
        return None

    def _find_image_artifact(self, names: Sequence[str]) -> Optional[Path]:
        for base in (self.project_dir, self.project_dir / "host_artifacts"):
            for nm in names:
                cand = base / nm
                if cand.is_file():
                    return cand
        return None

    def plan_director(
        self,
        source_rgb: np.ndarray,
        spec: CraftSpec,
        *,
        iterative_notes: str = "",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        sp = validate_and_normalize_spec(spec)
        found = self._find_json_artifact(("adaptation_plan.json", "director_plan.json"))
        if found is not None:
            data = json.loads(found.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        if self.pending_on_missing:
            raise HostArtifactPendingError(
                "director_plan",
                self.project_dir / "adaptation_plan.json",
                prompt=build_director_prompt(sp, iterative_notes=iterative_notes),
                schema=DIRECTOR_PLAN_SCHEMA,
            )
        return build_adaptation_plan(
            source_rgb,
            sp.prompt,
            mode=sp.mode,
            w_mm=sp.w_mm,
            h_mm=sp.h_mm,
            max_layers=int(kwargs.get("max_layers", sp.max_layers)),
            pack_theme=sp.pack_theme,
            custom_palette=sp.custom_palette,
            palette_locked=sp.palette_locked,
            palette_finishes=sp.palette_finishes,
            adaptation_latitude=sp.adaptation_latitude,
            allow_multipiece_applique=sp.allow_multipiece_applique,
            enable_pen_accents=sp.enable_pen_accents,
            iterative_notes=iterative_notes or sp.adaptation_notes,
            frame_shape=sp.frame_shape,
            frame_border_mm=float(kwargs.get("frame_border_mm", 0.0)),
            custom_text=sp.custom_text,
            include_hanging_eyelet=kwargs.get("include_hanging_eyelet"),
            style_profile=getattr(sp, "style_profile", "classic"),
            api_key=None,
        )

    def realize_image(
        self,
        prompt: str,
        source_rgb: np.ndarray,
        spec: CraftSpec,
        plan: Dict[str, Any],
        *,
        iterative_notes: str = "",
        **kwargs: Any,
    ) -> np.ndarray:
        del prompt
        sp = validate_and_normalize_spec(spec)
        found = self._find_image_artifact(("adapted.png", "adapted_rgb.png"))
        if found is not None:
            with Image.open(found) as im:
                return np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))
        if self.pending_on_missing:
            raise HostArtifactPendingError(
                "realize_image",
                self.project_dir / "adapted.png",
                prompt=build_reillustrator_prompt(sp, plan, iterative_notes=iterative_notes),
                schema=None,
            )
        adapted_rgb, _meta = realize_adapted_artwork(
            source_rgb,
            plan,
            w_mm=sp.w_mm,
            h_mm=sp.h_mm,
            mode=sp.mode,
            frame_shape=sp.frame_shape,
            frame_border_mm=float(kwargs.get("frame_border_mm", 0.0)),
            custom_text=sp.custom_text,
            include_hanging_eyelet=kwargs.get("include_hanging_eyelet"),
            palette_locked=sp.palette_locked,
            palette_finishes=sp.palette_finishes,
            style_profile=getattr(sp, "style_profile", "classic"),
            api_key=None,
            iterative_notes=iterative_notes or sp.adaptation_notes,
        )
        return np.ascontiguousarray(adapted_rgb[:, :, :3], dtype=np.uint8)

    def visual_judge(
        self,
        step: str,
        payload: Dict[str, Any],
        images: Sequence[Union[str, Path]] = (),
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del images, kwargs
        eff_step = str(step or "aesthetic_judge").strip().lower()
        if eff_step not in ("blind_eye_step1", "blind_eye_step2b", "aesthetic_judge"):
            raise ValueError(f"Unsupported visual_judge step: {step!r}")
        override = self._overrides.get(eff_step)
        data: Optional[Dict[str, Any]] = dict(override) if override is not None else None

        cand_names = {
            "blind_eye_step1": ("blind_eye_step1.json",),
            "blind_eye_step2b": ("blind_eye_step2b.json",),
            "aesthetic_judge": ("aesthetic_judge.json",),
        }[eff_step]
        if data is None:
            found = self._find_json_artifact(cand_names)
            if found is not None:
                loaded = json.loads(found.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
        if data is None:
            va_found = self._find_json_artifact(("visual_audit.json",))
            if va_found is not None:
                va = json.loads(va_found.read_text(encoding="utf-8"))
                if isinstance(va, dict) and isinstance(va.get(eff_step), dict):
                    data = dict(va[eff_step])

        if data is not None:
            if eff_step == "aesthetic_judge" and isinstance(data.get("axes"), dict) and "passed" not in data:
                style_prof = str(payload.get("style_profile", "classic") or "classic")
                axes_f = {str(k): float(v) for k, v in data["axes"].items() if isinstance(v, (int, float))}
                aes_score = compute_weighted_aesthetic_score(axes_f, style_profile=style_prof)
                min_ax = min(axes_f.values()) if axes_f else 0.0
                fatal = bool(data.get("fatal_aesthetic_flaw", False))
                severe_defs = list(data.get("severe_defects") or [])
                if fatal and not severe_defs:
                    reason_txt = str(data.get("severe_reason") or data.get("verdict_summary") or "Fatal aesthetic flaw.")
                    severe_defs.append(
                        _classify_fatal_aesthetic_defect(
                            data,
                            axes_f,
                            reason_txt,
                            custom_text=payload.get("custom_text"),
                        ).to_dict()
                    )
                passed = bool(
                    aes_score >= MIN_AESTHETIC_SCORE
                    and min_ax >= MIN_AESTHETIC_AXIS_SCORE
                    and (not fatal)
                    and (not severe_defs)
                )
                out_aes = dict(data)
                out_aes.setdefault("mode", "host_artifact")
                out_aes.setdefault("model_used", "host_artifact")
                out_aes["aesthetic_score"] = round(aes_score, 2)
                out_aes["min_axis_score"] = round(min_ax, 2)
                out_aes["severe_defects"] = severe_defs
                out_aes["passed"] = passed
                return out_aes
            return data

        if self.pending_on_missing:
            if eff_step == "blind_eye_step1":
                p_txt = build_blind_eye_step1_prompt(
                    mode=str(payload.get("mode", "shadowbox_framed")),
                    style_profile=str(payload.get("style_profile", "classic")),
                )
            elif eff_step == "blind_eye_step2b":
                p_txt = build_blind_eye_step2b_prompt(
                    payload.get("target_hero_names") or [],
                    mode=str(payload.get("mode", "shadowbox_framed")),
                    custom_text=payload.get("custom_text"),
                    allow_multipiece_applique=payload.get("allow_multipiece_applique"),
                    text_style=payload.get("text_style"),
                )
            else:
                p_txt = build_aesthetic_judge_prompt(
                    mode=str(payload.get("mode", "shadowbox_framed")),
                    prompt=str(payload.get("prompt", "")),
                    has_contact_sheet=bool(payload.get("has_contact_sheet")),
                    custom_text=payload.get("custom_text"),
                    allow_multipiece_applique=payload.get("allow_multipiece_applique"),
                    text_style=payload.get("text_style"),
                    style_profile=str(payload.get("style_profile", "classic")),
                )
            raise HostArtifactPendingError(
                eff_step,
                self.project_dir / cand_names[0],
                prompt=p_txt,
                schema=AI_SCHEMAS[eff_step],
            )
        return {
            "passed": True,
            "mode": "offline_skipped",
            "model_used": None,
            "severe_defects": [],
        }


def resolve_ai_driver(
    mode: str = "auto",
    *,
    api_key: Optional[str] = None,
    project_dir: Optional[Union[str, Path]] = None,
    transport: Optional[Any] = None,
    pending_on_missing: bool = False,
) -> AiDriver:
    """Resolve GeminiApiDriver (standalone web/key mode) or HostAgentArtifactDriver (host/Ultra mode)."""
    norm_mode = str(mode or "auto").strip().lower()
    if norm_mode == "host":
        if project_dir is None:
            raise ValueError("project_dir is required when mode='host'.")
        return HostAgentArtifactDriver(project_dir, pending_on_missing=pending_on_missing)
    if norm_mode in ("gemini", "gemini_api"):
        return GeminiApiDriver(api_key=api_key, transport=transport)
    eff_key = resolve_env_gemini_api_key(api_key)
    if eff_key or transport is not None or project_dir is None:
        return GeminiApiDriver(api_key=eff_key, transport=transport)
    pdir = Path(project_dir)
    if (pdir / "host_artifacts").is_dir():
        return HostAgentArtifactDriver(pdir, pending_on_missing=pending_on_missing)
    return GeminiApiDriver(api_key=eff_key, transport=transport)
