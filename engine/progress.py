"""Translates SyncBus rule transitions into structured progress events and lightweight intermediate previews."""
from __future__ import annotations

import base64
import io
import logging
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from contracts import CraftSpec

logger = logging.getLogger("cardstock.progress")

ProgressCallback = Callable[[Dict[str, Any]], None]

_SKIP_RULES = frozenset({
    "skip_adapt_scene",
    "skip_banner",
    "skip_eyelet",
    "skip_interior_relief",
    "skip_filigree",
    "skip_recolor",
})

_STAGE_PROGRESS_PCT: Dict[str, Tuple[int, int]] = {
    # (on_start_pct, on_done_pct)
    "artwork": (6, 18),
    "adapt": (20, 32),
    "parse": (8, 22),
    "decompose": (34, 48),
    "shape": (52, 66),
    "compile": (70, 80),
    "certify": (83, 90),
    "render": (93, 99),
}


def _parse_hex_rgb(hex_str: Any) -> Tuple[int, int, int]:
    """Parse '#RRGGBB' into an (R, G, B) tuple with warm neutral fallback."""
    if not isinstance(hex_str, str):
        return (216, 207, 192)
    s = hex_str.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return (216, 207, 192)
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return (216, 207, 192)


def _pil_to_jpeg_data_url(im: Image.Image, max_dim: int = 440, quality: int = 82) -> str:
    """Resize a PIL RGB image proportionally and return a compact base64 JPEG data URL."""
    rgb = im.convert("RGB")
    w, h = rgb.size
    longest = max(w, h)
    if longest > max_dim and longest > 0:
        scale = float(max_dim) / float(longest)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        rgb = rgb.resize((nw, nh), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality, optimize=True)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def encode_rgb_thumbnail(img_rgb: Any, max_dim: int = 440, quality: int = 82) -> Optional[str]:
    """Encode an HxWx3 RGB NumPy array into a compact JPEG data URL."""
    if img_rgb is None or not isinstance(img_rgb, np.ndarray) or img_rgb.ndim != 3 or img_rgb.shape[2] < 3:
        return None
    if img_rgb.shape[0] < 1 or img_rgb.shape[1] < 1:
        return None
    arr = np.asarray(img_rgb[:, :, :3], dtype=np.uint8)
    with Image.fromarray(arr, mode="RGB") as im:
        return _pil_to_jpeg_data_url(im, max_dim=max_dim, quality=quality)


def encode_file_thumbnail(img_path: Path, max_dim: int = 480, quality: int = 84) -> Optional[str]:
    """Encode a rendered preview image file on disk into a compact JPEG data URL."""
    if not img_path or not img_path.is_file():
        return None
    with Image.open(img_path) as im:
        return _pil_to_jpeg_data_url(im, max_dim=max_dim, quality=quality)


def render_stack_thumbnail(
    masks: Sequence[Any],
    colors: Sequence[str],
    *,
    is_led: bool = False,
    max_dim: int = 440,
    quality: int = 82,
) -> Optional[str]:
    """Render a fast (~5ms) layered cardstock composite preview directly from masks and hex colors."""
    if not masks:
        return None
    first = masks[0]
    if not isinstance(first, np.ndarray) or first.ndim != 2:
        return None
    h, w = int(first.shape[0]), int(first.shape[1])
    if h < 1 or w < 1:
        return None

    longest = max(h, w)
    scale = min(1.0, float(max_dim) / float(longest))
    tw = max(1, int(round(w * scale)))
    th = max(1, int(round(h * scale)))
    ys = np.linspace(0, h - 1, th).astype(np.intp)
    xs = np.linspace(0, w - 1, tw).astype(np.intp)

    if is_led:
        # Backlit Beer-Lambert radiance matching LED lightbox aesthetics
        light = np.empty((th, tw, 3), dtype=np.float32)
        light[:, :, 0] = 255.0
        light[:, :, 1] = 212.0
        light[:, :, 2] = 138.0
        trans = float(math.exp(-0.28))
        for m in masks:
            if not isinstance(m, np.ndarray) or m.shape != (h, w):
                continue
            sm = m[np.ix_(ys, xs)] > 0
            light[sm] *= trans
        canvas = np.clip(np.round(light), 0, 255).astype(np.uint8)
    else:
        canvas = np.full((th, tw, 3), (250, 247, 240), dtype=np.uint8)
        for idx, m in enumerate(masks):
            if not isinstance(m, np.ndarray) or m.shape != (h, w):
                continue
            sm = m[np.ix_(ys, xs)] > 0
            if not sm.any():
                continue
            is_full_bleed = idx == 0 and bool(sm[0, :].all() and sm[-1, :].all() and sm[:, 0].all() and sm[:, -1].all())
            if not is_full_bleed and th > 2 and tw > 2:
                # Subtle 1-2px drop-shadow edge to show paper stack depth (including unframed die-cut silhouettes)
                sh = np.zeros_like(sm)
                sh[2:, 1:] = sm[:-2, :-1]
                edge = sh & ~sm
                if edge.any():
                    canvas[edge] = (canvas[edge].astype(np.float32) * 0.74).astype(np.uint8)
            hex_val = colors[idx] if idx < len(colors) else "#D8CFC0"
            canvas[sm] = _parse_hex_rgb(hex_val)

    with Image.fromarray(canvas, mode="RGB") as im:
        return _pil_to_jpeg_data_url(im, max_dim=max_dim, quality=quality)


def _format_label(token: Optional[str]) -> str:
    if not token:
        return ""
    return str(token).replace("_", " ").strip()


def _swatches_from_colors(colors: Sequence[str]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for idx, c in enumerate(colors or []):
        if isinstance(c, str) and c.strip():
            out.append({"layer_idx": idx, "hex": c.strip()})
    return out


def _swatches_from_plan(swatches: Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for s in swatches or []:
        if not isinstance(s, dict):
            continue
        hx = s.get("swatch_hex") or s.get("orig_hex")
        if isinstance(hx, str) and hx.strip():
            out.append({
                "layer_idx": int(s.get("layer_idx", len(out))),
                "hex": hx.strip(),
                "name": str(s.get("swatch_name") or ""),
            })
    return out


class ProgressReporter:
    """Observes SyncBus rules for one generate or edit run and emits structured progress updates."""

    def __init__(
        self,
        *,
        flow: str,
        project_id: str,
        source_kind: str,
        spec: CraftSpec,
        emit: ProgressCallback,
        version: int = 1,
        change_summary: Optional[str] = None,
    ) -> None:
        self.flow = flow
        self.project_id = project_id
        self.source_kind = source_kind
        self.spec = spec
        self.emit = emit
        self.version = int(version)
        self.change_summary = (change_summary or "").strip() or None
        self._t0 = time.monotonic()
        self._stage_start: Dict[str, float] = {}
        self._stage_done: set[str] = set()
        self._active_stage: Optional[str] = None
        self._stage_details: Dict[str, str] = {}
        self._shape_actions: List[str] = []
        self._max_pct: int = 0

    def _elapsed_ms(self) -> int:
        return max(0, int(round((time.monotonic() - self._t0) * 1000.0)))

    def _monotonic_pct(self, pct: int) -> int:
        clamped = max(0, min(100, int(pct)))
        if clamped > self._max_pct:
            self._max_pct = clamped
        return self._max_pct

    def _safe_emit(self, payload: Dict[str, Any]) -> None:
        if "progress_pct" in payload and payload["progress_pct"] is not None:
            payload = dict(payload)
            payload["progress_pct"] = self._monotonic_pct(payload["progress_pct"])
        try:
            self.emit(payload)
        except Exception:
            logger.debug("Progress callback failed; continuing pipeline.", exc_info=True)

    def _uses_adapt_stage(self) -> bool:
        if self.flow in ("edit", "resume_layers", "resume_adapted"):
            return False
        if not getattr(self.spec, "use_semantic_adaptation", True) or self.spec.mode == "led_lightbox":
            return False
        return bool(
            self.spec.converter_id == "semantic_adaptation"
            or self.flow == "resume_source"
            or (getattr(self.spec, "adaptation_notes", "") or "").strip()
        )

    def _planned_stages(self) -> List[Dict[str, Any]]:
        conv = _format_label(self.spec.converter_id)
        if self.flow in ("edit", "resume_layers"):
            parse_desc = (
                "Reusing persisted cardstock layers (zero raster regen or decomposition)"
                if self.flow == "resume_layers"
                else (
                    f"Applying: {self.change_summary}"
                    if self.change_summary
                    else "Parsing edit instructions & loading saved layer stack"
                )
            )
            return [
                {
                    "id": "parse",
                    "phase": 1,
                    "label": "Apply Layer Updates" if self.flow == "resume_layers" else "Reuse Raster & Load Stack",
                    "description": parse_desc,
                },
                {
                    "id": "shape",
                    "phase": 2,
                    "label": "Shape & Harden",
                    "description": "Peel integrity, framing, filigree & cardstock pack",
                },
                {
                    "id": "compile",
                    "phase": 2,
                    "label": "Plan Foam & Compile SVG",
                    "description": "Swatch matching, foam tape & 1:1 mm cut paths",
                },
                {
                    "id": "certify",
                    "phase": 2,
                    "label": "Joy Xtra QA Certification",
                    "description": "10-point quality gate & CriCanvas.wasm mat fit check",
                },
                {
                    "id": "render",
                    "phase": 2,
                    "label": "Render & Package",
                    "description": "2.5D preview, 3D explorer, blueprint & zip bundle",
                },
            ]

        if self.flow in ("reconvert", "resume_source", "resume_adapted") or self.source_kind == "project_raster":
            art_stage: Dict[str, Any] = {
                "id": "artwork",
                "phase": 1,
                "label": "Reuse Locked Raster",
                "description": (
                    "Reusing saved adapted.png & source.png (skipping Gemini & Director)"
                    if self.flow == "resume_adapted"
                    else "Using saved source.png directly (no Gemini regeneration)"
                ),
            }
        elif self.source_kind == "gemini_api":
            art_stage = {
                "id": "artwork",
                "phase": 1,
                "label": "Create Source Raster",
                "description": "Optimizing prompt & generating raster artwork with Gemini",
            }
        elif self.source_kind == "upload":
            art_stage = {
                "id": "artwork",
                "phase": 1,
                "label": "Prepare Source Raster",
                "description": "Decoding uploaded raster artwork & verifying cuttability",
            }
        else:
            art_stage = {
                "id": "artwork",
                "phase": 1,
                "label": "Load Source Raster",
                "description": "Loading starter illustration & verifying cuttability",
            }

        stages: List[Dict[str, Any]] = [art_stage]
        if self._uses_adapt_stage():
            stages.append({
                "id": "adapt",
                "phase": 1,
                "label": "Adapt Scene for Cardstock",
                "description": f"Book-to-Movie Director planning & flat-swatch realization ({self.spec.adaptation_latitude})",
            })
        stages.extend([
            {
                "id": "decompose",
                "phase": 2,
                "label": "Separate Layers",
                "description": f"Running {conv} converter into depth-ordered cardstock planes",
            },
            {
                "id": "shape",
                "phase": 2,
                "label": "Shape & Harden",
                "description": "Peel integrity, framing, filigree & cardstock palette",
            },
            {
                "id": "compile",
                "phase": 2,
                "label": "Plan Foam & Compile SVG",
                "description": "Swatch matching, foam tape & 1:1 mm cut paths",
            },
            {
                "id": "certify",
                "phase": 2,
                "label": "Joy Xtra QA Certification",
                "description": "10-point quality gate & CriCanvas.wasm mat fit check",
            },
            {
                "id": "render",
                "phase": 2,
                "label": "Render & Package",
                "description": "2.5D preview, 3D explorer, blueprint & zip bundle",
            },
        ])
        return stages

    def _visual_slots(self, has_source: bool = True, has_adapted: bool = False) -> List[Dict[str, str]]:
        if self.flow in ("reconvert", "resume_source", "resume_adapted") or self.source_kind == "project_raster":
            art_label = "Locked Raster"
        elif self.source_kind == "gemini_api":
            art_label = "Generated Raster"
        else:
            art_label = "Source Raster"
        slots: List[Dict[str, str]] = []
        if has_source:
            slots.append({"id": "source", "label": art_label})
        if self._uses_adapt_stage() or has_adapted:
            slots.append({"id": "adapted", "label": "Adapted Art"})
        slots.extend([
            {"id": "decomposed", "label": "Layer Planes"},
            {"id": "shaped", "label": "Shaped Stack"},
            {"id": "preview_25d", "label": "2.5D Preview"},
        ])
        return slots

    def emit_start(self, initial_source_rgb: Any = None, initial_adapted_rgb: Any = None) -> None:
        """Emit initial pipeline roadmap before any SyncBus rule executes."""
        has_source = self.flow in ("generate", "reconvert", "resume_source", "resume_adapted") or initial_source_rgb is not None
        has_adapted = initial_adapted_rgb is not None
        is_reused = self.flow in ("reconvert", "edit", "resume_source", "resume_adapted", "resume_layers") or self.source_kind == "project_raster"
        payload: Dict[str, Any] = {
            "type": "plan",
            "flow": self.flow,
            "project_id": self.project_id,
            "version": self.version,
            "source_kind": self.source_kind,
            "mode": self.spec.mode,
            "converter_id": self.spec.converter_id,
            "phases": [
                {
                    "id": 1,
                    "label": "Phase 1: Source Raster & Cardstock Adaptation",
                    "reused": is_reused,
                },
                {
                    "id": 2,
                    "label": f"Phase 2: Converter Engine ({_format_label(self.spec.converter_id)})",
                    "converter_id": self.spec.converter_id,
                },
            ],
            "stages": self._planned_stages(),
            "visual_slots": self._visual_slots(has_source=has_source, has_adapted=has_adapted),
            "elapsed_ms": self._elapsed_ms(),
        }
        if self.change_summary:
            payload["change_summary"] = self.change_summary
        if initial_source_rgb is not None:
            try:
                thumb = encode_rgb_thumbnail(initial_source_rgb)
                if thumb:
                    h, w = initial_source_rgb.shape[:2]
                    payload["initial_preview"] = {
                        "slot": "source",
                        "label": "Locked Source Raster" if is_reused else "Source Raster",
                        "caption": f"Reused • {w} × {h} px" if is_reused else f"{w} × {h} px",
                        "data_url": thumb,
                    }
            except Exception:
                logger.debug("Initial source thumbnail failed.", exc_info=True)
        adapted_preview = None
        if initial_adapted_rgb is not None:
            try:
                athumb = encode_rgb_thumbnail(initial_adapted_rgb)
                if athumb:
                    ah, aw = initial_adapted_rgb.shape[:2]
                    adapted_preview = {
                        "slot": "adapted",
                        "label": "Locked Adapted Art" if is_reused else "Adapted Cardstock Art",
                        "caption": f"Reused • {aw} × {ah} px" if is_reused else f"{aw} × {ah} px",
                        "data_url": athumb,
                    }
                    payload["initial_adapted_preview"] = adapted_preview
            except Exception:
                logger.debug("Initial adapted thumbnail failed.", exc_info=True)
        self._safe_emit(payload)
        if adapted_preview is not None:
            self._safe_emit({
                "type": "preview",
                "preview": adapted_preview,
                "elapsed_ms": self._elapsed_ms(),
            })

    def _complete_stage(self, stage_id: str, detail: Optional[str] = None) -> None:
        if stage_id in self._stage_done:
            return
        self._stage_done.add(stage_id)
        if self._active_stage == stage_id:
            self._active_stage = None
        started = self._stage_start.get(stage_id, self._t0)
        stage_ms = max(0, int(round((time.monotonic() - started) * 1000.0)))
        done_pct = _STAGE_PROGRESS_PCT.get(stage_id, (50, 50))[1]
        final_detail = detail or self._stage_details.get(stage_id) or "Complete"
        self._safe_emit({
            "type": "stage",
            "stage_id": stage_id,
            "status": "done",
            "detail": final_detail,
            "elapsed_ms": self._elapsed_ms(),
            "stage_ms": stage_ms,
            "progress_pct": done_pct,
        })

    def _activate_stage(
        self,
        stage_id: str,
        *,
        rule: str,
        message: str,
        status: str = "active",
        progress_pct: Optional[int] = None,
    ) -> None:
        if stage_id not in self._stage_start:
            self._stage_start[stage_id] = time.monotonic()
        self._active_stage = stage_id
        pct = progress_pct if progress_pct is not None else _STAGE_PROGRESS_PCT.get(stage_id, (50, 50))[0]
        self._safe_emit({
            "type": "stage",
            "stage_id": stage_id,
            "status": status,
            "rule": rule,
            "message": message,
            "elapsed_ms": self._elapsed_ms(),
            "progress_pct": pct,
        })

    def _is_repair_loop(self, ctx: Dict[str, Any]) -> bool:
        return int(ctx.get("cut_time_pass", 0)) > 0 or int(ctx.get("patch_pass", 0)) > 0

    def _repair_pass_label(self, ctx: Dict[str, Any]) -> str:
        ct = int(ctx.get("cut_time_pass", 0))
        pp = int(ctx.get("patch_pass", 0))
        if pp > 0:
            return f"peel repair pass {pp}"
        if ct > 0:
            return f"cut-time pass {ct}"
        return "repair"

    def on_rule_start(self, rule: Any, _event: str, ctx: Dict[str, Any]) -> None:
        name = getattr(rule, "name", "")
        if name in _SKIP_RULES:
            return

        sp: CraftSpec = ctx.get("spec", self.spec)
        in_repair = self._is_repair_loop(ctx)

        if name == "attach_image":
            if self.flow == "reconvert" or self.source_kind == "project_raster":
                msg = "Reusing locked source.png (skipping raster generation)…"
            elif self.source_kind == "gemini_api":
                msg = "Optimizing cardstock prompt & generating artwork with Gemini…"
            elif self.source_kind == "upload":
                msg = "Decoding uploaded artwork…"
            else:
                msg = "Loading starter sample artwork…"
            self._activate_stage("artwork", rule=name, message=msg, progress_pct=8)
        elif name == "guard_source_frequency":
            msg = (
                "Verifying locked source raster cuttability for updated build…"
                if (self.flow == "reconvert" or self.source_kind == "project_raster")
                else "Verifying artwork detail & cuttability…"
            )
            self._activate_stage("artwork", rule=name, message=msg, progress_pct=19)
        elif name == "adapt_scene":
            self._complete_stage("artwork")
            self._activate_stage(
                "adapt",
                rule=name,
                message=f"Directing Book-to-Movie cardstock adaptation ({sp.adaptation_latitude})…",
                progress_pct=22,
            )
        elif name == "parse_edit":
            msg = (
                f"Applying edits: {self.change_summary}…"
                if self.change_summary
                else "Parsing follow-up edit instructions…"
            )
            self._activate_stage("parse", rule=name, message=msg, progress_pct=10)
        elif name in ("prepare_edit_stack", "prepare_layers_resume"):
            msg = (
                "Reusing persisted layer stack for color/frame update…"
                if name == "prepare_layers_resume"
                else "Preparing persisted cardstock layer stack…"
            )
            self._activate_stage("parse", rule=name, message=msg, progress_pct=18)
        elif name == "decompose_layers":
            self._complete_stage("artwork")
            if "adapt" in self._stage_start and "adapt" not in self._stage_done:
                self._complete_stage("adapt")
            conv = _format_label(sp.converter_id)
            self._activate_stage(
                "decompose",
                rule=name,
                message=f"Decomposing artwork into cardstock layers ({conv})…",
                progress_pct=36,
            )
        elif name == "harden_stack":
            if self.flow in ("edit", "resume_layers"):
                self._complete_stage("parse")
            else:
                self._complete_stage("decompose")
            self._activate_stage(
                "shape",
                rule=name,
                message="Hardening peel integrity & reinforcing thin bridges…",
                progress_pct=52,
            )
        elif name == "carve_interior_relief":
            self._activate_stage(
                "shape",
                rule=name,
                message=f"Carving {_format_label(sp.filigree_style)} interior relief cutouts…",
                progress_pct=56,
            )
        elif name == "weld_banner":
            txt = sp.custom_text or ""
            self._activate_stage(
                "shape",
                rule=name,
                message=f'Welding custom text banner "{txt}"…' if txt else "Welding custom text banner…",
                progress_pct=56,
            )
        elif name == "finish_diecut_halo":
            self._activate_stage(
                "shape",
                rule=name,
                message="Shaping die-cut backing halo & clamping bounds…",
                progress_pct=60,
            )
        elif name == "weld_eyelet":
            self._activate_stage(
                "shape",
                rule=name,
                message="Welding hanging ornament eyelet…",
                progress_pct=63,
            )
        elif name == "apply_frame":
            fr = _format_label(sp.frame_shape) or "layered"
            self._activate_stage(
                "shape",
                rule=name,
                message=f"Building {fr} shadowbox frame & bevel steps…",
                progress_pct=58,
            )
        elif name == "apply_pinholes":
            self._activate_stage(
                "shape",
                rule=name,
                message="Adding corner registration pinholes…",
                progress_pct=59,
            )
        elif name == "carve_filigree":
            fil = _format_label(sp.filigree_style)
            self._activate_stage(
                "shape",
                rule=name,
                message=f"Carving {fil} filigree lacework into front frame…",
                progress_pct=62,
            )
        elif name == "recolor_pack":
            pack = _format_label(sp.pack_theme)
            self._activate_stage(
                "shape",
                rule=name,
                message=f"Recoloring stack to {pack} cardstock pack…",
                progress_pct=64,
            )
        elif name == "plan_foam":
            if in_repair:
                self._activate_stage(
                    "certify",
                    rule=name,
                    status="retrying",
                    message=f"Auto-repair ({self._repair_pass_label(ctx)}): recalculating foam tape plan…",
                    progress_pct=85,
                )
            else:
                shape_summary = (
                    self._stage_details.get("shape")
                    or (", ".join(self._shape_actions) if self._shape_actions else "Stack hardened & shaped")
                )
                self._complete_stage("shape", detail=shape_summary)
                self._activate_stage(
                    "compile",
                    rule=name,
                    message="Matching cardstock swatches & planning foam-tape layout…",
                    progress_pct=70,
                )
        elif name == "compile_svg":
            if in_repair:
                self._activate_stage(
                    "certify",
                    rule=name,
                    status="retrying",
                    message=f"Auto-repair ({self._repair_pass_label(ctx)}): recompiling Cricut Joy Xtra SVG…",
                    progress_pct=87,
                )
            else:
                self._activate_stage(
                    "compile",
                    rule=name,
                    message="Compiling exact 1:1 mm Cricut Joy Xtra SVG cut & pen paths…",
                    progress_pct=75,
                )
        elif name == "certify_qa":
            if not in_repair:
                self._complete_stage("compile")
            msg = (
                f"Re-running 10-point QA & CriCanvas.wasm audit ({self._repair_pass_label(ctx)})…"
                if in_repair
                else "Running 10-point Joy Xtra QA & CriCanvas.wasm mat fit audit…"
            )
            self._activate_stage(
                "certify",
                rule=name,
                status="retrying" if in_repair else "active",
                message=msg,
                progress_pct=88 if in_repair else 84,
            )
        elif name == "remediate_cut_time":
            next_pass = int(ctx.get("cut_time_pass", 0)) + 1
            self._activate_stage(
                "certify",
                rule=name,
                status="retrying",
                message=f"Optimizing geometry for cut-time & SVG size budget (pass {next_pass})…",
                progress_pct=84,
            )
        elif name == "patch_fractures":
            next_pass = int(ctx.get("patch_pass", 0)) + 1
            self._activate_stage(
                "certify",
                rule=name,
                status="retrying",
                message=f"Healing narrow peel bridges detected in vector audit (pass {next_pass})…",
                progress_pct=85,
            )
        elif name == "enforce_certification":
            self._activate_stage(
                "certify",
                rule=name,
                message="Confirming Joy Xtra certification…",
                progress_pct=89,
            )
        elif name == "render_previews":
            self._complete_stage("certify")
            self._activate_stage(
                "render",
                rule=name,
                message="Rendering 2.5D cardstock preview, 3D explorer & assembly blueprint…",
                progress_pct=93,
            )
        elif name == "package_zip":
            self._activate_stage(
                "render",
                rule=name,
                message="Packaging Cricut Joy Xtra bundle (.zip) & instructions…",
                progress_pct=97,
            )

    def on_rule_complete(self, rule: Any, _event: str, _next_event: Optional[str], ctx: Dict[str, Any]) -> None:
        name = getattr(rule, "name", "")
        if name in _SKIP_RULES:
            return

        sp: CraftSpec = ctx.get("spec", self.spec)
        is_led = sp.mode == "led_lightbox"
        in_repair = self._is_repair_loop(ctx)

        if name == "attach_image":
            img = ctx.get("img_rgb")
            dim_note = ""
            preview = None
            is_reused = self.flow == "reconvert" or self.source_kind == "project_raster"
            if isinstance(img, np.ndarray) and img.ndim >= 2:
                h, w = int(img.shape[0]), int(img.shape[1])
                dim_note = f"{w} × {h} px"
                try:
                    data_url = encode_rgb_thumbnail(img)
                    if data_url:
                        preview = {
                            "slot": "source",
                            "label": (
                                "Locked Source Raster"
                                if is_reused
                                else ("Generated Raster" if self.source_kind == "gemini_api" else "Source Raster")
                            ),
                            "caption": f"Reused • {dim_note}" if is_reused else dim_note,
                            "data_url": data_url,
                        }
                except Exception:
                    logger.debug("Source preview encoding failed.", exc_info=True)
            prefix = (
                "Locked source.png reused"
                if is_reused
                else ("Gemini raster created" if self.source_kind == "gemini_api" else "Source raster ready")
            )
            detail = f"{prefix} ({dim_note})" if dim_note else prefix
            self._stage_details["artwork"] = detail
            self._safe_emit({
                "type": "stage",
                "stage_id": "artwork",
                "status": "active",
                "rule": name,
                "message": detail,
                "detail": detail,
                "elapsed_ms": self._elapsed_ms(),
                "progress_pct": 18,
                **({"preview": preview} if preview else {}),
            })

        elif name == "guard_source_frequency":
            base_detail = self._stage_details.get("artwork")
            detail = f"{base_detail} • cuttability verified" if base_detail else "Artwork cuttability verified"
            self._stage_details["artwork"] = detail

        elif name == "adapt_scene":
            adapted = ctx.get("adapted_rgb")
            plan = ctx.get("adaptation_plan") or {}
            palette = list(plan.get("palette_hex") or [])
            essence = str(plan.get("subject_essence") or plan.get("story_essence") or "").strip()
            engine_lbl = "Gemini Director" if plan.get("used_gemini") else "Offline Director"
            detail = f"{engine_lbl} • {len(palette)} swatches"
            if essence:
                detail += f" • {essence[:90]}"
            self._stage_details["adapt"] = detail
            preview = None
            if isinstance(adapted, np.ndarray) and adapted.ndim >= 2:
                ah, aw = int(adapted.shape[0]), int(adapted.shape[1])
                try:
                    data_url = encode_rgb_thumbnail(adapted)
                    if data_url:
                        preview = {
                            "slot": "adapted",
                            "label": "Adapted Cardstock Art",
                            "caption": f"{plan.get('aspect_ratio', '')} • {aw} × {ah} px".strip(" •"),
                            "data_url": data_url,
                        }
                except Exception:
                    logger.debug("Adapted preview encoding failed.", exc_info=True)
            plan_summary = {
                "subject_essence": essence,
                "adaptation_latitude": plan.get("adaptation_latitude", sp.adaptation_latitude),
                "aspect_ratio": plan.get("aspect_ratio", ""),
                "used_gemini": bool(plan.get("used_gemini", False)),
                "palette_hex": palette,
                "director_notes": str(plan.get("director_notes") or ""),
            }
            self._safe_emit({
                "type": "stage",
                "stage_id": "adapt",
                "status": "active",
                "rule": name,
                "message": detail,
                "detail": detail,
                "elapsed_ms": self._elapsed_ms(),
                "progress_pct": 30,
                "adaptation_plan": plan_summary,
                "swatches": _swatches_from_colors(palette),
                **({"preview": preview} if preview else {}),
            })

        elif name in ("prepare_edit_stack", "prepare_layers_resume"):
            masks = ctx.get("masks") or []
            colors = ctx.get("colors") or []
            detail = f"Loaded {len(masks)} interior cardstock layers"
            self._stage_details["parse"] = detail
            preview = None
            try:
                data_url = render_stack_thumbnail(masks, colors, is_led=is_led)
                if data_url:
                    preview = {
                        "slot": "decomposed",
                        "label": "Prepared Layer Stack",
                        "caption": f"{len(masks)} layers",
                        "data_url": data_url,
                    }
            except Exception:
                logger.debug("Prepared stack preview failed.", exc_info=True)
            self._safe_emit({
                "type": "stage",
                "stage_id": "parse",
                "status": "active",
                "rule": name,
                "message": detail,
                "detail": detail,
                "elapsed_ms": self._elapsed_ms(),
                "progress_pct": 21,
                "swatches": _swatches_from_colors(colors),
                **({"preview": preview} if preview else {}),
            })

        elif name == "decompose_layers":
            masks = ctx.get("masks") or []
            colors = ctx.get("colors") or []
            detail = f"Separated into {len(masks)} interior cardstock layers"
            self._stage_details["decompose"] = detail
            preview = None
            try:
                data_url = render_stack_thumbnail(masks, colors, is_led=is_led)
                if data_url:
                    preview = {
                        "slot": "decomposed",
                        "label": "Separated Layer Planes",
                        "caption": f"{len(masks)} interior layers",
                        "data_url": data_url,
                    }
            except Exception:
                logger.debug("Decomposed stack preview failed.", exc_info=True)
            self._safe_emit({
                "type": "stage",
                "stage_id": "decompose",
                "status": "active",
                "rule": name,
                "message": detail,
                "detail": detail,
                "elapsed_ms": self._elapsed_ms(),
                "progress_pct": 46,
                "swatches": _swatches_from_colors(colors),
                **({"preview": preview} if preview else {}),
            })

        elif name in (
            "harden_stack",
            "carve_interior_relief",
            "weld_banner",
            "finish_diecut_halo",
            "weld_eyelet",
            "apply_frame",
            "apply_pinholes",
            "carve_filigree",
            "recolor_pack",
        ):
            masks = ctx.get("masks") or []
            colors = ctx.get("colors") or []
            action_labels = {
                "harden_stack": "peel hardened",
                "carve_interior_relief": "interior relief carved",
                "weld_banner": "banner welded",
                "finish_diecut_halo": "die-cut halo finished",
                "weld_eyelet": "eyelet welded",
                "apply_frame": f"{_format_label(sp.frame_shape)} frame added" if sp.frame_shape else "frame added",
                "apply_pinholes": "pinholes added",
                "carve_filigree": f"{_format_label(sp.filigree_style)} filigree carved",
                "recolor_pack": f"{_format_label(sp.pack_theme)} palette applied",
            }
            lbl = action_labels.get(name, name)
            if lbl not in self._shape_actions:
                self._shape_actions.append(lbl)
            summary = f"{len(masks)} layers • " + ", ".join(self._shape_actions)
            self._stage_details["shape"] = summary
            preview = None
            try:
                data_url = render_stack_thumbnail(masks, colors, is_led=is_led)
                if data_url:
                    preview = {
                        "slot": "shaped",
                        "label": "Shaped Cardstock Stack",
                        "caption": f"{len(masks)} layers • {lbl}",
                        "data_url": data_url,
                    }
            except Exception:
                logger.debug("Shaped stack preview failed.", exc_info=True)
            shape_done_pct = {
                "harden_stack": 54,
                "carve_interior_relief": 57,
                "weld_banner": 58,
                "apply_frame": 60,
                "apply_pinholes": 60,
                "finish_diecut_halo": 61,
                "carve_filigree": 63,
                "weld_eyelet": 64,
                "recolor_pack": 65,
            }.get(name, 60)
            self._safe_emit({
                "type": "stage",
                "stage_id": "shape",
                "status": "active",
                "rule": name,
                "message": summary,
                "detail": summary,
                "elapsed_ms": self._elapsed_ms(),
                "progress_pct": shape_done_pct,
                "swatches": _swatches_from_colors(colors),
                **({"preview": preview} if preview else {}),
            })

        elif name == "plan_foam":
            swatches = _swatches_from_plan(ctx.get("swatches") or [])
            if not in_repair:
                detail = f"Matched {len(swatches)} swatches & foam-tape placements"
                self._stage_details["compile"] = detail
                self._safe_emit({
                    "type": "stage",
                    "stage_id": "compile",
                    "status": "active",
                    "rule": name,
                    "message": detail,
                    "detail": detail,
                    "elapsed_ms": self._elapsed_ms(),
                    "progress_pct": 74,
                    "swatches": swatches,
                })

        elif name == "compile_svg":
            svg_path = ctx.get("svg_path")
            svg_kb = None
            if svg_path and Path(svg_path).is_file():
                svg_kb = round(Path(svg_path).stat().st_size / 1024.0, 1)
            n_layers = len(ctx.get("masks") or [])
            if not in_repair:
                detail = f"{svg_kb:.1f} KB SVG • {n_layers} cut layers" if svg_kb is not None else f"Compiled {n_layers} cut layers"
                self._stage_details["compile"] = detail
                self._safe_emit({
                    "type": "stage",
                    "stage_id": "compile",
                    "status": "active",
                    "rule": name,
                    "message": detail,
                    "detail": detail,
                    "elapsed_ms": self._elapsed_ms(),
                    "progress_pct": 79,
                })

        elif name == "certify_qa":
            qa = ctx.get("qa") or {}
            wasm = ctx.get("wasm") or {}
            score = qa.get("score", "—")
            overall = qa.get("overall", "")
            wasm_ok = bool(wasm.get("pass", False))
            detail = f"QA {score} {overall} • CriCanvas.wasm {'PASS' if wasm_ok else 'FAIL'}".strip()
            if in_repair:
                detail += f" ({self._repair_pass_label(ctx)})"
            self._stage_details["certify"] = detail
            self._safe_emit({
                "type": "stage",
                "stage_id": "certify",
                "status": "active" if overall == "PASS" else "retrying",
                "rule": name,
                "message": detail,
                "detail": detail,
                "elapsed_ms": self._elapsed_ms(),
                "progress_pct": 89 if overall == "PASS" else 85,
            })

        elif name in ("remediate_cut_time", "patch_fractures"):
            masks = ctx.get("masks") or []
            colors = ctx.get("colors") or []
            preview = None
            try:
                data_url = render_stack_thumbnail(masks, colors, is_led=is_led)
                if data_url:
                    preview = {
                        "slot": "shaped",
                        "label": "Repaired Cardstock Stack",
                        "caption": f"{len(masks)} layers • {self._repair_pass_label(ctx)}",
                        "data_url": data_url,
                    }
            except Exception:
                logger.debug("Repaired stack preview failed.", exc_info=True)
            if preview:
                self._safe_emit({
                    "type": "stage",
                    "stage_id": "certify",
                    "status": "retrying",
                    "rule": name,
                    "message": f"Updated geometry ({self._repair_pass_label(ctx)}), re-verifying…",
                    "elapsed_ms": self._elapsed_ms(),
                    "progress_pct": 86,
                    "preview": preview,
                })

        elif name == "render_previews":
            pdir = Path(ctx["project_dir"])
            bom = ctx.get("bom") or {}
            est_min = bom.get("total_est_min")
            est_cost = bom.get("total_material_cost_usd")
            parts = []
            if est_min is not None:
                parts.append(f"{float(est_min):.1f} min cut")
            if est_cost is not None:
                parts.append(f"${float(est_cost):.2f} materials")
            detail = "2.5D preview & blueprint rendered" + (f" ({' • '.join(parts)})" if parts else "")
            self._stage_details["render"] = detail
            preview = None
            try:
                data_url = encode_file_thumbnail(pdir / "preview_25d.png")
                if data_url:
                    preview = {
                        "slot": "preview_25d",
                        "label": "2.5D Cardstock Preview",
                        "caption": " • ".join(parts) if parts else "Shaded 2.5D render",
                        "data_url": data_url,
                    }
            except Exception:
                logger.debug("2.5D preview encoding failed.", exc_info=True)
            self._safe_emit({
                "type": "stage",
                "stage_id": "render",
                "status": "active",
                "rule": name,
                "message": detail,
                "detail": detail,
                "elapsed_ms": self._elapsed_ms(),
                "progress_pct": 96,
                **({"preview": preview} if preview else {}),
            })

        elif name == "package_zip":
            detail = self._stage_details.get("render") or "Certified Cricut bundle packaged"
            self._complete_stage("render", detail=detail)

    def emit_orchestration_event(
        self,
        phase: str,
        detail: str,
        round_idx: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
        preview_path: Optional[Path] = None,
    ) -> None:
        """Emit a structured live orchestration round/persona/advisor/preview progress event."""
        preview = None
        if preview_path is not None:
            try:
                data_url = encode_file_thumbnail(Path(preview_path))
                if data_url:
                    preview = {
                        "slot": "preview_25d",
                        "label": f"Orchestration Round {round_idx}",
                        "caption": detail[:80],
                        "data_url": data_url,
                    }
            except Exception:
                preview = None
        self._safe_emit({
            "type": "orchestration",
            "phase": str(phase),
            "round_idx": int(round_idx),
            "message": str(detail),
            "detail": str(detail),
            "elapsed_ms": self._elapsed_ms(),
            "progress_pct": self._monotonic_pct(min(98, 86 + int(round_idx) * 3)),
            "metadata": dict(metadata or {}),
            **({"preview": preview} if preview else {}),
        })
