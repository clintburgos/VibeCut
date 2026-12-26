"""FastAPI backend for Cardstock Studio matching server/api_contract.md."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import replace
import asyncio
import base64
import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StrictBool
from starlette.routing import Match, Mount, get_route_path

from contracts import (
    ALLOWED_ARTIFACT_FILES,
    CARDSTOCK_72_SWATCHES,
    CARDSTOCK_PACKS,
    CraftSpec,
    DEFAULT_ZONE_FOAM_MM,
    GeminiSourcePayload,
    GenerationCancelledError,
    MAX_CUSTOM_PALETTE_COLORS,
    MAX_HEIRLOOM_DEDICATION_LEN,
    MAX_LAYERS,
    MAX_PROMPT_LEN,
    MAX_UPLOAD_BYTES,
    MIN_LAYERS,
    PROJECT_ID_RE,
    ProjectNotFoundError,
    SIZE_PRESETS_MM,
    SampleNotFoundError,
    SevereQualityDefectError,
    UpstreamProviderError,
    VALID_ERGONOMIC_PRESETS,
    VALID_FILIGREE,
    VALID_FONT_STYLES,
    VALID_FRAMES,
    VALID_LETTERING_MODES,
    VALID_MODES,
    VALID_PACKS,
    VALID_PAPER_FINISHES,
    VALID_PERSONAL_INLAY_MOTIFS,
    VALID_RESUME_CHECKPOINTS,
    VALID_STYLE_PROFILES,
    VALID_TIME_BUDGETS_MIN,
    format_region_annotations_prompt,
    normalize_custom_palette,
    normalize_hex_color,
    normalize_palette_finishes,
    normalize_paper_finish,
    normalize_region_annotations,
    parse_limited_palette_and_finishes,
    pick_gemini_aspect_ratio,
    resolve_cricut_material_query,
    resolve_env_gemini_api_key,
    swatch_name_for_hex,
    validate_and_normalize_spec,
)
from engine import cricut_bridge
from engine.maker_suite import (
    apply_maker_spec_constraints,
    build_maker_suite_preview,
    materialize_project_maker_suite,
    parse_maker_suite_nl_patch,
)
from engine.editor import (
    apply_followup_edit,
    preflight_followup_edit,
    recolor_project_layers,
    reconvert_project,
    resume_project,
)
from engine.pipeline import (
    generate_project as run_generate_project,
    list_converters,
    list_samples,
    list_swatch_catalog,
    optimize_prompt as run_optimize_prompt,
    resolve_sample,
)
from engine.store import (
    cleanup_project_stages,
    cleanup_stale_stages,
    commit_staged_files,
    get_project_lock,
    json_safe,
    list_projects as store_list_projects,
    load_confined_adaptation_plan,
    load_confined_image_rgb,
    load_manifest as store_load_manifest,
    persist_project,
    resolve_project_artifact,
    validate_project_dir,
)
from qa.wasm_runner import run_wasm_single

logger = logging.getLogger("cardstock.server")

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
PROJECTS_DIR = ROOT / "projects"
CRICUT_STAGING_ROOT: Optional[Path] = None

_ARTIFACT_MEDIA_TYPES: Dict[str, str] = {
    ".png": "image/png",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".html": "text/html; charset=utf-8",
    ".zip": "application/zip",
    ".txt": "text/plain; charset=utf-8",
}

# Max raw request body allowed before Starlette's MultiPartParser spools upload bytes to disk
_MAX_REQUEST_BODY_BYTES = MAX_UPLOAD_BYTES + 256 * 1024
_MAX_UPLOAD_ERR_MSG = f"Upload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit."

_CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("CARDSTOCK_CORS_ORIGINS", "http://127.0.0.1:8765,http://localhost:8765").split(",")
    if origin.strip()
]


class MaxBodySizeMiddleware:
    """Enforce strict streaming request body limit BEFORE Starlette multipart file spooling."""

    def __init__(self, app: Any, max_bytes: int = _MAX_REQUEST_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = int(max_bytes)

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("method") not in ("POST", "PUT", "PATCH"):
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        cl_raw = headers.get(b"content-length")
        if cl_raw is not None:
            try:
                if int(cl_raw.decode("ascii")) > self.max_bytes:
                    resp = JSONResponse(status_code=400, content={"detail": _MAX_UPLOAD_ERR_MSG})
                    await resp(scope, receive, send)
                    return
            except ValueError:
                pass

        received = 0

        async def _bounded_receive() -> Dict[str, Any]:
            nonlocal received
            message = await receive()
            if message.get("type") == "http.request":
                body = message.get("body", b"")
                received += len(body)
                if received > self.max_bytes:
                    # Raise HTTPException directly so FastAPI's get_request_handler passes it through verbatim
                    raise HTTPException(status_code=400, detail=_MAX_UPLOAD_ERR_MSG)
            return message

        try:
            await self.app(scope, _bounded_receive, send)
        except HTTPException as exc:
            resp = JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
            await resp(scope, receive, send)


class NonApiMount(Mount):
    """StaticFiles mount that never matches /api or /api/* (including under non-empty ASGI root_path)."""

    def matches(self, scope: Dict[str, Any]) -> Any:
        path = get_route_path(scope)
        if path == "/api" or path.startswith("/api/"):
            return Match.NONE, {}
        return super().matches(scope)

    async def handle(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        async def _send_with_no_cache(message: Dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                headers = [
                    (k, v)
                    for k, v in message.get("headers", [])
                    if k.lower() != b"cache-control"
                ]
                headers.append((b"cache-control", b"no-cache"))
                message = {**message, "headers": headers}
            await send(message)

        await super().handle(scope, receive, _send_with_no_cache)


@asynccontextmanager
async def _lifespan(app_instance: FastAPI):
    """Manage compute pool lifecycle, projects directory init, and stale edit stage sweep off the event loop."""
    def _startup_init() -> None:
        PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
        cleanup_stale_stages(PROJECTS_DIR)

    # Dedicated compute pool isolates heavy generation/edit jobs so lightweight /api/health & read endpoints never stall
    executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="cs_compute")
    app_instance.state.compute_executor = executor
    try:
        await asyncio.to_thread(_startup_init)
        yield
    finally:
        app_instance.state.compute_executor = None
        await asyncio.to_thread(executor.shutdown, wait=True, cancel_futures=True)


app = FastAPI(title="VibeCut Atelier API", version="1.0.0", lifespan=_lifespan)
app.state.compute_executor = None


def _get_compute_executor() -> Optional[ThreadPoolExecutor]:
    """Return the active lifespan-scoped compute executor, or None to fall back safely outside ASGI lifespan."""
    executor = getattr(app.state, "compute_executor", None)
    if executor is None or getattr(executor, "_shutdown", False):
        return None
    return executor


app.add_middleware(MaxBodySizeMiddleware, max_bytes=_MAX_REQUEST_BODY_BYTES)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class OptimizePromptRequest(BaseModel):
    prompt: str
    mode: str = "shadowbox_framed"
    custom_text: Optional[str] = None
    custom_palette: Optional[List[str]] = None


class EditPromptRequest(BaseModel):
    edit_prompt: str
    swarm_personas: Any = 3
    medium_autonomy: bool = True
    max_orchestration_rounds: Any = 4
    api_key: Optional[str] = None


class ReconvertRequest(BaseModel):
    prompt: Optional[str] = None
    mode: str = "shadowbox_framed"
    size_preset: Optional[str] = "5x7"
    w_mm: Optional[float] = None
    h_mm: Optional[float] = None
    frame_shape: str = "arch"
    filigree_style: str = "none"
    pack_theme: str = "Custom_72_Swatch"
    max_layers: int = 10
    custom_text: Optional[str] = None
    converter_id: str = "v8_peel_hardened"
    adaptation_latitude: Optional[str] = None
    allow_multipiece_applique: Optional[bool] = None
    use_semantic_adaptation: Optional[bool] = None
    custom_palette: Optional[Any] = None
    palette_locked: Optional[bool] = None
    palette_finishes: Optional[Dict[str, str]] = None
    style_profile: Optional[str] = None
    zone_foam_mm: Optional[float] = None
    font_style: Optional[str] = None
    lettering_mode: Optional[str] = None
    ergonomic_preset: Optional[str] = None
    time_budget_min: Optional[int] = None
    heirloom_dedication: Optional[str] = None
    heirloom_keepsake_pocket: Optional[bool] = None
    personal_inlay_motif: Optional[str] = None
    adaptation_notes: Optional[str] = None
    swarm_personas: Any = 3
    medium_autonomy: bool = True
    enable_pen_accents: Optional[bool] = None
    max_orchestration_rounds: Any = 4
    api_key: Optional[str] = None


class ResumeProjectRequest(BaseModel):
    resume_from: str
    iterative_notes: str = ""
    instruction: Optional[str] = None
    spec_updates: Optional[Dict[str, Any]] = None
    layer_color_overrides: Optional[Dict[str, Optional[str]]] = None
    clear_layer_color_overrides: bool = False
    api_key: Optional[str] = None
    adaptation_latitude: Optional[str] = None
    allow_multipiece_applique: Optional[bool] = None
    use_semantic_adaptation: Optional[bool] = None
    custom_palette: Optional[Any] = None
    palette_locked: Optional[bool] = None
    palette_finishes: Optional[Dict[str, str]] = None
    style_profile: Optional[str] = None
    zone_foam_mm: Optional[float] = None
    font_style: Optional[str] = None
    lettering_mode: Optional[str] = None
    ergonomic_preset: Optional[str] = None
    time_budget_min: Optional[int] = None
    heirloom_dedication: Optional[str] = None
    heirloom_keepsake_pocket: Optional[bool] = None
    personal_inlay_motif: Optional[str] = None
    converter_id: Optional[str] = None
    pack_theme: Optional[str] = None
    frame_shape: Optional[str] = None
    filigree_style: Optional[str] = None
    max_layers: Optional[int] = None
    custom_text: Optional[str] = None
    w_mm: Optional[float] = None
    h_mm: Optional[float] = None
    mode: Optional[str] = None
    swarm_personas: Optional[Any] = None
    medium_autonomy: Optional[bool] = None
    enable_pen_accents: Optional[bool] = None
    max_orchestration_rounds: Optional[Any] = None


class RecolorLayersRequest(BaseModel):
    layer_color_overrides: Dict[str, Optional[str]] = {}
    clear_all: bool = False


class LaunchBridgeRequest(BaseModel):
    relaunch_if_running: bool = False
    wait_timeout_s: float = 30.0
    port: int = cricut_bridge.DEFAULT_CDP_PORT


class ExportLocalRequest(BaseModel):
    reveal: bool = True
    copy_svg_path_to_clipboard: bool = False
    focus_design_space: bool = False


class CricutSendRequest(BaseModel):
    auto_make: bool = True
    material_query: Optional[str] = None
    reset_canvas: bool = True
    normalize_joy_pens: bool = True
    force: bool = False
    port: int = cricut_bridge.DEFAULT_CDP_PORT


class SelectMaterialRequest(BaseModel):
    material: Optional[str] = None
    material_query: Optional[str] = None
    port: int = cricut_bridge.DEFAULT_CDP_PORT


class VerifyLayersRequest(BaseModel):
    project_id: Optional[str] = None
    expected_layers: Optional[int] = None
    expected_pen: Optional[int] = None
    expected_mats: Optional[int] = None
    expected_w_mm: Optional[float] = None
    expected_h_mm: Optional[float] = None
    expected_layer_names: Optional[List[str]] = None
    port: int = cricut_bridge.DEFAULT_CDP_PORT


class MatActionRequest(BaseModel):
    action: str
    port: int = cricut_bridge.DEFAULT_CDP_PORT
    confirmed_by_user: StrictBool = False
    mat_readiness_confirmed: StrictBool = False
    readiness_checklist: Optional[Dict[str, StrictBool]] = None
    project_id: Optional[str] = None


_RESUME_TOP_LEVEL_SPEC_FIELDS: Tuple[str, ...] = (
    "adaptation_latitude",
    "allow_multipiece_applique",
    "use_semantic_adaptation",
    "custom_palette",
    "palette_locked",
    "palette_finishes",
    "style_profile",
    "zone_foam_mm",
    "font_style",
    "lettering_mode",
    "ergonomic_preset",
    "time_budget_min",
    "heirloom_dedication",
    "heirloom_keepsake_pocket",
    "personal_inlay_motif",
    "converter_id",
    "pack_theme",
    "frame_shape",
    "filigree_style",
    "max_layers",
    "custom_text",
    "w_mm",
    "h_mm",
    "mode",
    "swarm_personas",
    "medium_autonomy",
    "enable_pen_accents",
    "max_orchestration_rounds",
)


def _validate_orchestration_params(swarm_personas: Any, max_orchestration_rounds: Any) -> Tuple[int, int]:
    """Validate 1..4 orchestration bounds upfront so SSE endpoints return HTTP 400 before streaming."""
    if isinstance(swarm_personas, bool) or not isinstance(swarm_personas, int) or not (1 <= swarm_personas <= 4):
        raise HTTPException(status_code=400, detail="swarm_personas must be between 1 and 4.")
    if (
        isinstance(max_orchestration_rounds, bool)
        or not isinstance(max_orchestration_rounds, int)
        or not (1 <= max_orchestration_rounds <= 4)
    ):
        raise HTTPException(status_code=400, detail="max_orchestration_rounds must be between 1 and 4.")
    return int(swarm_personas), int(max_orchestration_rounds)


def _parse_custom_palette_input(raw: Any) -> Optional[List[str]]:
    """Parse optional custom_palette (JSON array string, comma-separated hex string, or list) cleanly."""
    if raw is None:
        return None
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        if s.startswith("["):
            try:
                parsed = json.loads(s)
            except ValueError as exc:
                raise ValueError(f"Invalid custom_palette JSON: {exc}") from None
            if not isinstance(parsed, list):
                raise ValueError("custom_palette JSON must be a list of '#RRGGBB' hex strings.")
            return normalize_custom_palette(parsed)
        return normalize_custom_palette(s)
    return normalize_custom_palette(raw)


def _validate_layer_override_updates(updates: Optional[Dict[Any, Any]]) -> Optional[Dict[int, Optional[str]]]:
    """Validate 0-based layer override updates (allowing None/'' to clear an individual override)."""
    if updates is None:
        return None
    if not isinstance(updates, dict):
        raise ValueError("layer_color_overrides must be a mapping of 0-based layer_idx -> '#RRGGBB' or null.")
    out: Dict[int, Optional[str]] = {}
    for k, v in updates.items():
        if isinstance(k, bool):
            raise ValueError(f"Invalid layer index in layer_color_overrides: {k!r}")
        if isinstance(k, int):
            idx = k
        elif isinstance(k, str) and k.strip().isdigit():
            idx = int(k.strip())
        else:
            raise ValueError(f"Invalid 0-based layer index in layer_color_overrides: {k!r}")
        if not (0 <= idx < MAX_LAYERS):
            raise ValueError(f"Layer index {idx} out of range (0..{MAX_LAYERS - 1}).")
        if v is None or (isinstance(v, str) and not v.strip()):
            out[idx] = None
        else:
            out[idx] = normalize_hex_color(v)
    return out


def _format_bridge_status(st: Dict[str, Any]) -> Dict[str, Any]:
    """Enrich cricut_bridge status with normalized bridge_ready, design_space_running, and active_machine keys."""
    out = dict(st or {})
    out.setdefault("bridge_ready", bool(out.get("cdp_active") and out.get("canvas_target_found")))
    out.setdefault("design_space_running", bool(out.get("app_running")))
    out.setdefault("active_machine", out.get("selected_machine"))
    return out


def _map_cricut_error(exc: Exception) -> HTTPException:
    if isinstance(exc, cricut_bridge.CricutConfirmationRequiredError):
        return HTTPException(
            status_code=403,
            detail=str(exc) or "Explicit human mat-readiness confirmation required.",
        )
    if isinstance(exc, cricut_bridge.CricutSafetyBlockError):
        return HTTPException(
            status_code=409,
            detail=str(exc) or "Design Space safety check blocked physical Go.",
        )
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, (ProjectNotFoundError, FileNotFoundError)):
        return HTTPException(status_code=404, detail=str(exc) or "Project or SVG artifact not found.")
    if isinstance(exc, cricut_bridge.CricutBridgeError):
        return HTTPException(status_code=503, detail=str(exc))
    logger.exception("Internal Cricut bridge failure")
    return HTTPException(status_code=500, detail="Cricut bridge operation failed.")


def _derive_project_cricut_materials(manifest: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]]]:
    """Derive recommended Joy Xtra cardstock material and per-mat material mappings from project spec & swatches."""
    spec = manifest.get("spec") if isinstance(manifest.get("spec"), dict) else {}
    raw_finishes = spec.get("palette_finishes") if isinstance(spec.get("palette_finishes"), dict) else {}
    norm_finishes: Dict[str, str] = {}
    for hx, fin in raw_finishes.items():
        try:
            norm_finishes[normalize_hex_color(hx)] = normalize_paper_finish(str(fin))
        except ValueError:
            continue

    swatches = manifest.get("swatches") if isinstance(manifest.get("swatches"), list) else []
    per_mat: List[Dict[str, Any]] = []
    finish_counts: Dict[str, int] = {}

    for idx, sw in enumerate(swatches):
        if not isinstance(sw, dict):
            continue
        raw_hx = sw.get("swatch_hex") or sw.get("hex") or ""
        try:
            hx = normalize_hex_color(raw_hx) if raw_hx else ""
        except ValueError:
            hx = str(raw_hx or "").strip().upper()
        raw_fin = sw.get("finish") or norm_finishes.get(hx) or "matte"
        try:
            fin = normalize_paper_finish(str(raw_fin))
        except ValueError:
            fin = "matte"
        mat_label = resolve_cricut_material_query(finish=fin)
        finish_counts[fin] = finish_counts.get(fin, 0) + 1
        per_mat.append({
            "layer_idx": int(sw.get("layer_idx", idx)),
            "swatch_name": str(sw.get("swatch_name") or (swatch_name_for_hex(hx) if hx else "") or hx or f"Layer {idx}"),
            "swatch_hex": hx,
            "finish": fin,
            "material": mat_label,
        })

    if not per_mat and norm_finishes:
        for idx, (hx, fin) in enumerate(norm_finishes.items()):
            mat_label = resolve_cricut_material_query(finish=fin)
            finish_counts[fin] = finish_counts.get(fin, 0) + 1
            per_mat.append({
                "layer_idx": idx,
                "swatch_name": swatch_name_for_hex(hx) or hx,
                "swatch_hex": hx,
                "finish": fin,
                "material": mat_label,
            })

    if finish_counts:
        dominant_finish = max(finish_counts.items(), key=lambda kv: kv[1])[0]
    elif norm_finishes:
        dominant_finish = next(iter(norm_finishes.values()))
    else:
        dominant_finish = "matte"

    recommended = resolve_cricut_material_query(finish=dominant_finish)
    return recommended, per_mat


async def _read_bounded_upload(file: UploadFile, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    chunks: List[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(status_code=400, detail=f"Upload exceeds {max_bytes // (1024 * 1024)} MB limit.")
        chunks.append(chunk)
    return b"".join(chunks)


def _normalize_severe_defect(raw: Any) -> Optional[Dict[str, Any]]:
    """Normalize a SevereDefect dataclass, dict, or string into a clean JSON-serializable dict."""
    if hasattr(raw, "to_dict"):
        raw = raw.to_dict()
    if isinstance(raw, dict):
        msg = str(raw.get("message") or raw.get("detail") or raw.get("code") or "").strip()
        if not msg:
            return None
        out: Dict[str, Any] = {
            "code": str(raw.get("code") or "SEVERE_DEFECT").strip() or "SEVERE_DEFECT",
            "category": str(raw.get("category") or "hero_object").strip() or "hero_object",
            "target": str(raw.get("target") or "craft").strip() or "craft",
            "message": msg,
            "severity": str(raw.get("severity") or "SEVERE").strip().upper() or "SEVERE",
        }
        if raw.get("layer_idx") is not None:
            try:
                out["layer_idx"] = int(raw["layer_idx"])
            except (TypeError, ValueError):
                pass
        if raw.get("measured") is not None:
            try:
                out["measured"] = round(float(raw["measured"]), 4)
            except (TypeError, ValueError):
                pass
        if raw.get("threshold") is not None:
            try:
                out["threshold"] = round(float(raw["threshold"]), 4)
            except (TypeError, ValueError):
                pass
        return out
    if isinstance(raw, str) and raw.strip():
        return {
            "code": "SEVERE_DEFECT",
            "category": "hero_object",
            "target": "craft",
            "message": raw.strip(),
            "severity": "SEVERE",
        }
    return None


def _resolve_existing_project_dir_safe(project_id: Optional[str]) -> Optional[Path]:
    """Return confined PROJECTS_DIR/<project_id> when it exists cleanly on disk, else None."""
    if not isinstance(project_id, str) or not PROJECT_ID_RE.fullmatch(project_id):
        return None
    try:
        return validate_project_dir(PROJECTS_DIR, project_id)
    except Exception:
        return None


def _load_confined_perceptual_audit(pdir: Optional[Path]) -> Optional[Dict[str, Any]]:
    """Load confined perceptual_audit.json from a project directory if present."""
    if pdir is None or not _has_confined_regular_file(pdir, "perceptual_audit.json"):
        return None
    try:
        data = json.loads((pdir / "perceptual_audit.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _extract_severe_defects(manifest: Dict[str, Any], pdir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Extract normalized severe defects from manifest, perceptual_audit.json, or legacy fatal perceptual flags."""
    if not isinstance(manifest, dict):
        return []

    explicit_raw = manifest.get("severe_defects")
    if isinstance(explicit_raw, list) and explicit_raw:
        norm = [d for d in (_normalize_severe_defect(x) for x in explicit_raw) if d is not None]
        if norm:
            return norm

    pa = manifest.get("perceptual_audit") if isinstance(manifest.get("perceptual_audit"), dict) else None
    disk_pa: Optional[Dict[str, Any]] = None
    if pa is None or not pa.get("severe_defects"):
        disk_pa = _load_confined_perceptual_audit(pdir)
    if pa is None:
        pa = disk_pa

    for candidate in (pa, disk_pa):
        if isinstance(candidate, dict) and isinstance(candidate.get("severe_defects"), list) and candidate["severe_defects"]:
            norm = [d for d in (_normalize_severe_defect(x) for x in candidate["severe_defects"]) if d is not None]
            if norm:
                return norm

    if not isinstance(pa, dict):
        return []

    derived: List[Dict[str, Any]] = []
    metrics = pa.get("metrics") if isinstance(pa.get("metrics"), dict) else {}

    aes = metrics.get("aesthetic_judge") if isinstance(metrics.get("aesthetic_judge"), dict) else {}
    aes_mode = str(aes.get("mode") or "").strip().lower()
    if aes.get("fatal_aesthetic_flaw") is True and aes_mode not in ("offline_skipped", "vlm_unavailable", "missing_preview"):
        derived.append(
            _normalize_severe_defect(
                {
                    "code": "FATAL_AESTHETIC_FLAW",
                    "category": "vlm_recognition",
                    "target": "overall_craft",
                    "message": str(
                        aes.get("verdict_summary")
                        or "Aesthetic judge flagged a fatal aesthetic flaw blocking cut readiness."
                    ),
                    "measured": aes.get("aesthetic_score"),
                }
            )
            or {}
        )

    be = metrics.get("blind_eye") if isinstance(metrics.get("blind_eye"), dict) else {}
    be_mode = str(be.get("mode") or "").strip().lower()
    if be_mode not in ("offline_skipped", "vlm_unavailable", "missing_preview"):
        defect_notes = [str(n).strip() for n in (be.get("defect_notes") or []) if str(n).strip()]
        if be.get("has_shredded_or_floating_subject") is True:
            derived.append(
                _normalize_severe_defect(
                    {
                        "code": "BLIND_EYE_SHREDDED_HERO",
                        "category": "vlm_recognition",
                        "target": "hero_subject",
                        "message": defect_notes[0]
                        if defect_notes
                        else "Blind-Eye VLM flagged a shredded, fragmented, or floating subject silhouette.",
                        "measured": be.get("visual_craft_score"),
                    }
                )
                or {}
            )
        if be.get("has_recessed_hole_subject") is True:
            derived.append(
                _normalize_severe_defect(
                    {
                        "code": "BLIND_EYE_RECESSED_HOLE",
                        "category": "vlm_recognition",
                        "target": "hero_subject",
                        "message": "Blind-Eye VLM flagged a primary subject rendered as a recessed background hole.",
                        "measured": be.get("visual_craft_score"),
                    }
                )
                or {}
            )
        if be.get("primary_subject_recognized") is False:
            derived.append(
                _normalize_severe_defect(
                    {
                        "code": "BLIND_EYE_UNRECOGNIZED_SUBJECT",
                        "category": "vlm_recognition",
                        "target": "primary_subject",
                        "message": "Blind-Eye VLM could not recognize the primary subject in the rendered craft.",
                        "measured": be.get("visual_craft_score"),
                    }
                )
                or {}
            )

    fh = metrics.get("focal_heroes") if isinstance(metrics.get("focal_heroes"), dict) else {}
    heroes = fh.get("heroes") if isinstance(fh.get("heroes"), list) else []
    if derived or pa.get("overall") == "FAIL":
        for hero in heroes:
            if not isinstance(hero, dict) or hero.get("passed") is not False:
                continue
            name = str(hero.get("name") or "hero_subject").strip()
            solid = float(hero.get("solid_foreground_coverage", 1.0) or 0.0)
            hole = float(hero.get("recessed_hole_fraction", 0.0) or 0.0)
            frags = int(hero.get("fragment_count", 1) or 1)
            if hole >= 0.30:
                derived.append(
                    _normalize_severe_defect(
                        {
                            "code": "HERO_RECESSED_HOLE",
                            "category": "hero_object",
                            "target": name,
                            "message": (
                                f"Hero '{name}' collapsed with {hole * 100:.0f}% recessed background hole "
                                f"(solid={solid * 100:.0f}%, fragments={frags})."
                            ),
                            "measured": hole,
                            "threshold": 0.30,
                        }
                    )
                    or {}
                )
            elif solid < 0.55 and frags >= 4:
                derived.append(
                    _normalize_severe_defect(
                        {
                            "code": "HERO_SHREDDED_SILHOUETTE",
                            "category": "hero_object",
                            "target": name,
                            "message": (
                                f"Hero '{name}' shredded into {frags} disconnected pieces "
                                f"(solid foreground coverage {solid * 100:.0f}%)."
                            ),
                            "measured": solid,
                            "threshold": 0.55,
                        }
                    )
                    or {}
                )

    return [d for d in derived if d]


def _compute_ready_to_cut(
    stage: str,
    manifest: Dict[str, Any],
    severe_defects: List[Dict[str, Any]],
    vm_passed: Optional[bool],
) -> bool:
    """Single source of truth for Cut-Ready certification across readiness and project payloads."""
    return bool(
        stage == "built"
        and manifest.get("qa_overall") == "PASS"
        and manifest.get("wasm_pass")
        and not severe_defects
        and (vm_passed is not False)
    )


def _sanitize_qa_payload(obj: Any) -> Any:
    """Summarize giant >=2D raster arrays (e.g. composite_neck_mask) and convert NumPy values safely."""
    if hasattr(obj, "ndim") and hasattr(obj, "size") and hasattr(obj, "shape"):
        if int(getattr(obj, "ndim", 0)) >= 2 and int(getattr(obj, "size", 0)) > 1024:
            return {"omitted_mask_shape": [int(x) for x in obj.shape]}
    if isinstance(obj, dict):
        return {str(k): _sanitize_qa_payload(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_qa_payload(v) for v in obj]
    return obj


def _build_severe_defect_payload(
    project_id: Optional[str],
    exc: SevereQualityDefectError,
    *,
    stage: str = "built",
) -> Dict[str, Any]:
    """Build a structured non-500 JSON payload combining failed bundle metadata and severe_defects."""
    exc_defects = [d for d in (_normalize_severe_defect(x) for x in (exc.severe_defects or [])) if d is not None]
    bundle_dict: Optional[Dict[str, Any]] = None
    if project_id:
        pdir = _resolve_existing_project_dir_safe(project_id)
        if pdir is not None:
            try:
                raw_man = store_load_manifest(PROJECTS_DIR, project_id)
                bundle_dict = _attach_http_file_urls(raw_man, expected_project_id=project_id, pdir=pdir)
            except Exception:
                bundle_dict = None
    merged_defects = list(exc_defects)
    if bundle_dict is not None:
        existing_keys = {(d.get("code"), d.get("target"), d.get("message")) for d in merged_defects}
        for d in bundle_dict.get("severe_defects") or []:
            key = (d.get("code"), d.get("target"), d.get("message"))
            if key not in existing_keys:
                merged_defects.append(d)
                existing_keys.add(key)
        bundle_dict["severe_defects"] = merged_defects
        bundle_dict["severe_defect_count"] = len(merged_defects)
        bundle_dict["ready_to_cut"] = False
    if not merged_defects:
        merged_defects = [
            {
                "code": "SEVERE_QUALITY_DEFECT",
                "category": "hero_object",
                "target": "craft",
                "message": str(exc) or "Severe quality defect detected.",
                "severity": "SEVERE",
            }
        ]
    qa_clean = _sanitize_qa_payload(dict(exc.qa)) if isinstance(exc.qa, dict) else {}
    return json_safe({
        "detail": str(exc) or "Severe quality defect detected — craft blocked from cut.",
        "error_code": "SEVERE_QUALITY_DEFECT",
        "project_id": project_id,
        "stage": stage,
        "ready_to_cut": False,
        "severe_defects": merged_defects,
        "severe_defect_count": len(merged_defects),
        "qa": qa_clean,
        "bundle": bundle_dict,
        "project": bundle_dict,
    })


def _attach_http_file_urls(
    manifest: Dict[str, Any],
    expected_project_id: Optional[str] = None,
    *,
    pdir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Attach strictly allowlisted HTTP artifact URLs and readiness/severe-defect fields to a project manifest."""
    if not isinstance(manifest, dict):
        raise RuntimeError("Project manifest must be a JSON object.")
    raw_files = manifest.get("files", {})
    if not isinstance(raw_files, dict):
        raise RuntimeError("Project manifest files field must be a JSON object.")
    pid = manifest.get("project_id")
    if not isinstance(pid, str) or not PROJECT_ID_RE.fullmatch(pid):
        raise RuntimeError("Project manifest has invalid project_id.")
    if expected_project_id is not None and pid != expected_project_id:
        raise RuntimeError("Project manifest project_id does not match requested project.")
    base = f"/api/projects/{pid}/files"
    safe_files: Dict[str, str] = {}
    for k, v in raw_files.items():
        if not isinstance(v, str):
            raise RuntimeError("Project manifest files entries must be strings.")
        if v in ALLOWED_ARTIFACT_FILES:
            safe_files[str(k)] = f"{base}/{v}"
        elif v.startswith(f"{base}/") and v[len(base) + 1:] in ALLOWED_ARTIFACT_FILES:
            safe_files[str(k)] = v
        else:
            raise RuntimeError(f"Project manifest contains disallowed artifact reference: {k!r}")
    out = dict(manifest)
    out["files"] = safe_files
    eff_pdir = pdir if pdir is not None else _resolve_existing_project_dir_safe(pid)
    stage = _infer_project_stage(out, eff_pdir)
    severe_defects = _extract_severe_defects(out, eff_pdir)
    vm_dict = out.get("virtual_cricut_vm") if isinstance(out.get("virtual_cricut_vm"), dict) else None
    vm_passed = vm_dict.get("passed") if vm_dict is not None else None
    out["severe_defects"] = severe_defects
    out["severe_defect_count"] = len(severe_defects)
    out["ready_to_cut"] = _compute_ready_to_cut(stage, out, severe_defects, vm_passed)
    return out


def _sample_catalog_with_urls() -> List[Dict[str, Any]]:
    return [
        {**entry, "thumb_url": f"/api/samples/{entry['filename']}"}
        for entry in list_samples()
    ]


_VIBECUT_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 36">'
    '<path d="M2 2H29L34 7V34H2V2Z" fill="#0B0C0E" stroke="#F4F1EA" stroke-width="2"/>'
    '<path d="M6 30V15C6 10.6 9.6 7 14 7H23V30H6Z" fill="#16C784"/>'
    '<path d="M11 30V17C11 13.7 13.7 11 17 11H26V30H11Z" fill="#F4F1EA"/>'
    '<path d="M22 4L32 14L20 26H15V21L22 4Z" fill="#FF4D1C"/>'
    '<circle cx="7.5" cy="7.5" r="1.4" fill="#FFB830"/>'
    "</svg>"
)


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> Response:
    return Response(content=_VIBECUT_FAVICON_SVG, media_type="image/svg+xml")


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "has_gemini_key": bool(resolve_env_gemini_api_key()),
        "converters": list_converters(),
    }


@app.get("/api/swatches")
async def get_swatches() -> Dict[str, Any]:
    return await asyncio.to_thread(list_swatch_catalog)


@app.get("/api/cricut/status")
async def get_cricut_status(port: int = Query(cricut_bridge.DEFAULT_CDP_PORT)) -> Dict[str, Any]:
    try:
        st = await asyncio.to_thread(cricut_bridge.get_bridge_status, port=port)
        return _format_bridge_status(st)
    except Exception as exc:
        raise _map_cricut_error(exc) from None


@app.post("/api/cricut/launch-bridge")
async def launch_cricut_bridge(req: Optional[LaunchBridgeRequest] = None) -> Dict[str, Any]:
    cfg = req or LaunchBridgeRequest()
    try:
        res = await asyncio.to_thread(
            cricut_bridge.launch_bridge_mode,
            port=cfg.port,
            relaunch_if_running=cfg.relaunch_if_running,
            wait_timeout_s=cfg.wait_timeout_s,
        )
        out = dict(res or {})
        if isinstance(out.get("status"), dict):
            out["status"] = _format_bridge_status(out["status"])
        return out
    except Exception as exc:
        raise _map_cricut_error(exc) from None


@app.post("/api/projects/{project_id}/export-local")
async def export_project_local_endpoint(
    project_id: str,
    req: Optional[ExportLocalRequest] = None,
) -> Dict[str, Any]:
    cfg = req or ExportLocalRequest()
    try:
        pdir = await asyncio.to_thread(validate_project_dir, PROJECTS_DIR, project_id)
        await asyncio.to_thread(resolve_project_artifact, PROJECTS_DIR, project_id, "cricut_joy_xtra.svg")
        return await asyncio.to_thread(
            cricut_bridge.export_project_local,
            project_dir=pdir,
            project_slug=project_id,
            dest_root=CRICUT_STAGING_ROOT,
            copy_svg_path_to_clipboard=cfg.copy_svg_path_to_clipboard,
            reveal_in_finder=cfg.reveal,
            focus_design_space=cfg.focus_design_space,
        )
    except Exception as exc:
        raise _map_cricut_error(exc) from None


@app.post("/api/projects/{project_id}/cricut/send")
async def send_project_to_cricut(
    project_id: str,
    req: Optional[CricutSendRequest] = None,
) -> Any:
    cfg = req or CricutSendRequest()
    try:
        pdir = await asyncio.to_thread(validate_project_dir, PROJECTS_DIR, project_id)
        manifest = await asyncio.to_thread(store_load_manifest, PROJECTS_DIR, project_id)
        severe_defects = await asyncio.to_thread(_extract_severe_defects, manifest, pdir)
        if severe_defects and not cfg.force:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": (
                        f"Blocked from sending to Cricut Design Space: {len(severe_defects)} severe "
                        f"defect{'s' if len(severe_defects) != 1 else ''} detected. Fix defects before cutting "
                        "or pass force=true to override."
                    ),
                    "project_id": project_id,
                    "ready_to_cut": False,
                    "severe_defects": severe_defects,
                    "severe_defect_count": len(severe_defects),
                },
            )
        svg_path = await asyncio.to_thread(resolve_project_artifact, PROJECTS_DIR, project_id, "cricut_joy_xtra.svg")
        recommended_material, per_mat_materials = _derive_project_cricut_materials(manifest)
        raw_mq = str(cfg.material_query or "").strip()
        if not raw_mq or raw_mq == "Medium Cardstock":
            effective_material_query = recommended_material
        else:
            effective_material_query = resolve_cricut_material_query(material_query=raw_mq)
        # SAFETY: send_svg_to_design_space NEVER clicks virtual Go.
        res = await asyncio.to_thread(
            cricut_bridge.send_svg_to_design_space,
            svg_path=svg_path,
            auto_make=cfg.auto_make,
            material_query=effective_material_query,
            port=cfg.port,
            reset_canvas=cfg.reset_canvas,
            normalize_joy_pens=cfg.normalize_joy_pens,
        )
        out = dict(res or {})
        out.setdefault("material_query", effective_material_query)
        out["recommended_material"] = recommended_material
        out["per_mat_materials"] = per_mat_materials
        out.setdefault("layer_verification", out.get("layer_verification"))
        return out
    except Exception as exc:
        raise _map_cricut_error(exc) from None


@app.get("/api/cricut/cut-state")
async def get_cricut_cut_state(port: int = Query(cricut_bridge.DEFAULT_CDP_PORT)) -> Dict[str, Any]:
    try:
        return await asyncio.to_thread(cricut_bridge.get_cut_state, port=port)
    except Exception as exc:
        raise _map_cricut_error(exc) from None


@app.post("/api/cricut/select-material")
async def select_cricut_material(req: SelectMaterialRequest) -> Dict[str, Any]:
    mat = (req.material if req.material is not None else req.material_query) or ""
    mat_clean = mat.strip()
    if not mat_clean or len(mat_clean) > 120:
        raise HTTPException(status_code=400, detail="Provide a non-empty material name (<= 120 characters).")
    try:
        # SAFETY: select_material_and_continue NEVER clicks virtual Go.
        return await asyncio.to_thread(
            cricut_bridge.select_material_and_continue,
            material_query=mat_clean,
            port=req.port,
        )
    except Exception as exc:
        raise _map_cricut_error(exc) from None


@app.post("/api/cricut/verify-layers")
async def verify_cricut_layers(req: Optional[VerifyLayersRequest] = None) -> Dict[str, Any]:
    cfg = req or VerifyLayersRequest()
    try:
        svg_path: Optional[Path] = None
        exp_layers = cfg.expected_layers
        exp_pen = cfg.expected_pen
        exp_mats = cfg.expected_mats
        exp_w = cfg.expected_w_mm
        exp_h = cfg.expected_h_mm
        exp_names = cfg.expected_layer_names
        if cfg.project_id:
            await asyncio.to_thread(validate_project_dir, PROJECTS_DIR, cfg.project_id)
            manifest = await asyncio.to_thread(store_load_manifest, PROJECTS_DIR, cfg.project_id)
            try:
                svg_path = await asyncio.to_thread(
                    resolve_project_artifact, PROJECTS_DIR, cfg.project_id, "cricut_joy_xtra.svg"
                )
            except FileNotFoundError:
                svg_path = None
            if svg_path is None:
                if exp_layers is None and manifest.get("layers") is not None:
                    exp_layers = int(manifest.get("layers"))
                if exp_pen is None and manifest.get("pen_layers") is not None:
                    exp_pen = int(manifest.get("pen_layers"))
                if exp_w is None and manifest.get("compiled_w_mm") is not None:
                    exp_w = float(manifest.get("compiled_w_mm"))
                if exp_h is None and manifest.get("compiled_h_mm") is not None:
                    exp_h = float(manifest.get("compiled_h_mm"))
            if exp_mats is None and manifest.get("mats") is not None and int(manifest.get("mats") or 0) > 0:
                exp_mats = int(manifest.get("mats"))
        return await asyncio.to_thread(
            cricut_bridge.verify_design_space_layers,
            svg_path=svg_path,
            expected_layers=exp_layers,
            expected_pen=exp_pen,
            expected_mats=exp_mats,
            expected_w_mm=exp_w,
            expected_h_mm=exp_h,
            expected_layer_names=exp_names,
            port=cfg.port,
        )
    except Exception as exc:
        raise _map_cricut_error(exc) from None


@app.post("/api/cricut/mat-action")
async def trigger_cricut_mat_action(req: MatActionRequest) -> Any:
    act = (req.action or "").strip().lower()
    if act not in cricut_bridge.ALLOWED_MAT_ACTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid action {req.action!r}; expected one of {sorted(cricut_bridge.ALLOWED_MAT_ACTIONS)}.",
        )
    if act == "go":
        if req.confirmed_by_user is not True or req.mat_readiness_confirmed is not True:
            raise HTTPException(
                status_code=403,
                detail="Physical Go requires explicit human mat-readiness confirmation (confirmed_by_user=True and mat_readiness_confirmed=True).",
            )
        if req.readiness_checklist is not None:
            if not isinstance(req.readiness_checklist, dict):
                raise HTTPException(
                    status_code=403,
                    detail="readiness_checklist must be a mapping of mat_loaded, tool_clamped, and area_clear booleans.",
                )
            missing_flags = [
                k for k in cricut_bridge.REQUIRED_READINESS_CHECKLIST_KEYS
                if req.readiness_checklist.get(k) is not True
            ]
            if missing_flags:
                raise HTTPException(
                    status_code=403,
                    detail=f"Physical Go blocked: readiness_checklist requires {', '.join(missing_flags)} to be True.",
                )
        if req.project_id:
            try:
                pdir = await asyncio.to_thread(validate_project_dir, PROJECTS_DIR, req.project_id)
                manifest = await asyncio.to_thread(store_load_manifest, PROJECTS_DIR, req.project_id)
            except Exception as exc:
                raise _map_cricut_error(exc) from None
            severe_defects = await asyncio.to_thread(_extract_severe_defects, manifest, pdir)
            if severe_defects:
                return JSONResponse(
                    status_code=409,
                    content={
                        "detail": (
                            f"Physical Go blocked: project '{req.project_id}' has {len(severe_defects)} severe "
                            f"defect{'s' if len(severe_defects) != 1 else ''}."
                        ),
                        "project_id": req.project_id,
                        "ready_to_cut": False,
                        "severe_defects": severe_defects,
                        "severe_defect_count": len(severe_defects),
                    },
                )
        try:
            return await asyncio.to_thread(
                cricut_bridge.trigger_mat_action,
                act,
                port=req.port,
                confirmed_by_user=req.confirmed_by_user,
                mat_readiness_confirmed=req.mat_readiness_confirmed,
                readiness_checklist=req.readiness_checklist,
            )
        except Exception as exc:
            raise _map_cricut_error(exc) from None
    try:
        return await asyncio.to_thread(cricut_bridge.trigger_mat_action, act, port=req.port)
    except Exception as exc:
        raise _map_cricut_error(exc) from None


@app.get("/api/samples")
async def get_samples() -> Dict[str, Any]:
    return {"samples": _sample_catalog_with_urls()}


@app.get("/api/samples/{filename}")
async def get_sample_file(filename: str) -> FileResponse:
    try:
        fpath = await asyncio.to_thread(resolve_sample, filename, True)
    except SampleNotFoundError:
        raise HTTPException(status_code=404, detail="Sample image not found") from None
    return FileResponse(fpath)


@app.post("/api/optimize-prompt")
async def optimize_prompt(req: OptimizePromptRequest) -> Dict[str, Any]:
    try:
        norm_palette = _parse_custom_palette_input(req.custom_palette)
        return await asyncio.to_thread(
            run_optimize_prompt,
            req.prompt,
            req.mode,
            req.custom_text,
            custom_palette=norm_palette,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


async def _prepare_generate_inputs(
    *,
    prompt: str,
    mode: str,
    size_preset: str,
    frame_shape: str,
    filigree_style: str,
    pack_theme: str,
    max_layers: int,
    custom_text: Optional[str],
    converter_id: str,
    adaptation_latitude: str,
    allow_multipiece_applique: bool,
    use_semantic_adaptation: bool,
    custom_palette: Optional[str],
    palette_locked: Optional[bool] = None,
    palette_finishes: Optional[str] = None,
    style_profile: str = "classic",
    zone_foam_mm: float = DEFAULT_ZONE_FOAM_MM,
    font_style: str = "auto",
    lettering_mode: str = "stencil_cutout",
    ergonomic_preset: str = "standard",
    time_budget_min: Optional[int] = None,
    heirloom_dedication: Optional[str] = None,
    heirloom_keepsake_pocket: bool = False,
    personal_inlay_motif: str = "none",
    adaptation_notes: str,
    swarm_personas: int,
    medium_autonomy: bool,
    enable_pen_accents: bool = False,
    max_orchestration_rounds: int,
    sample_id: Optional[str],
    api_key: Optional[str],
    file: Optional[UploadFile],
) -> Tuple[CraftSpec, str, Any, Optional[str]]:
    """Validate and resolve shared multipart inputs for /api/generate and /api/generate/stream."""
    if size_preset not in SIZE_PRESETS_MM:
        raise HTTPException(status_code=400, detail=f"Unsupported size_preset: {size_preset!r}")

    w_mm, h_mm = SIZE_PRESETS_MM[size_preset]
    try:
        norm_palette = _parse_custom_palette_input(custom_palette)
        raw_finishes: Any = None
        if palette_finishes and str(palette_finishes).strip():
            try:
                raw_finishes = json.loads(palette_finishes)
            except ValueError as exc:
                raise ValueError("palette_finishes must be valid JSON.") from exc
        norm_finishes = normalize_palette_finishes(raw_finishes)
        eff_locked = bool(palette_locked) if palette_locked is not None else False
        if norm_palette is None:
            parsed_pal = parse_limited_palette_and_finishes(prompt)
            if parsed_pal.get("colors") and len(parsed_pal["colors"]) >= 2:
                norm_palette = list(parsed_pal["colors"])
                if palette_locked is None:
                    eff_locked = bool(parsed_pal.get("palette_locked"))
                if norm_finishes is None and parsed_pal.get("palette_finishes"):
                    norm_finishes = dict(parsed_pal["palette_finishes"])
        spec, _ = apply_maker_spec_constraints(
            validate_and_normalize_spec(
                CraftSpec(
                    prompt=prompt,
                    mode=mode,
                    w_mm=w_mm,
                    h_mm=h_mm,
                    frame_shape=frame_shape,
                    filigree_style=filigree_style,
                    pack_theme=pack_theme,
                    max_layers=int(max_layers),
                    custom_text=custom_text,
                    converter_id=converter_id,
                    adaptation_latitude=adaptation_latitude,
                    allow_multipiece_applique=bool(allow_multipiece_applique),
                    use_semantic_adaptation=bool(use_semantic_adaptation),
                    custom_palette=norm_palette,
                    palette_locked=eff_locked,
                    palette_finishes=norm_finishes,
                    style_profile=style_profile,
                    zone_foam_mm=float(zone_foam_mm),
                    font_style=font_style,
                    lettering_mode=lettering_mode,
                    ergonomic_preset=ergonomic_preset,
                    time_budget_min=time_budget_min,
                    heirloom_dedication=heirloom_dedication,
                    heirloom_keepsake_pocket=bool(heirloom_keepsake_pocket),
                    personal_inlay_motif=personal_inlay_motif,
                    adaptation_notes=adaptation_notes or "",
                    swarm_personas=int(swarm_personas),
                    medium_autonomy=bool(medium_autonomy),
                    enable_pen_accents=bool(enable_pen_accents),
                    max_orchestration_rounds=int(max_orchestration_rounds),
                )
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    valid_converters = {c["id"] for c in list_converters()}
    if spec.converter_id not in valid_converters:
        raise HTTPException(status_code=400, detail=f"Unknown converter_id: {spec.converter_id!r}")

    resolved_key = resolve_env_gemini_api_key(api_key)
    if file is not None:
        source_kind = "upload"
        source_payload: Any = await _read_bounded_upload(file)
    elif sample_id and sample_id.strip():
        source_kind = "sample"
        source_payload = sample_id.strip()
    else:
        if not resolved_key:
            raise HTTPException(
                status_code=400,
                detail="Provide an uploaded image file, sample_id, or Gemini api_key (or set GEMINI_API_KEY / GOOGLE_API_KEY).",
            )
        source_kind = "gemini_api"
        source_payload = GeminiSourcePayload(
            prompt=spec.prompt,
            api_key=resolved_key,
            w_mm=spec.w_mm,
            h_mm=spec.h_mm,
        )
    return spec, source_kind, source_payload, resolved_key


def _map_generate_error(project_id: str, exc: Exception) -> Tuple[int, str]:
    if isinstance(exc, SevereQualityDefectError):
        return 422, str(exc) or "Severe quality defect detected — craft blocked from cut."
    if isinstance(exc, SampleNotFoundError):
        return 404, "Requested starter sample does not exist."
    if isinstance(exc, ValueError):
        return 400, str(exc)
    if isinstance(exc, UpstreamProviderError):
        logger.exception("Upstream provider error during generate_project(%s)", project_id)
        return 502, str(exc)
    logger.exception("Internal failure during generate_project(%s)", project_id)
    return 500, "Generation failed. Check inputs and server logs."


def _map_edit_error(project_id: str, exc: Exception) -> Tuple[int, str]:
    if isinstance(exc, SevereQualityDefectError):
        return 422, str(exc) or "Severe quality defect detected — craft blocked from cut."
    if isinstance(exc, ProjectNotFoundError):
        return 404, "Project or editable state not found."
    if isinstance(exc, ValueError):
        return 400, str(exc)
    logger.exception("Internal failure during edit_project(%s)", project_id)
    return 500, "Edit failed while updating project layers."


def _map_reconvert_error(project_id: str, exc: Exception) -> Tuple[int, str]:
    if isinstance(exc, SevereQualityDefectError):
        return 422, str(exc) or "Severe quality defect detected — craft blocked from cut."
    if isinstance(exc, ProjectNotFoundError):
        return 404, str(exc) or "Project or source raster not found."
    if isinstance(exc, ValueError):
        return 400, str(exc)
    if isinstance(exc, UpstreamProviderError):
        logger.exception("Upstream provider error during reconvert_project(%s)", project_id)
        return 502, str(exc)
    logger.exception("Internal failure during reconvert_project(%s)", project_id)
    return 500, "Re-conversion failed while rebuilding cardstock layers."


def _map_resume_error(project_id: str, exc: Exception) -> Tuple[int, str]:
    if isinstance(exc, SevereQualityDefectError):
        return 422, str(exc) or "Severe quality defect detected — craft blocked from cut."
    if isinstance(exc, ProjectNotFoundError):
        return 404, str(exc) or "Project or checkpoint state not found."
    if isinstance(exc, ValueError):
        return 400, str(exc)
    if isinstance(exc, UpstreamProviderError):
        logger.exception("Upstream provider error during resume_project(%s)", project_id)
        return 502, str(exc)
    logger.exception("Internal failure during resume_project(%s)", project_id)
    return 500, "Resume failed while rebuilding project layers."


def _has_confined_regular_file(pdir: Path, filename: str) -> bool:
    raw = pdir / filename
    if raw.is_symlink() or not raw.is_file():
        return False
    resolved = raw.resolve()
    return resolved.parent == pdir.resolve() and resolved.is_relative_to(pdir.resolve())


async def _prepare_reconvert_inputs(
    project_id: str,
    req: ReconvertRequest,
) -> Tuple[Path, CraftSpec, Optional[str]]:
    """Validate project_id, locked source.png availability, and Phase 2 CraftSpec for /reconvert endpoints."""
    swarm_p, max_r = _validate_orchestration_params(req.swarm_personas, req.max_orchestration_rounds)
    try:
        pdir = await asyncio.to_thread(validate_project_dir, PROJECTS_DIR, project_id)
        manifest = await asyncio.to_thread(store_load_manifest, PROJECTS_DIR, project_id)
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found.") from None
    except Exception:
        logger.exception("Failed reading manifest for reconvert(%s)", project_id)
        raise HTTPException(status_code=500, detail="Project manifest is unreadable or corrupt.") from None

    if not _has_confined_regular_file(pdir, "source.png"):
        raise HTTPException(status_code=404, detail="Project source raster (source.png) not found.")

    if req.size_preset in (None, "", "custom"):
        if (
            req.w_mm is None
            or req.h_mm is None
            or not math.isfinite(float(req.w_mm))
            or not math.isfinite(float(req.h_mm))
        ):
            raise HTTPException(
                status_code=400,
                detail="Provide a valid size_preset or finite w_mm and h_mm dimensions.",
            )
        w_mm, h_mm = float(req.w_mm), float(req.h_mm)
    else:
        if req.size_preset not in SIZE_PRESETS_MM:
            raise HTTPException(status_code=400, detail=f"Unsupported size_preset: {req.size_preset!r}")
        w_mm, h_mm = SIZE_PRESETS_MM[req.size_preset]

    old_spec_dict = manifest.get("spec") if isinstance(manifest.get("spec"), dict) else {}
    existing_prompt = str(old_spec_dict.get("prompt") or "").strip()
    eff_prompt = (req.prompt or "").strip() or existing_prompt
    if not eff_prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    eff_lat = req.adaptation_latitude if req.adaptation_latitude is not None else str(old_spec_dict.get("adaptation_latitude") or "balanced")
    eff_mp = req.allow_multipiece_applique if req.allow_multipiece_applique is not None else bool(old_spec_dict.get("allow_multipiece_applique", False))
    eff_pen = req.enable_pen_accents if req.enable_pen_accents is not None else bool(old_spec_dict.get("enable_pen_accents", False))
    eff_use_sem = req.use_semantic_adaptation if req.use_semantic_adaptation is not None else bool(old_spec_dict.get("use_semantic_adaptation", True))
    eff_notes = req.adaptation_notes if req.adaptation_notes is not None else str(old_spec_dict.get("adaptation_notes") or "")
    fields_set = getattr(req, "model_fields_set", set())
    raw_palette = req.custom_palette if "custom_palette" in fields_set else old_spec_dict.get("custom_palette")
    raw_locked = req.palette_locked if "palette_locked" in fields_set and req.palette_locked is not None else old_spec_dict.get("palette_locked", False)
    raw_finishes = req.palette_finishes if "palette_finishes" in fields_set else old_spec_dict.get("palette_finishes")
    eff_style = req.style_profile if req.style_profile is not None else str(old_spec_dict.get("style_profile") or "classic")
    eff_zfoam = float(req.zone_foam_mm) if req.zone_foam_mm is not None else float(old_spec_dict.get("zone_foam_mm") or DEFAULT_ZONE_FOAM_MM)
    eff_font = req.font_style if req.font_style is not None else str(old_spec_dict.get("font_style") or "auto")
    eff_lmode = req.lettering_mode if req.lettering_mode is not None else str(old_spec_dict.get("lettering_mode") or "stencil_cutout")
    eff_ergo = req.ergonomic_preset if "ergonomic_preset" in fields_set and req.ergonomic_preset is not None else str(old_spec_dict.get("ergonomic_preset") or "standard")
    eff_tbud = req.time_budget_min if "time_budget_min" in fields_set else old_spec_dict.get("time_budget_min")
    eff_hded = req.heirloom_dedication if "heirloom_dedication" in fields_set else old_spec_dict.get("heirloom_dedication")
    eff_hpock = req.heirloom_keepsake_pocket if "heirloom_keepsake_pocket" in fields_set and req.heirloom_keepsake_pocket is not None else bool(old_spec_dict.get("heirloom_keepsake_pocket", False))
    eff_inlay = req.personal_inlay_motif if "personal_inlay_motif" in fields_set and req.personal_inlay_motif is not None else str(old_spec_dict.get("personal_inlay_motif") or "none")

    try:
        norm_palette = _parse_custom_palette_input(raw_palette)
        norm_finishes = normalize_palette_finishes(raw_finishes)
        spec, _ = apply_maker_spec_constraints(
            validate_and_normalize_spec(
                CraftSpec(
                    prompt=eff_prompt,
                    mode=req.mode,
                    w_mm=w_mm,
                    h_mm=h_mm,
                    frame_shape=req.frame_shape,
                    filigree_style=req.filigree_style,
                    pack_theme=req.pack_theme,
                    max_layers=int(req.max_layers),
                    custom_text=req.custom_text,
                    converter_id=req.converter_id,
                    adaptation_latitude=eff_lat,
                    allow_multipiece_applique=bool(eff_mp),
                    use_semantic_adaptation=bool(eff_use_sem),
                    custom_palette=norm_palette,
                    palette_locked=bool(raw_locked),
                    palette_finishes=norm_finishes,
                    style_profile=eff_style,
                    zone_foam_mm=eff_zfoam,
                    font_style=eff_font,
                    lettering_mode=eff_lmode,
                    ergonomic_preset=eff_ergo,
                    time_budget_min=eff_tbud,
                    heirloom_dedication=eff_hded,
                    heirloom_keepsake_pocket=bool(eff_hpock),
                    personal_inlay_motif=eff_inlay,
                    adaptation_notes=eff_notes,
                    swarm_personas=swarm_p,
                    medium_autonomy=bool(req.medium_autonomy),
                    enable_pen_accents=bool(eff_pen),
                    max_orchestration_rounds=max_r,
                )
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    valid_converters = {c["id"] for c in list_converters()}
    if spec.converter_id not in valid_converters:
        raise HTTPException(status_code=400, detail=f"Unknown converter_id: {spec.converter_id!r}")
    resolved_key = resolve_env_gemini_api_key(req.api_key)
    return pdir, spec, resolved_key


async def _prepare_resume_inputs(
    project_id: str,
    req: ResumeProjectRequest,
) -> Tuple[Path, str, Dict[str, Any], str, Optional[Dict[int, Optional[str]]], bool, Optional[str]]:
    """Lock-free preflight validation for /resume and /resume/stream (rejects bad inputs before starting SSE)."""
    ckpt = str(req.resume_from or "").strip().lower()
    if ckpt not in VALID_RESUME_CHECKPOINTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported resume_from checkpoint: {req.resume_from!r} (expected one of {VALID_RESUME_CHECKPOINTS}).",
        )

    if req.swarm_personas is not None or req.max_orchestration_rounds is not None or (
        isinstance(req.spec_updates, dict)
        and ("swarm_personas" in req.spec_updates or "max_orchestration_rounds" in req.spec_updates)
    ):
        upd = req.spec_updates if isinstance(req.spec_updates, dict) else {}
        _validate_orchestration_params(
            req.swarm_personas if req.swarm_personas is not None else upd.get("swarm_personas", 3),
            req.max_orchestration_rounds if req.max_orchestration_rounds is not None else upd.get("max_orchestration_rounds", 4),
        )

    try:
        pdir = await asyncio.to_thread(validate_project_dir, PROJECTS_DIR, project_id)
        manifest = await asyncio.to_thread(store_load_manifest, PROJECTS_DIR, project_id)
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found.") from None
    except Exception:
        logger.exception("Failed reading manifest for resume(%s)", project_id)
        raise HTTPException(status_code=500, detail="Project manifest is unreadable or corrupt.") from None

    if not (_has_confined_regular_file(pdir, "state_meta.json") and _has_confined_regular_file(pdir, "state_masks.npz")):
        raise HTTPException(status_code=404, detail="Editable project state not found.")
    if ckpt in ("source", "adapted") and not _has_confined_regular_file(pdir, "source.png"):
        raise HTTPException(status_code=404, detail="Project source raster (source.png) not found.")

    raw_old_spec = manifest.get("spec")
    if not isinstance(raw_old_spec, dict):
        raise HTTPException(status_code=500, detail="Project manifest spec is missing or corrupt.")

    merged_updates: Dict[str, Any] = {}
    if req.spec_updates is not None:
        if not isinstance(req.spec_updates, dict):
            raise HTTPException(status_code=400, detail="spec_updates must be a JSON object.")
        merged_updates.update(req.spec_updates)

    fields_set = getattr(req, "model_fields_set", set())
    for fld in _RESUME_TOP_LEVEL_SPEC_FIELDS:
        if fld in fields_set:
            merged_updates[fld] = getattr(req, fld)

    if "swarm_personas" in merged_updates or "max_orchestration_rounds" in merged_updates:
        _validate_orchestration_params(
            merged_updates.get("swarm_personas", 3),
            merged_updates.get("max_orchestration_rounds", 4),
        )

    try:
        if "custom_palette" in merged_updates:
            merged_updates["custom_palette"] = _parse_custom_palette_input(merged_updates["custom_palette"])
        if "palette_finishes" in merged_updates:
            merged_updates["palette_finishes"] = normalize_palette_finishes(merged_updates["palette_finishes"])
        old_spec = validate_and_normalize_spec(CraftSpec.from_dict(raw_old_spec))
        cand_dict = old_spec.to_dict()
        cand_dict.update(merged_updates)
        cand_spec = CraftSpec.from_dict(cand_dict)
        clean_notes = (req.iterative_notes or "").strip() or (req.instruction or "").strip()
        if clean_notes:
            cand_spec = CraftSpec.from_dict({**cand_spec.to_dict(), "adaptation_notes": clean_notes})
        norm_overrides = _validate_layer_override_updates(req.layer_color_overrides)
        new_spec, _ = apply_maker_spec_constraints(validate_and_normalize_spec(cand_spec))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    valid_converters = {c["id"] for c in list_converters()}
    if new_spec.converter_id not in valid_converters:
        raise HTTPException(status_code=400, detail=f"Unknown converter_id: {new_spec.converter_id!r}")

    clear_overrides = bool(req.clear_layer_color_overrides)
    if ckpt == "layers":
        incompat: List[str] = []
        if clean_notes:
            incompat.append("iterative_notes")
        if abs(float(new_spec.w_mm) - float(old_spec.w_mm)) > 0.1 or abs(float(new_spec.h_mm) - float(old_spec.h_mm)) > 0.1:
            incompat.append("dimensions (w_mm/h_mm)")
        if new_spec.converter_id != old_spec.converter_id:
            incompat.append("converter_id")
        if new_spec.mode != old_spec.mode and not (
            old_spec.mode == "diecut_cake_topper" and new_spec.mode == "diecut_ornament"
        ):
            incompat.append("mode")
        if bool(new_spec.enable_pen_accents) != bool(old_spec.enable_pen_accents):
            incompat.append("enable_pen_accents")
        if str(new_spec.style_profile) != str(old_spec.style_profile):
            incompat.append("style_profile")
        if incompat:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Cannot change {', '.join(incompat)} from the 'layers' checkpoint; "
                    "resume from 'adapted' or 'source' instead."
                ),
            )
        layer_count = int(manifest.get("layers", 0) or 0)
        if norm_overrides and layer_count > 0 and int(new_spec.max_layers) == int(old_spec.max_layers):
            for lidx, hex_val in norm_overrides.items():
                if hex_val is not None and lidx >= layer_count:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Layer index {lidx} is out of range for this {layer_count}-layer project (0..{layer_count - 1}).",
                    )
        if int(new_spec.max_layers) != int(old_spec.max_layers) and not norm_overrides:
            clear_overrides = True

    resolved_key = resolve_env_gemini_api_key(req.api_key) if ckpt in ("source", "adapted") else None
    return pdir, ckpt, merged_updates, clean_notes, norm_overrides, clear_overrides, resolved_key


async def _prepare_recolor_inputs(
    project_id: str,
    req: RecolorLayersRequest,
) -> Tuple[Path, Optional[Dict[int, Optional[str]]], bool]:
    """Lock-free preflight validation for /recolor-layers and /recolor-layers/stream."""
    try:
        pdir = await asyncio.to_thread(validate_project_dir, PROJECTS_DIR, project_id)
        manifest = await asyncio.to_thread(store_load_manifest, PROJECTS_DIR, project_id)
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found.") from None
    except Exception:
        logger.exception("Failed validating project for recolor(%s)", project_id)
        raise HTTPException(status_code=500, detail="Project state is unreadable.") from None

    if not (_has_confined_regular_file(pdir, "state_meta.json") and _has_confined_regular_file(pdir, "state_masks.npz")):
        raise HTTPException(status_code=404, detail="Editable project state not found.")

    if not req.clear_all and not req.layer_color_overrides:
        raise HTTPException(
            status_code=400,
            detail="Provide at least one layer color override or set clear_all=true.",
        )
    try:
        norm_overrides = _validate_layer_override_updates(req.layer_color_overrides) if not req.clear_all else None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    layer_count = int(manifest.get("layers", 0) or 0)
    if norm_overrides and layer_count > 0:
        for lidx, hex_val in norm_overrides.items():
            if hex_val is not None and lidx >= layer_count:
                raise HTTPException(
                    status_code=400,
                    detail=f"Layer index {lidx} is out of range for this {layer_count}-layer project (0..{layer_count - 1}).",
                )
    return pdir, norm_overrides, bool(req.clear_all)


def _stream_compute_job(
    worker_fn: Callable[[Callable[[Dict[str, Any]], None], threading.Event], Any],
    error_mapper: Callable[[Exception], Tuple[int, str]],
    expected_project_id: str,
) -> StreamingResponse:
    """Run a blocking compute job on the compute pool while streaming SSE progress frames to the client."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()
    cancel_event = threading.Event()
    closed = False

    def _enqueue(item: Optional[Dict[str, Any]]) -> None:
        if closed and item is not None:
            return
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:
            pass

    def _run_worker() -> None:
        try:
            res = worker_fn(_enqueue, cancel_event)
            bundle = _attach_http_file_urls(res.to_dict(), expected_project_id=expected_project_id)
            _enqueue({"type": "complete", "bundle": bundle})
        except GenerationCancelledError:
            logger.info("Cancelled in-flight stream job for %s after client disconnect.", expected_project_id)
        except SevereQualityDefectError as exc:
            payload = _build_severe_defect_payload(expected_project_id, exc)
            if payload.get("bundle") is not None:
                _enqueue({"type": "complete", **payload})
            else:
                _enqueue({"type": "error", "status_code": 422, **payload})
        except Exception as exc:
            status_code, detail = error_mapper(exc)
            _enqueue({"type": "error", "status_code": status_code, "detail": detail})
        finally:
            _enqueue(None)

    async def _event_stream() -> AsyncIterator[str]:
        nonlocal closed
        finished = False
        worker_future = loop.run_in_executor(_get_compute_executor(), _run_worker)
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if item is None:
                    finished = True
                    break
                yield f"data: {json.dumps(item, separators=(',', ':'))}\n\n"
        finally:
            closed = True
            if not finished:
                cancel_event.set()
            # Ensure worker future exceptions are observed if it completed early
            if worker_future.done() and not worker_future.cancelled():
                worker_future.exception()

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/generate")
async def generate_endpoint(
    prompt: str = Form(...),
    mode: str = Form("shadowbox_framed"),
    size_preset: str = Form("5x7"),
    frame_shape: str = Form("arch"),
    filigree_style: str = Form("none"),
    pack_theme: str = Form("Custom_72_Swatch"),
    max_layers: int = Form(10),
    custom_text: Optional[str] = Form(None),
    converter_id: str = Form("v8_peel_hardened"),
    adaptation_latitude: str = Form("balanced"),
    allow_multipiece_applique: bool = Form(False),
    use_semantic_adaptation: bool = Form(True),
    custom_palette: Optional[str] = Form(None),
    palette_locked: Optional[bool] = Form(None),
    palette_finishes: Optional[str] = Form(None),
    style_profile: str = Form("classic"),
    zone_foam_mm: float = Form(DEFAULT_ZONE_FOAM_MM),
    font_style: str = Form("auto"),
    lettering_mode: str = Form("stencil_cutout"),
    ergonomic_preset: str = Form("standard"),
    time_budget_min: Optional[int] = Form(None),
    heirloom_dedication: Optional[str] = Form(None),
    heirloom_keepsake_pocket: bool = Form(False),
    personal_inlay_motif: str = Form("none"),
    adaptation_notes: str = Form(""),
    swarm_personas: int = Form(3),
    medium_autonomy: bool = Form(True),
    enable_pen_accents: bool = Form(False),
    max_orchestration_rounds: int = Form(4),
    sample_id: Optional[str] = Form(None),
    api_key: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
) -> Any:
    spec, source_kind, source_payload, resolved_key = await _prepare_generate_inputs(
        prompt=prompt,
        mode=mode,
        size_preset=size_preset,
        frame_shape=frame_shape,
        filigree_style=filigree_style,
        pack_theme=pack_theme,
        max_layers=max_layers,
        custom_text=custom_text,
        converter_id=converter_id,
        adaptation_latitude=adaptation_latitude,
        allow_multipiece_applique=allow_multipiece_applique,
        use_semantic_adaptation=use_semantic_adaptation,
        custom_palette=custom_palette,
        palette_locked=palette_locked,
        palette_finishes=palette_finishes,
        style_profile=style_profile,
        zone_foam_mm=zone_foam_mm,
        font_style=font_style,
        lettering_mode=lettering_mode,
        ergonomic_preset=ergonomic_preset,
        time_budget_min=time_budget_min,
        heirloom_dedication=heirloom_dedication,
        heirloom_keepsake_pocket=heirloom_keepsake_pocket,
        personal_inlay_motif=personal_inlay_motif,
        adaptation_notes=adaptation_notes,
        swarm_personas=swarm_personas,
        medium_autonomy=medium_autonomy,
        enable_pen_accents=enable_pen_accents,
        max_orchestration_rounds=max_orchestration_rounds,
        sample_id=sample_id,
        api_key=api_key,
        file=file,
    )
    project_id = f"proj_{uuid.uuid4().hex[:10]}"
    loop = asyncio.get_running_loop()
    try:
        res = await loop.run_in_executor(
            _get_compute_executor(),
            lambda: run_generate_project(
                img_rgb=None,
                spec=spec,
                projects_dir=PROJECTS_DIR,
                wasm_audit_fn=run_wasm_single,
                project_id=project_id,
                source_kind=source_kind,
                source_payload=source_payload,
                api_key=resolved_key,
            ),
        )
        return _attach_http_file_urls(res.to_dict(), expected_project_id=project_id)
    except SevereQualityDefectError as exc:
        payload = await asyncio.to_thread(_build_severe_defect_payload, project_id, exc)
        return JSONResponse(status_code=422, content=json_safe(payload))
    except Exception as exc:
        status_code, detail = _map_generate_error(project_id, exc)
        raise HTTPException(status_code=status_code, detail=detail) from None


@app.post("/api/generate/stream")
async def generate_stream_endpoint(
    prompt: str = Form(...),
    mode: str = Form("shadowbox_framed"),
    size_preset: str = Form("5x7"),
    frame_shape: str = Form("arch"),
    filigree_style: str = Form("none"),
    pack_theme: str = Form("Custom_72_Swatch"),
    max_layers: int = Form(10),
    custom_text: Optional[str] = Form(None),
    converter_id: str = Form("v8_peel_hardened"),
    adaptation_latitude: str = Form("balanced"),
    allow_multipiece_applique: bool = Form(False),
    use_semantic_adaptation: bool = Form(True),
    custom_palette: Optional[str] = Form(None),
    palette_locked: Optional[bool] = Form(None),
    palette_finishes: Optional[str] = Form(None),
    style_profile: str = Form("classic"),
    zone_foam_mm: float = Form(DEFAULT_ZONE_FOAM_MM),
    font_style: str = Form("auto"),
    lettering_mode: str = Form("stencil_cutout"),
    ergonomic_preset: str = Form("standard"),
    time_budget_min: Optional[int] = Form(None),
    heirloom_dedication: Optional[str] = Form(None),
    heirloom_keepsake_pocket: bool = Form(False),
    personal_inlay_motif: str = Form("none"),
    adaptation_notes: str = Form(""),
    swarm_personas: int = Form(3),
    medium_autonomy: bool = Form(True),
    enable_pen_accents: bool = Form(False),
    max_orchestration_rounds: int = Form(4),
    sample_id: Optional[str] = Form(None),
    api_key: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
) -> StreamingResponse:
    spec, source_kind, source_payload, resolved_key = await _prepare_generate_inputs(
        prompt=prompt,
        mode=mode,
        size_preset=size_preset,
        frame_shape=frame_shape,
        filigree_style=filigree_style,
        pack_theme=pack_theme,
        max_layers=max_layers,
        custom_text=custom_text,
        converter_id=converter_id,
        adaptation_latitude=adaptation_latitude,
        allow_multipiece_applique=allow_multipiece_applique,
        use_semantic_adaptation=use_semantic_adaptation,
        custom_palette=custom_palette,
        palette_locked=palette_locked,
        palette_finishes=palette_finishes,
        style_profile=style_profile,
        zone_foam_mm=zone_foam_mm,
        font_style=font_style,
        lettering_mode=lettering_mode,
        ergonomic_preset=ergonomic_preset,
        time_budget_min=time_budget_min,
        heirloom_dedication=heirloom_dedication,
        heirloom_keepsake_pocket=heirloom_keepsake_pocket,
        personal_inlay_motif=personal_inlay_motif,
        adaptation_notes=adaptation_notes,
        swarm_personas=swarm_personas,
        medium_autonomy=medium_autonomy,
        enable_pen_accents=enable_pen_accents,
        max_orchestration_rounds=max_orchestration_rounds,
        sample_id=sample_id,
        api_key=api_key,
        file=file,
    )
    project_id = f"proj_{uuid.uuid4().hex[:10]}"
    return _stream_compute_job(
        worker_fn=lambda emit, cancel_ev: run_generate_project(
            img_rgb=None,
            spec=spec,
            projects_dir=PROJECTS_DIR,
            wasm_audit_fn=run_wasm_single,
            project_id=project_id,
            source_kind=source_kind,
            source_payload=source_payload,
            progress_cb=emit,
            cancel_event=cancel_ev,
            api_key=resolved_key,
        ),
        error_mapper=lambda exc: _map_generate_error(project_id, exc),
        expected_project_id=project_id,
    )


@app.post("/api/projects/{project_id}/edit")
async def edit_project(project_id: str, req: EditPromptRequest) -> Any:
    if not req.edit_prompt or not req.edit_prompt.strip():
        raise HTTPException(status_code=400, detail="edit_prompt cannot be empty")
    if len(req.edit_prompt) > MAX_PROMPT_LEN:
        raise HTTPException(status_code=400, detail=f"edit_prompt must be <= {MAX_PROMPT_LEN} characters.")
    swarm_p, max_r = _validate_orchestration_params(req.swarm_personas, req.max_orchestration_rounds)
    resolved_key = resolve_env_gemini_api_key(req.api_key)
    loop = asyncio.get_running_loop()
    try:
        pdir = await asyncio.to_thread(validate_project_dir, PROJECTS_DIR, project_id)
        clean_ep = req.edit_prompt.strip()
        res = await loop.run_in_executor(
            _get_compute_executor(),
            lambda: apply_followup_edit(
                pdir,
                clean_ep,
                run_wasm_single,
                api_key=resolved_key,
                swarm_personas=swarm_p,
                medium_autonomy=bool(req.medium_autonomy),
                max_orchestration_rounds=max_r,
            ),
        )
        return _attach_http_file_urls(res.to_dict(), expected_project_id=project_id)
    except SevereQualityDefectError as exc:
        payload = await asyncio.to_thread(_build_severe_defect_payload, project_id, exc)
        return JSONResponse(status_code=422, content=json_safe(payload))
    except Exception as exc:
        status_code, detail = _map_edit_error(project_id, exc)
        raise HTTPException(status_code=status_code, detail=detail) from None


@app.post("/api/projects/{project_id}/edit/stream")
async def edit_project_stream(project_id: str, req: EditPromptRequest) -> StreamingResponse:
    if not req.edit_prompt or not req.edit_prompt.strip():
        raise HTTPException(status_code=400, detail="edit_prompt cannot be empty")
    if len(req.edit_prompt) > MAX_PROMPT_LEN:
        raise HTTPException(status_code=400, detail=f"edit_prompt must be <= {MAX_PROMPT_LEN} characters.")
    swarm_p, max_r = _validate_orchestration_params(req.swarm_personas, req.max_orchestration_rounds)
    resolved_key = resolve_env_gemini_api_key(req.api_key)
    clean_ep = req.edit_prompt.strip()
    try:
        pdir = await asyncio.to_thread(validate_project_dir, PROJECTS_DIR, project_id)
        await asyncio.to_thread(preflight_followup_edit, pdir, clean_ep)
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="Project or editable state not found.") from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except Exception:
        logger.exception("Internal failure during edit_project_stream preflight(%s)", project_id)
        raise HTTPException(status_code=500, detail="Edit failed while inspecting project state.") from None
    return _stream_compute_job(
        worker_fn=lambda emit, cancel_ev: apply_followup_edit(
            pdir,
            clean_ep,
            run_wasm_single,
            progress_cb=emit,
            cancel_event=cancel_ev,
            api_key=resolved_key,
            swarm_personas=swarm_p,
            medium_autonomy=bool(req.medium_autonomy),
            max_orchestration_rounds=max_r,
        ),
        error_mapper=lambda exc: _map_edit_error(project_id, exc),
        expected_project_id=project_id,
    )


@app.post("/api/projects/{project_id}/reconvert")
async def reconvert_project_endpoint(project_id: str, req: ReconvertRequest) -> Any:
    pdir, spec, resolved_key = await _prepare_reconvert_inputs(project_id, req)
    loop = asyncio.get_running_loop()
    try:
        res = await loop.run_in_executor(
            _get_compute_executor(),
            lambda: reconvert_project(pdir, spec, run_wasm_single, api_key=resolved_key),
        )
        return _attach_http_file_urls(res.to_dict(), expected_project_id=project_id)
    except SevereQualityDefectError as exc:
        payload = await asyncio.to_thread(_build_severe_defect_payload, project_id, exc)
        return JSONResponse(status_code=422, content=json_safe(payload))
    except Exception as exc:
        status_code, detail = _map_reconvert_error(project_id, exc)
        raise HTTPException(status_code=status_code, detail=detail) from None


@app.post("/api/projects/{project_id}/reconvert/stream")
async def reconvert_project_stream(project_id: str, req: ReconvertRequest) -> StreamingResponse:
    pdir, spec, resolved_key = await _prepare_reconvert_inputs(project_id, req)
    return _stream_compute_job(
        worker_fn=lambda emit, cancel_ev: reconvert_project(
            pdir, spec, run_wasm_single, progress_cb=emit, cancel_event=cancel_ev, api_key=resolved_key
        ),
        error_mapper=lambda exc: _map_reconvert_error(project_id, exc),
        expected_project_id=project_id,
    )


@app.post("/api/projects/{project_id}/resume")
async def resume_project_endpoint(project_id: str, req: ResumeProjectRequest) -> Any:
    (
        pdir,
        ckpt,
        spec_updates,
        iterative_notes,
        norm_overrides,
        clear_overrides,
        resolved_key,
    ) = await _prepare_resume_inputs(project_id, req)
    loop = asyncio.get_running_loop()
    try:
        res = await loop.run_in_executor(
            _get_compute_executor(),
            lambda: resume_project(
                pdir,
                ckpt,
                run_wasm_single,
                spec_updates=spec_updates or None,
                iterative_notes=iterative_notes,
                layer_color_overrides=norm_overrides,
                clear_layer_color_overrides=clear_overrides,
                api_key=resolved_key,
            ),
        )
        return _attach_http_file_urls(res.to_dict(), expected_project_id=project_id)
    except SevereQualityDefectError as exc:
        payload = await asyncio.to_thread(_build_severe_defect_payload, project_id, exc)
        return JSONResponse(status_code=422, content=json_safe(payload))
    except Exception as exc:
        status_code, detail = _map_resume_error(project_id, exc)
        raise HTTPException(status_code=status_code, detail=detail) from None


@app.post("/api/projects/{project_id}/resume/stream")
async def resume_project_stream(project_id: str, req: ResumeProjectRequest) -> StreamingResponse:
    (
        pdir,
        ckpt,
        spec_updates,
        iterative_notes,
        norm_overrides,
        clear_overrides,
        resolved_key,
    ) = await _prepare_resume_inputs(project_id, req)
    return _stream_compute_job(
        worker_fn=lambda emit, cancel_ev: resume_project(
            pdir,
            ckpt,
            run_wasm_single,
            spec_updates=spec_updates or None,
            iterative_notes=iterative_notes,
            layer_color_overrides=norm_overrides,
            clear_layer_color_overrides=clear_overrides,
            api_key=resolved_key,
            progress_cb=emit,
            cancel_event=cancel_ev,
        ),
        error_mapper=lambda exc: _map_resume_error(project_id, exc),
        expected_project_id=project_id,
    )


@app.post("/api/projects/{project_id}/recolor")
@app.post("/api/projects/{project_id}/recolor-layers")
async def recolor_project_layers_endpoint(project_id: str, req: RecolorLayersRequest) -> Any:
    pdir, norm_overrides, clear_all = await _prepare_recolor_inputs(project_id, req)
    loop = asyncio.get_running_loop()
    try:
        res = await loop.run_in_executor(
            _get_compute_executor(),
            lambda: recolor_project_layers(
                pdir,
                norm_overrides,
                run_wasm_single,
                clear_all=clear_all,
            ),
        )
        return _attach_http_file_urls(res.to_dict(), expected_project_id=project_id)
    except SevereQualityDefectError as exc:
        payload = await asyncio.to_thread(_build_severe_defect_payload, project_id, exc)
        return JSONResponse(status_code=422, content=json_safe(payload))
    except Exception as exc:
        status_code, detail = _map_resume_error(project_id, exc)
        raise HTTPException(status_code=status_code, detail=detail) from None


@app.post("/api/projects/{project_id}/recolor/stream")
@app.post("/api/projects/{project_id}/recolor-layers/stream")
async def recolor_project_layers_stream(project_id: str, req: RecolorLayersRequest) -> StreamingResponse:
    pdir, norm_overrides, clear_all = await _prepare_recolor_inputs(project_id, req)
    return _stream_compute_job(
        worker_fn=lambda emit, cancel_ev: recolor_project_layers(
            pdir,
            norm_overrides,
            run_wasm_single,
            clear_all=clear_all,
            progress_cb=emit,
            cancel_event=cancel_ev,
        ),
        error_mapper=lambda exc: _map_resume_error(project_id, exc),
        expected_project_id=project_id,
    )


@app.get("/api/projects")
async def list_projects() -> Dict[str, Any]:
    try:
        rows = await asyncio.to_thread(store_list_projects, PROJECTS_DIR)
    except Exception:
        logger.exception("Failed listing projects from %s", PROJECTS_DIR)
        raise HTTPException(status_code=500, detail="Failed listing projects.") from None
    safe_rows: List[Dict[str, Any]] = []
    for row in rows:
        try:
            safe_rows.append(_attach_http_file_urls(row))
        except RuntimeError:
            continue
    return {"projects": safe_rows}


@app.get("/api/projects/{project_id}")
async def get_project(project_id: str) -> Dict[str, Any]:
    try:
        row = await asyncio.to_thread(store_load_manifest, PROJECTS_DIR, project_id)
        return _attach_http_file_urls(row, expected_project_id=project_id)
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found") from None
    except Exception:
        logger.exception("Failed reading manifest for %s", project_id)
        raise HTTPException(status_code=500, detail="Project manifest is unreadable or corrupt") from None


@app.get("/api/projects/{project_id}/files/{filename}")
async def get_project_file(
    project_id: str,
    filename: str,
    download: int = Query(0),
) -> FileResponse:
    try:
        fpath = await asyncio.to_thread(resolve_project_artifact, PROJECTS_DIR, project_id, filename)
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="Artifact not found") from None
    except Exception:
        logger.exception("Failed resolving artifact %s for %s", filename, project_id)
        raise HTTPException(status_code=500, detail="Failed reading project artifact.") from None

    headers: Dict[str, str] = {"Cache-Control": "no-store"}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{project_id}_{filename}"'
    media_type = _ARTIFACT_MEDIA_TYPES.get(fpath.suffix.lower())
    return FileResponse(fpath, headers=headers, media_type=media_type)


# ---------------------------------------------------------------------------
# Conversational Paper-Craft Studio Assistant & Staged Procedure Endpoints
# ---------------------------------------------------------------------------

_CHAT_GEMINI_TEXT_MODELS: Tuple[str, ...] = (
    "gemini-4-helium",
    "gemini-4-hydrogen",
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
)

_CHAT_GEMINI_IMAGE_MODELS: Tuple[str, ...] = (
    "gemini-nano-banana-3",
    "gemini-3.1-flash-image",
    "gemini-3-pro-image",
    "gemini-2.5-flash-image",
)

_VALID_STAGE_TARGETS: Tuple[str, ...] = ("source", "adapted", "build")
_VALID_ASSISTANT_TOOLS: Tuple[str, ...] = (
    "none",
    "generate_concept_mockup",
    "adapt_to_cardstock_plan",
    "build_and_validate_shadowbox",
    "fast_edit_layers",
    "swap_layer_color",
    "inspect_cut_readiness",
)

_CURATED_STUDIO_PALETTES: Dict[str, List[str]] = {
    "Christmas Hearth": ["#1B432C", "#C8232C", "#F6F1E3", "#D4962A", "#4E2B18", "#1B2A4A"],
    "Winter Cardinal": ["#1B2A4A", "#C8232C", "#1B432C", "#F6F1E3", "#86BEE0", "#D4962A"],
    "Snowy Aurora": ["#1B2A4A", "#156B70", "#7CC3C8", "#F6F1E3", "#8FAE8B", "#D4962A"],
    "Warm Nutcracker": ["#6E1E29", "#1B432C", "#D4962A", "#F6F1E3", "#1B2A4A", "#C8232C"],
}

_COLOR_ALIASES: Dict[str, str] = {
    "white": "#FFFFFF",
    "ivory": "#F6F1E3",
    "cream": "#EFE3C8",
    "parchment": "#EFE3C8",
    "sand": "#DFC9A6",
    "tan": "#C49E72",
    "kraft": "#C49E72",
    "caramel": "#A77447",
    "cinnamon": "#864D2A",
    "espresso": "#4E2B18",
    "brown": "#4E2B18",
    "chocolate": "#2F1B12",
    "silver": "#D7DBDF",
    "grey": "#AEB5BC",
    "gray": "#AEB5BC",
    "slate": "#6F7882",
    "charcoal": "#3A3F45",
    "black": "#17191C",
    "blush": "#F4C9CE",
    "pink": "#F4C9CE",
    "rose": "#D99499",
    "coral": "#EE9B82",
    "terracotta": "#C95D3E",
    "brick": "#A62E2A",
    "crimson": "#C8232C",
    "holly red": "#C8232C",
    "red": "#C8232C",
    "burgundy": "#6E1E29",
    "wine": "#6E1E29",
    "berry": "#C7326C",
    "magenta": "#C7326C",
    "orange": "#EB7A2D",
    "amber": "#C67D24",
    "gold": "#D4962A",
    "mustard": "#D4962A",
    "buttercream": "#F7E49C",
    "yellow": "#F4D43B",
    "mint": "#CBE6D0",
    "sage": "#8FAE8B",
    "olive": "#6C7D47",
    "green": "#1D7344",
    "emerald": "#1D7344",
    "pine": "#1B432C",
    "forest": "#1B432C",
    "evergreen": "#1B432C",
    "seafoam": "#92CFC5",
    "turquoise": "#2BA8A5",
    "teal": "#156B70",
    "ice blue": "#CDE4F2",
    "sky": "#86BEE0",
    "sky blue": "#86BEE0",
    "blue": "#235391",
    "cobalt": "#235391",
    "navy": "#1B2A4A",
    "midnight": "#1B2A4A",
    "lavender": "#B49AC9",
    "plum": "#6B427B",
    "purple": "#6B427B",
    "copper": "#9B623B",
    "bronze": "#9B623B",
}

_HOLIDAY_MOTIF_RE = re.compile(
    r"\b(?:christmas|xmas|holiday|festive|fireplace|hearth|stockings?|holly|poinsettia|"
    r"nutcracker|baubles?|ornament|snowflake|snowy|winter|santa|sleigh|reindeer|wreath|cardinal|garland|mantel|yule)\b",
    re.IGNORECASE,
)
_LAYER_SWAP_RE = re.compile(
    r"\b(?:swap|change|recolor|set|make|turn)\s+(?:layer|sheet|l)\s*#?\s*(\d{1,2})\s+(?:to|into|as|with)?\s*"
    r"(#[0-9a-fA-F]{6}|[A-Za-z][A-Za-z\s]{1,28}?)(?=\s*(?:,|;|\.|and\b|$))",
    re.IGNORECASE,
)
_ACTION_BUILD_RE = re.compile(
    r"\b(?:build|compile|cut[-\s]?ready|make\s+(?:the\s+)?(?:svg|cut\s+layers|physical|shadow\s*box)|"
    r"validate|certify|ready\s+to\s+cut|cuttable\s+layers|export\s+svg|one[-\s]?shot)\b",
    re.IGNORECASE,
)
_ACTION_ADAPT_RE = re.compile(
    r"\b(?:flat\s+cardstock|cardstock\s+plan|cardstock\s+layers?|adapt(?:ation)?|translate\s+(?:to|into)\s+(?:flat\s+)?(?:cardstock|paper)|"
    r"color\s+planes?|swatch\s+plan|paper[-\s]?cut\s+plan|re-?adapt|try\s+again\s+from\s+cardstock)\b",
    re.IGNORECASE,
)
_ACTION_SKETCH_RE = re.compile(
    r"\b(?:sketch|generate\s+(?:a\s+|the\s+)?(?:concept|mockup|art|artwork|image|preview)|"
    r"create\s+(?:a\s+|the\s+)?(?:concept|mockup)|show\s+me\s+(?:a\s+|the\s+)?(?:concept|mockup|sketch)|"
    r"draw\s+(?:it|the|a)|re-?sketch|regenerate\s+(?:concept|source|art))\b",
    re.IGNORECASE,
)
_ACTION_INSPECT_RE = re.compile(
    r"\b(?:check\s+(?:cut|cricut|readiness|if\s+(?:this|it|my))|"
    r"(?:is\s+(?:this|it)|(?:this|it)\s+is)\s+ready|"
    r"can\s+(?:my\s+)?(?:cricut|joy\s*xtra)\s+cut|"
    r"cut\s+time|readiness|joy\s*xtra\s+check|preflight|audit)\b",
    re.IGNORECASE,
)
_PEN_OFF_RE = re.compile(
    r"\b(?:cut[-\s]?only|no\s+pen|without\s+pen|skip\s+pen|disable\s+pen)\b",
    re.IGNORECASE,
)
_PEN_ON_RE = re.compile(
    r"\b(?:joy\s*pen|pen\s+accents?|with\s+pen|enable\s+pen|drawn\s+lines?)\b",
    re.IGNORECASE,
)
_APPLIQUE_ON_RE = re.compile(r"\b(?:multi[-\s]?piece|appliqu[eé]|flat[-\s]?glued)\b", re.IGNORECASE)
_APPLIQUE_OFF_RE = re.compile(r"\b(?:1[-\s]?piece|single[-\s]?piece|no\s+appliqu[eé])\b", re.IGNORECASE)


class ChatTurnRequest(BaseModel):
    message: str
    project_id: Optional[str] = None
    draft_spec: Optional[Dict[str, Any]] = None
    history: Optional[List[Dict[str, Any]]] = None
    sample_id: Optional[str] = None
    api_key: Optional[str] = None
    dirty_controls: Optional[List[str]] = None
    revealed_controls: Optional[List[str]] = None
    region_annotations: Optional[List[Dict[str, Any]]] = None


class SaveRegionAnnotationsRequest(BaseModel):
    region_annotations: List[Dict[str, Any]] = []
    target_artifact: str = "source_img"


_CONTROL_REGISTRY_KEYS: Tuple[str, ...] = (
    "size",
    "mode",
    "style_profile",
    "frame_shape",
    "filigree_style",
    "layer_count",
    "palette",
    "custom_text",
    "font_style",
    "lettering_mode",
    "enable_pen_accents",
    "allow_multipiece_applique",
    "adaptation_fidelity",
    "ergonomics",
    "heirloom",
)

_CONTROL_TRIGGER_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("size", re.compile(r"\b(?:5\s*x\s*7|6\s*x\s*6|8\s*x\s*8|4\s*x\s*4|4\s*in(?:ch)?|6\s*in(?:ch)?|8\s*in(?:ch)?|size|dimension|portrait|square)\b", re.I)),
    ("mode", re.compile(r"\b(?:shadow\s*box|light\s*box|led|backlit|cake\s*topper|ornament|photo\s*shadow)\b", re.I)),
    ("style_profile", re.compile(r"\b(?:contour[-\s]*relief|tonal\s*ramp|contour\s*stepping|mandala\s*landscape|flush\s*sub[-\s]*stack|zone\s*foam)\b", re.I)),
    ("frame_shape", re.compile(r"\b(?:arch(?:ed)?|oval|circle|scallop(?:ed)?|frameless|frame)\b", re.I)),
    ("filigree_style", re.compile(r"\b(?:filigree|mandala|botanical|art\s*deco|lace)\b", re.I)),
    ("layer_count", re.compile(r"\b(?:layers?|depth\s*planes?|simplify|15\s*layers?|16\s*layers?|14\s*layers?)\b", re.I)),
    ("palette", re.compile(r"(?:#[0-9A-Fa-f]{6}\b|\b(?:palette|color|colors|swatch|swatches|hearth|cardinal|aurora|nutcracker|terracotta|coastal|pastel|midnight|crimson|pine|gold|ivory|glitter|sparkl(?:ing|e)|shimmer|metallic|foil|vellum|red|green|white)\b)", re.I)),
    ("custom_text", re.compile(r"\b(?:text|plaque|banner|greeting|lettering|stencil|quote|merry\s+christmas|happy\s+\d+\w*)\b", re.I)),
    ("font_style", re.compile(r"\b(?:font|typeface|serif|storybook|retro|script|calligraph(?:y|ic)|clean\s*sans|art\s*deco\s*type)\b", re.I)),
    ("lettering_mode", re.compile(r"\b(?:appliqu[eé]\s*letters|loose\s*letters|stencil\s*cutout|stencil\s*letters)\b", re.I)),
    ("enable_pen_accents", re.compile(r"\b(?:joy\s*pen|pen\s+accents?|cut[-\s]?only|drawn\s+lines?|without\s+pen)\b", re.I)),
    ("allow_multipiece_applique", re.compile(r"\b(?:appliqu[eé]|multi[-\s]?piece|1[-\s]?piece|single[-\s]?piece)\b", re.I)),
    ("adaptation_fidelity", re.compile(r"\b(?:faithful|balanced|bold|fidelity|latitude|converter)\b", re.I)),
    ("ergonomics", re.compile(r"\b(?:gentle[-\s]*hands?|arthritis|low[-\s]*dexterity|zero[-\s]*tweezer|time\s*budget|30\s*min|45\s*min|60\s*min|evening\s+clock)\b", re.I)),
    ("heirloom", re.compile(r"\b(?:heirloom|dedication|engrav(?:e|ing)|colophon|keepsake\s+pocket|note\s+pocket|photo\s+pocket|inlay|family_dog|sleeping_cat|memorial_cardinal|nursery_moon|pine_crest)\b", re.I)),
)

_SPEC_CHANGE_TO_CONTROL: Dict[str, str] = {
    "size_preset": "size",
    "w_mm": "size",
    "h_mm": "size",
    "mode": "mode",
    "style_profile": "style_profile",
    "zone_foam_mm": "style_profile",
    "frame_shape": "frame_shape",
    "filigree_style": "filigree_style",
    "max_layers": "layer_count",
    "pack_theme": "palette",
    "custom_palette": "palette",
    "palette_locked": "palette",
    "palette_finishes": "palette",
    "custom_text": "custom_text",
    "font_style": "font_style",
    "lettering_mode": "lettering_mode",
    "enable_pen_accents": "enable_pen_accents",
    "allow_multipiece_applique": "allow_multipiece_applique",
    "adaptation_latitude": "adaptation_fidelity",
    "converter_id": "adaptation_fidelity",
    "ergonomic_preset": "ergonomics",
    "time_budget_min": "ergonomics",
    "heirloom_dedication": "heirloom",
    "heirloom_keepsake_pocket": "heirloom",
    "personal_inlay_motif": "heirloom",
}

_VAGUE_OPENER_RE = re.compile(
    r"^\s*(?:i\s+(?:want|would\s+like|wanna|need)\s+to\s+(?:make|create|design|build)|"
    r"i'?d\s+like\s+to\s+(?:make|create|design|build)|help\s+me\s+(?:make|design|create)|"
    r"let'?s\s+(?:make|design)|can\s+(?:we|you)\s+(?:make|design)|thinking\s+(?:of|about)|"
    r"maybe\s+(?:a|an)|ideas?\s+for|what\s+should)\b",
    re.I,
)
_FORMAT_STOPWORDS_RE = re.compile(
    r"\b(?:5\s*x\s*7|6\s*x\s*6|8\s*x\s*8|4\s*x\s*4|4in|5x7|6in|8x8|inch(?:es)?|mm|"
    r"shadow\s*box|shadowbox|card|holiday|christmas|xmas|led|light\s*box|lightbox|"
    r"die[-\s]?cut|cake\s*topper|ornament|arch(?:ed)?|oval|scallop(?:ed)?|frameless|frame|"
    r"layered|cardstock|paper|cut|craft|with|and|the|a|an|of|in|on|for|to|make|create|design|depict(?:ing)?)\b",
    re.I,
)


def _extract_hero_objects(
    prompt: str,
    spec_dict: Dict[str, Any],
    active_manifest: Optional[Dict[str, Any]] = None,
    adaptation_plan: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Extract clean, human-readable Guaranteed Hero Objects for checklist confirmation."""
    heroes: List[str] = []
    seen: set[str] = set()

    def _add(label: str) -> None:
        clean = re.sub(r"\s+", " ", str(label or "")).strip(" .,:;\"'")
        if not clean or len(clean) < 2:
            return
        low_c = clean.lower()
        if low_c in ("background", "base", "frame", "mat", "sky", "none", "shadowbox", "cardstock"):
            return
        titled = clean[0].upper() + clean[1:]
        if low_c not in seen:
            seen.add(low_c)
            heroes.append(titled[:48])

    plan = adaptation_plan
    if plan is None and isinstance(active_manifest, dict):
        plan = active_manifest.get("adaptation_plan") if isinstance(active_manifest.get("adaptation_plan"), dict) else None
    if isinstance(plan, dict):
        for item in (plan.get("hero_objects") or plan.get("focal_heroes") or []):
            if isinstance(item, dict):
                _add(str(item.get("name") or item.get("label") or ""))
            elif isinstance(item, str):
                _add(item)

    if not heroes and isinstance(active_manifest, dict):
        pa = active_manifest.get("perceptual_audit") if isinstance(active_manifest.get("perceptual_audit"), dict) else {}
        metrics = pa.get("metrics") if isinstance(pa.get("metrics"), dict) else {}
        fh = metrics.get("focal_heroes") if isinstance(metrics.get("focal_heroes"), dict) else {}
        for h in (fh.get("heroes") or []):
            if isinstance(h, dict) and h.get("name"):
                _add(str(h["name"]).replace("_", " "))

    if not heroes and prompt:
        cleaned = re.sub(
            r"^\s*(?:i\s+want\s+to\s+make|create|make|design|build|depict(?:ing)?|featuring|showing)\s+",
            "",
            prompt.strip(),
            flags=re.I,
        )
        cleaned = re.sub(
            r"\b(?:5\s*x\s*7|6\s*x\s*6|8\s*x\s*8|4\s*x\s*4|\d+\s*in(?:ch)?)\b",
            " ",
            cleaned,
            flags=re.I,
        )
        cleaned = re.sub(
            r"\b(?:christmas|holiday|festive|winter)?\s*(?:card\s+)?(?:shadow\s*box|shadowbox|light\s*box|cake\s*topper|ornament)\b",
            " ",
            cleaned,
            flags=re.I,
        )
        cleaned = re.sub(
            r"\bwith\s+(?:an?\s+)?(?:arch(?:ed)?|oval|scalloped|frameless)\s+frame\b",
            " ",
            cleaned,
            flags=re.I,
        )
        cleaned = re.sub(r"\b(?:with|and)\s+(?:custom\s+)?text\s+[\"'][^\"']+[\"']", " ", cleaned, flags=re.I)
        parts = re.split(r"(?:,|;|\band\b|\bwith\b|\bfeaturing\b|\bbeside\b|\babove\b|\bunder\b|\bin front of\b|\bframed by\b)", cleaned, flags=re.I)
        for part in parts:
            seg = re.sub(r"^\s*(?:a|an|the|two|three|some|bold|bright|cozy|warm|classic|grand)\s+", "", part.strip(), flags=re.I)
            seg = re.sub(r"^(?:a|an|the)\s+", "", seg, flags=re.I)
            words = [w for w in re.findall(r"[A-Za-z0-9']+", seg) if len(w) > 1]
            if not words:
                continue
            if all(w.lower() in ("frame", "arch", "arched", "oval", "scalloped", "square", "portrait", "palette") for w in words):
                continue
            _add(" ".join(words[:5]))
            if len(heroes) >= 5:
                break

    custom_txt = str((spec_dict or {}).get("custom_text") or "").strip()
    if custom_txt:
        _add(f'"{custom_txt}" Stencil Plaque')

    return heroes[:6]


def _detect_revealed_controls(
    message: str,
    spec_changes: List[str],
    spec_dict: Dict[str, Any],
    existing_revealed: Optional[List[str]] = None,
    dirty_controls: Optional[List[str]] = None,
    *,
    assistant_decision: str = "clarify",
    suggested_questions: Optional[List[Dict[str, Any]]] = None,
) -> List[str]:
    """Return ordered canonical control keys revealed so far in the progressive studio sidebar."""
    valid = set(_CONTROL_REGISTRY_KEYS)
    ordered: List[str] = []

    def _push(k: Optional[str]) -> None:
        if k and k in valid and k not in ordered:
            ordered.append(k)

    for k in (existing_revealed or []):
        _push(str(k).strip())
    for k in (dirty_controls or []):
        _push(str(k).strip())

    for ch in (spec_changes or []):
        ch_str = str(ch).strip()
        if ch_str in _SPEC_CHANGE_TO_CONTROL:
            _push(_SPEC_CHANGE_TO_CONTROL[ch_str])
        low_ch = ch_str.lower()
        for prefix, ctrl in (
            ("size", "size"),
            ("mode", "mode"),
            ("frame", "frame_shape"),
            ("filigree", "filigree_style"),
            ("layers", "layer_count"),
            ("palette", "palette"),
            ("custom ", "palette"),
            ("text", "custom_text"),
            ("removed greeting", "custom_text"),
            ("cut-only", "enable_pen_accents"),
            ("joy pen", "enable_pen_accents"),
            ("multi-piece", "allow_multipiece_applique"),
            ("1-piece", "allow_multipiece_applique"),
            ("contour", "style_profile"),
            ("style profile", "style_profile"),
            ("font", "font_style"),
            ("lettering", "lettering_mode"),
            ("converter", "adaptation_fidelity"),
        ):
            if prefix in low_ch:
                _push(ctrl)

    for ctrl_key, pat in _CONTROL_TRIGGER_PATTERNS:
        if pat.search(message or ""):
            _push(ctrl_key)

    for sq in (suggested_questions or []):
        if isinstance(sq, dict) and sq.get("control_key"):
            _push(str(sq["control_key"]))

    if assistant_decision in ("sketch_mockup", "iterate_mockup", "build_cut_files"):
        _push("size")
        _push("frame_shape")
        _push("palette")
        if spec_dict.get("custom_text"):
            _push("custom_text")
        if spec_dict.get("filigree_style") and spec_dict.get("filigree_style") != "none":
            _push("filigree_style")
        if spec_dict.get("mode") and spec_dict.get("mode") != "shadowbox_framed":
            _push("mode")
        if spec_dict.get("style_profile") and spec_dict.get("style_profile") != "classic":
            _push("style_profile")
        if spec_dict.get("font_style") and spec_dict.get("font_style") != "auto":
            _push("font_style")
        if spec_dict.get("lettering_mode") and spec_dict.get("lettering_mode") != "stencil_cutout":
            _push("lettering_mode")
        if assistant_decision == "build_cut_files":
            _push("layer_count")

    if assistant_decision == "clarify" and not ordered:
        _push("size")
        _push("frame_shape")
        _push("palette")

    return ordered


def _is_vague_open_ended_prompt(msg: str, has_explicit_action: bool) -> bool:
    """Distinguish open-ended/vague briefs (ask clarifying questions first) from rich descriptive prompts (sketch immediately)."""
    if has_explicit_action:
        return False
    clean = (msg or "").strip()
    if not clean:
        return True
    if _VAGUE_OPENER_RE.search(clean):
        return True
    if clean.endswith("?"):
        return True
    content_str = _FORMAT_STOPWORDS_RE.sub(" ", clean)
    content_words = [w for w in re.findall(r"[A-Za-z]{3,}", content_str)]
    return len(content_words) < 5


def _build_suggested_questions(
    stage_ctx: str,
    decision: str,
    spec_dict: Dict[str, Any],
    is_holiday: bool,
) -> List[Dict[str, Any]]:
    """Build 1-3 crisp clickable suggested-question chips bound to specific CraftSpec controls."""
    out: List[Dict[str, Any]] = []
    size_preset = str(spec_dict.get("size_preset") or "5x7")
    frame = str(spec_dict.get("frame_shape") or "none")
    has_pal = bool(spec_dict.get("custom_palette"))
    has_text = bool(spec_dict.get("custom_text"))

    if decision == "clarify":
        if size_preset == "5x7":
            out.append({
                "label": 'Try 6×6" Square + Oval',
                "message": 'Make it a 6x6" square with an oval frame',
                "control_key": "size",
                "spec_patch": {"size_preset": "6in", "w_mm": 152.4, "h_mm": 152.4, "frame_shape": "oval"},
                "run_tool": None,
            })
        else:
            out.append({
                "label": 'Use 5×7" Portrait + Arch',
                "message": 'Use a 5x7" portrait card with an arch frame',
                "control_key": "size",
                "spec_patch": {"size_preset": "5x7", "w_mm": 127.0, "h_mm": 177.8, "frame_shape": "arch"},
                "run_tool": None,
            })
        if not has_pal:
            pal_name = "Christmas Hearth" if is_holiday else "Coastal Breeze"
            pal_hexes = _CURATED_STUDIO_PALETTES["Christmas Hearth"] if is_holiday else ["#1B2A4A", "#2B6E7D", "#7FB3B0", "#EFE5CF", "#D96B52"]
            out.append({
                "label": f"Use {pal_name} palette",
                "message": f"Use the {pal_name} cardstock palette and sketch a concept mockup",
                "control_key": "palette",
                "spec_patch": {"custom_palette": pal_hexes, "pack_theme": "Custom_72_Swatch"},
                "run_tool": "generate_concept_mockup",
            })
        if not has_text:
            plaque_txt = "MERRY CHRISTMAS" if is_holiday else "HELLO WORLD"
            out.append({
                "label": f'Add "{plaque_txt}" plaque',
                "message": f'Add a single-piece "{plaque_txt}" stencil plaque',
                "control_key": "custom_text",
                "spec_patch": {"custom_text": plaque_txt},
                "run_tool": None,
            })
        return out[:3]

    if decision == "sketch_mockup" or stage_ctx == "source":
        if frame != "scalloped":
            out.append({
                "label": "Try Scalloped frame",
                "message": "Switch to a scalloped frame",
                "control_key": "frame_shape",
                "spec_patch": {"frame_shape": "scalloped"},
                "run_tool": None,
            })
        if not has_text and is_holiday:
            out.append({
                "label": 'Add "MERRY CHRISTMAS" plaque',
                "message": 'Include a "MERRY CHRISTMAS" stencil plaque',
                "control_key": "custom_text",
                "spec_patch": {"custom_text": "MERRY CHRISTMAS"},
                "run_tool": None,
            })
        out.append({
            "label": "Build Cricut Cut Files",
            "message": "Build the physical cut-ready shadow box and verify for Joy Xtra",
            "control_key": "layer_count",
            "spec_patch": None,
            "run_tool": "build_and_validate_shadowbox",
        })
        return out[:3]

    if stage_ctx == "adapted" or decision == "iterate_mockup":
        out.append({
            "label": "Build Cricut Cut Files",
            "message": "Build the physical cut-ready shadow box and verify for Joy Xtra",
            "control_key": "layer_count",
            "spec_patch": None,
            "run_tool": "build_and_validate_shadowbox",
        })
        out.append({
            "label": "Simplify to 8 layers",
            "message": "Simplify to 8 cardstock layers",
            "control_key": "layer_count",
            "spec_patch": {"max_layers": 8},
            "run_tool": "adapt_to_cardstock_plan",
        })
        return out[:3]

    out.append({
        "label": "Check Cricut cut readiness",
        "message": "Check if this is ready to cut on my Cricut Joy Xtra",
        "control_key": "layer_count",
        "spec_patch": None,
        "run_tool": "inspect_cut_readiness",
    })
    out.append({
        "label": "Try Mandala filigree",
        "message": "Add mandala lace filigree to the frame",
        "control_key": "filigree_style",
        "spec_patch": {"filigree_style": "mandala"},
        "run_tool": "fast_edit_layers",
    })
    return out[:3]


class ProjectStageRequest(BaseModel):
    stage: str = "source"
    project_id: Optional[str] = None
    spec: Optional[Dict[str, Any]] = None
    size_preset: Optional[str] = None
    sample_id: Optional[str] = None
    refinement_notes: str = ""
    iterative_notes: str = ""
    edit_prompt: str = ""
    layer_color_overrides: Optional[Dict[str, Optional[str]]] = None
    clear_layer_color_overrides: bool = False
    api_key: Optional[str] = None
    force_regenerate: bool = False
    region_annotations: Optional[List[Dict[str, Any]]] = None


def _size_preset_for_dims(w_mm: float, h_mm: float) -> str:
    """Map millimeter dimensions to a canonical SIZE_PRESETS_MM key or 'custom'."""
    for preset, (pw, ph) in SIZE_PRESETS_MM.items():
        if abs(float(w_mm) - pw) <= 1.5 and abs(float(h_mm) - ph) <= 1.5:
            return preset
    return "custom"


def _resolve_swatch_hex_by_name(raw_token: str) -> Optional[str]:
    """Resolve a hex string or natural cardstock color name into canonical '#RRGGBB'."""
    tok = (raw_token or "").strip()
    if not tok:
        return None
    try:
        return normalize_hex_color(tok)
    except ValueError:
        pass
    low = re.sub(r"\s+", " ", tok.lower()).strip(" .!?,;:")
    if low in _COLOR_ALIASES:
        return _COLOR_ALIASES[low]
    for name, hx in CARDSTOCK_72_SWATCHES:
        if name.lower() == low or low in name.lower():
            return hx.upper()
    for pack_items in CARDSTOCK_PACKS.values():
        for name, hx in pack_items:
            clean = name.replace("_", " ").lower()
            if clean == low or low in clean:
                return hx.upper()
    for alias, hx in _COLOR_ALIASES.items():
        if alias in low:
            return hx
    return None


def _infer_project_stage(manifest: Optional[Dict[str, Any]], pdir: Optional[Path] = None) -> str:
    """Return 'built', 'adapted', 'source', or 'none' for a project manifest."""
    if not isinstance(manifest, dict):
        return "none"
    files = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}
    if pdir is not None and _has_confined_regular_file(pdir, "state_masks.npz") and _has_confined_regular_file(pdir, "cricut_joy_xtra.svg"):
        return "built"
    if manifest.get("qa_overall") in ("PASS", "FAIL") or ("cricut_svg" in files and "preview_25d" in files):
        return "built"
    explicit = str(manifest.get("stage") or "").strip().lower()
    if explicit in ("source", "adapted", "built"):
        return explicit
    if "adapted_img" in files:
        return "adapted"
    if "source_img" in files:
        return "source"
    return "none"


def _normalize_draft_spec_dict(
    raw: Optional[Dict[str, Any]],
    *,
    fallback_prompt: str = "Cozy layered Christmas card shadow box",
) -> Tuple[CraftSpec, Dict[str, Any]]:
    """Build and validate a normalized CraftSpec + JSON-safe dict with size_preset included."""
    if raw is not None and not isinstance(raw, dict):
        raise ValueError("spec must be a JSON object or null.")
    src = dict(raw) if isinstance(raw, dict) else {}
    size_preset = str(src.get("size_preset") or "").strip()
    if size_preset in SIZE_PRESETS_MM and (src.get("w_mm") is None or src.get("h_mm") is None):
        if src.get("w_mm") is None:
            src["w_mm"] = SIZE_PRESETS_MM[size_preset][0]
        if src.get("h_mm") is None:
            src["h_mm"] = SIZE_PRESETS_MM[size_preset][1]
    elif size_preset in SIZE_PRESETS_MM and src.get("_apply_size_preset"):
        src["w_mm"], src["h_mm"] = SIZE_PRESETS_MM[size_preset]

    raw_prompt_in = src.get("prompt")
    if raw_prompt_in is not None and not isinstance(raw_prompt_in, str):
        raise ValueError("prompt must be a string.")
    prompt_val = str(raw_prompt_in or "").strip() or (fallback_prompt or "")[:MAX_PROMPT_LEN]
    mode_val = str(src.get("mode") or "shadowbox_framed").strip()
    if mode_val not in VALID_MODES:
        mode_val = "shadowbox_framed"

    def _req_float(key: str, default: float) -> float:
        if key not in src:
            return default
        val = src[key]
        if val is None or isinstance(val, bool):
            raise ValueError(f"{key} must be a finite positive number.")
        try:
            fval = float(val)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{key} must be a finite positive number.") from exc
        if not math.isfinite(fval):
            raise ValueError(f"{key} must be a finite positive number.")
        return fval

    def _req_int(key: str, default: int) -> int:
        if key not in src:
            return default
        val = src[key]
        if val is None or isinstance(val, bool):
            raise ValueError(f"{key} must be an integer.")
        if isinstance(val, float) and (not math.isfinite(val) or not val.is_integer()):
            raise ValueError(f"{key} must be an integer.")
        try:
            return int(val)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{key} must be an integer.") from exc

    w_mm = _req_float("w_mm", 127.0)
    h_mm = _req_float("h_mm", 177.8)
    frame_val = src.get("frame_shape", "arch")
    if frame_val not in (*VALID_FRAMES, None, ""):
        frame_val = "arch"
    filigree_val = str(src.get("filigree_style") or "none")
    if filigree_val not in (*VALID_FILIGREE, ""):
        filigree_val = "none"
    pack_val = str(src.get("pack_theme") or "Custom_72_Swatch")
    if pack_val not in VALID_PACKS:
        pack_val = "Custom_72_Swatch"
    max_layers_val = max(MIN_LAYERS, min(MAX_LAYERS, _req_int("max_layers", 10)))
    conv_val = str(src.get("converter_id") or "semantic_adaptation")
    valid_convs = {c["id"] for c in list_converters()}
    if conv_val not in valid_convs:
        conv_val = "semantic_adaptation" if "semantic_adaptation" in valid_convs else "v8_peel_hardened"
    lat_val = str(src.get("adaptation_latitude") or "balanced").strip().lower()
    if lat_val not in ("faithful", "balanced", "bold"):
        lat_val = "balanced"
    custom_pal = None
    if src.get("custom_palette"):
        try:
            custom_pal = _parse_custom_palette_input(src.get("custom_palette"))
        except ValueError:
            custom_pal = None
    pal_locked = bool(src.get("palette_locked", False)) and bool(custom_pal and len(custom_pal) >= 2)
    pal_finishes = normalize_palette_finishes(src.get("palette_finishes"))
    style_val = str(src.get("style_profile") or "classic").strip().lower()
    if style_val not in VALID_STYLE_PROFILES:
        style_val = "classic"
    raw_zf = src.get("zone_foam_mm")
    if raw_zf is None:
        z_foam = DEFAULT_ZONE_FOAM_MM
    elif isinstance(raw_zf, bool):
        raise ValueError("zone_foam_mm must be a finite number, got bool.")
    else:
        try:
            z_foam = float(raw_zf)
        except (TypeError, ValueError, OverflowError):
            z_foam = DEFAULT_ZONE_FOAM_MM
        if not math.isfinite(z_foam):
            raise ValueError(f"zone_foam_mm must be a finite number, got {raw_zf!r}.")
    z_foam = max(0.25, min(2.50, z_foam))
    font_val = str(src.get("font_style") or "auto").strip().lower()
    if font_val not in VALID_FONT_STYLES:
        font_val = "auto"
    allow_mp = bool(src.get("allow_multipiece_applique", False))
    let_val = str(src.get("lettering_mode") or "stencil_cutout").strip().lower()
    if let_val not in VALID_LETTERING_MODES:
        let_val = "stencil_cutout"
    if let_val == "applique_letters" and not allow_mp:
        let_val = "stencil_cutout"
    swarm_p = max(1, min(4, _req_int("swarm_personas", 3)))
    max_r = max(1, min(4, _req_int("max_orchestration_rounds", 3)))
    raw_text = src.get("custom_text")
    if raw_text is not None and not isinstance(raw_text, str):
        raise ValueError("custom_text must be a string or null.")
    clean_text = str(raw_text).strip() if isinstance(raw_text, str) and raw_text.strip() else None
    raw_notes = src.get("adaptation_notes")
    if raw_notes is not None and not isinstance(raw_notes, str):
        raise ValueError("adaptation_notes must be a string.")

    ergo_val = str(src.get("ergonomic_preset") or "standard").strip().lower()
    if ergo_val not in VALID_ERGONOMIC_PRESETS:
        ergo_val = "standard"
    raw_tbud = src.get("time_budget_min")
    tbud_val: Optional[int] = None
    if raw_tbud is not None and raw_tbud != "":
        if isinstance(raw_tbud, bool):
            raise ValueError("time_budget_min cannot be a boolean.")
        try:
            cand_tb = int(raw_tbud)
            if cand_tb in VALID_TIME_BUDGETS_MIN:
                tbud_val = cand_tb
        except (TypeError, ValueError, OverflowError):
            tbud_val = None
    raw_hded = src.get("heirloom_dedication")
    if raw_hded is not None and not isinstance(raw_hded, str):
        raise ValueError("heirloom_dedication must be a string or null.")
    hded_val = str(raw_hded).strip()[:MAX_HEIRLOOM_DEDICATION_LEN] if isinstance(raw_hded, str) and str(raw_hded).strip() else None
    hpock_val = bool(src.get("heirloom_keepsake_pocket", False))
    raw_inlay = str(src.get("personal_inlay_motif") or "none").strip().lower().replace("-", "_").replace(" ", "_")
    _inlay_aliases = {
        "dog": "family_dog",
        "paw": "family_dog",
        "puppy": "family_dog",
        "cat": "sleeping_cat",
        "kitty": "sleeping_cat",
        "kitten": "sleeping_cat",
        "cardinal": "memorial_cardinal",
        "bird": "memorial_cardinal",
        "heart": "memorial_cardinal",
        "moon": "nursery_moon",
        "star": "nursery_moon",
        "crown": "nursery_moon",
        "pine": "pine_crest",
        "pine_tree": "pine_crest",
        "tree": "pine_crest",
        "mountain": "pine_crest",
        "snowflake": "pine_crest",
    }
    inlay_val = _inlay_aliases.get(raw_inlay, raw_inlay)
    if inlay_val not in VALID_PERSONAL_INLAY_MOTIFS:
        inlay_val = "none"

    base_spec = validate_and_normalize_spec(
        CraftSpec(
            prompt=prompt_val,
            mode=mode_val,
            w_mm=w_mm,
            h_mm=h_mm,
            frame_shape=frame_val,
            filigree_style=filigree_val,
            pack_theme=pack_val,
            max_layers=max_layers_val,
            custom_text=clean_text,
            converter_id=conv_val,
            adaptation_latitude=lat_val,
            allow_multipiece_applique=allow_mp,
            enable_pen_accents=bool(src.get("enable_pen_accents", False)),
            use_semantic_adaptation=bool(src.get("use_semantic_adaptation", True)),
            custom_palette=custom_pal,
            palette_locked=pal_locked,
            palette_finishes=pal_finishes,
            style_profile=style_val,
            zone_foam_mm=z_foam,
            font_style=font_val,
            lettering_mode=let_val,
            ergonomic_preset=ergo_val,
            time_budget_min=tbud_val,
            heirloom_dedication=hded_val,
            heirloom_keepsake_pocket=hpock_val,
            personal_inlay_motif=inlay_val,
            layer_color_overrides=src.get("layer_color_overrides"),
            adaptation_notes=str(src.get("adaptation_notes") or ""),
            swarm_personas=swarm_p,
            medium_autonomy=bool(src.get("medium_autonomy", True)),
            max_orchestration_rounds=max_r,
        )
    )
    spec, _ = apply_maker_spec_constraints(base_spec)
    out_dict = spec.to_dict()
    out_dict["size_preset"] = _size_preset_for_dims(spec.w_mm, spec.h_mm)
    return spec, out_dict


def _extract_json_payload(raw_text: str) -> Optional[Dict[str, Any]]:
    """Extract the first JSON object from a Gemini text response cleanly."""
    txt = (raw_text or "").strip()
    if not txt:
        return None
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    try:
        obj = json.loads(txt)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        pass
    start = txt.find("{")
    end = txt.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(txt[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except ValueError:
            return None
    return None


_VM_FINDING_SEV_RANK: Dict[str, int] = {"ERROR": 0, "WARN": 1, "INFO": 2}


def _summarize_virtual_cricut_report(
    report_dict: Dict[str, Any],
    *,
    fallback_cut_min: float = 0.0,
) -> Dict[str, Any]:
    """Build a compact UI/API summary dict from a full VirtualCutReport dict."""
    metrics = report_dict.get("metrics") if isinstance(report_dict.get("metrics"), dict) else {}
    mstats = report_dict.get("machine_stats") if isinstance(report_dict.get("machine_stats"), dict) else {}
    raw_findings = report_dict.get("findings") if isinstance(report_dict.get("findings"), list) else []

    if "outer_before_inner_count" in metrics:
        cut_order_ok = int(metrics.get("outer_before_inner_count") or 0) == 0
    elif "cut_order_ok" in report_dict:
        cut_order_ok = bool(report_dict.get("cut_order_ok"))
    else:
        cut_order_ok = not any(
            isinstance(f, dict) and str(f.get("code") or "").startswith("VM_CUT_ORDER_")
            for f in raw_findings
        )

    if "confetti_severe_count" in metrics or "confetti_warn_count" in metrics:
        confetti_count = int(metrics.get("confetti_severe_count") or 0) + int(metrics.get("confetti_warn_count") or 0)
    else:
        confetti_count = int(report_dict.get("confetti_count") or 0)

    est_cut_raw = mstats.get("est_cut_min", metrics.get("est_cut_min", report_dict.get("est_cut_min", fallback_cut_min)))
    est_cut_min = round(float(est_cut_raw if est_cut_raw is not None else fallback_cut_min), 1)
    warning_count = int(report_dict.get("warn_count", report_dict.get("warning_count", 0)) or 0)
    error_count = int(report_dict.get("error_count", 0) or 0)
    trust_score = round(float(report_dict.get("trust_score", 0.0) or 0.0), 1)

    sorted_findings = sorted(
        (f for f in raw_findings if isinstance(f, dict)),
        key=lambda f: _VM_FINDING_SEV_RANK.get(str(f.get("severity") or "INFO").upper(), 3),
    )
    top_findings = [
        {
            "code": str(f.get("code") or ""),
            "severity": str(f.get("severity") or "INFO"),
            "layer_id": str(f.get("layer_id") or ""),
            "message": str(f.get("message") or ""),
        }
        for f in sorted_findings[:3]
    ]
    if not top_findings and isinstance(report_dict.get("top_findings"), list):
        top_findings = [f for f in report_dict["top_findings"][:3] if isinstance(f, dict)]

    return {
        "passed": bool(report_dict.get("passed", False)),
        "trust_score": trust_score,
        "error_count": error_count,
        "warning_count": warning_count,
        "cut_order_ok": cut_order_ok,
        "confetti_count": confetti_count,
        "est_cut_min": est_cut_min,
        "top_findings": top_findings,
    }


def _load_or_run_virtual_cricut_vm(pdir: Path, manifest: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Reuse fresh cached virtual_cricut_audit.json or lazily simulate the Joy Xtra VM and persist it."""
    if not _has_confined_regular_file(pdir, "cricut_joy_xtra.svg"):
        return None

    base = pdir.resolve()
    svg_path = (base / "cricut_joy_xtra.svg").resolve()
    svg_bytes = svg_path.read_bytes()
    svg_sha256 = hashlib.sha256(svg_bytes).hexdigest()
    svg_mtime_ns = svg_path.stat().st_mtime_ns
    fallback_cut_min = float(manifest.get("est_cut_min", 0.0) or 0.0)

    cache_raw = base / "virtual_cricut_audit.json"
    if not cache_raw.is_symlink() and cache_raw.is_file():
        cache_path = cache_raw.resolve()
        if cache_path.parent == base and cache_path.is_relative_to(base):
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and isinstance(cached.get("passed"), bool):
                    cached_sha = cached.get("_svg_sha256") or cached.get("svg_sha256")
                    is_fresh = (
                        str(cached_sha) == svg_sha256
                        if cached_sha
                        else cache_path.stat().st_mtime_ns >= svg_mtime_ns
                    )
                    if is_fresh:
                        return _summarize_virtual_cricut_report(cached, fallback_cut_min=fallback_cut_min)
            except (OSError, ValueError):
                pass

    # Lazy function-local import keeps server.app top-level runtime isolated from vendor/concepts monoliths.
    from concepts import quality_gate

    allow_mp: List[int] = []
    for entry in (manifest.get("multipiece_layers") or []):
        if isinstance(entry, dict) and entry.get("layer_idx") is not None:
            try:
                allow_mp.append(int(entry["layer_idx"]))
            except (TypeError, ValueError):
                pass
        elif isinstance(entry, int):
            allow_mp.append(entry)

    spec_dict = manifest.get("spec") if isinstance(manifest.get("spec"), dict) else {}
    pinned_tail = (
        1
        if str(spec_dict.get("mode") or "") in ("diecut_cake_topper", "diecut_ornament")
        and bool(str(spec_dict.get("custom_text") or "").strip())
        else 0
    )

    vm_report = quality_gate.simulate_virtual_cricut(
        svg_path,
        allow_multipiece_layers=allow_mp or None,
        pinned_tail=pinned_tail,
        run_wasm=False,
    )
    report_dict = json_safe(vm_report.to_dict())
    report_dict["_svg_sha256"] = svg_sha256

    if not cache_raw.is_symlink():
        tmp_path = base / f"._vm_audit_{uuid.uuid4().hex[:8]}.tmp"
        try:
            tmp_path.write_text(json.dumps(report_dict, indent=2), encoding="utf-8")
            tmp_path.replace(cache_raw)
        except OSError:
            logger.debug("Could not persist virtual_cricut_audit.json in %s", base)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    return _summarize_virtual_cricut_report(report_dict, fallback_cut_min=fallback_cut_min)


def _build_readiness_report(project_id: str) -> Dict[str, Any]:
    """Assemble cut-readiness metrics, severe-defect gates, 10-point QA summary, Virtual Cricut VM audit, and Cricut bridge status (NEVER triggers Go)."""
    pdir = validate_project_dir(PROJECTS_DIR, project_id)
    manifest = store_load_manifest(PROJECTS_DIR, project_id)
    stage = _infer_project_stage(manifest, pdir)
    qa_checks = manifest.get("qa_checks") if isinstance(manifest.get("qa_checks"), dict) else {}
    failed_checks = [k for k, v in qa_checks.items() if not v]
    perceptual = manifest.get("perceptual_audit") if isinstance(manifest.get("perceptual_audit"), dict) else None
    if perceptual is None:
        perceptual = _load_confined_perceptual_audit(pdir)
    severe_defects = _extract_severe_defects(manifest, pdir)
    bridge: Dict[str, Any]
    try:
        bridge = _format_bridge_status(cricut_bridge.get_bridge_status())
    except Exception:
        bridge = {"bridge_ready": False, "design_space_running": False, "active_machine": None}
    spec = manifest.get("spec") if isinstance(manifest.get("spec"), dict) else {}
    pen_layers = int(manifest.get("pen_layers", 0) or 0)
    cut_only = pen_layers == 0 and not bool(spec.get("enable_pen_accents", False))
    vm_summary = _load_or_run_virtual_cricut_vm(pdir, manifest)
    vm_passed = vm_summary.get("passed") if isinstance(vm_summary, dict) else None
    ready_to_cut = _compute_ready_to_cut(stage, manifest, severe_defects, vm_passed)
    return {
        "project_id": project_id,
        "stage": stage,
        "ready_to_cut": ready_to_cut,
        "severe_defects": severe_defects,
        "severe_defect_count": len(severe_defects),
        "qa_score": str(manifest.get("qa_score") or "pending"),
        "qa_overall": str(manifest.get("qa_overall") or "DRAFT"),
        "failed_checks": failed_checks,
        "wasm_pass": bool(manifest.get("wasm_pass", False)),
        "virtual_cricut_vm": vm_summary,
        "layers": int(manifest.get("layers", 0) or 0),
        "mats": int(manifest.get("mats", 0) or 0),
        "pen_layers": pen_layers,
        "cut_only": cut_only,
        "svg_kb": float(manifest.get("svg_kb", 0.0) or 0.0),
        "est_cut_min": float(manifest.get("est_cut_min", 0.0) or 0.0),
        "est_cost_usd": float(manifest.get("est_cost_usd", 0.0) or 0.0),
        "compiled_w_mm": manifest.get("compiled_w_mm"),
        "compiled_h_mm": manifest.get("compiled_h_mm"),
        "perceptual_audit": perceptual,
        "bridge": {
            "bridge_ready": bool(bridge.get("bridge_ready")),
            "design_space_running": bool(bridge.get("design_space_running")),
            "active_machine": bridge.get("active_machine"),
        },
    }


def _describe_spec_brief(spec_dict: Dict[str, Any]) -> str:
    """Format a human-friendly 1-line craft spec summary."""
    sp_preset = str(spec_dict.get("size_preset") or _size_preset_for_dims(spec_dict.get("w_mm", 127.0), spec_dict.get("h_mm", 177.8)))
    size_lbl = {
        "5x7": '5×7" Card',
        "6in": '6×6" Square',
        "8x8": '8×8" Display',
        "4in": '4" Ornament',
    }.get(sp_preset, f"{float(spec_dict.get('w_mm', 127.0)):.0f}×{float(spec_dict.get('h_mm', 177.8)):.0f} mm")
    mode_lbl = {
        "shadowbox_framed": "Framed Shadow Box",
        "photo_shadowbox": "Photo Shadow Box",
        "led_lightbox": "Backlit LED Lightbox",
        "diecut_cake_topper": "Die-Cut Cake Topper",
        "diecut_ornament": "Die-Cut Ornament",
    }.get(str(spec_dict.get("mode") or "shadowbox_framed"), "Shadow Box")
    frame = spec_dict.get("frame_shape")
    frame_lbl = f"{str(frame).title()} frame" if frame and frame != "none" else "Frameless"
    cut_lbl = "Joy Pen accents" if spec_dict.get("enable_pen_accents") else "Cut-Only"
    return f"{size_lbl} · {mode_lbl} · {frame_lbl} · {spec_dict.get('max_layers', 10)} layers · {cut_lbl}"


def _build_stage_quick_replies(stage: str, spec_dict: Dict[str, Any], is_holiday: bool) -> List[Dict[str, Any]]:
    """Build 3-4 contextual, non-mechanical next-step suggestions for the assistant stream."""
    replies: List[Dict[str, Any]] = []
    frame = str(spec_dict.get("frame_shape") or "none")
    size_preset = str(spec_dict.get("size_preset") or "5x7")
    has_pal = bool(spec_dict.get("custom_palette"))

    if stage == "none":
        replies.append({
            "label": "Sketch concept mockup",
            "message": "Sketch a concept mockup with these details",
            "run_tool": "generate_concept_mockup",
        })
        if is_holiday and not has_pal:
            replies.append({
                "label": "Use Christmas Hearth palette",
                "message": "Use a warm Christmas Hearth cardstock palette (Forest Pine, Crimson, Warm Ivory, Mustard Gold, Espresso, Midnight Navy)",
                "spec_patch": {"custom_palette": _CURATED_STUDIO_PALETTES["Christmas Hearth"], "pack_theme": "Custom_72_Swatch"},
            })
        if size_preset == "5x7":
            replies.append({
                "label": 'Try 6×6" Square + Oval',
                "message": 'Switch to a 6x6" square format with an oval frame',
                "spec_patch": {"size_preset": "6in", "w_mm": 152.4, "h_mm": 152.4, "frame_shape": "oval"},
            })
        else:
            replies.append({
                "label": 'Switch to 5×7" Card + Arch',
                "message": 'Switch to a 5x7" portrait card with an arch frame',
                "spec_patch": {"size_preset": "5x7", "w_mm": 127.0, "h_mm": 177.8, "frame_shape": "arch"},
            })
        if is_holiday and not spec_dict.get("custom_text"):
            replies.append({
                "label": 'Add "MERRY CHRISTMAS" plaque',
                "message": 'Include a clean "MERRY CHRISTMAS" greeting plaque',
                "spec_patch": {"custom_text": "MERRY CHRISTMAS"},
            })
        elif frame == "arch":
            replies.append({
                "label": "Try Scalloped frame",
                "message": "Switch to a scalloped frame",
                "spec_patch": {"frame_shape": "scalloped"},
            })
    elif stage == "source":
        replies.append({
            "label": "See flat cardstock layers",
            "message": "Translate this mockup into a flat cardstock layer plan",
            "run_tool": "adapt_to_cardstock_plan",
        })
        if is_holiday:
            replies.append({
                "label": "Add warm glowing candles",
                "message": "Add two warm glowing pillar candles and bolder festive accents",
                "run_tool": "generate_concept_mockup",
            })
        else:
            replies.append({
                "label": "Refine the composition",
                "message": "Simplify the background and make the main focal subject bolder",
                "run_tool": "generate_concept_mockup",
            })
        replies.append({
            "label": "Build cut-ready SVG now",
            "message": "Looks great — build the physical cut-ready shadow box and verify for Joy Xtra",
            "run_tool": "build_and_validate_shadowbox",
        })
    elif stage == "adapted":
        replies.append({
            "label": "Build cut-ready shadow box",
            "message": "Build the physical cuttable layers and run Cricut Joy Xtra certification",
            "run_tool": "build_and_validate_shadowbox",
        })
        replies.append({
            "label": "Bolder foreground contrast",
            "message": "Simplify smaller details and give the focal foreground bolder cardstock contrast",
            "run_tool": "adapt_to_cardstock_plan",
        })
        if not has_pal and is_holiday:
            replies.append({
                "label": "Try Christmas Hearth swatches",
                "message": "Re-adapt using the Christmas Hearth cardstock swatches",
                "spec_patch": {"custom_palette": _CURATED_STUDIO_PALETTES["Christmas Hearth"]},
                "run_tool": "adapt_to_cardstock_plan",
            })
        else:
            replies.append({
                "label": "Adjust original artwork",
                "message": "Re-sketch the concept artwork with cleaner silhouettes",
                "run_tool": "generate_concept_mockup",
            })
    else:  # built
        alt_frame = "oval" if frame != "oval" else "scalloped"
        replies.append({
            "label": f"Try {alt_frame.title()} frame + Mandala",
            "message": f"Switch frame to {alt_frame} with mandala filigree",
            "run_tool": "fast_edit_layers",
        })
        replies.append({
            "label": "Check Cricut cut readiness",
            "message": "Check if this is ready to cut on my Cricut Joy Xtra",
            "run_tool": "inspect_cut_readiness",
        })
        replies.append({
            "label": "Re-adapt flat cardstock plan",
            "message": "Try again from the cardstock plan with bolder foreground depth",
            "run_tool": "adapt_to_cardstock_plan",
        })
        if int(spec_dict.get("max_layers", 10)) >= 9:
            replies.append({
                "label": "Simplify to 8 layers",
                "message": "Simplify to 8 layers for a faster cut",
                "run_tool": "fast_edit_layers",
            })
    return replies[:4]


_FINISH_HUMAN_LABELS: Dict[str, str] = {
    "matte": "Matte",
    "glitter": "Glitter",
    "shimmer": "Shimmer",
    "metallic_foil": "Metallic Foil",
    "vellum": "Vellum",
}


def _format_palette_finish_ack(spec_dict: Dict[str, Any]) -> str:
    """Format an explicit acknowledgment of locked cardstock colors and finishes."""
    pal = spec_dict.get("custom_palette") if isinstance(spec_dict.get("custom_palette"), list) else []
    finishes = spec_dict.get("palette_finishes") if isinstance(spec_dict.get("palette_finishes"), dict) else {}
    if not pal:
        return ""
    items: List[str] = []
    for hx in pal:
        canon = str(hx).strip().upper()
        name = swatch_name_for_hex(canon) or canon
        fin_key = normalize_paper_finish(finishes.get(canon, "matte"))
        fin_lbl = _FINISH_HUMAN_LABELS.get(fin_key, fin_key.title())
        items.append(f"{fin_lbl} {name} ({canon})")
    if bool(spec_dict.get("palette_locked")):
        return f" Strictly locked to your {len(items)} cardstock swatches & finishes: **{', '.join(items)}**."
    return f" Using cardstock finishes: **{', '.join(items)}**."


def _offline_chat_router(
    message: str,
    stage_ctx: str,
    draft_spec_in: Optional[Dict[str, Any]],
    active_manifest: Optional[Dict[str, Any]],
    sample_id: Optional[str] = None,
    dirty_controls: Optional[List[str]] = None,
    revealed_controls: Optional[List[str]] = None,
    region_annotations: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Deterministic paper-craft studio assistant router & intent parser (works 100% offline)."""
    from concepts import prompt_brief

    msg = (message or "").strip()[:MAX_PROMPT_LEN]
    norm_regions = normalize_region_annotations(region_annotations)
    commented_regions = [r for r in norm_regions if r.get("comment")]
    if not commented_regions and norm_regions and msg:
        norm_regions[0] = {**norm_regions[0], "comment": msg}
        commented_regions = [norm_regions[0]]
    low = msg.lower()
    dirty_set = {str(x).strip() for x in (dirty_controls or []) if str(x).strip()}
    base_raw = dict(draft_spec_in) if isinstance(draft_spec_in, dict) else {}
    if active_manifest and isinstance(active_manifest.get("spec"), dict) and not base_raw:
        base_raw = dict(active_manifest["spec"])

    # Determine whether this message introduces/updates the core creative subject
    spec_changes: List[str] = []
    has_existing_prompt = bool(str(base_raw.get("prompt") or "").strip())
    prev_custom_text = str(base_raw.get("custom_text") or "").strip()

    # Check explicit layer-color swap first (e.g. "Swap layer 4 to Espresso")
    layer_swap_overrides: Dict[str, str] = {}
    for m_sw in _LAYER_SWAP_RE.finditer(msg):
        raw_idx = int(m_sw.group(1))
        resolved_hex = _resolve_swatch_hex_by_name(m_sw.group(2))
        if resolved_hex and 0 <= raw_idx < MAX_LAYERS:
            layer_swap_overrides[str(raw_idx)] = resolved_hex

    # Parse spec fields from natural language without clobbering existing prompt on short commands
    parsed_muts: Dict[str, Any] = {}
    try:
        parsed_muts = prompt_brief.parse_edit(msg)
    except ValueError:
        parsed_muts = {}

    if stage_ctx == "none" and not has_existing_prompt:
        parsed_init = prompt_brief.parse_user_prompt(msg)
        base_raw.setdefault("prompt", msg)
        if "mode" not in dirty_set:
            base_raw["mode"] = parsed_init["mode"]
        if "size" not in dirty_set:
            base_raw["w_mm"] = parsed_init["w_mm"]
            base_raw["h_mm"] = parsed_init["h_mm"]
        if "frame_shape" not in dirty_set:
            base_raw["frame_shape"] = parsed_init["frame_shape"]
        if "filigree_style" not in dirty_set:
            base_raw["filigree_style"] = parsed_init["filigree_style"]
        if "palette" not in dirty_set:
            base_raw["pack_theme"] = parsed_init["pack_theme"]
        if "layer_count" not in dirty_set:
            base_raw["max_layers"] = parsed_init["target_layers"]
        if "custom_text" not in dirty_set and parsed_init.get("custom_text"):
            base_raw["custom_text"] = parsed_init["custom_text"]
        spec_changes.append("captured scene brief")
    else:
        if not has_existing_prompt:
            base_raw["prompt"] = msg

    # Apply explicit spec mutations from message
    if parsed_muts.get("mode"):
        base_raw["mode"] = parsed_muts["mode"]
        spec_changes.append(f"mode -> {parsed_muts['mode'].replace('_', ' ')}")
    if parsed_muts.get("w_mm") is not None and parsed_muts.get("h_mm") is not None:
        base_raw["w_mm"] = float(parsed_muts["w_mm"])
        base_raw["h_mm"] = float(parsed_muts["h_mm"])
        base_raw["size_preset"] = parsed_muts.get("size_preset") or _size_preset_for_dims(
            float(parsed_muts["w_mm"]), float(parsed_muts["h_mm"])
        )
        spec_changes.append(f"size -> {base_raw['size_preset']}")
    if parsed_muts.get("frame_shape") is not None:
        base_raw["frame_shape"] = None if parsed_muts["frame_shape"] == "none" else parsed_muts["frame_shape"]
        spec_changes.append(f"frame -> {parsed_muts['frame_shape']}")
    if parsed_muts.get("filigree_style") is not None:
        base_raw["filigree_style"] = parsed_muts["filigree_style"]
        spec_changes.append(f"filigree -> {parsed_muts['filigree_style']}")
    if parsed_muts.get("pack_theme"):
        pack_label = parsed_muts["pack_theme"].replace("_", " ").lower()
        if not (base_raw.get("custom_palette") and pack_label not in low):
            base_raw["pack_theme"] = parsed_muts["pack_theme"]
            spec_changes.append(f"palette -> {parsed_muts['pack_theme'].replace('_', ' ')}")
    if parsed_muts.get("max_layers_budget") is not None:
        val = max(MIN_LAYERS, min(MAX_LAYERS, int(parsed_muts["max_layers_budget"])))
        base_raw["max_layers"] = val
        spec_changes.append(f"layers -> {val}")
    elif parsed_muts.get("layers_delta") is not None:
        cur_l = int(base_raw.get("max_layers", 10))
        val = max(MIN_LAYERS, min(MAX_LAYERS, cur_l + int(parsed_muts["layers_delta"])))
        base_raw["max_layers"] = val
        spec_changes.append(f"layers -> {val}")
    if parsed_muts.get("clear_text"):
        base_raw["custom_text"] = None
        spec_changes.append("removed greeting text")
    elif parsed_muts.get("replace_text"):
        base_raw["custom_text"] = parsed_muts["replace_text"]
        spec_changes.append(f'text -> "{parsed_muts["replace_text"]}"')
    if parsed_muts.get("converter_id"):
        base_raw["converter_id"] = parsed_muts["converter_id"]
        spec_changes.append(f"converter -> {parsed_muts['converter_id']}")

    # Style profile, font style & lettering mode recognition
    if re.search(r"\bcontour[-\s]*relief\b", msg, re.I):
        base_raw["style_profile"] = "contour_relief"
        spec_changes.append("style_profile -> contour_relief")
    elif re.search(r"\bclassic\s+(?:style|profile)\b", msg, re.I):
        base_raw["style_profile"] = "classic"
        spec_changes.append("style_profile -> classic")
    for fn_re, fn_val in (
        (r"\bclassic\s+serif\b|\bserif\b", "classic_serif"),
        (r"\bstorybook(?:\s+display)?\b", "storybook_display"),
        (r"\bretro(?:\s+rounded)?\b", "retro_rounded"),
        (r"\bart\s*deco\s+(?:font|type|lettering)\b", "art_deco"),
        (r"\bscript(?:\s+bold)?\b|\bcalligraph(?:y|ic)\b", "script_bold"),
        (r"\bclean\s+sans\b|\bsans\s+serif\b", "clean_sans"),
    ):
        if re.search(fn_re, msg, re.I):
            base_raw["font_style"] = fn_val
            spec_changes.append(f"font -> {fn_val}")
            break
    if re.search(r"\b(?:appliqu[eé]|loose)\s+letters?\b", msg, re.I):
        base_raw["allow_multipiece_applique"] = True
        base_raw["lettering_mode"] = "applique_letters"
        spec_changes.append("lettering -> applique_letters")
    elif re.search(r"\bstencil\s*(?:cutout|letters?)\b", msg, re.I):
        base_raw["lettering_mode"] = "stencil_cutout"
        spec_changes.append("lettering -> stencil_cutout")

    # Pen & appliqué & holiday palette recognition
    if _PEN_OFF_RE.search(msg):
        base_raw["enable_pen_accents"] = False
        spec_changes.append("cut-only (no pen swap)")
    elif _PEN_ON_RE.search(msg):
        base_raw["enable_pen_accents"] = True
        spec_changes.append("Joy Pen accents enabled")

    if _APPLIQUE_ON_RE.search(msg):
        base_raw["allow_multipiece_applique"] = True
        spec_changes.append("multi-piece flat-glued appliqué enabled")
    elif _APPLIQUE_OFF_RE.search(msg):
        base_raw["allow_multipiece_applique"] = False
        spec_changes.append("1-piece sheets")

    maker_nl_patch, maker_nl_changes = parse_maker_suite_nl_patch(msg)
    if maker_nl_patch:
        base_raw.update(maker_nl_patch)
        spec_changes.extend(maker_nl_changes)
        ded_str = str(maker_nl_patch.get("heirloom_dedication") or "").strip().upper()
        cur_txt = str(base_raw.get("custom_text") or "").strip().upper()
        if (
            ded_str
            and not prev_custom_text
            and cur_txt == ded_str
            and not re.search(r"\b(?:banner|plaque|greeting|front\s+text|stencil|lettering|sign)\b", msg, re.I)
        ):
            base_raw["custom_text"] = None

    # Detect constrained colors/finishes, curated holiday palettes, or explicit hex colors in message
    parsed_pal = parse_limited_palette_and_finishes(msg)
    detected_limited_palette = False
    explicit_hexes = re.findall(r"#[0-9A-Fa-f]{6}", msg)
    if parsed_pal.get("colors") and len(parsed_pal["colors"]) >= 2:
        base_raw["custom_palette"] = list(parsed_pal["colors"])
        base_raw["palette_locked"] = bool(parsed_pal.get("palette_locked"))
        base_raw["palette_finishes"] = dict(parsed_pal.get("palette_finishes") or {})
        base_raw["pack_theme"] = "Custom_72_Swatch"
        detected_limited_palette = True
        spec_changes.append(
            f"locked {len(base_raw['custom_palette'])}-color palette with finishes"
            if base_raw["palette_locked"]
            else f"custom {len(base_raw['custom_palette'])}-swatch palette"
        )
    elif len(explicit_hexes) >= 2:
        try:
            base_raw["custom_palette"] = normalize_custom_palette(explicit_hexes)
            spec_changes.append(f"custom {len(base_raw['custom_palette'])}-swatch palette")
        except ValueError:
            pass
    elif any(k in low for k in ("christmas hearth", "holly red", "crimson & pine", "festive palette", "holiday palette", "christmas palette")):
        base_raw["custom_palette"] = list(_CURATED_STUDIO_PALETTES["Christmas Hearth"])
        spec_changes.append("Christmas Hearth palette")
    elif "cardinal" in low and "palette" in low:
        base_raw["custom_palette"] = list(_CURATED_STUDIO_PALETTES["Winter Cardinal"])
        spec_changes.append("Winter Cardinal palette")
    elif "aurora" in low and "palette" in low:
        base_raw["custom_palette"] = list(_CURATED_STUDIO_PALETTES["Snowy Aurora"])
        spec_changes.append("Snowy Aurora palette")
    elif "nutcracker" in low and "palette" in low:
        base_raw["custom_palette"] = list(_CURATED_STUDIO_PALETTES["Warm Nutcracker"])
        spec_changes.append("Warm Nutcracker palette")

    # If user adds descriptive subject detail during stage_ctx == "none" when a prompt already existed
    if (
        stage_ctx == "none"
        and has_existing_prompt
        and not spec_changes
        and not _ACTION_SKETCH_RE.search(msg)
        and not _ACTION_BUILD_RE.search(msg)
        and msg.strip().lower() not in str(base_raw["prompt"]).strip().lower()
    ):
        base_raw["prompt"] = f"{str(base_raw['prompt']).rstrip('. ')}. {msg}"
        spec_changes.append("refined scene description")

    spec_obj, spec_dict = _normalize_draft_spec_dict(base_raw, fallback_prompt=msg or "Cozy Christmas card shadow box")
    is_holiday = bool(_HOLIDAY_MOTIF_RE.search(f"{spec_obj.prompt} {msg}"))

    # Decide which studio procedure fits best right now
    tool_name = "none"
    tool_label = ""
    tool_args: Dict[str, Any] = {}
    auto_run = False
    assistant_msg = ""
    clarifying: List[str] = []

    if commented_regions and stage_ctx != "none":
        reg_summary = "; ".join(f"#{r['id']} {r['label']} (“{r['comment'][:72]}”)" for r in commented_regions[:4])
        targets = {str(r.get("target_artifact") or "source_img") for r in commented_regions}
        if stage_ctx == "source" or ("source_img" in targets and stage_ctx != "built"):
            tool_name = "generate_concept_mockup"
            tool_label = "Applying Nano Banana highlighted region edit to concept mockup…"
            tool_args = {
                "stage": "source",
                "refinement_notes": msg,
                "region_annotations": norm_regions,
            }
            auto_run = True
            assistant_msg = (
                f"Applying your spatial highlight feedback ({reg_summary}) directly inside the marked region(s) "
                "while keeping the surrounding mockup composition locked."
            )
        else:
            tool_name = "adapt_to_cardstock_plan"
            tool_label = "Applying highlighted region edit to flat cardstock plan…"
            tool_args = {
                "stage": "adapted",
                "iterative_notes": f"{msg}\n{format_region_annotations_prompt(norm_regions)}".strip(),
                "region_annotations": norm_regions,
            }
            auto_run = True
            assistant_msg = (
                f"Applying your highlighted region notes ({reg_summary}) to the flat cardstock plan "
                "using native spatial callouts so you can verify the updated planes before cutting."
            )
    elif _ACTION_INSPECT_RE.search(msg) and active_manifest is not None:
        tool_name = "inspect_cut_readiness"
        tool_label = "Checking Cricut Joy Xtra cut physics & readiness…"
        auto_run = True
        assistant_msg = "Let me check the cut geometry, 10-point QA status, and your Joy Xtra readiness right now."
    elif layer_swap_overrides and stage_ctx == "built":
        tool_name = "swap_layer_color"
        tool_label = "Swapping cardstock layer swatch…"
        tool_args = {"layer_color_overrides": layer_swap_overrides}
        auto_run = True
        desc = ", ".join(
            f"L{int(k):02d} → {swatch_name_for_hex(v) or v}" for k, v in layer_swap_overrides.items()
        )
        assistant_msg = f"Swapping cardstock color ({desc}) in place without regenerating your artwork."
    elif _ACTION_BUILD_RE.search(msg):
        tool_name = "build_and_validate_shadowbox"
        tool_label = "Building physical cut layers & checking Cricut Joy Xtra certification…"
        tool_args = {"stage": "build"}
        auto_run = True
        assistant_msg = (
            "Building the physical layered cardstock stack now — running peel hardening, "
            "foam-tape spacing, and 10-point Cricut Joy Xtra certification."
        )
    elif _ACTION_ADAPT_RE.search(msg):
        tool_name = "adapt_to_cardstock_plan"
        tool_label = "Translating concept into flat cardstock layers & swatches…"
        tool_args = {"stage": "adapted", "iterative_notes": msg}
        auto_run = True
        assistant_msg = (
            "Translating the artwork into flat, unshaded cardstock depth planes while keeping "
            "the underlying concept frozen so you can review every layer swatch before cutting."
        )
    elif _ACTION_SKETCH_RE.search(msg) or (sample_id and stage_ctx == "none"):
        tool_name = "generate_concept_mockup"
        tool_label = "Sketching concept artwork mockup…"
        tool_args = {"stage": "source", "refinement_notes": msg if stage_ctx != "none" else ""}
        if sample_id:
            tool_args["sample_id"] = sample_id
        auto_run = True
        assistant_msg = (
            f"Sketching a flat-gouache concept mockup for your {_describe_spec_brief(spec_dict)} "
            "so we can review the composition before breaking it into cuttable layers."
        )
    elif stage_ctx == "source":
        if spec_changes and not any(w in low for w in ("add ", "more ", "taller", "bigger", "warmer", "candle", "tree", "snow", "stocking", "glow")):
            assistant_msg = (
                f"Updated the craft brief ({', '.join(spec_changes)}). "
                "Ready to translate this concept into flat cardstock layers, or tell me what else to tweak in the artwork."
            )
            clarifying = ["Translate to flat cardstock layers now, or refine the concept mockup first?"]
        else:
            tool_name = "generate_concept_mockup"
            tool_label = "Refining concept artwork mockup…"
            tool_args = {"stage": "source", "refinement_notes": msg}
            auto_run = True
            assistant_msg = (
                "Got it — updating the concept mockup with your adjustments so you can review it "
                "before we lock in the flat cardstock layers."
            )
    elif stage_ctx == "adapted":
        if any(w in low for w in ("looks great", "love it", "perfect", "go ahead", "approve", "cut it")):
            tool_name = "build_and_validate_shadowbox"
            tool_label = "Building cut-ready shadow box & validating for Joy Xtra…"
            tool_args = {"stage": "build"}
            auto_run = True
            assistant_msg = (
                "Wonderful — locking this flat cardstock plan and building the physical Joy Xtra "
                "cut files, foam blueprint, and 3D stack preview."
            )
        else:
            tool_name = "adapt_to_cardstock_plan"
            tool_label = "Refining flat cardstock translation…"
            tool_args = {"stage": "adapted", "iterative_notes": msg}
            auto_run = True
            assistant_msg = (
                "Keeping your concept art frozen and re-working only the flat cardstock plan "
                "with those adjustments."
            )
    elif stage_ctx == "built":
        if spec_changes or any(k in low for k in ("frame", "oval", "arch", "scallop", "filigree", "mandala", "botanical", "layer", "palette", "pack", "text", "banner")):
            tool_name = "fast_edit_layers"
            tool_label = "Applying fast layer & frame update…"
            tool_args = {"stage": "build", "edit_prompt": msg}
            auto_run = True
            assistant_msg = (
                f"Applying your update ({', '.join(spec_changes) if spec_changes else msg}) "
                "directly on the built stack and re-verifying 10/10 Cricut certification."
            )
        else:
            tool_name = "adapt_to_cardstock_plan"
            tool_label = "Re-staging flat cardstock plan…"
            tool_args = {"stage": "adapted", "iterative_notes": msg}
            auto_run = True
            assistant_msg = (
                "That change touches the scene artwork itself — I'll re-stage the flat cardstock "
                "plan first (keeping your original concept intact) so you can preview it before re-cutting."
            )
    else:
        # Stage "none": decide between clarifying open-ended prompts vs sketching rich descriptive prompts immediately
        brief_line = _describe_spec_brief(spec_dict)
        if not _is_vague_open_ended_prompt(msg, has_explicit_action=False):
            heroes_preview = _extract_hero_objects(spec_obj.prompt, spec_dict, active_manifest)
            hero_note = f" Hero subjects locked: **{', '.join(heroes_preview[:4])}**." if heroes_preview else ""
            tool_name = "generate_concept_mockup"
            tool_label = "Sketching flat cardstock concept mockup…"
            tool_args = {"stage": "source", "refinement_notes": ""}
            auto_run = True
            assistant_msg = (
                f"Sketching a concept mockup for your **{brief_line}** now.{hero_note} "
                "You can steer the frame, palette, or add a greeting plaque as it takes shape."
            )
        elif is_holiday:
            assistant_msg = (
                f"Love that holiday shadow box direction! I've set up a **{brief_line}** brief "
                "(Cut-Only keeps your Joy Xtra run smooth without blade/pen tool swaps). "
                "Want me to sketch the concept mockup now, or dial in the palette, card size, or a greeting plaque first?"
            )
            clarifying = [
                'Keep 5×7" portrait card with Arch frame, or try 6×6" square?',
                "Use warm Christmas Hearth cardstock swatches (Forest Pine, Crimson, Ivory, Gold)?",
            ]
        else:
            assistant_msg = (
                f"Great craft idea! I've lined up a **{brief_line}** brief with sturdy peel-safe "
                "cardstock layering. Shall I sketch a concept mockup so we can inspect the composition, "
                "or would you like to adjust the size, frame shape, or cardstock palette first?"
            )
            clarifying = [
                'Keep 5×7" Arch frame, or switch size/frame shape?',
                "Any specific cardstock colors or greeting text to include?",
            ]

    if tool_name == "generate_concept_mockup":
        assistant_decision = "sketch_mockup" if stage_ctx == "none" else "iterate_mockup"
    elif tool_name == "adapt_to_cardstock_plan":
        assistant_decision = "iterate_mockup"
    elif tool_name in ("build_and_validate_shadowbox", "fast_edit_layers", "swap_layer_color", "inspect_cut_readiness"):
        assistant_decision = "build_cut_files"
    elif stage_ctx == "none":
        assistant_decision = "clarify"
    elif stage_ctx in ("source", "adapted"):
        assistant_decision = "iterate_mockup"
    else:
        assistant_decision = "build_cut_files"

    suggested_questions = _build_suggested_questions(stage_ctx, assistant_decision, spec_dict, is_holiday)
    revealed_out = _detect_revealed_controls(
        msg,
        spec_changes,
        spec_dict,
        revealed_controls,
        dirty_controls,
        assistant_decision=assistant_decision,
        suggested_questions=suggested_questions,
    )
    if detected_limited_palette and "palette" not in revealed_out:
        revealed_out.append("palette")
    if detected_limited_palette or (spec_dict.get("palette_locked") and spec_dict.get("palette_finishes") and "palette" in revealed_out and any(k in low for k in ("glitter", "sparkl", "shimmer", "foil", "metallic", "vellum", "color", "palette", "only"))):
        ack_str = _format_palette_finish_ack(spec_dict)
        if ack_str and ack_str.strip() not in assistant_msg:
            assistant_msg = f"{assistant_msg.rstrip()}{ack_str}"
    hero_objects = (
        _extract_hero_objects(spec_obj.prompt, spec_dict, active_manifest)
        if (assistant_decision != "clarify" or stage_ctx != "none")
        else []
    )

    next_suggested = (
        {"tool": "generate_concept_mockup", "label": "Sketch Concept Mockup", "args": {"stage": "source"}}
        if stage_ctx == "none"
        else (
            {"tool": "adapt_to_cardstock_plan", "label": "Translate to Flat Cardstock", "args": {"stage": "adapted"}}
            if stage_ctx == "source"
            else (
                {"tool": "build_and_validate_shadowbox", "label": "Build Cut-Ready Shadow Box", "args": {"stage": "build"}}
                if stage_ctx == "adapted"
                else {"tool": "inspect_cut_readiness", "label": "Check Cut Readiness", "args": {}}
            )
        )
    )

    return {
        "assistant_message": assistant_msg,
        "draft_spec": spec_dict,
        "palette_locked": bool(spec_dict.get("palette_locked", False)),
        "palette_finishes": spec_dict.get("palette_finishes"),
        "spec_changes": spec_changes,
        "assistant_decision": assistant_decision,
        "revealed_controls": revealed_out,
        "suggested_questions": suggested_questions,
        "hero_objects": hero_objects,
        "tool_call": {
            "tool": tool_name,
            "label": tool_label,
            "args": tool_args,
            "auto_run": auto_run,
        },
        "suggested_action": next_suggested,
        "quick_replies": _build_stage_quick_replies(stage_ctx, spec_dict, is_holiday),
        "clarifying_questions": clarifying,
        "used_llm": False,
        "model_used": "offline_studio_router",
        "stage_context": stage_ctx,
    }


def _call_gemini_chat_router(
    message: str,
    stage_ctx: str,
    draft_spec_in: Dict[str, Any],
    active_manifest: Optional[Dict[str, Any]],
    history: Optional[List[Dict[str, Any]]],
    api_key: str,
    dirty_controls: Optional[List[str]] = None,
    revealed_controls: Optional[List[str]] = None,
    region_annotations: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Use Gemini 4 reasoning tier as a master paper-craft studio assistant with tool selection."""
    import httpx

    clean_key = (api_key or "").strip()
    if not clean_key:
        return None
    norm_regions = normalize_region_annotations(region_annotations)
    if norm_regions:
        # Delegate localized spatial region highlights deterministically so bbox_1000 pins pass straight to Nano Banana
        return None

    swatches_brief: List[str] = []
    if isinstance(active_manifest, dict):
        for sw in (active_manifest.get("swatches") or [])[:14]:
            if isinstance(sw, dict):
                swatches_brief.append(
                    f"L{int(sw.get('layer_idx', 0)):02d}:{sw.get('swatch_name', '')}({sw.get('swatch_hex', '')})"
                )

    recent_hist = []
    for turn in (history or [])[-6:]:
        if isinstance(turn, dict) and turn.get("role") in ("user", "assistant"):
            recent_hist.append(f"{turn['role'].upper()}: {str(turn.get('content') or '')[:320]}")

    system_prompt = (
        "You are the VibeCut Atelier Creative Director & Cricut Joy Xtra 1:1 relief-engineering partner.\n"
        "You collaborate fluidly with the maker — NOT as a rigid step-by-step wizard — using your studio procedures "
        "whenever helpful and presenting intermediate mockups for feedback.\n"
        "Cricut Joy Xtra domain craft knowledge:\n"
        "- Cut envelope <= 208x271 mm; common sizes: 5x7 (127x177.8 mm), 6in (152.4x152.4 mm), 8x8 (203.2x203.2 mm), 4in (101.6x101.6 mm).\n"
        "- Modes: shadowbox_framed, photo_shadowbox, led_lightbox, diecut_cake_topper, diecut_ornament.\n"
        "- Style profiles: classic | contour_relief (8x8 tonal-stepped & braided-lattice sheets, max_layers 6..16, zone_foam_mm 0.25..2.5).\n"
        "- Typography: font_style (auto, classic_serif, storybook_display, retro_rounded, art_deco, script_bold, clean_sans) & lettering_mode (stencil_cutout, or applique_letters when allow_multipiece_applique=true).\n"
        "- Frames: arch, oval, scalloped, none. Filigree: none, botanical, mandala, art_deco.\n"
        "- Packs: Custom_72_Swatch, Autumn_Terracotta, Coastal_Breeze, Pastel_Nursery, Midnight_Gold (or custom_palette of 2..16 #RRGGBB hexes).\n"
        "- Constrained Palettes & Paper Finishes: if the user asks to use ONLY specific colors/finishes (e.g. glitter red, green, sparkling white), set palette_locked=true, custom_palette=[...], and palette_finishes={\"#RRGGBB\": \"matte|glitter|shimmer|metallic_foil|vellum\"}, include \"palette\" in revealed_controls, and explicitly acknowledge those exact colors & finishes.\n"
        "- Cut-Only (enable_pen_accents=false) avoids Joy Xtra blade/pen swaps; 65 lb cardstock needs bold >=1.0 mm peel necks.\n"
        "- Available tools (pick ONE in tool_call.tool):\n"
        "  * 'none': converse briefly, update draft_spec, ask 1-2 crisp clarifying preferences if brainstorming.\n"
        "  * 'generate_concept_mockup': sketch or refine the concept artwork (source.png). Use auto_run=true when user asks to sketch/generate or gives visual artwork feedback while viewing source.png.\n"
        "  * 'adapt_to_cardstock_plan': translate frozen source.png into flat unshaded cardstock layers & swatches (adapted.png). Use auto_run=true when user asks to see cardstock layers/colors or critiques the adapted plan.\n"
        "  * 'build_and_validate_shadowbox': compile cut-ready SVG, foam tape blueprint, 3D stack & 10-point Cricut QA. Use auto_run=true when user approves the mockup or asks to build/cut/validate.\n"
        "  * 'fast_edit_layers': fast frame/filigree/palette/layer-count/banner update on an already-built project (auto_run=true).\n"
        "  * 'swap_layer_color': swap specific 0-based layer_idx to #RRGGBB hex in tool_call.args.layer_color_overrides (auto_run=true).\n"
        "  * 'inspect_cut_readiness': report QA/WASM/cut-time/Design Space readiness (auto_run=true, NEVER trigger Go).\n"
        "Respond with STRICT JSON ONLY matching:\n"
        "{\n"
        '  "assistant_message": "Concise, warm 2-3 sentence craft-partner reply.",\n'
        '  "spec_patch": { ...only changed CraftSpec keys like prompt, mode, size_preset, w_mm, h_mm, frame_shape, filigree_style, pack_theme, max_layers, custom_text, custom_palette, allow_multipiece_applique, enable_pen_accents, adaptation_latitude... },\n'
        '  "tool_call": {"tool": "...", "label": "Human-readable progress verb...", "args": {"refinement_notes": "", "iterative_notes": "", "edit_prompt": "", "layer_color_overrides": {}}, "auto_run": false},\n'
        '  "assistant_decision": "clarify | sketch_mockup | iterate_mockup | build_cut_files",\n'
        '  "revealed_controls": ["size", "frame_shape", "palette"],\n'
        '  "hero_objects": ["Primary hero 1", "Hero 2"],\n'
        '  "suggested_questions": [{"label": "Short pill (<=34 chars)", "message": "Natural follow-up message", "control_key": "size", "run_tool": null}],\n'
        '  "quick_replies": [{"label": "Short pill (<=34 chars)", "message": "Natural follow-up message", "run_tool": null}],\n'
        '  "clarifying_questions": ["Optional single crisp craft question"]\n'
        "}"
    )

    user_context = (
        f"CURRENT_STAGE: {stage_ctx}\n"
        f"CURRENT_DRAFT_SPEC: {json.dumps(draft_spec_in)}\n"
        f"USER_ADJUSTED_SIDEBAR_CONTROLS: {', '.join(dirty_controls or []) or 'none'}\n"
        f"REVEALED_SIDEBAR_CONTROLS: {', '.join(revealed_controls or []) or 'none'}\n"
        f"ACTIVE_SWATCHES: {', '.join(swatches_brief) if swatches_brief else 'none'}\n"
        f"RECENT_CHAT:\n{chr(10).join(recent_hist) if recent_hist else '(new session)'}\n\n"
        f"USER_MESSAGE: {message}"
    )
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_context}]}],
        "generationConfig": {
            "temperature": 0.35,
            "responseMimeType": "application/json",
            "maxOutputTokens": 2048,
        },
    }
    headers = {"x-goog-api-key": clean_key, "Content-Type": "application/json"}
    try:
        with httpx.Client(timeout=15.0) as client:
            for model_name in _CHAT_GEMINI_TEXT_MODELS:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
                resp = client.post(url, json=payload, headers=headers)
                if resp.status_code in (400, 404):
                    continue
                if resp.status_code != 200:
                    return None
                data = resp.json()
                text_out = ""
                for cand in (data.get("candidates") or []):
                    for part in ((cand.get("content") or {}).get("parts") or []):
                        if isinstance(part, dict) and part.get("text"):
                            text_out += str(part["text"])
                parsed = _extract_json_payload(text_out)
                if not parsed or not isinstance(parsed.get("assistant_message"), str):
                    return None
                merged_raw = dict(draft_spec_in)
                patch = parsed.get("spec_patch")
                if isinstance(patch, dict):
                    if patch.get("size_preset") in SIZE_PRESETS_MM and ("w_mm" not in patch or "h_mm" not in patch):
                        pw, ph = SIZE_PRESETS_MM[patch["size_preset"]]
                        patch["w_mm"] = pw
                        patch["h_mm"] = ph
                    merged_raw.update({k: v for k, v in patch.items() if v is not None or k in ("frame_shape", "custom_text", "custom_palette", "palette_finishes")})
                parsed_pal = parse_limited_palette_and_finishes(message)
                detected_lim = False
                if parsed_pal.get("colors") and len(parsed_pal["colors"]) >= 2:
                    merged_raw["custom_palette"] = list(parsed_pal["colors"])
                    merged_raw["palette_locked"] = bool(parsed_pal.get("palette_locked"))
                    merged_raw["palette_finishes"] = dict(parsed_pal.get("palette_finishes") or {})
                    merged_raw["pack_theme"] = "Custom_72_Swatch"
                    detected_lim = True
                maker_nl_patch_g, maker_nl_chg_g = parse_maker_suite_nl_patch(message)
                if maker_nl_patch_g:
                    prev_ct_g = str(draft_spec_in.get("custom_text") or "").strip()
                    merged_raw.update(maker_nl_patch_g)
                    ded_g = str(maker_nl_patch_g.get("heirloom_dedication") or "").strip().upper()
                    cur_ct_g = str(merged_raw.get("custom_text") or "").strip().upper()
                    if (
                        ded_g
                        and not prev_ct_g
                        and cur_ct_g == ded_g
                        and not re.search(r"\b(?:banner|plaque|greeting|front\s+text|stencil|lettering|sign)\b", message, re.I)
                    ):
                        merged_raw["custom_text"] = None
                spec_obj, spec_dict = _normalize_draft_spec_dict(merged_raw, fallback_prompt=message)
                tc = parsed.get("tool_call") if isinstance(parsed.get("tool_call"), dict) else {}
                tool_name = str(tc.get("tool") or "none").strip()
                if tool_name not in _VALID_ASSISTANT_TOOLS:
                    tool_name = "none"
                if tool_name in ("fast_edit_layers", "swap_layer_color", "inspect_cut_readiness") and stage_ctx != "built":
                    tool_name = "none"
                t_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                if tool_name == "swap_layer_color":
                    raw_ov = t_args.get("layer_color_overrides")
                    norm_ov: Dict[str, str] = {}
                    if isinstance(raw_ov, dict):
                        for k, v in raw_ov.items():
                            hx = _resolve_swatch_hex_by_name(str(v or ""))
                            if str(k).isdigit() and hx:
                                norm_ov[str(k)] = hx
                    if not norm_ov:
                        tool_name = "none"
                    else:
                        t_args["layer_color_overrides"] = norm_ov
                q_replies: List[Dict[str, Any]] = []
                for qr in (parsed.get("quick_replies") or [])[:4]:
                    if isinstance(qr, dict) and str(qr.get("label") or "").strip():
                        q_replies.append({
                            "label": str(qr["label"]).strip()[:42],
                            "message": str(qr.get("message") or qr["label"]).strip()[:240],
                            "run_tool": qr.get("run_tool") if qr.get("run_tool") in _VALID_ASSISTANT_TOOLS else None,
                        })
                is_hol = bool(_HOLIDAY_MOTIF_RE.search(f"{spec_obj.prompt} {message}"))
                if not q_replies:
                    q_replies = _build_stage_quick_replies(stage_ctx, spec_dict, is_hol)
                raw_dec = str(parsed.get("assistant_decision") or "").strip()
                if raw_dec not in ("clarify", "sketch_mockup", "iterate_mockup", "build_cut_files"):
                    if tool_name == "generate_concept_mockup":
                        raw_dec = "sketch_mockup" if stage_ctx == "none" else "iterate_mockup"
                    elif tool_name == "adapt_to_cardstock_plan":
                        raw_dec = "iterate_mockup"
                    elif tool_name in ("build_and_validate_shadowbox", "fast_edit_layers", "swap_layer_color", "inspect_cut_readiness"):
                        raw_dec = "build_cut_files"
                    else:
                        raw_dec = "clarify" if stage_ctx == "none" else "iterate_mockup"
                spec_chg_keys = list(patch.keys()) if isinstance(patch, dict) else []
                s_questions: List[Dict[str, Any]] = []
                for sq in (parsed.get("suggested_questions") or [])[:3]:
                    if isinstance(sq, dict) and str(sq.get("label") or "").strip():
                        ck = str(sq.get("control_key") or "").strip()
                        s_questions.append({
                            "label": str(sq["label"]).strip()[:42],
                            "message": str(sq.get("message") or sq["label"]).strip()[:240],
                            "control_key": ck if ck in _CONTROL_REGISTRY_KEYS else None,
                            "spec_patch": sq.get("spec_patch") if isinstance(sq.get("spec_patch"), dict) else None,
                            "run_tool": sq.get("run_tool") if sq.get("run_tool") in _VALID_ASSISTANT_TOOLS else None,
                        })
                if not s_questions:
                    s_questions = _build_suggested_questions(stage_ctx, raw_dec, spec_dict, is_hol)
                seed_revealed = list(revealed_controls or [])
                for rk in (parsed.get("revealed_controls") or []):
                    if isinstance(rk, str) and rk.strip() in _CONTROL_REGISTRY_KEYS and rk.strip() not in seed_revealed:
                        seed_revealed.append(rk.strip())
                revealed_out = _detect_revealed_controls(
                    message,
                    spec_chg_keys,
                    spec_dict,
                    seed_revealed,
                    dirty_controls,
                    assistant_decision=raw_dec,
                    suggested_questions=s_questions,
                )
                if detected_lim and "palette" not in revealed_out:
                    revealed_out.append("palette")
                assistant_reply = str(parsed["assistant_message"]).strip()
                if detected_lim:
                    ack_str = _format_palette_finish_ack(spec_dict)
                    if ack_str and not any(fin_word in assistant_reply.lower() for fin_word in ("glitter", "shimmer", "sparkl", "foil", "vellum")):
                        assistant_reply = f"{assistant_reply.rstrip()}{ack_str}"
                heroes_raw = parsed.get("hero_objects")
                hero_objects = (
                    [str(h).strip()[:48] for h in heroes_raw if str(h).strip()][:6]
                    if isinstance(heroes_raw, list) and any(str(h).strip() for h in heroes_raw)
                    else (_extract_hero_objects(spec_obj.prompt, spec_dict, active_manifest) if raw_dec != "clarify" or stage_ctx != "none" else [])
                )
                next_suggested = (
                    {"tool": "generate_concept_mockup", "label": "Sketch Concept Mockup", "args": {"stage": "source"}}
                    if stage_ctx == "none"
                    else (
                        {"tool": "adapt_to_cardstock_plan", "label": "Translate to Flat Cardstock", "args": {"stage": "adapted"}}
                        if stage_ctx == "source"
                        else (
                            {"tool": "build_and_validate_shadowbox", "label": "Build Cut-Ready Shadow Box", "args": {"stage": "build"}}
                            if stage_ctx == "adapted"
                            else {"tool": "inspect_cut_readiness", "label": "Check Cut Readiness", "args": {}}
                        )
                    )
                )
                return {
                    "assistant_message": assistant_reply,
                    "draft_spec": spec_dict,
                    "palette_locked": bool(spec_dict.get("palette_locked", False)),
                    "palette_finishes": spec_dict.get("palette_finishes"),
                    "spec_changes": spec_chg_keys,
                    "assistant_decision": raw_dec,
                    "revealed_controls": revealed_out,
                    "suggested_questions": s_questions,
                    "hero_objects": hero_objects,
                    "tool_call": {
                        "tool": tool_name,
                        "label": str(tc.get("label") or "Working in studio…").strip(),
                        "args": t_args,
                        "auto_run": bool(tc.get("auto_run", tool_name != "none")) and tool_name != "none",
                    },
                    "suggested_action": next_suggested,
                    "quick_replies": q_replies,
                    "clarifying_questions": [
                        str(q).strip() for q in (parsed.get("clarifying_questions") or [])[:2] if str(q).strip()
                    ],
                    "used_llm": True,
                    "model_used": model_name,
                    "stage_context": stage_ctx,
                }
    except Exception:
        logger.debug("Gemini chat router unavailable; falling back to offline studio router.")
    return None


def _hex_to_rgb_tuple(hx: str, fallback: Tuple[int, int, int] = (240, 232, 216)) -> Tuple[int, int, int]:
    try:
        clean = normalize_hex_color(hx)[1:]
        return int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16)
    except ValueError:
        return fallback


def _render_offline_studio_sketch(spec: CraftSpec, refinement_notes: str = "") -> Any:
    """Render a bold, clean, flat-gouache studio concept sketch deterministically when running offline."""
    import numpy as np
    from PIL import Image, ImageDraw

    aspect = float(spec.w_mm) / max(float(spec.h_mm), 1.0)
    if aspect >= 1.0:
        w, h = 640, max(320, int(round(640.0 / aspect)))
    else:
        h, w = 680, max(320, int(round(680.0 * aspect)))

    text_all = f"{spec.prompt} {refinement_notes}".lower()
    is_diecut = spec.mode in ("diecut_cake_topper", "diecut_ornament")
    is_led = spec.mode == "led_lightbox"
    is_holiday = bool(_HOLIDAY_MOTIF_RE.search(text_all))

    if is_led:
        pal_hex = ["#FFF8E7", "#F2DEC0", "#CFA978", "#92673E", "#4A2E1A", "#1C1410"]
    elif spec.custom_palette and len(spec.custom_palette) >= 2:
        pal_hex = list(spec.custom_palette)
    elif spec.pack_theme in CARDSTOCK_PACKS:
        pal_hex = [hx for _, hx in CARDSTOCK_PACKS[spec.pack_theme]]
    elif is_holiday:
        pal_hex = list(_CURATED_STUDIO_PALETTES["Christmas Hearth"])
    else:
        pal_hex = ["#1B2A4A", "#2B6E7D", "#7FB3B0", "#EFE5CF", "#D96B52", "#4E2B18"]

    while len(pal_hex) < 6:
        pal_hex.append(pal_hex[len(pal_hex) % max(1, len(pal_hex))])
    c_bg = _hex_to_rgb_tuple(pal_hex[5] if is_holiday and not is_led else pal_hex[0])
    c_mid1 = _hex_to_rgb_tuple(pal_hex[0] if is_holiday and not is_led else pal_hex[1])
    c_mid2 = _hex_to_rgb_tuple(pal_hex[3] if is_holiday and not is_led else pal_hex[2])
    c_warm = _hex_to_rgb_tuple(pal_hex[2] if is_holiday and not is_led else pal_hex[3])
    c_accent = _hex_to_rgb_tuple(pal_hex[1] if is_holiday and not is_led else pal_hex[4])
    c_dark = _hex_to_rgb_tuple(pal_hex[4] if is_holiday and not is_led else pal_hex[5])

    img = Image.new("RGB", (w, h), (255, 255, 255) if is_diecut else c_bg)
    draw = ImageDraw.Draw(img)

    if is_diecut:
        cx, cy = w // 2, h // 2
        r = int(min(w, h) * 0.36)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c_mid1)
        draw.polygon([(cx, cy - int(r * 0.78)), (cx - int(r * 0.56), cy + int(r * 0.42)), (cx + int(r * 0.56), cy + int(r * 0.42))], fill=c_accent)
        draw.ellipse([cx - int(r * 0.28), cy - int(r * 0.22), cx + int(r * 0.28), cy + int(r * 0.34)], fill=c_warm)
        return np.asarray(img, dtype=np.uint8)

    if is_led:
        # Sky-first monotonic luminance: brightest glow at top, darkest silhouettes in foreground
        draw.rectangle([0, 0, w, h], fill=c_bg)
        draw.ellipse([int(w * 0.34), int(h * 0.14), int(w * 0.66), int(h * 0.14 + w * 0.32)], fill=(255, 255, 255))
        draw.polygon([(0, int(h * 0.56)), (int(w * 0.32), int(h * 0.38)), (int(w * 0.68), int(h * 0.44)), (w, int(h * 0.52)), (w, h), (0, h)], fill=c_mid1)
        draw.polygon([(0, int(h * 0.68)), (int(w * 0.45), int(h * 0.54)), (w, int(h * 0.66)), (w, h), (0, h)], fill=c_mid2)
        draw.polygon([(int(w * 0.12), h), (int(w * 0.22), int(h * 0.40)), (int(w * 0.32), h)], fill=c_dark)
        draw.polygon([(int(w * 0.68), h), (int(w * 0.80), int(h * 0.36)), (int(w * 0.92), h)], fill=c_dark)
        draw.rectangle([0, int(h * 0.80), w, h], fill=c_dark)
        return np.asarray(img, dtype=np.uint8)

    if "fireplace" in text_all or "hearth" in text_all or "stocking" in text_all:
        # Cozy layered Christmas fireplace shadowbox with hearth glow, stockings, garland, and candles
        draw.rectangle([0, 0, w, h], fill=c_bg)
        # Warm wallpaper / upper paneled room glow
        draw.rectangle([int(w * 0.08), int(h * 0.08), int(w * 0.92), int(h * 0.72)], fill=c_mid1)
        # Decorative wreath above mantel
        wx, wy, wr = w // 2, int(h * 0.28), int(min(w, h) * 0.15)
        draw.ellipse([wx - wr, wy - wr, wx + wr, wy + wr], fill=c_mid2)
        draw.ellipse([wx - int(wr * 0.48), wy - int(wr * 0.48), wx + int(wr * 0.48), wy + int(wr * 0.48)], fill=c_warm)
        draw.polygon([(wx, wy + int(wr * 0.52)), (wx - 22, wy + wr + 18), (wx + 22, wy + wr + 18)], fill=c_accent)
        # Brick/stone hearth surround
        draw.rectangle([int(w * 0.16), int(h * 0.48), int(w * 0.84), h], fill=c_dark)
        # Mantel shelf
        draw.rectangle([int(w * 0.10), int(h * 0.44), int(w * 0.90), int(h * 0.51)], fill=c_mid2)
        # Glowing firebox arch + warm flame
        fx0, fy0, fx1, fy1 = int(w * 0.28), int(h * 0.56), int(w * 0.72), int(h * 0.92)
        draw.chord([fx0, fy0, fx1, fy0 + (fx1 - fx0)], 180, 360, fill=c_warm)
        draw.rectangle([fx0, fy0 + (fx1 - fx0) // 2, fx1, fy1], fill=c_warm)
        draw.polygon(
            [(w // 2, int(h * 0.62)), (int(w * 0.38), int(h * 0.86)), (int(w * 0.62), int(h * 0.86))],
            fill=c_accent,
        )
        # Bold hanging stockings on left & right of mantel
        for sx in (int(w * 0.22), int(w * 0.72)):
            draw.rectangle([sx, int(h * 0.51), sx + 44, int(h * 0.69)], fill=c_accent)
            draw.ellipse([sx - 8, int(h * 0.64), sx + 54, int(h * 0.74)], fill=c_accent)
            draw.rectangle([sx - 4, int(h * 0.50), sx + 48, int(h * 0.55)], fill=c_warm)
        # Optional candles on mantel
        if "candle" in text_all or refinement_notes:
            for cx_c in (int(w * 0.24), int(w * 0.76)):
                draw.rectangle([cx_c - 14, int(h * 0.34), cx_c + 14, int(h * 0.44)], fill=c_warm)
                draw.ellipse([cx_c - 10, int(h * 0.28), cx_c + 10, int(h * 0.34)], fill=c_mid2)
        # Hearth floor base
        draw.rectangle([0, int(h * 0.88), w, h], fill=c_dark)
    elif "cardinal" in text_all or "bird" in text_all:
        draw.rectangle([0, 0, w, h], fill=c_bg)
        draw.ellipse([int(w * 0.22), int(h * 0.14), int(w * 0.78), int(h * 0.14 + w * 0.56)], fill=c_warm)
        draw.polygon([(0, int(h * 0.72)), (w, int(h * 0.60)), (w, int(h * 0.74)), (0, int(h * 0.84))], fill=c_dark)
        draw.ellipse([int(w * 0.10), int(h * 0.62), int(w * 0.42), int(h * 0.82)], fill=c_mid1)
        draw.ellipse([int(w * 0.60), int(h * 0.54), int(w * 0.94), int(h * 0.76)], fill=c_mid1)
        # Bold crimson cardinal silhouette
        draw.ellipse([int(w * 0.32), int(h * 0.34), int(w * 0.66), int(h * 0.66)], fill=c_accent)
        draw.polygon([(int(w * 0.46), int(h * 0.22)), (int(w * 0.38), int(h * 0.40)), (int(w * 0.58), int(h * 0.38))], fill=c_accent)
        draw.polygon([(int(w * 0.56), int(h * 0.34)), (int(w * 0.72), int(h * 0.38)), (int(w * 0.56), int(h * 0.43))], fill=c_mid2)
        draw.polygon([(int(w * 0.24), int(h * 0.68)), (int(w * 0.42), int(h * 0.54)), (int(w * 0.36), int(h * 0.78))], fill=c_accent)
    else:
        # Layered festive tree / winter cabin valley landscape
        draw.rectangle([0, 0, w, h], fill=c_bg)
        draw.ellipse([int(w * 0.32), int(h * 0.13), int(w * 0.68), int(h * 0.13 + w * 0.36)], fill=c_warm)
        draw.polygon([(0, int(h * 0.58)), (int(w * 0.30), int(h * 0.38)), (int(w * 0.72), int(h * 0.44)), (w, int(h * 0.56)), (w, h), (0, h)], fill=c_mid1)
        # Layered pine tree centerpiece
        cx = w // 2
        draw.polygon([(cx, int(h * 0.24)), (int(w * 0.28), int(h * 0.56)), (int(w * 0.72), int(h * 0.56))], fill=c_mid2)
        draw.polygon([(cx, int(h * 0.40)), (int(w * 0.20), int(h * 0.76)), (int(w * 0.80), int(h * 0.76))], fill=c_mid1)
        for bx, by in ((int(w * 0.42), int(h * 0.48)), (int(w * 0.56), int(h * 0.56)), (int(w * 0.38), int(h * 0.66)), (int(w * 0.60), int(h * 0.68))):
            draw.ellipse([bx - 16, by - 16, bx + 16, by + 16], fill=c_accent)
        draw.rectangle([cx - 28, int(h * 0.74), cx + 28, int(h * 0.88)], fill=c_dark)
        draw.polygon([(0, int(h * 0.80)), (int(w * 0.42), int(h * 0.76)), (w, int(h * 0.82)), (w, h), (0, h)], fill=c_warm)
        draw.rectangle([0, int(h * 0.88), w, h], fill=c_dark)

    return np.asarray(img, dtype=np.uint8)


def _apply_offline_region_edit(
    base_rgb: Any,
    spec: CraftSpec,
    region_annotations: List[Dict[str, Any]],
) -> Any:
    """Deterministically apply flat-gouache cardstock edits strictly inside highlighted [ymin, xmin, ymax, xmax] boxes."""
    import numpy as np
    from PIL import Image, ImageDraw

    out = np.array(base_rgb[:, :, :3], dtype=np.uint8, copy=True)
    pins = normalize_region_annotations(region_annotations)
    if not pins:
        return out

    h, w = out.shape[:2]
    if h < 8 or w < 8:
        return out
    pal = list(spec.custom_palette) if spec.custom_palette and len(spec.custom_palette) >= 2 else list(_CURATED_STUDIO_PALETTES["Christmas Hearth"])

    for idx, pin in enumerate(pins):
        y0_n, x0_n, y1_n, x1_n = pin["bbox_1000"]
        x0 = max(0, min(w - 4, int(round(x0_n * w / 1000.0))))
        y0 = max(0, min(h - 4, int(round(y0_n * h / 1000.0))))
        x1 = max(x0 + 4, min(w, int(round(x1_n * w / 1000.0))))
        y1 = max(y0 + 4, min(h, int(round(y1_n * h / 1000.0))))
        comment = str(pin.get("comment") or "").lower()

        picked_hex = None
        parsed_c = parse_limited_palette_and_finishes(comment)
        if parsed_c.get("colors"):
            picked_hex = parsed_c["colors"][0]
        if not picked_hex:
            for tok in re.findall(r"#[0-9a-fA-F]{6}|[a-zA-Z]+", comment):
                cand = _resolve_swatch_hex_by_name(tok)
                if cand:
                    picked_hex = cand
                    break
        if not picked_hex:
            picked_hex = pal[(idx + 1) % len(pal)]
        sec_hex = pal[(idx + 2) % len(pal)]
        c_main = _hex_to_rgb_tuple(picked_hex, (200, 35, 44))
        c_sec = _hex_to_rgb_tuple(sec_hex, (246, 241, 227))

        pw = x1 - x0
        ph = y1 - y0
        patch_im = Image.fromarray(out[y0:y1, x0:x1], mode="RGB")
        draw = ImageDraw.Draw(patch_im)
        cx, cy = pw // 2, ph // 2
        rad = max(4, int(min(pw, ph) * 0.36))

        if any(k in comment for k in ("moon", "crescent", "lunar")):
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=c_main)
            bg_sample = tuple(int(v) for v in out[y0 + 1, x0 + 1])
            off = max(3, int(rad * 0.38))
            draw.ellipse([cx - rad + off, cy - rad - off // 2, cx + rad + off, cy + rad - off // 2], fill=bg_sample)
        elif any(k in comment for k in ("star", "sparkle", "sun", "glow", "light", "candle")):
            pts = [
                (cx, max(1, cy - rad)),
                (min(pw - 2, cx + rad // 3), max(1, cy - rad // 3)),
                (min(pw - 2, cx + rad), cy),
                (min(pw - 2, cx + rad // 3), min(ph - 2, cy + rad // 3)),
                (cx, min(ph - 2, cy + rad)),
                (max(1, cx - rad // 3), min(ph - 2, cy + rad // 3)),
                (max(1, cx - rad), cy),
                (max(1, cx - rad // 3), max(1, cy - rad // 3)),
            ]
            draw.polygon(pts, fill=c_main)
            ir = max(2, rad // 3)
            draw.ellipse([cx - ir, cy - ir, cx + ir, cy + ir], fill=c_sec)
        elif any(k in comment for k in ("tree", "pine", "fir", "spruce", "branch")):
            draw.polygon([(cx, max(2, int(ph * 0.12))), (max(2, int(pw * 0.16)), min(ph - 2, int(ph * 0.86))), (min(pw - 2, int(pw * 0.84)), min(ph - 2, int(ph * 0.86)))], fill=c_main)
            draw.polygon([(cx, max(2, int(ph * 0.28))), (max(2, int(pw * 0.24)), min(ph - 2, int(ph * 0.66))), (min(pw - 2, int(pw * 0.76)), min(ph - 2, int(ph * 0.66)))], fill=c_sec)
        elif any(k in comment for k in ("berr", "holly", "wreath", "garland", "bow", "flower", "poinsettia")):
            r_b = max(3, int(rad * 0.48))
            for ox, oy in ((-r_b // 2, 0), (r_b // 2, 0), (0, -r_b // 2), (0, r_b // 2)):
                draw.ellipse([cx + ox - r_b, cy + oy - r_b, cx + ox + r_b, cy + oy + r_b], fill=c_main)
            ir = max(2, r_b // 2)
            draw.ellipse([cx - ir, cy - ir, cx + ir, cy + ir], fill=c_sec)
        else:
            pad_x = max(2, int(pw * 0.14))
            pad_y = max(2, int(ph * 0.14))
            draw.rounded_rectangle([pad_x, pad_y, max(pad_x + 2, pw - pad_x), max(pad_y + 2, ph - pad_y)], radius=max(3, min(pw, ph) // 5), fill=c_main)
            in_x = max(pad_x + 2, int(pw * 0.28))
            in_y = max(pad_y + 2, int(ph * 0.28))
            if pw - in_x > in_x and ph - in_y > in_y:
                draw.ellipse([in_x, in_y, pw - in_x, ph - in_y], fill=c_sec)

        out[y0:y1, x0:x1] = np.asarray(patch_im, dtype=np.uint8)
    return out


def _persist_project_region_annotations(
    pdir: Path,
    pid: str,
    raw_annotations: Any,
    *,
    target_artifact: str = "source_img",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Atomically save region_annotations.json and render region_callout.png for Nano Banana visual prompting."""
    from PIL import Image
    from engine.ai_driver import render_region_callout_image

    clean_target = (
        target_artifact
        if target_artifact in ("source_img", "adapted_img", "preview_25d")
        else "source_img"
    )
    pins = normalize_region_annotations(raw_annotations, default_target_artifact=clean_target)
    cur_man = store_load_manifest(PROJECTS_DIR, pid)
    files = dict(cur_man.get("files") or {})

    if not pins:
        for fn in ("region_callout.png", "region_annotations.json"):
            fp = pdir / fn
            if fp.is_file() and not fp.is_symlink():
                fp.unlink(missing_ok=True)
        files.pop("region_callout", None)
        files.pop("region_annotations", None)
        cur_man["files"] = files
        cur_man["region_annotations"] = []
    else:
        tgt_file = (
            "adapted.png"
            if clean_target == "adapted_img" and (pdir / "adapted.png").is_file()
            else (
                "preview_25d.png"
                if clean_target == "preview_25d" and (pdir / "preview_25d.png").is_file()
                else "source.png"
            )
        )
        base_rgb = None
        for cand_fn in (tgt_file, "source.png", "adapted.png", "preview_25d.png"):
            base_rgb = load_confined_image_rgb(pdir, cand_fn)
            if base_rgb is not None:
                break
        ann_tmp = pdir / "region_annotations.tmp.json"
        ann_tmp.write_text(json.dumps(json_safe({"region_annotations": pins, "target_artifact": clean_target}), indent=2), encoding="utf-8")
        ann_tmp.replace(pdir / "region_annotations.json")
        files["region_annotations"] = "region_annotations.json"

        if base_rgb is not None:
            callout_rgb = render_region_callout_image(base_rgb, pins)
            co_tmp = pdir / "region_callout.tmp.png"
            Image.fromarray(callout_rgb).save(co_tmp, format="PNG")
            co_tmp.replace(pdir / "region_callout.png")
            files["region_callout"] = "region_callout.png"

        cur_man["files"] = {k: v for k, v in files.items() if v in ALLOWED_ARTIFACT_FILES}
        cur_man["region_annotations"] = pins

    man_tmp = pdir / "manifest.tmp.json"
    man_tmp.write_text(json.dumps(json_safe(cur_man), indent=2), encoding="utf-8")
    man_tmp.replace(pdir / "manifest.json")
    return pins, cur_man


def _edit_concept_with_gemini(
    source_rgb: Any,
    spec: CraftSpec,
    refinement_notes: str,
    api_key: str,
    *,
    region_annotations: Optional[List[Dict[str, Any]]] = None,
) -> Any:
    """Refine an existing concept mockup inline via Gemini / Nano Banana Image (with native dual-image region callouts)."""
    import httpx
    from PIL import Image
    from concepts import prompt_brief
    from engine.ai_driver import build_nano_banana_region_edit_prompt, render_region_callout_image

    clean_key = (api_key or "").strip()
    if not clean_key:
        raise ValueError("Gemini API key is required for concept refinement.")

    pins = normalize_region_annotations(region_annotations)
    buf = io.BytesIO()
    Image.fromarray(source_rgb[:, :, :3]).save(buf, format="PNG")
    b64_png = base64.b64encode(buf.getvalue()).decode("ascii")
    aspect_ratio = pick_gemini_aspect_ratio(spec.w_mm, spec.h_mm)
    opt = prompt_brief.optimize(
        spec.prompt,
        spec.mode,
        spec.custom_text,
        parse_quoted_text=False,
        custom_palette=spec.custom_palette,
        frame_shape=spec.frame_shape,
        w_mm=spec.w_mm,
        h_mm=spec.h_mm,
    )
    parts: List[Dict[str, Any]] = [{"inlineData": {"mimeType": "image/png", "data": b64_png}}]
    if pins:
        callout_rgb = render_region_callout_image(source_rgb, pins)
        cbuf = io.BytesIO()
        Image.fromarray(callout_rgb).save(cbuf, format="PNG")
        parts.append({"inlineData": {"mimeType": "image/png", "data": base64.b64encode(cbuf.getvalue()).decode("ascii")}})
        edit_instruction = build_nano_banana_region_edit_prompt(
            spec,
            pins,
            extra_notes=refinement_notes,
            style_clause=opt["optimized_prompt"],
        )
    else:
        edit_instruction = (
            f"Edit this flat-vector matte gouache paper-craft concept illustration to apply the user's feedback: "
            f"{refinement_notes.strip()}. Keep the overall layout and flat unshaded cardstock-ready shapes coherent. "
            f"Style rules: {opt['optimized_prompt']}"
        )
    parts.append({"text": edit_instruction})
    payload = {
        "contents": [
            {
                "parts": parts
            }
        ],
        "generationConfig": {
            "responseModalities": ["IMAGE"],
            "imageConfig": {"aspectRatio": str(aspect_ratio)},
        },
    }
    headers = {"x-goog-api-key": clean_key, "Content-Type": "application/json"}
    try:
        with httpx.Client(timeout=65.0) as client:
            for model_name in _CHAT_GEMINI_IMAGE_MODELS:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
                resp = client.post(url, json=payload, headers=headers)
                if resp.status_code in (400, 404):
                    continue
                if resp.status_code != 200:
                    break
                data = resp.json()
                for cand in (data.get("candidates") or []):
                    for part in ((cand.get("content") or {}).get("parts") or []):
                        inline = part.get("inlineData") or part.get("inline_data")
                        if isinstance(inline, dict) and inline.get("data"):
                            raw_img = base64.b64decode(inline["data"], validate=True)
                            return prompt_brief.decode_uploaded_image(raw_img)
    except Exception:
        logger.debug("Gemini inline concept edit fell back to fresh generation.")

    merged_prompt = f"{spec.prompt}. Visual refinement: {refinement_notes.strip()}"
    opt_fallback = prompt_brief.optimize(
        merged_prompt,
        spec.mode,
        spec.custom_text,
        parse_quoted_text=False,
        custom_palette=spec.custom_palette,
        frame_shape=spec.frame_shape,
        w_mm=spec.w_mm,
        h_mm=spec.h_mm,
    )
    return prompt_brief.generate_with_gemini_api(
        opt_fallback["optimized_prompt"],
        clean_key,
        w_mm=spec.w_mm,
        h_mm=spec.h_mm,
        custom_palette=spec.custom_palette,
    )


def _write_draft_manifest(
    pdir: Path,
    project_id: str,
    version: int,
    stage: str,
    spec: CraftSpec,
    edit_history: List[str],
    files_map: Dict[str, str],
    *,
    adaptation_plan: Optional[Dict[str, Any]] = None,
    swatches: Optional[List[Dict[str, Any]]] = None,
    source_origin: str = "studio",
) -> Dict[str, Any]:
    """Atomically write a valid transport-free draft manifest.json for source/adapted checkpoints."""
    safe_files = {k: v for k, v in files_map.items() if v in ALLOWED_ARTIFACT_FILES}
    payload: Dict[str, Any] = {
        "project_id": project_id,
        "version": int(version),
        "stage": stage,
        "source_origin": source_origin,
        "spec": spec.to_dict(),
        "edit_history": list(edit_history),
        "layers": len(swatches or []),
        "mats": 0,
        "pen_layers": 0,
        "svg_kb": 0.0,
        "est_cut_min": 0.0,
        "est_cost_usd": 0.0,
        "qa_score": "pending",
        "qa_overall": "DRAFT",
        "qa_checks": {},
        "wasm_pass": False,
        "swatches": list(swatches or []),
        "files": safe_files,
        "compiled_w_mm": round(float(spec.w_mm), 2),
        "compiled_h_mm": round(float(spec.h_mm), 2),
        "adapted_img": "adapted.png" if "adapted_img" in safe_files else None,
        "adaptation_plan": json_safe(adaptation_plan) if isinstance(adaptation_plan, dict) else None,
        "multipiece_layers": [],
        "perceptual_audit": None,
        "severe_defects": [],
        "ready_to_cut": False,
    }
    tmp_path = pdir / "manifest.tmp.json"
    tmp_path.write_text(json.dumps(json_safe(payload), indent=2), encoding="utf-8")
    tmp_path.replace(pdir / "manifest.json")
    return payload


def _planned_swatches_from_plan(plan: Optional[Dict[str, Any]], spec_dict: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Build UI-friendly planned layer swatch rows from an AdaptationPlan dict."""
    if not isinstance(plan, dict):
        return []
    finishes_map = spec_dict.get("palette_finishes") if isinstance(spec_dict, dict) and isinstance(spec_dict.get("palette_finishes"), dict) else {}
    z_planes = plan.get("z_planes") or plan.get("layer_roles") or []
    rows: List[Dict[str, Any]] = []
    for idx, p in enumerate(z_planes):
        if not isinstance(p, dict):
            continue
        hx = str(p.get("swatch_hex") or "#D8CFC0").strip().upper()
        if not hx.startswith("#"):
            hx = "#" + hx
        anchor = str(p.get("anchor_mode") or ("base_full" if idx == 0 else "frame_anchored"))
        bonding = "BASE_SHEET" if idx == 0 or anchor == "base_full" else (
            "FLAT_GLUE" if p.get("allow_multipiece") or anchor == "multipiece_applique" else "FOAM_TAPE"
        )
        fin_val = normalize_paper_finish(p.get("finish") or finishes_map.get(hx) or "matte")
        rows.append({
            "layer_idx": int(p.get("z_idx", idx)),
            "swatch_name": str(p.get("swatch_name") or swatch_name_for_hex(hx) or hx),
            "swatch_hex": hx,
            "finish": fin_val,
            "role": str(p.get("role") or f"plane_{idx}"),
            "bonding": bonding,
            "mount_type": "BASE" if bonding == "BASE_SHEET" else bonding,
            "is_multipiece_applique": bool(p.get("allow_multipiece")),
        })
    return rows


def _execute_project_stage_sync(
    req: ProjectStageRequest,
    resolved_key: Optional[str],
    emit: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    *,
    ai_driver: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run a single studio checkpoint procedure ('source' | 'adapted' | 'build') atomically."""
    from PIL import Image
    from concepts import prompt_brief, scene_adapter
    from engine.orchestrator import orchestrate_project_ctx
    from engine.progress import ProgressReporter

    stage = str(req.stage or "source").strip().lower()
    if stage not in _VALID_STAGE_TARGETS:
        raise ValueError(f"Unsupported stage: {req.stage!r} (expected one of {_VALID_STAGE_TARGETS}).")

    def _emit_status(tool: str, label: str, detail: str, pct: int) -> None:
        if emit is not None:
            emit({
                "type": "tool_status",
                "tool": tool,
                "status": "running",
                "label": label,
                "detail": detail,
                "progress_pct": pct,
            })

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelledError("Stage cancelled by client disconnect.")

    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    existing_pid = (req.project_id or "").strip() or None
    existing_manifest: Optional[Dict[str, Any]] = None
    if existing_pid is not None:
        validate_project_dir(PROJECTS_DIR, existing_pid)
        existing_manifest = store_load_manifest(PROJECTS_DIR, existing_pid)

    merged_spec_raw: Dict[str, Any] = {}
    if existing_manifest and isinstance(existing_manifest.get("spec"), dict):
        merged_spec_raw.update(existing_manifest["spec"])
    if isinstance(req.spec, dict):
        merged_spec_raw.update(req.spec)
    if req.size_preset and req.size_preset in SIZE_PRESETS_MM:
        pw, ph = SIZE_PRESETS_MM[req.size_preset]
        merged_spec_raw["size_preset"] = req.size_preset
        merged_spec_raw["w_mm"] = pw
        merged_spec_raw["h_mm"] = ph
        merged_spec_raw["_apply_size_preset"] = True

    spec, spec_dict = _normalize_draft_spec_dict(merged_spec_raw)
    norm_regions = normalize_region_annotations(req.region_annotations)
    reg_prompt_block = format_region_annotations_prompt(norm_regions)
    is_holiday = bool(_HOLIDAY_MOTIF_RE.search(f"{spec.prompt} {req.refinement_notes} {req.iterative_notes} {reg_prompt_block}"))

    # --- STAGE 1: CONCEPT ARTWORK MOCKUP ("source") ---
    if stage == "source":
        _emit_status("generate_concept_mockup", "Sketching concept mockup…", f"Preparing {_describe_spec_brief(spec_dict)}", 18)
        _check_cancel()

        src_rgb = None
        source_origin = "studio"
        existing_src = load_confined_image_rgb(PROJECTS_DIR / existing_pid, "source.png") if existing_pid else None
        clean_ref = (req.refinement_notes or "").strip()
        if reg_prompt_block and reg_prompt_block not in clean_ref:
            eff_ref = f"{clean_ref}\n{reg_prompt_block}".strip() if clean_ref else reg_prompt_block
        else:
            eff_ref = clean_ref

        if req.sample_id and req.sample_id.strip():
            src_rgb = prompt_brief.load_sample_image(req.sample_id.strip())
            source_origin = f"sample:{req.sample_id.strip()}"
        elif existing_src is not None and norm_regions and resolved_key:
            _emit_status("generate_concept_mockup", "Applying Nano Banana region highlight edit…", eff_ref[:120], 45)
            src_rgb = _edit_concept_with_gemini(existing_src, spec, clean_ref, resolved_key, region_annotations=norm_regions)
            source_origin = "nano_banana_region_edit"
        elif existing_src is not None and norm_regions and not resolved_key:
            _emit_status("generate_concept_mockup", "Applying localized cardstock region edit…", eff_ref[:120], 48)
            src_rgb = _apply_offline_region_edit(existing_src, spec, norm_regions)
            source_origin = "offline_region_edit"
        elif existing_src is not None and clean_ref and resolved_key:
            _emit_status("generate_concept_mockup", "Refining concept mockup…", clean_ref[:120], 45)
            src_rgb = _edit_concept_with_gemini(existing_src, spec, clean_ref, resolved_key)
            source_origin = "gemini_edit"
        elif resolved_key and (existing_src is None or req.force_regenerate or clean_ref):
            _emit_status("generate_concept_mockup", "Generating concept artwork with Gemini…", "Rendering cardstock-native flat gouache concept", 45)
            eff_prompt = f"{spec.prompt}. Visual refinement: {eff_ref}" if eff_ref else spec.prompt
            opt = prompt_brief.optimize(
                eff_prompt,
                spec.mode,
                spec.custom_text,
                parse_quoted_text=False,
                custom_palette=spec.custom_palette,
                frame_shape=spec.frame_shape,
                w_mm=spec.w_mm,
                h_mm=spec.h_mm,
            )
            src_rgb = prompt_brief.generate_with_gemini_api(
                opt["optimized_prompt"],
                resolved_key,
                w_mm=spec.w_mm,
                h_mm=spec.h_mm,
                custom_palette=spec.custom_palette,
            )
            source_origin = "gemini_api"
        elif existing_src is not None and not req.force_regenerate and not clean_ref:
            src_rgb = existing_src
            source_origin = str((existing_manifest or {}).get("source_origin") or "studio")
        else:
            _emit_status("generate_concept_mockup", "VIBECUT // Sketching concept preview…", "Synthesizing flat-gouache VibeCut concept", 52)
            src_rgb = _render_offline_studio_sketch(spec, eff_ref)
            source_origin = "offline_sketch"

        _check_cancel()
        pid = existing_pid or f"proj_{uuid.uuid4().hex[:10]}"
        if existing_pid is None:
            stage_dir = PROJECTS_DIR / f"._gen_stage_{os.getpid()}_{pid}_{uuid.uuid4().hex[:8]}"
            stage_dir.mkdir(parents=True, exist_ok=True)
            try:
                src_tmp = stage_dir / "source.tmp.png"
                Image.fromarray(src_rgb).save(src_tmp, format="PNG")
                src_tmp.replace(stage_dir / "source.png")
                history = [f"Concept mockup ({source_origin})"]
                manifest = _write_draft_manifest(
                    stage_dir, pid, 1, "source", spec, history, {"source_img": "source.png"}, source_origin=source_origin
                )
                with get_project_lock(pid, projects_dir=PROJECTS_DIR):
                    stage_dir.replace(PROJECTS_DIR / pid)
                    if norm_regions:
                        _, manifest = _persist_project_region_annotations(
                            PROJECTS_DIR / pid,
                            pid,
                            norm_regions,
                            target_artifact="source_img",
                        )
            finally:
                if stage_dir.exists():
                    shutil.rmtree(stage_dir, ignore_errors=True)
        else:
            with get_project_lock(pid, projects_dir=PROJECTS_DIR):
                pdir = validate_project_dir(PROJECTS_DIR, pid)
                cur_man = store_load_manifest(PROJECTS_DIR, pid)
                new_ver = int(cur_man.get("version", 1)) + 1
                history = list(cur_man.get("edit_history") or []) + [
                    f"Concept refinement: {clean_ref[:100]}" if clean_ref else f"Concept mockup ({source_origin})"
                ]
                src_tmp = pdir / "source.tmp.png"
                Image.fromarray(src_rgb).save(src_tmp, format="PNG")
                src_tmp.replace(pdir / "source.png")
                for stale in ("adapted.png", "adaptation_plan.json"):
                    st_p = pdir / stale
                    if st_p.is_file() and not st_p.is_symlink():
                        st_p.unlink(missing_ok=True)
                manifest = _write_draft_manifest(
                    pdir, pid, new_ver, "source", spec, history, {"source_img": "source.png"}, source_origin=source_origin
                )
                if norm_regions:
                    _, manifest = _persist_project_region_annotations(pdir, pid, norm_regions, target_artifact="source_img")

        http_proj = _attach_http_file_urls(manifest, expected_project_id=pid)
        offline_note = (
            " (Using an offline VibeCut atelier sketch — connect a Gemini API key anytime for bespoke AI artwork, or drop in your own image.)"
            if source_origin == "offline_sketch"
            else ""
        )
        return {
            "stage": "source",
            "project_id": pid,
            "project": http_proj,
            "hero_objects": _extract_hero_objects(spec.prompt, spec_dict, manifest),
            "assistant_summary": (
                f"Here's the concept mockup for your {_describe_spec_brief(spec_dict)}.{offline_note} "
                "Take a look — tell me any composition changes you'd like, or translate it into flat cardstock layers next."
            ),
            "quick_replies": _build_stage_quick_replies("source", spec_dict, is_holiday),
            "suggested_action": {
                "tool": "adapt_to_cardstock_plan",
                "label": "Translate to Flat Cardstock Plan",
                "args": {"stage": "adapted"},
            },
        }

    # --- STAGE 2: FLAT CARDSTOCK ADAPTATION PLAN ("adapted") ---
    if stage == "adapted":
        pid = existing_pid
        if pid is None or load_confined_image_rgb(PROJECTS_DIR / pid, "source.png") is None:
            src_res = _execute_project_stage_sync(
                ProjectStageRequest(
                    stage="source",
                    project_id=pid,
                    spec=spec_dict,
                    size_preset=req.size_preset,
                    sample_id=req.sample_id,
                    refinement_notes=req.refinement_notes,
                    api_key=req.api_key,
                ),
                resolved_key=resolved_key,
                emit=emit,
                cancel_event=cancel_event,
            )
            pid = str(src_res["project_id"])

        assert pid is not None
        _emit_status("adapt_to_cardstock_plan", "Planning flat cardstock depth layers…", "Keeping your concept art frozen while assigning paper swatches", 32)
        _check_cancel()

        pdir_read = validate_project_dir(PROJECTS_DIR, pid)
        src_rgb = load_confined_image_rgb(pdir_read, "source.png")
        if src_rgb is None:
            raise ProjectNotFoundError("Project source raster (source.png) not found.")

        eff_notes = (req.iterative_notes or "").strip() or (spec.adaptation_notes or "").strip()
        if reg_prompt_block and reg_prompt_block not in eff_notes:
            eff_notes = f"{eff_notes}\n{reg_prompt_block}".strip() if eff_notes else reg_prompt_block
        if eff_notes:
            spec = replace(spec, adaptation_notes=eff_notes)
            spec_dict = {**spec.to_dict(), "size_preset": _size_preset_for_dims(spec.w_mm, spec.h_mm)}

        callout_rgb_adapt = None
        if norm_regions:
            from engine.ai_driver import render_region_callout_image
            callout_rgb_adapt = render_region_callout_image(src_rgb, norm_regions)

        def _adapt_cb(ev: Dict[str, Any]) -> None:
            if emit is not None:
                phase = str(ev.get("phase") or "adapt")
                pct = 48 if phase == "adapt_plan" else 76
                _emit_status(
                    "adapt_to_cardstock_plan",
                    "Translating into flat cardstock layers…",
                    str(ev.get("detail") or "Assigning flat matte cardstock swatches"),
                    pct,
                )

        if ai_driver is not None:
            plan_dict = ai_driver.plan_director(src_rgb, spec, iterative_notes=eff_notes)
            adapted_rgb = ai_driver.realize_image(
                spec.prompt,
                src_rgb,
                spec,
                plan_dict,
                iterative_notes=eff_notes,
                region_callout_rgb=callout_rgb_adapt,
                region_annotations=norm_regions or None,
            )
        else:
            adapted_rgb, plan_dict = scene_adapter.adapt_scene(
                src_rgb,
                spec,
                api_key=resolved_key,
                iterative_notes=eff_notes,
                progress_cb=_adapt_cb,
            )
            if norm_regions and not resolved_key:
                adapted_rgb = _apply_offline_region_edit(adapted_rgb, spec, norm_regions)
        _check_cancel()
        planned_swatches = _planned_swatches_from_plan(plan_dict, spec_dict)

        with get_project_lock(pid, projects_dir=PROJECTS_DIR):
            pdir = validate_project_dir(PROJECTS_DIR, pid)
            cur_man = store_load_manifest(PROJECTS_DIR, pid)
            new_ver = int(cur_man.get("version", 1)) + 1
            history = list(cur_man.get("edit_history") or []) + [
                f"Cardstock plan: {eff_notes[:100]}" if eff_notes else "Flat cardstock translation"
            ]
            ad_tmp = pdir / "adapted.tmp.png"
            Image.fromarray(adapted_rgb).save(ad_tmp, format="PNG")
            ad_tmp.replace(pdir / "adapted.png")
            pl_tmp = pdir / "adaptation_plan.tmp.json"
            pl_tmp.write_text(json.dumps(json_safe(plan_dict), indent=2), encoding="utf-8")
            pl_tmp.replace(pdir / "adaptation_plan.json")
            manifest = _write_draft_manifest(
                pdir,
                pid,
                new_ver,
                "adapted",
                spec,
                history,
                {
                    "source_img": "source.png",
                    "adapted_img": "adapted.png",
                    "adaptation_plan": "adaptation_plan.json",
                },
                adaptation_plan=plan_dict,
                swatches=planned_swatches,
                source_origin=str(cur_man.get("source_origin") or "studio"),
            )
            if norm_regions:
                _, manifest = _persist_project_region_annotations(pdir, pid, norm_regions, target_artifact="adapted_img")

        http_proj = _attach_http_file_urls(manifest, expected_project_id=pid)
        essence = str(plan_dict.get("subject_essence") or plan_dict.get("story_essence") or "").strip()
        summary = (
            f"Translated into **{len(planned_swatches)} flat cardstock planes** with your concept art frozen."
            + (f" {essence}" if essence else "")
            + " Click any swatch below to swap paper colors before cutting, ask for simplification tweaks, or build the cut-ready shadow box."
        )
        return {
            "stage": "adapted",
            "project_id": pid,
            "project": http_proj,
            "hero_objects": _extract_hero_objects(spec.prompt, spec_dict, manifest, plan_dict),
            "assistant_summary": summary,
            "quick_replies": _build_stage_quick_replies("adapted", spec_dict, is_holiday),
            "suggested_action": {
                "tool": "build_and_validate_shadowbox",
                "label": "Build Physical Cut Layers & Validate",
                "args": {"stage": "build"},
            },
        }

    # --- STAGE 3: FULL PHYSICAL BUILD & CRICUT JOY XTRA CERTIFICATION ("build") ---
    _emit_status("build_and_validate_shadowbox", "Compiling cut-ready layers & checking Cricut physics…", "Hardening peel necks, planning foam tape & running CriCanvas.wasm", 15)
    _check_cancel()

    # Fast paths when an existing built project just needs a layer recolor or follow-up edit
    if existing_pid is not None:
        pdir_check = validate_project_dir(PROJECTS_DIR, existing_pid)
        has_state = _has_confined_regular_file(pdir_check, "state_masks.npz") and _has_confined_regular_file(pdir_check, "state_meta.json")
        if has_state and (req.clear_layer_color_overrides or req.layer_color_overrides):
            norm_ov = _validate_layer_override_updates(req.layer_color_overrides) if not req.clear_layer_color_overrides else None
            res = recolor_project_layers(
                pdir_check,
                norm_ov,
                run_wasm_single,
                clear_all=bool(req.clear_layer_color_overrides),
                progress_cb=emit,
                cancel_event=cancel_event,
            )
            http_proj = _attach_http_file_urls(res.to_dict(), expected_project_id=existing_pid)
            sev_cnt = len(http_proj.get("severe_defects") or [])
            summary_txt = (
                f"Updated layer colors, but **{sev_cnt} severe defect{'s' if sev_cnt != 1 else ''}** still block cutting — use **Auto-Fix & Re-stage** before sending to Design Space."
                if sev_cnt
                else f"Updated layer colors in place — certified **{res.qa_score}** ({res.layers} layers, {res.est_cut_min} min cut)."
            )
            return {
                "stage": "built",
                "project_id": existing_pid,
                "project": http_proj,
                "hero_objects": _extract_hero_objects(res.spec.get("prompt", ""), res.spec, http_proj),
                "assistant_summary": summary_txt,
                "quick_replies": _build_stage_quick_replies("built", {**res.spec, "size_preset": _size_preset_for_dims(res.spec["w_mm"], res.spec["h_mm"])}, is_holiday),
                "suggested_action": {"tool": "inspect_cut_readiness", "label": "Inspect Cut Readiness", "args": {}},
            }
        if has_state and (req.edit_prompt or "").strip():
            res = apply_followup_edit(
                pdir_check,
                req.edit_prompt.strip(),
                run_wasm_single,
                progress_cb=emit,
                cancel_event=cancel_event,
                api_key=resolved_key,
                swarm_personas=spec.swarm_personas,
                medium_autonomy=spec.medium_autonomy,
                max_orchestration_rounds=spec.max_orchestration_rounds,
            )
            http_proj = _attach_http_file_urls(res.to_dict(), expected_project_id=existing_pid)
            sev_cnt = len(http_proj.get("severe_defects") or [])
            summary_txt = (
                f"Applied your edit, but **{sev_cnt} severe defect{'s' if sev_cnt != 1 else ''}** still block cutting — review the blocker banner or click **Auto-Fix & Re-stage**."
                if sev_cnt
                else f"Applied your edit — re-certified **{res.qa_score}** ({res.layers} layers, {res.mats} mats, ~{res.est_cut_min} min)."
            )
            return {
                "stage": "built",
                "project_id": existing_pid,
                "project": http_proj,
                "hero_objects": _extract_hero_objects(res.spec.get("prompt", ""), res.spec, http_proj),
                "assistant_summary": summary_txt,
                "quick_replies": _build_stage_quick_replies("built", {**res.spec, "size_preset": _size_preset_for_dims(res.spec["w_mm"], res.spec["h_mm"])}, is_holiday),
                "suggested_action": {"tool": "inspect_cut_readiness", "label": "Inspect Cut Readiness", "args": {}},
            }

    # Ensure we have a project_id and source.png (without regenerating if already present!)
    pid = existing_pid
    if pid is None or load_confined_image_rgb(PROJECTS_DIR / pid, "source.png") is None:
        src_res = _execute_project_stage_sync(
            ProjectStageRequest(
                stage="source",
                project_id=pid,
                spec=spec_dict,
                size_preset=req.size_preset,
                sample_id=req.sample_id,
                refinement_notes=req.refinement_notes,
                api_key=req.api_key,
            ),
            resolved_key=resolved_key,
            emit=emit,
            cancel_event=cancel_event,
        )
        pid = str(src_res["project_id"])

    assert pid is not None
    with get_project_lock(pid, projects_dir=PROJECTS_DIR):
        pdir = validate_project_dir(PROJECTS_DIR, pid)
        cleanup_project_stages(pdir)
        cur_man = store_load_manifest(PROJECTS_DIR, pid)
        src_rgb = load_confined_image_rgb(pdir, "source.png")
        if src_rgb is None:
            raise ProjectNotFoundError("Project source raster (source.png) not found.")
        adapted_rgb = load_confined_image_rgb(pdir, "adapted.png")
        adapted_plan = load_confined_adaptation_plan(pdir)
        has_approved_adapt = bool(adapted_rgb is not None and isinstance(adapted_plan, dict) and not req.force_regenerate)

        new_ver = int(cur_man.get("version", 1)) + (1 if _infer_project_stage(cur_man, pdir) == "built" else 0)
        edit_history = list(cur_man.get("edit_history") or []) + ["Built & certified physical Joy Xtra bundle"]

        stage_dir = pdir / f"_edit_stage_{uuid.uuid4().hex[:8]}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        try:
            ctx: Dict[str, Any] = {
                "project_id": pid,
                "project_dir": str(stage_dir),
                "spec": spec,
                "img_rgb": src_rgb,
                "source_kind": "project_raster",
                "source_payload": None,
                "wasm_audit_fn": run_wasm_single,
                "api_key": resolved_key,
                "iterative_notes": (req.iterative_notes or spec.adaptation_notes or "").strip(),
                "patch_pass": 0,
                "cut_time_pass": 0,
            }
            if ai_driver is not None:
                ctx["ai_driver"] = ai_driver
            if has_approved_adapt:
                ctx["adapted_rgb"] = adapted_rgb
                ctx["adaptation_plan"] = adapted_plan
                ctx["skip_adapt"] = True
                ctx["write_adapted"] = False

            reporter = (
                ProgressReporter(
                    flow="resume_adapted" if has_approved_adapt else "generate",
                    project_id=pid,
                    source_kind="project_raster",
                    spec=spec,
                    emit=emit,
                    version=new_ver,
                )
                if emit is not None
                else None
            )
            try:
                orchestrate_project_ctx(
                    ctx,
                    bus_event="Studio.generate_requested",
                    reporter=reporter,
                    cancel_event=cancel_event,
                )
            except SevereQualityDefectError as exc:
                setattr(exc, "project_id", pid)
                raise
            _check_cancel()
            for req_key in ("wasm", "qa", "bom", "swatch_rows"):
                if req_key not in ctx:
                    raise RuntimeError(f"Build pipeline halted before producing {req_key!r}.")
            staged_res = persist_project(
                stage_dir, pid, new_ver, ctx["spec"], edit_history, ctx, existing_project_dir=pdir
            )
            commit_staged_files(stage_dir, pdir)
            final_man_dict = staged_res.to_dict()
            if norm_regions:
                tgt_art = (
                    "preview_25d"
                    if any(r.get("target_artifact") == "preview_25d" for r in norm_regions)
                    else str(norm_regions[0].get("target_artifact") or "preview_25d")
                )
                _, final_man_dict = _persist_project_region_annotations(
                    pdir, pid, norm_regions, target_artifact=tgt_art
                )
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)

    http_proj = _attach_http_file_urls(final_man_dict, expected_project_id=pid)
    sev_list = http_proj.get("severe_defects") or []
    cut_mode = "Cut-Only (no pen swap)" if staged_res.pen_layers == 0 else f"Cut + {staged_res.pen_layers} Joy Pen layer(s)"
    if sev_list:
        summary = (
            f"Built with **{len(sev_list)} severe defect{'s' if len(sev_list) != 1 else ''}** — "
            "**BLOCKED from cutting** until resolved. Review the red Severe Craft Defects banner above "
            "or click **Auto-Fix & Re-stage** to repair hero geometry and typography before sending to Design Space."
        )
    else:
        summary = (
            f"Your shadow box is built and certified **{staged_res.qa_score} ({staged_res.qa_overall})** "
            f"with `CriCanvas.wasm` 1:1 scale verified! **{staged_res.layers} layers**, **{staged_res.mats} mats**, "
            f"~**{staged_res.est_cut_min} min** cut time, {cut_mode}. Inspect the 3D stack, swap any layer swatch, "
            "or export directly to Cricut Design Space."
        )
    out_spec = {**staged_res.spec, "size_preset": _size_preset_for_dims(staged_res.spec["w_mm"], staged_res.spec["h_mm"])}
    return {
        "stage": "built",
        "project_id": pid,
        "project": http_proj,
        "hero_objects": _extract_hero_objects(staged_res.spec.get("prompt", ""), out_spec, http_proj),
        "assistant_summary": summary,
        "quick_replies": _build_stage_quick_replies("built", out_spec, is_holiday),
        "suggested_action": {"tool": "inspect_cut_readiness", "label": "Inspect Cut Readiness", "args": {}},
    }


@app.post("/api/chat/turn")
async def chat_turn_endpoint(req: ChatTurnRequest) -> Dict[str, Any]:
    """Fluid paper-craft assistant turn: updates draft spec, chooses studio tool, and returns contextual guidance."""
    msg = (req.message or "").strip()
    if not msg:
        raise HTTPException(status_code=400, detail="message cannot be empty.")
    if len(msg) > MAX_PROMPT_LEN:
        raise HTTPException(status_code=400, detail=f"message must be <= {MAX_PROMPT_LEN} characters.")

    active_manifest: Optional[Dict[str, Any]] = None
    stage_ctx = "none"
    if req.project_id:
        try:
            pdir = await asyncio.to_thread(validate_project_dir, PROJECTS_DIR, req.project_id)
            active_manifest = await asyncio.to_thread(store_load_manifest, PROJECTS_DIR, req.project_id)
            stage_ctx = _infer_project_stage(active_manifest, pdir)
        except ProjectNotFoundError:
            raise HTTPException(status_code=404, detail="Project not found.") from None

    seed_raw = dict(req.draft_spec) if isinstance(req.draft_spec, dict) else {}
    if active_manifest and isinstance(active_manifest.get("spec"), dict) and not seed_raw:
        seed_raw = dict(active_manifest["spec"])
    try:
        _, norm_draft = _normalize_draft_spec_dict(seed_raw, fallback_prompt=msg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    resolved_key = resolve_env_gemini_api_key(req.api_key)

    def _run_turn() -> Dict[str, Any]:
        llm_res = None
        if resolved_key:
            llm_res = _call_gemini_chat_router(
                msg,
                stage_ctx,
                norm_draft,
                active_manifest,
                req.history,
                resolved_key,
                dirty_controls=req.dirty_controls,
                revealed_controls=req.revealed_controls,
                region_annotations=req.region_annotations,
            )
        result = llm_res or _offline_chat_router(
            msg,
            stage_ctx,
            req.draft_spec,
            active_manifest,
            req.sample_id,
            dirty_controls=req.dirty_controls,
            revealed_controls=req.revealed_controls,
            region_annotations=req.region_annotations,
        )
        if result.get("tool_call", {}).get("tool") == "inspect_cut_readiness" and req.project_id:
            rep = _build_readiness_report(req.project_id)
            result["readiness"] = rep
            sev_cnt = int(rep.get("severe_defect_count", 0) or 0)
            if sev_cnt > 0:
                status_word = f"BLOCKED ({sev_cnt} severe defect{'s' if sev_cnt != 1 else ''} must be fixed before cutting)"
            else:
                status_word = "ready to cut" if rep["ready_to_cut"] else "needs review before cutting"
            bridge_note = (
                "Cricut Design Space send is locked until severe defects are resolved — use Auto-Fix & Re-stage."
                if sev_cnt > 0
                else (
                    "Design Space Bridge is connected."
                    if rep["bridge"]["bridge_ready"]
                    else "You can download the ZIP bundle or launch Design Space Bridge from the Export tab."
                )
            )
            vm = rep.get("virtual_cricut_vm")
            vm_note = ""
            if isinstance(vm, dict):
                vm_status = "PASS" if vm.get("passed") else "FAIL"
                vm_score = int(round(float(vm.get("trust_score", 0.0) or 0.0)))
                warn_cnt = int(vm.get("warning_count", 0) or 0)
                vm_warn = f" ({warn_cnt} warning{'s' if warn_cnt != 1 else ''})" if warn_cnt > 0 else ""
                vm_note = f", Virtual Cricut VM **{vm_status} · {vm_score}/100**{vm_warn}"
            result["assistant_message"] = (
                f"Checked **{req.project_id}**: **{rep['qa_score']} QA**, WASM scale "
                f"{'verified' if rep['wasm_pass'] else 'pending'}{vm_note}, **{rep['layers']} layers / {rep['mats']} mats**, "
                f"~**{rep['est_cut_min']} min** ({'Cut-Only' if rep['cut_only'] else 'includes Joy Pen'}). "
                f"Verdict: **{status_word}**. {bridge_note}"
            )
            result["tool_call"]["auto_run"] = False
        return result

    try:
        return await asyncio.to_thread(_run_turn)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.post("/api/chat/upload")
async def chat_upload_endpoint(
    file: UploadFile = File(...),
    prompt: str = Form("Custom uploaded artwork shadow box"),
    spec_json: Optional[str] = Form(None),
) -> Dict[str, Any]:
    """Upload a user image directly into a new staged 'source' craft project for conversational iteration."""
    from PIL import Image
    from concepts import prompt_brief

    raw_bytes = await _read_bounded_upload(file)
    try:
        spec_raw = json.loads(spec_json) if spec_json and spec_json.strip() else {}
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid spec_json payload.") from None
    if not isinstance(spec_raw, dict):
        spec_raw = {}
    if prompt and prompt.strip():
        spec_raw["prompt"] = prompt.strip()

    def _stage_upload() -> Dict[str, Any]:
        rgb = prompt_brief.decode_uploaded_image(raw_bytes)
        spec, spec_dict = _normalize_draft_spec_dict(spec_raw, fallback_prompt=prompt or "Uploaded artwork shadow box")
        pid = f"proj_{uuid.uuid4().hex[:10]}"
        PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
        stage_dir = PROJECTS_DIR / f"._gen_stage_{os.getpid()}_{pid}_{uuid.uuid4().hex[:8]}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        try:
            src_tmp = stage_dir / "source.tmp.png"
            Image.fromarray(rgb).save(src_tmp, format="PNG")
            src_tmp.replace(stage_dir / "source.png")
            manifest = _write_draft_manifest(
                stage_dir, pid, 1, "source", spec, ["Uploaded source artwork"], {"source_img": "source.png"}, source_origin="upload"
            )
            with get_project_lock(pid, projects_dir=PROJECTS_DIR):
                stage_dir.replace(PROJECTS_DIR / pid)
        finally:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
        http_proj = _attach_http_file_urls(manifest, expected_project_id=pid)
        is_holiday = bool(_HOLIDAY_MOTIF_RE.search(spec.prompt))
        return {
            "stage": "source",
            "project_id": pid,
            "project": http_proj,
            "draft_spec": spec_dict,
            "hero_objects": _extract_hero_objects(spec.prompt, spec_dict, manifest),
            "revealed_controls": ["size", "frame_shape", "palette"],
            "assistant_summary": (
                f"Uploaded your artwork into a {_describe_spec_brief(spec_dict)} workspace! "
                "Tell me what mood or cardstock palette you're aiming for, or let's translate it into flat cardstock layers right away."
            ),
            "quick_replies": _build_stage_quick_replies("source", spec_dict, is_holiday),
            "suggested_action": {
                "tool": "adapt_to_cardstock_plan",
                "label": "Translate to Flat Cardstock Plan",
                "args": {"stage": "adapted"},
            },
        }

    try:
        return await asyncio.to_thread(_stage_upload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.get("/api/projects/{project_id}/readiness")
async def get_project_readiness(project_id: str) -> Dict[str, Any]:
    """Return Joy Xtra cut readiness, QA checks, BOM, and Cricut Bridge status (never triggers Go)."""
    try:
        return await asyncio.to_thread(_build_readiness_report, project_id)
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found") from None


def _stream_stage_job(req: ProjectStageRequest, resolved_key: Optional[str]) -> StreamingResponse:
    """Stream human-readable studio tool-activity & progress SSE events for /api/projects/stage/stream."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()
    cancel_event = threading.Event()
    closed = False

    def _enqueue(item: Optional[Dict[str, Any]]) -> None:
        if closed and item is not None:
            return
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:
            pass

    def _run_worker() -> None:
        try:
            out = _execute_project_stage_sync(req, resolved_key, emit=_enqueue, cancel_event=cancel_event)
            _enqueue({"type": "complete", **out})
        except GenerationCancelledError:
            logger.info("Cancelled staged studio job after client disconnect.")
        except SevereQualityDefectError as exc:
            err_pid = getattr(exc, "project_id", None) or req.project_id
            payload = _build_severe_defect_payload(err_pid, exc, stage="built")
            if payload.get("project") is not None:
                sev_n = int(payload.get("severe_defect_count", 0) or 0)
                _enqueue({
                    "type": "complete",
                    **payload,
                    "assistant_summary": (
                        f"Built with **{sev_n} severe defect{'s' if sev_n != 1 else ''}** — "
                        "**BLOCKED from cutting**. Review the Severe Craft Defects banner or click **Auto-Fix & Re-stage**."
                    ),
                })
            else:
                _enqueue({"type": "error", "status_code": 422, **payload})
        except Exception as exc:
            status_code, detail = _map_generate_error(req.project_id or "staged", exc)
            if isinstance(exc, ProjectNotFoundError):
                status_code, detail = 404, str(exc) or "Project not found."
            _enqueue({"type": "error", "status_code": status_code, "detail": detail})
        finally:
            _enqueue(None)

    async def _event_stream() -> AsyncIterator[str]:
        nonlocal closed
        finished = False
        worker_future = loop.run_in_executor(_get_compute_executor(), _run_worker)
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if item is None:
                    finished = True
                    break
                yield f"data: {json.dumps(item, separators=(',', ':'))}\n\n"
        finally:
            closed = True
            if not finished:
                cancel_event.set()
            if worker_future.done() and not worker_future.cancelled():
                worker_future.exception()

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-store", "X-Accel-Buffering": "no"},
    )


@app.post("/api/projects/stage")
async def stage_project_endpoint(req: ProjectStageRequest) -> Any:
    """Run a staged studio procedure ('source' | 'adapted' | 'build') synchronously."""
    if str(req.stage or "").strip().lower() not in _VALID_STAGE_TARGETS:
        raise HTTPException(status_code=400, detail=f"Unsupported stage: {req.stage!r}")
    if req.spec is not None:
        try:
            _normalize_draft_spec_dict(req.spec)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
    resolved_key = resolve_env_gemini_api_key(req.api_key)
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(
            _get_compute_executor(),
            lambda: _execute_project_stage_sync(req, resolved_key),
        )
    except SevereQualityDefectError as exc:
        err_pid = getattr(exc, "project_id", None) or req.project_id
        payload = await asyncio.to_thread(_build_severe_defect_payload, err_pid, exc, stage="built")
        return JSONResponse(status_code=422, content=json_safe(payload))
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc) or "Project not found.") from None
    except Exception as exc:
        status_code, detail = _map_generate_error(req.project_id or "staged", exc)
        raise HTTPException(status_code=status_code, detail=detail) from None


@app.post("/api/projects/stage/stream")
async def stage_project_stream_endpoint(req: ProjectStageRequest) -> StreamingResponse:
    """Run a staged studio procedure ('source' | 'adapted' | 'build') with SSE tool-activity updates."""
    if str(req.stage or "").strip().lower() not in _VALID_STAGE_TARGETS:
        raise HTTPException(status_code=400, detail=f"Unsupported stage: {req.stage!r}")
    if req.spec is not None:
        try:
            _normalize_draft_spec_dict(req.spec)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
    if req.project_id:
        try:
            await asyncio.to_thread(validate_project_dir, PROJECTS_DIR, req.project_id)
        except ProjectNotFoundError:
            raise HTTPException(status_code=404, detail="Project not found.") from None
    resolved_key = resolve_env_gemini_api_key(req.api_key)
    return _stream_stage_job(req, resolved_key)


@app.post("/api/projects/{project_id}/annotations")
async def save_project_region_annotations_endpoint(
    project_id: str,
    req: SaveRegionAnnotationsRequest,
) -> Dict[str, Any]:
    """Persist spatial region highlights & comments and render region_callout.png for Nano Banana visual prompting."""
    def _save() -> Dict[str, Any]:
        pdir = validate_project_dir(PROJECTS_DIR, project_id)
        with get_project_lock(project_id, projects_dir=PROJECTS_DIR):
            pins, man = _persist_project_region_annotations(
                pdir,
                project_id,
                req.region_annotations,
                target_artifact=req.target_artifact,
            )
        http_proj = _attach_http_file_urls(man, expected_project_id=project_id)
        return {
            "project_id": project_id,
            "region_annotations": pins,
            "region_callout_url": (http_proj.get("files") or {}).get("region_callout"),
            "project": http_proj,
        }

    try:
        return await asyncio.to_thread(_save)
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found") from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.post("/api/projects/{project_id}/stage")
async def stage_existing_project_endpoint(project_id: str, req: ProjectStageRequest) -> Any:
    """Run a staged studio procedure against an existing project_id."""
    bound = req.model_copy(update={"project_id": project_id})
    return await stage_project_endpoint(bound)


@app.post("/api/projects/{project_id}/stage/stream")
async def stage_existing_project_stream_endpoint(project_id: str, req: ProjectStageRequest) -> StreamingResponse:
    """Stream a staged studio procedure against an existing project_id."""
    bound = req.model_copy(update={"project_id": project_id})
    return await stage_project_stream_endpoint(bound)


class MakerSuitePreviewRequest(BaseModel):
    spec: Optional[Any] = None
    swatches: Optional[Any] = None
    est_cut_min: Optional[Any] = None
    mats: Optional[Any] = None
    include_svgs: Any = False


def _safe_pos_float(raw: Any, fallback: float) -> float:
    if raw is None or isinstance(raw, bool):
        return fallback
    try:
        val = float(raw)
        return val if math.isfinite(val) and val > 0.0 else fallback
    except (TypeError, ValueError):
        return fallback


def _safe_nonneg_float(raw: Any, fallback: float) -> float:
    if raw is None or isinstance(raw, bool):
        return fallback
    try:
        val = float(raw)
        return val if math.isfinite(val) and val >= 0.0 else fallback
    except (TypeError, ValueError):
        return fallback


def _safe_nonneg_int(raw: Any, fallback: int) -> int:
    if raw is None or isinstance(raw, bool):
        return fallback
    try:
        if isinstance(raw, float) and not math.isfinite(raw):
            return fallback
        val = int(raw)
        return val if val >= 0 else fallback
    except (TypeError, ValueError, OverflowError):
        return fallback


def _get_or_materialize_project_maker_suite(project_id: str) -> Dict[str, Any]:
    """Return Maker Suite telemetry for project_id, lazily materializing missing artifacts on built projects."""
    pdir = validate_project_dir(PROJECTS_DIR, project_id)
    manifest = store_load_manifest(PROJECTS_DIR, project_id)
    raw_spec_dict = manifest.get("spec") if isinstance(manifest.get("spec"), dict) else {}
    try:
        spec_obj, _ = _normalize_draft_spec_dict(raw_spec_dict)
    except ValueError:
        spec_obj, _ = _normalize_draft_spec_dict({})
    raw_sw = manifest.get("swatches")
    valid_swatches: List[Dict[str, Any]] = []
    if isinstance(raw_sw, list):
        for item in raw_sw:
            if not isinstance(item, dict):
                continue
            hx = item.get("swatch_hex") or item.get("hex") or item.get("color")
            if isinstance(hx, str):
                try:
                    normalize_hex_color(hx)
                    valid_swatches.append(item)
                except ValueError:
                    continue
    has_svg = _has_confined_regular_file(pdir, "cricut_joy_xtra.svg")
    has_all_maker_files = (
        _has_confined_regular_file(pdir, "test_cut_coupon.svg")
        and _has_confined_regular_file(pdir, "registration_jig.svg")
        and _has_confined_regular_file(pdir, "tsuri_heatmap.json")
    )
    if has_svg and (not isinstance(manifest.get("maker_suite"), dict) or not has_all_maker_files):
        with get_project_lock(project_id, projects_dir=PROJECTS_DIR):
            manifest = store_load_manifest(PROJECTS_DIR, project_id)
            comp_w = _safe_pos_float(manifest.get("compiled_w_mm"), spec_obj.w_mm)
            comp_h = _safe_pos_float(manifest.get("compiled_h_mm"), spec_obj.h_mm)
            eff_swatches = valid_swatches or None
            if not eff_swatches:
                from engine.maker_suite import _synthesize_fallback_swatches
                eff_swatches = _synthesize_fallback_swatches(spec_obj)
            maker_res = materialize_project_maker_suite(
                pdir,
                project_id,
                spec_obj,
                swatches=eff_swatches,
                compiled_w_mm=comp_w,
                compiled_h_mm=comp_h,
                est_cut_min=_safe_nonneg_float(manifest.get("est_cut_min"), 0.0),
                mats=max(1, _safe_nonneg_int(manifest.get("mats"), max(1, len(eff_swatches)))),
                pen_layers=_safe_nonneg_int(manifest.get("pen_layers"), 0),
                multipiece_layers=_safe_nonneg_int(manifest.get("multipiece_layers"), 0)
                if not isinstance(manifest.get("multipiece_layers"), (list, tuple))
                else manifest.get("multipiece_layers"),
                wasm_audit_fn=run_wasm_single,
            )
            files = dict(manifest.get("files") or {})
            for fk, fv in (maker_res.get("extra_files") or {}).items():
                files[fk] = fv
            manifest["files"] = files
            manifest["pen_layers"] = int(maker_res.get("pen_layers", _safe_nonneg_int(manifest.get("pen_layers"), 0)))
            if maker_res.get("svg_kb"):
                manifest["svg_kb"] = float(maker_res["svg_kb"])
            manifest["maker_suite"] = json_safe(maker_res["maker_suite"])
            man_tmp = pdir / "manifest.maker.tmp.json"
            man_tmp.write_text(json.dumps(json_safe(manifest), indent=2), encoding="utf-8")
            man_tmp.replace(pdir / "manifest.json")
    elif not has_svg and not isinstance(manifest.get("maker_suite"), dict):
        manifest["maker_suite"] = json_safe(
            build_maker_suite_preview(
                spec_obj,
                swatches=valid_swatches or None,
                include_svgs=False,
            )
        )
    http_proj = json_safe(_attach_http_file_urls(manifest, expected_project_id=project_id))
    return {
        "project_id": project_id,
        "maker_suite": http_proj.get("maker_suite"),
        "files": http_proj.get("files") or {},
        "project": http_proj,
    }


@app.post("/api/maker-suite/preview")
async def maker_suite_preview_endpoint(req: MakerSuitePreviewRequest) -> Dict[str, Any]:
    """Compute stateless Maker Suite preview telemetry (and optional test-coupon / stacking-jig SVGs) from a draft CraftSpec."""
    def _compute() -> Dict[str, Any]:
        if not isinstance(req.include_svgs, bool):
            raise ValueError("include_svgs must be a boolean.")
        spec_obj, spec_dict = _normalize_draft_spec_dict(req.spec)
        preview = build_maker_suite_preview(
            spec_obj,
            swatches=req.swatches,
            est_cut_min=req.est_cut_min,
            mats=req.mats,
            include_svgs=req.include_svgs,
        )
        return json_safe({
            "spec": spec_dict,
            "maker_suite": preview,
        })

    try:
        return await asyncio.to_thread(_compute)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.get("/api/projects/{project_id}/maker-suite")
async def get_project_maker_suite_endpoint(project_id: str) -> Dict[str, Any]:
    """Return Maker Suite telemetry and artifact URLs for an existing project."""
    try:
        return await asyncio.to_thread(_get_or_materialize_project_maker_suite, project_id)
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found") from None
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid or corrupt project manifest: {exc}") from None


if WEB_DIR.is_dir():
    app.router.routes.append(
        NonApiMount("/", app=StaticFiles(directory=str(WEB_DIR), html=True), name="web")
    )
