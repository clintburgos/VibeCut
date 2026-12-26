"""Application facade mediating direct single-concept queries and SyncBus generation pipelines."""
from __future__ import annotations

import os
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

from concepts import layer_stack, prompt_brief
from contracts import (
    BundleResult,
    CraftSpec,
    GeminiSourcePayload,
    GenerationCancelledError,
    PROJECT_ID_RE,
    WasmAuditFn,
    validate_and_normalize_spec,
)
from engine.editor import recolor_project_layers, resume_project
from engine.maker_suite import apply_maker_spec_constraints
from engine.orchestrator import orchestrate_project_ctx
from engine.progress import ProgressCallback, ProgressReporter
from engine.store import get_project_lock, persist_project
from syncs.studio_syncs import STUDIO_BUS


def list_converters() -> List[Dict[str, str]]:
    """Return available ConverterBackend metadata directly from LayerStack."""
    return layer_stack.available_converters()


def list_swatch_catalog() -> Dict[str, Any]:
    """Return the full 72-color physical cardstock swatch library and curated packs."""
    return layer_stack.list_swatch_catalog()


def list_samples() -> List[Dict[str, Any]]:
    """Return the starter sample catalog directly from PromptBrief."""
    return [dict(entry) for entry in prompt_brief.SAMPLE_CATALOG]


def resolve_sample(identifier: str, filename_only: bool = False) -> Path:
    """Resolve an allowlisted starter sample path directly via PromptBrief."""
    return prompt_brief.resolve_catalog_sample_path(identifier, filename_only=filename_only)


def optimize_prompt(
    prompt: str,
    mode: str = "shadowbox_framed",
    custom_text: Optional[str] = None,
    custom_palette: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Validate and optimize a cardstock prompt directly via PromptBrief."""
    return prompt_brief.optimize(prompt, mode, custom_text, custom_palette=custom_palette)


def _assert_new_project_dir(base: Path, project_id: str) -> Path:
    """Verify projects/<project_id> is confined and free of exact or case-folded path collisions."""
    raw_dir = base / project_id
    if raw_dir.is_symlink() or (raw_dir.exists() and not raw_dir.is_dir()):
        raise ValueError("Invalid project_id path.")
    project_dir = raw_dir.resolve()
    if project_dir == base or not project_dir.is_relative_to(base):
        raise ValueError("Invalid project_id path.")
    pid_fold = project_id.casefold()
    if os.path.lexists(raw_dir) or raw_dir.exists() or any(
        entry.casefold() == pid_fold for entry in os.listdir(base)
    ):
        raise ValueError(f"Project {project_id!r} already exists.")
    return project_dir


def generate_project(
    img_rgb: Optional[np.ndarray],
    spec: CraftSpec,
    projects_dir: Path | str,
    wasm_audit_fn: WasmAuditFn,
    project_id: Optional[str] = None,
    source_kind: Optional[str] = None,
    source_payload: Any = None,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
    api_key: Optional[str] = None,
    transport: Optional[Any] = None,
) -> BundleResult:
    """Convert an image/source + CraftSpec into a certified Joy Xtra bundle staged in a hidden directory outside live projects/<id>/."""
    if wasm_audit_fn is None or not callable(wasm_audit_fn):
        raise ValueError("wasm_audit_fn is required for Joy Xtra certification.")
    spec, _ = apply_maker_spec_constraints(validate_and_normalize_spec(spec))
    valid_ids = {c["id"] for c in list_converters()}
    if spec.converter_id not in valid_ids:
        raise ValueError(f"Unknown converter_id: {spec.converter_id!r}")
    if img_rgb is None and (
        not isinstance(source_kind, str) or not source_kind.strip() or source_payload is None
    ):
        raise ValueError("Provide img_rgb or non-empty source_kind with source_payload to generate_project().")

    if project_id is None:
        project_id = f"proj_{uuid.uuid4().hex[:10]}"
    elif not isinstance(project_id, str) or not PROJECT_ID_RE.fullmatch(project_id):
        raise ValueError(f"Invalid project_id: {project_id!r}")

    base = Path(projects_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)
    _assert_new_project_dir(base, project_id)

    # Stage entire generation in a PID-tagged hidden directory so reads never see partial state,
    # startup cleanup never deletes active live processes, and failed runs never leak .locks!
    stage_dir = base / f"._gen_stage_{os.getpid()}_{project_id}_{uuid.uuid4().hex[:8]}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    try:
        eff_api_key = api_key
        if not eff_api_key and isinstance(source_payload, GeminiSourcePayload):
            eff_api_key = source_payload.api_key
        ctx: Dict[str, Any] = {
            "project_id": project_id,
            "project_dir": str(stage_dir),
            "spec": spec,
            "img_rgb": img_rgb,
            "source_kind": source_kind or "rgb",
            "source_payload": source_payload if source_payload is not None else img_rgb,
            "wasm_audit_fn": wasm_audit_fn,
            "api_key": eff_api_key,
            "iterative_notes": spec.adaptation_notes,
            "patch_pass": 0,
            "cut_time_pass": 0,
        }
        def _check_cancelled() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelledError("Generation cancelled by client disconnect.")

        reporter = (
            ProgressReporter(
                flow="generate",
                project_id=project_id,
                source_kind=ctx["source_kind"],
                spec=spec,
                emit=progress_cb,
                version=1,
            )
            if progress_cb is not None
            else None
        )
        orchestrate_project_ctx(
            ctx,
            bus_event="Studio.generate_requested",
            reporter=reporter,
            cancel_event=cancel_event,
            transport=transport,
        )
        _check_cancelled()
        for req_key in ("wasm", "qa", "bom", "swatch_rows"):
            if req_key not in ctx:
                raise RuntimeError(f"Generation pipeline halted before producing {req_key!r}.")
        src_tmp = stage_dir / "source.tmp.png"
        Image.fromarray(ctx["img_rgb"]).save(src_tmp)
        src_tmp.replace(stage_dir / "source.png")
        result = persist_project(stage_dir, project_id, 1, ctx["spec"], [], ctx)

        # Acquire per-project lock ONLY for the sub-millisecond atomic promotion into live projects/<id>!
        with get_project_lock(project_id, projects_dir=base):
            project_dir = _assert_new_project_dir(base, project_id)
            stage_dir.replace(project_dir)
        return result
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
