"""Deep upfront convergence orchestrator coordinating deterministic physics advisors and 1..4 LLM swarm personas."""
from __future__ import annotations

from dataclasses import replace
import copy
import inspect
import io
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from contracts import (
    CARDSTOCK_72_SWATCHES,
    CONTOUR_MATTE_MIN_PEEL_NECK_MM,
    CRICUT_FINISH_MATERIAL_MAP,
    DEFAULT_ZONE_FOAM_MM,
    GENTLE_HANDS_MIN_PEEL_NECK_MM,
    GeminiSourcePayload,
    GenerationCancelledError,
    MAX_LAYERS,
    OrchestrationRoundSummary,
    OrchestrationTrace,
    SVG_MAX_KB,
    SevereQualityDefectError,
    frame_layer_overhead,
    map_sub_stack_to_canonical_bonding,
    normalize_hex_color,
    normalize_object_assemblies,
    normalize_palette_finishes,
    normalize_paper_finish,
    prompt_requests_pen_accents,
    snap_to_joy_xtra_pen_hex,
)

_ORCH_TEXT_LAYER_RE = re.compile(
    r"(?:^|_)(?:bannerstencil|greetingstencil|stenciltext|stencil|banner|greeting|text|letters?)(?:_|$)",
    re.IGNORECASE,
)


def _hex_to_cielab_pure(hx: str) -> Tuple[float, float, float]:
    """Pure-stdlib sRGB '#RRGGBB' -> CIE L*a*b* (D65) for deterministic high-contrast swatch selection."""
    try:
        clean = normalize_hex_color(hx)
    except ValueError:
        return (50.0, 0.0, 0.0)
    r = int(clean[1:3], 16) / 255.0
    g = int(clean[3:5], 16) / 255.0
    b = int(clean[5:7], 16) / 255.0

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    rl, gl, bl = _lin(r), _lin(g), _lin(b)
    x = (rl * 0.4124564 + gl * 0.3575761 + bl * 0.1804375) / 0.95047
    y = (rl * 0.2126729 + gl * 0.7151522 + bl * 0.0721750) / 1.00000
    z = (rl * 0.0193339 + gl * 0.1191920 + bl * 0.9503041) / 1.08883

    def _f(t: float) -> float:
        return t ** (1.0 / 3.0) if t > 0.008856 else (7.787 * t + 16.0 / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


def _delta_e_hex_pure(hx1: str, hx2: str) -> float:
    l1, a1, b1 = _hex_to_cielab_pure(hx1)
    l2, a2, b2 = _hex_to_cielab_pure(hx2)
    return math.sqrt((l1 - l2) ** 2 + (a1 - a2) ** 2 + (b1 - b2) ** 2)


def _format_severe_defect_directives(
    qa: Optional[Dict[str, Any]],
    perceptual_audit: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Extract deduplicated exact SevereDefect messages to inject at the top of restage corrective notes."""
    raw: List[Any] = []
    if isinstance(qa, dict) and qa.get("severe_defects"):
        raw.extend(qa["severe_defects"])
    if isinstance(perceptual_audit, dict) and perceptual_audit.get("severe_defects"):
        raw.extend(perceptual_audit["severe_defects"])
    seen: set[str] = set()
    out: List[str] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        code = str(item.get("code") or "SEVERE_DEFECT").strip()
        msg = str(item.get("message") or "").strip()
        if not msg:
            continue
        line = f"[{code}] {msg}"
        key = line.lower()
        if key not in seen:
            seen.add(key)
            out.append(line)
    return out


def _resolve_ctx_text_layer_idx(ctx: Dict[str, Any]) -> Optional[int]:
    """Resolve the 0-based text/stencil layer index from ctx metadata, pinned_tail, layer_names, or spec."""
    masks = ctx.get("masks") or []
    n_m = len(masks)
    if n_m <= 0:
        return None
    explicit = ctx.get("text_layer_idx")
    if explicit is not None:
        idx = int(explicit)
        if 0 <= idx < n_m:
            return idx
    if int(ctx.get("pinned_tail", 0)) > 0:
        f_start, f_end = _frame_layer_span(ctx)
        if f_start < f_end and f_start >= 2:
            return f_start - 1
        return n_m - 1
    for mp in (ctx.get("multipiece_layers") or []):
        if isinstance(mp, dict) and mp.get("layer_idx") is not None:
            role_nm = f"{mp.get('role') or ''} {mp.get('name') or ''}".lower()
            if any(tok in role_nm for tok in ("text", "greeting", "banner", "stencil", "letter")):
                idx = int(mp["layer_idx"])
                if 0 <= idx < n_m:
                    return idx
    lnames = ctx.get("layer_names") or []
    for i in range(min(n_m, len(lnames)) - 1, -1, -1):
        if _ORCH_TEXT_LAYER_RE.search(str(lnames[i] or "")):
            return i
    sp = ctx.get("spec")
    if sp is not None and bool(str(getattr(sp, "custom_text", None) or "").strip()):
        f_start, f_end = _frame_layer_span(ctx)
        if f_start < f_end and f_start >= 2:
            return f_start - 1
    return None
from concepts import (
    assembly_guide,
    cricut_exporter,
    layer_stack,
    mat_frame,
    peel_integrity,
    prompt_brief,
    quality_gate,
    scene_adapter,
)
from engine.ai_driver import HostAgentArtifactDriver, resolve_ai_driver
from engine.maker_suite import apply_maker_spec_constraints, apply_personal_inlay_to_ctx_masks
from engine.progress import ProgressReporter
from engine.store import json_safe
from syncs.studio_syncs import (
    STUDIO_BUS,
    _LAYER_META_CANONICAL_KEYS,
    _derive_amodal_protected_indices,
    _derive_sub_stack_bondings_from_meta,
    _derive_support_layer_indices,
    _get_layer_metadata,
    _normalize_true_aperture_bboxes_px,
    _normalize_vector_rings_mm,
    _preserve_unmodified_vector_state,
    _remap_frame_sub_stack_bondings,
    _remap_layer_seq,
    _remap_object_native_state,
    _set_layer_metadata,
    _shift_object_native_indices,
    _shift_true_aperture_bboxes_px,
)


def _qa_passed_count(qa: Dict[str, Any]) -> int:
    checks = qa.get("checks") or {}
    return sum(1 for v in checks.values() if bool(v))


def _extract_failed_qa_checks(qa: Optional[Dict[str, Any]], wasm: Optional[Dict[str, Any]]) -> List[str]:
    """Return sorted list of failing QA check names (plus wasm_audit_fail if WASM failed)."""
    checks = (qa or {}).get("checks") or {}
    failed = [str(k) for k, v in checks.items() if not bool(v)]
    if wasm is not None and not bool(wasm.get("pass")) and "1_wasm_fit" not in failed:
        failed.append("wasm_audit_fail")
    return failed


def _has_actionable_aesthetic_fix(perceptual_audit: Optional[Dict[str, Any]]) -> bool:
    """Return True when Gate 4 Aesthetic Judge failed with concrete art-direction fixes or a weak axis."""
    if not isinstance(perceptual_audit, dict):
        return False
    checks = perceptual_audit.get("checks") or {}
    aes = (perceptual_audit.get("metrics") or {}).get("aesthetic_judge") or {}
    mode = str(aes.get("mode") or "").strip().lower()
    if mode in ("offline_skipped", "vlm_unavailable", "missing_preview"):
        return False
    aes_failed = (checks.get("4_aesthetic_judge") is False) or (aes.get("passed") is False)
    if not aes_failed:
        return False
    fixes = [str(f).strip() for f in (aes.get("art_direction_fixes") or []) if str(f).strip()]
    axes = aes.get("axes") if isinstance(aes.get("axes"), dict) else {}
    return bool(fixes or axes or aes.get("fatal_aesthetic_flaw"))


def _build_restage_context_prefix(
    sp: Any,
    prev_pa: Dict[str, Any],
    has_frame: bool,
) -> str:
    """Build concise upstream restage prefix carrying Aesthetic Judge fixes, worst_axis, and frame_shape context."""
    parts: List[str] = []
    aes_res = (prev_pa.get("metrics") or {}).get("aesthetic_judge") or {}
    aes_guidance = quality_gate.format_aesthetic_restage_guidance(aes_res)
    if aes_guidance:
        parts.append(aes_guidance)
    if isinstance(aes_res, dict):
        axes = aes_res.get("axes") if isinstance(aes_res.get("axes"), dict) else {}
        if axes:
            worst_ax, worst_val = min(axes.items(), key=lambda kv: float(kv[1] or 0.0))
            if f"worst_axis={worst_ax}" not in aes_guidance:
                parts.append(f"AESTHETIC PRIORITY AXIS: worst_axis={worst_ax} ({float(worst_val):.1f}/10).")
        fixes = [str(f).strip() for f in (aes_res.get("art_direction_fixes") or []) if str(f).strip()]
        if fixes and not aes_guidance:
            parts.append("ART DIRECTION FIXES: " + "; ".join(fixes[:4]) + ".")
    f_shape = str(getattr(sp, "frame_shape", None) or "none").strip() or "none"
    f_style = str(getattr(sp, "filigree_style", None) or "none").strip() or "none"
    w_mm = float(getattr(sp, "w_mm", 0.0) or 0.0)
    h_mm = float(getattr(sp, "h_mm", 0.0) or 0.0)
    if has_frame and f_shape != "none":
        parts.append(
            f"FRAME CONTEXT: Outer MatFrame bezel frame_shape='{f_shape}' (filigree='{f_style}') frames this "
            f"{w_mm:.0f}x{h_mm:.0f} mm {sp.mode} — keep all focal heroes cleanly inside the '{f_shape}' aperture "
            f"with generous breathing margin (zero rim clipping and NEVER draw an inner border inside z_planes)."
        )
    elif sp.mode in ("diecut_ornament", "diecut_cake_topper"):
        c_txt = (getattr(sp, "custom_text", None) or "").strip()
        txt_note = f", custom_text={c_txt!r} (welded banner added separately — zero duplicate banners!)" if c_txt else ""
        parts.append(
            f"FRAME CONTEXT: Standalone unframed {w_mm:.0f}x{h_mm:.0f} mm {sp.mode} (frame_shape='none'{txt_note}) — "
            "keep one crisp cohesive centered silhouette with clean negative space."
        )
    else:
        parts.append(
            f"FRAME CONTEXT: Unframed {w_mm:.0f}x{h_mm:.0f} mm {sp.mode} (frame_shape='none') — compose full-bleed with balanced margin."
        )
    return (" ".join(parts).strip() + " ") if parts else ""


def _perceptual_passed_count(perceptual_audit: Optional[Dict[str, Any]]) -> Tuple[int, int]:
    if not isinstance(perceptual_audit, dict):
        return 1, 4
    checks = perceptual_audit.get("checks") or {}
    cnt = sum(1 for v in checks.values() if bool(v))
    ok = 1 if perceptual_audit.get("overall") == "PASS" else 0
    return ok, cnt


def _blind_eye_mode_rank(perceptual_audit: Optional[Dict[str, Any]]) -> int:
    """Rank live Blind-Eye verification strictly above vlm_unavailable (live=2, offline=1, unavailable=0)."""
    if not isinstance(perceptual_audit, dict):
        return 1
    be = (perceptual_audit.get("metrics") or {}).get("blind_eye") or {}
    mode = str(be.get("mode") or "").strip()
    if mode == "live_zero_prior":
        return 2
    if mode in ("vlm_unavailable", "missing_preview"):
        return 0
    return 1


def _live_visual_mode_rank(perceptual_audit: Optional[Dict[str, Any]]) -> int:
    """Rank live visual verification confidence (both live=3, single live=2, offline/partial=1, unavailable=0)."""
    if not isinstance(perceptual_audit, dict):
        return 1
    metrics = perceptual_audit.get("metrics") or {}
    be = metrics.get("blind_eye") or {}
    aes = metrics.get("aesthetic_judge") or {}
    be_mode = str(be.get("mode") or "").strip()
    aes_mode = str(aes.get("mode") or "").strip()
    be_live = be_mode == "live_zero_prior" or (be_mode == "" and be.get("visual_craft_score") is not None)
    aes_live = aes_mode == "live_aesthetic_judge" or (aes_mode == "" and aes.get("aesthetic_score") is not None)
    be_unavail = be_mode in ("vlm_unavailable", "missing_preview")
    aes_unavail = aes_mode in ("vlm_unavailable", "missing_preview")
    if be_live and aes_live:
        return 3
    if (be_live or aes_live) and not (be_unavail or aes_unavail):
        return 2
    if be_live or aes_live:
        return 1
    if be_unavail or aes_unavail:
        return 0
    return 1


def _blind_eye_rank_score(perceptual_audit: Optional[Dict[str, Any]], default_offline: float) -> float:
    """Extract numeric Blind-Eye score without inflating vlm_unavailable to a passing fallback."""
    be = ((perceptual_audit or {}).get("metrics") or {}).get("blind_eye") or {}
    if be.get("visual_craft_score") is not None:
        return float(be["visual_craft_score"])
    if be.get("mode") in ("vlm_unavailable", "missing_preview"):
        return 0.0
    return float(default_offline)


def _combined_visual_score(
    perceptual_audit: Optional[Dict[str, Any]],
    default_offline: float = 7.5,
) -> float:
    """Weight live visual quality heavily toward Aesthetic Judge (65% Aesthetic + 35% Blind-Eye).

    Falls back cleanly to whichever live score is present; returns 0.0 when unavailable/missing
    and 7.5 for keyless offline_skipped mode.
    """
    if not isinstance(perceptual_audit, dict):
        return float(default_offline)
    metrics = perceptual_audit.get("metrics") or {}
    aes = metrics.get("aesthetic_judge") or {}
    be = metrics.get("blind_eye") or {}
    aes_mode = str(aes.get("mode") or "").strip()
    be_mode = str(be.get("mode") or "").strip()
    aes_unavail = aes_mode in ("vlm_unavailable", "missing_preview")
    be_unavail = be_mode in ("vlm_unavailable", "missing_preview")

    aes_val = (
        float(aes["aesthetic_score"])
        if (not aes_unavail and aes.get("aesthetic_score") is not None)
        else None
    )
    be_val = (
        float(be["visual_craft_score"])
        if (not be_unavail and be.get("visual_craft_score") is not None)
        else None
    )
    if aes_val is not None and be_val is not None:
        return round(0.65 * aes_val + 0.35 * be_val, 2)
    if aes_val is not None:
        return round(aes_val, 2)
    if be_val is not None:
        return round(be_val, 2)
    if aes_unavail or be_unavail:
        return 0.0
    return float(default_offline)


def _aesthetic_passed_flag(perceptual_audit: Optional[Dict[str, Any]]) -> int:
    """Return 1 if Gate 4 Aesthetic Judge passed (or offline_skipped/absent), else 0."""
    if not isinstance(perceptual_audit, dict):
        return 1
    checks = perceptual_audit.get("checks") or {}
    if "4_aesthetic_judge" in checks:
        return 1 if bool(checks["4_aesthetic_judge"]) else 0
    aes = (perceptual_audit.get("metrics") or {}).get("aesthetic_judge") or {}
    if "passed" in aes:
        return 1 if bool(aes["passed"]) else 0
    if str(aes.get("mode") or "").strip() in ("vlm_unavailable", "missing_preview"):
        return 0
    return 1


def _resolve_final_status(
    qa: Dict[str, Any],
    wasm: Dict[str, Any],
    perceptual_audit: Optional[Dict[str, Any]],
    *,
    last_critic_passed: Optional[bool],
    has_llm: bool,
) -> str:
    """Resolve final status; any severe defect forces FAIL, and online PASS requires QA+WASM+Perceptual 4/4 plus live Blind-Eye >= 8.0 and live Aesthetic >= 8.0."""
    pa = perceptual_audit if isinstance(perceptual_audit, dict) else {}
    has_severe = bool(
        (qa or {}).get("severe_defects")
        or pa.get("severe_defects")
        or pa.get("fatal_aesthetic_flaw")
        or (((pa.get("metrics") or {}).get("aesthetic_judge") or {}).get("fatal_aesthetic_flaw"))
    )
    if has_severe:
        return "FAIL"
    final_qa_pass = qa.get("overall") == "PASS" and bool(wasm.get("pass"))
    if not final_qa_pass:
        return "FAIL"
    perceptual_pass = pa.get("overall") == "PASS"
    if not perceptual_pass:
        return "NEEDS_REVIEW"

    metrics = pa.get("metrics") or {}
    be = metrics.get("blind_eye") or {}
    be_mode = str(be.get("mode") or "").strip()
    be_score = be.get("visual_craft_score")
    live_blind_eye_pass = bool(
        be_mode == "live_zero_prior"
        and be_score is not None
        and float(be_score) >= 8.0
    )

    aes = metrics.get("aesthetic_judge") or {}
    aes_mode = str(aes.get("mode") or "").strip()
    aes_score = aes.get("aesthetic_score")
    live_aesthetic_pass = bool(
        aes_mode == "live_aesthetic_judge"
        and aes.get("passed") is True
        and aes_score is not None
        and float(aes_score) >= 8.0
    )

    if not has_llm:
        both_offline = (
            be_mode in ("", "offline_skipped")
            and aes_mode in ("", "offline_skipped")
        )
        if both_offline or (live_blind_eye_pass and live_aesthetic_pass):
            return "PASS"
        return "NEEDS_REVIEW"

    if live_blind_eye_pass and live_aesthetic_pass:
        return "PASS"
    return "NEEDS_REVIEW"


def _vm_passed_flag(qa: Optional[Dict[str, Any]]) -> int:
    vm = ((qa or {}).get("metrics") or {}).get("virtual_cricut_vm")
    if isinstance(vm, dict) and "passed" in vm:
        return 1 if bool(vm.get("passed")) else 0
    return 1


def _candidate_rank(
    qa: Dict[str, Any],
    wasm: Dict[str, Any],
    foam_adv: Dict[str, Any],
    stack_adv: Dict[str, Any],
    critic_score: float,
    perceptual_audit: Optional[Dict[str, Any]] = None,
) -> Tuple[int, int, int, int, int, int, float, int, int, int, int, float]:
    pa = perceptual_audit if isinstance(perceptual_audit, dict) else {}
    has_severe = bool(
        (qa or {}).get("severe_defects")
        or pa.get("severe_defects")
        or pa.get("fatal_aesthetic_flaw")
    )
    zero_severe = 0 if has_severe else 1
    qa_pass = 1 if (qa.get("overall") == "PASS" and bool(wasm.get("pass")) and not has_severe) else 0
    vm_pass = _vm_passed_flag(qa)
    perc_ok, perc_cnt = _perceptual_passed_count(perceptual_audit)
    live_visual_rank = _live_visual_mode_rank(perceptual_audit)
    combined_visual_score = _combined_visual_score(perceptual_audit)
    aes_pass = _aesthetic_passed_flag(perceptual_audit)
    return (
        zero_severe,
        qa_pass,
        vm_pass,
        _qa_passed_count(qa),
        live_visual_rank,
        perc_ok,
        round(combined_visual_score, 1),
        aes_pass,
        perc_cnt,
        1 if foam_adv.get("parallax_ok") else 0,
        1 if stack_adv.get("peel_ok") else 0,
        float(critic_score),
    )


def _sync_multipiece_after_harden(ctx: Dict[str, Any], hard_log: Any) -> None:
    """Propagate remapped multipiece_layer_indices from peel_integrity.harden_stack and keep multipiece_layers aligned."""
    sp = ctx["spec"]
    if not sp.allow_multipiece_applique:
        ctx["multipiece_layer_indices"] = []
        ctx["multipiece_layers"] = []
        return
    if not isinstance(hard_log, dict) or "multipiece_layer_indices" not in hard_log:
        return
    n_m = len(ctx.get("masks") or [])
    remapped_mp = sorted({int(i) for i in hard_log["multipiece_layer_indices"] if 0 <= int(i) < n_m})
    ctx["multipiece_layer_indices"] = remapped_mp
    old_mp = sorted(
        [
            dict(e)
            for e in (ctx.get("multipiece_layers") or [])
            if isinstance(e, dict) and e.get("layer_idx") is not None
        ],
        key=lambda e: int(e["layer_idx"]),
    )
    if len(old_mp) == len(remapped_mp):
        updated_mp: List[Dict[str, Any]] = []
        for entry, new_idx in zip(old_mp, remapped_mp):
            entry["layer_idx"] = new_idx
            updated_mp.append(entry)
        ctx["multipiece_layers"] = updated_mp
    else:
        remapped_set = set(remapped_mp)
        kept = [e for e in old_mp if int(e["layer_idx"]) in remapped_set]
        kept_idxs = {int(e["layer_idx"]) for e in kept}
        for new_idx in remapped_mp:
            if new_idx not in kept_idxs:
                kept.append({"layer_idx": new_idx})
        ctx["multipiece_layers"] = sorted(kept, key=lambda e: int(e["layer_idx"]))


def _filter_kwargs(fn: Any, candidates: Dict[str, Any]) -> Dict[str, Any]:
    """Filter optional keyword arguments against target function signature for cross-area safety."""
    params = inspect.signature(fn).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(candidates)
    return {k: v for k, v in candidates.items() if k in params}


def _resolve_frame_hexes(sp: Any, n_bevel: int) -> Tuple[str, ...]:
    """Call mat_frame.resolve_frame_hexes forwarding custom_palette & palette_locked when supported."""
    kw = _filter_kwargs(
        mat_frame.resolve_frame_hexes,
        {
            "custom_palette": sp.custom_palette,
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
        },
    )
    return mat_frame.resolve_frame_hexes(sp.pack_theme, n_bevel, sp.filigree_style, **kw)


def _build_swatch_rows_and_sync_mp(ctx: Dict[str, Any]) -> None:
    """Build swatch_rows preserving mount_type/is_multipiece_applique/piece_count and strictly sync multipiece_layers."""
    sp = ctx["spec"]
    masks = ctx.get("masks") or []
    placements = ctx.get("placements") or []
    bondings = ctx.get("bondings") or []
    swatches = ctx.get("swatches") or []
    allowed_mp_idxs = (
        {int(i) for i in (ctx.get("multipiece_layer_indices") or []) if 0 <= int(i) < len(masks)}
        if sp.allow_multipiece_applique
        else set()
    )
    mp_by_idx = {
        int(m["layer_idx"]): m
        for m in (ctx.get("multipiece_layers") or [])
        if isinstance(m, dict) and m.get("layer_idx") is not None
    }
    swatches_out: List[Dict[str, Any]] = []
    valid_mp_counts: Dict[int, int] = {}
    layer_meta_list = _get_layer_metadata(ctx)
    layer_meta_list = layer_meta_list if isinstance(layer_meta_list, list) else []
    sub_stack_list = ctx.get("sub_stack_bondings") if isinstance(ctx.get("sub_stack_bondings"), list) else []
    for idx, s in enumerate(swatches):
        lidx = int(s.get("layer_idx", idx))
        pl = placements[lidx] if 0 <= lidx < len(placements) else {}
        bond = str((pl.get("bonding") if isinstance(pl, dict) else None) or (bondings[lidx] if 0 <= lidx < len(bondings) else "FOAM_TAPE")).upper()
        actual_cc = quality_gate.count_layer_pieces(masks[lidx]) if 0 <= lidx < len(masks) else 0
        is_active_mp = bool(
            sp.allow_multipiece_applique
            and lidx in allowed_mp_idxs
            and bond == "FLAT_GLUE"
            and actual_cc > 1
        )
        if isinstance(pl, dict):
            if is_active_mp:
                pl["is_multipiece_applique"] = True
                pl["applique_piece_count"] = int(actual_cc)
            else:
                if pl.get("is_multipiece_applique"):
                    pl["is_multipiece_applique"] = False
                if "applique_piece_count" in pl:
                    pl["applique_piece_count"] = int(actual_cc)
        try:
            fin_map = normalize_palette_finishes(getattr(sp, "palette_finishes", None)) or {}
        except ValueError:
            fin_map = {}
        try:
            hx_norm = normalize_hex_color(s.get("swatch_hex"))
        except ValueError:
            hx_norm = str(s.get("swatch_hex") or "").strip().upper()
        raw_fin = s.get("finish") or fin_map.get(hx_norm) or "matte"
        try:
            fin_val = normalize_paper_finish(raw_fin)
        except ValueError:
            fin_val = "matte"
        mat_val = str(
            s.get("cricut_material")
            or CRICUT_FINISH_MATERIAL_MAP.get(fin_val, CRICUT_FINISH_MATERIAL_MAP["matte"])
        )
        row: Dict[str, Any] = {
            "layer_idx": lidx,
            "swatch_name": s["swatch_name"],
            "swatch_hex": s["swatch_hex"],
            "finish": fin_val,
            "cricut_material": mat_val,
            "bonding": bond,
            "mount_type": "FLAT_GLUE" if bond == "FLAT_GLUE" else ("BASE" if bond == "BASE_SHEET" else "FOAM_TAPE"),
            "spacer_layers": int(pl.get("spacer_layers", 1 if bond == "FOAM_TAPE" else 0)) if isinstance(pl, dict) else 0,
        }
        l_meta = layer_meta_list[lidx] if (0 <= lidx < len(layer_meta_list) and isinstance(layer_meta_list[lidx], dict)) else {}
        for opt_k in _LAYER_META_CANONICAL_KEYS:
            val = s.get(opt_k) if s.get(opt_k) is not None else l_meta.get(opt_k)
            if val is not None:
                row[opt_k] = list(val) if isinstance(val, (list, tuple)) else val
        if "sub_stack_bonding" not in row and 0 <= lidx < len(sub_stack_list) and sub_stack_list[lidx]:
            row["sub_stack_bonding"] = str(sub_stack_list[lidx])
        if is_active_mp:
            row["is_multipiece_applique"] = True
            row["piece_count"] = int(actual_cc)
            valid_mp_counts[lidx] = int(actual_cc)
        swatches_out.append(row)

    sw_by_idx = {int(r["layer_idx"]): r for r in swatches_out}
    synced_mp: List[Dict[str, Any]] = []
    if sp.allow_multipiece_applique:
        for lidx in sorted(valid_mp_counts.keys()):
            ec = dict(mp_by_idx.get(lidx, {}))
            ec["layer_idx"] = lidx
            if lidx in sw_by_idx:
                ec["swatch_hex"] = sw_by_idx[lidx]["swatch_hex"]
                ec["swatch_name"] = sw_by_idx[lidx]["swatch_name"]
                ec["bonding"] = sw_by_idx[lidx]["bonding"]
                ec["mount_type"] = sw_by_idx[lidx]["mount_type"]
            ec["piece_count"] = int(valid_mp_counts[lidx])
            ec["is_multipiece_applique"] = True
            synced_mp.append(ec)
    ctx["multipiece_layers"] = synced_mp
    ctx["multipiece_layer_indices"] = [int(e["layer_idx"]) for e in synced_mp]
    ctx["swatch_rows"] = swatches_out


def _has_populated_vector_paths(ctx: Dict[str, Any]) -> bool:
    """Return True when ctx['vector_layer_paths_pt'] carries a non-empty SVG path for every layer mask."""
    masks = ctx.get("masks") or []
    vec_d = ctx.get("vector_layer_paths_pt")
    if not masks or not isinstance(vec_d, list) or len(vec_d) != len(masks):
        return False
    return all(
        (isinstance(d, str) and bool(d.strip())) or (isinstance(d, dict) and bool(d.get("d")))
        for d in vec_d
    )


def _has_any_populated_vector_paths(ctx: Dict[str, Any]) -> bool:
    """Return True when ctx['vector_layer_paths_pt'] aligns with masks and populates at least one layer."""
    masks = ctx.get("masks") or []
    vec_d = ctx.get("vector_layer_paths_pt")
    if not masks or not isinstance(vec_d, list) or len(vec_d) != len(masks):
        return False
    return any(
        (isinstance(d, str) and bool(d.strip())) or (isinstance(d, dict) and bool(d.get("d")))
        for d in vec_d
    )


def _populate_cubic_vector_paths_pt(ctx: Dict[str, Any]) -> None:
    """Populate missing or cleared vector_layer_paths_pt entries via LayerStack.mask_to_cubic_d_pt before SVG compile."""
    masks = ctx.get("masks") or []
    if not masks:
        return
    ppm = float(ctx.get("ppm", 5.0) or 5.0)
    if ppm <= 0.0:
        return
    h_px, w_px = masks[0].shape[:2]
    mask_w_mm = float(w_px) / ppm
    mask_h_mm = float(h_px) / ppm
    if mask_w_mm <= 0.0 or mask_h_mm <= 0.0:
        return
    colors = ctx.get("colors") or []
    pinned_tail = int(ctx.get("pinned_tail", 0))
    text_idx = _resolve_ctx_text_layer_idx(ctx)
    supports_text_kw = "is_text_layer" in inspect.signature(layer_stack.mask_to_cubic_d_pt).parameters
    n_m = len(masks)
    existing = ctx.get("vector_layer_paths_pt")
    if isinstance(existing, list) and len(existing) == n_m:
        vec_d: List[Any] = list(existing)
    else:
        vec_d = [""] * n_m

    changed = False
    for i, m in enumerate(masks):
        cur = vec_d[i]
        if (isinstance(cur, str) and cur.strip()) or (isinstance(cur, dict) and cur.get("d")):
            continue
        col_i = str(colors[i]) if i < len(colors) else "#EFE3C8"
        is_txt = bool(
            (text_idx is not None and i == text_idx)
            or (text_idx is None and pinned_tail > 0 and i == n_m - 1)
        )
        try:
            cubic_kw: Dict[str, Any] = {
                "ppm": ppm,
                "fill_hex": col_i,
                "min_neck_mm": 0.0,
            }
            if supports_text_kw and is_txt:
                cubic_kw["is_text_layer"] = True
            d_i = layer_stack.mask_to_cubic_d_pt(m, mask_w_mm, mask_h_mm, **cubic_kw)
        except Exception:
            d_i = ""
        # Exact zero-tolerance outer + counter-hole guard on text/stencil layers (replaces broken d_i.count("M"))
        if d_i and is_txt:
            exp_outer, exp_holes = quality_gate.count_mask_outer_and_hole_cc(m, mask_w_mm, mask_h_mm)
            exp_ap_meta = ctx.get("expected_text_apertures")
            if exp_ap_meta is None:
                exp_ap_meta = ctx.get("expected_text_holes")
            if exp_ap_meta is not None and int(exp_ap_meta) > 0:
                exp_holes = max(exp_holes, int(exp_ap_meta))
            got_outer, got_holes = quality_gate.count_svg_outer_and_hole_components(d_i)
            if got_outer < exp_outer or got_holes < exp_holes:
                d_i = ""
            elif d_i:
                w_pt_chk = mask_w_mm * (72.0 / 25.4)
                h_pt_chk = mask_h_mm * (72.0 / 25.4)
                probe_svg = (
                    f'<svg xmlns="http://www.w3.org/2000/svg" width="{mask_w_mm:.3f}mm" '
                    f'height="{mask_h_mm:.3f}mm" viewBox="0 0 {w_pt_chk:.3f} {h_pt_chk:.3f}">'
                    f'<g id="L00_FlatGlue_Greeting_Stencil_Text"><path fill="{col_i}" d="{d_i}"/></g></svg>'
                )
                vm_txt = quality_gate.simulate_virtual_cricut(
                    probe_svg,
                    target_w_mm=mask_w_mm,
                    target_h_mm=mask_h_mm,
                    expect_pen=0,
                    allow_multipiece_layers=[0] if exp_outer > 1 else [],
                    run_wasm=False,
                    text_layer_indices=[0],
                )
                if not vm_txt.passed or vm_txt.error_count > 0:
                    d_i = ""
        if d_i and d_i.strip():
            vec_d[i] = d_i
            changed = True

    if any((isinstance(d, str) and d.strip()) or (isinstance(d, dict) and d.get("d")) for d in vec_d):
        ctx["vector_layer_paths_pt"] = vec_d
        if changed:
            ctx["vector_rings_mm"] = None


def _frame_layer_span(ctx: Dict[str, Any]) -> Tuple[int, int]:
    """Return (start_idx, end_idx) slice of trailing outer MatFrame layers, or (0, 0) when unframed."""
    sp = ctx["spec"]
    has_frame = (
        sp.mode in ("shadowbox_framed", "photo_shadowbox", "led_lightbox")
        and bool(sp.frame_shape)
        and sp.frame_shape != "none"
    )
    masks = ctx.get("masks") or []
    if not has_frame or len(masks) < 2:
        return 0, 0
    ft = int(frame_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text))
    if ft <= 0:
        return 0, 0
    f_end = len(masks)
    f_start = max(1, f_end - ft)
    return (f_start, f_end) if f_start < f_end else (0, 0)


def _is_full_sheet_frame_mask(mask: Any) -> bool:
    """Return True when mask covers >=85% along all 4 outer canvas edges."""
    if mask is None or getattr(mask, "ndim", 0) != 2 or mask.shape[0] < 4 or mask.shape[1] < 4:
        return False
    m = mask > 0
    return min(
        float(m[:2, :].any(axis=0).mean()),
        float(m[-2:, :].any(axis=0).mean()),
        float(m[:, :2].any(axis=1).mean()),
        float(m[:, -2:].any(axis=1).mean()),
    ) >= 0.85


def _is_contour_relief_ctx(ctx: Dict[str, Any]) -> bool:
    sp = ctx.get("spec")
    return str(getattr(sp, "style_profile", "classic") or "classic").strip().lower() == "contour_relief"


def _foam_advisor_kwargs(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Build hybrid/contour-relief keyword arguments for assembly_guide.advise_foam."""
    sp = ctx.get("spec")
    style_prof = str(getattr(sp, "style_profile", "classic") or "classic") if sp is not None else "classic"
    zone_mm = float(getattr(sp, "zone_foam_mm", DEFAULT_ZONE_FOAM_MM)) if sp is not None else float(DEFAULT_ZONE_FOAM_MM)
    eff_lm = _get_layer_metadata(ctx)
    n_m = len(ctx.get("masks") or [])
    dz_ids: Optional[List[Any]] = None
    lt_mm: Optional[List[Any]] = None
    if isinstance(eff_lm, list) and len(eff_lm) == n_m and n_m > 0:
        dz_ids = [m.get("depth_zone_id") if isinstance(m, dict) else None for m in eff_lm]
        lt_mm = [m.get("layer_thickness_mm") if isinstance(m, dict) else None for m in eff_lm]
    ssb = ctx.get("sub_stack_bondings")
    eff_ssb = list(ssb) if (isinstance(ssb, list) and len(ssb) == n_m) else None
    sup_map_fa = _derive_support_layer_indices(ctx, n_m)
    return _filter_kwargs(
        assembly_guide.advise_foam,
        {
            "style_profile": style_prof,
            "zone_foam_mm": zone_mm,
            "sub_stack_bondings": eff_ssb,
            "depth_zone_ids": dz_ids,
            "layer_thicknesses_mm": lt_mm,
            "layer_metadata": eff_lm if (isinstance(eff_lm, list) and len(eff_lm) == n_m) else None,
            "support_layer_indices": sup_map_fa or None,
        },
    )


def _enforce_desired_frame_bondings(ctx: Dict[str, Any]) -> Tuple[int, int]:
    """Ensure outer MatFrame layers keep canonical FOAM_TAPE (or FOAM_SPACER + flush ADHESIVE_SHEET bevels in contour_relief)."""
    f_start, f_end = _frame_layer_span(ctx)
    if f_start >= f_end:
        return 0, 0
    n_m = len(ctx.get("masks") or [])
    is_contour = _is_contour_relief_ctx(ctx)
    for key in ("desired_bondings", "bondings"):
        b_list = list(ctx.get(key) or [])
        if len(b_list) == n_m:
            for fi in range(f_start, f_end):
                b_list[fi] = "FLAT_GLUE" if (is_contour and fi > f_start) else "FOAM_TAPE"
            ctx[key] = b_list
    if is_contour:
        cur_ssb = ctx.get("sub_stack_bondings")
        if isinstance(cur_ssb, list) and len(cur_ssb) == n_m:
            ssb_copy = list(cur_ssb)
            for fi in range(f_start, f_end):
                ssb_copy[fi] = "FOAM_SPACER" if fi == f_start else "ADHESIVE_SHEET"
            ctx["sub_stack_bondings"] = ssb_copy
        cur_lm = _get_layer_metadata(ctx)
        if isinstance(cur_lm, list) and len(cur_lm) == n_m:
            lm_copy = [dict(m) if isinstance(m, dict) else {} for m in cur_lm]
            for fi in range(f_start, f_end):
                lm_copy[fi]["sub_stack_bonding"] = "FOAM_SPACER" if fi == f_start else "ADHESIVE_SHEET"
            _set_layer_metadata(ctx, lm_copy)
    if ctx.get("multipiece_layer_indices"):
        ctx["multipiece_layer_indices"] = [
            int(i) for i in ctx["multipiece_layer_indices"] if not (f_start <= int(i) < f_end)
        ]
    if ctx.get("multipiece_layers"):
        ctx["multipiece_layers"] = [
            m for m in ctx["multipiece_layers"]
            if not (isinstance(m, dict) and m.get("layer_idx") is not None and f_start <= int(m["layer_idx"]) < f_end)
        ]
    return f_start, f_end


def _has_frame_foam_defect(
    ctx: Dict[str, Any],
    placements: Optional[List[Dict[str, Any]]] = None,
    bondings: Optional[List[str]] = None,
) -> bool:
    """Return True if any outer MatFrame layer downgraded from its expected bonding or reported foam_over_air_px > 0."""
    f_start, f_end = _frame_layer_span(ctx)
    if f_start >= f_end:
        return False
    is_contour = _is_contour_relief_ctx(ctx)
    pls = placements if placements is not None else (ctx.get("placements") or [])
    bds = bondings if bondings is not None else (ctx.get("bondings") or [])
    for fi in range(f_start, f_end):
        exp_b = "FLAT_GLUE" if (is_contour and fi > f_start) else "FOAM_TAPE"
        if fi < len(bds) and str(bds[fi]).upper() != exp_b:
            return True
        if fi < len(pls) and isinstance(pls[fi], dict):
            pl = pls[fi]
            if str(pl.get("bonding", "")).upper() != exp_b:
                return True
            if int(pl.get("foam_over_air_px", 0)) > 0:
                return True
            if fi > f_start and pl.get("mount_host_layer") is not None and int(pl["mount_host_layer"]) != fi - 1:
                return True
    return False


def _invalidate_vector_slots(ctx: Dict[str, Any], indices: List[int]) -> None:
    """Clear only modified layer slots in ctx['vector_layer_paths_pt'] and ctx['vector_rings_mm'] while preserving untouched 16-ppm vectors."""
    if not indices:
        return
    masks = ctx.get("masks") or []
    old_vec = ctx.get("vector_layer_paths_pt")
    if isinstance(old_vec, list) and len(old_vec) == len(masks):
        vec_copy = list(old_vec)
        for idx in indices:
            if 0 <= int(idx) < len(vec_copy):
                vec_copy[int(idx)] = ""
        ctx["vector_layer_paths_pt"] = vec_copy
    old_vr = _normalize_vector_rings_mm(ctx.get("vector_rings_mm"), len(masks))
    if isinstance(old_vr, list) and len(old_vr) == len(masks):
        vr_copy = list(old_vr)
        for idx in indices:
            if 0 <= int(idx) < len(vr_copy):
                vr_copy[int(idx)] = []
        ctx["vector_rings_mm"] = vr_copy
    else:
        ctx["vector_rings_mm"] = None


def _plan_foam_with_frame_guard(
    ctx: Dict[str, Any],
    *,
    preserve: bool,
    is_led: bool,
    has_frame: bool,
) -> None:
    """Plan foam placements while guaranteeing outer MatFrame layers stay FOAM_TAPE on full-bleed backing."""
    sp = ctx["spec"]
    f_start, f_end = _enforce_desired_frame_bondings(ctx)

    def _run_plan() -> Tuple[List[Dict[str, Any]], List[str], List[Dict[str, Any]], List[str], List[str]]:
        mp_idxs = list(ctx.get("multipiece_layer_indices") or []) if sp.allow_multipiece_applique else None
        _enforce_desired_frame_bondings(ctx)
        desired = list(ctx.get("desired_bondings") or ctx["bondings"])
        eff_lm_pf = _get_layer_metadata(ctx)
        sup_map_pf = _derive_support_layer_indices(ctx, len(ctx["masks"]))
        amodal_prot_pf = _derive_amodal_protected_indices(ctx, len(ctx["masks"]))
        foam_kw = _filter_kwargs(
            assembly_guide.plan_foam,
            {
                "palette_finishes": getattr(sp, "palette_finishes", None),
                "palette_locked": bool(getattr(sp, "palette_locked", False)),
                "style_profile": str(getattr(sp, "style_profile", "classic") or "classic"),
                "zone_foam_mm": float(getattr(sp, "zone_foam_mm", DEFAULT_ZONE_FOAM_MM)),
                "sub_stack_bondings": ctx.get("sub_stack_bondings"),
                "layer_metadata": eff_lm_pf,
                "layer_meta": eff_lm_pf,
                "support_layer_indices": sup_map_pf or None,
                "amodal_protected_indices": amodal_prot_pf or None,
                "true_aperture_bboxes_px": ctx.get("true_aperture_bboxes_px"),
            },
        )
        return assembly_guide.plan_foam(
            ctx["masks"],
            ctx["colors"],
            desired,
            float(ctx["ppm"]),
            max_dots=20,
            preserve_colors=preserve,
            pack_theme=sp.pack_theme,
            is_led=is_led,
            has_frame=has_frame,
            multipiece_layer_indices=mp_idxs,
            **foam_kw,
        )

    placements, eff_bond, swatches, cols_72, lnames = _run_plan()

    # Pass A: If any outer MatFrame layer downgraded to FLAT_GLUE (e.g. narrow 5mm interior rabbet outweighed
    # by lower spandrel layers), extend full-bleed interior layers cleanly behind the hidden inner frame bezel.
    if f_start < f_end and _has_frame_foam_defect(ctx, placements, eff_bond):
        masks = [m.copy() for m in ctx["masks"]]
        mp_set = {int(i) for i in (ctx.get("multipiece_layer_indices") or [])} if sp.allow_multipiece_applique else set()
        base_m = masks[0] > 0
        frame_inner = masks[f_start] > 0
        backing_bezel = frame_inner & base_m
        modified_a: List[int] = []
        for k in range(1, f_start):
            if k in mp_set or not _is_full_sheet_frame_mask(masks[k]):
                continue
            orig_k = masks[k] > 0
            cand_k = orig_k | backing_bezel
            if not bool((cand_k ^ orig_k).any()):
                continue
            if not bool((cand_k ^ (masks[k - 1] > 0)).any()):
                continue
            if k + 1 < len(masks) and not bool((cand_k ^ (masks[k + 1] > 0)).any()):
                continue
            if not bool((cand_k ^ frame_inner).any()):
                continue
            if quality_gate.count_layer_pieces(cand_k) != 1:
                continue
            masks[k] = cand_k
            modified_a.append(k)
        if modified_a:
            ctx["masks"] = masks
            _invalidate_vector_slots(ctx, modified_a)
            placements, eff_bond, swatches, cols_72, lnames = _run_plan()

    # Pass B: If an outer frame layer STILL downgraded (e.g. a non-frame layer above the last full-bleed host
    # intruded into the hidden frame bezel and broke 4-sided coplanar support), trim ONLY its hidden bezel overlap.
    if f_start < f_end and _has_frame_foam_defect(ctx, placements, eff_bond):
        masks = [m.copy() for m in ctx["masks"]]
        mp_set = {int(i) for i in (ctx.get("multipiece_layer_indices") or [])} if sp.allow_multipiece_applique else set()
        base_m = masks[0] > 0
        frame_inner = masks[f_start] > 0
        backing_bezel = frame_inner & base_m
        h_idx = max(
            (k for k in range(f_start) if k not in mp_set and _is_full_sheet_frame_mask(masks[k])),
            default=0,
        )
        t_idx_b = _resolve_ctx_text_layer_idx(ctx)
        plq_idx_b = ctx.get("plaque_layer_idx")
        skip_b = {int(x) for x in (t_idx_b, plq_idx_b) if x is not None}
        modified_b: List[int] = []
        demoted_single_piece_mp: set[int] = set()
        for j in range(h_idx + 1, f_start):
            if j in skip_b:
                continue
            orig_j = masks[j] > 0
            if not bool((orig_j & backing_bezel).any()):
                continue
            orig_pcs = quality_gate.count_layer_pieces(orig_j)
            chosen_j: Optional[np.ndarray] = None
            if j not in mp_set:
                cand_trim = orig_j & (~backing_bezel)
                if (
                    bool(cand_trim.any())
                    and quality_gate.count_layer_pieces(cand_trim) <= orig_pcs
                    and bool((cand_trim ^ (masks[j - 1] > 0)).any())
                    and (j + 1 >= len(masks) or bool((cand_trim ^ (masks[j + 1] > 0)).any()))
                ):
                    chosen_j = cand_trim
            if chosen_j is None:
                cand_weld = (orig_j | backing_bezel) & base_m
                weld_pcs = quality_gate.count_layer_pieces(cand_weld)
                max_allowed_pcs = orig_pcs if j in mp_set else 1
                if (
                    bool((cand_weld ^ orig_j).any())
                    and weld_pcs <= max_allowed_pcs
                    and bool((cand_weld ^ (masks[j - 1] > 0)).any())
                    and (j + 1 >= len(masks) or bool((cand_weld ^ (masks[j + 1] > 0)).any()))
                    and bool((cand_weld ^ frame_inner).any())
                ):
                    chosen_j = cand_weld
                    if j in mp_set and weld_pcs == 1:
                        demoted_single_piece_mp.add(j)
            if chosen_j is not None:
                masks[j] = chosen_j
                modified_b.append(j)
        if modified_b:
            ctx["masks"] = masks
            if demoted_single_piece_mp:
                ctx["multipiece_layer_indices"] = [
                    int(i) for i in (ctx.get("multipiece_layer_indices") or [])
                    if int(i) not in demoted_single_piece_mp
                ]
                ctx["multipiece_layers"] = [
                    dict(m) for m in (ctx.get("multipiece_layers") or [])
                    if isinstance(m, dict) and int(m.get("layer_idx", -1)) not in demoted_single_piece_mp
                ]
            _invalidate_vector_slots(ctx, modified_b)
            placements, eff_bond, swatches, cols_72, lnames = _run_plan()

    ctx["placements"] = placements
    ctx["bondings"] = eff_bond
    ctx["swatches"] = swatches
    ctx["colors"] = cols_72
    lnames_out = list(lnames)
    raw_tname = str(ctx.get("text_layer_name") or "").strip()
    t_idx_name = _resolve_ctx_text_layer_idx(ctx)
    if raw_tname and t_idx_name is not None and 0 <= t_idx_name < len(lnames_out):
        suffix = re.sub(r"^L\d{2}_", "", raw_tname)
        lnames_out[t_idx_name] = f"L{t_idx_name:02d}_{suffix}" if suffix else raw_tname
    ctx["layer_names"] = lnames_out


def _extract_svg_cut_layer_ds(svg_path: Path) -> List[str]:
    """Extract concatenated SVG path d-strings per cut group (L00..Lnn, excluding _Pen_ groups) via stdlib XML."""
    if not svg_path.is_file():
        return []
    try:
        root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    except ET.ParseError:
        return []
    cut_ds: List[str] = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag
        if tag != "g":
            continue
        gid = str(elem.attrib.get("id") or "")
        if not gid.startswith("L") or "_Pen_" in gid:
            continue
        parts = [
            str(ch.attrib.get("d") or "").strip()
            for ch in elem.iter()
            if (ch.tag.split("}")[-1] if "}" in ch.tag else ch.tag) == "path"
            and str(ch.attrib.get("d") or "").strip()
        ]
        cut_ds.append(" ".join(parts))
    return cut_ds


_CUBIC_DEGRADATION_MIN_RATIO = 0.50


def _compile_and_recover_cubic_svg(ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Populate cubic paths, compile SVG, and resiliently recover Pass-2 polyline-degraded layers (batch + per-layer)."""
    pdir = Path(ctx["project_dir"])
    _populate_cubic_vector_paths_pt(ctx)
    text_idx_comp = _resolve_ctx_text_layer_idx(ctx)
    text_idxs_arg = [text_idx_comp] if text_idx_comp is not None else None
    sp_comp = ctx.get("spec")
    norm_vrings_c = _normalize_vector_rings_mm(ctx.get("vector_rings_mm"), len(ctx["masks"]))
    if norm_vrings_c is not None:
        ctx["vector_rings_mm"] = norm_vrings_c
    comp_kw = _filter_kwargs(
        cricut_exporter.compile_svg,
        {
            "style_profile": str(getattr(sp_comp, "style_profile", "classic") or "classic") if sp_comp is not None else "classic",
            "palette_locked": bool(getattr(sp_comp, "palette_locked", False)) if sp_comp is not None else False,
        },
    )
    res = cricut_exporter.compile_svg(
        ctx["masks"],
        ctx["colors"],
        ctx["layer_names"],
        ctx["bondings"],
        ctx.get("pen_draw_paths", []),
        float(ctx["ppm"]),
        float(ctx["target_w_mm"]),
        float(ctx["target_h_mm"]),
        pdir / "_raw.svg",
        pdir / "cricut_joy_xtra.svg",
        min_mats=int(ctx.get("wasm", {}).get("mats", 0)),
        vector_layer_paths_pt=ctx.get("vector_layer_paths_pt"),
        vector_rings_mm=norm_vrings_c,
        text_layer_indices=text_idxs_arg,
        **comp_kw,
    )
    svg_path = Path(res["svg_path"])
    ctx["svg_path"] = svg_path
    ctx["mfg"] = res["mfg"]

    masks = ctx.get("masks") or []
    n_m = len(masks)
    pinned_tail = int(ctx.get("pinned_tail", 0))
    text_idx = _resolve_ctx_text_layer_idx(ctx)
    cur_vec_pre = ctx.get("vector_layer_paths_pt")
    compiled_ds_pre = _extract_svg_cut_layer_ds(svg_path) if svg_path.is_file() else []

    def _is_preserved_hybrid_cubic(li_chk: int) -> bool:
        if not (isinstance(cur_vec_pre, list) and 0 <= li_chk < len(cur_vec_pre)):
            return False
        raw_v = cur_vec_pre[li_chk]
        v_str = raw_v.get("d", "") if isinstance(raw_v, dict) else (raw_v if isinstance(raw_v, str) else "")
        if not (isinstance(v_str, str) and ("C " in v_str or "c " in v_str)):
            return False
        if li_chk < len(compiled_ds_pre):
            c_str = compiled_ds_pre[li_chk]
            return "C " in c_str or "c " in c_str
        return True

    degraded = [
        idx
        for idx in quality_gate.inspect_svg_cubic_degradation(
            svg_path, min_line_segs=60, min_ratio=_CUBIC_DEGRADATION_MIN_RATIO
        )
        if 0 <= idx < n_m
        and not (text_idx is None and pinned_tail > 0 and idx == n_m - 1)
        and not (text_idx is not None and idx == text_idx)
        and not _is_preserved_hybrid_cubic(idx)
    ]
    if not degraded or not svg_path.is_file():
        return None

    prev_svg_bytes = svg_path.read_bytes()
    prev_mfg = copy.deepcopy(ctx["mfg"])
    prev_vec_d = copy.deepcopy(ctx.get("vector_layer_paths_pt"))
    prev_vec_r = copy.deepcopy(ctx.get("vector_rings_mm"))
    prev_adv = cricut_exporter.advise_cut(
        svg_path, ctx["colors"], float(ctx["target_w_mm"]), float(ctx["target_h_mm"])
    )

    try:
        healed_10 = quality_gate.rasterize_svg_layers_at_ppm(svg_path, ppm=10.0)
        if len(healed_10) != n_m:
            return None
        colors = ctx.get("colors") or []
        sp = ctx["spec"]
        mp_set = (
            {int(i) for i in (ctx.get("multipiece_layer_indices") or [])}
            if sp.allow_multipiece_applique
            else set()
        )
        # Preserve already-clean compiled SVG d-strings for untouched layers so recovery never degrades bystanders!
        compiled_ds = _extract_svg_cut_layer_ds(svg_path)
        cur_vec = ctx.get("vector_layer_paths_pt")
        if len(compiled_ds) == n_m:
            base_vec: List[Any] = list(compiled_ds)
        elif isinstance(cur_vec, list) and len(cur_vec) == n_m:
            base_vec = list(cur_vec)
        else:
            base_vec = [""] * n_m

        def _fit_layer_10ppm(idx: int, min_neck_mm: float) -> str:
            m10 = healed_10[idx]
            h10, w10 = m10.shape[:2]
            if h10 <= 0 or w10 <= 0:
                return ""
            col_i = str(colors[idx]) if idx < len(colors) else "#EFE3C8"
            d10 = layer_stack.mask_to_cubic_d_pt(
                m10,
                float(w10) / 10.0,
                float(h10) / 10.0,
                ppm=10.0,
                fill_hex=col_i,
                min_neck_mm=float(min_neck_mm),
            )
            return d10 if (d10 and d10.strip() and ("C " in d10 or "c " in d10)) else ""

        def _try_compile_vec(vec_try: List[Any]) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any], List[int]]:
            r_try = cricut_exporter.compile_svg(
                ctx["masks"],
                ctx["colors"],
                ctx["layer_names"],
                ctx["bondings"],
                ctx.get("pen_draw_paths", []),
                float(ctx["ppm"]),
                float(ctx["target_w_mm"]),
                float(ctx["target_h_mm"]),
                pdir / "_raw.svg",
                pdir / "cricut_joy_xtra.svg",
                min_mats=int(ctx.get("wasm", {}).get("mats", 0)),
                vector_layer_paths_pt=vec_try,
                vector_rings_mm=None,
                text_layer_indices=text_idxs_arg,
                **comp_kw,
            )
            p_try = Path(r_try["svg_path"])
            adv_try = cricut_exporter.advise_cut(
                p_try, ctx["colors"], float(ctx["target_w_mm"]), float(ctx["target_h_mm"])
            )
            deg_try = [
                di
                for di in quality_gate.inspect_svg_cubic_degradation(
                    p_try, min_line_segs=60, min_ratio=_CUBIC_DEGRADATION_MIN_RATIO
                )
                if 0 <= di < n_m
                and not (text_idx is None and pinned_tail > 0 and di == n_m - 1)
                and not (text_idx is not None and di == text_idx)
            ]
            return r_try, adv_try, deg_try

        def _is_clean_improvement(adv_try: Dict[str, Any], ref_ratio: float, deg_try: List[int], ref_deg: List[int]) -> bool:
            return bool(
                int(adv_try.get("hairpin_corners", 1)) == 0
                and int(adv_try.get("micro_jitter_segs", 1)) == 0
                and float(adv_try.get("svg_kb", 9999.0)) <= float(SVG_MAX_KB)
                and (
                    float(adv_try.get("cubic_bezier_ratio", 0.0)) > ref_ratio + 0.01
                    or (len(deg_try) < len(ref_deg) and float(adv_try.get("cubic_bezier_ratio", 0.0)) >= ref_ratio - 0.005)
                )
            )

        # Pass 1 (fast batch path): refit all degraded layers at 10 ppm with min_neck_mm=0.0 (healed_10 is already
        # post-hardened and condition_organic_silhouette_16ppm enforces 1.12mm ring-web & 1.10mm 1-CC neck invariants).
        best_vec = list(base_vec)
        best_ratio = float(prev_adv.get("cubic_bezier_ratio", 0.0))
        best_deg = list(degraded)
        best_bytes = prev_svg_bytes
        best_mfg = prev_mfg
        recovered_idxs: List[int] = []

        cand_batch = list(base_vec)
        fitted_batch: List[int] = []
        for idx in degraded:
            d10 = _fit_layer_10ppm(idx, 0.0)
            if d10:
                cand_batch[idx] = d10
                fitted_batch.append(idx)

        if fitted_batch:
            res_b, adv_b, deg_b = _try_compile_vec(cand_batch)
            if res_b is not None and _is_clean_improvement(adv_b, best_ratio, deg_b, best_deg):
                best_vec = cand_batch
                best_ratio = float(adv_b.get("cubic_bezier_ratio", 0.0))
                best_deg = deg_b
                best_bytes = Path(res_b["svg_path"]).read_bytes()
                best_mfg = res_b["mfg"]
                recovered_idxs = [i for i in fitted_batch if i not in set(deg_b)]

        # Pass 2 (per-layer resilient recovery): if batch left any degraded layers or failed due to 1 troublesome layer,
        # try each remaining degraded layer independently so 1 complex sheet NEVER blocks recovery of its siblings!
        remaining = [idx for idx in degraded if idx in set(best_deg)]
        if remaining and (not recovered_idxs or len(remaining) < len(degraded) or len(remaining) <= 6):
            for idx in remaining:
                neck_trials = (0.0,) if idx in mp_set else (0.0, 1.15)
                for neck_i in neck_trials:
                    d10 = _fit_layer_10ppm(idx, neck_i)
                    if not d10:
                        continue
                    cand_one = list(best_vec)
                    cand_one[idx] = d10
                    res_o, adv_o, deg_o = _try_compile_vec(cand_one)
                    if (
                        res_o is not None
                        and idx not in set(deg_o)
                        and _is_clean_improvement(adv_o, best_ratio, deg_o, best_deg)
                    ):
                        best_vec = cand_one
                        best_ratio = float(adv_o.get("cubic_bezier_ratio", 0.0))
                        best_deg = deg_o
                        best_bytes = Path(res_o["svg_path"]).read_bytes()
                        best_mfg = res_o["mfg"]
                        if idx not in recovered_idxs:
                            recovered_idxs.append(idx)
                        break

        if recovered_idxs and best_ratio > float(prev_adv.get("cubic_bezier_ratio", 0.0)) + 0.01:
            svg_path.write_bytes(best_bytes)
            ctx["svg_path"] = svg_path
            ctx["mfg"] = best_mfg
            ctx["vector_layer_paths_pt"] = best_vec
            ctx["vector_rings_mm"] = None
            return {
                "svg_bytes": prev_svg_bytes,
                "mfg": prev_mfg,
                "vector_layer_paths_pt": prev_vec_d,
                "vector_rings_mm": prev_vec_r,
                "base_vec": base_vec,
                "recovered_indices": sorted(recovered_idxs),
            }
    except Exception:
        pass

    svg_path.write_bytes(prev_svg_bytes)
    ctx["svg_path"] = svg_path
    ctx["mfg"] = prev_mfg
    ctx["vector_layer_paths_pt"] = prev_vec_d
    ctx["vector_rings_mm"] = prev_vec_r
    return None


def _resolve_svg_faithful_preview_masks(ctx: Dict[str, Any]) -> Tuple[List[Any], bool]:
    """Rasterize compiled SVG cut layers for 100% SVG-faithful preview/VLM parity; returns (masks_out, diverged)."""
    masks = ctx.get("masks") or []
    if not masks:
        return [], False
    pdir = Path(ctx["project_dir"]) if ctx.get("project_dir") else None
    svg_p = Path(ctx["svg_path"]) if ctx.get("svg_path") else ((pdir / "cricut_joy_xtra.svg") if pdir else None)
    if svg_p is None or not svg_p.is_file():
        return masks, False
    ppm = float(ctx.get("ppm", 5.0) or 5.0)
    w_mm = float(ctx.get("target_w_mm", 0.0) or 0.0)
    h_mm = float(ctx.get("target_h_mm", 0.0) or 0.0)
    if ppm <= 0.0 or w_mm <= 0.0 or h_mm <= 0.0:
        return masks, False
    svg_masks = quality_gate.rasterize_svg_masks_aligned(svg_p, masks, w_mm, h_mm, ppm)
    if not svg_masks or len(svg_masks) != len(masks):
        return masks, False

    text_idx = _resolve_ctx_text_layer_idx(ctx)
    diverged = False
    for idx, (sm, rm) in enumerate(zip(svg_masks, masks)):
        rm_b = rm > 0
        sm_b = sm > 0
        if idx == text_idx:
            m_out, m_hol = quality_gate.count_mask_outer_and_hole_cc(rm_b, w_mm, h_mm)
            s_out, s_hol = quality_gate.count_mask_outer_and_hole_cc(sm_b, w_mm, h_mm)
            if s_out != m_out or s_hol != m_hol:
                diverged = True
                break
        diff_px = int((sm_b ^ rm_b).sum())
        union_px = max(1, int((sm_b | rm_b).sum()))
        if float(diff_px) / float(union_px) > 0.01:
            diverged = True
            break
    return svg_masks, diverged


def _certify_current_svg(ctx: Dict[str, Any], *, has_frame: bool, is_led: bool, preserve: bool) -> Dict[str, Any]:
    """Run quality_gate.certify against ctx['svg_path'] (including Gates 11 & 12) and return the certification bundle."""
    sp = ctx["spec"]
    mp_idxs = list(ctx.get("multipiece_layer_indices") or []) if sp.allow_multipiece_applique else None
    pinned_tail = int(ctx.get("pinned_tail", 0))
    frame_tail = frame_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text) if has_frame else 0
    max_p = quality_gate.count_max_pieces(
        ctx["masks"], pinned_tail=pinned_tail, allowed_multipiece_indices=mp_idxs
    )
    pen_paths = ctx.get("pen_draw_paths", [])
    expect_pen = len({
        (int(p.get("host_layer_idx", -1)), snap_to_joy_xtra_pen_hex(str(p.get("color", "#000101")))[1])
        for p in pen_paths
        if p.get("host_layer_idx") is not None
    })
    peeler_res = ctx.get("peeler_result")
    focal_heroes = peeler_res.get("focal_heroes") if isinstance(peeler_res, dict) else None
    eff_lm_cert = _get_layer_metadata(ctx)
    sup_map_cert = _derive_support_layer_indices(ctx, len(ctx["masks"]))
    amodal_prot_cert = _derive_amodal_protected_indices(ctx, len(ctx["masks"]))
    cert_kw = _filter_kwargs(
        quality_gate.certify,
        {
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
            "palette_finishes": getattr(sp, "palette_finishes", None),
            "custom_palette": sp.custom_palette,
            "style_profile": str(getattr(sp, "style_profile", "classic") or "classic"),
            "font_style": str(getattr(sp, "font_style", "auto") or "auto"),
            "lettering_mode": str(getattr(sp, "lettering_mode", "stencil_cutout") or "stencil_cutout"),
            "zone_foam_mm": float(getattr(sp, "zone_foam_mm", DEFAULT_ZONE_FOAM_MM)),
            "sub_stack_bondings": ctx.get("sub_stack_bondings"),
            "layer_metadata": eff_lm_cert,
            "layer_meta": eff_lm_cert,
            "support_layer_indices": sup_map_cert or None,
            "amodal_protected_indices": amodal_prot_cert or None,
            "true_aperture_bboxes_px": ctx.get("true_aperture_bboxes_px"),
            "object_assemblies": ctx.get("object_assemblies"),
            "budget_compressed": bool(ctx.get("budget_compressed", False)),
        },
    )
    return quality_gate.certify(
        ctx["svg_path"],
        ctx["placements"],
        max_p,
        float(ctx["target_w_mm"]),
        float(ctx["target_h_mm"]),
        len(ctx["masks"]),
        expect_pen,
        ctx.get("wasm_audit_fn"),
        masks=ctx["masks"],
        pen_draw_paths=pen_paths,
        ppm=float(ctx["ppm"]),
        pinned_tail=pinned_tail,
        frame_tail=frame_tail,
        colors=ctx.get("colors"),
        is_led=is_led,
        source_rgb=ctx.get("img_rgb"),
        adapted_rgb=ctx.get("adapted_rgb"),
        pad_px=int(ctx.get("pad_px", 0)),
        allow_color_shift=bool(preserve),
        mode=sp.mode,
        max_layers=int(sp.max_layers),
        allow_multipiece_applique=bool(sp.allow_multipiece_applique),
        multipiece_layer_indices=mp_idxs,
        custom_text=sp.custom_text,
        adaptation_plan=ctx.get("adaptation_plan"),
        focal_heroes=focal_heroes,
        text_layer_idx=_resolve_ctx_text_layer_idx(ctx),
        text_style=ctx.get("text_style"),
        expected_text_apertures=ctx.get("expected_text_apertures"),
        expected_text_holes=ctx.get("expected_text_holes"),
        **cert_kw,
    )


def _should_reject_adjust_layer_count(ctx: Dict[str, Any], swarm_res: Dict[str, Any]) -> Tuple[bool, str]:
    """Protect structural backdrop/wall L01, major backdrop/wall layers, and essential hero swatches from adjust_layer_count."""
    prev_masks = list(ctx.get("masks") or [])
    new_masks = list(swarm_res.get("masks") or [])
    if len(new_masks) >= len(prev_masks) or not prev_masks:
        return False, ""

    mut_tools = {str(m.get("tool", "")) for m in (swarm_res.get("mutations") or []) if isinstance(m, dict)}
    if "adjust_layer_count" not in mut_tools:
        return False, ""

    prev_colors = [str(c).upper() for c in (ctx.get("colors") or [])]
    prev_bondings = [str(b).upper() for b in (ctx.get("bondings") or [])]
    auto_txt = " ".join(str(a) for a in (swarm_res.get("autonomy_applied") or []))
    dropped_indices = sorted({
        int(m.group(1))
        for m in re.finditer(r"adjust_layer_count\(dropped_L(\d+)\)", auto_txt)
        if 0 <= int(m.group(1)) < len(prev_masks)
    })

    if not dropped_indices:
        # Align prev_masks -> new_masks to infer exact dropped layer index(es)
        new_colors = [str(c).upper() for c in (swarm_res.get("colors") or [])]
        j = 0
        for i in range(len(prev_masks)):
            if j >= len(new_masks):
                dropped_indices.append(i)
                continue
            same_color = (i >= len(prev_colors) or j >= len(new_colors) or prev_colors[i] == new_colors[j])
            same_shape = prev_masks[i].shape == new_masks[j].shape
            same_mask = same_shape and not bool((prev_masks[i] != new_masks[j]).any())
            if same_color and same_mask:
                j += 1
            else:
                dropped_indices.append(i)

    if not dropped_indices:
        return False, ""

    h, w = prev_masks[0].shape[:2]
    pad_px = max(0, int(ctx.get("pad_px", 0)))
    if pad_px > 0 and (2 * pad_px + 4) <= min(h, w):
        y0, y1, x0, x1 = pad_px, h - pad_px, pad_px, w - pad_px
    else:
        y0, y1, x0, x1 = 0, h, 0, w
    int_area = max(1, (y1 - y0) * (x1 - x0))

    int_masks = [(m > 0)[y0:y1, x0:x1] for m in prev_masks]
    occ_above_by_idx: List[Any] = [None] * len(int_masks)
    running_occ = int_masks[0] & False
    for k in range(len(int_masks) - 1, -1, -1):
        occ_above_by_idx[k] = running_occ
        running_occ = running_occ | int_masks[k]

    hero_z_indices: set[int] = set()
    hero_swatch_hexes: set[str] = set()
    peeler_hero_masks: List[Any] = []
    plan = ctx.get("adaptation_plan")
    if isinstance(plan, dict):
        for container in (plan, plan.get("raw_plan")):
            if not isinstance(container, dict):
                continue
            for hr in (container.get("focal_heroes") or []):
                if isinstance(hr, dict) and hr.get("target_z_idx") is not None:
                    try:
                        hero_z_indices.add(int(hr["target_z_idx"]))
                    except (TypeError, ValueError):
                        pass
            for zp in (container.get("layer_roles") or container.get("z_planes") or []):
                if not isinstance(zp, dict):
                    continue
                try:
                    zi = int(zp.get("z_idx", -1))
                except (TypeError, ValueError):
                    continue
                if zi in hero_z_indices and zp.get("swatch_hex"):
                    hero_swatch_hexes.add(str(zp["swatch_hex"]).upper())
    peeler = ctx.get("peeler_result")
    if isinstance(peeler, dict):
        for hr in (peeler.get("focal_heroes") or []):
            if not isinstance(hr, dict):
                continue
            if hr.get("target_z_idx") is not None:
                try:
                    hero_z_indices.add(int(hr["target_z_idx"]))
                except (TypeError, ValueError):
                    pass
            hm = hr.get("mask")
            if hm is not None and getattr(hm, "shape", None) == (y1 - y0, x1 - x0):
                peeler_hero_masks.append(hm > 0)

    for drop_idx in dropped_indices:
        if not (0 <= drop_idx < len(int_masks)):
            continue
        im = int_masks[drop_idx]
        area_frac = float(int(im.sum())) / float(int_area)
        vis_m = im & (~occ_above_by_idx[drop_idx])
        vis_frac = float(int(vis_m.sum())) / float(int_area)
        touches_edges = (
            int(bool(im[0, :].any()))
            + int(bool(im[-1, :].any()))
            + int(bool(im[:, 0].any()))
            + int(bool(im[:, -1].any()))
        )
        hx = prev_colors[drop_idx] if drop_idx < len(prev_colors) else ""
        color_count = prev_colors.count(hx) if hx else 1
        bonding = prev_bondings[drop_idx] if drop_idx < len(prev_bondings) else ""

        # 1. Never drop structural base/wall L00/L01 unless it is an empty stub (<2% duplicate FLAT_GLUE)
        if drop_idx <= 1 and len(prev_masks) >= 4 and (
            area_frac >= 0.02 or color_count == 1 or bonding in ("BASE_SHEET", "FOAM_TAPE")
        ):
            return True, f"adjust_layer_count_guard(protected_L{drop_idx:02d}_structural_wall_area={area_frac:.2f})"

        # 2. Never drop a layer carrying significant scene backdrop/wall area or visible interior coverage
        if area_frac >= 0.15 or vis_frac >= 0.08 or (touches_edges >= 3 and area_frac >= 0.06):
            return True, f"adjust_layer_count_guard(protected_L{drop_idx:02d}_area={area_frac:.2f}_vis={vis_frac:.2f})"

        # 3. Never drop an essential hero layer or unique hero swatch
        if drop_idx in hero_z_indices and vis_frac >= 0.015:
            return True, f"adjust_layer_count_guard(protected_L{drop_idx:02d}_hero_z)"
        if hx and hx in hero_swatch_hexes and color_count == 1 and area_frac >= 0.015:
            return True, f"adjust_layer_count_guard(protected_L{drop_idx:02d}_hero_swatch={hx})"
        if color_count == 1:
            if len(prev_masks) <= int(getattr(ctx.get("spec"), "max_layers", 16) or 16) and area_frac >= 0.008:
                return True, f"adjust_layer_count_guard(protected_L{drop_idx:02d}_unique_swatch={hx}_area={area_frac:.3f})"
            for phm in peeler_hero_masks:
                phm_px = int(phm.sum())
                if phm_px >= 24 and float(int((im & phm).sum())) / float(phm_px) >= 0.35:
                    return True, f"adjust_layer_count_guard(protected_L{drop_idx:02d}_peeler_hero)"

    return False, ""


def _recompile_certify_and_render(ctx: Dict[str, Any]) -> None:
    """Re-run frame-guarded foam planning, cubic SVG compile/recovery, certification, previews, and ZIP packaging."""
    pdir = Path(ctx["project_dir"])
    sp = ctx["spec"]
    is_led = sp.mode == "led_lightbox"
    has_frame = sp.mode in ("shadowbox_framed", "photo_shadowbox", "led_lightbox") and bool(sp.frame_shape) and sp.frame_shape != "none"
    preserve = bool(
        (sp.pack_theme and sp.pack_theme != "Custom_72_Swatch")
        or is_led
        or bool(sp.custom_palette)
        or bool(getattr(sp, "palette_locked", False))
        or bool(sp.layer_color_overrides)
    )
    _plan_foam_with_frame_guard(ctx, preserve=preserve, is_led=is_led, has_frame=has_frame)
    _recompile_certify_only(ctx, has_frame=has_frame, is_led=is_led, preserve=preserve)

    pinned_tail = int(ctx.get("pinned_tail", 0))
    # If certification failed due to peel fractures, run deterministic multi-pass patch convergence
    for p_idx in (1, 2, 3):
        if ctx["qa"].get("overall") == "PASS" or not ctx.get("failing_layer_fragments"):
            break
        prev_masks = ctx["masks"]
        patch_kw_rc = _filter_kwargs(
            peel_integrity.patch_svg_fractures,
            {
                "layer_metadata": _get_layer_metadata(ctx),
                "support_layer_indices": _derive_support_layer_indices(ctx, len(prev_masks)) or None,
                "amodal_protected_indices": _derive_amodal_protected_indices(ctx, len(prev_masks)) or None,
                "true_aperture_bboxes_px": ctx.get("true_aperture_bboxes_px"),
            },
        )
        patched = peel_integrity.patch_svg_fractures(
            prev_masks,
            float(ctx["ppm"]),
            ctx["failing_layer_fragments"],
            pass_idx=p_idx,
            skip_top_layers=1 if (pinned_tail > 0 and not has_frame) else 0,
            is_led=is_led,
            text_layer_idx=_resolve_ctx_text_layer_idx(ctx),
            **patch_kw_rc,
        )
        ctx["masks"] = patched
        old_vec = ctx.get("vector_layer_paths_pt")
        if (
            isinstance(old_vec, list)
            and len(old_vec) == len(patched)
            and len(prev_masks) == len(patched)
        ):
            new_vec_p: List[Any] = []
            use_16ppm_patch = sp.converter_id == "semantic_adaptation" and not is_led
            glit_patch_hx = {
                str(hx).strip().upper()
                for hx, fn in (getattr(sp, "palette_finishes", None) or {}).items()
                if str(fn).strip().lower() == "glitter"
            }
            mp_patch_set = {int(x) for x in (ctx.get("multipiece_layer_indices") or [])}
            for i in range(len(patched)):
                if patched[i].shape != prev_masks[i].shape or bool((patched[i] != prev_masks[i]).any()):
                    if use_16ppm_patch and i > 0 and bool((patched[i] > 0).any()):
                        col_pi = str(ctx["colors"][i]).strip().upper() if i < len(ctx["colors"]) else "#3B4A54"
                        neck_pi = 1.44 if col_pi in glit_patch_hx else (1.14 if i in mp_patch_set else 1.22)
                        t_idx_pi = _resolve_ctx_text_layer_idx(ctx)
                        d_16_pi = layer_stack.mask_to_cubic_d_pt(
                            patched[i],
                            float(ctx["target_w_mm"]),
                            float(ctx["target_h_mm"]),
                            ppm=float(ctx["ppm"]),
                            fill_hex=col_pi,
                            min_neck_mm=neck_pi,
                            is_text_layer=bool(t_idx_pi is not None and i == int(t_idx_pi)),
                        )
                        new_vec_p.append(d_16_pi if (isinstance(d_16_pi, str) and d_16_pi.strip()) else "")
                    else:
                        new_vec_p.append("")
                else:
                    new_vec_p.append(old_vec[i])
            ctx["vector_layer_paths_pt"] = new_vec_p
        else:
            ctx["vector_layer_paths_pt"] = None
        ctx["vector_rings_mm"] = None
        _plan_foam_with_frame_guard(ctx, preserve=preserve, is_led=is_led, has_frame=has_frame)
        _recompile_certify_only(ctx, has_frame=has_frame, is_led=is_led, preserve=preserve)

    _build_swatch_rows_and_sync_mp(ctx)
    mats_final = int(ctx["wasm"].get("mats", len(ctx["masks"])))
    pins_mm = ctx.get("pin_centers_mm") or ctx.get("pin_centers") or None
    svg_preview_masks, _ = _resolve_svg_faithful_preview_masks(ctx)
    eff_lm_rc = _get_layer_metadata(ctx)
    sup_map_rc = _derive_support_layer_indices(ctx, len(ctx["masks"]))
    amodal_prot_rc = _derive_amodal_protected_indices(ctx, len(ctx["masks"]))
    rp_kw = _filter_kwargs(
        assembly_guide.render_previews,
        {
            "palette_finishes": getattr(sp, "palette_finishes", None),
            "layer_metadata": eff_lm_rc,
            "layer_meta": eff_lm_rc,
            "support_layer_indices": sup_map_rc or None,
            "amodal_protected_indices": amodal_prot_rc or None,
        },
    )
    rendered = assembly_guide.render_previews(
        ctx["project_id"],
        svg_preview_masks if svg_preview_masks else ctx["masks"],
        ctx["colors"],
        ctx["bondings"],
        ctx["swatches"],
        ctx["placements"],
        ctx.get("pen_draw_paths", []),
        float(ctx["ppm"]),
        ctx["mfg"],
        ctx["svg_path"],
        pdir,
        mats=mats_final,
        is_led=is_led,
        pin_centers_mm=pins_mm,
        multipiece_layers=ctx.get("multipiece_layers") if sp.allow_multipiece_applique else None,
        **rp_kw,
    )
    ctx["bom"] = rendered["bom"]
    pkg_kw = _filter_kwargs(
        cricut_exporter.package_zip,
        {
            "palette_finishes": getattr(sp, "palette_finishes", None),
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
        },
    )
    cricut_exporter.package_zip(
        pdir,
        ctx["project_id"],
        sp.to_dict(),
        len(ctx["masks"]),
        mats_final,
        int(ctx["wasm"].get("pen", 0)),
        float(ctx["bom"]["total_est_min"]),
        float(ctx["bom"]["total_material_cost_usd"]),
        str(ctx["qa"]["score"]),
        str(ctx["qa"]["overall"]),
        ctx["swatch_rows"],
        placements=ctx["placements"],
        has_pinholes=bool(pins_mm),
        text_style=ctx.get("text_style"),
        **pkg_kw,
    )


def _recompile_certify_only(ctx: Dict[str, Any], *, has_frame: bool, is_led: bool, preserve: bool) -> None:
    fallback_blob = _compile_and_recover_cubic_svg(ctx)
    cert = _certify_current_svg(ctx, has_frame=has_frame, is_led=is_led, preserve=preserve)
    # If 10-ppm cubic recovery caused a QA/WASM regression, first try rolling back ONLY the offending recovered
    # layer(s) while preserving all clean cubic siblings; fall back to full monotonic pre-recovery SVG if still worse.
    if fallback_blob is not None and not (cert["qa"].get("overall") == "PASS" and bool(cert["wasm"].get("pass"))):
        svg_p = Path(ctx["svg_path"])
        rec_bytes = svg_p.read_bytes() if svg_p.is_file() else None
        rec_mfg = ctx["mfg"]
        rec_vec_d = ctx.get("vector_layer_paths_pt")
        rec_vec_r = ctx.get("vector_rings_mm")
        rec_key = (
            1 if (cert["qa"].get("overall") == "PASS" and bool(cert["wasm"].get("pass"))) else 0,
            _qa_passed_count(cert["qa"]),
        )

        # Surgical per-layer drop: keep all recovered cubic layers EXCEPT any layer reporting peel fractures
        bad_frags = {int(k) for k in (cert.get("failing_layer_fragments") or {}).keys()}
        rec_idxs = {int(i) for i in (fallback_blob.get("recovered_indices") or [])}
        base_vec = fallback_blob.get("base_vec")
        bad_rec = bad_frags & rec_idxs
        if bad_rec and (rec_idxs - bad_rec) and isinstance(rec_vec_d, list) and isinstance(base_vec, list) and len(rec_vec_d) == len(base_vec):
            try:
                pdir = Path(ctx["project_dir"])
                partial_vec = list(rec_vec_d)
                for bi in bad_rec:
                    if 0 <= bi < len(partial_vec):
                        partial_vec[bi] = base_vec[bi]
                part_comp_kw = _filter_kwargs(
                    cricut_exporter.compile_svg,
                    {
                        "style_profile": str(getattr(ctx.get("spec"), "style_profile", "classic") or "classic") if ctx.get("spec") is not None else "classic",
                        "palette_locked": bool(getattr(ctx.get("spec"), "palette_locked", False)) if ctx.get("spec") is not None else False,
                    },
                )
                r_part = cricut_exporter.compile_svg(
                    ctx["masks"],
                    ctx["colors"],
                    ctx["layer_names"],
                    ctx["bondings"],
                    ctx.get("pen_draw_paths", []),
                    float(ctx["ppm"]),
                    float(ctx["target_w_mm"]),
                    float(ctx["target_h_mm"]),
                    pdir / "_raw.svg",
                    pdir / "cricut_joy_xtra.svg",
                    min_mats=int(ctx.get("wasm", {}).get("mats", 0)),
                    vector_layer_paths_pt=partial_vec,
                    vector_rings_mm=None,
                    text_layer_indices=([_resolve_ctx_text_layer_idx(ctx)] if _resolve_ctx_text_layer_idx(ctx) is not None else None),
                    **part_comp_kw,
                )
                ctx["svg_path"] = Path(r_part["svg_path"])
                ctx["mfg"] = r_part["mfg"]
                ctx["vector_layer_paths_pt"] = partial_vec
                ctx["vector_rings_mm"] = None
                part_cert = _certify_current_svg(ctx, has_frame=has_frame, is_led=is_led, preserve=preserve)
                part_key = (
                    1 if (part_cert["qa"].get("overall") == "PASS" and bool(part_cert["wasm"].get("pass"))) else 0,
                    _qa_passed_count(part_cert["qa"]),
                )
                if part_key > rec_key:
                    cert = part_cert
                    rec_key = part_key
                    rec_bytes = Path(ctx["svg_path"]).read_bytes() if Path(ctx["svg_path"]).is_file() else None
                    rec_mfg = ctx["mfg"]
                    rec_vec_d = partial_vec
                    rec_vec_r = None
            except Exception:
                pass

        if not (cert["qa"].get("overall") == "PASS" and bool(cert["wasm"].get("pass"))):
            svg_p.write_bytes(fallback_blob["svg_bytes"])
            ctx["svg_path"] = svg_p
            ctx["mfg"] = fallback_blob["mfg"]
            ctx["vector_layer_paths_pt"] = fallback_blob["vector_layer_paths_pt"]
            ctx["vector_rings_mm"] = fallback_blob["vector_rings_mm"]
            prev_cert = _certify_current_svg(ctx, has_frame=has_frame, is_led=is_led, preserve=preserve)
            prev_key = (
                1 if (prev_cert["qa"].get("overall") == "PASS" and bool(prev_cert["wasm"].get("pass"))) else 0,
                _qa_passed_count(prev_cert["qa"]),
            )
            if prev_key > rec_key:
                cert = prev_cert
            elif rec_bytes is not None:
                svg_p.write_bytes(rec_bytes)
                ctx["mfg"] = rec_mfg
                ctx["vector_layer_paths_pt"] = rec_vec_d
                ctx["vector_rings_mm"] = rec_vec_r
    ctx["wasm"] = cert["wasm"]
    ctx["qa"] = cert["qa"]
    ctx["failing_layer_fragments"] = cert["failing_layer_fragments"]


def _clone_state_value(val: Any) -> Any:
    """Safely clone mutable lists/dicts/ndarrays in baseline snapshots so repeated restores never alias."""
    if val is None or isinstance(val, (bool, int, float, str, bytes)):
        return val
    if hasattr(val, "copy") and hasattr(val, "shape") and hasattr(val, "dtype"):
        return val.copy()
    if isinstance(val, list):
        return [_clone_state_value(item) for item in val]
    if isinstance(val, tuple):
        return tuple(_clone_state_value(item) for item in val)
    if isinstance(val, dict):
        return {k: _clone_state_value(v) for k, v in val.items()}
    return copy.deepcopy(val)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _encode_rgb_png_bytes(rgb: Any) -> Optional[bytes]:
    if isinstance(rgb, np.ndarray) and rgb.ndim == 3 and rgb.shape[2] >= 3:
        buf = io.BytesIO()
        Image.fromarray(np.asarray(rgb[:, :, :3], dtype=np.uint8)).save(buf, format="PNG")
        return buf.getvalue()
    return None


def _snapshot_best_state(ctx: Dict[str, Any]) -> Dict[str, Any]:
    pdir = Path(ctx["project_dir"])
    svg_bytes = (pdir / "cricut_joy_xtra.svg").read_bytes() if (pdir / "cricut_joy_xtra.svg").is_file() else None
    depth_viz_bytes = (pdir / "depth_map_viz.png").read_bytes() if (pdir / "depth_map_viz.png").is_file() else None
    preview_25d_bytes = (pdir / "preview_25d.png").read_bytes() if (pdir / "preview_25d.png").is_file() else None
    adapted_rgb = ctx.get("adapted_rgb")
    adapted_png_bytes = (
        (pdir / "adapted.png").read_bytes()
        if (pdir / "adapted.png").is_file()
        else _encode_rgb_png_bytes(adapted_rgb)
    )
    adaptation_plan_obj = _clone_state_value(ctx.get("adaptation_plan"))
    adaptation_plan_json = (
        (pdir / "adaptation_plan.json").read_bytes()
        if (pdir / "adaptation_plan.json").is_file()
        else (
            json.dumps(json_safe(adaptation_plan_obj), indent=2).encode("utf-8")
            if isinstance(adaptation_plan_obj, dict)
            else None
        )
    )
    perceptual_audit_bytes = (
        (pdir / "perceptual_audit.json").read_bytes()
        if (pdir / "perceptual_audit.json").is_file()
        else None
    )
    state_masks_npz_bytes = (
        (pdir / "state_masks.npz").read_bytes()
        if (pdir / "state_masks.npz").is_file()
        else None
    )
    img_rgb = ctx.get("img_rgb")
    pins_raw = ctx.get("pin_centers_mm") if ctx.get("pin_centers_mm") is not None else ctx.get("pin_centers")
    pins_snap = list(pins_raw or []) if pins_raw is not None else None
    return {
        "spec": ctx["spec"],
        "img_rgb": img_rgb.copy() if img_rgb is not None else None,
        "masks": [m.copy() for m in ctx["masks"]],
        "colors": list(ctx["colors"]),
        "bondings": list(ctx["bondings"]),
        "desired_bondings": list(ctx.get("desired_bondings") or ctx["bondings"]),
        "pen_draw_paths": _clone_state_value(ctx.get("pen_draw_paths") or []),
        "multipiece_layer_indices": list(ctx.get("multipiece_layer_indices") or []),
        "multipiece_layers": _clone_state_value(ctx.get("multipiece_layers") or []),
        "interior_multipiece_layers": _clone_state_value(ctx.get("interior_multipiece_layers") or []),
        "interior_pens": _clone_state_value(ctx.get("interior_pens") or []),
        "ppm": float(ctx.get("ppm", 5.0)),
        "interior_ppm": float(ctx.get("interior_ppm", ctx.get("ppm", 5.0))),
        "target_w_mm": float(ctx.get("target_w_mm", ctx["spec"].w_mm)),
        "target_h_mm": float(ctx.get("target_h_mm", ctx["spec"].h_mm)),
        "pinned_tail": int(ctx.get("pinned_tail", 0)),
        "text_layer_idx": ctx.get("text_layer_idx"),
        "plaque_layer_idx": ctx.get("plaque_layer_idx"),
        "text_style": ctx.get("text_style"),
        "text_layer_name": ctx.get("text_layer_name"),
        "expected_text_apertures": ctx.get("expected_text_apertures"),
        "expected_text_holes": ctx.get("expected_text_holes"),
        "hero_shift_dx_px": int(ctx.get("hero_shift_dx_px", 0)),
        "hero_shift_dy_px": int(ctx.get("hero_shift_dy_px", 0)),
        "pin_centers": list(pins_snap) if pins_snap is not None else [],
        "pin_centers_mm": list(pins_snap) if pins_snap is not None else None,
        "filigree_info": _clone_state_value(ctx.get("filigree_info")),
        "pad_px": ctx.get("pad_px", 0),
        "vector_layer_paths_pt": _clone_state_value(ctx.get("vector_layer_paths_pt")),
        "vector_rings_mm": _clone_state_value(ctx.get("vector_rings_mm")),
        "interior_vector_rings_mm": _clone_state_value(ctx.get("interior_vector_rings_mm")),
        "layer_metadata": _clone_state_value(_get_layer_metadata(ctx)),
        "layer_meta": _clone_state_value(ctx.get("layer_meta")),
        "sub_stack_bondings": _clone_state_value(ctx.get("sub_stack_bondings")),
        "interior_layer_metadata": _clone_state_value(ctx.get("interior_layer_metadata") if ctx.get("interior_layer_metadata") is not None else ctx.get("interior_layer_meta")),
        "interior_layer_meta": _clone_state_value(ctx.get("interior_layer_meta")),
        "interior_sub_stack_bondings": _clone_state_value(ctx.get("interior_sub_stack_bondings")),
        "support_layer_indices": _clone_state_value(ctx.get("support_layer_indices")),
        "interior_support_layer_indices": _clone_state_value(ctx.get("interior_support_layer_indices")),
        "amodal_protected_indices": _clone_state_value(ctx.get("amodal_protected_indices")),
        "interior_amodal_protected_indices": _clone_state_value(ctx.get("interior_amodal_protected_indices")),
        "true_aperture_bboxes_px": _clone_state_value(ctx.get("true_aperture_bboxes_px")),
        "interior_true_aperture_bboxes_px": _clone_state_value(ctx.get("interior_true_aperture_bboxes_px")),
        "object_assemblies": _clone_state_value(ctx.get("object_assemblies")),
        "interior_object_assemblies": _clone_state_value(ctx.get("interior_object_assemblies")),
        "budget_compressed": bool(ctx.get("budget_compressed", False)),
        "interior_masks": [m.copy() for m in (ctx.get("interior_masks") or [])],
        "interior_colors": list(ctx.get("interior_colors") or []),
        "interior_bondings": list(ctx.get("interior_bondings") or []),
        "placements": _clone_state_value(ctx.get("placements") or []),
        "swatches": _clone_state_value(ctx.get("swatches") or []),
        "layer_names": list(ctx.get("layer_names") or []),
        "swatch_rows": _clone_state_value(ctx.get("swatch_rows") or []),
        "qa": _clone_state_value(ctx.get("qa") or {}),
        "wasm": _clone_state_value(ctx.get("wasm") or {}),
        "mfg": _clone_state_value(ctx.get("mfg") or {}),
        "bom": _clone_state_value(ctx.get("bom") or {}),
        "ready_to_cut": ctx.get("ready_to_cut"),
        "severe_defects": _clone_state_value(ctx.get("severe_defects") or []),
        "failing_layer_fragments": _clone_state_value(ctx.get("failing_layer_fragments") or []),
        "adapted_rgb": adapted_rgb.copy() if adapted_rgb is not None else None,
        "adaptation_plan": adaptation_plan_obj,
        "peeler_result": _clone_state_value(ctx.get("peeler_result")),
        "perceptual_audit": _clone_state_value(ctx.get("perceptual_audit")) if isinstance(ctx.get("perceptual_audit"), dict) else None,
        "svg_bytes": svg_bytes,
        "depth_viz_bytes": depth_viz_bytes,
        "preview_25d_bytes": preview_25d_bytes,
        "adapted_png_bytes": adapted_png_bytes,
        "adaptation_plan_json": adaptation_plan_json,
        "perceptual_audit_bytes": perceptual_audit_bytes,
        "state_masks_npz_bytes": state_masks_npz_bytes,
    }


def _restore_best_state(ctx: Dict[str, Any], snap: Dict[str, Any]) -> None:
    for k in (
        "spec", "img_rgb", "masks", "colors", "bondings", "desired_bondings",
        "pen_draw_paths", "multipiece_layer_indices", "multipiece_layers",
        "interior_multipiece_layers", "interior_pens",
        "ppm", "interior_ppm", "target_w_mm", "target_h_mm", "pinned_tail",
        "text_layer_idx", "plaque_layer_idx", "text_style", "text_layer_name",
        "expected_text_apertures", "expected_text_holes",
        "hero_shift_dx_px", "hero_shift_dy_px",
        "pin_centers", "pin_centers_mm", "filigree_info", "pad_px",
        "vector_layer_paths_pt", "vector_rings_mm", "interior_vector_rings_mm",
        "layer_metadata", "layer_meta", "sub_stack_bondings",
        "interior_layer_metadata", "interior_layer_meta", "interior_sub_stack_bondings",
        "support_layer_indices", "interior_support_layer_indices",
        "amodal_protected_indices", "interior_amodal_protected_indices",
        "true_aperture_bboxes_px", "interior_true_aperture_bboxes_px",
        "object_assemblies", "interior_object_assemblies", "budget_compressed",
        "interior_masks", "interior_colors", "interior_bondings",
        "placements", "swatches", "layer_names", "swatch_rows", "qa", "wasm", "mfg", "bom",
        "ready_to_cut", "severe_defects", "failing_layer_fragments",
        "adapted_rgb", "adaptation_plan", "peeler_result", "perceptual_audit",
    ):
        ctx[k] = snap[k] if k == "spec" else _clone_state_value(snap.get(k))
    pdir = Path(ctx["project_dir"])
    if snap.get("adapted_png_bytes") is not None:
        _atomic_write_bytes(pdir / "adapted.png", snap["adapted_png_bytes"])
    elif (pdir / "adapted.png").is_file():
        (pdir / "adapted.png").unlink(missing_ok=True)
    if snap.get("adaptation_plan_json") is not None:
        _atomic_write_bytes(pdir / "adaptation_plan.json", snap["adaptation_plan_json"])
    elif (pdir / "adaptation_plan.json").is_file():
        (pdir / "adaptation_plan.json").unlink(missing_ok=True)
    if snap.get("perceptual_audit_bytes") is not None:
        _atomic_write_bytes(pdir / "perceptual_audit.json", snap["perceptual_audit_bytes"])
    if snap.get("state_masks_npz_bytes") is not None:
        _atomic_write_bytes(pdir / "state_masks.npz", snap["state_masks_npz_bytes"])
    if snap.get("depth_viz_bytes") is not None:
        _atomic_write_bytes(pdir / "depth_map_viz.png", snap["depth_viz_bytes"])
    if snap.get("preview_25d_bytes") is not None:
        _atomic_write_bytes(pdir / "preview_25d.png", snap["preview_25d_bytes"])
    svg_path = pdir / "cricut_joy_xtra.svg"
    if snap.get("svg_bytes") is not None:
        _atomic_write_bytes(svg_path, snap["svg_bytes"])
        ctx["svg_path"] = svg_path
        if ctx.get("swatches") and ctx.get("placements"):
            _build_swatch_rows_and_sync_mp(ctx)
        sp = ctx["spec"]
        is_led = sp.mode == "led_lightbox"
        mats_final = int(ctx["wasm"].get("mats", len(ctx["masks"])))
        pins_mm = ctx.get("pin_centers_mm") or ctx.get("pin_centers") or None
        svg_preview_masks, _ = _resolve_svg_faithful_preview_masks(ctx)
        eff_lm_rb = _get_layer_metadata(ctx)
        sup_map_rb = _derive_support_layer_indices(ctx, len(ctx["masks"]))
        amodal_prot_rb = _derive_amodal_protected_indices(ctx, len(ctx["masks"]))
        rp_kw2 = _filter_kwargs(
            assembly_guide.render_previews,
            {
                "palette_finishes": getattr(sp, "palette_finishes", None),
                "layer_metadata": eff_lm_rb,
                "layer_meta": eff_lm_rb,
                "support_layer_indices": sup_map_rb or None,
                "amodal_protected_indices": amodal_prot_rb or None,
            },
        )
        rendered = assembly_guide.render_previews(
            ctx["project_id"],
            svg_preview_masks if svg_preview_masks else ctx["masks"],
            ctx["colors"],
            ctx["bondings"],
            ctx["swatches"],
            ctx["placements"],
            ctx.get("pen_draw_paths", []),
            float(ctx["ppm"]),
            ctx["mfg"],
            svg_path,
            pdir,
            mats=mats_final,
            is_led=is_led,
            pin_centers_mm=pins_mm,
            multipiece_layers=ctx.get("multipiece_layers") if sp.allow_multipiece_applique else None,
            **rp_kw2,
        )
        ctx["bom"] = rendered["bom"]
        pkg_kw2 = _filter_kwargs(
            cricut_exporter.package_zip,
            {
                "palette_finishes": getattr(sp, "palette_finishes", None),
                "palette_locked": bool(getattr(sp, "palette_locked", False)),
            },
        )
        cricut_exporter.package_zip(
            pdir,
            ctx["project_id"],
            sp.to_dict(),
            len(ctx["masks"]),
            mats_final,
            int(ctx["wasm"].get("pen", 0)),
            float(ctx["bom"]["total_est_min"]),
            float(ctx["bom"]["total_material_cost_usd"]),
            str(ctx["qa"]["score"]),
            str(ctx["qa"]["overall"]),
            ctx["swatch_rows"],
            placements=ctx["placements"],
            has_pinholes=bool(pins_mm),
            text_style=ctx.get("text_style"),
            **pkg_kw2,
        )
    else:
        _recompile_certify_and_render(ctx)


def _run_perceptual_audit(
    ctx: Dict[str, Any],
    *,
    has_frame: bool,
    transport: Optional[Any] = None,
    use_vlm: bool = True,
) -> Dict[str, Any]:
    """Run all 4 orthogonal perceptual validation gates on SVG-faithful geometry, write depth_map_viz.png, and merge severe defects."""
    sp = ctx["spec"]
    pdir = Path(ctx["project_dir"])
    pinned_tail = int(ctx.get("pinned_tail", 0))
    frame_tail = frame_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text) if has_frame else 0
    prev_audit = ctx.get("perceptual_audit") if isinstance(ctx.get("perceptual_audit"), dict) else None

    # Ensure SVG-faithful composite parity so VLM ALWAYS inspects exact geometry Cricut cuts (never phantom pre-SVG dots!)
    eval_masks, svg_diverged = _resolve_svg_faithful_preview_masks(ctx)
    if not eval_masks:
        eval_masks = ctx["masks"]
    prev_png = pdir / "preview_25d.png"
    if (
        (svg_diverged or not prev_png.is_file())
        and ctx.get("swatches")
        and ctx.get("placements")
        and ctx.get("mfg")
        and ctx.get("svg_path")
        and Path(ctx["svg_path"]).is_file()
    ):
        try:
            mats_p = int((ctx.get("wasm") or {}).get("mats", len(eval_masks)))
            pins_mm = ctx.get("pin_centers_mm") or ctx.get("pin_centers") or None
            eff_lm_pa_rp = _get_layer_metadata(ctx)
            sup_map_pa_rp = _derive_support_layer_indices(ctx, len(eval_masks))
            amodal_prot_pa_rp = _derive_amodal_protected_indices(ctx, len(eval_masks))
            rp_kw_pa = _filter_kwargs(
                assembly_guide.render_previews,
                {
                    "palette_finishes": getattr(sp, "palette_finishes", None),
                    "layer_metadata": eff_lm_pa_rp,
                    "layer_meta": eff_lm_pa_rp,
                    "support_layer_indices": sup_map_pa_rp or None,
                    "amodal_protected_indices": amodal_prot_pa_rp or None,
                },
            )
            assembly_guide.render_previews(
                ctx.get("project_id", "preview"),
                eval_masks,
                ctx["colors"],
                ctx["bondings"],
                ctx["swatches"],
                ctx["placements"],
                ctx.get("pen_draw_paths", []),
                float(ctx["ppm"]),
                ctx["mfg"],
                Path(ctx["svg_path"]),
                pdir,
                mats=mats_p,
                is_led=(sp.mode == "led_lightbox"),
                pin_centers_mm=pins_mm,
                multipiece_layers=ctx.get("multipiece_layers") if sp.allow_multipiece_applique else None,
                **rp_kw_pa,
            )
        except Exception:
            pass

    if use_vlm and eval_masks and ctx.get("colors") and ctx.get("bondings"):
        try:
            mp_cs = list(ctx.get("multipiece_layer_indices") or []) if sp.allow_multipiece_applique else []
            scene_adapter.render_contact_sheet(
                eval_masks,
                ctx["colors"],
                ctx["bondings"],
                pdir / "layer_contact_sheet.png",
                layer_names=ctx.get("layer_names"),
                pen_draw_paths=ctx.get("pen_draw_paths"),
                multipiece_indices=mp_cs,
            )
        except Exception:
            pass

    ai_drv_pa = ctx.get("ai_driver")
    is_host_pa = isinstance(ai_drv_pa, HostAgentArtifactDriver)
    use_ext_pa = ai_drv_pa is not None and getattr(ai_drv_pa, "driver_name", "") != "gemini_api"
    pa_extra_kw = _filter_kwargs(
        quality_gate.audit_perceptual_fidelity,
        {
            "ai_driver": ai_drv_pa if (use_vlm and use_ext_pa) else None,
            "layer_metadata": _get_layer_metadata(ctx),
            "support_layer_indices": _derive_support_layer_indices(ctx, len(eval_masks)) or None,
            "true_aperture_bboxes_px": ctx.get("true_aperture_bboxes_px"),
            "object_assemblies": ctx.get("object_assemblies"),
            "budget_compressed": bool(ctx.get("budget_compressed", False)),
        },
    )
    audit = quality_gate.audit_perceptual_fidelity(
        eval_masks,
        prev_png,
        peeler_result=ctx.get("peeler_result"),
        adaptation_plan=ctx.get("adaptation_plan"),
        adapted_rgb=ctx.get("adapted_rgb"),
        source_rgb=ctx.get("img_rgb"),
        prompt=sp.prompt,
        pad_px=int(ctx.get("pad_px", 0)),
        frame_tail=frame_tail,
        pinned_tail=pinned_tail,
        api_key=None if is_host_pa else (ctx.get("api_key") if use_vlm else None),
        transport=None if is_host_pa else (transport if use_vlm else None),
        depth_viz_out_path=pdir / "depth_map_viz.png",
        is_led=(sp.mode == "led_lightbox"),
        mode=sp.mode,
        hero_shift_dx_px=int(ctx.get("hero_shift_dx_px", 0)),
        hero_shift_dy_px=int(ctx.get("hero_shift_dy_px", 0)),
        interior_ppm=float(ctx.get("interior_ppm", ctx.get("ppm", 5.0))),
        ppm=float(ctx.get("ppm", 5.0)),
        colors=ctx.get("colors"),
        custom_text=sp.custom_text,
        allow_multipiece_applique=bool(sp.allow_multipiece_applique),
        text_style=ctx.get("text_style"),
        style_profile=str(getattr(sp, "style_profile", "classic") or "classic"),
        **pa_extra_kw,
    )
    # NEVER let an offline use_vlm=False audit overwrite prior live Blind-Eye or Aesthetic Judge results (especially FAILs!) into 4/4 PASS
    if not use_vlm and isinstance(prev_audit, dict):
        prev_metrics = prev_audit.get("metrics") or {}
        cur_metrics = audit.get("metrics") or {}
        prev_checks = prev_audit.get("checks") or {}
        cur_checks = audit.setdefault("checks", {})
        preserved_any = False

        prev_be = prev_metrics.get("blind_eye") or {}
        cur_be = cur_metrics.get("blind_eye") or {}
        if cur_be.get("mode") == "offline_skipped" and prev_be.get("mode") in ("live_zero_prior", "vlm_unavailable"):
            prev_g3_ok = bool(prev_checks.get("3_blind_eye_recognition", True))
            preserved_be = dict(prev_be)
            preserved_be["stale_after_mutation"] = True
            audit.setdefault("metrics", {})["blind_eye"] = preserved_be
            cur_checks["3_blind_eye_recognition"] = prev_g3_ok
            preserved_any = True
            if not prev_g3_ok:
                cur_defects = list(audit.get("defects") or [])
                for d in (prev_audit.get("defects") or []):
                    ds = str(d)
                    if ("Blind-Eye" in ds or "Targeted VLM" in ds) and ds not in cur_defects:
                        cur_defects.append(ds)
                audit["defects"] = cur_defects
            if prev_be.get("severe_defects"):
                cur_sd = list(audit.get("severe_defects") or [])
                cur_sd.extend(prev_be["severe_defects"])
                audit["severe_defects"] = cur_sd

        prev_aes = prev_metrics.get("aesthetic_judge") or {}
        cur_aes = cur_metrics.get("aesthetic_judge") or {}
        if cur_aes.get("mode") == "offline_skipped" and prev_aes.get("mode") in ("live_aesthetic_judge", "vlm_unavailable"):
            prev_g4_ok = bool(prev_checks.get("4_aesthetic_judge", prev_aes.get("passed", True)))
            preserved_aes = dict(prev_aes)
            preserved_aes["stale_after_mutation"] = True
            audit.setdefault("metrics", {})["aesthetic_judge"] = preserved_aes
            cur_checks["4_aesthetic_judge"] = prev_g4_ok
            preserved_any = True
            if not prev_g4_ok:
                cur_defects = list(audit.get("defects") or [])
                for d in (prev_audit.get("defects") or []):
                    ds = str(d)
                    if "Aesthetic" in ds and ds not in cur_defects:
                        cur_defects.append(ds)
                audit["defects"] = cur_defects
            if prev_aes.get("fatal_aesthetic_flaw"):
                audit["fatal_aesthetic_flaw"] = True
            if prev_aes.get("severe_defects"):
                cur_sd = list(audit.get("severe_defects") or [])
                cur_sd.extend(prev_aes["severe_defects"])
                audit["severe_defects"] = cur_sd

        if preserved_any:
            passed_cnt = sum(1 for v in cur_checks.values() if bool(v))
            total_cnt = max(4, len(cur_checks))
            audit["score"] = f"{passed_cnt}/{total_cnt}"
            audit["overall"] = (
                "FAIL"
                if (passed_cnt < total_cnt or bool(audit.get("severe_defects")) or bool(audit.get("fatal_aesthetic_flaw")))
                else "PASS"
            )
            audit["re_stage_recommended"] = bool(audit["overall"] == "FAIL")
    ctx["perceptual_audit"] = audit
    if isinstance(ctx.get("qa"), dict):
        quality_gate.merge_perceptual_severe_defects(ctx["qa"], audit)
    return audit


def _try_deterministic_contrast_swap(
    ctx: Dict[str, Any],
    *,
    has_frame: bool,
) -> bool:
    """Fast deterministic high-contrast swatch swap (Delta-E >= 28 vs local collar) when SEVERE_HERO_LOW_CONTRAST fires on unlocked palettes."""
    sp = ctx["spec"]
    if sp.mode == "led_lightbox":
        return False
    palette_locked = bool(
        getattr(sp, "palette_locked", False)
        or sp.custom_palette
        or sp.layer_color_overrides
        or (sp.pack_theme and sp.pack_theme != "Custom_72_Swatch")
    )
    if palette_locked:
        return False
    qa = ctx.get("qa") or {}
    sdefs = list(qa.get("severe_defects") or [])
    low_c_defects = [
        d for d in sdefs
        if isinstance(d, dict) and str(d.get("code") or "") == "SEVERE_HERO_LOW_CONTRAST"
        and str(d.get("category") or "") == "hero_object"
    ]
    if not low_c_defects:
        return False

    colors = list(ctx.get("colors") or [])
    n_m = len(colors)
    if n_m < 3:
        return False
    f_start, f_end = _frame_layer_span(ctx)
    protected: set[int] = {0}
    if f_start < f_end:
        protected.update(range(f_start, f_end))
    txt_idx = _resolve_ctx_text_layer_idx(ctx)
    if txt_idx is not None:
        protected.add(txt_idx)
        if txt_idx - 1 >= 1:
            protected.add(txt_idx - 1)
    if int(ctx.get("pinned_tail", 0)) > 0:
        b_end = f_start if f_start < f_end else n_m
        protected.update(range(max(1, b_end - int(ctx["pinned_tail"])), b_end))

    # Resolve target hero layer index & local collar background index from hero_audit / peeler / plan
    hero_audit = qa.get("hero_audit") if isinstance(qa.get("hero_audit"), dict) else {}
    hero_reports = hero_audit.get("heroes") if isinstance(hero_audit.get("heroes"), list) else []
    peeler_heroes = (
        (ctx.get("peeler_result") or {}).get("focal_heroes") or []
        if isinstance(ctx.get("peeler_result"), dict)
        else []
    )
    plan_heroes = (
        (ctx.get("adaptation_plan") or {}).get("focal_heroes") or []
        if isinstance(ctx.get("adaptation_plan"), dict)
        else []
    )
    hero_tz_by_name: Dict[str, int] = {}
    for h_ent in list(peeler_heroes) + list(plan_heroes):
        if isinstance(h_ent, dict) and h_ent.get("name") and h_ent.get("target_z_idx") is not None:
            hero_tz_by_name[str(h_ent["name"]).strip().lower()] = int(h_ent["target_z_idx"])

    swaps: List[Tuple[int, str]] = []
    used_hexes = [str(c).upper() for c in colors]
    for sd in low_c_defects:
        target_name = str(sd.get("target") or "").strip().lower()
        bg_z = 1
        for rep in hero_reports:
            if isinstance(rep, dict) and str(rep.get("name") or "").strip().lower() == target_name:
                bg_z = int(rep.get("local_bg_z", 1))
                break
        hero_z = sd.get("layer_idx")
        if hero_z is None:
            hero_z = hero_tz_by_name.get(target_name)
        if hero_z is None:
            hero_z = bg_z + 1
        hero_z = int(hero_z)
        if not (1 <= hero_z < n_m) or hero_z in protected or not (0 <= bg_z < n_m):
            continue

        orig_hex = used_hexes[hero_z]
        bg_hex = used_hexes[bg_z]
        other_hexes = [used_hexes[k] for k in range(n_m) if k != hero_z and k not in protected]

        best_hex: Optional[str] = None
        best_cost = float("inf")
        for _sw_name, cand_hx in CARDSTOCK_72_SWATCHES:
            c_hx = cand_hx.upper()
            if c_hx == orig_hex or c_hx == bg_hex:
                continue
            de_bg = _delta_e_hex_pure(c_hx, bg_hex)
            if de_bg < 28.0:
                continue
            if any(_delta_e_hex_pure(c_hx, oh) < 20.0 for oh in other_hexes):
                continue
            # Prefer swatches staying close to the hero's intended hue while delivering crisp >= 28 dE collar contrast
            cost = _delta_e_hex_pure(c_hx, orig_hex) - 0.15 * min(de_bg, 60.0)
            if cost < best_cost:
                best_cost = cost
                best_hex = c_hx
        if best_hex is not None:
            swaps.append((hero_z, best_hex))
            used_hexes[hero_z] = best_hex

    if not swaps:
        return False

    pre_snap = _snapshot_best_state(ctx)
    pre_severe_cnt = len(sdefs)
    pre_low_c_cnt = len(low_c_defects)
    try:
        new_colors = list(ctx["colors"])
        int_cols = list(ctx.get("interior_colors") or [])
        for hz, bhx in swaps:
            new_colors[hz] = bhx
            if hz < len(int_cols):
                int_cols[hz] = bhx
        ctx["colors"] = new_colors
        if int_cols:
            ctx["interior_colors"] = int_cols
        _recompile_certify_and_render(ctx)
        post_sdefs = list((ctx.get("qa") or {}).get("severe_defects") or [])
        post_low_c = [
            d for d in post_sdefs
            if isinstance(d, dict) and str(d.get("code") or "") == "SEVERE_HERO_LOW_CONTRAST"
        ]
        post_swatch_drop = any(
            isinstance(d, dict) and str(d.get("code") or "") == "SEVERE_SWATCH_DROPPED"
            for d in post_sdefs
        )
        if len(post_low_c) < pre_low_c_cnt and len(post_sdefs) < pre_severe_cnt and not post_swatch_drop:
            return True
    except Exception:
        pass
    _restore_best_state(ctx, pre_snap)
    return False


def _peel_palette_kwargs(sp: Any, fn: Any) -> Dict[str, Any]:
    return _filter_kwargs(
        fn,
        {
            "palette_locked": bool(getattr(sp, "palette_locked", False)),
            "palette_finishes": getattr(sp, "palette_finishes", None),
            "style_profile": str(getattr(sp, "style_profile", "classic") or "classic"),
            "lettering_mode": str(getattr(sp, "lettering_mode", "stencil_cutout") or "stencil_cutout"),
        },
    )


def _preserve_unmodified_vector_rings_orch(
    old_masks: Sequence[Any],
    new_masks: Sequence[Any],
    old_vrings: Any,
    old_vpaths: Any = None,
    *,
    pad_px: int = 0,
    pin_centers_mm: Optional[Sequence[Tuple[float, float]]] = None,
    hole_d_mm: float = 1.8,
    kept_indices: Optional[Sequence[int]] = None,
    return_mapping: bool = False,
) -> Any:
    """Preserve & remap vector_rings_mm and vector_layer_paths_pt across dedup pruning and margin pinholes."""
    return _preserve_unmodified_vector_state(
        old_masks,
        new_masks,
        old_vrings,
        old_vpaths,
        pad_px=pad_px,
        pin_centers_mm=pin_centers_mm,
        hole_d_mm=hole_d_mm,
        kept_indices=kept_indices,
        return_mapping=return_mapping,
    )


def _resolve_contour_min_neck_mm(sp: Any, *, is_led: bool) -> Optional[float]:
    if str(getattr(sp, "ergonomic_preset", "standard") or "standard").strip().lower() == "gentle_hands":
        return float(GENTLE_HANDS_MIN_PEEL_NECK_MM) + 0.12
    if is_led:
        return 1.2
    del sp
    # _rebuild_hybrid_stack_from_adapted runs AFTER 16-ppm SDF conditioning (>=1.28mm web / >=1.20mm neck);
    # use 1.15mm matte floor (harden_stack auto-raises glitter sheets to 1.35mm) so coarse 5-ppm raster hardening
    # never seals crisp 1.28mm bow loops or rounds 16-ppm star tips into blobs!
    return float(CONTOUR_MATTE_MIN_PEEL_NECK_MM)


def _rebuild_hybrid_stack_from_adapted(ctx: Dict[str, Any], *, has_frame: bool) -> bool:
    """Synthesize hybrid CSG/organic stack from current adapted_rgb + adaptation_plan + peeler_result and recompile."""
    sp = ctx["spec"]
    is_diecut = sp.mode in ("diecut_ornament", "diecut_cake_topper")
    int_ppm = float(ctx.get("interior_ppm", ctx.get("ppm", 5.0)))
    if ctx.get("interior_masks"):
        ih, iw = ctx["interior_masks"][0].shape[:2]
        int_w_mm = float(iw) / max(int_ppm, 1e-3)
        int_h_mm = float(ih) / max(int_ppm, 1e-3)
    else:
        int_w_mm = float(ctx["target_w_mm"])
        int_h_mm = float(ctx["target_h_mm"])

    hyb = layer_stack.synthesize_hybrid_planes(
        ctx["img_rgb"],
        ctx.get("adapted_rgb"),
        ctx.get("adaptation_plan"),
        sp,
        int_w_mm,
        int_h_mm,
        ppm=int_ppm,
        peeler_result=ctx.get("peeler_result"),
    )
    if not hyb.get("masks"):
        return False

    ctx["interior_masks"] = [m.copy() for m in hyb["masks"]]
    ctx["interior_colors"] = list(hyb["colors"])
    ctx["interior_bondings"] = [
        "BASE_SHEET" if idx == 0 or str(b).strip().upper() == "BASE_SHEET" else map_sub_stack_to_canonical_bonding(b)
        for idx, b in enumerate(hyb["bondings"])
    ]
    ctx["interior_pens"] = [dict(p) for p in (hyb.get("pen_draw_paths") or [])]
    hyb_lm = hyb.get("layer_metadata") if hyb.get("layer_metadata") is not None else hyb.get("layer_meta")
    if isinstance(hyb_lm, list) and len(hyb_lm) == len(hyb["masks"]):
        _set_layer_metadata(ctx, hyb_lm, interior=True)
    if hyb.get("support_layer_indices") is not None:
        ctx["support_layer_indices"] = hyb["support_layer_indices"]
    ctx["support_layer_indices"] = _derive_support_layer_indices(ctx, len(hyb["masks"]))
    ctx["interior_support_layer_indices"] = dict(ctx["support_layer_indices"])
    if hyb.get("amodal_protected_indices") is not None:
        ctx["amodal_protected_indices"] = hyb["amodal_protected_indices"]
    ctx["amodal_protected_indices"] = _derive_amodal_protected_indices(ctx, len(hyb["masks"]))
    ctx["interior_amodal_protected_indices"] = list(ctx["amodal_protected_indices"])
    hyb_tap = (
        hyb.get("true_aperture_bboxes_px")
        if hyb.get("true_aperture_bboxes_px") is not None
        else hyb.get("true_aperture_boxes")
    )
    if hyb_tap is not None:
        norm_hyb_tap = _normalize_true_aperture_bboxes_px(hyb_tap)
        ctx["true_aperture_bboxes_px"] = norm_hyb_tap
        ctx["interior_true_aperture_bboxes_px"] = _normalize_true_aperture_bboxes_px(norm_hyb_tap)
    if isinstance(hyb.get("object_assemblies"), list):
        norm_hyb_oa = normalize_object_assemblies(hyb["object_assemblies"])
        ctx["object_assemblies"] = norm_hyb_oa
        ctx["interior_object_assemblies"] = normalize_object_assemblies(norm_hyb_oa)
    hyb_ssb = hyb.get("sub_stack_bondings")
    if isinstance(hyb_ssb, list) and len(hyb_ssb) == len(hyb["masks"]):
        ctx["sub_stack_bondings"] = [str(b) for b in hyb_ssb]
        ctx["interior_sub_stack_bondings"] = list(ctx["sub_stack_bondings"])
    else:
        derived_hyb_ssb = _derive_sub_stack_bondings_from_meta(hyb_lm, len(hyb["masks"]), hyb.get("bondings"))
        if derived_hyb_ssb is not None:
            ctx["sub_stack_bondings"] = derived_hyb_ssb
            ctx["interior_sub_stack_bondings"] = list(derived_hyb_ssb)
    hyb_vr_norm = _normalize_vector_rings_mm(hyb.get("vector_rings_mm"), len(hyb["masks"]))
    if hyb_vr_norm is not None:
        ctx["interior_vector_rings_mm"] = list(hyb_vr_norm)
    ctx["pinned_tail"] = (
        int(hyb["banner_layers_pinned"])
        if hyb.get("banner_layers_pinned") is not None
        else 0
    )
    if hyb.get("text_layer_idx") is not None:
        ctx["text_layer_idx"] = int(hyb["text_layer_idx"])
    elif not ctx["pinned_tail"]:
        ctx["text_layer_idx"] = None
    if hyb.get("plaque_layer_idx") is not None:
        ctx["plaque_layer_idx"] = int(hyb["plaque_layer_idx"])
    elif not ctx["pinned_tail"]:
        ctx["plaque_layer_idx"] = None
    if hyb.get("text_style"):
        ctx["text_style"] = str(hyb["text_style"])
    if hyb.get("text_layer_name"):
        ctx["text_layer_name"] = str(hyb["text_layer_name"])
    if hyb.get("expected_text_apertures") is not None:
        ctx["expected_text_apertures"] = int(hyb["expected_text_apertures"])
    if hyb.get("expected_text_holes") is not None:
        ctx["expected_text_holes"] = int(hyb["expected_text_holes"])
    if hyb.get("peeler_result") is not None and ctx.get("peeler_result") is None:
        ctx["peeler_result"] = hyb["peeler_result"]
    if (
        hyb.get("multipiece_layer_indices")
        and sp.medium_autonomy
        and not sp.allow_multipiece_applique
        and not is_diecut
    ):
        sp = replace(sp, allow_multipiece_applique=True)
        ctx["spec"] = sp
    if sp.allow_multipiece_applique:
        ctx["interior_multipiece_layers"] = [dict(m) for m in (hyb.get("multipiece_layers") or [])]
        ctx["multipiece_layers"] = [dict(m) for m in (hyb.get("multipiece_layers") or [])]
        ctx["multipiece_layer_indices"] = list(hyb.get("multipiece_layer_indices") or [])
    else:
        ctx["interior_multipiece_layers"] = []
        ctx["multipiece_layers"] = []
        ctx["multipiece_layer_indices"] = []

    if is_diecut:
        hyb_h, hyb_w = hyb["masks"][0].shape[:2]
        ctx["masks"] = [m.copy() for m in hyb["masks"]]
        ctx["colors"] = list(hyb["colors"])
        ctx["bondings"] = list(hyb["bondings"])
        ctx["desired_bondings"] = list(hyb["bondings"])
        ctx["pen_draw_paths"] = [dict(p) for p in (hyb.get("pen_draw_paths") or [])]
        ctx["ppm"] = float(int_ppm)
        ctx["interior_ppm"] = float(int_ppm)
        ctx["target_w_mm"] = round(float(hyb_w) / max(float(int_ppm), 1e-3), 2)
        ctx["target_h_mm"] = round(float(hyb_h) / max(float(int_ppm), 1e-3), 2)
        ctx["pinned_tail"] = 0
        ctx["hero_shift_dx_px"] = 0
        ctx["hero_shift_dy_px"] = 0
        ctx["pin_centers"] = []
        ctx["pin_centers_mm"] = []

        protect_top = (
            frame_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text) if has_frame else 0
        ) + int(ctx.get("pinned_tail", 0))
        c_neck_dc = _resolve_contour_min_neck_mm(sp, is_led=False)
        h_kw_dc: Dict[str, Any] = dict(_peel_palette_kwargs(sp, peel_integrity.harden_stack))
        h_kw_dc.update(
            _filter_kwargs(
                peel_integrity.harden_stack,
                {
                    "layer_metadata": _get_layer_metadata(ctx),
                    "layer_meta": _get_layer_metadata(ctx),
                    "support_layer_indices": _derive_support_layer_indices(ctx, len(ctx["masks"])) or None,
                    "amodal_protected_indices": _derive_amodal_protected_indices(ctx, len(ctx["masks"])) or None,
                    "true_aperture_bboxes_px": ctx.get("true_aperture_bboxes_px"),
                },
            )
        )
        if c_neck_dc is not None:
            h_kw_dc["min_neck_mm"] = c_neck_dc
        pre_h_masks_dc = [m.copy() for m in ctx["masks"]]
        h_res = peel_integrity.harden_stack(
            ctx["masks"],
            ctx["colors"],
            ctx["bondings"],
            float(ctx["ppm"]),
            pen_draw_paths=ctx["pen_draw_paths"],
            protect_top_layers=protect_top,
            multipiece_layer_indices=ctx.get("multipiece_layer_indices") if sp.allow_multipiece_applique else None,
            text_layer_idx=_resolve_ctx_text_layer_idx(ctx),
            **h_kw_dc,
        )
        harden_changed = False
        if isinstance(h_res, tuple) and len(h_res) >= 3:
            ctx["masks"], ctx["colors"], ctx["bondings"] = h_res[0], h_res[1], h_res[2]
            ctx["desired_bondings"] = list(ctx["bondings"])
            if len(h_res) >= 4 and h_res[3] is not None:
                ctx["pen_draw_paths"] = h_res[3]
            if len(h_res) >= 5 and isinstance(h_res[4], dict):
                _sync_multipiece_after_harden(ctx, h_res[4])
                harden_changed = bool(
                    h_res[4].get("pruned_ghost_layers")
                    or h_res[4].get("reinforced_iterations")
                )

        # Re-apply exact STUDIO_BUS die-cut finishing (banner -> halo -> eyelet) so banners/eyelets are never wiped
        if bool((sp.custom_text or "").strip()):
            eff_pen = bool(
                sp.enable_pen_accents
                or prompt_requests_pen_accents(
                    sp.prompt,
                    f"{sp.adaptation_notes or ''} {ctx.get('iterative_notes') or ''}".strip(),
                )
            )
            wb_kwargs: Dict[str, Any] = {
                "max_w_mm": sp.w_mm,
                "max_h_mm": sp.h_mm,
            }
            wb_kwargs.update(
                _filter_kwargs(
                    layer_stack.weld_banner,
                    {
                        "enable_pen_accents": eff_pen,
                        "custom_palette": sp.custom_palette,
                        "palette_locked": bool(getattr(sp, "palette_locked", False)),
                        "palette_finishes": getattr(sp, "palette_finishes", None),
                        "allow_multipiece_applique": bool(sp.allow_multipiece_applique),
                        "prompt": sp.prompt,
                        "font_style": str(getattr(sp, "font_style", "auto") or "auto"),
                        "lettering_mode": str(getattr(sp, "lettering_mode", "stencil_cutout") or "stencil_cutout"),
                        "style_profile": str(getattr(sp, "style_profile", "classic") or "classic"),
                        "layer_metadata": _get_layer_metadata(ctx),
                        "support_layer_indices": _derive_support_layer_indices(ctx, len(ctx["masks"])) or None,
                        "amodal_protected_indices": _derive_amodal_protected_indices(ctx, len(ctx["masks"])) or None,
                        "true_aperture_bboxes_px": ctx.get("true_aperture_bboxes_px"),
                    },
                )
            )
            b_res = layer_stack.weld_banner(
                ctx["masks"],
                ctx["colors"],
                ctx["bondings"],
                float(ctx["ppm"]),
                float(ctx["target_w_mm"]),
                float(ctx["target_h_mm"]),
                str(sp.custom_text),
                **wb_kwargs,
            )
            ctx["masks"] = b_res["masks"]
            ctx["colors"] = b_res["colors"]
            ctx["bondings"] = b_res["bondings"]
            ctx["desired_bondings"] = list(ctx["bondings"])
            ctx["pen_draw_paths"] = b_res.get("pen_draw_paths", ctx.get("pen_draw_paths", []))
            ctx["pinned_tail"] = int(b_res.get("banner_layers_pinned", 2))
            if isinstance(b_res.get("kept_indices"), list):
                _remap_object_native_state(ctx, [int(i) for i in b_res["kept_indices"]])
            cur_lm_dc_b = _get_layer_metadata(ctx)
            if isinstance(cur_lm_dc_b, list) and len(cur_lm_dc_b) + int(ctx["pinned_tail"]) == len(ctx["masks"]):
                lm_ext_dc = list(cur_lm_dc_b)
                for k_pin in range(int(ctx["pinned_tail"])):
                    li_pin = len(lm_ext_dc)
                    b_pin = str(ctx["bondings"][li_pin]).strip().upper()
                    lm_ext_dc.append({
                        "layer_idx": li_pin,
                        "role": "greeting_plaque" if k_pin == 0 else "greeting_stencil_text",
                        "sub_stack_bonding": "FOAM_SPACER" if b_pin == "FOAM_TAPE" else "FLAT_GLUE",
                    })
                _set_layer_metadata(ctx, lm_ext_dc)
            if (int(b_res.get("shift_dx_px", 0)) != 0 or int(b_res.get("shift_dy_px", 0)) != 0) and ctx.get("true_aperture_bboxes_px") is not None:
                ctx["true_aperture_bboxes_px"] = _shift_true_aperture_bboxes_px(
                    ctx["true_aperture_bboxes_px"], int(b_res.get("shift_dx_px", 0)), int(b_res.get("shift_dy_px", 0))
                )
            ctx["support_layer_indices"] = _derive_support_layer_indices(ctx, len(ctx["masks"]))
            ctx["amodal_protected_indices"] = _derive_amodal_protected_indices(ctx, len(ctx["masks"]))
            if b_res.get("text_layer_idx") is not None:
                ctx["text_layer_idx"] = int(b_res["text_layer_idx"])
            if b_res.get("plaque_layer_idx") is not None:
                ctx["plaque_layer_idx"] = int(b_res["plaque_layer_idx"])
            if b_res.get("text_style"):
                ctx["text_style"] = str(b_res["text_style"])
            if b_res.get("text_layer_name"):
                ctx["text_layer_name"] = str(b_res["text_layer_name"])
            if b_res.get("expected_text_apertures") is not None:
                ctx["expected_text_apertures"] = int(b_res["expected_text_apertures"])
            if b_res.get("expected_text_holes") is not None:
                ctx["expected_text_holes"] = int(b_res["expected_text_holes"])
            ctx["hero_shift_dx_px"] = int(ctx.get("hero_shift_dx_px", 0)) + int(b_res.get("shift_dx_px", 0))
            ctx["hero_shift_dy_px"] = int(ctx.get("hero_shift_dy_px", 0)) + int(b_res.get("shift_dy_px", 0))
            if b_res.get("ppm"):
                ctx["ppm"] = float(b_res["ppm"])
            if b_res.get("target_w_mm"):
                ctx["target_w_mm"] = round(float(b_res["target_w_mm"]), 2)
            if b_res.get("target_h_mm"):
                ctx["target_h_mm"] = round(float(b_res["target_h_mm"]), 2)
            if sp.allow_multipiece_applique:
                max_int_idx = max(0, len(ctx["masks"]) - int(ctx["pinned_tail"]))
                ctx["multipiece_layer_indices"] = [
                    i for i in (ctx.get("multipiece_layer_indices") or []) if 0 <= int(i) < max_int_idx
                ]
                ctx["multipiece_layers"] = [
                    m for m in (ctx.get("multipiece_layers") or [])
                    if isinstance(m, dict) and m.get("layer_idx") is not None and 0 <= int(m["layer_idx"]) < max_int_idx
                ]

        if ctx.get("masks"):
            cur_ppm = float(ctx["ppm"])
            old_halo_len = len(ctx["masks"])
            new_masks, new_colors, new_bondings, new_pen_paths, new_ppm, dx_h, dy_h = (
                layer_stack.finish_diecut_halo(
                    sp.converter_id,
                    ctx["masks"],
                    ctx["colors"],
                    ctx.get("bondings", []),
                    ctx.get("pen_draw_paths", []),
                    cur_ppm,
                    max_w_mm=sp.w_mm,
                    max_h_mm=sp.h_mm,
                )
            )
            new_ppm_f = float(new_ppm)
            delta_halo_len = len(new_masks) - old_halo_len
            ctx["masks"] = new_masks
            ctx["colors"] = new_colors
            ctx["bondings"] = list(new_bondings)
            ctx["desired_bondings"] = list(new_bondings)
            ctx["pen_draw_paths"] = new_pen_paths
            ctx["ppm"] = new_ppm_f
            if delta_halo_len != 0:
                if ctx.get("text_layer_idx") is not None:
                    ctx["text_layer_idx"] = int(ctx["text_layer_idx"]) + delta_halo_len
                if ctx.get("plaque_layer_idx") is not None:
                    ctx["plaque_layer_idx"] = int(ctx["plaque_layer_idx"]) + delta_halo_len
                _shift_object_native_indices(
                    ctx,
                    delta_halo_len,
                    n_new=len(new_masks),
                    pad_front_meta={"role": "diecut_halo_base"},
                )
                ctx["support_layer_indices"] = _derive_support_layer_indices(ctx, len(new_masks))
                ctx["amodal_protected_indices"] = _derive_amodal_protected_indices(ctx, len(new_masks))
            ctx["hero_shift_dx_px"] = int(ctx.get("hero_shift_dx_px", 0)) + int(dx_h)
            ctx["hero_shift_dy_px"] = int(ctx.get("hero_shift_dy_px", 0)) + int(dy_h)
            if (int(dx_h) != 0 or int(dy_h) != 0) and ctx.get("true_aperture_bboxes_px") is not None:
                ctx["true_aperture_bboxes_px"] = _shift_true_aperture_bboxes_px(
                    ctx["true_aperture_bboxes_px"], int(dx_h), int(dy_h)
                )
            if new_masks and new_ppm_f > 0.0:
                ctx["target_w_mm"] = round(float(new_masks[0].shape[1]) / new_ppm_f, 3)
                ctx["target_h_mm"] = round(float(new_masks[0].shape[0]) / new_ppm_f, 3)

        if sp.mode == "diecut_ornament":
            masks_e, pens_e, new_w_mm, new_h_mm, new_ppm_e, dx_e, dy_e = layer_stack.weld_eyelet(
                ctx["masks"],
                float(ctx["ppm"]),
                ctx.get("pen_draw_paths", []),
                return_shift=True,
                max_w_mm=sp.w_mm,
                max_h_mm=sp.h_mm,
            )
            ctx["masks"] = masks_e
            ctx["pen_draw_paths"] = pens_e
            ctx["ppm"] = float(new_ppm_e)
            ctx["target_w_mm"] = float(new_w_mm)
            ctx["target_h_mm"] = float(new_h_mm)
            ctx["hero_shift_dx_px"] = int(ctx.get("hero_shift_dx_px", 0)) + int(dx_e)
            ctx["hero_shift_dy_px"] = int(ctx.get("hero_shift_dy_px", 0)) + int(dy_e)
            if (int(dx_e) != 0 or int(dy_e) != 0) and ctx.get("true_aperture_bboxes_px") is not None:
                ctx["true_aperture_bboxes_px"] = _shift_true_aperture_bboxes_px(
                    ctx["true_aperture_bboxes_px"], int(dx_e), int(dy_e)
                )

        post_changed = (
            int(ctx.get("pinned_tail", 0)) > 0
            or sp.mode == "diecut_ornament"
            or int(ctx.get("hero_shift_dx_px", 0)) != 0
            or int(ctx.get("hero_shift_dy_px", 0)) != 0
            or len(ctx["masks"]) != len(hyb["masks"])
            or ctx["masks"][0].shape[:2] != (hyb_h, hyb_w)
        )
        if post_changed:
            ctx["vector_layer_paths_pt"] = None
            ctx["vector_rings_mm"] = None
        else:
            vec_d = list(hyb.get("vector_layer_paths_pt") or [])
            vec_r = _normalize_vector_rings_mm(hyb.get("vector_rings_mm"), len(hyb["masks"])) or []
            while len(vec_d) < len(ctx["masks"]):
                vec_d.append("")
            while len(vec_r) < len(ctx["masks"]):
                vec_r.append(None)
            vec_r = vec_r[:len(ctx["masks"])]
            vec_d = vec_d[:len(ctx["masks"])]
            if harden_changed:
                kept_dc = (
                    h_res[4].get("kept_indices")
                    if len(h_res) >= 5 and isinstance(h_res[4], dict) and isinstance(h_res[4].get("kept_indices"), list)
                    else None
                )
                if kept_dc is None and len(h_res) >= 5 and isinstance(h_res[4], dict) and isinstance(h_res[4].get("pruned_ghost_layers"), list):
                    pr_dc = {
                        int(p["orig_idx"])
                        for p in h_res[4]["pruned_ghost_layers"]
                        if isinstance(p, dict) and p.get("orig_idx") is not None
                    }
                    cand_dc = [idx_k for idx_k in range(len(pre_h_masks_dc)) if idx_k not in pr_dc]
                    if len(cand_dc) == len(ctx["masks"]):
                        kept_dc = cand_dc
                pres_vr, pres_vp, mapped_dc = _preserve_unmodified_vector_rings_orch(
                    pre_h_masks_dc,
                    ctx["masks"],
                    vec_r,
                    vec_d,
                    pad_px=int(ctx.get("pad_px", 0)),
                    kept_indices=kept_dc,
                    return_mapping=True,
                )
                ctx["vector_rings_mm"] = pres_vr
                ctx["vector_layer_paths_pt"] = pres_vp
                if len(ctx["masks"]) != len(pre_h_masks_dc):
                    _remap_object_native_state(ctx, mapped_dc)
                    ctx["support_layer_indices"] = _derive_support_layer_indices(ctx, len(ctx["masks"]))
                    ctx["amodal_protected_indices"] = _derive_amodal_protected_indices(ctx, len(ctx["masks"]))
                    cur_ssb_dc = ctx.get("sub_stack_bondings")
                    if isinstance(cur_ssb_dc, list):
                        ctx["sub_stack_bondings"] = _remap_layer_seq(cur_ssb_dc, mapped_dc, pad_value="FLAT_GLUE")
            else:
                ctx["vector_layer_paths_pt"] = vec_d
                ctx["vector_rings_mm"] = vec_r
    else:
        if sp.mode in ("shadowbox_framed", "photo_shadowbox") and has_frame:
            pad_px = int(ctx.get("pad_px", 25))
            n_bevel = max(0, frame_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text) - 1)
            f_hex = _resolve_frame_hexes(sp, n_bevel)
            masks_f, cols_f, bond_f, pins = mat_frame.apply_frame(
                hyb["masks"],
                hyb["colors"],
                hyb["bondings"],
                float(ctx["ppm"]),
                pad_px,
                shape=sp.frame_shape or "arch",
                n_bevel_steps=n_bevel,
                frame_swatch_hexes=f_hex,
                text_boxes=ctx.get("text_boxes", []),
                text_margin_mm=5.5,
                protect_tail=int(ctx.get("pinned_tail") or 0),
            )
            ctx["masks"] = masks_f
            ctx["colors"] = cols_f
            ctx["bondings"] = bond_f
            ctx["desired_bondings"] = list(bond_f)
            ctx["pin_centers"] = list(pins)
            ctx["pin_centers_mm"] = list(pins)
            if sp.filigree_style not in ("", "none", None) and ctx["masks"]:
                style = sp.filigree_style
                rim_m = 3.2 if style == "botanical" else 4.6
                web_m = 1.8 if style == "botanical" else 2.2
                carved, f_info = mat_frame.carve_filigree(
                    ctx["masks"][-1],
                    float(ctx["ppm"]),
                    style=style,
                    pin_centers_mm=pins,
                    rim_margin_mm=rim_m,
                    min_web_mm=web_m,
                )
                ctx["masks"][-1] = carved
                ctx["filigree_info"] = f_info
            # mat_frame.apply_frame preserves the exact (H, W) canvas shape of hyb["masks"]; only shift if canvas grew
            hyb_h, hyb_w = hyb["masks"][0].shape[:2]
            fr_h, fr_w = masks_f[0].shape[:2]
            dx_shift = max(0, (fr_w - hyb_w) // 2)
            dy_shift = max(0, (fr_h - hyb_h) // 2)
            dx_mm = float(dx_shift) / max(float(ctx["ppm"]), 1e-3)
            dy_mm = float(dy_shift) / max(float(ctx["ppm"]), 1e-3)
            shifted_pens = []
            for pp in hyb["pen_draw_paths"]:
                pc = dict(pp)
                if (dx_shift or dy_shift) and pc.get("polylines_px") is not None:
                    pc["polylines_px"] = [
                        [(float(px) + dx_shift, float(py) + dy_shift) for px, py in poly]
                        for poly in pc["polylines_px"]
                    ]
                if (dx_shift or dy_shift) and pc.get("polylines_mm") is not None:
                    pc["polylines_mm"] = [
                        [(float(mx) + dx_mm, float(my) + dy_mm) for mx, my in poly]
                        for poly in pc["polylines_mm"]
                    ]
                shifted_pens.append(pc)
            ctx["pen_draw_paths"] = shifted_pens
            pres_vr_f, pres_vp_f, mapped_fr = _preserve_unmodified_vector_rings_orch(
                hyb["masks"],
                ctx["masks"],
                _normalize_vector_rings_mm(hyb.get("vector_rings_mm"), len(hyb["masks"])),
                list(hyb.get("vector_layer_paths_pt") or []) if hyb.get("vector_layer_paths_pt") else None,
                pad_px=pad_px,
                pin_centers_mm=pins,
                hole_d_mm=1.8,
                return_mapping=True,
            )
            ctx["vector_layer_paths_pt"] = pres_vp_f
            ctx["vector_rings_mm"] = pres_vr_f
            if (dx_shift or dy_shift) and ctx.get("true_aperture_bboxes_px") is not None:
                ctx["true_aperture_bboxes_px"] = _shift_true_aperture_bboxes_px(
                    ctx["true_aperture_bboxes_px"], dx_shift, dy_shift
                )
            if len(ctx["masks"]) != len(hyb["masks"]):
                _remap_object_native_state(ctx, mapped_fr)
                ctx["support_layer_indices"] = _derive_support_layer_indices(ctx, len(ctx["masks"]))
                ctx["amodal_protected_indices"] = _derive_amodal_protected_indices(ctx, len(ctx["masks"]))
                cur_ssb_f = ctx.get("sub_stack_bondings")
                if isinstance(cur_ssb_f, list):
                    ctx["sub_stack_bondings"] = _remap_frame_sub_stack_bondings(
                        cur_ssb_f, mapped_fr, getattr(sp, "style_profile", "classic")
                    )
        elif sp.mode in ("shadowbox_framed", "photo_shadowbox"):
            pad_px = int(ctx.get("pad_px", 25))
            masks_p, pins = mat_frame.apply_pinholes_only(hyb["masks"], pad_px, float(ctx["ppm"]), hole_d_mm=1.8)
            ctx["masks"] = masks_p
            ctx["colors"] = list(hyb["colors"])
            ctx["bondings"] = list(hyb["bondings"])
            ctx["desired_bondings"] = list(hyb["bondings"])
            ctx["pen_draw_paths"] = [dict(p) for p in (hyb.get("pen_draw_paths") or [])]
            ctx["pin_centers"] = list(pins)
            ctx["pin_centers_mm"] = list(pins)
            pres_vr_p, pres_vp_p = _preserve_unmodified_vector_rings_orch(
                hyb["masks"],
                ctx["masks"],
                _normalize_vector_rings_mm(hyb.get("vector_rings_mm"), len(hyb["masks"])),
                list(hyb.get("vector_layer_paths_pt") or []) if hyb.get("vector_layer_paths_pt") else None,
                pad_px=pad_px,
                pin_centers_mm=pins,
                hole_d_mm=1.8,
            )
            ctx["vector_layer_paths_pt"] = pres_vp_p
            ctx["vector_rings_mm"] = pres_vr_p
        else:
            ctx["masks"] = [m.copy() for m in hyb["masks"]]
            ctx["colors"] = list(hyb["colors"])
            ctx["bondings"] = list(hyb["bondings"])
            ctx["desired_bondings"] = list(hyb["bondings"])
            ctx["pen_draw_paths"] = [dict(p) for p in (hyb.get("pen_draw_paths") or [])]
            vec_d = list(hyb.get("vector_layer_paths_pt") or [])
            vec_r = _normalize_vector_rings_mm(hyb.get("vector_rings_mm"), len(ctx["masks"])) or []
            while len(vec_d) < len(ctx["masks"]):
                vec_d.append("")
            while len(vec_r) < len(ctx["masks"]):
                vec_r.append(None)
            ctx["vector_layer_paths_pt"] = vec_d[:len(ctx["masks"])]
            ctx["vector_rings_mm"] = vec_r[:len(ctx["masks"])]

        protect_top = (
            frame_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text) if has_frame else 0
        ) + int(ctx.get("pinned_tail", 0))
        c_neck_sb = _resolve_contour_min_neck_mm(sp, is_led=False)
        h_kw_sb: Dict[str, Any] = dict(_peel_palette_kwargs(sp, peel_integrity.harden_stack))
        h_kw_sb.update(
            _filter_kwargs(
                peel_integrity.harden_stack,
                {
                    "layer_metadata": _get_layer_metadata(ctx),
                    "layer_meta": _get_layer_metadata(ctx),
                    "support_layer_indices": _derive_support_layer_indices(ctx, len(ctx["masks"])) or None,
                    "amodal_protected_indices": _derive_amodal_protected_indices(ctx, len(ctx["masks"])) or None,
                    "true_aperture_bboxes_px": ctx.get("true_aperture_bboxes_px"),
                },
            )
        )
        if c_neck_sb is not None:
            h_kw_sb["min_neck_mm"] = c_neck_sb
        pre_h_masks_sb = [m.copy() for m in ctx["masks"]]
        pre_h_vr_sb = copy.deepcopy(ctx.get("vector_rings_mm"))
        pre_h_vp_sb = copy.deepcopy(ctx.get("vector_layer_paths_pt"))
        t_idx_sb = _resolve_ctx_text_layer_idx(ctx)
        matte_txt_sb = (
            ctx["masks"][t_idx_sb].copy()
            if (
                t_idx_sb is not None
                and 0 <= t_idx_sb < len(ctx["masks"])
                and str(getattr(sp, "lettering_mode", "stencil_cutout") or "stencil_cutout") != "applique_letters"
            )
            else None
        )
        h_res = peel_integrity.harden_stack(
            ctx["masks"],
            ctx["colors"],
            ctx["bondings"],
            float(ctx["ppm"]),
            pen_draw_paths=ctx["pen_draw_paths"],
            protect_top_layers=protect_top,
            multipiece_layer_indices=ctx.get("multipiece_layer_indices") if sp.allow_multipiece_applique else None,
            text_layer_idx=t_idx_sb,
            **h_kw_sb,
        )
        if isinstance(h_res, tuple) and len(h_res) >= 3:
            new_ms = list(h_res[0])
            if (
                matte_txt_sb is not None
                and len(new_ms) == len(pre_h_masks_sb)
                and t_idx_sb is not None
                and 0 <= t_idx_sb < len(new_ms)
                and new_ms[t_idx_sb].shape == matte_txt_sb.shape
            ):
                new_ms[t_idx_sb] = matte_txt_sb
            h_meta_sb = h_res[4] if (len(h_res) >= 5 and isinstance(h_res[4], dict)) else {}
            kept_hsb = h_meta_sb.get("kept_indices") if isinstance(h_meta_sb.get("kept_indices"), list) else None
            if kept_hsb is None and isinstance(h_meta_sb.get("pruned_ghost_layers"), list):
                pr_hsb = {
                    int(p["orig_idx"])
                    for p in h_meta_sb["pruned_ghost_layers"]
                    if isinstance(p, dict) and p.get("orig_idx") is not None
                }
                cand_hsb = [idx_k for idx_k in range(len(pre_h_masks_sb)) if idx_k not in pr_hsb]
                if len(cand_hsb) == len(new_ms):
                    kept_hsb = cand_hsb
            if kept_hsb is None and len(new_ms) == len(pre_h_masks_sb):
                kept_hsb = list(range(len(pre_h_masks_sb)))
            # Preserve ALL pristine 16-ppm hybrid CSG masks, contour lattices, & Bezier vectors across 5-ppm
            # harden_stack (letting harden_stack only prune ghost layers, while 16-ppm mm conditioning enforces
            # 1.44mm glitter & 1.22mm matte peel safety without 5-ppm raster degradation!).
            if isinstance(kept_hsb, list) and len(kept_hsb) == len(new_ms) and (
                isinstance(pre_h_vp_sb, list) or isinstance(pre_h_vr_sb, list)
            ):
                for new_idx_k, old_idx_k in enumerate(kept_hsb):
                    if 0 <= old_idx_k < len(pre_h_masks_sb):
                        vp_old = pre_h_vp_sb[old_idx_k] if (isinstance(pre_h_vp_sb, list) and old_idx_k < len(pre_h_vp_sb)) else None
                        vr_old = pre_h_vr_sb[old_idx_k] if (isinstance(pre_h_vr_sb, list) and old_idx_k < len(pre_h_vr_sb)) else None
                        has_vp_old = (isinstance(vp_old, str) and bool(vp_old.strip())) or (
                            isinstance(vp_old, dict) and bool(vp_old.get("d"))
                        )
                        has_vr_old = isinstance(vr_old, list) and len(vr_old) > 0
                        if (has_vp_old or has_vr_old) and not (matte_txt_sb is not None and new_idx_k == t_idx_sb):
                            new_ms[new_idx_k] = pre_h_masks_sb[old_idx_k]
            ctx["masks"], ctx["colors"], ctx["bondings"] = new_ms, h_res[1], h_res[2]
            ctx["desired_bondings"] = list(ctx["bondings"])
            if len(h_res) >= 4 and h_res[3] is not None:
                ctx["pen_draw_paths"] = h_res[3]
            if isinstance(h_meta_sb, dict) and h_meta_sb:
                _sync_multipiece_after_harden(ctx, h_meta_sb)
                if h_meta_sb.get("pruned_ghost_layers") or h_meta_sb.get("reinforced_iterations") or len(ctx["masks"]) != len(pre_h_masks_sb):
                    pres_vr_h, pres_vp_h, mapped_hsb = _preserve_unmodified_vector_rings_orch(
                        pre_h_masks_sb,
                        ctx["masks"],
                        pre_h_vr_sb,
                        pre_h_vp_sb,
                        pad_px=int(ctx.get("pad_px", 0)),
                        pin_centers_mm=ctx.get("pin_centers_mm") or ctx.get("pin_centers"),
                        kept_indices=kept_hsb,
                        return_mapping=True,
                    )
                    ctx["vector_layer_paths_pt"] = pres_vp_h
                    ctx["vector_rings_mm"] = pres_vr_h
                    if len(ctx["masks"]) != len(pre_h_masks_sb):
                        _remap_object_native_state(ctx, mapped_hsb)
                        ctx["support_layer_indices"] = _derive_support_layer_indices(ctx, len(ctx["masks"]))
                        ctx["amodal_protected_indices"] = _derive_amodal_protected_indices(ctx, len(ctx["masks"]))
                        cur_ssb_hsb = ctx.get("sub_stack_bondings")
                        if isinstance(cur_ssb_hsb, list):
                            ctx["sub_stack_bondings"] = _remap_layer_seq(cur_ssb_hsb, mapped_hsb, pad_value="FLAT_GLUE")

    has_pack = bool(sp.pack_theme) and sp.pack_theme != "Custom_72_Swatch"
    if has_pack and sp.mode != "led_lightbox" and not (sp.converter_id == "semantic_adaptation" and bool(sp.custom_palette)):
        frame_tail = frame_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text) if has_frame else 0
        recolor_pinned = int(ctx.get("pinned_tail", 0)) + frame_tail
        ctx["colors"] = layer_stack.recolor(
            ctx["masks"],
            ctx["colors"],
            sp.pack_theme,
            pinned_tail=recolor_pinned,
            custom_palette=sp.custom_palette,
        )
    if sp.layer_color_overrides:
        ctx["colors"] = layer_stack.apply_layer_color_overrides(ctx["colors"], sp.layer_color_overrides)

    _recompile_certify_and_render(ctx)
    return True


def _rebuild_led_stack_from_source(ctx: Dict[str, Any], *, has_frame: bool) -> bool:
    """Decompose, harden, frame/pinhole, and recompile an LED lightbox stack from ctx['img_rgb']."""
    sp = ctx["spec"]
    target_int = max(3, int(sp.max_layers) - frame_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text))
    dec = layer_stack.decompose(
        ctx["img_rgb"],
        mode="led_lightbox",
        w_mm=sp.w_mm,
        h_mm=sp.h_mm,
        target_interior_layers=target_int,
        converter_id=sp.converter_id,
        custom_palette=sp.custom_palette,
        prompt=sp.prompt,
    )
    if not dec.get("masks"):
        return False
    ctx.update(dec)
    dec_b = dec.get("bondings")
    bondings = (
        list(dec_b)
        if isinstance(dec_b, list) and len(dec_b) == len(dec["masks"])
        else layer_stack.assign_physical_bondings(dec["masks"], float(dec["ppm"]), sp.mode)
    )
    ctx["bondings"] = list(bondings)
    ctx["desired_bondings"] = list(bondings)
    ctx["interior_bondings"] = list(bondings)
    ctx["interior_ppm"] = float(dec["ppm"])
    ctx["interior_masks"] = [m.copy() for m in dec["masks"]]
    ctx["interior_colors"] = list(dec["colors"])
    ctx["interior_pens"] = [dict(p) for p in dec.get("pen_draw_paths", [])]
    ctx["interior_multipiece_layers"] = []
    ctx["multipiece_layers"] = []
    ctx["multipiece_layer_indices"] = []
    ctx["pin_centers"] = []
    ctx["pin_centers_mm"] = []
    ctx["pinned_tail"] = 0
    ctx["hero_shift_dx_px"] = 0
    ctx["hero_shift_dy_px"] = 0
    ctx["vector_layer_paths_pt"] = None
    ctx["vector_rings_mm"] = None

    masks, cols, bondings, pens, _ = peel_integrity.harden_stack(
        ctx["masks"],
        ctx["colors"],
        ctx["bondings"],
        float(ctx["ppm"]),
        pen_draw_paths=ctx.get("pen_draw_paths", []),
        min_neck_mm=1.2,
        **_peel_palette_kwargs(sp, peel_integrity.harden_stack),
    )
    ctx["masks"], ctx["colors"], ctx["bondings"], ctx["pen_draw_paths"] = masks, cols, bondings, pens
    ctx["desired_bondings"] = list(bondings)

    pad_px = int(ctx.get("pad_px", 25))
    if has_frame:
        paper_hex = ctx["colors"][0] if ctx.get("colors") else "#FAF7F0"
        masks_f, cols_f, bond_f, pins = mat_frame.apply_frame(
            ctx["masks"],
            ctx["colors"],
            ctx["bondings"],
            float(ctx["ppm"]),
            pad_px,
            shape=sp.frame_shape or "arch",
            n_bevel_steps=0,
            frame_swatch_hexes=(paper_hex,),
            text_boxes=None,
            clamp_interior=True,
        )
        ctx["masks"], ctx["colors"], ctx["bondings"] = masks_f, cols_f, bond_f
        ctx["desired_bondings"] = list(bond_f)
        ctx["pin_centers"] = list(pins)
        ctx["pin_centers_mm"] = list(pins)
    else:
        masks_p, pins = mat_frame.apply_pinholes_only(ctx["masks"], pad_px, float(ctx["ppm"]), hole_d_mm=1.8)
        ctx["masks"] = masks_p
        ctx["pin_centers"] = list(pins)
        ctx["pin_centers_mm"] = list(pins)

    if sp.layer_color_overrides:
        ctx["colors"] = layer_stack.apply_layer_color_overrides(ctx["colors"], sp.layer_color_overrides)
    _recompile_certify_and_render(ctx)
    return True


def _trigger_upstream_restage(
    ctx: Dict[str, Any],
    defects: List[str],
    *,
    has_frame: bool,
    restage_idx: int,
    transport: Optional[Any] = None,
) -> Dict[str, Any]:
    """Re-run LED source acquisition or SceneAdapter + LayerPeeler + Hybrid CSG upstream with corrective notes."""
    sp = ctx["spec"]
    prev_pa = ctx.get("perceptual_audit") if isinstance(ctx.get("perceptual_audit"), dict) else {}
    aes_prefix = _build_restage_context_prefix(sp, prev_pa, has_frame)

    if sp.mode == "led_lightbox":
        defect_summary = "; ".join(str(d) for d in defects[:5] if str(d).strip()) or "muddy or welded backlit silhouettes"
        base_prompt = prompt_brief.optimize_cardstock_prompt(
            sp.prompt,
            mode="led_lightbox",
            custom_text=sp.custom_text,
            custom_palette=sp.custom_palette,
        )
        led_corrective = (
            f"{aes_prefix}"
            f"{base_prompt} "
            f"UPSTREAM LED RE-STAGE #{restage_idx} — PREVIOUS ATTEMPT FAILED PERCEPTUAL/AESTHETIC AUDIT: {defect_summary}. "
            "MANDATORY BACKLIT SILHOUETTE FIXES: Render bold, iconic, unmistakably recognizable nested paper-cut silhouettes "
            "in 5 to 7 smooth, well-separated luminance bands from a bright glowing center/sky (pure light ivory) to deep "
            "dark foreground silhouettes (charcoal/black). Keep every foreground subject cleanly separated with generous "
            "luminous negative space around it — ZERO welded horizontal bars, ZERO tangled thin clutter, ZERO muddy low-contrast "
            "midtones, and ZERO shredded silhouettes."
        )
        ai_drv_rs = ctx.get("ai_driver")
        use_ext_rs = ai_drv_rs is not None and getattr(ai_drv_rs, "driver_name", "") != "gemini_api"
        api_key = None if isinstance(ai_drv_rs, HostAgentArtifactDriver) else str(ctx.get("api_key") or "").strip()
        if ctx.get("source_kind") in ("upload", "sample"):
            if use_ext_rs:
                led_plan = ai_drv_rs.plan_director(ctx["img_rgb"], sp, iterative_notes=led_corrective)
                new_src_rgb = ai_drv_rs.realize_image("", ctx["img_rgb"], sp, led_plan, iterative_notes=led_corrective)
            else:
                new_src_rgb, _ = scene_adapter.adapt_scene(
                    ctx["img_rgb"],
                    sp,
                    api_key=api_key,
                    iterative_notes=led_corrective,
                )
        else:
            payload = GeminiSourcePayload(
                prompt=led_corrective,
                api_key=api_key,
                w_mm=sp.w_mm,
                h_mm=sp.h_mm,
            )
            if hasattr(prompt_brief, "acquire_source"):
                new_src_rgb = prompt_brief.acquire_source("gemini_api", payload)
            else:
                new_src_rgb = prompt_brief.attach_image("gemini_api", payload)
        quality_gate.assert_cuttable_source_frequency(new_src_rgb, sp.w_mm, sp.h_mm)
        ctx["img_rgb"] = new_src_rgb
        ctx["adapted_rgb"] = None
        ctx["adaptation_plan"] = None
        ctx["peeler_result"] = None
        _rebuild_led_stack_from_source(ctx, has_frame=has_frame)
        return _run_perceptual_audit(ctx, has_frame=has_frame, transport=transport, use_vlm=True)

    is_diecut = sp.mode in ("diecut_ornament", "diecut_cake_topper")
    adapt_sp = (
        replace(sp, allow_multipiece_applique=True)
        if (
            sp.medium_autonomy
            and sp.converter_id == "semantic_adaptation"
            and not sp.allow_multipiece_applique
            and not is_diecut
        )
        else sp
    )
    defect_summary = "; ".join(str(d) for d in defects[:6] if str(d).strip()) or "depth or focal hero silhouette failure"
    severe_directives = _format_severe_defect_directives(ctx.get("qa"), prev_pa)
    severe_prefix = (
        "HARD SEVERE-DEFECT BLOCKERS TO FIX FIRST: " + "; ".join(severe_directives[:5]) + ". "
        if severe_directives
        else ""
    )
    base_notes = (ctx.get("iterative_notes") or sp.adaptation_notes or "").strip()
    corrective_body = (
        f"UPSTREAM RE-STAGE #{restage_idx} — PREVIOUS ATTEMPT FAILED PERCEPTUAL/AESTHETIC/SEVERE AUDIT: {defect_summary}. "
        "MANDATORY FIXES: (1) Make every primary focal hero POP unmistakably against the background (Delta-E >= 32, "
        "|Delta-L*| >= 25) with crisp, communicative cardstock-fidelity details (e.g. separated jib + mainsail + contrasting "
        "dark hull for boats; crisp geometric shoji window mullions & neat scalloped noren for shops—NEVER ragged blotchy "
        "steam cutouts or tone-on-tone camouflaged silhouettes!). "
        "(2) For large center-floating subjects in open water/sky, use anchor_mode='centered_foam_hero' so they mount cleanly "
        "on hidden foam pads without awkward sky-crossing bridges. "
        "(3) Enforce global pairwise swatch separation Delta-E >= 22 across ALL planes and balanced aesthetic details."
    )
    if base_notes:
        corrective_notes = f"{severe_prefix}{aes_prefix}{base_notes} | {corrective_body}"
    else:
        corrective_notes = f"{severe_prefix}{aes_prefix}{corrective_body}"

    ai_drv_rs2 = ctx.get("ai_driver")
    use_ext_rs2 = ai_drv_rs2 is not None and getattr(ai_drv_rs2, "driver_name", "") != "gemini_api"
    is_host_rs2 = isinstance(ai_drv_rs2, HostAgentArtifactDriver)
    if use_ext_rs2:
        new_raw_plan = ai_drv_rs2.plan_director(ctx["img_rgb"], adapt_sp, iterative_notes=corrective_notes)
        new_adapted_rgb = ai_drv_rs2.realize_image(
            "", ctx["img_rgb"], adapt_sp, new_raw_plan, iterative_notes=corrective_notes
        )
        new_plan = dict(new_raw_plan) if isinstance(new_raw_plan, dict) else {}
        new_plan.setdefault("mode", adapt_sp.mode)
        new_plan.setdefault("style_profile", getattr(adapt_sp, "style_profile", "classic"))
        if "story_essence" in new_plan and "subject_essence" not in new_plan:
            new_plan["subject_essence"] = str(new_plan["story_essence"] or "")
        if "rationale" in new_plan and "composition_strategy" not in new_plan:
            new_plan["composition_strategy"] = str(new_plan["rationale"] or "")
        if "raw_plan" not in new_plan:
            new_plan["raw_plan"] = dict(new_raw_plan) if isinstance(new_raw_plan, dict) else {}
        if isinstance(new_plan.get("object_assemblies"), list):
            new_plan["object_assemblies"] = normalize_object_assemblies(new_plan["object_assemblies"])
    else:
        new_adapted_rgb, new_plan = scene_adapter.adapt_scene(
            ctx["img_rgb"],
            adapt_sp,
            api_key=ctx.get("api_key"),
            iterative_notes=corrective_notes,
        )
    new_peeler = scene_adapter.peel_scene(
        new_adapted_rgb,
        new_plan,
        mode=sp.mode,
        api_key=None if is_host_rs2 else ctx.get("api_key"),
        transport=None if is_host_rs2 else transport,
    )
    if isinstance(new_peeler, dict) and isinstance(new_peeler.get("peeler_meta"), dict):
        new_plan["peeler_meta"] = dict(new_peeler["peeler_meta"])

    ctx["adapted_rgb"] = new_adapted_rgb
    ctx["adaptation_plan"] = new_plan
    ctx["peeler_result"] = new_peeler
    _rebuild_hybrid_stack_from_adapted(ctx, has_frame=has_frame)
    return _run_perceptual_audit(
        ctx,
        has_frame=has_frame,
        transport=None if is_host_rs2 else transport,
        use_vlm=True,
    )


def upgrade_cubic_baseline_ctx(
    ctx: Dict[str, Any],
    *,
    best_rank: Optional[Tuple[int, int, int, int, int, int, float, int, int, int, int, float]] = None,
    best_snap: Optional[Dict[str, Any]] = None,
    cancel_event: Optional[threading.Event] = None,
    heal_frame_foam: bool = True,
    run_perceptual_audit: bool = False,
    skip_cubic_refit: bool = False,
) -> Tuple[Optional[Tuple[int, int, int, int, int, int, float, int, int, int, int, float]], Optional[Dict[str, Any]]]:
    """Upgrade a post-SyncBus stack to smooth 16-ppm SDF cubic Beziers (plus frame-foam repair) with monotonic QA rollback."""
    def _check_cancelled() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelledError("Job cancelled by client disconnect.")

    _check_cancelled()
    masks = ctx.get("masks") or []
    if not masks or not ctx.get("project_dir") or "spec" not in ctx:
        return best_rank, best_snap

    sp = ctx["spec"]
    pdir = Path(ctx["project_dir"])
    has_frame = (
        sp.mode in ("shadowbox_framed", "photo_shadowbox", "led_lightbox")
        and bool(sp.frame_shape)
        and sp.frame_shape != "none"
    )
    pins_sync = list(ctx.get("pin_centers_mm") or ctx.get("pin_centers") or [])
    ctx["pin_centers"] = list(pins_sync)
    ctx["pin_centers_mm"] = list(pins_sync)

    if heal_frame_foam and _has_frame_foam_defect(ctx):
        pre_heal_snap = _snapshot_best_state(ctx)
        pre_heal_key = (
            1 if (ctx.get("qa", {}).get("overall") == "PASS" and bool(ctx.get("wasm", {}).get("pass"))) else 0,
            _vm_passed_flag(ctx.get("qa")),
            _qa_passed_count(ctx.get("qa") or {}),
        )
        try:
            _recompile_certify_and_render(ctx)
            _check_cancelled()
            post_heal_key = (
                1 if (ctx.get("qa", {}).get("overall") == "PASS" and bool(ctx.get("wasm", {}).get("pass"))) else 0,
                _vm_passed_flag(ctx.get("qa")),
                _qa_passed_count(ctx.get("qa") or {}),
            )
            if post_heal_key < pre_heal_key:
                _restore_best_state(ctx, pre_heal_snap)
        except GenerationCancelledError:
            raise
        except Exception:
            _restore_best_state(ctx, pre_heal_snap)

    cur_svg_p = Path(ctx["svg_path"]) if ctx.get("svg_path") else (pdir / "cricut_joy_xtra.svg")
    inlay_applied_now = False
    if (
        ctx.get("masks")
        and getattr(sp, "personal_inlay_motif", "none") != "none"
        and not ctx.get("_personal_inlay_applied")
    ):
        pre_inlay_snap = _snapshot_best_state(ctx)
        pre_inlay_key = (
            1 if (ctx.get("qa", {}).get("overall") == "PASS" and bool(ctx.get("wasm", {}).get("pass"))) else 0,
            _vm_passed_flag(ctx.get("qa")),
            _qa_passed_count(ctx.get("qa") or {}),
        )
        try:
            inlay_tele = apply_personal_inlay_to_ctx_masks(
                ctx,
                frame_span=_frame_layer_span(ctx),
                text_layer_idx=_resolve_ctx_text_layer_idx(ctx),
            )
            if inlay_tele and inlay_tele.get("applied"):
                _recompile_certify_and_render(ctx)
                _check_cancelled()
                post_inlay_key = (
                    1 if (ctx.get("qa", {}).get("overall") == "PASS" and bool(ctx.get("wasm", {}).get("pass"))) else 0,
                    _vm_passed_flag(ctx.get("qa")),
                    _qa_passed_count(ctx.get("qa") or {}),
                )
                if post_inlay_key >= pre_inlay_key:
                    ctx["_personal_inlay_applied"] = True
                    inlay_applied_now = True
                    if best_snap is not None:
                        best_snap = _snapshot_best_state(ctx)
                else:
                    _restore_best_state(ctx, pre_inlay_snap)
        except GenerationCancelledError:
            raise
        except Exception:
            _restore_best_state(ctx, pre_inlay_snap)

    if skip_cubic_refit and not inlay_applied_now:
        return best_rank, best_snap

    cur_vec_cb = ctx.get("vector_layer_paths_pt")
    comp_ds_cb = _extract_svg_cut_layer_ds(cur_svg_p) if cur_svg_p.is_file() else []
    raw_deg_cb = (
        quality_gate.inspect_svg_cubic_degradation(
            cur_svg_p, min_line_segs=60, min_ratio=_CUBIC_DEGRADATION_MIN_RATIO
        )
        if cur_svg_p.is_file()
        else []
    )
    unrecovered_deg_cb = [
        di
        for di in raw_deg_cb
        if not (
            isinstance(cur_vec_cb, list)
            and 0 <= di < len(cur_vec_cb)
            and isinstance(cur_vec_cb[di], str)
            and ("C " in cur_vec_cb[di] or "c " in cur_vec_cb[di])
            and (di >= len(comp_ds_cb) or "C " in comp_ds_cb[di] or "c " in comp_ds_cb[di])
        )
    ]
    need_cubic_baseline = bool(
        ctx.get("masks")
        and (
            not _has_populated_vector_paths(ctx)
            or bool(unrecovered_deg_cb)
        )
    )
    if not need_cubic_baseline:
        return best_rank, best_snap

    if best_snap is None or best_rank is None:
        base_perc = (
            _run_perceptual_audit(ctx, has_frame=has_frame, transport=None, use_vlm=False)
            if run_perceptual_audit
            else None
        )
        best_snap = _snapshot_best_state(ctx)
        base_mp = list(ctx.get("multipiece_layer_indices") or []) if sp.allow_multipiece_applique else []
        base_stack = peel_integrity.advise_stack(
            ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
            multipiece_layer_indices=base_mp,
            **_peel_palette_kwargs(sp, peel_integrity.advise_stack),
        )
        base_foam = assembly_guide.advise_foam(
            ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
            has_frame=has_frame, multipiece_layer_indices=base_mp, mode=sp.mode,
            **_foam_advisor_kwargs(ctx),
        )
        best_rank = _candidate_rank(ctx["qa"], ctx["wasm"], base_foam, base_stack, 8.5, base_perc)

    try:
        _check_cancelled()
        ref_score_cb = float(best_rank[-1]) if best_rank is not None else 8.5
        _populate_cubic_vector_paths_pt(ctx)
        _check_cancelled()
        if _has_any_populated_vector_paths(ctx):
            _recompile_certify_and_render(ctx)
            _check_cancelled()
            cb_perc = (
                _run_perceptual_audit(ctx, has_frame=has_frame, transport=None, use_vlm=False)
                if run_perceptual_audit
                else None
            )
            cb_mp = list(ctx.get("multipiece_layer_indices") or []) if ctx["spec"].allow_multipiece_applique else []
            cb_stack = peel_integrity.advise_stack(
                ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
                multipiece_layer_indices=cb_mp,
                **_peel_palette_kwargs(ctx["spec"], peel_integrity.advise_stack),
            )
            cb_foam = assembly_guide.advise_foam(
                ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
                has_frame=has_frame, multipiece_layer_indices=cb_mp, mode=ctx["spec"].mode,
                **_foam_advisor_kwargs(ctx),
            )
            cb_rank = _candidate_rank(ctx["qa"], ctx["wasm"], cb_foam, cb_stack, ref_score_cb, cb_perc)
            if best_rank is None or cb_rank >= best_rank:
                best_rank = cb_rank
                best_snap = _snapshot_best_state(ctx)
            else:
                _restore_best_state(ctx, best_snap)
    except GenerationCancelledError:
        raise
    except Exception:
        if best_snap is not None:
            _restore_best_state(ctx, best_snap)
    return best_rank, best_snap


def orchestrate_project_ctx(
    ctx: Dict[str, Any],
    *,
    bus_event: str = "Studio.generate_requested",
    reporter: Optional[ProgressReporter] = None,
    cancel_event: Optional[threading.Event] = None,
    transport: Optional[Any] = None,
    raise_on_severe: bool = False,
    ai_driver: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run SyncBus baseline + LayerPeeler Hybrid synthesis + Perceptual Audit + up to 4-round LLM swarm convergence."""
    if "spec" in ctx and ctx["spec"] is not None:
        ctx["spec"], ctx["maker_constraints"] = apply_maker_spec_constraints(ctx["spec"])
    ctx["transport"] = transport
    if ai_driver is not None:
        ctx["ai_driver"] = ai_driver
    if ctx.get("ai_driver") is None:
        ctx["ai_driver"] = resolve_ai_driver(
            "auto",
            api_key=ctx.get("api_key"),
            project_dir=ctx.get("project_dir"),
            transport=transport,
            pending_on_missing=False,
        )
    ai_drv = ctx.get("ai_driver")
    is_host_driver = isinstance(ai_drv, HostAgentArtifactDriver)
    use_external_driver = ai_drv is not None and getattr(ai_drv, "driver_name", "") != "gemini_api"
    def _check_cancelled() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelledError("Orchestration cancelled by client disconnect.")

    try:
        if reporter is not None or cancel_event is not None:
            def _on_start(rule: Any, ev: str, run_ctx: Dict[str, Any]) -> None:
                _check_cancelled()
                if reporter is not None:
                    reporter.on_rule_start(rule, ev, run_ctx)

            def _on_complete(rule: Any, ev: str, next_ev: Optional[str], run_ctx: Dict[str, Any]) -> None:
                if reporter is not None:
                    reporter.on_rule_complete(rule, ev, next_ev, run_ctx)
                _check_cancelled()

            if reporter is not None:
                reporter.emit_start(
                    initial_source_rgb=ctx.get("img_rgb"),
                    initial_adapted_rgb=ctx.get("adapted_rgb"),
                )
            STUDIO_BUS.run(bus_event, ctx, on_rule_start=_on_start, on_rule_complete=_on_complete)
        else:
            STUDIO_BUS.run(bus_event, ctx)
    except RuntimeError as exc:
        if (
            not isinstance(exc, SevereQualityDefectError)
            and "QA certification failed" not in str(exc)
        ) or "qa" not in ctx:
            raise

    _check_cancelled()
    sp = ctx["spec"]
    pdir = Path(ctx["project_dir"])
    has_frame = sp.mode in ("shadowbox_framed", "photo_shadowbox", "led_lightbox") and bool(sp.frame_shape) and sp.frame_shape != "none"
    ai_drv = ctx.get("ai_driver")
    is_host_driver = isinstance(ai_drv, HostAgentArtifactDriver)
    use_external_driver = ai_drv is not None and getattr(ai_drv, "driver_name", "") != "gemini_api"
    has_real_api_key = bool((ctx.get("api_key") or "").strip()) and not is_host_driver
    pins_sync = list(ctx.get("pin_centers_mm") or ctx.get("pin_centers") or [])
    ctx["pin_centers"] = list(pins_sync)
    ctx["pin_centers_mm"] = list(pins_sync)

    # Immediately heal any outer MatFrame layer downgraded to FLAT_GLUE during initial STUDIO_BUS compile
    if ctx.get("masks") and _has_frame_foam_defect(ctx):
        try:
            _recompile_certify_and_render(ctx)
        except Exception:
            pass

    # Capture monotonic best baseline immediately after STUDIO_BUS (offline fast perceptual geometry check first)
    base_perc = _run_perceptual_audit(ctx, has_frame=has_frame, transport=None, use_vlm=False)
    best_snap = _snapshot_best_state(ctx)
    base_mp = list(ctx.get("multipiece_layer_indices") or []) if sp.allow_multipiece_applique else []
    base_stack_adv = peel_integrity.advise_stack(
        ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
        multipiece_layer_indices=base_mp,
        **_peel_palette_kwargs(sp, peel_integrity.advise_stack),
    )
    base_foam_adv = assembly_guide.advise_foam(
        ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
        has_frame=has_frame, multipiece_layer_indices=base_mp, mode=sp.mode,
        **_foam_advisor_kwargs(ctx),
    )
    best_rank: Optional[Tuple[int, int, int, int, int, int, float, int, int, int, int, float]] = _candidate_rank(
        ctx["qa"], ctx["wasm"], base_foam_adv, base_stack_adv, 8.5, base_perc
    )

    # Upgrade to LayerPeeler Hybrid CSG + 16-ppm SDF organic silhouettes for semantic_adaptation runs (except led_lightbox)
    hybrid_csg_active = False
    if (
        sp.converter_id == "semantic_adaptation"
        and sp.mode != "led_lightbox"
        and bus_event in ("Studio.generate_requested", "Studio.adapted_resume_requested")
        and ctx.get("img_rgb") is not None
    ):
        try:
            if _rebuild_hybrid_stack_from_adapted(ctx, has_frame=has_frame):
                hyb_perc = _run_perceptual_audit(ctx, has_frame=has_frame, transport=None, use_vlm=False)
                hyb_mp = list(ctx.get("multipiece_layer_indices") or []) if ctx["spec"].allow_multipiece_applique else []
                hyb_stack = peel_integrity.advise_stack(
                    ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
                    multipiece_layer_indices=hyb_mp,
                    **_peel_palette_kwargs(ctx["spec"], peel_integrity.advise_stack),
                )
                hyb_foam = assembly_guide.advise_foam(
                    ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
                    has_frame=has_frame, multipiece_layer_indices=hyb_mp, mode=ctx["spec"].mode,
                    **_foam_advisor_kwargs(ctx),
                )
                hyb_rank = _candidate_rank(ctx["qa"], ctx["wasm"], hyb_foam, hyb_stack, 8.8, hyb_perc)
                if hyb_rank >= best_rank:
                    best_rank = hyb_rank
                    best_snap = _snapshot_best_state(ctx)
                    hybrid_csg_active = True
                elif hyb_rank < best_rank:
                    _restore_best_state(ctx, best_snap)
        except Exception:
            _restore_best_state(ctx, best_snap)

    # Ensure uncarved framed shadowboxes carry analytical cubic Bezier bezel vectors (mat_frame.build_frame_vectors)
    sp = ctx["spec"]
    if (
        has_frame
        and sp.mode in ("shadowbox_framed", "photo_shadowbox")
        and sp.converter_id == "semantic_adaptation"
        and sp.filigree_style in ("", "none", None)
    ):
        try:
            n_bevel = max(0, frame_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text) - 1)
            f_hex = _resolve_frame_hexes(sp, n_bevel)
            f_vecs = mat_frame.build_frame_vectors(
                float(ctx["target_w_mm"]),
                float(ctx["target_h_mm"]),
                pad_mm=float(ctx.get("pad_px", 25)) / max(float(ctx.get("ppm", 5.0)), 1e-3),
                shape=sp.frame_shape or "arch",
                n_bevel_steps=n_bevel,
                frame_swatch_hexes=f_hex,
                ppm=float(ctx.get("ppm", 5.0)),
            )
            pins_mm = ctx.get("pin_centers_mm") or ctx.get("pin_centers")
            if f_vecs and pins_mm:
                f_vecs = layer_stack.punch_hybrid_pinholes(
                    f_vecs,
                    pins_mm,
                    float(ctx["target_w_mm"]),
                    float(ctx["target_h_mm"]),
                    hole_d_mm=1.8,
                    ppm=float(ctx.get("ppm", 5.0)),
                )
            if f_vecs and len(ctx["masks"]) >= len(f_vecs):
                ref_score = float(best_rank[-1]) if best_rank is not None else 8.8
                n_m = len(ctx["masks"])
                cur_vec = ctx.get("vector_layer_paths_pt")
                cur_vr_f = ctx.get("vector_rings_mm")
                vec_d = list(cur_vec) if (isinstance(cur_vec, list) and len(cur_vec) == n_m) else ([""] * n_m)
                vec_r: List[Any] = (
                    list(cur_vr_f)
                    if (isinstance(cur_vr_f, list) and len(cur_vr_f) == n_m)
                    else [[] for _ in range(n_m)]
                )
                for fi, fv in enumerate(f_vecs):
                    target_i = n_m - len(f_vecs) + fi
                    vec_d[target_i] = str(fv.get("d_pt") or "")
                    vec_r[target_i] = list(fv.get("rings_mm") or [])
                    if fv.get("mask") is not None and fv["mask"].shape == ctx["masks"][target_i].shape:
                        ctx["masks"][target_i] = fv["mask"]
                ctx["vector_layer_paths_pt"] = vec_d
                ctx["vector_rings_mm"] = vec_r
                _recompile_certify_and_render(ctx)
                fv_perc = _run_perceptual_audit(ctx, has_frame=has_frame, transport=None, use_vlm=False)
                fv_mp = list(ctx.get("multipiece_layer_indices") or []) if ctx["spec"].allow_multipiece_applique else []
                fv_stack = peel_integrity.advise_stack(
                    ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
                    multipiece_layer_indices=fv_mp,
                    **_peel_palette_kwargs(ctx["spec"], peel_integrity.advise_stack),
                )
                fv_foam = assembly_guide.advise_foam(
                    ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
                    has_frame=has_frame, multipiece_layer_indices=fv_mp, mode=ctx["spec"].mode,
                    **_foam_advisor_kwargs(ctx),
                )
                fv_rank = _candidate_rank(ctx["qa"], ctx["wasm"], fv_foam, fv_stack, ref_score, fv_perc)
                if fv_rank >= best_rank:
                    best_rank = fv_rank
                    best_snap = _snapshot_best_state(ctx)
                elif fv_rank < best_rank:
                    _restore_best_state(ctx, best_snap)
                    # Fallback: fit smooth 16-ppm cubic Beziers directly to the certified top frame mask
                    d_top = layer_stack.mask_to_cubic_d_pt(
                        ctx["masks"][-1], float(ctx["target_w_mm"]), float(ctx["target_h_mm"]),
                        ppm=float(ctx["ppm"]), fill_hex=ctx["colors"][-1],
                    )
                    if d_top:
                        cur_vec_fb = ctx.get("vector_layer_paths_pt")
                        vec_fb = (
                            list(cur_vec_fb)
                            if (isinstance(cur_vec_fb, list) and len(cur_vec_fb) == len(ctx["masks"]))
                            else ([""] * len(ctx["masks"]))
                        )
                        vec_fb[-1] = d_top
                        ctx["vector_layer_paths_pt"] = vec_fb
                        cur_vr_fb = ctx.get("vector_rings_mm")
                        if isinstance(cur_vr_fb, list) and len(cur_vr_fb) == len(ctx["masks"]):
                            vec_r_fb = list(cur_vr_fb)
                            vec_r_fb[-1] = []
                            ctx["vector_rings_mm"] = vec_r_fb
                        else:
                            ctx["vector_rings_mm"] = None
                        _recompile_certify_and_render(ctx)
                        fb_perc = _run_perceptual_audit(ctx, has_frame=has_frame, transport=None, use_vlm=False)
                        fb_mp = list(ctx.get("multipiece_layer_indices") or []) if ctx["spec"].allow_multipiece_applique else []
                        fb_stack = peel_integrity.advise_stack(
                            ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
                            multipiece_layer_indices=fb_mp,
                            **_peel_palette_kwargs(ctx["spec"], peel_integrity.advise_stack),
                        )
                        fb_foam = assembly_guide.advise_foam(
                            ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
                            has_frame=has_frame, multipiece_layer_indices=fb_mp, mode=ctx["spec"].mode,
                            **_foam_advisor_kwargs(ctx),
                        )
                        fb_rank = _candidate_rank(ctx["qa"], ctx["wasm"], fb_foam, fb_stack, ref_score, fb_perc)
                        if fb_rank >= best_rank:
                            best_rank = fb_rank
                            best_snap = _snapshot_best_state(ctx)
                        elif fb_rank < best_rank:
                            _restore_best_state(ctx, best_snap)
        except Exception:
            _restore_best_state(ctx, best_snap)

    # Upgrade any remaining non-Hybrid polyline-only or Pass-2 polyline-degraded baseline to smooth 16-ppm SDF cubic Beziers
    # (while always running personal_inlay_motif when configured; skip redundant 10-ppm refitting when 16-ppm Hybrid CSG is active).
    best_rank, best_snap = upgrade_cubic_baseline_ctx(
        ctx,
        best_rank=best_rank,
        best_snap=best_snap,
        cancel_event=cancel_event,
        heal_frame_foam=False,
        run_perceptual_audit=True,
        skip_cubic_refit=bool(hybrid_csg_active),
    )

    # Run full 4-gate Perceptual Validation (Blind-Eye VLM + Master Aesthetic Judge in parallel when online/host-driver) before Swarm rounds!
    perceptual_audit = _run_perceptual_audit(
        ctx, has_frame=has_frame, transport=None if is_host_driver else transport, use_vlm=bool(has_real_api_key or use_external_driver)
    )
    pre_mp = list(ctx.get("multipiece_layer_indices") or []) if ctx["spec"].allow_multipiece_applique else []
    pre_stack = peel_integrity.advise_stack(
        ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
        multipiece_layer_indices=pre_mp,
        **_peel_palette_kwargs(ctx["spec"], peel_integrity.advise_stack),
    )
    pre_foam = assembly_guide.advise_foam(
        ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
        has_frame=has_frame, multipiece_layer_indices=pre_mp, mode=ctx["spec"].mode,
        **_foam_advisor_kwargs(ctx),
    )
    pre_vis_score = _combined_visual_score(perceptual_audit, default_offline=8.5)
    best_rank = _candidate_rank(ctx["qa"], ctx["wasm"], pre_foam, pre_stack, pre_vis_score, perceptual_audit)
    best_snap = _snapshot_best_state(ctx)

    # Fast deterministic high-contrast swatch swap on SEVERE_HERO_LOW_CONTRAST before burning an LLM restage!
    autonomy_all: List[str] = []
    if _try_deterministic_contrast_swap(ctx, has_frame=has_frame):
        autonomy_all.append("deterministic_contrast_swatch_swap")
        perceptual_audit = _run_perceptual_audit(
            ctx, has_frame=has_frame, transport=None if is_host_driver else transport, use_vlm=bool(has_real_api_key or use_external_driver)
        )
        pre_mp = list(ctx.get("multipiece_layer_indices") or []) if ctx["spec"].allow_multipiece_applique else []
        pre_stack = peel_integrity.advise_stack(
            ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
            multipiece_layer_indices=pre_mp,
            **_peel_palette_kwargs(ctx["spec"], peel_integrity.advise_stack),
        )
        pre_foam = assembly_guide.advise_foam(
            ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
            has_frame=has_frame, multipiece_layer_indices=pre_mp, mode=ctx["spec"].mode,
            **_foam_advisor_kwargs(ctx),
        )
        pre_vis_score = _combined_visual_score(perceptual_audit, default_offline=8.5)
        swap_rank = _candidate_rank(ctx["qa"], ctx["wasm"], pre_foam, pre_stack, pre_vis_score, perceptual_audit)
        if swap_rank >= best_rank:
            best_rank = swap_rank
            best_snap = _snapshot_best_state(ctx)
        else:
            _restore_best_state(ctx, best_snap)
            perceptual_audit = ctx.get("perceptual_audit") or perceptual_audit

    # Determine convergence round count: up to max_orchestration_rounds (4 online/mocked, 2 fast offline)
    has_llm = bool(has_real_api_key) or (transport is not None)
    max_rounds = int(getattr(sp, "max_orchestration_rounds", 4) or 4)
    eff_rounds = max(1, min(4, max_rounds)) if has_llm else max(1, min(2, max_rounds))

    rounds_out: List[OrchestrationRoundSummary] = []
    pre_swarm_restages: List[Dict[str, Any]] = []
    qa_rejected_restage_notes: List[str] = []
    rejected_attempt_notes: List[str] = []
    last_rejected_qa_checks: List[str] = []
    restages_used = 0
    max_restages = 2
    can_restage = bool(
        has_real_api_key
        and bool(getattr(ctx["spec"], "medium_autonomy", True))
        and (
            ctx["spec"].converter_id == "semantic_adaptation"
            or (
                ctx["spec"].mode == "led_lightbox"
                and ctx.get("source_kind") not in ("sample", "upload")
            )
        )
        and bus_event in ("Studio.generate_requested", "Studio.adapted_resume_requested")
        and ctx.get("img_rgb") is not None
    )

    # Upstream Re-Stage Recovery if initial perceptual audit, physical QA, OR any SevereDefect failed!
    while (
        can_restage
        and (
            perceptual_audit.get("overall") == "FAIL"
            or ctx["qa"].get("overall") != "PASS"
            or bool(ctx["qa"].get("severe_defects"))
        )
        and restages_used < max_restages
    ):
        _check_cancelled()
        restages_used += 1
        t_rs = time.perf_counter()
        defects_in = (
            _format_severe_defect_directives(ctx.get("qa"), perceptual_audit)
            + list(perceptual_audit.get("defects") or [])
            + list(rejected_attempt_notes[-2:])
        )
        qa_failed = _extract_failed_qa_checks(ctx.get("qa"), ctx.get("wasm"))
        if qa_failed:
            if "9_palette_swatches" in qa_failed:
                defects_in.append(
                    "QA Check 9 (palette/gamut fidelity) failed on tight layer budget — simplify to fewer crisp, "
                    "flat swatch regions strictly matching the available cardstock planes."
                )
            else:
                defects_in.append(f"QA physical certification failed checks: {', '.join(qa_failed)}.")
        if reporter is not None:
            reporter.emit_orchestration_event(
                "orchestrate_restage",
                f"Perceptual Audit {perceptual_audit.get('score')} FAIL — triggering upstream re-stage #{restages_used}",
                round_idx=0,
                metadata={"defects": defects_in[:4], "perceptual_audit": perceptual_audit},
                preview_path=pdir / "preview_25d.png",
            )
        try:
            new_audit = _trigger_upstream_restage(
                ctx, defects_in, has_frame=has_frame, restage_idx=restages_used, transport=transport
            )
            rs_mp = list(ctx.get("multipiece_layer_indices") or []) if ctx["spec"].allow_multipiece_applique else []
            rs_stack = peel_integrity.advise_stack(
                ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
                multipiece_layer_indices=rs_mp,
                **_peel_palette_kwargs(ctx["spec"], peel_integrity.advise_stack),
            )
            rs_foam = assembly_guide.advise_foam(
                ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
                has_frame=has_frame, multipiece_layer_indices=rs_mp, mode=ctx["spec"].mode,
                **_foam_advisor_kwargs(ctx),
            )
            rs_vis = _combined_visual_score(new_audit, default_offline=7.5)
            rs_be = _blind_eye_rank_score(new_audit, 7.5)
            rs_aes = ((new_audit.get("metrics") or {}).get("aesthetic_judge") or {}).get("aesthetic_score")
            rs_rank = _candidate_rank(ctx["qa"], ctx["wasm"], rs_foam, rs_stack, rs_vis, new_audit)
            rs_failed_qa = _extract_failed_qa_checks(ctx.get("qa"), ctx.get("wasm"))
            rs_qa_diag = quality_gate.format_qa_failure_diagnostics(ctx["qa"]) if rs_failed_qa else ""
            rs_accepted = bool(rs_rank >= best_rank)
            rs_reject_reason = None if rs_accepted else (
                f"qa_failed:{','.join(rs_failed_qa)}" if rs_failed_qa else "lower_candidate_rank"
            )
            autonomy_all.append(f"upstream_restage_{restages_used}")
            rs_entry: Dict[str, Any] = {
                "restage_idx": restages_used,
                "defects_in": defects_in[:3],
                "qa_score": ctx["qa"].get("score"),
                "failed_qa_checks": rs_failed_qa,
                "perceptual_score": new_audit.get("score"),
                "perceptual_overall": new_audit.get("overall"),
                "blind_eye_score": rs_be,
                "aesthetic_score": rs_aes,
                "combined_visual_score": rs_vis,
                "accepted": rs_accepted,
                "elapsed_ms": int(round((time.perf_counter() - t_rs) * 1000.0)),
            }
            if rs_reject_reason:
                rs_entry["rejection_reason"] = rs_reject_reason
            if rs_qa_diag:
                rs_entry["qa_failure_diagnostics"] = rs_qa_diag
            pre_swarm_restages.append(rs_entry)
            if rs_accepted:
                best_rank = rs_rank
                best_snap = _snapshot_best_state(ctx)
                perceptual_audit = new_audit
                last_rejected_qa_checks = []
            else:
                if rs_failed_qa:
                    last_rejected_qa_checks = list(rs_failed_qa)
                    qa_rejected_restage_notes.append(f"restage_{restages_used}_rejected_qa={','.join(rs_failed_qa)}")
                rej_parts: List[str] = [f"Prior restage #{restages_used} rejected ({rs_reject_reason or 'not_accepted'})"]
                if rs_qa_diag:
                    rej_parts.append(rs_qa_diag)
                elif new_audit.get("defects"):
                    rej_parts.append("; ".join(str(d) for d in (new_audit.get("defects") or [])[:2]))
                rejected_attempt_notes.append(" — ".join(rej_parts))
                _restore_best_state(ctx, best_snap)
                perceptual_audit = ctx.get("perceptual_audit") or perceptual_audit
        except Exception as exc:
            pre_swarm_restages.append({
                "restage_idx": restages_used,
                "defects_in": defects_in[:3],
                "accepted": False,
                "rejection_reason": f"exception:{type(exc).__name__}",
                "error": str(exc)[:240],
                "elapsed_ms": int(round((time.perf_counter() - t_rs) * 1000.0)),
            })
            _restore_best_state(ctx, best_snap)
            perceptual_audit = ctx.get("perceptual_audit") or perceptual_audit
            break

    contact_sheet_path = pdir / "layer_contact_sheet.png"
    consecutive_noop_rounds = 0

    for r_idx in range(1, eff_rounds + 1):
        _check_cancelled()
        t_r = time.perf_counter()
        sp = ctx["spec"]
        mp_idxs = list(ctx.get("multipiece_layer_indices") or []) if sp.allow_multipiece_applique else []

        scene_adapter.render_contact_sheet(
            ctx["masks"],
            ctx["colors"],
            ctx["bondings"],
            contact_sheet_path,
            layer_names=ctx.get("layer_names"),
            pen_draw_paths=ctx.get("pen_draw_paths"),
            multipiece_indices=mp_idxs,
        )

        # Always-on fast deterministic millimeter physics advisors (< 250 ms)
        stack_adv = peel_integrity.advise_stack(
            ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
            multipiece_layer_indices=mp_idxs,
            **_peel_palette_kwargs(ctx["spec"], peel_integrity.advise_stack),
        )
        foam_adv = assembly_guide.advise_foam(
            ctx["masks"],
            ctx["colors"],
            ctx["bondings"],
            float(ctx["ppm"]),
            has_frame=has_frame,
            multipiece_layer_indices=mp_idxs,
            mode=sp.mode,
            **_foam_advisor_kwargs(ctx),
        )
        cut_adv = cricut_exporter.advise_cut(
            ctx["svg_path"], ctx["colors"], float(ctx["target_w_mm"]), float(ctx["target_h_mm"])
        )

        if reporter is not None:
            reporter.emit_orchestration_event(
                "orchestrate_advisors",
                f"Round {r_idx}/{eff_rounds}: Z-levels={foam_adv['distinct_foam_z_levels']}, pinches={stack_adv['total_pinches']}, cut={cut_adv['est_cut_min']}m",
                round_idx=r_idx,
                metadata={"foam": foam_adv, "peel": {"peel_ok": stack_adv["peel_ok"], "pinches": stack_adv["total_pinches"]}, "cut": cut_adv},
                preview_path=pdir / "preview_25d.png",
            )

        protect_top = (
            frame_layer_overhead(sp.mode, sp.frame_shape, sp.custom_text) if has_frame else 0
        ) + int(ctx.get("pinned_tail", 0))
        swarm_res = scene_adapter.critique_and_mutate_swarm(
            sp,
            r_idx,
            ctx["masks"],
            ctx["colors"],
            ctx["bondings"],
            list(ctx.get("pen_draw_paths") or []),
            mp_idxs,
            foam_adv,
            stack_adv,
            cut_adv,
            preview_png=pdir / "preview_25d.png",
            contact_sheet_png=contact_sheet_path,
            ppm=float(ctx["ppm"]),
            w_mm=float(ctx["target_w_mm"]),
            h_mm=float(ctx["target_h_mm"]),
            api_key=None if is_host_driver else ctx.get("api_key"),
            transport=None if is_host_driver else transport,
            protect_top_layers=protect_top,
        )

        cur_rank = _candidate_rank(ctx["qa"], ctx["wasm"], foam_adv, stack_adv, swarm_res["critic_score"], perceptual_audit)
        if best_rank is None or cur_rank >= best_rank:
            best_rank = cur_rank
            best_snap = _snapshot_best_state(ctx)

        actions_taken = list(swarm_res.get("actions_taken") or [])
        auto_applied = list(swarm_res.get("autonomy_applied") or [])
        mut_list = list(swarm_res.get("mutations") or [])
        mut_tools = {str(m.get("tool", "")) for m in mut_list}
        reject_drop, reject_reason = _should_reject_adjust_layer_count(ctx, swarm_res)
        if reject_drop:
            mut_tools.discard("adjust_layer_count")
            auto_applied = [a for a in auto_applied if not str(a).startswith("adjust_layer_count(")]
            auto_applied.append(f"vetoed_{reject_reason}")
            actions_taken = [a for a in actions_taken if not str(a).startswith("Adjusted layer count to ")]
        qa_chks_cur = (ctx.get("qa") or {}).get("checks") or {}
        vec_peel_certified = bool(
            sp.converter_id == "semantic_adaptation"
            and sp.mode != "led_lightbox"
            and _has_populated_vector_paths(ctx)
            and qa_chks_cur.get("10_peel_integrity") is True
            and qa_chks_cur.get("3_single_piece") is True
        )
        if vec_peel_certified and "update_plane_csg_or_silhouette" in mut_tools:
            mut_tools.discard("update_plane_csg_or_silhouette")
            auto_applied = [a for a in auto_applied if not str(a).startswith("update_plane_csg_or_silhouette(")]
            actions_taken = [a for a in actions_taken if not str(a).startswith("Reconditioned L")]
            other_mask_slots = {
                int(m.get("layer_idx"))
                for m in mut_list
                if str(m.get("tool", "")) == "punch_backed_window" and isinstance(m.get("layer_idx"), int)
            }
            if "adjust_layer_count" not in mut_tools and len(swarm_res["masks"]) == len(ctx["masks"]):
                swarm_res["masks"] = [
                    swarm_res["masks"][i] if i in other_mask_slots else ctx["masks"][i]
                    for i in range(len(ctx["masks"]))
                ]
        autonomy_all.extend(auto_applied)

        geom_mut_tools = mut_tools - {"re_stage_adaptation"}
        has_actionable_aes_fix = _has_actionable_aesthetic_fix(perceptual_audit)
        wants_restage = (
            can_restage
            and restages_used < max_restages
            and (
                "re_stage_adaptation" in mut_tools
                or bool(ctx["qa"].get("severe_defects"))
                or (not swarm_res.get("critic_passed") and float(swarm_res.get("critic_score", 0.0)) < 7.0)
                or (has_actionable_aes_fix and not geom_mut_tools)
            )
        )

        swarm_restage_rec: Optional[Dict[str, Any]] = None
        if not wants_restage:
            actions_taken = [
                a for a in actions_taken
                if not str(a).startswith("Requested upstream adaptation re-stage:")
            ]
        if wants_restage:
            restages_used += 1
            t_srs = time.perf_counter()
            spirit_c = next((c for c in (swarm_res.get("critiques") or []) if c.get("persona") == "spirit_critic"), {})
            rs_defects = _format_severe_defect_directives(ctx.get("qa"), perceptual_audit) + list(perceptual_audit.get("defects") or [])
            if last_rejected_qa_checks:
                rs_defects.insert(
                    0,
                    f"CRITICAL PHYSICAL GUARD: Previous restage failed QA checks ({', '.join(last_rejected_qa_checks)}) — "
                    "keep silhouettes clean, cuttable, foam-safe, and strictly within palette/peel invariants.",
                )
            for m_item in mut_list:
                if str(m_item.get("tool", "")) == "re_stage_adaptation":
                    rs_note = str((m_item.get("params") or {}).get("notes") or "").strip()
                    if rs_note:
                        rs_defects.insert(0, f"Swarm Director restage directive: {rs_note}")
                        break
            if spirit_c.get("critique"):
                rs_defects.insert(0, f"Spirit Critic ({swarm_res['critic_score']:.1f}/10): {spirit_c['critique']}")
            try:
                new_audit_s = _trigger_upstream_restage(
                    ctx, rs_defects, has_frame=has_frame, restage_idx=restages_used, transport=transport
                )
                actions_taken.append(f"Executed upstream re-stage #{restages_used} -> Perceptual {new_audit_s.get('score')}")
                autonomy_all.append(f"upstream_restage_{restages_used}")
                mp_idxs_post = list(ctx.get("multipiece_layer_indices") or []) if ctx["spec"].allow_multipiece_applique else []
                rs_stack = peel_integrity.advise_stack(
                    ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
                    multipiece_layer_indices=mp_idxs_post,
                    **_peel_palette_kwargs(ctx["spec"], peel_integrity.advise_stack),
                )
                rs_foam = assembly_guide.advise_foam(
                    ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
                    has_frame=has_frame, multipiece_layer_indices=mp_idxs_post, mode=ctx["spec"].mode,
                    **_foam_advisor_kwargs(ctx),
                )
                rs_cut = cricut_exporter.advise_cut(
                    ctx["svg_path"], ctx["colors"], float(ctx["target_w_mm"]), float(ctx["target_h_mm"])
                )
                rs_vis = _combined_visual_score(new_audit_s, default_offline=float(swarm_res["critic_score"]))
                rs_be = _blind_eye_rank_score(new_audit_s, 7.5)
                rs_aes = ((new_audit_s.get("metrics") or {}).get("aesthetic_judge") or {}).get("aesthetic_score")
                new_rank = _candidate_rank(ctx["qa"], ctx["wasm"], rs_foam, rs_stack, rs_vis, new_audit_s)
                rs_failed_qa = _extract_failed_qa_checks(ctx.get("qa"), ctx.get("wasm"))
                rs_qa_diag = quality_gate.format_qa_failure_diagnostics(ctx["qa"]) if rs_failed_qa else ""
                rs_accepted = bool(new_rank >= best_rank)
                rs_reject_reason = None if rs_accepted else (
                    f"qa_failed:{','.join(rs_failed_qa)}" if rs_failed_qa else "lower_candidate_rank"
                )
                swarm_restage_rec = {
                    "restage_idx": restages_used,
                    "qa_score": ctx["qa"].get("score"),
                    "failed_qa_checks": rs_failed_qa,
                    "perceptual_score": new_audit_s.get("score"),
                    "perceptual_overall": new_audit_s.get("overall"),
                    "blind_eye_score": rs_be,
                    "aesthetic_score": rs_aes,
                    "combined_visual_score": rs_vis,
                    "cubic_bezier_ratio": rs_cut.get("cubic_bezier_ratio"),
                    "accepted": rs_accepted,
                    "elapsed_ms": int(round((time.perf_counter() - t_srs) * 1000.0)),
                }
                if rs_reject_reason:
                    swarm_restage_rec["rejection_reason"] = rs_reject_reason
                if rs_qa_diag:
                    swarm_restage_rec["qa_failure_diagnostics"] = rs_qa_diag
                if rs_accepted:
                    best_rank = new_rank
                    best_snap = _snapshot_best_state(ctx)
                    perceptual_audit = new_audit_s
                    stack_adv = rs_stack
                    foam_adv = rs_foam
                    cut_adv = rs_cut
                    last_rejected_qa_checks = []
                else:
                    if rs_failed_qa:
                        last_rejected_qa_checks = list(rs_failed_qa)
                        qa_rejected_restage_notes.append(f"restage_{restages_used}_rejected_qa={','.join(rs_failed_qa)}")
                        actions_taken.append(
                            f"Rejected upstream re-stage #{restages_used} on QA ({ctx['qa'].get('score')}, failed={rs_failed_qa})"
                        )
                    _restore_best_state(ctx, best_snap)
                    perceptual_audit = ctx.get("perceptual_audit") or perceptual_audit
                    cut_adv = cricut_exporter.advise_cut(
                        ctx["svg_path"], ctx["colors"], float(ctx["target_w_mm"]), float(ctx["target_h_mm"])
                    )
            except Exception as exc:
                swarm_restage_rec = {
                    "restage_idx": restages_used,
                    "accepted": False,
                    "rejection_reason": f"exception:{type(exc).__name__}",
                    "error": str(exc)[:240],
                    "elapsed_ms": int(round((time.perf_counter() - t_srs) * 1000.0)),
                }
                _restore_best_state(ctx, best_snap)
                perceptual_audit = ctx.get("perceptual_audit") or perceptual_audit
                cut_adv = cricut_exporter.advise_cut(
                    ctx["svg_path"], ctx["colors"], float(ctx["target_w_mm"]), float(ctx["target_h_mm"])
                )
        elif actions_taken and geom_mut_tools and (
            len(swarm_res["masks"]) >= len(ctx["masks"]) or ("adjust_layer_count" in mut_tools)
        ):
            is_diecut = sp.mode in ("diecut_ornament", "diecut_cake_topper")
            prev_masks_mut = ctx["masks"]
            new_masks_mut = swarm_res["masks"]
            ctx["masks"] = new_masks_mut
            ctx["colors"] = swarm_res["colors"]
            ctx["bondings"] = swarm_res["bondings"]
            ctx["desired_bondings"] = list(swarm_res["bondings"])
            ctx["pen_draw_paths"] = swarm_res["pen_draw_paths"]
            if (
                swarm_res["multipiece_layer_indices"]
                and sp.medium_autonomy
                and not sp.allow_multipiece_applique
                and not is_diecut
            ):
                ctx["spec"] = replace(sp, allow_multipiece_applique=True)
            if ctx["spec"].allow_multipiece_applique:
                ctx["multipiece_layer_indices"] = swarm_res["multipiece_layer_indices"]
            else:
                ctx["multipiece_layer_indices"] = []
                ctx["multipiece_layers"] = []
            if _is_contour_relief_ctx(ctx):
                cur_ssb_mut = ctx.get("sub_stack_bondings")
                if isinstance(cur_ssb_mut, list) and len(cur_ssb_mut) == len(ctx["bondings"]):
                    ssb_mut = list(cur_ssb_mut)
                    for bi_m in range(1, len(ctx["bondings"])):
                        b_up = str(ctx["bondings"][bi_m] or "").strip().upper()
                        if b_up == "FOAM_TAPE":
                            ssb_mut[bi_m] = "FOAM_SPACER"
                        elif ssb_mut[bi_m] == "FOAM_SPACER":
                            ssb_mut[bi_m] = "ADHESIVE_SHEET"
                    ctx["sub_stack_bondings"] = ssb_mut
                cur_lm_mut = _get_layer_metadata(ctx)
                if isinstance(cur_lm_mut, list) and len(cur_lm_mut) == len(ctx["bondings"]):
                    lm_mut = [dict(m) if isinstance(m, dict) else {} for m in cur_lm_mut]
                    for bi_m in range(1, len(ctx["bondings"])):
                        b_up = str(ctx["bondings"][bi_m] or "").strip().upper()
                        if b_up == "FOAM_TAPE":
                            lm_mut[bi_m]["sub_stack_bonding"] = "FOAM_SPACER"
                        elif lm_mut[bi_m].get("sub_stack_bonding") == "FOAM_SPACER":
                            lm_mut[bi_m]["sub_stack_bonding"] = "ADHESIVE_SHEET"
                    _set_layer_metadata(ctx, lm_mut)
            _enforce_desired_frame_bondings(ctx)
            # Invalidate ONLY cached vector path slots whose masks actually changed (or all if layer count changed)
            old_vec_mut = ctx.get("vector_layer_paths_pt")
            if len(new_masks_mut) != len(prev_masks_mut):
                _, _, mapped_mut = _preserve_unmodified_vector_rings_orch(
                    prev_masks_mut, new_masks_mut, None, None, return_mapping=True
                )
                if isinstance(mapped_mut, list) and len(mapped_mut) == len(new_masks_mut):
                    _remap_object_native_state(ctx, mapped_mut)
                    ctx["support_layer_indices"] = _derive_support_layer_indices(ctx, len(new_masks_mut))
                    ctx["amodal_protected_indices"] = _derive_amodal_protected_indices(ctx, len(new_masks_mut))
                    cur_ssb_len = ctx.get("sub_stack_bondings")
                    if isinstance(cur_ssb_len, list):
                        ctx["sub_stack_bondings"] = _remap_layer_seq(cur_ssb_len, mapped_mut, pad_value="FLAT_GLUE")
                ctx["vector_layer_paths_pt"] = None
                ctx["vector_rings_mm"] = None
            elif isinstance(old_vec_mut, list) and len(old_vec_mut) == len(new_masks_mut):
                changed_slots = [
                    i for i in range(len(new_masks_mut))
                    if (
                        new_masks_mut[i].shape != prev_masks_mut[i].shape
                        or bool((new_masks_mut[i] != prev_masks_mut[i]).any())
                    )
                ]
                if changed_slots:
                    _invalidate_vector_slots(ctx, changed_slots)
            elif mut_tools & {"punch_backed_window", "adjust_layer_count", "update_plane_csg_or_silhouette"}:
                ctx["vector_layer_paths_pt"] = None
                ctx["vector_rings_mm"] = None
            _recompile_certify_and_render(ctx)
            use_vlm_mut = bool(has_real_api_key)
            perceptual_audit = _run_perceptual_audit(
                ctx,
                has_frame=has_frame,
                transport=transport if use_vlm_mut else None,
                use_vlm=use_vlm_mut,
            )
            mp_idxs_post = list(ctx.get("multipiece_layer_indices") or []) if ctx["spec"].allow_multipiece_applique else []
            stack_adv = peel_integrity.advise_stack(
                ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
                multipiece_layer_indices=mp_idxs_post,
                **_peel_palette_kwargs(ctx["spec"], peel_integrity.advise_stack),
            )
            foam_adv = assembly_guide.advise_foam(
                ctx["masks"],
                ctx["colors"],
                ctx["bondings"],
                float(ctx["ppm"]),
                has_frame=has_frame,
                multipiece_layer_indices=mp_idxs_post,
                mode=ctx["spec"].mode,
                **_foam_advisor_kwargs(ctx),
            )
            cut_adv = cricut_exporter.advise_cut(
                ctx["svg_path"], ctx["colors"], float(ctx["target_w_mm"]), float(ctx["target_h_mm"])
            )
            scene_adapter.render_contact_sheet(
                ctx["masks"],
                ctx["colors"],
                ctx["bondings"],
                contact_sheet_path,
                layer_names=ctx.get("layer_names"),
                pen_draw_paths=ctx.get("pen_draw_paths"),
                multipiece_indices=ctx.get("multipiece_layer_indices"),
            )
            new_rank = _candidate_rank(ctx["qa"], ctx["wasm"], foam_adv, stack_adv, swarm_res["critic_score"], perceptual_audit)
            if new_rank >= best_rank:
                best_rank = new_rank
                best_snap = _snapshot_best_state(ctx)
            elif best_rank is not None:
                _restore_best_state(ctx, best_snap)
                perceptual_audit = ctx.get("perceptual_audit") or perceptual_audit
                mp_rb = list(ctx.get("multipiece_layer_indices") or []) if ctx["spec"].allow_multipiece_applique else []
                stack_adv = peel_integrity.advise_stack(
                    ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
                    multipiece_layer_indices=mp_rb,
                    **_peel_palette_kwargs(ctx["spec"], peel_integrity.advise_stack),
                )
                foam_adv = assembly_guide.advise_foam(
                    ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
                    has_frame=has_frame, multipiece_layer_indices=mp_rb, mode=ctx["spec"].mode,
                    **_foam_advisor_kwargs(ctx),
                )
                cut_adv = cricut_exporter.advise_cut(
                    ctx["svg_path"], ctx["colors"], float(ctx["target_w_mm"]), float(ctx["target_h_mm"])
                )

        critic_score_r = float(swarm_res.get("critic_score", 0.0))
        round_critic_passed = bool(
            swarm_res.get("critic_passed", False)
            and critic_score_r >= 7.0
            and perceptual_audit.get("overall") == "PASS"
        )
        if not actions_taken:
            consecutive_noop_rounds += 1
        else:
            consecutive_noop_rounds = 0

        round_ms = int(round((time.perf_counter() - t_r) * 1000.0))
        rounds_out.append(
            OrchestrationRoundSummary(
                round_idx=r_idx,
                phase="converged" if (ctx["qa"].get("overall") == "PASS" and round_critic_passed and not actions_taken) else "swarm_refine",
                personas_consulted=list(swarm_res.get("personas_consulted") or []),
                decisions=[str(m.get("tool", "")) for m in (swarm_res.get("mutations") or [])],
                critic_score=critic_score_r,
                critic_passed=round_critic_passed,
                physics_warnings=list(swarm_res.get("physics_warnings") or []),
                actions_taken=actions_taken,
                elapsed_ms=round_ms,
                metadata={
                    "qa_score": ctx["qa"].get("score"),
                    "wasm_pass": bool(ctx["wasm"].get("pass")),
                    "distinct_foam_z_levels": foam_adv.get("distinct_foam_z_levels"),
                    "cubic_bezier_ratio": cut_adv.get("cubic_bezier_ratio"),
                    "used_llm": bool(swarm_res.get("used_llm")),
                    "gemini_capabilities": dict(swarm_res.get("gemini_capabilities") or {}),
                    "pre_swarm_restages": list(pre_swarm_restages) if r_idx == 1 else [],
                    **(
                        {"swarm_restage": swarm_restage_rec}
                        if swarm_restage_rec is not None
                        else {}
                    ),
                    "perceptual_score": perceptual_audit.get("score"),
                },
            )
        )

        if reporter is not None:
            reporter.emit_orchestration_event(
                "orchestrate_round_done",
                f"Round {r_idx}: QA {ctx['qa'].get('score')} | critic {critic_score_r:.1f}",
                round_idx=r_idx,
                metadata={"qa_score": ctx["qa"].get("score"), "actions": actions_taken},
                preview_path=pdir / "preview_25d.png",
            )

        # Early convergence if certified 10/10 + perceptual 4/4 + parallax + peel + critic passed and no pending mutations
        if (
            ctx["qa"].get("overall") == "PASS"
            and bool(ctx["wasm"].get("pass"))
            and perceptual_audit.get("overall") == "PASS"
            and foam_adv.get("parallax_ok")
            and stack_adv.get("peel_ok")
            and round_critic_passed
            and not actions_taken
        ):
            break
        # Stop burning Swarm rounds when 2 consecutive rounds emit zero actions (unless an actionable aesthetic restage slot remains!)
        if consecutive_noop_rounds >= 2 and not (can_restage and restages_used < max_restages and _has_actionable_aesthetic_fix(perceptual_audit)):
            break

    # Final aesthetic-guided restage check: never leave NEEDS_REVIEW with an unused restage slot when an aesthetic fix is actionable
    if (
        can_restage
        and restages_used < max_restages
        and _has_actionable_aesthetic_fix(perceptual_audit)
    ):
        _check_cancelled()
        restages_used += 1
        t_frs = time.perf_counter()
        frs_defects = list(perceptual_audit.get("defects") or [])
        if last_rejected_qa_checks:
            frs_defects.insert(
                0,
                f"CRITICAL PHYSICAL GUARD: Previous restage failed QA checks ({', '.join(last_rejected_qa_checks)}) — "
                "keep silhouettes clean, cuttable, foam-safe, and strictly within palette/peel invariants.",
            )
        try:
            new_audit_f = _trigger_upstream_restage(
                ctx, frs_defects, has_frame=has_frame, restage_idx=restages_used, transport=transport
            )
            autonomy_all.append(f"upstream_restage_{restages_used}")
            frs_mp = list(ctx.get("multipiece_layer_indices") or []) if ctx["spec"].allow_multipiece_applique else []
            frs_stack = peel_integrity.advise_stack(
                ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
                multipiece_layer_indices=frs_mp,
                **_peel_palette_kwargs(ctx["spec"], peel_integrity.advise_stack),
            )
            frs_foam = assembly_guide.advise_foam(
                ctx["masks"], ctx["colors"], ctx["bondings"], float(ctx["ppm"]),
                has_frame=has_frame, multipiece_layer_indices=frs_mp, mode=ctx["spec"].mode,
                **_foam_advisor_kwargs(ctx),
            )
            frs_vis = _combined_visual_score(new_audit_f, default_offline=7.5)
            frs_be = _blind_eye_rank_score(new_audit_f, 7.5)
            frs_aes = ((new_audit_f.get("metrics") or {}).get("aesthetic_judge") or {}).get("aesthetic_score")
            frs_rank = _candidate_rank(ctx["qa"], ctx["wasm"], frs_foam, frs_stack, frs_vis, new_audit_f)
            frs_failed_qa = _extract_failed_qa_checks(ctx.get("qa"), ctx.get("wasm"))
            frs_qa_diag = quality_gate.format_qa_failure_diagnostics(ctx["qa"]) if frs_failed_qa else ""
            frs_accepted = bool(frs_rank >= best_rank)
            frs_entry: Dict[str, Any] = {
                "restage_idx": restages_used,
                "phase": "post_swarm_aesthetic_recovery",
                "qa_score": ctx["qa"].get("score"),
                "failed_qa_checks": frs_failed_qa,
                "perceptual_score": new_audit_f.get("score"),
                "perceptual_overall": new_audit_f.get("overall"),
                "blind_eye_score": frs_be,
                "aesthetic_score": frs_aes,
                "combined_visual_score": frs_vis,
                "accepted": frs_accepted,
                "elapsed_ms": int(round((time.perf_counter() - t_frs) * 1000.0)),
            }
            if not frs_accepted:
                frs_entry["rejection_reason"] = (
                    f"qa_failed:{','.join(frs_failed_qa)}" if frs_failed_qa else "lower_candidate_rank"
                )
            if frs_qa_diag:
                frs_entry["qa_failure_diagnostics"] = frs_qa_diag
            if rounds_out:
                rounds_out[-1].metadata["post_swarm_restage"] = frs_entry
            if frs_accepted:
                best_rank = frs_rank
                best_snap = _snapshot_best_state(ctx)
                perceptual_audit = new_audit_f
                stack_adv = frs_stack
                foam_adv = frs_foam
            else:
                if frs_failed_qa:
                    qa_rejected_restage_notes.append(f"restage_{restages_used}_rejected_qa={','.join(frs_failed_qa)}")
                _restore_best_state(ctx, best_snap)
                perceptual_audit = ctx.get("perceptual_audit") or perceptual_audit
        except Exception:
            _restore_best_state(ctx, best_snap)
            perceptual_audit = ctx.get("perceptual_audit") or perceptual_audit

    # Restore monotonic best certified candidate if final round regressed
    final_rank = _candidate_rank(
        ctx["qa"],
        ctx["wasm"],
        foam_adv,
        stack_adv,
        rounds_out[-1].critic_score if rounds_out else 0.0,
        perceptual_audit,
    )
    if best_rank is not None and final_rank < best_rank:
        _restore_best_state(ctx, best_snap)
        perceptual_audit = ctx.get("perceptual_audit") or perceptual_audit
        scene_adapter.render_contact_sheet(
            ctx["masks"],
            ctx["colors"],
            ctx["bondings"],
            contact_sheet_path,
            layer_names=ctx.get("layer_names"),
            pen_draw_paths=ctx.get("pen_draw_paths"),
            multipiece_indices=ctx.get("multipiece_layer_indices"),
        )

    # Final post-swarm / post-rollback integrity guard: never ship polyline-degraded SVGs or FLAT_GLUE outer frames
    if (
        ctx.get("masks")
        and getattr(ctx["spec"], "personal_inlay_motif", "none") != "none"
        and not ctx.get("_personal_inlay_applied")
    ):
        pre_inlay_f = _snapshot_best_state(ctx)
        pre_inlay_fk = (
            1 if (ctx["qa"].get("overall") == "PASS" and bool(ctx["wasm"].get("pass"))) else 0,
            _qa_passed_count(ctx["qa"]),
        )
        try:
            inlay_tele_f = apply_personal_inlay_to_ctx_masks(
                ctx,
                frame_span=_frame_layer_span(ctx),
                text_layer_idx=_resolve_ctx_text_layer_idx(ctx),
            )
            if inlay_tele_f and inlay_tele_f.get("applied"):
                _recompile_certify_and_render(ctx)
                post_inlay_fk = (
                    1 if (ctx["qa"].get("overall") == "PASS" and bool(ctx["wasm"].get("pass"))) else 0,
                    _qa_passed_count(ctx["qa"]),
                )
                if post_inlay_fk >= pre_inlay_fk:
                    ctx["_personal_inlay_applied"] = True
                else:
                    _restore_best_state(ctx, pre_inlay_f)
        except Exception:
            _restore_best_state(ctx, pre_inlay_f)

    ship_svg_p = Path(ctx["svg_path"]) if ctx.get("svg_path") else (pdir / "cricut_joy_xtra.svg")
    needs_final_upgrade = bool(
        ctx.get("masks")
        and (
            _has_frame_foam_defect(ctx)
            or not _has_populated_vector_paths(ctx)
            or bool(
                quality_gate.inspect_svg_cubic_degradation(
                    ship_svg_p, min_line_segs=60, min_ratio=_CUBIC_DEGRADATION_MIN_RATIO
                )
            )
        )
    )
    if needs_final_upgrade:
        pre_final_snap = _snapshot_best_state(ctx)
        pre_key = (
            1 if (ctx["qa"].get("overall") == "PASS" and bool(ctx["wasm"].get("pass"))) else 0,
            _qa_passed_count(ctx["qa"]),
        )
        try:
            _recompile_certify_and_render(ctx)
            post_key = (
                1 if (ctx["qa"].get("overall") == "PASS" and bool(ctx["wasm"].get("pass"))) else 0,
                _qa_passed_count(ctx["qa"]),
            )
            if post_key < pre_key:
                _restore_best_state(ctx, pre_final_snap)
        except Exception:
            _restore_best_state(ctx, pre_final_snap)

    # Ensure final perceptual_audit and depth_map_viz.png correspond to the exact shipped candidate (never stale offline_skipped when online!)
    cur_pa = ctx.get("perceptual_audit")
    cur_metrics = (cur_pa.get("metrics") or {}) if isinstance(cur_pa, dict) else {}
    cur_be = cur_metrics.get("blind_eye") or {}
    cur_be_mode = cur_be.get("mode")
    cur_aes = cur_metrics.get("aesthetic_judge") or {}
    cur_aes_mode = cur_aes.get("mode")
    if (
        not isinstance(cur_pa, dict)
        or not (pdir / "depth_map_viz.png").is_file()
        or (
            has_real_api_key
            and (
                cur_be_mode in ("offline_skipped", "vlm_unavailable")
                or bool(cur_be.get("stale_after_mutation"))
                or cur_aes_mode in (None, "", "offline_skipped", "vlm_unavailable")
                or bool(cur_aes.get("stale_after_mutation"))
            )
        )
    ):
        perceptual_audit = _run_perceptual_audit(
            ctx, has_frame=has_frame, transport=transport, use_vlm=bool(has_real_api_key)
        )
        post_vlm_rank = _candidate_rank(
            ctx["qa"],
            ctx["wasm"],
            foam_adv,
            stack_adv,
            rounds_out[-1].critic_score if rounds_out else 0.0,
            perceptual_audit,
        )
        if best_rank is not None and post_vlm_rank < best_rank:
            _restore_best_state(ctx, best_snap)
            perceptual_audit = ctx.get("perceptual_audit") or perceptual_audit
            scene_adapter.render_contact_sheet(
                ctx["masks"],
                ctx["colors"],
                ctx["bondings"],
                contact_sheet_path,
                layer_names=ctx.get("layer_names"),
                pen_draw_paths=ctx.get("pen_draw_paths"),
                multipiece_indices=ctx.get("multipiece_layer_indices"),
            )
    else:
        perceptual_audit = cur_pa

    # ALWAYS merge perceptual + aesthetic severe defects into ctx["qa"] before final status & packaging!
    prev_qa_overall = str(ctx["qa"].get("overall") or "")
    quality_gate.merge_perceptual_severe_defects(ctx["qa"], perceptual_audit)
    final_severe_defects = list(ctx["qa"].get("severe_defects") or [])
    ctx["severe_defects"] = final_severe_defects

    if final_severe_defects and prev_qa_overall == "PASS":
        try:
            mats_pkg = int(ctx["wasm"].get("mats", len(ctx["masks"])))
            pins_mm_pkg = ctx.get("pin_centers_mm") or ctx.get("pin_centers") or None
            pkg_kw3 = _filter_kwargs(
                cricut_exporter.package_zip,
                {
                    "palette_finishes": getattr(sp, "palette_finishes", None),
                    "palette_locked": bool(getattr(sp, "palette_locked", False)),
                },
            )
            cricut_exporter.package_zip(
                pdir,
                ctx["project_id"],
                ctx["spec"].to_dict(),
                len(ctx["masks"]),
                mats_pkg,
                int(ctx["wasm"].get("pen", 0)),
                float(ctx["bom"]["total_est_min"]),
                float(ctx["bom"]["total_material_cost_usd"]),
                str(ctx["qa"]["score"]),
                str(ctx["qa"]["overall"]),
                ctx["swatch_rows"],
                placements=ctx["placements"],
                has_pinholes=bool(pins_mm_pkg),
                text_style=ctx.get("text_style"),
                **pkg_kw3,
            )
        except Exception:
            pass

    last_round = rounds_out[-1] if rounds_out else None
    final_status = _resolve_final_status(
        ctx["qa"],
        ctx["wasm"],
        perceptual_audit,
        last_critic_passed=(last_round.critic_passed if last_round is not None else None),
        has_llm=has_llm,
    )
    if final_severe_defects:
        final_status = "FAIL"
        ctx["qa"]["overall"] = "FAIL"
        ctx["ready_to_cut"] = False
    else:
        ctx["ready_to_cut"] = bool(ctx["qa"].get("overall") == "PASS" and bool(ctx["wasm"].get("pass")))

    last_critic_score = float(last_round.critic_score if last_round else 0.0)
    pa_metrics = (perceptual_audit.get("metrics") or {}) if isinstance(perceptual_audit, dict) else {}
    aes_m = pa_metrics.get("aesthetic_judge") or {}
    be_m = pa_metrics.get("blind_eye") or {}
    has_live_judges = bool(
        aes_m.get("mode") == "live_aesthetic_judge"
        or be_m.get("mode") == "live_zero_prior"
    )
    combined_vis = _combined_visual_score(perceptual_audit)
    if has_live_judges:
        final_score = round(
            max(combined_vis, last_critic_score) if final_status == "PASS" else combined_vis,
            2,
        )
    else:
        final_score = last_critic_score

    trace = OrchestrationTrace(
        project_id=str(ctx["project_id"]),
        swarm_personas=int(ctx["spec"].swarm_personas),
        medium_autonomy=bool(ctx["spec"].medium_autonomy),
        max_rounds=eff_rounds,
        rounds=rounds_out,
        final_status=final_status,
        final_score=final_score,
        autonomy_applied=list(dict.fromkeys(autonomy_all)),
        notes=[
            f"qa={ctx['qa'].get('score')}",
            f"wasm={bool(ctx['wasm'].get('pass'))}",
            f"perceptual={perceptual_audit.get('score')} ({perceptual_audit.get('overall')})",
            f"aesthetic={aes_m.get('aesthetic_score')}",
            f"combined_visual={combined_vis}",
            f"severe_defects={len(final_severe_defects)}",
            f"restages={restages_used}",
            *qa_rejected_restage_notes,
        ],
        perceptual_audit=perceptual_audit,
    )
    ctx["orchestration_trace"] = trace.to_dict()
    ctx["qa"]["perceptual_audit"] = perceptual_audit
    if final_severe_defects and not raise_on_severe:
        return ctx
    quality_gate.assert_certified_or_raise(ctx["qa"])
    return ctx
