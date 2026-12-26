"""Atomic project persistence, lock-free manifest/artifact reads, and per-project write locking."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import math
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
from PIL import Image

from contracts import (
    ALLOWED_ARTIFACT_FILES,
    BundleResult,
    CraftSpec,
    PERSISTED_PROJECT_FILES,
    PROJECT_ID_RE,
    ProjectNotFoundError,
    normalize_object_assemblies,
    read_svg_compiled_dims_mm,
)
from engine.maker_suite import materialize_project_maker_suite

# Refcounted per-(projects_dir, project_id) thread locks (zero cross-dir collision or TOCTOU race)
_PROJECT_LOCKS: Dict[Tuple[str, str], List[Any]] = {}
_LOCKS_GUARD = threading.Lock()
_GEN_STAGE_RE = re.compile(r"^\._gen_stage_(\d+)_")


def _pid_alive(pid: int) -> bool:
    """Return True if a POSIX process with the given PID currently exists."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _resolve_confined_locks_dir(projects_dir: Path, create: bool = False) -> Optional[Path]:
    """Resolve <projects_dir>/.locks strictly confined inside projects_dir, rejecting symlinks with ValueError."""
    base = Path(projects_dir).resolve()
    raw_locks = base / ".locks"
    if raw_locks.is_symlink():
        raise ValueError("Refusing symlinked .locks directory.")
    if create:
        raw_locks.mkdir(parents=True, exist_ok=True)
    elif not raw_locks.is_dir():
        return None
    if raw_locks.is_symlink():
        raise ValueError("Refusing symlinked .locks directory.")
    locks_dir = raw_locks.resolve()
    if locks_dir.parent != base or not locks_dir.is_relative_to(base):
        raise ValueError("Refusing escaping .locks directory.")
    return locks_dir


@contextmanager
def get_project_lock(project_id: str, projects_dir: Optional[Path] = None, blocking: bool = True) -> Iterator[bool]:
    """Acquire a validated, TOCTOU-free refcounted in-process + optional inode-verified cross-process flock."""
    if not isinstance(project_id, str) or not PROJECT_ID_RE.fullmatch(project_id):
        raise ProjectNotFoundError("Project not found")
    lock_key = (str(Path(projects_dir).resolve()) if projects_dir is not None else "", project_id)
    with _LOCKS_GUARD:
        entry = _PROJECT_LOCKS.get(lock_key)
        if entry is None:
            entry = [threading.Lock(), 0]
            _PROJECT_LOCKS[lock_key] = entry
        entry[1] += 1
        lock: threading.Lock = entry[0]

    acquired_thread = False
    flock_fd = None
    try:
        acquired_thread = lock.acquire(blocking=blocking)
        if not acquired_thread:
            yield False
            return
        if projects_dir is not None:
            locks_dir = _resolve_confined_locks_dir(Path(projects_dir), create=True)
            assert locks_dir is not None
            raw_lock = locks_dir / f"{project_id}.lock"
            if raw_lock.is_symlink():
                raise ValueError("Refusing symlinked lockfile.")
            lock_file = raw_lock.resolve()
            if lock_file.parent != locks_dir or not lock_file.is_relative_to(locks_dir):
                raise ValueError("Refusing escaping lockfile.")
            flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
            # Standard POSIX flock+unlink inode re-verification loop prevents racing with concurrent unlinks
            while True:
                if raw_lock.is_symlink():
                    raise ValueError("Refusing symlinked lockfile.")
                fd = open(lock_file, "a+", encoding="utf-8")
                try:
                    fcntl.flock(fd.fileno(), flags)
                except BlockingIOError:
                    fd.close()
                    yield False
                    return
                except Exception:
                    fd.close()
                    raise
                try:
                    st_fd = os.fstat(fd.fileno())
                    st_path = os.lstat(lock_file)
                    if st_fd.st_ino == st_path.st_ino and st_fd.st_dev == st_path.st_dev:
                        flock_fd = fd
                        break
                except FileNotFoundError:
                    pass
                try:
                    fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
                finally:
                    fd.close()
        yield True
    finally:
        if flock_fd is not None:
            try:
                fcntl.flock(flock_fd.fileno(), fcntl.LOCK_UN)
            finally:
                flock_fd.close()
        if acquired_thread:
            lock.release()
        with _LOCKS_GUARD:
            cur = _PROJECT_LOCKS.get(lock_key)
            if cur is entry:
                cur[1] -= 1
                if cur[1] <= 0:
                    _PROJECT_LOCKS.pop(lock_key, None)


def remove_project_lock(project_id: str, projects_dir: Path) -> None:
    """Safely remove an orphaned confined per-project lockfile when its project directory does not exist."""
    if not isinstance(project_id, str) or not PROJECT_ID_RE.fullmatch(project_id):
        return
    base = Path(projects_dir).resolve()
    if (base / project_id).exists():
        return
    locks_dir = _resolve_confined_locks_dir(base, create=False)
    if locks_dir is None:
        return
    raw_lock = locks_dir / f"{project_id}.lock"
    if raw_lock.is_symlink():
        raise ValueError("Refusing symlinked lockfile.")
    if not raw_lock.is_file():
        return
    lock_file = raw_lock.resolve()
    if lock_file.parent != locks_dir or not lock_file.is_relative_to(locks_dir):
        raise ValueError("Refusing escaping lockfile.")
    try:
        with open(lock_file, "a+", encoding="utf-8") as fd:
            fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                st_fd = os.fstat(fd.fileno())
                st_path = os.lstat(lock_file)
                if st_fd.st_ino == st_path.st_ino and not (base / project_id).exists():
                    lock_file.unlink(missing_ok=True)
            finally:
                fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
    except (BlockingIOError, OSError):
        pass


def json_safe(obj: Any) -> Any:
    """Convert NumPy scalars/arrays recursively into strict RFC-8259 JSON-serializable Python types."""
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def artifact_filenames(
    has_adapted: bool = False,
    has_adaptation_plan: bool = False,
    has_orchestration_trace: bool = False,
    has_layer_contact_sheet: bool = False,
    has_depth_map_viz: bool = False,
    has_perceptual_audit: bool = False,
    has_region_annotations: bool = False,
    has_region_callout: bool = False,
) -> Dict[str, str]:
    """Return transport-agnostic basenames for all downloadable project artifacts."""
    out = {
        "preview_25d": "preview_25d.png",
        "blueprint_png": "assembly_blueprint.png",
        "explorer_html": "3d_explorer.html",
        "cricut_svg": "cricut_joy_xtra.svg",
        "bundle_zip": "bundle.zip",
        "source_img": "source.png",
    }
    if has_adapted:
        out["adapted_img"] = "adapted.png"
    if has_adaptation_plan:
        out["adaptation_plan"] = "adaptation_plan.json"
    if has_orchestration_trace:
        out["orchestration_trace"] = "orchestration_trace.json"
    if has_layer_contact_sheet:
        out["layer_contact_sheet"] = "layer_contact_sheet.png"
    if has_depth_map_viz:
        out["depth_map_viz"] = "depth_map_viz.png"
    if has_perceptual_audit:
        out["perceptual_audit"] = "perceptual_audit.json"
    if has_region_annotations:
        out["region_annotations"] = "region_annotations.json"
    if has_region_callout:
        out["region_callout"] = "region_callout.png"
    return out


def load_confined_image_rgb(project_dir: Path, filename: str) -> Optional[np.ndarray]:
    """Load an optional confined PNG/JPEG inside project_dir as uint8 RGB, returning None if absent."""
    pdir = Path(project_dir).resolve()
    raw = pdir / filename
    if not raw.exists() and not raw.is_symlink():
        return None
    fpath = _resolve_confined_file(pdir, filename)
    with Image.open(fpath, formats=("PNG", "JPEG", "WEBP")) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def load_confined_adaptation_plan(project_dir: Path) -> Optional[Dict[str, Any]]:
    """Load confined adaptation_plan.json if present inside project_dir, returning None if absent."""
    pdir = Path(project_dir).resolve()
    raw = pdir / "adaptation_plan.json"
    if not raw.exists() and not raw.is_symlink():
        return None
    fpath = _resolve_confined_file(pdir, "adaptation_plan.json")
    data = json.loads(fpath.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


def _compact_text_boxes(text_boxes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Strip heavy per-pixel fg_mask arrays so state_meta.json stays compact."""
    out: List[Dict[str, Any]] = []
    for tb in text_boxes or []:
        if not isinstance(tb, dict):
            continue
        out.append({k: v for k, v in tb.items() if k != "fg_mask"})
    return out


def _normalize_true_aperture_bboxes_px(raw: Any) -> Optional[List[Any]]:
    """Normalize true-aperture pixel bboxes (4-tuples or dicts with bbox_px and coord_order) using pure stdlib."""
    if raw is None or not isinstance(raw, (list, tuple)):
        return None
    out: List[Any] = []
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) == 4:
            try:
                c0, c1, c2, c3 = (int(round(float(v))) for v in item)
            except (TypeError, ValueError):
                continue
            if c2 > c0 and c3 > c1:
                out.append((c0, c1, c2, c3))
        elif isinstance(item, dict):
            bb = item.get("bbox_px") if item.get("bbox_px") is not None else item.get("bbox")
            if not isinstance(bb, (list, tuple)) or len(bb) != 4:
                continue
            try:
                c0, c1, c2, c3 = (int(round(float(v))) for v in bb)
            except (TypeError, ValueError):
                continue
            if c2 > c0 and c3 > c1:
                ic = dict(item)
                raw_order = str(ic.get("coord_order") or "yxyx").strip().lower()
                ic["coord_order"] = "xyxy" if raw_order == "xyxy" else "yxyx"
                ic["bbox_px"] = (c0, c1, c2, c3)
                out.append(ic)
    return out


def _resolve_confined_file(pdir: Path, filename: str) -> Path:
    """Resolve a project file strictly inside pdir without following symlinks outside pdir."""
    base_dir = Path(pdir).resolve()
    raw = base_dir / filename
    if raw.is_symlink():
        raise ProjectNotFoundError("Project file not found")
    resolved = raw.resolve()
    if not resolved.is_relative_to(base_dir) or not resolved.is_file():
        raise ProjectNotFoundError("Project file not found")
    return resolved


def _has_exact_dir_entry(parent: Path, name: str) -> bool:
    """Enforce exact case-sensitive directory entry matching even on case-insensitive APFS volumes."""
    try:
        return name in os.listdir(parent)
    except OSError:
        return False


def validate_project_dir(projects_dir: Path, project_id: str) -> Path:
    """Validate project_id format, exact directory-entry casing, and non-symlink manifest confinement."""
    if not project_id or not PROJECT_ID_RE.fullmatch(project_id):
        raise ProjectNotFoundError("Project not found")
    base = Path(projects_dir).resolve()
    if not _has_exact_dir_entry(base, project_id):
        raise ProjectNotFoundError("Project not found")
    raw_dir = base / project_id
    if raw_dir.is_symlink():
        raise ProjectNotFoundError("Project not found")
    pdir = raw_dir.resolve()
    if pdir == base or not pdir.is_relative_to(base) or not pdir.is_dir():
        raise ProjectNotFoundError("Project not found")
    _resolve_confined_file(pdir, "manifest.json")
    return pdir


def _normalize_manifest_readiness(row: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure severe_defects and ready_to_cut are always present and consistent on read manifests."""
    raw_sd = row.get("severe_defects")
    if not isinstance(raw_sd, list):
        pa = row.get("perceptual_audit")
        raw_sd = list(pa.get("severe_defects") or []) if isinstance(pa, dict) else []
    norm_sd = [
        d.to_dict() if hasattr(d, "to_dict") else dict(d)
        for d in raw_sd
        if hasattr(d, "to_dict") or isinstance(d, dict)
    ]
    row["severe_defects"] = norm_sd
    if norm_sd:
        row["qa_overall"] = "FAIL"
        row["ready_to_cut"] = False
    else:
        qa_pass = str(row.get("qa_overall") or "") == "PASS"
        wasm_pass = bool(row.get("wasm_pass", False))
        if "ready_to_cut" in row:
            row["ready_to_cut"] = bool(row["ready_to_cut"]) and qa_pass and wasm_pass
        else:
            row["ready_to_cut"] = bool(qa_pass and wasm_pass)
    return row


def load_manifest(projects_dir: Path, project_id: str) -> Dict[str, Any]:
    """Read an atomically replaced confined manifest.json lock-free with strict project_id validation."""
    pdir = validate_project_dir(projects_dir, project_id)
    mpath = _resolve_confined_file(pdir, "manifest.json")
    data = json.loads(mpath.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("project_id") != project_id
        or not isinstance(data.get("files", {}), dict)
    ):
        raise RuntimeError("Project manifest has invalid structure.")
    return _normalize_manifest_readiness(data)


def load_bundle(projects_dir: Path, project_id: str) -> BundleResult:
    """Load a persisted manifest.json directly into a typed BundleResult with severe_defects & ready_to_cut."""
    return BundleResult.from_dict(load_manifest(projects_dir, project_id))


def list_projects(projects_dir: Path) -> List[Dict[str, Any]]:
    """List valid confined project manifests lock-free (zero head-of-line blocking or lockfile creation)."""
    base = Path(projects_dir).resolve()
    if not base.is_dir():
        return []
    items: List[tuple[float, Dict[str, Any]]] = []
    for child in base.iterdir():
        if child.name.startswith(".") or child.is_symlink() or not child.is_dir() or not PROJECT_ID_RE.fullmatch(child.name):
            continue
        pdir = child.resolve()
        if pdir == base or not pdir.is_relative_to(base):
            continue
        try:
            mpath = _resolve_confined_file(pdir, "manifest.json")
            row = json.loads(mpath.read_text(encoding="utf-8"))
            if (
                isinstance(row, dict)
                and row.get("project_id") == child.name
                and isinstance(row.get("files", {}), dict)
            ):
                items.append((mpath.stat().st_mtime, _normalize_manifest_readiness(row)))
        except (OSError, ValueError, ProjectNotFoundError):
            continue
    items.sort(key=lambda x: x[0], reverse=True)
    return [it[1] for it in items]


def resolve_project_artifact(projects_dir: Path, project_id: str, filename: str) -> Path:
    """Resolve an allowlisted downloadable artifact path lock-free via atomic POSIX confinement."""
    if filename not in ALLOWED_ARTIFACT_FILES or "/" in filename or "\\" in filename or ".." in filename:
        raise ProjectNotFoundError("Artifact not found")
    pdir = validate_project_dir(projects_dir, project_id)
    return _resolve_confined_file(pdir, filename)


def cleanup_project_stages(project_dir: Path) -> int:
    """Remove any orphaned confined _edit_stage* directories inside a single locked project directory."""
    pdir = Path(project_dir).resolve()
    if not pdir.is_dir():
        return 0
    removed = 0
    for stage in pdir.glob("_edit_stage*"):
        if stage.is_symlink() or not stage.is_dir():
            continue
        if not stage.resolve().is_relative_to(pdir):
            continue
        shutil.rmtree(stage, ignore_errors=True)
        removed += 1
    return removed


def cleanup_stale_stages(projects_dir: Path, max_stage_age_sec: float = 3600.0) -> int:
    """Remove orphaned _edit_stage*/dead-PID ._gen_stage_* dirs and orphaned .locks/*.lock files safely."""
    base = Path(projects_dir).resolve()
    if not base.is_dir():
        return 0
    removed = 0
    now = time.time()
    for child in base.iterdir():
        if child.name.startswith("._gen_stage_") and not child.is_symlink() and child.is_dir():
            cdir = child.resolve()
            if cdir.parent == base and cdir.is_relative_to(base):
                m_pid = _GEN_STAGE_RE.match(child.name)
                try:
                    age = now - cdir.stat().st_mtime
                except OSError:
                    continue
                owner_alive = bool(m_pid and _pid_alive(int(m_pid.group(1))))
                # Never destroy an in-flight generation owned by a live process unless stale past max_stage_age_sec
                if (not owner_alive) or age >= max_stage_age_sec:
                    shutil.rmtree(cdir, ignore_errors=True)
                    removed += 1
            continue
        if child.name.startswith(".") or child.is_symlink() or not child.is_dir() or not PROJECT_ID_RE.fullmatch(child.name):
            continue
        cdir = child.resolve()
        if cdir == base or not cdir.is_relative_to(base):
            continue
        with get_project_lock(child.name, projects_dir=base, blocking=False) as acquired:
            if not acquired:
                continue
            removed += cleanup_project_stages(cdir)
    try:
        locks_resolved = _resolve_confined_locks_dir(base, create=False)
    except (ProjectNotFoundError, ValueError):
        locks_resolved = None
    if locks_resolved is not None:
        for lf in locks_resolved.iterdir():
            if lf.is_symlink() or not lf.is_file() or not lf.name.endswith(".lock"):
                continue
            pid = lf.name[:-5]
            if not PROJECT_ID_RE.fullmatch(pid) or not (base / pid).is_dir():
                try:
                    with open(lf, "a+", encoding="utf-8") as fd:
                        fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        try:
                            st_fd = os.fstat(fd.fileno())
                            st_path = os.lstat(lf)
                            if st_fd.st_ino == st_path.st_ino and (not PROJECT_ID_RE.fullmatch(pid) or not (base / pid).is_dir()):
                                lf.unlink(missing_ok=True)
                                removed += 1
                        finally:
                            fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
                except (BlockingIOError, OSError):
                    continue
    return removed


def load_editable_state(project_dir: Path) -> Dict[str, Any]:
    """Load persisted confined editable masks and metadata cleanly, enforcing strict project_id binding."""
    pdir = Path(project_dir).resolve()
    meta_path = _resolve_confined_file(pdir, "state_meta.json")
    npz_path = _resolve_confined_file(pdir, "state_masks.npz")
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise RuntimeError("Editable project metadata is corrupt.")
        pid = payload.get("project_id")
        if not isinstance(pid, str) or not PROJECT_ID_RE.fullmatch(pid) or pid != pdir.name:
            raise RuntimeError("Editable project metadata project_id does not match directory.")
        n_masks = int(payload["n_interior_masks"])
        with np.load(npz_path) as npz:
            interior_masks = [npz[f"m{i}"] > 0 for i in range(n_masks)]
        spec = CraftSpec.from_dict(payload["spec"])
        ppm_val = float(payload["ppm"])
        return {
            "project_id": pid,
            "version": int(payload.get("version", 1)),
            "spec": spec,
            "edit_history": list(payload.get("edit_history", [])),
            "interior_masks": interior_masks,
            "interior_colors": list(payload["interior_colors"]),
            "interior_bondings": (
                list(payload["interior_bondings"])
                if isinstance(payload.get("interior_bondings"), list)
                else []
            ),
            "interior_pens": list(payload.get("interior_pens", [])),
            "interior_multipiece_layers": list(payload.get("interior_multipiece_layers", [])),
            "interior_sub_stack_bondings": (
                list(payload["interior_sub_stack_bondings"])
                if isinstance(payload.get("interior_sub_stack_bondings"), list)
                else None
            ),
            "interior_layer_meta": (
                list(payload["interior_layer_meta"])
                if isinstance(payload.get("interior_layer_meta"), list)
                else (
                    list(payload["interior_layer_metadata"])
                    if isinstance(payload.get("interior_layer_metadata"), list)
                    else None
                )
            ),
            "interior_vector_rings_mm": (
                list(payload["interior_vector_rings_mm"])
                if isinstance(payload.get("interior_vector_rings_mm"), list)
                else None
            ),
            "interior_object_assemblies": (
                normalize_object_assemblies(payload["interior_object_assemblies"])
                if isinstance(payload.get("interior_object_assemblies"), list)
                else None
            ),
            "interior_true_aperture_bboxes_px": _normalize_true_aperture_bboxes_px(
                payload.get("interior_true_aperture_bboxes_px")
            ),
            "text_boxes": list(payload.get("text_boxes", [])),
            "pad_px": int(payload.get("pad_px", 25)),
            "ppm": ppm_val,
            "interior_ppm": float(payload.get("interior_ppm", ppm_val)),
            "target_w_mm": float(payload["target_w_mm"]),
            "target_h_mm": float(payload["target_h_mm"]),
            "hero_shift_dx_px": int(payload.get("hero_shift_dx_px", 0)),
            "hero_shift_dy_px": int(payload.get("hero_shift_dy_px", 0)),
        }
    except ProjectNotFoundError:
        raise
    except Exception as exc:
        raise RuntimeError("Editable project state is corrupt or unreadable.") from exc


def commit_staged_files(
    stage_dir: Path,
    project_dir: Path,
    *,
    remove_files: Tuple[str, ...] = (),
) -> None:
    """Atomically promote staged project artifacts into the live project directory and prune invalidated files."""
    pdir = Path(project_dir).resolve()
    for fname in PERSISTED_PROJECT_FILES:
        src = Path(stage_dir) / fname
        if src.is_file():
            src.replace(pdir / fname)
    for fname in remove_files:
        if fname not in ALLOWED_ARTIFACT_FILES or "/" in fname or "\\" in fname or ".." in fname:
            continue
        target = pdir / fname
        if target.is_symlink() or not target.is_file():
            continue
        resolved = target.resolve()
        if resolved.parent == pdir and resolved.is_relative_to(pdir):
            resolved.unlink(missing_ok=True)


def persist_project(
    project_dir: Path,
    project_id: str,
    version: int,
    spec: CraftSpec,
    edit_history: List[str],
    ctx: Dict[str, Any],
    *,
    existing_project_dir: Optional[Path] = None,
) -> BundleResult:
    """Persist masks, compact metadata, adapted artifacts, and transport-free manifest.json atomically."""
    mfg = ctx.get("mfg") or {}
    comp_w = mfg.get("compiled_w_mm")
    comp_h = mfg.get("compiled_h_mm")
    if comp_w is None or comp_h is None:
        svg_dims = read_svg_compiled_dims_mm(project_dir / "cricut_joy_xtra.svg")
        if svg_dims is not None:
            comp_w, comp_h = svg_dims
        else:
            comp_w = round(float(ctx.get("target_w_mm", spec.w_mm)), 4)
            comp_h = round(float(ctx.get("target_h_mm", spec.h_mm)), 4)
    else:
        comp_w = round(float(comp_w), 4)
        comp_h = round(float(comp_h), 4)

    write_adapted = bool(ctx.get("write_adapted", True))
    clear_adapted = bool(ctx.get("clear_adapted", False))
    adapted_rgb = ctx.get("adapted_rgb")
    if write_adapted and not clear_adapted and isinstance(adapted_rgb, np.ndarray) and adapted_rgb.ndim == 3 and adapted_rgb.shape[2] >= 3:
        adapted_tmp = project_dir / "adapted.tmp.png"
        Image.fromarray(np.asarray(adapted_rgb[:, :, :3], dtype=np.uint8)).save(adapted_tmp, format="PNG")
        adapted_tmp.replace(project_dir / "adapted.png")

    adaptation_plan = ctx.get("adaptation_plan")
    if write_adapted and not clear_adapted and isinstance(adaptation_plan, dict):
        plan_tmp = project_dir / "adaptation_plan.tmp.json"
        plan_tmp.write_text(json.dumps(json_safe(adaptation_plan), indent=2), encoding="utf-8")
        plan_tmp.replace(project_dir / "adaptation_plan.json")

    if clear_adapted:
        has_adapted = False
        has_plan = False
        plan_for_manifest = None
    else:
        has_adapted = (project_dir / "adapted.png").is_file() or bool(
            existing_project_dir is not None and (Path(existing_project_dir) / "adapted.png").is_file()
        )
        has_plan = (project_dir / "adaptation_plan.json").is_file() or bool(
            existing_project_dir is not None and (Path(existing_project_dir) / "adaptation_plan.json").is_file()
        )
        plan_for_manifest = adaptation_plan if isinstance(adaptation_plan, dict) else None
        if plan_for_manifest is None and existing_project_dir is not None and has_plan:
            try:
                plan_for_manifest = load_confined_adaptation_plan(Path(existing_project_dir))
            except Exception:
                plan_for_manifest = None

    mp_layers = json_safe(ctx.get("multipiece_layers") or []) if spec.allow_multipiece_applique else []

    orch_trace = ctx.get("orchestration_trace")
    if isinstance(orch_trace, dict):
        trace_tmp = project_dir / "orchestration_trace.tmp.json"
        trace_tmp.write_text(json.dumps(json_safe(orch_trace), indent=2), encoding="utf-8")
        trace_tmp.replace(project_dir / "orchestration_trace.json")

    perc_audit = ctx.get("perceptual_audit")
    if isinstance(perc_audit, dict):
        pa_tmp = project_dir / "perceptual_audit.tmp.json"
        pa_tmp.write_text(json.dumps(json_safe(perc_audit), indent=2), encoding="utf-8")
        pa_tmp.replace(project_dir / "perceptual_audit.json")

    has_trace = (project_dir / "orchestration_trace.json").is_file() or bool(
        existing_project_dir is not None and (Path(existing_project_dir) / "orchestration_trace.json").is_file()
    )
    has_sheet = (project_dir / "layer_contact_sheet.png").is_file() or bool(
        existing_project_dir is not None and (Path(existing_project_dir) / "layer_contact_sheet.png").is_file()
    )
    has_depth_viz = (project_dir / "depth_map_viz.png").is_file() or bool(
        existing_project_dir is not None and (Path(existing_project_dir) / "depth_map_viz.png").is_file()
    )
    has_perc_audit = (project_dir / "perceptual_audit.json").is_file() or bool(
        existing_project_dir is not None and (Path(existing_project_dir) / "perceptual_audit.json").is_file()
    )
    has_region_ann = (project_dir / "region_annotations.json").is_file() or bool(
        existing_project_dir is not None and (Path(existing_project_dir) / "region_annotations.json").is_file()
    )
    has_region_co = (project_dir / "region_callout.png").is_file() or bool(
        existing_project_dir is not None and (Path(existing_project_dir) / "region_callout.png").is_file()
    )
    persisted_regions: List[Dict[str, Any]] = []
    if isinstance(ctx.get("region_annotations"), list):
        persisted_regions = [dict(r) for r in ctx["region_annotations"] if isinstance(r, dict)]
    elif has_region_ann:
        for cand_dir in (project_dir, Path(existing_project_dir) if existing_project_dir is not None else None):
            if cand_dir is None:
                continue
            try:
                ann_file = _resolve_confined_file(cand_dir, "region_annotations.json")
                ann_obj = json.loads(ann_file.read_text(encoding="utf-8"))
                raw_pins = ann_obj.get("region_annotations") if isinstance(ann_obj, dict) else ann_obj
                if isinstance(raw_pins, list):
                    persisted_regions = [dict(r) for r in raw_pins if isinstance(r, dict)]
                    break
            except Exception:
                continue

    qa_dict = ctx.get("qa") or {}
    wasm_dict = ctx.get("wasm") or {}
    raw_severe = list(qa_dict.get("severe_defects") or [])
    if not raw_severe and isinstance(ctx.get("severe_defects"), list):
        raw_severe = list(ctx["severe_defects"])
    if not raw_severe and isinstance(perc_audit, dict) and perc_audit.get("severe_defects"):
        raw_severe = list(perc_audit["severe_defects"])
    severe_defects_out = json_safe([
        d.to_dict() if hasattr(d, "to_dict") else dict(d)
        for d in raw_severe
        if hasattr(d, "to_dict") or isinstance(d, dict)
    ])
    qa_overall_eff = "FAIL" if severe_defects_out else str(qa_dict.get("overall", "FAIL"))
    wasm_pass_eff = bool(wasm_dict.get("pass", False))
    ready_to_cut_eff = bool(
        qa_overall_eff == "PASS"
        and wasm_pass_eff
        and len(severe_defects_out) == 0
        and ctx.get("ready_to_cut", True) is not False
    )

    base_files = artifact_filenames(
        has_adapted=has_adapted,
        has_adaptation_plan=has_plan,
        has_orchestration_trace=has_trace,
        has_layer_contact_sheet=has_sheet,
        has_depth_map_viz=has_depth_viz,
        has_perceptual_audit=has_perc_audit,
        has_region_annotations=has_region_ann,
        has_region_callout=has_region_co,
    )
    eff_pen_layers = int(wasm_dict.get("pen", 0))
    eff_svg_kb = float(qa_dict["metrics"]["svg_kb"])
    maker_suite_payload: Optional[Dict[str, Any]] = None
    if (project_dir / "cricut_joy_xtra.svg").is_file():
        maker_res = materialize_project_maker_suite(
            project_dir,
            project_id,
            spec,
            swatches=list(ctx["swatch_rows"]),
            compiled_w_mm=float(comp_w),
            compiled_h_mm=float(comp_h),
            est_cut_min=float(ctx["bom"]["total_est_min"]),
            mats=int(wasm_dict.get("mats", len(ctx["masks"]))),
            pen_layers=eff_pen_layers,
            multipiece_layers=mp_layers,
            inlay_telemetry=ctx.get("personal_inlay_telemetry"),
            wasm_audit_fn=ctx.get("wasm_audit_fn"),
        )
        base_files.update(maker_res.get("extra_files") or {})
        eff_pen_layers = int(maker_res.get("pen_layers", eff_pen_layers))
        if maker_res.get("svg_kb"):
            eff_svg_kb = float(maker_res["svg_kb"])
        maker_suite_payload = json_safe(maker_res.get("maker_suite"))

    result = BundleResult(
        project_id=project_id,
        version=version,
        spec=spec.to_dict(),
        edit_history=list(edit_history),
        layers=len(ctx["masks"]),
        mats=int(wasm_dict.get("mats", len(ctx["masks"]))),
        pen_layers=eff_pen_layers,
        svg_kb=eff_svg_kb,
        est_cut_min=float(ctx["bom"]["total_est_min"]),
        est_cost_usd=float(ctx["bom"]["total_material_cost_usd"]),
        qa_score=str(qa_dict["score"]),
        qa_overall=qa_overall_eff,
        qa_checks={k: bool(v) for k, v in qa_dict["checks"].items()},
        wasm_pass=wasm_pass_eff,
        swatches=list(ctx["swatch_rows"]),
        files=base_files,
        compiled_w_mm=comp_w,
        compiled_h_mm=comp_h,
        adapted_img="adapted.png" if has_adapted else None,
        adaptation_plan=json_safe(plan_for_manifest) if plan_for_manifest is not None else None,
        multipiece_layers=mp_layers,
        perceptual_audit=json_safe(perc_audit) if isinstance(perc_audit, dict) else None,
        severe_defects=severe_defects_out,
        ready_to_cut=ready_to_cut_eff,
        maker_suite=maker_suite_payload,
        region_annotations=json_safe(persisted_regions),
    )

    mask_dict = {f"m{i}": m.astype(np.uint8) for i, m in enumerate(ctx["interior_masks"])}
    npz_tmp = project_dir / "state_masks.tmp.npz"
    np.savez_compressed(npz_tmp, **mask_dict)
    npz_tmp.replace(project_dir / "state_masks.npz")

    raw_int_bondings = ctx.get("interior_bondings")
    int_bondings = (
        list(raw_int_bondings)
        if isinstance(raw_int_bondings, list) and len(raw_int_bondings) == len(ctx["interior_masks"])
        else []
    )
    raw_int_oa = ctx.get("interior_object_assemblies")
    int_oa_out = (
        normalize_object_assemblies(raw_int_oa)
        if isinstance(raw_int_oa, (list, tuple))
        else None
    )
    int_tap_out = _normalize_true_aperture_bboxes_px(ctx.get("interior_true_aperture_bboxes_px"))
    state_meta = {
        "project_id": project_id,
        "version": version,
        "spec": spec.to_dict(),
        "edit_history": list(edit_history),
        "sync_trace": list(ctx.get("sync_trace", [])),
        "n_interior_masks": len(ctx["interior_masks"]),
        "interior_colors": list(ctx["interior_colors"]),
        "interior_bondings": int_bondings,
        "interior_pens": json_safe(ctx.get("interior_pens", [])),
        "interior_multipiece_layers": json_safe(ctx.get("interior_multipiece_layers", [])),
        "interior_sub_stack_bondings": json_safe(ctx.get("interior_sub_stack_bondings")),
        "interior_layer_meta": json_safe(
            ctx.get("interior_layer_metadata")
            if ctx.get("interior_layer_metadata") is not None
            else ctx.get("interior_layer_meta")
        ),
        "interior_vector_rings_mm": json_safe(ctx.get("interior_vector_rings_mm")),
        "interior_object_assemblies": json_safe(int_oa_out),
        "interior_true_aperture_bboxes_px": json_safe(int_tap_out),
        "text_boxes": json_safe(_compact_text_boxes(ctx.get("text_boxes", []))),
        "pad_px": int(ctx.get("pad_px", 25)),
        "ppm": float(ctx["ppm"]),
        "interior_ppm": float(ctx.get("interior_ppm", ctx["ppm"])),
        "target_w_mm": float(ctx["target_w_mm"]),
        "target_h_mm": float(ctx["target_h_mm"]),
        "hero_shift_dx_px": int(ctx.get("hero_shift_dx_px", 0)),
        "hero_shift_dy_px": int(ctx.get("hero_shift_dy_px", 0)),
    }
    meta_tmp = project_dir / "state_meta.tmp.json"
    meta_tmp.write_text(json.dumps(json_safe(state_meta), indent=2), encoding="utf-8")
    meta_tmp.replace(project_dir / "state_meta.json")

    man_payload = json_safe(result.to_dict())
    if isinstance(orch_trace, dict):
        man_payload["orchestration_trace"] = {
            "final_status": orch_trace.get("final_status"),
            "final_score": orch_trace.get("final_score"),
            "swarm_personas": orch_trace.get("swarm_personas"),
            "medium_autonomy": orch_trace.get("medium_autonomy"),
            "max_rounds": orch_trace.get("max_rounds"),
            "rounds_completed": len(orch_trace.get("rounds") or []),
            "autonomy_applied": list(orch_trace.get("autonomy_applied") or []),
        }
    man_tmp = project_dir / "manifest.tmp.json"
    man_tmp.write_text(json.dumps(man_payload, indent=2), encoding="utf-8")
    man_tmp.replace(project_dir / "manifest.json")
    return result


save_bundle = persist_project
