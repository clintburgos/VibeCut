"""Standalone CriCanvas.wasm Node subprocess runner (zero Concept imports)."""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

_AUDIT_MJS = Path(__file__).resolve().parent / "wasm" / "audit_joy_xtra.mjs"


def run_wasm_single(
    svg_path: str,
    expect_pen: int = 0,
    target_w_mm: Optional[float] = None,
    target_h_mm: Optional[float] = None,
) -> Dict[str, Any]:
    """Run CriCanvas WASM Joy Xtra audit on a single SVG and return the parsed JSON row."""
    if (target_w_mm is None) != (target_h_mm is None):
        return {
            "pass": False,
            "svg_path": str(Path(svg_path).resolve()),
            "machine": "Cricut Joy Xtra",
            "mat_id": "MARSMAT85X11",
            "layers": 0,
            "mats": 0,
            "pen": 0,
            "ghost_layer_count": 0,
            "malformed_pen": 0,
            "scale_err_mm": 999.0,
            "error": (
                "Invalid target dimensions: expected both target_w_mm and target_h_mm "
                f"or neither, got target_w_mm={target_w_mm!r}, target_h_mm={target_h_mm!r}."
            ),
        }
    cmd = ["node", str(_AUDIT_MJS), "--single", str(svg_path), str(int(expect_pen))]
    if target_w_mm is not None and target_h_mm is not None:
        try:
            tw = float(target_w_mm)
            th = float(target_h_mm)
        except (TypeError, ValueError):
            tw, th = math.nan, math.nan
        if not (math.isfinite(tw) and math.isfinite(th) and tw > 0.0 and th > 0.0):
            return {
                "pass": False,
                "svg_path": str(Path(svg_path).resolve()),
                "machine": "Cricut Joy Xtra",
                "mat_id": "MARSMAT85X11",
                "layers": 0,
                "mats": 0,
                "pen": 0,
                "ghost_layer_count": 0,
                "malformed_pen": 0,
                "scale_err_mm": 999.0,
                "error": (
                    f"Invalid target dimensions: target_w_mm={target_w_mm!r}, "
                    f"target_h_mm={target_h_mm!r} must be finite positive numbers."
                ),
            }
        cmd.extend([f"{tw:.3f}", f"{th:.3f}"])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        return {
            "pass": False,
            "svg_path": str(svg_path),
            "mats": 1,
            "pen": 0,
            "scale_err_mm": 999.0,
            "error": f"Failed to execute CriCanvas WASM audit: {exc}",
        }
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        return {
            "pass": False,
            "svg_path": str(svg_path),
            "mats": 1,
            "pen": 0,
            "scale_err_mm": 999.0,
            "error": proc.stderr.strip() or f"audit_joy_xtra.mjs exited with {proc.returncode}",
        }
    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        return {
            "pass": False,
            "svg_path": str(svg_path),
            "mats": 1,
            "pen": 0,
            "scale_err_mm": 999.0,
            "error": f"Invalid JSON from audit_joy_xtra.mjs: {exc}",
        }
