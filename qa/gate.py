"""Certification helper combining CriCanvas WASM execution with concepts.quality_gate."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from concepts.quality_gate import certify as _concept_certify
from qa.wasm_runner import run_wasm_single


def certify_bundle_10point(
    svg_path: str,
    placements: List[Dict[str, Any]],
    maxP: int,
    target_w_mm: float,
    target_h_mm: float,
    layers: Optional[int] = None,
    expect_pen: int = 0,
    min_neck_mm: float = 1.0,
    wasm_row: Optional[Dict[str, Any]] = None,
    masks: Optional[List[Any]] = None,
    pen_draw_paths: Optional[List[Dict[str, Any]]] = None,
    ppm: float = 5.0,
    pinned_tail: int = 0,
) -> Dict[str, Any]:
    """Delegate 10-point certification to the canonical concepts.quality_gate implementation."""
    cert = _concept_certify(
        svg_path=Path(svg_path),
        placements=placements,
        maxP=maxP,
        target_w_mm=target_w_mm,
        target_h_mm=target_h_mm,
        layers=layers if layers is not None else (len(masks) if masks else None),
        expect_pen=expect_pen,
        min_neck_mm=float(min_neck_mm),
        wasm_audit_fn=run_wasm_single,
        masks=masks,
        pen_draw_paths=pen_draw_paths,
        ppm=ppm,
        pinned_tail=pinned_tail,
        wasm_row=wasm_row,
    )
    qa10 = dict(cert["qa"])
    qa10["wasm"] = cert["wasm"]
    return qa10
