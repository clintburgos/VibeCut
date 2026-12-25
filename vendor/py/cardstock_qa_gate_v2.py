"""10-Point Cricut Joy Xtra physical manufacturing QA gate combining R38 9-point checks and mat-peel integrity."""
from .cardstock_qa_gate import evaluate_9point_qa_gate
from .peel_integrity_hardener import audit_svg_peel_integrity


def evaluate_10point_qa_gate(svg_path, wasm_row, placements, maxP, target_w_mm, target_h_mm,
                             layers=None, expect_pen=0, min_neck_mm=1.0, return_masks=False):
    """Run all 9 Joy Xtra checks plus Gate #10 (Mat-Peel Integrity) and return PASS/FAIL scorecard."""
    qa9 = evaluate_9point_qa_gate(
        svg_path, wasm_row, placements, maxP, target_w_mm, target_h_mm,
        layers=layers, expect_pen=expect_pen,
    )
    peel = audit_svg_peel_integrity(svg_path, min_neck_mm=min_neck_mm, return_masks=return_masks)
    checks = dict(qa9["checks"])
    checks["10_peel_integrity"] = bool(peel["pass_peel"])
    passed = sum(1 for v in checks.values() if v)
    metrics = dict(qa9["metrics"])
    metrics.update({
        "peel_fractures": int(peel["total_peel_fractures"]),
        "ring_pinch_tears": int(peel.get("total_ring_pinch_tears", 0)),
        "vanished_parts": int(peel["total_vanished_parts"]),
        "ghost_layers": int(peel["ghost_layer_count"]),
    })
    return {
        "overall": "PASS" if passed == 10 else "FAIL",
        "score": f"{passed}/10",
        "checks": checks,
        "metrics": metrics,
        "peel_report": peel,
    }
