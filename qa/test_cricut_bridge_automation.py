"""Acceptance tests for Cricut Design Space :9222 bridge automation, material expansion, layer verification, and strict Go gating."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Dict, List, Optional
from unittest import mock

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts import (
    CRICUT_FINISH_MATERIAL_MAP,
    JOY_XTRA_CARDSTOCK_MATERIALS,
    PT_PER_MM,
    expand_cricut_material_search_candidates,
    resolve_cricut_material_query,
)
from engine import cricut_bridge
from mcp_server import vibecut_mcp
from server import app as server_app


def _make_sample_svg(
    path: Path,
    *,
    w_mm: float = 127.0,
    h_mm: float = 177.8,
    include_pen: bool = False,
) -> Path:
    w_pt = w_mm * PT_PER_MM
    h_pt = h_mm * PT_PER_MM
    ns = cricut_bridge.CRICUT_SVG_NS
    d_rect = f"M 0.000 0.000 L {w_pt:.3f} 0.000 L {w_pt:.3f} {h_pt:.3f} L 0.000 {h_pt:.3f} Z"
    l00 = (
        f'  <g id="L00_Base_Warm_Ivory" cricut:displayName="\'L00_Base_Warm_Ivory\'">\n'
        f'    <path fill="#F6F1E3" fill-rule="nonzero" d="{d_rect}" '
        f'cricut:layerName="\'L00_Base_Warm_Ivory\'" cricut:layerOutputType="\'Cut\'" '
        f'cricut:originalOutputType="\'Cut\'" cricut:layerFillColorOriginal="\'#F6F1E3\'"/>\n'
        f"  </g>"
    )
    l01 = (
        f'  <g id="L01_Mid_Sage" cricut:displayName="\'L01_Mid_Sage\'">\n'
        f'    <path fill="#9EB39B" fill-rule="nonzero" d="{d_rect}" '
        f'cricut:layerName="\'L01_Mid_Sage\'" cricut:layerOutputType="\'Cut\'" '
        f'cricut:originalOutputType="\'Cut\'" cricut:layerFillColorOriginal="\'#9EB39B\'"/>\n'
        f"  </g>"
    )
    if include_pen:
        l02 = (
            f'  <g id="L02_Hero_PenGroup" cricut:displayName="\'L02_Hero_PenGroup\'" '
            f'cricut:graphicContainerSubtypeName="\'AttachedGraphic\'">\n'
            f'    <g id="L02_Hero_Cut" cricut:displayName="\'L02_Hero_Cut\'">\n'
            f'      <path fill="#1E4D3B" fill-rule="nonzero" d="{d_rect}" '
            f'cricut:layerName="\'L02_Hero_Cut\'" cricut:layerOutputType="\'Cut\'" '
            f'cricut:originalOutputType="\'Cut\'" cricut:layerFillColorOriginal="\'#1E4D3B\'"/>\n'
            f"    </g>\n"
            f'    <g id="L02_Hero_Pen_000101" cricut:displayName="\'L02_Hero_Pen_000101\'" '
            f'data-operation="draw" data-host-layer="L02_Hero_Cut">\n'
            f'      <path fill="none" stroke="#000101" stroke-width="{cricut_bridge.JOY_XTRA_FINE_PEN_STROKE_PT}" '
            f'd="M 20.0 20.0 L 60.0 20.0" '
            f'cricut:layerName="\'L02_Hero_Pen_000101\'" cricut:layerOutputType="\'Draw\'" '
            f'cricut:originalOutputType="\'Draw\'" cricut:layerFillColorOriginal="\'#000101\'"/>\n'
            f"    </g>\n"
            f"  </g>"
        )
    else:
        l02 = (
            f'  <g id="L02_Hero_Pine" cricut:displayName="\'L02_Hero_Pine\'">\n'
            f'    <path fill="#1E4D3B" fill-rule="nonzero" d="{d_rect}" '
            f'cricut:layerName="\'L02_Hero_Pine\'" cricut:layerOutputType="\'Cut\'" '
            f'cricut:originalOutputType="\'Cut\'" cricut:layerFillColorOriginal="\'#1E4D3B\'"/>\n'
            f"  </g>"
        )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:cricut="{ns}" '
        f'width="{w_mm:.4f}mm" height="{h_mm:.4f}mm" viewBox="0 0 {w_pt:.4f} {h_pt:.4f}">\n'
        f"{l00}\n{l01}\n{l02}\n</svg>\n"
    )
    path.write_text(svg, encoding="utf-8")
    return path


class _FakeDesignSpaceSession:
    """In-memory state machine simulating Design Space CDP target responses without touching :9222."""

    def __init__(self, *, port: int = 19222) -> None:
        self.port = port
        self.phase = "canvas"
        self.hash = "#/design/canvas1"
        self.canvas_rows: List[Dict[str, str]] = [
            {"text": "L02_Hero_Pine", "test_id": "LayerItem_2", "aria_label": "L02_Hero_Pine"},
            {"text": "L01_Mid_Sage", "test_id": "LayerItem_1", "aria_label": "L01_Mid_Sage"},
            {"text": "L00_Base_Warm_Ivory", "test_id": "LayerItem_0", "aria_label": "L00_Base_Warm_Ivory"},
        ]
        self.width_val = "127.0 mm"
        self.height_val = "177.8 mm"
        self.dialog_title: Optional[str] = None
        self.make_it_enabled = True
        self.mats: List[Dict[str, Any]] = []
        self.selected_material: Optional[str] = None
        self.go_enabled = False
        self.machine_panel_visible = False
        self.browse_materials_visible = False
        self.machine_connect_visible = False
        self.mat_type_visible = False
        self.available_cards: List[str] = ["Medium Cardstock", "Heavy Cardstock"]
        self.browse_rows: List[str] = [
            "Medium Cardstock",
            "Light Cardstock",
            "Heavy Cardstock",
            "Glitter Cardstock",
            "Shimmer Paper",
            "Glitter Cardstock (Light)",
            "Foil Poster Board",
            "Metallic Cardstock",
            "Vellum",
        ]
        self.eval_log: List[str] = []
        self.clicked_selectors: List[str] = []
        self.search_queries_submitted: List[str] = []
        self.added_svgs: List[str] = []

    def targets(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": "canvas-target-1",
                "type": "page",
                "title": "Cricut Design Space Canvas",
                "url": "file:///Applications/Cricut%20Design%20Space.app/Contents/Resources/app.asar/design-space-app/index.html",
                "webSocketDebuggerUrl": f"ws://127.0.0.1:{self.port}/devtools/page/canvas-target-1",
            },
            {
                "id": "tabs-target-1",
                "type": "page",
                "title": "Design Space Tabs",
                "url": "file:///Applications/Cricut%20Design%20Space.app/Contents/Resources/app.asar/design-space-tabs/index.html",
                "webSocketDebuggerUrl": f"ws://127.0.0.1:{self.port}/devtools/page/tabs-target-1",
            },
        ]

    def cut_state_payload(self) -> Dict[str, Any]:
        return {
            "phase": self.phase,
            "route": {
                "href": f"file:///design-space-app/index.html{self.hash}",
                "pathname": "/design-space-app/index.html",
                "hash": self.hash,
            },
            "controls": {
                "make_it": {
                    "present": self.phase == "canvas",
                    "visible": self.phase == "canvas",
                    "enabled": self.phase == "canvas" and self.make_it_enabled,
                    "text": "Make It",
                    "selector": '[data-test-id="Canvas-MakeIt-Button"]',
                },
                "continue_btn": {
                    "present": self.phase == "mat_preview",
                    "visible": self.phase == "mat_preview",
                    "enabled": self.phase == "mat_preview" and len(self.mats) > 0,
                    "text": "Continue",
                    "selector": '[data-test-id="MatFooter-Continue-Button"]',
                },
                "go": {
                    "present": self.phase in ("cutting", "select_material", "tool_change_required"),
                    "visible": self.phase in ("cutting", "tool_change_required"),
                    "enabled": bool(self.go_enabled),
                    "text": "Go",
                    "selector": '[data-test-id="MatFooter-Go-Button"]' if self.go_enabled else None,
                },
                "unload": {"present": False, "visible": False, "enabled": False, "text": "", "selector": None},
                "next_mat": {"present": False, "visible": False, "enabled": False, "text": "", "selector": None},
                "finish": {"present": False, "visible": False, "enabled": False, "text": "", "selector": None},
            },
            "modals": {
                "mat_type_visible": self.mat_type_visible,
                "tool_change_visible": self.phase == "tool_change_required",
                "machine_connect_visible": self.machine_connect_visible,
                "browse_materials_visible": self.browse_materials_visible,
                "dialog_prompt_title": self.dialog_title,
            },
            "machine_connection": {
                "name": "Joy Xtra",
                "state": "Disconnected" if self.machine_connect_visible else "Connected",
            },
            "selected_material": self.selected_material,
            "mat_info": {
                "visible_mat_count": len(self.mats),
                "active_mat_index": 1 if self.mats else None,
                "mats": list(self.mats),
            },
            "tool_prompt_text": "Load Fine-Point Blade" if self.selected_material else "",
            "visible_test_ids": [],
        }

    def evaluate(self, ws_url: str, expr: str) -> Any:
        self.eval_log.append(expr)

        # Tabs renderer machine name query
        if "MachineConnectionMenu-TogglePicker-Button" in expr:
            return "Joy Xtra"

        # Probe target
        if "hasIpcBridge" in expr and "hasAddSvg" in expr:
            return {
                "hasIpcBridge": True,
                "hasAddSvg": True,
                "hasTabBroadcast": True,
                "href": f"file:///design-space-app/index.html{self.hash}",
                "pathname": "/design-space-app/index.html",
                "hash": self.hash,
                "title": "Cricut Design Space Canvas",
                "hasMakeItBtn": True,
            }

        # get_cut_state()
        if "visibleTestIds" in expr and "matControls" in expr:
            return self.cut_state_payload()

        # _inspect_canvas_dom()
        if "canvas_dom_layer_rows_found" not in expr and "make_it_enabled" in expr and "TopBar-Width-Input" in expr:
            return {
                "dom_available": True,
                "rows": list(self.canvas_rows),
                "width_val": self.width_val,
                "height_val": self.height_val,
                "dialog_title": self.dialog_title,
                "make_it_enabled": self.make_it_enabled,
            }

        # _inspect_machine_dom()
        if "select_material_panel_visible" in expr and "load_step_panel_visible" in expr:
            return {
                "dom_available": True,
                "select_material_panel_visible": self.machine_panel_visible,
                "load_step_panel_visible": bool(self.selected_material),
                "coming_up_tool_visible": bool(self.selected_material),
                "dialog_title": self.dialog_title,
            }

        # _reset_canvas_in_session: dismiss dialogs
        if "BrowseMaterials-Close-Button" in expr:
            return None
        if "already_empty" in expr or ("Canvas-MakeIt-Button" in expr and "ResetCanvas" not in expr and "addSvgToCanvas" not in expr and "click()" not in expr and "ready_deadline" not in expr):
            if "const onDesign" in expr:
                return {"empty": True}
            if "const vis =" in expr and "const en =" in expr:
                return bool(self.make_it_enabled)
            return True

        # ResetCanvas IPC
        if "ResetCanvas" in expr:
            self.phase = "canvas"
            self.hash = "#/design/canvas1"
            return True

        # addSvgToCanvas
        if "addSvgToCanvas" in expr:
            m = re.search(r"const svg = (.*?);\n", expr)
            if m:
                self.added_svgs.append(json.loads(m.group(1)))
            self.phase = "canvas"
            self.hash = "#/design/canvas1"
            return {"ok": True, "result": {"added": True}}

        # Make It click
        if 'Canvas-MakeIt-Button"]\')?.click()' in expr:
            self.clicked_selectors.append('[data-test-id="Canvas-MakeIt-Button"]')
            self.phase = "mat_preview"
            self.hash = "#/mat/preview"
            return None

        # Mat preview polling
        if "mat_preview_ready" in expr and "MatType-ListItem-Matted" in expr:
            if self.dialog_title:
                return {"phase": "dialog_error", "text": self.dialog_title}
            self.phase = "mat_preview"
            self.hash = "#/mat/preview"
            return {"phase": "mat_preview_ready", "mats": len(self.mats)}

        # Continue click on Mat Preview
        if "MatFooter-Continue-Button" in expr and "el.click()" in expr:
            self.clicked_selectors.append('[data-test-id="MatFooter-Continue-Button"]')
            self.phase = "select_material"
            self.hash = "#/mat/machine"
            self.machine_panel_visible = True
            return '[data-test-id="MatFooter-Continue-Button"]'

        # Material selection loop
        if "BrowseMaterials-Search-Input" in expr and "matchScore" in expr:
            cand_m = re.search(r"const candidates = (\[.*?\]);", expr)
            term_m = re.search(r"const activeSearch = (\".*?\");", expr)
            cands = json.loads(cand_m.group(1)) if cand_m else []
            active_search = json.loads(term_m.group(1)) if term_m else ""

            def _score_list(items: List[str]) -> Optional[str]:
                for c in cands:
                    for it in items:
                        if it.lower() == c.lower():
                            return it
                for c in cands:
                    for it in items:
                        if c.lower() in it.lower():
                            return it
                return None

            if not self.browse_materials_visible:
                hit_card = _score_list(self.available_cards)
                if hit_card:
                    self.selected_material = hit_card
                    self.phase = "cutting"
                    self.go_enabled = True
                    return {"selected": True, "needs_done": False, "text": hit_card, "step": "card_match"}
                self.browse_materials_visible = True
                return {"selected": False, "step": "opened_browse"}

            if not self.search_queries_submitted or self.search_queries_submitted[-1].lower() != active_search.lower():
                self.search_queries_submitted.append(active_search)
                return {"selected": False, "step": "submitted_search"}

            filtered = [r for r in self.browse_rows if active_search.lower() in r.lower()]
            hit_row = _score_list(filtered or self.browse_rows)
            if hit_row:
                self.selected_material = hit_row
                return {"selected": True, "needs_done": True, "text": hit_row, "step": "browse_row_match"}
            return {"selected": False, "step": "waiting_search_results", "row_count": len(filtered)}

        # Done button in Browse All Materials
        if "MatFooter-Done-Button" in expr and "doneBtn.click()" in expr:
            self.clicked_selectors.append('[data-test-id="MatFooter-Done-Button"]')
            self.browse_materials_visible = False
            self.phase = "cutting"
            self.go_enabled = True
            return True

        # trigger_mat_action click
        if "const sels =" in expr and "el.click()" in expr:
            sels_m = re.search(r"const sels = (\[.*?\]);", expr)
            sels = json.loads(sels_m.group(1)) if sels_m else []
            chosen = sels[0] if sels else "unknown"
            self.clicked_selectors.append(chosen)
            if "Go-Button" in chosen and not self.go_enabled:
                return {"clicked": False, "reason": "disabled", "selector": chosen}
            return {"clicked": True, "selector": chosen, "text": "Go" if "Go-Button" in chosen else "Action"}

        return None


def _install_fake_cdp(session: _FakeDesignSpaceSession):
    """Return a context manager patching _http_get_json and _CDPClient inside engine.cricut_bridge."""

    def fake_http_get_json(url: str, timeout: float = 2.0) -> Any:
        if url.endswith("/json/version"):
            return {"Browser": "Chrome/150.0.0.0", "User-Agent": "CricutDesignSpaceMock"}
        if url.endswith("/json"):
            return session.targets()
        raise AssertionError(f"Unexpected HTTP GET in fake CDP: {url}")

    class FakeCDPClient:
        def __init__(self, ws_url: str, timeout: float = 15.0) -> None:
            self.ws_url = ws_url

        def evaluate(
            self,
            expression: str,
            await_promise: bool = True,
            return_by_value: bool = True,
            timeout: float = 25.0,
        ) -> Any:
            return session.evaluate(self.ws_url, expression)

        def close(self) -> None:
            return None

        def __enter__(self) -> "FakeCDPClient":
            return self

        def __exit__(self, *_exc: Any) -> None:
            return None

    return mock.patch.multiple(
        cricut_bridge,
        _http_get_json=fake_http_get_json,
        _CDPClient=FakeCDPClient,
    )


def _create_mock_project(
    projects_dir: Path,
    pid: str,
    *,
    severe_defects: Optional[List[Dict[str, Any]]] = None,
    palette_finishes: Optional[Dict[str, str]] = None,
    swatches: Optional[List[Dict[str, Any]]] = None,
    include_pen: bool = False,
) -> Path:
    pdir = projects_dir / pid
    pdir.mkdir(parents=True, exist_ok=True)
    svg_path = _make_sample_svg(pdir / "cricut_joy_xtra.svg", include_pen=include_pen)
    sev = list(severe_defects or [])
    manifest = {
        "project_id": pid,
        "version": 1,
        "stage": "built",
        "qa_overall": "FAIL" if sev else "PASS",
        "qa_score": "0/10" if sev else "10/10",
        "wasm_pass": not bool(sev),
        "ready_to_cut": not bool(sev),
        "layers": 3,
        "mats": 3,
        "pen_layers": 1 if include_pen else 0,
        "compiled_w_mm": 127.0,
        "compiled_h_mm": 177.8,
        "severe_defects": sev,
        "swatches": swatches
        or [
            {"layer_idx": 0, "swatch_name": "Warm Ivory", "swatch_hex": "#F6F1E3"},
            {"layer_idx": 1, "swatch_name": "Mid Sage", "swatch_hex": "#9EB39B"},
            {"layer_idx": 2, "swatch_name": "Forest Pine", "swatch_hex": "#1E4D3B"},
        ],
        "files": {"cricut_svg": "cricut_joy_xtra.svg"},
        "spec": {
            "prompt": "test shadowbox",
            "mode": "shadowbox_framed",
            "w_mm": 127.0,
            "h_mm": 177.8,
            "palette_finishes": palette_finishes or {},
        },
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return svg_path


# ---------------------------------------------------------------------------
# 1. Assessment Document Compliance & Coverage
# ---------------------------------------------------------------------------

def test_driving_assessment_doc_compliance() -> None:
    doc = ROOT / "docs" / "vibecut_cricut_driving_assessment.md"
    assert doc.is_file(), f"Missing {doc}"
    txt = doc.read_text(encoding="utf-8")
    low = txt.lower()
    for required in (
        "usb",
        "ble",
        "not feasible",
        "9222",
        "addsvgtocanvas",
        "verify_design_space_layers",
        "select_material_and_continue",
        "trigger_mat_action",
        "confirmed_by_user",
        "mat_readiness_confirmed",
        "readiness_checklist",
    ):
        assert required in low, f"Assessment doc missing required topic: {required!r}"
    assert "disassembly" in low or "reverse-engineer" in low or "reverse engineering" in low
    print("[PASS] 1. Assessment document exists and covers direct-drive barriers + sanctioned :9222 boundaries")


# ---------------------------------------------------------------------------
# 2. Material Preset Resolution, Alias/Weight Expansion & select_material_and_continue
# ---------------------------------------------------------------------------

def test_material_resolution_and_cdp_selection() -> None:
    assert "light_matte_65lb" in JOY_XTRA_CARDSTOCK_MATERIALS
    assert "medium_matte_80lb" in JOY_XTRA_CARDSTOCK_MATERIALS
    assert "heavy_matte_100lb" in JOY_XTRA_CARDSTOCK_MATERIALS

    assert resolve_cricut_material_query(finish="matte", weight_gsm=176) == "Light Cardstock (65 lb)"
    assert resolve_cricut_material_query(finish="matte", weight_gsm=216) == "Medium Cardstock (80 lb)"
    assert resolve_cricut_material_query(finish="matte", weight_gsm=270) == "Heavy Cardstock (100 lb)"
    assert resolve_cricut_material_query(finish="shimmer") == CRICUT_FINISH_MATERIAL_MAP["shimmer"]
    assert resolve_cricut_material_query(finish="metallic_foil") == CRICUT_FINISH_MATERIAL_MAP["metallic_foil"]

    med_cands = expand_cricut_material_search_candidates("Medium Cardstock (80 lb)")
    assert med_cands[0] == "Medium Cardstock (80 lb)" and "Medium Cardstock" in med_cands

    shimmer_cands = expand_cricut_material_search_candidates("Shimmer Paper / Glitter Cardstock (Light)")
    assert "Shimmer Paper" in shimmer_cands
    assert "Glitter Cardstock (Light)" in shimmer_cands
    assert "Glitter Cardstock" in shimmer_cands

    foil_cands = expand_cricut_material_search_candidates("Foil Poster Board / Metallic Cardstock")
    assert "Foil Poster Board" in foil_cands
    assert "Metallic Cardstock" in foil_cands

    # Mocked CDP selection: Popular Card match for Medium Cardstock (80 lb) -> never clicks Go
    sess = _FakeDesignSpaceSession(port=19222)
    sess.phase = "mat_preview"
    sess.hash = "#/mat/preview"
    sess.mats = [{"index": 1, "has_pen": False, "has_cut": True, "summary": "Cut"}]
    with _install_fake_cdp(sess):
        res_med = cricut_bridge.select_material_and_continue("Medium Cardstock (80 lb)", port=19222)
        assert res_med["ok"] is True and res_med["material_selected"] is True
        assert res_med["material_verified"] is True
        assert res_med["matched_text"] == "Medium Cardstock"
        assert not any("Go-Button" in s for s in sess.clicked_selectors), sess.clicked_selectors

        # Shimmer Paper / Glitter Cardstock (Light) -> not in popular cards -> Browse All Materials search + Done
        sess2 = _FakeDesignSpaceSession(port=19223)
        sess2.phase = "mat_preview"
        sess2.hash = "#/mat/preview"
        sess2.mats = [{"index": 1, "has_pen": False, "has_cut": True, "summary": "Cut"}]
        with _install_fake_cdp(sess2):
            res_shim = cricut_bridge.select_material_and_continue(
                "Shimmer Paper / Glitter Cardstock (Light)", port=19223
            )
            assert res_shim["ok"] is True and res_shim["material_verified"] is True
            assert res_shim["matched_text"] == "Shimmer Paper"
            assert sess2.search_queries_submitted and sess2.search_queries_submitted[0] == "Shimmer Paper"
            assert '[data-test-id="MatFooter-Done-Button"]' in sess2.clicked_selectors
            assert not any("Go-Button" in s for s in sess2.clicked_selectors), sess2.clicked_selectors

    print("[PASS] 2. Material preset resolution, alias/weight expansion, and mocked CDP selection verified (never clicks Go)")


# ---------------------------------------------------------------------------
# 3. Phase-Aware Layer Verification (Bridge + HTTP + MCP)
# ---------------------------------------------------------------------------

def test_phase_aware_layer_verification(tmp_dir: Path) -> None:
    svg_path = _make_sample_svg(tmp_dir / "sample_3l.svg", include_pen=True)
    cricut_bridge.CricutDesignSpaceBridge(port=19224)._clear_cached_layer_verification()

    sess = _FakeDesignSpaceSession(port=19224)
    sess.canvas_rows = [
        {"text": "L02_Hero_PenGroup", "test_id": "LayerItem_2", "aria_label": "L02_Hero_PenGroup"},
        {"text": "L01_Mid_Sage", "test_id": "LayerItem_1", "aria_label": "L01_Mid_Sage"},
        {"text": "L00_Base_Warm_Ivory", "test_id": "LayerItem_0", "aria_label": "L00_Base_Warm_Ivory"},
    ]

    with _install_fake_cdp(sess):
        # 3a. Canvas phase: exact descending panel order -> PASS
        rep_canvas = cricut_bridge.verify_design_space_layers(svg_path=svg_path, port=19224)
        assert rep_canvas["ok"] is True and rep_canvas["verified"] is True
        assert rep_canvas["phase"] == "canvas"
        assert rep_canvas["verification_scope"] == "canvas_layers_panel"

        # 3b. Canvas phase: reversed order -> FAIL
        sess.canvas_rows = list(reversed(sess.canvas_rows))
        rep_rev = cricut_bridge.verify_design_space_layers(svg_path=svg_path, port=19224)
        assert rep_rev["ok"] is False and rep_rev["verified"] is False
        assert any("order mismatch" in m.lower() for m in rep_rev["mismatches"]), rep_rev

        # 3c. Canvas phase: virtualized/empty rows -> graceful canvas_dom_partial
        sess.canvas_rows = []
        rep_partial = cricut_bridge.verify_design_space_layers(svg_path=svg_path, port=19224)
        assert rep_partial["ok"] is True
        assert rep_partial["verification_scope"] == "canvas_dom_partial"
        assert rep_partial["observed"]["canvas_dom_layer_rows_found"] == 0

        # Restore ordered rows and advance to mat_preview
        sess.canvas_rows = [
            {"text": "L02_Hero_PenGroup", "test_id": "LayerItem_2", "aria_label": "L02_Hero_PenGroup"},
            {"text": "L01_Mid_Sage", "test_id": "LayerItem_1", "aria_label": "L01_Mid_Sage"},
            {"text": "L00_Base_Warm_Ivory", "test_id": "LayerItem_0", "aria_label": "L00_Base_Warm_Ivory"},
        ]
        cricut_bridge.verify_design_space_layers(svg_path=svg_path, port=19224)

        # 3d. Mat preview phase: matching 3 mats with 1 Pen mat -> PASS; missing Pen mat -> FAIL
        sess.phase = "mat_preview"
        sess.hash = "#/mat/preview"
        sess.mats = [
            {"index": 1, "has_pen": False, "has_cut": True, "summary": "Mat 1 Cut"},
            {"index": 2, "has_pen": False, "has_cut": True, "summary": "Mat 2 Cut"},
            {"index": 3, "has_pen": True, "has_cut": True, "summary": "Mat 3 Pen Cut"},
        ]
        rep_mp_ok = cricut_bridge.verify_design_space_layers(svg_path=svg_path, port=19224)
        assert rep_mp_ok["ok"] is True and rep_mp_ok["verification_scope"] == "mat_preview_summary"

        sess.mats[2]["has_pen"] = False
        rep_mp_nopen = cricut_bridge.verify_design_space_layers(svg_path=svg_path, port=19224)
        assert rep_mp_nopen["ok"] is False
        assert any("Pen" in m for m in rep_mp_nopen["mismatches"]), rep_mp_nopen

        # Restore good mat preview snapshot, then transition to #/mat/machine (select_material)
        sess.mats[2]["has_pen"] = True
        cricut_bridge.verify_design_space_layers(svg_path=svg_path, port=19224)
        sess.phase = "select_material"
        sess.hash = "#/mat/machine"
        sess.machine_panel_visible = True
        rep_mach = cricut_bridge.verify_design_space_layers(svg_path=svg_path, port=19224)
        assert rep_mach["ok"] is True
        assert rep_mach["verification_scope"] == "mat_machine_active"
        assert rep_mach["observed"]["reconciled_from_cache"] is True

        # 3e. dialog_prompt -> immediate failure
        sess.phase = "dialog_prompt"
        sess.dialog_title = "Image too large"
        rep_dlg = cricut_bridge.verify_design_space_layers(svg_path=svg_path, port=19224)
        assert rep_dlg["ok"] is False and rep_dlg["verified"] is False
        assert rep_dlg["verification_scope"] == "dialog_prompt"
        assert any("Image too large" in m for m in rep_dlg["mismatches"])

        # 3f. send_svg_to_design_space runs verification, includes layer_verification, and NEVER clicks Go
        sess.dialog_title = None
        sess.phase = "canvas"
        sess.hash = "#/design/canvas1"
        sess.mats = [
            {"index": 1, "has_pen": False, "has_cut": True, "summary": "Mat 1 Cut"},
            {"index": 2, "has_pen": False, "has_cut": True, "summary": "Mat 2 Cut"},
            {"index": 3, "has_pen": True, "has_cut": True, "summary": "Mat 3 Pen Cut"},
        ]
        send_res = cricut_bridge.send_svg_to_design_space(svg_path, auto_make=True, port=19224)
        assert send_res["ok"] is True
        assert isinstance(send_res.get("layer_verification"), dict)
        assert send_res["layer_verification"]["ok"] is True
        assert not any("Go-Button" in s for s in sess.clicked_selectors), sess.clicked_selectors

    print("[PASS] 3. Phase-aware verify_design_space_layers (canvas/mat_preview/mat_machine/dialog_prompt) & send_svg verified")


# ---------------------------------------------------------------------------
# 4. Strict Human-Gated Go Confirmation Across Bridge, FastAPI & MCP
# ---------------------------------------------------------------------------

def test_strict_human_gated_go_across_bridge_http_and_mcp(tmp_dir: Path) -> None:
    projects_dir = tmp_dir / "projects"
    projects_dir.mkdir(parents=True, exist_ok=True)
    clean_pid = "proj_clean_go_01"
    dirty_pid = "proj_dirty_go_01"
    _create_mock_project(
        projects_dir,
        clean_pid,
        palette_finishes={"#F6F1E3": "shimmer", "#9EB39B": "shimmer", "#1E4D3B": "matte"},
    )
    _create_mock_project(
        projects_dir,
        dirty_pid,
        severe_defects=[{"code": "SEVERE_HERO_MISSING_OR_OCCLUDED", "severity": "SEVERE", "message": "Test defect"}],
    )

    sess = _FakeDesignSpaceSession(port=19225)
    sess.phase = "cutting"
    sess.hash = "#/mat/machine"
    sess.machine_panel_visible = True
    sess.selected_material = "Medium Cardstock"
    sess.go_enabled = True
    sess.mats = [
        {"index": 1, "has_pen": False, "has_cut": True, "summary": "Mat 1 Cut"},
        {"index": 2, "has_pen": False, "has_cut": True, "summary": "Mat 2 Cut"},
        {"index": 3, "has_pen": False, "has_cut": True, "summary": "Mat 3 Cut"},
    ]

    orig_server_pdir = server_app.PROJECTS_DIR
    orig_mcp_pdir = vibecut_mcp.PROJECTS_DIR
    orig_mcp_ddir = vibecut_mcp.DATA_DIR
    server_app.PROJECTS_DIR = projects_dir
    vibecut_mcp.PROJECTS_DIR = projects_dir
    vibecut_mcp.DATA_DIR = projects_dir / ".vibecut_mcp_data"

    try:
        with _install_fake_cdp(sess):
            bridge = cricut_bridge.CricutDesignSpaceBridge(port=19225)
            client = TestClient(server_app.app)

            # 4a. Bridge-level confirmation rejections (must reject BEFORE clicking Go)
            bad_go_cases = [
                {"confirmed_by_user": False, "mat_readiness_confirmed": True, "readiness_checklist": {"mat_loaded": True, "tool_clamped": True, "area_clear": True}},
                {"confirmed_by_user": True, "mat_readiness_confirmed": False, "readiness_checklist": {"mat_loaded": True, "tool_clamped": True, "area_clear": True}},
                {"confirmed_by_user": True, "mat_readiness_confirmed": True, "readiness_checklist": {}},
                {"confirmed_by_user": True, "mat_readiness_confirmed": True, "readiness_checklist": {"mat_loaded": True, "tool_clamped": False, "area_clear": True}},
            ]
            for kwargs in bad_go_cases:
                raised = False
                try:
                    bridge.trigger_mat_action("go", **kwargs)
                except cricut_bridge.CricutConfirmationRequiredError:
                    raised = True
                assert raised, f"Bridge trigger_mat_action('go') should reject {kwargs}"
                assert not any("Go-Button" in s for s in sess.clicked_selectors)

            # 4b. Bridge-level safety blocks (409 equivalents)
            sess.dialog_title = "Mat load error"
            sess.phase = "dialog_prompt"
            try:
                bridge.trigger_mat_action("go", confirmed_by_user=True, mat_readiness_confirmed=True)
                raise AssertionError("Expected CricutSafetyBlockError on blocking dialog")
            except cricut_bridge.CricutSafetyBlockError:
                pass

            sess.dialog_title = None
            sess.phase = "select_material"
            sess.selected_material = None
            try:
                bridge.trigger_mat_action("go", confirmed_by_user=True, mat_readiness_confirmed=True)
                raise AssertionError("Expected CricutSafetyBlockError on unset material")
            except cricut_bridge.CricutSafetyBlockError:
                pass

            sess.phase = "cutting"
            sess.selected_material = "Medium Cardstock"
            sess.go_enabled = False
            try:
                bridge.trigger_mat_action("go", confirmed_by_user=True, mat_readiness_confirmed=True)
                raise AssertionError("Expected CricutSafetyBlockError when Go disabled")
            except cricut_bridge.CricutSafetyBlockError:
                pass
            sess.go_enabled = True

            # 4c. HTTP FastAPI endpoint checks
            # /api/projects/{id}/cricut/send derives recommended_material from palette_finishes
            sess.phase = "canvas"
            sess.hash = "#/design/canvas1"
            r_send = client.post(f"/api/projects/{clean_pid}/cricut/send", json={"port": 19225})
            assert r_send.status_code == 200, r_send.text
            send_body = r_send.json()
            assert send_body["recommended_material"] == CRICUT_FINISH_MATERIAL_MAP["shimmer"]
            assert len(send_body["per_mat_materials"]) == 3
            assert send_body["layer_verification"]["ok"] is True

            # /api/cricut/verify-layers
            r_ver = client.post("/api/cricut/verify-layers", json={"project_id": clean_pid, "port": 19225})
            assert r_ver.status_code == 200, r_ver.text
            assert r_ver.json()["ok"] is True

            # Transition to ready cutting state
            sess.phase = "cutting"
            sess.hash = "#/mat/machine"
            sess.selected_material = "Shimmer Paper"
            sess.go_enabled = True

            # HTTP 403 checks
            for payload in bad_go_cases:
                resp = client.post(
                    "/api/cricut/mat-action",
                    json={"action": "go", "port": 19225, "project_id": clean_pid, **payload},
                )
                assert resp.status_code == 403, f"Expected 403 for {payload}, got {resp.status_code} {resp.text}"

            # HTTP 409 check on severe_defects project
            resp_409 = client.post(
                "/api/cricut/mat-action",
                json={
                    "action": "go",
                    "port": 19225,
                    "project_id": dirty_pid,
                    "confirmed_by_user": True,
                    "mat_readiness_confirmed": True,
                    "readiness_checklist": {"mat_loaded": True, "tool_clamped": True, "area_clear": True},
                },
            )
            assert resp_409.status_code == 409, f"Expected 409 for dirty project, got {resp_409.status_code} {resp_409.text}"

            # HTTP 200 on full valid confirmation
            sess.clicked_selectors.clear()
            resp_200 = client.post(
                "/api/cricut/mat-action",
                json={
                    "action": "go",
                    "port": 19225,
                    "project_id": clean_pid,
                    "confirmed_by_user": True,
                    "mat_readiness_confirmed": True,
                    "readiness_checklist": {"mat_loaded": True, "tool_clamped": True, "area_clear": True},
                },
            )
            assert resp_200.status_code == 200, resp_200.text
            assert resp_200.json()["ok"] is True
            assert any("Go-Button" in s for s in sess.clicked_selectors)

            # 4d. MCP vibecut_export_or_send_cricut checks
            def mcp_call(arguments: Dict[str, Any]) -> Dict[str, Any]:
                msg = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "vibecut_export_or_send_cricut", "arguments": arguments},
                }
                resp = vibecut_mcp.handle_jsonrpc_message(msg)
                assert resp is not None
                return resp["result"]

            mcp_ver = mcp_call({"action": "verify_layers", "project_id": clean_pid, "confirmed_by_user": True, "port": 19225})
            assert not mcp_ver.get("isError"), mcp_ver
            assert mcp_ver["structuredContent"]["ok"] is True

            for bad in bad_go_cases:
                res_bad = mcp_call({"action": "mat_action", "mat_action": "go", "project_id": clean_pid, "port": 19225, **bad})
                assert res_bad.get("isError") is True, f"MCP go should fail for {bad}"
                assert res_bad["structuredContent"].get("status_code") == 403, res_bad

            res_dirty = mcp_call({
                "action": "mat_action",
                "mat_action": "go",
                "project_id": dirty_pid,
                "port": 19225,
                "confirmed_by_user": True,
                "mat_readiness_confirmed": True,
                "readiness_checklist": {"mat_loaded": True, "tool_clamped": True, "area_clear": True},
            })
            assert res_dirty.get("isError") is True
            assert res_dirty["structuredContent"].get("status_code") == 409, res_dirty

            sess.clicked_selectors.clear()
            res_ok = mcp_call({
                "action": "mat_action",
                "mat_action": "go",
                "project_id": clean_pid,
                "port": 19225,
                "confirmed_by_user": True,
                "mat_readiness_confirmed": True,
                "readiness_checklist": {"mat_loaded": True, "tool_clamped": True, "area_clear": True},
            })
            assert not res_ok.get("isError"), res_ok
            assert res_ok["structuredContent"]["ok"] is True
            assert any("Go-Button" in s for s in sess.clicked_selectors)
    finally:
        server_app.PROJECTS_DIR = orig_server_pdir
        vibecut_mcp.PROJECTS_DIR = orig_mcp_pdir
        vibecut_mcp.DATA_DIR = orig_mcp_ddir

    print("[PASS] 4. Strict human-gated Go confirmation (403/409/200) verified across bridge, FastAPI, and MCP")


def test_strict_boolean_coercion_and_cross_instance_safety(tmp_dir: Path) -> None:
    """Regression tests: forbid string/int truthiness bypasses and enforce cross-instance 409 Go blocks."""
    projects_dir = tmp_dir / "projects_sec"
    projects_dir.mkdir(parents=True, exist_ok=True)
    clean_pid = "proj_sec_clean"
    svg_path = _create_mock_project(projects_dir, clean_pid)

    sess = _FakeDesignSpaceSession(port=19226)
    sess.phase = "cutting"
    sess.hash = "#/mat/machine"
    sess.machine_panel_visible = True
    sess.selected_material = "Medium Cardstock"
    sess.go_enabled = True
    sess.mats = [{"index": 1, "has_pen": False, "has_cut": True, "summary": "Mat 1 Cut"}]

    orig_server_pdir = server_app.PROJECTS_DIR
    orig_mcp_pdir = vibecut_mcp.PROJECTS_DIR
    orig_mcp_ddir = vibecut_mcp.DATA_DIR
    server_app.PROJECTS_DIR = projects_dir
    vibecut_mcp.PROJECTS_DIR = projects_dir
    vibecut_mcp.DATA_DIR = projects_dir / ".vibecut_mcp_data"

    try:
        with _install_fake_cdp(sess):
            client = TestClient(server_app.app)
            cricut_bridge.CricutDesignSpaceBridge(port=19226)._clear_cached_layer_verification()

            # 1) Cross-instance failed verify_design_space_layers -> POST /api/cricut/mat-action "go" must return 409
            sess.phase = "canvas"
            sess.hash = "#/design/canvas1"
            sess.canvas_rows = [
                {"text": "L00_Base_Warm_Ivory", "test_id": "LayerItem_0", "aria_label": "L00_Base_Warm_Ivory"},
                {"text": "L01_Mid_Sage", "test_id": "LayerItem_1", "aria_label": "L01_Mid_Sage"},
                {"text": "L02_Hero_Pine", "test_id": "LayerItem_2", "aria_label": "L02_Hero_Pine"},
            ]
            ver_fail = cricut_bridge.verify_design_space_layers(svg_path=svg_path, port=19226)
            assert ver_fail["ok"] is False

            sess.phase = "cutting"
            sess.hash = "#/mat/machine"
            sess.selected_material = "Medium Cardstock"
            sess.go_enabled = True
            sess.clicked_selectors.clear()
            r_409 = client.post(
                "/api/cricut/mat-action",
                json={
                    "action": "go",
                    "port": 19226,
                    "project_id": clean_pid,
                    "confirmed_by_user": True,
                    "mat_readiness_confirmed": True,
                    "readiness_checklist": {"mat_loaded": True, "tool_clamped": True, "area_clear": True},
                },
            )
            assert r_409.status_code == 409, f"Expected 409 after failed verify_layers, got {r_409.status_code} {r_409.text}"
            assert not sess.clicked_selectors

            # Clear failed verification snapshot so subsequent probes specifically test boolean bypasses
            cricut_bridge.CricutDesignSpaceBridge(port=19226)._clear_cached_layer_verification()

            # 2) HTTP POST /api/cricut/mat-action must reject non-bool truthiness ("true", 1) with 403/422
            http_bypass_payloads = [
                {"action": "GO", "port": 19226, "confirmed_by_user": False, "mat_readiness_confirmed": True},
                {"action": " go ", "port": 19226, "confirmed_by_user": True, "mat_readiness_confirmed": False},
                {"action": "go", "port": 19226, "confirmed_by_user": True, "mat_readiness_confirmed": "true"},
                {"action": "go", "port": 19226, "confirmed_by_user": "true", "mat_readiness_confirmed": True},
                {
                    "action": "go",
                    "port": 19226,
                    "confirmed_by_user": True,
                    "mat_readiness_confirmed": True,
                    "readiness_checklist": {"mat_loaded": 1, "tool_clamped": 1, "area_clear": 1},
                },
                {
                    "action": "go",
                    "port": 19226,
                    "confirmed_by_user": True,
                    "mat_readiness_confirmed": True,
                    "readiness_checklist": {"mat_loaded": True, "tool_clamped": True},
                },
                {
                    "action": "go",
                    "port": 19226,
                    "confirmed_by_user": True,
                    "mat_readiness_confirmed": True,
                    "readiness_checklist": [],
                },
            ]
            for payload in http_bypass_payloads:
                sess.clicked_selectors.clear()
                resp = client.post("/api/cricut/mat-action", json=payload)
                assert resp.status_code in (403, 422), (
                    f"HTTP /api/cricut/mat-action bypassed confirmation for {payload}: "
                    f"status={resp.status_code} body={resp.text}"
                )
                assert not sess.clicked_selectors, f"Go clicked on rejected payload {payload}"

            # 3) MCP vibecut_export_or_send_cricut must reject string truthiness ("true", "false") and int 1
            def mcp_call(arguments: Dict[str, Any]) -> Dict[str, Any]:
                msg = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "vibecut_export_or_send_cricut", "arguments": arguments},
                }
                resp = vibecut_mcp.handle_jsonrpc_message(msg)
                assert resp is not None
                return resp["result"]

            mcp_bypass_payloads = [
                {"action": "mat_action", "mat_action": "GO", "port": 19226, "confirmed_by_user": False, "mat_readiness_confirmed": True},
                {"action": "mat_action", "mat_action": " go ", "port": 19226, "confirmed_by_user": True, "mat_readiness_confirmed": False},
                {"action": "mat_action", "mat_action": "go", "port": 19226, "confirmed_by_user": True, "mat_readiness_confirmed": "true"},
                {"action": "mat_action", "mat_action": "go", "port": 19226, "confirmed_by_user": "true", "mat_readiness_confirmed": True},
                {"action": "mat_action", "mat_action": "go", "port": 19226, "confirmed_by_user": "false", "mat_readiness_confirmed": True},
                {
                    "action": "mat_action",
                    "mat_action": "go",
                    "port": 19226,
                    "confirmed_by_user": True,
                    "mat_readiness_confirmed": True,
                    "readiness_checklist": {"mat_loaded": 1, "tool_clamped": 1, "area_clear": 1},
                },
                {
                    "action": "mat_action",
                    "mat_action": "go",
                    "port": 19226,
                    "confirmed_by_user": True,
                    "mat_readiness_confirmed": True,
                    "readiness_checklist": [],
                },
            ]
            for args in mcp_bypass_payloads:
                sess.clicked_selectors.clear()
                res = mcp_call(args)
                assert res.get("isError") is True, f"MCP go bypassed confirmation for {args}: {res}"
                assert not sess.clicked_selectors, f"Go clicked on rejected MCP payload {args}"
    finally:
        server_app.PROJECTS_DIR = orig_server_pdir
        vibecut_mcp.PROJECTS_DIR = orig_mcp_pdir
        vibecut_mcp.DATA_DIR = orig_mcp_ddir

    print("[PASS] 5. Strict boolean coercion & cross-instance 409 Go safety verified")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="vibecut_bridge_test_") as td:
        tmp_dir = Path(td)
        test_driving_assessment_doc_compliance()
        test_material_resolution_and_cdp_selection()
        test_phase_aware_layer_verification(tmp_dir)
        test_strict_human_gated_go_across_bridge_http_and_mcp(tmp_dir)
        test_strict_boolean_coercion_and_cross_instance_safety(tmp_dir)
    print("\nALL CRICUT BRIDGE AUTOMATION ACCEPTANCE TESTS PASSED.")


if __name__ == "__main__":
    main()
