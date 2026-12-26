"""End-to-end tests for multi-step iterative flows against server.app via FastAPI TestClient.

Run offline deterministic journeys (1-3):
    .venv/bin/python qa/test_iterative_flows_e2e.py

Optionally include live Gemini smoke journey (4) if an API key is configured:
    .venv/bin/python qa/test_iterative_flows_e2e.py --live
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tempfile
import time
import unittest.mock
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from contracts import resolve_env_gemini_api_key
from server import app as server_app

SWARM_PERSONAS_4 = [
    "director",
    "spirit_critic",
    "craft_architect",
    "cricut_specialist",
]

_CANDIDATE_HEXES = [
    "#1D3557",
    "#E63946",
    "#457B9D",
    "#2A9D8F",
    "#F4A261",
    "#6D597A",
    "#B56576",
    "#355070",
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_sse_events(raw_text: str) -> List[Dict[str, Any]]:
    """Parse standard SSE 'data: <json>' events, ignoring ': keepalive' comments."""
    events: List[Dict[str, Any]] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(":"):
            continue
        if stripped.startswith("data:"):
            payload = stripped[len("data:"):].strip()
            if payload:
                events.append(json.loads(payload))
    return events


def _extract_terminal_bundle(events: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    """Assert SSE stream ended cleanly with a 'complete' event and return its bundle."""
    assert events, f"[{label}] SSE stream emitted zero events."
    errors = [ev for ev in events if ev.get("type") == "error"]
    if errors:
        raise AssertionError(f"[{label}] SSE stream emitted error event(s): {errors}")
    completes = [ev for ev in events if ev.get("type") == "complete"]
    assert completes, (
        f"[{label}] SSE stream missing terminal 'complete' event. "
        f"Saw event types: {[ev.get('type') for ev in events]}"
    )
    bundle = completes[-1].get("bundle")
    assert isinstance(bundle, dict), f"[{label}] Terminal 'complete' event missing dict 'bundle'."
    return bundle


def _assert_certified_bundle(
    bundle: Dict[str, Any],
    label: str,
    *,
    expected_version: Optional[int] = None,
    require_wasm: bool = True,
) -> None:
    """Validate canonical BundleResult certification invariants."""
    if expected_version is not None:
        assert bundle.get("version") == expected_version, (
            f"[{label}] Expected version {expected_version}, got {bundle.get('version')}"
        )
    assert bundle.get("qa_score") == "10/10", (
        f"[{label}] Expected qa_score='10/10', got {bundle.get('qa_score')!r}"
    )
    assert bundle.get("qa_overall") == "PASS", (
        f"[{label}] Expected qa_overall='PASS', got {bundle.get('qa_overall')!r}"
    )
    qa_checks = bundle.get("qa_checks")
    if qa_checks is not None:
        assert isinstance(qa_checks, dict) and 10 <= len(qa_checks) <= 12, (
            f"[{label}] Expected qa_checks dict with 10..12 checks, got {qa_checks!r}"
        )
        failed_checks = {k: v for k, v in qa_checks.items() if not v}
        assert not failed_checks, f"[{label}] Failing qa_checks: {failed_checks}"
    if require_wasm:
        assert bundle.get("wasm_pass") is True, (
            f"[{label}] Expected wasm_pass=True, got {bundle.get('wasm_pass')!r}"
        )
    swatches = bundle.get("swatches")
    assert isinstance(swatches, list) and len(swatches) > 0, (
        f"[{label}] Expected non-empty 'swatches' list."
    )
    files = bundle.get("files")
    assert isinstance(files, dict) and "cricut_svg" in files, (
        f"[{label}] Expected 'files' dict containing 'cricut_svg'; "
        f"got keys {sorted(files.keys()) if isinstance(files, dict) else type(files)}."
    )
    assert str(files["cricut_svg"]).endswith("cricut_joy_xtra.svg"), (
        f"[{label}] Expected files['cricut_svg'] to end with 'cricut_joy_xtra.svg', "
        f"got {files['cricut_svg']!r}"
    )


def _pick_distinct_hex(current_hex: str, excluded: set[str]) -> str:
    cur = current_hex.strip().upper()
    for cand in _CANDIDATE_HEXES:
        c = cand.upper()
        if c != cur and c not in excluded:
            return c
    raise AssertionError(f"Could not find distinct hex color avoiding {cur} and {excluded}")


def _post_sse(
    client: TestClient,
    url: str,
    *,
    label: str,
    data: Optional[Dict[str, Any]] = None,
    json_body: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """POST to an SSE streaming endpoint and return (events, terminal_bundle)."""
    if json_body is not None:
        resp = client.post(url, json=json_body)
    else:
        resp = client.post(url, data=data)
    assert resp.status_code == 200, (
        f"[{label}] Expected HTTP 200 from {url}, got {resp.status_code}: {resp.text[:400]}"
    )
    events = _parse_sse_events(resp.text)
    bundle = _extract_terminal_bundle(events, label)
    return events, bundle


def _get_source_sha256(client: TestClient, project_id: str, label: str) -> str:
    resp = client.get(f"/api/projects/{project_id}/files/source.png")
    assert resp.status_code == 200, (
        f"[{label}] Failed fetching source.png for {project_id}: HTTP {resp.status_code}"
    )
    assert len(resp.content) > 0, f"[{label}] source.png is empty."
    return _sha256_bytes(resp.content)


def _assert_valid_svg_xml(svg_bytes: bytes, label: str) -> ET.Element:
    assert svg_bytes and len(svg_bytes) > 50, f"[{label}] SVG response is empty or suspiciously short."
    try:
        root = ET.fromstring(svg_bytes)
    except ET.ParseError as exc:
        raise AssertionError(f"[{label}] cricut_joy_xtra.svg is invalid XML: {exc}") from exc
    assert root.tag.lower().endswith("svg"), f"[{label}] Unexpected SVG root tag: {root.tag!r}"
    return root


def _make_mock_swarm_fn(call_log: List[Dict[str, Any]]) -> Callable[..., Dict[str, Any]]:
    """Create a deterministic offline mock for scene_adapter.critique_and_mutate_swarm."""

    def _mock_critique_and_mutate_swarm(
        spec: Any,
        round_idx: int,
        masks: Any,
        colors: Any,
        bondings: Any,
        pen_draw_paths: Any,
        multipiece_indices: Any,
        foam_adv: Dict[str, Any],
        stack_adv: Dict[str, Any],
        cut_adv: Dict[str, Any],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        call_log.append(
            {
                "round_idx": round_idx,
                "swarm_personas": getattr(spec, "swarm_personas", None),
                "protect_top_layers": kwargs.get("protect_top_layers"),
            }
        )
        critiques = [
            {
                "persona": persona,
                "score": 9.2,
                "passed": True,
                "summary": f"Offline mock critique from {persona} (round {round_idx}).",
                "used_llm": True,
            }
            for persona in SWARM_PERSONAS_4
        ]
        return {
            "personas_consulted": list(SWARM_PERSONAS_4),
            "critiques": critiques,
            "mutations": [],
            "critic_score": 9.2,
            "critic_passed": True,
            "physics_warnings": [],
            "elapsed_ms": 1,
            "gemini_capabilities": {
                "text": True,
                "vision": True,
                "image": False,
                "omni": False,
            },
            "used_llm": True,
            "masks": masks,
            "colors": colors,
            "bondings": bondings,
            "pen_draw_paths": pen_draw_paths,
            "multipiece_layer_indices": list(multipiece_indices or []),
            "actions_taken": [],
            "autonomy_applied": [],
        }

    return _mock_critique_and_mutate_swarm


def run_journey_1(client: TestClient) -> Dict[str, Any]:
    """Journey 1 — 6-Step Book-to-Movie Checkpoint & Palette Iteration (semantic_adaptation + mocked 4-persona swarm)."""
    t0 = time.perf_counter()
    call_log: List[Dict[str, Any]] = []
    mock_swarm = _make_mock_swarm_fn(call_log)
    custom_palette = [
        "#1B263B",
        "#415A77",
        "#778DA9",
        "#E0A458",
        "#D96B43",
        "#F4E8C1",
    ]

    with (
        unittest.mock.patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}),
        unittest.mock.patch(
            "engine.orchestrator.scene_adapter.critique_and_mutate_swarm",
            side_effect=mock_swarm,
        ),
    ):
        # Step 1: Generate with semantic_adaptation + custom 6-hex palette + 4-persona swarm
        events_v1, b1 = _post_sse(
            client,
            "/api/generate/stream",
            label="J1.S1 generate",
            data={
                "sample_id": "ramen_shop",
                "prompt": "5x7 shadowbox with arch frame of a cozy ramen shop at night",
                "mode": "shadowbox_framed",
                "size_preset": "5x7",
                "frame_shape": "arch",
                "filigree_style": "none",
                "pack_theme": "Custom_72_Swatch",
                "max_layers": "10",
                "converter_id": "semantic_adaptation",
                "custom_palette": json.dumps(custom_palette),
                "swarm_personas": "4",
                "medium_autonomy": "true",
                "max_orchestration_rounds": "3",
                "use_semantic_adaptation": "true",
            },
        )
        _assert_certified_bundle(b1, "J1.S1", expected_version=1)
        pid = str(b1["project_id"])
        assert len(call_log) >= 1, "[J1.S1] Expected mocked critique_and_mutate_swarm to be invoked."

        orch_phases = {
            ev.get("phase")
            for ev in events_v1
            if ev.get("type") == "orchestration"
        }
        assert "orchestrate_advisors" in orch_phases, (
            f"[J1.S1] Missing SSE orchestration phase 'orchestrate_advisors'; saw {orch_phases}"
        )
        assert "orchestrate_round_done" in orch_phases, (
            f"[J1.S1] Missing SSE orchestration phase 'orchestrate_round_done'; saw {orch_phases}"
        )

        trace_resp = client.get(f"/api/projects/{pid}/files/orchestration_trace.json")
        assert trace_resp.status_code == 200, (
            f"[J1.S1] Missing orchestration_trace.json: HTTP {trace_resp.status_code}"
        )
        trace = trace_resp.json()
        rounds = trace.get("rounds")
        assert isinstance(rounds, list) and len(rounds) >= 1, (
            f"[J1.S1] orchestration_trace.json has no rounds: {trace}"
        )
        r0 = rounds[0]
        assert r0.get("personas_consulted") == SWARM_PERSONAS_4, (
            f"[J1.S1] Expected 4 personas consulted, got {r0.get('personas_consulted')}"
        )
        assert isinstance(r0.get("metadata"), dict), (
            f"[J1.S1] Expected rounds[0]['metadata'] dict, got {type(r0.get('metadata'))}"
        )

        source_sha_v1 = _get_source_sha256(client, pid, "J1.S1")

        # Step 2: Resume from adapted checkpoint with bold latitude + iterative notes + multipiece applique
        _, b2 = _post_sse(
            client,
            f"/api/projects/{pid}/resume/stream",
            label="J1.S2 resume adapted",
            json_body={
                "resume_from": "adapted",
                "adaptation_latitude": "bold",
                "iterative_notes": "Amplify foreground contrast and clean backdrop",
                "allow_multipiece_applique": True,
            },
        )
        _assert_certified_bundle(b2, "J1.S2", expected_version=2)
        assert _get_source_sha256(client, pid, "J1.S2") == source_sha_v1, (
            "[J1.S2] source.png bytes changed across adapted resume!"
        )

        # Step 3: Recolor 2 distinct valid layers via /recolor-layers/stream
        swatches_v2 = b2["swatches"]
        assert len(swatches_v2) >= 2, "[J1.S3] Need at least 2 swatches to swap."
        s0, s1 = swatches_v2[0], swatches_v2[1]
        idx0, idx1 = int(s0["layer_idx"]), int(s1["layer_idx"])
        assert idx0 != idx1, "[J1.S3] Expected distinct layer_idx values."
        cur0 = str(s0["swatch_hex"]).upper()
        cur1 = str(s1["swatch_hex"]).upper()
        new0 = _pick_distinct_hex(cur0, {cur1})
        new1 = _pick_distinct_hex(cur1, {cur0, new0})

        _, b3 = _post_sse(
            client,
            f"/api/projects/{pid}/recolor-layers/stream",
            label="J1.S3 recolor 2 layers",
            json_body={
                "layer_color_overrides": {
                    str(idx0): new0,
                    str(idx1): new1,
                },
                "clear_all": False,
            },
        )
        _assert_certified_bundle(b3, "J1.S3", expected_version=3)
        swatch_map_v3 = {int(s["layer_idx"]): str(s["swatch_hex"]).upper() for s in b3["swatches"]}
        assert swatch_map_v3.get(idx0) == new0, (
            f"[J1.S3] Layer {idx0} hex expected {new0}, got {swatch_map_v3.get(idx0)}"
        )
        assert swatch_map_v3.get(idx1) == new1, (
            f"[J1.S3] Layer {idx1} hex expected {new1}, got {swatch_map_v3.get(idx1)}"
        )

        # Step 4: Resume from layers checkpoint compressing max_layers 10 -> 8
        _, b4 = _post_sse(
            client,
            f"/api/projects/{pid}/resume/stream",
            label="J1.S4 compress layers",
            json_body={
                "resume_from": "layers",
                "max_layers": 8,
            },
        )
        _assert_certified_bundle(b4, "J1.S4", expected_version=4)
        assert int(b4["layers"]) <= 8, (
            f"[J1.S4] Expected layers <= 8, got {b4['layers']}"
        )
        assert _get_source_sha256(client, pid, "J1.S4") == source_sha_v1, (
            "[J1.S4] source.png bytes changed across layers resume!"
        )

        # Step 5: Follow-up edit switching frame_shape & pack_theme
        _, b5 = _post_sse(
            client,
            f"/api/projects/{pid}/edit/stream",
            label="J1.S5 edit frame and palette",
            json_body={
                "edit_prompt": "Switch to a scalloped frame with Midnight_Gold cardstock palette",
            },
        )
        _assert_certified_bundle(b5, "J1.S5", expected_version=5)
        spec_v5 = b5["spec"]
        assert spec_v5.get("frame_shape") == "scalloped", (
            f"[J1.S5] Expected frame_shape='scalloped', got {spec_v5.get('frame_shape')!r}"
        )
        assert spec_v5.get("pack_theme") == "Midnight_Gold", (
            f"[J1.S5] Expected pack_theme='Midnight_Gold', got {spec_v5.get('pack_theme')!r}"
        )

        # Step 6: Revert route check (known gap) + download integrity (bundle.zip & SVG XML)
        revert_resp = client.post(f"/api/projects/{pid}/revert")
        assert revert_resp.status_code in (404, 405), (
            f"[J1.S6] Unexpected /revert status: HTTP {revert_resp.status_code}"
        )

        zip_resp = client.get(f"/api/projects/{pid}/files/bundle.zip")
        assert zip_resp.status_code == 200, (
            f"[J1.S6] Failed downloading bundle.zip: HTTP {zip_resp.status_code}"
        )
        with zipfile.ZipFile(io.BytesIO(zip_resp.content), "r") as zf:
            names = set(zf.namelist())
            assert "cricut_joy_xtra.svg" in names, (
                f"[J1.S6] bundle.zip missing cricut_joy_xtra.svg; found {sorted(names)}"
            )
            assert "CRICUT_INSTRUCTIONS.txt" in names, (
                f"[J1.S6] bundle.zip missing CRICUT_INSTRUCTIONS.txt; found {sorted(names)}"
            )
            bad_member = zf.testzip()
            assert bad_member is None, f"[J1.S6] Corrupt member in bundle.zip: {bad_member}"

        svg_resp = client.get(f"/api/projects/{pid}/files/cricut_joy_xtra.svg")
        assert svg_resp.status_code == 200, (
            f"[J1.S6] Failed downloading cricut_joy_xtra.svg: HTTP {svg_resp.status_code}"
        )
        _assert_valid_svg_xml(svg_resp.content, "J1.S6")

    elapsed = time.perf_counter() - t0
    return {
        "journey": "Journey 1 (Book-to-Movie 6-Step + Mocked Swarm)",
        "status": "PASS",
        "elapsed_s": round(elapsed, 2),
        "project_id": pid,
        "swarm_calls": len(call_log),
        "revert_status": revert_resp.status_code,
        "notes": f"Known gap verified: POST /api/projects/{{id}}/revert -> HTTP {revert_resp.status_code} (no revert route).",
    }


def run_journey_2(client: TestClient) -> Dict[str, Any]:
    """Journey 2 — 5-Step Converter Switching & Die-Cut -> Ornament + Welded Banner Evolution."""
    t0 = time.perf_counter()

    # Step 1: Generate diecut_cake_topper with v8_peel_hardened
    _, b1 = _post_sse(
        client,
        "/api/generate/stream",
        label="J2.S1 generate cake topper",
        data={
            "sample_id": "astronaut_rocket",
            "prompt": "6in die-cut cake topper of a cute astronaut waving next to a retro rocket and stars",
            "mode": "diecut_cake_topper",
            "size_preset": "6in",
            "frame_shape": "none",
            "filigree_style": "none",
            "pack_theme": "Custom_72_Swatch",
            "max_layers": "10",
            "converter_id": "v8_peel_hardened",
            "swarm_personas": "3",
            "medium_autonomy": "true",
            "max_orchestration_rounds": "2",
        },
    )
    _assert_certified_bundle(b1, "J2.S1", expected_version=1)
    pid = str(b1["project_id"])
    source_sha_v1 = _get_source_sha256(client, pid, "J2.S1")

    # Step 2: Reconvert switching v8_peel_hardened -> ornate_interior
    _, b2 = _post_sse(
        client,
        f"/api/projects/{pid}/reconvert/stream",
        label="J2.S2 reconvert ornate_interior",
        json_body={
            "converter_id": "ornate_interior",
            "mode": "diecut_cake_topper",
            "size_preset": "6in",
            "frame_shape": "none",
            "max_layers": 10,
        },
    )
    _assert_certified_bundle(b2, "J2.S2", expected_version=2)
    assert b2["spec"].get("converter_id") == "ornate_interior", (
        f"[J2.S2] Expected converter_id='ornate_interior', got {b2['spec'].get('converter_id')!r}"
    )
    assert _get_source_sha256(client, pid, "J2.S2") == source_sha_v1, (
        "[J2.S2] source.png bytes changed across reconvert!"
    )

    # Step 3: Edit -> hanging ornament loop + custom text banner 'NOVA 9'
    _, b3 = _post_sse(
        client,
        f"/api/projects/{pid}/edit/stream",
        label="J2.S3 edit to ornament + NOVA 9",
        json_body={
            "edit_prompt": "Add a hanging ornament loop and custom text banner 'NOVA 9'",
        },
    )
    _assert_certified_bundle(b3, "J2.S3", expected_version=3)
    assert b3["spec"].get("mode") == "diecut_ornament", (
        f"[J2.S3] Expected mode='diecut_ornament', got {b3['spec'].get('mode')!r}"
    )
    assert b3["spec"].get("custom_text") == "NOVA 9", (
        f"[J2.S3] Expected custom_text='NOVA 9', got {b3['spec'].get('custom_text')!r}"
    )
    svg_resp = client.get(f"/api/projects/{pid}/files/cricut_joy_xtra.svg")
    assert svg_resp.status_code == 200, (
        f"[J2.S3] Failed fetching cricut_joy_xtra.svg: HTTP {svg_resp.status_code}"
    )
    svg_root = _assert_valid_svg_xml(svg_resp.content, "J2.S3")
    svg_text = svg_resp.content.decode("utf-8", errors="ignore")
    # Welded banner text and ornament loop are rendered as cut SVG paths/groups (not raw <text>)
    path_count = sum(1 for el in svg_root.iter() if el.tag.lower().endswith("path"))
    assert path_count > 0, "[J2.S3] Ornament SVG contains zero <path> elements."
    has_ornament_or_banner_marker = any(
        tok in svg_text.lower() for tok in ("ornament", "nova", "banner", "eyelet", "layer")
    )
    assert has_ornament_or_banner_marker, (
        "[J2.S3] Ornament SVG missing expected layer/ornament/banner markers."
    )

    # Step 4: Non-streaming recolor swapping 1 valid layer swatch
    target_swatch = b3["swatches"][0]
    target_idx = int(target_swatch["layer_idx"])
    cur_hex = str(target_swatch["swatch_hex"]).upper()
    new_hex = _pick_distinct_hex(cur_hex, set())

    r4 = client.post(
        f"/api/projects/{pid}/recolor-layers",
        json={
            "layer_color_overrides": {str(target_idx): new_hex},
            "clear_all": False,
        },
    )
    assert r4.status_code == 200, (
        f"[J2.S4] Expected HTTP 200 from recolor-layers, got {r4.status_code}: {r4.text[:300]}"
    )
    b4 = r4.json()
    _assert_certified_bundle(b4, "J2.S4", expected_version=4)
    swatch_map_v4 = {int(s["layer_idx"]): str(s["swatch_hex"]).upper() for s in b4["swatches"]}
    assert swatch_map_v4.get(target_idx) == new_hex, (
        f"[J2.S4] Layer {target_idx} expected {new_hex}, got {swatch_map_v4.get(target_idx)}"
    )

    # Step 5: Clear all overrides
    r5 = client.post(
        f"/api/projects/{pid}/recolor-layers",
        json={
            "layer_color_overrides": {},
            "clear_all": True,
        },
    )
    assert r5.status_code == 200, (
        f"[J2.S5] Expected HTTP 200 from recolor-layers clear_all, got {r5.status_code}: {r5.text[:300]}"
    )
    b5 = r5.json()
    _assert_certified_bundle(b5, "J2.S5", expected_version=5)

    elapsed = time.perf_counter() - t0
    return {
        "journey": "Journey 2 (Converter Switch & Die-Cut -> Ornament + NOVA 9)",
        "status": "PASS",
        "elapsed_s": round(elapsed, 2),
        "project_id": pid,
        "svg_paths": path_count,
    }


def run_journey_3(client: TestClient, project_id: str) -> Dict[str, Any]:
    """Journey 3 — Guardrail & Error-Recovery Invariants During Iteration."""
    t0 = time.perf_counter()

    m_before_resp = client.get(f"/api/projects/{project_id}/files/manifest.json")
    assert m_before_resp.status_code == 200, (
        f"[J3] Failed reading manifest.json before checks: HTTP {m_before_resp.status_code}"
    )
    manifest_before_bytes = m_before_resp.content
    manifest_before = json.loads(manifest_before_bytes.decode("utf-8"))
    _assert_certified_bundle(manifest_before, "J3.before")
    old_spec = manifest_before["spec"]
    layer_count = int(manifest_before["layers"])

    # 1. resume/stream from 'layers' changing w_mm/h_mm (delta > 0.1) -> 400
    r1 = client.post(
        f"/api/projects/{project_id}/resume/stream",
        json={
            "resume_from": "layers",
            "w_mm": float(old_spec["w_mm"]) + 10.0,
            "h_mm": float(old_spec["h_mm"]) + 10.0,
        },
    )
    assert r1.status_code == 400, f"[J3.1] Expected 400 for dim change on layers, got {r1.status_code}: {r1.text}"

    # 2. resume/stream from 'layers' passing iterative_notes -> 400
    r2 = client.post(
        f"/api/projects/{project_id}/resume/stream",
        json={
            "resume_from": "layers",
            "iterative_notes": "Should fail",
        },
    )
    assert r2.status_code == 400, f"[J3.2] Expected 400 for iterative_notes on layers, got {r2.status_code}: {r2.text}"

    # 3. resume/stream with swarm_personas=True -> 400
    r3 = client.post(
        f"/api/projects/{project_id}/resume/stream",
        json={
            "resume_from": "layers",
            "swarm_personas": True,
        },
    )
    assert r3.status_code == 400, f"[J3.3] Expected 400 for swarm_personas=True on resume/stream, got {r3.status_code}"

    # 4. edit/stream with swarm_personas=True -> 400
    r4 = client.post(
        f"/api/projects/{project_id}/edit/stream",
        json={
            "edit_prompt": "Switch to a scalloped frame",
            "swarm_personas": True,
        },
    )
    assert r4.status_code == 400, f"[J3.4] Expected 400 for swarm_personas=True on edit/stream, got {r4.status_code}"

    # 5. reconvert/stream with swarm_personas=True -> 400
    r5 = client.post(
        f"/api/projects/{project_id}/reconvert/stream",
        json={
            "converter_id": "v8_peel_hardened",
            "mode": str(old_spec["mode"]),
            "swarm_personas": True,
        },
    )
    assert r5.status_code == 400, f"[J3.5] Expected 400 for swarm_personas=True on reconvert/stream, got {r5.status_code}"

    # 6. recolor-layers with out-of-range layer indices -> 400
    r6a = client.post(
        f"/api/projects/{project_id}/recolor-layers",
        json={"layer_color_overrides": {"99": "#FF0000"}, "clear_all": False},
    )
    assert r6a.status_code == 400, f"[J3.6a] Expected 400 for layer index 99, got {r6a.status_code}"

    if layer_count < 13:
        r6b = client.post(
            f"/api/projects/{project_id}/recolor-layers",
            json={"layer_color_overrides": {"12": "#FF0000"}, "clear_all": False},
        )
        assert r6b.status_code == 400, (
            f"[J3.6b] Expected 400 for layer index 12 (layer_count={layer_count}), got {r6b.status_code}"
        )

    # 7. recolor-layers with empty overrides and clear_all=False -> 400
    r7 = client.post(
        f"/api/projects/{project_id}/recolor-layers",
        json={"layer_color_overrides": {}, "clear_all": False},
    )
    assert r7.status_code == 400, f"[J3.7] Expected 400 for empty overrides, got {r7.status_code}"

    # Verify manifest.json is byte-for-byte untouched and still 10/10 PASS
    m_after_resp = client.get(f"/api/projects/{project_id}/files/manifest.json")
    assert m_after_resp.status_code == 200, (
        f"[J3.after] Failed reading manifest.json after checks: HTTP {m_after_resp.status_code}"
    )
    assert m_after_resp.content == manifest_before_bytes, (
        "[J3.after] manifest.json was modified by rejected guardrail requests!"
    )
    manifest_after = json.loads(m_after_resp.content.decode("utf-8"))
    _assert_certified_bundle(manifest_after, "J3.after", expected_version=int(manifest_before["version"]))

    elapsed = time.perf_counter() - t0
    return {
        "journey": "Journey 3 (Guardrail & Error-Recovery Invariants)",
        "status": "PASS",
        "elapsed_s": round(elapsed, 2),
        "project_id": project_id,
        "checks": 8 if layer_count < 13 else 7,
    }


def run_journey_4_live(client: TestClient) -> Dict[str, Any]:
    """Journey 4 — Live Gemini multi-step iterative smoke (gated by --live and env key)."""
    api_key = resolve_env_gemini_api_key()
    if not api_key:
        return {
            "journey": "Journey 4 (Live Gemini Smoke)",
            "status": "SKIP",
            "elapsed_s": 0.0,
            "notes": "No Gemini API key configured in environment; skipped cleanly.",
        }

    t0 = time.perf_counter()
    _, b1 = _post_sse(
        client,
        "/api/generate/stream",
        label="J4.S1 live generate",
        data={
            "sample_id": "mountain_cabin",
            "prompt": "5x7 shadowbox with arch frame of an autumn mountain cabin by a lake",
            "mode": "shadowbox_framed",
            "size_preset": "5x7",
            "frame_shape": "arch",
            "converter_id": "semantic_adaptation",
            "swarm_personas": "2",
            "medium_autonomy": "true",
            "max_orchestration_rounds": "2",
            "use_semantic_adaptation": "true",
            "max_layers": "10",
        },
    )
    _assert_certified_bundle(b1, "J4.S1", expected_version=1)
    pid = str(b1["project_id"])

    _, b2 = _post_sse(
        client,
        f"/api/projects/{pid}/resume/stream",
        label="J4.S2 live resume layers",
        json_body={
            "resume_from": "layers",
            "max_layers": 8,
        },
    )
    _assert_certified_bundle(b2, "J4.S2", expected_version=2)
    assert int(b2["layers"]) <= 8, f"[J4.S2] Expected layers <= 8, got {b2['layers']}"

    elapsed = time.perf_counter() - t0
    return {
        "journey": "Journey 4 (Live Gemini Smoke)",
        "status": "PASS",
        "elapsed_s": round(elapsed, 2),
        "project_id": pid,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="E2E tests for multi-step iterative Cardstock Studio flows.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Also run Journey 4 live Gemini smoke if an API key is configured in environment.",
    )
    args = parser.parse_args(argv)

    t_total = time.perf_counter()
    results: List[Dict[str, Any]] = []
    orig_projects_dir = server_app.PROJECTS_DIR

    with tempfile.TemporaryDirectory(prefix="cardstock_iter_e2e_") as temp_dir:
        server_app.PROJECTS_DIR = Path(temp_dir)
        try:
            with TestClient(server_app.app) as client:
                t_j = time.perf_counter()
                try:
                    r1 = run_journey_1(client)
                    results.append(r1)
                    print(f"[PASS] {r1['journey']} ({r1['elapsed_s']:.2f}s) | {r1['notes']}")
                except Exception as exc:
                    elapsed_j = round(time.perf_counter() - t_j, 2)
                    results.append({
                        "journey": "Journey 1 (Book-to-Movie 6-Step + Mocked Swarm)",
                        "status": "FAIL",
                        "elapsed_s": elapsed_j,
                        "error": str(exc),
                    })
                    print(f"[FAIL] Journey 1 (Book-to-Movie 6-Step + Mocked Swarm) ({elapsed_j:.2f}s) | {exc}")

                j2_pid: Optional[str] = None
                t_j = time.perf_counter()
                try:
                    r2 = run_journey_2(client)
                    j2_pid = str(r2["project_id"])
                    results.append(r2)
                    print(f"[PASS] {r2['journey']} ({r2['elapsed_s']:.2f}s) | svg_paths={r2['svg_paths']}")
                except Exception as exc:
                    elapsed_j = round(time.perf_counter() - t_j, 2)
                    results.append({
                        "journey": "Journey 2 (Converter Switch & Die-Cut -> Ornament + NOVA 9)",
                        "status": "FAIL",
                        "elapsed_s": elapsed_j,
                        "error": str(exc),
                    })
                    print(f"[FAIL] Journey 2 (Converter Switch & Die-Cut -> Ornament + NOVA 9) ({elapsed_j:.2f}s) | {exc}")

                if j2_pid:
                    t_j = time.perf_counter()
                    try:
                        r3 = run_journey_3(client, j2_pid)
                        results.append(r3)
                        print(f"[PASS] {r3['journey']} ({r3['elapsed_s']:.2f}s) | checks={r3['checks']}")
                    except Exception as exc:
                        elapsed_j = round(time.perf_counter() - t_j, 2)
                        results.append({
                            "journey": "Journey 3 (Guardrail & Error-Recovery Invariants)",
                            "status": "FAIL",
                            "elapsed_s": elapsed_j,
                            "error": str(exc),
                        })
                        print(f"[FAIL] Journey 3 (Guardrail & Error-Recovery Invariants) ({elapsed_j:.2f}s) | {exc}")
                else:
                    results.append({
                        "journey": "Journey 3 (Guardrail & Error-Recovery Invariants)",
                        "status": "SKIP",
                        "elapsed_s": 0.0,
                        "notes": "Skipped because Journey 2 did not produce a certified project_id.",
                    })
                    print("[SKIP] Journey 3 (Guardrail & Error-Recovery Invariants) — Journey 2 failed.")

                if args.live:
                    t_j = time.perf_counter()
                    try:
                        r4 = run_journey_4_live(client)
                        results.append(r4)
                        print(f"[{r4['status']}] {r4['journey']} ({r4['elapsed_s']:.2f}s)")
                    except Exception as exc:
                        elapsed_j = round(time.perf_counter() - t_j, 2)
                        results.append({
                            "journey": "Journey 4 (Live Gemini Smoke)",
                            "status": "FAIL",
                            "elapsed_s": elapsed_j,
                            "error": str(exc),
                        })
                        print(f"[FAIL] Journey 4 (Live Gemini Smoke) ({elapsed_j:.2f}s) | {exc}")
                else:
                    print("[SKIP] Journey 4 (Live Gemini Smoke) — pass --live to enable.")
        finally:
            server_app.PROJECTS_DIR = orig_projects_dir

    total_s = time.perf_counter() - t_total
    passed = sum(1 for r in results if r["status"] == "PASS")
    skipped = sum(1 for r in results if r["status"] == "SKIP")
    failed = sum(1 for r in results if r["status"] == "FAIL")
    print(
        f"\nSUMMARY: {passed} passed, {skipped} skipped, {failed} failed "
        f"in {total_s:.2f}s (hermetic PROJECTS_DIR restored)."
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
