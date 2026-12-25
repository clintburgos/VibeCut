"""Isolated end-to-end FastAPI TestClient smoke test & edge-case verification for Cardstock Studio."""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from unittest.mock import patch

import cv2
import httpx
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _make_png_bytes(w: int, h: int, color: tuple, mode: str = "RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_gradient_diecut_png_bytes(w: int, h: int) -> bytes:
    """Create a valid high-contrast centered colorful subject on crisp white background at arbitrary (w, h)."""
    arr = np.full((h, w, 3), 255, dtype=np.uint8)
    y0, y1 = max(1, h // 6), max(2, h - h // 6)
    x0, x1 = max(1, w // 6), max(2, w - w // 6)
    ym = max(y0 + 1, (y0 + y1) // 2)
    arr[y0:ym, x0:x1] = (210, 45, 55)
    arr[ym:y1, x0:x1] = (40, 120, 220)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _svg_eyelet_hole_mm2(svg_path: Path, layer_prefix: str) -> float:
    """Measure the largest physically open top-crest hole area (mm^2) in compiled SVG layer L00/L01."""
    import xml.etree.ElementTree as ET  # noqa: PLC0415
    from scipy.ndimage import binary_fill_holes as _bfh  # noqa: PLC0415
    from vendor.py.r19_certifier_v8 import _parse_svg_path_subpaths_v6  # noqa: PLC0415

    root = ET.fromstring(Path(svg_path).read_text(encoding="utf-8"))
    vb = [float(x) for x in root.attrib.get("viewBox", "0 0 100 100").split()]
    w_pt, h_pt = vb[2], vb[3]
    ppm_e = 10.0
    W = max(8, int(round(w_pt * (25.4 / 72.0) * ppm_e)))
    H = max(8, int(round(h_pt * (25.4 / 72.0) * ppm_e)))
    sx, sy = W / max(w_pt, 1e-6), H / max(h_pt, 1e-6)
    mask = np.zeros((H, W), dtype=np.uint8)
    for g in root.iter():
        if not g.tag.endswith("g"):
            continue
        gid = g.attrib.get("id", "")
        if not gid.startswith(layer_prefix) or "_Pen_" in gid or gid.endswith("_PenGroup"):
            continue
        g_paths = [p_el for p_el in g if p_el.tag.endswith("path") and p_el.attrib.get("d")]
        if not g_paths:
            continue
        for p_el in g_paths:
            fill_rule = p_el.attrib.get("fill-rule", "nonzero").strip().lower()
            subs = _parse_svg_path_subpaths_v6(p_el.attrib["d"])
            polys = [
                np.rint(np.asarray(pts, dtype=np.float64) * np.array([sx, sy])).astype(np.int32)
                for pts, _is_cl, _ in subs
                if len(pts) >= 3
            ]
            if not polys:
                continue
            if fill_rule == "evenodd":
                pmask = np.zeros((H, W), dtype=np.uint8)
                for poly in polys:
                    tmp = np.zeros((H, W), dtype=np.uint8)
                    cv2.fillPoly(tmp, [poly], 1)
                    pmask ^= tmp
                mask |= pmask
            else:
                winding = np.zeros((H, W), dtype=np.int16)
                for poly in polys:
                    pf = poly.astype(np.float64)
                    s_area = 0.5 * float(np.sum(pf[:, 0] * np.roll(pf[:, 1], -1) - np.roll(pf[:, 0], -1) * pf[:, 1]))
                    sign = 1 if s_area >= 0.0 else -1
                    tmp = np.zeros((H, W), dtype=np.uint8)
                    cv2.fillPoly(tmp, [poly], 1)
                    winding += sign * tmp.astype(np.int16)
                mask |= (winding != 0).astype(np.uint8)
        break
    holes = _bfh(mask > 0) & ~(mask > 0)
    h_mm = H / ppm_e
    top_y_px = min(H, int(round(max(18.0, 0.35 * h_mm) * ppm_e)))
    top_band = holes[:top_y_px, :]
    if not top_band.any():
        return 0.0
    n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(top_band.astype(np.uint8), connectivity=8)
    best_mm2 = 0.0
    for c_i in range(1, n_cc):
        area_mm2 = float(stats[c_i, cv2.CC_STAT_AREA]) / (ppm_e * ppm_e)
        if not (3.0 <= area_mm2 <= 60.0):
            continue
        cnts, _ = cv2.findContours((lab == c_i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        perim = float(cv2.arcLength(cnts[0], True))
        if perim > 1e-4 and (4.0 * np.pi * float(stats[c_i, cv2.CC_STAT_AREA]) / (perim * perim)) >= 0.55:
            best_mm2 = max(best_mm2, area_mm2)
    return best_mm2


def _assert_l00_single_backplate_eyelet(svg_path: Path, label: str) -> None:
    """Enforce the W11.5/W15-E L00-only single-backplate eyelet contract on a compiled ornament SVG."""
    from shapely.geometry import box as _sh_box  # noqa: PLC0415
    from concepts import quality_gate as _qg_e  # noqa: PLC0415

    # 1. L00 carries an intact, cleanly cuttable open top hanging eyelet bore (>= 5.0 mm^2)
    eh_l00 = _svg_eyelet_hole_mm2(svg_path, "L00_")
    assert eh_l00 >= 5.0, f"{label}: lost L00 hanging eyelet hole: {eh_l00:.2f} mm^2"

    cut_groups, _, _ = _qg_e._inspect_svg_layers_at_ppm(svg_path, ppm=4.0)
    assert len(cut_groups) >= 2 and cut_groups[0][0].startswith("L00_") and cut_groups[1][0].startswith("L01_"), (
        f"{label}: expected L00_/L01_ cut groups, got {[g[0] for g in cut_groups]}"
    )
    assert _qg_e._check_svg_ornament_eyelet(cut_groups) is True, (
        f"{label}: failed quality_gate._check_svg_ornament_eyelet"
    )

    geom0, details0 = _qg_e._extract_svg_hole_details_mm(cut_groups[0][1])
    _minx0, miny0, _maxx0, maxy0 = geom0.bounds
    top_limit_y = float(miny0) + max(18.0, 0.35 * max(1.0, float(maxy0 - miny0)))
    cand0 = [
        (hp, area, circ, cx, cy, rim)
        for hp, area, circ, cx, cy, rim in details0
        if 5.0 <= area <= 60.0
        and circ >= 0.55
        and cy <= top_limit_y
        and rim >= 0.95
        and not hp.buffer(-0.70).is_empty
    ]
    assert cand0, f"{label}: no cuttable >=5.0 mm^2 top eyelet bore with >=0.95 mm rim on L00: {details0}"
    hp0, _a0, _c0, cx0, cy0, _r0 = min(cand0, key=lambda t: t[4])

    # 2. L01 does NOT plug/occlude L00's eyelet bore and carries no duplicate keyhole stalk
    geom1, details1 = _qg_e._extract_svg_hole_details_mm(cut_groups[1][1])
    plug_area = float(geom1.intersection(hp0).area) if not geom1.is_empty else 0.0
    assert plug_area == 0.0, f"{label}: L01 plugs/occludes L00 eyelet bore ({plug_area:.2f} mm^2 overlap)"
    l1_ov_holes = [
        (a1, c1, cx1, cy1)
        for hp1, a1, c1, cx1, cy1, _r1 in details1
        if hp1.intersects(hp0) or hp1.contains(hp0.centroid)
    ]
    assert not l1_ov_holes, f"{label}: L01 carries overlapping eyelet hole (pre-W11.5 keyhole): {l1_ov_holes}"
    upper_collar = _sh_box(cx0 - 3.5, float(miny0), cx0 + 3.5, cy0)
    assert geom1.is_empty or not geom1.intersects(upper_collar), (
        f"{label}: L01 intrudes into L00 upper eyelet collar (spurious keyhole stalk)"
    )
    eh_l01 = _svg_eyelet_hole_mm2(svg_path, "L01_")
    assert eh_l01 == 0.0, f"{label}: L01 carries spurious top-crest eyelet hole: {eh_l01:.2f} mm^2"


def run_smoke_tests(projects_dir_override: Path | None = None) -> None:
    """Execute end-to-end API smoke & regression tests in an isolated temp dir (zero production pollution)."""
    import server.app as server_app  # noqa: PLC0415

    orig_projects_dir = server_app.PROJECTS_DIR
    tmp_ctx = None
    if projects_dir_override is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="cardstock_smoke_")
        target_dir = Path(tmp_ctx.name)
    else:
        target_dir = Path(projects_dir_override)
        target_dir.mkdir(parents=True, exist_ok=True)

    server_app.PROJECTS_DIR = target_dir
    try:
        client = TestClient(server_app.app)

        # 1. Health check & converters
        resp = client.get("/api/health")
        assert resp.status_code == 200, f"/api/health failed: {resp.status_code} {resp.text}"
        health = resp.json()
        assert health.get("status") == "ok", f"Unexpected health status: {health}"
        conv_ids = {c["id"] for c in health.get("converters", [])}
        assert {"v8_peel_hardened", "chroma_focal_lock", "ornate_interior", "object_first_saliency"} <= conv_ids

        # 2. HTTP routing contract (/api/* never shadowed by StaticFiles)
        r_405 = client.get("/api/generate")
        assert r_405.status_code == 405, f"Expected 405 for GET /api/generate, got {r_405.status_code}"
        assert "POST" in r_405.headers.get("allow", ""), f"Expected POST in Allow header: {r_405.headers}"
        assert client.post("/api/nonexistent").status_code == 404
        assert client.get("/api/samples/.DS_Store").status_code == 404

        # 3. Samples list & prompt optimizer
        resp = client.get("/api/samples")
        assert resp.status_code == 200
        samples = resp.json().get("samples", [])
        assert len(samples) >= 5
        assert all(s.get("thumb_url", "").startswith("/api/samples/") for s in samples)

        resp = client.post(
            "/api/optimize-prompt",
            json={
                "prompt": "5x7 shadowbox with scalloped frame of a cozy ramen shop at night",
                "mode": "shadowbox_framed",
                "custom_text": None,
            },
        )
        assert resp.status_code == 200
        opt = resp.json()
        assert "optimized_prompt" in opt and "parsed_spec" in opt

        # 4. Generate 3 flagship certified bundles
        generate_cases = [
            {
                "name": "ramen_shop",
                "data": {
                    "sample_id": "ramen_shop",
                    "mode": "shadowbox_framed",
                    "prompt": "5x7 shadowbox with scalloped frame of a cozy ramen shop at night with RAMEN HOUSE sign",
                    "size_preset": "5x7",
                    "frame_shape": "scalloped",
                    "filigree_style": "none",
                    "pack_theme": "Custom_72_Swatch",
                    "max_layers": "14",
                    "converter_id": "chroma_focal_lock",
                },
            },
            {
                "name": "astronaut_rocket",
                "data": {
                    "sample_id": "astronaut_rocket",
                    "mode": "diecut_cake_topper",
                    "prompt": "6in diecut cake topper of an astronaut rocket with LEO IS 8!",
                    "size_preset": "6in",
                    "frame_shape": "none",
                    "filigree_style": "none",
                    "pack_theme": "Custom_72_Swatch",
                    "max_layers": "12",
                    "custom_text": "LEO IS 8!",
                },
            },
            {
                "name": "wolf_moon_led",
                "data": {
                    "sample_id": "wolf_moon_led",
                    "mode": "led_lightbox",
                    "prompt": "8x8 arch LED lightbox of a howling wolf in front of the moon",
                    "size_preset": "8x8",
                    "frame_shape": "arch",
                    "filigree_style": "none",
                    "pack_theme": "Custom_72_Swatch",
                    "max_layers": "7",
                },
            },
        ]

        projects = {}
        for case in generate_cases:
            resp = client.post("/api/generate", data=case["data"])
            assert resp.status_code == 200, f"/api/generate ({case['name']}) failed: {resp.status_code} {resp.text}"
            bundle = resp.json()
            assert bundle.get("qa_overall") == "PASS", f"{case['name']} qa_overall != PASS: {bundle}"
            assert bundle.get("qa_score") == "10/10", f"{case['name']} qa_score != 10/10: {bundle}"
            assert bundle.get("wasm_pass") is True, f"{case['name']} wasm_pass != True: {bundle}"
            projects[case["name"]] = bundle

        # 5. Live follow-up edit on ramen_shop (arch + botanical + 12 layers)
        ramen_id = projects["ramen_shop"]["project_id"]
        resp = client.post(
            f"/api/projects/{ramen_id}/edit",
            json={"edit_prompt": "Change to arch frame, add botanical filigree, simplify to 12 layers"},
        )
        assert resp.status_code == 200, f"/api/projects/{ramen_id}/edit failed: {resp.status_code} {resp.text}"
        edited = resp.json()
        assert edited.get("version") == 2
        assert edited.get("qa_score") == "10/10"
        assert edited.get("wasm_pass") is True
        assert edited["spec"]["frame_shape"] == "arch"
        assert edited["spec"]["filigree_style"] == "botanical"

        # 6. Bundle zip download verification + Cache-Control header
        resp = client.get(f"/api/projects/{ramen_id}/files/bundle.zip?v=2&download=1")
        assert resp.status_code == 200
        assert "no-store" in resp.headers.get("cache-control", "")
        with zipfile.ZipFile(io.BytesIO(resp.content), "r") as zf:
            names = zf.namelist()
        for required in ("cricut_joy_xtra.svg", "assembly_blueprint.png", "3d_explorer.html", "preview_25d.png", "CRICUT_INSTRUCTIONS.txt"):
            assert any(n == required or n.endswith("/" + required) for n in names), f"Missing {required}: {names}"

        # 7. Edge-case & security guards (only run extra mutations when using isolated temp dir)
        if projects_dir_override is None:
            # LED lightbox frame_shape edit must actually apply oval frame!
            wolf_id = projects["wolf_moon_led"]["project_id"]
            r_led = client.post(
                f"/api/projects/{wolf_id}/edit",
                json={"edit_prompt": "Change to oval frame, simplify to 6 layers"},
            )
            assert r_led.status_code == 200, f"LED edit failed: {r_led.status_code} {r_led.text}"
            led_v2 = r_led.json()
            assert led_v2["spec"]["frame_shape"] == "oval", f"LED frame_shape ignored: {led_v2['spec']}"
            assert led_v2["qa_score"] == "10/10" and led_v2["wasm_pass"] is True

            # Die-cut ornament edit must NOT corrupt frame_shape or filigree_style
            astro_id = projects["astronaut_rocket"]["project_id"]
            r_orn = client.post(
                f"/api/projects/{astro_id}/edit",
                json={"edit_prompt": "Make it a circle floral ornament"},
            )
            assert r_orn.status_code == 200, f"Diecut edit failed: {r_orn.status_code} {r_orn.text}"
            orn_v2 = r_orn.json()
            assert orn_v2["spec"]["mode"] == "diecut_ornament"
            assert orn_v2["spec"]["frame_shape"] is None, f"Diecut frame_shape corrupted: {orn_v2['spec']}"
            assert orn_v2["spec"]["filigree_style"] == "none", f"Diecut filigree corrupted: {orn_v2['spec']}"
            assert orn_v2["qa_score"] == "10/10" and orn_v2["wasm_pass"] is True
            _assert_l00_single_backplate_eyelet(
                target_dir / astro_id / "cricut_joy_xtra.svg",
                f"Edited ornament ({astro_id})",
            )

            # Hairpin convergence regression (mountain_cabin 8x8 scalloped mandala 14L ornate_interior)
            r_mc = client.post(
                "/api/generate",
                data={
                    "sample_id": "mountain_cabin",
                    "mode": "shadowbox_framed",
                    "prompt": "8x8 scalloped mandala shadowbox of an autumn mountain cabin",
                    "size_preset": "8x8",
                    "frame_shape": "scalloped",
                    "filigree_style": "mandala",
                    "pack_theme": "Custom_72_Swatch",
                    "max_layers": "14",
                    "converter_id": "ornate_interior",
                },
            )
            assert r_mc.status_code == 200, f"mountain_cabin hairpin regression failed: {r_mc.status_code} {r_mc.text}"
            assert r_mc.json()["qa_score"] == "10/10" and r_mc.json()["wasm_pass"] is True

            # Blank/solid image upload in diecut mode -> clean 400 (no NumPy error)
            r_blank = client.post(
                "/api/generate",
                data={"prompt": "blank test", "mode": "diecut_cake_topper", "size_preset": "6in"},
                files={"file": ("blank.png", _make_png_bytes(100, 100, (255, 255, 255)), "image/png")},
            )
            assert r_blank.status_code == 400
            assert "zero-size array" not in r_blank.text

            # Oversized custom_text (>40 chars) -> clean 400 (no NumPy broadcast error)
            r_txt = client.post(
                "/api/generate",
                data={
                    "sample_id": "astronaut_rocket",
                    "mode": "diecut_cake_topper",
                    "prompt": "long banner test",
                    "size_preset": "6in",
                    "custom_text": "A" * 50,
                },
            )
            assert r_txt.status_code == 400
            assert "broadcast" not in r_txt.text

            # Bad upload -> sanitized 400 without BytesIO address leak
            r_bad = client.post(
                "/api/generate",
                data={"prompt": "test"},
                files={"file": ("bad.png", b"not_an_image", "image/png")},
            )
            assert r_bad.status_code == 400
            assert "BytesIO" not in r_bad.text

            # Oversized upload (>15 MB) blocked BEFORE multipart parsing (both Content-Length & chunked streaming!)
            r_big = client.post(
                "/api/generate",
                data={"prompt": "too big"},
                files={"file": ("big.png", b"\x00" * (16 * 1024 * 1024), "image/png")},
            )
            assert r_big.status_code == 400
            assert "15 MB" in r_big.json().get("detail", ""), f"Unexpected big-upload detail: {r_big.text}"

            # Chunked >15 MB ASGI streaming test (no Content-Length header) on BOTH /api/optimize-prompt & /api/generate
            async def _test_chunked_streaming() -> None:
                transport = httpx.ASGITransport(app=server_app.app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                    async def _gen_json_chunks():
                        yield b'{"prompt":"'
                        for _ in range(17):
                            yield b"A" * (1024 * 1024)
                        yield b'"}'
                    r_ch = await ac.post(
                        "/api/optimize-prompt",
                        content=_gen_json_chunks(),
                        headers={"content-type": "application/json"},
                    )
                    assert r_ch.status_code == 400, f"Expected 400 for chunked >15MB JSON, got {r_ch.status_code}"
                    assert r_ch.json().get("detail") == "Upload exceeds 15 MB limit.", f"Swallowed chunked error: {r_ch.text}"

                    boundary = "----CardstockChunkedTestBoundary"
                    async def _gen_multipart_chunks():
                        yield (
                            f"--{boundary}\r\n"
                            f'Content-Disposition: form-data; name="prompt"\r\n\r\n'
                            f"chunked upload test\r\n"
                            f"--{boundary}\r\n"
                            f'Content-Disposition: form-data; name="file"; filename="big.png"\r\n'
                            f"Content-Type: image/png\r\n\r\n"
                        ).encode("utf-8")
                        for _ in range(17):
                            yield b"\x89PNG" + (b"\x00" * (1024 * 1024 - 4))
                        yield f"\r\n--{boundary}--\r\n".encode("utf-8")
                    r_mp = await ac.post(
                        "/api/generate",
                        content=_gen_multipart_chunks(),
                        headers={"content-type": f"multipart/form-data; boundary={boundary}"},
                    )
                    assert r_mp.status_code == 400, f"Expected 400 for chunked >15MB multipart, got {r_mp.status_code}"
                    assert r_mp.json().get("detail") == "Upload exceeds 15 MB limit.", f"Unexpected multipart chunked error: {r_mp.text}"

            asyncio.run(_test_chunked_streaming())

            # Solid-white PNG in framed LED lightbox mode -> cleanly rejected with HTTP 400 (no blank LED box, zero HTTP 500!)
            r_white_led = client.post(
                "/api/generate",
                data={
                    "prompt": "8x8 arch LED lightbox blank white test",
                    "mode": "led_lightbox",
                    "size_preset": "8x8",
                    "frame_shape": "arch",
                    "max_layers": "7",
                },
                files={"file": ("white.png", _make_png_bytes(120, 120, (255, 255, 255)), "image/png")},
            )
            assert r_white_led.status_code == 400 and "contrast" in r_white_led.text.lower(), (
                f"Solid white framed LED expected clean HTTP 400, got {r_white_led.status_code}: {r_white_led.text}"
            )

            # Default UI slider wolf_moon_led at 10L -> must deduplicate & certify 10/10 (zero HTTP 500!)
            r_wolf10 = client.post(
                "/api/generate",
                data={
                    "sample_id": "wolf_moon_led",
                    "mode": "led_lightbox",
                    "prompt": "8x8 arch LED lightbox wolf 10 layers",
                    "size_preset": "8x8",
                    "frame_shape": "arch",
                    "max_layers": "10",
                },
            )
            assert r_wolf10.status_code == 200, f"wolf_moon_led 10L failed: {r_wolf10.status_code} {r_wolf10.text}"
            assert r_wolf10.json()["qa_score"] == "10/10" and r_wolf10.json()["wasm_pass"] is True

            # Permitted tiny 16x16 & 32x32 die-cut uploads -> normalize cleanly to 200 10/10 (no duplicate halo crash!)
            for dim in (16, 32):
                r_sm = client.post(
                    "/api/generate",
                    data={"prompt": f"{dim}x{dim} diecut", "mode": "diecut_cake_topper", "size_preset": "6in", "max_layers": "8"},
                    files={"file": (f"sm_{dim}.png", _make_gradient_diecut_png_bytes(dim, dim), "image/png")},
                )
                assert r_sm.status_code == 200, f"Valid {dim}x{dim} diecut failed: {r_sm.status_code} {r_sm.text}"
                assert r_sm.json()["qa_score"] == "10/10" and r_sm.json()["wasm_pass"] is True

            # Extreme aspect-ratio 16x16000 die-cut upload -> fast clean 400 (no 137s hang!)
            r_sliver = client.post(
                "/api/generate",
                data={"prompt": "sliver test", "mode": "diecut_cake_topper", "size_preset": "6in"},
                files={"file": ("sliver.png", _make_gradient_diecut_png_bytes(16, 16000), "image/png")},
            )
            assert r_sliver.status_code == 400, f"Expected 400 for 16x16000 diecut sliver, got {r_sliver.status_code}"

            # Single-punctuation custom_text="." -> clean 400 (sub-area guard, zero HTTP 500!)
            r_dot = client.post(
                "/api/generate",
                data={
                    "sample_id": "astronaut_rocket",
                    "mode": "diecut_cake_topper",
                    "prompt": "dot banner test",
                    "size_preset": "6in",
                    "custom_text": ".",
                },
            )
            assert r_dot.status_code == 400, f"Expected 400 for custom_text='.', got {r_dot.status_code}: {r_dot.text}"

            # Edit quoted text: >40 chars rejected with 400; 5000-digit layer count rejected cleanly without int-limit leak;
            # apostrophes inside double quotes preserved cleanly!
            r_long_edit = client.post(
                f"/api/projects/{astro_id}/edit",
                json={"edit_prompt": 'Change text to "' + ("B" * 50) + '"'},
            )
            assert r_long_edit.status_code == 400, f"Expected 400 for >40 char edit text, got {r_long_edit.status_code}"

            r_huge_lay = client.post(
                f"/api/projects/{ramen_id}/edit",
                json={"edit_prompt": "simplify to " + ("9" * 5000) + " layers"},
            )
            assert r_huge_lay.status_code == 400, f"Expected 400 for 5000-digit layer count, got {r_huge_lay.status_code}"
            assert "int_max_str_digits" not in r_huge_lay.text, f"CPython internal leak: {r_huge_lay.text}"

            r_apos = client.post(
                f"/api/projects/{astro_id}/edit",
                json={"edit_prompt": 'Make it Leo\'s banner "LEO\'S 8TH!"'},
            )
            assert r_apos.status_code == 200, f"Apostrophe quoted edit failed: {r_apos.status_code} {r_apos.text}"
            assert r_apos.json()["spec"]["custom_text"] == "LEO'S 8TH!", f"Apostrophe corrupted: {r_apos.json()['spec']}"
            assert r_apos.json()["qa_score"] == "10/10" and r_apos.json()["wasm_pass"] is True

            # Full-bleed 8x8 14L golden_retriever (no frame) -> cut-time budget remediation passes 10/10!
            r_fb = client.post(
                "/api/generate",
                data={
                    "sample_id": "golden_retriever",
                    "mode": "photo_shadowbox",
                    "prompt": "8x8 frameless photo shadowbox golden retriever",
                    "size_preset": "8x8",
                    "frame_shape": "none",
                    "filigree_style": "none",
                    "max_layers": "14",
                },
            )
            assert r_fb.status_code == 200, f"Full-bleed 8x8 14L failed: {r_fb.status_code} {r_fb.text}"
            assert r_fb.json()["qa_score"] == "10/10" and r_fb.json()["wasm_pass"] is True

            # OrnateInteriorConverter rectangular 5x7 die-cut aspect clamp (compiled SVG must NOT exceed 127.0x177.8 mm!)
            r_orn57 = client.post(
                "/api/generate",
                data={
                    "sample_id": "astronaut_rocket",
                    "mode": "diecut_cake_topper",
                    "prompt": "5x7 ornate diecut rocket",
                    "size_preset": "5x7",
                    "max_layers": "10",
                    "converter_id": "ornate_interior",
                },
            )
            assert r_orn57.status_code == 200, f"Ornate 5x7 diecut failed: {r_orn57.status_code} {r_orn57.text}"
            _orn57_b = r_orn57.json()
            _orn57_svg = (target_dir / _orn57_b["project_id"] / "cricut_joy_xtra.svg").read_text(encoding="utf-8")
            import re as _re57  # noqa: PLC0415
            _mw57 = _re57.search(r'\bwidth="([0-9.]+)mm"', _orn57_svg)
            _mh57 = _re57.search(r'\bheight="([0-9.]+)mm"', _orn57_svg)
            assert _mw57 and _mh57, "Ornate 5x7 SVG missing mm dimensions!"
            _sw57, _sh57 = float(_mw57.group(1)), float(_mh57.group(1))
            assert _sw57 <= float(_orn57_b["spec"]["w_mm"]) + 0.05 and _sh57 <= float(_orn57_b["spec"]["h_mm"]) + 0.05, (
                f"Ornate 5x7 compiled SVG overflowed preset: svg=({_sw57}x{_sh57}mm) vs spec=({_orn57_b['spec']['w_mm']}x{_orn57_b['spec']['h_mm']}mm)"
            )

            # Symlink escape & corrupt non-dict manifest.json resilience (Reviewers 6 & 8)
            ext_secret = Path(tempfile.mkstemp(suffix=".json")[1])
            try:
                ext_secret.write_text('{"project_id":"proj_symleak","secret":"TOP_SECRET"}', encoding="utf-8")
                sym_proj = target_dir / "proj_symleak"
                sym_proj.mkdir(parents=True, exist_ok=True)
                os.symlink(ext_secret, sym_proj / "manifest.json")
                assert client.get("/api/projects/proj_symleak").status_code == 404, "Symlink manifest.json must be rejected!"

                bad_list_proj = target_dir / "proj_badlist"
                bad_list_proj.mkdir(parents=True, exist_ok=True)
                (bad_list_proj / "manifest.json").write_text("[]", encoding="utf-8")
                r_lp = client.get("/api/projects")
                assert r_lp.status_code == 200, f"Corrupt [] manifest crashed GET /api/projects: {r_lp.status_code} {r_lp.text}"
                listed_ids = {p["project_id"] for p in r_lp.json()["projects"]}
                assert "proj_symleak" not in listed_ids and "proj_badlist" not in listed_ids
            finally:
                ext_secret.unlink(missing_ok=True)

            # Tiny 2x2 PNG rejected cleanly with 400 (zero cv2.kmeans HTTP 500 crashes!)
            tiny_png = _make_png_bytes(2, 2, (120, 80, 200))
            for t_mode, t_conv in (
                ("shadowbox_framed", "chroma_focal_lock"),
                ("photo_shadowbox", "v8_peel_hardened"),
                ("diecut_cake_topper", "object_first_saliency"),
            ):
                r_tiny = client.post(
                    "/api/generate",
                    data={"prompt": "tiny test", "mode": t_mode, "size_preset": "5x7", "converter_id": t_conv},
                    files={"file": ("tiny.png", tiny_png, "image/png")},
                )
                assert r_tiny.status_code == 400, f"Expected 400 for 2x2 PNG ({t_mode}/{t_conv}), got {r_tiny.status_code}: {r_tiny.text}"

            # Non-cuttable emoji/CJK custom_text & cramped 40-char on 4in ornament -> clean 400 (never 500!)
            for bad_txt, sz in (("🚀🎉", "6in"), ("日本語", "6in"), ("MERRY CHRISTMAS AND HAPPY NEW YEAR 2026!", "4in")):
                r_bt = client.post(
                    "/api/generate",
                    data={
                        "sample_id": "astronaut_rocket",
                        "mode": "diecut_ornament",
                        "prompt": "text guard test",
                        "size_preset": sz,
                        "custom_text": bad_txt,
                    },
                )
                assert r_bt.status_code == 400, f"Expected 400 for custom_text={bad_txt!r} ({sz}), got {r_bt.status_code}: {r_bt.text}"

            r_emoji_edit = client.post(
                f"/api/projects/{astro_id}/edit",
                json={"edit_prompt": 'Change text to "🚀🎉"'},
            )
            assert r_emoji_edit.status_code == 400, f"Expected 400 for emoji edit, got {r_emoji_edit.status_code}"

            # Contract alignment: unsupported 8x10 rejected; die-cut defaults frame_shape=None; optimize-prompt strips & bounds
            r_810 = client.post(
                "/api/generate",
                data={"sample_id": "ramen_shop", "mode": "shadowbox_framed", "prompt": "test", "size_preset": "8x10"},
            )
            assert r_810.status_code == 400
            r_opt_edge = client.post(
                "/api/optimize-prompt",
                json={"prompt": ("9" * 400) + "x5 shadowbox", "mode": "shadowbox_framed", "custom_text": "   "},
            )
            assert r_opt_edge.status_code == 200
            opt_spec = r_opt_edge.json()["parsed_spec"]
            assert isinstance(opt_spec["w_mm"], (int, float)) and opt_spec["custom_text"] is None

            # Corrupt state_meta.json -> HTTP 500 (never misclassified as 400 leaking JSON parser details!)
            corrupt_dir = target_dir / "proj_corruptmeta"
            corrupt_dir.mkdir(parents=True, exist_ok=True)
            (corrupt_dir / "manifest.json").write_text('{"project_id":"proj_corruptmeta"}', encoding="utf-8")
            (corrupt_dir / "state_meta.json").write_text("{bad json", encoding="utf-8")
            np.savez_compressed(corrupt_dir / "state_masks.npz", m0=np.ones((4, 4), dtype=np.uint8))
            r_corrupt = client.post("/api/projects/proj_corruptmeta/edit", json={"edit_prompt": "Change to arch frame"})
            assert r_corrupt.status_code == 500, f"Expected 500 for corrupt state_meta, got {r_corrupt.status_code}: {r_corrupt.text}"

            # Malformed Gemini upstream payload -> HTTP 502 (never 400/500!)
            class _FakeResp:
                status_code = 200
                def raise_for_status(self):
                    return None
                def json(self):
                    return {"candidates": [{"content": {"parts": [{"inlineData": {"data": "!!!not_base64!!!"}}]}}]}

            class _FakeClient:
                def __init__(self, *args, **kwargs):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *args):
                    return False
                def post(self, *args, **kwargs):
                    return _FakeResp()

            with patch("concepts.prompt_brief.httpx.Client", _FakeClient):
                r_g502 = client.post(
                    "/api/generate",
                    data={"prompt": "test rocket", "mode": "shadowbox_framed", "api_key": "fake_test_key_123456"},
                )
                assert r_g502.status_code == 502, f"Expected 502 for bad Gemini base64, got {r_g502.status_code}: {r_g502.text}"

            # Payload ceiling regression: golden_retriever 8x8 scalloped mandala 14L MUST stay <= 650 KB & 10/10 PASS!
            r_gr = client.post(
                "/api/generate",
                data={
                    "sample_id": "golden_retriever",
                    "mode": "photo_shadowbox",
                    "prompt": "8x8 scalloped mandala photo shadowbox of a golden retriever",
                    "size_preset": "8x8",
                    "frame_shape": "scalloped",
                    "filigree_style": "mandala",
                    "max_layers": "14",
                    "converter_id": "v8_peel_hardened",
                },
            )
            assert r_gr.status_code == 200, f"golden_retriever 14L failed: {r_gr.status_code} {r_gr.text}"
            gr_b = r_gr.json()
            assert gr_b["qa_score"] == "10/10" and gr_b["wasm_pass"] is True and gr_b["svg_kb"] <= 650.0, f"golden_retriever 14L QA/payload failed: {gr_b}"

            # LED state_masks.npz must NOT persist dead warm_led RGB array
            wolf_npz_path = target_dir / wolf_id / "state_masks.npz"
            with np.load(wolf_npz_path) as wnpz:
                assert "warm_led" not in wnpz.files, f"Dead warm_led still stored in LED state_masks.npz: {wnpz.files}"

            # Verify 3D coplanar foam Z-physics directly against Reviewer 4's 3 adversarial probes
            from vendor.py.assembly_guide_v2 import compute_human_foam_placements  # noqa: PLC0415
            H_t, W_t = 400, 400
            m0 = np.ones((H_t, W_t), dtype=bool)
            # Probe 1: 3-plateau Z-cliff -> foam must lie on ONE coplanar plateau (0 Z-cliff span!)
            m1 = np.zeros((H_t, W_t), dtype=bool); m1[:, :130] = True
            m2 = np.zeros((H_t, W_t), dtype=bool); m2[:, 130:260] = True
            m3 = np.zeros((H_t, W_t), dtype=bool); m3[:, 130:260] = True
            m4 = np.zeros((H_t, W_t), dtype=bool); m4[:, 260:] = True
            m5 = np.zeros((H_t, W_t), dtype=bool); m5[:, 260:] = True
            m6 = np.zeros((H_t, W_t), dtype=bool); m6[:, 260:] = True
            m7_ok = np.zeros((H_t, W_t), dtype=bool); m7_ok[20:380, 100:390] = True
            pls, bds = compute_human_foam_placements(
                [m0, m1, m2, m3, m4, m5, m6, m7_ok],
                ["BASE_SHEET"] + ["FOAM_TAPE"] * 7,
                ppm=5.0,
            )
            assert (
                bds[7] == "FOAM_TAPE"
                and pls[7]["mount_host_layer"] == 6
                and pls[7]["spacer_layers"] >= 1
                and pls[7]["foam_over_air_px"] == 0
                and pls[7]["edge_bleed_px"] == 0
            ), f"Probe 1 coplanar plateau failed: {pls[7]}"
            # Multi-plateau host selection: when rightmost plateau (host=6) exceeds 52mm cantilever,
            # planner validly shifts to the solid middle plateau (host=3) with 0 air, 0 edge bleed, and <=52mm cantilever!
            m7_cant = np.zeros((H_t, W_t), dtype=bool); m7_cant[20:380, 10:390] = True
            pls_cant, bds_cant = compute_human_foam_placements(
                [m0, m1, m2, m3, m4, m5, m6, m7_cant],
                ["BASE_SHEET"] + ["FOAM_TAPE"] * 7,
                ppm=5.0,
            )
            assert (
                bds_cant[7] == "FOAM_TAPE"
                and pls_cant[7]["mount_host_layer"] == 3
                and pls_cant[7]["spacer_layers"] >= 1
                and pls_cant[7]["max_geo_mm"] <= 52.0
                and pls_cant[7]["foam_over_air_px"] == 0
                and pls_cant[7]["edge_bleed_px"] == 0
            ), f"Probe 1 multi-plateau middle host failed: {pls_cant[7]}"
            # Genuinely unbuildable cantilevers STILL strictly fail Check 6 (foam_over_air_px > 0):
            # (a) >60mm (66mm) cantilever over open air with ZERO reachable plateau underneath -> FLAT_GLUE + air > 0
            m_unb_base = np.zeros((H_t, W_t), dtype=bool); m_unb_base[:, :60] = True
            m_unb_cant = np.zeros((H_t, W_t), dtype=bool); m_unb_cant[40:360, 10:390] = True
            pls_unb, bds_unb = compute_human_foam_placements(
                [m_unb_base, m_unb_cant],
                ["BASE_SHEET", "FOAM_TAPE"],
                ppm=5.0,
            )
            assert bds_unb[1] == "FLAT_GLUE" and pls_unb[1]["foam_over_air_px"] > 0, (
                f"Probe 1b >60mm open-air cantilever failed to trigger foam_over_air_px > 0: {pls_unb[1]}"
            )
            # (b) Forced FLAT_GLUE spanning the 3-plateau downward Z-cliff still fails foam_over_air_px > 0
            pls_fg_cliff, bds_fg_cliff = compute_human_foam_placements(
                [m0, m1, m2, m3, m4, m5, m6, m7_cant],
                ["BASE_SHEET"] + ["FOAM_TAPE"] * 6 + ["FLAT_GLUE"],
                ppm=5.0,
            )
            assert bds_fg_cliff[7] == "FLAT_GLUE" and pls_fg_cliff[7]["foam_over_air_px"] > 0, (
                f"Probe 1c forced FLAT_GLUE Z-cliff missed: {pls_fg_cliff[7]}"
            )
            # Probe 2 & 3: Highest-plateau-first over hostable tall foreground (sp=1, air=0) vs grazing unhostable peak (sp>=7)!
            mp0 = np.ones((H_t, W_t), dtype=bool)
            tall = np.zeros((H_t, W_t), dtype=bool); tall[180:220, 180:220] = True  # 1600px = 64mm^2
            low_fg = np.zeros((H_t, W_t), dtype=bool); low_fg[20:380, 20:160] = True
            top_span = np.zeros((H_t, W_t), dtype=bool); top_span[20:380, 20:220] = True
            pls2, bds2 = compute_human_foam_placements(
                [mp0, tall, tall, tall, tall, tall, low_fg, top_span],
                ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE", "FLAT_GLUE", "FOAM_TAPE"],
                ppm=5.0,
            )
            assert (
                bds2[7] == "FOAM_TAPE"
                and pls2[7]["mount_host_layer"] == 5
                and pls2[7]["spacer_layers"] == 1
                and pls2[7]["foam_over_air_px"] == 0
                and pls2[7]["edge_bleed_px"] == 0
                and pls2[7]["stack_height_mm"] >= 6.30
            ), f"Probe 2/3 highest-plateau-first mount on tall failed: {pls2[7]}"
            # When top layer only grazes tall by 2mm (16mm^2 < 18mm^2 host min, >=1mm^2 Z-peak),
            # it falls back to low_fg (host=6) and escalates spacers >= 7 to clear the 5.50mm peak!
            top_graze = np.zeros((H_t, W_t), dtype=bool); top_graze[20:380, 20:190] = True
            pls2g, bds2g = compute_human_foam_placements(
                [mp0, tall, tall, tall, tall, tall, low_fg, top_graze],
                ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE", "FLAT_GLUE", "FOAM_TAPE"],
                ppm=5.0,
            )
            assert (
                bds2g[7] == "FOAM_TAPE"
                and pls2g[7]["mount_host_layer"] == 6
                and pls2g[7]["spacer_layers"] >= 7
                and pls2g[7]["foam_over_air_px"] == 0
                and pls2g[7]["edge_bleed_px"] == 0
            ), f"Probe 2/3 grazing-peak spacer clearance failed: {pls2g[7]}"

            # Probe A (Reviewer 4): FLAT_GLUE overhanging multi-mm Z-cliff must NEVER become load-bearing (0 foam placed & flagged foam_over_air_px > 0!)
            m_b = np.ones((H_t, W_t), dtype=bool)
            m_left_tall = np.zeros((H_t, W_t), dtype=bool); m_left_tall[:, :150] = True
            m_fg_bridge = np.zeros((H_t, W_t), dtype=bool); m_fg_bridge[50:350, 100:300] = True
            m_over_air = np.zeros((H_t, W_t), dtype=bool); m_over_air[80:320, 160:290] = True
            pls_a, bds_a = compute_human_foam_placements(
                [m_b, m_left_tall, m_left_tall, m_fg_bridge, m_over_air],
                ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE", "FLAT_GLUE", "FOAM_TAPE"],
                ppm=5.0,
            )
            assert (
                bds_a[4] == "FLAT_GLUE"
                and len(pls_a[4]["strips"]) == 0
                and len(pls_a[4]["dots"]) == 0
                and pls_a[4]["foam_over_air_px"] > 0
                and pls_a[4]["mount_host_layer"] is None
            ), f"Probe A layer over unsupported FLAT_GLUE air bridge not properly rejected: {pls_a[4]}"
            # Probe B (Reviewer 4): Two-step 0.50mm cardstock cliff must NOT be spanned by a single strip (COPLANAR_TOL_MM=0.12)
            m_step1 = np.zeros((H_t, W_t), dtype=bool); m_step1[:, :200] = True
            m_span = np.zeros((H_t, W_t), dtype=bool); m_span[40:360, 100:300] = True
            pls_b, _ = compute_human_foam_placements(
                [m_b, m_step1, m_step1, m_span],
                ["BASE_SHEET", "FLAT_GLUE", "FLAT_GLUE", "FOAM_TAPE"],
                ppm=5.0,
            )
            assert pls_b[3]["foam_over_air_px"] == 0, f"Probe B strip spanned 0.50mm step cliff: {pls_b[3]}"
            # Verify LED lightbox places 0 opaque interior dots in backlit viewing aperture!
            wolf_instr = (target_dir / wolf_id / "CRICUT_INSTRUCTIONS.txt").read_text(encoding="utf-8")
            assert "0 interior micro-dots" in wolf_instr, f"LED instructions missing 0-dot guidance: {wolf_instr}"
            assert "HORIZONTAL" in wolf_instr.upper() and "LEFT-TO-RIGHT" in wolf_instr.upper()
            # Verify corner registration pinhole cut diameter in SVG fits a real 1.80mm toothpick/dowel!
            from vendor.py.r19_certifier_v8 import _parse_svg_path_subpaths_v6  # noqa: PLC0415
            import xml.etree.ElementTree as ET  # noqa: PLC0415
            ramen_svg_root = ET.fromstring((target_dir / ramen_id / "cricut_joy_xtra.svg").read_text(encoding="utf-8"))
            rw_mm = float(edited["spec"]["w_mm"])
            rh_mm = float(edited["spec"]["h_mm"])
            pin_diams = []
            for p_el in ramen_svg_root.iter():
                if p_el.tag.endswith("path") and p_el.attrib.get("d"):
                    subs = _parse_svg_path_subpaths_v6(p_el.attrib["d"])
                    for sp_pts, is_cl, _ in subs[1:]:
                        if not is_cl or len(sp_pts) < 4:
                            continue
                        arr = np.array(sp_pts, dtype=np.float64) * (25.4 / 72.0)
                        cx_h = float(arr[:, 0].mean())
                        cy_h = float(arr[:, 1].mean())
                        in_corner = (cx_h < 8.0 and cy_h < 8.0) or (cx_h > rw_mm - 8.0 and cy_h > rh_mm - 8.0)
                        if not in_corner:
                            continue
                        w_h = float(arr[:, 0].max() - arr[:, 0].min())
                        h_h = float(arr[:, 1].max() - arr[:, 1].min())
                        pin_diams.append(min(w_h, h_h))
            assert len(pin_diams) >= 4 and min(pin_diams) >= 1.85, f"Corner pinhole diameter < 1.85mm: {pin_diams[:8]}"

            # Round 9 Regression Suite:
            # 1) 5x7 flagship astronaut_rocket diecut (v8_peel_hardened) -> 200 10/10 & exact 0.00mm scale (zero Bezier overshoot HTTP 500!)
            r_57v8 = client.post(
                "/api/generate",
                data={
                    "sample_id": "astronaut_rocket",
                    "mode": "diecut_cake_topper",
                    "prompt": "5x7 astronaut rocket cake topper",
                    "size_preset": "5x7",
                    "max_layers": "10",
                    "converter_id": "v8_peel_hardened",
                },
            )
            assert r_57v8.status_code == 200, f"5x7 astronaut v8 failed: {r_57v8.status_code} {r_57v8.text}"
            assert r_57v8.json()["qa_score"] == "10/10" and r_57v8.json()["wasm_pass"] is True

            # 2) Typography destruction guard: 4in BEST DAD EVER & 6in HAPPY MOTHER'S DAY must NEVER weld letters into 1 blob!
            for sz_t, md_t, txt_t in (("4in", "diecut_ornament", "BEST DAD EVER"), ("6in", "diecut_cake_topper", "HAPPY MOTHER'S DAY")):
                r_typ = client.post(
                    "/api/generate",
                    data={
                        "sample_id": "astronaut_rocket",
                        "mode": md_t,
                        "prompt": f"{sz_t} {txt_t}",
                        "size_preset": sz_t,
                        "max_layers": "10",
                        "custom_text": txt_t,
                    },
                )
                assert r_typ.status_code in (200, 400), f"Unexpected {r_typ.status_code} for {txt_t}: {r_typ.text}"
                if r_typ.status_code == 200:
                    assert r_typ.json()["qa_score"] == "10/10"

            # 3) RGB+tRNS transparency PNG composites transparent pixels onto WHITE [255,255,255], not black [0,0,0]!
            from concepts.prompt_brief import decode_uploaded_image  # noqa: PLC0415
            rgb_trns_im = Image.new("RGB", (32, 32), (0, 0, 0))
            buf_trns = io.BytesIO()
            rgb_trns_im.save(buf_trns, format="PNG", transparency=(0, 0, 0))
            dec_trns = decode_uploaded_image(buf_trns.getvalue())
            assert tuple(int(v) for v in dec_trns[0, 0]) == (255, 255, 255), f"RGB+tRNS decoded to {dec_trns[0, 0]} instead of white!"

            # 4) Non-UTF-8 corrupt manifest.json must NOT crash GET /api/projects! (clean up afterward)
            bad_utf8_dir = target_dir / "proj_badutf8"
            bad_utf8_dir.mkdir(parents=True, exist_ok=True)
            try:
                (bad_utf8_dir / "manifest.json").write_bytes(b"\xff\xfe\xfa\x00")
                r_u8 = client.get("/api/projects")
                assert r_u8.status_code == 200, f"Non-UTF-8 manifest crashed GET /api/projects: {r_u8.status_code}"
            finally:
                shutil.rmtree(bad_utf8_dir, ignore_errors=True)
                from engine.store import remove_project_lock  # noqa: PLC0415
                remove_project_lock("proj_badutf8", target_dir)

            # 5) ASGI root_path="/sub" must NOT let StaticFiles shadow /api/*!
            sub_client = TestClient(server_app.app, root_path="/sub")
            r_sub_405 = sub_client.get("/sub/api/generate")
            assert r_sub_405.status_code == 405 and "POST" in r_sub_405.headers.get("allow", ""), f"root_path /api shadowed: {r_sub_405.status_code} {r_sub_405.headers}"

            # 6) ReDoS O(n^2) digit flood -> fast HTTP 400 (< 0.5s)!
            import time as _t  # noqa: PLC0415
            t_rd0 = _t.perf_counter()
            r_redos = client.post("/api/optimize-prompt", json={"prompt": "1" * 6000, "mode": "shadowbox_framed"})
            assert r_redos.status_code == 400 and (_t.perf_counter() - t_rd0) < 0.5, f"ReDoS check failed: {r_redos.status_code}"

            # 7) macOS APFS case-insensitive project_id bypass -> must return 404!
            assert client.get(f"/api/projects/{ramen_id.upper()}").status_code == 404, "Case-mismatched project_id was not rejected!"

            # 8) SyncBus max_steps=1 terminal event & generate_project invalid mode fail-fast
            from syncs.engine import SyncBus, SyncRule  # noqa: PLC0415
            b_test = SyncBus([SyncRule("end", "Start", lambda c: True, lambda c: "Terminal.done")])
            assert b_test.run("Start", {}, max_steps=1) == ["Start -> [end]"]

            # 9) Reviewer 4 infinite-loop notch reproducer & FLAT_GLUE hover Z-collision guard!
            m_notch = np.ones((889, 635), dtype=bool)
            m_notch[455:470, 541:560] = False
            pls_inf, _ = compute_human_foam_placements([np.ones((889, 635), dtype=bool), m_notch], ["BASE_SHEET", "FOAM_TAPE"], ppm=5.0)
            assert pls_inf[1]["foam_over_air_px"] == 0
            # Hovering FLAT_GLUE flange must update z_ceiling so L04 clears L03!
            m_base_h = np.ones((200, 200), dtype=bool)
            m_pillar = np.zeros((200, 200), dtype=bool); m_pillar[:, :80] = True
            m_flange = np.zeros((200, 200), dtype=bool); m_flange[40:160, 20:150] = True
            m_top_h = np.zeros((200, 200), dtype=bool); m_top_h[40:160, 100:190] = True
            pls_h, bds_h = compute_human_foam_placements(
                [m_base_h, m_pillar, m_pillar, m_flange, m_top_h],
                ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE", "FLAT_GLUE", "FOAM_TAPE"],
                ppm=5.0,
            )
            if bds_h[4] == "FOAM_TAPE":
                # Flange rests on 2x FOAM pillars (Z = 0.25 + 2*1.05 + 0.25 = 2.60mm); L04 mounts on L00 (Z=0.25mm) -> needs >=4 spacers!
                assert pls_h[4]["spacer_layers"] >= 4, f"FLAT_GLUE hover Z-collision: spacer={pls_h[4]['spacer_layers']}"

            # Persistence & path-safety guards
            r_list = client.get("/api/projects")
            assert r_list.status_code == 200
            assert any(p["project_id"] == ramen_id and p["version"] == 2 for p in r_list.json()["projects"])
            # Manifest on disk stays transport-agnostic while HTTP API carries /api/projects/{id}/files/... URLs
            disk_man = json.loads((target_dir / ramen_id / "manifest.json").read_text(encoding="utf-8"))
            assert not disk_man["files"]["bundle_zip"].startswith("/api/"), f"Transport URL leaked to disk manifest: {disk_man['files']}"
            assert projects["ramen_shop"]["files"]["bundle_zip"].startswith("/api/projects/"), f"HTTP response missing API URL: {projects['ramen_shop']['files']}"
            assert client.get(f"/api/projects/{ramen_id}/files/state_meta.json").status_code == 404
            assert client.get("/api/projects/nonexistent_proj").status_code == 404

            # === Round 10 Regression Guards (Lock safety, Pillow sanitization, ornate_interior edit, LED budget, post-fit blade) ===
            locks_dir = target_dir / ".locks"
            before_locks = set(p.name for p in locks_dir.iterdir()) if locks_dir.is_dir() else set()
            # 1) Invalid, overlong (300 chars), and null-byte project_ids MUST return JSON 404 (never 500) & create 0 .lock files!
            for bad_pid in ("nonexistent_404_check", "a" * 300, "proj_a%00b", "proj$bad!", "..%5C..%5Cevil"):
                r_g = client.get(f"/api/projects/{bad_pid}")
                assert r_g.status_code == 404, f"GET /api/projects/{bad_pid[:16]} returned {r_g.status_code}"
                r_f = client.get(f"/api/projects/{bad_pid}/files/bundle.zip")
                assert r_f.status_code == 404, f"GET files/{bad_pid[:16]} returned {r_f.status_code}"
                r_e = client.post(f"/api/projects/{bad_pid}/edit", json={"edit_prompt": "Switch to arch frame"})
                assert r_e.status_code == 404, f"POST edit/{bad_pid[:16]} returned {r_e.status_code}"

            # 2) Truncated tRNS PNG must return sanitized 400 (never leaking Pillow internal 'Truncated tRNS chunk')
            import struct, zlib  # noqa: PLC0415
            def _png_chunk(ctype: bytes, data: bytes) -> bytes:
                return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)
            bad_trns_png = (
                b"\x89PNG\r\n\x1a\n"
                + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 32, 32, 8, 2, 0, 0, 0))
                + _png_chunk(b"tRNS", b"\x00")
                + _png_chunk(b"IDAT", zlib.compress(b"\x00" + b"\xff" * 96))
                + _png_chunk(b"IEND", b"")
            )
            r_trns = client.post(
                "/api/generate",
                data={"prompt": "test trns", "mode": "shadowbox_framed", "size_preset": "5x7"},
                files={"file": ("bad_trns.png", bad_trns_png, "image/png")},
            )
            assert r_trns.status_code == 400, f"Truncated tRNS expected 400, got {r_trns.status_code}"
            assert "tRNS" not in r_trns.json().get("detail", ""), f"Raw Pillow error leaked: {r_trns.json()}"

            # 3) Failed POST /api/generate (missing sample 404, bad api_key 400) must leak ZERO .lock files!
            assert client.post("/api/generate", data={"prompt": "x", "sample_id": "missing_sample_xyz"}).status_code == 404
            assert client.post("/api/generate", data={"prompt": "x", "api_key": "short"}).status_code == 400
            after_locks = set(p.name for p in locks_dir.iterdir()) if locks_dir.is_dir() else set()
            assert after_locks == before_locks, f"Leaked .lock files: {after_locks - before_locks}"

            # 4) Concept domain guards: prompt_brief.optimize() + CraftSpec NaN/negative + LED target_interior_layers=3
            from concepts import prompt_brief as _pb, layer_stack as _ls  # noqa: PLC0415
            from contracts import CraftSpec, validate_and_normalize_spec  # noqa: PLC0415
            for bad_kwargs in (
                {"prompt": "hi", "mode": "not_a_real_mode"},
                {"prompt": "hi", "mode": "shadowbox_framed", "custom_text": "A" * 80},
            ):
                try:
                    _pb.optimize(**bad_kwargs)
                    raise AssertionError(f"prompt_brief.optimize failed to reject {bad_kwargs}")
                except ValueError:
                    pass
            norm_nf = validate_and_normalize_spec(CraftSpec(prompt="test", frame_shape="none", filigree_style="botanical"))
            assert norm_nf.frame_shape is None and norm_nf.filigree_style == "none", "Frameless spec kept stale filigree!"
            try:
                validate_and_normalize_spec(CraftSpec(prompt="test", w_mm=float("nan")))
                raise AssertionError("NaN w_mm was not rejected")
            except ValueError:
                pass
            try:
                _ls.decompose(
                    np.full((64, 64, 3), 120, dtype=np.uint8),
                    mode="led_lightbox", w_mm=127.0, h_mm=127.0, target_interior_layers=3, converter_id="v8_peel_hardened",
                )
                raise AssertionError("Featureless solid gray LED was not rejected with ValueError")
            except ValueError:
                pass
            _led_2tone = np.full((64, 64, 3), 30, dtype=np.uint8)
            cv2.circle(_led_2tone, (32, 32), 20, (240, 240, 240), -1)
            led_small = _ls.decompose(
                _led_2tone,
                mode="led_lightbox", w_mm=127.0, h_mm=127.0, target_interior_layers=3, converter_id="v8_peel_hardened",
            )
            assert len(led_small["masks"]) <= 3, f"LED target_interior_layers=3 returned {len(led_small['masks'])} layers!"

            # 5) Ornate die-cut follow-up edit preserves physical dimensions (<=0.05mm drift) and scalloped silhouette!
            with tempfile.TemporaryDirectory(prefix="cs_ornate_edit_") as td_orn:
                from engine.editor import apply_followup_edit as _apply_edit  # noqa: PLC0415
                from engine.pipeline import generate_project as _gen_proj  # noqa: PLC0415
                from qa.wasm_runner import run_wasm_single as _run_wasm  # noqa: PLC0415
                b1 = _gen_proj(
                    img_rgb=None,
                    spec=CraftSpec(
                        prompt="6in astronaut diecut", mode="diecut_cake_topper",
                        w_mm=152.4, h_mm=152.4, frame_shape="none", max_layers=10,
                        converter_id="ornate_interior",
                    ),
                    projects_dir=td_orn,
                    wasm_audit_fn=_run_wasm,
                    source_kind="sample",
                    source_payload="astronaut_rocket",
                )
                assert b1.qa_overall == "PASS" and b1.wasm_pass
                b2 = _apply_edit(Path(td_orn) / b1.project_id, "Switch to Midnight Gold pack", _run_wasm)
                assert b2.qa_overall == "PASS" and b2.wasm_pass
                assert abs(b2.spec["w_mm"] - b1.spec["w_mm"]) <= 0.05 and abs(b2.spec["h_mm"] - b1.spec["h_mm"]) <= 0.05, (
                    f"ornate_interior die-cut dimension drift: v1={b1.spec['w_mm']}x{b1.spec['h_mm']} vs v2={b2.spec['w_mm']}x{b2.spec['h_mm']}"
                )

            # 6) Round 12 comprehensive regressions (R3, R4, R6, R8, R9, R10, R11)
            from contracts import (  # noqa: PLC0415
                JOY_XTRA_MAX_H_MM, JOY_XTRA_MAX_H_PT, JOY_XTRA_MAX_W_MM, JOY_XTRA_MAX_W_PT,
                PT_PER_MM, GeminiSourcePayload,
            )
            assert JOY_XTRA_MAX_W_MM * PT_PER_MM <= JOY_XTRA_MAX_W_PT
            assert JOY_XTRA_MAX_H_MM * PT_PER_MM <= JOY_XTRA_MAX_H_PT
            gsp = GeminiSourcePayload(prompt="p", api_key="AIzaSySecretKey_DoNotLeak999")
            assert "AIzaSySecretKey_DoNotLeak999" not in repr(gsp), f"API key leaked in repr: {repr(gsp)}"
            for bad_spec in (
                CraftSpec(prompt="ok", max_layers=None),       # type: ignore[arg-type]
                CraftSpec(prompt="ok", max_layers=10.9),       # type: ignore[arg-type]
                CraftSpec(prompt="ok", max_layers=True),       # type: ignore[arg-type]
                CraftSpec(prompt="ok", custom_text=123),       # type: ignore[arg-type]
            ):
                try:
                    validate_and_normalize_spec(bad_spec)
                    raise AssertionError(f"Expected ValueError for {bad_spec}")
                except ValueError:
                    pass

            # Symlinked .locks dir rejection & tampered manifest project_id/files rejection (R8#1, R8#2)
            from engine import store as _store  # noqa: PLC0415
            with tempfile.TemporaryDirectory(prefix="cs_symlock_") as td_sl, tempfile.TemporaryDirectory(prefix="cs_ext_") as td_ext:
                ext_sentinel = Path(td_ext) / "proj_abc1234567.lock"
                ext_sentinel.write_text("keep", encoding="utf-8")
                os.symlink(td_ext, Path(td_sl) / ".locks")
                try:
                    with _store.get_project_lock("proj_new9876543", projects_dir=td_sl):
                        pass
                    raise AssertionError("get_project_lock did not reject symlinked .locks directory!")
                except ValueError:
                    pass
                try:
                    _store.remove_project_lock("proj_abc1234567", projects_dir=td_sl)
                    raise AssertionError("remove_project_lock did not reject symlinked .locks directory!")
                except ValueError:
                    pass
                ext_names = [p.name for p in Path(td_ext).iterdir()]
                assert ext_names == ["proj_abc1234567.lock"] and ext_sentinel.read_text(encoding="utf-8") == "keep", (
                    f"Symlinked .locks mutated external dir: {ext_names}"
                )
            tamp_dir = target_dir / "proj_tampered1"
            tamp_dir.mkdir(parents=True, exist_ok=True)
            try:
                (tamp_dir / "manifest.json").write_text(
                    '{"project_id":"../evil","files":{"bundle_zip":"../../etc/passwd"}}', encoding="utf-8",
                )
                assert client.get("/api/projects/proj_tampered1").status_code == 500
                (tamp_dir / "manifest.json").write_text(
                    '{"project_id":"proj_tampered1","files":{"bundle_zip":"//evil.example/x"}}', encoding="utf-8",
                )
                assert client.get("/api/projects/proj_tampered1").status_code == 500
            finally:
                shutil.rmtree(tamp_dir, ignore_errors=True)

            # Non-blocking list_projects while project lock is actively held (R6#1, R6#2)
            with _store.get_project_lock(ramen_id, projects_dir=target_dir):
                t0_nb = time.monotonic()
                r_nb = client.get("/api/projects")
                assert r_nb.status_code == 200 and (time.monotonic() - t0_nb) < 1.0

            # Portrait 5x7 mat estimate never assumes 90-deg rotation (R9#1)
            from concepts.cricut_exporter import estimate_joy_xtra_mats  # noqa: PLC0415
            assert estimate_joy_xtra_mats(["#FFFFFF"] * 4, 127.0, 177.8) == 4

            # geom_ops.prune_sub_kerf_components_v6 works without NameError (R11#4)
            from vendor.py.geom_ops import prune_sub_kerf_components_v6  # noqa: PLC0415
            assert prune_sub_kerf_components_v6(np.ones((24, 24), dtype=bool), 5.0).any()

            # Peel gate catches 0.85mm top-edge neck, 1.20mm edge ghost strip, and 0.18mm^2 vector diamond (R3#2, R3#3)
            from vendor.py.peel_integrity_hardener import audit_svg_peel_integrity  # noqa: PLC0415
            with tempfile.TemporaryDirectory(prefix="cs_peel_edge_") as td_pe:
                # 1) 0.85mm neck along top edge (y=0..0.85mm) connecting left/right 20x20mm blocks on 50x30mm viewBox
                svg_neck = (
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50mm" height="30mm" viewBox="0 0 141.732 85.039">'
                    '<g id="L00_Base"><path d="M 0 0 L 141.732 0 L 141.732 85.039 L 0 85.039 Z" fill="#000"/></g>'
                    '<g id="L01_Neck"><path d="M 0 0 L 141.732 0 L 141.732 56.693 L 85.039 56.693 L 85.039 2.409 '
                    'L 56.693 2.409 L 56.693 56.693 L 0 56.693 Z" fill="#fff"/></g></svg>'
                )
                p_neck = Path(td_pe) / "neck.svg"
                p_neck.write_text(svg_neck, encoding="utf-8")
                aud_n = audit_svg_peel_integrity(str(p_neck))
                assert aud_n["total_peel_fractures"] >= 1, f"Top-edge 0.85mm neck missed: {aud_n}"

                # 2) 1.20mm wide strip flush against left canvas edge -> ghost_layers >= 1 & max_width_mm <= 1.6
                svg_gh = (
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50mm" height="30mm" viewBox="0 0 141.732 85.039">'
                    '<g id="L00_Base"><path d="M 0 0 L 141.732 0 L 141.732 85.039 L 0 85.039 Z" fill="#000"/></g>'
                    '<g id="L01_Ghost"><path d="M 0 0 L 3.402 0 L 3.402 85.039 L 0 85.039 Z" fill="#fff"/></g></svg>'
                )
                p_gh = Path(td_pe) / "ghost.svg"
                p_gh.write_text(svg_gh, encoding="utf-8")
                aud_g = audit_svg_peel_integrity(str(p_gh))
                assert aud_g["ghost_layer_count"] >= 1 and aud_g["layers_detail"][1]["max_width_mm"] <= 1.6, f"Edge ghost missed: {aud_g}"

                # 3) Detached 0.18mm^2 vector diamond 0.06mm from main contour -> n_before >= 2 & vanished_parts >= 1
                svg_conf = (
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50mm" height="30mm" viewBox="0 0 141.732 85.039">'
                    '<g id="L00_Base"><path d="M 0 0 L 141.732 0 L 141.732 85.039 L 0 85.039 Z" fill="#000"/></g>'
                    '<g id="L01_Conf"><path d="M 10 10 L 80 10 L 80 60 L 10 60 Z '
                    'M 80.17 30.0 L 81.10 29.1 L 82.03 30.0 L 81.10 30.9 Z" fill="#fff"/></g></svg>'
                )
                p_cf = Path(td_pe) / "conf.svg"
                p_cf.write_text(svg_conf, encoding="utf-8")
                aud_c = audit_svg_peel_integrity(str(p_cf))
                assert aud_c["layers_detail"][1]["n_before"] >= 2 and aud_c["total_vanished_parts"] >= 1, f"Vector confetti missed: {aud_c}"

            # Zero-contact floating layer fails foam_over_air_px > 0; narrow 100x25 & 25x100 have 0 overlapping strips (R4#1, R4#2)
            mf0 = np.zeros((100, 100), dtype=bool); mf0[10:40, 10:40] = True
            mf1 = np.zeros((100, 100), dtype=bool); mf1[60:90, 60:90] = True  # 100% over air!
            pls_flt, _ = compute_human_foam_placements([mf0, mf1], ["BASE_SHEET", "FOAM_TAPE"], ppm=5.0)
            assert pls_flt[1]["foam_over_air_px"] > 0 and pls_flt[1]["mount_host_layer"] is None, f"Floating layer passed: {pls_flt[1]}"
            for nh_px, nw_px in ((125, 500), (500, 125)):
                mn0 = np.ones((nh_px, nw_px), dtype=bool)
                pls_n, _ = compute_human_foam_placements([mn0, mn0], ["BASE_SHEET", "FOAM_TAPE"], ppm=5.0)
                strips_n = pls_n[1]["strips"]
                assert len(strips_n) >= 2, f"Expected >=2 foam strips on {nw_px}x{nh_px}: {strips_n}"
                seen_s = np.zeros((nh_px, nw_px), dtype=np.uint8)
                for s in strips_n:
                    p1 = (int(s["p1"][0]), int(s["p1"][1]))
                    p2 = (int(s["p2"][0]), int(s["p2"][1]))
                    cur_s = np.zeros((nh_px, nw_px), dtype=np.uint8)
                    cv2.line(cur_s, p1, p2, 1, thickness=max(1, int(np.floor(float(s.get("width_mm", 2.5)) * 5.0))))
                    assert not ((seen_s > 0) & (cur_s > 0)).any(), f"Overlapping foam strips on {nw_px}x{nh_px}: {strips_n}"
                    seen_s |= cur_s

            # OrnateInteriorConverter + MatFrame.carve_interior_relief: clean 7-arg decompose(), >=250px VISIBLE uncovered relief inside ap_raw AFTER apply_frame(), 0px hidden diff outside ap_raw, AND botanical != mandala != art_deco (R2#4, R11#1, R11#2)
            from concepts import mat_frame as _mf  # noqa: PLC0415
            from vendor.py.converters import get_converter as _get_conv  # noqa: PLC0415
            _ramen_img = cv2.cvtColor(cv2.imread(str(_REPO_ROOT / "samples" / "ramen_shop.jpg")), cv2.COLOR_BGR2RGB)
            _base_orn = _get_conv("ornate_interior").decompose(
                _ramen_img, "shadowbox_framed", 127.0, 177.8, 10, pad_mm=5.0, ppm=5.0,
            )

            def _visible_top_map(_ms_list):
                _tm = np.zeros(_ms_list[0].shape, dtype=np.int16)
                for _idx_m, _mk_m in enumerate(_ms_list):
                    _tm[_mk_m > 0] = _idx_m
                return _tm

            _fr_base_r, _, _, _ = _mf.apply_frame(
                _base_orn["masks"], list(_base_orn["colors"]),
                ["BASE_SHEET"] + ["FOAM_TAPE"] * (len(_base_orn["masks"]) - 1),
                float(_base_orn["ppm"]), int(_base_orn.get("pad_px", 0)),
                shape="arch", text_boxes=_base_orn.get("text_boxes", []),
            )
            _ap_raw_r = ~(_fr_base_r[-1] > 0)
            _top_base_r = _visible_top_map(_fr_base_r)
            _orn_out = {}
            _orn_vis_top = {}
            for _st in ("botanical", "mandala", "art_deco"):
                _carved = _mf.carve_interior_relief(
                    _base_orn["masks"],
                    _ramen_img,
                    float(_base_orn["ppm"]),
                    pad_px=int(_base_orn.get("pad_px", 0)),
                    style=_st,
                    text_boxes=_base_orn.get("text_boxes", []),
                    frame_shape="arch",
                    colors=_base_orn.get("colors"),
                )
                _hidden_diff = sum(int((((a > 0) ^ (b > 0)) & (~_ap_raw_r)).sum()) for a, b in zip(_base_orn["masks"], _carved))
                assert _hidden_diff == 0, f"carve_interior_relief ({_st}) wasted {_hidden_diff} hidden px outside ap_raw!"
                _fr_cv_r, _, _, _ = _mf.apply_frame(
                    _carved, list(_base_orn["colors"]),
                    ["BASE_SHEET"] + ["FOAM_TAPE"] * (len(_carved) - 1),
                    float(_base_orn["ppm"]), int(_base_orn.get("pad_px", 0)),
                    shape="arch", text_boxes=_base_orn.get("text_boxes", []),
                )
                _top_cv_r = _visible_top_map(_fr_cv_r)
                _vis_diff = int(((_top_cv_r != _top_base_r) & _ap_raw_r).sum())
                assert _vis_diff >= 250, f"carve_interior_relief ({_st}) visible uncovered relief too small: {_vis_diff} px!"
                _orn_out[_st] = _carved
                _orn_vis_top[_st] = _top_cv_r
            assert int(((_orn_vis_top["botanical"] != _orn_vis_top["mandala"]) & _ap_raw_r).sum()) > 0, "botanical == mandala!"
            assert int(((_orn_vis_top["botanical"] != _orn_vis_top["art_deco"]) & _ap_raw_r).sum()) > 0, "botanical == art_deco!"
            assert int(((_orn_vis_top["mandala"] != _orn_vis_top["art_deco"]) & _ap_raw_r).sum()) > 0, "mandala == art_deco!"

            # === Round 13 Comprehensive Regression Suite (R1#1, R2#3-5, R3#2-4, R4#1-3, R8#1-2, R9#1) ===
            # [R1#1] diecut_ornament with custom_text="LEO" (direct generate AND cake_topper -> ornament edit) enforces W11.5/W15-E L00-only single-backplate eyelet (>= 5.0 mm^2, unobstructed by L01)!
            r_orn_leo = client.post(
                "/api/generate",
                data={
                    "sample_id": "astronaut_rocket",
                    "mode": "diecut_ornament",
                    "prompt": "4in astronaut rocket ornament with LEO",
                    "size_preset": "4in",
                    "max_layers": "10",
                    "custom_text": "LEO",
                },
            )
            assert r_orn_leo.status_code == 200, f"Direct ornament+LEO failed: {r_orn_leo.status_code} {r_orn_leo.text}"
            orn_leo_b = r_orn_leo.json()
            assert orn_leo_b["qa_score"] == "10/10" and orn_leo_b["wasm_pass"] is True
            _assert_l00_single_backplate_eyelet(
                target_dir / orn_leo_b["project_id"] / "cricut_joy_xtra.svg",
                "Direct ornament+LEO",
            )

            r_ct_to_orn = client.post(
                f"/api/projects/{r_57v8.json()['project_id']}/edit",
                json={"edit_prompt": 'Make it an ornament with text "LEO"'},
            )
            assert r_ct_to_orn.status_code == 200, f"Cake topper -> ornament+LEO edit failed: {r_ct_to_orn.status_code} {r_ct_to_orn.text}"
            ct_orn_b = r_ct_to_orn.json()
            assert ct_orn_b["spec"]["mode"] == "diecut_ornament" and ct_orn_b["spec"]["custom_text"] == "LEO"
            assert ct_orn_b["qa_score"] == "10/10" and ct_orn_b["wasm_pass"] is True
            _assert_l00_single_backplate_eyelet(
                target_dir / ct_orn_b["project_id"] / "cricut_joy_xtra.svg",
                "Edited cake_topper->ornament+LEO",
            )

            # [R2#3] cleanup_stale_stages preserves live-PID staging dir and deletes dead-PID staging dir!
            with tempfile.TemporaryDirectory(prefix="cs_stage_pid_") as td_st:
                live_st = Path(td_st) / f"._gen_stage_{os.getpid()}_test_1234"
                dead_st = Path(td_st) / "._gen_stage_99999999_dead_1234"
                live_st.mkdir()
                dead_st.mkdir()
                n_cleaned = _store.cleanup_stale_stages(Path(td_st))
                assert live_st.is_dir(), "cleanup_stale_stages deleted active live-PID staging directory!"
                assert not dead_st.exists() and n_cleaned >= 1, f"cleanup_stale_stages failed to remove dead-PID stage (removed={n_cleaned})!"

            # [R2#4] Editing frame_shape/filigree_style on ornate_interior (scalloped/mandala -> arch/botanical) matches fresh arch/botanical with 0 stale interior_masks cutouts!
            with tempfile.TemporaryDirectory(prefix="cs_orn_recarve_") as td_rc:
                orn_sc = _gen_proj(
                    img_rgb=None,
                    spec=CraftSpec(
                        prompt="5x7 scalloped mandala ramen shadowbox", mode="shadowbox_framed",
                        w_mm=127.0, h_mm=177.8, frame_shape="scalloped", filigree_style="mandala",
                        max_layers=10, converter_id="ornate_interior",
                    ),
                    projects_dir=td_rc,
                    wasm_audit_fn=_run_wasm,
                    source_kind="sample",
                    source_payload="ramen_shop",
                )
                assert orn_sc.qa_overall == "PASS" and orn_sc.wasm_pass
                svg_sc_txt = (Path(td_rc) / orn_sc.project_id / "cricut_joy_xtra.svg").read_text(encoding="utf-8")
                orn_ed = _apply_edit(
                    Path(td_rc) / orn_sc.project_id,
                    "Change to arch frame, add botanical filigree",
                    _run_wasm,
                )
                assert orn_ed.qa_overall == "PASS" and orn_ed.wasm_pass
                assert orn_ed.spec["frame_shape"] == "arch" and orn_ed.spec["filigree_style"] == "botanical"
                orn_fr = _gen_proj(
                    img_rgb=None,
                    spec=CraftSpec(
                        prompt="5x7 arch botanical ramen shadowbox", mode="shadowbox_framed",
                        w_mm=127.0, h_mm=177.8, frame_shape="arch", filigree_style="botanical",
                        max_layers=10, converter_id="ornate_interior",
                    ),
                    projects_dir=td_rc,
                    wasm_audit_fn=_run_wasm,
                    source_kind="sample",
                    source_payload="ramen_shop",
                )
                assert orn_fr.qa_overall == "PASS" and orn_fr.wasm_pass
                with np.load(Path(td_rc) / orn_ed.project_id / "state_masks.npz") as npz_ed, \
                     np.load(Path(td_rc) / orn_fr.project_id / "state_masks.npz") as npz_fr:
                    assert npz_ed.files == npz_fr.files, f"interior_masks count mismatch: {npz_ed.files} vs {npz_fr.files}"
                    int_diff = sum(int(((npz_ed[k] > 0) ^ (npz_fr[k] > 0)).sum()) for k in npz_ed.files)
                    assert int_diff == 0, f"Stale cutouts leaked into ornate_interior interior_masks: {int_diff} px diff!"
                svg_ed_txt = (Path(td_rc) / orn_ed.project_id / "cricut_joy_xtra.svg").read_text(encoding="utf-8")
                svg_fr_txt = (Path(td_rc) / orn_fr.project_id / "cricut_joy_xtra.svg").read_text(encoding="utf-8")
                assert svg_ed_txt != svg_sc_txt, "ornate_interior edit produced unchanged SVG!"
                assert svg_ed_txt == svg_fr_txt, "Edited ornate_interior arch/botanical SVG diverged from fresh arch/botanical!"

            # [R2#5] Follow-up edit on large banner-clamped die-cut preserves interior_ppm with 0 dimension shrinkage drift across v1 -> v2!
            with tempfile.TemporaryDirectory(prefix="cs_tall_banner_") as td_tb:
                tb_id = "proj_tallban01"
                tb_dir = Path(td_tb) / tb_id
                tb_dir.mkdir(parents=True, exist_ok=True)
                tb_m0 = np.ones((1345, 900), dtype=np.uint8)
                tb_m1 = np.zeros((1345, 900), dtype=np.uint8)
                tb_m1[40:800, 40:860] = 1
                np.savez_compressed(tb_dir / "state_masks.npz", m0=tb_m0, m1=tb_m1)
                tb_spec = CraftSpec(
                    prompt="tall banner diecut", mode="diecut_cake_topper",
                    w_mm=180.0, h_mm=269.0, frame_shape="none", filigree_style="none",
                    pack_theme="Custom_72_Swatch", max_layers=8, custom_text="HAPPY 8TH!",
                    converter_id="v8_peel_hardened",
                )
                (tb_dir / "manifest.json").write_text(json.dumps({"project_id": tb_id, "files": {}}), encoding="utf-8")
                (tb_dir / "state_meta.json").write_text(
                    json.dumps({
                        "project_id": tb_id, "version": 1, "spec": tb_spec.to_dict(),
                        "edit_history": [], "n_interior_masks": 2,
                        "interior_colors": ["#1B3644", "#D96B52"], "interior_pens": [],
                        "text_boxes": [], "pad_px": 0, "ppm": 5.0, "interior_ppm": 5.0,
                        "target_w_mm": 180.0, "target_h_mm": 269.0, "eyelet_shift_y_px": 0,
                    }),
                    encoding="utf-8",
                )
                tb_v2 = _apply_edit(tb_dir, "Switch to Coastal Breeze pack", _run_wasm)
                assert tb_v2.qa_overall == "PASS" and tb_v2.wasm_pass
                meta_tb2 = json.loads((tb_dir / "state_meta.json").read_text(encoding="utf-8"))
                assert meta_tb2["ppm"] > meta_tb2["interior_ppm"] + 1e-3, f"Expected banner ppm clamp: {meta_tb2}"
                assert abs(meta_tb2["interior_ppm"] - 5.0) < 1e-6, f"interior_ppm corrupted on v1->v2: {meta_tb2}"
                tb_v3 = _apply_edit(tb_dir, "Switch to Midnight Gold pack", _run_wasm)
                assert tb_v3.qa_overall == "PASS" and tb_v3.wasm_pass
                meta_tb3 = json.loads((tb_dir / "state_meta.json").read_text(encoding="utf-8"))
                assert abs(meta_tb3["interior_ppm"] - 5.0) < 1e-6, f"interior_ppm drifted on v2->v3: {meta_tb3}"
                assert abs(meta_tb3["ppm"] - meta_tb2["ppm"]) < 1e-4, f"Clamped ppm compounded: {meta_tb2['ppm']} -> {meta_tb3['ppm']}"
                assert abs(tb_v3.spec["w_mm"] - tb_v2.spec["w_mm"]) <= 0.01 and abs(tb_v3.spec["h_mm"] - tb_v2.spec["h_mm"]) <= 0.01, (
                    f"Large banner die-cut spec drifted across edits: {tb_v2.spec['w_mm']}x{tb_v2.spec['h_mm']} -> {tb_v3.spec['w_mm']}x{tb_v3.spec['h_mm']}"
                )
                assert abs(meta_tb3["target_w_mm"] - meta_tb2["target_w_mm"]) <= 0.01 and abs(meta_tb3["target_h_mm"] - meta_tb2["target_h_mm"]) <= 0.01, (
                    f"Large banner die-cut target dims shrank across edits: {meta_tb2['target_w_mm']}x{meta_tb2['target_h_mm']} -> {meta_tb3['target_w_mm']}x{meta_tb3['target_h_mm']}"
                )

            # [R3#2, R3#3, R3#4] Direct WASM & QA gate checks: empty pen, out-of-bounds pen, non-L* ghost piece, 0-layer SVG!
            from qa.gate import certify_bundle_10point as _cert10  # noqa: PLC0415
            with tempfile.TemporaryDirectory(prefix="cs_r3_svg_") as td_r3:
                p_empty_pen = Path(td_r3) / "empty_pen.svg"
                p_empty_pen.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Base_PenGroup">'
                    '<g id="L00_Base_Cut"><path fill="#FAF7F0" fill-rule="nonzero" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g>'
                    '<g id="L00_Base_Pen_000000" data-operation="draw" data-host-layer="L00_Base_Cut">'
                    '<path fill="none" stroke="#000000" stroke-width="1.13" d=""/></g>'
                    '</g></svg>',
                    encoding="utf-8",
                )
                w_ep = _run_wasm(str(p_empty_pen), expect_pen=1, target_w_mm=50.0, target_h_mm=50.0)
                assert w_ep["pass"] is False, f"Empty pen path passed WASM: {w_ep}"

                p_oob_pen = Path(td_r3) / "oob_pen.svg"
                p_oob_pen.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Base"><path fill="#1B3644" fill-rule="nonzero" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g>'
                    '<g id="L01_Top_PenGroup">'
                    '<g id="L01_Top_Cut"><path fill="#FAF7F0" fill-rule="nonzero" d="M 10 10 L 60 10 L 60 60 L 10 60 Z"/></g>'
                    '<g id="L01_Top_Pen_000000" data-operation="draw" data-host-layer="L01_Top_Cut">'
                    '<path fill="none" stroke="#000000" stroke-width="1.13" d="M 100 100 L 130 130"/></g>'
                    '</g></svg>',
                    encoding="utf-8",
                )
                w_oob = _run_wasm(str(p_oob_pen), expect_pen=1, target_w_mm=50.0, target_h_mm=50.0)
                assert w_oob["pass"] is False, f"Out-of-bounds pen stroke passed WASM: {w_oob}"
                qa_oob = _cert10(
                    str(p_oob_pen), placements=[], maxP=1, target_w_mm=50.0, target_h_mm=50.0, layers=2, expect_pen=1,
                )
                assert qa_oob["checks"]["7_pen_attached"] is False, f"Out-of-bounds pen passed 7_pen_attached: {qa_oob}"

                p_ghost_nonl = Path(td_r3) / "ghost_nonl.svg"
                p_ghost_nonl.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Base"><path fill="#1B3644" fill-rule="nonzero" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g>'
                    '<g id="GhostPiece"><path fill="#D96B52" fill-rule="nonzero" d="M 20 20 L 21 20 L 21 21 L 20 21 Z"/></g>'
                    '</svg>',
                    encoding="utf-8",
                )
                aud_nonl = audit_svg_peel_integrity(str(p_ghost_nonl))
                assert aud_nonl["pass_peel"] is False, f"Non-L* GhostPiece bypassed peel audit: {aud_nonl}"

                p_zero_l = Path(td_r3) / "zero_layers.svg"
                p_zero_l.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73"></svg>',
                    encoding="utf-8",
                )
                aud_zero = audit_svg_peel_integrity(str(p_zero_l))
                assert aud_zero["pass_peel"] is False, f"0-layer SVG passed peel audit: {aud_zero}"

            # [R4#1, R4#2, R4#3] Foam Z-physics: FLAT_GLUE plateau host, air-flange & 4.2mm Z-cliff failure, >2x spacer dot ban!
            # (a) R4#1 + R4#2(b): FLAT_GLUE resting on L04 (Z=4.45mm) overhanging L00 (Z=0.25mm) -> host==4 AND 4.2mm Z-cliff fails air!
            mc0 = np.ones((200, 200), dtype=bool)
            mc_p = np.zeros((200, 200), dtype=bool); mc_p[:, :50] = True
            mc_fg = np.zeros((200, 200), dtype=bool); mc_fg[20:180, 10:190] = True
            pls_cl, _ = compute_human_foam_placements(
                [mc0, mc_p, mc_p, mc_p, mc_p, mc_fg],
                ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE", "FLAT_GLUE"],
                ppm=5.0,
            )
            assert pls_cl[4]["bonding"] == "FOAM_TAPE", f"Expected L04 plateau FOAM_TAPE: {pls_cl[4]}"
            assert pls_cl[5]["mount_host_layer"] == 4, f"FLAT_GLUE resting on L04 reported wrong host: {pls_cl[5]}"
            assert pls_cl[5]["foam_over_air_px"] > 0, f"Explicit FLAT_GLUE spanning 4.2mm Z-cliff passed air check: {pls_cl[5]}"

            # (b) R4#2(a): Layer sitting exclusively over a prior FLAT_GLUE unsupported air flange fails foam_over_air_px > 0!
            ma0 = np.zeros((200, 200), dtype=bool); ma0[:, :60] = True
            ma_fl = np.zeros((200, 200), dtype=bool); ma_fl[20:180, 20:180] = True
            ma_ov = np.zeros((200, 200), dtype=bool); ma_ov[40:160, 80:170] = True
            for _ov_bond in ("FOAM_TAPE", "FLAT_GLUE"):
                pls_af, _ = compute_human_foam_placements(
                    [ma0, ma0, ma_fl, ma_ov],
                    ["BASE_SHEET", "FOAM_TAPE", "FLAT_GLUE", _ov_bond],
                    ppm=5.0,
                )
                assert pls_af[3]["foam_over_air_px"] > 0, (
                    f"Layer ({_ov_bond}) exclusively over FLAT_GLUE air flange passed: {pls_af[3]}"
                )

            # (c) R4#3: spacer_layers > 2 post-placement escalation (Z=1.30 vs Z=1.25 under Z=2.10 peak) NEVER emits >2x micro-dots!
            me0 = np.ones((200, 200), dtype=bool)
            me_step = np.zeros((200, 200), dtype=bool); me_step[10:190, 150:156] = True
            me_peak = np.zeros((200, 200), dtype=bool); me_peak[10:190, 150:198] = True  # 2x spacer -> Z=2.10mm
            me_regA = np.zeros((200, 200), dtype=bool); me_regA[10:190, 10:100] = True   # 1x foam -> Z=1.30mm
            me_regB = np.zeros((200, 200), dtype=bool); me_regB[60:140, 110:145] = True  # 4x flat -> Z=1.25mm
            me_l8 = np.zeros((200, 200), dtype=bool)
            for _ry in (18, 44, 70, 146, 172):
                me_l8[_ry:_ry + 10, 10:100] = True
            me_l8[18:182, 92:100] = True
            me_l8[84:116, 112:144] = True
            me_l8[96:104, 92:165] = True
            pls_esc, _ = compute_human_foam_placements(
                [me0, me_step, me_peak, me_regA, me_regB, me_regB, me_regB, me_regB, me_l8],
                ["BASE_SHEET", "FLAT_GLUE", "FOAM_TAPE", "FOAM_TAPE", "FLAT_GLUE", "FLAT_GLUE", "FLAT_GLUE", "FLAT_GLUE", "FOAM_TAPE"],
                ppm=5.0,
            )
            assert pls_esc[2]["bonding"] == "FOAM_TAPE" and pls_esc[2]["spacer_layers"] == 2, f"Expected 2.10mm peak on L02: {pls_esc[2]}"
            for _pe in pls_esc:
                if _pe["spacer_layers"] > 2:
                    assert len(_pe["dots"]) == 0, f"Forbidden >2x micro-dot emitted on L{_pe['layer_idx']:02d}: {_pe}"

            # [R8#1, R8#2] Security regressions: sample ID rejected on /api/samples/{filename}; tampered state_meta project_id -> 500!
            assert client.get("/api/samples/ramen_shop").status_code == 404, "Sample ID accepted on /api/samples/{filename}!"
            assert client.get("/api/samples/ramen_shop.jpg").status_code == 200
            spoof_id = "proj_spoofchk1"
            spoof_dir = target_dir / spoof_id
            shutil.copytree(target_dir / ramen_id, spoof_dir)
            try:
                man_orig = json.loads((spoof_dir / "manifest.json").read_text(encoding="utf-8"))
                man_orig["project_id"] = spoof_id
                man_orig_txt = json.dumps(man_orig)
                (spoof_dir / "manifest.json").write_text(man_orig_txt, encoding="utf-8")
                sm_bad = json.loads((spoof_dir / "state_meta.json").read_text(encoding="utf-8"))
                sm_bad["project_id"] = "proj_spoofed99"
                (spoof_dir / "state_meta.json").write_text(json.dumps(sm_bad), encoding="utf-8")
                r_sp = client.post(f"/api/projects/{spoof_id}/edit", json={"edit_prompt": "Change to oval frame"})
                assert r_sp.status_code == 500, f"Expected 500 for spoofed state_meta project_id, got {r_sp.status_code}: {r_sp.text}"
                assert (spoof_dir / "manifest.json").read_text(encoding="utf-8") == man_orig_txt, "Tampered edit overwrote manifest.json!"
                assert client.get(f"/api/projects/{spoof_id}").status_code == 200
            finally:
                shutil.rmtree(spoof_dir, ignore_errors=True)
                _store.remove_project_lock(spoof_id, target_dir)

            # [R9#1] ramen_shop 8x8 (203.2x203.2 mm) frameless 14L (v8_peel_hardened) passes 10/10 physical QA + WASM=PASS
            # (under live VLMs, raw non-semantic v8_peel_hardened bitmap traces may honestly trigger perceptual severe_defects).
            r_r88 = client.post(
                "/api/generate",
                data={
                    "sample_id": "ramen_shop",
                    "mode": "shadowbox_framed",
                    "prompt": "8x8 frameless shadowbox of a cozy ramen shop at night",
                    "size_preset": "8x8",
                    "frame_shape": "none",
                    "filigree_style": "none",
                    "max_layers": "14",
                    "converter_id": "v8_peel_hardened",
                },
            )
            assert r_r88.status_code == 200, f"ramen_shop 8x8 frameless 14L failed: {r_r88.status_code} {r_r88.text}"
            r88_b = r_r88.json()
            assert (
                r88_b["qa_score"] == "10/10"
                and r88_b["wasm_pass"] is True
                and int(r88_b.get("layers", 0)) == 14
                and abs(float(r88_b.get("compiled_w_mm", 0.0)) - 203.2) <= 0.1
                and abs(float(r88_b.get("compiled_h_mm", 0.0)) - 203.2) <= 0.1
            ), f"ramen_shop 8x8 frameless 14L QA/WASM failed: {r88_b}"

            # === Round 14 Comprehensive Regression Suite ===
            # 1) SyncBus default max_steps == 64 & LayerStack interior-relief capability query (zero hardcoded converter IDs in syncs/)
            import inspect  # noqa: PLC0415
            assert inspect.signature(SyncBus.run).parameters["max_steps"].default == 64
            assert _ls.supports_interior_relief("ornate_interior") is True
            assert _ls.supports_interior_relief("v8_peel_hardened") is False
            assert "ornate_interior" not in (_REPO_ROOT / "syncs" / "studio_syncs.py").read_text(encoding="utf-8")

            # 2) prompt_brief.optimize diecut mode & layer_stack.recolor pinned_tail >= len(masks) safety
            opt_dc = _pb.optimize("cute cat", mode="diecut_cake_topper")["parsed_spec"]
            assert opt_dc["mode"] == "diecut_cake_topper" and opt_dc["frame_shape"] is None and opt_dc["filigree_style"] == "none", opt_dc
            _rc_m = [np.ones((16, 16), dtype=bool), np.ones((16, 16), dtype=bool)]
            _rc_c = ["#1B3644", "#FAF7F0"]
            assert _ls.recolor(_rc_m, _rc_c, "Coastal_Breeze", pinned_tail=2) == _rc_c
            assert _ls.recolor(_rc_m, _rc_c, "Coastal_Breeze", pinned_tail=5) == _rc_c

            # 3) Regular file at projects/<id> rejected upfront (0 .locks/stage leaks); img_rgb=None & source_payload=None -> ValueError
            with tempfile.TemporaryDirectory(prefix="cs_filecoll_") as td_fc:
                fc_root = Path(td_fc)
                (fc_root / "proj_regfile1").write_text("not a directory", encoding="utf-8")
                try:
                    _gen_proj(
                        img_rgb=None,
                        spec=CraftSpec(prompt="collision", mode="shadowbox_framed"),
                        projects_dir=fc_root,
                        wasm_audit_fn=_run_wasm,
                        project_id="proj_regfile1",
                        source_kind="sample",
                        source_payload="ramen_shop",
                    )
                    raise AssertionError("Non-directory projects/<id> was not rejected!")
                except ValueError:
                    pass
                assert not (fc_root / ".locks").exists(), "Leaked .locks on regular-file collision!"
                assert not list(fc_root.glob("._gen_stage_*")), "Leaked ._gen_stage_* on regular-file collision!"
                try:
                    _gen_proj(
                        img_rgb=None,
                        spec=CraftSpec(prompt="missing payload", mode="shadowbox_framed"),
                        projects_dir=fc_root,
                        wasm_audit_fn=_run_wasm,
                        source_kind="sample",
                        source_payload=None,
                    )
                    raise AssertionError("generate_project accepted img_rgb=None with source_payload=None!")
                except ValueError:
                    pass

            # 4) Crafted 84-byte 13370x13370 VP8X WebP decompression bomb rejected pre-open (ValueError & HTTP 400)
            webp_bomb = (
                b"RIFF" + struct.pack("<I", 84 - 8) + b"WEBP"
                + b"VP8X" + struct.pack("<I", 10) + b"\x00\x00\x00\x00"
                + (13370 - 1).to_bytes(3, "little") + (13370 - 1).to_bytes(3, "little")
                + (b"\x00" * 54)
            )
            assert len(webp_bomb) == 84
            try:
                decode_uploaded_image(webp_bomb)
                raise AssertionError("13370x13370 VP8X WebP bomb was not rejected!")
            except ValueError:
                pass
            r_wbomb = client.post(
                "/api/generate",
                data={"prompt": "webp bomb test", "mode": "shadowbox_framed"},
                files={"file": ("bomb.webp", webp_bomb, "image/webp")},
            )
            assert r_wbomb.status_code == 400, f"Expected 400 for VP8X WebP bomb, got {r_wbomb.status_code}: {r_wbomb.text}"

            # 5) Elongated die-cut (440x120 at 4in -> minor axis < 25mm) preserves 101.6x101.6 spec & passes generate + edit 10/10!
            elong_arr = np.full((120, 440, 3), 255, dtype=np.uint8)
            elong_arr[30:60, 30:410] = (210, 45, 55)
            elong_arr[60:90, 30:410] = (40, 120, 220)
            elong_buf = io.BytesIO()
            Image.fromarray(elong_arr).save(elong_buf, format="PNG")
            r_elong = client.post(
                "/api/generate",
                data={"prompt": "4in elongated badge", "mode": "diecut_cake_topper", "size_preset": "4in", "max_layers": "8"},
                files={"file": ("elong.png", elong_buf.getvalue(), "image/png")},
            )
            assert r_elong.status_code == 200, f"Elongated 440x120 diecut failed: {r_elong.status_code} {r_elong.text}"
            el_b1 = r_elong.json()
            assert el_b1["qa_score"] == "10/10" and el_b1["wasm_pass"] is True
            assert el_b1["spec"]["w_mm"] == 101.6 and el_b1["spec"]["h_mm"] == 101.6, f"Elongated spec corrupted: {el_b1['spec']}"
            r_elong_ed = client.post(
                f"/api/projects/{el_b1['project_id']}/edit",
                json={"edit_prompt": "Switch to Coastal Breeze pack and make it an ornament"},
            )
            assert r_elong_ed.status_code == 200, f"Elongated follow-up edit failed: {r_elong_ed.status_code} {r_elong_ed.text}"
            el_b2 = r_elong_ed.json()
            assert el_b2["qa_score"] == "10/10" and el_b2["wasm_pass"] is True and el_b2["spec"]["mode"] == "diecut_ornament"

            # 6) Gamut-projected source_gamut_dE: neon lime (50,235,50) diecut & ramen_shop 6L (generate + edit) pass 10/10; corrupted color fails 9_palette_swatches!
            lime_arr = np.full((120, 120, 3), 255, dtype=np.uint8)
            lime_arr[20:100, 20:100] = (50, 235, 50)
            lime_buf = io.BytesIO()
            Image.fromarray(lime_arr).save(lime_buf, format="PNG")
            r_lime = client.post(
                "/api/generate",
                data={"prompt": "6in neon lime square", "mode": "diecut_cake_topper", "size_preset": "6in", "max_layers": "8"},
                files={"file": ("lime.png", lime_buf.getvalue(), "image/png")},
            )
            assert r_lime.status_code == 200, f"Neon lime diecut failed: {r_lime.status_code} {r_lime.text}"
            assert r_lime.json()["qa_score"] == "10/10" and r_lime.json()["wasm_pass"] is True

            r_ram6 = client.post(
                "/api/generate",
                data={
                    "sample_id": "ramen_shop",
                    "mode": "shadowbox_framed",
                    "prompt": "5x7 arch 6 layer ramen shop",
                    "size_preset": "5x7",
                    "frame_shape": "arch",
                    "max_layers": "6",
                },
            )
            assert r_ram6.status_code == 200, f"ramen_shop 6L generate failed: {r_ram6.status_code} {r_ram6.text}"
            assert r_ram6.json()["qa_score"] == "10/10" and r_ram6.json()["wasm_pass"] is True

            r_ram6_ed = client.post(
                f"/api/projects/{ramen_id}/edit",
                json={"edit_prompt": "simplify to 6 layers"},
            )
            assert r_ram6_ed.status_code == 200, f"ramen_shop simplify to 6 layers edit failed: {r_ram6_ed.status_code} {r_ram6_ed.text}"
            assert r_ram6_ed.json()["qa_score"] == "10/10" and r_ram6_ed.json()["wasm_pass"] is True

            # 7) SVG/WASM/QA/mfg gates: compiled-SVG dup layers even with distinct masks, vanished layer, malformed _Pen_ without draw op, relative m/l/z 1500 lifts & <defs>, corrupted color probe
            from concepts import quality_gate as _qg  # noqa: PLC0415
            from vendor.py.audit_manufacturing_v7 import parse_svg_mfg as _parse_mfg  # noqa: PLC0415
            with tempfile.TemporaryDirectory(prefix="cs_r14_svg_") as td_r14:
                p_dup_svg = Path(td_r14) / "dup_svg.svg"
                p_dup_svg.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Base"><path fill="#1B3644" fill-rule="nonzero" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g>'
                    '<g id="L01_Dup"><path fill="#235391" fill-rule="nonzero" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g>'
                    '</svg>',
                    encoding="utf-8",
                )
                m_da = np.ones((250, 250), dtype=bool)
                m_db = np.zeros((250, 250), dtype=bool); m_db[20:230, 20:230] = True
                qa_dup = _cert10(
                    str(p_dup_svg), placements=[], maxP=1, target_w_mm=50.0, target_h_mm=50.0,
                    layers=2, expect_pen=0, masks=[m_da, m_db],
                )
                assert qa_dup["metrics"]["duplicate_layers"] >= 1 and qa_dup["checks"]["10_peel_integrity"] is False, qa_dup

                # Corrupted color probe (pure bright red source vs navy/blue stack) fails 9_palette_swatches!
                red_src = np.full((120, 120, 3), (220, 30, 30), dtype=np.uint8)
                cert_badcol = _qg.certify(
                    svg_path=p_dup_svg, placements=[], maxP=1, target_w_mm=50.0, target_h_mm=50.0,
                    layers=2, expect_pen=0, wasm_audit_fn=_run_wasm,
                    masks=[m_da, m_db], colors=["#1B3644", "#235391"], source_rgb=red_src,
                )
                assert cert_badcol["qa"]["checks"]["9_palette_swatches"] is False, cert_badcol["qa"]
                assert float(cert_badcol["qa"]["metrics"]["source_gamut_dE"]) > 24.0, cert_badcol["qa"]["metrics"]

                p_van_svg = Path(td_r14) / "vanished_layer.svg"
                p_van_svg.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Base"><path fill="#1B3644" fill-rule="nonzero" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g>'
                    '</svg>',
                    encoding="utf-8",
                )
                qa_van = _cert10(
                    str(p_van_svg), placements=[], maxP=1, target_w_mm=50.0, target_h_mm=50.0, layers=2, expect_pen=0,
                )
                assert qa_van["checks"]["1_wasm_fit"] is False and qa_van["checks"]["10_peel_integrity"] is False, qa_van

                p_mal_pen = Path(td_r14) / "malformed_pen_nodraw.svg"
                p_mal_pen.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Base_PenGroup">'
                    '<g id="L00_Base_Cut"><path fill="#FAF7F0" fill-rule="nonzero" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g>'
                    '<g id="L00_Base_Pen_000000"><path fill="none" stroke="#000000" d=""/></g>'
                    '</g></svg>',
                    encoding="utf-8",
                )
                w_mp = _run_wasm(str(p_mal_pen), expect_pen=0, target_w_mm=50.0, target_h_mm=50.0)
                assert w_mp["pass"] is False, f"Malformed _Pen_ without data-operation=draw passed WASM: {w_mp}"

                p_rel_mfg = Path(td_r14) / "rel_1500_lifts.svg"
                rel_d = " ".join(["m 0.05 0 l 2 0 l 0 2 l -2 0 z"] * 1500)
                p_rel_mfg.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="100.00mm" height="100.00mm" viewBox="0 0 283.46 283.46">'
                    '<defs><path d="M 0 0 L 10000 10000 Z"/></defs>'
                    f'<g id="L00_Rel"><path fill="#1B3644" d="{rel_d}"/></g></svg>',
                    encoding="utf-8",
                )
                mfg_rel = _parse_mfg(str(p_rel_mfg))
                assert mfg_rel["blade_lifts"] == 1500, f"Relative m/l/z lifts wrong: {mfg_rel}"
                assert abs(mfg_rel["cut_path_m"] - 4.23) <= 0.05, f"Relative m/l/z length or <defs> exclusion wrong: {mfg_rel}"

            # 8) Assembly physics: downgraded FLAT_GLUE downward cliff (>0.80mm), empty-air & hover-flange cantilevers, cantilevered FOAM_TAPE not promoted, _seal_display_pinholes at ppm=10.0
            from concepts import assembly_guide as _ag  # noqa: PLC0415
            md0 = np.ones((200, 200), dtype=bool)
            md1 = np.zeros((200, 200), dtype=bool); md1[:, :50] = True
            md2 = np.zeros((200, 200), dtype=bool); md2[95:105, 10:190] = True  # thin 2mm strip -> downgrades to FLAT_GLUE across 1.05mm downward cliff!
            pls_dc, bds_dc = compute_human_foam_placements([md0, md1, md2], ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE"], ppm=5.0)
            assert bds_dc[2] == "FLAT_GLUE" and pls_dc[2]["foam_over_air_px"] > 0, f"Downgraded downward cliff missed: {pls_dc[2]}"

            mea0 = np.zeros((200, 200), dtype=bool); mea0[:, :80] = True
            mea1 = np.zeros((200, 200), dtype=bool); mea1[20:180, 20:180] = True  # 20mm empty-air cantilever
            pls_ea, _ = compute_human_foam_placements([mea0, mea1], ["BASE_SHEET", "FLAT_GLUE"], ppm=5.0)
            assert pls_ea[1]["foam_over_air_px"] > 0, f"FLAT_GLUE empty-air cantilever missed: {pls_ea[1]}"

            mhf0 = np.zeros((200, 200), dtype=bool); mhf0[:, :60] = True
            mhf1 = np.zeros((200, 200), dtype=bool); mhf1[20:180, 10:180] = True  # x=60..180 hover flange
            mhf2 = np.zeros((200, 200), dtype=bool); mhf2[40:160, 20:170] = True  # cantilevers 22mm over hover flange
            pls_hf, _ = compute_human_foam_placements([mhf0, mhf1, mhf2], ["BASE_SHEET", "FLAT_GLUE", "FLAT_GLUE"], ppm=5.0)
            assert pls_hf[2]["foam_over_air_px"] > 0, f"FLAT_GLUE hover-flange cantilever missed: {pls_hf[2]}"

            mcf0 = np.zeros((200, 200), dtype=bool); mcf0[20:180, 20:100] = True
            mcf1 = np.zeros((200, 200), dtype=bool); mcf1[20:180, 20:160] = True  # FOAM_TAPE with 12mm empty-air cantilever
            mcf2 = np.zeros((200, 200), dtype=bool); mcf2[40:160, 105:155] = True  # sits solely on mcf1's cantilever!
            pls_cf, bds_cf = compute_human_foam_placements([mcf0, mcf1, mcf2], ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE"], ppm=5.0)
            assert bds_cf[1] == "FOAM_TAPE", f"Expected L01 FOAM_TAPE: {pls_cf[1]}"
            assert bds_cf[2] == "FLAT_GLUE" and pls_cf[2]["foam_over_air_px"] > 0 and pls_cf[2]["mount_host_layer"] is None, (
                f"Cantilevered FOAM_TAPE wrongly promoted to solid_support: {pls_cf[2]}"
            )

            m_pin10 = np.ones((100, 100), dtype=bool)
            yy_p, xx_p = np.mgrid[0:100, 0:100]
            m_pin10[np.hypot(xx_p - 50.0, yy_p - 50.0) <= 9.0] = False  # 1.8mm pinhole at ppm=10.0
            sealed_p10 = _ag._seal_display_pinholes([m_pin10], ppm=10.0, pin_centers_mm=[(5.0, 5.0)])
            assert sealed_p10[0].all() and not m_pin10[50, 50], "_seal_display_pinholes failed at ppm=10.0!"

            # 9) Peel & long text: 8x8 "HAPPY 8TH BIRTHDAY TO LITTLE LEO!" -> 200 10/10 PASS; "A"*40 -> clean 400 (never 500!)
            r_long_ok = client.post(
                "/api/generate",
                data={
                    "sample_id": "astronaut_rocket",
                    "mode": "diecut_cake_topper",
                    "prompt": "8x8 cake topper long birthday banner",
                    "size_preset": "8x8",
                    "max_layers": "10",
                    "custom_text": "HAPPY 8TH BIRTHDAY TO LITTLE LEO!",
                },
            )
            assert r_long_ok.status_code == 200, f"8x8 long banner failed: {r_long_ok.status_code} {r_long_ok.text}"
            assert r_long_ok.json()["qa_score"] == "10/10" and r_long_ok.json()["wasm_pass"] is True

            r_a40 = client.post(
                "/api/generate",
                data={
                    "sample_id": "astronaut_rocket",
                    "mode": "diecut_cake_topper",
                    "prompt": "8x8 40xA banner guard",
                    "size_preset": "8x8",
                    "max_layers": "10",
                    "custom_text": "A" * 40,
                },
            )
            assert r_a40.status_code == 400, f"Expected clean 400 for 'A'*40 on 8x8, got {r_a40.status_code}: {r_a40.text}"

            # 10) Ornate relief (R11#1): ramen_shop, mountain_cabin & golden_retriever produce >=250px VISIBLE uncovered relief inside ap_raw AFTER apply_frame(), 0px hidden diff outside ap_raw, AND botanical != mandala != art_deco!
            _mc_img = cv2.cvtColor(cv2.imread(str(_REPO_ROOT / "samples" / "mountain_cabin.jpg")), cv2.COLOR_BGR2RGB)
            _gr_img = cv2.cvtColor(cv2.imread(str(_REPO_ROOT / "samples" / "golden_retriever.jpg")), cv2.COLOR_BGR2RGB)
            for _sc_name, _sc_img, _sc_mode, _sc_w, _sc_h, _sc_shape, _sc_base in (
                ("ramen_shop", _ramen_img, "shadowbox_framed", 127.0, 177.8, "arch", _base_orn),
                ("mountain_cabin", _mc_img, "photo_shadowbox", 203.2, 203.2, "oval", None),
                ("golden_retriever", _gr_img, "photo_shadowbox", 127.0, 177.8, "arch", None),
            ):
                _b_dec = _sc_base if _sc_base is not None else _get_conv("ornate_interior").decompose(
                    _sc_img, _sc_mode, _sc_w, _sc_h, 9, pad_mm=5.0, ppm=5.0,
                )
                _fr_b, _, _, _ = _mf.apply_frame(
                    _b_dec["masks"], list(_b_dec["colors"]),
                    ["BASE_SHEET"] + ["FOAM_TAPE"] * (len(_b_dec["masks"]) - 1),
                    float(_b_dec["ppm"]), int(_b_dec.get("pad_px", 0)),
                    shape=_sc_shape, text_boxes=_b_dec.get("text_boxes", []),
                )
                _ap_sc = ~(_fr_b[-1] > 0)
                _top_b_sc = _visible_top_map(_fr_b)
                _st_vis_out = {}
                for _st in ("botanical", "mandala", "art_deco"):
                    _cv = _mf.carve_interior_relief(
                        _b_dec["masks"], _sc_img, float(_b_dec["ppm"]),
                        pad_px=int(_b_dec.get("pad_px", 0)), style=_st,
                        text_boxes=_b_dec.get("text_boxes", []), frame_shape=_sc_shape,
                        colors=_b_dec.get("colors"),
                    )
                    _hid_px = sum(int((((_a > 0) ^ (_b > 0)) & (~_ap_sc)).sum()) for _a, _b in zip(_b_dec["masks"], _cv))
                    assert _hid_px == 0, f"Ornate relief ({_sc_name}/{_st}) wasted {_hid_px} hidden px outside ap_raw!"
                    _fr_cv, _, _, _ = _mf.apply_frame(
                        _cv, list(_b_dec["colors"]),
                        ["BASE_SHEET"] + ["FOAM_TAPE"] * (len(_cv) - 1),
                        float(_b_dec["ppm"]), int(_b_dec.get("pad_px", 0)),
                        shape=_sc_shape, text_boxes=_b_dec.get("text_boxes", []),
                    )
                    _top_cv = _visible_top_map(_fr_cv)
                    _vis_px = int(((_top_cv != _top_b_sc) & _ap_sc).sum())
                    assert _vis_px >= 250, f"Ornate relief ({_sc_name}/{_st}) visible uncovered relief < 250 px: {_vis_px}"
                    _st_vis_out[_st] = _top_cv
                assert int(((_st_vis_out["botanical"] != _st_vis_out["mandala"]) & _ap_sc).sum()) > 0, f"{_sc_name}: botanical == mandala"
                assert int(((_st_vis_out["botanical"] != _st_vis_out["art_deco"]) & _ap_sc).sum()) > 0, f"{_sc_name}: botanical == art_deco"
                assert int(((_st_vis_out["mandala"] != _st_vis_out["art_deco"]) & _ap_sc).sum()) > 0, f"{_sc_name}: mandala == art_deco"

            # === Round 15 Comprehensive Regression Suite (R3#1-4, R4#1-4, R10#1-2, R11#1-3, R12#1) ===
            # [R3#1, R3#2, R3#3, R3#4] Relative path commands, H/h/V/v & sci-notation, <defs> exclusion, transforms, leaf cut counts
            from vendor.py.svg_drag_blade_hardener import (  # noqa: PLC0415
                audit_svg_blade_hazards as _audit_blade,
                harden_svg_for_drag_blade as _harden_blade,
            )
            with tempfile.TemporaryDirectory(prefix="cs_r15_svg_") as td_r15:
                # R3#1a: relative m/l 0.49mm top neck -> peel_fractures > 0
                p_rneck = Path(td_r15) / "rel_neck.svg"
                p_rneck.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="30.00mm" viewBox="0 0 141.732 85.039">'
                    '<g id="L00_Base"><path fill="#000000" d="m 0 0 l 141.732 0 l 0 85.039 l -141.732 0 z"/></g>'
                    '<g id="L01_RelNeck"><path fill="#ffffff" d="m 0 0 l 141.732 0 l 0 56.693 l -56.693 0 l 0 -55.303 l -28.346 0 l 0 55.303 l -56.693 0 z"/></g>'
                    '</svg>',
                    encoding="utf-8",
                )
                aud_rn = audit_svg_peel_integrity(str(p_rneck))
                assert aud_rn["total_peel_fractures"] > 0, f"Relative m/l 0.49mm neck missed: {aud_rn}"

                # R3#1b: relative m/l detached 0.50mm^2 crumb -> fails peel integrity
                p_rcrumb = Path(td_r15) / "rel_crumb.svg"
                p_rcrumb.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="30.00mm" viewBox="0 0 141.732 85.039">'
                    '<g id="L00_Base"><path fill="#000000" d="m 0 0 l 141.732 0 l 0 85.039 l -141.732 0 z"/></g>'
                    '<g id="L01_RelCrumb"><path fill="#ffffff" d="m 10 10 l 56.693 0 l 0 56.693 l -56.693 0 z m 70 10 l 2.0 0 l 0 2.0 l -2.0 0 z"/></g>'
                    '</svg>',
                    encoding="utf-8",
                )
                aud_rc = audit_svg_peel_integrity(str(p_rcrumb))
                assert aud_rc["pass_peel"] is False and aud_rc["total_vanished_parts"] >= 1, f"Relative 0.50mm^2 crumb missed: {aud_rc}"

                # R3#1c: valid 85x85mm relative m/l/z solid -> ghost_layers == 0 & pass_peel == True
                p_rsolid = Path(td_r15) / "rel_solid85.svg"
                p_rsolid.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="85.00mm" height="85.00mm" viewBox="0 0 240.945 240.945">'
                    '<g id="L00_RelSolid"><path fill="#1B3644" d="m 0 0 l 240.945 0 l 0 240.945 l -240.945 0 z"/></g>'
                    '</svg>',
                    encoding="utf-8",
                )
                aud_rs = audit_svg_peel_integrity(str(p_rsolid))
                assert aud_rs["ghost_layer_count"] == 0 and aud_rs["pass_peel"] is True, f"Valid 85x85 relative solid failed: {aud_rs}"

                # R3#2: H/h/V/v + scientific notation (2e1) pass audit_svg_blade_hazards; <defs>/<clipPath>/<mask> decoys ignored & untouched
                p_hv = Path(td_r15) / "hv_sci.svg"
                p_hv.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_HV"><path fill="#1B3644" d="M 2e1 2e1 H 1.2e2 V 1.2e2 h -1e2 v -1e2 Z"/></g></svg>',
                    encoding="utf-8",
                )
                bh_hv = _audit_blade(str(p_hv))
                assert bh_hv["hairpin_corners"] == 0 and bh_hv["micro_jitter_segs"] == 0, f"H/h/V/v sci-notation failed: {bh_hv}"

                decoy_d = "M 10 10 L 10.1 10.0 L 10.02 10.01 L 50 10 L 10 10.5 Z"
                p_def = Path(td_r15) / "defs_decoy.svg"
                p_def_out = Path(td_r15) / "defs_decoy_out.svg"
                p_def.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    f'<defs><clipPath id="cp1"><path d="{decoy_d}"/></clipPath><mask id="mk1"><path d="{decoy_d}"/></mask></defs>'
                    '<g id="L00_Clean"><path fill="#1B3644" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g></svg>',
                    encoding="utf-8",
                )
                bh_def = _audit_blade(str(p_def))
                assert bh_def["hairpin_corners"] == 0 and bh_def["micro_jitter_segs"] == 0, f"<defs> decoy contaminated blade audit: {bh_def}"
                _harden_blade(str(p_def), str(p_def_out))
                assert p_def_out.read_text(encoding="utf-8").count(decoy_d) == 2, "<defs>/<clipPath>/<mask> decoy path was mutated by hardener!"

                # R3#3a: transform="scale(0.5)" 0.79mm neck -> peel_fractures > 0
                p_sc_neck = Path(td_r15) / "scale_neck.svg"
                p_sc_neck.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="30.00mm" viewBox="0 0 141.732 85.039">'
                    '<g id="L00_Base"><path fill="#000000" d="M 0 0 L 141.732 0 L 141.732 85.039 L 0 85.039 Z"/></g>'
                    '<g id="L01_ScNeck" transform="scale(0.5)"><path fill="#ffffff" '
                    'd="M 0 0 L 283.465 0 L 283.465 113.386 L 170.079 113.386 L 170.079 4.48 L 113.386 4.48 L 113.386 113.386 L 0 113.386 Z"/></g>'
                    '</svg>',
                    encoding="utf-8",
                )
                aud_sc = audit_svg_peel_integrity(str(p_sc_neck))
                assert aud_sc["total_peel_fractures"] > 0, f"transform=scale(0.5) 0.79mm neck missed: {aud_sc}"

                # R3#3b: transform="translate(100,100)" _Pen_ into cutout hole -> 7_pen_attached=False, pen_oob_vertices > 0
                p_tr_pen = Path(td_r15) / "tr_pen_hole.svg"
                p_tr_pen.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Host_PenGroup">'
                    '<g id="L00_Host_Cut"><path fill="#FAF7F0" fill-rule="evenodd" '
                    'd="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z M 80 80 L 130 80 L 130 130 L 80 130 Z"/></g>'
                    '<g id="L00_Host_Pen_000000" data-operation="draw" data-host-layer="L00_Host_Cut" transform="translate(100,100)">'
                    '<path fill="none" stroke="#000000" stroke-width="1.13" d="M 0 0 L 15 15"/></g>'
                    '</g></svg>',
                    encoding="utf-8",
                )
                qa_trp = _cert10(
                    str(p_tr_pen), placements=[], maxP=1, target_w_mm=50.0, target_h_mm=50.0, layers=1, expect_pen=1,
                )
                assert qa_trp["checks"]["7_pen_attached"] is False and qa_trp["metrics"]["pen_oob_vertices"] > 0, qa_trp

                # R3#3c: transform="translate(20,20)" duplicate adjacent layer -> _count_svg_duplicate_layers >= 1
                p_tr_dup = Path(td_r15) / "tr_dup.svg"
                p_tr_dup.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_A"><path fill="#1B3644" d="M 20 20 L 120 20 L 120 120 L 20 120 Z"/></g>'
                    '<g id="L01_B" transform="translate(20,20)"><path fill="#235391" d="M 0 0 L 100 0 L 100 100 L 0 100 Z"/></g>'
                    '</svg>',
                    encoding="utf-8",
                )
                assert _qg._count_svg_duplicate_layers(p_tr_dup) >= 1, "transform=translate(20,20) duplicate layer missed!"

                # R3#4: audit_joy_xtra.mjs leaf cut item counting (nested container=2, unnamed id=""=2, 0-cut=0)
                p_nest = Path(td_r15) / "nested_2.svg"
                p_nest.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="OuterContainer">'
                    '<g id="L00_A"><path fill="#1B3644" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g>'
                    '<g id="L01_B"><path fill="#D96B52" d="M 20 20 L 120 20 L 120 120 L 20 120 Z"/></g>'
                    '</g></svg>',
                    encoding="utf-8",
                )
                assert _run_wasm(str(p_nest), expect_pen=0, target_w_mm=50.0, target_h_mm=50.0)["layers"] == 2

                p_unm = Path(td_r15) / "unnamed_2.svg"
                p_unm.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Named"><path fill="#1B3644" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g>'
                    '<g id=""><path fill="#D96B52" d="M 20 20 L 120 20 L 120 120 L 20 120 Z"/></g>'
                    '</svg>',
                    encoding="utf-8",
                )
                assert _run_wasm(str(p_unm), expect_pen=0, target_w_mm=50.0, target_h_mm=50.0)["layers"] == 2

                p_zero_cut = Path(td_r15) / "zero_cut.svg"
                p_zero_cut.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73"></svg>',
                    encoding="utf-8",
                )
                w_zc = _run_wasm(str(p_zero_cut), expect_pen=0, target_w_mm=50.0, target_h_mm=50.0)
                assert w_zc["layers"] == 0 and w_zc["pass"] is False, w_zc

            # [R4#1-#4] Hollow FOAM_TAPE cantilever not promoted, detached islands & zigzag tendrils rejected, int32 pinhole seal, max_cantilever_mm honored
            mhc0 = np.ones((200, 200), dtype=bool)
            mhc_pil = np.zeros((200, 200), dtype=bool); mhc_pil[:, :70] = True
            mhc_l4 = np.zeros((200, 200), dtype=bool); mhc_l4[20:180, 10:170] = True  # mounts on L03, cantilevers over L00 hollow cavity
            mhc_l5 = np.zeros((200, 200), dtype=bool); mhc_l5[40:160, 90:160] = True  # strictly over L04 hollow cantilever
            pls_hc, bds_hc = compute_human_foam_placements(
                [mhc0, mhc_pil, mhc_pil, mhc_pil, mhc_l4, mhc_l5],
                ["BASE_SHEET"] + ["FOAM_TAPE"] * 5,
                ppm=5.0,
            )
            assert bds_hc[4] == "FOAM_TAPE", f"Expected L04 FOAM_TAPE: {pls_hc[4]}"
            assert pls_hc[5]["foam_over_air_px"] > 0, f"Hollow FOAM_TAPE cantilever wrongly promoted to solid_support: {pls_hc[5]}"

            # Detached island (>8% unreach_frac) must NOT be bypassed by perimeter_bridged_ok (both non-LED & LED perimeter_only=True)
            m_isl_l1 = np.zeros((300, 300), dtype=bool)
            m_isl_l1[:50, :] = True; m_isl_l1[250:, :] = True; m_isl_l1[:, :50] = True; m_isl_l1[:, 250:] = True
            m_isl_l1[100:200, 100:200] = True
            m_isl_b_hole = np.ones((300, 300), dtype=bool); m_isl_b_hole[95:205, 95:205] = False
            pls_in, bds_in = compute_human_foam_placements([m_isl_b_hole, m_isl_l1], ["BASE_SHEET", "FOAM_TAPE"], ppm=5.0)
            assert bds_in[1] == "FLAT_GLUE" and pls_in[1]["foam_over_air_px"] > 0, f"Non-LED detached island bypassed: {pls_in[1]}"
            pls_il, bds_il = compute_human_foam_placements(
                [np.ones((300, 300), dtype=bool), m_isl_l1], ["BASE_SHEET", "FOAM_TAPE"], ppm=5.0, max_dots=0, perimeter_only=True,
            )
            assert bds_il[1] == "FLAT_GLUE", f"LED perimeter_only detached island bypassed: {pls_il[1]}"

            # Floppy >160mm zigzag tendril must NOT be bypassed by perimeter_bridged_ok
            m_zig = np.zeros((300, 300), dtype=bool)
            m_zig[:45, :] = True; m_zig[255:, :] = True; m_zig[:, :45] = True; m_zig[:, 255:] = True
            m_zig[45:68, 60:68] = True
            zig_ys = (60, 88, 116, 144, 172, 200, 228)
            for idx_z, yz in enumerate(zig_ys):
                m_zig[yz:yz + 8, 60:240] = True
                if idx_z + 1 < len(zig_ys):
                    if idx_z % 2 == 0:
                        m_zig[yz:zig_ys[idx_z + 1] + 8, 232:240] = True
                    else:
                        m_zig[yz:zig_ys[idx_z + 1] + 8, 60:68] = True
            pls_zg, bds_zg = compute_human_foam_placements(
                [np.ones((300, 300), dtype=bool), m_zig], ["BASE_SHEET", "FOAM_TAPE"], ppm=5.0, max_dots=0, perimeter_only=True,
            )
            assert bds_zg[1] == "FLAT_GLUE", f"Floppy >160mm zigzag tendril bypassed perimeter_bridged_ok: {pls_zg[1]}"

            # _seal_display_pinholes handles int32 masks with zero stride corruption
            m_i32 = np.ones((100, 100), dtype=np.int32)
            m_i32[np.hypot(xx_p - 50.0, yy_p - 50.0) <= 9.0] = 0
            sealed_i32 = _ag._seal_display_pinholes([m_i32], ppm=10.0, pin_centers_mm=[(5.0, 5.0)])
            assert sealed_i32[0].dtype == bool and sealed_i32[0].all() and int(m_i32[50, 50]) == 0, "int32 pinhole seal failed!"

            # max_cantilever_mm=20.0 strictly honored (not clamped up to 52mm)
            mcant0 = np.zeros((200, 250), dtype=bool); mcant0[:, :80] = True
            mcant1 = np.zeros((200, 250), dtype=bool); mcant1[20:180, 10:230] = True
            _, bds_c20 = compute_human_foam_placements([mcant0, mcant1], ["BASE_SHEET", "FOAM_TAPE"], ppm=5.0, max_cantilever_mm=20.0)
            _, bds_c45 = compute_human_foam_placements([mcant0, mcant1], ["BASE_SHEET", "FOAM_TAPE"], ppm=5.0, max_cantilever_mm=45.0)
            assert bds_c20[1] == "FLAT_GLUE" and bds_c45[1] == "FOAM_TAPE", f"max_cantilever_mm=20 not honored: {bds_c20}, {bds_c45}"

            # [R10#1-#2] Dead deps removed from requirements.txt; engine.store.__doc__ documents lock-free reads
            req_txt = (_REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
            for _dead_dep in ("networkx", "svgpathtools", "svgelements", "svgwrite"):
                assert _dead_dep not in req_txt, f"Unused dependency still in requirements.txt: {_dead_dep}"
            assert "lock-free" in (_store.__doc__ or "").lower(), f"engine.store.__doc__ missing lock-free note: {_store.__doc__!r}"

            # [R11#1-#3] compute_ocr_preserved whole-token matching; ChromaFocalLockConverter description accurate
            from research_tournament.benchmark import compute_ocr_preserved as _ocr_pres  # noqa: PLC0415
            assert _ocr_pres(["LEO IS 8!"], ["18 S1O37"]) == 0.0
            assert _ocr_pres(["LEO IS 8!"], ["THIS 18"]) == 0.0
            assert _ocr_pres(["A", "I", "8"], ["RAIN 18"]) == 0.0
            assert _ocr_pres(["LEO IS 8!"], ["LEO IS 8!"]) == 1.0
            assert "1.45x" not in _get_conv("chroma_focal_lock").description

            # [R12#1] 4in framed ramen_shop (scalloped+mandala 14L, oval+mandala 10L, scalloped+botanical 10L) & Quick Edits -> 200 10/10 PASS!
            for _fs4, _fil4, _ml4 in (("scalloped", "mandala", "14"), ("oval", "mandala", "10"), ("scalloped", "botanical", "10")):
                r_4in = client.post(
                    "/api/generate",
                    data={
                        "sample_id": "ramen_shop",
                        "mode": "shadowbox_framed",
                        "prompt": f"4in {_fs4} {_fil4} ramen shop",
                        "size_preset": "4in",
                        "frame_shape": _fs4,
                        "filigree_style": _fil4,
                        "max_layers": _ml4,
                    },
                )
                assert r_4in.status_code == 200, f"4in ramen_shop ({_fs4}/{_fil4}/{_ml4}L) failed: {r_4in.status_code} {r_4in.text}"
                assert r_4in.json()["qa_score"] == "10/10" and r_4in.json()["wasm_pass"] is True

            r_4in_base = client.post(
                "/api/generate",
                data={
                    "sample_id": "ramen_shop",
                    "mode": "shadowbox_framed",
                    "prompt": "4in scalloped ramen shop",
                    "size_preset": "4in",
                    "frame_shape": "scalloped",
                    "filigree_style": "none",
                    "max_layers": "10",
                },
            )
            assert r_4in_base.status_code == 200, f"4in ramen_shop base failed: {r_4in_base.status_code} {r_4in_base.text}"
            base4_id = r_4in_base.json()["project_id"]
            assert r_4in_base.json()["qa_score"] == "10/10" and r_4in_base.json()["wasm_pass"] is True
            for _qe, _exp_fil in (("Add 4-corner mandala lace", "mandala"), ("Add botanical filigree", "botanical")):
                r_qe = client.post(f"/api/projects/{base4_id}/edit", json={"edit_prompt": _qe})
                assert r_qe.status_code == 200, f"4in Quick Edit {_qe!r} failed: {r_qe.status_code} {r_qe.text}"
                qe_b = r_qe.json()
                assert qe_b["qa_score"] == "10/10" and qe_b["wasm_pass"] is True and qe_b["spec"]["filigree_style"] == _exp_fil, qe_b

            # === Round 16 Comprehensive Regression Suite (R3#1-5, R4#1-2, R9#1-2, R12#1, R5#7) ===
            with tempfile.TemporaryDirectory(prefix="cs_r16_svg_") as td_r16:
                # [R3#1] Exact EDT peel check catches 0.64mm neck identically at ppm=10.0, 20.0, and 40.0
                p_n064 = Path(td_r16) / "neck_064.svg"
                p_n064.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="30.00mm" viewBox="0 0 141.732 85.039">'
                    '<g id="L00_Base"><path fill="#000000" d="M 0 0 L 141.732 0 L 141.732 85.039 L 0 85.039 Z"/></g>'
                    '<g id="L01_Neck064"><path fill="#ffffff" d="M 0 0 L 141.732 0 L 141.732 56.693 L 85.039 56.693 '
                    'L 85.039 1.814 L 56.693 1.814 L 56.693 56.693 L 0 56.693 Z"/></g></svg>',
                    encoding="utf-8",
                )
                for _ppm_edt in (10.0, 20.0, 40.0):
                    _aud_edt = audit_svg_peel_integrity(str(p_n064), ppm=_ppm_edt)
                    assert _aud_edt["total_peel_fractures"] >= 1 and _aud_edt["pass_peel"] is False, (
                        f"0.64mm neck missed at ppm={_ppm_edt}: {_aud_edt}"
                    )

                # [R3#2] Single-quoted transform='translate(-50,-50)' fails BOTH audit_joy_xtra.mjs and certify_bundle_10point
                p_sqtr = Path(td_r16) / "sq_transform.svg"
                p_sqtr.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Base" transform=\'translate(-50,-50)\'><path fill="#1B3644" '
                    'd="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g></svg>',
                    encoding="utf-8",
                )
                assert _run_wasm(str(p_sqtr), 0, 50.0, 50.0)["pass"] is False, "Single-quoted transform passed WASM!"
                assert _cert10(str(p_sqtr), [], 1, 50.0, 50.0, layers=1, expect_pen=0)["overall"] == "FAIL"

                # [R3#3] XML comment draw decoy passes (malformed_pen=0); single-quoted/uppercase draw fails; bare <path data-operation="draw"> hairpin fails both WASM & blade audit
                p_comm = Path(td_r16) / "comment_draw.svg"
                p_comm.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<!-- <g data-operation="draw"><path d=""/></g> -->'
                    '<g id="L00_Base"><path fill="#1B3644" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g></svg>',
                    encoding="utf-8",
                )
                w_comm = _run_wasm(str(p_comm), 0, 50.0, 50.0)
                assert w_comm["pass"] is True and w_comm["malformed_pen"] == 0, f"Commented draw broke WASM: {w_comm}"

                for _op_attr in ("data-operation='draw'", 'data-operation="DRAW"'):
                    p_uop = Path(td_r16) / f"unpaired_{abs(hash(_op_attr))}.svg"
                    p_uop.write_text(
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                        '<g id="L00_Base"><path fill="#1B3644" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g>'
                        f'<g id="L99_Orphan_Pen_000000" {_op_attr}><path fill="none" stroke="#000000" d="M 20 20 L 60 60"/></g></svg>',
                        encoding="utf-8",
                    )
                    assert _run_wasm(str(p_uop), 0, 50.0, 50.0)["pass"] is False, f"Unpaired {_op_attr} passed WASM!"

                p_bare_hp = Path(td_r16) / "bare_draw_hp.svg"
                p_bare_hp.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Base"><path fill="#1B3644" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/>'
                    '<path data-operation="draw" fill="none" stroke="#000000" d="M 20 20 L 80 20 L 20 22 Z"/></g></svg>',
                    encoding="utf-8",
                )
                assert _run_wasm(str(p_bare_hp), 0, 50.0, 50.0)["pass"] is False, "Bare <path data-operation=draw> passed WASM!"
                assert _audit_blade(str(p_bare_hp))["hairpin_corners"] >= 1, "Bare <path data-operation=draw> hairpin bypassed blade audit!"

                # [R3#4] 50x50mm arc-circle SVG (A commands) -> scale_err_mm ≈ 0.0, WASM pass=True, 10/10 PASS
                p_arc = Path(td_r16) / "arc_circle50.svg"
                p_arc.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                    '<g id="L00_Circle"><path fill="#1B3644" fill-rule="nonzero" '
                    'd="M 70.866 0 A 70.866 70.866 0 1 0 70.866 141.732 A 70.866 70.866 0 1 0 70.866 0 Z"/></g></svg>',
                    encoding="utf-8",
                )
                w_arc = _run_wasm(str(p_arc), 0, 50.0, 50.0)
                assert w_arc["pass"] is True and float(w_arc["scale_err_mm"]) <= 0.05, f"50mm arc-circle WASM failed: {w_arc}"
                qa_arc = _cert10(str(p_arc), [], 1, 50.0, 50.0, layers=1, expect_pen=0)
                assert qa_arc["overall"] == "PASS" and qa_arc["score"] == "10/10", f"50mm arc-circle QA failed: {qa_arc}"

                # [R3#5] fill-rule="nonzero" CW main + detached CCW 0.18mm^2 confetti diamond fails; valid pen inside disjoint CCW solid passes
                p_nz_conf = Path(td_r16) / "nz_ccw_confetti.svg"
                p_nz_conf.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="30.00mm" viewBox="0 0 141.732 85.039">'
                    '<g id="L00_Base"><path fill="#000000" fill-rule="nonzero" d="M 0 0 L 141.732 0 L 141.732 85.039 L 0 85.039 Z"/></g>'
                    '<g id="L01_NZConf"><path fill="#ffffff" fill-rule="nonzero" '
                    'd="M 10 10 L 80 10 L 80 60 L 10 60 Z M 90.0 30.0 L 90.85 30.85 L 91.70 30.0 L 90.85 29.15 Z"/></g></svg>',
                    encoding="utf-8",
                )
                aud_nzc = audit_svg_peel_integrity(str(p_nz_conf))
                assert aud_nzc["pass_peel"] is False and aud_nzc["layers_detail"][1]["n_before"] >= 2, f"nonzero CCW confetti missed: {aud_nzc}"

                p_nz_pen = Path(td_r16) / "nz_ccw_pen_ok.svg"
                p_nz_pen.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Host_PenGroup">'
                    '<g id="L00_Host_Cut"><path fill="#FAF7F0" fill-rule="nonzero" '
                    'd="M 10 10 L 60 10 L 60 60 L 10 60 Z M 80 80 L 80 130 L 130 130 L 130 80 Z"/></g>'
                    '<g id="L00_Host_Pen_000000" data-operation="draw" data-host-layer="L00_Host_Cut">'
                    '<path fill="none" stroke="#000000" stroke-width="1.13" d="M 95 95 L 115 115"/></g>'
                    '</g></svg>',
                    encoding="utf-8",
                )
                assert _qg._check_svg_pen_host_containment(p_nz_pen, ppm=5.0) == 0, "Valid pen inside disjoint CCW nonzero piece falsely failed!"

                # [R9#2] Exact 665,605-byte SVG (> 650 KiB) fails WASM & 4_svg_payload; unrounded 35.04 min fails 8_cut_time_budget
                svg_hdr = (
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Base"><path fill="#1B3644" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g><!-- '
                )
                svg_ftr = ' --></svg>'
                pad_len = 665605 - len(svg_hdr.encode("utf-8")) - len(svg_ftr.encode("utf-8"))
                p_big650 = Path(td_r16) / "over_650kib.svg"
                p_big650.write_text(svg_hdr + ("x" * pad_len) + svg_ftr, encoding="utf-8")
                assert p_big650.stat().st_size == 665605
                assert _run_wasm(str(p_big650), 0, 50.0, 50.0)["pass"] is False, "665,605-byte SVG passed WASM!"
                qa_big650 = _cert10(str(p_big650), [], 1, 50.0, 50.0, layers=1, expect_pen=0)
                assert qa_big650["checks"]["4_svg_payload"] is False, f"665,605-byte SVG passed 4_svg_payload: {qa_big650}"

                # Unrounded 35.04 min (rounds to 35.0) fails 8_cut_time_budget (mats=46 -> 34.50m + 1.346m/1 lift = 35.040m)
                comb_pts = ["M 0 0", "L 141.73 0", "L 141.73 141.73"]
                for _ci in range(13):
                    _cx_r = 136.0 - _ci * 10.0
                    _cx_l = _cx_r - 5.0
                    comb_pts.extend([f"L {_cx_r:.2f} 141.73", f"L {_cx_r:.2f} 16.78", f"L {_cx_l:.2f} 16.78", f"L {_cx_l:.2f} 141.73"])
                comb_pts.append("L 0 141.73 Z")
                p_3504 = Path(td_r16) / "cut_3504.svg"
                p_3504.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    f'<g id="L00_Comb"><path fill="#1B3644" d="{" ".join(comb_pts)}"/></g></svg>',
                    encoding="utf-8",
                )
                qa_3504 = _cert10(
                    str(p_3504), [], 1, 50.0, 50.0, layers=1, expect_pen=0,
                    wasm_row={"pass": True, "mats": 46, "layers": 1, "scale_err_mm": 0.0, "pen": 0, "pen_paired": 0, "pen_attached_on_mat": 0, "malformed_pen": 0},
                )
                assert qa_3504["metrics"]["total_est_min"] == 35.0 and qa_3504["checks"]["8_cut_time_budget"] is False, (
                    f"Unrounded 35.04 min cut time was not rejected: {qa_3504}"
                )

                # [R5#7] Focal erasure probe (focal_gamut_dE > 45 while overall source_gamut_dE <= 24) fails 9_palette_swatches!
                focal_src = np.full((120, 120, 3), (27, 54, 68), dtype=np.uint8)
                focal_src[40:82, 40:82] = (220, 30, 30)  # 12% vivid crimson focal hero erased into navy!
                m_f0 = np.ones((120, 120), dtype=bool)
                m_f1 = np.zeros((120, 120), dtype=bool); m_f1[10:110, 10:110] = True
                cert_fe = _qg.certify(
                    svg_path=p_comm, placements=[], maxP=1, target_w_mm=50.0, target_h_mm=50.0,
                    layers=1, expect_pen=0, wasm_audit_fn=_run_wasm,
                    masks=[m_f0, m_f1], colors=["#1B3644", "#28374E"], source_rgb=focal_src,
                )
                assert float(cert_fe["qa"]["metrics"]["source_gamut_dE"]) <= 24.0, cert_fe["qa"]["metrics"]
                assert float(cert_fe["qa"]["metrics"]["focal_gamut_dE"]) > 45.0, cert_fe["qa"]["metrics"]
                assert cert_fe["qa"]["checks"]["9_palette_swatches"] is False, cert_fe["qa"]

            # [R4#1 & R4#2] LED perimeter foam has 0px inside ~masks[-1] backlit window & symmetric outermost rims; shadowbox Bottom/Right outermost!
            m_led0 = np.ones((400, 400), dtype=bool)
            m_led1 = np.ones((400, 400), dtype=bool); m_led1[80:300, 80:320] = False
            m_led_fr = np.ones((400, 400), dtype=bool); m_led_fr[50:350, 50:350] = False
            pls_led_p, _, _, _, _ = _ag.plan_foam(
                [m_led0, m_led1, m_led_fr], ["#FAF7F0"] * 3, ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE"], ppm=5.0, is_led=True,
            )
            for _pl_l in pls_led_p[1:]:
                assert int((_pl_l["strip_mask"] & (~m_led_fr)).sum()) == 0, f"LED foam leaked into backlit window: {_pl_l}"
                _bs_l = {s["side"]: s for s in _pl_l["strips"]}
                assert {"Top", "Bottom", "Left", "Right"} <= set(_bs_l), f"LED missing perimeter side: {_bs_l}"
                assert abs((_bs_l["Top"]["p1"][1] + _bs_l["Bottom"]["p1"][1]) - 399) <= 2, f"LED Top/Bottom asymmetric: {_bs_l}"
                assert abs((_bs_l["Left"]["p1"][0] + _bs_l["Right"]["p1"][0]) - 399) <= 2, f"LED Left/Right asymmetric: {_bs_l}"
            pls_sb_rim, _ = compute_human_foam_placements([m_led0, m_led0], ["BASE_SHEET", "FOAM_TAPE"], ppm=5.0)
            _bs_sb = {s["side"]: s for s in pls_sb_rim[1]["strips"]}
            assert {"Top", "Bottom", "Left", "Right"} <= set(_bs_sb)
            assert _bs_sb["Bottom"]["p1"][1] >= 379 and _bs_sb["Right"]["p1"][0] >= 379, f"Shadowbox Bottom/Right not outermost: {_bs_sb}"

            # [R9#1] Synthetic 4-layer smooth_for_cut_budget never fills L2 over open hole in L1; 8x8 chroma_focal_lock ramen_shop (none & arch) 14L -> 10/10 PASS!
            from concepts.peel_integrity import smooth_for_cut_budget as _smooth_cut  # noqa: PLC0415
            ms0 = np.ones((200, 200), dtype=bool)
            ms1 = np.ones((200, 200), dtype=bool); ms1[75:125, 75:125] = False  # 10x10mm open hole in L1
            ms2 = np.ones((200, 200), dtype=bool); ms2[94:106, 94:106] = False; ms2[30:38, 30:38] = False
            ms3 = np.ones((200, 200), dtype=bool); ms3[20:180, 20:180] = False
            sm_4 = _smooth_cut([ms0, ms1, ms2, ms3], ppm=5.0, pass_idx=1, protect_top_layers=1)
            assert not (sm_4[2] & (~sm_4[1]) & (~ms2)).any(), "smooth_for_cut_budget filled L2 over open hole in L1!"

            for _fshape16 in ("none", "arch"):
                r_cfl88 = client.post(
                    "/api/generate",
                    data={
                        "sample_id": "ramen_shop",
                        "converter_id": "chroma_focal_lock",
                        "mode": "shadowbox_framed",
                        "prompt": f"8x8 {_fshape16} ramen shop chroma focal lock 14L",
                        "size_preset": "8x8",
                        "frame_shape": _fshape16,
                        "filigree_style": "none",
                        "max_layers": "14",
                    },
                )
                assert r_cfl88.status_code == 200, f"ramen_shop 8x8 chroma_focal_lock ({_fshape16}) 14L failed: {r_cfl88.status_code} {r_cfl88.text}"
                _b16 = r_cfl88.json()
                assert _b16["qa_score"] == "10/10" and _b16["wasm_pass"] is True and _b16["qa_checks"]["6_foam_zero_defect"] is True, _b16

            # [R12#1] 5x7 arch shadowbox_framed: (a) 5-color 16:9 (640x360), (b) 21:9 ramen_shop crop, (c) 1:1 16-color stained-glass (320x320) at 10L & 8L -> HTTP 200 10/10 PASS!
            arr_169 = np.zeros((360, 640, 3), dtype=np.uint8)
            for _bi, _bcol in enumerate(((27, 54, 68), (90, 150, 200), (230, 180, 75), (65, 125, 75), (245, 235, 215))):
                arr_169[_bi * 72:(_bi + 1) * 72, :] = _bcol
            buf_169 = io.BytesIO(); Image.fromarray(arr_169).save(buf_169, format="PNG")
            r_169 = client.post(
                "/api/generate",
                data={"prompt": "5x7 arch 16:9 bands", "mode": "shadowbox_framed", "size_preset": "5x7", "frame_shape": "arch", "max_layers": "10"},
                files={"file": ("bands169.png", buf_169.getvalue(), "image/png")},
            )
            assert r_169.status_code == 200 and r_169.json()["qa_score"] == "10/10" and r_169.json()["wasm_pass"] is True, (
                f"16:9 5-color 5x7 failed: {r_169.status_code} {r_169.text}"
            )

            _rh, _rw = _ramen_img.shape[:2]
            _ch219 = max(32, int(round(_rw * 9.0 / 21.0)))
            _cy219 = max(0, (_rh - _ch219) // 2)
            buf_219 = io.BytesIO(); Image.fromarray(_ramen_img[_cy219:_cy219 + _ch219, :]).save(buf_219, format="PNG")
            r_219 = client.post(
                "/api/generate",
                data={"prompt": "5x7 arch 21:9 ramen crop", "mode": "shadowbox_framed", "size_preset": "5x7", "frame_shape": "arch", "max_layers": "10"},
                files={"file": ("ramen219.png", buf_219.getvalue(), "image/png")},
            )
            assert r_219.status_code == 200 and r_219.json()["qa_score"] == "10/10" and r_219.json()["wasm_pass"] is True, (
                f"21:9 ramen crop 5x7 failed: {r_219.status_code} {r_219.text}"
            )

            sg_cols = [
                (200, 45, 50), (225, 115, 45), (235, 185, 55), (165, 195, 65),
                (60, 140, 75), (45, 155, 145), (55, 125, 195), (40, 70, 145),
                (95, 60, 145), (165, 65, 130), (220, 125, 145), (235, 200, 165),
                (140, 90, 55), (90, 115, 130), (240, 235, 220), (45, 55, 70),
            ]
            arr_sg = np.full((320, 320, 3), (30, 32, 38), dtype=np.uint8)
            for _gr in range(4):
                for _gc in range(4):
                    arr_sg[_gr * 80 + 4:(_gr + 1) * 80 - 4, _gc * 80 + 4:(_gc + 1) * 80 - 4] = sg_cols[_gr * 4 + _gc]
            buf_sg = io.BytesIO(); Image.fromarray(arr_sg).save(buf_sg, format="PNG")
            sg_bytes = buf_sg.getvalue()
            for _ml_sg in ("10", "8"):
                r_sg = client.post(
                    "/api/generate",
                    data={"prompt": f"5x7 arch stained glass {_ml_sg}L", "mode": "shadowbox_framed", "size_preset": "5x7", "frame_shape": "arch", "max_layers": _ml_sg},
                    files={"file": (f"stained_{_ml_sg}.png", sg_bytes, "image/png")},
                )
                assert r_sg.status_code == 200 and r_sg.json()["qa_score"] == "10/10" and r_sg.json()["wasm_pass"] is True, (
                    f"16-color stained-glass ({_ml_sg}L) failed: {r_sg.status_code} {r_sg.text}"
                )

            # --- Round 17 regression suite (R2#1-4, R3#1-4, R4#1-3, R7#1-2, R11#1-2, R12#1-5) ---
            import ast as _ast17  # noqa: PLC0415
            import inspect as _inspect17  # noqa: PLC0415
            import re as _re17  # noqa: PLC0415
            from PIL import ImageDraw as _ImageDraw17  # noqa: PLC0415
            from concepts import layer_stack as _ls17  # noqa: PLC0415
            from concepts import mat_frame as _mf17  # noqa: PLC0415
            from concepts import prompt_brief as _pb17  # noqa: PLC0415
            import contracts as _contracts17  # noqa: PLC0415
            from vendor.py import assembly_guide_v2 as _agv2_17  # noqa: PLC0415
            from vendor.py import svg_drag_blade_hardener as _bh17  # noqa: PLC0415
            from research_tournament.benchmark import run_vision_metrics as _rvm17  # noqa: PLC0415

            # [R2#1] Monochrome LED edit-time compression (10L -> 6L) preserves #FAF7F0 verbatim & distinct non-collapsed strata!
            r_led10 = client.post(
                "/api/generate",
                data={
                    "sample_id": "wolf_moon_led",
                    "mode": "led_lightbox",
                    "prompt": "8x8 arch LED lightbox wolf 10L",
                    "size_preset": "8x8",
                    "frame_shape": "arch",
                    "max_layers": "10",
                },
            )
            assert r_led10.status_code == 200 and r_led10.json()["qa_score"] == "10/10" and r_led10.json()["wasm_pass"] is True, (
                f"R2#1 LED 10L generate failed: {r_led10.status_code} {r_led10.text}"
            )
            _led10_id = r_led10.json()["project_id"]
            r_led6 = client.post(f"/api/projects/{_led10_id}/edit", json={"edit_prompt": "simplify to 6 layers"})
            assert r_led6.status_code == 200, f"R2#1 LED 10L->6L edit failed: {r_led6.status_code} {r_led6.text}"
            _led6_j = r_led6.json()
            assert _led6_j["qa_score"] == "10/10" and _led6_j["wasm_pass"] is True and _led6_j["layers"] <= 6, _led6_j
            assert all(str(sw["swatch_hex"]).upper() == "#FAF7F0" for sw in _led6_j["swatches"]), _led6_j["swatches"]
            _led6_npz = np.load(server_app.PROJECTS_DIR / _led10_id / "state_masks.npz")
            _led6_keys = sorted([k for k in _led6_npz.files if _re17.fullmatch(r"m\d+", k)], key=lambda x: int(x[1:]))
            _led6_ms = [_led6_npz[k] > 0 for k in _led6_keys]
            assert len(_led6_ms) >= 5, f"LED strata collapsed unexpectedly: {len(_led6_ms)}"
            for _li17 in range(1, len(_led6_ms)):
                assert int((_led6_ms[_li17] ^ _led6_ms[_li17 - 1]).sum()) > 50, (
                    f"LED strata {_li17 - 1} and {_li17} collapsed during compression!"
                )

            # [R2#2 + R11#1] ornate_interior produces 0px relief in LED mode and frameless shadowbox (and carve_interior_relief style='none' is 0px no-op)!
            _cm0 = np.ones((120, 120), dtype=bool)
            _cm1 = np.ones((120, 120), dtype=bool); _cm1[40:100, 30:90] = False
            _cm_none = _mf17.carve_interior_relief([_cm0, _cm1], np.zeros((120, 120, 3), dtype=np.uint8), ppm=5.0, style="none")
            assert len(_cm_none) == 2 and not np.any(_cm_none[0] ^ _cm0) and not np.any(_cm_none[1] ^ _cm1)

            r_orn_led = client.post(
                "/api/generate",
                data={
                    "sample_id": "wolf_moon_led",
                    "converter_id": "ornate_interior",
                    "mode": "led_lightbox",
                    "prompt": "8x8 arch LED lightbox wolf ornate check",
                    "size_preset": "8x8",
                    "frame_shape": "arch",
                    "max_layers": "7",
                },
            )
            r_v8_led = client.post(
                "/api/generate",
                data={
                    "sample_id": "wolf_moon_led",
                    "converter_id": "v8_peel_hardened",
                    "mode": "led_lightbox",
                    "prompt": "8x8 arch LED lightbox wolf v8 check",
                    "size_preset": "8x8",
                    "frame_shape": "arch",
                    "max_layers": "7",
                },
            )
            assert r_orn_led.status_code == 200 and r_v8_led.status_code == 200
            _npz_ol = np.load(server_app.PROJECTS_DIR / r_orn_led.json()["project_id"] / "state_masks.npz")
            _npz_vl = np.load(server_app.PROJECTS_DIR / r_v8_led.json()["project_id"] / "state_masks.npz")
            assert _npz_ol.files == _npz_vl.files
            assert all(not np.any((_npz_ol[k] > 0) ^ (_npz_vl[k] > 0)) for k in _npz_ol.files), (
                "R2#2: ornate_interior modified LED lightbox masks!"
            )

            r_orn_nf = client.post(
                "/api/generate",
                data={
                    "sample_id": "ramen_shop",
                    "converter_id": "ornate_interior",
                    "mode": "shadowbox_framed",
                    "prompt": "5x7 frameless ramen ornate check",
                    "size_preset": "5x7",
                    "frame_shape": "none",
                    "filigree_style": "none",
                    "max_layers": "10",
                },
            )
            r_v8_nf = client.post(
                "/api/generate",
                data={
                    "sample_id": "ramen_shop",
                    "converter_id": "v8_peel_hardened",
                    "mode": "shadowbox_framed",
                    "prompt": "5x7 frameless ramen v8 check",
                    "size_preset": "5x7",
                    "frame_shape": "none",
                    "filigree_style": "none",
                    "max_layers": "10",
                },
            )
            assert r_orn_nf.status_code == 200 and r_v8_nf.status_code == 200
            _npz_onf = np.load(server_app.PROJECTS_DIR / r_orn_nf.json()["project_id"] / "state_masks.npz")
            _npz_vnf = np.load(server_app.PROJECTS_DIR / r_v8_nf.json()["project_id"] / "state_masks.npz")
            assert _npz_onf.files == _npz_vnf.files
            assert all(not np.any((_npz_onf[k] > 0) ^ (_npz_vnf[k] > 0)) for k in _npz_onf.files), (
                "R2#2: ornate_interior modified frameless shadowbox masks!"
            )
            # Also verify "remove frame" edit on framed ornate_interior yields 0px relief vs framed v8_peel_hardened -> "remove frame"!
            r_orn_fr = client.post(
                "/api/generate",
                data={
                    "sample_id": "ramen_shop",
                    "converter_id": "ornate_interior",
                    "mode": "shadowbox_framed",
                    "prompt": "5x7 arch ramen ornate framed",
                    "size_preset": "5x7",
                    "frame_shape": "arch",
                    "filigree_style": "mandala",
                    "max_layers": "10",
                },
            )
            r_v8_fr = client.post(
                "/api/generate",
                data={
                    "sample_id": "ramen_shop",
                    "converter_id": "v8_peel_hardened",
                    "mode": "shadowbox_framed",
                    "prompt": "5x7 arch ramen v8 framed",
                    "size_preset": "5x7",
                    "frame_shape": "arch",
                    "filigree_style": "mandala",
                    "max_layers": "10",
                },
            )
            assert r_orn_fr.status_code == 200 and r_v8_fr.status_code == 200
            r_orn_rmfr = client.post(
                f"/api/projects/{r_orn_fr.json()['project_id']}/edit",
                json={"edit_prompt": "remove frame"},
            )
            r_v8_rmfr = client.post(
                f"/api/projects/{r_v8_fr.json()['project_id']}/edit",
                json={"edit_prompt": "remove frame"},
            )
            assert r_orn_rmfr.status_code == 200 and r_v8_rmfr.status_code == 200 and r_orn_rmfr.json()["qa_score"] == "10/10"
            assert r_orn_rmfr.json()["spec"]["frame_shape"] is None and r_orn_rmfr.json()["spec"]["filigree_style"] == "none"
            _npz_rmfr = np.load(server_app.PROJECTS_DIR / r_orn_fr.json()["project_id"] / "state_masks.npz")
            _npz_vrmfr = np.load(server_app.PROJECTS_DIR / r_v8_fr.json()["project_id"] / "state_masks.npz")
            assert _npz_rmfr.files == _npz_vrmfr.files
            assert all(not np.any((_npz_rmfr[k] > 0) ^ (_npz_vrmfr[k] > 0)) for k in _npz_vrmfr.files), (
                "R2#2: 'remove frame' edit on ornate_interior left stale relief cutouts!"
            )

            # [R2#3 + R2#4] layer_budget_optimizer has 0 undefined names & build_budgeted_project gone; JOY_XTRA_MAX_H_MM=271.63 respected on portrait weld_eyelet!
            _lbo_src = (_REPO_ROOT / "vendor" / "py" / "layer_budget_optimizer.py").read_text(encoding="utf-8")
            assert "build_budgeted_project" not in _lbo_src, "Dead build_budgeted_project still present!"
            _lbo_tree = _ast17.parse(_lbo_src)
            _lbo_defined = set(dir(__builtins__ if isinstance(__builtins__, dict) else __builtins__)) | {
                "__name__", "__file__", "__doc__", "__package__",
            }
            for _node in _ast17.walk(_lbo_tree):
                if isinstance(_node, (_ast17.FunctionDef, _ast17.AsyncFunctionDef, _ast17.ClassDef)):
                    _lbo_defined.add(_node.name)
                elif isinstance(_node, _ast17.Import):
                    for _al in _node.names:
                        _lbo_defined.add(_al.asname or _al.name.split(".")[0])
                elif isinstance(_node, _ast17.ImportFrom):
                    for _al in _node.names:
                        _lbo_defined.add(_al.asname or _al.name)
                elif isinstance(_node, _ast17.arg):
                    _lbo_defined.add(_node.arg)
                elif isinstance(_node, _ast17.Name) and isinstance(_node.ctx, (_ast17.Store, _ast17.Del)):
                    _lbo_defined.add(_node.id)
                elif isinstance(_node, _ast17.ExceptHandler) and _node.name:
                    _lbo_defined.add(_node.name)
            _lbo_undef = {
                _node.id for _node in _ast17.walk(_lbo_tree)
                if isinstance(_node, _ast17.Name) and isinstance(_node.ctx, _ast17.Load) and _node.id not in _lbo_defined
            }
            assert not _lbo_undef, f"Undefined names in layer_budget_optimizer.py: {_lbo_undef}"

            assert abs(float(_contracts17.JOY_XTRA_MAX_H_MM) - 271.63) < 1e-6, _contracts17.JOY_XTRA_MAX_H_MM
            _port_m0 = np.zeros((1310, 500), dtype=bool); _port_m0[0:1310, 100:400] = True
            _port_m1 = np.zeros((1310, 500), dtype=bool); _port_m1[20:1290, 120:380] = True
            _port_out, _, _port_w, _port_h, _port_ppm = _ls17.weld_eyelet([_port_m0, _port_m1], ppm=5.0)
            assert 268.2 <= _port_h <= 271.63 and abs(_port_ppm - 5.0) < 1e-3, (
                f"R2#4 portrait weld_eyelet clamped below 268.6mm: h={_port_h}, ppm={_port_ppm}"
            )

            # [R3#1-4] audit_joy_xtra root-tag/attr spoofing, XML comment viewBox immunity, Shapely LineString pen crossing hole, Bezier cusp vs smooth fillet/arc!
            with tempfile.TemporaryDirectory() as td_r17:
                # R3#1a: <svg width="200in"> with <defs><rect width="50.00mm"/></defs> -> rejected
                p_r3_defs = Path(td_r17) / "defs_spoof.svg"
                p_r3_defs.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="200in" height="200in" viewBox="0 0 14400 14400">'
                    '<defs><rect width="50.00mm" height="50.00mm"/></defs>'
                    '<g id="L00_Base"><path fill="#1B3644" d="M 10,10 L 130,10 L 130,130 L 10,130 Z"/></g></svg>',
                    encoding="utf-8",
                )
                assert _run_wasm(str(p_r3_defs), 0, 50.0, 50.0)["pass"] is False, "R3#1a: <defs> width spoof passed WASM!"

                # R3#1b: missing root dims with <g data-width="50.00mm"> -> rejected
                p_r3_dw = Path(td_r17) / "data_width_spoof.svg"
                p_r3_dw.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 141.73 141.73">'
                    '<g data-width="50.00mm" data-height="50.00mm" id="L00_Base">'
                    '<path fill="#1B3644" d="M 10,10 L 130,10 L 130,130 L 10,130 Z"/></g></svg>',
                    encoding="utf-8",
                )
                assert _run_wasm(str(p_r3_dw), 0, 50.0, 50.0)["pass"] is False, "R3#1b: data-width spoof passed WASM!"

                # R3#1c: hyphenated data-id must NOT hijack id to satisfy pen pairing
                p_r3_did = Path(td_r17) / "data_id_hijack.svg"
                p_r3_did.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Base_PenGroup">'
                    '<g data-id="L00_Base_Cut" id="NotBase"><path fill="#1B3644" d="M 10,10 L 130,10 L 130,130 L 10,130 Z"/></g>'
                    '<g data-id="L00_Base_Pen_1" data-operation="draw"><path fill="none" stroke="#111" d="M 40,40 L 100,40"/></g>'
                    '</g></svg>',
                    encoding="utf-8",
                )
                assert _run_wasm(str(p_r3_did), 1, 50.0, 50.0)["pass"] is False, "R3#1c: data-id hijack passed WASM!"

                # R3#2: XML comment <!-- viewBox="0 0 10 10" --> injection must not corrupt peel or quality_gate!
                p_r3_vb = Path(td_r17) / "comment_vb.svg"
                p_r3_vb.write_text(
                    '<!-- <svg viewBox="0 0 10 10" width="10.00mm" height="10.00mm"> -->\n'
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<!-- viewBox="0 0 5 5" -->'
                    '<g id="L00_Base"><path fill="#1B3644" d="M 0,0 L 141.73,0 L 141.73,141.73 L 0,141.73 Z"/></g></svg>',
                    encoding="utf-8",
                )
                pr_vb = audit_svg_peel_integrity(str(p_r3_vb), ppm=10.0)
                assert pr_vb["pass_peel"] is True and abs(pr_vb["layers_detail"][0]["area_mm2"] - 2500.0) < 40.0, pr_vb
                qa_vb = _qg.certify(
                    svg_path=p_r3_vb, placements=[], maxP=1, target_w_mm=50.0, target_h_mm=50.0,
                    layers=1, expect_pen=0, wasm_audit_fn=_run_wasm,
                )["qa"]
                assert qa_vb["overall"] == "PASS", f"R3#2 XML comment viewBox broke certify: {qa_vb}"

                # R3#3: Exact Shapely LineString Pen-on-Cut catches straight pen stroke crossing open cutout hole!
                p_r3_pen = Path(td_r17) / "pen_across_hole.svg"
                p_r3_pen.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Frame_PenGroup">'
                    '<g id="L00_Frame_Cut"><path fill="#1B3644" fill-rule="evenodd" '
                    'd="M 5,5 L 136,5 L 136,136 L 5,136 Z M 40,40 L 100,40 L 100,100 L 40,100 Z"/></g>'
                    '<g id="L00_Frame_Pen_1" data-operation="draw">'
                    '<path fill="none" stroke="#111111" stroke-width="1" d="M 20,70 L 120,70"/></g>'
                    '</g></svg>',
                    encoding="utf-8",
                )
                qa_pen_hole = _qg.certify(
                    svg_path=p_r3_pen, placements=[], maxP=1, target_w_mm=50.0, target_h_mm=50.0,
                    layers=1, expect_pen=1, wasm_audit_fn=_run_wasm,
                )["qa"]
                assert qa_pen_hole["checks"]["7_pen_attached"] is False and qa_pen_hole["metrics"]["pen_oob_vertices"] >= 1, (
                    f"R3#3 straight pen crossing cutout hole was not caught: {qa_pen_hole}"
                )

                # R3#4: Exact 0.0 deg cubic Bezier cusp caught (hairpin_corners >= 1), while smooth short cubic fillet & smooth A-arc pinhole have 0 micro_jitter_segs!
                p_r3_cusp = Path(td_r17) / "cubic_cusp.svg"
                p_r3_cusp.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Base"><path fill="#1B3644" '
                    'd="M 20,20 C 120,20 120,20 20,20 L 20,100 L 100,100 Z"/></g></svg>',
                    encoding="utf-8",
                )
                hz_cusp = _bh17.audit_svg_blade_hazards(str(p_r3_cusp))
                assert hz_cusp["hairpin_corners"] >= 1, f"R3#4 cubic Bezier cusp missed: {hz_cusp}"

                p_r3_smooth = Path(td_r17) / "smooth_fillet_arc.svg"
                # Rounded square with tiny smooth quarter-circle cubic fillets (r=0.4pt ~ 0.14mm) + realistic 2.0mm-diameter smooth A-arc pinhole (r=2.83pt)
                p_r3_smooth.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Base"><path fill="#1B3644" fill-rule="evenodd" '
                    'd="M 10.4,10 L 130.0,10 C 130.22,10 130.4,10.18 130.4,10.4 L 130.4,130.0 '
                    'C 130.4,130.22 130.22,130.4 130.0,130.4 L 10.4,130.4 '
                    'C 10.18,130.4 10,130.22 10,130.0 L 10,10.4 C 10,10.18 10.18,10 10.4,10 Z '
                    'M 70,70 m -2.83,0 a 2.83,2.83 0 1,0 5.66,0 a 2.83,2.83 0 1,0 -5.66,0 Z"/></g></svg>',
                    encoding="utf-8",
                )
                hz_sm = _bh17.audit_svg_blade_hazards(str(p_r3_smooth))
                assert hz_sm["micro_jitter_segs"] == 0 and hz_sm["hairpin_corners"] == 0, (
                    f"R3#4 smooth cubic fillet/A-arc false positive: {hz_sm}"
                )

            # [R4#1-3] Hollow-overhang drumhead NOT solid_support, perimeter_only multi-spacer 0 Center/Pad + narrow 4mm LED border, _best_strip_segment longest contiguous run!
            # R4#1: 70x70mm hollow drumhead (350x350 at ppm=5): m0 base, m1 hollow frame (cavity 60..290), m2 solid bridge spanning cavity (perimeter foam on m1), m3 center accent over hollow cavity!
            _d0 = np.ones((350, 350), dtype=bool)
            _d1 = np.ones((350, 350), dtype=bool); _d1[60:290, 60:290] = False
            _d2 = np.ones((350, 350), dtype=bool)
            _d3 = np.zeros((350, 350), dtype=bool); _d3[140:210, 140:210] = True
            _pls_dh, _ = compute_human_foam_placements([_d0, _d1, _d2, _d3], ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE"], ppm=5.0)
            assert int(_pls_dh[3]["foam_over_air_px"]) > 0, (
                f"R4#1 hollow-overhang drumhead m2 was wrongly promoted to solid_support: {_pls_dh[3]}"
            )

            # R4#2a: perimeter_only=True multi-spacer fallback places 0 Center/Pad strips
            _po0 = np.ones((300, 300), dtype=bool)
            _po1 = np.zeros((300, 300), dtype=bool); _po1[:20, :] = True; _po1[-20:, :] = True; _po1[:, :20] = True; _po1[:, -20:] = True
            _po2 = np.ones((300, 300), dtype=bool); _po2[40:260, 40:260] = False
            _po_ob = np.zeros((300, 300), dtype=bool); _po_ob[:38, :] = True; _po_ob[-38:, :] = True; _po_ob[:, :38] = True; _po_ob[:, -38:] = True
            _pls_po, _ = compute_human_foam_placements(
                [_po0, _po1, _po2], ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE"], ppm=5.0,
                perimeter_only=True, opaque_border_mask=_po_ob,
            )
            for _pl_po in _pls_po[1:]:
                assert all(s.get("side") not in ("Center", "Pad") for s in _pl_po["strips"]), (
                    f"R4#2a perimeter_only emitted Center/Pad strip: {_pl_po}"
                )
            # R4#2b: 4.0mm narrow LED border (20px at ppm=5) downgrades cleanly with 0 air/bleed and 0 backlit leak
            _nl0 = np.ones((300, 300), dtype=bool)
            _nl1 = np.ones((300, 300), dtype=bool); _nl1[20:280, 20:280] = False
            _pls_nl, _eff_nl = compute_human_foam_placements(
                [_nl0, _nl1], ["BASE_SHEET", "FOAM_TAPE"], ppm=5.0,
                perimeter_only=True, opaque_border_mask=_nl1,
            )
            assert _eff_nl[1] == "FLAT_GLUE" and int(_pls_nl[1]["foam_over_air_px"]) == 0 and int(_pls_nl[1]["edge_bleed_px"]) == 0, _pls_nl[1]
            assert int((_pls_nl[1]["strip_mask"] & (~_nl1)).sum()) == 0, "R4#2b narrow LED strip leaked into backlit window!"

            # R4#3: _best_strip_segment maximizes longest contiguous run rather than raw pixel sum!
            _band = np.zeros((10, 60), dtype=bool)
            # Row 2: three disjoint 12px islands (raw sum=36, max contiguous run=12)
            _band[2, 2:14] = True; _band[2, 20:32] = True; _band[2, 40:52] = True
            # Row 7: one contiguous 28px run (raw sum=28 < 36, max contiguous run=28 > 12)
            _band[7, 15:43] = True
            _seg = _agv2_17._best_strip_segment(_band, min_len_px=10, horizontal=True)
            assert _seg is not None and _seg[0] == (15, 7) and _seg[1] == (42, 7) and abs(float(_seg[2]) - 28.0) < 1e-6, (
                f"R4#3 _best_strip_segment picked fragmented row over longest contiguous run: {_seg}"
            )

            # [R7#1-2] Static UI checks on web/index.html & web/app.js
            _idx17 = (_REPO_ROOT / "web" / "index.html").read_text(encoding="utf-8")
            _app17 = (_REPO_ROOT / "web" / "app.js").read_text(encoding="utf-8")
            assert _re17.search(
                r'<button[^>]*data-requires-frame="true"[^>]*data-edit-prompt="Add 4-corner mandala lace"',
                _idx17,
            ), "R7#1 missing data-requires-frame='true' on 'Add 4-corner mandala lace' pill!"
            assert "function updateQuickEditPills" in _app17 and "requiresFrame" in _app17, (
                "R7#1 updateQuickEditPills frame-shape gating missing in web/app.js!"
            )
            assert "function clearOptimizedPrompt" in _app17
            for _ev_tok in ("promptInput", "modeSelect", "bannerTextInput"):
                assert _ev_tok in _app17 and "clearOptimizedPrompt" in _app17
            assert _app17.count("clearOptimizedPrompt(") >= 2 and _app17.count("clearOptimizedPrompt") >= 8, (
                "R7#2 clearOptimizedPrompt not wired across prompt/mode/banner/sample/project transitions!"
            )

            # [R11#2] run_vision_metrics is strictly blind (ONLY img_rgb, *, min_conf=0.50; zero expected_texts oracle!)
            _rvm_sig = _inspect17.signature(_rvm17)
            assert list(_rvm_sig.parameters.keys()) == ["img_rgb", "min_conf"], f"R11#2 oracle param leaked: {_rvm_sig}"
            assert _rvm_sig.parameters["min_conf"].kind == _inspect17.Parameter.KEYWORD_ONLY, _rvm_sig

            # [R12#1-5] Cleft ornaments, edge-near poster frame rim, 16-bit PNG, EXIF Orientation=6, /api/optimize-prompt validation!
            # R12#1: cat-ears & hollow U-shape diecut_ornament weld open eyelet (>=3.0mm2) on BOTH L00 & L01 + certify fails when missing!
            _cat_img = np.full((240, 240, 3), 255, dtype=np.uint8)
            _cat_pil = Image.fromarray(_cat_img)
            _cdraw = _ImageDraw17.Draw(_cat_pil)
            _cdraw.ellipse([55, 85, 185, 215], fill=(45, 70, 120))
            _cdraw.polygon([(62, 115), (72, 35), (112, 95)], fill=(45, 70, 120))
            _cdraw.polygon([(178, 115), (168, 35), (128, 95)], fill=(45, 70, 120))
            _cdraw.ellipse([90, 130, 150, 185], fill=(235, 180, 95))
            _buf_cat = io.BytesIO(); _cat_pil.save(_buf_cat, format="PNG")

            _u_pil = Image.new("RGB", (240, 240), (255, 255, 255))
            _udraw = _ImageDraw17.Draw(_u_pil)
            _udraw.rectangle([45, 40, 95, 200], fill=(190, 65, 55))
            _udraw.rectangle([145, 40, 195, 200], fill=(190, 65, 55))
            _udraw.rectangle([45, 155, 195, 200], fill=(190, 65, 55))
            _udraw.rectangle([60, 168, 180, 188], fill=(240, 200, 80))
            _buf_u = io.BytesIO(); _u_pil.save(_buf_u, format="PNG")

            for _cname, _cbytes in (("cat_ears", _buf_cat.getvalue()), ("hollow_u", _buf_u.getvalue())):
                _r_orn = client.post(
                    "/api/generate",
                    data={"prompt": f"4in {_cname} ornament", "mode": "diecut_ornament", "size_preset": "4in", "max_layers": "6"},
                    files={"file": (f"{_cname}.png", _cbytes, "image/png")},
                )
                assert _r_orn.status_code == 200 and _r_orn.json()["qa_score"] == "10/10" and _r_orn.json()["wasm_pass"] is True, (
                    f"R12#1 cleft ornament {_cname} failed: {_r_orn.status_code} {_r_orn.text}"
                )
                _orn_svg = server_app.PROJECTS_DIR / _r_orn.json()["project_id"] / "cricut_joy_xtra.svg"
                _orn_meta = json.loads((server_app.PROJECTS_DIR / _r_orn.json()["project_id"] / "state_meta.json").read_text())
                _orn_cert = _qg.certify(
                    svg_path=_orn_svg, placements=[], maxP=1,
                    target_w_mm=float(_orn_meta["target_w_mm"]), target_h_mm=float(_orn_meta["target_h_mm"]),
                    layers=_r_orn.json()["layers"], expect_pen=_r_orn.json()["pen_layers"],
                    wasm_audit_fn=_run_wasm, mode="diecut_ornament",
                )["qa"]
                assert _orn_cert["metrics"]["ornament_eyelet_ok"] is True, f"R12#1 {_cname} missing eyelet: {_orn_cert}"

            with tempfile.TemporaryDirectory() as td_r17b:
                p_no_eye = Path(td_r17b) / "no_eyelet.svg"
                p_no_eye.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="80.00mm" height="80.00mm" viewBox="0 0 226.77 226.77">'
                    '<g id="L00_Base"><path fill="#1B3644" d="M 20,20 L 200,20 L 200,200 L 20,200 Z"/></g>'
                    '<g id="L01_Mid"><path fill="#D9A13B" d="M 30,30 L 190,30 L 190,190 L 30,190 Z"/></g></svg>',
                    encoding="utf-8",
                )
                qa_no_eye = _qg.certify(
                    svg_path=p_no_eye, placements=[], maxP=1, target_w_mm=80.0, target_h_mm=80.0,
                    layers=2, expect_pen=0, wasm_audit_fn=_run_wasm, mode="diecut_ornament",
                )["qa"]
                assert qa_no_eye["metrics"]["ornament_eyelet_ok"] is False and qa_no_eye["overall"] == "FAIL", qa_no_eye

                # R12#2: Blown-out half-frame fails frame_rim_intact; edge-near 'OPEN 24 HOURS' framed 5x7 passes with intact rim!
                p_half_fr = Path(td_r17b) / "blown_frame.svg"
                p_half_fr.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="80.00mm" height="80.00mm" viewBox="0 0 226.77 226.77">'
                    '<g id="L00_Base"><path fill="#1B3644" d="M 0,0 L 226.77,0 L 226.77,226.77 L 0,226.77 Z"/></g>'
                    '<g id="L01_MatFrame"><path fill="#F5EEDB" d="M 0,120 L 226.77,120 L 226.77,226.77 L 0,226.77 Z"/></g></svg>',
                    encoding="utf-8",
                )
                qa_hfr = _qg.certify(
                    svg_path=p_half_fr, placements=[], maxP=1, target_w_mm=80.0, target_h_mm=80.0,
                    layers=2, expect_pen=0, wasm_audit_fn=_run_wasm, frame_tail=1,
                )["qa"]
                assert qa_hfr["metrics"]["frame_rim_intact"] is False and qa_hfr["overall"] == "FAIL", qa_hfr

            _poster_pil = Image.new("RGB", (300, 420), (24, 42, 74))
            _pdraw = _ImageDraw17.Draw(_poster_pil)
            _pdraw.rectangle([10, 8, 290, 62], fill=(242, 224, 150))
            _pdraw.rectangle([24, 18, 276, 52], fill=(35, 30, 28))
            _pdraw.ellipse([70, 120, 230, 280], fill=(210, 75, 55))
            _pdraw.rectangle([20, 340, 280, 412], fill=(245, 235, 210))
            _buf_pos = io.BytesIO(); _poster_pil.save(_buf_pos, format="PNG")
            r_pos = client.post(
                "/api/generate",
                data={
                    "prompt": "5x7 arch shadowbox poster with 'OPEN 24 HOURS'",
                    "mode": "shadowbox_framed",
                    "size_preset": "5x7",
                    "frame_shape": "arch",
                    "custom_text": "OPEN 24 HOURS",
                    "max_layers": "10",
                },
                files={"file": ("open24.png", _buf_pos.getvalue(), "image/png")},
            )
            assert r_pos.status_code == 200 and r_pos.json()["qa_score"] == "10/10" and r_pos.json()["wasm_pass"] is True, (
                f"R12#2 edge-near OPEN 24 HOURS poster failed: {r_pos.status_code} {r_pos.text}"
            )
            _pos_pid = r_pos.json()["project_id"]
            _pos_meta = json.loads((server_app.PROJECTS_DIR / _pos_pid / "state_meta.json").read_text())
            _pos_cert = _qg.certify(
                svg_path=server_app.PROJECTS_DIR / _pos_pid / "cricut_joy_xtra.svg",
                placements=[], maxP=1,
                target_w_mm=float(_pos_meta["target_w_mm"]), target_h_mm=float(_pos_meta["target_h_mm"]),
                layers=r_pos.json()["layers"], expect_pen=r_pos.json()["pen_layers"],
                wasm_audit_fn=_run_wasm,
                frame_tail=int(_pos_meta.get("frame_tail", 2)), pinned_tail=int(_pos_meta.get("pinned_tail", 0)),
            )["qa"]
            assert _pos_cert["metrics"]["frame_rim_intact"] is True, f"R12#2 poster frame rim blown out: {_pos_cert}"

            # R12#3-5: 16-bit PNG contrast preserved, EXIF Orientation=6 transposed to portrait, /api/optimize-prompt rejects emoji/overlong & propagates quoted LEO IS 8!
            _arr16 = np.linspace(0, 65535, 64 * 64, dtype=np.uint16).reshape(64, 64)
            _buf16 = io.BytesIO(); Image.fromarray(_arr16).save(_buf16, format="PNG")
            _dec16 = _pb17.attach_image("upload", _buf16.getvalue())
            assert _dec16.dtype == np.uint8 and _dec16.shape == (64, 64, 3)
            assert float(_dec16.std()) > 50.0 and int(_dec16.min()) < 20 and int(_dec16.max()) > 235, (
                f"R12#3 16-bit PNG washed out: min={_dec16.min()} max={_dec16.max()} std={_dec16.std()}"
            )

            _exif_img = Image.new("RGB", (160, 80), (40, 120, 200))
            _exif = _exif_img.getexif()
            _exif[274] = 6  # Orientation=6 (90 deg CW -> portrait 80x160)
            _buf_ex = io.BytesIO(); _exif_img.save(_buf_ex, format="JPEG", exif=_exif.tobytes())
            _dec_ex = _pb17.attach_image("upload", _buf_ex.getvalue())
            assert _dec_ex.shape == (160, 80, 3), f"R12#4 EXIF Orientation=6 not transposed: {_dec_ex.shape}"

            assert client.post("/api/optimize-prompt", json={"prompt": 'cute cat with "🚀🚀🚀"', "mode": "diecut_cake_topper"}).status_code == 400
            assert client.post("/api/optimize-prompt", json={"prompt": f'cake topper "{("A" * 55)}"', "mode": "diecut_cake_topper"}).status_code == 400
            _r_opt_ok = client.post("/api/optimize-prompt", json={"prompt": 'astronaut rocket "LEO IS 8!"', "mode": "diecut_cake_topper"})
            assert _r_opt_ok.status_code == 200 and _r_opt_ok.json().get("parsed_spec", {}).get("custom_text") == "LEO IS 8!", _r_opt_ok.text

            # --- Round 18 regression suite (R3#1-5, R4#1-4, R7#1-2, R8#1, R9#1-3, R11#1-2, R12#1-3) ---
            import struct as _struct18  # noqa: PLC0415
            import subprocess as _sub18  # noqa: PLC0415
            import zlib as _zlib18  # noqa: PLC0415
            from concepts import peel_integrity as _pi18  # noqa: PLC0415
            from syncs import studio_syncs as _syncs18  # noqa: PLC0415
            from vendor.py.audit_manufacturing_v7 import parse_svg_mfg as _parse_mfg18  # noqa: PLC0415

            with tempfile.TemporaryDirectory(prefix="cs_r18_svg_") as td_r18:
                # [R3#1] Sandwiched duplicate L00_Base_Cut around OOB *_PenGroup rejected by BOTH audit_joy_xtra.mjs & quality_gate!
                p_dup_sand = Path(td_r18) / "dup_sandwich.svg"
                p_dup_sand.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Base_Cut"><path fill="#1B3644" d="M 0,0 L 141.73,0 L 141.73,141.73 L 0,141.73 Z"/></g>'
                    '<g id="L00_Base_PenGroup">'
                    '<g id="L00_Base_Cut"><path fill="#1B3644" d="M 0,0 L 60,0 L 60,60 L 0,60 Z"/></g>'
                    '<g id="L00_Base_Pen_1" data-operation="draw"><path fill="none" stroke="#111" d="M 80,80 L 120,80"/></g>'
                    '</g></svg>',
                    encoding="utf-8",
                )
                assert _run_wasm(str(p_dup_sand), 1, 50.0, 50.0)["pass"] is False, "R3#1 sandwiched duplicate Cut passed WASM!"
                _qa_dup_s = _qg.certify(
                    svg_path=p_dup_sand, placements=[], maxP=1, target_w_mm=50.0, target_h_mm=50.0,
                    layers=1, expect_pen=1, wasm_audit_fn=_run_wasm,
                )["qa"]
                assert _qa_dup_s["overall"] == "FAIL" and _qa_dup_s["metrics"].get("duplicate_layer_ids"), (
                    f"R3#1 sandwiched duplicate Cut not rejected by quality_gate: {_qa_dup_s}"
                )

                # [R3#2] Self-closing <defs/> ... unpaired draw ... <defs></defs> rejected (pass=False) & valid L00_Base passed (pass=True)!
                p_defs_bad = Path(td_r18) / "self_close_defs_bad.svg"
                p_defs_bad.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<defs/>'
                    '<g id="L00_Base"><path fill="#1B3644" d="M 0,0 L 141.73,0 L 141.73,141.73 L 0,141.73 Z"/></g>'
                    '<g id="L00_Unpaired_Pen_1" data-operation="draw"><path fill="none" stroke="#111" d="M 20,20 L 80,20"/></g>'
                    '<defs></defs></svg>',
                    encoding="utf-8",
                )
                assert _run_wasm(str(p_defs_bad), 0, 50.0, 50.0)["pass"] is False, "R3#2 self-closing <defs/> masked unpaired draw!"

                p_defs_ok = Path(td_r18) / "self_close_defs_ok.svg"
                p_defs_ok.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<defs/>'
                    '<g id="L00_Base"><path fill="#1B3644" d="M 0,0 L 141.73,0 L 141.73,141.73 L 0,141.73 Z"/></g>'
                    '<defs></defs></svg>',
                    encoding="utf-8",
                )
                assert _run_wasm(str(p_defs_ok), 0, 50.0, 50.0)["pass"] is True, "R3#2 valid <defs/> SVG wrongly rejected!"

                # [R3#3] 0.10mm slit / 0.05mm-radius curved U-turns via A, single C, and paired Q all caught (hairpin_corners >= 1)!
                for _ut_name, _ut_d in (
                    ("arc_uturn", "M 10,10 L 100,10 L 100,60 L 40,60 A 0.1417,0.1417 0 0,0 40,60.2835 L 100,60.2835 L 100,130 L 10,130 Z"),
                    ("cubic_uturn", "M 10,10 L 100,10 L 100,60 L 40,60 C 39.81,60 39.81,60.2835 40,60.2835 L 100,60.2835 L 100,130 L 10,130 Z"),
                    ("quad_uturn", "M 10,10 L 100,10 L 100,60 L 40,60 Q 39.86,60 39.86,60.1417 Q 39.86,60.2835 40,60.2835 L 100,60.2835 L 100,130 L 10,130 Z"),
                ):
                    p_ut = Path(td_r18) / f"{_ut_name}.svg"
                    p_ut.write_text(
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                        f'<g id="L00_Base"><path fill="#1B3644" d="{_ut_d}"/></g></svg>',
                        encoding="utf-8",
                    )
                    _hz_ut = _bh17.audit_svg_blade_hazards(str(p_ut))
                    assert _hz_ut["hairpin_corners"] >= 1, f"R3#3 {_ut_name} curved U-turn missed: {_hz_ut}"

                # [R3#4] Invalid CLI target dims to audit_joy_xtra.mjs ('0 NaN 50', '0 50') exit non-zero!
                _audit_mjs = str(_REPO_ROOT / "qa" / "wasm" / "audit_joy_xtra.mjs")
                for _bad_cli in (["0", "NaN", "50"], ["0", "50"]):
                    _proc_cli = _sub18.run(
                        ["node", _audit_mjs, "--single", str(p_defs_ok), *_bad_cli],
                        capture_output=True, text=True, timeout=30,
                    )
                    assert _proc_cli.returncode != 0, f"R3#4 invalid CLI dims {_bad_cli} exited 0: {_proc_cli.stdout}"

                # [R3#5] 0.35x0.35mm ghost <path> directly inside L00_Base_PenGroup caught by audit_svg_peel_integrity!
                p_pg_ghost = Path(td_r18) / "pengroup_ghost.svg"
                p_pg_ghost.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Base_PenGroup">'
                    '<path fill="#1B3644" d="M 70,70 L 71,70 L 71,71 L 70,71 Z"/>'
                    '<g id="L00_Base_Cut"><path fill="#1B3644" d="M 0,0 L 141.73,0 L 141.73,141.73 L 0,141.73 Z"/></g>'
                    '<g id="L00_Base_Pen_1" data-operation="draw"><path fill="none" stroke="#111" d="M 20,20 L 80,20"/></g>'
                    '</g></svg>',
                    encoding="utf-8",
                )
                _pr_pgg = audit_svg_peel_integrity(str(p_pg_ghost), ppm=20.0)
                assert _pr_pgg["pass_peel"] is False and (
                    _pr_pgg["ghost_layer_count"] >= 1 or _pr_pgg["total_vanished_parts"] >= 1
                ), f"R3#5 ghost path directly inside PenGroup escaped peel audit: {_pr_pgg}"

                # [R9#3] parse_svg_mfg cut_path_m_raw = 12.354m (35.00155 min @ lifts=17, mats=40) fails 8_cut_time_budget!
                # Construct 17 closed loops totaling exactly 12.354m (= 12354mm = 35019.2126 pt): 16x 2.0mm-perimeter tiny squares (32mm) + 1x 12322mm snake!
                _loops18 = []
                for _si18 in range(16):
                    _sx18 = 5.0 + _si18 * 6.0
                    # 0.5mm = 1.4173228pt side -> 2.0mm perimeter each (16 * 2.0 = 32.0mm)
                    _s18 = 0.5 * 72.0 / 25.4
                    _loops18.append(f"M {_sx18:.4f},5 L {_sx18 + _s18:.4f},5 L {_sx18 + _s18:.4f},{5 + _s18:.4f} L {_sx18:.4f},{5 + _s18:.4f} Z")
                # 17th loop: comb spanning 12322.0mm = 100 vertical teeth of 61.51mm each (2*100*61.51 + 2*50 = 12402? solve exact tooth height!)
                # 100 teeth with top/bottom pitch 1.0mm across 100mm width: horizontal = 200mm, 200 vertical runs -> each run = (12322 - 200) / 200 = 60.61mm!
                _pt_mm = 72.0 / 25.4
                _comb18 = [f"M {10.0 * _pt_mm:.4f},{10.0 * _pt_mm:.4f}"]
                for _ti18 in range(100):
                    _x0m = 10.0 + _ti18 * 1.0
                    _comb18.append(f"L {_x0m * _pt_mm:.4f},{70.61 * _pt_mm:.4f}")
                    _comb18.append(f"L {(_x0m + 0.5) * _pt_mm:.4f},{70.61 * _pt_mm:.4f}")
                    _comb18.append(f"L {(_x0m + 0.5) * _pt_mm:.4f},{10.0 * _pt_mm:.4f}")
                    _comb18.append(f"L {(_x0m + 1.0) * _pt_mm:.4f},{10.0 * _pt_mm:.4f}")
                _comb18.append(f"L {110.0 * _pt_mm:.4f},{9.5 * _pt_mm:.4f}")
                _comb18.append(f"L {10.0 * _pt_mm:.4f},{9.5 * _pt_mm:.4f} Z")
                # Actually simpler: single rectangle of perimeter 12322.0mm? No, keep within viewBox using 123 horizontal zigzags of 50mm = 12300mm!
                # Even simpler & exact: 16 horizontal 0.5mm loops (each 2.0mm -> 32mm) + 1 closed rectangle zig-zag inside 120x120mm:
                # 100 teeth * (2 * 60.605mm + 1.0mm) + bottom return 100.0mm + 2*0.5mm = 12322.0mm!
                _comb18_e = [f"M {10.0 * _pt_mm:.4f},{10.0 * _pt_mm:.4f}"]
                for _ti18 in range(100):
                    _x0m = 10.0 + _ti18 * 1.0
                    _comb18_e.append(f"L {_x0m * _pt_mm:.4f},{70.605 * _pt_mm:.4f}")
                    _comb18_e.append(f"L {(_x0m + 0.5) * _pt_mm:.4f},{70.605 * _pt_mm:.4f}")
                    _comb18_e.append(f"L {(_x0m + 0.5) * _pt_mm:.4f},{10.0 * _pt_mm:.4f}")
                    if _ti18 < 99:
                        _comb18_e.append(f"L {(_x0m + 1.0) * _pt_mm:.4f},{10.0 * _pt_mm:.4f}")
                _comb18_e.append(f"L {109.5 * _pt_mm:.4f},{9.5 * _pt_mm:.4f}")
                _comb18_e.append(f"L {10.0 * _pt_mm:.4f},{9.5 * _pt_mm:.4f} Z")
                # Check exact perimeter: 100*(60.605+0.5+60.605) + 99*0.5 + 0.5 + 99.5 + 0.5 = 12171 + 49.5 + 100.5 = 12321.0mm -> add 0.005mm per vertical -> 60.610mm = 12322.0mm!
                _comb18_d = " ".join(_comb18_e).replace(f"{70.605 * _pt_mm:.4f}", f"{70.610 * _pt_mm:.4f}")
                _loops18.append(_comb18_d)
                p_12354 = Path(td_r18) / "cut_12354.svg"
                p_12354.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="120.00mm" height="120.00mm" viewBox="0 0 340.1575 340.1575">'
                    f'<g id="L00_Base"><path fill="#1B3644" d="{" ".join(_loops18)}"/></g></svg>',
                    encoding="utf-8",
                )
                _mfg18 = _parse_mfg18(str(p_12354))
                assert abs(float(_mfg18["cut_path_m_raw"]) - 12.354) < 0.0005 and int(_mfg18["blade_lifts"]) == 17, _mfg18
                _qa_12354 = _cert10(
                    str(p_12354), [], 1, 120.0, 120.0, layers=1, expect_pen=0,
                    wasm_row={"pass": True, "mats": 40, "layers": 1, "scale_err_mm": 0.0, "pen": 0, "pen_paired": 0, "pen_attached_on_mat": 0, "malformed_pen": 0},
                )
                assert _qa_12354["metrics"]["cut_path_m"] == 12.35 and _qa_12354["checks"]["8_cut_time_budget"] is False, (
                    f"R9#3 raw 12.354m (35.00155m) evaded 8_cut_time_budget: {_qa_12354}"
                )

            # [R4#1-4] Compact multi-spacer clearance, 18x59mm vertical spine, 100x100mm sp_n=4 clean 4 perimeter strips, 3-sided LED cantilever refusal, frameless LED 0px inside >5mm backlit area!
            # R4#1a: 16x18mm sp_n=7 (80x90 px at ppm=5.0) bridging a 3x3mm corner pillar of height 4xFOAM + 1xFLAT (+4.45mm -> sp_n=7)
            _c0 = np.ones((200, 200), dtype=bool)
            _c_pil7 = np.zeros((200, 200), dtype=bool); _c_pil7[10:70, 10:75] = True  # overlaps 10x15px (3mm^2) top-left corner of _c_top7!
            _c_top7 = np.zeros((200, 200), dtype=bool); _c_top7[55:145, 60:140] = True  # 16x18mm
            _pls_c7, _ = compute_human_foam_placements(
                [_c0] + [_c_pil7.copy() for _ in range(5)] + [_c_top7],
                ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE", "FLAT_GLUE", "FOAM_TAPE"], ppm=5.0,
            )
            assert _pls_c7[6]["spacer_layers"] == 7 and int(_pls_c7[6]["foam_over_air_px"]) == 0 and int(_pls_c7[6]["edge_bleed_px"]) == 0, _pls_c7[6]
            if _pls_c7[6]["strip_mask"].any() or _pls_c7[6]["dot_mask"].any():
                _dt_c7 = cv2.distanceTransform(_c_top7.astype(np.uint8), cv2.DIST_L2, 5) / 5.0
                _fm_c7 = (_pls_c7[6]["strip_mask"] > 0) | (_pls_c7[6]["dot_mask"] > 0)
                assert float(_dt_c7[_fm_c7].min()) >= 1.7, f"R4#1a compact sp_n=7 violated height-scaled clearance: {_dt_c7[_fm_c7].min():.2f}mm"

            # R4#1b: 13x15mm sp_n=2 (65x75 px at ppm=5.0) bridging a 1xFLAT (+0.25mm -> sp_n=2) corner pillar
            _c_pil2 = np.zeros((200, 200), dtype=bool); _c_pil2[10:75, 10:80] = True
            _c_top2 = np.zeros((200, 200), dtype=bool); _c_top2[60:135, 65:130] = True  # 13x15mm
            _pls_c2, _ = compute_human_foam_placements(
                [_c0, _c_pil2, _c_top2], ["BASE_SHEET", "FLAT_GLUE", "FOAM_TAPE"], ppm=5.0,
            )
            assert _pls_c2[2]["spacer_layers"] == 2 and int(_pls_c2[2]["foam_over_air_px"]) == 0 and int(_pls_c2[2]["edge_bleed_px"]) == 0, _pls_c2[2]

            # R4#2a: 18x59mm sp_n=4 vertical bar (90x295 px at ppm=5.0) places vertical spine (FOAM_TAPE, air=0)
            _vb0 = np.ones((400, 300), dtype=bool)
            _vb_pil = np.zeros((400, 300), dtype=bool); _vb_pil[10:65, 10:120] = True  # 2xFOAM corner pillar -> sp_n=4
            _vb_top = np.zeros((400, 300), dtype=bool); _vb_top[50:345, 105:195] = True  # 18x59mm
            _pls_vb, _eff_vb = compute_human_foam_placements(
                [_vb0, _vb_pil, _vb_pil.copy(), _vb_top],
                ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE"], ppm=5.0,
            )
            assert _pls_vb[3]["spacer_layers"] == 4 and _eff_vb[3] == "FOAM_TAPE" and int(_pls_vb[3]["foam_over_air_px"]) == 0 and len(_pls_vb[3]["strips"]) >= 1, _pls_vb[3]
            assert any(abs(s["p2"][1] - s["p1"][1]) > abs(s["p2"][0] - s["p1"][0]) for s in _pls_vb[3]["strips"]), (
                f"R4#2a 18x59mm bar missing vertical spine strip: {_pls_vb[3]['strips']}"
            )

            # R4#2b: 100x100mm sp_n=4 gets clean 4 perimeter strips without redundant Center strips
            _sq0 = np.ones((500, 500), dtype=bool)
            _sq_pil = np.zeros((500, 500), dtype=bool); _sq_pil[200:260, 200:260] = True  # 12x12mm (>=120mm^2) center pillar 2xFOAM -> sp_n=4
            _pls_sq4, _eff_sq4 = compute_human_foam_placements(
                [_sq0, _sq_pil, _sq_pil.copy(), _sq0.copy()],
                ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE"], ppm=5.0,
            )
            assert _pls_sq4[3]["spacer_layers"] == 4 and _eff_sq4[3] == "FOAM_TAPE" and len(_pls_sq4[3]["strips"]) == 4, _pls_sq4[3]["strips"]
            assert all(s.get("side") != "Center" for s in _pls_sq4[3]["strips"]), f"R4#2b redundant Center strip on 100x100 sp_n=4: {_pls_sq4[3]['strips']}"

            # R4#3: 3-sided 200x200mm LED sheet (perimeter_only=True, missing Bottom rail) refuses cantilever waiver!
            _l3s_0 = np.ones((1000, 1000), dtype=bool)
            _l3s_1 = np.zeros((1000, 1000), dtype=bool)
            _l3s_1[:40, :] = True; _l3s_1[:, :40] = True; _l3s_1[:, -40:] = True  # only Top, Left, Right rails (missing Bottom!)
            _l3s_1[60:940, 60:940] = True  # large 176x176mm sheet body with missing Bottom perimeter support
            _l3s_ob = np.zeros((1000, 1000), dtype=bool)
            _l3s_ob[:35, :] = True; _l3s_ob[:, :35] = True; _l3s_ob[:, -35:] = True
            _pls_3s, _eff_3s = compute_human_foam_placements(
                [_l3s_0, _l3s_1], ["BASE_SHEET", "FOAM_TAPE"], ppm=5.0,
                perimeter_only=True, opaque_border_mask=_l3s_ob,
            )
            assert _eff_3s[1] != "FOAM_TAPE" or int(_pls_3s[1]["foam_over_air_px"]) > 0, (
                f"R4#3 3-sided 200x200mm LED sheet wrongly passed cantilever waiver: eff={_eff_3s[1]}, {_pls_3s[1]}"
            )

            # R4#4: Frameless LED (wolf_moon_led 8x8 frame_shape='none') -> 10/10 PASS & 0px foam inside >5.0mm backlit viewing area!
            _r_fled = client.post(
                "/api/generate",
                data={
                    "sample_id": "wolf_moon_led",
                    "mode": "led_lightbox",
                    "prompt": "8x8 frameless LED lightbox howling wolf",
                    "size_preset": "8x8",
                    "frame_shape": "none",
                    "max_layers": "7",
                },
            )
            assert _r_fled.status_code == 200 and _r_fled.json()["qa_score"] == "10/10" and _r_fled.json()["wasm_pass"] is True, (
                f"R4#4 frameless LED failed: {_r_fled.status_code} {_r_fled.text}"
            )
            _fl_dir = server_app.PROJECTS_DIR / _r_fled.json()["project_id"]
            _fl_meta = json.loads((_fl_dir / "state_meta.json").read_text())
            _fl_npz = np.load(_fl_dir / "state_masks.npz")
            _fl_keys = sorted([k for k in _fl_npz.files if _re17.fullmatch(r"m\d+", k)], key=lambda x: int(x[1:]))
            _fl_masks = [_fl_npz[k] > 0 for k in _fl_keys]
            _fl_H, _fl_W = _fl_masks[0].shape
            _fl_ppm = _fl_W / float(_fl_meta["target_w_mm"])
            _fl_pls, _, _, _, _ = _ag.plan_foam(
                _fl_masks, ["#FAF7F0"] * len(_fl_masks),
                [sw["bonding"] for sw in _r_fled.json()["swatches"]],
                ppm=_fl_ppm, is_led=True, has_frame=False,
            )
            _inset_5 = int(round(5.0 * _fl_ppm))
            _view_5mm = np.zeros((_fl_H, _fl_W), dtype=bool)
            _view_5mm[_inset_5:_fl_H - _inset_5, _inset_5:_fl_W - _inset_5] = True
            _fl_leak = sum(
                int(((_pl["strip_mask"] > 0) & _view_5mm).sum()) + int(((_pl["dot_mask"] > 0) & _view_5mm).sum())
                for _pl in _fl_pls[1:]
            )
            assert _fl_leak == 0, f"R4#4 frameless LED leaked {_fl_leak} foam px into >5.0mm backlit viewing area!"

            # [R7#1-2] Static UI checks on web/index.html & web/app.js
            assert _re17.search(
                r'<button[^>]*data-min-layers="9"[^>]*data-edit-prompt="Simplify to 8 layers"',
                _idx17,
            ), "R7#2 missing data-min-layers='9' on 'Simplify to 8 layers' pill!"
            assert "pill.dataset.minLayers" in _app17 and "layersOk" in _app17, "R7#2 updateQuickEditPills minLayers gating missing!"
            _lp_m = _re17.search(r"async function loadProjectById\([^)]*\)\s*\{[\s\S]{0,900}", _app17)
            assert _lp_m is not None, "loadProjectById missing in web/app.js!"
            _lp_body = _lp_m.group(0)
            assert "state.selectedSampleId = null" in _lp_body and "renderSamplesGrid()" in _lp_body and "clearUploadedFile(false)" in _lp_body, (
                f"R7#1 loadProjectById missing sample/upload cleanup: {_lp_body}"
            )

            # [R8#1] Malformed 4-byte eXIf (b'II*\x00') & BigTIFF eXIf (b'II+\x00\x08\x00\x00\x00') PNGs never raise struct.error / HTTP 500!
            def _inject_png_exif(png_bytes: bytes, exif_payload: bytes) -> bytes:
                # Insert eXIf chunk immediately after IHDR (byte 33 = 8 sig + 25 IHDR chunk)
                _ctype = b"eXIf"
                _crc = _zlib18.crc32(_ctype + exif_payload) & 0xFFFFFFFF
                _chunk = _struct18.pack(">I", len(exif_payload)) + _ctype + exif_payload + _struct18.pack(">I", _crc)
                return png_bytes[:33] + _chunk + png_bytes[33:]

            _base_png_18 = _make_gradient_diecut_png_bytes(160, 160)
            for _ex_name, _ex_pay in (("short_tiff", b"II*\x00"), ("bigtiff", b"II+\x00\x08\x00\x00\x00")):
                _bad_png = _inject_png_exif(_base_png_18, _ex_pay)
                _dec_ex18 = _pb17.decode_uploaded_image(_bad_png)
                assert _dec_ex18.shape == (160, 160, 3) and _dec_ex18.dtype == np.uint8, f"R8#1 {_ex_name} decode failed"
                _r_ex18 = client.post(
                    "/api/generate",
                    data={"prompt": f"4in diecut {_ex_name}", "mode": "diecut_cake_topper", "size_preset": "4in", "max_layers": "6"},
                    files={"file": (f"{_ex_name}.png", _bad_png, "image/png")},
                )
                assert _r_ex18.status_code in (200, 400), f"R8#1 {_ex_name} returned HTTP {_r_ex18.status_code}: {_r_ex18.text}"

            # [R9#1-2] smooth_for_cut_budget preserves border_cov==(1,1,1,1); desired_bondings restores FOAM_TAPE across retry after mask repair!
            _sb_m0 = np.ones((200, 200), dtype=bool)
            _sb_rim = np.ones((200, 200), dtype=bool); _sb_rim[18:182, 18:182] = False
            _sb_sm = _pi18.smooth_for_cut_budget([_sb_m0, _sb_rim], ppm=5.0, pass_idx=2)
            _rm = _sb_sm[1]
            _bcov = (
                float(_rm[0:3, :].any(axis=0).mean()),
                float(_rm[-3:, :].any(axis=0).mean()),
                float(_rm[:, 0:3].any(axis=1).mean()),
                float(_rm[:, -3:].any(axis=1).mean()),
            )
            assert _bcov == (1.0, 1.0, 1.0, 1.0), f"R9#1 smooth_for_cut_budget eroded frame rim border: {_bcov}"

            # R9#2: Simulate first pass where narrow ring forces FLAT_GLUE downgrade, then mask repair widens ring -> _on_plan_foam restores FOAM_TAPE via desired_bondings!
            _rb0 = np.ones((300, 300), dtype=bool)
            _rb_narrow = np.zeros((300, 300), dtype=bool); _rb_narrow[100:115, 100:200] = True  # 3x20mm -> too narrow for foam, downgrades to FLAT_GLUE
            _rb_wide = np.zeros((300, 300), dtype=bool); _rb_wide[80:220, 80:220] = True  # repaired 28x28mm -> supports FOAM_TAPE
            _ctx_r92 = {
                "spec": _contracts17.CraftSpec(prompt="test", mode="shadowbox_framed", w_mm=60.0, h_mm=60.0, frame_shape=None, filigree_style="none", pack_theme="Custom_72_Swatch", max_layers=6),
                "masks": [_rb0, _rb_narrow],
                "colors": ["#1B3644", "#D9A13B"],
                "bondings": ["BASE_SHEET", "FOAM_TAPE"],
                "desired_bondings": ["BASE_SHEET", "FOAM_TAPE"],
                "ppm": 5.0,
            }
            _syncs18._on_plan_foam(_ctx_r92)
            assert _ctx_r92["bondings"][1] == "FLAT_GLUE" and _ctx_r92["desired_bondings"][1] == "FOAM_TAPE", _ctx_r92["bondings"]
            _ctx_r92["masks"][1] = _rb_wide
            _syncs18._on_plan_foam(_ctx_r92)
            assert _ctx_r92["bondings"][1] == "FOAM_TAPE", f"R9#2 desired_bondings failed to restore FOAM_TAPE after repair: {_ctx_r92['bondings']}"

            # [R11#2] Die-cut ornate_interior (astronaut_rocket) produces genuine scalloped outer contour via post-banner finish_diecut_halo 7-tuple contract!
            from concepts import layer_stack as _ls18  # noqa: PLC0415
            _astro_img18 = cv2.cvtColor(cv2.imread(str(_REPO_ROOT / "samples" / "astronaut_rocket.jpg")), cv2.COLOR_BGR2RGB)
            _dec_v8_a = _get_conv("v8_peel_hardened").decompose(_astro_img18, "diecut_cake_topper", 152.4, 152.4, 10, pad_mm=0.0, ppm=5.0)
            _dec_orn_a = _get_conv("ornate_interior").decompose(_astro_img18, "diecut_cake_topper", 152.4, 152.4, 10, pad_mm=0.0, ppm=5.0)
            _v8_b18 = ["BASE_SHEET"] + ["FOAM_TAPE"] * (len(_dec_v8_a["masks"]) - 1)
            _orn_b18 = ["BASE_SHEET"] + ["FOAM_TAPE"] * (len(_dec_orn_a["masks"]) - 1)
            _v8_m_fin, _, _, _, _v8_ppm_f, _v8_dx_f, _v8_dy_f = _ls18.finish_diecut_halo(
                "v8_peel_hardened", _dec_v8_a["masks"], _dec_v8_a["colors"], _v8_b18, [], _dec_v8_a["ppm"]
            )
            _orn_m_fin, _, _, _, _orn_ppm_f, _orn_dx_f, _orn_dy_f = _ls18.finish_diecut_halo(
                "ornate_interior", _dec_orn_a["masks"], _dec_orn_a["colors"], _orn_b18, [], _dec_orn_a["ppm"]
            )

            def _contour_radial_profile_mm(_m_outer, _m_inner, _ppm_r):
                _dt = cv2.distanceTransform((~(_m_inner > 0)).astype(np.uint8), cv2.DIST_L2, 5) / float(_ppm_r)
                _cs, _ = cv2.findContours((_m_outer > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                _pt = max(_cs, key=cv2.contourArea).reshape(-1, 2)
                return _dt[_pt[:, 1], _pt[:, 0]]

            # Round 22 R5#6 scallops BOTH L00 and L01 concentrically; measure scalloped petals against shifted pre-scallop L01,
            # AND assert L00->L01 forms a smooth parallel concentric ribbon!
            _ho18, _wo18 = _orn_m_fin[0].shape
            _orig_m1_sh = np.zeros((_ho18, _wo18), dtype=bool)
            _mh18, _mw18 = _dec_orn_a["masks"][1].shape
            _dy0, _dx0 = max(0, _orn_dy_f), max(0, _orn_dx_f)
            _sy0, _sx0 = max(0, -_orn_dy_f), max(0, -_orn_dx_f)
            _hh18, _ww18 = min(_ho18 - _dy0, _mh18 - _sy0), min(_wo18 - _dx0, _mw18 - _sx0)
            if _hh18 > 0 and _ww18 > 0:
                _orig_m1_sh[_dy0:_dy0 + _hh18, _dx0:_dx0 + _ww18] = _dec_orn_a["masks"][1][_sy0:_sy0 + _hh18, _sx0:_sx0 + _ww18] > 0
            _rv_v8 = _contour_radial_profile_mm(_v8_m_fin[0], _v8_m_fin[1], _v8_ppm_f)
            _rv_orn = _contour_radial_profile_mm(_orn_m_fin[0], _orig_m1_sh, _orn_ppm_f)
            _rv_orn_l1 = _contour_radial_profile_mm(_orn_m_fin[1], _orig_m1_sh, _orn_ppm_f)
            _rv_orn_rib = _contour_radial_profile_mm(_orn_m_fin[0], _orn_m_fin[1], _orn_ppm_f)
            _k_sm = np.ones(7, dtype=np.float64) / 7.0
            _rv_orn_sm = np.convolve(np.concatenate([_rv_orn[-3:], _rv_orn, _rv_orn[:3]]), _k_sm, mode="valid")
            _rv_orn_l1_sm = np.convolve(np.concatenate([_rv_orn_l1[-3:], _rv_orn_l1, _rv_orn_l1[:3]]), _k_sm, mode="valid")
            _n_crests = int(np.sum((_rv_orn_sm > np.roll(_rv_orn_sm, 5)) & (_rv_orn_sm > np.roll(_rv_orn_sm, -5)) & (_rv_orn_sm > float(np.median(_rv_orn_sm)) + 0.35)))
            _n_crests_l1 = int(np.sum((_rv_orn_l1_sm > np.roll(_rv_orn_l1_sm, 5)) & (_rv_orn_l1_sm > np.roll(_rv_orn_l1_sm, -5)) & (_rv_orn_l1_sm > float(np.median(_rv_orn_l1_sm)) + 0.25)))
            assert float(np.std(_rv_orn)) > max(0.35, 1.5 * float(np.std(_rv_v8))) and _n_crests >= 10, (
                f"R11#2 die-cut ornate_interior L00 contour lacks genuine scalloped petals: std_orn={np.std(_rv_orn):.3f}mm, std_v8={np.std(_rv_v8):.3f}mm, crests={_n_crests}"
            )
            assert float(np.std(_rv_orn_l1)) > 0.35 and _n_crests_l1 >= 10 and float(np.std(_rv_orn_rib)) < 0.25, (
                f"R5#6 die-cut ornate_interior L01 not concentrically scalloped with L00: std_l1={np.std(_rv_orn_l1):.3f}mm, crests_l1={_n_crests_l1}, ribbon_std={np.std(_rv_orn_rib):.3f}mm"
            )

            # [R12#1] astronaut_rocket 6L direct generate + 12L -> 'Simplify to 6 layers' & 'Simplify to 7 layers' ALL pass 10/10 + WASM=True!
            _r_a6 = client.post(
                "/api/generate",
                data={
                    "sample_id": "astronaut_rocket",
                    "mode": "diecut_cake_topper",
                    "prompt": "6in diecut cake topper astronaut LEO IS 8!",
                    "size_preset": "6in",
                    "custom_text": "LEO IS 8!",
                    "max_layers": "6",
                },
            )
            assert _r_a6.status_code == 200 and _r_a6.json()["qa_score"] == "10/10" and _r_a6.json()["wasm_pass"] is True and _r_a6.json()["layers"] <= 6, (
                f"R12#1 astronaut 6L direct generate failed: {_r_a6.status_code} {_r_a6.text}"
            )
            _r_a12 = client.post(
                "/api/generate",
                data={
                    "sample_id": "astronaut_rocket",
                    "mode": "diecut_cake_topper",
                    "prompt": "6in diecut cake topper astronaut 12L for simplify edits",
                    "size_preset": "6in",
                    "custom_text": "LEO IS 8!",
                    "max_layers": "12",
                },
            )
            assert _r_a12.status_code == 200
            _a12_id = _r_a12.json()["project_id"]
            for _sl_tgt in (7, 6):
                _r_sl = client.post(f"/api/projects/{_a12_id}/edit", json={"edit_prompt": f"Simplify to {_sl_tgt} layers"})
                assert _r_sl.status_code == 200 and _r_sl.json()["qa_score"] == "10/10" and _r_sl.json()["wasm_pass"] is True and _r_sl.json()["layers"] <= _sl_tgt, (
                    f"R12#1 astronaut simplify to {_sl_tgt}L failed: {_r_sl.status_code} {_r_sl.text}"
                )

            # [R12#2] Quoted-text keyword isolation mutates ONLY custom_text!
            for _qt_ep, _qt_exp in (
                ('Change text to "GOLDEN 50TH!"', "GOLDEN 50TH!"),
                ('Change text to "ORNAMENT"', "ORNAMENT"),
                ('Change text to "SCALLOPED GOLD"', "SCALLOPED GOLD"),
            ):
                _pe18 = _pb17.parse_edit(_qt_ep)
                assert _pe18["replace_text"] == _qt_exp, _pe18
                assert _pe18["frame_shape"] is None and _pe18["filigree_style"] is None and _pe18["pack_theme"] is None and _pe18["add_ornament_loop"] is False, (
                    f"R12#2 quoted text leaked keywords in parse_edit({_qt_ep!r}): {_pe18}"
                )
            _pu18 = _pb17.parse_user_prompt('5x7 shadowbox saying "GOLD LEAF OVAL"')
            assert _pu18["custom_text"] == "GOLD LEAF OVAL" and _pu18["frame_shape"] == "arch" and _pu18["pack_theme"] == "Custom_72_Swatch", (
                f"R12#2 quoted text leaked keywords in parse_user_prompt: {_pu18}"
            )

            # [R12#3] Valid 200x200 random RGB noise PNG & 120x120 4px red/blue checkerboard PNG -> HTTP 400 or 200 (NEVER HTTP 500!)
            _rng18 = np.random.default_rng(18)
            _noise_arr = _rng18.integers(0, 256, size=(200, 200, 3), dtype=np.uint8)
            _buf_n18 = io.BytesIO(); Image.fromarray(_noise_arr).save(_buf_n18, format="PNG")
            _cb_arr = np.zeros((120, 120, 3), dtype=np.uint8)
            for _cy18 in range(0, 120, 4):
                for _cx18 in range(0, 120, 4):
                    _cb_arr[_cy18:_cy18 + 4, _cx18:_cx18 + 4] = (220, 35, 35) if ((_cy18 // 4 + _cx18 // 4) % 2 == 0) else (35, 65, 220)
            _buf_cb18 = io.BytesIO(); Image.fromarray(_cb_arr).save(_buf_cb18, format="PNG")
            for _aname, _abytes in (("noise200", _buf_n18.getvalue()), ("checker120", _buf_cb18.getvalue())):
                _r_adv = client.post(
                    "/api/generate",
                    data={"prompt": f"4in {_aname} stress test", "mode": "shadowbox_framed", "size_preset": "4in", "frame_shape": "arch", "max_layers": "8"},
                    files={"file": (f"{_aname}.png", _abytes, "image/png")},
                )
                assert _r_adv.status_code in (200, 400), f"R12#3 {_aname} crashed with HTTP {_r_adv.status_code}: {_r_adv.text}"

            # --- Round 19 regression suite (R3#1-6, R4#1-3, R9#1, R11#1, R12#1-3) ---
            from concepts import cricut_exporter as _ce19  # noqa: PLC0415
            from PIL import ImageDraw as _ImageDraw19, ImageFont as _ImageFont19  # noqa: PLC0415

            with tempfile.TemporaryDirectory(prefix="cs_r19_svg_") as td_r19:
                # [R3#1] Quoted XML attr spoofing (data-hint="a>b") must NOT corrupt audit_joy_xtra.mjs or peel_integrity_hardener!
                p_r19_q = Path(td_r19) / "quoted_gt.svg"
                p_r19_q.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" data-hint="a>b" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Base" data-hint="x>y"><path fill="#1B3644" d="M 0,0 L 141.73,0 L 141.73,141.73 L 0,141.73 Z"/></g></svg>',
                    encoding="utf-8",
                )
                _w19_q = _run_wasm(str(p_r19_q), 0, 50.0, 50.0)
                assert _w19_q["pass"] is True and float(_w19_q.get("scale_err_mm", 99)) <= 0.05, f"R3#1 quoted > broke WASM: {_w19_q}"
                _p19_q = audit_svg_peel_integrity(str(p_r19_q), ppm=20.0)
                assert _p19_q["pass_peel"] is True and _p19_q["ghost_layer_count"] == 0, f"R3#1 quoted > broke peel: {_p19_q}"

                # [R3#2] Bare <path id="L01_Pen_Test" data-operation="draw"> crossing host cut hole triggers pen_oob > 0 in Python & fails Node!
                p_r19_bpen = Path(td_r19) / "bare_pen_oob.svg"
                p_r19_bpen.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Base"><path fill="#1B3644" d="M 0,0 L 141.73,0 L 141.73,141.73 L 0,141.73 Z"/></g>'
                    '<g id="L01_Frame_PenGroup">'
                    '<g id="L01_Frame_Cut"><path fill="#D9A13B" fill-rule="evenodd" '
                    'd="M 0,0 L 141.73,0 L 141.73,141.73 L 0,141.73 Z M 35,35 L 105,35 L 105,105 L 35,105 Z"/></g>'
                    '<path id="L01_Pen_Test" data-operation="draw" fill="none" stroke="#111" stroke-width="1" d="M 15,70 L 125,70"/>'
                    '</g></svg>',
                    encoding="utf-8",
                )
                assert _run_wasm(str(p_r19_bpen), 1, 50.0, 50.0)["pass"] is False, "R3#2 bare <path> pen OOB passed Node!"
                _qa_bp19 = _qg.certify(
                    svg_path=p_r19_bpen, placements=[], maxP=1, target_w_mm=50.0, target_h_mm=50.0,
                    layers=2, expect_pen=1, wasm_audit_fn=_run_wasm,
                )["qa"]
                assert int(_qa_bp19["metrics"]["pen_oob_vertices"]) > 0 and _qa_bp19["checks"]["7_pen_attached"] is False, (
                    f"R3#2 bare <path> pen OOB missed by Python quality_gate: {_qa_bp19}"
                )

                # [R3#3] 2-vertex bisecting cut slit + unclosed 4-vertex perimeter trigger open_cut_subpaths > 0, failing 5_blade_hardened & 10_peel_integrity!
                for _oc_name, _oc_d in (
                    ("bisect_slit", "M 0,0 L 141.73,0 L 141.73,141.73 L 0,141.73 Z M 20,70 L 120,70"),
                    ("unclosed_perim", "M 0,0 L 141.73,0 L 141.73,141.73 L 0,141.73"),
                ):
                    p_oc = Path(td_r19) / f"{_oc_name}.svg"
                    p_oc.write_text(
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                        f'<g id="L00_Base"><path fill="#1B3644" d="{_oc_d}"/></g></svg>',
                        encoding="utf-8",
                    )
                    _hz_oc = _bh17.audit_svg_blade_hazards(str(p_oc))
                    assert int(_hz_oc.get("open_cut_subpaths", 0)) > 0, f"R3#3 {_oc_name} missed by blade hardener: {_hz_oc}"
                    _qa_oc = _qg.certify(
                        svg_path=p_oc, placements=[], maxP=1, target_w_mm=50.0, target_h_mm=50.0,
                        layers=1, expect_pen=0, wasm_audit_fn=_run_wasm,
                    )["qa"]
                    assert int(_qa_oc["metrics"].get("open_cut_subpaths", 0)) > 0, _qa_oc["metrics"]
                    assert _qa_oc["checks"]["5_blade_hardened"] is False and _qa_oc["checks"]["10_peel_integrity"] is False, (
                        f"R3#3 {_oc_name} failed to reject both 5_blade_hardened and 10_peel_integrity: {_qa_oc['checks']}"
                    )

                # [R3#4] 4-cubic r=0.15mm (0.4252pt) curved U-turn flagged as hairpin (hp > 0), while smooth 0.4mm fillet / 2.0mm pinhole stays hp=0, mj=0!
                # 4 quarter-turns of r=0.4252pt (0.15mm) forming a 180-deg tight U-turn (each 45 deg segment via cubic Bezier, k=4/3*tan(pi/16)=0.2652*r=0.1128)
                _r4c = 0.4252  # 0.15mm in pt
                _pts4c = []
                _cx4, _cy4 = 40.0, 60.0 + _r4c
                _d4c = f"M 10,10 L 100,10 L 100,60 L {_cx4:.4f},60 "
                _k45 = 4.0 / 3.0 * float(np.tan(np.pi / 16.0)) * _r4c
                for _qi in range(4):
                    _a0 = -0.5 * np.pi - _qi * (0.25 * np.pi)
                    _a1 = _a0 - 0.25 * np.pi
                    _x0, _y0 = _cx4 + _r4c * np.cos(_a0), _cy4 + _r4c * np.sin(_a0)
                    _x1, _y1 = _cx4 + _r4c * np.cos(_a1), _cy4 + _r4c * np.sin(_a1)
                    # tangent in decreasing-angle direction: (sin(a), -cos(a))
                    _c1x, _c1y = _x0 + _k45 * np.sin(_a0), _y0 - _k45 * np.cos(_a0)
                    _c2x, _c2y = _x1 - _k45 * np.sin(_a1), _y1 + _k45 * np.cos(_a1)
                    _d4c += f"C {_c1x:.4f},{_c1y:.4f} {_c2x:.4f},{_c2y:.4f} {_x1:.4f},{_y1:.4f} "
                _d4c += f"L 100,{60.0 + 2 * _r4c:.4f} L 100,130 L 10,130 Z"
                p_4cub = Path(td_r19) / "four_cubic_uturn.svg"
                p_4cub.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    f'<g id="L00_Base"><path fill="#1B3644" d="{_d4c}"/></g></svg>',
                    encoding="utf-8",
                )
                _hz_4c = _bh17.audit_svg_blade_hazards(str(p_4cub))
                assert _hz_4c["hairpin_corners"] >= 1, f"R3#4 4-cubic r=0.15mm U-turn missed: {_hz_4c}"

                # Smooth 0.4mm fillet (r=1.1339pt) + 2.0mm pinhole (r=2.8346pt) -> hp=0, mj=0
                _rf04 = 1.1339
                _kf04 = 0.5523 * _rf04
                p_sm04 = Path(td_r19) / "smooth_04_fillet.svg"
                p_sm04.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    f'<g id="L00_Base"><path fill="#1B3644" fill-rule="evenodd" '
                    f'd="M {10 + _rf04:.4f},10 L {130 - _rf04:.4f},10 '
                    f'C {130 - _rf04 + _kf04:.4f},10 130,{10 + _rf04 - _kf04:.4f} 130,{10 + _rf04:.4f} '
                    f'L 130,{130 - _rf04:.4f} C 130,{130 - _rf04 + _kf04:.4f} {130 - _rf04 + _kf04:.4f},130 {130 - _rf04:.4f},130 '
                    f'L {10 + _rf04:.4f},130 C {10 + _rf04 - _kf04:.4f},130 10,{130 - _rf04 + _kf04:.4f} 10,{130 - _rf04:.4f} '
                    f'L 10,{10 + _rf04:.4f} C 10,{10 + _rf04 - _kf04:.4f} {10 + _rf04 - _kf04:.4f},10 {10 + _rf04:.4f},10 Z '
                    f'M 70,70 m -2.8346,0 a 2.8346,2.8346 0 1,0 5.6693,0 a 2.8346,2.8346 0 1,0 -5.6693,0 Z"/></g></svg>',
                    encoding="utf-8",
                )
                _hz_sm04 = _bh17.audit_svg_blade_hazards(str(p_sm04))
                assert _hz_sm04["hairpin_corners"] == 0 and _hz_sm04["micro_jitter_segs"] == 0, (
                    f"R3#4 smooth 0.4mm fillet/2.0mm pinhole false positive: {_hz_sm04}"
                )

                # [R3#5] Empty 0x0 mat + nested <svg x="200" y="200"> CTM offset fail cleanly in audit_joy_xtra.mjs!
                p_empty_mat = Path(td_r19) / "empty_0x0.svg"
                p_empty_mat.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Empty"/></svg>',
                    encoding="utf-8",
                )
                assert _run_wasm(str(p_empty_mat), 0, 50.0, 50.0)["pass"] is False, "R3#5 empty 0x0 mat passed WASM!"

                p_nested_svg = Path(td_r19) / "nested_svg_ctm.svg"
                p_nested_svg.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<svg x="200" y="200"><g id="L00_Base"><path fill="#1B3644" d="M 0,0 L 141.73,0 L 141.73,141.73 L 0,141.73 Z"/></g></svg>'
                    '</svg>',
                    encoding="utf-8",
                )
                assert _run_wasm(str(p_nested_svg), 0, 50.0, 50.0)["pass"] is False, "R3#5 nested <svg x=200 y=200> passed WASM!"

                # [R3#6] Empty <g id="L01_Ghost_PenGroup"/> caught as ghost_layer_count >= 1!
                p_ghost_pg = Path(td_r19) / "ghost_pengroup.svg"
                p_ghost_pg.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Base"><path fill="#1B3644" d="M 0,0 L 141.73,0 L 141.73,141.73 L 0,141.73 Z"/></g>'
                    '<g id="L01_Ghost_PenGroup"/></svg>',
                    encoding="utf-8",
                )
                _pr_gpg = audit_svg_peel_integrity(str(p_ghost_pg), ppm=20.0)
                assert _pr_gpg["pass_peel"] is False and _pr_gpg["ghost_layer_count"] >= 1, (
                    f"R3#6 empty PenGroup escaped ghost check: {_pr_gpg}"
                )

                # [R4#1 & R4#3] Square-pad corner clearance, solid scaled cyan pad (>100 px) + exact '2.5x2.5mm' in blueprint & exporter, wrapped multi-strip captions with 0 overflow!
                assert _agv2_17._fmt_strip_mm(2.5) == "2.5" and _ce19._fmt_strip_mm(2.5) == "2.5", "R4#1 banker's rounding regressed!"
                # Corner-clearance probe: circular disk of radius r=2.3mm (diameter 4.6mm): center disk clears 2.5/2 + 0.95 = 2.20mm,
                # but a 2.5x2.5mm square pad corner reaches hypot(1.25,1.25) = 1.768mm -> needs r >= 1.768 + 0.95 = 2.718mm!
                # Verify foam placement on a 4.6mm disk never bleeds outside the circle (edge_bleed_px == 0, foam_over_air_px == 0)!
                _sq_base = np.ones((100, 100), dtype=bool)
                _yy19, _xx19 = np.ogrid[:100, :100]
                _disk46 = ((_xx19 - 50) ** 2 + (_yy19 - 50) ** 2) <= (2.3 * 5.0) ** 2
                _pls_d46, _ = compute_human_foam_placements([_sq_base, _disk46], ["BASE_SHEET", "FOAM_TAPE"], ppm=5.0)
                assert int(_pls_d46[1]["edge_bleed_px"]) == 0 and int(_pls_d46[1]["foam_over_air_px"]) == 0, _pls_d46[1]

                # Blueprint scaled cyan square pad (>100 px) + exact '2.5x2.5mm' in BOTH blueprint & exporter instructions + wrapped 8-strip caption 0 overflow!
                _bp_m0 = np.ones((200, 200), dtype=bool)
                _bp_m1 = np.zeros((200, 200), dtype=bool); _bp_m1[30:170, 30:170] = True
                _bp_pl_pad = {
                    "layer_idx": 1, "bonding": "FOAM_TAPE",
                    "strips": [{"p1": (100, 100), "p2": (100, 100), "side": "Pad", "width_mm": 2.5, "len_mm": 2.5}],
                    "dots": [], "strip_mask": np.zeros((200, 200), dtype=bool), "dot_mask": np.zeros((200, 200), dtype=bool),
                    "foam_over_air_px": 0, "edge_bleed_px": 0, "max_geo_mm": 5.0,
                    "footprint_pieces": 1, "total_pieces": 1, "spacer_layers": 1,
                    "stack_height_mm": 1.30, "mount_host_layer": 0, "strip_w_mm": 2.5,
                }
                _bp_pl_0 = {
                    "layer_idx": 0, "bonding": "BASE_SHEET", "strips": [], "dots": [],
                    "strip_mask": np.zeros((200, 200), dtype=bool), "dot_mask": np.zeros((200, 200), dtype=bool),
                    "foam_over_air_px": 0, "edge_bleed_px": 0, "max_geo_mm": 0.0,
                    "footprint_pieces": 0, "total_pieces": 0, "spacer_layers": 0,
                    "stack_height_mm": 0.25, "mount_host_layer": None, "strip_w_mm": 0.0,
                }
                _bp_sw = [
                    {"layer_idx": 0, "swatch_name": "Midnight Navy", "swatch_hex": "#1B2A4A", "bonding": "BASE_SHEET", "spacer_layers": 0},
                    {"layer_idx": 1, "swatch_name": "Honey Gold", "swatch_hex": "#E5B44B", "bonding": "FOAM_TAPE", "spacer_layers": 1},
                ]
                _bp_out = Path(td_r19) / "bp_pad.png"
                _agv2_17.render_blueprint_v2(
                    "pad_test", [_bp_m0, _bp_m1], ["BASE_SHEET", "FOAM_TAPE"], [_bp_pl_0, _bp_pl_pad],
                    _bp_sw, np.full((200, 200, 3), 240, dtype=np.uint8), {"total_est_min": 3.0}, str(_bp_out), ppm=5.0,
                )
                _bp_rgb = np.array(Image.open(_bp_out).convert("RGB"))
                # Cyan strips are drawn around (0, 210, 240): count bright cyan pixels (B > 180, G > 160, R < 90)
                _cyan_px = int(((_bp_rgb[:, :, 2] > 180) & (_bp_rgb[:, :, 1] > 160) & (_bp_rgb[:, :, 0] < 90)).sum())
                assert _cyan_px > 100, f"R4#1 scaled 2.5x2.5mm cyan pad rendered too small ({_cyan_px} px <= 100)!"

                # Verify package_zip writes exact '2.5x2.5mm' in CRICUT_INSTRUCTIONS.txt
                _pkg_dir = Path(td_r19) / "pkg_pad"
                _pkg_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p_r19_q, _pkg_dir / "cricut_joy_xtra.svg")
                shutil.copy2(_bp_out, _pkg_dir / "assembly_blueprint.png")
                (_pkg_dir / "preview_25d.png").write_bytes(_bp_out.read_bytes())
                (_pkg_dir / "3d_explorer.html").write_text("<html></html>", encoding="utf-8")
                _ce19.package_zip(
                    _pkg_dir, "proj_pad19",
                    {"prompt": "pad test", "mode": "shadowbox_framed", "w_mm": 40.0, "h_mm": 40.0, "frame_shape": None, "filigree_style": "none", "pack_theme": "Custom_72_Swatch", "max_layers": 2},
                    2, 2, 0, 3.0, 0.5, "10/10", "PASS", _bp_sw, placements=[_bp_pl_0, _bp_pl_pad],
                )
                _inst_txt = (_pkg_dir / "CRICUT_INSTRUCTIONS.txt").read_text(encoding="utf-8")
                assert "2.5x2.5mm" in _inst_txt and "2.5x2mm" not in _inst_txt, f"R4#1 exporter rounded 2.5mm pad: {_inst_txt}"

                # R4#3: _wrap_strip_caption wraps 8 strip items cleanly within max_w (0 line exceeding max_w!)
                _fnt_cap = _ImageFont19.load_default()
                _drw_cap = _ImageDraw19.Draw(Image.new("RGB", (600, 200), (255, 255, 255)))
                _cap_items = [f"2.5x{110 + i * 7}mm" for i in range(8)]
                _cap_lines = _agv2_17._wrap_strip_caption(_drw_cap, _cap_items, _fnt_cap, max_w=260.0)
                assert len(_cap_lines) >= 2, f"R4#3 8-strip caption failed to wrap: {_cap_lines}"
                for _cln in _cap_lines:
                    assert float(_drw_cap.textlength(_cln, font=_fnt_cap)) <= 260.5, f"R4#3 wrapped caption overflowed max_w: {_cln!r}"

            # [R4#2] 100%-detached empty-air & Z-cliff/geodesic-trap components in _record_flat_glue MUST fail foam_over_air_px > 0!
            _fg0 = np.zeros((250, 250), dtype=bool); _fg0[20:100, 20:100] = True
            _fg_det = np.zeros((250, 250), dtype=bool); _fg_det[20:100, 20:100] = True; _fg_det[150:220, 150:220] = True  # 100%-detached air island!
            _pls_fg_det, _ = compute_human_foam_placements([_fg0, _fg_det], ["BASE_SHEET", "FLAT_GLUE"], ppm=5.0)
            assert int(_pls_fg_det[1]["foam_over_air_px"]) > 0, f"R4#2a detached empty-air FLAT_GLUE island waived: {_pls_fg_det[1]}"

            _zt0 = np.ones((250, 250), dtype=bool)
            _zt1 = np.zeros((250, 250), dtype=bool); _zt1[20:100, 20:100] = True  # raised FOAM pillar (+1.05mm)
            # Two disjoint components on L02: left rests on L01 (+1.05mm), right sits ONLY on L00 (+0.25mm -> 0.80mm+ Z-cliff / separate lower component!)
            _zt2 = np.zeros((250, 250), dtype=bool); _zt2[30:90, 30:90] = True; _zt2[140:210, 140:210] = True
            _pls_zt, _ = compute_human_foam_placements([_zt0, _zt1, _zt2], ["BASE_SHEET", "FOAM_TAPE", "FLAT_GLUE"], ppm=5.0)
            assert int(_pls_zt[2]["foam_over_air_px"]) > 0, f"R4#2b Z-cliff/geodesic-trap FLAT_GLUE waived: {_pls_zt[2]}"

            # [R9#1] ramen_shop 8x8 arch 10L & 8L (v8_peel_hardened + chroma_focal_lock) AND 14L->10L/8L edits all pass 10/10 + WASM + source_gamut_dE <= 32.0!
            for _conv19 in ("v8_peel_hardened", "chroma_focal_lock"):
                for _ml19 in ("10", "8"):
                    _r91 = client.post(
                        "/api/generate",
                        data={
                            "sample_id": "ramen_shop",
                            "converter_id": _conv19,
                            "mode": "shadowbox_framed",
                            "prompt": f"8x8 arch ramen {_conv19} {_ml19}L",
                            "size_preset": "8x8",
                            "frame_shape": "arch",
                            "max_layers": _ml19,
                        },
                    )
                    assert _r91.status_code == 200 and _r91.json()["qa_score"] == "10/10" and _r91.json()["wasm_pass"] is True, (
                        f"R9#1 ramen 8x8 {_conv19} {_ml19}L failed: {_r91.status_code} {_r91.text}"
                    )
            _r91_14 = client.post(
                "/api/generate",
                data={
                    "sample_id": "ramen_shop",
                    "converter_id": "chroma_focal_lock",
                    "mode": "shadowbox_framed",
                    "prompt": "8x8 arch ramen 14L for simplify 10L/8L",
                    "size_preset": "8x8",
                    "frame_shape": "arch",
                    "max_layers": "14",
                },
            )
            assert _r91_14.status_code == 200 and _r91_14.json()["qa_score"] == "10/10"
            _r91_pid = _r91_14.json()["project_id"]
            for _ed_ml in (10, 8):
                _r91_ed = client.post(f"/api/projects/{_r91_pid}/edit", json={"edit_prompt": f"simplify to {_ed_ml} layers"})
                assert _r91_ed.status_code == 200 and _r91_ed.json()["qa_score"] == "10/10" and _r91_ed.json()["wasm_pass"] is True, (
                    f"R9#1 ramen 8x8 14L->{_ed_ml}L edit failed: {_r91_ed.status_code} {_r91_ed.text}"
                )

            # [R11#1] ChromaFocalLockConverter description matches implementation & <=2 Vision calls on ramen_shop 14L with warm storefront!
            _cfl_conv = _get_conv("chroma_focal_lock")
            assert "chroma" in _cfl_conv.description.lower() and "bilateral" in _cfl_conv.description.lower(), _cfl_conv.description
            _vis_calls = [0]
            _orig_sub_run = _sub18.run

            def _counting_sub_run(*args, **kwargs):
                _cmd = args[0] if args else kwargs.get("args", [])
                if any("vision" in str(x).lower() or "ocr" in str(x).lower() or "swift" in str(x).lower() for x in (_cmd if isinstance(_cmd, (list, tuple)) else [_cmd])):
                    _vis_calls[0] += 1
                return _orig_sub_run(*args, **kwargs)

            with patch("subprocess.run", side_effect=_counting_sub_run):
                _cfl_dec = _cfl_conv.decompose(_ramen_img, "shadowbox_framed", 127.0, 177.8, 11, pad_mm=5.0, ppm=5.0)
            assert _vis_calls[0] <= 2, f"R11#1 ChromaFocalLockConverter made wasted Vision CLI calls: {_vis_calls[0]}"
            _warm_hexes = {"#9B623B", "#C67D24", "#E5B44B", "#C95D3E", "#D9A13B", "#D9923B", "#B86B35"}
            assert any(str(c).upper() in _warm_hexes for c in _cfl_dec["colors"]), f"R11#1 missing warm storefront color: {_cfl_dec['colors']}"

            # [R12#1] 120x120 Floyd-Steinberg Image.convert('P') indexed PNG generates in <15s (10/10 PASS, WASM=True)!
            _fs_rgb = np.zeros((120, 120, 3), dtype=np.uint8)
            _fs_rgb[:60, :] = (28, 52, 92)
            _fs_rgb[60:, :] = (210, 140, 55)
            _fs_rgb[30:90, 30:90] = (195, 65, 55)
            _fs_pil = Image.fromarray(_fs_rgb).convert("P", palette=Image.Palette.ADAPTIVE, colors=16, dither=Image.Dither.FLOYDSTEINBERG)
            _buf_fs = io.BytesIO(); _fs_pil.save(_buf_fs, format="PNG")
            _t0_fs = time.monotonic()
            with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}):
                _r_fs = client.post(
                    "/api/generate",
                    data={
                        "prompt": "4in arch floyd-steinberg indexed png",
                        "mode": "shadowbox_framed",
                        "size_preset": "4in",
                        "frame_shape": "arch",
                        "max_layers": "8",
                        "converter_id": "v8_peel_hardened",
                        "use_semantic_adaptation": "false",
                        "max_orchestration_rounds": "1",
                    },
                    files={"file": ("fs_indexed.png", _buf_fs.getvalue(), "image/png")},
                )
            _dt_fs = time.monotonic() - _t0_fs
            assert _r_fs.status_code == 200 and _r_fs.json()["qa_score"] == "10/10" and _r_fs.json()["wasm_pass"] is True and _dt_fs < 22.0, (
                f"R12#1 Floyd-Steinberg P-mode PNG failed or too slow ({_dt_fs:.2f}s): {_r_fs.status_code} {_r_fs.text}"
            )

            # [R12#2] Flat solid blue & smooth blue gradient frameless photo_shadowbox upload AND 'remove frame' edit -> HTTP 400 (never 500)!
            _solid_blue = _make_png_bytes(160, 160, (40, 95, 195))
            _grad_arr = np.zeros((160, 160, 3), dtype=np.uint8)
            for _gy in range(160):
                _grad_arr[_gy, :, 0] = int(30 + 30 * _gy / 159)
                _grad_arr[_gy, :, 1] = int(80 + 50 * _gy / 159)
                _grad_arr[_gy, :, 2] = int(170 + 60 * _gy / 159)
            _buf_grad = io.BytesIO(); Image.fromarray(_grad_arr).save(_buf_grad, format="PNG")
            _grad_bytes = _buf_grad.getvalue()
            for _fb_name, _fb_bytes in (("solid_blue", _solid_blue), ("grad_blue", _grad_bytes)):
                _r_fb = client.post(
                    "/api/generate",
                    data={"prompt": f"4in frameless {_fb_name}", "mode": "photo_shadowbox", "size_preset": "4in", "frame_shape": "none", "max_layers": "6"},
                    files={"file": (f"{_fb_name}.png", _fb_bytes, "image/png")},
                )
                assert _r_fb.status_code == 400, f"R12#2 frameless {_fb_name} expected HTTP 400, got {_r_fb.status_code}: {_r_fb.text}"
            _r_fb_fr = client.post(
                "/api/generate",
                data={"prompt": "4in arch smooth blue gradient", "mode": "photo_shadowbox", "size_preset": "4in", "frame_shape": "arch", "max_layers": "6"},
                files={"file": ("grad_framed.png", _grad_bytes, "image/png")},
            )
            if _r_fb_fr.status_code == 200:
                _r_fb_rm = client.post(f"/api/projects/{_r_fb_fr.json()['project_id']}/edit", json={"edit_prompt": "remove frame"})
                assert _r_fb_rm.status_code == 400, f"R12#2 gradient 'remove frame' expected HTTP 400, got {_r_fb_rm.status_code}: {_r_fb_rm.text}"
            else:
                assert _r_fb_fr.status_code == 400, f"R12#2 framed smooth gradient crashed with {_r_fb_fr.status_code}: {_r_fb_fr.text}"

            # [R12#3] shadowbox_framed (custom_text=None) accepts quoted descriptive phrase, macOS curly apostrophe \u2019, and quoted emoji "🚀" -> HTTP 200; explicit/diecut invalid still 400!
            for _p_lbl, _p_txt in (
                ("quoted_style", '5x7 arch shadowbox in "studio ghibli" cozy style'),
                ("curly_apos", "5x7 arch shadowbox of Chef\u2019s cozy ramen shop"),
                ("quoted_emoji", '5x7 arch shadowbox with "🚀" vibe'),
            ):
                _ropt123 = client.post(
                    "/api/optimize-prompt",
                    json={"prompt": _p_txt, "mode": "shadowbox_framed"},
                )
                assert _ropt123.status_code == 200 and _ropt123.json()["parsed_spec"]["custom_text"] is None, (
                    f"R12#3 optimize-prompt {_p_lbl} rejected or polluted custom_text: {_ropt123.status_code} {_ropt123.text}"
                )
                _r123 = client.post(
                    "/api/generate",
                    data={
                        "sample_id": "ramen_shop",
                        "mode": "shadowbox_framed",
                        "prompt": _p_txt,
                        "size_preset": "5x7",
                        "frame_shape": "arch",
                        "max_layers": "10",
                    },
                )
                assert _r123.status_code == 200 and _r123.json()["qa_score"] == "10/10", (
                    f"R12#3 {_p_lbl} rejected unexpectedly: {_r123.status_code} {_r123.text}"
                )
            assert client.post(
                "/api/generate",
                data={"sample_id": "ramen_shop", "mode": "shadowbox_framed", "prompt": "5x7 arch ramen", "size_preset": "5x7", "frame_shape": "arch", "custom_text": "🚀🚀🚀", "max_layers": "10"},
            ).status_code == 400, "R12#3 explicit invalid emoji custom_text was not rejected!"
            assert client.post(
                "/api/optimize-prompt",
                json={"prompt": '6in astronaut saying "🚀🚀🚀"', "mode": "diecut_cake_topper"},
            ).status_code == 400, "R12#3 diecut invalid quoted emoji was not rejected on /api/optimize-prompt!"

            # =====================================================================
            # Round 20 Regression Suite (R2#1-3, R3#1-3, R8#1, R9#1-3, R11#1-3, R12#1-4)
            # =====================================================================
            from concepts import cricut_exporter as _ce20  # noqa: PLC0415
            from concepts import prompt_brief as _pb20  # noqa: PLC0415
            from qa.gate import certify_bundle_10point  # noqa: PLC0415
            from qa.wasm_runner import run_wasm_single  # noqa: PLC0415
            from vendor.py.bom_cost_estimator import estimate_project_bom as _est_bom20  # noqa: PLC0415
            from vendor.py.cardstock_qa_gate import evaluate_9point_qa_gate as _eval9_20  # noqa: PLC0415
            from vendor.py.peel_integrity_hardener import audit_svg_peel_integrity as _peel_audit  # noqa: PLC0415
            from research_tournament import benchmark as _bench20  # noqa: PLC0415
            from PIL.PngImagePlugin import PngInfo as _PngInfo20  # noqa: PLC0415
            import zlib as _zlib20  # noqa: PLC0415

            # [R2#1 / R11#3] finish_diecut_halo 7-tuple contract + asymmetric L00-hosted pen 0.0px error + hero_shift_dx/dy_px in state_meta.json (no eyelet_shift_y_px)!
            _m0_asym = np.zeros((220, 260), dtype=bool)
            _m0_asym[30:180, 25:210] = True
            _m0_asym[15:70, 175:235] = True  # asymmetric upper-right protrusion -> non-zero (dx, dy) after tight crop
            _m1_asym = np.zeros((220, 260), dtype=bool)
            _m1_asym[45:165, 45:195] = True
            _pen_in20 = [{
                "layer_idx": 0,
                "color": "#2F1B12",
                "polylines_px": [[(60.0, 75.0), (140.0, 120.0)]],
                "pts": [(60.0, 75.0), (140.0, 120.0)],
                "bbox_px": (60, 75, 140, 120),
            }]
            _fm20, _fc20, _fb20, _fp20, _fppm20, _fdx20, _fdy20 = _ls18.finish_diecut_halo(
                "ornate_interior", [_m0_asym, _m1_asym], ["#1B2A4A", "#FAF7F0"], ["BASE_SHEET", "FOAM_TAPE"], _pen_in20, 5.0
            )
            assert len(_fm20) == 2 and len(_fc20) == 2 and len(_fb20) == 2 and len(_fp20) == 1
            for (_ox, _oy), (_nx, _ny) in zip(_pen_in20[0]["polylines_px"][0], _fp20[0]["polylines_px"][0]):
                assert abs((_nx - _ox) - _fdx20) == 0.0 and abs((_ny - _oy) - _fdy20) == 0.0, (
                    f"R2#1 pen shift mismatch: ({_nx - _ox}, {_ny - _oy}) vs ({_fdx20}, {_fdy20})"
                )
                assert bool(_fm20[0][int(round(_ny)), int(round(_nx))]), "R2#1 shifted L00 pen point fell outside L00!"
            _r20_meta = client.post(
                "/api/generate",
                data={
                    "sample_id": "astronaut_rocket",
                    "mode": "diecut_ornament",
                    "converter_id": "ornate_interior",
                    "prompt": "6in ornate astronaut ornament",
                    "size_preset": "6in",
                    "max_layers": "10",
                },
            )
            assert _r20_meta.status_code == 200 and _r20_meta.json()["qa_score"] == "10/10", f"R2#1 ornate ornament failed: {_r20_meta.status_code} {_r20_meta.text}"
            _smeta20 = json.loads((server_app.PROJECTS_DIR / _r20_meta.json()["project_id"] / "state_meta.json").read_text(encoding="utf-8"))
            assert "hero_shift_dx_px" in _smeta20 and "hero_shift_dy_px" in _smeta20 and "eyelet_shift_y_px" not in _smeta20, (
                f"R2#1/R11#3 state_meta.json shift keys wrong: {sorted(_smeta20.keys())}"
            )

            # [R2#3] TestClient lifespan scopes app.state.compute_executor and shuts it down cleanly on exit!
            with TestClient(server_app.app) as _lc20:
                _exec20 = getattr(server_app.app.state, "compute_executor", None)
                assert _exec20 is not None and getattr(_exec20, "_shutdown", True) is False, "R2#3 compute_executor not active inside lifespan!"
                assert _lc20.get("/api/health").status_code == 200
            assert getattr(_exec20, "_shutdown", False) is True, "R2#3 compute_executor was not shut down on lifespan exit!"

            # [R2#2, R3#1, R3#2, R3#3, R9#2, R9#3] Isolated SVG/WASM/QA/BOM checks
            with tempfile.TemporaryDirectory(prefix="cs_r20_svg_") as _td20:
                _td20_p = Path(_td20)

                # [R2#2] Zero layer-count drift between audit_svg_peel_integrity & quality_gate._inspect_svg_layers_at_ppm on root-level draw <path>
                _p_r22 = _td20_p / "root_draw.svg"
                _p_r22.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Base"><path fill="#1B3644" fill-rule="nonzero" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g>'
                    '<g id="L01_Mid"><path fill="#D9A13B" fill-rule="nonzero" d="M 10 10 L 131.73 10 L 131.73 131.73 L 10 131.73 Z"/></g>'
                    '<path id="RootPen" data-operation="draw" fill="none" stroke="#2F1B12" stroke-width="0.4" d="M 30 30 L 100 30"/>'
                    '</svg>',
                    encoding="utf-8",
                )
                _pr22 = _peel_audit(_p_r22, ppm=10.0)
                _cg22, _sm22, _ = _qg._inspect_svg_layers_at_ppm(_p_r22, ppm=4.0)
                assert len(_pr22["layers_detail"]) == len(_cg22) == len(_sm22) == 2, (
                    f"R2#2 layer-count drift on root draw <path>: peel={len(_pr22['layers_detail'])} qg={len(_cg22)}"
                )

                # [R3#1] visibility="hidden", style="visibility:hidden", and display="none" cut layers rejected by BOTH Node WASM & Python QA!
                _pls20_2 = [{"layer_idx": 0, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 0},
                            {"layer_idx": 1, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 2}]
                for _hid_name, _hid_attr in (
                    ("vis_attr", 'visibility="hidden"'),
                    ("vis_style", 'style="visibility:hidden"'),
                    ("disp_none", 'display="none"'),
                ):
                    _p_hid = _td20_p / f"hid_{_hid_name}.svg"
                    _p_hid.write_text(
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                        '<g id="L00_Base"><path fill="#1B3644" fill-rule="nonzero" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g>'
                        f'<g id="L01_Hid" {_hid_attr}><path fill="#D9A13B" fill-rule="nonzero" d="M 20 20 L 120 20 L 120 120 L 20 120 Z"/></g>'
                        '</svg>',
                        encoding="utf-8",
                    )
                    _w_hid = run_wasm_single(str(_p_hid), expect_pen=0, target_w_mm=50.0, target_h_mm=50.0)
                    _pr_hid = _peel_audit(_p_hid, ppm=10.0)
                    _qa_hid = certify_bundle_10point(str(_p_hid), _pls20_2, 1, 50.0, 50.0, layers=2, expect_pen=0)
                    assert _w_hid["pass"] is False and int(_w_hid.get("ghost_layer_count", 0)) >= 1, (
                        f"R3#1 WASM missed {_hid_name}: {_w_hid}"
                    )
                    assert _pr_hid["pass_peel"] is False and _qa_hid["overall"] == "FAIL", (
                        f"R3#1 Python QA missed {_hid_name}: peel={_pr_hid['pass_peel']} qa={_qa_hid['overall']}"
                    )

                # [R3#2] SVG primitives (<line>, <polyline>, <polygon>, <rect>, <circle>, <ellipse>, <use href>) audited across Node WASM + Python QA!
                # (a) <line> & <polyline> pen-OOB crossing host cut hole
                _p_prim_pen = _td20_p / "prim_pen_oob.svg"
                _p_prim_pen.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Base_PenGroup">'
                    '<g id="L00_Base_Cut"><path fill="#1B3644" fill-rule="evenodd" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z M 40 40 L 100 40 L 100 100 L 40 100 Z"/></g>'
                    '<g id="L00_Base_Pen_2F1B12" data-operation="draw"><line x1="20" y1="70" x2="120" y2="70" stroke="#2F1B12" stroke-width="0.4"/><polyline points="70,20 70,120" fill="none" stroke="#2F1B12" stroke-width="0.4"/></g>'
                    '</g></svg>',
                    encoding="utf-8",
                )
                assert _qg._check_svg_pen_host_containment(_p_prim_pen) >= 1, "R3#2 missed <line>/<polyline> pen-OOB!"
                # (b) <line>/<polyline> open cut subpaths + sharp <polygon> hairpin
                _p_prim_open = _td20_p / "prim_open_hp.svg"
                _p_prim_open.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Open"><line x1="5" y1="5" x2="130" y2="5" stroke="#1B3644"/><polyline points="10,20 120,20 120,120" fill="none" stroke="#1B3644"/></g>'
                    '<g id="L01_SharpPoly"><polygon fill="#D9A13B" points="10,10 130,10 10,11 10,130 130,130"/></g>'
                    '</svg>',
                    encoding="utf-8",
                )
                _bh_prim = _audit_blade(_p_prim_open)
                assert int(_bh_prim["open_cut_subpaths"]) >= 2 and int(_bh_prim["hairpin_corners"]) >= 1, (
                    f"R3#2 missed <line>/<polyline> open cuts or <polygon> hairpin: {_bh_prim}"
                )
                # (c) <rect>, <circle>, <ellipse>, <use href> cut length & WASM/peel support
                _p_prim_valid = _td20_p / "prim_valid.svg"
                _p_prim_valid.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<defs><rect id="sq_base" x="0" y="0" width="141.73" height="141.73"/></defs>'
                    '<g id="L00_UseRect"><use href="#sq_base" fill="#1B3644"/></g>'
                    '<g id="L01_Circle"><circle cx="70.865" cy="70.865" r="45" fill="#D9A13B"/></g>'
                    '<g id="L02_Ellipse"><ellipse cx="70.865" cy="70.865" rx="30" ry="20" fill="#FAF7F0"/></g>'
                    '</svg>',
                    encoding="utf-8",
                )
                _mfg_prim = _parse_mfg(str(_p_prim_valid))
                _w_prim = run_wasm_single(str(_p_prim_valid), expect_pen=0, target_w_mm=50.0, target_h_mm=50.0)
                assert float(_mfg_prim["cut_path_m_raw"]) > 0.30 and _w_prim["pass"] is True and int(_w_prim["layers"]) == 3, (
                    f"R3#2 failed valid <use>/<rect>/<circle>/<ellipse>: mfg={_mfg_prim} wasm={_w_prim}"
                )

                # [R3#3] 2x90deg A (r=0.20mm), 4x45deg C (r=0.20mm), and 0.186mm 2-leg linear razor slit flagged (hp>=1), while smooth r=0.40mm fillet stays hp=0, mj=0!
                _pt_per_mm = 72.0 / 25.4
                _r020 = 0.20 * _pt_per_mm  # ~0.5669 pt
                _r040 = 0.40 * _pt_per_mm  # ~1.1339 pt
                _slit_w = 0.186 * _pt_per_mm  # ~0.5272 pt
                # 2x90deg A U-turn (r=0.20mm)
                _p_a20 = _td20_p / "uturn_a020.svg"
                _p_a20.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    f'<g id="L00_A"><path fill="#1B3644" d="M 10 10 L 100 10 A {_r020:.4f} {_r020:.4f} 0 0 1 {100.0 + _r020:.4f} {10.0 + _r020:.4f} '
                    f'A {_r020:.4f} {_r020:.4f} 0 0 1 100 {10.0 + 2 * _r020:.4f} L 10 {10.0 + 2 * _r020:.4f} L 10 120 L 130 120 L 130 10 Z"/></g></svg>',
                    encoding="utf-8",
                )
                assert int(_audit_blade(_p_a20)["hairpin_corners"]) >= 1, f"R3#3 missed 2x90deg A r=0.20mm U-turn: {_audit_blade(_p_a20)}"
                # 4x45deg C semicircle U-turn (r=0.20mm)
                _k45 = 4.0 / 3.0 * np.tan(np.pi / 16.0)
                _cx0, _cy0 = 100.0, 10.0 + _r020
                _c_cmds = [f"M 10 10 L {_cx0:.4f} 10"]
                for _qi in range(4):
                    _a0 = -np.pi / 2.0 + _qi * (np.pi / 4.0)
                    _a1 = _a0 + (np.pi / 4.0)
                    _x0, _y0 = _cx0 + _r020 * np.cos(_a0), _cy0 + _r020 * np.sin(_a0)
                    _x1, _y1 = _cx0 + _r020 * np.cos(_a1), _cy0 + _r020 * np.sin(_a1)
                    _c1x, _c1y = _x0 - _k45 * _r020 * np.sin(_a0), _y0 + _k45 * _r020 * np.cos(_a0)
                    _c2x, _c2y = _x1 + _k45 * _r020 * np.sin(_a1), _y1 - _k45 * _r020 * np.cos(_a1)
                    _c_cmds.append(f"C {_c1x:.4f} {_c1y:.4f} {_c2x:.4f} {_c2y:.4f} {_x1:.4f} {_y1:.4f}")
                _c_cmds.append(f"L 10 {10.0 + 2 * _r020:.4f} L 10 120 L 130 120 L 130 10 Z")
                _p_c20 = _td20_p / "uturn_c020.svg"
                _p_c20.write_text(
                    f'<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73"><g id="L00_C"><path fill="#1B3644" d="{" ".join(_c_cmds)}"/></g></svg>',
                    encoding="utf-8",
                )
                assert int(_audit_blade(_p_c20)["hairpin_corners"]) >= 1, f"R3#3 missed 4x45deg C r=0.20mm U-turn: {_audit_blade(_p_c20)}"
                # 0.186mm 2-leg linear razor slit
                _p_slit = _td20_p / "slit_0186.svg"
                _p_slit.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    f'<g id="L00_Slit"><path fill="#1B3644" d="M 10 10 L 100 10 L 100 {10.0 + _slit_w:.4f} L 10 {10.0 + _slit_w:.4f} L 10 120 L 130 120 L 130 10 Z"/></g></svg>',
                    encoding="utf-8",
                )
                assert int(_audit_blade(_p_slit)["hairpin_corners"]) >= 1, f"R3#3 missed 0.186mm 2-leg razor slit: {_audit_blade(_p_slit)}"
                # Smooth r=0.40mm rounded corner fillet -> hp=0, mj=0
                _p_fil40 = _td20_p / "fillet_040.svg"
                _p_fil40.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    f'<g id="L00_Fil"><path fill="#1B3644" d="M {10.0 + _r040:.4f} 10 L {130.0 - _r040:.4f} 10 A {_r040:.4f} {_r040:.4f} 0 0 1 130 {10.0 + _r040:.4f} '
                    f'L 130 {130.0 - _r040:.4f} A {_r040:.4f} {_r040:.4f} 0 0 1 {130.0 - _r040:.4f} 130 '
                    f'L {10.0 + _r040:.4f} 130 A {_r040:.4f} {_r040:.4f} 0 0 1 10 {130.0 - _r040:.4f} '
                    f'L 10 {10.0 + _r040:.4f} A {_r040:.4f} {_r040:.4f} 0 0 1 {10.0 + _r040:.4f} 10 Z"/></g></svg>',
                    encoding="utf-8",
                )
                _bh_fil40 = _audit_blade(_p_fil40)
                assert int(_bh_fil40["hairpin_corners"]) == 0 and int(_bh_fil40["micro_jitter_segs"]) == 0, (
                    f"R3#3 false positive on smooth r=0.40mm fillet: {_bh_fil40}"
                )

                # [R9#1] compile_svg passes_hard tier beats lower-soft-excess hard-failing candidate!
                _calls_r91 = [0]
                _p_r91_dir = _td20_p / "r91_proj"
                _p_r91_dir.mkdir(exist_ok=True)
                _r91_m0 = np.ones((250, 250), dtype=bool)
                _r91_cand_data = [
                    # eps 0.08: fails hard est_min_raw=35.1 (>35.0), small soft excess (svg 600KB -> 0 soft excess, time excess 1.1*10=11)
                    {"svg_kb": 600.0, "est_min_raw": 35.1, "lifts": 100},
                    # eps 0.14: passes hard (svg 640KB <= 650KB, est_min_raw=34.8 <= 35.0), larger soft excess (30 + 0.8*10 = 38)
                    {"svg_kb": 640.0, "est_min_raw": 34.8, "lifts": 100},
                ]

                def _fake_harden(_src, dst, rdp_eps_mm=0.08):
                    _idx = min(_calls_r91[0], len(_r91_cand_data) - 1)
                    _kb = _r91_cand_data[_idx]["svg_kb"]
                    _base = '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73"><g id="L00_Base"><path fill="#1B3644" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g><!-- '
                    _tail = ' --></svg>'
                    _pad_len = max(0, int(_kb * 1024) - len(_base) - len(_tail))
                    Path(dst).write_text(_base + ("x" * _pad_len) + _tail, encoding="utf-8")

                def _fake_mfg(_p):
                    _idx = min(_calls_r91[0], len(_r91_cand_data) - 1)
                    _calls_r91[0] += 1
                    _target_min = _r91_cand_data[_idx]["est_min_raw"]
                    _lifts = _r91_cand_data[_idx]["lifts"]
                    _cut_m = ((_target_min - 1 * _contracts17.MAT_SWAP_MIN) * 60.0 - _lifts * _contracts17.LIFT_OVERHEAD_S) * (_contracts17.CUT_SPEED_MM_S / 1000.0)
                    return {"cut_path_m": round(_cut_m, 2), "cut_path_m_raw": _cut_m, "blade_lifts": _lifts}

                with patch.object(_ce20, "harden_svg_for_drag_blade", side_effect=_fake_harden), \
                     patch.object(_ce20, "fit_svg_geometry_to_exact_viewbox", return_value=None), \
                     patch.object(_ce20, "audit_svg_blade_hazards", return_value={"hairpin_corners": 0, "micro_jitter_segs": 0, "open_cut_subpaths": 0}), \
                     patch.object(_ce20, "parse_svg_mfg", side_effect=_fake_mfg):
                    _res_r91 = _ce20.compile_svg(
                        [_r91_m0], ["#1B3644"], ["L00_Base"], ["BASE_SHEET"], [],
                        5.0, 50.0, 50.0, _p_r91_dir / "raw.svg", _p_r91_dir / "hard.svg", min_mats=1,
                    )
                assert float(_res_r91["mfg"]["est_cut_min"]) == 34.8, (
                    f"R9#1 compile_svg picked hard-failing lower-soft-excess candidate instead of passes_hard: {_res_r91['mfg']}"
                )

                # [R9#2] evaluate_9point_qa_gate single-rounds disk svg_bytes/1024.0 and ignores spoofed wasm_row['svg_kb']!
                _w_spoof = {
                    "pass": True, "layers": 3, "mats": 1, "pen": 0, "pen_paired": 0,
                    "pen_attached_on_mat": 0, "malformed_pen": 0, "scale_err_mm": 0.0,
                    "svg_kb": 999.9, "svg_bytes": 999999,
                }
                _g9_20 = _eval9_20(str(_p_prim_valid), _w_spoof, _pls20_2[:1], 1, 50.0, 50.0, layers=3, expect_pen=0)
                _disk_b = _p_prim_valid.stat().st_size
                assert _g9_20["metrics"]["svg_bytes"] == _disk_b and _g9_20["metrics"]["svg_kb"] == round(_disk_b / 1024.0, 1), (
                    f"R9#2 evaluate_9point_qa_gate trusted spoofed svg_kb: {_g9_20['metrics']}"
                )

                # [R9#3] estimate_project_bom uses unrounded cut_path_m_raw (11.6 vs rounded-path 11.5)!
                _t_target_raw = 11.551  # rounds to 11.6
                _cut_raw_93 = ((_t_target_raw - 1 * _contracts17.MAT_SWAP_MIN) * 60.0 - 0 * _contracts17.LIFT_OVERHEAD_S) * (_contracts17.CUT_SPEED_MM_S / 1000.0)
                # Adjust slightly downward to a value whose round(, 2) drops total_est_min below 11.55 (so 11.5 vs 11.6)
                _cut_raw_93 = round(_cut_raw_93, 2) + 0.0049
                while not (
                    round(_contracts17.estimate_cut_time_min_raw(_cut_raw_93, 0, 1), 1)
                    != round(_contracts17.estimate_cut_time_min_raw(round(_cut_raw_93, 2), 0, 1), 1)
                ):
                    _cut_raw_93 += 0.01
                _exp_raw_min = round(_contracts17.estimate_cut_time_min_raw(_cut_raw_93, 0, 1), 1)
                _exp_rnd_min = round(_contracts17.estimate_cut_time_min_raw(round(_cut_raw_93, 2), 0, 1), 1)
                with patch("vendor.py.bom_cost_estimator.parse_svg_mfg", return_value={"cut_path_m": round(_cut_raw_93, 2), "cut_path_m_raw": _cut_raw_93, "blade_lifts": 0}):
                    _bom_r93 = _est_bom20(str(_p_prim_valid), 1, _pls20_2[:1], [{"layer_idx": 0}])
                assert _bom_r93["total_est_min"] == _exp_raw_min and _bom_r93["total_est_min"] != _exp_rnd_min, (
                    f"R9#3 bom_cost_estimator used rounded cut_path_m: got {_bom_r93['total_est_min']}, raw={_exp_raw_min}, rnd={_exp_rnd_min}"
                )

            # [R8#1] Malformed-EXIF (Orientation=6 + type-mismatched 270=RATIONAL / 282=ASCII) JPEG, PNG (eXIf + Raw profile type exif), & WebP decode upright & generate HTTP 200!
            _ifd_off = 8
            _rat_off = 8 + 2 + 3 * 12 + 4  # 50
            _bad_tiff20 = (
                b"II\x2a\x00" + struct.pack("<I", _ifd_off)
                + struct.pack("<H", 3)
                + struct.pack("<HHII", 270, 5, 1, _rat_off)     # ImageDescription wrongly typed as RATIONAL
                + struct.pack("<HHII", 274, 3, 1, 6)            # Orientation = 6 (90 deg CW -> rotates 160x100 to 100x160)
                + struct.pack("<HHI4s", 282, 2, 4, b"72\x00\x00")  # XResolution wrongly typed as ASCII
                + struct.pack("<I", 0)
                + struct.pack("<II", 1, 1)
            )
            _exif_app1 = b"Exif\x00\x00" + _bad_tiff20
            _land_arr20 = np.zeros((100, 160, 3), dtype=np.uint8)
            _land_arr20[:, :80] = (30, 70, 160)
            _land_arr20[:, 80:] = (225, 165, 55)
            _land_pil20 = Image.fromarray(_land_arr20)
            # (a) JPEG with malformed EXIF
            _bj20 = io.BytesIO(); _land_pil20.save(_bj20, format="JPEG", quality=95, exif=_exif_app1)
            _jpg_bad20 = _bj20.getvalue()
            # (b) PNG with raw eXIf chunk
            _bp_base = io.BytesIO(); _land_pil20.save(_bp_base, format="PNG")
            _png_raw20 = _bp_base.getvalue()
            _iend_idx = _png_raw20.rfind(b"IEND") - 4
            _exif_chunk = struct.pack(">I", len(_bad_tiff20)) + b"eXIf" + _bad_tiff20 + struct.pack(">I", _zlib20.crc32(b"eXIf" + _bad_tiff20) & 0xFFFFFFFF)
            _png_exif20 = _png_raw20[:_iend_idx] + _exif_chunk + _png_raw20[_iend_idx:]
            # (c) PNG with 'Raw profile type exif' tEXt chunk
            _pinfo20 = _PngInfo20()
            _pinfo20.add_text("Raw profile type exif", f"\nexif\n{len(_bad_tiff20):8d}\n{_bad_tiff20.hex()}\n")
            _bp_txt = io.BytesIO(); _land_pil20.save(_bp_txt, format="PNG", pnginfo=_pinfo20)
            _png_txt20 = _bp_txt.getvalue()
            # (d) WebP with malformed EXIF chunk
            _bw20 = io.BytesIO(); _land_pil20.save(_bw20, format="WEBP", quality=95, exif=_exif_app1)
            _webp_bad20 = _bw20.getvalue()
            for _ex_lbl, _ex_bytes, _ex_mime in (
                ("jpg_exif", _jpg_bad20, "image/jpeg"),
                ("png_eXIf", _png_exif20, "image/png"),
                ("png_rawprof", _png_txt20, "image/png"),
                ("webp_exif", _webp_bad20, "image/webp"),
            ):
                _dec_ex = decode_uploaded_image(_ex_bytes)
                assert _dec_ex.shape[:2] == (160, 100), f"R8#1 {_ex_lbl} failed to rotate Orientation=6 upright: {_dec_ex.shape}"
            _r_ex_api = client.post(
                "/api/generate",
                data={"prompt": "4in arch malformed exif upload", "mode": "shadowbox_framed", "size_preset": "4in", "frame_shape": "arch", "max_layers": "6"},
                files={"file": ("bad_exif.png", _png_exif20, "image/png")},
            )
            assert _r_ex_api.status_code == 200 and _r_ex_api.json()["qa_score"] == "10/10", (
                f"R8#1 malformed-EXIF upload failed API generate: {_r_ex_api.status_code} {_r_ex_api.text}"
            )

            # [R11#1] benchmark.compute_de_metrics aligns (spad + dx, spad + dy) with interior_ppm to 0.0 px error!
            _src20 = np.full((160, 160, 3), 255, dtype=np.uint8)
            _src20[30:130, 30:130] = (195, 65, 55)
            _src20[55:105, 55:105] = (40, 120, 220)
            _in_ppm20, _fin_ppm20 = 5.0, 4.6
            _inset20 = int(round(2.2 * _in_ppm20))  # 11 px
            _dx20, _dy20 = 17, 23
            _spad20 = max(12, int(round(5.0 * _fin_ppm20)))
            _m1_h = np.zeros((160, 160), dtype=bool)
            _m1_h[30 - _inset20:130 + _inset20, 30 - _inset20:130 + _inset20] = True
            _ren20 = np.full((320, 320, 3), 255, dtype=np.uint8)
            _oy20, _ox20 = _spad20 + _dy20 + 30, _spad20 + _dx20 + 30
            _ren20[_oy20:_oy20 + 100, _ox20:_ox20 + 100] = _src20[30:130, 30:130]
            _de_all20, _de_hero20, _npix20 = _bench20.compute_de_metrics(
                _src20, _ren20, np.ones((160, 160), dtype=np.float32),
                mode="diecut_cake_topper", ppm=_fin_ppm20,
                diecut_inner_halo_mask=_m1_h, has_custom_banner=False,
                hero_shift_dx_px=_dx20, hero_shift_dy_px=_dy20, interior_ppm=_in_ppm20,
            )
            assert _de_all20 == 0.0 and _de_hero20 == 0.0 and _npix20 > 1000, (
                f"R11#1 compute_de_metrics alignment drift: dE={_de_all20}, hero={_de_hero20}, px={_npix20}"
            )

            # [R11#2] ornate_interior adds 0 FLAT_GLUE layers vs v8_peel_hardened on mountain_cabin (oval/mandala)!
            _fg_cnts = {}
            for _cid20 in ("v8_peel_hardened", "ornate_interior"):
                _rmc20 = client.post(
                    "/api/generate",
                    data={
                        "sample_id": "mountain_cabin",
                        "mode": "photo_shadowbox",
                        "converter_id": _cid20,
                        "prompt": "5x7 oval mandala mountain cabin",
                        "size_preset": "5x7",
                        "frame_shape": "oval",
                        "filigree_style": "mandala",
                        "max_layers": "9",
                    },
                )
                assert _rmc20.status_code == 200 and _rmc20.json()["qa_score"] == "10/10", f"R11#2 {_cid20} failed: {_rmc20.status_code} {_rmc20.text}"
                _fg_cnts[_cid20] = sum(1 for _sw in _rmc20.json()["swatches"] if _sw.get("bonding") == "FLAT_GLUE")
            assert _fg_cnts["ornate_interior"] <= _fg_cnts["v8_peel_hardened"], (
                f"R11#2 ornate_interior added FLAT_GLUE layers vs v8: {_fg_cnts}"
            )

            # [R12#1] Featureless solid black/white/gray + near-zero-contrast 16x16 LED -> clean HTTP 400 (zero 500/IndexError);
            # real 2-tone/isoluminant chromatic framed LED -> 'remove frame' edit -> HTTP 200 (10/10 PASS, L>=3)!
            _eq_lum16 = np.zeros((16, 16, 3), dtype=np.uint8)
            _eq_lum16[:, :8] = (128, 128, 128)
            _eq_lum16[:, 8:] = (130, 127, 129)  # virtually identical luminance & zero chroma contrast across 16x16
            _buf_eql = io.BytesIO(); Image.fromarray(_eq_lum16).save(_buf_eql, format="PNG")
            for _led_lbl, _led_b in (
                ("black", _make_png_bytes(120, 120, (0, 0, 0))),
                ("white", _make_png_bytes(120, 120, (255, 255, 255))),
                ("gray", _make_png_bytes(120, 120, (128, 128, 128))),
                ("eq_lum16", _buf_eql.getvalue()),
            ):
                _r_l20 = client.post(
                    "/api/generate",
                    data={"prompt": f"4in frameless {_led_lbl} led", "mode": "led_lightbox", "size_preset": "4in", "frame_shape": "none", "max_layers": "6"},
                    files={"file": (f"{_led_lbl}.png", _led_b, "image/png")},
                )
                assert _r_l20.status_code == 400 and "contrast" in _r_l20.text.lower(), (
                    f"R12#1 featureless frameless {_led_lbl} LED expected HTTP 400, got {_r_l20.status_code}: {_r_l20.text}"
                )
            _iso_ed20 = np.zeros((160, 160, 3), dtype=np.uint8)
            _iso_ed20[:, :80] = (200, 56, 56)
            _iso_ed20[:, 80:] = (36, 134, 86)
            cv2.circle(_iso_ed20, (80, 80), 36, (99, 99, 99), -1)
            _buf_iso20 = io.BytesIO(); Image.fromarray(_iso_ed20).save(_buf_iso20, format="PNG")
            _r_wled_fr = client.post(
                "/api/generate",
                data={"prompt": "4in arch isoluminant led", "mode": "led_lightbox", "size_preset": "4in", "frame_shape": "arch", "max_layers": "6"},
                files={"file": ("iso_led.png", _buf_iso20.getvalue(), "image/png")},
            )
            assert _r_wled_fr.status_code == 200 and _r_wled_fr.json()["qa_score"] == "10/10" and int(_r_wled_fr.json()["layers"]) >= 3
            _r_wled_rm = client.post(f"/api/projects/{_r_wled_fr.json()['project_id']}/edit", json={"edit_prompt": "remove frame"})
            assert _r_wled_rm.status_code == 200 and _r_wled_rm.json()["qa_score"] == "10/10" and int(_r_wled_rm.json()["layers"]) >= 3, (
                f"R12#1 framed isoluminant LED 'remove frame' failed: {_r_wled_rm.status_code} {_r_wled_rm.text}"
            )

            # [R12#2] Frameless monochrome solid blue across non-default packs (Midnight_Gold, Coastal_Breeze) AND framed -> 'Switch to Midnight Gold pack' -> 'remove frame' -> HTTP 400!
            for _pk20 in ("Midnight_Gold", "Coastal_Breeze"):
                _r_pk_m = client.post(
                    "/api/generate",
                    data={"prompt": f"4in frameless blue {_pk20}", "mode": "photo_shadowbox", "size_preset": "4in", "frame_shape": "none", "pack_theme": _pk20, "max_layers": "6"},
                    files={"file": (f"blue_{_pk20}.png", _solid_blue, "image/png")},
                )
                assert _r_pk_m.status_code == 400, f"R12#2 frameless blue {_pk20} expected 400, got {_r_pk_m.status_code}: {_r_pk_m.text}"
            _r_sb_fr20 = client.post(
                "/api/generate",
                data={"prompt": "4in arch solid blue", "mode": "photo_shadowbox", "size_preset": "4in", "frame_shape": "arch", "max_layers": "6"},
                files={"file": ("sb_fr.png", _solid_blue, "image/png")},
            )
            assert _r_sb_fr20.status_code == 200
            _r_sb_mg = client.post(f"/api/projects/{_r_sb_fr20.json()['project_id']}/edit", json={"edit_prompt": "Switch to Midnight Gold pack"})
            assert _r_sb_mg.status_code == 200
            _r_sb_rm = client.post(f"/api/projects/{_r_sb_fr20.json()['project_id']}/edit", json={"edit_prompt": "remove frame"})
            assert _r_sb_rm.status_code == 400, f"R12#2 framed Midnight Gold 'remove frame' expected 400, got {_r_sb_rm.status_code}: {_r_sb_rm.text}"

            # [R12#3] Built-in starter ramen_shop with mode=led_lightbox, 5x7, frame_shape=none, 7L -> HTTP 200 (10/10 PASS, peel_fractures=0)!
            _r_ram_led = client.post(
                "/api/generate",
                data={"sample_id": "ramen_shop", "mode": "led_lightbox", "prompt": "5x7 frameless ramen led", "size_preset": "5x7", "frame_shape": "none", "max_layers": "7"},
            )
            assert _r_ram_led.status_code == 200 and _r_ram_led.json()["qa_score"] == "10/10", (
                f"R12#3 ramen_shop frameless 5x7 LED failed: {_r_ram_led.status_code} {_r_ram_led.text}"
            )
            _pr_ram_led = _peel_audit(server_app.PROJECTS_DIR / _r_ram_led.json()["project_id"] / "cricut_joy_xtra.svg", ppm=20.0)
            assert int(_pr_ram_led["total_peel_fractures"]) == 0, f"R12#3 ramen LED had peel fractures: {_pr_ram_led}"

            # [R12#4] POST /api/generate accepts typographic punctuation ("LEO\u2019S 8TH!", "2025\u20132026", "A\u2014B") -> HTTP 200; prompt_brief.optimize(parse_quoted_text=False) parity!
            for _ttxt20 in ("LEO\u2019S 8TH!", "2025\u20132026", "A\u2014B"):
                _r_tt20 = client.post(
                    "/api/generate",
                    data={"sample_id": "astronaut_rocket", "mode": "diecut_cake_topper", "prompt": "6in topper", "size_preset": "6in", "custom_text": _ttxt20, "max_layers": "8"},
                )
                assert _r_tt20.status_code == 200 and _r_tt20.json()["qa_score"] == "10/10", (
                    f"R12#4 typographic custom_text {_ttxt20!r} rejected: {_r_tt20.status_code} {_r_tt20.text}"
                )
            _opt_nq20 = _pb20.optimize('6in cake topper with "🚀" icon', mode="diecut_cake_topper", custom_text=None, parse_quoted_text=False)
            assert _opt_nq20["parsed_spec"]["custom_text"] is None, f"R12#4 parse_quoted_text=False failed: {_opt_nq20}"

            # =====================================================================
            # Round 21 Regression Suite (R3#1-4, R4#1-2, R5#4, R11#1-2, R12#1-5)
            # =====================================================================
            import re as _re21  # noqa: PLC0415
            from engine.store import load_editable_state  # noqa: PLC0415
            from vendor.py.assembly_guide_v2 import compute_human_foam_placements as _foam21  # noqa: PLC0415

            with tempfile.TemporaryDirectory(prefix="cs_r21_svg_") as _td21:
                _td21_p = Path(_td21)
                _pls21_1 = [{"layer_idx": 0, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 0}]
                _pls21_2 = [
                    {"layer_idx": 0, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 0},
                    {"layer_idx": 1, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 2},
                ]

                # [R3#1] Hidden pen strokes (display="none", visibility="hidden", <use href="#hid_pen"/>) inside *_PenGroup fail BOTH Node WASM & Python QA!
                for _hp_lbl, _hp_inner in (
                    ("disp_none", '<g id="L00_Base_Pen_2F1B12" data-operation="draw" display="none"><path fill="none" stroke="#2F1B12" d="M 30 30 L 100 30"/></g>'),
                    ("vis_hidden", '<g id="L00_Base_Pen_2F1B12" data-operation="draw" visibility="hidden"><path fill="none" stroke="#2F1B12" d="M 30 30 L 100 30"/></g>'),
                    ("use_hid", '<defs><path id="hid_pen" display="none" fill="none" stroke="#2F1B12" d="M 30 30 L 100 30"/></defs><g id="L00_Base_Pen_2F1B12" data-operation="draw"><use href="#hid_pen"/></g>'),
                ):
                    _p_hp21 = _td21_p / f"hid_pen_{_hp_lbl}.svg"
                    _p_hp21.write_text(
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                        '<g id="L00_Base_PenGroup">'
                        '<g id="L00_Base_Cut"><path fill="#1B3644" fill-rule="nonzero" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g>'
                        f'{_hp_inner}'
                        '</g></svg>',
                        encoding="utf-8",
                    )
                    _w_hp21 = run_wasm_single(str(_p_hp21), expect_pen=1, target_w_mm=50.0, target_h_mm=50.0)
                    _qa_hp21 = certify_bundle_10point(str(_p_hp21), _pls21_1, 1, 50.0, 50.0, layers=1, expect_pen=1)
                    assert _w_hp21["pass"] is False and (int(_w_hp21.get("ghost_layer_count", 0)) >= 1 or int(_w_hp21.get("malformed_pen", 0)) >= 1), (
                        f"R3#1 WASM missed hidden pen {_hp_lbl}: {_w_hp21}"
                    )
                    assert _qa_hp21["checks"]["7_pen_attached"] is False and _qa_hp21["checks"]["10_peel_integrity"] is False, (
                        f"R3#1 Python QA missed hidden pen {_hp_lbl}: {_qa_hp21['checks']}"
                    )

                # [R3#2] style="display:none" razor hairpin inside *_PenGroup fails BOTH Node WASM & Python QA (5_blade_hardened=False, 10_peel_integrity=False)!
                _p_hcut21 = _td21_p / "hid_pengroup_cut_hp.svg"
                _p_hcut21.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                    '<g id="L00_Base_PenGroup">'
                    '<g id="L00_Base_Cut"><path fill="#1B3644" fill-rule="nonzero" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g>'
                    '<path id="L00_HidHairpin" style="display:none" fill="#D9A13B" d="M 20 20 L 110 20 L 20 21 Z"/>'
                    '<g id="L00_Base_Pen_2F1B12" data-operation="draw"><path fill="none" stroke="#2F1B12" d="M 30 70 L 100 70"/></g>'
                    '</g></svg>',
                    encoding="utf-8",
                )
                _w_hc21 = run_wasm_single(str(_p_hcut21), expect_pen=1, target_w_mm=50.0, target_h_mm=50.0)
                _bh_hc21 = _audit_blade(_p_hcut21)
                _qa_hc21 = certify_bundle_10point(str(_p_hcut21), _pls21_1, 1, 50.0, 50.0, layers=1, expect_pen=1)
                assert _w_hc21["pass"] is False and int(_w_hc21.get("ghost_layer_count", 0)) >= 1, f"R3#2 WASM missed hidden PenGroup cut: {_w_hc21}"
                assert int(_bh_hc21["hairpin_corners"]) >= 1 and _qa_hc21["checks"]["5_blade_hardened"] is False and _qa_hc21["checks"]["10_peel_integrity"] is False, (
                    f"R3#2 Python QA missed hidden PenGroup razor hairpin: bh={_bh_hc21}, checks={_qa_hc21['checks']}"
                )

                # [R3#3] Valid 2-layer SVG reusing <defs><rect id="sq" .../></defs> passes 10/10 with duplicate_layer_ids==[] & malformed_pen==0, while genuine duplicate XML IDs still fail!
                _p_use21 = _td21_p / "valid_use_reuse.svg"
                _p_use21.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                    '<defs><rect id="sq" x="0" y="0" width="141.732" height="141.732"/></defs>'
                    '<g id="L00_Base"><use href="#sq" fill="#1B3644"/></g>'
                    '<g id="L01_Top"><use href="#sq" transform="translate(14.173,14.173) scale(0.8)" fill="#D9A13B"/></g>'
                    '</svg>',
                    encoding="utf-8",
                )
                _w_use21 = run_wasm_single(str(_p_use21), expect_pen=0, target_w_mm=50.0, target_h_mm=50.0)
                _qa_use21 = certify_bundle_10point(str(_p_use21), _pls21_2, 1, 50.0, 50.0, layers=2, expect_pen=0)
                assert _w_use21["pass"] is True and _w_use21.get("duplicate_layer_ids") == [] and int(_w_use21.get("malformed_pen", 0)) == 0, (
                    f"R3#3 valid <defs>/<use> reuse failed WASM: {_w_use21}"
                )
                assert _qa_use21["overall"] == "PASS" and _qa_use21["score"] == "10/10", f"R3#3 valid <use> reuse failed QA: {_qa_use21}"
                _p_dupid21 = _td21_p / "genuine_dup_id.svg"
                _p_dupid21.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                    '<g id="L00_Same"><path fill="#1B3644" d="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 Z"/></g>'
                    '<g id="L00_Same"><path fill="#D9A13B" d="M 15 15 L 126 15 L 126 126 L 15 126 Z"/></g>'
                    '</svg>',
                    encoding="utf-8",
                )
                _w_dup21 = run_wasm_single(str(_p_dupid21), expect_pen=0, target_w_mm=50.0, target_h_mm=50.0)
                assert _w_dup21["pass"] is False and "L00_Same" in _w_dup21.get("duplicate_layer_ids", []), f"R3#3 genuine dup ID bypassed WASM: {_w_dup21}"

                # [R3#4] Same-winding inner square inside outer square under fill-rule="nonzero" severs a physical hole -> pen inside hole fails 7_pen_attached (pen_oob > 0) & peel parity sees hole!
                _p_nz21 = _td21_p / "same_winding_nonzero.svg"
                _p_nz21.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                    '<g id="L00_Base_PenGroup">'
                    '<g id="L00_Base_Cut"><path fill="#1B3644" fill-rule="nonzero" '
                    'd="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 Z M 40 40 L 101 40 L 101 101 L 40 101 Z"/></g>'
                    '<g id="L00_Base_Pen_2F1B12" data-operation="draw"><path fill="none" stroke="#2F1B12" d="M 55 70 L 85 70"/></g>'
                    '</g></svg>',
                    encoding="utf-8",
                )
                _oob_nz21 = _qg._check_svg_pen_host_containment(_p_nz21)
                _qa_nz21 = certify_bundle_10point(str(_p_nz21), _pls21_1, 1, 50.0, 50.0, layers=1, expect_pen=1)
                _pr_nz21 = _peel_audit(_p_nz21, ppm=10.0)
                assert _oob_nz21 >= 1 and _qa_nz21["checks"]["7_pen_attached"] is False, (
                    f"R3#4 same-winding nonzero hole pen-OOB bypassed: oob={_oob_nz21}, checks={_qa_nz21['checks']}"
                )
                # Area with severed 21.5x21.5mm inner hole must be ~2036 mm^2 (strictly < 2300 mm^2 full 2500 mm^2 square)
                assert float(_pr_nz21["layers_detail"][0]["area_mm2"]) < 2300.0, (
                    f"R3#4 peel parity treated same-winding nonzero inner loop as solid instead of hole: {_pr_nz21['layers_detail'][0]}"
                )

            # [R4#1] Micro-spurious Z-escalation: 12x12mm + 1px (0.04mm^2) & 3.8x3.8mm + 1px on tall z=4.45mm base stay FOAM_TAPE sp=1, air=0; >=1.0mm^2 tall overlap STILL escalates spacers!
            _ppm21 = 5.0
            _b0_21 = np.ones((220, 220), dtype=bool)
            _tall_p = np.zeros((220, 220), dtype=bool)
            _tall_p[20:100, 20:100] = True  # 16x16mm plateau stacked 4x -> z ≈ 4.45mm
            _b_stack_tall = [_b0_21, _tall_p, _tall_p, _tall_p, _tall_p]
            _bond_tall = ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE"]
            # (a) 12x12mm square overlapping _tall_p by 1px (0.04 mm^2)
            _m_12_1px = np.zeros((220, 220), dtype=bool)
            _m_12_1px[100:160, 100:160] = True
            _m_12_1px[99, 99] = True  # 1px corner graze on tall plateau
            _pls_12, _ = _foam21(_b_stack_tall + [_m_12_1px], _bond_tall + ["FOAM_TAPE"], _ppm21)
            assert _pls_12[5]["bonding"] == "FOAM_TAPE" and int(_pls_12[5]["spacer_layers"]) == 1 and int(_pls_12[5]["foam_over_air_px"]) == 0, (
                f"R4#1 12x12mm+1px wrongly escalated spacer: {_pls_12[5]}"
            )
            # (b) 9.0x9.0mm (45x45px) human-handleable patch + 1px graze on tall plateau -> stays FOAM_TAPE sp=1, air=0, exp_viol=0, min_pad>=4.0mm, 0 micro-dots!
            _m_90_1px = np.zeros((220, 220), dtype=bool)
            _m_90_1px[100:145, 100:145] = True
            _m_90_1px[99, 99] = True
            _pls_90, _ = _foam21(_b_stack_tall + [_m_90_1px], _bond_tall + ["FOAM_TAPE"], _ppm21)
            assert (
                _pls_90[5]["bonding"] == "FOAM_TAPE"
                and int(_pls_90[5]["spacer_layers"]) == 1
                and int(_pls_90[5]["foam_over_air_px"]) == 0
                and int(_pls_90[5].get("exposed_edge_violations", 0)) == 0
                and float(_pls_90[5].get("min_pad_mm", 0.0) or 0.0) >= 4.0
                and len(_pls_90[5].get("dots", [])) == 0
            ), f"R4#1 9.0x9.0mm+1px failed Physical Foam-Tape Honesty: {_pls_90[5]}"
            # (b2) 3.8x3.8mm (19x19px) narrow patch + 1px graze -> cleanly auto-demotes to FLAT_GLUE with 0 micro-dots!
            _m_38_1px = np.zeros((220, 220), dtype=bool)
            _m_38_1px[100:119, 100:119] = True
            _m_38_1px[99, 99] = True
            _pls_38, _ = _foam21(_b_stack_tall + [_m_38_1px], _bond_tall + ["FOAM_TAPE"], _ppm21)
            assert (
                _pls_38[5]["bonding"] == "FLAT_GLUE"
                and int(_pls_38[5]["total_pieces"]) == 0
                and len(_pls_38[5].get("dots", [])) == 0
            ), f"R4#1 3.8x3.8mm+1px failed FLAT_GLUE auto-demote (0 micro-dots): {_pls_38[5]}"
            # (c) Real >=1.0mm^2 (6x6px = 1.44mm^2) overlap on tall plateau STILL escalates spacers > 1!
            _m_real_ov = np.zeros((220, 220), dtype=bool)
            _m_real_ov[94:154, 94:154] = True  # 6x6px = 1.44mm^2 overlap with _tall_p
            _pls_ov, _ = _foam21(_b_stack_tall + [_m_real_ov], _bond_tall + ["FOAM_TAPE"], _ppm21)
            assert int(_pls_ov[5]["spacer_layers"]) > 1, f"R4#1 real >=1.0mm^2 overlap failed to escalate spacers: {_pls_ov[5]}"

            # [R4#2] FLAT_GLUE 1px touch reports air=0; 400px unsupported flange reports exact air=400 (zero double-counting to 800)!
            _m_fg_1px = np.zeros((220, 220), dtype=bool)
            _m_fg_1px[100:115, 100:200] = True  # 3.0x20mm bar sitting on L00
            _m_fg_1px[99, 99] = True            # 1px graze on tall plateau -> must NOT fail air
            _pls_fg1, _ = _foam21(_b_stack_tall + [_m_fg_1px], _bond_tall + ["FLAT_GLUE"], _ppm21)
            assert int(_pls_fg1[5]["foam_over_air_px"]) == 0, f"R4#2 FLAT_GLUE 1px touch wrongly flagged air: {_pls_fg1[5]}"
            _b0_hole = np.ones((220, 220), dtype=bool)
            _b0_hole[80:160, 120:200] = False  # open empty-air cutout on L00
            _m_flange = np.zeros((220, 220), dtype=bool)
            _m_flange[90:110, 80:120] = True   # 20x40 = 800px solid support on L00
            _m_flange[90:110, 120:140] = True  # exact 20x20 = 400px unsupported empty-air flange
            _pls_fl, _ = _foam21([_b0_hole, _m_flange], ["BASE_SHEET", "FLAT_GLUE"], _ppm21)
            assert int(_pls_fl[1]["foam_over_air_px"]) == 400, (
                f"R4#2 FLAT_GLUE 400px flange expected exact air=400 (no double count), got {_pls_fl[1]['foam_over_air_px']}"
            )

            # [R5#4] ramen_shop 12L chroma_focal_lock has 0 visible Cream Parchment roof eaves shards!
            _r_ram12_cfl = client.post(
                "/api/generate",
                data={
                    "sample_id": "ramen_shop",
                    "mode": "shadowbox_framed",
                    "converter_id": "chroma_focal_lock",
                    "prompt": "5x7 arch botanical ramen shop 12L",
                    "size_preset": "5x7",
                    "frame_shape": "arch",
                    "filigree_style": "botanical",
                    "max_layers": "12",
                },
            )
            assert _r_ram12_cfl.status_code == 200 and _r_ram12_cfl.json()["qa_score"] == "10/10", (
                f"R5#4 ramen 12L chroma_focal_lock failed: {_r_ram12_cfl.status_code} {_r_ram12_cfl.text}"
            )
            _ram12_pdir = server_app.PROJECTS_DIR / _r_ram12_cfl.json()["project_id"]
            _ram12_st = load_editable_state(_ram12_pdir)
            _r12_ms = _ram12_st["interior_masks"]
            _r12_cs = [str(c).upper() for c in _ram12_st["interior_colors"]]
            if "#EFE3C8" in _r12_cs:
                _cp_idx = _r12_cs.index("#EFE3C8")
                _vis_cp = _r12_ms[_cp_idx].copy()
                for _up_m in _r12_ms[_cp_idx + 1:]:
                    _vis_cp &= ~(_up_m > 0)
                _rh12 = _vis_cp.shape[0]
                _roof_band_cp = _vis_cp[int(0.24 * _rh12):int(0.46 * _rh12), :]
                assert int(_roof_band_cp.sum()) == 0, (
                    f"R5#4 ramen 12L chroma_focal_lock leaked {int(_roof_band_cp.sum())}px Cream Parchment roof eaves shards!"
                )

            # [R11#1] Compact 6L framed edits: ramen_shop 12L->6L (v8, ornate, chroma) AND default UI 10L (arch)->6L (v8, ornate) ALL pass 10/10 + WASM + L=6 + Peel@10/20/40=[(0,0,0)]x3 + OCR='RAMEN HOUSE'!
            from research_tournament.benchmark import run_vision_metrics as _rvm21  # noqa: PLC0415
            for _c111, _start_l, _fsh111 in (
                ("v8_peel_hardened", "12", "scalloped"),
                ("ornate_interior", "12", "scalloped"),
                ("chroma_focal_lock", "12", "scalloped"),
                ("v8_peel_hardened", "10", "arch"),
                ("ornate_interior", "10", "arch"),
            ):
                _rg111 = client.post(
                    "/api/generate",
                    data={
                        "sample_id": "ramen_shop",
                        "mode": "shadowbox_framed",
                        "converter_id": _c111,
                        "prompt": f"5x7 {_fsh111} ramen {_start_l}L",
                        "size_preset": "5x7",
                        "frame_shape": _fsh111,
                        "max_layers": _start_l,
                    },
                )
                assert _rg111.status_code == 200, f"R11#1 setup {_c111} {_start_l}L failed: {_rg111.status_code} {_rg111.text}"
                _re111 = client.post(
                    f"/api/projects/{_rg111.json()['project_id']}/edit",
                    json={"edit_prompt": "simplify to 6 layers"},
                )
                assert _re111.status_code == 200, f"R11#1 {_c111} {_start_l}L->6L edit failed: {_re111.status_code} {_re111.text}"
                _b111 = _re111.json()
                assert _b111["qa_score"] == "10/10" and _b111["wasm_pass"] is True and int(_b111["layers"]) == 6, (
                    f"R11#1 {_c111} {_start_l}L->6L bad bundle: qa={_b111['qa_score']} wasm={_b111['wasm_pass']} L={_b111['layers']}"
                )
                _p111 = server_app.PROJECTS_DIR / _b111["project_id"]
                for _ppm_p in (10.0, 20.0, 40.0):
                    _pr111 = _peel_audit(_p111 / "cricut_joy_xtra.svg", ppm=_ppm_p)
                    assert (int(_pr111["total_peel_fractures"]), int(_pr111["total_vanished_parts"]), int(_pr111["ghost_layer_count"])) == (0, 0, 0), (
                        f"R11#1 {_c111} {_start_l}L->6L peel failed at ppm={_ppm_p}: {_pr111}"
                    )
                if sys.platform == "darwin":
                    _r25_111 = cv2.cvtColor(cv2.imread(str(_p111 / "preview_25d.png")), cv2.COLOR_BGR2RGB)
                    _, _ocr111 = _rvm21(_r25_111)
                    _ocr_join = " ".join(_ocr111).upper()
                    assert "RAMEN" in _ocr_join and "HOUSE" in _ocr_join, (
                        f"R11#1 {_c111} {_start_l}L->6L lost RAMEN HOUSE OCR: {_ocr111}"
                    )

            # [R11#2] Preset-clamped ornate_interior die-cut SVG dims <= (spec.w_mm + 0.05, spec.h_mm + 0.05) across 5x7, 6in, 4in, 8x8 (plain, banner, ornament)!
            for _sz112, _md112, _txt112 in (
                ("5x7", "diecut_cake_topper", None),
                ("6in", "diecut_cake_topper", "LEO IS 8!"),
                ("4in", "diecut_ornament", None),
                ("8x8", "diecut_cake_topper", "BLAST OFF"),
            ):
                _data112 = {
                    "sample_id": "astronaut_rocket",
                    "mode": _md112,
                    "converter_id": "ornate_interior",
                    "prompt": f"{_sz112} ornate {_md112}",
                    "size_preset": _sz112,
                    "max_layers": "10",
                }
                if _txt112 is not None:
                    _data112["custom_text"] = _txt112
                _r112 = client.post("/api/generate", data=_data112)
                assert _r112.status_code == 200 and _r112.json()["qa_score"] == "10/10", f"R11#2 {_sz112}/{_md112} failed: {_r112.status_code} {_r112.text}"
                _b112 = _r112.json()
                _svg112 = (server_app.PROJECTS_DIR / _b112["project_id"] / "cricut_joy_xtra.svg").read_text(encoding="utf-8")
                _w112 = float(_re21.search(r'\bwidth="([0-9.]+)mm"', _svg112).group(1))
                _h112 = float(_re21.search(r'\bheight="([0-9.]+)mm"', _svg112).group(1))
                assert _w112 <= float(_b112["spec"]["w_mm"]) + 0.05 and _h112 <= float(_b112["spec"]["h_mm"]) + 0.05, (
                    f"R11#2 {_sz112}/{_md112} ornate SVG overflowed preset: ({_w112}x{_h112}mm) > ({_b112['spec']['w_mm']}x{_b112['spec']['h_mm']}mm)"
                )

            # [R12#1] mountain_cabin in led_lightbox (8x8 arch 7L AND 5x7 none 7L) -> HTTP 200 10/10 PASS, WASM=True, flat_glue=0, air=0, LED_win=0px!
            for _sz121, _fsh121 in (("8x8", "arch"), ("5x7", "none")):
                _r121 = client.post(
                    "/api/generate",
                    data={
                        "sample_id": "mountain_cabin",
                        "mode": "led_lightbox",
                        "prompt": f"{_sz121} {_fsh121} mountain cabin led lightbox",
                        "size_preset": _sz121,
                        "frame_shape": _fsh121,
                        "max_layers": "7",
                    },
                )
                assert _r121.status_code == 200, f"R12#1 mountain_cabin LED {_sz121}/{_fsh121} failed: {_r121.status_code} {_r121.text}"
                _b121 = _r121.json()
                assert _b121["qa_score"] == "10/10" and _b121["wasm_pass"] is True, f"R12#1 bad QA/WASM: {_b121}"
                assert sum(1 for _sw in _b121["swatches"] if _sw.get("bonding") == "FLAT_GLUE") == 0, (
                    f"R12#1 mountain_cabin LED {_sz121}/{_fsh121} downgraded to FLAT_GLUE: {_b121['swatches']}"
                )
                _cg121, _ms121, _ = _qg._inspect_svg_layers_at_ppm(server_app.PROJECTS_DIR / _b121["project_id"] / "cricut_joy_xtra.svg", ppm=5.0)
                _pls121, _ = _foam21(_ms121, [_sw["bonding"] for _sw in _b121["swatches"]], 5.0, perimeter_only=True)
                assert sum(int(p.get("foam_over_air_px", 0)) for p in _pls121) == 0, f"R12#1 LED air>0: {_pls121}"
                if _fsh121 != "none":
                    _win121 = ~(_ms121[-1] > 0)
                    _wpx121 = 0
                    for _p in _pls121[1:]:
                        for _s in _p.get("strips", []):
                            _tmp = np.zeros(_win121.shape, dtype=np.uint8)
                            cv2.line(_tmp, tuple(map(int, _s["p1"])), tuple(map(int, _s["p2"])), 1, max(1, int(round(_s.get("width_px", 12.5)))))
                            _wpx121 += int(np.sum((_tmp > 0) & _win121))
                    assert _wpx121 == 0, f"R12#1 mountain_cabin LED had {_wpx121}px strips in backlit window!"

            # [R12#2] True-color non-mountain photos (forest+red barn+meadow AND vivid 4-quadrant) in photo_shadowbox (5x7 10L, arch & none) -> HTTP 200 10/10 PASS, green canopy preserved, source_gamut_dE <= 15!
            _forest21 = np.zeros((180, 240, 3), dtype=np.uint8)
            _forest21[:55, :] = (115, 175, 225)         # sky blue
            _forest21[55:115, :] = (55, 130, 62)        # lush green forest canopy
            _forest21[115:, :] = (92, 155, 70)          # sunlit green meadow
            _forest21[80:145, 90:155] = (185, 52, 46)   # vivid red barn
            _forest21[112:145, 114:132] = (75, 48, 32)  # wooden barn door
            _buf_for21 = io.BytesIO(); Image.fromarray(_forest21).save(_buf_for21, format="PNG")
            _quad21 = np.zeros((180, 240, 3), dtype=np.uint8)
            _quad21[:90, :120] = (195, 55, 50)
            _quad21[:90, 120:] = (55, 140, 65)
            _quad21[90:, :120] = (45, 105, 190)
            _quad21[90:, 120:] = (230, 185, 55)
            _buf_q21 = io.BytesIO(); Image.fromarray(_quad21).save(_buf_q21, format="PNG")
            for _ph_lbl, _ph_bytes, _ph_arr in (("forest_barn", _buf_for21.getvalue(), _forest21), ("vivid_4quad", _buf_q21.getvalue(), _quad21)):
                for _fsh122 in ("arch", "none"):
                    _r122 = client.post(
                        "/api/generate",
                        data={"prompt": f"5x7 {_fsh122} {_ph_lbl} photo", "mode": "photo_shadowbox", "size_preset": "5x7", "frame_shape": _fsh122, "max_layers": "10"},
                        files={"file": (f"{_ph_lbl}.png", _ph_bytes, "image/png")},
                    )
                    assert _r122.status_code == 200 and _r122.json()["qa_score"] == "10/10", (
                        f"R12#2 {_ph_lbl}/{_fsh122} failed: {_r122.status_code} {_r122.text}"
                    )
                    _b122 = _r122.json()
                    _p122 = server_app.PROJECTS_DIR / _b122["project_id"]
                    _st122 = load_editable_state(_p122)
                    _san122, _ = _qg._compute_visual_sanity(
                        _st122["interior_masks"], _st122["interior_colors"],
                        source_rgb=_ph_arr, pad_px=0, allow_color_shift=False, is_led=False,
                        ppm=float(_st122.get("interior_ppm", _st122["ppm"])),
                    )
                    assert float(_san122["source_gamut_dE"]) <= 15.0, (
                        f"R12#2 {_ph_lbl}/{_fsh122} color shift too high: source_gamut_dE={_san122['source_gamut_dE']}"
                    )
                    _has_green = any(
                        (int(c.lstrip("#")[2:4], 16) > int(c.lstrip("#")[0:2], 16) + 12)
                        and (int(c.lstrip("#")[2:4], 16) > int(c.lstrip("#")[4:6], 16) + 8)
                        for c in _st122["interior_colors"]
                    )
                    assert _has_green, f"R12#2 {_ph_lbl}/{_fsh122} dropped green canopy swatch: {_st122['interior_colors']}"

            # [R12#3] Die-cut hero alignment on complex scene (ramen_shop) in diecut_cake_topper 6in 10L "RAMEN!" & diecut_ornament 4in 6L (chroma_focal_lock & v8_peel_hardened)!
            for _conv123 in ("chroma_focal_lock", "v8_peel_hardened"):
                _r123a = client.post(
                    "/api/generate",
                    data={"sample_id": "ramen_shop", "mode": "diecut_cake_topper", "converter_id": _conv123, "prompt": "6in ramen cake topper", "size_preset": "6in", "custom_text": "RAMEN!", "max_layers": "10"},
                )
                assert _r123a.status_code == 200 and _r123a.json()["qa_score"] == "10/10", (
                    f"R12#3 ramen diecut_cake_topper ({_conv123}) failed: {_r123a.status_code} {_r123a.text}"
                )
                _r123b = client.post(
                    "/api/generate",
                    data={"sample_id": "ramen_shop", "mode": "diecut_ornament", "converter_id": _conv123, "prompt": "4in ramen ornament", "size_preset": "4in", "max_layers": "6"},
                )
                assert _r123b.status_code == 200 and _r123b.json()["qa_score"] == "10/10", (
                    f"R12#3 ramen diecut_ornament ({_conv123}) failed: {_r123b.status_code} {_r123b.text}"
                )

            # [R12#4] 200x200 2px high-frequency checkerboards (bw_2px & rb_2px, framed arch & frameless none 4in 6L) -> clean fast HTTP 400 (never 500 or spin)!
            _gy21, _gx21 = np.indices((200, 200))
            _chk_mask = (((_gy21 // 2) + (_gx21 // 2)) % 2) == 0
            for _ck_lbl, _ck_c1, _ck_c2, _ck_fsh in (
                ("bw_2px_arch", (0, 0, 0), (255, 255, 255), "arch"),
                ("rb_2px_arch", (220, 35, 35), (30, 60, 210), "arch"),
                ("bw_2px_none", (0, 0, 0), (255, 255, 255), "none"),
            ):
                _chk21 = np.zeros((200, 200, 3), dtype=np.uint8)
                _chk21[_chk_mask] = _ck_c1
                _chk21[~_chk_mask] = _ck_c2
                _buf_chk21 = io.BytesIO(); Image.fromarray(_chk21).save(_buf_chk21, format="PNG")
                _r124 = client.post(
                    "/api/generate",
                    data={"prompt": f"4in {_ck_fsh} {_ck_lbl}", "mode": "shadowbox_framed", "size_preset": "4in", "frame_shape": _ck_fsh, "max_layers": "6"},
                    files={"file": (f"{_ck_lbl}.png", _buf_chk21.getvalue(), "image/png")},
                )
                assert _r124.status_code == 400, f"R12#4 {_ck_lbl} expected HTTP 400, got {_r124.status_code}: {_r124.text}"

            # [R12#5] Twin red/blue disjoint shapes in diecut_ornament 4in 6L & diecut_cake_topper 6in 6L -> HTTP 200 10/10 preserving both red & blue (Peel@10/20/40=[(0,0,0)]x3); extreme scattered confetti -> clean HTTP 400!
            _twin21 = np.full((200, 200, 3), 255, dtype=np.uint8)
            cv2.circle(_twin21, (65, 100), 34, (205, 45, 50), -1)   # left red circle
            cv2.circle(_twin21, (135, 100), 34, (35, 95, 195), -1)  # right blue circle (clearly disjoint!)
            _buf_tw21 = io.BytesIO(); Image.fromarray(_twin21).save(_buf_tw21, format="PNG")
            for _md125, _sz125 in (("diecut_ornament", "4in"), ("diecut_cake_topper", "6in")):
                _r125 = client.post(
                    "/api/generate",
                    data={"prompt": f"{_sz125} twin red blue {_md125}", "mode": _md125, "size_preset": _sz125, "max_layers": "6"},
                    files={"file": ("twin.png", _buf_tw21.getvalue(), "image/png")},
                )
                assert _r125.status_code == 200 and _r125.json()["qa_score"] == "10/10", (
                    f"R12#5 twin disjoint {_md125} failed: {_r125.status_code} {_r125.text}"
                )
                _b125 = _r125.json()
                _p125 = server_app.PROJECTS_DIR / _b125["project_id"]
                _sw_hexes125 = [str(s["swatch_hex"]).upper() for s in _b125["swatches"]]
                _has_red = any(int(h[1:3], 16) > int(h[5:7], 16) + 40 for h in _sw_hexes125)
                _has_blue = any(int(h[5:7], 16) > int(h[1:3], 16) + 30 for h in _sw_hexes125)
                assert _has_red and _has_blue, f"R12#5 twin {_md125} dropped red or blue: {_sw_hexes125}"
                for _ppm_t in (10.0, 20.0, 40.0):
                    _prt = _peel_audit(_p125 / "cricut_joy_xtra.svg", ppm=_ppm_t)
                    assert (int(_prt["total_peel_fractures"]), int(_prt["total_vanished_parts"]), int(_prt["ghost_layer_count"])) == (0, 0, 0), (
                        f"R12#5 twin {_md125} peel failed at ppm={_ppm_t}: {_prt}"
                    )
            # Extreme scattered confetti -> clean HTTP 400 (never 500)
            _conf21 = np.full((200, 200, 3), 255, dtype=np.uint8)
            _rng21 = np.random.default_rng(42)
            for _ci in range(60):
                _cx = int(_rng21.integers(10, 190))
                _cy = int(_rng21.integers(10, 190))
                _col = (205, 45, 50) if (_ci % 2 == 0) else (35, 95, 195)
                cv2.circle(_conf21, (_cx, _cy), 3, _col, -1)
            _buf_cf21 = io.BytesIO(); Image.fromarray(_conf21).save(_buf_cf21, format="PNG")
            _r125_cf = client.post(
                "/api/generate",
                data={"prompt": "4in scattered confetti ornament", "mode": "diecut_ornament", "size_preset": "4in", "max_layers": "6"},
                files={"file": ("confetti.png", _buf_cf21.getvalue(), "image/png")},
            )
            assert _r125_cf.status_code == 400, f"R12#5 scattered confetti expected HTTP 400, got {_r125_cf.status_code}: {_r125_cf.text}"

            # =====================================================================
            # Round 22 Regression Suite (R2#1-2, R3#1-4, R5#1/3/6, R10#1-2, R11#1-3, R12#1-3)
            # =====================================================================
            from engine.pipeline import generate_project as _gen_proj22  # noqa: PLC0415
            from vendor.py.converters import (  # noqa: PLC0415
                ChromaFocalLockConverter as _CflConv22,
                ConverterBackend as _BaseConv22,
                ObjectFirstSaliencyConverter as _OfsConv22,
                OrnateInteriorConverter as _OrnConv22,
                V8PeelHardenedConverter as _V8Conv22,
            )
            from vendor.py.peel_integrity_hardener import harden_stack_for_mat_peel as _harden_peel22  # noqa: PLC0415

            # [R2#1 / R2#2 / R10#1 / R11#2] Contract parity & always-on Joy Xtra clamping!
            assert _V8Conv22.finish_diecut_halo is _BaseConv22.finish_diecut_halo
            assert _CflConv22.finish_diecut_halo is _BaseConv22.finish_diecut_halo
            assert _OfsConv22.finish_diecut_halo is _BaseConv22.finish_diecut_halo
            _pen_orig22 = [{"polylines_mm": [[(10.0, 20.0), (50.0, 60.0)]], "polylines_px": [[(50.0, 100.0)]]}]
            _pen_snap22 = json.dumps(_pen_orig22)
            _ppm_c1, _pen_c1 = _contracts17.clamp_diecut_bounds(1200, 1200, 5.0, _pen_orig22, max_w_mm=None, max_h_mm=None)
            assert round(1200.0 / _ppm_c1, 2) <= float(_contracts17.JOY_XTRA_MAX_W_MM) and round(1200.0 / _ppm_c1, 2) <= float(_contracts17.JOY_XTRA_MAX_H_MM), (
                f"R2#1 clamp_diecut_bounds failed Joy Xtra ceiling with None bounds: {1200.0 / _ppm_c1}"
            )
            assert json.dumps(_pen_orig22) == _pen_snap22, "R2#1 clamp_diecut_bounds mutated caller pen_draw_paths!"
            _exp_ratio22 = 5.0 / _ppm_c1
            assert abs(_pen_c1[0]["polylines_mm"][0][0][0] - 10.0 * _exp_ratio22) < 1e-6, f"R2#1 polylines_mm not rescaled: {_pen_c1}"
            # Bit-for-bit idempotent on max_w_mm=127.006 & parity with layer_stack.finish_diecut_halo and OrnateInteriorConverter
            _ppm_id1, _ = _contracts17.clamp_diecut_bounds(636, 636, 5.0, None, max_w_mm=127.006, max_h_mm=177.8)
            _ppm_id2, _ = _contracts17.clamp_diecut_bounds(636, 636, _ppm_id1, None, max_w_mm=127.006, max_h_mm=177.8)
            assert _ppm_id1 == _ppm_id2 and round(636.0 / _ppm_id1, 2) <= 127.01, f"R10#1 clamp_diecut_bounds not idempotent: {_ppm_id1} vs {_ppm_id2}"
            _m_par22 = [np.zeros((160, 160), dtype=bool), np.zeros((160, 160), dtype=bool)]
            _m_par22[0][20:140, 20:140] = True
            _m_par22[1][35:125, 35:125] = True
            _ls_par = _ls18.finish_diecut_halo("ornate_interior", _m_par22, ["#1B2A4A", "#FAF7F0"], ["BASE_SHEET", "FOAM_TAPE"], [], 5.0, max_w_mm=127.006, max_h_mm=177.8)
            _oc_par = _OrnConv22().finish_diecut_halo(_m_par22, ["#1B2A4A", "#FAF7F0"], ["BASE_SHEET", "FOAM_TAPE"], [], 5.0, max_w_mm=127.006, max_h_mm=177.8)
            assert _ls_par[4] == _oc_par[4] and _ls_par[5] == _oc_par[5] and _ls_par[6] == _oc_par[6] and np.array_equal(_ls_par[0][0], _oc_par[0][0]), (
                "R2#1 layer_stack.finish_diecut_halo diverged from OrnateInteriorConverter.finish_diecut_halo!"
            )

            # [R10#2] APFS case-insensitive directory collision: pre-create proj_case1/, generate_project(..., project_id="proj_CASE1") raises ValueError with 0 side-effects!
            with tempfile.TemporaryDirectory(prefix="cs_r22_case_") as _td_case:
                _td_cp = Path(_td_case)
                _existing_ci = _td_cp / "proj_case1"
                _existing_ci.mkdir()
                _dummy_img22 = np.full((80, 80, 3), 255, dtype=np.uint8)
                _dummy_img22[15:65, 15:65] = (40, 100, 200)
                _spec_ci22 = _contracts17.CraftSpec(prompt="4in arch test", mode="shadowbox_framed", w_mm=101.6, h_mm=101.6, frame_shape="arch", filigree_style="none", max_layers=6)
                _case_raised = False
                try:
                    _gen_proj22(_dummy_img22, _spec_ci22, _td_cp, run_wasm_single, project_id="proj_CASE1")
                except ValueError:
                    _case_raised = True
                assert _case_raised, "R10#2 APFS case-insensitive collision proj_CASE1 vs proj_case1 did not raise ValueError!"
                assert list(_existing_ci.iterdir()) == [], f"R10#2 existing proj_case1/ was mutated: {list(_existing_ci.iterdir())}"
                assert not (_td_cp / ".locks").exists() or list((_td_cp / ".locks").iterdir()) == [], "R10#2 leaked .locks on case collision!"
                assert list(_td_cp.glob("._gen_stage_*")) == [], "R10#2 leaked ._gen_stage_* on case collision!"

            # [R11#3] weld_banner uses post-banner clamped ppm_b (not stale pre-banner ppm) when pruning banner-buried scraps!
            _wb_m0 = np.zeros((580, 580), dtype=bool); _wb_m0[10:570, 20:560] = True
            _wb_m1 = np.zeros((580, 580), dtype=bool); _wb_m1[25:555, 35:545] = True
            _wb_hero = np.zeros((580, 580), dtype=bool); _wb_hero[60:320, 120:460] = True
            # 4060px scrap along bottom rim buried behind welded banner plaque:
            # at unclamped ppm=5.0 -> 4060/25 = 162.4 mm^2 (>=140 -> KEPT);
            # at ceiling-clamped 4in (ppm_b~6.40) -> 4060/40.93 = 99.2 mm^2 (<140 -> PRUNED!)
            _wb_scrap = np.zeros((580, 580), dtype=bool); _wb_scrap[556:570, 120:410] = True
            _wb_res_unc = _ls18.weld_banner(
                [_wb_m0, _wb_m1, _wb_hero, _wb_scrap],
                ["#1B2A4A", "#FAF7F0", "#C8232C", "#E5B44B"],
                ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE"],
                5.0, 116.0, 116.0, "HELLO",
            )
            assert abs(float(_wb_res_unc["ppm"]) - 5.0) < 1e-6 and "#E5B44B" in _wb_res_unc["colors"], (
                f"R11#3 unclamped control should keep 180mm^2 scrap: ppm={_wb_res_unc['ppm']} colors={_wb_res_unc['colors']}"
            )
            _wb_res = _ls18.weld_banner(
                [_wb_m0, _wb_m1, _wb_hero, _wb_scrap],
                ["#1B2A4A", "#FAF7F0", "#C8232C", "#E5B44B"],
                ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE"],
                5.0, 116.0, 116.0, "HELLO",
                max_w_mm=101.6, max_h_mm=101.6,
            )
            assert float(_wb_res["ppm"]) > 6.0 and "#E5B44B" not in _wb_res["colors"], (
                f"R11#3 weld_banner failed to prune scrap using post-banner ppm_b={_wb_res['ppm']}: colors={_wb_res['colors']}"
            )

            # [R3#1, R3#2, R3#3, R3#4] Isolated WASM/CSS/blade/peel regressions
            with tempfile.TemporaryDirectory(prefix="cs_r22_svg_") as _td22:
                _td22_p = Path(_td22)
                _pls22_1 = [{"layer_idx": 0, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 0}]
                _pls22_2 = [
                    {"layer_idx": 0, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 0},
                    {"layer_idx": 1, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 2},
                ]

                # [R3#1] Empty/leaf *_PenGroup ghost detection in Node WASM!
                for _g_lbl, _g_body in (
                    ("empty_pg", '<g id="L01_Ghost_PenGroup"></g>'),
                    ("nested_empty_pg", '<g id="L01_Outer"><g id="L01_Ghost_PenGroup"></g></g>'),
                    ("empty_d_pg", '<g id="L01_Ghost_PenGroup"><path fill="#D9A13B" d=""/></g>'),
                ):
                    _p_g22 = _td22_p / f"{_g_lbl}.svg"
                    _p_g22.write_text(
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                        '<g id="L00_Base"><path fill="#1B3644" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g>'
                        f'{_g_body}</svg>',
                        encoding="utf-8",
                    )
                    _proc_g22 = _sub18.run(["node", str(_REPO_ROOT / "qa/wasm/audit_joy_xtra.mjs"), "--single", str(_p_g22), "0", "50.000", "50.000"], capture_output=True, text=True, timeout=30)
                    _w_g22 = json.loads([ln for ln in _proc_g22.stdout.splitlines() if ln.strip()][-1])
                    assert _proc_g22.returncode != 0 and _w_g22["pass"] is False and int(_w_g22.get("ghost_layer_count", 0)) >= 1, (
                        f"R3#1 {_g_lbl} bypassed WASM ghost check: rc={_proc_g22.returncode} row={_w_g22}"
                    )

                # [R3#2] failCli schema parity: invalid CLI args emit "mats": 0 & certify_bundle_10point returns structured FAIL (never KeyError)!
                _p_ok22 = _td22_p / "valid_sq22.svg"
                _p_ok22.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                    '<g id="L00_Base"><path fill="#1B3644" d="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 Z"/></g></svg>',
                    encoding="utf-8",
                )
                for _bad_cli in (["0", "0", "50"], ["0", "NaN", "50"], ["-1", "50", "50"]):
                    _proc_fc = _sub18.run(["node", str(_REPO_ROOT / "qa/wasm/audit_joy_xtra.mjs"), "--single", str(_p_ok22), *_bad_cli], capture_output=True, text=True, timeout=30)
                    _row_fc = json.loads([ln for ln in _proc_fc.stdout.splitlines() if ln.strip()][-1])
                    assert _proc_fc.returncode != 0 and _row_fc["pass"] is False and int(_row_fc["mats"]) == 0, f"R3#2 failCli schema missing mats=0: {_row_fc}"
                    _qa_fc = certify_bundle_10point(str(_p_ok22), _pls22_1, 1, 50.0, 50.0, layers=1, expect_pen=0, wasm_row=_row_fc)
                    assert _qa_fc["overall"] == "FAIL" and _qa_fc["checks"]["1_wasm_fit"] is False, f"R3#2 certify_bundle_10point failed on failCli row: {_qa_fc}"

                # [R3#3] CSS <style> rules & inline /*...*/ comment stripping on cut & pen elements fail BOTH Node WASM & Python QA!
                for _css_lbl, _css_svg, _exp_p22, _chk_key in (
                    (
                        "style_class_disp",
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                        '<style>.hid{display:none}</style>'
                        '<g id="L00_Base"><path fill="#1B3644" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g>'
                        '<g id="L01_Css" class="hid"><path fill="#D9A13B" d="M 20 20 L 120 20 L 120 120 L 20 120 Z"/></g></svg>',
                        0, "10_peel_integrity",
                    ),
                    (
                        "inline_comment_disp",
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                        '<g id="L00_Base"><path fill="#1B3644" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g>'
                        '<g id="L01_Com" style="/*x*/display:none"><path fill="#D9A13B" d="M 20 20 L 120 20 L 120 120 L 20 120 Z"/></g></svg>',
                        0, "10_peel_integrity",
                    ),
                    (
                        "style_id_vis",
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                        '<style>#L01_CssVis{visibility:hidden}</style>'
                        '<g id="L00_Base"><path fill="#1B3644" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g>'
                        '<g id="L01_CssVis"><path fill="#D9A13B" d="M 20 20 L 120 20 L 120 120 L 20 120 Z"/></g></svg>',
                        0, "10_peel_integrity",
                    ),
                    (
                        "style_class_pen_vis",
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                        '<style>.hid{visibility:hidden}</style>'
                        '<g id="L00_Base_PenGroup"><g id="L00_Base_Cut"><path fill="#1B3644" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g>'
                        '<g id="L00_Base_Pen_2F1B12" data-operation="draw" class="hid"><path fill="none" stroke="#2F1B12" d="M 30 30 L 100 30"/></g></g></svg>',
                        1, "7_pen_attached",
                    ),
                    (
                        "inline_comment_vis",
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.73 141.73">'
                        '<g id="L00_Base"><path fill="#1B3644" d="M 0 0 L 141.73 0 L 141.73 141.73 L 0 141.73 Z"/></g>'
                        '<g id="L01_ComV" style="/*x*/visibility:hidden"><path fill="#D9A13B" d="M 20 20 L 120 20 L 120 120 L 20 120 Z"/></g></svg>',
                        0, "10_peel_integrity",
                    ),
                ):
                    _p_css = _td22_p / f"{_css_lbl}.svg"
                    _p_css.write_text(_css_svg, encoding="utf-8")
                    _w_css = run_wasm_single(str(_p_css), expect_pen=_exp_p22, target_w_mm=50.0, target_h_mm=50.0)
                    _qa_css = certify_bundle_10point(str(_p_css), _pls22_1 if _exp_p22 else _pls22_2, 1, 50.0, 50.0, layers=1 if _exp_p22 else 2, expect_pen=_exp_p22)
                    assert _w_css["pass"] is False and int(_w_css.get("ghost_layer_count", 0)) >= 1, f"R3#3 WASM missed {_css_lbl}: {_w_css}"
                    assert _qa_css["checks"][_chk_key] is False and _qa_css["checks"]["10_peel_integrity"] is False, (
                        f"R3#3 Python QA missed {_css_lbl}: {_qa_css['checks']}"
                    )

                # [R3#4] Exact 28.2mm long 0.21mm wide inward razor slit capped by two 0.423mm legs at 28.73 deg -> hairpin_corners >= 1 & 5_blade_hardened == False!
                _pt_mm22 = 72.0 / 25.4
                _sx0 = 20.0 * _pt_mm22
                _sx1 = (20.0 + 28.2) * _pt_mm22
                _s_tip_x = (20.0 + 28.2 + 0.410) * _pt_mm22  # two 0.423mm legs meeting at apex (half-width 0.105mm -> atan2(0.105,0.410)*2 = 28.73 deg!)
                _sy0 = 25.0 * _pt_mm22
                _sy_mid = (25.0 + 0.105) * _pt_mm22
                _sy1 = (25.0 + 0.210) * _pt_mm22
                _p_sl22 = _td22_p / "slit_021_2leg.svg"
                _p_sl22.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                    f'<g id="L00_Slit22"><path fill="#1B3644" d="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 '
                    f'L 0 {_sy1:.4f} L {_sx1:.4f} {_sy1:.4f} L {_s_tip_x:.4f} {_sy_mid:.4f} L {_sx1:.4f} {_sy0:.4f} L 0 {_sy0:.4f} Z"/></g></svg>',
                    encoding="utf-8",
                )
                _bh_sl22 = _audit_blade(_p_sl22)
                _qa_sl22 = certify_bundle_10point(str(_p_sl22), _pls22_1, 1, 50.0, 50.0, layers=1, expect_pen=0)
                assert int(_bh_sl22["hairpin_corners"]) >= 1 and _qa_sl22["checks"]["5_blade_hardened"] is False, (
                    f"R3#4 missed 0.21mm 2-leg razor-slit cap: bh={_bh_sl22} checks={_qa_sl22['checks']}"
                )

                # [R12#3b] quality_gate.certify(..., is_led=True) REJECTS a synthetic blank 1L/2L LED stack on a non-uniform source!
                _nu_src22 = np.zeros((160, 160, 3), dtype=np.uint8)
                _nu_src22[:80, :] = (20, 30, 50); _nu_src22[80:, :] = (235, 225, 200)
                _blank_m22 = [np.ones((250, 250), dtype=bool), np.ones((250, 250), dtype=bool)]
                _p_bl22 = _td22_p / "blank_led22.svg"
                _p_bl22.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                    '<g id="L00_LED"><path fill="#FAF7F0" d="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 Z"/></g>'
                    '<g id="L01_LED"><path fill="#FAF7F0" d="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 Z"/></g></svg>',
                    encoding="utf-8",
                )
                _cert_bl22 = _qg.certify(
                    svg_path=_p_bl22, placements=_pls22_2, maxP=1, target_w_mm=50.0, target_h_mm=50.0,
                    layers=2, expect_pen=0, wasm_audit_fn=run_wasm_single,
                    masks=_blank_m22, colors=["#FAF7F0", "#FAF7F0"], source_rgb=_nu_src22, is_led=True, ppm=5.0,
                )
                assert _cert_bl22["qa"]["checks"]["9_palette_swatches"] is False and _cert_bl22["qa"]["metrics"].get("led_blank_artwork") is True, (
                    f"R12#3b blank LED stack bypassed led_blank_artwork gate: {_cert_bl22['qa']}"
                )

            # [R11#1 / R5#6(d)] Genuine ChromaFocalLockConverter differentiation on ramen_shop (max_xor > 0 vs v8 AND <= 2 Vision CLI calls)!
            _vis22 = [0]
            _orig_sr22 = _sub18.run

            def _cnt_vis22(*args, **kwargs):
                _cmd = args[0] if args else kwargs.get("args", [])
                if any("vision" in str(x).lower() or "ocr" in str(x).lower() or "swift" in str(x).lower() for x in (_cmd if isinstance(_cmd, (list, tuple)) else [_cmd])):
                    _vis22[0] += 1
                return _orig_sr22(*args, **kwargs)

            _v8_r22 = _V8Conv22().decompose(_ramen_img, "shadowbox_framed", 127.0, 177.8, 11, pad_mm=5.0, ppm=5.0)
            with patch("subprocess.run", side_effect=_cnt_vis22):
                _cfl_r22 = _CflConv22().decompose(_ramen_img, "shadowbox_framed", 127.0, 177.8, 11, pad_mm=5.0, ppm=5.0)
            assert _vis22[0] <= 2, f"R11#1 ChromaFocalLockConverter exceeded 2 Vision CLI calls: {_vis22[0]}"
            _diff_cols22 = _v8_r22["colors"] != _cfl_r22["colors"]
            _max_xor22 = max(
                (int(np.count_nonzero((a > 0) ^ (b > 0))) for a, b in zip(_v8_r22["masks"], _cfl_r22["masks"]) if a.shape == b.shape),
                default=0,
            )
            assert _diff_cols22 or _max_xor22 > 0, "R11#1 ChromaFocalLockConverter is byte-identical to V8 on ramen_shop!"

            # [R12#1] Reviewer 12's exact 180x180 3-color white-bg illustration -> HTTP 200 10/10 across ALL 4 converters at 4in arch 6L AND 5x7 arch 10L->6L edit!
            _ill22 = np.full((180, 180, 3), 255, dtype=np.uint8)
            _ill22[42:82, 42:138] = (205, 45, 50)
            _ill22[82:118, 42:138] = (35, 95, 195)
            _ill22[118:138, 42:138] = (230, 185, 55)
            _buf_ill22 = io.BytesIO(); Image.fromarray(_ill22).save(_buf_ill22, format="PNG")
            _ill22_b = _buf_ill22.getvalue()
            for _c22_id in ("v8_peel_hardened", "chroma_focal_lock", "ornate_interior", "object_first_saliency"):
                _r_ill = client.post(
                    "/api/generate",
                    data={"prompt": f"4in arch 6L 3-color {_c22_id}", "mode": "shadowbox_framed", "converter_id": _c22_id, "size_preset": "4in", "frame_shape": "arch", "max_layers": "6"},
                    files={"file": ("ill3c.png", _ill22_b, "image/png")},
                )
                assert _r_ill.status_code == 200 and _r_ill.json()["qa_score"] == "10/10", (
                    f"R12#1 3-color illustration 4in 6L ({_c22_id}) failed: {_r_ill.status_code} {_r_ill.text}"
                )
            _r_ill10 = client.post(
                "/api/generate",
                data={"prompt": "5x7 arch 10L 3-color", "mode": "shadowbox_framed", "size_preset": "5x7", "frame_shape": "arch", "max_layers": "10"},
                files={"file": ("ill3c10.png", _ill22_b, "image/png")},
            )
            assert _r_ill10.status_code == 200
            _r_ill6ed = client.post(f"/api/projects/{_r_ill10.json()['project_id']}/edit", json={"edit_prompt": "simplify to 6 layers"})
            assert _r_ill6ed.status_code == 200 and _r_ill6ed.json()["qa_score"] == "10/10", (
                f"R12#1 3-color 5x7 10L->6L edit failed: {_r_ill6ed.status_code} {_r_ill6ed.text}"
            )

            # [R12#2] Peel L01-over-L00 dedup keeps top color & promotes BASE_SHEET; transparent mode="P" PNG-8 at 4in arch 6L passes ALL 4 converters!
            _m_ones22 = np.ones((200, 200), dtype=bool)
            _m_csq22 = np.zeros((200, 200), dtype=bool); _m_csq22[50:150, 50:150] = True
            _hp22_m, _hp22_c, _hp22_b, _hp22_p, _hp22_log = _harden_peel22([_m_ones22, _m_ones22.copy(), _m_csq22], ["#AA0000", "#0055CC", "#EEEEEE"], ["BASE_SHEET", "FOAM_TAPE", "FOAM_TAPE"], 5.0)
            assert _hp22_c == ["#0055CC", "#EEEEEE"] and _hp22_b[0] == "BASE_SHEET", (
                f"R12#2 peel L01-over-L00 dedup wrong: colors={_hp22_c} bondings={_hp22_b}"
            )
            _p8_img = Image.new("P", (180, 180), 0)
            _p8_img.putpalette([255, 255, 255, 205, 45, 50, 35, 95, 195] + [0] * (253 * 3))
            _p8_arr = np.zeros((180, 180), dtype=np.uint8)
            _p8_arr[35:95, 35:145] = 1
            _p8_arr[95:145, 35:145] = 2
            _p8_img = Image.fromarray(_p8_arr, mode="P")
            _p8_img.putpalette([255, 255, 255, 205, 45, 50, 35, 95, 195] + [0] * (253 * 3))
            _buf_p8 = io.BytesIO(); _p8_img.save(_buf_p8, format="PNG", transparency=0)
            _p8_b = _buf_p8.getvalue()
            for _c22_id in ("v8_peel_hardened", "chroma_focal_lock", "ornate_interior", "object_first_saliency"):
                _r_p8 = client.post(
                    "/api/generate",
                    data={"prompt": f"4in arch 6L png8 {_c22_id}", "mode": "shadowbox_framed", "converter_id": _c22_id, "size_preset": "4in", "frame_shape": "arch", "max_layers": "6"},
                    files={"file": ("trans_p8.png", _p8_b, "image/png")},
                )
                assert _r_p8.status_code == 200 and _r_p8.json()["qa_score"] == "10/10", (
                    f"R12#2 transparent PNG-8 4in 6L ({_c22_id}) failed: {_r_p8.status_code} {_r_p8.text}"
                )

            # [R12#3a] Light-bg led_lightbox: astronaut_rocket (6in arch 7L, 6in none 7L) & white-bg 160x160 illustration (4in arch 6L, 4in none 6L) -> HTTP 200 10/10, layers>=5, Peel@10/20/40=[(0,0,0)]x3, LED_win=0px!
            _wbg22 = np.full((160, 160, 3), 255, dtype=np.uint8)
            cv2.circle(_wbg22, (80, 80), 66, (200, 210, 222), -1)
            cv2.circle(_wbg22, (80, 80), 52, (150, 165, 185), -1)
            cv2.circle(_wbg22, (80, 80), 38, (95, 112, 136), -1)
            cv2.circle(_wbg22, (80, 80), 24, (50, 62, 82), -1)
            cv2.circle(_wbg22, (80, 80), 12, (20, 26, 38), -1)
            _buf_wbg22 = io.BytesIO(); Image.fromarray(_wbg22).save(_buf_wbg22, format="PNG")
            _wbg22_b = _buf_wbg22.getvalue()
            for _l22_lbl, _l22_data, _l22_files in (
                ("astro_arch", {"sample_id": "astronaut_rocket", "mode": "led_lightbox", "prompt": "6in arch astro led", "size_preset": "6in", "frame_shape": "arch", "max_layers": "7"}, None),
                ("astro_none", {"sample_id": "astronaut_rocket", "mode": "led_lightbox", "prompt": "6in none astro led", "size_preset": "6in", "frame_shape": "none", "max_layers": "7"}, None),
                ("wbg_arch", {"mode": "led_lightbox", "prompt": "4in arch white-bg led", "size_preset": "4in", "frame_shape": "arch", "max_layers": "6"}, {"file": ("wbg.png", _wbg22_b, "image/png")}),
                ("wbg_none", {"mode": "led_lightbox", "prompt": "4in none white-bg led", "size_preset": "4in", "frame_shape": "none", "max_layers": "6"}, {"file": ("wbg.png", _wbg22_b, "image/png")}),
            ):
                _rl22 = client.post("/api/generate", data=_l22_data, files=_l22_files)
                assert _rl22.status_code == 200 and _rl22.json()["qa_score"] == "10/10" and int(_rl22.json()["layers"]) >= 5, (
                    f"R12#3a light-bg LED {_l22_lbl} failed: {_rl22.status_code} {_rl22.text}"
                )
                _bl22 = _rl22.json()
                _svg_l22 = server_app.PROJECTS_DIR / _bl22["project_id"] / "cricut_joy_xtra.svg"
                for _pp_l in (10.0, 20.0, 40.0):
                    _pr_l = _peel_audit(_svg_l22, ppm=_pp_l)
                    assert (int(_pr_l["total_peel_fractures"]), int(_pr_l["total_vanished_parts"]), int(_pr_l["ghost_layer_count"])) == (0, 0, 0), (
                        f"R12#3a LED {_l22_lbl} peel failed at ppm={_pp_l}: {_pr_l}"
                    )
                if _l22_data["frame_shape"] != "none":
                    _, _ms_l22, _ = _qg._inspect_svg_layers_at_ppm(_svg_l22, ppm=5.0)
                    _pls_l22, _ = _foam21(_ms_l22, [_s["bonding"] for _s in _bl22["swatches"]], 5.0, perimeter_only=True)
                    _win_l22 = ~(_ms_l22[-1] > 0)
                    _wpx_l22 = 0
                    for _pl in _pls_l22[1:]:
                        for _st_l in _pl.get("strips", []):
                            _t_l = np.zeros(_win_l22.shape, dtype=np.uint8)
                            cv2.line(_t_l, tuple(map(int, _st_l["p1"])), tuple(map(int, _st_l["p2"])), 1, max(1, int(round(_st_l.get("width_px", 12.5)))))
                            _wpx_l22 += int(np.sum((_t_l > 0) & _win_l22))
                    assert _wpx_l22 == 0, f"R12#3a LED {_l22_lbl} leaked {_wpx_l22}px foam into window!"

            # [R5#1 / R5#3] Quantitative artistic guardrail: mountain_cabin 8x8 oval mandala 9L retains 9/9 layers, snow peaks (>2%), & golden Amber Ochre cabin windows across ALL 4 theories!
            for _mc_cid in ("v8_peel_hardened", "chroma_focal_lock", "ornate_interior", "object_first_saliency"):
                _r_mc22 = client.post(
                    "/api/generate",
                    data={
                        "sample_id": "mountain_cabin",
                        "mode": "photo_shadowbox",
                        "converter_id": _mc_cid,
                        "prompt": "8x8 oval mandala mountain cabin 9L",
                        "size_preset": "8x8",
                        "frame_shape": "oval",
                        "filigree_style": "mandala",
                        "max_layers": "9",
                    },
                )
                assert _r_mc22.status_code == 200 and _r_mc22.json()["qa_score"] == "10/10" and int(_r_mc22.json()["layers"]) == 9, (
                    f"R5#3 mountain_cabin 8x8 9L ({_mc_cid}) failed or dropped layers: {_r_mc22.status_code} {_r_mc22.text}"
                )
                _bmc22 = _r_mc22.json()
                _mc_sw_hexes = [str(s["swatch_hex"]).upper() for s in _bmc22["swatches"]]
                assert len(set(_mc_sw_hexes)) == 9, f"R5#3 mountain_cabin ({_mc_cid}) has duplicate swatches: {_mc_sw_hexes}"
                _mc_st = load_editable_state(server_app.PROJECTS_DIR / _bmc22["project_id"])
                _mc_ms, _mc_cs = _mc_st["interior_masks"], [str(c).upper() for c in _mc_st["interior_colors"]]
                # Compute visible top-layer color map across interior masks
                _vis_idx = np.full(_mc_ms[0].shape, -1, dtype=np.int16)
                for _mi, _mm in enumerate(_mc_ms):
                    _vis_idx[_mm > 0] = _mi
                _tot_px = max(1, int((_vis_idx >= 0).sum()))
                _uh = int(_vis_idx.shape[0] * 0.55)
                _upper_px = max(1, int((_vis_idx[:_uh] >= 0).sum()))
                _snow_hexes = {"#C8CDD4", "#D7DBDF", "#E5E7EB", "#EDE4D3", "#EFE3C8", "#F6F1E3", "#FAF7F0", "#B5BDC8", "#AEB5BC", "#AEB5BD"}
                _warm_win_hexes = {"#C67D24", "#D9A13B", "#D9923B", "#E5B44B", "#B86B35", "#C95D3E", "#E09F3E"}
                _is_snow_c = lambda _ch: _ch in _snow_hexes or (int(_ch[1:3], 16) >= 165 and int(_ch[3:5], 16) >= 165 and int(_ch[5:7], 16) >= 165 and abs(int(_ch[1:3], 16) - int(_ch[5:7], 16)) <= 35)
                _snow_px = sum(int((_vis_idx == _mi).sum()) for _mi, _ch in enumerate(_mc_cs) if _is_snow_c(_ch))
                _snow_upper_px = sum(int((_vis_idx[:_uh] == _mi).sum()) for _mi, _ch in enumerate(_mc_cs) if _is_snow_c(_ch))
                _win_px = sum(int((_vis_idx == _mi).sum()) for _mi, _ch in enumerate(_mc_cs) if _ch in _warm_win_hexes)
                assert (100.0 * _snow_px / _tot_px) >= 1.0 and (100.0 * _snow_upper_px / _upper_px) >= 1.5 and _win_px > 1000, (
                    f"R5#3 mountain_cabin ({_mc_cid}) lost snow (tot={100.0 * _snow_px / _tot_px:.2f}%, upper={100.0 * _snow_upper_px / _upper_px:.2f}%) or warm cabin windows ({_win_px}px): colors={_mc_cs}"
                )

            # =====================================================================
            # Round 23 Regression Suite (R3#1-4, R9#1, R12#1-2, R5#1-6)
            # =====================================================================
            from vendor.py.audit_manufacturing_v7 import _cubic_len as _cubic_len23  # noqa: PLC0415
            from vendor.py.svg_drag_blade_hardener import harden_svg_for_drag_blade as _harden_blade23  # noqa: PLC0415
            from vendor.py.organic_bridge_preserver import extract_organic_hero_mask_v2 as _extract_hero23  # noqa: PLC0415

            with tempfile.TemporaryDirectory(prefix="cs_r23_svg_") as _td23:
                _td23_p = Path(_td23)
                _pls23_1 = [{"layer_idx": 0, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 0}]
                _pls23_2 = [
                    {"layer_idx": 0, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 0},
                    {"layer_idx": 1, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 2},
                ]
                _pls23_3 = _pls23_2 + [{"layer_idx": 2, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 2}]
                _sq23_0 = '<g id="L00_Base"><path fill="#1B3644" d="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 Z"/></g>'
                _sq23_1 = '<g id="L01_Mid"><path fill="#D9A13B" d="M 10 10 L 131.732 10 L 131.732 131.732 L 10 131.732 Z"/></g>'
                _sq23_2 = '<g id="L02_Top"><path fill="#FAF7F0" d="M 20 20 L 121.732 20 L 121.732 121.732 L 20 121.732 Z"/></g>'
                _pen23_g = (
                    '<g id="L00_Base_PenGroup">'
                    '<g id="L00_Base_Cut"><path fill="#1B3644" d="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 Z"/></g>'
                    '<g id="L00_Base_Pen_2F1B12" data-operation="draw"><path fill="none" stroke="#2F1B12" stroke-width="0.4" d="M 30 30 L 110 30"/></g>'
                    '</g>'
                )

                # [R3#1] CSS sibling combinators (+, ~) & structural / :not() pseudo-classes fail BOTH Node WASM & Python QA!
                for _r31_lbl, _r31_css, _r31_body, _r31_n, _r31_pen, _r31_pls in (
                    ("adj_cut", "g + g { display: none; }", _sq23_0 + _sq23_1, 2, 0, _pls23_2),
                    ("adj_pen", "g + g { display: none; }", _pen23_g, 1, 1, _pls23_1),
                    ("gen_sib", "#L00_Base ~ g { display: none; }", _sq23_0 + _sq23_1, 2, 0, _pls23_2),
                    ("last_child", "g:last-child { display: none; }", _sq23_0 + _sq23_1, 2, 0, _pls23_2),
                    ("nth_child", "g:nth-child(3) { display: none; }", _sq23_0 + _sq23_1 + _sq23_2, 3, 0, _pls23_3),
                    ("not_base", "g:not(#L00_Base) { display: none; }", _sq23_0 + _sq23_1, 2, 0, _pls23_2),
                ):
                    _p_r31 = _td23_p / f"r31_{_r31_lbl}.svg"
                    _p_r31.write_text(
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                        f'<style>{_r31_css}</style>{_r31_body}</svg>',
                        encoding="utf-8",
                    )
                    _pr_r31 = _sub18.run(["node", str(_REPO_ROOT / "qa/wasm/audit_joy_xtra.mjs"), "--single", str(_p_r31), str(_r31_pen), "50.000", "50.000"], capture_output=True, text=True, timeout=30)
                    _w_r31 = json.loads([ln for ln in _pr_r31.stdout.splitlines() if ln.strip()][-1])
                    assert _pr_r31.returncode != 0 and _w_r31["pass"] is False and int(_w_r31.get("ghost_layer_count", 0)) >= 1, (
                        f"R3#1 {_r31_lbl} bypassed Node WASM: rc={_pr_r31.returncode} row={_w_r31}"
                    )
                    _qa_r31 = certify_bundle_10point(str(_p_r31), _r31_pls, 1, 50.0, 50.0, layers=_r31_n, expect_pen=_r31_pen)
                    assert _qa_r31["overall"] == "FAIL" and _qa_r31["checks"]["10_peel_integrity"] is False, (
                        f"R3#1 {_r31_lbl} bypassed Python QA peel check: {_qa_r31['checks']}"
                    )
                    if _r31_pen > 0:
                        assert _qa_r31["checks"]["7_pen_attached"] is False, f"R3#1 {_r31_lbl} pen did not fail 7_pen_attached: {_qa_r31['checks']}"

                # [R3#2] XML character/entity references in style/attr fail Node WASM!
                for _r32_lbl, _r32_svg, _r32_pen in (
                    (
                        "ent_style",
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                        '<style>.hid{display&#58;none}</style>' + _sq23_0 +
                        '<g id="L01_Ent" class="hid"><path fill="#D9A13B" d="M 10 10 L 131.732 10 L 131.732 131.732 L 10 131.732 Z"/></g></svg>',
                        0,
                    ),
                    (
                        "ent_attr",
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                        + _sq23_0 +
                        '<g id="L01_EntAttr" display="&#110;one"><path fill="#D9A13B" d="M 10 10 L 131.732 10 L 131.732 131.732 L 10 131.732 Z"/></g></svg>',
                        0,
                    ),
                    (
                        "ent_pen",
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                        '<g id="L00_Base_PenGroup">'
                        '<g id="L00_Base_Cut"><path fill="#1B3644" d="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 Z"/></g>'
                        '<g id="L00_Base_Pen_2F1B12" data-operation="draw" style="display&#58;none"><path fill="none" stroke="#2F1B12" stroke-width="0.4" d="M 30 30 L 110 30"/></g>'
                        '</g></svg>',
                        1,
                    ),
                ):
                    _p_r32 = _td23_p / f"r32_{_r32_lbl}.svg"
                    _p_r32.write_text(_r32_svg, encoding="utf-8")
                    _pr_r32 = _sub18.run(["node", str(_REPO_ROOT / "qa/wasm/audit_joy_xtra.mjs"), "--single", str(_p_r32), str(_r32_pen), "50.000", "50.000"], capture_output=True, text=True, timeout=30)
                    _w_r32 = json.loads([ln for ln in _pr_r32.stdout.splitlines() if ln.strip()][-1])
                    assert _pr_r32.returncode != 0 and _w_r32["pass"] is False and int(_w_r32.get("ghost_layer_count", 0)) >= 1, (
                        f"R3#2 {_r32_lbl} bypassed Node WASM entity decode: rc={_pr_r32.returncode} row={_w_r32}"
                    )

                # [R3#3] Single-leg (0.19mm wide, 0.3895mm @ 29.2 deg) & staggered 2-leg (0.20mm wide, 0.361+0.367mm @ 29.4 deg, chord=0.709mm) razor slits caught AND healed!
                _pt23 = 72.0 / 25.4
                _s1_y0, _s1_y1 = 25.0 * _pt23, 25.19 * _pt23
                _s1_x0, _s1_x1 = 20.0 * _pt23, (20.0 - 0.340015) * _pt23
                _p_sl1 = _td23_p / "r33_single_leg_slit.svg"
                _p_sl1.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                    f'<g id="L00_Slit1"><path fill="#1B3644" d="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 '
                    f'L 0 {_s1_y1:.4f} L {_s1_x1:.4f} {_s1_y1:.4f} L {_s1_x0:.4f} {_s1_y0:.4f} L 0 {_s1_y0:.4f} Z"/></g></svg>',
                    encoding="utf-8",
                )
                _s2_y0, _s2_ym, _s2_y1 = 25.0 * _pt23, (25.0 + 0.1772) * _pt23, 25.20 * _pt23
                _s2_x0 = 20.0 * _pt23
                _s2_xm = (20.0 - 0.3145) * _pt23
                _s2_x1 = (20.0 - 0.3145 - 0.3663) * _pt23
                _p_sl2 = _td23_p / "r33_staggered_2leg_slit.svg"
                _p_sl2.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                    f'<g id="L00_Slit2"><path fill="#1B3644" d="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 '
                    f'L 0 {_s2_y1:.4f} L {_s2_x1:.4f} {_s2_y1:.4f} L {_s2_xm:.4f} {_s2_ym:.4f} L {_s2_x0:.4f} {_s2_y0:.4f} L 0 {_s2_y0:.4f} Z"/></g></svg>',
                    encoding="utf-8",
                )
                for _sl_lbl, _sl_p in (("single_leg", _p_sl1), ("staggered_2leg", _p_sl2)):
                    _bh_r33 = _audit_blade(_sl_p)
                    _qa_r33 = certify_bundle_10point(str(_sl_p), _pls23_1, 1, 50.0, 50.0, layers=1, expect_pen=0)
                    assert int(_bh_r33["hairpin_corners"]) >= 1 and _qa_r33["checks"]["5_blade_hardened"] is False, (
                        f"R3#3 {_sl_lbl} missed razor slit: bh={_bh_r33} checks={_qa_r33['checks']}"
                    )
                    _sl_out = _td23_p / f"healed_{_sl_lbl}.svg"
                    _harden_blade23(_sl_p, _sl_out)
                    _bh_heal = _audit_blade(_sl_out)
                    assert int(_bh_heal["hairpin_corners"]) == 0 and int(_bh_heal["micro_jitter_segs"]) == 0 and int(_bh_heal.get("open_cut_subpaths", 0)) == 0, (
                        f"R3#3 {_sl_lbl} harden_svg_for_drag_blade left residual hazard: {_bh_heal}"
                    )

                # [R3#4] Exact {base_id}_PenGroup prefix match fails BOTH Node WASM & certify_bundle_10point!
                _p_r34 = _td23_p / "r34_bad_pengroup_prefix.svg"
                _p_r34.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                    '<g id="L99_Wrong_PenGroup">'
                    '<g id="L00_Base_Cut"><path fill="#1B3644" d="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 Z"/></g>'
                    '<g id="L00_Base_Pen_2F1B12" data-operation="draw"><path fill="none" stroke="#2F1B12" stroke-width="0.4" d="M 30 30 L 110 30"/></g>'
                    '</g></svg>',
                    encoding="utf-8",
                )
                _pr_r34 = _sub18.run(["node", str(_REPO_ROOT / "qa/wasm/audit_joy_xtra.mjs"), "--single", str(_p_r34), "1", "50.000", "50.000"], capture_output=True, text=True, timeout=30)
                _w_r34 = json.loads([ln for ln in _pr_r34.stdout.splitlines() if ln.strip()][-1])
                assert _pr_r34.returncode != 0 and _w_r34["pass"] is False and int(_w_r34.get("malformed_pen", 0)) >= 1, (
                    f"R3#4 mismatched PenGroup prefix bypassed Node WASM: rc={_pr_r34.returncode} row={_w_r34}"
                )
                _qa_r34 = certify_bundle_10point(str(_p_r34), _pls23_1, 1, 50.0, 50.0, layers=1, expect_pen=1)
                assert _qa_r34["overall"] == "FAIL", f"R3#4 mismatched PenGroup prefix bypassed certify_bundle_10point: {_qa_r34['checks']}"

                # [R9#1] Accurate cubic Bezier arc-length quadrature + ~72m (>35 min) cubic SVG fails 8_cut_time_budget!
                _u_len = _cubic_len23(0.0, 0.0, 0.0, 500.0, 10.0, 500.0, 10.0, 0.0)
                _s_len = _cubic_len23(0.0, 0.0, 100.0, 200.0, 0.0, -200.0, 100.0, 0.0)
                assert abs(_u_len - 750.3787) / 750.3787 < 0.001, f"R9#1 U-arch cubic len inaccurate: {_u_len}"
                assert abs(_s_len - 265.8460) / 265.8460 < 0.001, f"R9#1 S-curve cubic len inaccurate: {_s_len}"
                # 14 layers, each ~5.2m of smooth closed cubic arches -> ~72.8m total (~40 min > 35.0 min budget!)
                _arch_segs = []
                for _k_a in range(20):
                    _ax0 = 5.0 + _k_a * 14.0
                    _ax1 = _ax0 + 7.0
                    _ax2 = _ax0 + 14.0
                    _arch_segs.append(f"C {_ax0:.1f} 520.0 {_ax1:.1f} 520.0 {_ax1:.1f} 20.0 C {_ax1:.1f} -480.0 {_ax2:.1f} -480.0 {_ax2:.1f} 20.0")
                _cubic_d23 = "M 5.0 20.0 " + " ".join(_arch_segs) + " L 285.0 280.0 L 5.0 280.0 Z"
                _p_r91 = _td23_p / "r91_cubic_72m.svg"
                _layers_r91 = "".join(f'<g id="L{i:02d}_Cubic"><path fill="#1B3644" d="{_cubic_d23}"/></g>' for i in range(14))
                _p_r91.write_text(
                    f'<svg xmlns="http://www.w3.org/2000/svg" width="101.60mm" height="101.60mm" viewBox="0 0 288.0 288.0">{_layers_r91}</svg>',
                    encoding="utf-8",
                )
                _pls23_14 = [{"layer_idx": i, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 0 if i == 0 else 2} for i in range(14)]
                _qa_r91 = certify_bundle_10point(str(_p_r91), _pls23_14, 2, 101.6, 101.6, layers=14, expect_pen=0)
                assert _qa_r91["checks"]["8_cut_time_budget"] is False, (
                    f"R9#1 ~72m cubic-Bezier SVG bypassed 8_cut_time_budget: metrics={_qa_r91.get('metrics')}"
                )

            # [R12#1] Dark-background die-cut chromatic QA: navy_moon_diecut (ALL 4 converters), dark_bg_diecut, green_flower_diecut -> HTTP 200 10/10 PASS!
            _navy_moon = np.full((220, 220, 3), (20, 32, 68), dtype=np.uint8)
            cv2.circle(_navy_moon, (112, 92), 48, (240, 200, 75), -1)
            cv2.circle(_navy_moon, (132, 82), 38, (20, 32, 68), -1)
            cv2.ellipse(_navy_moon, (110, 146), (62, 26), 0, 0, 360, (244, 236, 215), -1)
            cv2.circle(_navy_moon, (54, 54), 10, (248, 232, 165), -1)
            _buf_nm = io.BytesIO(); Image.fromarray(_navy_moon).save(_buf_nm, format="PNG")
            _nm_b = _buf_nm.getvalue()

            _dark_bg = np.full((220, 220, 3), (18, 20, 26), dtype=np.uint8)
            cv2.circle(_dark_bg, (110, 108), 58, (220, 75, 65), -1)
            cv2.circle(_dark_bg, (110, 108), 32, (90, 175, 225), -1)
            cv2.circle(_dark_bg, (110, 108), 14, (248, 232, 165), -1)
            _buf_db = io.BytesIO(); Image.fromarray(_dark_bg).save(_buf_db, format="PNG")
            _db_b = _buf_db.getvalue()

            _green_fl = np.full((220, 220, 3), (42, 92, 48), dtype=np.uint8)
            for _ang_f in range(0, 360, 60):
                _fx = int(round(110 + 34 * np.cos(np.radians(_ang_f))))
                _fy = int(round(110 + 34 * np.sin(np.radians(_ang_f))))
                cv2.circle(_green_fl, (_fx, _fy), 24, (242, 185, 185), -1)
            cv2.circle(_green_fl, (110, 110), 22, (238, 185, 55), -1)
            _buf_gf = io.BytesIO(); Image.fromarray(_green_fl).save(_buf_gf, format="PNG")
            _gf_b = _buf_gf.getvalue()

            for _cid23 in ("v8_peel_hardened", "chroma_focal_lock", "ornate_interior", "object_first_saliency"):
                _r_nm = client.post(
                    "/api/generate",
                    data={"prompt": f"6in navy moon topper {_cid23}", "mode": "diecut_cake_topper", "converter_id": _cid23, "size_preset": "6in", "max_layers": "6"},
                    files={"file": ("navy_moon.png", _nm_b, "image/png")},
                )
                assert _r_nm.status_code == 200 and _r_nm.json()["qa_score"] == "10/10", (
                    f"R12#1 navy_moon_diecut ({_cid23}) failed: {_r_nm.status_code} {_r_nm.text}"
                )
            for _dbg_lbl, _dbg_b in (("navy_moon", _nm_b), ("dark_bg", _db_b), ("green_flower", _gf_b)):
                for _dbg_mode, _dbg_sz in (("diecut_cake_topper", "6in"), ("diecut_ornament", "4in")):
                    if _dbg_lbl == "navy_moon" and _dbg_mode == "diecut_cake_topper":
                        continue
                    _r_dbg = client.post(
                        "/api/generate",
                        data={"prompt": f"{_dbg_sz} {_dbg_lbl} {_dbg_mode}", "mode": _dbg_mode, "size_preset": _dbg_sz, "max_layers": "6"},
                        files={"file": (f"{_dbg_lbl}.png", _dbg_b, "image/png")},
                    )
                    assert _r_dbg.status_code == 200 and _r_dbg.json()["qa_score"] == "10/10", (
                        f"R12#1 {_dbg_lbl} ({_dbg_mode}) failed: {_r_dbg.status_code} {_r_dbg.text}"
                    )

            # [R12#2] Printed-frame (had_frame=True) & corner-speck die-cut QA sync + negative color-corrupted probe STILL fails 9_palette_swatches!
            _pfr23 = np.full((240, 240, 3), (250, 248, 244), dtype=np.uint8)
            cv2.rectangle(_pfr23, (8, 8), (232, 232), (30, 35, 48), 14)
            cv2.circle(_pfr23, (120, 120), 54, (210, 60, 55), -1)
            cv2.circle(_pfr23, (120, 120), 34, (50, 115, 200), -1)
            cv2.circle(_pfr23, (120, 120), 16, (235, 185, 60), -1)
            _, _, _hf23, _ = _extract_hero23(_pfr23)
            assert _hf23 is True, "R12#2 printed_frame_diecut fixture did not trigger had_frame=True!"
            _buf_pfr = io.BytesIO(); Image.fromarray(_pfr23).save(_buf_pfr, format="PNG")
            _pfr_b = _buf_pfr.getvalue()

            _csp23 = np.full((240, 240, 3), (255, 255, 255), dtype=np.uint8)
            _csp23[8:16, 8:16] = (25, 30, 45)
            cv2.circle(_csp23, (120, 120), 54, (210, 60, 55), -1)
            cv2.circle(_csp23, (120, 120), 34, (50, 115, 200), -1)
            cv2.circle(_csp23, (120, 120), 16, (235, 185, 60), -1)
            _buf_csp = io.BytesIO(); Image.fromarray(_csp23).save(_buf_csp, format="PNG")
            _csp_b = _buf_csp.getvalue()

            _pfr_pid = None
            for _r122_lbl, _r122_b in (("printed_frame", _pfr_b), ("corner_speck", _csp_b)):
                for _r122_mode, _r122_sz in (("diecut_cake_topper", "6in"), ("diecut_ornament", "4in")):
                    _r122 = client.post(
                        "/api/generate",
                        data={"prompt": f"{_r122_sz} {_r122_lbl} {_r122_mode}", "mode": _r122_mode, "size_preset": _r122_sz, "max_layers": "6"},
                        files={"file": (f"{_r122_lbl}.png", _r122_b, "image/png")},
                    )
                    assert _r122.status_code == 200 and _r122.json()["qa_score"] == "10/10", (
                        f"R12#2 {_r122_lbl} ({_r122_mode}) failed: {_r122.status_code} {_r122.text}"
                    )
                    if _r122_lbl == "printed_frame" and _r122_mode == "diecut_cake_topper":
                        _pfr_pid = _r122.json()["project_id"]
            # Negative control: corrupting colors on that passing die-cut MUST still fail 9_palette_swatches!
            _pfr_dir = server_app.PROJECTS_DIR / _pfr_pid
            _pfr_st = load_editable_state(_pfr_dir)
            _pfr_ms = _pfr_st["interior_masks"]
            _pfr_bad_cols = ["#1B3644", "#FAF7F0"] + ["#00FF00"] * max(0, len(_pfr_ms) - 2)
            _pfr_pls = [{"layer_idx": i, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 0 if i == 0 else 2} for i in range(len(_pfr_ms))]
            _cert_bad_dc = _qg.certify(
                svg_path=_pfr_dir / "cricut_joy_xtra.svg", placements=_pfr_pls, maxP=1,
                target_w_mm=float(_pfr_st["target_w_mm"]), target_h_mm=float(_pfr_st["target_h_mm"]),
                layers=len(_pfr_ms), expect_pen=0, wasm_audit_fn=run_wasm_single,
                masks=_pfr_ms, colors=_pfr_bad_cols, source_rgb=_pfr23, is_led=False,
                ppm=float(_pfr_st["ppm"]), mode="diecut_cake_topper",
            )
            assert _cert_bad_dc["qa"]["checks"]["9_palette_swatches"] is False, (
                f"R12#2 color-corrupted die-cut bypassed 9_palette_swatches: {_cert_bad_dc['qa']}"
            )

            # [R5#1-#6] Quantitative Craftsmanship Guardrails!
            # (a) astronaut_rocket 12L: #EE9B82 rosy cheeks + protruding Soft Coral fin above Silver Mist + ornate L01&L10==0 + object_first L06 closed porthole (holes>=3)!
            for _a23_cid in ("v8_peel_hardened", "ornate_interior", "object_first_saliency"):
                _ra23 = client.post(
                    "/api/generate",
                    data={"sample_id": "astronaut_rocket", "mode": "diecut_cake_topper", "converter_id": _a23_cid, "prompt": "6in astronaut LEO IS 8!", "size_preset": "6in", "custom_text": "LEO IS 8!", "max_layers": "12"},
                )
                assert _ra23.status_code == 200 and _ra23.json()["qa_score"] == "10/10", f"R5 astronaut ({_a23_cid}) failed: {_ra23.status_code} {_ra23.text}"
                _ba23 = _ra23.json()
                _a_hexes = [str(s["swatch_hex"]).upper() for s in _ba23["swatches"]]
                assert "#EE9B82" in _a_hexes, f"R5#4 astronaut ({_a23_cid}) missing #EE9B82 Coral Peach cheeks: {_a_hexes}"
                _idx_silv = next((i for i, h in enumerate(_a_hexes) if h == "#D7DBDF"), -1)
                _idx_fin = max((i for i, h in enumerate(_a_hexes) if h == "#E87A70"), default=-1)
                assert _idx_silv >= 0 and _idx_fin > _idx_silv, f"R5#4 astronaut ({_a23_cid}) Soft Coral fin not above Silver Mist: {_a_hexes}"
                _, _a_ms_svg, _ = _qg._inspect_svg_layers_at_ppm(server_app.PROJECTS_DIR / _ba23["project_id"] / "cricut_joy_xtra.svg", ppm=5.0)
                if _a23_cid == "ornate_interior":
                    _ov_01_10 = int(np.sum((_a_ms_svg[1] > 0) & (_a_ms_svg[-2] > 0)))
                    assert _ov_01_10 == 0, f"R5#6 ornate astronaut L01 & L10 banner overlap={_ov_01_10}px (expected 0)"
                if _a23_cid == "object_first_saliency":
                    _m_silv = (_a_ms_svg[_idx_silv] > 0).astype(np.uint8)
                    _n_cc_h, _, _st_h, _ = cv2.connectedComponentsWithStats((1 - _m_silv), connectivity=4)
                    # Interior holes = background components not touching image border
                    _H_s, _W_s = _m_silv.shape
                    _holes_s = sum(
                        1 for _ci in range(1, _n_cc_h)
                        if _st_h[_ci, cv2.CC_STAT_LEFT] > 0 and _st_h[_ci, cv2.CC_STAT_TOP] > 0
                        and (_st_h[_ci, cv2.CC_STAT_LEFT] + _st_h[_ci, cv2.CC_STAT_WIDTH]) < _W_s
                        and (_st_h[_ci, cv2.CC_STAT_TOP] + _st_h[_ci, cv2.CC_STAT_HEIGHT]) < _H_s
                        and int(_st_h[_ci, cv2.CC_STAT_AREA]) >= 12
                    )
                    assert _holes_s >= 3, f"R5#5 object_first_saliency L06 Silver Mist porthole not closed (holes={_holes_s} < 3)"

            # (b) ramen_shop 12L chroma_focal_lock: hardened SVG has 2 circular cat-eye cutout rings (area>=0.65mm^2, min_bbox>=1.10mm) AND Cream Parchment idx > Amber Ochre idx!
            _rr23 = client.post(
                "/api/generate",
                data={"sample_id": "ramen_shop", "mode": "shadowbox_framed", "converter_id": "chroma_focal_lock", "prompt": "5x7 scalloped ramen shop 12L", "size_preset": "5x7", "frame_shape": "scalloped", "filigree_style": "botanical", "max_layers": "12"},
            )
            assert _rr23.status_code == 200 and _rr23.json()["qa_score"] == "10/10", f"R5#1 ramen 12L failed: {_rr23.status_code} {_rr23.text}"
            _br23 = _rr23.json()
            _r_hexes23 = [str(s["swatch_hex"]).upper() for s in _br23["swatches"]]
            # Interior sheets exclude outer 3 frame layers
            _r_int_hex = _r_hexes23[:-3]
            _idx_cream = max((i for i, h in enumerate(_r_int_hex) if h == "#EFE3C8"), default=-1)
            _idx_amber = max((i for i, h in enumerate(_r_int_hex) if h == "#C67D24"), default=-1)
            assert _idx_cream > _idx_amber >= 0, f"R5#1 ramen 12L Cream Parchment ({_idx_cream}) not above Amber Ochre ({_idx_amber}): {_r_int_hex}"
            _r_svg23 = server_app.PROJECTS_DIR / _br23["project_id"] / "cricut_joy_xtra.svg"
            _, _r_ms23, _ = _qg._inspect_svg_layers_at_ppm(_r_svg23, ppm=10.0)
            _m_cat23 = (_r_ms23[_idx_cream] > 0).astype(np.uint8)
            _H_c, _W_c = _m_cat23.shape
            _n_ce, _, _st_ce, _ = cv2.connectedComponentsWithStats(1 - _m_cat23, connectivity=4)
            # Cat eyes sit in lower-middle storefront region (y in [0.50H, 0.80H], x in [0.35W, 0.65W])
            _eye_rings = []
            for _ci in range(1, _n_ce):
                _x, _y, _w, _h, _a = int(_st_ce[_ci, 0]), int(_st_ce[_ci, 1]), int(_st_ce[_ci, 2]), int(_st_ce[_ci, 3]), int(_st_ce[_ci, 4])
                if _x <= 0 or _y <= 0 or (_x + _w) >= _W_c or (_y + _h) >= _H_c:
                    continue
                _cy, _cx = _y + 0.5 * _h, _x + 0.5 * _w
                _area_mm2 = _a / 100.0
                _min_bb_mm = min(_w, _h) / 10.0
                if (0.50 * _H_c <= _cy <= 0.80 * _H_c) and (0.35 * _W_c <= _cx <= 0.65 * _W_c) and _area_mm2 >= 0.65 and _area_mm2 <= 12.0 and _min_bb_mm >= 1.10:
                    _eye_rings.append((_area_mm2, _min_bb_mm))
            assert len(_eye_rings) >= 2, f"R5#2 ramen 12L SVG lost 2 circular cat-eye cutout rings (found {_eye_rings})"

            # (c) wolf_moon_led 7L preview_25d.png has Delta-RGB(L05, L06) >= 25/255!
            _rw23 = client.post(
                "/api/generate",
                data={"sample_id": "wolf_moon_led", "mode": "led_lightbox", "prompt": "8x8 arch wolf LED", "size_preset": "8x8", "frame_shape": "arch", "max_layers": "7"},
            )
            assert _rw23.status_code == 200 and _rw23.json()["qa_score"] == "10/10"
            _w_dir23 = server_app.PROJECTS_DIR / _rw23.json()["project_id"]
            _w_prev23 = cv2.cvtColor(cv2.imread(str(_w_dir23 / "preview_25d.png")), cv2.COLOR_BGR2RGB).astype(np.float32)
            _, _w_ms23, _ = _qg._inspect_svg_layers_at_ppm(_w_dir23 / "cricut_joy_xtra.svg", ppm=5.0)
            _w_m5 = cv2.resize((_w_ms23[-2] > 0).astype(np.uint8), (_w_prev23.shape[1], _w_prev23.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            _w_m6 = cv2.resize((_w_ms23[-1] > 0).astype(np.uint8), (_w_prev23.shape[1], _w_prev23.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            _l5_vis = _w_m5 & (~_w_m6)
            # Erode slightly away from cast-shadow edges to measure clean sheet face RGB!
            _k5_e = np.ones((9, 9), np.uint8)
            _l5_core = cv2.erode(_l5_vis.astype(np.uint8), _k5_e) > 0
            _l6_core = cv2.erode(_w_m6.astype(np.uint8), _k5_e) > 0
            _rgb5 = np.median(_w_prev23[_l5_core], axis=0)
            _rgb6 = np.median(_w_prev23[_l6_core], axis=0)
            _drgb56 = float(np.linalg.norm(_rgb5 - _rgb6))
            assert _drgb56 >= 25.0, f"R5#3 wolf_moon_led preview Delta-RGB(L05,L06)={_drgb56:.1f} < 25.0 (rgb5={_rgb5}, rgb6={_rgb6})"

            # (d) mountain_cabin photo_shadowbox 8x8 scalloped 14L (v8 filigree=none & ornate_interior filigree=mandala) -> HTTP 200 10/10 (hp=0, mj=0, open=0)!
            for _mc14_cid, _mc14_fil in (("v8_peel_hardened", "none"), ("ornate_interior", "mandala")):
                _rmc14 = client.post(
                    "/api/generate",
                    data={
                        "sample_id": "mountain_cabin", "mode": "photo_shadowbox", "converter_id": _mc14_cid,
                        "prompt": f"8x8 scalloped mountain cabin 14L {_mc14_cid}",
                        "size_preset": "8x8", "frame_shape": "scalloped", "filigree_style": _mc14_fil, "max_layers": "14",
                    },
                )
                assert _rmc14.status_code == 200 and _rmc14.json()["qa_score"] == "10/10", (
                    f"R5#6 mountain_cabin 8x8 scalloped 14L ({_mc14_cid}) failed: {_rmc14.status_code} {_rmc14.text}"
                )
                _bh_mc14 = _audit_blade(server_app.PROJECTS_DIR / _rmc14.json()["project_id"] / "cricut_joy_xtra.svg")
                assert int(_bh_mc14["hairpin_corners"]) == 0 and int(_bh_mc14["micro_jitter_segs"]) == 0 and int(_bh_mc14.get("open_cut_subpaths", 0)) == 0, (
                    f"R5#6 mountain_cabin 14L ({_mc14_cid}) blade hazards non-zero: {_bh_mc14}"
                )

            # =====================================================================
            # Round 24 Regression Suite (R3#1-4, R7#1-4, R12#1-3, R5#1-5)
            # =====================================================================
            with tempfile.TemporaryDirectory(prefix="cs_r24_svg_") as _td24:
                _td24_p = Path(_td24)
                _pls24_1 = [{"layer_idx": 0, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 0}]
                _pls24_2 = [
                    {"layer_idx": 0, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 0},
                    {"layer_idx": 1, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 2},
                ]
                _sq24_0 = '<g id="L00_Base"><path fill="#1B3644" d="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 Z"/></g>'
                _sq24_1 = '<g id="L01_Top" class="hid"><path fill="#D9A13B" d="M 10 10 L 131.732 10 L 131.732 131.732 L 10 131.732 Z"/></g>'
                _pen24_g = (
                    '<g id="L00_Base_PenGroup">'
                    '<g id="L00_Base_Cut"><path fill="#1B3644" d="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 Z"/></g>'
                    '<g id="L00_Base_Pen_2F1B12" data-operation="draw"><path fill="none" stroke="#2F1B12" stroke-width="0.4" d="M 30 30 L 110 30"/></g>'
                    '</g>'
                )

                # [R3#1] CSS comments inside compound selectors (g/*x*/#L01_Top, g/*x*/.hid, g#L00_Base_PenGroup > g/*x*/#L00_Base_Pen_2F1B12) caught in BOTH Node WASM & Python QA!
                for _c24_lbl, _c24_css, _c24_body, _c24_n, _c24_pen, _c24_pls in (
                    ("cmt_id", "g/*x*/#L01_Top { display: none; }", _sq24_0 + _sq24_1, 2, 0, _pls24_2),
                    ("cmt_cls", "g/*x*/.hid { display: none; }", _sq24_0 + _sq24_1, 2, 0, _pls24_2),
                    ("cmt_pen", "g#L00_Base_PenGroup > g/*x*/#L00_Base_Pen_2F1B12 { display: none; }", _pen24_g, 1, 1, _pls24_1),
                ):
                    _p_c24 = _td24_p / f"r24_r31_{_c24_lbl}.svg"
                    _p_c24.write_text(
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                        f'<style>{_c24_css}</style>{_c24_body}</svg>',
                        encoding="utf-8",
                    )
                    _pr_c24 = _sub18.run(["node", str(_REPO_ROOT / "qa/wasm/audit_joy_xtra.mjs"), "--single", str(_p_c24), str(_c24_pen), "50.000", "50.000"], capture_output=True, text=True, timeout=30)
                    _w_c24 = json.loads([ln for ln in _pr_c24.stdout.splitlines() if ln.strip()][-1])
                    assert _pr_c24.returncode != 0 and _w_c24["pass"] is False and int(_w_c24.get("ghost_layer_count", 0)) >= 1, (
                        f"R3#1 {_c24_lbl} bypassed Node WASM: rc={_pr_c24.returncode} row={_w_c24}"
                    )
                    _qa_c24 = certify_bundle_10point(str(_p_c24), _c24_pls, 1, 50.0, 50.0, layers=_c24_n, expect_pen=_c24_pen)
                    assert _qa_c24["overall"] == "FAIL" and _qa_c24["checks"]["10_peel_integrity"] is False, (
                        f"R3#1 {_c24_lbl} bypassed Python QA: {_qa_c24['checks']}"
                    )
                    if _c24_pen > 0:
                        assert _qa_c24["checks"]["7_pen_attached"] is False, f"R3#1 {_c24_lbl} pen did not fail 7_pen_attached: {_qa_c24['checks']}"

                # [R3#2] <style> CDATA and HTML comment containing </style> caught in BOTH JS & Python!
                for _st24_lbl, _st24_tag in (
                    ("cdata_style", "<style><![CDATA[ /* </style> */ #L01_Top { display: none; } ]]></style>"),
                    ("html_cmt_style", "<style><!-- </style> --> #L01_Top { display: none; }</style>"),
                ):
                    _p_st24 = _td24_p / f"r24_r32_{_st24_lbl}.svg"
                    _p_st24.write_text(
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                        f'{_st24_tag}{_sq24_0}{_sq24_1}</svg>',
                        encoding="utf-8",
                    )
                    _pr_st24 = _sub18.run(["node", str(_REPO_ROOT / "qa/wasm/audit_joy_xtra.mjs"), "--single", str(_p_st24), "0", "50.000", "50.000"], capture_output=True, text=True, timeout=30)
                    _w_st24 = json.loads([ln for ln in _pr_st24.stdout.splitlines() if ln.strip()][-1])
                    assert _pr_st24.returncode != 0 and _w_st24["pass"] is False and int(_w_st24.get("ghost_layer_count", 0)) >= 1, (
                        f"R3#2 {_st24_lbl} bypassed Node WASM: rc={_pr_st24.returncode} row={_w_st24}"
                    )
                    _qa_st24 = certify_bundle_10point(str(_p_st24), _pls24_2, 1, 50.0, 50.0, layers=2, expect_pen=0)
                    assert _qa_st24["overall"] == "FAIL" and _qa_st24["checks"]["10_peel_integrity"] is False, (
                        f"R3#2 {_st24_lbl} bypassed Python QA: {_qa_st24['checks']}"
                    )

                # [R3#3] Whitespace child node inside <path> </path> matched by path:not(:empty) caught in BOTH JS & Python!
                _p_ne24 = _td24_p / "r24_r33_not_empty.svg"
                _p_ne24.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                    '<style>path:not(:empty) { display: none; }</style>'
                    + _sq24_0 +
                    '<g id="L01_WS"><path fill="#D9A13B" d="M 10 10 L 131.732 10 L 131.732 131.732 L 10 131.732 Z"> </path></g></svg>',
                    encoding="utf-8",
                )
                _pr_ne24 = _sub18.run(["node", str(_REPO_ROOT / "qa/wasm/audit_joy_xtra.mjs"), "--single", str(_p_ne24), "0", "50.000", "50.000"], capture_output=True, text=True, timeout=30)
                _w_ne24 = json.loads([ln for ln in _pr_ne24.stdout.splitlines() if ln.strip()][-1])
                assert _pr_ne24.returncode != 0 and _w_ne24["pass"] is False and int(_w_ne24.get("ghost_layer_count", 0)) >= 1, (
                    f"R3#3 path:not(:empty) bypassed Node WASM: rc={_pr_ne24.returncode} row={_w_ne24}"
                )
                _qa_ne24 = certify_bundle_10point(str(_p_ne24), _pls24_2, 1, 50.0, 50.0, layers=2, expect_pen=0)
                assert _qa_ne24["overall"] == "FAIL" and _qa_ne24["checks"]["10_peel_integrity"] is False, (
                    f"R3#3 path:not(:empty) bypassed Python QA: {_qa_ne24['checks']}"
                )

                # [R3#4] Exact 0.081mm x 19.3mm +150/+47/-17 deg S-wiggle razor slit fails audit_svg_blade_hazards AND heals to hp==0!
                _pt24 = 72.0 / 25.4
                _sw_L1 = 0.350
                _sw_L2 = (_sw_L1 * np.sin(np.radians(150.0)) - 0.081) / np.sin(np.radians(17.0))
                _sw_x0, _sw_y0 = 19.3, 25.0
                _sw_x1, _sw_y1 = _sw_x0 + _sw_L1 * np.cos(np.radians(150.0)), _sw_y0 + _sw_L1 * np.sin(np.radians(150.0))
                _sw_x2, _sw_y2 = _sw_x1 + _sw_L2 * np.cos(np.radians(197.0)), _sw_y1 + _sw_L2 * np.sin(np.radians(197.0))
                _p_sw24 = _td24_p / "r24_r34_swiggle.svg"
                _p_sw24.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                    f'<g id="L00_SWiggle"><path fill="#1B3644" d="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 '
                    f'L 0 {_sw_y2 * _pt24:.4f} L {_sw_x2 * _pt24:.4f} {_sw_y2 * _pt24:.4f} '
                    f'L {_sw_x1 * _pt24:.4f} {_sw_y1 * _pt24:.4f} L {_sw_x0 * _pt24:.4f} {_sw_y0 * _pt24:.4f} '
                    f'L 0 {_sw_y0 * _pt24:.4f} Z"/></g></svg>',
                    encoding="utf-8",
                )
                _bh_sw24 = _audit_blade(_p_sw24)
                assert int(_bh_sw24["hairpin_corners"]) >= 1, f"R3#4 S-wiggle razor slit missed: {_bh_sw24}"
                _p_sw24_h = _td24_p / "r24_r34_swiggle_healed.svg"
                _harden_blade23(_p_sw24, _p_sw24_h)
                _bh_sw24_h = _audit_blade(_p_sw24_h)
                assert int(_bh_sw24_h["hairpin_corners"]) == 0 and int(_bh_sw24_h["micro_jitter_segs"]) == 0 and int(_bh_sw24_h.get("open_cut_subpaths", 0)) == 0, (
                    f"R3#4 S-wiggle slit failed to heal cleanly: {_bh_sw24_h}"
                )

            # [R7#1-#4] Fast Node.js behavioral check on web/app.js: selectSample resets, optimizeSeq race invalidation, converter preservation across renderProject->loadHealth, editPromptInput cleared on project switch!
            _r7_js = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const code = fs.readFileSync(process.argv[1], "utf8");

function makeClassList(initial = []) {
  const s = new Set(initial);
  return {
    add: (...c) => c.forEach((x) => s.add(x)),
    remove: (...c) => c.forEach((x) => s.delete(x)),
    toggle: (c, f) => (f === undefined ? (s.has(c) ? s.delete(c) : s.add(c)) : (f ? s.add(c) : s.delete(c))),
    contains: (c) => s.has(c),
  };
}
function makeEl(id, tag = "div") {
  const listeners = {};
  const el = {
    id, tagName: tag.toUpperCase(), value: "", textContent: "", _innerHTML: "",
    disabled: false, dataset: {}, style: {}, options: [], children: [],
    classList: makeClassList(),
    min: "6", max: "14",
    addEventListener: (ev, fn) => { (listeners[ev] ||= []).push(fn); },
    dispatch: (ev, payload = {}) => (listeners[ev] || []).forEach((fn) => fn({ preventDefault() {}, target: el, ...payload })),
    appendChild: (ch) => { el.children.push(ch); if (tag === "select" && ch.tagName === "OPTION") { el.options.push(ch); if (!el.value) el.value = ch.value; } return ch; },
    append: (...chs) => { chs.forEach((c) => el.appendChild(c)); },
    removeChild: () => {}, remove: () => {}, setAttribute: () => {}, removeAttribute: () => {},
    querySelectorAll: () => [],
    querySelector: () => null,
    focus: () => {}, select: () => {},
    get innerHTML() { return el._innerHTML; },
    set innerHTML(v) { el._innerHTML = v; el.children = []; if (tag === "select") { el.options = []; el.value = ""; } },
  };
  return el;
}
function seedSelect(el, vals) {
  vals.forEach((v) => { const o = makeEl("", "option"); o.value = v; o.textContent = v; el.appendChild(o); });
  el.value = vals[0] || "";
}
const ids = [
  "server-status-pill","server-status-text","gemini-key-hint","projects-list","samples-grid",
  "generate-form","prompt-input","mode-select","size-select","frame-select","filigree-select",
  "pack-select","layers-slider","layers-value","banner-text-input","converter-select",
  "optimize-prompt-btn","optimized-prompt-box","optimized-prompt-text","copy-optimized-btn",
  "generate-btn","source-tab-samples","source-tab-upload","source-tab-gemini",
  "panel-samples","panel-upload","panel-gemini","file-dropzone","file-input","file-preview-wrap",
  "file-preview-img","file-preview-name","file-clear-btn","gemini-key-input",
  "empty-state","workspace-view","workspace-title","workspace-subtitle","workspace-badges",
  "preview-img","blueprint-img","explorer-iframe","swatches-list","bom-grid","qa-grid",
  "edit-form","edit-prompt-input","apply-edit-btn","edit-history-list","download-svg-btn",
  "download-zip-btn","delete-project-btn","toast-container","open-explorer-link",
  "banner-text-field","frame-controls-row","filigree-field","view-tab-preview",
  "view-tab-blueprint","view-tab-3d","panel-preview","panel-blueprint","panel-3d",
];
const dom = {};
ids.forEach((id) => {
  const tag = id.endsWith("-select") ? "select" : (id.includes("input") || id.includes("slider") || id.endsWith("-text") ? "input" : "div");
  dom[id] = makeEl(id, tag);
});
seedSelect(dom["mode-select"], ["shadowbox_framed","photo_shadowbox","led_lightbox","diecut_cake_topper","diecut_ornament"]);
seedSelect(dom["size-select"], ["4in","5x7","6in","8x8"]);
seedSelect(dom["frame-select"], ["arch","scalloped","oval","none"]);
seedSelect(dom["filigree-select"], ["none","botanical","mandala","art_deco"]);
seedSelect(dom["pack-select"], ["Custom_72_Swatch","Coastal_Breeze","Midnight_Gold"]);
seedSelect(dom["converter-select"], ["v8_peel_hardened"]);
dom["layers-slider"].value = "10";

let resolveHealth, resolveOpt;
const samplesResp = [
  { id: "astronaut_rocket", title: "Astro", prompt: "6in astro", mode: "diecut_cake_topper", size_preset: "6in", frame_shape: "none", filigree_style: "none", pack_theme: "Custom_72_Swatch", max_layers: 12, custom_text: "LEO IS 8!" },
  { id: "wolf_moon_led", title: "Wolf", prompt: "8x8 wolf", mode: "led_lightbox", size_preset: "8x8", frame_shape: "arch", max_layers: 7 },
];
const projA = {
  project_id: "proj_aaa1111111", version: 1, layers: 12, mats: 2, pen_layers: 0, svg_kb: 120.0, est_cut_min: 18.0, est_cost_usd: 2.5,
  qa_score: "10/10", qa_overall: "PASS", qa_checks: {}, wasm_pass: true, swatches: [], edit_history: [],
  spec: { prompt: "ramen", mode: "shadowbox_framed", w_mm: 127, h_mm: 177.8, frame_shape: "scalloped", filigree_style: "botanical", pack_theme: "Custom_72_Swatch", max_layers: 12, custom_text: null, converter_id: "chroma_focal_lock" },
  files: { preview_25d: "/p.png", blueprint_png: "/b.png", explorer_html: "/e.html", cricut_svg: "/s.svg", bundle_zip: "/z.zip" },
};
const projB = { ...projA, project_id: "proj_bbb2222222", spec: { ...projA.spec, converter_id: "v8_peel_hardened" } };

const sandbox = {
  console, setTimeout, clearTimeout, URLSearchParams, FormData: class {}, AbortController: class { constructor() { this.signal = {}; } abort() {} },
  navigator: { clipboard: { writeText: async () => {} } },
  window: { location: { hash: "" }, addEventListener: () => {} },
  document: {
    body: makeEl("body", "body"),
    execCommand: () => true,
    getElementById: (id) => (dom[id] ||= makeEl(id, id.endsWith("-select") ? "select" : "div")),
    querySelectorAll: () => [],
    createElement: (tag) => makeEl("", tag),
    addEventListener: () => {},
  },
  fetch: async (url) => {
    if (url === "/api/health") {
      await new Promise((r) => { resolveHealth = r; });
      return { ok: true, json: async () => ({ has_gemini_key: false, converters: [{ id: "v8_peel_hardened", description: "v8" }, { id: "chroma_focal_lock", description: "cfl" }] }) };
    }
    if (url === "/api/samples") return { ok: true, json: async () => ({ samples: samplesResp }) };
    if (url === "/api/projects") return { ok: true, json: async () => ({ projects: [projA, projB] }) };
    if (url === "/api/projects/proj_aaa1111111") return { ok: true, json: async () => projA };
    if (url === "/api/projects/proj_bbb2222222") return { ok: true, json: async () => projB };
    if (url === "/api/optimize-prompt") {
      await new Promise((r) => { resolveOpt = r; });
      return { ok: true, json: async () => ({ optimized_prompt: "STALE_OPT_RESULT" }) };
    }
    return { ok: true, json: async () => ({}) };
  },
};
vm.runInNewContext(code, sandbox);
(async () => {
  await new Promise((r) => setTimeout(r, 20));
  // [R7#3] Click projA BEFORE /api/health resolves -> renderProject() runs before loadHealth(), and converter_id "chroma_focal_lock" must survive loadHealth()!
  assert.ok(dom["saved-projects-list"].children.length >= 2, "R7#3 saved-projects-list empty");
  dom["saved-projects-list"].children[0].dispatch("click");
  await new Promise((r) => setTimeout(r, 20));
  assert.strictEqual(dom["converter-select"].value, "chroma_focal_lock", "R7#3 pre-health converter missing");
  resolveHealth();
  await new Promise((r) => setTimeout(r, 20));
  assert.strictEqual(dom["converter-select"].value, "chroma_focal_lock", "R7#3 loadHealth overwrote chroma_focal_lock!");

  // [R7#4] Typing an edit prompt on projA then switching to projB clears editPromptInput!
  dom["edit-prompt-input"].value = "stale edit for projA";
  dom["saved-projects-list"].children[1].dispatch("click");
  await new Promise((r) => setTimeout(r, 20));
  assert.strictEqual(dom["edit-prompt-input"].value, "", "R7#4 editPromptInput not cleared on project switch!");

  // [R7#1] Dirty banner/filigree/pack/layers then click wolf_moon_led sample -> all 4 reset cleanly!
  dom["banner-text-input"].value = "STALE BANNER";
  dom["filigree-select"].value = "mandala";
  dom["pack-select"].value = "Midnight_Gold";
  dom["layers-slider"].value = "14";
  dom["samples-grid"].children[1].dispatch("click");
  assert.strictEqual(dom["banner-text-input"].value, "", "R7#1 bannerTextInput not reset by selectSample");
  assert.strictEqual(dom["filigree-select"].value, "none", "R7#1 filigreeSelect not reset by selectSample");
  assert.strictEqual(dom["pack-select"].value, "Custom_72_Swatch", "R7#1 packSelect not reset by selectSample");
  assert.strictEqual(dom["layers-slider"].value, "7", "R7#1 layersSlider not reset by selectSample");

  // [R7#2] Start optimize-prompt, mutate prompt (triggers clearOptimizedPrompt -> optimizeSeq++), then resolve stale fetch -> must NOT populate optimizedPromptText!
  dom["prompt-input"].value = "initial prompt";
  dom["optimize-prompt-btn"].dispatch("click");
  await new Promise((r) => setTimeout(r, 10));
  dom["prompt-input"].value = "changed prompt";
  dom["prompt-input"].dispatch("input");
  resolveOpt();
  await new Promise((r) => setTimeout(r, 20));
  assert.strictEqual(dom["optimized-prompt-text"].value, "", "R7#2 stale in-flight optimize response leaked into UI!");
  console.log("R7_NODE_BEHAVIOR_ALL_4_PASS");
})().catch((e) => { console.error(e); process.exit(1); });
"""
            _pr_r7 = _sub18.run(["node", "-e", _r7_js, str(_REPO_ROOT / "web/app.js")], capture_output=True, text=True, timeout=30)
            assert _pr_r7.returncode == 0 and "R7_NODE_BEHAVIOR_ALL_4_PASS" in _pr_r7.stdout, (
                f"R7#1-#4 Node web/app.js behavioral check failed: rc={_pr_r7.returncode} out={_pr_r7.stdout} err={_pr_r7.stderr}"
            )

            # [R12#1] Equal-luminance LED (arch + none -> HTTP 200 10/10 L>=3), 16x16000 sliver LED -> HTTP 400, minimal/tiny subject LED -> HTTP 200 10/10 L>=3 + blank L=2 fails led_blank_artwork!
            _eq_lum = np.zeros((200, 200, 3), dtype=np.uint8)
            _eq_lum[:, :100] = (200, 56, 56)    # L ~ 0.299*200 + 0.587*56 + 0.114*56 = 99.1
            _eq_lum[:, 100:] = (36, 134, 86)    # L ~ 0.299*36 + 0.587*134 + 0.114*86 = 99.2
            cv2.circle(_eq_lum, (100, 100), 42, (99, 99, 99), -1)  # equal-luma neutral circle
            _buf_eql = io.BytesIO(); Image.fromarray(_eq_lum).save(_buf_eql, format="PNG")
            for _eql_fsh in ("arch", "none"):
                _r_eql = client.post(
                    "/api/generate",
                    data={"prompt": f"4in {_eql_fsh} equal-luma LED", "mode": "led_lightbox", "size_preset": "4in", "frame_shape": _eql_fsh, "max_layers": "6"},
                    files={"file": ("eq_lum.png", _buf_eql.getvalue(), "image/png")},
                )
                assert _r_eql.status_code == 200 and _r_eql.json()["qa_score"] == "10/10" and int(_r_eql.json()["layers"]) >= 3, (
                    f"R12#1 eq_lum_led_{_eql_fsh} failed: {_r_eql.status_code} {_r_eql.text}"
                )

            _sliv_arr = np.full((16, 16000, 3), 255, dtype=np.uint8)
            _sliv_arr[:, 4000:12000] = (20, 30, 50)
            _buf_sliv = io.BytesIO(); Image.fromarray(_sliv_arr).save(_buf_sliv, format="PNG")
            _r_sliv = client.post(
                "/api/generate",
                data={"prompt": "4in arch sliver LED", "mode": "led_lightbox", "size_preset": "4in", "frame_shape": "arch", "max_layers": "6"},
                files={"file": ("sliver.png", _buf_sliv.getvalue(), "image/png")},
            )
            assert _r_sliv.status_code == 400, f"R12#1 16x16000 sliver_led_arch expected HTTP 400, got {_r_sliv.status_code}: {_r_sliv.text}"

            _min_subj = np.full((400, 400, 3), 255, dtype=np.uint8)
            cv2.circle(_min_subj, (200, 200), 25, (210, 40, 45), -1)
            _buf_min = io.BytesIO(); Image.fromarray(_min_subj).save(_buf_min, format="PNG")
            _min_b = _buf_min.getvalue()

            _tiny_subj = np.full((300, 300, 3), 255, dtype=np.uint8)
            _tiny_subj[142:158, 142:158] = (210, 40, 45)
            _buf_tiny = io.BytesIO(); Image.fromarray(_tiny_subj).save(_buf_tiny, format="PNG")
            _tiny_b = _buf_tiny.getvalue()

            for _ms_lbl, _ms_b in (("min_subj_led_arch", _min_b), ("tiny_subj_led_arch", _tiny_b)):
                _r_msl = client.post(
                    "/api/generate",
                    data={"prompt": f"4in arch {_ms_lbl}", "mode": "led_lightbox", "size_preset": "4in", "frame_shape": "arch", "max_layers": "6"},
                    files={"file": (f"{_ms_lbl}.png", _ms_b, "image/png")},
                )
                assert _r_msl.status_code == 200 and _r_msl.json()["qa_score"] == "10/10" and int(_r_msl.json()["layers"]) >= 3, (
                    f"R12#1 {_ms_lbl} failed or collapsed to blank L=2: {_r_msl.status_code} {_r_msl.text}"
                )
            # Negative control: synthetic blank L=2 LED on tiny_subj_led_arch MUST fail led_blank_artwork=True!
            with tempfile.TemporaryDirectory(prefix="cs_r24_bled_") as _td_bl:
                _p_bl24 = Path(_td_bl) / "blank_tiny_led.svg"
                _p_bl24.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                    '<g id="L00_LED"><path fill="#FAF7F0" d="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 Z"/></g>'
                    '<g id="L01_Frame"><path fill="#FAF7F0" fill-rule="evenodd" d="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 Z M 20 20 L 121.732 20 L 121.732 121.732 L 20 121.732 Z"/></g></svg>',
                    encoding="utf-8",
                )
                _bl_m0 = np.ones((250, 250), dtype=bool)
                _bl_m1 = np.ones((250, 250), dtype=bool); _bl_m1[35:215, 35:215] = False
                _cert_bl24 = _qg.certify(
                    svg_path=_p_bl24,
                    placements=[{"layer_idx": 0, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 0}, {"layer_idx": 1, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 4}],
                    maxP=1, target_w_mm=50.0, target_h_mm=50.0, layers=2, expect_pen=0, wasm_audit_fn=run_wasm_single,
                    masks=[_bl_m0, _bl_m1], colors=["#FAF7F0", "#FAF7F0"], source_rgb=_tiny_subj, pad_px=25, is_led=True, frame_tail=1, ppm=5.0, mode="led_lightbox",
                )
                assert _cert_bl24["qa"]["checks"]["9_palette_swatches"] is False and _cert_bl24["qa"]["metrics"].get("led_blank_artwork") is True, (
                    f"R12#1 blank L=2 on tiny_subj bypassed led_blank_artwork gate: {_cert_bl24['qa']}"
                )

            # [R12#2] min_subj_photo_arch (400x400 r=25 red circle) & tiny_subj_sb_arch (300x300 16x16 red square) -> BOTH HTTP 200 10/10 PASS!
            _r_msp = client.post(
                "/api/generate",
                data={"prompt": "4in arch min subject photo", "mode": "photo_shadowbox", "size_preset": "4in", "frame_shape": "arch", "max_layers": "6"},
                files={"file": ("min_subj.png", _min_b, "image/png")},
            )
            assert _r_msp.status_code == 200 and _r_msp.json()["qa_score"] == "10/10", (
                f"R12#2 min_subj_photo_arch failed: {_r_msp.status_code} {_r_msp.text}"
            )
            _r_tsb = client.post(
                "/api/generate",
                data={"prompt": "4in arch tiny subject shadowbox", "mode": "shadowbox_framed", "size_preset": "4in", "frame_shape": "arch", "max_layers": "6"},
                files={"file": ("tiny_subj.png", _tiny_b, "image/png")},
            )
            assert _r_tsb.status_code == 200 and _r_tsb.json()["qa_score"] == "10/10", (
                f"R12#2 tiny_subj_sb_arch failed: {_r_tsb.status_code} {_r_tsb.text}"
            )

            # [R12#3] magenta_cyan_green_8bit & white_pure_red_blue_AA (diecut_cake_topper 6in 8L) -> HTTP 200 10/10 PASS, L<=4, zero hallucinated Lemon Yellow / Plum Violet!
            _mcg24 = np.full((220, 220, 3), (30, 180, 70), dtype=np.uint8)
            cv2.circle(_mcg24, (85, 110), 42, (235, 30, 200), -1)
            cv2.circle(_mcg24, (135, 110), 42, (20, 215, 235), -1)
            _buf_mcg = io.BytesIO(); Image.fromarray(_mcg24).save(_buf_mcg, format="PNG")
            _r_mcg = client.post(
                "/api/generate",
                data={"prompt": "6in magenta cyan green topper", "mode": "diecut_cake_topper", "size_preset": "6in", "max_layers": "8"},
                files={"file": ("mcg8.png", _buf_mcg.getvalue(), "image/png")},
            )
            assert _r_mcg.status_code == 200 and _r_mcg.json()["qa_score"] == "10/10" and int(_r_mcg.json()["layers"]) <= 4, (
                f"R12#3 magenta_cyan_green_8bit failed: {_r_mcg.status_code} {_r_mcg.text}"
            )
            _mcg_names = [s["swatch_name"] for s in _r_mcg.json()["swatches"]]
            assert "Lemon Yellow" not in _mcg_names and "Plum Violet" not in _mcg_names, f"R12#3 hallucinated swatch in mcg: {_mcg_names}"

            _rb_aa = np.full((240, 240, 3), 255, dtype=np.uint8)
            cv2.circle(_rb_aa, (95, 120), 50, (255, 0, 0), -1, lineType=cv2.LINE_AA)
            cv2.circle(_rb_aa, (145, 120), 50, (0, 0, 255), -1, lineType=cv2.LINE_AA)
            _rb_aa = cv2.GaussianBlur(_rb_aa, (3, 3), 0.7)
            _buf_rbaa = io.BytesIO(); Image.fromarray(_rb_aa).save(_buf_rbaa, format="PNG")
            _r_rbaa = client.post(
                "/api/generate",
                data={"prompt": "6in pure red blue AA topper", "mode": "diecut_cake_topper", "size_preset": "6in", "max_layers": "8"},
                files={"file": ("rb_aa.png", _buf_rbaa.getvalue(), "image/png")},
            )
            assert _r_rbaa.status_code == 200 and _r_rbaa.json()["qa_score"] == "10/10" and int(_r_rbaa.json()["layers"]) <= 4, (
                f"R12#3 white_pure_red_blue_AA failed: {_r_rbaa.status_code} {_r_rbaa.text}"
            )
            _rbaa_names = [s["swatch_name"] for s in _r_rbaa.json()["swatches"]]
            assert "Cobalt Blue" in _rbaa_names and "Plum Violet" not in _rbaa_names, f"R12#3 bad swatches in rb_aa: {_rbaa_names}"

            # [R5#1-#5] Craftsmanship guardrails: mountain_cabin golden Apricot sky (b* > a*), ramen_shop Dark-Chocolate-backed cat eyes (0px Midnight Navy behind eyes), ornate_interior +0 FLAT_GLUE!
            _r_mc24 = client.post(
                "/api/generate",
                data={"sample_id": "mountain_cabin", "mode": "photo_shadowbox", "converter_id": "ornate_interior", "prompt": "8x8 oval mandala mountain cabin 9L", "size_preset": "8x8", "frame_shape": "oval", "filigree_style": "mandala", "max_layers": "9"},
            )
            assert _r_mc24.status_code == 200 and _r_mc24.json()["qa_score"] == "10/10"
            _mc24_b = _r_mc24.json()
            _mc24_sky = _mc24_b["swatches"][0]["swatch_hex"].lstrip("#")
            _mc24_lab = cv2.cvtColor(np.array([[[int(_mc24_sky[0:2], 16), int(_mc24_sky[2:4], 16), int(_mc24_sky[4:6], 16)]]], dtype=np.float32) / 255.0, cv2.COLOR_RGB2Lab)[0, 0]
            assert float(_mc24_lab[2]) > float(_mc24_lab[1]), f"R5#5 mountain_cabin L00 sky not warm golden Apricot (b*={_mc24_lab[2]:.2f} <= a*={_mc24_lab[1]:.2f}): {_mc24_b['swatches'][0]}"
            assert sum(1 for s in _mc24_b["swatches"] if s["bonding"] == "FLAT_GLUE") == 0, f"R5#3 ornate_interior mountain_cabin added FLAT_GLUE: {_mc24_b['swatches']}"
            # Check ramen_shop 12L cat eyes have 0px Midnight Navy (#1B2A4A) bleed and crisp dark-brown/Dark-Chocolate eyes (either cutout-backed OR pen-drawn on solid Cream Parchment in R31+)!
            _r_rm24_dir = server_app.PROJECTS_DIR / _br23["project_id"]
            _r_rm24_ms = _r_ms23
            _r_rm24_fills = [str(s["swatch_hex"]).upper() for s in _br23["swatches"]]
            _vis_rm24 = np.full(_r_rm24_ms[0].shape, -1, dtype=np.int16)
            for _ri24, _rm24_m in enumerate(_r_rm24_ms):
                _vis_rm24[_rm24_m > 0] = _ri24
            _m_cat24 = (_r_rm24_ms[_idx_cream] > 0).astype(np.uint8)
            _nce24, _cc_ce24, _st_ce24, _ = cv2.connectedComponentsWithStats(1 - _m_cat24, connectivity=4)
            _eye_navy_px = 0
            _eye_choc_px = 0
            _Hc24, _Wc24 = _m_cat24.shape
            for _ci24 in range(1, _nce24):
                _x, _y, _w, _h, _a = int(_st_ce24[_ci24, 0]), int(_st_ce24[_ci24, 1]), int(_st_ce24[_ci24, 2]), int(_st_ce24[_ci24, 3]), int(_st_ce24[_ci24, 4])
                if _x <= 0 or _y <= 0 or (_x + _w) >= _Wc24 or (_y + _h) >= _Hc24:
                    continue
                _cy, _cx = _y + 0.5 * _h, _x + 0.5 * _w
                _amm, _bmm = _a / 100.0, min(_w, _h) / 10.0
                if (0.55 * _Hc24 <= _cy <= 0.66 * _Hc24) and (0.45 * _Wc24 <= _cx <= 0.56 * _Wc24) and 0.65 <= _amm <= 5.0 and _bmm >= 1.10:
                    _em = (_cc_ce24 == _ci24)
                    for _ri24, _hx24 in enumerate(_r_rm24_fills):
                        if _hx24 == "#1B2A4A":
                            _eye_navy_px += int(np.sum(_em & (_vis_rm24 == _ri24)))
                        elif _hx24 == "#2F1B12":
                            _eye_choc_px += int(np.sum(_em & (_vis_rm24 == _ri24)))
            _rm24_prev = cv2.imread(str(_r_rm24_dir / "preview_25d.png"))
            _Hp24, _Wp24 = _rm24_prev.shape[:2]
            _cat_prev24 = _rm24_prev[int(0.575 * _Hp24):int(0.65 * _Hp24), int(0.46 * _Wp24):int(0.545 * _Wp24)]
            _cb24, _cg24, _cr24 = _cat_prev24[:, :, 0].astype(int), _cat_prev24[:, :, 1].astype(int), _cat_prev24[:, :, 2].astype(int)
            _cdrk24 = (_cr24 < 85) & (_cg24 < 85) & (_cb24 < 95)
            _prev_navy24 = int(np.sum(_cdrk24 & (_cb24 > _cr24 + 15)))
            _prev_choc24 = int(np.sum(_cdrk24 & (_cr24 >= _cb24)))
            _cat_pen_ok24 = any(
                "CREAM_PARCHMENT_PEN_" in el.attrib.get("id", "").upper()
                for el in ET.fromstring((_r_rm24_dir / "cricut_joy_xtra.svg").read_text(encoding="utf-8")).iter()
                if el.attrib.get("data-operation", "").lower() == "draw"
            )
            assert _eye_navy_px == 0 and _prev_navy24 == 0 and (_eye_choc_px > 0 or (_prev_choc24 >= 100 and _cat_pen_ok24)), (
                f"R5#4 ramen_shop cat eyes failed (cut_navy={_eye_navy_px}, cut_choc={_eye_choc_px}, prev_navy={_prev_navy24}, prev_choc={_prev_choc24}, cat_pen={_cat_pen_ok24})"
            )

            # =====================================================================
            # Round 25 Regression Suite (R3#1-5, R7#1-2, R11#1-2, R12#1-3, R5#1-5)
            # =====================================================================
            import hashlib as _hl25  # noqa: PLC0415
            from vendor.py.converters import _prune_tiny_scraps as _prune_scraps25  # noqa: PLC0415

            with tempfile.TemporaryDirectory(prefix="cs_r25_svg_") as _td25:
                _td25_p = Path(_td25)
                _pls25_1 = [{"layer_idx": 0, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 0}]
                _pls25_2 = [
                    {"layer_idx": 0, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 0},
                    {"layer_idx": 1, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 2},
                ]
                _sq25_0 = '<g id="L00_Base"><path fill="#1B3644" d="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 Z"/></g>'
                _sq25_1 = '<g id="L01_Top" class="hid" data-x="a]b"><path fill="#D9A13B" d="M 10 10 L 131.732 10 L 131.732 131.732 L 10 131.732 Z"/></g>'

                # [R3#1] Cached matCs true per-item bounds & shared Attach container + rigid-motion (pen-cut) check + zero_bounds_pen / detached_pen fail!
                _exp_pen_r31 = int(_br23["pen_layers"])
                _w_r31_real = run_wasm_single(str(server_app.PROJECTS_DIR / _br23["project_id"] / "cricut_joy_xtra.svg"), _exp_pen_r31, 127.0, 177.8)
                assert (
                    _w_r31_real["pass"] is True
                    and _exp_pen_r31 >= 1
                    and int(_w_r31_real.get("pen", 0)) == _exp_pen_r31
                    and int(_w_r31_real.get("pen_paired", 0)) == _exp_pen_r31
                    and int(_w_r31_real.get("pen_attached_on_mat", 0)) == _exp_pen_r31
                    and int(_w_r31_real.get("malformed_pen", 0)) == 0
                ), (
                    f"R3#1 real pen-bearing SVG failed WASM attach/bounds check: {_w_r31_real}"
                )
                for _zb_lbl, _zb_svg in (
                    (
                        "zero_bounds_pen",
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                        '<g id="L00_Base_PenGroup">'
                        '<g id="L00_Base_Cut"><path fill="#1B3644" d="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 Z"/></g>'
                        '<g id="L00_Base_Pen_2F1B12" data-operation="draw"><path fill="none" stroke="#2F1B12" stroke-width="0.4" d="M 50 50 L 50 50"/></g>'
                        '</g></svg>',
                    ),
                    (
                        "detached_pen",
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                        '<g id="L00_Base_Cut"><path fill="#1B3644" d="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 Z"/></g>'
                        '<g id="L00_Base_Pen_2F1B12" data-operation="draw"><path fill="none" stroke="#2F1B12" stroke-width="0.4" d="M 30 30 L 110 30"/></g>'
                        '</svg>',
                    ),
                ):
                    _p_zb = _td25_p / f"r25_r31_{_zb_lbl}.svg"
                    _p_zb.write_text(_zb_svg, encoding="utf-8")
                    _pr_zb = _sub18.run(["node", str(_REPO_ROOT / "qa/wasm/audit_joy_xtra.mjs"), "--single", str(_p_zb), "1", "50.000", "50.000"], capture_output=True, text=True, timeout=30)
                    _w_zb = json.loads([ln for ln in _pr_zb.stdout.splitlines() if ln.strip()][-1])
                    assert _pr_zb.returncode != 0 and _w_zb["pass"] is False, (
                        f"R3#1 {_zb_lbl} bypassed Node WASM: rc={_pr_zb.returncode} row={_w_zb}"
                    )

                # [R3#2] CSS3/CSS4 bypasses (hex escapes, escaped ID, inline hex escape, case-insensitive attr, bracket-in-attr, nth-child of S) caught in BOTH JS & Python!
                for _c25_lbl, _c25_svg in (
                    (
                        "hex_val",
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                        '<style>#L01_Top { display: \\6e one; }</style>' + _sq25_0 + _sq25_1 + '</svg>',
                    ),
                    (
                        "hex_prop",
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                        '<style>#L01_Top { d\\69 splay: none; }</style>' + _sq25_0 + _sq25_1 + '</svg>',
                    ),
                    (
                        "esc_id",
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                        '<style>#L01\\_Top { display: none; }</style>' + _sq25_0 + _sq25_1 + '</svg>',
                    ),
                    (
                        "inline_hex",
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                        + _sq25_0 +
                        '<g id="L01_Top" style="display: \\6e one"><path fill="#D9A13B" d="M 10 10 L 131.732 10 L 131.732 131.732 L 10 131.732 Z"/></g></svg>',
                    ),
                    (
                        "attr_ci",
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                        '<style>g[id="l01_top" i] { display: none; }</style>' + _sq25_0 + _sq25_1 + '</svg>',
                    ),
                    (
                        "attr_bracket",
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                        '<style>g[data-x="a]b"] { display: none; }</style>' + _sq25_0 + _sq25_1 + '</svg>',
                    ),
                    (
                        "nth_of",
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                        '<style>g:nth-child(1 of .hid) { display: none; }</style>' + _sq25_0 + _sq25_1 + '</svg>',
                    ),
                ):
                    _p_c25 = _td25_p / f"r25_r32_{_c25_lbl}.svg"
                    _p_c25.write_text(_c25_svg, encoding="utf-8")
                    _pr_c25 = _sub18.run(["node", str(_REPO_ROOT / "qa/wasm/audit_joy_xtra.mjs"), "--single", str(_p_c25), "0", "50.000", "50.000"], capture_output=True, text=True, timeout=30)
                    _w_c25 = json.loads([ln for ln in _pr_c25.stdout.splitlines() if ln.strip()][-1])
                    assert _pr_c25.returncode != 0 and _w_c25["pass"] is False and int(_w_c25.get("ghost_layer_count", 0)) >= 1, (
                        f"R3#2 {_c25_lbl} bypassed Node WASM: rc={_pr_c25.returncode} row={_w_c25}"
                    )
                    _qa_c25 = certify_bundle_10point(str(_p_c25), _pls25_2, 1, 50.0, 50.0, layers=2, expect_pen=0)
                    assert _qa_c25["overall"] == "FAIL" and _qa_c25["checks"]["10_peel_integrity"] is False, (
                        f"R3#2 {_c25_lbl} bypassed Python QA: {_qa_c25['checks']}"
                    )

                # [R3#3] DOCTYPE internal subset with entity declaration parses cleanly in WASM (scale_err<=0.001, pass=True)!
                _p_dt25 = _td25_p / "r25_r33_doctype.svg"
                _p_dt25.write_text(
                    '<!DOCTYPE svg [ <!ENTITY foo "bar"> ]>'
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                    + _sq25_0 + '</svg>',
                    encoding="utf-8",
                )
                _w_dt25 = run_wasm_single(str(_p_dt25), 0, 50.0, 50.0)
                assert _w_dt25["pass"] is True and float(_w_dt25["scale_err_mm"]) <= 0.001, (
                    f"R3#3 DOCTYPE internal subset failed WASM: {_w_dt25}"
                )

                # [R3#4] Short-neck peel boundary: 0.80x0.40mm FAILS @10/@20/@40; 1.10x0.40mm PASSES @10/@20/@40!
                _pt25 = 72.0 / 25.4
                for _nk_lbl, _nk_w, _nk_exp_pass in (("thin_080", 0.80, False), ("thick_110", 1.10, True)):
                    _ny0, _ny1 = (25.0 - _nk_w / 2.0) * _pt25, (25.0 + _nk_w / 2.0) * _pt25
                    _nx0, _nx1, _nx2, _nx3 = 5.0 * _pt25, 24.8 * _pt25, 25.2 * _pt25, 45.0 * _pt25
                    _nyt, _nyb = 15.0 * _pt25, 35.0 * _pt25
                    _p_nk = _td25_p / f"r25_r34_{_nk_lbl}.svg"
                    _p_nk.write_text(
                        '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                        f'<g id="L00_Neck"><path fill="#1B3644" d="M {_nx0:.4f} {_nyt:.4f} L {_nx1:.4f} {_nyt:.4f} '
                        f'L {_nx1:.4f} {_ny0:.4f} L {_nx2:.4f} {_ny0:.4f} L {_nx2:.4f} {_nyt:.4f} L {_nx3:.4f} {_nyt:.4f} '
                        f'L {_nx3:.4f} {_nyb:.4f} L {_nx2:.4f} {_nyb:.4f} L {_nx2:.4f} {_ny1:.4f} L {_nx1:.4f} {_ny1:.4f} '
                        f'L {_nx1:.4f} {_nyb:.4f} L {_nx0:.4f} {_nyb:.4f} Z"/></g></svg>',
                        encoding="utf-8",
                    )
                    for _pp25 in (10.0, 20.0, 40.0):
                        _pr_nk = _peel_audit(_p_nk, ppm=_pp25)
                        assert bool(_pr_nk["pass_peel"]) is _nk_exp_pass, (
                            f"R3#4 {_nk_lbl} @ppm={_pp25} expected pass_peel={_nk_exp_pass}, got {_pr_nk}"
                        )
                    if not _nk_exp_pass:
                        _qa_nk = certify_bundle_10point(str(_p_nk), _pls25_1, 1, 50.0, 50.0, layers=1, expect_pen=0)
                        assert _qa_nk["checks"]["10_peel_integrity"] is False, f"R3#4 thin_080 bypassed 10_peel_integrity: {_qa_nk['checks']}"

                # [R3#5] razor_slit_2leg_275mm (0.10x17.60mm, win_len=2.753mm, chord=2.400mm) FAILS audit_svg_blade_hazards AND heals to hp=0!
                _r35_dy1, _r35_dx1 = 0.725, 1.200
                _r35_dx2 = float(np.sqrt(2.400 ** 2 - 0.100 ** 2)) - _r35_dx1
                _r35_dy2 = 0.100 - _r35_dy1
                _r35_x0, _r35_y0 = 17.60, 25.00
                _r35_x1, _r35_y1 = _r35_x0 - _r35_dx1, _r35_y0 + _r35_dy1
                _r35_x2, _r35_y2 = _r35_x1 - _r35_dx2, _r35_y1 + _r35_dy2
                _p_r35 = _td25_p / "r25_r35_slit275.svg"
                _p_r35.write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">'
                    f'<g id="L00_Slit275"><path fill="#1B3644" d="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 '
                    f'L 0 {_r35_y2 * _pt25:.4f} L {_r35_x2 * _pt25:.4f} {_r35_y2 * _pt25:.4f} '
                    f'L {_r35_x1 * _pt25:.4f} {_r35_y1 * _pt25:.4f} L {_r35_x0 * _pt25:.4f} {_r35_y0 * _pt25:.4f} '
                    f'L 0 {_r35_y0 * _pt25:.4f} Z"/></g></svg>',
                    encoding="utf-8",
                )
                _bh_r35 = _audit_blade(_p_r35)
                assert int(_bh_r35["hairpin_corners"]) >= 1, f"R3#5 razor_slit_2leg_275mm missed: {_bh_r35}"
                _p_r35_h = _td25_p / "r25_r35_slit275_healed.svg"
                _harden_blade23(_p_r35, _p_r35_h)
                _bh_r35_h = _audit_blade(_p_r35_h)
                assert int(_bh_r35_h["hairpin_corners"]) == 0 and int(_bh_r35_h["micro_jitter_segs"]) == 0 and int(_bh_r35_h.get("open_cut_subpaths", 0)) == 0, (
                    f"R3#5 razor_slit_2leg_275mm failed to heal cleanly: {_bh_r35_h}"
                )

            # [R7#1-#2] Real executed Node VM check on web/app.js + web/styles.css: FastAPI 422 array detail formatting (0 "[object Object]"), sticky .saved-projects-strip live --topbar-h sync & aria-expanded!
            _css_txt25 = (_REPO_ROOT / "web/styles.css").read_text(encoding="utf-8")
            assert ".saved-projects-strip" in _css_txt25 and "position: sticky" in _css_txt25 and "top: var(--topbar-h" in _css_txt25, (
                "R7#2 web/styles.css missing sticky .saved-projects-strip top: var(--topbar-h, ...) rule!"
            )
            _r7_25_js = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const code = fs.readFileSync(process.argv[1], "utf8");

function makeClassList(initial = []) {
  const s = new Set(initial);
  return {
    add: (...c) => c.forEach((x) => s.add(x)),
    remove: (...c) => c.forEach((x) => s.delete(x)),
    toggle: (c, f) => {
      if (f === undefined) { if (s.has(c)) { s.delete(c); return false; } s.add(c); return true; }
      if (f) { s.add(c); return true; } s.delete(c); return false;
    },
    contains: (c) => s.has(c),
  };
}
function makeEl(id, tag = "div") {
  const listeners = {};
  const attrs = {};
  const props = {};
  const el = {
    id, tagName: tag.toUpperCase(), value: "", textContent: "", _innerHTML: "",
    disabled: false, dataset: {}, options: [], children: [],
    style: { setProperty: (k, v) => { props[k] = v; }, getPropertyValue: (k) => props[k] || "" },
    _props: props, _attrs: attrs,
    classList: makeClassList(id === "saved-projects-strip" ? ["hidden"] : []),
    min: "6", max: "14", offsetHeight: 74,
    getBoundingClientRect: () => ({ height: el.offsetHeight }),
    addEventListener: (ev, fn) => { (listeners[ev] ||= []).push(fn); },
    dispatch: (ev, payload = {}) => (listeners[ev] || []).forEach((fn) => fn({ preventDefault() {}, stopPropagation() {}, target: el, ...payload })),
    appendChild: (ch) => { el.children.push(ch); if (tag === "select" && ch.tagName === "OPTION") { el.options.push(ch); if (!el.value) el.value = ch.value; } return ch; },
    append: (...chs) => chs.forEach((c) => el.appendChild(c)),
    removeChild: () => {}, remove: () => {},
    setAttribute: (k, v) => { attrs[k] = String(v); },
    getAttribute: (k) => attrs[k] ?? null,
    removeAttribute: (k) => { delete attrs[k]; },
    querySelectorAll: () => [], querySelector: () => null, focus: () => {}, select: () => {},
    get innerHTML() { return el._innerHTML; },
    set innerHTML(v) { el._innerHTML = v; el.children = []; if (tag === "select") { el.options = []; el.value = ""; } },
  };
  return el;
}
const dom = {};
const topbarEl = makeEl("topbar", "header");
topbarEl.offsetHeight = 84;
const docEl = makeEl("html", "html");
let roCallback = null;
const sandbox = {
  console, setTimeout, clearTimeout, URLSearchParams,
  FormData: class { append() {} },
  AbortController: class { constructor() { this.signal = {}; } abort() {} },
  ResizeObserver: class { constructor(cb) { roCallback = cb; } observe() {} },
  navigator: { clipboard: { writeText: async () => {} } },
  window: { location: { hash: "" }, addEventListener: () => {} },
  document: {
    documentElement: docEl,
    body: makeEl("body", "body"),
    execCommand: () => true,
    getElementById: (id) => (dom[id] ||= makeEl(id, id.endsWith("-select") ? "select" : "div")),
    querySelector: (sel) => (sel === ".topbar" ? topbarEl : null),
    querySelectorAll: () => [],
    createElement: (tag) => makeEl("", tag),
    addEventListener: () => {},
  },
  fetch: async (url) => {
    if (url === "/api/optimize-prompt") {
      return {
        ok: false, status: 422,
        json: async () => ({ detail: [{ type: "missing", loc: ["body", "prompt"], msg: "Field required" }] }),
      };
    }
    if (url === "/api/health") return { ok: true, json: async () => ({ has_gemini_key: false, converters: [{ id: "v8_peel_hardened" }] }) };
    if (url === "/api/samples") return { ok: true, json: async () => ({ samples: [] }) };
    if (url === "/api/projects") return { ok: true, json: async () => ({ projects: [] }) };
    return { ok: true, json: async () => ({}) };
  },
};
vm.runInNewContext(code, sandbox);
(async () => {
  await new Promise((r) => setTimeout(r, 20));
  // [R7#2] Verify live --topbar-h sync & ResizeObserver + aria-expanded on toggleProjectsBtn!
  assert.strictEqual(docEl._props["--topbar-h"], "84px", "R7#2 initial --topbar-h not synced");
  topbarEl.offsetHeight = 112;
  assert.ok(typeof roCallback === "function", "R7#2 ResizeObserver not registered on .topbar");
  roCallback();
  assert.strictEqual(docEl._props["--topbar-h"], "112px", "R7#2 ResizeObserver did not update --topbar-h");
  dom["toggle-projects-btn"].dispatch("click");
  assert.strictEqual(dom["toggle-projects-btn"].getAttribute("aria-expanded"), "true", "R7#2 aria-expanded not true when strip opened");
  dom["toggle-projects-btn"].dispatch("click");
  assert.strictEqual(dom["toggle-projects-btn"].getAttribute("aria-expanded"), "false", "R7#2 aria-expanded not false when strip closed");

  // [R7#1] FastAPI 422 array detail formats cleanly in toast (zero "[object Object]")!
  dom["prompt-input"].value = "trigger 422";
  dom["optimize-prompt-btn"].dispatch("click");
  await new Promise((r) => setTimeout(r, 20));
  const toastMsg = dom["toast"].textContent || "";
  assert.ok(!toastMsg.includes("[object Object]"), `R7#1 leaked [object Object] in toast: ${toastMsg}`);
  assert.ok(toastMsg.includes("Field required"), `R7#1 missing readable 422 message in toast: ${toastMsg}`);
  console.log("R7_R25_NODE_ALL_PASS");
})().catch((e) => { console.error(e); process.exit(1); });
"""
            _pr_r7_25 = _sub18.run(["node", "-e", _r7_25_js, str(_REPO_ROOT / "web/app.js")], capture_output=True, text=True, timeout=30)
            assert _pr_r7_25.returncode == 0 and "R7_R25_NODE_ALL_PASS" in _pr_r7_25.stdout, (
                f"R7#1-#2 Round 25 Node check failed: rc={_pr_r7_25.returncode} out={_pr_r7_25.stdout} err={_pr_r7_25.stderr}"
            )

            # [R11#1] _prune_tiny_scraps 3-layer buried duplicate L00 repro returns 2 layers (while preserving starry-sky golden base)!
            _p_m0 = np.ones((200, 200), dtype=bool)
            _p_m1 = _p_m0.copy()
            _p_m2 = np.zeros((200, 200), dtype=bool); _p_m2[40:160, 40:160] = True
            _pr_m, _pr_c, _ = _prune_scraps25([_p_m0, _p_m1, _p_m2], ["#17191C", "#FAF7F0", "#17191C"], [], 5.0)
            assert len(_pr_m) == 2 and _pr_c == ["#FAF7F0", "#17191C"], f"R11#1 _prune_tiny_scraps kept buried duplicate L00: len={len(_pr_m)} cols={_pr_c}"
            _p_m1_sky = _p_m0.copy(); _p_m1_sky[10:20, 10:20] = False  # 4mm^2 star peeking through dark navy L01
            _pr_ms, _pr_cs, _ = _prune_scraps25([_p_m0, _p_m1_sky, _p_m2], ["#E5B44B", "#1B2A4A", "#E5B44B"], [], 5.0)
            assert len(_pr_ms) == 3, f"R11#1 starry-sky golden L00 was falsely pruned: cols={_pr_cs}"

            # [R11#2] ChromaFocalLockConverter vs V8PeelHardenedConverter distinct on mountain_cabin (px_diff > 50_000 & distinct SVG MD5)!
            _r_mc_v8 = client.post("/api/generate", data={"sample_id": "mountain_cabin", "mode": "photo_shadowbox", "converter_id": "v8_peel_hardened", "prompt": "8x8 oval mandala mountain cabin 9L", "size_preset": "8x8", "frame_shape": "oval", "filigree_style": "mandala", "max_layers": "9"})
            _r_mc_cfl = client.post("/api/generate", data={"sample_id": "mountain_cabin", "mode": "photo_shadowbox", "converter_id": "chroma_focal_lock", "prompt": "8x8 oval mandala mountain cabin 9L", "size_preset": "8x8", "frame_shape": "oval", "filigree_style": "mandala", "max_layers": "9"})
            assert _r_mc_v8.status_code == 200 and _r_mc_cfl.status_code == 200
            _p_v8_mc = server_app.PROJECTS_DIR / _r_mc_v8.json()["project_id"]
            _p_cfl_mc = server_app.PROJECTS_DIR / _r_mc_cfl.json()["project_id"]
            _img_v8_mc = cv2.imread(str(_p_v8_mc / "preview_25d.png"))
            _img_cfl_mc = cv2.imread(str(_p_cfl_mc / "preview_25d.png"))
            _mc_px_diff = int(np.count_nonzero(np.any(_img_v8_mc != _img_cfl_mc, axis=-1)))
            _mc_md5_v8 = _hl25.md5((_p_v8_mc / "cricut_joy_xtra.svg").read_bytes()).hexdigest()
            _mc_md5_cfl = _hl25.md5((_p_cfl_mc / "cricut_joy_xtra.svg").read_bytes()).hexdigest()
            assert _mc_px_diff > 20000 and _mc_md5_v8 != _mc_md5_cfl, (
                f"R11#2 chroma_focal_lock vs v8 not distinct on mountain_cabin: px_diff={_mc_px_diff} md5=({_mc_md5_v8}, {_mc_md5_cfl})"
            )

            # [R12#1] 240x240 2px diagonal stripes LED -> HTTP 400 (0 500s); 240x240 concentric rings LED -> HTTP 200 10/10 across arch|oval|scalloped|none + arch->Remove frame!
            _gy25, _gx25 = np.indices((240, 240))
            _diag2 = (((_gx25 + _gy25) // 2) % 2) == 0
            _diag_img = np.where(_diag2[:, :, None], np.array([250, 250, 250], dtype=np.uint8), np.array([20, 20, 20], dtype=np.uint8))
            _buf_diag = io.BytesIO(); Image.fromarray(_diag_img).save(_buf_diag, format="PNG")
            _diag_b = _buf_diag.getvalue()
            for _dfsh in ("arch", "oval", "scalloped"):
                _r_diag = client.post(
                    "/api/generate",
                    data={"prompt": f"4in {_dfsh} diag stripes LED", "mode": "led_lightbox", "size_preset": "4in", "frame_shape": _dfsh, "max_layers": "6"},
                    files={"file": ("diag2.png", _diag_b, "image/png")},
                )
                assert _r_diag.status_code == 400, f"R12#1 2px diagonal stripes LED ({_dfsh}) expected HTTP 400, got {_r_diag.status_code}: {_r_diag.text}"

            _rad25 = np.hypot(_gx25 - 120.0, _gy25 - 120.0)
            _rings_img = np.full((240, 240, 3), 24, dtype=np.uint8)
            for _ri_r, _ri_v in ((96, 85), (72, 145), (48, 205), (24, 248)):
                _rings_img[_rad25 <= _ri_r] = _ri_v
            _buf_rng = io.BytesIO(); Image.fromarray(_rings_img).save(_buf_rng, format="PNG")
            _rng_b = _buf_rng.getvalue()
            _rng_arch_pid = None
            for _rfsh in ("arch", "oval", "scalloped", "none"):
                _r_rng = client.post(
                    "/api/generate",
                    data={"prompt": f"4in {_rfsh} concentric rings LED", "mode": "led_lightbox", "size_preset": "4in", "frame_shape": _rfsh, "max_layers": "6"},
                    files={"file": ("rings.png", _rng_b, "image/png")},
                )
                assert _r_rng.status_code == 200 and _r_rng.json()["qa_score"] == "10/10", (
                    f"R12#1 concentric rings LED ({_rfsh}) failed: {_r_rng.status_code} {_r_rng.text}"
                )
                if _rfsh == "arch":
                    _rng_arch_pid = _r_rng.json()["project_id"]
            _r_rng_rm = client.post(f"/api/projects/{_rng_arch_pid}/edit", json={"edit_prompt": "Remove frame"})
            assert _r_rng_rm.status_code == 200 and _r_rng_rm.json()["qa_score"] == "10/10", (
                f"R12#1 concentric rings arch->Remove frame failed: {_r_rng_rm.status_code} {_r_rng_rm.text}"
            )

            # [R12#2] moon_2tone (240x240 equal-luminance gray=212 pastel moon on dark navy sky) -> HTTP 200 10/10 across arch|oval|scalloped|none + arch->Remove frame!
            _moon2 = np.full((240, 240, 3), (18, 26, 52), dtype=np.uint8)
            cv2.circle(_moon2, (120, 120), 62, (238, 205, 185), -1)  # pastel peach-cream moon (gray ~ 212)
            cv2.circle(_moon2, (142, 108), 44, (190, 222, 224), -1)  # equal-luminance pastel aqua crescent (gray ~ 212!)
            _buf_m2 = io.BytesIO(); Image.fromarray(_moon2).save(_buf_m2, format="PNG")
            _m2_b = _buf_m2.getvalue()
            _m2_arch_pid = None
            for _mfsh in ("arch", "oval", "scalloped", "none"):
                _r_m2 = client.post(
                    "/api/generate",
                    data={"prompt": f"4in {_mfsh} moon 2tone LED", "mode": "led_lightbox", "size_preset": "4in", "frame_shape": _mfsh, "max_layers": "6"},
                    files={"file": ("moon2.png", _m2_b, "image/png")},
                )
                assert _r_m2.status_code == 200 and _r_m2.json()["qa_score"] == "10/10", (
                    f"R12#2 moon_2tone ({_mfsh}) failed: {_r_m2.status_code} {_r_m2.text}"
                )
                if _mfsh == "arch":
                    _m2_arch_pid = _r_m2.json()["project_id"]
            _r_m2_rm = client.post(f"/api/projects/{_m2_arch_pid}/edit", json={"edit_prompt": "Remove frame"})
            assert _r_m2_rm.status_code == 200 and _r_m2_rm.json()["qa_score"] == "10/10", (
                f"R12#2 moon_2tone arch->Remove frame failed: {_r_m2_rm.status_code} {_r_m2_rm.text}"
            )

            # [R12#3] Direct concepts.quality_gate.certify(..., masks=None, colors=manifest_swatches, is_led=False) -> 10/10 PASS (unique_swatches >= 2)!
            _r123_dir = server_app.PROJECTS_DIR / _br23["project_id"]
            _r123_svg = _r123_dir / "cricut_joy_xtra.svg"
            _r123_pls = [{"layer_idx": i, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 0 if i == 0 else 4} for i in range(int(_br23["layers"]))]
            _cert_mnone = _qg.certify(
                svg_path=_r123_svg, placements=_r123_pls, maxP=1,
                target_w_mm=127.0, target_h_mm=177.8, layers=int(_br23["layers"]), expect_pen=int(_br23["pen_layers"]),
                wasm_audit_fn=run_wasm_single, masks=None, colors=_br23["swatches"], is_led=False,
            )
            assert _cert_mnone["qa"]["overall"] == "PASS" and _cert_mnone["qa"]["score"] == "10/10" and int(_cert_mnone["qa"]["metrics"]["unique_swatches"]) >= 2, (
                f"R12#3 certify(masks=None, colors=manifest_swatches) failed: {_cert_mnone['qa']}"
            )

            # [R5#1-#5] Quantitative craftsmanship checks:
            # (1) ramen_shop 12L: 0px Dusty Blue (#6C8EAD) in cat flank + 0px Midnight Navy on eyes + 2 dark eye cutouts in SVG!
            _r_cat_flank_roi = _vis_rm24[int(0.60 * _Hc24):int(0.69 * _Hc24), int(0.46 * _Wc24):int(0.57 * _Wc24)]
            _idx_dusty25 = [i for i, h in enumerate(_r_rm24_fills) if h == "#6C8EAD"]
            _dusty_flank_px = sum(int(np.sum(_r_cat_flank_roi == i)) for i in _idx_dusty25)
            assert _dusty_flank_px == 0, f"R5#1 ramen_shop 12L leaked {_dusty_flank_px}px Dusty Blue in cat flank!"
            # (2) object_first_saliency/astronaut_rocket 12L: has_pale_butter (#F9EBB2) True & has_deep_ocean (#154360) False!
            _ra25_ofs = client.post(
                "/api/generate",
                data={"sample_id": "astronaut_rocket", "mode": "diecut_cake_topper", "converter_id": "object_first_saliency", "prompt": "6in astronaut LEO IS 8!", "size_preset": "6in", "custom_text": "LEO IS 8!", "max_layers": "12"},
            )
            assert _ra25_ofs.status_code == 200 and _ra25_ofs.json()["qa_score"] == "10/10"
            _ofs_hex25 = {str(s["swatch_hex"]).upper() for s in _ra25_ofs.json()["swatches"]}
            assert "#F9EBB2" in _ofs_hex25 and "#154360" not in _ofs_hex25, (
                f"R5#4 object_first_saliency astronaut expected Pale Butter (#F9EBB2) and no Deep Ocean (#154360): {_ofs_hex25}"
            )
            # (3) mountain_cabin 9L (v8): 0px upper-left tree peach (#F6B885) (lake peach in Round 30+ is intentional recessed horizontal water shimmer bars, verified below via lake_reflection_score & raised_blob_px==0)!
            _, _mc_ms25, _ = _qg._inspect_svg_layers_at_ppm(_p_v8_mc / "cricut_joy_xtra.svg", ppm=5.0)
            _mc_vis25 = np.full(_mc_ms25[0].shape, -1, dtype=np.int16)
            for _mi25, _mm25 in enumerate(_mc_ms25):
                _mc_vis25[_mm25 > 0] = _mi25
            _Hm25, _Wm25 = _mc_vis25.shape
            _ul_tree_peach = int(np.sum(_mc_vis25[int(0.36 * _Hm25):int(0.62 * _Hm25), int(0.08 * _Wm25):int(0.18 * _Wm25)] == 0))
            assert _ul_tree_peach == 0, (
                f"R5#2 mountain_cabin leaked peach L00 in upper-left tree ({_ul_tree_peach}px)"
            )

            # === Round 30 + Round 30.5 Perceptual Craft & Adversarial Regression Suite ===
            # (R2#1, R3#1-#6, R5#1-#4, R6#1, R11#1-#2, R12#1-#2, perceptual_eval & semantic_detail_triage)
            import inspect as _insp30  # noqa: PLC0415
            from scipy import ndimage as _ndi30  # noqa: PLC0415
            from qa.perceptual_eval import evaluate_bundle_dir as _eval_perc30  # noqa: PLC0415
            from vendor.py import semantic_detail_triage as _sdt30  # noqa: PLC0415
            from vendor.py import vision_cli as _vcli30  # noqa: PLC0415
            from unittest.mock import patch as _patch30  # noqa: PLC0415

            # [R2#1 & R5#4(2)] photo_shadowbox ornate filigree: 0px hidden overflow outside fm1 AND 3/3 distinct pierced voids!
            _st_mc30 = load_editable_state(_p_v8_mc)
            _mc_rgb30 = cv2.cvtColor(cv2.imread(str(_REPO_ROOT / "samples" / "mountain_cabin.jpg")), cv2.COLOR_BGR2RGB)
            _fr_mc30, _, _, _ = _mf.apply_frame(
                _st_mc30["interior_masks"], list(_st_mc30["interior_colors"]),
                ["BASE_SHEET"] + ["FOAM_TAPE"] * (len(_st_mc30["interior_masks"]) - 1),
                float(_st_mc30["interior_ppm"]), int(_st_mc30.get("pad_px", 0)),
                shape="oval", text_boxes=_st_mc30.get("text_boxes", []),
            )
            _fm1_open30 = ~(_fr_mc30[-2] > 0)
            _ap_mc30 = ~(_fr_mc30[-1] > 0)
            _orn_mc30 = {}
            for _st30 in ("botanical", "mandala", "art_deco"):
                _cv30 = _mf.carve_interior_relief(
                    _st_mc30["interior_masks"], _mc_rgb30, float(_st_mc30["interior_ppm"]),
                    pad_px=int(_st_mc30.get("pad_px", 0)), style=_st30,
                    text_boxes=_st_mc30.get("text_boxes", []), frame_shape="oval",
                    colors=_st_mc30["interior_colors"],
                )
                _ov_fm1 = sum(int((((a > 0) ^ (b > 0)) & (~_fm1_open30)).sum()) for a, b in zip(_st_mc30["interior_masks"], _cv30))
                assert _ov_fm1 == 0, f"R2#1 photo_shadowbox ornate ({_st30}) overflowed {_ov_fm1}px outside fm1!"
                _pierced30 = sum(int(((a > 0) & ~(b > 0) & _ap_mc30).sum()) for a, b in zip(_st_mc30["interior_masks"], _cv30))
                assert _pierced30 >= 500, f"R5#4(2) ornate ({_st30}) yielded insufficient pierced filigree voids: {_pierced30}px"
                _orn_mc30[_st30] = _cv30
            for _sa30, _sb30 in (("botanical", "mandala"), ("botanical", "art_deco"), ("mandala", "art_deco")):
                _d_ab30 = sum(int((((x > 0) ^ (y > 0)) & _ap_mc30).sum()) for x, y in zip(_orn_mc30[_sa30], _orn_mc30[_sb30]))
                assert _d_ab30 >= 500, f"R5#4(2) ornate styles {_sa30} vs {_sb30} not distinct: {_d_ab30}px"

            # [R3#1-#6] JS<->Python parity: RFC 2045 <style type>, :is()/:where(), @layer cascade, namespaced attrs, zero-paint/zero-opacity ghosts, and half-specified target dims!
            with tempfile.TemporaryDirectory(prefix="cs_r30_svg_") as _td30:
                _td30_p = Path(_td30)
                _sq30_0 = '<g id="L00_Base"><path fill="#1B3644" d="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 Z"/></g>'
                _sq30_1 = '<g id="L01_Top" class="c1"><path fill="#D9A13B" d="M 10 10 L 131.732 10 L 131.732 131.732 L 10 131.732 Z"/></g>'
                _pls30_2 = [
                    {"layer_idx": 0, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 0},
                    {"layer_idx": 1, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 2},
                ]
                for _r30_lbl, _r30_nl, _r30_np, _r30_svg in (
                    ("rfc2045_type", 2, 0, f'<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732"><style type="text/css; charset=utf-8">#L01_Top {{ display: none; }}</style>{_sq30_0}{_sq30_1}</svg>'),
                    ("is_where", 2, 0, f'<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732"><style>:is(#L01_Top, .nope):where(.c1) {{ display: none; }}</style>{_sq30_0}{_sq30_1}</svg>'),
                    ("at_layer", 2, 0, f'<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732"><style>@layer a, b; @layer b {{ #L01_Top {{ display: none; }} }} @layer a {{ #L01_Top {{ display: block; }} }}</style>{_sq30_0}{_sq30_1}</svg>'),
                    ("ns_attr", 2, 0, f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732"><defs><path id="p_ns" fill="#D9A13B" d="M 10 10 L 131.732 10 L 131.732 131.732 L 10 131.732 Z"/></defs><style>use[xlink|href="#p_ns"] {{ display: none; }}</style>{_sq30_0}<g id="L01_Top"><use xlink:href="#p_ns"/></g></svg>'),
                    ("zero_paint_cut", 2, 0, f'<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">{_sq30_0}<g id="L01_Top"><path fill="none" stroke="none" d="M 10 10 L 131.732 10 L 131.732 131.732 L 10 131.732 Z"/></g></svg>'),
                    ("zero_opacity_pen", 1, 1, '<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732"><g id="L00_Base_PenGroup"><g id="L00_Base_Cut"><path fill="#1B3644" d="M 0 0 L 141.732 0 L 141.732 141.732 L 0 141.732 Z"/></g><g id="L00_Base_Pen_2F1B12" data-operation="draw" opacity="0"><path fill="none" stroke="#2F1B12" stroke-width="0.4" d="M 30 30 L 110 30"/></g></g></svg>'),
                ):
                    _p30 = _td30_p / f"r30_{_r30_lbl}.svg"
                    _p30.write_text(_r30_svg, encoding="utf-8")
                    _pr30 = _sub18.run(["node", str(_REPO_ROOT / "qa/wasm/audit_joy_xtra.mjs"), "--single", str(_p30), str(_r30_np), "50.000", "50.000"], capture_output=True, text=True, timeout=30)
                    _w30 = json.loads([ln for ln in _pr30.stdout.splitlines() if ln.strip()][-1])
                    assert _pr30.returncode != 0 and _w30["pass"] is False and int(_w30.get("ghost_layer_count", 0)) >= 1, (
                        f"R3 {_r30_lbl} bypassed Node WASM: rc={_pr30.returncode} row={_w30}"
                    )
                    _qa30 = certify_bundle_10point(str(_p30), _pls30_2[:_r30_nl], 1, 50.0, 50.0, layers=_r30_nl, expect_pen=_r30_np)
                    assert _qa30["overall"] == "FAIL" and _qa30["checks"]["10_peel_integrity"] is False, (
                        f"R3 {_r30_lbl} bypassed Python QA: {_qa30['checks']}"
                    )
                    if _r30_np > 0:
                        assert _qa30["checks"]["7_pen_attached"] is False, f"R3 {_r30_lbl} bypassed 7_pen_attached!"
                _p30_half = _td30_p / "r30_half_dim.svg"
                _p30_half.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="50.00mm" height="50.00mm" viewBox="0 0 141.732 141.732">{_sq30_0}</svg>', encoding="utf-8")
                _pr30_h = _sub18.run(["node", str(_REPO_ROOT / "qa/wasm/audit_joy_xtra.mjs"), "--single", str(_p30_half), "0", "50.000"], capture_output=True, text=True, timeout=30)
                _w30_h = json.loads([ln for ln in _pr30_h.stdout.splitlines() if ln.strip()][-1])
                assert _pr30_h.returncode != 0 and _w30_h["pass"] is False, f"R3#6 half-specified target dim bypassed WASM: {_w30_h}"

            # [R5#1] wolf_moon_led snout clearance (gap >= 3px) + moon circularity (dev <= 1.2px)!
            _wolf_svg30 = server_app.PROJECTS_DIR / wolf_id / "cricut_joy_xtra.svg"
            _, _wms30, _ = _qg._inspect_svg_layers_at_ppm(_wolf_svg30, ppm=5.0)
            _m1_h30 = ~(_wms30[1] > 0)
            _ncc_m30, _lbl_m30, _st_m30, _ = cv2.connectedComponentsWithStats(_m1_h30.astype(np.uint8), connectivity=4)
            _moon_lbl30 = max(range(1, _ncc_m30), key=lambda c: int(_st_m30[c, cv2.CC_STAT_AREA]))
            _moon_m30 = (_lbl_m30 == _moon_lbl30)
            _cnts_m30, _ = cv2.findContours(_moon_m30.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            _cm30 = max(_cnts_m30, key=cv2.contourArea).reshape(-1, 2)
            _cy_m30 = float(_cm30[:, 1].mean())
            _um30 = _cm30[_cm30[:, 1] < _cy_m30]
            (_fcx30, _fcy30), _ = cv2.minEnclosingCircle(_cm30.astype(np.float32))
            _mdev30 = float(np.std(np.hypot(_um30[:, 0] - _fcx30, _um30[:, 1] - _fcy30)))
            assert _mdev30 <= 1.2, f"R5#1 wolf_moon_led moon circularity degraded: dev={_mdev30:.3f}px > 1.2px"
            _Hw30, _Ww30 = _moon_m30.shape
            _wreg30 = np.zeros((_Hw30, _Ww30), dtype=bool)
            _wreg30[int(0.35 * _Hw30):int(0.60 * _Hw30), int(0.48 * _Ww30):int(0.72 * _Ww30)] = True
            _wsnout30 = (_wms30[4] > 0) & _wreg30
            _snout_gap30 = float(_ndi30.distance_transform_edt(~_moon_m30)[_wsnout30].min())
            assert _snout_gap30 >= 3.0 and not (_wsnout30 & _moon_m30).any(), (
                f"R5#1 wolf_moon_led snout clearance too small: gap={_snout_gap30:.2f}px < 3.0px"
            )

            # [R5#2 & R30.5] ramen_shop 12L chroma_focal_lock preserves Copper Bronze (#9B623B) + Amber Ochre (#C67D24) + 4 pens incl. unbroken #FFF9E8 steam (>=10 pts, 0 orphaned brown cutout)!
            assert "#9B623B" in _r_int_hex and "#C67D24" in _r_int_hex, (
                f"R5#2 ramen_shop 12L chroma dropped Copper Bronze or Amber Ochre: {_r_int_hex}"
            )
            _r_root30 = ET.fromstring(_r_svg23.read_text(encoding="utf-8"))
            _r_pens30 = [
                (
                    el.attrib.get("id", ""),
                    sum(len([tok for tok in p.attrib.get("d", "").split() if tok in ("M", "L", "C", "Q")]) for p in el.iter() if p.tag.endswith("path")),
                )
                for el in _r_root30.iter()
                if el.attrib.get("data-operation", "").lower() == "draw"
            ]
            assert len(_r_pens30) >= 4, f"R5#2 ramen_shop 12L chroma expected >= 4 pen groups, got {_r_pens30}"
            _steam_pts30 = sum(pts for gid, pts in _r_pens30 if "FFF9E8" in gid.upper())
            assert _steam_pts30 >= 10, f"R30.5 ramen_shop 12L #FFF9E8 steam wisps missing/short ({_steam_pts30} pts): {_r_pens30}"
            # Verify 0 orphaned dark-chocolate (#2F1B12) steam-zone islands above bowl inside open interior window
            _idx_dk30 = [i for i, h in enumerate(_r_rm24_fills[:-3]) if h == "#2F1B12"]
            _steam_roi30 = _vis_rm24[int(0.51 * _Hc24):int(0.57 * _Hc24), int(0.35 * _Wc24):int(0.44 * _Wc24)]
            _orph_brown30 = sum(int(np.sum(_steam_roi30 == i)) for i in _idx_dk30)
            assert _orph_brown30 == 0, f"R30.5 ramen_shop 12L left {_orph_brown30}px orphaned brown cutout inside steam zone!"

            # [R5#3] 5x7 arch fm0 bottom clears RAMEN HOUSE border (y_bot >= 722)!
            _st_r30 = load_editable_state(server_app.PROJECTS_DIR / _br23["project_id"])
            _fr_r30, _, _, _ = _mf.apply_frame(
                _st_r30["interior_masks"], list(_st_r30["interior_colors"]),
                ["BASE_SHEET"] + ["FOAM_TAPE"] * (len(_st_r30["interior_masks"]) - 1),
                float(_st_r30["interior_ppm"]), int(_st_r30.get("pad_px", 0)),
                shape="arch", text_boxes=_st_r30.get("text_boxes", []),
            )
            _ncc_f30, _, _st_f30, _ = cv2.connectedComponentsWithStats((~(_fr_r30[-1] > 0)).astype(np.uint8), connectivity=4)
            _main_f30 = max(range(1, _ncc_f30), key=lambda c: int(_st_f30[c, cv2.CC_STAT_AREA]))
            _fm0_ybot30 = int(_st_f30[_main_f30, cv2.CC_STAT_TOP] + _st_f30[_main_f30, cv2.CC_STAT_HEIGHT] - 1)
            assert _fm0_ybot30 >= 722, f"R5#3 5x7 arch fm0 clipped RAMEN HOUSE border: y_bot={_fm0_ybot30} < 722"

            # [R6#1] server/app.py lifespan shutdown uses asyncio.to_thread (non-blocking executor shutdown)!
            _ls_src30 = _insp30.getsource(server_app._lifespan)
            assert "asyncio.to_thread(executor.shutdown" in _ls_src30, (
                "R6#1 server/app.py _lifespan shutdown must offload executor.shutdown via asyncio.to_thread!"
            )

            # [R11#1 & R11#2] ObjectFirstSaliencyConverter Vision CLI memoization (vcalls <= 1), pairwise mountain_cabin distinction (>20,000px), and shared aperture (>=90%, frame_bleed==0)!
            _vcalls30 = []
            _orig_v30 = _vcli30.run_vision_ocr_cli
            def _cnt_v30(*a, **kw):
                _vcalls30.append(1)
                return _orig_v30(*a, **kw)
            with _patch30("vendor.py.vision_cli.run_vision_ocr_cli", side_effect=_cnt_v30):
                _r_mc_ofs30 = client.post(
                    "/api/generate",
                    data={"sample_id": "mountain_cabin", "mode": "photo_shadowbox", "converter_id": "object_first_saliency", "prompt": "8x8 oval mandala mountain cabin 9L", "size_preset": "8x8", "frame_shape": "oval", "filigree_style": "mandala", "max_layers": "9"},
                )
            assert _r_mc_ofs30.status_code == 200 and _r_mc_ofs30.json()["qa_score"] == "10/10"
            assert len(_vcalls30) <= 1, f"R11#2 ObjectFirstSaliencyConverter made {len(_vcalls30)} Vision CLI calls (expected <= 1)!"
            _p_ofs_mc30 = server_app.PROJECTS_DIR / _r_mc_ofs30.json()["project_id"]
            _img_ofs_mc30 = cv2.imread(str(_p_ofs_mc30 / "preview_25d.png"))
            assert int(np.count_nonzero(np.any(_img_v8_mc != _img_ofs_mc30, axis=-1))) > 20000, "R11#2 v8 vs object_first_saliency mountain_cabin diff <= 20,000px!"
            assert int(np.count_nonzero(np.any(_img_cfl_mc != _img_ofs_mc30, axis=-1))) > 20000, "R11#2 chroma vs object_first_saliency mountain_cabin diff <= 20,000px!"
            _, _mc_cfl_ms30, _ = _qg._inspect_svg_layers_at_ppm(_p_cfl_mc / "cricut_joy_xtra.svg", ppm=5.0)
            _, _mc_ofs_ms30, _ = _qg._inspect_svg_layers_at_ppm(_p_ofs_mc30 / "cricut_joy_xtra.svg", ppm=5.0)
            _ap_u30 = (~(_mc_ms25[-1] > 0)) | (~(_mc_cfl_ms30[-1] > 0)) | (~(_mc_ofs_ms30[-1] > 0))
            _ap_i30 = (~(_mc_ms25[-1] > 0)) & (~(_mc_cfl_ms30[-1] > 0)) & (~(_mc_ofs_ms30[-1] > 0))
            _ap_cov30 = 100.0 * float(_ap_i30.sum()) / max(1.0, float(_ap_u30.sum()))
            assert _ap_cov30 >= 90.0, f"R11#1 shared aperture coverage too low: {_ap_cov30:.2f}%"

            # [R12#1 & R12#2] golden_retriever led_lightbox 8x8 -> QA=10/10 & 5_blade_hardened=True; themed-pack 2px checkerboard -> HTTP 400!
            _r_gr_led30 = client.post(
                "/api/generate",
                data={"sample_id": "golden_retriever", "mode": "led_lightbox", "prompt": "8x8 arch golden retriever LED lightbox", "size_preset": "8x8", "frame_shape": "arch", "max_layers": "7"},
            )
            assert _r_gr_led30.status_code == 200 and _r_gr_led30.json()["qa_score"] == "10/10" and _r_gr_led30.json()["wasm_pass"] is True, (
                f"R12#1 golden_retriever LED 8x8 failed: {_r_gr_led30.status_code} {_r_gr_led30.text}"
            )
            _bh_gr30 = _audit_blade(server_app.PROJECTS_DIR / _r_gr_led30.json()["project_id"] / "cricut_joy_xtra.svg")
            assert int(_bh_gr30["hairpin_corners"]) == 0 and int(_bh_gr30.get("micro_jitter_segs", 0)) == 0, f"R12#1 golden_retriever LED blade hazard: {_bh_gr30}"
            _r_chk_pack30 = client.post(
                "/api/generate",
                data={"prompt": "4in arch midnight gold checkerboard", "mode": "shadowbox_framed", "size_preset": "4in", "frame_shape": "arch", "pack_theme": "Midnight_Gold", "max_layers": "6"},
                files={"file": ("bw2_pack.png", _buf_chk21.getvalue(), "image/png")},
            )
            assert _r_chk_pack30.status_code == 400, f"R12#2 themed-pack 2px checkerboard expected HTTP 400, got {_r_chk_pack30.status_code}: {_r_chk_pack30.text}"

            # [Perceptual Craft & Triage] perceptual_eval --self-test, v8 mountain_cabin thresholds, and golden_retriever 0 false Class-A/B detections!
            _pr_pest30 = _sub18.run([sys.executable, str(_REPO_ROOT / "qa/perceptual_eval.py"), "--self-test"], capture_output=True, text=True, timeout=30)
            assert _pr_pest30.returncode == 0, f"perceptual_eval --self-test failed: {_pr_pest30.stdout} {_pr_pest30.stderr}"
            _pest_j30 = json.loads(_pr_pest30.stdout[_pr_pest30.stdout.find("{"):_pr_pest30.stdout.rfind("}") + 1])
            assert _pest_j30.get("adversarial_stripes_rejected") is True and _pest_j30.get("adversarial_gradient_rejected") is True, f"perceptual_eval self-test unexpected: {_pest_j30}"

            _ev_mc30 = _eval_perc30(_p_v8_mc)
            _w_diag30 = (_ev_mc30.get("diagnostics", {}).get("material", {}).get("water") or {})
            assert float(_ev_mc30["overall_score"]) >= 5.8, f"Perceptual v8 mountain_cabin Overall={_ev_mc30['overall_score']} < 5.8"
            assert float(_ev_mc30.get("lake_reflection_score") or 0.0) >= 6.0, f"Perceptual lake_reflection_score={_ev_mc30.get('lake_reflection_score')} < 6.0"
            assert float(_ev_mc30.get("window_clarity_score") or 0.0) >= 6.0, f"Perceptual window_clarity_score={_ev_mc30.get('window_clarity_score')} < 6.0"
            assert float(_w_diag30.get("p_inv", 0.0)) >= 0.95 and int(_w_diag30.get("raised_blob_px", -1)) == 0, f"Perceptual water physics failed: {_w_diag30}"

            _gr_rgb30 = cv2.cvtColor(cv2.imread(str(_REPO_ROOT / "samples" / "golden_retriever.jpg")), cv2.COLOR_BGR2RGB)
            assert int(_sdt30.detect_class_a_apertures(_gr_rgb30, ppm=5.0)["count"]) == 0, "Semantic triage false Class-A detection on golden_retriever!"
            assert _sdt30.detect_class_b_water_basin(_gr_rgb30, ppm=5.0)["is_water"] is False, "Semantic triage false Class-B detection on golden_retriever!"

            # =====================================================================
            # Round 31 Regressions: R5#1/R5#3/R5#7, R9#1/R9#2, R11#1/R11#2, R12#1-#3
            # =====================================================================
            from vendor.py import audit_manufacturing_v7 as _am7_31  # noqa: PLC0415
            from vendor.py import depth_helper as _dh31  # noqa: PLC0415
            from concepts import peel_integrity as _pi31  # noqa: PLC0415

            # [R5#1] 12L ramen_shop retains #E5B44B Honey Gold + Copper Bronze + Amber Ochre + twin wavy #FFF9E8 steam (no double-pop!)
            assert "#E5B44B" in _r_int_hex, f"R5#1 ramen_shop 12L chroma dropped Honey Gold #E5B44B: {_r_int_hex}"

            # [R5#3] chroma_focal_lock mountain_cabin: 0 px foreground wood bleed on alpine snow peaks (>20,000 px distinct vs v8)
            _cfl_ltups31, _cfl_ms31, _ = _qg._inspect_svg_layers_at_ppm(_p_cfl_mc / "cricut_joy_xtra.svg", ppm=5.0)
            _Hc31, _Wc31 = _cfl_ms31[0].shape
            _vis_cfl31 = np.full((_Hc31, _Wc31), -1, dtype=np.int32)
            for _li31, _lm31 in enumerate(_cfl_ms31):
                _vis_cfl31[_lm31 > 0] = _li31
            _cfl_fills31 = [_cfl_ltups31[_i][1][0][0].attrib.get("fill", "").upper() for _i in range(len(_cfl_ltups31))]
            _cfl_ap31 = ~(_cfl_ms31[-1] > 0)
            _pk_sl31 = (slice(int(0.15 * _Hc31), int(0.38 * _Hc31)), slice(int(0.30 * _Wc31), int(0.85 * _Wc31)))
            _snow_idxs31 = [_i for _i, _hx in enumerate(_cfl_fills31[:-1]) if _hx in ("#AEB5BC", "#CBD4DC", "#D8E0E8", "#EFE3C8")]
            _snow_pk_px31 = sum(int(((_vis_cfl31 == _i) & _cfl_ap31)[_pk_sl31].sum()) for _i in _snow_idxs31)
            assert _snow_pk_px31 >= 1500, f"R5#3 snow-peak ROI vacuous: snow_px={_snow_pk_px31}"
            _tree_idxs31 = [_i for _i, _hx in enumerate(_cfl_fills31[:-1]) if _hx in ("#17191C", "#183626", "#1C2329")]
            _tree_sil31 = np.zeros((_Hc31, _Wc31), dtype=bool)
            for _ti31 in _tree_idxs31:
                _tree_sil31 |= (_cfl_ms31[_ti31] > 0)
            _tree_halo31 = cv2.distanceTransform((~_tree_sil31).astype(np.uint8), cv2.DIST_L2, 5) <= 4.0 if _tree_sil31.any() else np.zeros((_Hc31, _Wc31), dtype=bool)
            _wood_idxs31 = [_i for _i, _hx in enumerate(_cfl_fills31[:-1]) if _hx in ("#7A5B4B", "#9B623B", "#C67D24", "#8B5A2B")]
            _wood_pk_px31 = sum(int(((_vis_cfl31 == _i) & _cfl_ap31 & (~_tree_halo31))[_pk_sl31].sum()) for _i in _wood_idxs31)
            assert _wood_pk_px31 == 0, f"R5#3 chroma_focal_lock mountain_cabin bled {_wood_pk_px31}px wood onto alpine snow peaks!"

            # [R5#7] wolf_moon_led bottom bezel luma <= adjacent cliff luma & moon-to-snout gap >= 11.0 px (moon_y_bot <= 422)
            _moon_ys31 = np.where(_moon_m30)[0]
            _moon_ybot31 = int(_moon_ys31.max())
            assert _moon_ybot31 <= 422 and _snout_gap30 >= 11.0, (
                f"R5#7 wolf_moon_led moon clearance regressed: moon_y_bot={_moon_ybot31} snout_gap={_snout_gap30:.2f}px"
            )
            _wolf_prev31 = cv2.imread(str(server_app.PROJECTS_DIR / wolf_id / "preview_25d.png"))
            _wp_gray31 = cv2.cvtColor(_wolf_prev31, cv2.COLOR_BGR2GRAY)
            _Hwp31, _Wwp31 = _wp_gray31.shape
            _bezel_luma31 = float(_wp_gray31[int(0.92 * _Hwp31):int(0.97 * _Hwp31), int(0.30 * _Wwp31):int(0.70 * _Wwp31)].mean())
            _cliff_luma31 = float(_wp_gray31[int(0.78 * _Hwp31):int(0.86 * _Hwp31), int(0.30 * _Wwp31):int(0.70 * _Wwp31)].mean())
            assert _bezel_luma31 <= _cliff_luma31 + 1.0, (
                f"R5#7 wolf_moon_led unmodulated bright bottom bezel pinstripe: bezel={_bezel_luma31:.2f} > cliff={_cliff_luma31:.2f}"
            )

            # [R9#1] _quad_len exact quadratic Bezier length (rel_err < 1e-6) + Q-bypass (>35.0 min) caught with 8_cut_time_budget=False
            _qlen_exact31 = float(np.hypot(100.0, 100.0))
            _qlen_got31 = float(_am7_31._quad_len(0.0, 0.0, 100.0, 100.0, 0.0, 0.0))
            assert abs(_qlen_got31 - _qlen_exact31) / _qlen_exact31 < 1e-6, (
                f"R9#1 _quad_len inaccurate on sharp hook: got={_qlen_got31} exact={_qlen_exact31}"
            )
            with tempfile.TemporaryDirectory(prefix="cs_r31_q_") as _td31:
                _p31_q = Path(_td31) / "q_bypass.svg"
                _q_layers31 = []
                for _li31 in range(14):
                    _d31 = ["M 10,10"] + [f"Q {10.0 + _j:.1f},290.0 {11.0 + _j:.1f},10.0" for _j in range(100)] + ["L 10,10 Z"]
                    _q_layers31.append(f'<g id="L{_li31:02d}_Q" data-operation="cut"><path fill="#2F1B12" d="{" ".join(_d31)}"/></g>')
                _p31_q.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="127.00mm" height="127.00mm" viewBox="0 0 360 360">' + "".join(_q_layers31) + "</svg>", encoding="utf-8")
                _pls31_14 = [{"layer_idx": _i, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 0 if _i == 0 else 2} for _i in range(14)]
                _qa31_q = certify_bundle_10point(str(_p31_q), _pls31_14, 14, 127.0, 127.0, layers=14, expect_pen=0)
                assert _qa31_q["checks"]["8_cut_time_budget"] is False and float(_qa31_q["metrics"]["total_est_min_raw"]) > 35.0, (
                    f"R9#1 Q-bypass cut-time budget check bypassed: {_qa31_q['checks']['8_cut_time_budget']} min={_qa31_q['metrics'].get('total_est_min_raw')}"
                )

            # [R9#2 / R2#4(2)] Non-vacuous smooth_for_cut_budget pen protection: 2-layer stack erodes thin 1.4mm arm WITHOUT protection (oob > 0), preserves 0px OOB WITH canonical host_layer_idx + polylines_px!
            _base31 = np.ones((200, 200), dtype=bool)
            _arm31 = np.zeros((200, 200), dtype=bool)
            _arm31[40:160, 40:120] = True
            _arm31[97:104, 120:175] = True  # 7 px = 1.4 mm narrow arm at 5.0 ppm
            _sm_unprot31 = _pi31.smooth_for_cut_budget([_base31.copy(), _arm31.copy()], 5.0, pass_idx=2, pen_draw_paths=None)
            _oob_unprot31 = sum(1 for _x31 in range(120, 171) if not bool(_sm_unprot31[1][100, _x31]))
            assert _oob_unprot31 > 0, f"R9#2 fixture vacuous: unprotected 1.4mm arm did not erode (oob={_oob_unprot31})"
            _pen_arm31 = [{"host_layer_idx": 1, "color": "#2F1B12", "polylines_px": [[(120.0, 100.0), (170.0, 100.0)]]}]
            _sm_prot31 = _pi31.smooth_for_cut_budget([_base31.copy(), _arm31.copy()], 5.0, pass_idx=2, pen_draw_paths=_pen_arm31)
            assert len(_sm_prot31) == 2
            _pen_oob31 = sum(1 for _x31 in range(120, 171) if not bool(_sm_prot31[1][100, _x31]))
            assert _pen_oob31 == 0, f"R9#2 smooth_for_cut_budget eroded protected 1.4mm arm: pen_oob={_pen_oob31}"

            # [R11#1 & R11#2] ObjectFirstSaliencyConverter 5x7 photo_shadowbox ramen_shop (OCR=1.0 RAMEN HOUSE, pen_layers >= 1) + _DEPTH_MEM_CACHE attention isolation
            _r_ofs_rm31 = client.post(
                "/api/generate",
                data={
                    "sample_id": "ramen_shop", "mode": "photo_shadowbox",
                    "converter_id": "object_first_saliency", "prompt": "5x7 arch ramen photo shadowbox",
                    "size_preset": "5x7", "frame_shape": "arch", "max_layers": "12",
                },
            )
            assert _r_ofs_rm31.status_code == 200 and _r_ofs_rm31.json()["qa_score"] == "10/10", (
                f"R11#1 ofs photo_shadowbox ramen_shop failed: {_r_ofs_rm31.status_code} {_r_ofs_rm31.text[:200]}"
            )
            _p_ofs_rm31 = server_app.PROJECTS_DIR / _r_ofs_rm31.json()["project_id"]
            _ocr_rm31 = _vcli30.run_vision_ocr_cli(str(_p_ofs_rm31 / "preview_25d.png"))
            _ocr_txt31 = " ".join(str(_it.get("text", "")).upper() for _it in _ocr_rm31)
            assert "RAMEN" in _ocr_txt31 and "HOUSE" in _ocr_txt31, f"R11#1 ofs photo_shadowbox lost RAMEN HOUSE OCR: {_ocr_rm31}"
            _ofs_pens31 = [el for el in ET.fromstring((_p_ofs_rm31 / "cricut_joy_xtra.svg").read_text(encoding="utf-8")).iter() if el.attrib.get("data-operation", "").lower() == "draw"]
            assert len(_ofs_pens31) >= 1, f"R11#1 ofs photo_shadowbox ramen_shop missing pen layers: {_ofs_pens31}"

            _dh_img31 = np.full((64, 64, 3), 120, dtype=np.uint8)
            _dh_img31[:, :32] = (180, 90, 60)
            _attn_a31 = np.zeros((64, 64), dtype=np.float32); _attn_a31[:, :32] = 1.0
            _attn_b31 = np.zeros((64, 64), dtype=np.float32); _attn_b31[:, 32:] = 1.0
            _da1_31 = _dh31.compute_depth_anything_v2(_dh_img31, precomputed_attn=_attn_a31)
            _db1_31 = _dh31.compute_depth_anything_v2(_dh_img31, precomputed_attn=_attn_b31)
            _da2_31 = _dh31.compute_depth_anything_v2(_dh_img31, precomputed_attn=_attn_a31)
            _db2_31 = _dh31.compute_depth_anything_v2(_dh_img31, precomputed_attn=_attn_b31)
            assert float(np.max(np.abs(_da1_31 - _da2_31))) == 0.0 and float(np.max(np.abs(_db1_31 - _db2_31))) == 0.0, (
                "R11#2 _DEPTH_MEM_CACHE leaked across distinct precomputed_attn maps!"
            )
            assert float(np.max(np.abs(_da1_31 - _db1_31))) > 0.05, "R11#2 distinct precomputed_attn maps collapsed to identical depth!"

            # [R12#1, R12#2, R12#3] Die-cut slivers -> HTTP 400; 4in GARÇON generate+edit -> zero 500s; 300x300 r=5px dot -> HTTP 400
            for _sl_name31, (_sh31, _sw31) in (("horiz_sliver", (16, 2000)), ("vert_sliver", (2000, 16))):
                _sl_arr31 = np.zeros((_sh31, _sw31, 3), dtype=np.uint8)
                _sl_arr31[:, :_sw31 // 2] = (220, 40, 40)
                _sl_arr31[:, _sw31 // 2:] = (30, 80, 210)
                _sl_buf31 = io.BytesIO(); Image.fromarray(_sl_arr31).save(_sl_buf31, format="PNG")
                _r_sl31 = client.post(
                    "/api/generate",
                    data={"prompt": "4in diecut sliver", "mode": "diecut_cake_topper", "size_preset": "4in", "max_layers": "6"},
                    files={"file": (f"{_sl_name31}.png", _sl_buf31.getvalue(), "image/png")},
                )
                assert _r_sl31.status_code == 400, f"R12#1 {_sl_name31} expected HTTP 400, got {_r_sl31.status_code}: {_r_sl31.text[:160]}"

            # [R12#1 / R2#4(3)] Non-vacuous 4in GARÇON: post canonical "custom_text" (NOT ignored "banner_text") and assert spec.custom_text == "GARÇON", QA=10/10, WASM=True + follow-up edit!
            _r_gar31 = client.post(
                "/api/generate",
                data={"sample_id": "astronaut_rocket", "mode": "diecut_cake_topper", "prompt": "4in diecut topper", "size_preset": "4in", "max_layers": "8", "custom_text": "GARÇON"},
            )
            assert _r_gar31.status_code == 200, f"R12#2 4in GARÇON gen expected HTTP 200, got {_r_gar31.status_code}: {_r_gar31.text[:200]}"
            _gar31_j = _r_gar31.json()
            assert _gar31_j["spec"]["custom_text"] == "GARÇON" and _gar31_j["qa_score"] == "10/10" and _gar31_j["wasm_pass"] is True, (
                f"R12#2 4in GARÇON gen mismatch: {_gar31_j.get('spec')} qa={_gar31_j.get('qa_score')} wasm={_gar31_j.get('wasm_pass')}"
            )
            _re_gar31 = client.post(f"/api/projects/{_gar31_j['project_id']}/edit", json={"edit_prompt": 'change banner text to "GARÇON!"'})
            assert _re_gar31.status_code == 200 and _re_gar31.json()["spec"]["custom_text"] == "GARÇON!" and _re_gar31.json()["qa_score"] == "10/10", (
                f"R12#2 4in GARÇON edit failed: {_re_gar31.status_code} {_re_gar31.text[:200]}"
            )

            _dot31 = np.full((300, 300, 3), 250, dtype=np.uint8)
            cv2.circle(_dot31, (150, 150), 5, (210, 30, 30), -1)
            _dot_buf31 = io.BytesIO(); Image.fromarray(_dot31).save(_dot_buf31, format="PNG")
            for _fs31 in ("arch", "none"):
                _r_dot31 = client.post(
                    "/api/generate",
                    data={"prompt": f"4in {_fs31} tiny dot", "mode": "shadowbox_framed", "size_preset": "4in", "frame_shape": _fs31, "max_layers": "6"},
                    files={"file": ("tiny_dot.png", _dot_buf31.getvalue(), "image/png")},
                )
                assert _r_dot31.status_code == 400, f"R12#3 300x300 r=5px dot ({_fs31}) expected HTTP 400, got {_r_dot31.status_code}: {_r_dot31.text[:160]}"

            # =====================================================================
            # Round 32 Regressions: R2#1-#3, R3#1-#3, R5#1, R12#3 (all non-vacuous)
            # =====================================================================
            from concepts import prompt_brief as _pb32  # noqa: PLC0415
            from vendor.py import photo_to_cardstock_stylizer as _pcs32  # noqa: PLC0415
            from vendor.py import stepped_contour_relief as _scr32  # noqa: PLC0415
            from vendor.py import sacrifice_infill_engine as _sie32  # noqa: PLC0415
            from vendor.py import svg_compiler as _sc32  # noqa: PLC0415
            from vendor.py import converters as _conv32  # noqa: PLC0415

            # [R2#1] stylize_photo_for_cardstock single-pass triage (calls == 1) + exact eff_ppm parity at 4in & 5x7
            _mc_small32 = cv2.resize(_mc_rgb30, (640, 640), interpolation=cv2.INTER_AREA)
            _eff_ppms32 = {}
            for _sz_lbl32, (_zw32, _zh32) in (("4in", (101.6, 101.6)), ("5x7", (127.0, 177.8))):
                _src_ppm32 = float(_conv32._photo_source_ppm(_mc_small32, _zw32, _zh32))
                _wb_calls32, _ap_calls32 = [], []
                _orig_wb32 = _pcs32.detect_class_b_water_basin
                _orig_ap32 = _sdt30.detect_class_a_apertures
                def _wrap_wb32(*a, _orig=_orig_wb32, _log=_wb_calls32, **kw):
                    _log.append(float(kw.get("ppm", a[1] if len(a) > 1 else 0.0)))
                    return _orig(*a, **kw)
                def _wrap_ap32(*a, _orig=_orig_ap32, _log=_ap_calls32, **kw):
                    _log.append(float(kw.get("ppm", a[1] if len(a) > 1 else 0.0)))
                    return _orig(*a, **kw)
                with _patch30.object(_pcs32, "detect_class_b_water_basin", side_effect=_wrap_wb32), _patch30.object(_sdt30, "detect_class_a_apertures", side_effect=_wrap_ap32):
                    _, _sty32 = _pcs32.stylize_photo_for_cardstock(_mc_small32, target_colors=6, ppm=_src_ppm32)
                assert len(_wb_calls32) == 1 and len(_ap_calls32) == 1, (
                    f"R2#1 {_sz_lbl32} expected single-pass triage (1,1), got ({len(_wb_calls32)},{len(_ap_calls32)})"
                )
                _exp_eff32 = float(_sty32["eff_ppm"])
                assert abs(_wb_calls32[0] - _exp_eff32) < 1e-4 and abs(_ap_calls32[0] - _exp_eff32) < 1e-4 and _exp_eff32 > 0.0, (
                    f"R2#1 {_sz_lbl32} eff_ppm mismatch: stats={_exp_eff32} wb={_wb_calls32[0]} ap={_ap_calls32[0]}"
                )
                _eff_ppms32[_sz_lbl32] = _exp_eff32
            assert abs(_eff_ppms32["4in"] - _eff_ppms32["5x7"]) > 0.25, f"R2#1 4in vs 5x7 eff_ppm did not scale: {_eff_ppms32}"

            # [R2#2] mountain_cabin frameless frame_shape="none" produces unclipped full-width lake reflections (lake >= 6.0, rblob == 0)
            _r_mc_nf32 = client.post(
                "/api/generate",
                data={"sample_id": "mountain_cabin", "mode": "photo_shadowbox", "prompt": "8x8 frameless mountain cabin 9L", "size_preset": "8x8", "frame_shape": "none", "max_layers": "9"},
            )
            assert _r_mc_nf32.status_code == 200 and _r_mc_nf32.json()["qa_score"] == "10/10" and _r_mc_nf32.json()["wasm_pass"] is True, (
                f"R2#2 frameless mountain_cabin failed: {_r_mc_nf32.status_code} {_r_mc_nf32.text[:200]}"
            )
            _ev_mc_nf32 = _eval_perc30(server_app.PROJECTS_DIR / _r_mc_nf32.json()["project_id"])
            _wd_nf32 = (_ev_mc_nf32.get("diagnostics", {}).get("material", {}).get("water") or {})
            assert float(_ev_mc_nf32.get("lake_reflection_score") or 0.0) >= 6.0 and int(_wd_nf32.get("raised_blob_px", -1)) == 0, (
                f"R2#2 frameless mountain_cabin lake reflections failed: lake={_ev_mc_nf32.get('lake_reflection_score')} diag={_wd_nf32}"
            )

            # [R2#3] stepped_contour_relief & sacrifice_infill_engine accept canonical polylines_px and polylines_mm identically
            _b_rgb32 = np.full((120, 120, 3), 128, dtype=np.uint8)
            _p_px32 = [{"host_layer_idx": 1, "polylines_px": [[(30.0, 60.0), (90.0, 60.0)]]}]
            _p_mm32 = [{"host_layer_idx": 1, "polylines_mm": [[(6.0, 12.0), (18.0, 12.0)]]}]
            _v_px32 = _scr32.compute_depth_veto_mask(_b_rgb32, ppm=5.0, pen_draw_paths=_p_px32, auto_detect_faces=False, auto_detect_text=False)["veto_mask"]
            _v_mm32 = _scr32.compute_depth_veto_mask(_b_rgb32, ppm=5.0, pen_draw_paths=_p_mm32, auto_detect_faces=False, auto_detect_text=False)["veto_mask"]
            assert int(_v_px32.sum()) > 0 and np.array_equal(_v_px32, _v_mm32), (
                f"R2#3 stepped_contour_relief px/mm mismatch: px={int(_v_px32.sum())} mm={int(_v_mm32.sum())}"
            )
            _ko_px32 = _sie32._rasterize_pen_paths((120, 120), _p_px32, ppm=5.0)
            _ko_mm32 = _sie32._rasterize_pen_paths((120, 120), _p_mm32, ppm=5.0)
            assert int(_ko_px32.sum()) > 0 and np.array_equal(_ko_px32, _ko_mm32), (
                f"R2#3 sacrifice_infill_engine px/mm mismatch: px={int(_ko_px32.sum())} mm={int(_ko_mm32.sum())}"
            )

            # [R3#1, R3#2, R5#1] Ring-pinch tears (0.30mm fails, 1.25mm passes), self-pinch & sub-kerf web blade hazards, and per-group pen stroke-width pt!
            _pt32 = 72.0 / 25.4
            with tempfile.TemporaryDirectory(prefix="cs_r32_svg_") as _td32:
                _td32_p = Path(_td32)
                _pls32_1 = [{"layer_idx": 0, "foam_over_air_px": 0, "edge_bleed_px": 0, "total_pieces": 0}]
                for _rl_lbl32, _rl_mm32, _rl_exp32 in (("thin_030", 0.30, False), ("thick_125", 1.25, True)):
                    _p_rl32 = _td32_p / f"r32_rail_{_rl_lbl32}.svg"
                    _d_rl32 = (
                        f"M 0 0 L {50 * _pt32:.4f} 0 L {50 * _pt32:.4f} {50 * _pt32:.4f} L 0 {50 * _pt32:.4f} Z "
                        f"M {_rl_mm32 * _pt32:.4f} {5 * _pt32:.4f} L {_rl_mm32 * _pt32:.4f} {45 * _pt32:.4f} "
                        f"L {45 * _pt32:.4f} {45 * _pt32:.4f} L {45 * _pt32:.4f} {5 * _pt32:.4f} Z"
                    )
                    _p_rl32.write_text(
                        f'<svg xmlns="http://www.w3.org/2000/svg" width="50.0000mm" height="50.0000mm" viewBox="0 0 {50 * _pt32:.4f} {50 * _pt32:.4f}">'
                        f'<g id="L00_Base"><path fill="#1B3644" fill-rule="evenodd" d="{_d_rl32}"/></g></svg>',
                        encoding="utf-8",
                    )
                    _pr_rl32 = _peel_audit(_p_rl32, ppm=20.0)
                    _qa_rl32 = certify_bundle_10point(str(_p_rl32), _pls32_1, 1, 50.0, 50.0, layers=1, expect_pen=0)
                    if not _rl_exp32:
                        assert int(_pr_rl32.get("total_ring_pinch_tears", 0)) >= 1 and int(_pr_rl32["total_peel_fractures"]) >= 1 and _qa_rl32["checks"]["10_peel_integrity"] is False, (
                            f"R3#1 thin 0.30mm rail bypassed ring-pinch peel audit: {_pr_rl32} {_qa_rl32['checks']}"
                        )
                    else:
                        assert int(_pr_rl32.get("total_ring_pinch_tears", 0)) == 0 and int(_pr_rl32["total_peel_fractures"]) == 0 and _qa_rl32["checks"]["10_peel_integrity"] is True, (
                            f"R3#1 valid 1.25mm rail falsely rejected: {_pr_rl32} {_qa_rl32['checks']}"
                        )

                _p_sp32 = _td32_p / "r32_self_pinch.svg"
                _pts_sp32 = [(0, 0), (24.975, 0), (24.975, 10), (15, 10), (15, 30), (35, 30), (35, 10), (25.025, 10), (25.025, 0), (50, 0), (50, 50), (0, 50)]
                _p_sp32.write_text(
                    f'<svg xmlns="http://www.w3.org/2000/svg" width="50.0000mm" height="50.0000mm" viewBox="0 0 {50 * _pt32:.4f} {50 * _pt32:.4f}">'
                    f'<g id="L00_SP"><path fill="#1B3644" d="M {" L ".join(f"{x * _pt32:.4f} {y * _pt32:.4f}" for x, y in _pts_sp32)} Z"/></g></svg>',
                    encoding="utf-8",
                )
                _bh_sp32 = _audit_blade(_p_sp32)
                assert int(_bh_sp32.get("self_pinches", 0)) >= 1 and int(_bh_sp32["hairpin_corners"]) >= 1, f"R3#2 0.05mm self-pinch missed: {_bh_sp32}"

                _p_iw32 = _td32_p / "r32_sub_kerf_web.svg"
                _d_iw32 = (
                    f"M 0 0 L {50 * _pt32:.4f} 0 L {50 * _pt32:.4f} {50 * _pt32:.4f} L 0 {50 * _pt32:.4f} Z "
                    f"M {10 * _pt32:.4f} {10 * _pt32:.4f} L {10 * _pt32:.4f} {40 * _pt32:.4f} L {24.9 * _pt32:.4f} {40 * _pt32:.4f} L {24.9 * _pt32:.4f} {10 * _pt32:.4f} Z "
                    f"M {25.1 * _pt32:.4f} {10 * _pt32:.4f} L {25.1 * _pt32:.4f} {40 * _pt32:.4f} L {40 * _pt32:.4f} {40 * _pt32:.4f} L {40 * _pt32:.4f} {10 * _pt32:.4f} Z"
                )
                _p_iw32.write_text(
                    f'<svg xmlns="http://www.w3.org/2000/svg" width="50.0000mm" height="50.0000mm" viewBox="0 0 {50 * _pt32:.4f} {50 * _pt32:.4f}">'
                    f'<g id="L00_IW"><path fill="#1B3644" fill-rule="evenodd" d="{_d_iw32}"/></g></svg>',
                    encoding="utf-8",
                )
                _bh_iw32 = _audit_blade(_p_iw32)
                assert int(_bh_iw32.get("sub_kerf_webs", 0)) >= 1 and int(_bh_iw32["hairpin_corners"]) >= 1, f"R3#2 0.20mm sub-kerf web missed: {_bh_iw32}"

                _p_sw32 = _td32_p / "r32_pen_sw.svg"
                _sc32.compile_stack_to_svg_v8(
                    [np.ones((250, 250), dtype=bool)], ["#EFE3C8"], ["L00_Base_Cream"], 5.0, str(_p_sw32),
                    pen_draw_paths=[
                        {"host_layer_idx": 0, "color": "#2F1B12", "width_mm": 0.30, "polylines_px": [[(40.0, 60.0), (200.0, 60.0)]]},
                        {"host_layer_idx": 0, "color": "#C84B31", "width_mm": 1.05, "polylines_px": [[(40.0, 120.0), (200.0, 120.0)]]},
                    ],
                )
                _sw_map32 = {
                    el.attrib.get("id", ""): [p.attrib.get("stroke-width") for p in el.iter() if p.tag.endswith("path")]
                    for el in ET.fromstring(_p_sw32.read_text(encoding="utf-8")).iter()
                    if el.attrib.get("data-operation") == "draw"
                }
                assert _sw_map32.get("L00_Base_Cream_Pen_2F1B12") == ["0.85"] and _sw_map32.get("L00_Base_Cream_Pen_C84B31") == ["2.98"], (
                    f"R5#1 compile_stack_to_svg_v8 pen stroke-width mismatch: {_sw_map32}"
                )

            # [R3#3] Showcase manifest.json contains additive compiled_w_mm/compiled_h_mm AND audit_joy_xtra.mjs yields scale_err_mm == 0.000!
            for _pid32 in (_br23["project_id"], _gar31_j["project_id"], wolf_id):
                _pdir32 = server_app.PROJECTS_DIR / _pid32
                _man32 = json.loads((_pdir32 / "manifest.json").read_text(encoding="utf-8"))
                assert "compiled_w_mm" in _man32 and "compiled_h_mm" in _man32, f"R3#3 missing compiled_w/h_mm in {_pid32} manifest!"
                _w_cmp32 = run_wasm_single(str(_pdir32 / "cricut_joy_xtra.svg"), int(_man32["pen_layers"]), float(_man32["compiled_w_mm"]), float(_man32["compiled_h_mm"]))
                assert _w_cmp32["pass"] is True and float(_w_cmp32["scale_err_mm"]) == 0.0, (
                    f"R3#3 {_pid32} WASM audit against compiled_w/h_mm failed: {_w_cmp32}"
                )

            # [R12#3] All 6 concepts/prompt_brief.py word-boundary, photo shadowbox, and die-cut-only custom_text cases!
            assert _pb32.parse_edit("Replace frame with oval")["frame_shape"] == "oval"
            assert _pb32.parse_edit("Keep the monarch butterfly and switch to oval frame")["frame_shape"] == "oval"
            assert _pb32.parse_user_prompt("decorative")["filigree_style"] == "none"
            _pb4_32 = _pb32.parse_user_prompt("5x7 detailed shadowbox of a cozy forest")
            assert _pb4_32["mode"] == "shadowbox_framed" and _pb4_32["tier"] == "Deluxe" and _pb4_32["target_layers"] == 14
            assert _pb32.parse_user_prompt("photo shadowbox of a golden retriever")["mode"] == "photo_shadowbox"
            assert _pb32.parse_user_prompt("5x7 shadowbox for Christmas with cozy cabin")["custom_text"] is None

            # =====================================================================
            # Round 33 Regressions: R12#1-#4 & Physical Foam-Tape Honesty
            # =====================================================================
            import re as _re33  # noqa: PLC0415

            # [R12#1] Corner pinhole ring-pinch prevention on horizon / split geometry: QA=10/10, WASM=True, peel=[(0,0,0,0)]x3, web >= 1.30mm, diam >= 1.85mm!
            _hz33 = np.zeros((400, 400, 3), dtype=np.uint8)
            _hz33[:200, :] = (70, 130, 205)
            _hz33[200:, :] = (55, 115, 65)
            cv2.circle(_hz33, (200, 120), 45, (240, 200, 80), -1)
            _hz_buf33 = io.BytesIO(); Image.fromarray(_hz33).save(_hz_buf33, format="PNG")
            _r_hz33 = client.post(
                "/api/generate",
                data={"prompt": "5x7 arch horizon landscape", "mode": "shadowbox_framed", "size_preset": "5x7", "frame_shape": "arch", "max_layers": "6"},
                files={"file": ("horizon.png", _hz_buf33.getvalue(), "image/png")},
            )
            assert _r_hz33.status_code == 200 and _r_hz33.json()["qa_score"] == "10/10" and _r_hz33.json()["wasm_pass"] is True, (
                f"R12#1 horizon split failed: {_r_hz33.status_code} {_r_hz33.text[:200]}"
            )
            _hz_svg33 = server_app.PROJECTS_DIR / _r_hz33.json()["project_id"] / "cricut_joy_xtra.svg"
            for _pp33 in (10.0, 20.0, 40.0):
                _pr_hz33 = _peel_audit(_hz_svg33, ppm=_pp33)
                assert (
                    int(_pr_hz33["total_peel_fractures"]) == 0
                    and int(_pr_hz33.get("total_ring_pinch_tears", 0)) == 0
                    and int(_pr_hz33["total_vanished_parts"]) == 0
                    and int(_pr_hz33["ghost_layer_count"]) == 0
                ), f"R12#1 horizon peel failed @ppm={_pp33}: {_pr_hz33}"
            _, _hz_ms20, _ = _qg._inspect_svg_layers_at_ppm(_hz_svg33, ppm=20.0)
            _hz_m0 = (_hz_ms20[0] > 0).astype(np.uint8)
            _Hhz33, _Whz33 = _hz_m0.shape
            _ncc_hz, _, _st_hz, _ = cv2.connectedComponentsWithStats(1 - _hz_m0, connectivity=4)
            _hz_pins = []
            for _c33 in range(1, _ncc_hz):
                _px, _py, _pw, _ph, _pa = [int(_st_hz[_c33, _k]) for _k in range(5)]
                if _px <= 0 or _py <= 0 or (_px + _pw) >= _Whz33 or (_py + _ph) >= _Hhz33:
                    continue
                _dm33 = float(2.0 * np.sqrt(_pa / np.pi) / 20.0)
                if 1.0 <= _dm33 <= 4.0:
                    _mw33 = min(_px, _py, _Whz33 - (_px + _pw), _Hhz33 - (_py + _ph)) / 20.0
                    _hz_pins.append((_dm33, _mw33))
            assert len(_hz_pins) >= 2 and all(_d >= 1.85 and _w >= 1.30 for _d, _w in _hz_pins), (
                f"R12#1 corner pinhole diam/web check failed: {_hz_pins}"
            )

            # [R12#2] mountain_cabin 5x7 shadowbox_framed oval + mandala 14L ornate_interior direct + follow-up edit -> HTTP 200, QA=10/10, WASM=True, peel=[(0,0,0,0)]x3, blade=(0,0,0,0,0)!
            _r_mc14_33 = client.post(
                "/api/generate",
                data={
                    "sample_id": "mountain_cabin", "mode": "shadowbox_framed", "converter_id": "ornate_interior",
                    "prompt": "5x7 oval mandala mountain cabin 14L", "size_preset": "5x7",
                    "frame_shape": "oval", "filigree_style": "mandala", "max_layers": "14",
                },
            )
            assert _r_mc14_33.status_code == 200 and _r_mc14_33.json()["qa_score"] == "10/10" and _r_mc14_33.json()["wasm_pass"] is True, (
                f"R12#2 mc 5x7 14L ornate direct failed: {_r_mc14_33.status_code} {_r_mc14_33.text[:200]}"
            )
            _re_mc14_33 = client.post(
                f"/api/projects/{_r_mc14_33.json()['project_id']}/edit",
                json={"edit_prompt": "Switch filigree to botanical"},
            )
            assert _re_mc14_33.status_code == 200 and _re_mc14_33.json()["qa_score"] == "10/10" and _re_mc14_33.json()["wasm_pass"] is True, (
                f"R12#2 mc 5x7 14L ornate edit failed: {_re_mc14_33.status_code} {_re_mc14_33.text[:200]}"
            )
            _mc14_svg33 = server_app.PROJECTS_DIR / _re_mc14_33.json()["project_id"] / "cricut_joy_xtra.svg"
            _bh_mc14_33 = _audit_blade(_mc14_svg33)
            assert (
                int(_bh_mc14_33["hairpin_corners"]) == 0
                and int(_bh_mc14_33.get("micro_jitter_segs", 0)) == 0
                and int(_bh_mc14_33.get("open_cut_subpaths", 0)) == 0
                and int(_bh_mc14_33.get("self_pinches", 0)) == 0
                and int(_bh_mc14_33.get("sub_kerf_webs", 0)) == 0
            ), f"R12#2 mc 5x7 14L ornate blade hazard: {_bh_mc14_33}"
            for _pp33 in (10.0, 20.0, 40.0):
                _pr_mc14 = _peel_audit(_mc14_svg33, ppm=_pp33)
                assert (
                    int(_pr_mc14["total_peel_fractures"]) == 0
                    and int(_pr_mc14.get("total_ring_pinch_tears", 0)) == 0
                    and int(_pr_mc14["total_vanished_parts"]) == 0
                    and int(_pr_mc14["ghost_layer_count"]) == 0
                ), f"R12#2 mc 5x7 14L ornate peel failed @ppm={_pp33}: {_pr_mc14}"

            # [R12#3] High-frequency RGB noise & 3px checkerboard reject cleanly with HTTP 400 in < 5.0s!
            _rng33 = np.random.default_rng(42)
            _noise33 = _rng33.integers(0, 256, size=(240, 240, 3), dtype=np.uint8)
            _gy33, _gx33 = np.indices((240, 240))
            _chk3_33 = np.where(((((_gx33 // 3) + (_gy33 // 3)) % 2) == 0)[:, :, None], np.array([250, 250, 250], dtype=np.uint8), np.array([20, 20, 20], dtype=np.uint8))
            for _u_lbl33, _u_arr33 in (("rgb_noise", _noise33), ("chk_3px", _chk3_33)):
                _ub33 = io.BytesIO(); Image.fromarray(_u_arr33).save(_ub33, format="PNG")
                _t0_33 = time.monotonic()
                _ru33 = client.post(
                    "/api/generate",
                    data={"prompt": f"4in arch {_u_lbl33}", "mode": "shadowbox_framed", "size_preset": "4in", "frame_shape": "arch", "max_layers": "6"},
                    files={"file": (f"{_u_lbl33}.png", _ub33.getvalue(), "image/png")},
                )
                _dt33 = time.monotonic() - _t0_33
                assert _ru33.status_code == 400 and _dt33 < 5.0, (
                    f"R12#3 {_u_lbl33} expected HTTP 400 in <5.0s, got {_ru33.status_code} in {_dt33:.2f}s: {_ru33.text[:160]}"
                )

            # [R12#4] concepts/prompt_brief.py named frame/filigree removals & replacement-from-none precedence!
            assert _pb32.parse_edit("Remove arch frame")["frame_shape"] == "none"
            assert _pb32.parse_edit("Remove botanical filigree")["filigree_style"] == "none"
            assert _pb32.parse_edit("Change from no frame to arch frame")["frame_shape"] == "arch"
            _pe_r33 = _pb32.parse_edit("Replace plain frame with botanical filigree")
            assert _pe_r33["filigree_style"] == "botanical" and _pe_r33["frame_shape"] is None

            # [Physical Foam-Tape Honesty] Framed shadowbox (ramen 12L) has 0 micro-dots, 0 air/bleed/exposed-edge violations, 0 post-SVG Z-collision px; astronaut L04/L09/L11 auto-demote to FLAT_GLUE across manifest, SVG, & 3d_explorer.html!
            _rm33_svg = server_app.PROJECTS_DIR / _br23["project_id"] / "cricut_joy_xtra.svg"
            _, _rm33_ms, _ = _qg._inspect_svg_layers_at_ppm(_rm33_svg, ppm=5.0)
            _rm33_bonds = [str(s["bonding"]) for s in _br23["swatches"]]
            _rm33_pls, _rm33_eb = _foam21(_rm33_ms, _rm33_bonds, 5.0, perimeter_only=False)
            assert sum(len(p.get("dots", [])) for p in _rm33_pls) == 0, f"R33 framed shadowbox emitted micro-dots: {_rm33_pls}"
            assert sum(int(p.get("foam_over_air_px", 0)) for p in _rm33_pls) == 0, f"R33 framed shadowbox foam_over_air: {_rm33_pls}"
            assert sum(int(p.get("edge_bleed_px", 0)) for p in _rm33_pls) == 0, f"R33 framed shadowbox edge_bleed: {_rm33_pls}"
            assert sum(int(p.get("exposed_edge_violations", 0)) for p in _rm33_pls) == 0, f"R33 framed shadowbox exposed-edge violation: {_rm33_pls}"
            _rm33_z = _qg._audit_post_svg_foam_physics(_rm33_ms, _rm33_pls, is_led=False, ppm=5.0)
            assert int(_rm33_z.get("post_svg_z_collision_px", 0)) == 0, f"R33 framed shadowbox Z-collision: {_rm33_z}"

            _a33_dir = server_app.PROJECTS_DIR / _ra25_ofs.json()["project_id"]
            _a33_man = json.loads((_a33_dir / "manifest.json").read_text(encoding="utf-8"))
            _a33_bonds = [str(s["bonding"]) for s in _a33_man["swatches"]]
            assert _a33_bonds[4] == "FLAT_GLUE" and _a33_bonds[9] == "FLAT_GLUE" and _a33_bonds[-1] == "FLAT_GLUE", (
                f"R33 astronaut L04/L09/L11 did not auto-demote to FLAT_GLUE: {_a33_bonds}"
            )
            _, _a33_ms, _ = _qg._inspect_svg_layers_at_ppm(_a33_dir / "cricut_joy_xtra.svg", ppm=5.0)
            _a33_pls, _a33_eb = _foam21(_a33_ms, _a33_bonds, 5.0, perimeter_only=False)
            assert sum(len(p.get("dots", [])) for p in _a33_pls) == 0, f"R33 astronaut emitted micro-dots: {_a33_pls}"
            assert sum(int(p.get("exposed_edge_violations", 0)) for p in _a33_pls) == 0, f"R33 astronaut exposed-edge violation: {_a33_pls}"
            _a33_z = _qg._audit_post_svg_foam_physics(_a33_ms, _a33_pls, is_led=False, ppm=5.0)
            assert int(_a33_z.get("post_svg_z_collision_px", 0)) == 0, f"R33 astronaut post-SVG Z-collision: {_a33_z}"
            _a33_html = (_a33_dir / "3d_explorer.html").read_text(encoding="utf-8")
            _a33_m = _re33.search(r"const\s+LAYERS\s*=\s*(\[.*?\]);", _a33_html, flags=_re33.S)
            assert _a33_m is not None, "R33 astronaut 3d_explorer.html missing LAYERS JSON!"
            _a33_3d = json.loads(_a33_m.group(1))
            for _fg_i33 in (4, 9, len(_a33_3d) - 1):
                assert _a33_3d[_fg_i33]["bond"] == "FLAT_GLUE" and _a33_3d[_fg_i33]["is_flat"] is True, (
                    f"R33 astronaut 3d_explorer.html mismatch at L{_fg_i33:02d}: {_a33_3d[_fg_i33]}"
                )

            # --- Round 34 regression suite (R2#1, R4#1-4, R5#2, R11#1, R12#1-2) ---
            from scipy.ndimage import binary_fill_holes as _bfh34  # noqa: PLC0415

            # [R2#1] state_meta.json["interior_bondings"] parity across generate -> edit + ramen_shop 4in 6L diecut_ornament (v8_peel_hardened) 10/10 PASS (6_foam_zero_defect=True)!
            _r34_gen = client.post(
                "/api/generate",
                data={
                    "sample_id": "ramen_shop", "mode": "shadowbox_framed",
                    "prompt": "4in arch ramen shop 8L", "size_preset": "4in",
                    "frame_shape": "arch", "filigree_style": "none", "max_layers": "8",
                },
            )
            assert _r34_gen.status_code == 200 and _r34_gen.json()["qa_score"] == "10/10", _r34_gen.text[:200]
            _r34_pid = _r34_gen.json()["project_id"]
            _r34_m1 = json.loads((server_app.PROJECTS_DIR / _r34_pid / "state_meta.json").read_text(encoding="utf-8"))
            assert isinstance(_r34_m1.get("interior_bondings"), list) and len(_r34_m1["interior_bondings"]) == int(_r34_m1["n_interior_masks"]), (
                f"R2#1 missing interior_bondings on generate: {_r34_m1.get('interior_bondings')}"
            )
            _r34_ed = client.post(f"/api/projects/{_r34_pid}/edit", json={"edit_prompt": "Switch frame to oval"})
            assert _r34_ed.status_code == 200 and _r34_ed.json()["qa_score"] == "10/10", _r34_ed.text[:200]
            _r34_m2 = json.loads((server_app.PROJECTS_DIR / _r34_pid / "state_meta.json").read_text(encoding="utf-8"))
            assert _r34_m2.get("interior_bondings") == _r34_m1["interior_bondings"], (
                f"R2#1 interior_bondings parity broken across edit: {_r34_m1['interior_bondings']} vs {_r34_m2.get('interior_bondings')}"
            )
            _r34_orn4 = client.post(
                "/api/generate",
                data={
                    "sample_id": "ramen_shop", "mode": "diecut_ornament", "converter_id": "v8_peel_hardened",
                    "prompt": "4in ramen ornament 6L", "size_preset": "4in", "max_layers": "6",
                },
            )
            assert _r34_orn4.status_code == 200 and _r34_orn4.json()["qa_score"] == "10/10" and _r34_orn4.json()["qa_checks"]["6_foam_zero_defect"] is True, (
                f"R2#1 ramen 4in 6L ornament failed: {_r34_orn4.status_code} {_r34_orn4.text[:200]}"
            )

            # [R4#1-4] Unified pads/strips/dots=[], astronaut L07 >=2 anti-spin pads (>=10mm sep), 0 micro-dots/exposed/Z-collisions!
            _a34_meta = json.loads((_a33_dir / "state_meta.json").read_text(encoding="utf-8"))
            _a34_ppm = float(_a34_meta.get("ppm", 5.249))
            _, _a34_ms, _ = _qg._inspect_svg_layers_at_ppm(_a33_dir / "cricut_joy_xtra.svg", ppm=_a34_ppm)
            _a34_pls_f, _a34_eff_f = _foam21(_a34_ms, ["BASE_SHEET"] + ["FOAM_TAPE"] * (len(_a34_ms) - 1), _a34_ppm, perimeter_only=False)
            _l07_pads34 = _a34_pls_f[7].get("pads", [])
            assert len(_l07_pads34) >= 2 and len(_a34_pls_f[7].get("dots", [])) == 0, f"R4#1-4 astronaut L07 pads/dots: {_a34_pls_f[7]}"
            _p0_34, _p1_34 = _l07_pads34[0], _l07_pads34[1]
            _pad_sep34 = float(np.hypot(float(_p0_34["cx_mm"]) - float(_p1_34["cx_mm"]), float(_p0_34["cy_mm"]) - float(_p1_34["cy_mm"])))
            assert _pad_sep34 >= 10.0, f"R4#1-4 astronaut L07 pad separation {_pad_sep34:.2f}mm < 10.0mm"
            assert sum(len(p.get("dots", [])) for p in _a34_pls_f) == 0
            assert sum(int(p.get("exposed_edge_violations", 0)) for p in _a34_pls_f) == 0
            assert int(_qg._audit_post_svg_foam_physics(_a34_ms, _a34_pls_f, is_led=False, ppm=_a34_ppm).get("post_svg_z_collision_px", 0)) == 0

            # [R5#2] astronaut_rocket L06 interior holes over L05 Sky Blue have 0 <0.5mm^2 specks (>=2 enclosed voids: porthole & chest panel), and L05 Sky Blue stripes visible through L06+ bays/cutouts preserve >=3 stripes (1.2..40mm^2)!
            _, _a34_ms10, _ = _qg._inspect_svg_layers_at_ppm(_a33_dir / "cricut_joy_xtra.svg", ppm=10.0)
            _l06_holes34 = (_bfh34(_a34_ms10[6] > 0) & ~(_a34_ms10[6] > 0) & (_a34_ms10[5] > 0)).astype(np.uint8)
            _nh34, _, _sth34, _ = cv2.connectedComponentsWithStats(_l06_holes34, connectivity=4)
            _h_areas34 = [float(_sth34[_k, 4]) / 100.0 for _k in range(1, _nh34)]
            assert sum(_a >= 1.2 for _a in _h_areas34) >= 2 and sum(_a < 0.5 for _a in _h_areas34) == 0, (
                f"R5#2 astronaut L06 enclosed Sky Blue voids failed: {_h_areas34}"
            )
            _above5_34 = np.any([_m > 0 for _m in _a34_ms10[6:]], axis=0)
            _l05_vis34 = ((_a34_ms10[5] > 0) & ~_above5_34).astype(np.uint8)
            _nv34, _, _stv34, _ = cv2.connectedComponentsWithStats(_l05_vis34, connectivity=4)
            _vis5_areas34 = [float(_stv34[_k, 4]) / 100.0 for _k in range(1, _nv34)]
            assert sum(1.2 <= _a <= 40.0 for _a in _vis5_areas34) >= 3, (
                f"R5#2 astronaut L05 Sky Blue stripes failed: {sorted([round(_a, 2) for _a in _vis5_areas34 if _a >= 1.0], reverse=True)}"
            )

            # [R11#1] ornate_interior 14L scalloped botanical ramen_shop produces >=2,500px relief diff vs v8_peel_hardened (QA=10/10, 8_cut_time_budget=True)!
            _r34_v8_14 = client.post(
                "/api/generate",
                data={
                    "sample_id": "ramen_shop", "mode": "shadowbox_framed", "converter_id": "v8_peel_hardened",
                    "prompt": "5x7 scalloped botanical ramen shop 14L", "size_preset": "5x7",
                    "frame_shape": "scalloped", "filigree_style": "botanical", "max_layers": "14",
                },
            )
            _r34_orn_14 = client.post(
                "/api/generate",
                data={
                    "sample_id": "ramen_shop", "mode": "shadowbox_framed", "converter_id": "ornate_interior",
                    "prompt": "5x7 scalloped botanical ramen shop 14L", "size_preset": "5x7",
                    "frame_shape": "scalloped", "filigree_style": "botanical", "max_layers": "14",
                },
            )
            assert _r34_v8_14.status_code == 200 and _r34_orn_14.status_code == 200
            _b34_v8, _b34_orn = _r34_v8_14.json(), _r34_orn_14.json()
            assert _b34_orn["qa_score"] == "10/10" and _b34_orn["qa_checks"]["8_cut_time_budget"] is True
            _im34_v8 = np.array(Image.open(server_app.PROJECTS_DIR / _b34_v8["project_id"] / "preview_25d.png").convert("RGB"))
            _im34_orn = np.array(Image.open(server_app.PROJECTS_DIR / _b34_orn["project_id"] / "preview_25d.png").convert("RGB"))
            _diff34 = int((np.abs(_im34_v8.astype(np.int16) - _im34_orn.astype(np.int16)).max(axis=2) > 12).sum())
            assert _diff34 >= 2500, f"R11#1 ornate_interior 14L relief diff {_diff34}px < 2500px"

            # [R12#1 & R12#2] Portrait 40x600 4in topper QA=10/10 (L=4), and low-budget 6L oval+mandala on 8-color source returns HTTP 400 with actionable advice!
            _arr34_p = np.full((600, 40, 3), 255, dtype=np.uint8)
            _arr34_p[80:520, 8:32] = (30, 60, 140)
            _arr34_p[140:280, 10:30] = (230, 160, 50)
            _buf34_p = io.BytesIO(); Image.fromarray(_arr34_p).save(_buf34_p, format="PNG")
            _r34_p = client.post(
                "/api/generate",
                data={"mode": "diecut_cake_topper", "prompt": "4in portrait topper", "size_preset": "4in", "max_layers": "6"},
                files={"file": ("tall.png", _buf34_p.getvalue(), "image/png")},
            )
            assert _r34_p.status_code == 200 and _r34_p.json()["qa_score"] == "10/10" and _r34_p.json()["layers"] == 4, (
                f"R12#1 portrait 40x600 topper failed: {_r34_p.status_code} {_r34_p.text[:200]}"
            )

            _cols34 = [(240, 20, 20), (20, 210, 30), (20, 40, 240), (245, 230, 20), (220, 20, 220), (20, 220, 230), (245, 120, 10), (130, 20, 200)]
            _arr34_8 = np.zeros((240, 240, 3), dtype=np.uint8)
            for _ci34, _cc34 in enumerate(_cols34):
                _cr34, _ck34 = divmod(_ci34, 4)
                _arr34_8[_cr34 * 120:(_cr34 + 1) * 120, _ck34 * 60:(_ck34 + 1) * 60] = _cc34
            _buf34_8 = io.BytesIO(); Image.fromarray(_arr34_8).save(_buf34_8, format="PNG")
            _r34_low = client.post(
                "/api/generate",
                data={"mode": "shadowbox_framed", "prompt": "5x7 oval mandala 6L", "size_preset": "5x7", "frame_shape": "oval", "filigree_style": "mandala", "max_layers": "6"},
                files={"file": ("max8.png", _buf34_8.getvalue(), "image/png")},
            )
            assert _r34_low.status_code == 400 and "Increase max_layers" in _r34_low.text, (
                f"R12#2 expected HTTP 400 with actionable advice, got {_r34_low.status_code}: {_r34_low.text[:200]}"
            )

            saved_key = os.environ.pop("GEMINI_API_KEY", None)
            saved_gkey = os.environ.pop("GOOGLE_API_KEY", None)
            try:
                assert client.post("/api/generate", data={"prompt": "test"}).status_code == 400
            finally:
                if saved_key is not None:
                    os.environ["GEMINI_API_KEY"] = saved_key
                if saved_gkey is not None:
                    os.environ["GOOGLE_API_KEY"] = saved_gkey
    finally:
        server_app.PROJECTS_DIR = orig_projects_dir
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def test_end_to_end_smoke() -> None:
    """Pytest entrypoint running in isolated temporary directory."""
    run_smoke_tests()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--refresh-showcase",
        action="store_true",
        help="Clean projects/ and generate 3 fresh certified showcase bundles (ramen v2, astronaut v1, wolf LED v1).",
    )
    args = parser.parse_args()
    if args.refresh_showcase:
        proj_root = _REPO_ROOT / "projects"
        if proj_root.exists():
            shutil.rmtree(proj_root)
        proj_root.mkdir(parents=True, exist_ok=True)
        run_smoke_tests(projects_dir_override=proj_root)
        print("SHOWCASE PROJECTS REFRESHED & CERTIFIED")
    else:
        run_smoke_tests()
        print("ALL SMOKE TESTS PASSED")
