"""Deterministic headless Chrome E2E & visual screenshot golden regression suite for Cardstock Studio UI.

Usage:
    .venv/bin/python3 -u qa/test_ui_e2e_and_goldens.py
    .venv/bin/python3 -u qa/test_ui_e2e_and_goldens.py --update-goldens
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.maker_suite import build_maker_suite_preview
from engine.stash_test_coupon import compile_test_cut_coupon_svg
from engine.tsuri_heatmap_and_jig import (
    analyze_svg_tsuri_bridge_heatmap,
    compile_corner_registration_jig_svg,
)
from server import app as prod_app

CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
GOLDENS_DIR = ROOT / "qa" / "ui_goldens"
DIFFS_DIR = GOLDENS_DIR / "_diffs"

_FREEZE_ANIMATIONS_JS = """
(() => {
  const inject = () => {
    if (document.getElementById("__cs_freeze_css")) return;
    const style = document.createElement("style");
    style.id = "__cs_freeze_css";
    style.textContent = `
      *, *::before, *::after {
        transition-duration: 0s !important;
        transition-delay: 0s !important;
        animation-duration: 0s !important;
        animation-delay: 0s !important;
        scroll-behavior: auto !important;
        caret-color: transparent !important;
      }
    `;
    (document.head || document.documentElement).appendChild(style);
  };
  if (document.head || document.documentElement) inject();
  document.addEventListener("DOMContentLoaded", inject, { once: true });
})();
"""


# ---------------------------------------------------------------------------
# Minimal Pure-Stdlib RFC 6455 WebSocket CDP Client
# ---------------------------------------------------------------------------

class _CdpClient:
    def __init__(self, ws_url: str, timeout: float = 20.0) -> None:
        m = re.match(r"^ws://([^:/]+):(\d+)(/.*)$", ws_url)
        if not m:
            raise ValueError(f"Unsupported ws_url: {ws_url!r}")
        host, port, path = m.group(1), int(m.group(2)), m.group(3)
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        ).encode("ascii")
        self._sock.sendall(req)
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise RuntimeError("WebSocket handshake closed prematurely")
            buf += chunk
        head, rest = buf.split(b"\r\n\r\n", 1)
        if b"101 " not in head.splitlines()[0]:
            raise RuntimeError(f"WebSocket handshake failed: {head!r}")
        self._rx_buf = bytearray(rest)
        self._next_id = 1
        self.events: List[Dict[str, Any]] = []

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass

    def _recv_exact(self, n: int) -> bytes:
        while len(self._rx_buf) < n:
            chunk = self._sock.recv(65536)
            if not chunk:
                raise RuntimeError("CDP socket closed")
            self._rx_buf.extend(chunk)
        out = bytes(self._rx_buf[:n])
        del self._rx_buf[:n]
        return out

    def _send_frame(self, payload: bytes, opcode: int = 0x1) -> None:
        mask_key = os.urandom(4)
        header = bytearray([0x80 | opcode])
        ln = len(payload)
        if ln < 126:
            header.append(0x80 | ln)
        elif ln < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", ln))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", ln))
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def _recv_message(self) -> Optional[Dict[str, Any]]:
        chunks: List[bytes] = []
        while True:
            b1, b2 = self._recv_exact(2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            ln = b2 & 0x7F
            if ln == 126:
                ln = struct.unpack("!H", self._recv_exact(2))[0]
            elif ln == 127:
                ln = struct.unpack("!Q", self._recv_exact(8))[0]
            mask_key = self._recv_exact(4) if masked else b""
            data = self._recv_exact(ln)
            if masked:
                data = bytes(b ^ mask_key[i % 4] for i, b in enumerate(data))
            if opcode == 0x8:
                return None
            if opcode == 0x9:
                self._send_frame(data, opcode=0xA)
                continue
            if opcode == 0xA:
                continue
            chunks.append(data)
            if fin:
                break
        raw = b"".join(chunks).decode("utf-8")
        return json.loads(raw)

    def call(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        cid = self._next_id
        self._next_id += 1
        msg = json.dumps({"id": cid, "method": method, "params": params or {}})
        self._send_frame(msg.encode("utf-8"))
        while True:
            ev = self._recv_message()
            if ev is None:
                raise RuntimeError("CDP connection closed while waiting for response")
            if ev.get("id") == cid:
                if "error" in ev:
                    raise RuntimeError(f"CDP {method} failed: {ev['error']}")
                return ev.get("result") or {}
            self.events.append(ev)

    def drain_events(self, wait_s: float = 0.05) -> None:
        old = self._sock.gettimeout()
        self._sock.settimeout(wait_s)
        try:
            while True:
                ev = self._recv_message()
                if ev is None:
                    break
                self.events.append(ev)
        except (socket.timeout, TimeoutError):
            pass
        finally:
            self._sock.settimeout(old)

    def eval_js(self, expr: str) -> Any:
        res = self.call(
            "Runtime.evaluate",
            {
                "expression": f"(async () => {{ {expr} }})()",
                "awaitPromise": True,
                "returnByValue": True,
            },
        )
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return (res.get("result") or {}).get("value")

    def wait_for(self, predicate_js: str, timeout_s: float = 10.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            val = self.eval_js(f"return Boolean({predicate_js});")
            if val:
                return
            time.sleep(0.05)
        raise TimeoutError(f"Timed out waiting for condition: {predicate_js}")

    def set_viewport(self, width: int, height: int) -> None:
        self.call(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": width,
                "height": height,
                "deviceScaleFactor": 1,
                "mobile": False,
            },
        )

    def screenshot_png(self) -> bytes:
        self.eval_js("await document.fonts?.ready; return true;")
        self.drain_events(0.04)
        res = self.call("Page.captureScreenshot", {"format": "png", "fromSurface": True})
        return base64.b64decode(res["data"])


# ---------------------------------------------------------------------------
# Deterministic Mock Fixture Studio Backend
# ---------------------------------------------------------------------------

def _make_stub_png(bg: Tuple[int, int, int], accent: Tuple[int, int, int], accent2: Tuple[int, int, int], label: str) -> bytes:
    im = Image.new("RGB", (480, 640), bg)
    d = ImageDraw.Draw(im)
    d.rectangle([24, 24, 456, 616], outline=accent2, width=8)
    d.ellipse([120, 110, 360, 350], fill=accent)
    d.polygon([(240, 200), (90, 560), (390, 560)], fill=accent2)
    d.rectangle([140, 520, 340, 590], fill=bg, outline=accent, width=4)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _make_stub_3d_html(title: str) -> str:
    return (
        "<!doctype html><html><body style='margin:0;background:#161513;color:#f3ede2;"
        "font-family:sans-serif;display:flex;align-items:center;justify-content:center;height:100vh'>"
        f"<div style='text-align:center'><h3>3D Stack Explorer</h3><p>{title}</p></div></body></html>"
    )


def _create_deterministic_mock_app() -> Tuple[FastAPI, Dict[str, Any]]:
    app = FastAPI()
    state_box: Dict[str, Any] = {
        "resume_calls": [],
        "cricut_send_calls": [],
        "stage_calls": [],
        "annotation_calls": [],
        "recolor_calls": [],
    }

    png_source = _make_stub_png((27, 42, 74), (246, 241, 227), (200, 35, 44), "source")
    png_adapted = _make_stub_png((27, 67, 44), (212, 150, 42), (246, 241, 227), "adapted")
    png_25d = _make_stub_png((32, 26, 22), (200, 35, 44), (27, 67, 44), "preview_25d")
    png_bp = _make_stub_png((245, 240, 230), (30, 77, 59), (179, 131, 43), "blueprint")
    png_callout = _make_stub_png((20, 30, 54), (255, 45, 85), (255, 214, 10), "callout")
    svg_stub = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="127.00mm" height="177.80mm" viewBox="0 0 360 504">'
        '<g id="L00_Base"><path fill="#1B2A4A" d="M 0 0 L 360 0 L 360 504 L 0 504 Z"/></g>'
        '<g id="L01_Garland"><path fill="#1B432C" d="M 28 54 L 332 54 L 332 470 L 28 470 Z M 90 120 L 270 120 L 270 420 L 90 420 Z" fill-rule="evenodd"/></g>'
        '<g id="L02_Stockings"><path fill="#C8232C" d="M 95 232 L 275 232 L 275 236.2 L 265 236.2 L 265 360 L 205 360 L 205 236.2 L 165 236.2 L 165 360 L 105 360 L 105 236.2 L 95 236.2 Z"/></g>'
        '<g id="L03_Frame"><path fill="#F6F1E3" d="M 0 0 L 360 0 L 360 504 L 0 504 Z M 46 86 L 314 86 L 314 452 L 46 452 Z" fill-rule="evenodd"/></g>'
        "</svg>"
    ).encode("utf-8")

    passing_proj: Dict[str, Any] = {
        "project_id": "proj_passing01",
        "version": 2,
        "stage": "built",
        "spec": {
            "prompt": "5x7 festive Christmas fireplace shadow box with stockings",
            "mode": "shadowbox_framed",
            "w_mm": 127.0,
            "h_mm": 177.8,
            "frame_shape": "arch",
            "filigree_style": "none",
            "pack_theme": "Custom_72_Swatch",
            "max_layers": 10,
            "custom_text": "MERRY CHRISTMAS",
            "converter_id": "semantic_adaptation",
            "adaptation_latitude": "balanced",
            "allow_multipiece_applique": False,
            "enable_pen_accents": False,
            "custom_palette": ["#1B432C", "#C8232C", "#F6F1E3", "#D4962A"],
        },
        "layers": 8,
        "mats": 4,
        "pen_layers": 0,
        "svg_kb": 42.5,
        "est_cut_min": 8.4,
        "est_cost_usd": 3.2,
        "qa_score": "10/10",
        "qa_overall": "PASS",
        "qa_checks": {
            "1_dimensions_joy_xtra": True,
            "2_peel_integrity": True,
            "3_foam_spacing": True,
            "11_hero_object_guarantee": True,
            "12_typography_punctuation_integrity": True,
        },
        "wasm_pass": True,
        "compiled_w_mm": 127.0,
        "compiled_h_mm": 177.8,
        "ready_to_cut": True,
        "severe_defects": [],
        "severe_defect_count": 0,
        "hero_objects": ["Stone fireplace", "Crimson stockings", '"MERRY CHRISTMAS" Stencil Plaque'],
        "swatches": [
            {"layer_idx": 0, "swatch_name": "Midnight Navy", "swatch_hex": "#1B2A4A", "role": "base_sky", "bonding": "BASE_SHEET", "piece_count": 1},
            {"layer_idx": 1, "swatch_name": "Forest Pine", "swatch_hex": "#1B432C", "role": "garland", "bonding": "FOAM_TAPE", "piece_count": 1},
            {"layer_idx": 2, "swatch_name": "Crimson", "swatch_hex": "#C8232C", "role": "stockings", "bonding": "FOAM_TAPE", "piece_count": 1},
            {"layer_idx": 3, "swatch_name": "Warm Ivory", "swatch_hex": "#F6F1E3", "role": "frame_plaque", "bonding": "FOAM_TAPE", "piece_count": 1},
        ],
        "files": {
            "source_img": "/api/projects/proj_passing01/files/source.png",
            "adapted_img": "/api/projects/proj_passing01/files/adapted.png",
            "preview_25d": "/api/projects/proj_passing01/files/preview_25d.png",
            "blueprint_png": "/api/projects/proj_passing01/files/assembly_blueprint.png",
            "explorer_html": "/api/projects/proj_passing01/files/3d_explorer.html",
            "cricut_svg": "/api/projects/proj_passing01/files/cricut_joy_xtra.svg",
            "bundle_zip": "/api/projects/proj_passing01/files/bundle.zip",
            "test_cut_coupon": "/api/projects/proj_passing01/files/test_cut_coupon.svg",
            "registration_jig": "/api/projects/proj_passing01/files/registration_jig.svg",
            "tsuri_heatmap": "/api/projects/proj_passing01/files/tsuri_heatmap.json",
        },
    }

    blocked_proj: Dict[str, Any] = {
        **passing_proj,
        "project_id": "proj_blocked01",
        "version": 1,
        "spec": {
            **passing_proj["spec"],
            "prompt": "Storybook castle cake topper with HAPPY 7TH! plaque",
            "custom_text": "HAPPY 7TH!",
        },
        "qa_score": "9/10",
        "qa_overall": "FAIL",
        "qa_checks": {
            **passing_proj["qa_checks"],
            "12_typography_punctuation_integrity": False,
        },
        "ready_to_cut": False,
        "hero_objects": ["Storybook castle", '"HAPPY 7TH!" Stencil Plaque'],
        "severe_defects": [
            {
                "code": "SEVERE_MISSING_GLYPH_COMPONENT",
                "category": "typography",
                "target": "HAPPY 7TH!",
                "message": "Missing exclamation dot aperture on single-piece stencil plaque.",
                "severity": "SEVERE",
            }
        ],
        "severe_defect_count": 1,
        "files": {k: v.replace("proj_passing01", "proj_blocked01") for k, v in passing_proj["files"].items()},
    }

    projects_db: Dict[str, Dict[str, Any]] = {
        "proj_passing01": passing_proj,
        "proj_blocked01": blocked_proj,
    }

    @app.get("/favicon.ico")
    async def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/api/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "has_gemini_key": False,
            "converters": [
                {"id": "semantic_adaptation", "description": "Semantic Paper Plan"},
                {"id": "v8_peel_hardened", "description": "Peel-Hardened Classic"},
            ],
        }

    @app.get("/api/samples")
    async def samples() -> Dict[str, Any]:
        return {"samples": []}

    @app.get("/api/swatches")
    async def swatches() -> Dict[str, Any]:
        return prod_app.list_swatch_catalog()

    @app.get("/api/cricut/status")
    async def cricut_status() -> Dict[str, Any]:
        return {"bridge_ready": False, "design_space_running": False, "active_machine": None}

    @app.get("/api/projects")
    async def list_projs() -> Dict[str, Any]:
        return {"projects": list(projects_db.values())}

    @app.get("/api/projects/{pid}")
    async def get_proj(pid: str) -> Any:
        if pid not in projects_db:
            return JSONResponse(status_code=404, content={"detail": "Not found"})
        return projects_db[pid]

    @app.get("/api/projects/{pid}/readiness")
    async def readiness(pid: str) -> Any:
        p = projects_db.get(pid)
        if not p:
            return JSONResponse(status_code=404, content={"detail": "Not found"})
        sev = p.get("severe_defects") or []
        return {
            "project_id": pid,
            "stage": "built",
            "ready_to_cut": bool(p.get("ready_to_cut", False)),
            "severe_defects": sev,
            "severe_defect_count": len(sev),
            "qa_score": p["qa_score"],
            "qa_overall": p["qa_overall"],
            "wasm_pass": True,
            "layers": p["layers"],
            "mats": p["mats"],
            "pen_layers": 0,
            "cut_only": True,
            "est_cut_min": p["est_cut_min"],
            "virtual_cricut_vm": {
                "passed": len(sev) == 0,
                "trust_score": 98.0 if not sev else 52.0,
                "error_count": len(sev),
                "warning_count": 0,
                "cut_order_ok": True,
                "confetti_count": 0,
                "est_cut_min": p["est_cut_min"],
                "top_findings": [],
            },
        }

    @app.post("/api/projects/{pid}/cricut/send")
    async def cricut_send(pid: str, request: Request) -> Any:
        state_box["cricut_send_calls"].append(pid)
        p = projects_db.get(pid)
        if not p:
            return JSONResponse(status_code=404, content={"detail": "Not found"})
        sev = p.get("severe_defects") or []
        if sev:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": "Blocked from sending to Cricut Design Space: severe defects present.",
                    "project_id": pid,
                    "ready_to_cut": False,
                    "severe_defects": sev,
                    "severe_defect_count": len(sev),
                },
            )
        return {"ok": True, "message": "Dry-run loaded."}

    @app.post("/api/projects/{pid}/resume/stream")
    async def resume_stream(pid: str, request: Request) -> StreamingResponse:
        body = await request.json()
        state_box["resume_calls"].append({"project_id": pid, **body})
        p = projects_db.get(pid)
        if p:
            upd = body.get("spec_updates") or {}
            p = {
                **p,
                "version": int(p.get("version", 1)) + 1,
                "spec": {**p["spec"], **upd},
            }
            projects_db[pid] = p
        ev = json.dumps({"type": "complete", "bundle": p})
        return StreamingResponse(iter([f"data: {ev}\n\n"]), media_type="text/event-stream")

    @app.post("/api/chat/turn")
    async def chat_turn(request: Request) -> Dict[str, Any]:
        body = await request.json()
        pid = body.get("project_id")
        manifest = projects_db.get(pid) if pid else None
        stage_ctx = "built" if manifest and manifest.get("stage") == "built" else ("source" if manifest else "none")
        return prod_app._offline_chat_router(
            str(body.get("message") or ""),
            stage_ctx,
            body.get("draft_spec"),
            manifest,
            body.get("sample_id"),
            dirty_controls=body.get("dirty_controls"),
            revealed_controls=body.get("revealed_controls"),
            region_annotations=body.get("region_annotations"),
        )

    @app.post("/api/projects/{pid}/annotations")
    async def save_annotations(pid: str, request: Request) -> Any:
        body = await request.json()
        pins = prod_app.normalize_region_annotations(body.get("region_annotations"))
        state_box["annotation_calls"].append({"project_id": pid, "region_annotations": pins})
        p = projects_db.get(pid)
        if not p:
            return JSONResponse(status_code=404, content={"detail": "Not found"})
        files = dict(p.get("files") or {})
        if pins:
            files["region_callout"] = f"/api/projects/{pid}/files/region_callout.png"
        else:
            files.pop("region_callout", None)
        p = {**p, "region_annotations": pins, "files": files}
        projects_db[pid] = p
        return {
            "project_id": pid,
            "region_annotations": pins,
            "region_callout_url": files.get("region_callout"),
            "project": p,
        }

    @app.post("/api/projects/{pid}/recolor-layers/stream")
    async def recolor_stream(pid: str, request: Request) -> StreamingResponse:
        body = await request.json()
        state_box["recolor_calls"].append({"project_id": pid, **body})
        p = projects_db.get(pid)
        if p:
            ov = body.get("layer_color_overrides") or {}
            next_sw = []
            for sw in p.get("swatches") or []:
                lidx_str = str(sw.get("layer_idx"))
                if lidx_str in ov and ov[lidx_str]:
                    hx = str(ov[lidx_str]).upper()
                    next_sw.append({**sw, "swatch_hex": hx, "swatch_name": prod_app.swatch_name_for_hex(hx) or hx})
                else:
                    next_sw.append(sw)
            p = {**p, "version": int(p.get("version", 1)) + 1, "swatches": next_sw}
            projects_db[pid] = p
        ev = json.dumps({"type": "complete", "bundle": p})
        return StreamingResponse(iter([f"data: {ev}\n\n"]), media_type="text/event-stream")

    @app.post("/api/projects/stage/stream")
    async def stage_stream(request: Request) -> StreamingResponse:
        body = await request.json()
        state_box["stage_calls"].append(body)
        stage = body.get("stage", "source")
        spec = body.get("spec") or passing_proj["spec"]
        pid = body.get("project_id") or "proj_staged01"
        heroes = prod_app._extract_hero_objects(str(spec.get("prompt") or ""), spec)
        custom_pal = spec.get("custom_palette") if isinstance(spec.get("custom_palette"), list) else None
        pal_fin = spec.get("palette_finishes") if isinstance(spec.get("palette_finishes"), dict) else {}
        if custom_pal and len(custom_pal) >= 2:
            stage_swatches = [
                {
                    "layer_idx": i,
                    "swatch_name": prod_app.swatch_name_for_hex(custom_pal[i % len(custom_pal)]) or custom_pal[i % len(custom_pal)],
                    "swatch_hex": custom_pal[i % len(custom_pal)],
                    "finish": pal_fin.get(str(custom_pal[i % len(custom_pal)]).upper(), "matte"),
                    "role": ["background_sky", "pine_midground", "tree_foreground", "snow_accents", "frame_bezel"][i % 5],
                    "bonding": "BASE_SHEET" if i == 0 else "FOAM_TAPE",
                }
                for i in range(5)
            ]
        else:
            stage_swatches = passing_proj["swatches"]
        staged_proj = {
            **passing_proj,
            "project_id": pid,
            "version": 1,
            "stage": "built" if stage == "build" else stage,
            "spec": spec,
            "swatches": stage_swatches,
            "hero_objects": heroes,
            "qa_overall": "PASS" if stage == "build" else "DRAFT",
            "qa_score": "10/10" if stage == "build" else "pending",
            "ready_to_cut": stage == "build",
            "files": (
                {k: v.replace("proj_passing01", pid) for k, v in passing_proj["files"].items()}
                if stage == "build"
                else {"source_img": f"/api/projects/{pid}/files/source.png"}
            ),
        }
        projects_db[pid] = staged_proj
        payload = {
            "type": "complete",
            "stage": "built" if stage == "build" else stage,
            "project_id": pid,
            "project": staged_proj,
            "hero_objects": heroes,
            "assistant_summary": "Here is your flat cardstock concept mockup with Guaranteed Hero Objects locked.",
            "quick_replies": [
                {"label": "Build Cricut Cut Files", "message": "Build Cricut Cut Files", "run_tool": "build_and_validate_shadowbox"}
            ],
        }
        return StreamingResponse(iter([f"data: {json.dumps(payload)}\n\n"]), media_type="text/event-stream")

    stub_heatmap = analyze_svg_tsuri_bridge_heatmap(svg_stub.decode("utf-8"), target_min_neck_mm=1.0)
    stub_coupon_svg, stub_coupon_meta = compile_test_cut_coupon_svg(
        min_neck_mm=float(stub_heatmap.get("overall_min_neck_mm") or 1.15),
        paper_finish="matte",
        swatch_hex="#C8232C",
    )
    stub_jig_svg, stub_jig_meta = compile_corner_registration_jig_svg(127.0, 177.8, layer_count=4)

    def _build_mock_maker_suite(proj_row: Dict[str, Any]) -> Dict[str, Any]:
        sp_obj, _ = prod_app._normalize_draft_spec_dict(proj_row.get("spec") or {})
        preview = build_maker_suite_preview(
            sp_obj,
            swatches=list(proj_row.get("swatches") or []),
            est_cut_min=float(proj_row.get("est_cut_min") or 8.4),
            mats=int(proj_row.get("mats") or 4),
            include_svgs=False,
        )
        if proj_row.get("stage") == "built" or (proj_row.get("files") or {}).get("cricut_svg"):
            preview["tsuri_heatmap"] = stub_heatmap
            preview["test_coupon"] = stub_coupon_meta
            preview["registration_jig"] = stub_jig_meta
        return preview

    @app.post("/api/maker-suite/preview")
    async def maker_suite_preview_route(request: Request) -> Dict[str, Any]:
        body = await request.json()
        sp_obj, sp_dict = prod_app._normalize_draft_spec_dict(body.get("spec"))
        ms = build_maker_suite_preview(
            sp_obj,
            swatches=body.get("swatches"),
            est_cut_min=body.get("est_cut_min"),
            mats=body.get("mats"),
            include_svgs=bool(body.get("include_svgs", False)),
        )
        return {"spec": sp_dict, "maker_suite": ms}

    @app.get("/api/projects/{pid}/maker-suite")
    async def get_proj_maker_suite(pid: str) -> Any:
        p = projects_db.get(pid)
        if not p:
            return JSONResponse(status_code=404, content={"detail": "Not found"})
        ms = _build_mock_maker_suite(p)
        p["maker_suite"] = ms
        return {"project_id": pid, "maker_suite": ms, "files": p.get("files") or {}, "project": p}

    @app.get("/api/projects/{pid}/files/{fname}")
    async def get_file(pid: str, fname: str) -> Response:
        if fname == "source.png":
            return Response(content=png_source, media_type="image/png")
        if fname == "adapted.png":
            return Response(content=png_adapted, media_type="image/png")
        if fname == "preview_25d.png":
            return Response(content=png_25d, media_type="image/png")
        if fname == "assembly_blueprint.png":
            return Response(content=png_bp, media_type="image/png")
        if fname == "region_callout.png":
            return Response(content=png_callout, media_type="image/png")
        if fname == "3d_explorer.html":
            return Response(content=_make_stub_3d_html(pid), media_type="text/html")
        if fname == "cricut_joy_xtra.svg":
            return Response(content=svg_stub, media_type="image/svg+xml")
        if fname == "test_cut_coupon.svg":
            return Response(content=stub_coupon_svg.encode("utf-8"), media_type="image/svg+xml")
        if fname == "registration_jig.svg":
            return Response(content=stub_jig_svg.encode("utf-8"), media_type="image/svg+xml")
        if fname == "tsuri_heatmap.json":
            return Response(content=json.dumps(stub_heatmap).encode("utf-8"), media_type="application/json")
        return Response(content=b"PK\x05\x06" + b"\x00" * 18, media_type="application/zip")

    app.mount("/", StaticFiles(directory=str(ROOT / "web"), html=True), name="web")
    return app, state_box


# ---------------------------------------------------------------------------
# Golden Image Comparison
# ---------------------------------------------------------------------------

def _assert_or_update_golden(name: str, png_bytes: bytes, update_goldens: bool) -> None:
    GOLDENS_DIR.mkdir(parents=True, exist_ok=True)
    golden_path = GOLDENS_DIR / name
    if update_goldens:
        golden_path.write_bytes(png_bytes)
        print(f"  [GOLDEN UPDATED] {golden_path.relative_to(ROOT)}")
        return

    assert golden_path.is_file(), (
        f"Missing golden PNG {golden_path.relative_to(ROOT)}. Run with --update-goldens to initialize."
    )
    exp_im = Image.open(golden_path).convert("RGB")
    act_im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    assert exp_im.size == act_im.size, f"{name}: viewport size mismatch expected {exp_im.size}, got {act_im.size}"

    exp_arr = np.asarray(exp_im, dtype=np.int16)
    act_arr = np.asarray(act_im, dtype=np.int16)
    diff_abs = np.abs(exp_arr - act_arr)
    max_ch = diff_abs.max(axis=2)
    diff_frac = float((max_ch > 8).mean())
    mae = float(diff_abs.mean())
    if diff_frac > 0.005 or mae > 1.2:
        DIFFS_DIR.mkdir(parents=True, exist_ok=True)
        (DIFFS_DIR / f"{name}.expected.png").write_bytes(golden_path.read_bytes())
        (DIFFS_DIR / f"{name}.actual.png").write_bytes(png_bytes)
        amp = np.clip(diff_abs * 8, 0, 255).astype(np.uint8)
        Image.fromarray(amp).save(DIFFS_DIR / f"{name}.diff.png")
        raise AssertionError(
            f"Visual golden mismatch for {name}: diff_frac={diff_frac * 100:.2f}% (>0.50%), mae={mae:.2f}. "
            f"Saved diagnostics under {DIFFS_DIR.relative_to(ROOT)}/"
        )
    print(f"  [GOLDEN OK] {name} (diff={diff_frac * 100:.3f}%, mae={mae:.3f})")


# ---------------------------------------------------------------------------
# Headless Chrome Lifecycle & E2E Journeys
# ---------------------------------------------------------------------------

def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _launch_chrome(user_data_dir: Path) -> Tuple[subprocess.Popen[str], str]:
    if not CHROME_BIN.is_file():
        raise RuntimeError(f"Google Chrome not found at {CHROME_BIN}")
    cmd = [
        str(CHROME_BIN),
        "--headless=new",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-gpu",
        "--disable-dev-shm-usage",
        "--disable-background-networking",
        "--disable-sync",
        "--remote-debugging-port=0",
        f"--user-data-dir={user_data_dir}",
        "--window-size=1440,900",
        "--hide-scrollbars",
        "--force-color-profile=srgb",
        "about:blank",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    port_file = user_data_dir / "DevToolsActivePort"
    deadline = time.monotonic() + 15.0
    port: Optional[int] = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"Chrome exited early ({proc.returncode}): {err}")
        if port_file.is_file():
            lines = port_file.read_text(encoding="utf-8").splitlines()
            if lines and lines[0].strip().isdigit():
                port = int(lines[0].strip())
                break
        time.sleep(0.05)
    if port is None:
        proc.terminate()
        raise TimeoutError("Timed out waiting for Chrome DevToolsActivePort")

    with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=5.0) as resp:
        targets = json.loads(resp.read().decode("utf-8"))
    page_tgt = next((t for t in targets if t.get("type") == "page"), None)
    if not page_tgt or "webSocketDebuggerUrl" not in page_tgt:
        proc.terminate()
        raise RuntimeError(f"No debuggable page target found: {targets}")
    return proc, str(page_tgt["webSocketDebuggerUrl"])


def run_suite(update_goldens: bool = False) -> int:
    t0 = time.perf_counter()
    mock_app, mock_state = _create_deterministic_mock_app()
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}/"

    config = uvicorn.Config(mock_app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()

    # Wait for server ready
    for _ in range(100):
        try:
            with urllib.request.urlopen(f"{base_url}api/health", timeout=1.0) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.05)
    else:
        raise RuntimeError("Mock FastAPI server did not become ready")

    with tempfile.TemporaryDirectory(prefix="cs_chrome_e2e_") as td:
        chrome_proc, ws_url = _launch_chrome(Path(td))
        cdp = _CdpClient(ws_url)
        unexpected_errors: List[str] = []
        allow_expected_409 = False

        def _collect_errors() -> None:
            cdp.drain_events(0.02)
            while cdp.events:
                ev = cdp.events.pop(0)
                m = ev.get("method")
                p = ev.get("params") or {}
                if m == "Runtime.exceptionThrown":
                    unexpected_errors.append(f"JS exception: {p}")
                elif m == "Log.entryAdded":
                    entry = p.get("entry") or {}
                    if entry.get("level") == "error":
                        txt = str(entry.get("text") or "")
                        if allow_expected_409 and "409" in txt:
                            continue
                        unexpected_errors.append(f"Browser console error: {txt}")
                elif m == "Network.responseReceived":
                    resp = p.get("response") or {}
                    status = int(resp.get("status", 200))
                    if status >= 400:
                        if allow_expected_409 and status == 409:
                            continue
                        unexpected_errors.append(f"HTTP {status} for {resp.get('url')}")

        try:
            cdp.call("Page.enable")
            cdp.call("Runtime.enable")
            cdp.call("Log.enable")
            cdp.call("Network.enable")
            cdp.call("Emulation.setEmulatedMedia", {"media": "screen", "features": [{"name": "prefers-color-scheme", "value": "dark"}]})
            cdp.call("Page.addScriptToEvaluateOnNewDocument", {"source": _FREEZE_ANIMATIONS_JS})

            # ---------------------------------------------------------------
            # Journey 1: Calm Centered t=0 Entry (1440 Dark/Light, 1024 Dark/Light, 390 Dark/Light)
            # ---------------------------------------------------------------
            cdp.set_viewport(1440, 900)
            cdp.call("Page.navigate", {"url": base_url})
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); location.reload();")
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")

            j1 = cdp.eval_js("""
                const main = document.getElementById('atelier-main');
                const sb = document.getElementById('studio-controls-drawer');
                const st = document.getElementById('stage-pane');
                const chatPane = document.getElementById('chat-pane');
                const topbar = document.querySelector('.topbar');
                const diorama = document.getElementById('t0-paper-diorama');
                const lightBtn = document.getElementById('t0-diorama-light-toggle');
                const imgs = document.querySelectorAll('#chat-pane img').length;
                const cards = Array.from(document.querySelectorAll('.idea-card'));
                const unboxedCards = cards.length === 4 && cards.every(c => {
                  const cs = getComputedStyle(c);
                  return parseFloat(cs.borderTopWidth) === 0 && parseFloat(cs.borderLeftWidth) === 0 && parseFloat(cs.borderRightWidth) === 0;
                });
                const topbarBottom = topbar ? topbar.getBoundingClientRect().bottom : 0;
                const dioramaRect = diorama ? diorama.getBoundingClientRect() : null;
                return {
                  minimal: main.classList.contains('atelier-main--minimal'),
                  noStage: main.classList.contains('atelier-main--no-stage'),
                  noSidebar: main.classList.contains('atelier-main--no-sidebar'),
                  sbHidden: sb.classList.contains('hidden'),
                  stHidden: st.classList.contains('hidden'),
                  hasDiorama: Boolean(diorama && dioramaRect && dioramaRect.height >= 200),
                  dioramaNotClipped: Boolean(dioramaRect && dioramaRect.top >= topbarBottom - 0.5),
                  chatScrollTop: chatPane ? chatPane.scrollTop : -1,
                  hasLightToggle: Boolean(lightBtn && lightBtn.getAttribute('aria-pressed') === 'false'),
                  unboxedCards,
                  imgs,
                  previewSvgs: document.querySelectorAll('.idea-card .idea-preview-svg').length,
                  ideaDots: document.querySelectorAll('.idea-card .idea-dots').length,
                  brandWordmark: (document.querySelector('.brand-wordmark')?.textContent || '').trim(),
                  noBootClutter: !document.getElementById('boot-3d-rig') && !document.getElementById('welcome-tactile-tokens'),
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                  theme: document.documentElement.dataset.theme,
                };
            """)
            assert j1["minimal"] and j1["noStage"] and j1["noSidebar"] and j1["sbHidden"] and j1["stHidden"], f"Journey 1 calm t=0 entry failed: {j1}"
            assert j1["hasDiorama"] and j1["dioramaNotClipped"] and j1["chatScrollTop"] == 0 and j1["hasLightToggle"], f"Journey 1 diorama geometry/toggle failed: {j1}"
            assert j1["unboxedCards"] and j1["previewSvgs"] == 4 and j1["ideaDots"] == 4 and j1["brandWordmark"] == "VibeCut" and j1["noBootClutter"], f"Journey 1 starter cards / VibeCut brand check failed: {j1}"
            assert j1["imgs"] == 0, f"Journey 1 eager thumbnail spam detected: {j1['imgs']} images"
            assert not j1["overflow"], f"Journey 1 horizontal overflow at 1440x900: {j1}"
            assert j1["theme"] == "dark"

            # Verify #t0-diorama-light-toggle and hover palette preview on .idea-card (and reset to clean default)
            j1_interact = cdp.eval_js("""
                const diorama = document.getElementById('t0-paper-diorama');
                const lightBtn = document.getElementById('t0-diorama-light-toggle');
                lightBtn.click();
                const warmState = diorama.dataset.dioramaLight;
                const warmPressed = lightBtn.getAttribute('aria-pressed');
                lightBtn.click();
                const dayState = diorama.dataset.dioramaLight;
                const dayPressed = lightBtn.getAttribute('aria-pressed');

                const pineCard = document.querySelector('.idea-card[data-idea-scene="pine"]');
                pineCard.dispatchEvent(new MouseEvent('mouseenter', { bubbles: true }));
                const hoverScene = diorama.dataset.scene;
                const hoverColor = diorama.style.getPropertyValue('--diorama-c1');
                pineCard.dispatchEvent(new MouseEvent('mouseleave', { bubbles: true, relatedTarget: document.body }));
                const resetScene = diorama.dataset.scene;
                const resetColor = diorama.style.getPropertyValue('--diorama-c1');
                return { warmState, warmPressed, dayState, dayPressed, hoverScene, hoverColor, resetScene, resetColor };
            """)
            assert j1_interact["warmState"] == "warm_2700k" and j1_interact["warmPressed"] == "true", j1_interact
            assert j1_interact["dayState"] == "daylight" and j1_interact["dayPressed"] == "false", j1_interact
            assert j1_interact["hoverScene"] == "pine" and bool(j1_interact["hoverColor"]), j1_interact
            assert j1_interact["resetScene"] == "hearth" and j1_interact["resetColor"] == "", j1_interact
            _assert_or_update_golden("01_minimal_entry_1440_dark.png", cdp.screenshot_png(), update_goldens)

            # Light mode 1440x900
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'light'); location.reload();")
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            assert cdp.eval_js("return document.documentElement.dataset.theme === 'light' && document.documentElement.scrollWidth <= window.innerWidth;")
            _assert_or_update_golden("02_minimal_entry_1440_light.png", cdp.screenshot_png(), update_goldens)

            # 1024x768 Dark & Light mode
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); location.reload();")
            cdp.set_viewport(1024, 768)
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            assert cdp.eval_js("""
                const tb = document.querySelector('.topbar').getBoundingClientRect().bottom;
                const dr = document.getElementById('t0-paper-diorama').getBoundingClientRect();
                const cp = document.getElementById('chat-pane');
                return document.documentElement.scrollWidth <= window.innerWidth &&
                  document.querySelectorAll('.idea-card .idea-preview-svg').length === 4 &&
                  document.querySelectorAll('.idea-card .idea-dots').length === 4 &&
                  cp.scrollTop === 0 && dr.top >= tb - 0.5;
            """)
            _assert_or_update_golden("03_minimal_entry_1024_dark.png", cdp.screenshot_png(), update_goldens)

            cdp.eval_js("localStorage.setItem('cardstock_theme', 'light'); location.reload();")
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            assert not cdp.eval_js("return document.documentElement.scrollWidth > window.innerWidth;")
            _assert_or_update_golden("03b_minimal_entry_1024_light.png", cdp.screenshot_png(), update_goldens)

            # 390x844 MCP side-pane width t=0 entry (Dark & Light)
            cdp.set_viewport(390, 844)
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); location.reload();")
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            assert cdp.eval_js("""
                const tb = document.querySelector('.topbar').getBoundingClientRect();
                const dr = document.getElementById('t0-paper-diorama').getBoundingClientRect();
                const cp = document.getElementById('chat-pane');
                return document.documentElement.scrollWidth <= window.innerWidth &&
                  tb.height <= 64 && cp.scrollTop === 0 && dr.top >= tb.bottom - 0.5;
            """)
            _assert_or_update_golden("03c_minimal_entry_390_dark.png", cdp.screenshot_png(), update_goldens)

            cdp.eval_js("localStorage.setItem('cardstock_theme', 'light'); location.reload();")
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            assert cdp.eval_js("return document.documentElement.scrollWidth <= window.innerWidth && (document.querySelector('.topbar')?.getBoundingClientRect().height || 0) <= 64;")
            _assert_or_update_golden("03d_minimal_entry_390_light.png", cdp.screenshot_png(), update_goldens)

            cdp.set_viewport(1440, 900)
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); location.reload();")
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            print("[PASS] Journey 1: Calm Centered t=0 Entry (1440, 1024 & 390 Dark + Light)")

            # ---------------------------------------------------------------
            # Journey 2: Open-Ended Prompt -> Clarify -> Progressive Options Drawer
            # ---------------------------------------------------------------
            cdp.set_viewport(1440, 900)
            cdp.eval_js("""
                const inp = document.getElementById('chat-input');
                inp.value = 'I want to make a cozy Christmas card shadow box';
                document.getElementById('chat-send-btn').click();
            """)
            cdp.wait_for("document.querySelectorAll('.quick-reply-pill').length >= 1")
            j2 = cdp.eval_js("""
                const main = document.getElementById('atelier-main');
                const sb = document.getElementById('studio-controls-drawer');
                const st = document.getElementById('stage-pane');
                const chatPane = document.getElementById('chat-pane');
                const chatScroll = document.getElementById('chat-scroll');
                const cpRect = chatPane.getBoundingClientRect();
                const visKeys = Array.from(document.querySelectorAll('.emergent-control-card[data-control-key]'))
                  .filter(el => !el.classList.contains('hidden'))
                  .map(el => el.dataset.controlKey);
                return {
                  sbHidden: sb.classList.contains('hidden'),
                  stHidden: st.classList.contains('hidden'),
                  noStage: main.classList.contains('atelier-main--no-stage'),
                  chatCentered: Math.abs((cpRect.left + cpRect.right) / 2 - window.innerWidth / 2) <= 24,
                  chatScrollOpen: getComputedStyle(chatScroll).display !== 'none' && chatScroll.getBoundingClientRect().height > 60,
                  threadToggleHidden: document.getElementById('chat-thread-toggle-btn').classList.contains('hidden'),
                  visKeys,
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            """)
            assert not j2["sbHidden"], "Options drawer should appear once clarifying controls are revealed on desktop"
            assert j2["stHidden"] and j2["noStage"], "Stage pane remains hidden before any craft artifact is generated"
            assert j2["chatCentered"] and j2["chatScrollOpen"] and j2["threadToggleHidden"], f"Pre-stage clarify chat layout failed: {j2}"
            assert set(["size", "frame_shape", "palette"]).issubset(set(j2["visKeys"])), f"Expected core clarified controls, got {j2['visKeys']}"
            assert "enable_pen_accents" not in j2["visKeys"] and "allow_multipiece_applique" not in j2["visKeys"], f"Unrelated controls leaked: {j2['visKeys']}"
            assert not j2["overflow"]
            _assert_or_update_golden("04_clarify_emergent_controls_1440_dark.png", cdp.screenshot_png(), update_goldens)

            # Verify "Show all options" toggle (15 progressive controls including Maker Drawer mounts)
            cdp.eval_js("document.getElementById('toggle-show-all-controls-btn').click();")
            all_info = cdp.eval_js("""
                const visCount = Array.from(document.querySelectorAll('.emergent-control-card[data-control-key]'))
                  .filter(el => !el.classList.contains('hidden')).length;
                const appBtn = document.querySelector('[data-lettering-mode="applique_letters"]');
                const contourBtn = document.querySelector('[data-style-profile="contour_relief"]');
                const fontOpts = Array.from(document.getElementById('font-style-select')?.options || []).map(o => o.value);
                const maxLayers = document.getElementById('layers-slider')?.getAttribute('max');
                return {
                  visCount,
                  appliqueDisabledInitially: Boolean(appBtn && appBtn.disabled),
                  hasContourProfile: Boolean(contourBtn),
                  hasErgoDrawerMount: Boolean(document.querySelector('#maker-ergonomics-drawer-mount .vc-ergo-card')),
                  hasHeirloomDrawerMount: Boolean(document.querySelector('#maker-heirloom-drawer-mount .vc-heirloom-bay')),
                  fontOpts,
                  maxLayers,
                };
            """)
            assert all_info["visCount"] == 15, f"Expected all 15 controls visible after Show all options, got {all_info['visCount']}"
            assert all_info["appliqueDisabledInitially"], "Expected applique_letters gated/disabled when allow_multipiece_applique=False"
            assert all_info["hasContourProfile"], "Expected contour_relief style_profile button"
            assert all_info["hasErgoDrawerMount"] and all_info["hasHeirloomDrawerMount"], f"Missing maker drawer mounts: {all_info}"
            assert "classic_serif" in all_info["fontOpts"] and len(all_info["fontOpts"]) == 7, f"Unexpected font_style options: {all_info['fontOpts']}"
            assert str(all_info["maxLayers"]) == "16", f"Expected layers-slider max=16, got {all_info['maxLayers']}"
            cdp.eval_js("document.getElementById('toggle-show-all-controls-btn').click(); document.getElementById('close-controls-btn').click();")
            print("[PASS] Journey 2: Open-Ended Clarify -> Progressive Options Drawer + Show All Toggle")

            # ---------------------------------------------------------------
            # Journey 3: Detailed Prompt -> Stage Unfolds + Mockup + Key Scene Elements
            # ---------------------------------------------------------------
            cdp.eval_js("document.getElementById('new-craft-btn').click();")
            cdp.wait_for("document.getElementById('atelier-main').classList.contains('atelier-main--minimal')")
            cdp.eval_js("""
                const inp = document.getElementById('chat-input');
                inp.value = 'A storybook fairytale castle with bold twin turrets, arched gateway, fluttering pennants, and starry clouds';
                document.getElementById('chat-send-btn').click();
            """)
            cdp.wait_for("!document.getElementById('stage-pane').classList.contains('hidden') && document.querySelectorAll('#stage-hero-objects-list .hero-obj-pill').length >= 3")
            j3 = cdp.eval_js("""
                const stagePane = document.getElementById('stage-pane');
                const chatPane = document.getElementById('chat-pane');
                const chatScroll = document.getElementById('chat-scroll');
                const threadBtn = document.getElementById('chat-thread-toggle-btn');
                const bezel = document.getElementById('joy-xtra-mat-bezel');
                const inspectMenu = document.getElementById('lt-inspect-menu');
                const inspectBtn = document.getElementById('lt-inspect-menu-btn');
                const sessionPill = document.getElementById('active-session-pill');
                const chatFormRect = document.getElementById('chat-form').getBoundingClientRect();
                const chatSendRect = document.getElementById('chat-send-btn').getBoundingClientRect();
                return {
                  noStage: document.getElementById('atelier-main').classList.contains('atelier-main--no-stage'),
                  stageWidthRatio: stagePane.getBoundingClientRect().width / window.innerWidth,
                  bezelHeight: bezel.getBoundingClientRect().height,
                  chatBarInViewport: chatFormRect.top >= 0 && chatFormRect.bottom <= window.innerHeight && chatSendRect.top >= 0 && chatSendRect.bottom <= window.innerHeight && chatSendRect.height > 20,
                  chatScrollCollapsed: getComputedStyle(chatScroll).display === 'none' && !chatPane.classList.contains('chat-thread-open'),
                  threadBtnVisible: !threadBtn.classList.contains('hidden') && threadBtn.getAttribute('aria-expanded') === 'false',
                  chatImgs: document.querySelectorAll('#chat-messages img').length,
                  sessionPillHidden: getComputedStyle(sessionPill).display === 'none',
                  inspectMenuClosed: inspectMenu.classList.contains('hidden') && inspectBtn.getAttribute('aria-expanded') === 'false',
                  heroes: Array.from(document.querySelectorAll('#stage-hero-objects-list .hero-obj-pill')).map(el => el.textContent),
                  buildBtnVisible: !document.getElementById('stage-build-cut-btn').classList.contains('hidden'),
                  imgLoaded: Boolean(document.getElementById('preview-25d-img')?.getAttribute('src')),
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            """)
            assert not j3["noStage"] and len(j3["heroes"]) >= 3 and j3["buildBtnVisible"] and j3["imgLoaded"] and not j3["overflow"], f"Journey 3 failed: {j3}"
            assert j3["stageWidthRatio"] >= 0.95 and j3["bezelHeight"] >= 340, f"Full-canvas stage / bezel height check failed: {j3}"
            assert j3["chatBarInViewport"], f"Floating prompt bar clipped off-screen at 1440x900: {j3}"
            assert j3["chatScrollCollapsed"] and j3["threadBtnVisible"] and j3["chatImgs"] == 0, f"Floating chat / zero-duplication check failed: {j3}"
            assert j3["sessionPillHidden"] and j3["inspectMenuClosed"], f"Session pill / inspect menu default check failed: {j3}"

            # Verify #chat-thread-toggle-btn toggles #chat-scroll cleanly, then collapse before golden
            j3_toggle = cdp.eval_js("""
                const btn = document.getElementById('chat-thread-toggle-btn');
                const chatPane = document.getElementById('chat-pane');
                const chatScroll = document.getElementById('chat-scroll');
                btn.click();
                const opened = chatPane.classList.contains('chat-thread-open') && getComputedStyle(chatScroll).display !== 'none' && btn.getAttribute('aria-expanded') === 'true';
                btn.click();
                const closed = !chatPane.classList.contains('chat-thread-open') && getComputedStyle(chatScroll).display === 'none' && btn.getAttribute('aria-expanded') === 'false';
                return { opened, closed };
            """)
            assert j3_toggle["opened"] and j3_toggle["closed"], f"Chat thread toggle failed: {j3_toggle}"
            _assert_or_update_golden("05_detailed_mockup_heroes_1440_dark.png", cdp.screenshot_png(), update_goldens)
            print("[PASS] Journey 3: Detailed Prompt -> Full-Canvas Stage + Floating Prompt Bar + Key Scene Elements")

            # ---------------------------------------------------------------
            # Journey 4: Two-Speed Options Drawer Sync & Pending Apply Bar
            # ---------------------------------------------------------------
            cdp.eval_js("document.getElementById('toggle-projects-btn').click();")
            cdp.wait_for("document.querySelectorAll('#saved-projects-list .project-card').length >= 2")
            cdp.eval_js("document.querySelectorAll('#saved-projects-list .project-card')[0].click();")
            cdp.wait_for("document.getElementById('qa-certified-pill')?.textContent?.includes('QA 10/10 PASS')")

            # Ensure Options drawer is open, change frame_shape -> pending Apply bar with Resume from layers -> Reset -> change again -> Apply
            cdp.eval_js("""
                if (document.getElementById('studio-controls-drawer').classList.contains('hidden')) {
                  document.getElementById('toggle-controls-btn').click();
                }
                const fs = document.getElementById('frame-select');
                fs.value = 'oval';
                fs.dispatchEvent(new Event('change', { bubbles: true }));
            """)
            j4_bar = cdp.eval_js("""
                return {
                  drawerHidden: document.getElementById('studio-controls-drawer').classList.contains('hidden'),
                  barHidden: document.getElementById('sidebar-apply-bar').classList.contains('hidden'),
                  btnText: document.getElementById('sidebar-apply-btn').textContent,
                };
            """)
            assert not j4_bar["drawerHidden"] and not j4_bar["barHidden"] and "Resume from layers" in j4_bar["btnText"], f"Pending apply bar missing: {j4_bar}"
            cdp.eval_js("document.getElementById('sidebar-reset-btn').click();")
            assert cdp.eval_js("return document.getElementById('sidebar-apply-bar').classList.contains('hidden') && document.getElementById('frame-select').value === 'arch';")

            cdp.eval_js("""
                const fs = document.getElementById('frame-select');
                fs.value = 'oval';
                fs.dispatchEvent(new Event('change', { bubbles: true }));
                document.getElementById('sidebar-apply-btn').click();
            """)
            cdp.wait_for("document.getElementById('sidebar-apply-bar').classList.contains('hidden') && document.getElementById('project-version-badge')?.textContent === 'v3'")
            assert any(
                c.get("resume_from") == "layers" and c.get("spec_updates", {}).get("frame_shape") == "oval"
                for c in mock_state["resume_calls"]
            ), f"Expected resume(layers, frame_shape=oval), got: {mock_state['resume_calls']}"
            cdp.eval_js("if (!document.getElementById('studio-controls-drawer').classList.contains('hidden')) document.getElementById('close-controls-btn').click();")
            print("[PASS] Journey 4: Two-Speed Options Drawer Sync + Pending Apply Bar + Reset")

            # ---------------------------------------------------------------
            # Journey 5: 3-Phase Stepper (Preview / Assemble / Cut) & Crimson Severe Blocker Flow
            # ---------------------------------------------------------------
            for tab_id in ("blueprint", "export", "25d"):
                cdp.eval_js(f"document.querySelector('[data-preview-tab=\"{tab_id}\"]').click();")
                is_active = cdp.eval_js(f"return !document.getElementById('preview-panel-{tab_id}').classList.contains('hidden');")
                assert is_active, f"Phase tab {tab_id} did not activate"
            # Verify integrated Interactive 3D & Paper Layers disclosure inside Preview
            cdp.eval_js("document.querySelector('[data-lt-view=\"3d_orbit\"]').click();")
            cdp.wait_for("!document.getElementById('preview-panel-3d').classList.contains('hidden')")
            assert cdp.eval_js("const ifr = document.getElementById('preview-3d-iframe'); return Boolean(ifr && (ifr.getAttribute('src') || ifr.getAttribute('srcdoc')));")
            cdp.eval_js("document.querySelector('[data-lt-view=\"elevation\"]').click();")

            cdp.eval_js("document.querySelector('[data-preview-tab=\"export\"]').click();")
            cdp.wait_for("document.getElementById('export-vm-trust-text')?.textContent?.includes('PASS')")
            cdp.eval_js("if (!document.getElementById('studio-controls-drawer').classList.contains('hidden')) document.getElementById('close-controls-btn').click();")
            j5_calm = cdp.eval_js("""
                const cf = document.getElementById('chat-form').getBoundingClientRect();
                const cs = document.getElementById('chat-send-btn').getBoundingClientRect();
                return {
                  stageWidthRatio: document.getElementById('stage-pane').getBoundingClientRect().width / window.innerWidth,
                  chatImgs: document.querySelectorAll('#chat-messages img').length,
                  chatBarInViewport: cf.top >= 0 && cf.bottom <= window.innerHeight && cs.top >= 0 && cs.bottom <= window.innerHeight && cs.height > 20,
                  sessionPillHidden: getComputedStyle(document.getElementById('active-session-pill')).display === 'none',
                  chatScrollCollapsed: getComputedStyle(document.getElementById('chat-scroll')).display === 'none',
                  cutDisclosuresClosed: ['cut-stash-disclosure', 'qa-checks-section', 'cricut-export-details']
                    .every(id => !document.getElementById(id)?.open),
                  assembleDisclosuresClosed: ['assemble-depth-disclosure', 'assemble-jig-disclosure']
                    .every(id => !document.getElementById(id)?.open),
                };
            """)
            assert (
                j5_calm["sessionPillHidden"]
                and j5_calm["chatBarInViewport"]
                and j5_calm["chatScrollCollapsed"]
                and j5_calm["cutDisclosuresClosed"]
                and j5_calm["assembleDisclosuresClosed"]
                and j5_calm["stageWidthRatio"] >= 0.95
                and j5_calm["chatImgs"] == 0
            ), j5_calm
            _assert_or_update_golden("06_built_light_table_1440_dark.png", cdp.screenshot_png(), update_goldens)

            cdp.eval_js("localStorage.setItem('cardstock_theme', 'light'); location.reload();")
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            cdp.eval_js("document.getElementById('toggle-projects-btn').click();")
            cdp.wait_for("document.querySelectorAll('#saved-projects-list .project-card').length >= 2")
            cdp.eval_js("document.querySelectorAll('#saved-projects-list .project-card')[0].click();")
            cdp.wait_for("document.getElementById('qa-certified-pill')?.textContent?.includes('PASS')")
            cdp.eval_js("document.querySelector('[data-preview-tab=\"export\"]').click();")
            cdp.wait_for("document.getElementById('export-vm-trust-text')?.textContent?.includes('PASS')")
            cdp.eval_js("if (!document.getElementById('studio-controls-drawer').classList.contains('hidden')) document.getElementById('close-controls-btn').click();")
            _assert_or_update_golden("07_built_light_table_1440_light.png", cdp.screenshot_png(), update_goldens)

            # Open blocked craft proj_blocked01 (Light & Dark)
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); location.reload();")
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            cdp.eval_js("document.getElementById('toggle-projects-btn').click();")
            cdp.wait_for("document.querySelectorAll('#saved-projects-list .project-card').length >= 2")
            cdp.eval_js("document.querySelectorAll('#saved-projects-list .project-card')[1].click();")
            cdp.wait_for("document.getElementById('qa-certified-pill')?.textContent?.includes('Blocked · 1 Severe')")
            cdp.eval_js("document.querySelector('[data-preview-tab=\"export\"]').click();")
            cdp.eval_js("if (!document.getElementById('studio-controls-drawer').classList.contains('hidden')) document.getElementById('close-controls-btn').click();")

            j5_blk = cdp.eval_js("""
                return {
                  pill: document.getElementById('qa-certified-pill').textContent,
                  bannerHidden: document.getElementById('severe-blocker-banner').classList.contains('hidden'),
                  defectText: document.getElementById('severe-blocker-list').textContent,
                  autofixDisabled: document.getElementById('btn-autofix-severe').disabled,
                  sendDisabled: document.getElementById('cricut-send-btn').disabled,
                  sendTitle: document.getElementById('cricut-send-btn').title,
                  zipText: document.getElementById('download-zip-btn').textContent.trim(),
                };
            """)
            assert not j5_blk["bannerHidden"] and "SEVERE_MISSING_GLYPH_COMPONENT" in j5_blk["defectText"]
            assert not j5_blk["autofixDisabled"] and j5_blk["sendDisabled"]
            assert "Blocked" in j5_blk["sendTitle"]
            assert j5_blk["zipText"] == "Download Bundle (ZIP · Unverified)", f"Unexpected blocked ZIP label: {j5_blk}"
            _assert_or_update_golden("08_severe_blocker_1440_dark.png", cdp.screenshot_png(), update_goldens)

            # Also verify 409 Conflict from backend /cricut/send directly in browser context
            allow_expected_409 = True
            status_409 = cdp.eval_js("""
                const r = await fetch('/api/projects/proj_blocked01/cricut/send', {
                  method: 'POST',
                  headers: {'Content-Type': 'application/json'},
                  body: '{}'
                });
                return r.status;
            """)
            assert status_409 == 409, f"Expected 409 Conflict from /cricut/send, got {status_409}"
            _collect_errors()
            allow_expected_409 = False

            cdp.eval_js("localStorage.setItem('cardstock_theme', 'light'); location.reload();")
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            cdp.eval_js("document.getElementById('toggle-projects-btn').click();")
            cdp.wait_for("document.querySelectorAll('#saved-projects-list .project-card').length >= 2")
            cdp.eval_js("document.querySelectorAll('#saved-projects-list .project-card')[1].click();")
            cdp.wait_for("document.getElementById('qa-certified-pill')?.textContent?.includes('Blocked · 1 Severe')")
            cdp.eval_js("document.querySelector('[data-preview-tab=\"export\"]').click();")
            cdp.eval_js("if (!document.getElementById('studio-controls-drawer').classList.contains('hidden')) document.getElementById('close-controls-btn').click();")
            _assert_or_update_golden("09_severe_blocker_1440_light.png", cdp.screenshot_png(), update_goldens)
            print("[PASS] Journey 5: 3-Phase Stepper + Integrated 3D + Severe Blocker Flow (Dark & Light + 409 Guard)")

            # ---------------------------------------------------------------
            # Journey 6: Theme Toggle (Auto -> Dark -> Light) Persistence & Zero FOUC
            # ---------------------------------------------------------------
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'system'); location.reload();")
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            assert cdp.eval_js("return document.getElementById('theme-toggle-label').textContent === 'Auto';")
            cdp.eval_js("document.getElementById('theme-toggle-btn').click();")
            assert cdp.eval_js("return localStorage.getItem('cardstock_theme') === 'dark' && document.documentElement.dataset.theme === 'dark' && document.getElementById('theme-toggle-label').textContent === 'Dark';")
            cdp.eval_js("document.getElementById('theme-toggle-btn').click();")
            assert cdp.eval_js("return localStorage.getItem('cardstock_theme') === 'light' && document.documentElement.dataset.theme === 'light' && document.getElementById('theme-toggle-label').textContent === 'Light';")
            cdp.eval_js("location.reload();")
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            assert cdp.eval_js("return localStorage.getItem('cardstock_theme') === 'light' && document.documentElement.dataset.theme === 'light';")
            print("[PASS] Journey 6: Theme Toggle (Auto -> Dark -> Light) Persistence Across Reload")

            # ---------------------------------------------------------------
            # Journey 7: Limited Palette & Paper Finish Indicators (Dark & Light)
            # ---------------------------------------------------------------
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); location.reload();")
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            cdp.eval_js("""
                const inp = document.getElementById('chat-input');
                inp.value = 'a Christmas tree shadow box using only glitter red, green, and sparkling white';
                document.getElementById('chat-send-btn').click();
            """)
            cdp.wait_for(
                "!document.getElementById('stage-pane').classList.contains('hidden') && "
                "!document.getElementById('palette-locked-pill').classList.contains('hidden') && "
                "document.querySelectorAll('#custom-palette-chips .palette-chip').length === 3"
            )
            cdp.eval_js("""
                const det = document.getElementById('preview-layers-disclosure');
                if (det && !det.open) det.open = true;
            """)
            cdp.wait_for("document.querySelectorAll('#swatches-list .swatch-row .finish-badge').length >= 3")
            j7_dark = cdp.eval_js("""
                const lockPill = document.getElementById('palette-locked-pill');
                const palCard = document.getElementById('custom-palette-section');
                const chipFinishes = Array.from(document.querySelectorAll('#custom-palette-chips .finish-badge')).map(el => el.dataset.finish);
                const rowFinishes = Array.from(document.querySelectorAll('#swatches-list .finish-badge')).map(el => el.dataset.finish);
                const chatText = document.getElementById('chat-messages').textContent.toLowerCase();
                return {
                  theme: document.documentElement.dataset.theme,
                  lockHidden: lockPill.classList.contains('hidden'),
                  lockText: lockPill.textContent.trim(),
                  palVisible: !palCard.classList.contains('hidden'),
                  chipFinishes,
                  rowFinishes,
                  ackGlitter: chatText.includes('glitter') && chatText.includes('shimmer'),
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            """)
            assert j7_dark["theme"] == "dark" and not j7_dark["lockHidden"] and j7_dark["palVisible"], f"Journey 7 dark failed: {j7_dark}"
            assert {"glitter", "matte", "shimmer"}.issubset(set(j7_dark["chipFinishes"])), f"Missing chip finishes: {j7_dark}"
            assert {"glitter", "matte", "shimmer"}.issubset(set(j7_dark["rowFinishes"])), f"Missing swatch row finishes: {j7_dark}"
            assert j7_dark["ackGlitter"] and not j7_dark["overflow"], f"Journey 7 dark assertion failed: {j7_dark}"
            _assert_or_update_golden("10_limited_palette_finishes_1440_dark.png", cdp.screenshot_png(), update_goldens)

            # Switch directly to Light Mode and verify same limited palette + finish badges
            cdp.eval_js("document.getElementById('theme-toggle-btn').click();")
            cdp.wait_for("document.documentElement.dataset.theme === 'light'")
            assert not cdp.eval_js("return document.documentElement.scrollWidth > window.innerWidth;")
            _assert_or_update_golden("11_limited_palette_finishes_1440_light.png", cdp.screenshot_png(), update_goldens)
            print("[PASS] Journey 7: Limited Palette & Paper Finish Indicators (Dark & Light)")

            # ---------------------------------------------------------------
            # Journey 8: Spatial Region Highlight & Nano Banana Visual Callout Flow (Dark & Light)
            # ---------------------------------------------------------------
            cdp.set_viewport(1440, 900)
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); location.reload();")
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            cdp.eval_js("""
                const inp = document.getElementById('chat-input');
                inp.value = 'A cozy arched winter fireplace shadow box with stockings, pine garland, and warm hearth glow';
                document.getElementById('chat-send-btn').click();
            """)
            cdp.wait_for("!document.getElementById('visual-artifact-stage').classList.contains('hidden') && (document.getElementById('preview-25d-img')?.naturalWidth || 0) > 0")

            # Toggle Highlight Region, pin Upper-Center region [160, 260, 440, 740], and capture Dark & Light goldens
            cdp.eval_js("if (!document.getElementById('studio-controls-drawer').classList.contains('hidden')) document.getElementById('close-controls-btn').click();")
            j8_pin = cdp.eval_js("""
                document.getElementById('stage-annotate-toggle-btn').click();
                const layer = document.getElementById('region-annotator-layer');
                const r = layer.getBoundingClientRect();
                const x0 = r.left + r.width * 0.26;
                const y0 = r.top + r.height * 0.16;
                const x1 = r.left + r.width * 0.74;
                const y1 = r.top + r.height * 0.44;
                layer.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, clientX: x0, clientY: y0, button: 0 }));
                window.dispatchEvent(new MouseEvent('mousemove', { bubbles: true, clientX: x1, clientY: y1 }));
                window.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, clientX: x1, clientY: y1, button: 0 }));
                const popIn = document.getElementById('region-popover-input');
                popIn.value = 'Replace top wreath with a glowing golden crescent moon';
                const popEl = document.getElementById('region-comment-popover');
                const chatEl = document.getElementById('chat-pane');
                const saveBtn = document.getElementById('region-popover-save-btn');
                const applyBtn = document.getElementById('region-popover-apply-btn');
                const sr = saveBtn.getBoundingClientRect();
                const ar = applyBtn.getBoundingClientRect();
                const hitSave = document.elementFromPoint(sr.left + sr.width / 2, sr.top + sr.height / 2);
                const hitApply = document.elementFromPoint(ar.left + ar.width / 2, ar.top + ar.height / 2);
                return {
                  annotating: document.getElementById('stage-annotate-toggle-btn').classList.contains('active'),
                  pinCount: document.querySelectorAll('#region-annotator-layer .region-box-pin').length,
                  popoverVisible: !popEl.classList.contains('hidden'),
                  popAboveChat: Number(getComputedStyle(popEl).zIndex || 0) > Number(getComputedStyle(chatEl).zIndex || 0),
                  saveClickable: Boolean(hitSave && (hitSave === saveBtn || saveBtn.contains(hitSave))),
                  applyClickable: Boolean(hitApply && (hitApply === applyBtn || applyBtn.contains(hitApply))),
                  title: document.getElementById('region-popover-title').textContent,
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            """)
            assert j8_pin["annotating"] and j8_pin["pinCount"] == 1 and j8_pin["popoverVisible"], f"Journey 8 pin failed: {j8_pin}"
            assert j8_pin["popAboveChat"] and j8_pin["saveClickable"] and j8_pin["applyClickable"], f"Journey 8 popover z-index / overlap check failed: {j8_pin}"
            assert "Region #1" in j8_pin["title"] and "Upper-Center" in j8_pin["title"] and not j8_pin["overflow"]
            _assert_or_update_golden("12_region_highlight_comment_1440_dark.png", cdp.screenshot_png(), update_goldens)

            # Switch to Light mode while region callout & popover are active
            cdp.eval_js("document.getElementById('theme-toggle-btn').click();")
            cdp.wait_for("document.documentElement.dataset.theme === 'light'")
            assert not cdp.eval_js("return document.documentElement.scrollWidth > window.innerWidth;")
            _assert_or_update_golden("13_region_highlight_comment_1440_light.png", cdp.screenshot_png(), update_goldens)

            # Save pin -> verify composer pin chip & backend /annotations persistence, then click Apply Edit ->
            prev_stage_calls = len(mock_state["stage_calls"])
            cdp.eval_js("document.getElementById('region-popover-save-btn').click();")
            cdp.wait_for("document.querySelectorAll('#composer-region-pins .region-pin-chip').length === 1")
            ann_deadline = time.monotonic() + 5.0
            while len(mock_state["annotation_calls"]) < 1 and time.monotonic() < ann_deadline:
                time.sleep(0.02)
            assert len(mock_state["annotation_calls"]) >= 1, "Expected POST /api/projects/{id}/annotations"
            cdp.eval_js("""
                document.querySelector('#region-annotator-layer .region-box-pin').click();
                document.getElementById('region-popover-apply-btn').click();
            """)
            cdp.wait_for("document.getElementById('composer-region-pins').classList.contains('hidden')")
            stage_deadline = time.monotonic() + 5.0
            while len(mock_state["stage_calls"]) <= prev_stage_calls and time.monotonic() < stage_deadline:
                time.sleep(0.02)
            assert len(mock_state["stage_calls"]) > prev_stage_calls
            last_stage_call = mock_state["stage_calls"][-1]
            assert isinstance(last_stage_call.get("region_annotations"), list) and len(last_stage_call["region_annotations"]) == 1, (
                f"Expected region_annotations forwarded to Nano Banana stage stream, got: {last_stage_call}"
            )
            print("[PASS] Journey 8: Spatial Region Highlight & Nano Banana Visual Callout Flow (Dark & Light)")

            # ---------------------------------------------------------------
            # Journey 9: Lighting 2700K + 3D Layers + Interactive 3D (1440 & 1024 Dark + Light)
            # ---------------------------------------------------------------
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); location.reload();")
            cdp.set_viewport(1440, 900)
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            cdp.eval_js("document.getElementById('toggle-projects-btn').click();")
            cdp.wait_for("document.querySelectorAll('#saved-projects-list .project-card').length >= 2")
            cdp.eval_js("document.querySelectorAll('#saved-projects-list .project-card')[0].click();")
            cdp.wait_for("document.getElementById('qa-certified-pill')?.textContent?.includes('PASS')")

            cdp.eval_js("""
                if (!document.getElementById('studio-controls-drawer').classList.contains('hidden')) document.getElementById('close-controls-btn').click();
                document.getElementById('lt-warm-toggle-btn').click();
                document.querySelector('[data-lt-view="theater"]').click();
            """)
            cdp.wait_for("document.querySelectorAll('#paper-theater-stack svg.paper-theater-plane').length === 4")
            j9_info = cdp.eval_js("""
                const warmBtn = document.getElementById('lt-warm-toggle-btn');
                return {
                  illum: document.getElementById('joy-xtra-mat-bezel').dataset.illumination,
                  warmPressed: warmBtn.getAttribute('aria-pressed'),
                  warmActive: warmBtn.classList.contains('active'),
                  inspectClosed: document.getElementById('lt-inspect-menu').classList.contains('hidden'),
                  bezelHeight: document.getElementById('joy-xtra-mat-bezel').getBoundingClientRect().height,
                  planes: document.querySelectorAll('#paper-theater-stack svg.paper-theater-plane').length,
                  dockTabs: document.querySelectorAll('#swatch-dock-fan .dock-paper-tab').length,
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            """)
            assert j9_info["illum"] == "warm_2700k" and j9_info["warmPressed"] == "true" and j9_info["warmActive"] and j9_info["inspectClosed"], j9_info
            assert j9_info["bezelHeight"] >= 340 and j9_info["planes"] == 4 and j9_info["dockTabs"] == 4 and not j9_info["overflow"], j9_info
            _assert_or_update_golden("14_paper_theater_2700k_1440_dark.png", cdp.screenshot_png(), update_goldens)

            cdp.eval_js("document.getElementById('theme-toggle-btn').click();")
            cdp.wait_for("document.documentElement.dataset.theme === 'light'")
            assert not cdp.eval_js("return document.documentElement.scrollWidth > window.innerWidth;")
            _assert_or_update_golden("15_paper_theater_2700k_1440_light.png", cdp.screenshot_png(), update_goldens)

            # Verify 1024x768 Light & Dark on active 3D Layers preview
            cdp.set_viewport(1024, 768)
            assert cdp.eval_js("""
                const cf = document.getElementById('chat-form').getBoundingClientRect();
                const cs = document.getElementById('chat-send-btn').getBoundingClientRect();
                return document.documentElement.scrollWidth <= window.innerWidth &&
                  cf.top >= 0 && cf.bottom <= window.innerHeight &&
                  cs.top >= 0 && cs.bottom <= window.innerHeight && cs.height > 20;
            """), "Floating prompt bar clipped or overflowed at 1024x768"
            _assert_or_update_golden("16_paper_theater_2700k_1024_light.png", cdp.screenshot_png(), update_goldens)

            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); document.documentElement.dataset.theme = 'dark';")
            assert not cdp.eval_js("return document.documentElement.scrollWidth > window.innerWidth;")
            _assert_or_update_golden("17_paper_theater_2700k_1024_dark.png", cdp.screenshot_png(), update_goldens)
            print("[PASS] Journey 9: Warm 2700K Lighting & 3D Layers Preview (1440 & 1024 Dark + Light)")

            # ---------------------------------------------------------------
            # Journey 10: Assemble Phase (Face-Down Foam Flip + Frame Depth + Contrast) & Cut Mat Queue
            # ---------------------------------------------------------------
            cdp.set_viewport(1440, 900)
            assert cdp.eval_js("""
                const drawer = document.getElementById('studio-controls-drawer');
                const cf = document.getElementById('chat-form').getBoundingClientRect();
                const cs = document.getElementById('chat-send-btn').getBoundingClientRect();
                return drawer.classList.contains('hidden') &&
                  cf.top >= 0 && cf.bottom <= window.innerHeight &&
                  cs.top >= 0 && cs.bottom <= window.innerHeight && cs.height > 20;
            """), "Options drawer unexpectedly reopened on 1024->1440 resize or chat bar clipped"
            cdp.eval_js("document.querySelector('[data-preview-tab=\"export\"]').click();")
            assert cdp.eval_js("return !document.getElementById('cricut-mat-queue-card').classList.contains('hidden') && document.querySelectorAll('#cricut-mat-queue-grid .mat-queue-item').length === 4;")

            cdp.eval_js("document.querySelector('[data-preview-tab=\"blueprint\"]').click();")
            cdp.wait_for("!document.getElementById('bench-assembly-player').classList.contains('hidden')")
            j10_assemble = cdp.eval_js("""
                const depthDet = document.getElementById('assemble-depth-disclosure');
                const jigDet = document.getElementById('assemble-jig-disclosure');
                const depthClosedByDefault = Boolean(depthDet && !depthDet.open);
                const jigClosedByDefault = Boolean(jigDet && !jigDet.open);
                if (depthDet && !depthDet.open) depthDet.open = true;
                const res = {
                  depthClosedByDefault,
                  jigClosedByDefault,
                  zRebateVisible: !document.getElementById('z-rebate-gauge-card').classList.contains('hidden'),
                  zRebateText: document.getElementById('z-rebate-gauge-card').textContent,
                  squintVisible: !document.getElementById('squint-contrast-strip').classList.contains('hidden'),
                  squintPairs: document.querySelectorAll('#squint-contrast-strip .squint-pair-chip').length,
                };
                if (depthDet) depthDet.open = false;
                return res;
            """)
            assert j10_assemble["depthClosedByDefault"] and j10_assemble["jigClosedByDefault"], j10_assemble
            assert j10_assemble["zRebateVisible"] and "SANNAHED" in j10_assemble["zRebateText"] and j10_assemble["squintVisible"] and j10_assemble["squintPairs"] == 3, j10_assemble

            cdp.eval_js("""
                document.getElementById('bench-next-btn').click();
                document.getElementById('bench-flip-toggle-btn').click();
            """)
            j10_bench = cdp.eval_js("""
                return {
                  stepText: document.querySelector('.bench-step-kicker')?.textContent || '',
                  mirrored: document.getElementById('bench-sheet-canvas')?.classList.contains('mirrored'),
                  bannerText: document.getElementById('bench-flip-banner')?.textContent || '',
                  hasFoamRim: Boolean(document.querySelector('.bench-foam-rim-overlay')),
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            """)
            assert "Step 2 of 4" in j10_bench["stepText"] and j10_bench["mirrored"] and "MIRRORED" in j10_bench["bannerText"].upper() and j10_bench["hasFoamRim"] and not j10_bench["overflow"], j10_bench
            _assert_or_update_golden("18_bench_assembly_flipped_1440_dark.png", cdp.screenshot_png(), update_goldens)

            cdp.eval_js("localStorage.setItem('cardstock_theme', 'light'); document.documentElement.dataset.theme = 'light';")
            assert not cdp.eval_js("return document.documentElement.scrollWidth > window.innerWidth;")
            _assert_or_update_golden("19_bench_assembly_flipped_1440_light.png", cdp.screenshot_png(), update_goldens)

            cdp.set_viewport(1024, 768)
            assert cdp.eval_js("""
                const cf = document.getElementById('chat-form').getBoundingClientRect();
                const cs = document.getElementById('chat-send-btn').getBoundingClientRect();
                return document.documentElement.scrollWidth <= window.innerWidth &&
                  cf.top >= 0 && cf.bottom <= window.innerHeight &&
                  cs.top >= 0 && cs.bottom <= window.innerHeight && cs.height > 20;
            """), "Assemble floating prompt bar clipped or overflowed at 1024x768"
            _assert_or_update_golden("20_bench_assembly_flipped_1024_light.png", cdp.screenshot_png(), update_goldens)

            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); document.documentElement.dataset.theme = 'dark';")
            assert not cdp.eval_js("return document.documentElement.scrollWidth > window.innerWidth;")
            _assert_or_update_golden("21_bench_assembly_flipped_1024_dark.png", cdp.screenshot_png(), update_goldens)

            # Verify toggling to Printable Full Blueprint PNG still works cleanly
            cdp.eval_js("document.querySelector('[data-bench-mode=\"sheet\"]').click();")
            assert cdp.eval_js("return !document.getElementById('blueprint-stage-wrap').classList.contains('hidden');")
            print("[PASS] Journey 10: Assemble Phase + Face-Down Foam Flip + Frame Depth/Contrast + Mat Queue (1440 & 1024 Dark + Light)")

            # ---------------------------------------------------------------
            # Journey 11: Maker Suite Capabilities Across Preview, Options Drawer, Assemble, and Cut
            # ---------------------------------------------------------------
            cdp.set_viewport(1440, 900)
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); document.documentElement.dataset.theme = 'dark';")
            j11_menu = cdp.eval_js("""
                document.querySelector('[data-preview-tab="25d"]').click();
                document.querySelector('[data-lt-view="elevation"]').click();
                const menuBtn = document.getElementById('lt-inspect-menu-btn');
                const menu = document.getElementById('lt-inspect-menu');
                const initiallyClosed = menu.classList.contains('hidden') && menuBtn.getAttribute('aria-expanded') === 'false';
                menuBtn.click();
                const openedForIllum = !menu.classList.contains('hidden') && menuBtn.getAttribute('aria-expanded') === 'true';
                document.querySelector('[data-lt-illum="daylight"]').click();
                const closedAfterIllum = menu.classList.contains('hidden') && menuBtn.getAttribute('aria-expanded') === 'false';
                menuBtn.click();
                document.querySelector('[data-lt-lens="tsuri_stress"]').click();
                const closedAfterLens = menu.classList.contains('hidden') && menuBtn.getAttribute('aria-expanded') === 'false';
                return { initiallyClosed, openedForIllum, closedAfterIllum, closedAfterLens };
            """)
            assert all(j11_menu.values()), f"Inspect menu lifecycle failed: {j11_menu}"
            cdp.wait_for("""
                (() => {
                  const ov = document.getElementById('tsuri-heatmap-overlay');
                  return ov && !ov.classList.contains('hidden') && Boolean(ov.querySelector('.vc-tsuri-hud-pill'));
                })()
            """)
            j11_tsuri = cdp.eval_js("""
                const ov = document.getElementById('tsuri-heatmap-overlay');
                return {
                  lens: document.getElementById('joy-xtra-mat-bezel').dataset.xrayLens,
                  hudText: ov.querySelector('.vc-tsuri-hud-pill')?.textContent || '',
                  pinCount: ov.querySelectorAll('.vc-tsuri-pin').length,
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            """)
            assert j11_tsuri["lens"] == "tsuri_stress" and "0 CONFETTI" in j11_tsuri["hudText"].upper() and not j11_tsuri["overflow"], j11_tsuri
            _assert_or_update_golden("22_maker_suite_tsuri_1440_dark.png", cdp.screenshot_png(), update_goldens)

            cdp.eval_js("localStorage.setItem('cardstock_theme', 'light'); document.documentElement.dataset.theme = 'light';")
            assert not cdp.eval_js("return document.documentElement.scrollWidth > window.innerWidth;")
            _assert_or_update_golden("23_maker_suite_tsuri_1440_light.png", cdp.screenshot_png(), update_goldens)

            # Verify Squad Gamma (Gentle-Hands & Evening Time) & Squad Beta (Heirloom & Inlay) in Options Drawer
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); document.documentElement.dataset.theme = 'dark';")
            cdp.eval_js("""
                if (document.getElementById('studio-controls-drawer').classList.contains('hidden')) {
                  document.getElementById('toggle-controls-btn').click();
                }
                if (document.getElementById('maker-ergonomics-drawer-card').classList.contains('hidden')) {
                  document.getElementById('toggle-show-all-controls-btn').click();
                }
            """)
            cdp.wait_for("Boolean(document.querySelector('#maker-ergonomics-drawer-mount .vc-ergo-card')) && Boolean(document.querySelector('#maker-heirloom-drawer-mount .vc-heirloom-bay'))")
            j11_drawer = cdp.eval_js("""
                const eMount = document.getElementById('maker-ergonomics-drawer-mount');
                const gentleBtn = Array.from(eMount.querySelectorAll('button')).find(b => b.textContent.toUpperCase().includes('GENTLE HANDS'));
                if (gentleBtn) gentleBtn.click();
                const btn45 = Array.from(eMount.querySelectorAll('button')).find(b => b.textContent.trim().toUpperCase() === '45 MIN');
                if (btn45) btn45.click();

                const hMount = document.getElementById('maker-heirloom-drawer-mount');
                const catTile = Array.from(hMount.querySelectorAll('[role="radio"]')).find(el => el.textContent.toUpperCase().includes('CAT'));
                if (catTile) catTile.click();
                const dedInput = hMount.querySelector('input[type="text"]');
                if (dedInput) {
                  dedInput.value = 'FOR MOM · CHRISTMAS 2026';
                  dedInput.dispatchEvent(new Event('input', { bubbles: true }));
                }
                const pocketChk = hMount.querySelector('input[type="checkbox"]');
                if (pocketChk && !pocketChk.checked) pocketChk.click();

                return {
                  hasErgoCard: Boolean(eMount.querySelector('.vc-ergo-card')),
                  ergoText: eMount.textContent,
                  layersSliderVal: Number(document.getElementById('layers-slider')?.value || 10),
                  motifTiles: hMount.querySelectorAll('[role="radio"]').length,
                  hasBackplateSvg: Boolean(hMount.querySelector('svg')),
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            """)
            assert j11_drawer["hasErgoCard"] and "COMFORT" in j11_drawer["ergoText"].upper() and j11_drawer["layersSliderVal"] <= 8, j11_drawer
            assert j11_drawer["motifTiles"] == 6 and j11_drawer["hasBackplateSvg"] and not j11_drawer["overflow"], j11_drawer
            cdp.eval_js("document.getElementById('close-controls-btn').click();")

            # Verify Squad Delta (Corner Alignment Tray & Bridge Floor) in 2 Assemble
            cdp.eval_js("document.querySelector('[data-preview-tab=\"blueprint\"]').click();")
            cdp.wait_for("Boolean(document.querySelector('#maker-tsuri-jig-mount .vc-tsuri-card'))")
            j11_assemble = cdp.eval_js("""
                const jigDet = document.getElementById('assemble-jig-disclosure');
                const jigClosedByDefault = Boolean(jigDet && !jigDet.open);
                if (jigDet && !jigDet.open) jigDet.querySelector('summary').click();
                return {
                  jigClosedByDefault,
                  jigOpened: Boolean(jigDet && jigDet.open),
                  hasJigSchematic: Boolean(document.querySelector('#maker-tsuri-jig-mount .vc-jig-schematic-wrap svg')),
                  tsuriRows: document.querySelectorAll('#maker-tsuri-jig-mount .vc-tsuri-bar-row').length,
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            """)
            assert j11_assemble["jigClosedByDefault"] and j11_assemble["jigOpened"] and j11_assemble["hasJigSchematic"] and j11_assemble["tsuriRows"] == 4 and not j11_assemble["overflow"], j11_assemble

            # Verify Squad Alpha (Stash Shield 20x20mm Coupon & US Letter Trim) in 3 Cut
            cdp.eval_js("document.querySelector('[data-preview-tab=\"export\"]').click();")
            cdp.wait_for("Boolean(document.querySelector('#maker-stash-shield-mount .vc-stash-shield-root'))")
            j11_cut_defaults = cdp.eval_js("""
                const stashDet = document.getElementById('cut-stash-disclosure');
                const qaDet = document.getElementById('qa-checks-section');
                const bridgeDet = document.getElementById('cricut-export-details');
                const allClosed = Boolean(stashDet && !stashDet.open && qaDet && !qaDet.open && bridgeDet && !bridgeDet.open);
                if (stashDet && !stashDet.open) stashDet.querySelector('summary').click();
                return { allClosed, stashOpened: Boolean(stashDet && stashDet.open) };
            """)
            assert j11_cut_defaults["allClosed"] and j11_cut_defaults["stashOpened"], j11_cut_defaults
            cdp.eval_js("document.querySelector('#maker-stash-shield-mount [data-vc-action=\"run-coupon-preview\"]').click();")
            cdp.wait_for("Boolean(document.querySelector('#maker-stash-shield-mount .vc-coupon-preview-plate svg'))")
            j11_export = cdp.eval_js("""
                return {
                  hasTrimSvg: Boolean(document.querySelector('#maker-stash-shield-mount [data-testid="stash-trim-diagram"] svg')),
                  hasCouponPreviewSvg: Boolean(document.querySelector('#maker-stash-shield-mount .vc-coupon-preview-plate svg')),
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            """)
            assert j11_export["hasTrimSvg"] and j11_export["hasCouponPreviewSvg"] and not j11_export["overflow"], f"Journey 11 export failed: {j11_export}"
            _assert_or_update_golden("24_maker_suite_export_1440_dark.png", cdp.screenshot_png(), update_goldens)

            cdp.set_viewport(1024, 768)
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'light'); document.documentElement.dataset.theme = 'light';")
            assert not cdp.eval_js("return document.documentElement.scrollWidth > window.innerWidth;")
            _assert_or_update_golden("25_maker_suite_export_1024_light.png", cdp.screenshot_png(), update_goldens)
            print("[PASS] Journey 11: Full 7-Capability Maker Suite (Preview, Options Drawer, Assemble, Cut)")

            # ---------------------------------------------------------------
            # Journey 12: MCP Side-Pane Width (390x844 Dark & Light, :root.is-mcp-host)
            # ---------------------------------------------------------------
            cdp.set_viewport(390, 844)
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); location.reload();")
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            cdp.eval_js("""
                document.documentElement.classList.add('is-mcp-host');
                document.getElementById('mcp-toggle-chat-deck-btn').classList.remove('hidden');
                document.getElementById('toggle-projects-btn').click();
            """)
            cdp.wait_for("document.querySelectorAll('#saved-projects-list .project-card').length >= 2")
            cdp.eval_js("document.querySelectorAll('#saved-projects-list .project-card')[0].click();")
            cdp.wait_for("document.getElementById('qa-certified-pill')?.textContent?.includes('PASS')")

            # Verify Stage-first view, topbar height <= 64, 0 horizontal overflow, no topbar clipping, and clamped Highlight Region popover
            j12_stage = cdp.eval_js("""
                const topbarH = document.querySelector('.topbar')?.getBoundingClientRect().height || 0;
                const actionsRight = Math.max(0, ...Array.from(document.querySelectorAll('.topbar-actions > *'))
                  .filter(el => getComputedStyle(el).display !== 'none')
                  .map(el => el.getBoundingClientRect().right));
                const toggleBtn = document.getElementById('mcp-toggle-chat-deck-btn');
                const stagePane = document.getElementById('stage-pane');
                const chatPane = document.getElementById('chat-pane');
                const toolbar = document.getElementById('light-table-toolbar');
                const toolbarRight = toolbar ? toolbar.getBoundingClientRect().right : 0;
                return {
                  topbarH,
                  actionsRight,
                  toolbarRight,
                  innerWidth: window.innerWidth,
                  toggleVisible: getComputedStyle(toggleBtn).display !== 'none',
                  toggleText: toggleBtn.textContent.trim(),
                  stageShown: getComputedStyle(stagePane).display !== 'none',
                  chatHidden: getComputedStyle(chatPane).display === 'none',
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            """)
            assert j12_stage["topbarH"] <= 64 and j12_stage["actionsRight"] <= j12_stage["innerWidth"], f"Topbar clipped at 390px: {j12_stage}"
            assert j12_stage["toolbarRight"] <= j12_stage["innerWidth"] + 0.5, f"Toolbar clipped at 390px: {j12_stage}"
            assert j12_stage["toggleVisible"] and j12_stage["toggleText"] == "Chat", j12_stage
            assert j12_stage["stageShown"] and j12_stage["chatHidden"] and not j12_stage["overflow"], j12_stage

            # Open Highlight Region popover and verify it stays clamped inside 390px viewport
            j12_pop = cdp.eval_js("""
                document.getElementById('stage-annotate-toggle-btn').click();
                const layer = document.getElementById('region-annotator-layer');
                const r = layer.getBoundingClientRect();
                const x0 = r.left + r.width * 0.25;
                const y0 = r.top + r.height * 0.2;
                const x1 = r.left + r.width * 0.75;
                const y1 = r.top + r.height * 0.5;
                layer.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, clientX: x0, clientY: y0, button: 0 }));
                window.dispatchEvent(new MouseEvent('mousemove', { bubbles: true, clientX: x1, clientY: y1 }));
                window.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, clientX: x1, clientY: y1, button: 0 }));
                const popEl = document.getElementById('region-comment-popover');
                const applyBtn = document.getElementById('region-popover-apply-btn');
                const well = document.querySelector('.mat-canvas-well');
                const pr = popEl.getBoundingClientRect();
                const ar = applyBtn.getBoundingClientRect();
                const wr = well ? well.getBoundingClientRect() : null;
                const hitApply = document.elementFromPoint(ar.left + ar.width / 2, ar.top + ar.height / 2);
                return {
                  left: pr.left,
                  right: pr.right,
                  width: pr.width,
                  popBottom: pr.bottom,
                  applyBottom: ar.bottom,
                  applyClickable: Boolean(hitApply && (hitApply === applyBtn || applyBtn.contains(hitApply))),
                  insideWell: Boolean(!wr || (pr.bottom <= wr.bottom + 1 && ar.bottom <= wr.bottom + 1)),
                  inViewport: ar.bottom <= window.innerHeight && ar.top >= 0,
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            """)
            assert j12_pop["left"] >= 0 and j12_pop["right"] <= 390.5 and not j12_pop["overflow"], f"Clamped popover failed at 390px: {j12_pop}"
            assert j12_pop["applyClickable"] and j12_pop["insideWell"] and j12_pop["inViewport"], f"Popover/Apply Edit clipped at 390px: {j12_pop}"
            _assert_or_update_golden("26_mcp_sidepane_stage_390_dark.png", cdp.screenshot_png(), update_goldens)

            cdp.eval_js("localStorage.setItem('cardstock_theme', 'light'); document.documentElement.dataset.theme = 'light';")
            assert not cdp.eval_js("return document.documentElement.scrollWidth > window.innerWidth;")
            _assert_or_update_golden("27_mcp_sidepane_stage_390_light.png", cdp.screenshot_png(), update_goldens)

            # Toggle to Chat via #mcp-toggle-chat-deck-btn (.mcp-chat-expanded)
            cdp.eval_js("""
                localStorage.setItem('cardstock_theme', 'dark');
                document.documentElement.dataset.theme = 'dark';
                document.getElementById('region-popover-close-btn').click();
                document.getElementById('mcp-toggle-chat-deck-btn').click();
            """)
            j12_chat = cdp.eval_js("""
                const main = document.getElementById('atelier-main');
                const toggleBtn = document.getElementById('mcp-toggle-chat-deck-btn');
                const actionsRight = Math.max(0, ...Array.from(document.querySelectorAll('.topbar-actions > *'))
                  .filter(el => getComputedStyle(el).display !== 'none')
                  .map(el => el.getBoundingClientRect().right));
                const chatScroll = document.getElementById('chat-scroll');
                const threadToggle = document.getElementById('chat-thread-toggle-btn');
                return {
                  expanded: main.classList.contains('mcp-chat-expanded'),
                  ariaExpanded: toggleBtn.getAttribute('aria-expanded'),
                  toggleText: toggleBtn.textContent.trim(),
                  actionsRight,
                  innerWidth: window.innerWidth,
                  stageHidden: getComputedStyle(document.getElementById('stage-pane')).display === 'none',
                  chatShown: getComputedStyle(document.getElementById('chat-pane')).display !== 'none',
                  chatScrollShown: getComputedStyle(chatScroll).display !== 'none' && chatScroll.getBoundingClientRect().height > 100,
                  threadToggleHidden: getComputedStyle(threadToggle).display === 'none' || threadToggle.classList.contains('hidden'),
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            """)
            assert j12_chat["expanded"] and j12_chat["ariaExpanded"] == "true" and j12_chat["toggleText"] == "Stage", j12_chat
            assert j12_chat["actionsRight"] <= j12_chat["innerWidth"], f"Topbar clipped in 390px chat view: {j12_chat}"
            assert j12_chat["stageHidden"] and j12_chat["chatShown"] and j12_chat["chatScrollShown"] and j12_chat["threadToggleHidden"] and not j12_chat["overflow"], j12_chat
            _assert_or_update_golden("28_mcp_sidepane_chat_390_dark.png", cdp.screenshot_png(), update_goldens)

            cdp.eval_js("document.getElementById('mcp-toggle-chat-deck-btn').click();")
            assert cdp.eval_js("return !document.getElementById('atelier-main').classList.contains('mcp-chat-expanded') && document.getElementById('mcp-toggle-chat-deck-btn').textContent.trim() === 'Chat';")
            print("[PASS] Journey 12: MCP Side-Pane Width (390x844 Dark & Light, Clamped Popover, Chat/Stage Toggle)")

            _collect_errors()
            assert not unexpected_errors, f"Unexpected browser console/network errors: {unexpected_errors}"
        finally:
            cdp.close()
            chrome_proc.terminate()
            try:
                chrome_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                chrome_proc.kill()
            server.should_exit = True
            srv_thread.join(timeout=5)

    print(f"UI E2E & GOLDENS SUITE PASS (12/12 journeys) in {time.perf_counter() - t0:.2f}s.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Deterministic UI E2E & Screenshot Golden Regression Suite")
    parser.add_argument("--update-goldens", action="store_true", help="Capture/update baseline golden PNGs under qa/ui_goldens/")
    args = parser.parse_args()
    return run_suite(update_goldens=bool(args.update_goldens))


if __name__ == "__main__":
    raise SystemExit(main())
