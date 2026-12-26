"""Deterministic headless Chrome E2E & visual screenshot golden regression suite for Cardstock Studio UI.

Usage:
    .venv/bin/python3 -u qa/test_ui_e2e_and_goldens.py
    .venv/bin/python3 -u qa/test_ui_e2e_and_goldens.py --update-goldens
"""
from __future__ import annotations

import argparse
import asyncio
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
        if state_box.get("hold_stage_stream"):
            state_box["hold_stage_stream"] = False
            state_box["release_held_stream"] = False
            thumb_b64 = base64.b64encode(png_adapted).decode("ascii")
            thumb_url = f"data:image/png;base64,{thumb_b64}"

            async def _held_gen() -> Any:
                plan_ev = {
                    "type": "plan",
                    "stages": [
                        {"id": "artwork", "label": "Concept Art"},
                        {"id": "adapt", "label": "Director Plan"},
                        {"id": "decompose", "label": "Layer CSG"},
                        {"id": "shape", "label": "Peel & Frame"},
                        {"id": "certify", "label": "Joy Xtra QA"},
                    ],
                    "elapsed_ms": 120,
                }
                yield f"data: {json.dumps(plan_ev)}\n\n"
                adapt_ev = {
                    "type": "stage",
                    "stage_id": "adapt",
                    "status": "active",
                    "message": "Directing flat cardstock adaptation (balanced)…",
                    "detail": "Gemini Director • 6 swatches",
                    "elapsed_ms": 400,
                    "progress_pct": 42,
                    "adaptation_plan": {
                        "subject_essence": "Hero reindeer silhouette over layered pine ridge",
                        "director_notes": "Elevated sleigh contrast on crimson glitter plane",
                    },
                    "preview": {
                        "slot": "adapted",
                        "label": "Adapted Art",
                        "data_url": thumb_url,
                    },
                }
                yield f"data: {json.dumps(adapt_ev)}\n\n"
                orch_ev = {
                    "type": "orchestration",
                    "round_idx": 1,
                    "message": "Verifying mat peel necks & foam spacers",
                    "detail": "All necks >= 1.35 mm",
                    "elapsed_ms": 900,
                    "progress_pct": 78,
                    "metadata": {
                        "qa_score": "10/10",
                        "foam": {"distinct_foam_z_levels": 3},
                        "peel": {"min_neck_mm": 1.4},
                        "cut": {"est_cut_min": 11.2},
                    },
                }
                yield f"data: {json.dumps(orch_ev)}\n\n"
                state_box["stream_holding"] = True
                try:
                    for _ in range(400):
                        if state_box.get("release_held_stream"):
                            break
                        if await request.is_disconnected():
                            state_box["aborted_streams"] = int(state_box.get("aborted_streams", 0)) + 1
                            return
                        await asyncio.sleep(0.025)
                    yield f"data: {json.dumps(payload)}\n\n"
                finally:
                    state_box["stream_holding"] = False

            return StreamingResponse(_held_gen(), media_type="text/event-stream")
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


def _assert_swiss_industrial_css_invariants(cdp: _CdpClient, label: str) -> None:
    """Enforce Swiss Die-Cut Industrialism CSS invariants: border-radius <= 4px, zero 999px pills, and Vermilion vs Emerald chromatic separation."""
    audit = cdp.eval_js("""
        const selectors = [
          'button', 'input:not([type="range"]):not([type="checkbox"]):not([type="radio"])', 'select', 'textarea',
          '.session-pill', '.status-pill', '.count-badge', '.version-badge', '.qa-pill',
          '.trust-badge', '.hero-obj-pill', '.spec-chip', '.meta-pill', '.msg-bubble',
          '.quick-reply-pill', '.tool-activity-card', '.tool-progress-track', '.tool-stage-pill',
          '.tool-trace-tag', '.tool-live-preview-img', '.thinking-trace-details',
          '.chat-queue-tray', '.chat-queue-item', '.chat-queue-badge', '.composer-send-now-btn',
          '.workbench-card', '.mockup-card', '.stage-tab', '.lt-pill-btn', '.lt-annotate-btn',
          '.region-pin-chip', '.region-comment-popover', '.mat-queue-item', '.bench-ritual-card',
          '.tactile-spec-token', '.idea-card', '.palette-chip', '.finish-badge', '.qa-check-item',
          '.vc-stash-bridge-pill', '.vc-stash-btn', '.vc-heirloom-bay', '.vc-heirloom-badge',
          '.vc-heirloom-motif-tile', '.vc-ergo-card', '.vc-ergo-stamp', '.vc-ergo-detent',
          '.vc-tsuri-card', '.vc-tsuri-seal', '.vc-tsuri-hud-pill', '.vc-jig-download-btn',
          '.vc-coupon-preview-plate'
        ];
        const seen = new Set();
        const radiusViolations = [];
        for (const sel of selectors) {
          for (const el of document.querySelectorAll(sel)) {
            if (seen.has(el)) continue;
            seen.add(el);
            const r = el.getBoundingClientRect();
            if (r.width <= 0 || r.height <= 0) continue;
            // Skip tiny 1:1 pinhole circles (<= 20x20px)
            if (r.width <= 20 && r.height <= 20 && Math.abs(r.width - r.height) <= 2) continue;
            const cs = getComputedStyle(el);
            if (cs.display === 'none' || cs.visibility === 'hidden') continue;
            for (const prop of ['borderTopLeftRadius', 'borderTopRightRadius', 'borderBottomLeftRadius', 'borderBottomRightRadius']) {
              const raw = cs[prop] || '0px';
              const px = parseFloat(raw);
              if (Number.isFinite(px) && px > 4.05) {
                radiusViolations.push(`${el.tagName.toLowerCase()}#${el.id || ''}.${(el.className && String(el.className).split(' ')[0]) || ''} ${prop}=${raw}`);
                break;
              }
            }
          }
        }
        const parseRgb = (s) => {
          const m = String(s || '').match(/rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)/);
          return m ? [Number(m[1]), Number(m[2]), Number(m[3])] : null;
        };
        const sendBtn = document.getElementById('chat-send-btn');
        const sendBg = sendBtn ? parseRgb(getComputedStyle(sendBtn).backgroundColor) : null;
        const okDot = document.querySelector('#server-status-pill.status-pill--ok .status-dot');
        const dotBg = okDot ? parseRgb(getComputedStyle(okDot).backgroundColor) : null;
        return {
          checkedCount: seen.size,
          radiusViolations: radiusViolations.slice(0, 12),
          sendBg,
          dotBg,
        };
    """)
    assert not audit["radiusViolations"], f"[{label}] Swiss Die-Cut border-radius > 4px violation(s): {audit['radiusViolations']}"
    if audit["sendBg"]:
        r_s, g_s, b_s = audit["sendBg"]
        assert r_s >= 190 and r_s > g_s + 110 and g_s >= b_s, f"[{label}] Primary CTA must use Signal Vermilion, got rgb={audit['sendBg']}"
    if audit["dotBg"]:
        r_d, g_d, _b_d = audit["dotBg"]
        assert g_d > r_d + 40, f"[{label}] Ready status indicator must use Calibration Emerald, got rgb={audit['dotBg']}"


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
            # Journey 1: Minimal Blank-Canvas Entry (1440 Dark, 1440 Light, 1024 Dark)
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
                const imgs = document.querySelectorAll('#chat-pane img').length;
                const allImgs = Array.from(document.querySelectorAll('img'));
                const visibleImgs = allImgs.filter(im => {
                  const r = im.getBoundingClientRect();
                  return r.width > 0 && r.height > 0 && getComputedStyle(im).display !== 'none';
                }).length;
                const eagerSrcImgs = allImgs.filter(im => Boolean(im.getAttribute('src'))).length;
                return {
                  minimal: main.classList.contains('atelier-main--minimal'),
                  sbHidden: sb.classList.contains('hidden'),
                  stHidden: st.classList.contains('hidden'),
                  imgs,
                  visibleImgs,
                  eagerSrcImgs,
                  strataPlanes: document.querySelectorAll('#boot-3d-rig .boot-strata-plane').length,
                  specimenSvgs: document.querySelectorAll('.idea-card .idea-specimen-svg').length,
                  brandHasVibecut: (document.querySelector('.brand-wordmark')?.textContent || '').includes('VIBECUT'),
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                  theme: document.documentElement.dataset.theme,
                };
            """)
            assert j1["minimal"] and j1["sbHidden"] and not j1["stHidden"], f"Journey 1 Always-Alive VibeCut cutting table failed: {j1}"
            assert j1["strataPlanes"] == 6 and j1["specimenSvgs"] == 4 and j1["brandHasVibecut"], f"Journey 1 3D strata / VibeCut brand missing: {j1}"
            assert j1["imgs"] == 0 and j1["visibleImgs"] == 0 and j1["eagerSrcImgs"] == 0, f"Journey 1 eager raster image detected on blank boot: {j1}"
            assert not j1["overflow"], f"Journey 1 horizontal overflow at 1440x900: {j1}"
            assert j1["theme"] == "dark"
            _assert_swiss_industrial_css_invariants(cdp, "Journey 1 Boot Dark")
            _assert_or_update_golden("01_minimal_entry_1440_dark.png", cdp.screenshot_png(), update_goldens)

            # Light mode 1440x900
            cdp.eval_js("""
                localStorage.setItem('cardstock_theme', 'light');
                document.documentElement.dataset.theme = 'light';
                return true;
            """)
            # Click theme toggle twice from dark? Instead cycle cleanly via button in Journey 6; here set light directly
            cdp.eval_js("location.reload();")
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            assert cdp.eval_js("return document.documentElement.dataset.theme === 'light';")
            _assert_swiss_industrial_css_invariants(cdp, "Journey 1 Boot Light")
            _assert_or_update_golden("02_minimal_entry_1440_light.png", cdp.screenshot_png(), update_goldens)

            # 1024x768 Dark & Light mode
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); location.reload();")
            cdp.set_viewport(1024, 768)
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            assert not cdp.eval_js("return document.documentElement.scrollWidth > window.innerWidth;")
            assert cdp.eval_js("return document.querySelectorAll('#welcome-tactile-tokens .tactile-spec-token').length >= 5;")
            assert cdp.eval_js("return document.querySelectorAll('.idea-card .idea-swatch-fan').length === 4;")
            _assert_or_update_golden("03_minimal_entry_1024_dark.png", cdp.screenshot_png(), update_goldens)

            cdp.eval_js("localStorage.setItem('cardstock_theme', 'light'); location.reload();")
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            assert not cdp.eval_js("return document.documentElement.scrollWidth > window.innerWidth;")
            _assert_or_update_golden("03b_minimal_entry_1024_light.png", cdp.screenshot_png(), update_goldens)

            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); location.reload();")
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            print("[PASS] Journey 1: Minimal Drafting-Desk Entry & Tactile Spec Tokens (1440 & 1024 Dark + Light)")

            # ---------------------------------------------------------------
            # Journey 2: Open-Ended Prompt -> Clarify -> Progressive Control Emergence
            # ---------------------------------------------------------------
            cdp.set_viewport(1440, 900)
            cdp.eval_js("""
                const inp = document.getElementById('chat-input');
                inp.value = 'I want to make a cozy Christmas card shadow box';
                document.getElementById('chat-send-btn').click();
            """)
            cdp.wait_for("document.querySelectorAll('.quick-reply-pill').length >= 1")
            j2 = cdp.eval_js("""
                const sb = document.getElementById('studio-controls-drawer');
                const st = document.getElementById('stage-pane');
                const visKeys = Array.from(document.querySelectorAll('.emergent-control-card[data-control-key]'))
                  .filter(el => !el.classList.contains('hidden'))
                  .map(el => el.dataset.controlKey);
                return {
                  sbHidden: sb.classList.contains('hidden'),
                  stHidden: st.classList.contains('hidden'),
                  visKeys,
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            """)
            assert not j2["sbHidden"], "Emergent sidebar should appear once clarifying controls are revealed"
            assert not j2["stHidden"], "VibeCut 1:1 Cutting Mat & 3D Specimen stage stays alive during clarify turn"
            assert set(["size", "frame_shape", "palette"]).issubset(set(j2["visKeys"])), f"Expected core clarified controls, got {j2['visKeys']}"
            assert "enable_pen_accents" not in j2["visKeys"] and "allow_multipiece_applique" not in j2["visKeys"], f"Unrelated controls leaked: {j2['visKeys']}"
            assert not j2["overflow"]
            _assert_or_update_golden("04_clarify_emergent_controls_1440_dark.png", cdp.screenshot_png(), update_goldens)

            # Verify "Show all controls" toggle (13 progressive controls including §11/§13) and lettering_mode topology gating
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
                  fontOpts,
                  maxLayers,
                };
            """)
            assert all_info["visCount"] == 15, f"Expected all 15 controls visible after Show all controls, got {all_info['visCount']}"
            assert all_info["appliqueDisabledInitially"], "Expected applique_letters gated/disabled when allow_multipiece_applique=False"
            assert all_info["hasContourProfile"], "Expected contour_relief style_profile button"
            assert "classic_serif" in all_info["fontOpts"] and len(all_info["fontOpts"]) == 7, f"Unexpected font_style options: {all_info['fontOpts']}"
            assert str(all_info["maxLayers"]) == "16", f"Expected layers-slider max=16, got {all_info['maxLayers']}"
            cdp.eval_js("document.getElementById('toggle-show-all-controls-btn').click();")
            print("[PASS] Journey 2: Open-Ended Clarify -> Progressive Control Emergence + Show All Toggle")

            # ---------------------------------------------------------------
            # Journey 3: Detailed Prompt -> Mockup + Guaranteed Hero Objects Checklist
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
                return {
                  heroes: Array.from(document.querySelectorAll('#stage-hero-objects-list .hero-obj-pill')).map(el => el.textContent),
                  buildBtnVisible: !document.getElementById('stage-build-cut-btn').classList.contains('hidden'),
                  imgLoaded: Boolean(document.getElementById('preview-25d-img')?.getAttribute('src')),
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            """)
            assert len(j3["heroes"]) >= 3 and j3["buildBtnVisible"] and j3["imgLoaded"] and not j3["overflow"], f"Journey 3 failed: {j3}"
            _assert_or_update_golden("05_detailed_mockup_heroes_1440_dark.png", cdp.screenshot_png(), update_goldens)
            print("[PASS] Journey 3: Detailed Prompt -> Immediate Mockup + Guaranteed Hero Objects Checklist")

            # ---------------------------------------------------------------
            # Journey 4: Two-Speed Sidebar Sync & Pending Apply Bar
            # ---------------------------------------------------------------
            cdp.eval_js("""
                document.getElementById('toggle-projects-btn').click();
            """)
            cdp.wait_for("document.querySelectorAll('#saved-projects-list .project-card').length >= 2")
            cdp.eval_js("document.querySelectorAll('#saved-projects-list .project-card')[0].click();")
            cdp.wait_for("document.getElementById('qa-certified-pill')?.textContent?.includes('QA 10/10 PASS')")

            # Change frame_shape -> pending Apply bar with Resume from layers -> Reset -> change again -> Apply
            cdp.eval_js("""
                const fs = document.getElementById('frame-select');
                fs.value = 'oval';
                fs.dispatchEvent(new Event('change', { bubbles: true }));
            """)
            j4_bar = cdp.eval_js("""
                return {
                  barHidden: document.getElementById('sidebar-apply-bar').classList.contains('hidden'),
                  btnText: document.getElementById('sidebar-apply-btn').textContent,
                };
            """)
            assert not j4_bar["barHidden"] and "Resume from layers" in j4_bar["btnText"], f"Pending apply bar missing: {j4_bar}"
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
            print("[PASS] Journey 4: Two-Speed Sidebar Bidirectional Sync + Pending Apply Bar + Reset")

            # ---------------------------------------------------------------
            # Journey 5: Built Craft Light Table (Dark & Light) & Crimson Severe Blocker Flow
            # ---------------------------------------------------------------
            for tab_id in ("3d", "bom", "blueprint", "export", "25d"):
                cdp.eval_js(f"document.querySelector('[data-preview-tab=\"{tab_id}\"]').click();")
                is_active = cdp.eval_js(f"return !document.getElementById('preview-panel-{tab_id}').classList.contains('hidden');")
                assert is_active, f"Tab {tab_id} did not activate"
            cdp.eval_js("document.querySelector('[data-preview-tab=\"export\"]').click();")
            cdp.wait_for("document.getElementById('export-vm-trust-text')?.textContent?.includes('PASS')")
            _assert_or_update_golden("06_built_light_table_1440_dark.png", cdp.screenshot_png(), update_goldens)

            cdp.eval_js("localStorage.setItem('cardstock_theme', 'light'); location.reload();")
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            cdp.eval_js("document.getElementById('toggle-projects-btn').click();")
            cdp.wait_for("document.querySelectorAll('#saved-projects-list .project-card').length >= 2")
            cdp.eval_js("document.querySelectorAll('#saved-projects-list .project-card')[0].click();")
            cdp.wait_for("document.getElementById('qa-certified-pill')?.textContent?.includes('PASS')")
            cdp.eval_js("document.querySelector('[data-preview-tab=\"export\"]').click();")
            cdp.wait_for("document.getElementById('export-vm-trust-text')?.textContent?.includes('PASS')")
            _assert_or_update_golden("07_built_light_table_1440_light.png", cdp.screenshot_png(), update_goldens)

            # Open blocked craft proj_blocked01 (Light & Dark)
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); location.reload();")
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            cdp.eval_js("document.getElementById('toggle-projects-btn').click();")
            cdp.wait_for("document.querySelectorAll('#saved-projects-list .project-card').length >= 2")
            cdp.eval_js("document.querySelectorAll('#saved-projects-list .project-card')[1].click();")
            cdp.wait_for("document.getElementById('qa-certified-pill')?.textContent?.includes('Blocked · 1 Severe')")
            cdp.eval_js("document.querySelector('[data-preview-tab=\"export\"]').click();")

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
            _assert_or_update_golden("09_severe_blocker_1440_light.png", cdp.screenshot_png(), update_goldens)
            print("[PASS] Journey 5: Built Light Table & Crimson Severe Blocker Flow (Dark & Light + 409 Guard)")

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
            cdp.eval_js("document.querySelector('[data-preview-tab=\"bom\"]').click();")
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

            # Toggle Highlight & Comment, pin Upper-Center region [160, 260, 440, 740], and capture Dark & Light goldens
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
                return {
                  annotating: document.getElementById('stage-annotate-toggle-btn').classList.contains('active'),
                  pinCount: document.querySelectorAll('#region-annotator-layer .region-box-pin').length,
                  popoverVisible: !document.getElementById('region-comment-popover').classList.contains('hidden'),
                  title: document.getElementById('region-popover-title').textContent,
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            """)
            assert j8_pin["annotating"] and j8_pin["pinCount"] == 1 and j8_pin["popoverVisible"], f"Journey 8 pin failed: {j8_pin}"
            assert "Region #1" in j8_pin["title"] and "Upper-Center" in j8_pin["title"] and not j8_pin["overflow"]
            _assert_swiss_industrial_css_invariants(cdp, "Journey 8 Region Reticle Dark")
            _assert_or_update_golden("12_region_highlight_comment_1440_dark.png", cdp.screenshot_png(), update_goldens)

            # Switch to Light mode while region callout & popover are active
            cdp.eval_js("document.getElementById('theme-toggle-btn').click();")
            cdp.wait_for("document.documentElement.dataset.theme === 'light'")
            assert not cdp.eval_js("return document.documentElement.scrollWidth > window.innerWidth;")
            _assert_swiss_industrial_css_invariants(cdp, "Journey 8 Region Reticle Light")
            _assert_or_update_golden("13_region_highlight_comment_1440_light.png", cdp.screenshot_png(), update_goldens)

            # Save pin -> verify composer pin chip & backend /annotations persistence, then click Apply with Nano Banana ->
            prev_stage_calls = len(mock_state["stage_calls"])
            cdp.eval_js("document.getElementById('region-popover-save-btn').click();")
            cdp.wait_for("document.querySelectorAll('#composer-region-pins .region-pin-chip').length === 1")
            assert len(mock_state["annotation_calls"]) >= 1, "Expected POST /api/projects/{id}/annotations"
            cdp.eval_js("""
                document.querySelector('#region-annotator-layer .region-box-pin').click();
                document.getElementById('region-popover-apply-btn').click();
            """)
            cdp.wait_for("document.getElementById('composer-region-pins').classList.contains('hidden')")
            assert len(mock_state["stage_calls"]) > prev_stage_calls
            last_stage_call = mock_state["stage_calls"][-1]
            assert isinstance(last_stage_call.get("region_annotations"), list) and len(last_stage_call["region_annotations"]) == 1, (
                f"Expected region_annotations forwarded to Nano Banana stage stream, got: {last_stage_call}"
            )
            print("[PASS] Journey 8: Spatial Region Highlight & Nano Banana Visual Callout Flow (Dark & Light)")

            # ---------------------------------------------------------------
            # Journey 9: Optical 2700K Light-Table & CSS-3D SVG Paper-Theater + 1024x768 (Dark & Light)
            # ---------------------------------------------------------------
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); location.reload();")
            cdp.set_viewport(1440, 900)
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            cdp.eval_js("document.getElementById('toggle-projects-btn').click();")
            cdp.wait_for("document.querySelectorAll('#saved-projects-list .project-card').length >= 2")
            cdp.eval_js("document.querySelectorAll('#saved-projects-list .project-card')[0].click();")
            cdp.wait_for("document.getElementById('qa-certified-pill')?.textContent?.includes('PASS')")

            cdp.eval_js("""
                document.querySelector('[data-lt-illum="warm_2700k"]').click();
                document.querySelector('[data-lt-view="theater"]').click();
            """)
            cdp.wait_for("document.querySelectorAll('#paper-theater-stack svg.paper-theater-plane').length === 4")
            j9_info = cdp.eval_js("""
                return {
                  illum: document.getElementById('joy-xtra-mat-bezel').dataset.illumination,
                  planes: document.querySelectorAll('#paper-theater-stack svg.paper-theater-plane').length,
                  dockTabs: document.querySelectorAll('#swatch-dock-fan .dock-paper-tab').length,
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            """)
            assert j9_info["illum"] == "warm_2700k" and j9_info["planes"] == 4 and j9_info["dockTabs"] == 4 and not j9_info["overflow"], j9_info
            _assert_or_update_golden("14_paper_theater_2700k_1440_dark.png", cdp.screenshot_png(), update_goldens)

            cdp.eval_js("document.getElementById('theme-toggle-btn').click();")
            cdp.wait_for("document.documentElement.dataset.theme === 'light'")
            assert not cdp.eval_js("return document.documentElement.scrollWidth > window.innerWidth;")
            _assert_or_update_golden("15_paper_theater_2700k_1440_light.png", cdp.screenshot_png(), update_goldens)

            # Verify 1024x768 Light & Dark on active Paper-Theater Light-Table
            cdp.set_viewport(1024, 768)
            assert not cdp.eval_js("return document.documentElement.scrollWidth > window.innerWidth;")
            _assert_or_update_golden("16_paper_theater_2700k_1024_light.png", cdp.screenshot_png(), update_goldens)

            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); document.documentElement.dataset.theme = 'dark';")
            assert not cdp.eval_js("return document.documentElement.scrollWidth > window.innerWidth;")
            _assert_or_update_golden("17_paper_theater_2700k_1024_dark.png", cdp.screenshot_png(), update_goldens)
            print("[PASS] Journey 9: Optical 2700K Light-Table & CSS-3D SVG Paper-Theater (1440 & 1024 Dark + Light)")

            # ---------------------------------------------------------------
            # Journey 10: Bench Assembly Choreographer + Face-Down Foam Flip + Z-Rebate/Squint/Mat Queue
            # ---------------------------------------------------------------
            cdp.set_viewport(1440, 900)
            cdp.eval_js("document.querySelector('[data-preview-tab=\"bom\"]').click();")
            j10_bom = cdp.eval_js("""
                return {
                  zRebateVisible: !document.getElementById('z-rebate-gauge-card').classList.contains('hidden'),
                  zRebateText: document.getElementById('z-rebate-gauge-card').textContent,
                  squintVisible: !document.getElementById('squint-contrast-strip').classList.contains('hidden'),
                  squintPairs: document.querySelectorAll('#squint-contrast-strip .squint-pair-chip').length,
                };
            """)
            assert j10_bom["zRebateVisible"] and "SANNAHED" in j10_bom["zRebateText"] and j10_bom["squintVisible"] and j10_bom["squintPairs"] == 3, j10_bom
            _assert_swiss_industrial_css_invariants(cdp, "Journey 10 Stash & QA")

            cdp.eval_js("document.querySelector('[data-preview-tab=\"export\"]').click();")
            assert cdp.eval_js("return !document.getElementById('cricut-mat-queue-card').classList.contains('hidden') && document.querySelectorAll('#cricut-mat-queue-grid .mat-queue-item').length === 4;")

            cdp.eval_js("document.querySelector('[data-preview-tab=\"blueprint\"]').click();")
            cdp.wait_for("!document.getElementById('bench-assembly-player').classList.contains('hidden')")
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
            assert "Step 2 of 4" in j10_bench["stepText"] and j10_bench["mirrored"] and "MIRRORED" in j10_bench["bannerText"] and j10_bench["hasFoamRim"] and not j10_bench["overflow"], j10_bench
            _assert_swiss_industrial_css_invariants(cdp, "Journey 10 Bench Assembly Dark")
            _assert_or_update_golden("18_bench_assembly_flipped_1440_dark.png", cdp.screenshot_png(), update_goldens)

            cdp.eval_js("localStorage.setItem('cardstock_theme', 'light'); document.documentElement.dataset.theme = 'light';")
            assert not cdp.eval_js("return document.documentElement.scrollWidth > window.innerWidth;")
            _assert_swiss_industrial_css_invariants(cdp, "Journey 10 Bench Assembly Light")
            _assert_or_update_golden("19_bench_assembly_flipped_1440_light.png", cdp.screenshot_png(), update_goldens)

            cdp.set_viewport(1024, 768)
            assert not cdp.eval_js("return document.documentElement.scrollWidth > window.innerWidth;")
            _assert_or_update_golden("20_bench_assembly_flipped_1024_light.png", cdp.screenshot_png(), update_goldens)

            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); document.documentElement.dataset.theme = 'dark';")
            assert not cdp.eval_js("return document.documentElement.scrollWidth > window.innerWidth;")
            _assert_or_update_golden("21_bench_assembly_flipped_1024_dark.png", cdp.screenshot_png(), update_goldens)

            # Verify toggling to Printable Full Blueprint PNG still works cleanly
            cdp.eval_js("document.querySelector('[data-bench-mode=\"sheet\"]').click();")
            assert cdp.eval_js("return !document.getElementById('blueprint-stage-wrap').classList.contains('hidden');")
            print("[PASS] Journey 10: Bench Assembly Choreographer + Face-Down Foam Flip + Z-Rebate/Squint/Mat Queue (1440 & 1024 Dark + Light)")

            # ---------------------------------------------------------------
            # Journey 11: Agentic Message Queue, Send Now Immediate Steer & Live/Persisted Thinking Traces (Dark & Light)
            # ---------------------------------------------------------------
            cdp.set_viewport(1440, 900)
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); location.reload();")
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            mock_state["hold_stage_stream"] = True
            cdp.eval_js("""
                const inp = document.getElementById('chat-input');
                inp.value = 'A winter sleigh flying over snowy pine trees with golden stars and reindeer';
                document.getElementById('chat-send-btn').click();
            """)
            deadline_hold = time.monotonic() + 8.0
            while time.monotonic() < deadline_hold and not mock_state.get("stream_holding"):
                time.sleep(0.03)
            assert mock_state.get("stream_holding"), "Expected SSE stage stream to enter held in-flight state"

            cdp.wait_for(
                "!document.getElementById('chat-tool-activity').classList.contains('hidden') && "
                "document.querySelectorAll('#tool-trace-log .tool-trace-item').length >= 4"
            )
            # Queue two follow-up messages while in-flight
            cdp.eval_js("""
                const inp = document.getElementById('chat-input');
                inp.value = 'Add MERRY CHRISTMAS stencil plaque';
                document.getElementById('chat-send-btn').click();
                inp.value = 'Switch frame to scalloped';
                document.getElementById('chat-send-btn').click();
            """)
            cdp.wait_for("document.querySelectorAll('#chat-queue-list .chat-queue-item').length === 2")
            # Freeze the elapsed timer labels deterministically for golden screenshot capture
            cdp.eval_js("""
                document.getElementById('tool-activity-elapsed').textContent = '1s';
                document.querySelectorAll('#tool-trace-log .tool-trace-time').forEach((el, idx) => {
                  el.textContent = `+0.${idx + 1}s`;
                });
            """)

            j11_live = cdp.eval_js("""
                return {
                  sendBtnText: document.getElementById('chat-send-btn').textContent.trim(),
                  sendBtnDisabled: document.getElementById('chat-send-btn').disabled,
                  sendNowVisible: !document.getElementById('chat-send-now-btn').classList.contains('hidden'),
                  queueTitle: document.getElementById('chat-queue-title').textContent.trim(),
                  queueCount: document.querySelectorAll('#chat-queue-list .chat-queue-item').length,
                  stagePills: Array.from(document.querySelectorAll('#tool-stage-pills .tool-stage-pill')).map(el => el.textContent.trim()),
                  traceText: document.getElementById('tool-trace-log').textContent,
                  livePreviewVisible: !document.getElementById('tool-live-preview-wrap').classList.contains('hidden'),
                  physicsText: document.getElementById('tool-activity-physics').textContent,
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            """)
            assert not j11_live["sendBtnDisabled"] and j11_live["sendBtnText"] == "Queue (3)", f"Expected enabled Queue (3) button, got {j11_live}"
            assert j11_live["sendNowVisible"], f"Expected Send Now button while busy: {j11_live}"
            assert j11_live["queueTitle"] == "Queued (2)" and j11_live["queueCount"] == 2, f"Queue tray mismatch: {j11_live}"
            assert len(j11_live["stagePills"]) >= 5 and any("Director Plan" in s for s in j11_live["stagePills"]), f"Missing stage pills: {j11_live}"
            assert "Hero reindeer silhouette" in j11_live["traceText"] and "crimson glitter" in j11_live["traceText"], f"Missing Director thoughts: {j11_live}"
            assert j11_live["livePreviewVisible"] and "3 foam Z-levels" in j11_live["physicsText"], f"Missing live preview or physics: {j11_live}"
            assert not j11_live["overflow"]
            _assert_swiss_industrial_css_invariants(cdp, "Journey 11 Queue & Trace Dark")
            _assert_or_update_golden("22_queue_and_live_thinking_trace_1440_dark.png", cdp.screenshot_png(), update_goldens)

            # Verify Light Mode Queue & Live Thinking Trace Swiss geometry + golden
            cdp.eval_js("document.getElementById('theme-toggle-btn').click();")
            cdp.wait_for("document.documentElement.dataset.theme === 'light'")
            cdp.eval_js("""
                document.getElementById('tool-activity-elapsed').textContent = '1s';
                document.querySelectorAll('#tool-trace-log .tool-trace-time').forEach((el, idx) => {
                  el.textContent = `+0.${idx + 1}s`;
                });
            """)
            assert not cdp.eval_js("return document.documentElement.scrollWidth > window.innerWidth;")
            _assert_swiss_industrial_css_invariants(cdp, "Journey 11 Queue & Trace Light")
            _assert_or_update_golden("23_queue_and_live_thinking_trace_1440_light.png", cdp.screenshot_png(), update_goldens)

            # Switch back to Dark, remove item #2 from queue, release stream and verify item #1 auto-drains & runs!
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); document.documentElement.dataset.theme = 'dark';")
            cdp.eval_js("document.querySelectorAll('#chat-queue-list .chat-queue-item')[1].querySelector('button[aria-label^=\"Remove\"]').click();")
            assert cdp.eval_js("return document.querySelectorAll('#chat-queue-list .chat-queue-item').length === 1;")
            mock_state["release_held_stream"] = True
            cdp.wait_for(
                "document.getElementById('chat-queue-tray').classList.contains('hidden') && "
                "document.getElementById('chat-tool-activity').classList.contains('hidden') && "
                "Array.from(document.querySelectorAll('.msg-bubble--user')).some(el => el.textContent.includes('Add MERRY CHRISTMAS stencil plaque'))"
            )

            # Test immediate steering ("Send Now") interrupting an in-flight stream
            mock_state["hold_stage_stream"] = True
            cdp.eval_js("""
                const inp = document.getElementById('chat-input');
                inp.value = 'Build another winter lantern scene with snowy pines and glowing windows';
                document.getElementById('chat-send-btn').click();
            """)
            deadline_hold2 = time.monotonic() + 8.0
            while time.monotonic() < deadline_hold2 and not mock_state.get("stream_holding"):
                time.sleep(0.03)
            assert mock_state.get("stream_holding"), "Expected second stream to hold before Send Now steer"
            cdp.eval_js("""
                const inp = document.getElementById('chat-input');
                inp.value = 'What size options work best for a card?';
                document.getElementById('chat-send-now-btn').click();
            """)
            cdp.wait_for(
                "document.getElementById('chat-tool-activity').classList.contains('hidden') && "
                "Array.from(document.querySelectorAll('.thinking-trace-summary')).some(el => el.textContent.includes('Steered Mid-Run')) && "
                "Array.from(document.querySelectorAll('.msg-bubble--user')).some(el => el.textContent.includes('What size options work best for a card?'))"
            )
            j11_done = cdp.eval_js("""
                const traces = Array.from(document.querySelectorAll('.thinking-trace-details'));
                if (traces.length) traces[traces.length - 1].open = true;
                return {
                  traceDisclosures: traces.length,
                  hasSteeredSummary: traces.some(d => d.textContent.includes('Steered Mid-Run')),
                  lastTraceRows: traces.length ? traces[traces.length - 1].querySelectorAll('.thinking-trace-row').length : 0,
                  sendBtnIdleText: document.getElementById('chat-send-btn').textContent.trim(),
                  sendNowHiddenIdle: document.getElementById('chat-send-now-btn').classList.contains('hidden'),
                };
            """)
            assert j11_done["traceDisclosures"] >= 3 and j11_done["hasSteeredSummary"] and j11_done["lastTraceRows"] >= 2, f"Persisted trace check failed: {j11_done}"
            assert j11_done["sendBtnIdleText"] == "Cut Brief \u21B5" and j11_done["sendNowHiddenIdle"], f"Idle composer reset failed: {j11_done}"
            print("[PASS] Journey 11: Agentic Message Queue Auto-Drain, Send Now Immediate Steer & Live/Persisted Thinking Traces (Dark & Light)")

            # ---------------------------------------------------------------
            # Journey 12: All 7 Next-Frontier Maker Suite Capabilities (4 Squads)
            # ---------------------------------------------------------------
            cdp.set_viewport(1440, 900)
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); location.reload();")
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")
            cdp.eval_js("document.getElementById('toggle-projects-btn').click();")
            cdp.wait_for("document.querySelectorAll('#saved-projects-list .project-card').length >= 2")
            cdp.eval_js("document.querySelectorAll('#saved-projects-list .project-card')[0].click();")
            cdp.wait_for("document.getElementById('qa-certified-pill')?.textContent?.includes('PASS') && (document.getElementById('preview-25d-img')?.naturalWidth || 0) > 0")
            cdp.eval_js("""
                document.querySelector('[data-preview-tab="25d"]').click();
                document.querySelector('[data-lt-view="elevation"]').click();
                document.querySelector('[data-lt-illum="daylight"]').click();
                document.querySelector('[data-lt-lens="tsuri_stress"]').click();
            """)
            cdp.wait_for("""
                (() => {
                  const ov = document.getElementById('tsuri-heatmap-overlay');
                  return ov && !ov.classList.contains('hidden') && Boolean(ov.querySelector('.vc-tsuri-hud-pill'));
                })()
            """)
            j12_tsuri = cdp.eval_js("""
                const ov = document.getElementById('tsuri-heatmap-overlay');
                return {
                  lens: document.getElementById('joy-xtra-mat-bezel').dataset.xrayLens,
                  hudText: ov.querySelector('.vc-tsuri-hud-pill')?.textContent || '',
                  pinCount: ov.querySelectorAll('.vc-tsuri-pin').length,
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            """)
            assert j12_tsuri["lens"] == "tsuri_stress" and "0 CONFETTI" in j12_tsuri["hudText"].upper() and not j12_tsuri["overflow"], j12_tsuri
            _assert_swiss_industrial_css_invariants(cdp, "Journey 12 Maker Suite Tsuri Dark")
            _assert_or_update_golden("24_maker_suite_tsuri_1440_dark.png", cdp.screenshot_png(), update_goldens)

            cdp.eval_js("localStorage.setItem('cardstock_theme', 'light'); document.documentElement.dataset.theme = 'light';")
            assert not cdp.eval_js("return document.documentElement.scrollWidth > window.innerWidth;")
            _assert_swiss_industrial_css_invariants(cdp, "Journey 12 Maker Suite Tsuri Light")
            _assert_or_update_golden("25_maker_suite_tsuri_1440_light.png", cdp.screenshot_png(), update_goldens)

            # Verify Squad Gamma (Gentle-Hands & Kitchen-Table Evening Time Budget) in 03 Stash & QA
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); document.documentElement.dataset.theme = 'dark';")
            cdp.eval_js("document.querySelector('[data-preview-tab=\"bom\"]').click();")
            cdp.wait_for("Boolean(document.querySelector('#maker-ergonomics-bom-mount .vc-ergo-card'))")
            j12_ergo = cdp.eval_js("""
                const mount = document.getElementById('maker-ergonomics-bom-mount');
                const btns = Array.from(mount.querySelectorAll('button'));
                const gentleBtn = btns.find(b => b.textContent.toUpperCase().includes('GENTLE HANDS'));
                if (gentleBtn) gentleBtn.click();
                const btn45 = Array.from(document.querySelectorAll('#maker-ergonomics-bom-mount button')).find(b => b.textContent.trim().toUpperCase() === '45 MIN');
                if (btn45) btn45.click();
                return {
                  hasErgoCard: Boolean(document.querySelector('#maker-ergonomics-bom-mount .vc-ergo-card')),
                  hasPendingBar: Boolean(document.querySelector('#maker-ergonomics-bom-mount .vc-maker-inline-apply-bar')),
                  ergoText: document.getElementById('maker-ergonomics-bom-mount').textContent,
                  layersSliderVal: Number(document.getElementById('layers-slider')?.value || 10),
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            """)
            assert (
                j12_ergo["hasErgoCard"]
                and j12_ergo["hasPendingBar"]
                and "ERGONOMIC" in j12_ergo["ergoText"].upper()
                and j12_ergo["layersSliderVal"] <= 8
                and not j12_ergo["overflow"]
            ), j12_ergo
            _assert_swiss_industrial_css_invariants(cdp, "Journey 12 Maker Suite Ergo BOM")

            # Verify Squad Alpha (Stash Shield 20x20mm Coupon & US Letter Trim), Squad Delta (90-deg Jig), & Squad Beta (Heirloom L00 & Inlay) in 05 Mat & Cut
            cdp.eval_js("document.querySelector('[data-preview-tab=\"export\"]').click();")
            cdp.wait_for("""
                Boolean(document.querySelector('#maker-stash-shield-mount .vc-stash-shield-root')) &&
                Boolean(document.querySelector('#maker-tsuri-jig-mount .vc-tsuri-card')) &&
                Boolean(document.querySelector('#maker-heirloom-export-mount .vc-heirloom-bay'))
            """)
            cdp.eval_js("document.querySelector('#maker-stash-shield-mount [data-vc-action=\"run-coupon-preview\"]').click();")
            cdp.wait_for("Boolean(document.querySelector('#maker-stash-shield-mount .vc-coupon-preview-plate svg'))")
            j12_export = cdp.eval_js("""
                const hMount = document.getElementById('maker-heirloom-export-mount');
                const catTile = Array.from(hMount.querySelectorAll('[role=\"radio\"]')).find(el => el.textContent.toUpperCase().includes('CAT'));
                if (catTile) catTile.click();
                const dedInput = hMount.querySelector('input[type=\"text\"]');
                if (dedInput) {
                  dedInput.value = 'FOR MOM · CHRISTMAS 2026';
                  dedInput.dispatchEvent(new Event('input', { bubbles: true }));
                }
                const pocketChk = hMount.querySelector('input[type=\"checkbox\"]');
                if (pocketChk && !pocketChk.checked) {
                  pocketChk.click();
                }
                return {
                  hasTrimSvg: Boolean(document.querySelector('#maker-stash-shield-mount [data-testid=\"stash-trim-diagram\"] svg')),
                  hasCouponPreviewSvg: Boolean(document.querySelector('#maker-stash-shield-mount .vc-coupon-preview-plate svg')),
                  hasJigSchematic: Boolean(document.querySelector('#maker-tsuri-jig-mount .vc-jig-schematic-wrap svg')),
                  tsuriRows: document.querySelectorAll('#maker-tsuri-jig-mount .vc-tsuri-bar-row').length,
                  motifTiles: hMount.querySelectorAll('[role=\"radio\"]').length,
                  hasBackplateSvg: Boolean(hMount.querySelector('svg')),
                  hasPendingBar: Boolean(hMount.querySelector('.vc-maker-inline-apply-bar')),
                  overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            """)
            assert (
                j12_export["hasTrimSvg"]
                and j12_export["hasCouponPreviewSvg"]
                and j12_export["hasJigSchematic"]
                and j12_export["tsuriRows"] == 4
                and j12_export["motifTiles"] == 6
                and j12_export["hasBackplateSvg"]
                and j12_export["hasPendingBar"]
                and not j12_export["overflow"]
            ), f"Journey 12 export failed: {j12_export}"
            _assert_swiss_industrial_css_invariants(cdp, "Journey 12 Maker Suite Export Dark")
            _assert_or_update_golden("26_maker_suite_export_1440_dark.png", cdp.screenshot_png(), update_goldens)

            cdp.set_viewport(1024, 768)
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'light'); document.documentElement.dataset.theme = 'light';")
            assert not cdp.eval_js("return document.documentElement.scrollWidth > window.innerWidth;")
            _assert_swiss_industrial_css_invariants(cdp, "Journey 12 Maker Suite Export 1024 Light")
            _assert_or_update_golden("27_maker_suite_export_1024_light.png", cdp.screenshot_png(), update_goldens)
            print("[PASS] Journey 12: Full 7-Capability Maker Suite (Stash Shield, Heirloom L00 & Inlay, Gentle-Hands & Evening Clock, Tsuri Lens & 90° Jig)")

            # ---------------------------------------------------------------
            # Journey 13: Browser UI Chaos / Monkey Fuzz Stress Journey
            # ---------------------------------------------------------------
            cdp.set_viewport(1440, 900)
            cdp.eval_js("localStorage.setItem('cardstock_theme', 'dark'); location.reload();")
            cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")

            # Phase A: Load built craft & fuzz Optical Rangefinder (0px, 1px, reverse-drag, out-of-bounds, mid-drag abort, >8-pin burst)
            cdp.eval_js("document.getElementById('toggle-projects-btn').click();")
            cdp.wait_for("document.querySelectorAll('#saved-projects-list .project-card').length >= 2")
            cdp.eval_js("document.querySelectorAll('#saved-projects-list .project-card')[0].click();")
            cdp.wait_for("document.getElementById('qa-certified-pill')?.textContent?.includes('PASS') && (document.getElementById('preview-25d-img')?.naturalWidth || 0) > 0")

            fuzz_reticle = cdp.eval_js("""
                const annBtn = document.getElementById('stage-annotate-toggle-btn');
                annBtn.click(); // enable annotating
                const layer = document.getElementById('region-annotator-layer');
                const r = layer.getBoundingClientRect();
                const drag = (ax, ay, bx, by) => {
                  layer.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, clientX: ax, clientY: ay, button: 0 }));
                  window.dispatchEvent(new MouseEvent('mousemove', { bubbles: true, clientX: bx, clientY: by }));
                  window.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, clientX: bx, clientY: by, button: 0 }));
                };
                // 1) 0px degenerate click
                drag(r.left + r.width * 0.5, r.top + r.height * 0.5, r.left + r.width * 0.5, r.top + r.height * 0.5);
                // 2) 1px micro-drag
                drag(r.left + 30, r.top + 30, r.left + 31, r.top + 31);
                // 3) Reverse-drag (bottom-right -> top-left)
                drag(r.left + r.width * 0.85, r.top + r.height * 0.82, r.left + r.width * 0.18, r.top + r.height * 0.22);
                // 4) Out-of-bounds drag (-300 .. +2500)
                drag(r.left - 300, r.top - 250, r.right + 1200, r.bottom + 900);
                const countBeforeAbort = document.querySelectorAll('#region-annotator-layer .region-box-pin').length;
                // 5) Mid-drag mode abort -> mouseup after exiting annotating mode must spawn ZERO phantom pin!
                layer.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, clientX: r.left + 40, clientY: r.top + 40, button: 0 }));
                window.dispatchEvent(new MouseEvent('mousemove', { bubbles: true, clientX: r.left + 150, clientY: r.top + 160 }));
                annBtn.click(); // disable annotating mid-drag!
                window.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, clientX: r.left + 150, clientY: r.top + 160, button: 0 }));
                const countAfterAbort = document.querySelectorAll('#region-annotator-layer .region-box-pin').length;

                // 6) Burst 10 more pins -> must cap cleanly at MAX_REGION_ANNOTATIONS (8)
                annBtn.click();
                for (let k = 0; k < 10; k++) {
                  drag(r.left + 12 + k * 8, r.top + 12 + k * 8, r.left + 80 + k * 8, r.top + 90 + k * 8);
                }
                const cappedCount = document.querySelectorAll('#region-annotator-layer .region-box-pin').length;
                const chipCount = document.querySelectorAll('#composer-region-pins .region-pin-chip').length;
                annBtn.click();
                return { countBeforeAbort, countAfterAbort, cappedCount, chipCount };
            """)
            assert fuzz_reticle["countBeforeAbort"] == 4 and fuzz_reticle["countAfterAbort"] == 4, f"Phantom pin spawned after mid-drag abort: {fuzz_reticle}"
            assert fuzz_reticle["cappedCount"] == 8 and fuzz_reticle["chipCount"] == 8, f"Expected region pin cap at 8, got: {fuzz_reticle}"

            # Clear pins, then test rapid monkey-toggling of illumination, lenses (including tsuri_stress!), units, Z-caliper, Paper Theater, tabs, Bench flip-back & themes
            cdp.eval_js("""
                while (document.querySelector('#composer-region-pins .region-pin-rm')) {
                  document.querySelector('#composer-region-pins .region-pin-rm').click();
                }
                const illums = ['daylight', 'warm_2700k', 'cool_6000k'];
                const lenses = ['normal', 'cut_paths', 'squint', 'tsuri_stress'];
                const tabs = ['25d', '3d', 'bom', 'blueprint', 'export'];
                for (let i = 0; i < 20; i++) {
                  document.querySelector(`[data-lt-illum="${illums[i % 3]}"]`)?.click();
                  document.querySelector(`[data-lt-lens="${lenses[(i + 1) % 4]}"]`)?.click();
                  document.getElementById('lt-units-toggle-btn')?.click();
                  document.querySelector(`[data-lt-view="${i % 2 === 0 ? 'theater' : 'elevation'}"]`)?.click();
                  const z = document.getElementById('theater-z-slider');
                  if (z) {
                    z.value = String((i * 19) % 100);
                    z.dispatchEvent(new Event('input', { bubbles: true }));
                  }
                  document.querySelector(`[data-preview-tab="${tabs[i % tabs.length]}"]`)?.click();
                  if (tabs[i % tabs.length] === 'blueprint') {
                    document.getElementById('bench-next-btn')?.click();
                    document.getElementById('bench-flip-toggle-btn')?.click();
                    document.getElementById('bench-spot-diff-btn')?.click();
                    document.getElementById('bench-prev-btn')?.click();
                  }
                  document.getElementById('theme-toggle-btn')?.click();
                }
                document.querySelector('[data-preview-tab="25d"]')?.click();
                document.querySelector('[data-lt-view="elevation"]')?.click();
                document.querySelector('[data-lt-illum="daylight"]')?.click();
                document.querySelector('[data-lt-lens="normal"]')?.click();
            """)

            # Phase B: Rapid concurrent Queue + Edit/Delete + Cmd+Enter / Send Now aborts + Region-pin steer
            mock_state["hold_stage_stream"] = True
            cdp.eval_js("""
                const inp = document.getElementById('chat-input');
                inp.value = 'Fuzz stream alpha: winter pine cathedral shadow box with warm candles';
                document.getElementById('chat-send-btn').click();
            """)
            deadline_fuzz1 = time.monotonic() + 8.0
            while time.monotonic() < deadline_fuzz1 and not mock_state.get("stream_holding"):
                time.sleep(0.03)
            assert mock_state.get("stream_holding"), "Expected fuzz stream alpha to hold"

            cdp.eval_js("""
                const inp = document.getElementById('chat-input');
                for (let k = 1; k <= 5; k++) {
                  inp.value = `Queued fuzz note #${k}`;
                  document.getElementById('chat-send-btn').click();
                }
                // Click Edit on item #2 (loads back into input & removes from queue), then clear remaining queue
                const items = document.querySelectorAll('#chat-queue-list .chat-queue-item');
                if (items[1]) {
                  const btns = items[1].querySelectorAll('button');
                  btns[1]?.click(); // Edit
                }
                document.getElementById('chat-queue-clear-btn').click();
                // Trigger Cmd+Enter immediate steer while stream is holding!
                inp.value = 'What frame shapes are available?';
                inp.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', metaKey: true, ctrlKey: true, bubbles: true, cancelable: true }));
            """)
            cdp.wait_for(
                "document.getElementById('chat-tool-activity').classList.contains('hidden') && "
                "document.getElementById('chat-queue-tray').classList.contains('hidden') && "
                "Array.from(document.querySelectorAll('.msg-bubble--user')).some(el => el.textContent.includes('What frame shapes are available?'))"
            )

            # Verify zero overflow & Swiss CSS invariants at both 1440x900 and 1024x768 after full chaos stress!
            for vw, vh in ((1440, 900), (1024, 768)):
                cdp.set_viewport(vw, vh)
                post_fuzz = cdp.eval_js("""
                    return {
                      overflow: document.documentElement.scrollWidth > window.innerWidth,
                      busy: !document.getElementById('chat-tool-activity').classList.contains('hidden'),
                      sendLabel: document.getElementById('chat-send-btn').textContent.trim(),
                    };
                """)
                assert not post_fuzz["overflow"] and not post_fuzz["busy"] and post_fuzz["sendLabel"] == "Cut Brief \u21B5", (
                    f"Post-fuzz invariant failed at {vw}x{vh}: {post_fuzz}"
                )
                _assert_swiss_industrial_css_invariants(cdp, f"Journey 13 Post-Chaos {vw}x{vh}")
            print("[PASS] Journey 13: Browser UI Chaos / Monkey Fuzz Stress (Concurrent Queue/Steer Aborts, Reticle Edge Cases, Rapid Instrument/Theme Toggles, 1440 & 1024 Zero-Overflow)")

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

    print(f"UI E2E & GOLDENS SUITE PASS (13/13 journeys) in {time.perf_counter() - t0:.2f}s.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Deterministic UI E2E & Screenshot Golden Regression Suite")
    parser.add_argument("--update-goldens", action="store_true", help="Capture/update baseline golden PNGs under qa/ui_goldens/")
    args = parser.parse_args()
    return run_suite(update_goldens=bool(args.update_goldens))


if __name__ == "__main__":
    raise SystemExit(main())
