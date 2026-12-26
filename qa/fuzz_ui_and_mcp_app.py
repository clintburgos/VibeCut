"""Headless Chrome & Sandboxed MCP-App Adversarial UI Fuzzing & Multi-Viewport Resilience Suite.

Targets:
  1. MCP App `ui://vibecut/studio.html` strict `sandbox="allow-scripts"` `srcdoc` `postMessage` JSON-RPC fuzzing.
  2. DOM XSS & malicious string escaping across chat, queue, traces, titles, swatches, R-01..R-08 pins,
     CRICUT_INSTRUCTIONS / severe banners, 3d_explorer.html, and compiled `<svg>` strata.
  3. 16-layer max-strata `contour_relief` (8x8"), tall narrow (4"x8.5"), and 0-layer/draft-only workbench stress.
  4. Multi-viewport (768x1024, 1024x768, 1280x800, 1440x900, 1920x1080) Dark & Light zero-overflow +
     Escape / Enter / Shift+Enter / Cmd+Ctrl+Enter keyboard, focus & ARIA invariants.

Usage:
    .venv/bin/python3 -u qa/fuzz_ui_and_mcp_app.py --quick
    .venv/bin/python3 -u qa/fuzz_ui_and_mcp_app.py --soak
    .venv/bin/python3 -u qa/fuzz_ui_and_mcp_app.py --soak --iterations 200 --seed 20261226
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
from pathlib import Path
import random
import re
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw
import uvicorn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.maker_suite import build_maker_suite_preview
from engine.stash_test_coupon import compile_test_cut_coupon_svg
from engine.tsuri_heatmap_and_jig import (
    analyze_svg_tsuri_bridge_heatmap,
    compile_corner_registration_jig_svg,
)
from mcp_server.vibecut_mcp import get_studio_app_html
from server import app as prod_app
from vendor.py.interactive_preview import export_interactive_html
from web.build_mcp_app import build_mcp_app_html

CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

VIEWPORTS: Tuple[Tuple[int, int], ...] = (
    (768, 1024),
    (1024, 768),
    (1280, 800),
    (1440, 900),
    (1920, 1080),
)

XSS_PAYLOADS: Tuple[str, ...] = (
    "<img src=x onerror=window.__xss=1>",
    "<svg onload=window.__xss=1>",
    "\"></script><script>window.__xss=1</script>",
    "'\"`><iframe srcdoc=\"<script>parent.__xss=1</script>\"></iframe>",
    "javascript:window.__xss=1",
    "**** `<img src=x onerror=window.__xss=1>` **<svg onload=window.__xss=1>** ````",
    "\" onclick=\"window.__xss=1\" data-x='`$(window.__xss=1)`'",
    "</style><script>window.__xss=1</script><svg><set attributeName=onload to=window.__xss=1/></svg>",
)

MALICIOUS_SVG_DOCUMENTS: Tuple[str, ...] = (
    # 1. Script, foreignObject, inline event attributes, javascript: links & SMIL <set>/<animate>
    (
        '<svg xmlns="http://www.w3.org/2000/svg" onload="window.__xss=1" '
        'viewBox=\'0 0 360 504"><img src=x onerror=window.__xss=1><svg viewBox="0 0 360 504\'>'
        "<script>window.__xss=1</script>"
        '<foreignObject><body xmlns="http://www.w3.org/1999/xhtml">'
        "<img src=\"x\" onerror=\"window.__xss=1\"/></body></foreignObject>"
        '<g id="L00" onclick="window.__xss=1" onmouseover="window.__xss=1">'
        '<a href="javascript:window.__xss=1"><path fill="#1B2A4A" d="M0 0H360V504H0Z"/></a>'
        '<set attributeName="onload" to="window.__xss=1"/>'
        '<animate attributeName="href" values="javascript:window.__xss=1"/>'
        '<path style="background:url(javascript:window.__xss=1)" fill="url(javascript:window.__xss=1)" '
        'd="M20 20H340V484H20Z"/>'
        "</g></svg>"
    ),
    # 2. XHTML-namespaced iframe / img / style inside <g> (bypasses naive querySelectorAll("script,foreignObject"))
    (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 504">'
        '<g id="L00_Xhtml">'
        '<iframe xmlns="http://www.w3.org/1999/xhtml" srcdoc="&lt;script&gt;parent.__xss=1&lt;/script&gt;"/>'
        '<img xmlns="http://www.w3.org/1999/xhtml" src="x" onerror="window.__xss=1"/>'
        '<style xmlns="http://www.w3.org/1999/xhtml">@import "javascript:window.__xss=1";</style>'
        '<path fill="#C8232C" d="M10 10H350V494H10Z"/>'
        "</g></svg>"
    ),
    # 3. Root-only SVG (zero <g> children) with external <use href="data:...">
    (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">'
        '<defs><path id="safe_p" d="M10 10H190V190H10Z"/></defs>'
        '<use href="#safe_p" fill="#1D7344"/>'
        '<use href="data:image/svg+xml,&lt;svg onload=window.__xss=1/&gt;"/>'
        "</svg>"
    ),
    # 4. Malformed XML triggering <parsererror>
    '<svg xmlns="http://www.w3.org/2000/svg"><g><img src=x onerror=window.__xss=1></g></svg>',
)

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
# Minimal Pure-Stdlib RFC 6455 WebSocket CDP Client (Multi-Context Aware)
# ---------------------------------------------------------------------------

class _FuzzCdpClient:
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
        self.child_sessions: Dict[str, Dict[str, Any]] = {}
        self._uninitialized_sessions: List[str] = []
        self.js_exceptions: List[str] = []
        self.console_errors: List[str] = []
        self.http_errors: List[str] = []
        self.allow_expected_http_statuses: set[int] = set()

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
        return json.loads(b"".join(chunks).decode("utf-8"))

    def _record_event(self, ev: Dict[str, Any]) -> None:
        method = ev.get("method")
        params = ev.get("params") or {}
        if method == "Target.attachedToTarget":
            sid = params.get("sessionId")
            tinfo = params.get("targetInfo") or {}
            if isinstance(sid, str) and sid:
                self.child_sessions[sid] = tinfo
                self._uninitialized_sessions.append(sid)
        elif method == "Target.detachedFromTarget":
            sid = params.get("sessionId")
            if isinstance(sid, str):
                self.child_sessions.pop(sid, None)
        elif method == "Runtime.exceptionThrown":
            self.js_exceptions.append(json.dumps(params)[:600])
        elif method == "Runtime.consoleAPICalled":
            if params.get("type") == "error":
                args_repr = [str(a.get("value", a.get("description", ""))) for a in (params.get("args") or [])]
                self.console_errors.append(" ".join(args_repr)[:500])
        elif method == "Log.entryAdded":
            entry = params.get("entry") or {}
            if entry.get("level") == "error":
                txt = str(entry.get("text") or "")
                if any(str(code) in txt for code in self.allow_expected_http_statuses):
                    return
                self.console_errors.append(txt[:500])
        elif method == "Network.responseReceived":
            resp = params.get("response") or {}
            status = int(resp.get("status", 200))
            if status >= 400 and status not in self.allow_expected_http_statuses:
                self.http_errors.append(f"HTTP {status} for {resp.get('url')}")
        else:
            self.events.append(ev)

    def _init_new_child_sessions(self) -> None:
        while self._uninitialized_sessions:
            sid = self._uninitialized_sessions.pop(0)
            if sid not in self.child_sessions:
                continue
            try:
                self.call("Runtime.enable", {}, session_id=sid)
                self.call("Log.enable", {}, session_id=sid)
            except RuntimeError:
                self.child_sessions.pop(sid, None)

    def call(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        cid = self._next_id
        self._next_id += 1
        payload: Dict[str, Any] = {"id": cid, "method": method, "params": params or {}}
        if session_id is not None:
            payload["sessionId"] = session_id
        self._send_frame(json.dumps(payload).encode("utf-8"))
        while True:
            ev = self._recv_message()
            if ev is None:
                raise RuntimeError("CDP connection closed while waiting for response")
            if ev.get("id") == cid:
                if "error" in ev:
                    raise RuntimeError(f"CDP {method} failed: {ev['error']}")
                return ev.get("result") or {}
            self._record_event(ev)

    def drain_events(self, wait_s: float = 0.03) -> None:
        old = self._sock.gettimeout()
        self._sock.settimeout(wait_s)
        try:
            while True:
                ev = self._recv_message()
                if ev is None:
                    break
                self._record_event(ev)
        except (socket.timeout, TimeoutError):
            pass
        finally:
            self._sock.settimeout(old)
        if self._uninitialized_sessions:
            self._init_new_child_sessions()

    def eval_js(self, expr: str, session_id: Optional[str] = None) -> Any:
        params: Dict[str, Any] = {
            "expression": f"(async () => {{ {expr} }})()",
            "awaitPromise": True,
            "returnByValue": True,
        }
        res = self.call("Runtime.evaluate", params, session_id=session_id)
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return (res.get("result") or {}).get("value")

    def wait_for(self, predicate_js: str, timeout_s: float = 10.0, session_id: Optional[str] = None) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self.drain_events(0.01)
            try:
                if self.eval_js(f"return Boolean({predicate_js});", session_id=session_id):
                    return
            except RuntimeError:
                pass
            time.sleep(0.03)
        raise TimeoutError(f"Timed out waiting for condition: {predicate_js}")

    def find_sandboxed_iframe_session_id(self, timeout_s: float = 8.0) -> str:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self.drain_events(0.04)
            for sid in list(self.child_sessions.keys()):
                try:
                    has_shell = self.eval_js(
                        "return Boolean(document.getElementById('atelier-main'));",
                        session_id=sid,
                    )
                    if has_shell:
                        return sid
                except RuntimeError:
                    continue
            time.sleep(0.04)
        raise TimeoutError(f"Could not locate sandboxed MCP srcdoc OOPiF session; sessions={self.child_sessions}")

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

    def assert_clean_runtime(self, label: str, session_id: Optional[str] = None) -> None:
        self.drain_events(0.02)
        assert not self.js_exceptions, f"[{label}] Uncaught JS exception(s): {self.js_exceptions[:3]}"
        assert not self.console_errors, f"[{label}] Browser console error(s): {self.console_errors[:3]}"
        assert not self.http_errors, f"[{label}] Unexpected HTTP error(s): {self.http_errors[:3]}"
        xss_top = self.eval_js("return typeof window.__xss;", session_id=None)
        assert xss_top == "undefined", f"[{label}] DOM XSS detected on top window (__xss={xss_top})!"
        for sid in list(self.child_sessions.keys()):
            try:
                xss_child = self.eval_js("return typeof window.__xss;", session_id=sid)
            except RuntimeError:
                continue
            assert xss_child == "undefined", f"[{label}] DOM XSS detected in child iframe {sid} (__xss={xss_child})!"
        if session_id is not None and session_id in self.child_sessions:
            xss_sub = self.eval_js("return typeof window.__xss;", session_id=session_id)
            assert xss_sub == "undefined", f"[{label}] DOM XSS detected in MCP iframe (__xss={xss_sub})!"


# ---------------------------------------------------------------------------
# Synthetic Projects & Fuzz Fixture Server (Ephemeral 127.0.0.1:0 Only)
# ---------------------------------------------------------------------------

def _make_png_bytes(w: int, h: int, bg: Tuple[int, int, int], fg: Tuple[int, int, int]) -> bytes:
    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    d.rectangle([12, 12, w - 12, h - 12], outline=fg, width=6)
    d.ellipse([w // 4, h // 4, (w * 3) // 4, (h * 3) // 4], fill=fg)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _build_16_layer_svg(vb_w: int = 576, vb_h: int = 576) -> str:
    palette_16 = [
        "#0B132B", "#1C2541", "#23395B", "#1B432C",
        "#1D7344", "#2D8A56", "#52B788", "#7CC3C8",
        "#86BEE0", "#D4962A", "#E09F3E", "#C8232C",
        "#9E2A2B", "#6E1E29", "#EFE5CF", "#F6F1E3",
    ]
    groups = []
    for idx, hx in enumerate(palette_16):
        inset = 10 + idx * 14
        x1 = max(inset + 20, vb_w - inset)
        y1 = max(inset + 20, vb_h - inset)
        path_d = (
            f"M 0 0 H {vb_w} V {vb_h} H 0 Z "
            f"M {inset} {inset} V {y1} H {x1} V {inset} Z"
        )
        groups.append(
            f'<g id="L{idx:02d}_Contour"><path fill="{hx}" fill-rule="evenodd" d="{path_d}"/></g>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="203.20mm" height="203.20mm" '
        f'viewBox="0 0 {vb_w} {vb_h}">{"".join(groups)}</svg>'
    )


def _build_16_layer_project() -> Dict[str, Any]:
    palette_16 = [
        ("#0B132B", "Abyssal Navy", "matte", "BASE_SHEET"),
        ("#1C2541", "Midnight Indigo", "shimmer", "FOAM_TAPE"),
        ("#23395B", "Fjord Slate", "matte", "FLAT_GLUE"),
        ("#1B432C", "Deep Fir", "matte", "FOAM_TAPE"),
        ("#1D7344", "Alpine Pine", "glitter", "FLAT_GLUE"),
        ("#2D8A56", "Emerald Spruce", "matte", "FOAM_TAPE"),
        ("#52B788", "Lichen Mint", "shimmer", "FLAT_GLUE"),
        ("#7CC3C8", "Aurora Teal", "vellum", "FOAM_TAPE"),
        ("#86BEE0", "Glacier Ice", "shimmer", "FLAT_GLUE"),
        ("#D4962A", "Gilded Amber", "metallic_foil", "FOAM_TAPE"),
        ("#E09F3E", "Honey Ochre", "glitter", "FLAT_GLUE"),
        ("#C8232C", "Signal Crimson", "glitter", "FOAM_TAPE"),
        ("#9E2A2B", "Garnet Velvet", "matte", "FLAT_GLUE"),
        ("#6E1E29", "Mulled Wine", "shimmer", "FOAM_TAPE"),
        ("#EFE5CF", "Antique Vellum", "metallic_foil", "FLAT_GLUE"),
        ("#F6F1E3", "Archival Ivory", "matte", "FOAM_TAPE"),
    ]
    swatches = [
        {
            "layer_idx": idx,
            "swatch_hex": hx,
            "swatch_name": name,
            "finish": fin,
            "bonding": bond,
            "role": f"contour_band_{idx:02d}",
            "piece_count": 1,
        }
        for idx, (hx, name, fin, bond) in enumerate(palette_16)
    ]
    return {
        "project_id": "proj_max16_contour",
        "version": 1,
        "stage": "built",
        "spec": {
            "prompt": "8x8 16-layer contour-relief aurora mountain cathedral shadow box",
            "mode": "shadowbox_framed",
            "style_profile": "contour_relief",
            "zone_foam_mm": 0.8,
            "w_mm": 203.2,
            "h_mm": 203.2,
            "frame_shape": "arch",
            "filigree_style": "botanical",
            "pack_theme": "Custom_72_Swatch",
            "max_layers": 16,
            "custom_text": "AURORA RIDGE",
            "font_style": "classic_serif",
            "lettering_mode": "stencil_cutout",
            "converter_id": "semantic_adaptation",
            "adaptation_latitude": "balanced",
            "allow_multipiece_applique": False,
            "enable_pen_accents": False,
            "palette_locked": True,
            "custom_palette": [p[0] for p in palette_16],
            "palette_finishes": {p[0]: p[2] for p in palette_16},
        },
        "layers": 16,
        "mats": 16,
        "pen_layers": 0,
        "svg_kb": 184.2,
        "est_cut_min": 24.5,
        "est_cost_usd": 9.8,
        "qa_score": "10/10",
        "qa_overall": "PASS",
        "qa_checks": {
            "1_dimensions_joy_xtra": True,
            "2_peel_integrity": True,
            "3_foam_spacing": True,
            "4_blade_budget": True,
            "5_mat_grouping": True,
            "6_foam_zero_defect": True,
            "7_scale_wasm": True,
            "8_figure_ground_contrast": True,
            "11_hero_object_guarantee": True,
            "12_typography_punctuation_integrity": True,
        },
        "wasm_pass": True,
        "compiled_w_mm": 203.2,
        "compiled_h_mm": 203.2,
        "ready_to_cut": True,
        "severe_defects": [],
        "severe_defect_count": 0,
        "hero_objects": ["Aurora ridge", "Cathedral pines", '"AURORA RIDGE" Stencil Plaque'],
        "swatches": swatches,
        "files": {
            "source_img": "/api/projects/proj_max16_contour/files/source.png",
            "adapted_img": "/api/projects/proj_max16_contour/files/adapted.png",
            "preview_25d": "/api/projects/proj_max16_contour/files/preview_25d.png",
            "blueprint_png": "/api/projects/proj_max16_contour/files/assembly_blueprint.png",
            "explorer_html": "/api/projects/proj_max16_contour/files/3d_explorer.html",
            "cricut_svg": "/api/projects/proj_max16_contour/files/cricut_joy_xtra.svg",
            "bundle_zip": "/api/projects/proj_max16_contour/files/bundle.zip",
            "test_cut_coupon": "/api/projects/proj_max16_contour/files/test_cut_coupon.svg",
            "registration_jig": "/api/projects/proj_max16_contour/files/registration_jig.svg",
            "tsuri_heatmap": "/api/projects/proj_max16_contour/files/tsuri_heatmap.json",
        },
    }


def _build_tall_narrow_project() -> Dict[str, Any]:
    # 4" x 8.5" = 101.6 x 215.9 mm (aspect ratio 0.4706)
    base_16 = _build_16_layer_project()
    swatches_12 = base_16["swatches"][:12]
    return {
        **base_16,
        "project_id": "proj_tall_4x85",
        "spec": {
            **base_16["spec"],
            "prompt": "Tall narrow 4x8.5 inch gothic stained-glass spire bookmark lightbox",
            "mode": "led_lightbox",
            "w_mm": 101.6,
            "h_mm": 215.9,
            "max_layers": 12,
            "custom_text": "WINTER SPIRE",
        },
        "layers": 12,
        "mats": 12,
        "compiled_w_mm": 101.6,
        "compiled_h_mm": 215.9,
        "swatches": swatches_12,
        "files": {
            k: v.replace("proj_max16_contour", "proj_tall_4x85")
            for k, v in base_16["files"].items()
        },
    }


def _build_zero_layer_draft_project() -> Dict[str, Any]:
    return {
        "project_id": "proj_draft_zero0",
        "version": 1,
        "stage": "none",
        "spec": {
            "prompt": "Minimalist zero-layer uncompiled draft bookmark",
            "mode": "shadowbox_framed",
            "w_mm": 127.0,
            "h_mm": 177.8,
            "frame_shape": "oval",
            "filigree_style": "none",
            "pack_theme": "Custom_72_Swatch",
            "max_layers": 8,
            "custom_text": None,
        },
        "layers": 0,
        "mats": 0,
        "pen_layers": 0,
        "qa_score": "pending",
        "qa_overall": "DRAFT",
        "qa_checks": {},
        "wasm_pass": False,
        "ready_to_cut": False,
        "severe_defects": [],
        "severe_defect_count": 0,
        "hero_objects": [],
        "swatches": [],
        "files": {},
    }


def _build_xss_adversarial_project(payload: str, explorer_html: str) -> Dict[str, Any]:
    return {
        "project_id": "proj_xss_adversary",
        "version": 1,
        "stage": "built",
        "spec": {
            "prompt": f"Adversarial craft {payload}",
            "mode": "shadowbox_framed",
            "w_mm": 127.0,
            "h_mm": 177.8,
            "frame_shape": "arch",
            "filigree_style": "none",
            "pack_theme": "Custom_72_Swatch",
            "max_layers": 6,
            "custom_text": payload[:38],
            "custom_palette": [payload, "#1B432C", "#C8232C", "#F6F1E3"],
            "palette_locked": True,
            "palette_finishes": {"#1B432C": "glitter", "#C8232C": payload},
        },
        "layers": 4,
        "mats": 4,
        "pen_layers": 0,
        "svg_kb": 18.0,
        "est_cut_min": 5.5,
        "est_cost_usd": 2.4,
        "qa_score": "7/10",
        "qa_overall": "FAIL",
        "qa_checks": {f"1_{payload}": False, "2_peel_integrity": True},
        "wasm_pass": True,
        "compiled_w_mm": 127.0,
        "compiled_h_mm": 177.8,
        "ready_to_cut": False,
        "hero_objects": [payload, f"Hero {payload}"],
        "region_annotations": [
            {"bbox_1000": [150, 200, 450, 750], "label": payload, "comment": payload, "target_artifact": "preview_25d"}
        ],
        "severe_defects": [
            {
                "code": f"SEVERE_{payload}",
                "category": "typography",
                "target": payload,
                "message": f"CRICUT_INSTRUCTIONS blocker: {payload}",
                "severity": "SEVERE",
            }
        ],
        "severe_defect_count": 1,
        "swatches": [
            {"layer_idx": 0, "swatch_name": payload, "swatch_hex": payload, "finish": payload, "role": payload, "bonding": "BASE_SHEET"},
            {"layer_idx": 1, "swatch_name": f"Pine {payload}", "swatch_hex": "#1B432C", "finish": "glitter", "role": f"role_{payload}", "bonding": "FOAM_TAPE"},
            {"layer_idx": 2, "swatch_name": f"Crimson {payload}", "swatch_hex": "#C8232C", "finish": "shimmer", "role": payload, "bonding": "FLAT_GLUE"},
            {"layer_idx": 3, "swatch_name": f"Ivory {payload}", "swatch_hex": "#F6F1E3", "finish": "metallic_foil", "role": payload, "bonding": "FOAM_TAPE"},
        ],
        "_explorer_html": explorer_html,
        "files": {
            "source_img": "/api/projects/proj_xss_adversary/files/source.png",
            "adapted_img": "/api/projects/proj_xss_adversary/files/adapted.png",
            "preview_25d": "/api/projects/proj_xss_adversary/files/preview_25d.png",
            "blueprint_png": "/api/projects/proj_xss_adversary/files/assembly_blueprint.png",
            "explorer_html": "/api/projects/proj_xss_adversary/files/3d_explorer.html",
            "cricut_svg": "/api/projects/proj_xss_adversary/files/cricut_joy_xtra.svg",
            "bundle_zip": "javascript:window.__xss=1",
            "test_cut_coupon": "/api/projects/proj_xss_adversary/files/test_cut_coupon.svg",
            "registration_jig": "javascript:window.__xss=1",
            "tsuri_heatmap": "/api/projects/proj_xss_adversary/files/tsuri_heatmap.json",
        },
    }


MCP_HOST_HARNESS_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>VibeCut MCP App Sandbox Host Harness</title>
  <style>
    html, body { margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: #0b0d10; }
    #mcp-app-frame { display: block; width: 100%; height: 100%; border: 0; }
  </style>
</head>
<body>
  <iframe id="mcp-app-frame" sandbox="allow-scripts"></iframe>
  <script>
    window.__hostState = {
      rxMessages: [],
      holdToolsCall: false,
      heldRequests: [],
      failNextInitialize: false,
      failNextUiMessage: false,
      failNextToolCallCode: null,
      autoRespond: true,
      projects: [],
      activeBundle: null,
      pngDataUri: "",
      svgText: "",
      couponSvgText: "",
      jigSvgText: "",
      defaultMakerSuite: null,
      explorerHtml: "<!doctype html><html><body><h3>3D Stack</h3></body></html>",
    };

    const frame = document.getElementById("mcp-app-frame");
    window.__sendToApp = (payload) => {
      if (frame && frame.contentWindow) {
        frame.contentWindow.postMessage(payload, "*");
      }
    };

    window.__releaseHeldMcpRequests = (reverseOrder = false) => {
      const list = window.__hostState.heldRequests.splice(0);
      if (reverseOrder) list.reverse();
      for (const fn of list) fn();
      return list.length;
    };

    window.addEventListener("message", (ev) => {
      const msg = ev.data;
      window.__hostState.rxMessages.push(msg);
      if (!window.__hostState.autoRespond) return;
      if (!msg || typeof msg !== "object" || msg.jsonrpc !== "2.0" || msg.id == null) return;

      if (msg.method === "ui/initialize") {
        if (window.__hostState.failNextInitialize) {
          window.__hostState.failNextInitialize = false;
          window.__sendToApp({
            jsonrpc: "2.0",
            id: msg.id,
            error: { code: -32603, message: "Simulated host init failure (-32603)" },
          });
          return;
        }
        window.__sendToApp({
          jsonrpc: "2.0",
          id: msg.id,
          result: {
            protocolVersion: "2026-01-26",
            hostCapabilities: { message: {}, updateModelContext: {} },
            hostContext: {
              theme: "dark",
              styles: { variables: { "--host-surface-custom": "#141820" } },
            },
          },
        });
        return;
      }

      if (msg.method === "ui/message") {
        if (window.__hostState.failNextUiMessage) {
          window.__hostState.failNextUiMessage = false;
          window.__sendToApp({
            jsonrpc: "2.0",
            id: msg.id,
            error: { code: -32601, message: "Host agent busy (-32601)" },
          });
          return;
        }
        window.__sendToApp({ jsonrpc: "2.0", id: msg.id, result: { accepted: true } });
        return;
      }

      if (msg.method === "ui/update-model-context") {
        window.__sendToApp({ jsonrpc: "2.0", id: msg.id, result: {} });
        return;
      }

      if (msg.method === "tools/call") {
        if (window.__hostState.failNextToolCallCode != null) {
          const code = window.__hostState.failNextToolCallCode;
          window.__hostState.failNextToolCallCode = null;
          window.__sendToApp({
            jsonrpc: "2.0",
            id: msg.id,
            error: { code, message: `Simulated RPC failure (${code})` },
          });
          return;
        }
        const tname = (msg.params && msg.params.name) || "";
        const targs = (msg.params && msg.params.arguments) || {};
        const respond = () => {
          let sc = {};
          if (tname === "vibecut_app_get_state") {
            const act = targs.action;
            if (act === "health") {
              sc = { status: "ok", has_gemini_key: false, converters: [{ id: "semantic_adaptation", description: "Semantic" }] };
            } else if (act === "samples") {
              sc = { samples: [] };
            } else if (act === "projects") {
              sc = { projects: window.__hostState.projects };
            } else if (act === "swatches") {
              sc = { swatches: [{ name: "Midnight Navy", hex: "#1B2A4A" }, { name: "Signal Crimson", hex: "#C8232C" }, { name: "Forest Pine", hex: "#1B432C" }, { name: "Archival Ivory", hex: "#F6F1E3" }] };
            } else if (act === "project") {
              const found = window.__hostState.projects.find((p) => p && p.project_id === targs.project_id) || window.__hostState.activeBundle;
              sc = found || {};
            } else if (act === "readiness") {
              sc = {
                project_id: targs.project_id || "proj_mcp",
                stage: "built",
                ready_to_cut: true,
                severe_defects: [],
                severe_defect_count: 0,
                qa_score: "10/10",
                qa_overall: "PASS",
                wasm_pass: true,
                layers: 8,
                mats: 4,
                pen_layers: 0,
                cut_only: True_val(),
                est_cut_min: 9.2,
                virtual_cricut_vm: { passed: true, trust_score: 99.0, error_count: 0, warning_count: 0, cut_order_ok: true, confetti_count: 0, est_cut_min: 9.2, top_findings: [] },
              };
            } else if (act === "maker_suite") {
              sc = {
                project_id: targs.project_id || "proj_mcp",
                maker_suite: window.__hostState.defaultMakerSuite || {},
                files: (window.__hostState.activeBundle && window.__hostState.activeBundle.files) || {},
              };
            }
          } else if (tname === "vibecut_app_read_artifact") {
            if (targs.mode === "data_uri") {
              sc = { data_uri: window.__hostState.pngDataUri };
            } else if (targs.filename === "cricut_joy_xtra.svg") {
              sc = { text: window.__hostState.svgText };
            } else if (targs.filename === "test_cut_coupon.svg") {
              sc = { text: window.__hostState.couponSvgText || window.__hostState.svgText };
            } else if (targs.filename === "registration_jig.svg") {
              sc = { text: window.__hostState.jigSvgText || window.__hostState.svgText };
            } else if (targs.filename === "tsuri_heatmap.json") {
              sc = (window.__hostState.defaultMakerSuite && window.__hostState.defaultMakerSuite.tsuri_heatmap) || {};
            } else {
              sc = { text: window.__hostState.explorerHtml };
            }
          } else if (tname === "vibecut_app_save_ui_prefs") {
            sc = { ...targs };
          } else if (tname === "vibecut_app_studio_action") {
            const act = targs.action;
            const pl = targs.payload || {};
            if (act === "chat_turn") {
              const msgTxt = String(pl.message || "");
              sc = {
                assistant_message: `Processed MCP turn: ${msgTxt.slice(0, 80)}`,
                draft_spec: pl.draft_spec || {},
                revealed_controls: ["size", "frame_shape", "palette"],
                quick_replies: [{ label: "8x8 Contour", message: "Switch to 8x8" }],
                tool_call: {
                  tool: msgTxt.toLowerCase().includes("build") ? "build_and_validate_shadowbox" : "none",
                  auto_run: msgTxt.toLowerCase().includes("build"),
                  args: {},
                },
              };
            } else if (act === "maker_suite_preview") {
              sc = {
                spec: pl.spec || {},
                maker_suite: {
                  ...(window.__hostState.defaultMakerSuite || {}),
                  test_coupon: {
                    ...((window.__hostState.defaultMakerSuite && window.__hostState.defaultMakerSuite.test_coupon) || {}),
                    svg_text: window.__hostState.couponSvgText || window.__hostState.svgText,
                  },
                  registration_jig: {
                    ...((window.__hostState.defaultMakerSuite && window.__hostState.defaultMakerSuite.registration_jig) || {}),
                    svg_text: window.__hostState.jigSvgText || window.__hostState.svgText,
                  },
                },
              };
            } else if (act === "stage") {
              const b = window.__hostState.activeBundle;
              sc = { stage: "built", project_id: b ? b.project_id : "proj_mcp", project: b, assistant_summary: "Compiled 1:1 MCP bundle." };
            } else if (act === "save_annotations") {
              sc = { project_id: targs.project_id, region_annotations: pl.region_annotations || [], region_callout_url: "/api/projects/proj_max16_contour/files/region_callout.png" };
            }
          } else if (tname === "vibecut_recolor_or_resume") {
            sc = { qa_score: "10/10", bundle: window.__hostState.activeBundle };
          } else if (tname === "vibecut_export_or_send_cricut") {
            sc = { bridge_ready: false, design_space_running: false, active_machine: null };
          }
          window.__sendToApp({ jsonrpc: "2.0", id: msg.id, result: { structuredContent: sc } });
        };

        if (window.__hostState.holdToolsCall && tname === "vibecut_app_studio_action") {
          window.__hostState.heldRequests.push(respond);
          return;
        }
        respond();
      }
    });
    function True_val() { return true; }
  </script>
</body>
</html>
"""


def _create_fuzz_app(temp_dir: Path) -> Tuple[FastAPI, Dict[str, Any]]:
    app = FastAPI()

    png_square = _make_png_bytes(520, 520, (18, 32, 54), (212, 150, 42))
    png_tall = _make_png_bytes(320, 680, (14, 24, 38), (124, 195, 200))
    png_card = _make_png_bytes(480, 640, (27, 42, 74), (200, 35, 44))
    png_data_uri = "data:image/png;base64," + base64.b64encode(png_square).decode("ascii")

    svg_16 = _build_16_layer_svg(576, 576)
    svg_tall = _build_16_layer_svg(288, 612)
    heatmap_16 = analyze_svg_tsuri_bridge_heatmap(svg_16, target_min_neck_mm=1.0)
    coupon_svg_16, coupon_meta_16 = compile_test_cut_coupon_svg(min_neck_mm=1.35, paper_finish="glitter", swatch_hex="#C8232C")
    jig_svg_16, jig_meta_16 = compile_corner_registration_jig_svg(203.2, 203.2, layer_count=16)

    # Generate a real 3d_explorer.html through export_interactive_html with adversarial XSS swatch names & item_id!
    xss_svg_file = temp_dir / "xss_src.svg"
    xss_svg_file.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 504">'
        '<g id="L00"><path d="M0 0H360V504H0Z" fill="#1B2A4A"/></g>'
        '<g id="L01"><path d="M20 20H340V484H20Z" fill="#C8232C"/></g>'
        "</svg>",
        encoding="utf-8",
    )
    xss_html_file = temp_dir / "xss_3d_explorer.html"
    export_interactive_html(
        item_id='proj_xss</title></head><body><script>parent.__xss=1;window.__xss=1;</script>',
        svg_path=str(xss_svg_file),
        swatches=[
            {"swatch_name": '<img src=x onerror="window.__xss=1;parent.__xss=1">', "swatch_hex": '"><img src=x onerror=window.__xss=1>'},
            {"swatch_name": '</script><script>window.__xss=1;parent.__xss=1;</script>', "swatch_hex": "#C8232C"},
        ],
        bondings=["BASE_SHEET", "FOAM_TAPE"],
        placements=[{"mount_type": "BASE_SHEET"}, {"mount_type": 'FOAM"><img src=x onerror=window.__xss=1>'}],
        mfg_info={"est_cut_min": 5.0, "mat_swaps": 2},
        out_html=str(xss_html_file),
    )
    xss_explorer_html = xss_html_file.read_text(encoding="utf-8")

    proj_16 = _build_16_layer_project()
    proj_tall = _build_tall_narrow_project()
    proj_zero = _build_zero_layer_draft_project()
    proj_xss = _build_xss_adversarial_project(XSS_PAYLOADS[0], xss_explorer_html)

    projects_db: Dict[str, Dict[str, Any]] = {
        proj_16["project_id"]: proj_16,
        proj_tall["project_id"]: proj_tall,
        proj_zero["project_id"]: proj_zero,
        proj_xss["project_id"]: proj_xss,
    }

    state_box: Dict[str, Any] = {
        "projects_db": projects_db,
        "svg_override": {},
        "coupon_svg_override": {},
        "hold_stage_stream": False,
        "stream_holding": False,
        "release_held_stream": False,
        "xss_trace_mode": False,
        "png_data_uri": png_data_uri,
        "svg_16": svg_16,
        "coupon_svg_16": coupon_svg_16,
        "jig_svg_16": jig_svg_16,
        "default_maker_suite_16": {
            "trim_guide": {
                "preset_id": "8x8",
                "card_w_mm": 203.2,
                "card_h_mm": 203.2,
                "placed_w_mm": 203.2,
                "placed_h_mm": 203.2,
                "layers": 16,
                "requires_guillotine_trim": True,
                "guillotine_trim_mm": 6.35,
                "coupon_fits_in_scrap": True,
            },
            "test_coupon": coupon_meta_16,
            "registration_jig": jig_meta_16,
            "tsuri_heatmap": heatmap_16,
        },
        "xss_explorer_html": xss_explorer_html,
    }

    @app.get("/favicon.ico")
    async def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/mcp_host.html")
    async def mcp_host_page() -> HTMLResponse:
        return HTMLResponse(content=MCP_HOST_HARNESS_HTML)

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

    @app.get("/api/cricut/cut-state")
    async def cricut_cut_state() -> Dict[str, Any]:
        return {"phase": "Idle", "controls": {"go": False, "unload": False, "next_mat": False, "finish": False}}

    @app.get("/api/projects")
    async def list_projects() -> Dict[str, Any]:
        return {"projects": [{k: v for k, v in p.items() if not k.startswith("_")} for p in projects_db.values()]}

    @app.get("/api/projects/{pid}")
    async def get_project(pid: str) -> Any:
        p = projects_db.get(pid)
        if not p:
            return JSONResponse(status_code=404, content={"detail": "Not found"})
        return {k: v for k, v in p.items() if not k.startswith("_")}

    @app.get("/api/projects/{pid}/readiness")
    async def readiness(pid: str) -> Any:
        p = projects_db.get(pid)
        if not p:
            return JSONResponse(status_code=404, content={"detail": "Not found"})
        sev = p.get("severe_defects") or []
        return {
            "project_id": pid,
            "stage": p.get("stage", "built"),
            "ready_to_cut": bool(p.get("ready_to_cut", False)),
            "severe_defects": sev,
            "severe_defect_count": len(sev),
            "qa_score": p.get("qa_score", "10/10"),
            "qa_overall": p.get("qa_overall", "PASS"),
            "wasm_pass": bool(p.get("wasm_pass", True)),
            "layers": p.get("layers", 0),
            "mats": p.get("mats", 0),
            "pen_layers": p.get("pen_layers", 0),
            "cut_only": True,
            "est_cut_min": p.get("est_cut_min", 0),
            "virtual_cricut_vm": {
                "passed": len(sev) == 0,
                "trust_score": 98.5 if not sev else 41.0,
                "error_count": len(sev),
                "warning_count": 0,
                "cut_order_ok": True,
                "confetti_count": 0,
                "est_cut_min": p.get("est_cut_min", 0),
                "top_findings": (
                    [{"severity": "ERROR", "layer_id": "L01", "message": sev[0]["message"]}] if sev else []
                ),
            },
        }

    @app.post("/api/projects/{pid}/annotations")
    async def save_annotations(pid: str, request: Request) -> Any:
        body = await request.json()
        pins = prod_app.normalize_region_annotations(body.get("region_annotations"))
        p = projects_db.get(pid)
        if not p:
            return JSONResponse(status_code=404, content={"detail": "Not found"})
        p = {**p, "region_annotations": pins}
        projects_db[pid] = p
        return {"project_id": pid, "region_annotations": pins, "project": {k: v for k, v in p.items() if not k.startswith("_")}}

    @app.post("/api/projects/{pid}/recolor-layers/stream")
    async def recolor_stream(pid: str, request: Request) -> StreamingResponse:
        body = await request.json()
        p = projects_db.get(pid) or proj_16
        ov = body.get("layer_color_overrides") or {}
        next_sw = []
        for sw in p.get("swatches") or []:
            k = str(sw.get("layer_idx"))
            if k in ov and ov[k]:
                hx = str(ov[k]).upper()
                next_sw.append({**sw, "swatch_hex": hx})
            else:
                next_sw.append(sw)
        p = {**p, "version": int(p.get("version", 1)) + 1, "swatches": next_sw}
        projects_db[pid] = p
        clean = {k: v for k, v in p.items() if not k.startswith("_")}
        return StreamingResponse(iter([f"data: {json.dumps({'type': 'complete', 'bundle': clean})}\n\n"]), media_type="text/event-stream")

    @app.post("/api/projects/{pid}/resume/stream")
    async def resume_stream(pid: str, request: Request) -> StreamingResponse:
        body = await request.json()
        p = projects_db.get(pid) or proj_16
        upd = body.get("spec_updates") or {}
        p = {**p, "version": int(p.get("version", 1)) + 1, "spec": {**p["spec"], **upd}}
        projects_db[pid] = p
        clean = {k: v for k, v in p.items() if not k.startswith("_")}
        return StreamingResponse(iter([f"data: {json.dumps({'type': 'complete', 'bundle': clean})}\n\n"]), media_type="text/event-stream")

    @app.post("/api/chat/turn")
    async def chat_turn(request: Request) -> Dict[str, Any]:
        body = await request.json()
        raw_msg = str(body.get("message") or "")
        if state_box.get("xss_trace_mode"):
            return {
                "assistant_message": (
                    f"Echoing adversarial markdown:\n"
                    f"- {raw_msg}\n"
                    f"- **{XSS_PAYLOADS[0]}** and `{XSS_PAYLOADS[2]}`\n"
                    f"- **** ```` **bold** `code`"
                ),
                "draft_spec": body.get("draft_spec") or {},
                "hero_objects": [XSS_PAYLOADS[0], XSS_PAYLOADS[1]],
                "revealed_controls": ["size", "frame_shape", "palette"],
                "quick_replies": [
                    {"label": XSS_PAYLOADS[0], "message": XSS_PAYLOADS[1]},
                ],
                "tool_call": {
                    "tool": "build_and_validate_shadowbox" if "TRIGGER_XSS_TRACE_BUILD" in raw_msg else "none",
                    "auto_run": "TRIGGER_XSS_TRACE_BUILD" in raw_msg,
                    "args": {},
                },
            }
        pid = body.get("project_id")
        manifest = projects_db.get(pid) if pid else None
        stage_ctx = "built" if manifest and manifest.get("stage") == "built" else ("source" if manifest else "none")
        return prod_app._offline_chat_router(
            raw_msg,
            stage_ctx,
            body.get("draft_spec"),
            manifest,
            body.get("sample_id"),
            dirty_controls=body.get("dirty_controls"),
            revealed_controls=body.get("revealed_controls"),
            region_annotations=body.get("region_annotations"),
        )

    @app.post("/api/projects/stage/stream")
    async def stage_stream(request: Request) -> StreamingResponse:
        body = await request.json()
        target_proj = {k: v for k, v in (proj_xss if state_box.get("xss_trace_mode") else proj_16).items() if not k.startswith("_")}
        if state_box.get("xss_trace_mode"):
            target_proj = {
                **target_proj,
                "orchestration_trace": [
                    {"round": 1, "qa_score": XSS_PAYLOADS[0], "summary": XSS_PAYLOADS[2]},
                ],
            }

        complete_ev = {
            "type": "complete",
            "stage": "built",
            "project_id": target_proj["project_id"],
            "project": target_proj,
            "hero_objects": target_proj.get("hero_objects") or [],
            "assistant_summary": f"Compiled stage result {XSS_PAYLOADS[0] if state_box.get('xss_trace_mode') else 'cleanly'}.",
            "quick_replies": [{"label": "Inspect Export", "message": "Open export"}],
        }

        if state_box.get("hold_stage_stream") or state_box.get("xss_trace_mode"):
            should_hold = bool(state_box.get("hold_stage_stream"))
            state_box["hold_stage_stream"] = False
            state_box["release_held_stream"] = False

            async def _gen() -> Any:
                p0 = XSS_PAYLOADS[0] if state_box.get("xss_trace_mode") else "Concept Art"
                p1 = XSS_PAYLOADS[1] if state_box.get("xss_trace_mode") else "Director Plan"
                yield f"data: {json.dumps({'type': 'plan', 'stages': [{'id': 'artwork', 'label': p0}, {'id': 'adapt', 'label': p1}], 'elapsed_ms': 50})}\n\n"
                yield f"data: {json.dumps({'type': 'stage', 'stage_id': 'adapt', 'status': 'active', 'message': p0, 'detail': p1, 'elapsed_ms': 120, 'progress_pct': 48, 'adaptation_plan': {'subject_essence': p0, 'director_notes': XSS_PAYLOADS[2] if state_box.get('xss_trace_mode') else 'Clean matte strata'}, 'preview': {'slot': 'adapted', 'label': p0, 'data_url': 'javascript:window.__xss=1' if state_box.get('xss_trace_mode') else png_data_uri}})}\n\n"
                if should_hold:
                    state_box["stream_holding"] = True
                    try:
                        for _ in range(300):
                            if state_box.get("release_held_stream"):
                                break
                            if await request.is_disconnected():
                                return
                            await asyncio.sleep(0.02)
                    finally:
                        state_box["stream_holding"] = False
                yield f"data: {json.dumps(complete_ev)}\n\n"

            return StreamingResponse(_gen(), media_type="text/event-stream")

        return StreamingResponse(iter([f"data: {json.dumps(complete_ev)}\n\n"]), media_type="text/event-stream")

    def _maker_suite_for_proj(pid: str, p: Dict[str, Any]) -> Dict[str, Any]:
        if pid == "proj_xss_adversary" or state_box.get("xss_trace_mode"):
            xp = XSS_PAYLOADS[0]
            return {
                "project_id": pid,
                "trim_guide": {
                    "preset_id": xp,
                    "placed_w_mm": 127.0,
                    "placed_h_mm": 177.8,
                    "layers": 4,
                    "requires_guillotine_trim": True,
                    "guillotine_trim_mm": 6.35,
                    "coupon_fits_in_scrap": True,
                    "nest_2up_layout": xp,
                    "trim_instruction": xp,
                },
                "test_coupon": {
                    **coupon_meta_16,
                    "bridge_label": xp,
                    "cricut_material_setting": XSS_PAYLOADS[2],
                    "swatch_hex": xp,
                    "paper_finish": xp,
                },
                "ergonomics": {
                    "preset": "gentle_hands",
                    "gentle_hands_active": True,
                    "ergonomic_score": 48,
                    "passes_gentle_hands": False,
                    "min_neck_mm": 1.15,
                    "multipiece_count": 1,
                    "muddy_pair_count": 1,
                    "swap_recommendations": [
                        {
                            "layer_idx": 1,
                            "from_hex": xp,
                            "from_name": xp,
                            "recommended_hex": "javascript:window.__xss=1",
                            "recommended_name": XSS_PAYLOADS[1],
                            "previous_delta_l_star": 4.2,
                            "projected_delta_l_star": 28.5,
                        }
                    ],
                    "recommended_layer_color_overrides": {"1": "#F6F1E3"},
                    "bench_rituals": [{"title": xp, "code": XSS_PAYLOADS[2]}],
                },
                "time_budget": {
                    "setup_packaway_min": 3.5,
                    "machine_cut_and_mat_min": 12.0,
                    "foam_assembly_min": 8.0,
                    "total_evening_min": 23.5,
                    "budget_min": 30,
                    "fits_budget": False,
                    "headroom_min": -6.5,
                    "suggestions": [xp, XSS_PAYLOADS[1]],
                },
                "registration_jig": {
                    **jig_meta_16,
                    "svg_url": "javascript:window.__xss=1",
                },
                "tsuri_heatmap": {
                    **heatmap_16,
                    "layers": [
                        {
                            "layer_id": xp,
                            "fill_hex": f"red;background:url(javascript:window.__xss=1);{xp}",
                            "piece_count": 1,
                            "confetti_count": 0,
                            "min_neck_mm": 1.25,
                            "single_piece_verified": True,
                            "zero_confetti_verified": True,
                            "hotspots": [[500, 500]],
                            "hotspot_details": [{"x_1000": 500, "y_1000": 500, "neck_mm": 1.25, "kind": xp, "severity": "CAUTION"}],
                        }
                    ],
                },
            }
        sp_obj, _ = prod_app._normalize_draft_spec_dict(p.get("spec") if isinstance(p.get("spec"), dict) else {})
        valid_sw = [s for s in (p.get("swatches") or []) if isinstance(s, dict) and str(s.get("swatch_hex") or "").startswith("#") and len(str(s.get("swatch_hex") or "")) == 7]
        preview = build_maker_suite_preview(
            sp_obj,
            swatches=valid_sw or None,
            est_cut_min=float(p.get("est_cut_min") or 10.0),
            mats=max(1, int(p.get("mats") or 4)),
            include_svgs=False,
        )
        if (p.get("files") or {}).get("cricut_svg"):
            preview["tsuri_heatmap"] = heatmap_16
            preview["test_coupon"] = coupon_meta_16
            preview["registration_jig"] = jig_meta_16
        return preview

    @app.post("/api/maker-suite/preview")
    async def maker_suite_preview_route(request: Request) -> Any:
        body = await request.json()
        sp_obj, sp_dict = prod_app._normalize_draft_spec_dict(body.get("spec"))
        try:
            ms = build_maker_suite_preview(
                sp_obj,
                swatches=body.get("swatches") if isinstance(body.get("swatches"), list) else None,
                est_cut_min=body.get("est_cut_min"),
                mats=body.get("mats"),
                include_svgs=bool(body.get("include_svgs", False)),
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        return {"spec": sp_dict, "maker_suite": ms}

    @app.get("/api/projects/{pid}/maker-suite")
    async def project_maker_suite_route(pid: str) -> Any:
        p = projects_db.get(pid)
        if not p:
            return JSONResponse(status_code=404, content={"detail": "Not found"})
        ms = _maker_suite_for_proj(pid, p)
        return {
            "project_id": pid,
            "maker_suite": ms,
            "files": p.get("files") or {},
            "project": {k: v for k, v in p.items() if not k.startswith("_")},
        }

    @app.get("/api/projects/{pid}/files/{fname}")
    async def get_file(pid: str, fname: str) -> Response:
        if fname.endswith(".png"):
            if pid == "proj_tall_4x85":
                return Response(content=png_tall, media_type="image/png")
            if pid == "proj_max16_contour":
                return Response(content=png_square, media_type="image/png")
            return Response(content=png_card, media_type="image/png")
        if fname == "3d_explorer.html":
            p = projects_db.get(pid) or {}
            html_doc = p.get("_explorer_html") or (
                "<!doctype html><html><body style='margin:0;background:#0b0c0e;color:#f4f1ea'>"
                f"<h3>3D Stack {pid}</h3></body></html>"
            )
            return Response(content=html_doc, media_type="text/html")
        if fname == "cricut_joy_xtra.svg":
            if pid in state_box["svg_override"]:
                return Response(content=state_box["svg_override"][pid].encode("utf-8"), media_type="image/svg+xml")
            if pid == "proj_tall_4x85":
                return Response(content=svg_tall.encode("utf-8"), media_type="image/svg+xml")
            return Response(content=svg_16.encode("utf-8"), media_type="image/svg+xml")
        if fname == "test_cut_coupon.svg":
            if pid in state_box["coupon_svg_override"]:
                return Response(content=state_box["coupon_svg_override"][pid].encode("utf-8"), media_type="image/svg+xml")
            return Response(content=coupon_svg_16.encode("utf-8"), media_type="image/svg+xml")
        if fname == "registration_jig.svg":
            return Response(content=jig_svg_16.encode("utf-8"), media_type="image/svg+xml")
        if fname == "tsuri_heatmap.json":
            return Response(content=json.dumps(heatmap_16).encode("utf-8"), media_type="application/json")
        return Response(content=b"PK\x05\x06" + b"\x00" * 18, media_type="application/zip")

    app.mount("/", StaticFiles(directory=str(ROOT / "web"), html=True), name="web")
    return app, state_box


# ---------------------------------------------------------------------------
# Ephemeral Port & Chrome Launcher (Never touches :8765 or :8766)
# ---------------------------------------------------------------------------

def _find_ephemeral_port() -> int:
    for _ in range(16):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
            if port not in (8765, 8766):
                return port
    raise RuntimeError("Could not allocate ephemeral port")


def _launch_chrome(user_data_dir: Path) -> Tuple[subprocess.Popen[str], str]:
    if not CHROME_BIN.is_file():
        raise RuntimeError(f"Google Chrome binary not found at {CHROME_BIN}")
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
        time.sleep(0.04)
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


def _assert_layout_and_swiss_invariants(cdp: _FuzzCdpClient, label: str, session_id: Optional[str] = None) -> None:
    audit = cdp.eval_js(
        """
        const scrollW = document.documentElement.scrollWidth;
        const innerW = window.innerWidth;
        const selectors = [
          'button', 'input:not([type="range"]):not([type="checkbox"]):not([type="radio"])', 'select', 'textarea',
          '.session-pill', '.status-pill', '.count-badge', '.version-badge', '.qa-pill',
          '.trust-badge', '.hero-obj-pill', '.spec-chip', '.meta-pill', '.msg-bubble',
          '.quick-reply-pill', '.tool-activity-card', '.tool-stage-pill', '.thinking-trace-details',
          '.chat-queue-tray', '.chat-queue-item', '.composer-send-now-btn',
          '.workbench-card', '.mockup-card', '.stage-tab', '.lt-pill-btn', '.lt-annotate-btn',
          '.region-pin-chip', '.region-comment-popover', '.mat-queue-item', '.bench-ritual-card',
          '.tactile-spec-token', '.idea-card', '.palette-chip', '.finish-badge',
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
            if (r.width <= 20 && r.height <= 20 && Math.abs(r.width - r.height) <= 2) continue;
            const cs = getComputedStyle(el);
            if (cs.display === 'none' || cs.visibility === 'hidden') continue;
            for (const prop of ['borderTopLeftRadius', 'borderTopRightRadius', 'borderBottomLeftRadius', 'borderBottomRightRadius']) {
              const px = parseFloat(cs[prop] || '0px');
              if (Number.isFinite(px) && px > 4.05) {
                radiusViolations.push(`${el.tagName.toLowerCase()}#${el.id || ''} ${prop}=${cs[prop]}`);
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
        return { scrollW, innerW, overflow: scrollW > innerW, radiusViolations: radiusViolations.slice(0, 8), sendBg };
        """,
        session_id=session_id,
    )
    assert not audit["overflow"], (
        f"[{label}] Horizontal overflow detected: scrollWidth={audit['scrollW']} > innerWidth={audit['innerW']}"
    )
    assert not audit["radiusViolations"], (
        f"[{label}] Swiss Die-Cut border-radius > 4px violation(s): {audit['radiusViolations']}"
    )
    if audit["sendBg"]:
        r_s, g_s, b_s = audit["sendBg"]
        assert r_s >= 190 and r_s > g_s + 110 and g_s >= b_s, (
            f"[{label}] Signal Vermilion CTA corrupted: rgb={audit['sendBg']}"
        )


# ---------------------------------------------------------------------------
# Target 1: MCP App `ui://vibecut/studio.html` Sandboxed `postMessage` Fuzzing
# ---------------------------------------------------------------------------

def _run_target_1_mcp_sandbox_fuzz(cdp: _FuzzCdpClient, base_url: str, state_box: Dict[str, Any]) -> None:
    studio_html = get_studio_app_html()
    rebuilt_html = build_mcp_app_html(ROOT / "web")
    assert studio_html == rebuilt_html, "get_studio_app_html() and build_mcp_app_html() drifted!"

    cdp.set_viewport(1440, 900)
    cdp.call("Page.navigate", {"url": f"{base_url}mcp_host.html"})
    cdp.wait_for("Boolean(window.__sendToApp && document.getElementById('mcp-app-frame'))")

    # Configure host fixture data and Simulate initial -32603 failure on ui/initialize followed by clean recovery!
    proj_16_clean = {k: v for k, v in state_box["projects_db"]["proj_max16_contour"].items() if not k.startswith("_")}
    cdp.eval_js(
        f"""
        window.__hostState.projects = [{json.dumps(proj_16_clean)}];
        window.__hostState.activeBundle = {json.dumps(proj_16_clean)};
        window.__hostState.pngDataUri = {json.dumps(state_box["png_data_uri"])};
        window.__hostState.svgText = {json.dumps(state_box["svg_16"])};
        window.__hostState.couponSvgText = {json.dumps(state_box["coupon_svg_16"])};
        window.__hostState.jigSvgText = {json.dumps(state_box["jig_svg_16"])};
        window.__hostState.defaultMakerSuite = {json.dumps(state_box["default_maker_suite_16"])};
        window.__hostState.explorerHtml = {json.dumps(state_box["xss_explorer_html"])};
        window.__hostState.failNextInitialize = true;
        document.getElementById('mcp-app-frame').srcdoc = {json.dumps(studio_html)};
        return true;
        """
    )

    mcp_ctx = cdp.find_sandboxed_iframe_session_id()

    # Verify strict sandbox="allow-scripts" opaque origin & Server Offline state after simulated -32603 init failure
    sandbox_facts = cdp.eval_js(
        """
        let lsBlocked = false;
        try { localStorage.getItem('cardstock_theme'); } catch (_e) { lsBlocked = true; }
        return {
          origin: window.origin,
          isMcpClass: document.documentElement.classList.contains('is-mcp-host'),
          lsBlocked,
        };
        """,
        session_id=mcp_ctx,
    )
    assert sandbox_facts["origin"] == "null" and sandbox_facts["isMcpClass"] and sandbox_facts["lsBlocked"], (
        f"Expected opaque sandbox='allow-scripts' MCP App host environment, got {sandbox_facts}"
    )
    cdp.wait_for(
        "document.getElementById('server-status-text')?.textContent?.includes('Server Offline')",
        session_id=mcp_ctx,
    )

    # Trigger recovery after -32603 ui/initialize error (Refresh projects -> re-runs ui/initialize cleanly!)
    cdp.eval_js("document.getElementById('toggle-projects-btn').click();", session_id=mcp_ctx)
    cdp.wait_for(
        "!document.getElementById('chat-agent-send-btn').classList.contains('hidden') && "
        "document.querySelectorAll('#saved-projects-list .project-card').length === 1",
        session_id=mcp_ctx,
    )
    cdp.eval_js("document.getElementById('close-projects-btn').click();", session_id=mcp_ctx)

    # 1A. Blast malformed, non-JSON, null, prototype-less Object.create(null), DAG/circular-like, duplicate/out-of-order id, ping, and error RPC messages
    cdp.eval_js(
        """
        const send = window.__sendToApp;
        const nullProto = Object.create(null);
        nullProto.evil = 1;
        const sharedLeaf = { a: 1, b: [1, 2, 3], np: Object.create(null) };
        const dagLike = { left: sharedLeaf, right: sharedLeaf, arr: [sharedLeaf, sharedLeaf] };

        const malformedBatch = [
          null,
          undefined,
          false,
          true,
          0,
          -999999,
          "plain non-json string",
          "{malformed json",
          "<script>window.__xss=1</script>",
          [],
          [1, 2, 3],
          nullProto,
          { jsonrpc: "1.0", id: 1, result: {} },
          { jsonrpc: 2.0, id: 1, result: {} },
          { jsonrpc: "2.0" },
          { jsonrpc: "2.0", id: null, error: null },
          { jsonrpc: "2.0", id: "__proto__", result: nullProto },
          { jsonrpc: "2.0", id: "constructor", error: "primitive error string" },
          { jsonrpc: "2.0", id: 999991, result: dagLike },
          { jsonrpc: "2.0", id: 999991, result: { duplicate: true } },
          { jsonrpc: "2.0", id: -42, error: { code: -32601, message: Object.create(null) } },
          { jsonrpc: "2.0", id: 88888, error: { code: -32603, message: "Out-of-order internal error" } },
          { jsonrpc: "2.0", id: "ping-check-1", method: "ping" },
        ];
        for (const item of malformedBatch) send(item);
        return true;
        """
    )
    cdp.wait_for(
        "window.__hostState.rxMessages.some(m => m && m.id === 'ping-check-1' && m.result && typeof m.result === 'object')"
    )

    # 1B. Rapid host-context-changed theme & malicious CSS-variable storms
    cdp.eval_js(
        """
        const send = window.__sendToApp;
        const hugeVal = "A".repeat(40000);
        const maliciousVars = {
          "--host-safe-custom": "#1c2430",
          "--vc-signal": "#00ff00",
          "--pine": "#ff00ff",
          "--radius-sm": "999px",
          "--radius-pill": "999px",
          "--evil;position:fixed;inset:0": "red",
          "--bad<script>": "1",
          "not-a-custom-prop": "2",
          "--url-inject": "url(javascript:window.__xss=1)",
          "--expr-inject": "expression(window.__xss=1)",
          "--semi-break": "12px; background: url(https://evil.invalid/leak)",
          "--huge-var": hugeVal,
          "--non-str": 12345,
        };
        for (let i = 0; i < 25; i++) {
          send({
            jsonrpc: "2.0",
            method: "ui/notifications/host-context-changed",
            params: i % 5 === 0 ? null : {
              theme: i % 2 === 0 ? "light" : (i % 3 === 0 ? "invalid_theme" : "dark"),
              styles: i % 4 === 0 ? "not-an-object" : { variables: maliciousVars },
            },
          });
        }
        send({
          jsonrpc: "2.0",
          method: "ui/notifications/host-context-changed",
          params: { theme: "dark", styles: { variables: maliciousVars } },
        });
        return true;
        """
    )
    cdp.wait_for(
        "document.documentElement.dataset.theme === 'dark' && "
        "document.documentElement.style.getPropertyValue('--host-safe-custom') === '#1c2430'",
        session_id=mcp_ctx,
    )
    css_guard = cdp.eval_js(
        """
        const rootStyle = document.documentElement.style;
        return {
          theme: document.documentElement.dataset.theme,
          safeApplied: rootStyle.getPropertyValue('--host-safe-custom'),
          vcSignalInline: rootStyle.getPropertyValue('--vc-signal'),
          radiusInline: rootStyle.getPropertyValue('--radius-sm'),
          urlInjectInline: rootStyle.getPropertyValue('--url-inject'),
          semiBreakInline: rootStyle.getPropertyValue('--semi-break'),
          hugeInline: rootStyle.getPropertyValue('--huge-var'),
        };
        """,
        session_id=mcp_ctx,
    )
    assert css_guard["theme"] == "dark" and css_guard["safeApplied"] == "#1c2430", f"Safe host var missing: {css_guard}"
    assert (
        not css_guard["vcSignalInline"]
        and not css_guard["radiusInline"]
        and not css_guard["urlInjectInline"]
        and not css_guard["semiBreakInline"]
        and not css_guard["hugeInline"]
    ), f"Malicious CSS var leaked onto root style: {css_guard}"
    _assert_layout_and_swiss_invariants(cdp, "Target 1B MCP CSS-Var Storm", session_id=mcp_ctx)

    # 1C. Fuzz ui/notifications/tool-input & ui/notifications/tool-result (missing, empty, malformed, Object.create(null), huge structuredContent)
    cdp.eval_js(
        """
        const send = window.__sendToApp;
        const np = Object.create(null);
        send({ jsonrpc: "2.0", method: "ui/notifications/tool-input", params: null });
        send({ jsonrpc: "2.0", method: "ui/notifications/tool-input", params: { arguments: "bad" } });
        send({ jsonrpc: "2.0", method: "ui/notifications/tool-input", params: { arguments: { prompt: np } } });
        send({ jsonrpc: "2.0", method: "ui/notifications/tool-input", params: { arguments: { prompt: "<img src=x onerror=window.__xss=1> Cozy lantern" } } });

        send({ jsonrpc: "2.0", method: "ui/notifications/tool-result", params: null });
        send({ jsonrpc: "2.0", method: "ui/notifications/tool-result", params: {} });
        send({ jsonrpc: "2.0", method: "ui/notifications/tool-result", params: { structuredContent: null } });
        send({ jsonrpc: "2.0", method: "ui/notifications/tool-result", params: { structuredContent: "not-obj" } });
        send({ jsonrpc: "2.0", method: "ui/notifications/tool-result", params: { structuredContent: [1, 2, 3] } });
        send({
          jsonrpc: "2.0",
          method: "ui/notifications/tool-result",
          params: {
            structuredContent: {
              projects: [null, 42, "bad", { project_id: np }, { project_id: "p_fuzz_1", spec: "bad", swatches: "bad" }],
              samples: [null, 99, { id: np }, { id: "samp_1", title: np, thumb_url: "javascript:window.__xss=1" }],
              converters: [null, { id: "semantic_adaptation" }],
              ui_prefs: "not-an-object",
              project: {
                project_id: "proj_fuzz_corrupt",
                version: "NaN",
                stage: "built",
                spec: { prompt: "Corrupt fuzz spec", w_mm: "NaN", h_mm: -500, max_layers: "bad", custom_palette: [null, np, '"><img src=x onerror=window.__xss=1>'] },
                swatches: [null, "bad", { layer_idx: "bad", swatch_hex: null, swatch_name: 9999, role: 12345, finish: np }],
                qa_checks: "not-a-dict",
                region_annotations: [null, { bbox_1000: "bad" }, { bbox_1000: [NaN, -50, 9999, "x"], comment: np }],
                files: "not-a-dict",
              },
            },
          },
        });

        // Huge structuredContent payload (160 projects + 120KB prompt + 16-layer active bundle)
        const bigPrompt = "8x8 winter alpine shadow box ".repeat(4200);
        const manyProjects = Array.from({ length: 160 }, (_, idx) => ({
          project_id: `proj_huge_${idx}`,
          version: 1,
          stage: "built",
          layers: 12,
          qa_score: "10/10",
          spec: { prompt: idx === 0 ? bigPrompt : `Saved craft #${idx}`, w_mm: 127.0, h_mm: 177.8 },
          files: {},
        }));
        send({
          jsonrpc: "2.0",
          method: "ui/notifications/tool-result",
          params: {
            structuredContent: {
              projects: manyProjects,
              bundle: window.__hostState.activeBundle,
            },
          },
        });
        return true;
        """
    )
    cdp.wait_for(
        "document.getElementById('qa-certified-pill')?.textContent?.includes('QA 10/10 PASS')",
        session_id=mcp_ctx,
    )

    # 1D. Rapid Queue / Send Now / To Agent + RPC -32601 / -32603 error toasts & out-of-order responses inside MCP mode!
    cdp.eval_js("window.__hostState.holdToolsCall = true; return true;")
    cdp.eval_js(
        """
        const inp = document.getElementById('chat-input');
        inp.value = 'First held MCP brief';
        document.getElementById('chat-send-btn').click();
        for (let i = 1; i <= 4; i++) {
          inp.value = `Queued MCP note #${i}`;
          document.getElementById('chat-send-btn').click();
        }
        return true;
        """,
        session_id=mcp_ctx,
    )
    cdp.wait_for(
        "document.querySelectorAll('#chat-queue-list .chat-queue-item').length === 4",
        session_id=mcp_ctx,
    )

    # Click Send Now while held -> interrupts active turn & sends immediately; then release held responses in REVERSE (out-of-order) order!
    cdp.eval_js(
        """
        const inp = document.getElementById('chat-input');
        inp.value = 'Immediate steered MCP instruction';
        document.getElementById('chat-send-now-btn').click();
        return true;
        """,
        session_id=mcp_ctx,
    )
    cdp.wait_for("window.__hostState.heldRequests.length >= 2")
    cdp.eval_js(
        """
        window.__hostState.holdToolsCall = false;
        return window.__releaseHeldMcpRequests(true);
        """
    )
    cdp.wait_for(
        "document.getElementById('chat-queue-tray').classList.contains('hidden') && "
        "document.getElementById('chat-tool-activity').classList.contains('hidden')",
        timeout_s=12.0,
        session_id=mcp_ctx,
    )

    # Test To Agent button: first with -32601 RPC error (must show clean .toast--error, 0 uncaught errors), then succeeding!
    cdp.eval_js("window.__hostState.failNextUiMessage = true; return true;")
    cdp.eval_js(
        """
        const inp = document.getElementById('chat-input');
        inp.value = 'Delegate visual audit to host agent';
        document.getElementById('chat-agent-send-btn').click();
        return true;
        """,
        session_id=mcp_ctx,
    )
    cdp.wait_for(
        "!document.getElementById('toast').classList.contains('hidden') && "
        "document.getElementById('toast').classList.contains('toast--error')",
        session_id=mcp_ctx,
    )

    # Also test -32603 RPC error on tools/call -> clean error toast & recovery
    cdp.eval_js("window.__hostState.failNextToolCallCode = -32603; return true;")
    cdp.eval_js(
        """
        const inp = document.getElementById('chat-input');
        inp.value = 'Trigger -32603 RPC error toast test';
        document.getElementById('chat-send-btn').click();
        return true;
        """,
        session_id=mcp_ctx,
    )
    cdp.wait_for(
        "document.getElementById('chat-tool-activity').classList.contains('hidden') && "
        "document.getElementById('toast').classList.contains('toast--error')",
        session_id=mcp_ctx,
    )

    # Successful To Agent dispatch
    cdp.eval_js(
        """
        const inp = document.getElementById('chat-input');
        inp.value = 'Run blind-eye-judge on preview_25d.png';
        document.getElementById('chat-agent-send-btn').click();
        return true;
        """,
        session_id=mcp_ctx,
    )
    cdp.wait_for(
        "document.getElementById('toast').classList.contains('toast--success')",
        session_id=mcp_ctx,
    )

    # Exercise all 4 Maker Suite modules inside strict sandbox="allow-scripts" MCP iframe (including Enter inside #generate-form!)
    cdp.eval_js(
        """
        document.querySelector('[data-preview-tab="25d"]').click();
        document.querySelector('[data-lt-lens="tsuri_stress"]')?.click();
        document.querySelector('[data-preview-tab="bom"]').click();
        document.querySelector('#maker-ergonomics-bom-mount [data-ergonomic-preset="gentle_hands"]')?.click();
        document.querySelector('#maker-ergonomics-bom-mount [data-time-budget="45"]')?.click();
        document.querySelector('[data-preview-tab="export"]').click();
        document.querySelector('#maker-stash-shield-mount [data-vc-action="run-coupon-preview"]')?.click();
        const hTiles = document.querySelectorAll('#maker-heirloom-export-mount [role="radio"]');
        if (hTiles[2]) hTiles[2].click();
        // Open Parameter Rack -> Show all controls -> press Enter inside heirloom dedication input inside <form id="generate-form">
        if (document.getElementById('studio-controls-drawer').classList.contains('hidden')) {
          document.getElementById('toggle-controls-btn').click();
        }
        if (document.getElementById('maker-heirloom-drawer-card').classList.contains('hidden')) {
          document.getElementById('toggle-show-all-controls-btn').click();
        }
        const drawerDedIn = document.querySelector('#maker-heirloom-drawer-mount input[type="text"]');
        if (drawerDedIn) {
          drawerDedIn.value = 'SANDBOX ENTER TEST 2026';
          drawerDedIn.dispatchEvent(new Event('input', { bubbles: true }));
          drawerDedIn.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
        }
        document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
        return true;
        """,
        session_id=mcp_ctx,
    )
    cdp.wait_for(
        "Boolean(document.querySelector('#maker-stash-shield-mount .vc-coupon-preview-plate svg'))",
        session_id=mcp_ctx,
    )

    _assert_layout_and_swiss_invariants(cdp, "Target 1D MCP Post-Fuzz", session_id=mcp_ctx)
    cdp.assert_clean_runtime("Target 1 MCP Sandbox Fuzz", session_id=mcp_ctx)
    print("[PASS] Target 1: MCP App `ui://vibecut/studio.html` Sandboxed `postMessage` JSON-RPC Fuzzing")


# ---------------------------------------------------------------------------
# Target 2: DOM XSS & Malicious String Escaping Fuzzing
# ---------------------------------------------------------------------------

def _run_target_2_dom_xss_fuzz(cdp: _FuzzCdpClient, base_url: str, state_box: Dict[str, Any]) -> None:
    cdp.set_viewport(1440, 900)
    cdp.call("Page.navigate", {"url": base_url})
    cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")

    state_box["xss_trace_mode"] = True
    try:
        # 2A. Chat user & assistant messages, markdown edge cases, queued pills, and live & persisted thinking traces
        state_box["hold_stage_stream"] = True
        cdp.eval_js(
            f"""
            const inp = document.getElementById('chat-input');
            inp.value = {json.dumps("TRIGGER_XSS_TRACE_BUILD " + " | ".join(XSS_PAYLOADS))};
            document.getElementById('chat-send-btn').click();
            """
        )
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and not state_box.get("stream_holding"):
            time.sleep(0.02)
        assert state_box.get("stream_holding"), "Expected XSS trace stream to hold"

        # Queue all XSS payloads while busy, exercise Edit on #1 and re-queue
        cdp.eval_js(
            f"""
            const payloads = {json.dumps(list(XSS_PAYLOADS))};
            const inp = document.getElementById('chat-input');
            for (const p of payloads) {{
              inp.value = p;
              document.getElementById('chat-send-btn').click();
            }}
            const firstItem = document.querySelector('#chat-queue-list .chat-queue-item');
            if (firstItem) {{
              firstItem.querySelectorAll('button')[1]?.click(); // Edit back into input
              document.getElementById('chat-send-btn').click(); // Re-queue
            }}
            document.getElementById('chat-queue-clear-btn').click();
            """
        )
        state_box["release_held_stream"] = True
        cdp.wait_for("document.getElementById('chat-tool-activity').classList.contains('hidden')", timeout_s=10.0)

        # Open persisted thinking trace disclosure and verify zero XSS
        cdp.eval_js(
            """
            document.querySelectorAll('.thinking-trace-details').forEach((d) => { d.open = true; });
            return true;
            """
        )
        cdp.assert_clean_runtime("Target 2A Chat/Queue/Traces XSS")

        # 2B. Project titles, Archive filter/cards, swatch names/hexes/roles, docked quick-stash popover,
        #     severe defect / CRICUT_INSTRUCTIONS banners, 02 3D ORBIT (export_interactive_html), 03 STASH & QA, 04 BENCH, 05 MAT & CUT
        cdp.eval_js("document.getElementById('toggle-projects-btn').click();")
        cdp.wait_for("document.querySelectorAll('#saved-projects-list .project-card').length >= 4")
        cdp.eval_js(
            """
            const cards = Array.from(document.querySelectorAll('#saved-projects-list .project-card'));
            const xssCard = cards.find((c) => c.title.includes('proj_xss_adversary')) || cards[cards.length - 1];
            xssCard.click();
            """
        )
        cdp.wait_for("!document.getElementById('severe-blocker-banner').classList.contains('hidden')")

        # Open docked swatch tab -> quick-stash popover with XSS swatch_name
        cdp.eval_js(
            """
            document.querySelector('#swatch-dock-fan .dock-paper-tab')?.click();
            return !document.getElementById('dock-quick-stash-popover').classList.contains('hidden');
            """
        )
        cdp.assert_clean_runtime("Target 2B Dock Quick-Stash XSS")

        # Pin all 8 R-01..R-08 spatial reticle annotations with XSS payloads
        cdp.eval_js(
            f"""
            const payloads = {json.dumps(list(XSS_PAYLOADS))};
            for (let i = 0; i < 8; i++) {{
              const box = [80 + i * 70, 90 + i * 65, 220 + i * 70, 290 + i * 65];
              window.VibeCutInstruments && document.getElementById('stage-annotate-toggle-btn');
              const layer = document.getElementById('region-annotator-layer');
              if (!document.getElementById('stage-annotate-toggle-btn').classList.contains('active')) {{
                document.getElementById('stage-annotate-toggle-btn').click();
              }}
              const r = layer.getBoundingClientRect();
              const x0 = r.left + (box[1] / 1000) * Math.max(120, r.width);
              const y0 = r.top + (box[0] / 1000) * Math.max(120, r.height);
              const x1 = r.left + (box[3] / 1000) * Math.max(120, r.width);
              const y1 = r.top + (box[2] / 1000) * Math.max(120, r.height);
              layer.dispatchEvent(new MouseEvent('mousedown', {{ bubbles: true, clientX: x0, clientY: y0, button: 0 }}));
              window.dispatchEvent(new MouseEvent('mousemove', {{ bubbles: true, clientX: x1, clientY: y1 }}));
              window.dispatchEvent(new MouseEvent('mouseup', {{ bubbles: true, clientX: x1, clientY: y1, button: 0 }}));
              const popIn = document.getElementById('region-popover-input');
              popIn.value = payloads[i % payloads.length];
              document.getElementById('region-popover-save-btn').click();
            }}
            """
        )
        assert cdp.eval_js("return document.querySelectorAll('#composer-region-pins .region-pin-chip').length;") == 8
        cdp.assert_clean_runtime("Target 2C R-01..R-08 Spatial Pins XSS")

        # Visit 02 3D ORBIT (loads real export_interactive_html with XSS item_id & swatch_name), 03 STASH & QA, 04 BENCH (Flip-Back), 05 MAT & CUT
        for tab_id in ("3d", "bom", "blueprint", "export", "25d"):
            cdp.eval_js(f"document.querySelector('[data-preview-tab=\"{tab_id}\"]').click();")
            if tab_id == "3d":
                time.sleep(0.12)
            elif tab_id == "bom":
                cdp.eval_js("document.querySelector('#swatches-list .swatch-chip-btn')?.click();")
            elif tab_id == "blueprint":
                cdp.eval_js("document.getElementById('bench-flip-toggle-btn')?.click();")
            elif tab_id == "export":
                # Verify malicious javascript: bundle_zip & registration_jig URLs are neutralized!
                href = cdp.eval_js("return document.getElementById('download-zip-btn')?.getAttribute('href');")
                assert href == "#", f"Expected javascript: bundle_zip href sanitized to '#', got {href!r}"
                cdp.eval_js("document.querySelector('#maker-tsuri-jig-mount .vc-jig-download-btn')?.click();")
            cdp.assert_clean_runtime(f"Target 2D Tab {tab_id} XSS")

        # Exercise Tsuri Stress overlay & Heirloom dedication XSS inputs on proj_xss_adversary
        cdp.eval_js(
            f"""
            document.querySelector('[data-preview-tab="25d"]').click();
            document.querySelector('[data-lt-lens="tsuri_stress"]')?.click();
            document.querySelector('[data-preview-tab="export"]').click();
            const dedIn = document.querySelector('#maker-heirloom-export-mount input[type="text"]');
            if (dedIn) {{
              dedIn.value = {json.dumps(XSS_PAYLOADS[0])};
              dedIn.dispatchEvent(new Event('input', {{ bubbles: true }}));
            }}
            """
        )
        cdp.assert_clean_runtime("Target 2D Maker Suite Tsuri/Heirloom XSS")

        # 2E. Malicious compiled <svg> layers & malicious test_cut_coupon.svg loaded into Paper Theater, Bench & Coupon Preview
        for idx, mal_svg in enumerate(MALICIOUS_SVG_DOCUMENTS):
            state_box["svg_override"]["proj_xss_adversary"] = mal_svg
            state_box["coupon_svg_override"]["proj_xss_adversary"] = mal_svg
            # Bump project version so SVG cache reloads fresh
            state_box["projects_db"]["proj_xss_adversary"]["version"] = idx + 10
            cdp.eval_js(
                """
                document.getElementById('toggle-projects-btn').click();
                """
            )
            cdp.wait_for("document.querySelectorAll('#saved-projects-list .project-card').length >= 4")
            cdp.eval_js(
                """
                const cards = Array.from(document.querySelectorAll('#saved-projects-list .project-card'));
                const xssCard = cards.find((c) => c.title.includes('proj_xss_adversary')) || cards[cards.length - 1];
                xssCard.click();
                """
            )
            cdp.wait_for("document.getElementById('project-version-badge')?.textContent === " + json.dumps(f"v{idx + 10}"))
            cdp.eval_js(
                """
                document.querySelector('[data-preview-tab="25d"]').click();
                document.querySelector('[data-lt-view="theater"]')?.click();
                """
            )
            time.sleep(0.06)
            cdp.eval_js(
                """
                document.querySelector('[data-preview-tab="blueprint"]').click();
                document.getElementById('bench-flip-toggle-btn')?.click();
                document.querySelector('[data-preview-tab="export"]').click();
                document.querySelector('#maker-stash-shield-mount [data-vc-action="run-coupon-preview"]')?.click();
                """
            )
            time.sleep(0.08)
            dom_leak = cdp.eval_js(
                """
                const hosts = [
                  document.getElementById('paper-theater-stack'),
                  document.getElementById('bench-assembly-player'),
                  document.getElementById('maker-stash-shield-mount'),
                ];
                let badNodes = 0;
                for (const h of hosts) {
                  if (!h) continue;
                  badNodes += h.querySelectorAll('script, foreignObject, iframe, img, style, animate, set, a[href^="javascript:"]').length;
                }
                return badNodes;
                """
            )
            assert dom_leak == 0, f"Malicious SVG #{idx} leaked {dom_leak} dangerous element(s) into Paper Theater / Bench / Coupon DOM!"
            cdp.assert_clean_runtime(f"Target 2E Malicious Compiled/Coupon SVG #{idx}")
    finally:
        state_box["xss_trace_mode"] = False
        state_box["svg_override"].pop("proj_xss_adversary", None)
        state_box["coupon_svg_override"].pop("proj_xss_adversary", None)

    print("[PASS] Target 2: DOM XSS & Malicious String Escaping Fuzzing (window.__xss === undefined across all surfaces)")


# ---------------------------------------------------------------------------
# Target 3: 16-Layer Max-Strata, Tall Narrow (4"x8.5") & 0-Layer Workbench Stress
# ---------------------------------------------------------------------------

def _run_target_3_strata_and_aspect_stress(cdp: _FuzzCdpClient, base_url: str) -> None:
    cdp.set_viewport(1440, 900)
    cdp.call("Page.navigate", {"url": base_url})
    cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")

    def _open_project(pid: str) -> None:
        cdp.eval_js("document.getElementById('toggle-projects-btn').click();")
        cdp.wait_for("document.querySelectorAll('#saved-projects-list .project-card').length >= 3")
        cdp.eval_js(
            f"""
            const cards = Array.from(document.querySelectorAll('#saved-projects-list .project-card'));
            const target = cards.find((c) => c.title.includes({json.dumps(pid)}));
            if (!target) throw new Error('Missing project card ' + {json.dumps(pid)});
            target.click();
            """
        )

    # 3A. 16-layer 8x8" contour_relief project across 01 LIGHT TABLE, 03 STASH & QA, 04 BENCH (0..15), 05 MAT & CUT (16 mats & finishes)
    _open_project("proj_max16_contour")
    cdp.wait_for("document.querySelectorAll('#swatch-dock-fan .dock-paper-tab').length === 16")

    # 01 LIGHT TABLE: 5200K / 2700K / 6000K, ELEVATION / PAPER THEATER (16 planes), NORMAL / CUT X-RAY / SQUINT L*, Z-CALIPER 0..100%
    t3_lt = cdp.eval_js(
        """
        for (const illum of ['daylight', 'warm_2700k', 'cool_6000k']) {
          document.querySelector(`[data-lt-illum="${illum}"]`).click();
        }
        document.querySelector('[data-lt-view="theater"]').click();
        for (const lens of ['normal', 'cut_paths', 'squint', 'normal']) {
          document.querySelector(`[data-lt-lens="${lens}"]`).click();
        }
        const z = document.getElementById('theater-z-slider');
        for (const pct of [0, 24, 56, 84, 100]) {
          z.value = String(pct);
          z.dispatchEvent(new Event('input', { bubbles: true }));
        }
        return {
          planes: document.querySelectorAll('#paper-theater-stack svg.paper-theater-plane').length,
          dockTabs: document.querySelectorAll('#swatch-dock-fan .dock-paper-tab').length,
          zText: document.getElementById('theater-z-readout')?.textContent || '',
        };
        """
    )
    assert t3_lt["planes"] == 16 and t3_lt["dockTabs"] == 16 and "100%" in t3_lt["zText"], f"16L Paper Theater stress failed: {t3_lt}"
    _assert_layout_and_swiss_invariants(cdp, "Target 3A 16L Paper Theater")

    # 03 STASH & QA: 16 swatch rows, 15 squint ΔL* pairs, Z-rebate SANNAHED gauge, finish badges
    cdp.eval_js("document.querySelector('[data-preview-tab=\"bom\"]').click();")
    t3_bom = cdp.eval_js(
        """
        return {
          swatchRows: document.querySelectorAll('#swatches-list .swatch-row').length,
          squintPairs: document.querySelectorAll('#squint-contrast-strip .squint-pair-chip').length,
          finishes: Array.from(new Set(Array.from(document.querySelectorAll('#swatches-list .finish-badge')).map(e => e.dataset.finish))),
          zRebateText: document.getElementById('z-rebate-gauge-card')?.textContent || '',
        };
        """
    )
    assert t3_bom["swatchRows"] == 16 and t3_bom["squintPairs"] == 15, f"16L Stash & QA counts mismatch: {t3_bom}"
    assert {"glitter", "shimmer", "metallic_foil", "vellum", "matte"}.issubset(set(t3_bom["finishes"])), f"Missing finish badges: {t3_bom}"
    assert "SANNAHED" in t3_bom["zRebateText"], f"Missing SANNAHED Z-rebate gauge: {t3_bom}"

    # 04 BENCH: step 0..15 + Flip-Back Foam Jig across BASE_SHEET, FOAM_TAPE, and FLAT_GLUE layers
    cdp.eval_js("document.querySelector('[data-preview-tab=\"blueprint\"]').click();")
    t3_bench = cdp.eval_js(
        """
        document.getElementById('bench-flip-toggle-btn').click();
        const visited = [];
        for (let step = 0; step < 16; step++) {
          visited.push({
            kicker: document.querySelector('.bench-step-kicker')?.textContent || '',
            mirrored: document.getElementById('bench-sheet-canvas')?.classList.contains('mirrored'),
            hasFoamOverlay: Boolean(document.querySelector('.bench-foam-rim-overlay')),
          });
          const nxt = document.getElementById('bench-next-btn');
          if (step < 15 && nxt && !nxt.disabled) nxt.click();
        }
        return { count: visited.length, first: visited[0], second: visited[1], last: visited[15] };
        """
    )
    assert t3_bench["count"] == 16 and "Step 1 of 16" in t3_bench["first"]["kicker"], f"16L Bench step 0 failed: {t3_bench}"
    assert not t3_bench["first"]["hasFoamOverlay"], "L00 BASE_SHEET must not show foam rim jig on backside"
    assert t3_bench["second"]["mirrored"] and t3_bench["second"]["hasFoamOverlay"], f"L01 FOAM_TAPE missing foam jig: {t3_bench}"
    assert "Step 16 of 16" in t3_bench["last"]["kicker"] and t3_bench["last"]["hasFoamOverlay"], f"16L Bench step 15 failed: {t3_bench}"

    # 05 MAT & CUT: 2x2 Color-Sorted Mat Queue with 16 mats + 4-Squad Maker Suite (203.2x203.2 MM Stash diagram, 16 Tsuri rows, Heirloom)
    cdp.eval_js("document.querySelector('[data-preview-tab=\"export\"]').click();")
    cdp.wait_for("document.querySelectorAll('#maker-tsuri-jig-mount .vc-tsuri-bar-row').length === 16")
    t3_mats = cdp.eval_js(
        """
        const items = Array.from(document.querySelectorAll('#cricut-mat-queue-grid .mat-queue-item'));
        const txt = document.getElementById('cricut-mat-queue-grid')?.textContent || '';
        const stashDiagramTxt = document.querySelector('#maker-stash-shield-mount [data-testid="stash-trim-diagram"]')?.textContent || '';
        return {
          matCount: items.length,
          hasGlitter: txt.includes('Glitter Cardstock'),
          hasFoil: txt.includes('Foil Poster Board'),
          hasShimmer: txt.includes('pearl side UP'),
          hasVellum: txt.includes('Vellum'),
          stashHas8x8Dims: stashDiagramTxt.includes('203.2 x 203.2 MM'),
          tsuriRows: document.querySelectorAll('#maker-tsuri-jig-mount .vc-tsuri-bar-row').length,
          hasHeirloomBay: Boolean(document.querySelector('#maker-heirloom-export-mount .vc-heirloom-bay')),
        };
        """
    )
    assert (
        t3_mats["matCount"] == 16
        and t3_mats["hasGlitter"]
        and t3_mats["hasFoil"]
        and t3_mats["hasShimmer"]
        and t3_mats["hasVellum"]
        and t3_mats["stashHas8x8Dims"]
        and t3_mats["tsuriRows"] == 16
        and t3_mats["hasHeirloomBay"]
    ), f"16-mat Color-Sorted Queue & Maker Suite check failed: {t3_mats}"
    _assert_layout_and_swiss_invariants(cdp, "Target 3A 16L Mat Queue & Maker Suite")

    # 3B. Tall narrow (4" x 8.5", 101.6 x 215.9 mm) aspect-ratio preservation without vertical clipping
    _open_project("proj_tall_4x85")
    cdp.wait_for("document.getElementById('joy-xtra-mat-bezel')?.dataset?.illumination === 'warm_2700k'")
    cdp.eval_js(
        """
        document.querySelector('[data-preview-tab="25d"]').click();
        document.querySelector('[data-lt-view="theater"]').click();
        """
    )
    cdp.wait_for("document.querySelectorAll('#paper-theater-stack svg.paper-theater-plane').length === 16")
    tall_geom = cdp.eval_js(
        """
        const stack = document.getElementById('paper-theater-stack');
        const r = stack.getBoundingClientRect();
        const sw = parseFloat(stack.style.width || '0');
        const sh = parseFloat(stack.style.height || '0');
        return { sw, sh, aspect: sw / Math.max(1, sh), rW: r.width, rH: r.height };
        """
    )
    assert 0.42 <= tall_geom["aspect"] <= 0.53 and tall_geom["sh"] <= 292, (
        f"Tall narrow 4x8.5\" Paper Theater distorted or exceeded height cap: {tall_geom}"
    )
    cdp.eval_js("document.querySelector('[data-preview-tab=\"blueprint\"]').click();")
    tall_bench = cdp.eval_js(
        """
        const svg = document.querySelector('#bench-sheet-canvas svg:not(.bench-foam-rim-overlay)');
        const w = parseFloat(svg?.getAttribute('width') || '0');
        const h = parseFloat(svg?.getAttribute('height') || '0');
        return { w, h, aspect: w / Math.max(1, h) };
        """
    )
    assert 0.42 <= tall_bench["aspect"] <= 0.53 and tall_bench["h"] <= 214, f"Tall narrow Bench SVG distorted: {tall_bench}"

    # 3C. 0-layer / draft-only project across all 5 workbench tabs & draft Z-caliper 0..100%
    _open_project("proj_draft_zero0")
    cdp.wait_for("!document.getElementById('light-table-draft').classList.contains('hidden')")
    zero_chk = cdp.eval_js(
        """
        document.querySelector('[data-preview-tab="25d"]').click();
        const dz = document.getElementById('draft-z-slider');
        for (const v of [0, 50, 100]) {
          dz.value = String(v);
          dz.dispatchEvent(new Event('input', { bubbles: true }));
        }
        const strataCount = document.querySelectorAll('#boot-3d-rig .boot-strata-plane').length;
        document.querySelector('[data-preview-tab="bom"]').click();
        const zHidden = document.getElementById('z-rebate-gauge-card').classList.contains('hidden');
        document.querySelector('[data-preview-tab="blueprint"]').click();
        const benchHidden = document.getElementById('bench-assembly-player').classList.contains('hidden');
        const emptyBpVisible = !document.getElementById('empty-blueprint-hint').classList.contains('hidden');
        document.querySelector('[data-preview-tab="export"]').click();
        const matQueueHidden = document.getElementById('cricut-mat-queue-card').classList.contains('hidden');
        return { strataCount, zHidden, benchHidden, emptyBpVisible, matQueueHidden };
        """
    )
    assert (
        zero_chk["strataCount"] == 6
        and zero_chk["zHidden"]
        and zero_chk["benchHidden"]
        and zero_chk["emptyBpVisible"]
        and zero_chk["matQueueHidden"]
    ), f"0-layer draft-only fallback failed: {zero_chk}"
    cdp.assert_clean_runtime("Target 3 Max-Strata & Aspect Stress")
    print("[PASS] Target 3: 16-Layer Max-Strata (8x8\"), Tall Narrow (4\"x8.5\"), and 0-Layer Workbench Stress")


# ---------------------------------------------------------------------------
# Target 4: Multi-Viewport (768..1920) & Keyboard / Focus / ARIA Invariants
# ---------------------------------------------------------------------------

def _run_target_4_viewports_and_keyboard(cdp: _FuzzCdpClient, base_url: str, state_box: Dict[str, Any]) -> None:
    # 4A. Test Web Studio across all 5 viewports x Dark & Light (Minimal boot, Active 16L across tabs, Drawers open)
    cdp.set_viewport(1440, 900)
    cdp.call("Page.navigate", {"url": base_url})
    cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")

    for vw, vh in VIEWPORTS:
        cdp.set_viewport(vw, vh)
        for theme in ("dark", "light"):
            cdp.eval_js(f"localStorage.setItem('cardstock_theme', '{theme}'); document.documentElement.dataset.theme = '{theme}';")
            _assert_layout_and_swiss_invariants(cdp, f"Web Minimal {vw}x{vh} {theme}")

    # Load 16-layer project and sweep all 5 viewports x Dark & Light across Light Table, Bench, and Mat Queue!
    cdp.eval_js("document.getElementById('toggle-projects-btn').click();")
    cdp.wait_for("document.querySelectorAll('#saved-projects-list .project-card').length >= 3")
    cdp.eval_js(
        """
        const cards = Array.from(document.querySelectorAll('#saved-projects-list .project-card'));
        cards.find((c) => c.title.includes('proj_max16_contour')).click();
        """
    )
    cdp.wait_for("document.querySelectorAll('#swatch-dock-fan .dock-paper-tab').length === 16")

    for vw, vh in VIEWPORTS:
        cdp.set_viewport(vw, vh)
        for theme in ("dark", "light"):
            cdp.eval_js(f"document.documentElement.dataset.theme = '{theme}';")
            for tab_id in ("25d", "bom", "blueprint", "export"):
                cdp.eval_js(f"document.querySelector('[data-preview-tab=\"{tab_id}\"]').click();")
                _assert_layout_and_swiss_invariants(cdp, f"Web 16L {tab_id} {vw}x{vh} {theme}")

    # 4B. Keyboard Escape dismissal & ARIA invariants across popovers & drawers
    cdp.set_viewport(1440, 900)
    cdp.eval_js("document.querySelector('[data-preview-tab=\"25d\"]').click();")
    esc_audit = cdp.eval_js(
        """
        const pressEsc = () => {
          document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
        };

        // 1) Open spatial reticle + pin comment popover, blur input onto button, press Escape -> closes popover, 2nd Escape exits reticle mode
        document.getElementById('stage-annotate-toggle-btn').click();
        const layer = document.getElementById('region-annotator-layer');
        const r = layer.getBoundingClientRect();
        layer.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, clientX: r.left + 60, clientY: r.top + 60, button: 0 }));
        window.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, clientX: r.left + 160, clientY: r.top + 160, button: 0 }));
        document.getElementById('region-popover-save-btn').focus();
        const popOpenBefore = !document.getElementById('region-comment-popover').classList.contains('hidden');
        pressEsc();
        const popClosedAfter1 = document.getElementById('region-comment-popover').classList.contains('hidden');
        const stillAnnotating = document.getElementById('stage-annotate-toggle-btn').getAttribute('aria-pressed') === 'true';
        pressEsc();
        const annotatingExited = document.getElementById('stage-annotate-toggle-btn').getAttribute('aria-pressed') === 'false';

        // 2) Dock quick-stash popover -> Escape closes it
        document.querySelector('#swatch-dock-fan .dock-paper-tab').click();
        const dockOpen = !document.getElementById('dock-quick-stash-popover').classList.contains('hidden');
        pressEsc();
        const dockClosed = document.getElementById('dock-quick-stash-popover').classList.contains('hidden');

        // 3) Archive (Saved Crafts) drawer -> Escape closes & resets aria-expanded="false"
        document.getElementById('toggle-projects-btn').click();
        const archOpen = !document.getElementById('saved-projects-strip').classList.contains('hidden');
        pressEsc();
        const archClosed =
          document.getElementById('saved-projects-strip').classList.contains('hidden') &&
          document.getElementById('toggle-projects-btn').getAttribute('aria-expanded') === 'false';

        // 4) Specs (Parameter Rack) drawer + nested 72-Swatches picker -> 1st Escape closes swatch picker, 2nd Escape closes Specs drawer!
        if (document.getElementById('studio-controls-drawer').classList.contains('hidden')) {
          document.getElementById('toggle-controls-btn').click();
        }
        if (document.getElementById('custom-palette-section').classList.contains('hidden')) {
          document.getElementById('toggle-show-all-controls-btn').click();
        }
        document.getElementById('toggle-swatch-picker-btn').click();
        const swOpen = !document.getElementById('swatch-picker-drawer').classList.contains('hidden');
        pressEsc();
        const swClosedFirst =
          document.getElementById('swatch-picker-drawer').classList.contains('hidden') &&
          !document.getElementById('studio-controls-drawer').classList.contains('hidden');
        pressEsc();
        const specsClosedSecond =
          document.getElementById('studio-controls-drawer').classList.contains('hidden') &&
          document.getElementById('studio-controls-drawer').getAttribute('aria-hidden') === 'true' &&
          document.getElementById('toggle-controls-btn').getAttribute('aria-expanded') === 'false';

        return {
          popOpenBefore, popClosedAfter1, stillAnnotating, annotatingExited,
          dockOpen, dockClosed, archOpen, archClosed,
          swOpen, swClosedFirst, specsClosedSecond,
        };
        """
    )
    assert all(esc_audit.values()), f"Escape key dismissal / ARIA invariant failed: {esc_audit}"

    # 4C. Deterministic Shift+Enter vs Enter vs Cmd/Ctrl+Enter keyboard semantics
    state_box["hold_stage_stream"] = True
    kb_shift = cdp.eval_js(
        """
        const inp = document.getElementById('chat-input');
        inp.value = 'Line 1';
        const shiftEv = new KeyboardEvent('keydown', { key: 'Enter', shiftKey: true, bubbles: true, cancelable: true });
        inp.dispatchEvent(shiftEv);
        const shiftNotPrevented = !shiftEv.defaultPrevented && inp.value === 'Line 1';

        // Plain Enter while idle -> submits immediately!
        inp.value = 'Build winter lantern scene';
        const enterIdleEv = new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true });
        inp.dispatchEvent(enterIdleEv);
        return { shiftNotPrevented, enterIdlePrevented: enterIdleEv.defaultPrevented };
        """
    )
    assert kb_shift["shiftNotPrevented"] and kb_shift["enterIdlePrevented"], f"Idle Enter/Shift+Enter failed: {kb_shift}"

    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline and not state_box.get("stream_holding"):
        time.sleep(0.02)
    assert state_box.get("stream_holding"), "Expected stream to hold for busy Enter vs Cmd/Ctrl+Enter test"

    # Plain Enter while busy -> queues without aborting; Cmd/Ctrl+Enter while busy -> steers immediately!
    cdp.eval_js(
        """
        const inp = document.getElementById('chat-input');
        inp.value = 'Queued via plain Enter while busy';
        inp.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
        """
    )
    cdp.wait_for("document.querySelectorAll('#chat-queue-list .chat-queue-item').length === 1")
    assert state_box.get("stream_holding"), "Plain Enter while busy must queue without aborting active stream!"

    cdp.eval_js(
        """
        const inp = document.getElementById('chat-input');
        inp.value = 'What frame shapes are available?';
        inp.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', ctrlKey: true, bubbles: true, cancelable: true }));
        """
    )
    cdp.wait_for(
        "document.getElementById('chat-tool-activity').classList.contains('hidden') && "
        "document.getElementById('chat-queue-tray').classList.contains('hidden')"
    )

    # 4D. Test MCP App `sandbox="allow-scripts"` `srcdoc` iframe at 768x1024 (side-pane MCP width!) & all 5 viewports in Dark & Light
    studio_html = get_studio_app_html()
    proj_16_clean = {k: v for k, v in state_box["projects_db"]["proj_max16_contour"].items() if not k.startswith("_")}
    cdp.set_viewport(768, 1024)
    cdp.call("Page.navigate", {"url": f"{base_url}mcp_host.html"})
    cdp.wait_for("Boolean(window.__sendToApp)")
    cdp.eval_js(
        f"""
        window.__hostState.projects = [{json.dumps(proj_16_clean)}];
        window.__hostState.activeBundle = {json.dumps(proj_16_clean)};
        window.__hostState.pngDataUri = {json.dumps(state_box["png_data_uri"])};
        window.__hostState.svgText = {json.dumps(state_box["svg_16"])};
        window.__hostState.couponSvgText = {json.dumps(state_box["coupon_svg_16"])};
        window.__hostState.jigSvgText = {json.dumps(state_box["jig_svg_16"])};
        window.__hostState.defaultMakerSuite = {json.dumps(state_box["default_maker_suite_16"])};
        document.getElementById('mcp-app-frame').srcdoc = {json.dumps(studio_html)};
        return true;
        """
    )
    mcp_ctx = cdp.find_sandboxed_iframe_session_id()
    cdp.wait_for("!document.getElementById('chat-agent-send-btn').classList.contains('hidden')", session_id=mcp_ctx)
    cdp.eval_js(
        """
        window.__sendToApp({
          jsonrpc: '2.0',
          method: 'ui/notifications/tool-result',
          params: { structuredContent: { bundle: window.__hostState.activeBundle } },
        });
        """
    )
    cdp.wait_for("document.querySelectorAll('#swatch-dock-fan .dock-paper-tab').length === 16", session_id=mcp_ctx)

    for vw, vh in VIEWPORTS:
        cdp.set_viewport(vw, vh)
        for theme in ("dark", "light"):
            cdp.eval_js(
                f"window.__sendToApp({{ jsonrpc: '2.0', method: 'ui/notifications/host-context-changed', params: {{ theme: '{theme}' }} }});"
            )
            cdp.wait_for(f"document.documentElement.dataset.theme === '{theme}'", session_id=mcp_ctx)
            _assert_layout_and_swiss_invariants(cdp, f"MCP Iframe {vw}x{vh} {theme}", session_id=mcp_ctx)
            if vw == 768:
                # Toggle Prompt Deck expanded at 768px side-pane width -> verify zero horizontal overflow & Escape collapses it!
                cdp.eval_js("document.getElementById('mcp-toggle-chat-deck-btn').click();", session_id=mcp_ctx)
                _assert_layout_and_swiss_invariants(cdp, f"MCP Iframe 768x1024 PromptDeck Expanded {theme}", session_id=mcp_ctx)
                cdp.eval_js(
                    "document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));",
                    session_id=mcp_ctx,
                )
                assert cdp.eval_js(
                    "return !document.getElementById('atelier-main').classList.contains('mcp-chat-expanded');",
                    session_id=mcp_ctx,
                )

    cdp.assert_clean_runtime("Target 4 Multi-Viewport & Keyboard/ARIA", session_id=mcp_ctx)
    print("[PASS] Target 4: Multi-Viewport (768..1920 Dark & Light, Web + MCP Side-Pane) & Escape/Enter/Shift+Enter/Cmd+Enter Invariants")


# ---------------------------------------------------------------------------
# Randomized Adversarial Soak Campaign (`--quick`: 25 seqs, `--soak`: 180+ seqs)
# ---------------------------------------------------------------------------

def _run_randomized_soak_sequences(
    cdp: _FuzzCdpClient,
    base_url: str,
    state_box: Dict[str, Any],
    iterations: int,
    seed: int,
) -> None:
    rng = random.Random(seed)
    half_web = iterations // 2
    half_mcp = iterations - half_web

    # Phase 1: Web Studio randomized multi-step interaction sequences
    cdp.set_viewport(1440, 900)
    cdp.call("Page.navigate", {"url": base_url})
    cdp.wait_for("document.querySelector('#server-status-text')?.textContent?.includes('Studio Ready')")

    pids = ["proj_max16_contour", "proj_tall_4x85", "proj_draft_zero0", "proj_xss_adversary"]
    tabs = ["25d", "3d", "bom", "blueprint", "export"]
    illums = ["daylight", "warm_2700k", "cool_6000k"]
    lenses = ["normal", "cut_paths", "squint", "tsuri_stress"]
    ergo_presets = ["standard", "gentle_hands"]
    time_caps = ["none", "30", "45", "60"]

    for seq_idx in range(half_web):
        vw, vh = rng.choice(VIEWPORTS)
        theme = rng.choice(["dark", "light"])
        pid = rng.choice(pids)
        tab = rng.choice(tabs)
        illum = rng.choice(illums)
        lens = rng.choice(lenses)
        ergo_p = rng.choice(ergo_presets)
        tcap = rng.choice(time_caps)
        motif_idx = rng.randint(0, 5)
        z_pct = rng.choice([0, 18, 44, 64, 88, 100])
        view_mode = rng.choice(["elevation", "theater"])
        xss_note = rng.choice(XSS_PAYLOADS)
        bench_step = rng.randint(0, 15)
        open_drawer = rng.choice(["none", "archive", "specs", "reticle"])

        cdp.set_viewport(vw, vh)
        cdp.eval_js(
            f"""
            document.documentElement.dataset.theme = {json.dumps(theme)};
            if ({1 if seq_idx % 4 == 0 else 0}) {{
              document.getElementById('toggle-projects-btn').click();
              const cards = Array.from(document.querySelectorAll('#saved-projects-list .project-card'));
              const match = cards.find((c) => c.title.includes({json.dumps(pid)}));
              if (match) match.click();
            }}
            document.querySelector(`[data-preview-tab="${{ {json.dumps(tab)} }}"]`)?.click();
            document.querySelector(`[data-lt-illum="${{ {json.dumps(illum)} }}"]`)?.click();
            document.querySelector(`[data-lt-lens="${{ {json.dumps(lens)} }}"]`)?.click();
            document.querySelector(`[data-lt-view="${{ {json.dumps(view_mode)} }}"]`)?.click();
            if ({json.dumps(tab)} === 'bom') {{
              document.querySelector(`#maker-ergonomics-bom-mount [data-ergonomic-preset="${{ {json.dumps(ergo_p)} }}"]`)?.click();
              document.querySelector(`#maker-ergonomics-bom-mount [data-time-budget="${{ {json.dumps(tcap)} }}"]`)?.click();
            }} else if ({json.dumps(tab)} === 'export') {{
              const mTiles = document.querySelectorAll('#maker-heirloom-export-mount [role="radio"]');
              if (mTiles[{motif_idx}]) mTiles[{motif_idx}].click();
              if ({1 if seq_idx % 3 == 0 else 0}) {{
                document.querySelector('#maker-stash-shield-mount [data-vc-action="run-coupon-preview"]')?.click();
              }}
            }}
            const zEl = document.getElementById('theater-z-slider') || document.getElementById('draft-z-slider');
            if (zEl) {{
              zEl.value = String({z_pct});
              zEl.dispatchEvent(new Event('input', {{ bubbles: true }}));
            }}
            if ({json.dumps(tab)} === 'blueprint') {{
              for (let k = 0; k < {bench_step % 4}; k++) document.getElementById('bench-next-btn')?.click();
              if ({1 if bench_step % 2 == 0 else 0}) document.getElementById('bench-flip-toggle-btn')?.click();
              document.getElementById('bench-spot-diff-btn')?.click();
            }}
            if ({json.dumps(open_drawer)} === 'archive') {{
              document.getElementById('toggle-projects-btn').click();
              const f = document.getElementById('saved-projects-filter');
              if (f) {{ f.value = {json.dumps(xss_note[:16])}; f.dispatchEvent(new Event('input', {{ bubbles: true }})); f.value = ''; f.dispatchEvent(new Event('input', {{ bubbles: true }})); }}
              document.dispatchEvent(new KeyboardEvent('keydown', {{ key: 'Escape', bubbles: true, cancelable: true }}));
            }} else if ({json.dumps(open_drawer)} === 'specs') {{
              document.getElementById('toggle-controls-btn').click();
              document.dispatchEvent(new KeyboardEvent('keydown', {{ key: 'Escape', bubbles: true, cancelable: true }}));
            }} else if ({json.dumps(open_drawer)} === 'reticle' && {json.dumps(tab)} === '25d') {{
              document.getElementById('stage-annotate-toggle-btn')?.click();
              document.dispatchEvent(new KeyboardEvent('keydown', {{ key: 'Escape', bubbles: true, cancelable: true }}));
            }}
            if ({1 if seq_idx % 6 == 0 else 0}) {{
              const inp = document.getElementById('chat-input');
              inp.value = {json.dumps("What size works best? " + xss_note)};
              inp.dispatchEvent(new KeyboardEvent('keydown', {{ key: 'Enter', bubbles: true, cancelable: true }}));
            }}
            return true;
            """
        )
        if seq_idx % 6 == 0:
            cdp.wait_for("document.getElementById('chat-tool-activity').classList.contains('hidden')")
        _assert_layout_and_swiss_invariants(cdp, f"Web Soak #{seq_idx + 1} ({vw}x{vh} {theme})")
        cdp.assert_clean_runtime(f"Web Soak #{seq_idx + 1}")

    # Phase 2: Sandboxed MCP App `srcdoc` randomized postMessage + UI interaction sequences
    studio_html = get_studio_app_html()
    proj_16_clean = {k: v for k, v in state_box["projects_db"]["proj_max16_contour"].items() if not k.startswith("_")}
    proj_tall_clean = {k: v for k, v in state_box["projects_db"]["proj_tall_4x85"].items() if not k.startswith("_")}
    proj_zero_clean = {k: v for k, v in state_box["projects_db"]["proj_draft_zero0"].items() if not k.startswith("_")}
    proj_xss_clean = {k: v for k, v in state_box["projects_db"]["proj_xss_adversary"].items() if not k.startswith("_")}
    mcp_bundles = [proj_16_clean, proj_tall_clean, proj_zero_clean, proj_xss_clean]

    cdp.set_viewport(1024, 768)
    cdp.call("Page.navigate", {"url": f"{base_url}mcp_host.html"})
    cdp.wait_for("Boolean(window.__sendToApp)")
    cdp.eval_js(
        f"""
        window.__hostState.projects = {json.dumps(mcp_bundles)};
        window.__hostState.activeBundle = {json.dumps(proj_16_clean)};
        window.__hostState.pngDataUri = {json.dumps(state_box["png_data_uri"])};
        window.__hostState.svgText = {json.dumps(state_box["svg_16"])};
        window.__hostState.couponSvgText = {json.dumps(state_box["coupon_svg_16"])};
        window.__hostState.jigSvgText = {json.dumps(state_box["jig_svg_16"])};
        window.__hostState.defaultMakerSuite = {json.dumps(state_box["default_maker_suite_16"])};
        window.__hostState.explorerHtml = {json.dumps(state_box["xss_explorer_html"])};
        document.getElementById('mcp-app-frame').srcdoc = {json.dumps(studio_html)};
        return true;
        """
    )
    mcp_ctx = cdp.find_sandboxed_iframe_session_id()
    cdp.wait_for("!document.getElementById('chat-agent-send-btn').classList.contains('hidden')", session_id=mcp_ctx)

    for seq_idx in range(half_mcp):
        vw, vh = rng.choice(VIEWPORTS)
        theme = rng.choice(["dark", "light"])
        bundle_choice = rng.choice(mcp_bundles)
        tab = rng.choice(tabs)
        xss_note = rng.choice(XSS_PAYLOADS)
        fuzz_kind = rng.choice(["host_ctx", "tool_result", "malformed_storm", "queue_steer", "agent_msg", "sandbox_forms_and_controls"])

        cdp.set_viewport(vw, vh)
        cdp.eval_js(
            f"""
            const send = window.__sendToApp;
            const kind = {json.dumps(fuzz_kind)};
            if (kind === 'host_ctx') {{
              send({{
                jsonrpc: '2.0',
                method: 'ui/notifications/host-context-changed',
                params: {{
                  theme: {json.dumps(theme)},
                  styles: {{
                    variables: {{
                      '--host-soak-var': '#202632',
                      '--vc-signal': 'url(javascript:window.__xss=1)',
                      '--bad;inject': '1',
                    }},
                  }},
                }},
              }});
            }} else if (kind === 'tool_result') {{
              send({{
                jsonrpc: '2.0',
                method: 'ui/notifications/tool-result',
                params: {{ structuredContent: {{ bundle: {json.dumps(bundle_choice)} }} }},
              }});
            }} else if (kind === 'malformed_storm') {{
              const np = Object.create(null);
              send(null);
              send('{{broken');
              send({{ jsonrpc: '2.0', id: {90000 + seq_idx}, error: {{ code: -32601, message: np }} }});
              send({{ jsonrpc: '2.0', method: 'ui/notifications/tool-input', params: {{ arguments: {{ prompt: np }} }} }});
              send({{ jsonrpc: '2.0', method: 'ui/notifications/tool-result', params: {{ structuredContent: {{ projects: [null, 7, np] }} }} }});
            }} else if (kind === 'agent_msg') {{
              window.__hostState.failNextUiMessage = { "true" if seq_idx % 2 == 0 else "false" };
            }}
            return true;
            """
        )

        cdp.eval_js(
            f"""
            document.querySelector(`[data-preview-tab="${{ {json.dumps(tab)} }}"]`)?.click();
            if ({json.dumps(fuzz_kind)} === 'queue_steer') {{
              const inp = document.getElementById('chat-input');
              inp.value = {json.dumps("MCP soak brief " + xss_note)};
              document.getElementById('chat-send-btn').click();
            }} else if ({json.dumps(fuzz_kind)} === 'agent_msg') {{
              const inp = document.getElementById('chat-input');
              inp.value = {json.dumps("To agent soak " + xss_note)};
              document.getElementById('chat-agent-send-btn').click();
            }} else if ({json.dumps(fuzz_kind)} === 'sandbox_forms_and_controls') {{
              if (document.getElementById('studio-controls-drawer').classList.contains('hidden')) {{
                document.getElementById('toggle-controls-btn').click();
              }}
              if (document.getElementById('sidebar-advanced-section').classList.contains('hidden')) {{
                document.getElementById('toggle-show-all-controls-btn').click();
              }}
              const hexIn = document.getElementById('custom-hex-input');
              if (hexIn) {{
                hexIn.value = '#D4962A';
                hexIn.dispatchEvent(new KeyboardEvent('keydown', {{ key: 'Enter', bubbles: true, cancelable: true }}));
              }}
              const edIn = document.getElementById('edit-prompt-input');
              if (edIn) {{
                edIn.value = 'Switch frame to scalloped';
                document.getElementById('apply-edit-btn')?.click();
              }}
              const hDedIn = document.querySelector('#maker-heirloom-drawer-mount input[type="text"]');
              if (hDedIn) {{
                hDedIn.value = 'SOAK DEDICATION 2026';
                hDedIn.dispatchEvent(new Event('input', {{ bubbles: true }}));
                hDedIn.dispatchEvent(new KeyboardEvent('keydown', {{ key: 'Enter', bubbles: true, cancelable: true }}));
              }}
              document.querySelector('#maker-ergonomics-drawer-mount [data-ergonomic-preset="gentle_hands"]')?.click();
              document.dispatchEvent(new KeyboardEvent('keydown', {{ key: 'Escape', bubbles: true, cancelable: true }}));
            }}
            document.getElementById('lt-units-toggle-btn')?.click();
            if ({vw} === 768 && {1 if seq_idx % 3 == 0 else 0}) {{
              document.getElementById('mcp-toggle-chat-deck-btn').click();
              document.dispatchEvent(new KeyboardEvent('keydown', {{ key: 'Escape', bubbles: true, cancelable: true }}));
            }}
            return true;
            """,
            session_id=mcp_ctx,
        )
        if fuzz_kind == "host_ctx":
            cdp.wait_for(f"document.documentElement.dataset.theme === '{theme}'", session_id=mcp_ctx)
        elif fuzz_kind in ("queue_steer", "sandbox_forms_and_controls"):
            cdp.wait_for("document.getElementById('chat-tool-activity').classList.contains('hidden')", session_id=mcp_ctx)

        _assert_layout_and_swiss_invariants(cdp, f"MCP Soak #{seq_idx + 1} ({vw}x{vh} {theme})", session_id=mcp_ctx)
        cdp.assert_clean_runtime(f"MCP Soak #{seq_idx + 1}", session_id=mcp_ctx)

    print(f"[PASS] Randomized Adversarial Soak ({iterations}/{iterations} sequences, seed={seed}: {half_web} Web + {half_mcp} MCP Sandbox)")


# ---------------------------------------------------------------------------
# Suite Runner & CLI
# ---------------------------------------------------------------------------

def run_fuzz_suite(*, soak: bool = False, iterations: Optional[int] = None, seed: int = 20261226) -> int:
    t0 = time.perf_counter()
    seq_count = iterations if iterations is not None else (200 if soak else 24)

    with tempfile.TemporaryDirectory(prefix="cs_ui_fuzz_", ignore_cleanup_errors=True) as td:
        temp_path = Path(td)
        app, state_box = _create_fuzz_app(temp_path)
        port = _find_ephemeral_port()
        base_url = f"http://127.0.0.1:{port}/"

        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        server = uvicorn.Server(config)
        srv_thread = threading.Thread(target=server.run, daemon=True)
        srv_thread.start()

        for _ in range(100):
            try:
                with urllib.request.urlopen(f"{base_url}api/health", timeout=1.0) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.04)
        else:
            raise RuntimeError("Fuzz fixture FastAPI server failed to start on ephemeral port")

        chrome_dir = temp_path / "chrome_profile"
        chrome_dir.mkdir(parents=True, exist_ok=True)
        chrome_proc, ws_url = _launch_chrome(chrome_dir)
        cdp = _FuzzCdpClient(ws_url)

        try:
            cdp.call("Page.enable")
            cdp.call("Runtime.enable")
            cdp.call("Log.enable")
            cdp.call("Network.enable")
            cdp.call(
                "Target.setAutoAttach",
                {"autoAttach": True, "waitForDebuggerOnStart": False, "flatten": True},
            )
            cdp.call(
                "Emulation.setEmulatedMedia",
                {"media": "screen", "features": [{"name": "prefers-color-scheme", "value": "dark"}]},
            )
            cdp.call("Page.addScriptToEvaluateOnNewDocument", {"source": _FREEZE_ANIMATIONS_JS})

            _run_target_1_mcp_sandbox_fuzz(cdp, base_url, state_box)
            _run_target_2_dom_xss_fuzz(cdp, base_url, state_box)
            _run_target_3_strata_and_aspect_stress(cdp, base_url)
            _run_target_4_viewports_and_keyboard(cdp, base_url, state_box)
            _run_randomized_soak_sequences(cdp, base_url, state_box, iterations=seq_count, seed=seed)
        finally:
            cdp.close()
            chrome_proc.terminate()
            try:
                chrome_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                chrome_proc.kill()
            server.should_exit = True
            srv_thread.join(timeout=5)

    elapsed = time.perf_counter() - t0
    mode_lbl = f"SOAK ({seq_count} sequences)" if soak else f"QUICK ({seq_count} sequences)"
    if not soak:
        assert elapsed < 30.0, f"--quick mode exceeded 30s budget: {elapsed:.2f}s"
    print(f"ADVERSARIAL UI & MCP APP FUZZ SUITE PASS [{mode_lbl}] in {elapsed:.2f}s.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Headless Chrome & MCP-Iframe Adversarial UI Fuzzing Suite")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="Fast deterministic + 24-sequence fuzz (< 30s)")
    mode.add_argument("--soak", action="store_true", help="Deep 180-sequence randomized adversarial soak campaign")
    parser.add_argument("--iterations", type=int, default=None, help="Override randomized sequence count")
    parser.add_argument("--seed", type=int, default=20261226, help="Deterministic PRNG seed for soak reproduction")
    args = parser.parse_args()
    is_soak = bool(args.soak)
    return run_fuzz_suite(soak=is_soak, iterations=args.iterations, seed=int(args.seed))


if __name__ == "__main__":
    raise SystemExit(main())
