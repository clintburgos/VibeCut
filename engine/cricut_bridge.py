"""Local Cricut Design Space bridge: Tier 1 staging export and Tier 3 CDP cut control.

Zero third-party dependencies (pure Python stdlib + minimal RFC 6455 loopback WebSocket).
Live-verified against Cricut Design Space v10.15.111 (Electron / Chrome 150) on Cricut Joy Xtra.

Explicit per-mat user confirmation is enforced: `send_svg_to_design_space` and
`select_material_and_continue` NEVER click virtual Go; only an explicit call to
`trigger_mat_action("go")` triggers a physical cut/draw pass.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple

from contracts import (
    JOY_XTRA_FINE_PENS,
    JOY_XTRA_FINE_PEN_WIDTH_PT,
    MM_PER_PT,
    expand_cricut_material_search_candidates,
    resolve_cricut_material_query,
    snap_to_joy_xtra_pen_hex,
)
from vendor.py.svg_design_space_validator import (
    normalize_svg_for_design_space,
    validate_svg_design_space_import,
)

CRICUT_APP_BUNDLE = Path("/Applications/Cricut Design Space.app")
CRICUT_APP_BINARY = CRICUT_APP_BUNDLE / "Contents/MacOS/Cricut Design Space"
CRICUT_APP_NAME = "Cricut Design Space"
CRICUT_SVG_NS = "http://developer.cricut.com/schemas/svg/v1"
DEFAULT_CDP_PORT = 9222
DEFAULT_STAGING_ROOT = Path.home() / "Desktop" / "Cardstock Cuts"
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

# Exact IEEE-754 0.40 mm in pt (0.4 * 72 / 25.4) so CriCanvas.wasm resolves nibSize === 0.4 exactly.
JOY_XTRA_FINE_PEN_STROKE_PT = JOY_XTRA_FINE_PEN_WIDTH_PT

TIER1_REQUIRED_FILE = "cricut_joy_xtra.svg"
TIER1_OPTIONAL_FILES = ("assembly_blueprint.png", "CRICUT_INSTRUCTIONS.txt")

ALLOWED_MAT_ACTIONS = frozenset({"go", "unload", "next_mat", "finish"})
REQUIRED_READINESS_CHECKLIST_KEYS: Tuple[str, ...] = ("mat_loaded", "tool_clamped", "area_clear")

_SNAPSHOT_LOCK = threading.Lock()
_LAST_LAYER_VERIFICATION_BY_PORT: Dict[int, Dict[str, Any]] = {}


class CricutBridgeError(RuntimeError):
    """Raised when local Cricut Design Space CDP communication or UI automation fails."""


class CricutConfirmationRequiredError(Exception):
    """Raised when a physical cut/Go action lacks explicit human mat-readiness confirmation."""


class CricutSafetyBlockError(Exception):
    """Raised when Design Space UI state, missing material, or layer mismatch blocks safe cut execution."""


def _validate_port(port: int) -> int:
    """Validate local CDP TCP port number."""
    p = int(port)
    if not (1024 <= p <= 65535):
        raise ValueError(f"Invalid CDP port {port}; expected 1024..65535.")
    return p


def _sanitize_slug(raw: str) -> str:
    """Return a filesystem-safe single path component for local staging folders."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (raw or "").strip()).strip("._-")
    return cleaned or "cardstock_project"


def _normalize_hex6(raw: Optional[str], default: str = "#000000") -> str:
    """Normalize #RGB or #RRGGBB hex string to uppercase #RRGGBB."""
    h = str(raw or "").strip().lstrip("#").upper()
    if len(h) == 3 and all(c in "0123456789ABCDEF" for c in h):
        h = "".join(c * 2 for c in h)
    if len(h) == 6 and all(c in "0123456789ABCDEF" for c in h):
        return f"#{h}"
    return default


def nearest_joy_xtra_pen(hex_color: str) -> Tuple[str, str]:
    """Map any #RGB/#RRGGBB ink hex to the perceptually closest official Cricut Joy Xtra 0.4 mm Fine-Point Pen."""
    norm = _normalize_hex6(hex_color, default="")
    if not norm:
        return JOY_XTRA_FINE_PENS[0]
    return snap_to_joy_xtra_pen_hex(norm)


def ensure_cricut_svg_schema(svg_text: str) -> str:
    """Pass through SVGs already passing Design Space import validation; else XML-safely normalize schema."""
    if not svg_text or "<svg" not in svg_text:
        return svg_text
    rep = validate_svg_design_space_import(svg_text, require_cricut_attrs=True)
    if rep.get("ok"):
        return svg_text
    return normalize_svg_for_design_space(
        svg_text,
        disambiguate_colors=False,
        ensure_display_names=True,
    )


def normalize_joy_xtra_pens(svg_text: str) -> Tuple[str, Dict[str, Dict[str, str]]]:
    """Snap Draw path nib width & stroke hex to official Cricut Joy Xtra 0.4 mm Fine-Point Pen values.

    Returns (normalized_svg_text, pen_mapping) where pen_mapping maps original #HEX -> {'name', 'hex'}.
    Prevents Joy Xtra's 'Pen incompatible' validation block on Make It while keeping 1:1 geometry intact.
    """
    pen_mapping: Dict[str, Dict[str, str]] = {}

    def _rewrite_draw_path(m: re.Match[str]) -> str:
        tag = m.group(0)
        if not re.search(r"""cricut:layerOutputType=(?:"'Draw'"|'"Draw"')""", tag):
            return tag
        tag = re.sub(r'\bstroke-width=["\'][^"\']+["\']', f'stroke-width="{JOY_XTRA_FINE_PEN_STROKE_PT}"', tag)
        if "stroke-width=" not in tag:
            insert_at = len(tag) - (2 if tag.rstrip().endswith("/>") else 1)
            tag = tag[:insert_at] + f' stroke-width="{JOY_XTRA_FINE_PEN_STROKE_PT}"' + tag[insert_at:]
        sm = re.search(r'\bstroke=["\'](#[0-9A-Fa-f]{3,6})["\']', tag)
        if sm:
            orig_hex = _normalize_hex6(sm.group(1), default="#000000")
            pen_name, joy_hex = nearest_joy_xtra_pen(orig_hex)
            pen_mapping[orig_hex] = {"name": pen_name, "hex": joy_hex}
            tag = re.sub(r'\bstroke=["\']#[0-9A-Fa-f]{3,6}["\']', f'stroke="{joy_hex}"', tag, count=1)
            tag = re.sub(
                r"""cricut:layerFillColorOriginal=(?:"'#[0-9A-Fa-f]{3,6}'"|'"#[0-9A-Fa-f]{3,6}"')""",
                f"cricut:layerFillColorOriginal=\"'{joy_hex}'\"",
                tag,
                count=1,
            )
        return tag

    return re.sub(r"<path\b[^>]*>", _rewrite_draw_path, svg_text), pen_mapping


# =============================================================================
# Minimal RFC 6455 Loopback WebSocket Client (Zero External Dependencies)
# =============================================================================


class _LocalWebSocket:
    """Minimal synchronous RFC 6455 WebSocket client restricted to loopback CDP endpoints."""

    def __init__(self, ws_url: str, timeout: float = 15.0) -> None:
        parsed = urllib.parse.urlparse(ws_url)
        if parsed.scheme != "ws":
            raise CricutBridgeError(f"Unsupported WebSocket scheme in {ws_url!r}; expected ws://")
        host = (parsed.hostname or "").lower()
        if host not in _LOOPBACK_HOSTS:
            raise CricutBridgeError(f"Refusing non-loopback CDP WebSocket host {host!r}")
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.settimeout(timeout)
        self._buf = bytearray()
        try:
            self._handshake(host, port, path)
        except Exception:
            try:
                self._sock.close()
            except Exception:
                pass
            raise

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self._sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise CricutBridgeError("CDP WebSocket closed unexpectedly")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _handshake(self, host: str, port: int, path: str) -> None:
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        host_hdr = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host_hdr}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        ).encode("ascii")
        self._sock.sendall(req)
        while b"\r\n\r\n" not in self._buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise CricutBridgeError("CDP WebSocket closed during handshake")
            self._buf.extend(chunk)
        sep = self._buf.index(b"\r\n\r\n")
        header_raw = bytes(self._buf[:sep]).decode("latin-1")
        del self._buf[: sep + 4]

        lines = header_raw.split("\r\n")
        if not lines or " 101 " not in lines[0]:
            raise CricutBridgeError(f"CDP WebSocket upgrade failed: {lines[0] if lines else 'empty'}")
        headers = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        expected = base64.b64encode(hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()).decode("ascii")
        if headers.get("sec-websocket-accept") != expected:
            raise CricutBridgeError("Invalid Sec-WebSocket-Accept from CDP endpoint")

    @staticmethod
    def _xor_mask(payload: bytes, mask: bytes) -> bytes:
        n = len(payload)
        if not n:
            return b""
        rep = mask * ((n + 3) // 4)
        return (int.from_bytes(payload, "big") ^ int.from_bytes(rep[:n], "big")).to_bytes(n, "big")

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        header = bytearray([0x80 | (opcode & 0x0F)])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        mask = os.urandom(4)
        header.extend(mask)
        masked = self._xor_mask(payload, mask)
        self._sock.sendall(bytes(header) + masked)

    def send_text(self, text: str) -> None:
        """Send a masked RFC 6455 text frame."""
        self._send_frame(0x1, text.encode("utf-8"))

    def recv_text(self, timeout: Optional[float] = None) -> str:
        """Receive a complete (possibly fragmented) text message, handling Ping/Close frames."""
        if timeout is not None:
            self._sock.settimeout(timeout)
        fragments: List[bytes] = []
        while True:
            b1, b2 = self._recv_exact(2)
            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask_key = self._recv_exact(4) if masked else b""
            payload = self._recv_exact(length) if length else b""
            if masked:
                payload = self._xor_mask(payload, mask_key)

            if opcode == 0x9:  # Ping -> Pong
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # Pong
                continue
            if opcode == 0x8:  # Close
                raise CricutBridgeError("CDP WebSocket closed by Design Space")
            if opcode in (0x1, 0x2, 0x0):
                fragments.append(payload)
                if fin:
                    return b"".join(fragments).decode("utf-8", errors="replace")

    def close(self) -> None:
        try:
            self._send_frame(0x8, b"")
        except Exception:
            pass
        try:
            self._sock.close()
        except Exception:
            pass

    def __enter__(self) -> "_LocalWebSocket":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


class _CDPClient:
    """Minimal Chrome DevTools Protocol JSON-RPC client over _LocalWebSocket."""

    def __init__(self, ws_url: str, timeout: float = 15.0) -> None:
        self._ws = _LocalWebSocket(ws_url, timeout=timeout)
        self._next_id = 1

    def call(self, method: str, params: Optional[Dict[str, Any]] = None, timeout: float = 20.0) -> Dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        self._ws.send_text(json.dumps({"id": req_id, "method": method, "params": params or {}}))
        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise CricutBridgeError(f"CDP call {method} timed out after {timeout:.1f}s")
            try:
                raw = self._ws.recv_text(timeout=rem)
            except (TimeoutError, socket.timeout) as exc:
                raise CricutBridgeError(f"CDP call {method} timed out after {timeout:.1f}s") from exc
            except OSError as exc:
                raise CricutBridgeError(f"CDP socket error during {method}: {exc}") from exc
            msg = json.loads(raw)
            if msg.get("id") != req_id:
                continue
            if "error" in msg:
                raise CricutBridgeError(f"CDP {method} error: {msg['error']}")
            return msg.get("result") or {}

    def evaluate(
        self,
        expression: str,
        await_promise: bool = True,
        return_by_value: bool = True,
        timeout: float = 25.0,
    ) -> Any:
        res = self.call(
            "Runtime.evaluate",
            {
                "expression": expression,
                "awaitPromise": bool(await_promise),
                "returnByValue": bool(return_by_value),
                "userGesture": True,
            },
            timeout=timeout,
        )
        if "exceptionDetails" in res:
            exc = res["exceptionDetails"]
            desc = (exc.get("exception") or {}).get("description") or exc.get("text") or str(exc)
            raise CricutBridgeError(f"Design Space JS exception: {desc}")
        obj = res.get("result") or {}
        if return_by_value:
            return obj.get("value")
        return obj

    def close(self) -> None:
        self._ws.close()

    def __enter__(self) -> "_CDPClient":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


# =============================================================================
# Tier 1: Local Staging Export & macOS Convenience Helpers
# =============================================================================


def export_project_local(
    project_dir: Path | str,
    project_slug: Optional[str] = None,
    dest_root: Optional[Path | str] = None,
    copy_svg_path_to_clipboard: bool = False,
    reveal_in_finder: bool = False,
    focus_design_space: bool = False,
) -> Dict[str, Any]:
    """Copy Joy Xtra SVG + assembly guides into a clean macOS staging folder for manual or bridge import."""
    src_dir = Path(project_dir).expanduser().resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Project directory not found: {src_dir}")

    svg_src = src_dir / TIER1_REQUIRED_FILE
    if not svg_src.is_file():
        raise FileNotFoundError(f"Required SVG missing in project directory: {svg_src}")

    slug = _sanitize_slug(project_slug or src_dir.name)
    root = Path(dest_root).expanduser().resolve() if dest_root is not None else DEFAULT_STAGING_ROOT
    dest_dir = root / slug
    dest_dir.mkdir(parents=True, exist_ok=True)

    exported: Dict[str, str] = {}
    missing_optional: List[str] = []

    svg_dst = dest_dir / TIER1_REQUIRED_FILE
    shutil.copy2(svg_src, svg_dst)
    exported[TIER1_REQUIRED_FILE] = str(svg_dst)

    for fname in TIER1_OPTIONAL_FILES:
        src_f = src_dir / fname
        if src_f.is_file():
            dst_f = dest_dir / fname
            shutil.copy2(src_f, dst_f)
            exported[fname] = str(dst_f)
        else:
            missing_optional.append(fname)

    clipboard_copied = False
    if copy_svg_path_to_clipboard and shutil.which("pbcopy"):
        proc = subprocess.run(["pbcopy"], input=str(svg_dst).encode("utf-8"), check=False)
        clipboard_copied = proc.returncode == 0

    revealed = False
    if reveal_in_finder and shutil.which("open"):
        proc = subprocess.run(["open", "-R", str(svg_dst)], check=False)
        revealed = proc.returncode == 0

    focused = False
    if focus_design_space and shutil.which("open") and CRICUT_APP_BUNDLE.exists():
        proc = subprocess.run(["open", "-a", CRICUT_APP_NAME], check=False)
        focused = proc.returncode == 0

    return {
        "ok": True,
        "project_slug": slug,
        "dest_dir": str(dest_dir),
        "svg_path": str(svg_dst),
        "files": exported,
        "missing_optional": missing_optional,
        "clipboard_copied": clipboard_copied,
        "revealed_in_finder": revealed,
        "focused_design_space": focused,
    }


# =============================================================================
# Tier 3: Cricut Design Space Local CDP Bridge
# =============================================================================


def _http_get_json(url: str, timeout: float = 2.0) -> Any:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _is_design_space_running() -> bool:
    """Return True if the main Cricut Design Space macOS process is currently running."""
    proc = subprocess.run(
        ["pgrep", "-f", str(CRICUT_APP_BINARY)],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and bool(proc.stdout.strip())


def _is_canvas_app_target(target: Dict[str, Any]) -> bool:
    """Return True only for the actual Design Space CANVAS renderer (excluding About/Tabs/Home shells)."""
    if target.get("type") != "page" or not target.get("webSocketDebuggerUrl"):
        return False
    url = str(target.get("url") or "").lower()
    title = str(target.get("title") or "").strip().lower()
    if any(bad in url for bad in ("design-space-about", "design-space-tabs", "design-space-home", "devtools://")):
        return False
    return ("design-space-app/" in url) or (title == "cricut design space canvas")


def _probe_target_for_ipc_bridge(ws_url: str, timeout: float = 3.0) -> Dict[str, Any]:
    """Check whether a CDP page target exposes window.ipcBridge and return route/title metadata."""
    expr = """(() => ({
        hasIpcBridge: Boolean(window.ipcBridge),
        hasAddSvg: Boolean(window.ipcBridge && typeof window.ipcBridge.addSvgToCanvas === 'function'),
        hasTabBroadcast: Boolean(window.ipcBridge && typeof window.ipcBridge.tabActionToBroadcast === 'function'),
        href: String(window.location && window.location.href || ''),
        pathname: String(window.location && window.location.pathname || ''),
        hash: String(window.location && window.location.hash || ''),
        title: String(document.title || ''),
        hasMakeItBtn: Boolean(document.querySelector('[data-test-id="Canvas-MakeIt-Button"]')),
    }))()"""
    try:
        with _CDPClient(ws_url, timeout=timeout) as cdp:
            val = cdp.evaluate(expr, await_promise=False, timeout=timeout)
            return val if isinstance(val, dict) else {}
    except Exception:
        return {}


class CricutDesignSpaceBridge:
    """Local CDP controller for Cricut Design Space with explicit per-mat Go confirmation."""

    def __init__(self, port: int = DEFAULT_CDP_PORT) -> None:
        self.port = _validate_port(port)
        self._last_layer_verification: Optional[Dict[str, Any]] = None

    def _cache_layer_verification(self, report: Dict[str, Any], svg_path: Optional[str] = None) -> None:
        snap = dict(report)
        if svg_path:
            snap["svg_path"] = svg_path
        self._last_layer_verification = snap
        with _SNAPSHOT_LOCK:
            _LAST_LAYER_VERIFICATION_BY_PORT[self.port] = snap

    def _get_cached_layer_verification(self, svg_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with _SNAPSHOT_LOCK:
            snap = _LAST_LAYER_VERIFICATION_BY_PORT.get(self.port)
        if snap is None:
            snap = self._last_layer_verification
        if snap is None:
            return None
        if svg_path and snap.get("svg_path") and str(snap.get("svg_path")) != str(svg_path):
            return None
        return snap

    def _clear_cached_layer_verification(self) -> None:
        self._last_layer_verification = None
        with _SNAPSHOT_LOCK:
            _LAST_LAYER_VERIFICATION_BY_PORT.pop(self.port, None)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _list_targets(self, timeout: float = 2.0) -> List[Dict[str, Any]]:
        data = _http_get_json(f"{self.base_url}/json", timeout=timeout)
        return data if isinstance(data, list) else []

    def _find_canvas_target(self, targets: Optional[List[Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
        """Locate the Design Space CANVAS renderer target (design-space-app/index.html) exposing window.ipcBridge."""
        raw_targets = targets if targets is not None else self._list_targets()
        candidates = [t for t in raw_targets if _is_canvas_app_target(t)]
        for t in candidates:
            ws_url = str(t["webSocketDebuggerUrl"])
            probe = _probe_target_for_ipc_bridge(ws_url, timeout=2.5)
            if not probe.get("hasIpcBridge"):
                continue
            return {
                "id": t.get("id"),
                "title": t.get("title") or probe.get("title") or "",
                "url": t.get("url") or probe.get("href") or "",
                "ws_url": ws_url,
                "has_add_svg": bool(probe.get("hasAddSvg")),
                "has_tab_broadcast": bool(probe.get("hasTabBroadcast")),
                "has_make_it_btn": bool(probe.get("hasMakeItBtn")),
                "pathname": probe.get("pathname", ""),
                "hash": probe.get("hash", ""),
            }
        return None

    def _get_selected_machine_name(self, targets: Optional[List[Dict[str, Any]]] = None) -> Optional[str]:
        """Read active machine name (e.g. 'Joy Xtra') from Design Space Tabs renderer if available."""
        raw_targets = targets if targets is not None else self._list_targets()
        tabs_t = next(
            (t for t in raw_targets if t.get("type") == "page" and "design-space-tabs/" in str(t.get("url") or "").lower()),
            None,
        )
        if not tabs_t or not tabs_t.get("webSocketDebuggerUrl"):
            return None
        try:
            with _CDPClient(str(tabs_t["webSocketDebuggerUrl"]), timeout=3.0) as cdp:
                name = cdp.evaluate(
                    "document.querySelector('[data-test-id=\"MachineConnectionMenu-TogglePicker-Button\"]')?.innerText?.trim() || null",
                    await_promise=False,
                    timeout=3.0,
                )
                return str(name) if name else None
        except Exception:
            return None

    def _require_canvas_target(self) -> Dict[str, Any]:
        try:
            targets = self._list_targets(timeout=2.0)
        except Exception as exc:
            raise CricutBridgeError(
                f"Cricut Design Space CDP bridge is not reachable on 127.0.0.1:{self.port}. "
                f"Launch Design Space with --remote-debugging-port={self.port} first."
            ) from exc
        target = self._find_canvas_target(targets)
        if not target:
            raise CricutBridgeError(
                f"CDP is active on port {self.port} ({len(targets)} targets), "
                "but no CANVAS renderer target (design-space-app/) exposing window.ipcBridge was found. "
                "Click the Canvas tab in Cricut Design Space."
            )
        return target

    def get_status(self) -> Dict[str, Any]:
        """Probe Design Space process, CDP bridge port, active machine, and CANVAS renderer target."""
        installed = CRICUT_APP_BUNDLE.exists()
        running = _is_design_space_running()
        cdp_active = False
        browser_version: Optional[str] = None
        selected_machine: Optional[str] = None
        targets: List[Dict[str, Any]] = []
        canvas_target: Optional[Dict[str, Any]] = None
        error: Optional[str] = None

        try:
            ver = _http_get_json(f"{self.base_url}/json/version", timeout=1.5)
            if isinstance(ver, dict):
                browser_version = str(ver.get("Browser") or ver.get("User-Agent") or "")
            targets = self._list_targets(timeout=1.5)
            cdp_active = True
            canvas_target = self._find_canvas_target(targets)
            selected_machine = self._get_selected_machine_name(targets)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            error = str(exc)

        return {
            "app_installed": installed,
            "app_running": running,
            "cdp_active": cdp_active,
            "port": self.port,
            "canvas_target_found": canvas_target is not None,
            "canvas_target": canvas_target,
            "selected_machine": selected_machine,
            "targets_count": len(targets),
            "browser_version": browser_version,
            "error": None if cdp_active else error,
        }

    def launch_bridge_mode(
        self,
        relaunch_if_running: bool = False,
        wait_timeout_s: float = 30.0,
    ) -> Dict[str, Any]:
        """Launch Cricut Design Space with --remote-debugging-port=<port> (graceful quit if relaunch requested)."""
        if not CRICUT_APP_BINARY.is_file():
            raise CricutBridgeError(f"Cricut Design Space binary not found at {CRICUT_APP_BINARY}")

        st = self.get_status()
        if st["cdp_active"] and st["canvas_target_found"]:
            return {
                "ok": True,
                "already_active": True,
                "launched": False,
                "relaunched": False,
                "status": st,
            }

        relaunched = False
        if st["app_running"] and not st["cdp_active"]:
            if not relaunch_if_running:
                return {
                    "ok": False,
                    "needs_relaunch": True,
                    "launched": False,
                    "relaunched": False,
                    "message": (
                        "Cricut Design Space is already running without CDP bridge mode. "
                        "Pass relaunch_if_running=True to gracefully quit and relaunch it."
                    ),
                    "status": st,
                }
            subprocess.run(
                ["osascript", "-e", f'tell application "{CRICUT_APP_NAME}" to quit'],
                capture_output=True,
                text=True,
                check=False,
            )
            quit_deadline = time.monotonic() + 8.0
            while time.monotonic() < quit_deadline:
                if not _is_design_space_running():
                    break
                time.sleep(0.25)
            if _is_design_space_running():
                return {
                    "ok": False,
                    "launched": False,
                    "relaunched": False,
                    "message": (
                        "Cricut Design Space did not exit within 8s after graceful quit request "
                        "(check for an unsaved-project prompt in Design Space)."
                    ),
                    "status": self.get_status(),
                }
            relaunched = True
            time.sleep(0.5)

        if not st["cdp_active"]:
            subprocess.Popen(
                [str(CRICUT_APP_BINARY), f"--remote-debugging-port={self.port}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )

        deadline = time.monotonic() + float(wait_timeout_s)
        last_st = st
        while time.monotonic() < deadline:
            last_st = self.get_status()
            if last_st["cdp_active"] and last_st["canvas_target_found"]:
                return {
                    "ok": True,
                    "already_active": False,
                    "launched": True,
                    "relaunched": relaunched,
                    "status": last_st,
                }
            time.sleep(0.5)

        return {
            "ok": bool(last_st["cdp_active"]),
            "already_active": False,
            "launched": True,
            "relaunched": relaunched,
            "status": last_st,
            "message": (
                None
                if last_st["canvas_target_found"]
                else "CDP port is active, waiting for a Canvas tab in Design Space."
                if last_st["cdp_active"]
                else f"Timed out waiting {wait_timeout_s:.0f}s for CDP on port {self.port}."
            ),
        }

    def get_cut_state(self) -> Dict[str, Any]:
        """Read live Design Space route, Mat Preview/Machine controls, machine connection, and tool prompts."""
        target = self._require_canvas_target()
        js = r"""(() => {
            const isVisible = (el) => {
                if (!el) return false;
                const st = window.getComputedStyle(el);
                if (!st || st.display === 'none' || st.visibility === 'hidden' || Number(st.opacity) === 0) return false;
                const r = el.getBoundingClientRect();
                return r.width > 0 && r.height > 0;
            };
            const isEnabled = (el) => {
                if (!el) return false;
                if (el.disabled) return false;
                const aria = (el.getAttribute('aria-disabled') || '').toLowerCase();
                if (aria === 'true') return false;
                if (el.classList && el.classList.contains('disabled')) return false;
                return true;
            };
            const queryFirst = (sels, root = document) => {
                for (const s of sels) {
                    const els = Array.from(root.querySelectorAll(s));
                    const vis = els.find(isVisible);
                    if (vis) return { el: vis, selector: s };
                }
                for (const s of sels) {
                    const el = root.querySelector(s);
                    if (el) return { el, selector: s };
                }
                return null;
            };
            const btnInfo = (sels, root = document) => {
                const hit = queryFirst(sels, root);
                if (!hit) return { present: false, visible: false, enabled: false, text: '', selector: null };
                return {
                    present: true,
                    visible: isVisible(hit.el),
                    enabled: isVisible(hit.el) && isEnabled(hit.el),
                    text: (hit.el.innerText || hit.el.textContent || '').trim().slice(0, 120),
                    selector: hit.selector,
                };
            };

            const controls = {
                make_it: btnInfo(['[data-test-id="Canvas-MakeIt-Button"]']),
                mat_type_on_mat: btnInfo(['[data-test-id="MatType-ListItem-Matted"]']),
                mat_type_done: btnInfo(['[data-test-id="MatType-Done-Button"]']),
                mat_preview_cancel: btnInfo(['[data-test-id="MatPreview-FooterCancel-Button"]']),
                mat_cut_cancel: btnInfo(['[data-test-id="MatFooter-Cancel-Button"]']),
                continue_btn: btnInfo([
                    '[data-test-id="MatFooter-Continue-Button"]',
                    '[data-test-id="MatPreview-Continue-Button"]',
                    '[data-test-id="Continue-Button"]',
                ]),
                browse_materials: btnInfo([
                    '[data-test-id="BrowseAllMaterials-Link-Div"]',
                    '[data-test-id="BrowseMaterials-Button"]',
                ]),
                browse_materials_done: btnInfo(['[data-test-id="MatFooter-Done-Button"]']),
                go: btnInfo([
                    '[data-test-id="ToolChangeModal-Go-Button"]',
                    '[data-test-id="MatFooter-Go-Button"]',
                    '[e2e="MatFooter-Go-Button"]',
                ]),
                unload: btnInfo([
                    '[data-test-id="MatFooter-Unload-Button"]',
                    '[data-test-id="ExtraPassModal-Unload-Button"]',
                ]),
                next_mat: btnInfo(['[data-test-id="MatFooter-NextLoad-Button"]']),
                finish: btnInfo(['[data-test-id="MatFooter-Finish-Button"]']),
                machine_connect: btnInfo([
                    '.selected-machine-modal [data-test-id="SelectedMachine-Button"]',
                ]),
            };

            const matControls = Array.from(document.querySelectorAll('[data-test-id="Mat-Control"]')).filter(isVisible);
            const mats = [];
            let activeMatIndex = null;
            matControls.forEach((el, idx) => {
                const txt = (el.innerText || '').trim().replace(/\s+/g, ' ');
                const cls = String(el.className || '');
                const isActive = (
                    (el.classList && el.classList.contains('mat-selected')) ||
                    txt.includes('Material Load Type') ||
                    /\b(?:selected|active)\b/i.test(cls)
                );
                if (isActive && activeMatIndex === null) activeMatIndex = idx + 1;
                mats.push({
                    index: idx + 1,
                    has_pen: /\bPen\b/i.test(txt),
                    has_cut: /\bCut\b/i.test(txt),
                    summary: txt.slice(0, 120),
                });
            });

            const matPreviewReady = controls.continue_btn.enabled && mats.length > 0;
            const matTypeVisible = !matPreviewReady && (controls.mat_type_done.visible || controls.mat_type_on_mat.visible);

            // Blocking ForceConnectModal uses .selected-machine-modal + MachineConnectionModal-Close-Button;
            // exclude the top-bar .machine-connection-menu__body dropdown so Connected state never falsely blocks!
            const forceModalRoot = queryFirst([
                '.selected-machine-modal',
                '[data-test-id="MachineConnectionModal-Close-Button"]',
            ]);
            const machineModalVisible = Boolean(forceModalRoot && isVisible(forceModalRoot.el));
            const machineSearchRoot = (forceModalRoot && isVisible(forceModalRoot.el) && forceModalRoot.el.closest('.selected-machine-modal, .modal-content')) || document;
            const machineNameHit = queryFirst(['[data-test-id="SelectedMachine-Display-Name"]'], machineSearchRoot);
            const machineStateHit = queryFirst(['[data-test-id="SelectedMachine-Connection-State"]'], machineSearchRoot);
            const machineName = machineNameHit ? (machineNameHit.el.innerText || '').trim() : '';
            const machineConnState = machineStateHit ? (machineStateHit.el.innerText || '').trim() : '';

            const browseModalHit = queryFirst(['[data-test-id="Browse-Material-Container"]']);
            const browseMaterialsVisible = Boolean(browseModalHit && isVisible(browseModalHit.el));

            const selMatPanelHit = queryFirst(['[data-test-id="SelectMaterial-Expansion-Panel"]']);
            const selMatPanelText = selMatPanelHit && isVisible(selMatPanelHit.el)
                ? (selMatPanelHit.el.innerText || '').trim().replace(/\s+/g, ' ')
                : '';
            let selectedMaterial = null;
            const setMatch = selMatPanelText.match(/Base Material set to:\s*(.+)$/i);
            if (setMatch) selectedMaterial = setMatch[1].trim().slice(0, 120);

            const selectCardVis = Array.from(document.querySelectorAll('[data-test-id="SelectMaterial-Card-Div"]')).some(isVisible);
            const selectMaterialVisible = Boolean(selectCardVis || controls.browse_materials.visible);

            const toolChangeEl = queryFirst([
                '.tools-modal',
                '[data-test-id="ToolChangeModal-Go-Button"]',
                '[data-test-id="ToolChangeModal-AutoCutoffLoad-Text"]',
            ]);
            const toolChangeVisible = Boolean(toolChangeEl && isVisible(toolChangeEl.el));

            const dialogTitleEl = document.querySelector('[data-test-id="Dialog-Prompt-Title"]');
            const dialogTitle = (dialogTitleEl && isVisible(dialogTitleEl)) ? (dialogTitleEl.innerText || '').trim() : '';

            const comingUpEl = queryFirst(['[data-test-id="SetLoadGo-ComingUpTool-Text"]']);
            const loadPanelEl = queryFirst(['[data-test-id="LoadStep-Expansion-Panel"]']);
            let toolPromptText = '';
            if (toolChangeVisible && toolChangeEl) {
                toolPromptText = (toolChangeEl.el.innerText || '').trim().replace(/\s+/g, ' ').slice(0, 300);
            } else {
                const parts = [];
                if (comingUpEl && isVisible(comingUpEl.el)) {
                    const t = (comingUpEl.el.innerText || '').trim().replace(/\s+/g, ' ');
                    if (t) parts.push(t);
                }
                if (loadPanelEl && isVisible(loadPanelEl.el)) {
                    const t = (loadPanelEl.el.innerText || '').trim().replace(/\s+/g, ' ');
                    if (t) parts.push(t);
                }
                toolPromptText = parts.join(' | ').slice(0, 300);
            }

            const hash = String(window.location.hash || '');
            let phase = 'unknown';
            if (dialogTitle) phase = 'dialog_prompt';
            else if (toolChangeVisible) phase = 'tool_change_required';
            else if (machineModalVisible && machineConnState.toLowerCase() !== 'connected') phase = 'machine_connect';
            else if (matTypeVisible) phase = 'mat_type_modal';
            else if (browseMaterialsVisible) phase = 'browse_materials';
            else if (hash.includes('/mat/machine') && selectMaterialVisible && !selectedMaterial) phase = 'select_material';
            else if (
                hash.includes('/mat/machine') ||
                controls.go.visible ||
                controls.unload.visible ||
                controls.next_mat.visible ||
                controls.finish.visible
            ) phase = 'cutting';
            else if (hash.includes('/mat/preview')) phase = 'mat_preview';
            else if (hash.includes('/design/')) phase = 'canvas';

            const visibleTestIds = Array.from(document.querySelectorAll('[data-test-id]'))
                .filter(isVisible)
                .map((el) => el.getAttribute('data-test-id'))
                .filter(Boolean)
                .slice(0, 80);

            return {
                phase,
                route: {
                    href: String(window.location.href || ''),
                    pathname: String(window.location.pathname || ''),
                    hash,
                },
                controls,
                modals: {
                    mat_type_visible: matTypeVisible,
                    tool_change_visible: toolChangeVisible,
                    machine_connect_visible: machineModalVisible,
                    browse_materials_visible: browseMaterialsVisible,
                    dialog_prompt_title: dialogTitle || null,
                },
                machine_connection: {
                    name: machineName || null,
                    state: machineConnState || null,
                },
                selected_material: selectedMaterial,
                mat_info: {
                    visible_mat_count: mats.length,
                    active_mat_index: activeMatIndex,
                    mats,
                },
                tool_prompt_text: toolPromptText,
                visible_test_ids: visibleTestIds,
            };
        })()"""
        with _CDPClient(target["ws_url"], timeout=15.0) as cdp:
            state = cdp.evaluate(js, await_promise=False, timeout=10.0)
        return {
            "ok": True,
            "port": self.port,
            "target": {"id": target["id"], "title": target["title"], "url": target["url"]},
            **(state if isinstance(state, dict) else {}),
        }

    def _reset_canvas_in_session(self, cdp: _CDPClient) -> Dict[str, Any]:
        """Reset Design Space to a clean empty Canvas via ResetCanvas (TabActionToBroadcast), with UI fallback."""
        t0 = time.monotonic()
        # 1) Dismiss any blocking dialogs/modals first
        cdp.evaluate(
            """(() => {
                const isVis = (el) => {
                    if (!el) return false;
                    const s = window.getComputedStyle(el);
                    const r = el.getBoundingClientRect();
                    return s.display !== 'none' && s.visibility !== 'hidden' && r.width > 0 && r.height > 0;
                };
                for (const sel of [
                    '[data-test-id="Dialog-Prompt-Button@0"]',
                    '[data-test-id="BrowseMaterials-Close-Button"]',
                    '[data-test-id="MachineConnectionModal-Close-Button"]',
                    '[data-test-id="MatType-Back-Button"]',
                ]) {
                    const el = document.querySelector(sel);
                    if (isVis(el)) el.click();
                }
            })()""",
            await_promise=False,
            timeout=5.0,
        )
        time.sleep(0.15)

        # 2) Fast path: if already on empty Canvas (Canvas-MakeIt-Button disabled), nothing to clear
        already_empty = bool(
            cdp.evaluate(
                """(() => {
                    const h = String(window.location.hash || '');
                    const b = document.querySelector('[data-test-id="Canvas-MakeIt-Button"]');
                    return h.includes('/design/') && Boolean(b && (b.disabled || b.getAttribute('aria-disabled') === 'true'));
                })()""",
                await_promise=False,
                timeout=5.0,
            )
        )
        if already_empty:
            return {"method": "already_empty", "settled": True, "settled_s": round(time.monotonic() - t0, 3)}

        # 3) Primary: native IPC ResetCanvas via tabActionToBroadcast('TabActionToBroadcast', {actionType:'ResetCanvas'}, {tabType:'CANVAS'})
        ipc_sent = False
        try:
            ipc_sent = bool(
                cdp.evaluate(
                    """(async () => {
                        const b = window.ipcBridge;
                        if (!b || typeof b.tabActionToBroadcast !== 'function') return false;
                        await b.tabActionToBroadcast('TabActionToBroadcast', { actionType: 'ResetCanvas' }, { tabType: 'CANVAS' });
                        return true;
                    })()""",
                    await_promise=True,
                    timeout=8.0,
                )
            )
        except Exception:
            ipc_sent = False

        if ipc_sent:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                time.sleep(0.15)
                snap = cdp.evaluate(
                    """(() => {
                        const isVis = (el) => {
                            if (!el) return false;
                            const s = window.getComputedStyle(el);
                            const r = el.getBoundingClientRect();
                            return s.display !== 'none' && s.visibility !== 'hidden' && r.width > 0 && r.height > 0;
                        };
                        const rep = document.querySelector('[data-test-id="ModalReplace-Replace-Button"]');
                        if (isVis(rep)) { rep.click(); return { empty: false }; }
                        const mk = document.querySelector('[data-test-id="Canvas-MakeIt-Button"]');
                        const onDesign = String(window.location.hash || '').includes('/design/');
                        const empty = onDesign && Boolean(mk && (mk.disabled || mk.getAttribute('aria-disabled') === 'true'));
                        return { empty };
                    })()""",
                    await_promise=False,
                    timeout=5.0,
                )
                if isinstance(snap, dict) and snap.get("empty"):
                    time.sleep(0.15)
                    return {
                        "method": "ipc_reset_canvas",
                        "settled": True,
                        "settled_s": round(time.monotonic() - t0, 3),
                    }

        # 4) Fallback: UI cancel out of Mat Preview / Mat Machine -> New Canvas -> Replace
        cdp.evaluate(
            """(() => {
                const isVis = (el) => {
                    if (!el) return false;
                    const s = window.getComputedStyle(el);
                    const r = el.getBoundingClientRect();
                    return s.display !== 'none' && s.visibility !== 'hidden' && r.width > 0 && r.height > 0;
                };
                for (const sel of [
                    '[data-test-id="MatFooter-Cancel-Button"]',
                    '[data-test-id="MatPreview-FooterCancel-Button"]',
                ]) {
                    const el = document.querySelector(sel);
                    if (isVis(el)) { el.click(); break; }
                }
            })()""",
            await_promise=False,
            timeout=5.0,
        )
        back_deadline = time.monotonic() + 6.0
        while time.monotonic() < back_deadline:
            if cdp.evaluate(
                "Boolean(document.querySelector('[data-test-id=\"SidebarLeft-NewCanvas-Anchor\"]') && document.querySelector('[data-test-id=\"Canvas-MakeIt-Button\"]'))",
                await_promise=False,
            ):
                break
            time.sleep(0.15)
        time.sleep(0.2)

        cdp.evaluate(
            "document.querySelector('[data-test-id=\"SidebarLeft-NewCanvas-Anchor\"]')?.click()",
            await_promise=False,
            timeout=5.0,
        )
        deadline = time.monotonic() + 8.0
        settled = False
        while time.monotonic() < deadline:
            time.sleep(0.15)
            snap = cdp.evaluate(
                """(() => {
                    const isVis = (el) => {
                        if (!el) return false;
                        const s = window.getComputedStyle(el);
                        const r = el.getBoundingClientRect();
                        return s.display !== 'none' && s.visibility !== 'hidden' && r.width > 0 && r.height > 0;
                    };
                    const rep = document.querySelector('[data-test-id="ModalReplace-Replace-Button"]');
                    if (isVis(rep)) { rep.click(); return { empty: false }; }
                    const start = document.querySelector('[data-test-id="ProjectMegaModal-Start-Button"]');
                    if (isVis(start)) { start.click(); return { empty: false }; }
                    const mk = document.querySelector('[data-test-id="Canvas-MakeIt-Button"]');
                    const empty = Boolean(mk && (mk.disabled || mk.getAttribute('aria-disabled') === 'true'));
                    return { empty };
                })()""",
                await_promise=False,
                timeout=5.0,
            )
            if isinstance(snap, dict) and snap.get("empty"):
                settled = True
                break
        time.sleep(0.15)
        return {"method": "new_canvas_replace", "settled": settled, "settled_s": round(time.monotonic() - t0, 3)}

    @staticmethod
    def _parse_svg_dims_mm(svg_text: str) -> Tuple[Optional[float], Optional[float]]:
        head = (svg_text or "")[:2048]
        mw = re.search(r'\bwidth=["\']([0-9.]+)\s*(mm|pt)?["\']', head, re.IGNORECASE)
        mh = re.search(r'\bheight=["\']([0-9.]+)\s*(mm|pt)?["\']', head, re.IGNORECASE)
        if mw and mh:
            wu = (mw.group(2) or "pt").lower()
            hu = (mh.group(2) or "pt").lower()
            wv = float(mw.group(1)) * (1.0 if wu == "mm" else MM_PER_PT)
            hv = float(mh.group(1)) * (1.0 if hu == "mm" else MM_PER_PT)
            if wv > 0.0 and hv > 0.0:
                return round(wv, 3), round(hv, 3)
        mv = re.search(r'\bviewBox=["\']([^"\']+)["\']', head, re.IGNORECASE)
        if mv:
            parts = mv.group(1).replace(",", " ").split()
            if len(parts) == 4:
                try:
                    wv = float(parts[2]) * MM_PER_PT
                    hv = float(parts[3]) * MM_PER_PT
                    if wv > 0.0 and hv > 0.0:
                        return round(wv, 3), round(hv, 3)
                except ValueError:
                    pass
        return None, None

    @staticmethod
    def _parse_dim_input_mm(raw_val: Any, expected_mm: Optional[float]) -> Optional[float]:
        s = str(raw_val or "").strip()
        if not s:
            return None
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)", s)
        if not m:
            return None
        num = float(m.group(1))
        if num <= 0.0:
            return None
        low = s.lower()
        if "mm" in low:
            return num
        if '"' in low or "in" in low:
            return num * 25.4
        if expected_mm is not None and expected_mm > 0.0:
            err_mm = abs(num - expected_mm)
            err_in = abs(num * 25.4 - expected_mm)
            return num * 25.4 if err_in < err_mm else num
        return num

    def _inspect_canvas_dom(self) -> Dict[str, Any]:
        """Inspect Design Space Canvas Layers Panel rows and TopBar dimensions via :9222."""
        try:
            target = self._require_canvas_target()
            js = r"""(() => {
                const isVis = (el) => {
                    if (!el) return false;
                    const st = window.getComputedStyle(el);
                    if (!st || st.display === 'none' || st.visibility === 'hidden' || Number(st.opacity) === 0) return false;
                    const r = el.getBoundingClientRect();
                    return r.width > 0 && r.height > 0;
                };
                const rowSels = [
                    '[data-test-id*="Layer"][data-test-id*="Item"]',
                    '[data-test-id^="LayerItem"]',
                    '.layers-panel-list [role="listitem"]',
                    '.layers-panel-list li',
                ];
                const seen = new Set();
                const rows = [];
                for (const sel of rowSels) {
                    for (const el of Array.from(document.querySelectorAll(sel))) {
                        if (!isVis(el) || seen.has(el)) continue;
                        seen.add(el);
                        const txt = (el.innerText || el.textContent || '').trim().replace(/\s+/g, ' ');
                        const tid = el.getAttribute('data-test-id') || '';
                        const aria = el.getAttribute('aria-label') || '';
                        rows.push({
                            text: txt.slice(0, 160),
                            test_id: tid.slice(0, 120),
                            aria_label: aria.slice(0, 160),
                        });
                    }
                }
                const firstVal = (sels) => {
                    for (const sel of sels) {
                        const el = Array.from(document.querySelectorAll(sel)).find(isVis);
                        if (el) return String(el.value || el.innerText || '').trim();
                    }
                    return '';
                };
                const wVal = firstVal(['[data-test-id="TopBar-Width-Input"]', 'input[aria-label*="Width" i]']);
                const hVal = firstVal(['[data-test-id="TopBar-Height-Input"]', 'input[aria-label*="Height" i]']);
                const dlgEl = document.querySelector('[data-test-id="Dialog-Prompt-Title"]');
                const dialogTitle = (dlgEl && isVis(dlgEl)) ? (dlgEl.innerText || '').trim() : '';
                const mk = document.querySelector('[data-test-id="Canvas-MakeIt-Button"]');
                const makeItEnabled = Boolean(mk && isVis(mk) && !mk.disabled && mk.getAttribute('aria-disabled') !== 'true');
                return {
                    dom_available: true,
                    rows,
                    width_val: wVal || null,
                    height_val: hVal || null,
                    dialog_title: dialogTitle || null,
                    make_it_enabled: makeItEnabled,
                };
            })()"""
            with _CDPClient(target["ws_url"], timeout=10.0) as cdp:
                res = cdp.evaluate(js, await_promise=False, timeout=8.0)
            return res if isinstance(res, dict) else {"dom_available": False, "rows": []}
        except CricutBridgeError:
            return {"dom_available": False, "rows": []}

    def _inspect_machine_dom(self) -> Dict[str, Any]:
        """Inspect Design Space #/mat/machine panels via :9222."""
        try:
            target = self._require_canvas_target()
            js = r"""(() => {
                const isVis = (el) => {
                    if (!el) return false;
                    const st = window.getComputedStyle(el);
                    if (!st || st.display === 'none' || st.visibility === 'hidden' || Number(st.opacity) === 0) return false;
                    const r = el.getBoundingClientRect();
                    return r.width > 0 && r.height > 0;
                };
                const hasVis = (sel) => Array.from(document.querySelectorAll(sel)).some(isVis);
                const dlgEl = document.querySelector('[data-test-id="Dialog-Prompt-Title"]');
                const dialogTitle = (dlgEl && isVis(dlgEl)) ? (dlgEl.innerText || '').trim() : '';
                return {
                    dom_available: true,
                    select_material_panel_visible: hasVis('[data-test-id="SelectMaterial-Expansion-Panel"]'),
                    load_step_panel_visible: hasVis('[data-test-id="LoadStep-Expansion-Panel"]'),
                    coming_up_tool_visible: hasVis('[data-test-id="SetLoadGo-ComingUpTool-Text"]'),
                    dialog_title: dialogTitle || null,
                };
            })()"""
            with _CDPClient(target["ws_url"], timeout=10.0) as cdp:
                res = cdp.evaluate(js, await_promise=False, timeout=8.0)
            return res if isinstance(res, dict) else {"dom_available": False}
        except CricutBridgeError:
            return {"dom_available": False}

    def verify_design_space_layers(
        self,
        svg_path: Optional[Path | str] = None,
        *,
        expected_layers: Optional[int] = None,
        expected_pen: Optional[int] = None,
        expected_mats: Optional[int] = None,
        expected_w_mm: Optional[float] = None,
        expected_h_mm: Optional[float] = None,
        expected_layer_names: Optional[List[str]] = None,
        cut_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Verify Design Space layer count, order, Pen pairing, and mats against SVG expectations."""
        resolved_svg_path: Optional[str] = None
        distinct_cut_hexes_count: Optional[int] = None
        svg_layers_count: Optional[int] = None
        svg_palette_locked = False
        if svg_path is not None:
            p = Path(svg_path).expanduser().resolve()
            if not p.is_file():
                raise FileNotFoundError(f"SVG file not found: {p}")
            resolved_svg_path = str(p)
            svg_text = p.read_text(encoding="utf-8")
            svg_rep = validate_svg_design_space_import(svg_text)
            svg_layers = svg_rep.get("layers") or []
            svg_layers_count = len(svg_layers)
            svg_palette_locked = 'data-palette-locked="1"' in svg_text or "data-palette-locked='1'" in svg_text
            if expected_layers is None:
                expected_layers = svg_layers_count
            if expected_layer_names is None:
                expected_layer_names = list(svg_rep.get("expected_panel_order") or [])
            if expected_pen is None:
                expected_pen = sum(len(lyr.get("pen_ids") or []) for lyr in svg_layers)
            distinct_hexes = {lyr.get("fill_hex") for lyr in svg_layers if lyr.get("fill_hex")}
            distinct_cut_hexes_count = len(distinct_hexes)
            if expected_mats is None and distinct_cut_hexes_count > 0 and distinct_cut_hexes_count == svg_layers_count and not svg_palette_locked:
                expected_mats = distinct_cut_hexes_count
            if expected_w_mm is None or expected_h_mm is None:
                pw_mm, ph_mm = self._parse_svg_dims_mm(svg_text)
                if expected_w_mm is None:
                    expected_w_mm = pw_mm
                if expected_h_mm is None:
                    expected_h_mm = ph_mm

        state = dict(cut_state) if isinstance(cut_state, dict) else self.get_cut_state()
        phase = str(state.get("phase") or "unknown")
        modals = state.get("modals") if isinstance(state.get("modals"), dict) else {}
        controls = state.get("controls") if isinstance(state.get("controls"), dict) else {}
        mat_info = state.get("mat_info") if isinstance(state.get("mat_info"), dict) else {}
        dialog_title = modals.get("dialog_prompt_title")

        expected_summary: Dict[str, Any] = {
            "layers": expected_layers,
            "pen_count": expected_pen,
            "mats": expected_mats,
            "w_mm": expected_w_mm,
            "h_mm": expected_h_mm,
            "layer_names": list(expected_layer_names or []),
        }
        observed: Dict[str, Any] = {"phase": phase}
        mismatches: List[str] = []

        if phase == "dialog_prompt" or dialog_title:
            msg = str(dialog_title or "Design Space blocking dialog prompt active.")
            mismatches.append(f"Blocking Design Space dialog: {msg}")
            report = {
                "ok": False,
                "verified": False,
                "phase": phase,
                "verification_scope": "dialog_prompt",
                "mismatches": mismatches,
                "expected": expected_summary,
                "observed": observed,
                "cut_state": state,
            }
            self._cache_layer_verification(report, svg_path=resolved_svg_path)
            return report

        verification_scope = f"phase_{phase}"

        if phase == "canvas":
            dom = self._inspect_canvas_dom()
            if dom.get("dialog_title"):
                mismatches.append(f"Blocking Design Space dialog: {dom['dialog_title']}")
            rows = list(dom.get("rows") or [])
            observed["canvas_dom_layer_rows_found"] = len(rows)
            observed["make_it_ready"] = bool((controls.get("make_it") or {}).get("enabled") or dom.get("make_it_enabled"))

            raw_labels: List[str] = []
            extracted_ids: List[str] = []
            for row in rows:
                blob = " ".join(
                    part for part in (row.get("text"), row.get("aria_label"), row.get("test_id")) if part
                ).strip()
                if row.get("text"):
                    raw_labels.append(str(row["text"]))
                for m_id in re.findall(r"\b(L\d{2}_[A-Za-z0-9_.-]+)", blob):
                    if not extracted_ids or extracted_ids[-1] != m_id:
                        extracted_ids.append(m_id)

            # Filter out _Cut / _Pen_* child sub-rows when their parent *_PenGroup is present
            pen_group_bases = {
                eid[: -len("_PenGroup")] for eid in extracted_ids if eid.endswith("_PenGroup")
            }
            top_level_ids: List[str] = []
            for eid in extracted_ids:
                is_child_of_pengroup = any(
                    eid == f"{base}_Cut" or eid.startswith(f"{base}_Pen_")
                    for base in pen_group_bases
                )
                if not is_child_of_pengroup and eid not in top_level_ids:
                    top_level_ids.append(eid)

            observed["observed_layer_names"] = top_level_ids or raw_labels
            if rows:
                verification_scope = "canvas_layers_panel"
                if top_level_ids:
                    if expected_layers is not None and len(top_level_ids) != int(expected_layers):
                        mismatches.append(
                            f"Canvas layer count mismatch: expected {int(expected_layers)}, observed {len(top_level_ids)} ({top_level_ids})."
                        )
                    if expected_layer_names and top_level_ids != list(expected_layer_names):
                        mismatches.append(
                            f"Canvas layer order mismatch: expected {list(expected_layer_names)}, observed {top_level_ids}."
                        )
                elif expected_layers is not None and not expected_pen and len(rows) != int(expected_layers):
                    mismatches.append(
                        f"Canvas layer row count mismatch: expected {int(expected_layers)}, observed {len(rows)}."
                    )
                if expected_pen is not None and int(expected_pen) > 0:
                    has_pen_evidence = any(
                        ("_Pen_" in lbl or "_PenGroup" in lbl or re.search(r"\b(?:draw|pen)\b", lbl, re.IGNORECASE))
                        for lbl in (extracted_ids + raw_labels)
                    )
                    all_op_labeled = all(
                        re.search(r"\b(?:cut|draw|pen|attach)\b", lbl, re.IGNORECASE)
                        for lbl in raw_labels
                    ) if raw_labels else False
                    if all_op_labeled and not has_pen_evidence:
                        mismatches.append(
                            f"Expected {int(expected_pen)} Pen operation(s), but none found in Canvas Layers Panel."
                        )
            else:
                verification_scope = "canvas_dom_partial"

            obs_w_mm = self._parse_dim_input_mm(dom.get("width_val"), expected_w_mm)
            obs_h_mm = self._parse_dim_input_mm(dom.get("height_val"), expected_h_mm)
            if obs_w_mm is not None or obs_h_mm is not None:
                observed["observed_dims_mm"] = {"w_mm": obs_w_mm, "h_mm": obs_h_mm}
            if expected_w_mm is not None and obs_w_mm is not None:
                tol_w = max(1.5, float(expected_w_mm) * 0.03)
                if abs(obs_w_mm - float(expected_w_mm)) > tol_w:
                    mismatches.append(
                        f"Canvas width mismatch: expected {float(expected_w_mm):.2f} mm, observed {obs_w_mm:.2f} mm."
                    )
            if expected_h_mm is not None and obs_h_mm is not None:
                tol_h = max(1.5, float(expected_h_mm) * 0.03)
                if abs(obs_h_mm - float(expected_h_mm)) > tol_h:
                    mismatches.append(
                        f"Canvas height mismatch: expected {float(expected_h_mm):.2f} mm, observed {obs_h_mm:.2f} mm."
                    )

        elif phase == "mat_preview":
            verification_scope = "mat_preview_summary"
            mats = list(mat_info.get("mats") or [])
            visible_mat_count = int(mat_info.get("visible_mat_count") or len(mats))
            observed_pen_mats = sum(1 for m in mats if isinstance(m, dict) and m.get("has_pen"))
            observed_cut_mats = sum(1 for m in mats if isinstance(m, dict) and m.get("has_cut"))
            observed.update({
                "visible_mat_count": visible_mat_count,
                "observed_pen_mats": observed_pen_mats,
                "observed_cut_mats": observed_cut_mats,
                "mats": mats,
            })
            if visible_mat_count <= 0:
                mismatches.append("Mat Preview shows 0 visible mats.")
            if expected_mats is not None and visible_mat_count != int(expected_mats):
                mismatches.append(
                    f"Mat count mismatch on Mat Preview: expected {int(expected_mats)}, observed {visible_mat_count}."
                )
            if expected_pen is not None:
                if int(expected_pen) > 0 and observed_pen_mats == 0:
                    mismatches.append(
                        f"Expected {int(expected_pen)} Pen operation(s), but Mat Preview shows 0 mats with Pen."
                    )
                elif int(expected_pen) == 0 and observed_pen_mats > 0:
                    mismatches.append(
                        f"Expected 0 Pen operations, but Mat Preview shows {observed_pen_mats} mat(s) with Pen."
                    )
            if expected_layers is not None and int(expected_layers) > 0 and visible_mat_count > 0 and observed_cut_mats == 0:
                mismatches.append("Mat Preview shows 0 mats with Cut operations.")

            cached = self._get_cached_layer_verification(resolved_svg_path)
            if cached and cached.get("phase") == "canvas":
                observed["cached_canvas_verification"] = cached.get("observed")
                if not cached.get("ok"):
                    for mm in (cached.get("mismatches") or ["Pre-Make-It Canvas layer verification failed."]):
                        if mm not in mismatches:
                            mismatches.append(mm)

        elif phase in ("select_material", "cutting", "tool_change_required"):
            verification_scope = "mat_machine_active"
            dom = self._inspect_machine_dom()
            if dom.get("dialog_title"):
                mismatches.append(f"Blocking Design Space dialog: {dom['dialog_title']}")
            has_machine_panel = bool(
                dom.get("select_material_panel_visible")
                or dom.get("load_step_panel_visible")
                or dom.get("coming_up_tool_visible")
                or state.get("selected_material")
                or state.get("tool_prompt_text")
                or (controls.get("go") or {}).get("visible")
                or (controls.get("unload") or {}).get("visible")
                or (controls.get("next_mat") or {}).get("visible")
                or (controls.get("finish") or {}).get("visible")
            )
            observed.update({
                "select_material_panel_visible": bool(dom.get("select_material_panel_visible")),
                "load_step_panel_visible": bool(dom.get("load_step_panel_visible")),
                "coming_up_tool_visible": bool(dom.get("coming_up_tool_visible")),
                "selected_material": state.get("selected_material"),
                "machine_panel_active": has_machine_panel,
            })
            if not has_machine_panel:
                mismatches.append("Active machine panel is not visible on #/mat/machine.")

            cached = self._get_cached_layer_verification(resolved_svg_path)
            observed["reconciled_from_cache"] = cached is not None
            if cached is not None:
                observed["cached_snapshot"] = {
                    "phase": cached.get("phase"),
                    "verification_scope": cached.get("verification_scope"),
                    "ok": bool(cached.get("ok")),
                    "observed": cached.get("observed"),
                }
                if not cached.get("ok"):
                    for mm in (cached.get("mismatches") or ["Cached pre-Make-It layer verification failed."]):
                        if mm not in mismatches:
                            mismatches.append(mm)

        else:
            cached = self._get_cached_layer_verification(resolved_svg_path)
            observed["reconciled_from_cache"] = cached is not None
            if phase == "unknown":
                mismatches.append("Design Space is in phase 'unknown'; navigate to Canvas or Mat Preview to verify layers.")
            elif cached is None:
                mismatches.append(f"Cannot verify Design Space layers directly while modal/phase '{phase}' is active.")
            elif not cached.get("ok"):
                for mm in (cached.get("mismatches") or [f"Cached layer verification failed before phase '{phase}'."]):
                    if mm not in mismatches:
                        mismatches.append(mm)

        ok = len(mismatches) == 0
        report = {
            "ok": ok,
            "verified": ok,
            "phase": phase,
            "verification_scope": verification_scope,
            "mismatches": mismatches,
            "expected": expected_summary,
            "observed": observed,
            "cut_state": state,
        }
        if phase in ("canvas", "mat_preview") or not ok:
            self._cache_layer_verification(report, svg_path=resolved_svg_path)
        return report

    def send_svg(
        self,
        svg_path: Path | str,
        auto_make: bool = True,
        material_query: str = "Medium Cardstock",
        reset_canvas: bool = True,
        normalize_joy_pens: bool = True,
    ) -> Dict[str, Any]:
        """Send an SVG 1:1 mm into Design Space via window.ipcBridge.addSvgToCanvas (NEVER clicks Go)."""
        path = Path(svg_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"SVG file not found: {path}")
        raw_svg = path.read_text(encoding="utf-8")
        svg_text = ensure_cricut_svg_schema(raw_svg)
        schema_upgraded = svg_text != raw_svg
        pen_mapping: Dict[str, Dict[str, str]] = {}
        if normalize_joy_pens:
            svg_text, pen_mapping = normalize_joy_xtra_pens(svg_text)

        target = self._require_canvas_target()
        timings: Dict[str, float] = {}
        t0 = time.monotonic()
        if reset_canvas:
            self._clear_cached_layer_verification()

        layer_verification: Optional[Dict[str, Any]] = None

        with _CDPClient(target["ws_url"], timeout=30.0) as cdp:
            reset_result: Any = None
            if reset_canvas:
                reset_result = self._reset_canvas_in_session(cdp)
                timings["reset_canvas_s"] = float(reset_result.get("settled_s", 0.0))

            # Inject SVG via window.ipcBridge.addSvgToCanvas (processes xmlns:cricut with processCricutAttributes: true!)
            t_add = time.monotonic()
            svg_json = json.dumps(svg_text)
            add_js = f"""(async () => {{
                const b = window.ipcBridge;
                if (!b || typeof b.addSvgToCanvas !== 'function') {{
                    throw new Error('window.ipcBridge.addSvgToCanvas is not available');
                }}
                const svg = {svg_json};
                const res = await b.addSvgToCanvas('AddSvgToCanvas', {{ svg, showSaveToast: false }});
                return {{ ok: true, result: res ?? null }};
            }})()"""
            add_result = cdp.evaluate(add_js, await_promise=True, timeout=30.0)
            timings["add_svg_s"] = round(time.monotonic() - t_add, 3)

            # Wait for Canvas-MakeIt-Button to become enabled (confirms WASM import finished!)
            make_ready = False
            ready_deadline = time.monotonic() + 15.0
            while time.monotonic() < ready_deadline:
                chk = cdp.evaluate(
                    """(() => {
                        const btn = document.querySelector('[data-test-id="Canvas-MakeIt-Button"]');
                        if (!btn) return false;
                        const st = window.getComputedStyle(btn);
                        const vis = st.display !== 'none' && st.visibility !== 'hidden';
                        const en = !btn.disabled && btn.getAttribute('aria-disabled') !== 'true';
                        return vis && en;
                    })()""",
                    await_promise=False,
                    timeout=5.0,
                )
                if chk:
                    make_ready = True
                    break
                time.sleep(0.15)
            timings["canvas_ready_s"] = round(time.monotonic() - t_add, 3)

            make_clicked = False
            mat_modal_handled = False
            mat_preview_ready = False
            incompat_error: Optional[str] = None
            if not make_ready:
                incompat_error = "Timed out waiting for SVG to render on Design Space Canvas (Make It stayed disabled)."
            else:
                layer_verification = self.verify_design_space_layers(svg_path=path)
                if not layer_verification.get("ok"):
                    incompat_error = "; ".join(
                        layer_verification.get("mismatches") or ["Canvas layer verification failed."]
                    )
                elif auto_make:
                    t_make = time.monotonic()
                    time.sleep(0.35)
                    cdp.evaluate(
                        "document.querySelector('[data-test-id=\"Canvas-MakeIt-Button\"]')?.click()",
                        await_promise=False,
                        timeout=5.0,
                    )
                    make_clicked = True

                    # Wait up to 15s for MatTypeModal (On Mat -> Confirm) and settled Mat Preview
                    modal_deadline = time.monotonic() + 15.0
                    while time.monotonic() < modal_deadline:
                        step = cdp.evaluate(
                            """(() => {
                                const isVis = (el) => {
                                    if (!el) return false;
                                    const s = window.getComputedStyle(el);
                                    const r = el.getBoundingClientRect();
                                    return s.display !== 'none' && s.visibility !== 'hidden' && r.width > 0 && r.height > 0;
                                };
                                const dlg = document.querySelector('[data-test-id="Dialog-Prompt-Title"]');
                                if (isVis(dlg)) {
                                    return { phase: 'dialog_error', text: (dlg.innerText || '').trim() };
                                }
                                const contBtn = document.querySelector('[data-test-id="MatFooter-Continue-Button"]');
                                const mats = Array.from(document.querySelectorAll('[data-test-id="Mat-Control"]')).filter(isVis).length;
                                if (isVis(contBtn) && !contBtn.disabled && contBtn.getAttribute('aria-disabled') !== 'true' && mats > 0) {
                                    return { phase: 'mat_preview_ready', mats };
                                }
                                const onMat = document.querySelector('[data-test-id="MatType-ListItem-Matted"]');
                                const doneBtn = document.querySelector('[data-test-id="MatType-Done-Button"]');
                                if (isVis(onMat) || isVis(doneBtn)) {
                                    if (isVis(onMat) && doneBtn && (doneBtn.disabled || doneBtn.getAttribute('aria-disabled') === 'true')) {
                                        onMat.click();
                                        return { phase: 'mat_modal_selected_on_mat' };
                                    }
                                    if (isVis(doneBtn) && !doneBtn.disabled && doneBtn.getAttribute('aria-disabled') !== 'true') {
                                        doneBtn.click();
                                        return { phase: 'mat_modal_confirmed' };
                                    }
                                    return { phase: 'mat_modal_open' };
                                }
                                return { phase: 'waiting' };
                            })()""",
                            await_promise=False,
                            timeout=5.0,
                        )
                        phase = step.get("phase") if isinstance(step, dict) else "waiting"
                        if phase == "dialog_error":
                            incompat_error = str(step.get("text") or "Dialog prompt shown after Make It")
                            break
                        if phase == "mat_modal_confirmed":
                            mat_modal_handled = True
                        elif phase == "mat_preview_ready":
                            mat_preview_ready = True
                            break
                        time.sleep(0.25)
                    timings["make_it_s"] = round(time.monotonic() - t_make, 3)
                    if not mat_preview_ready and incompat_error is None:
                        incompat_error = "Timed out waiting for Mat Preview after clicking Make It."

        timings["total_s"] = round(time.monotonic() - t0, 3)
        cut_state = self.get_cut_state()
        if auto_make and mat_preview_ready:
            layer_verification = self.verify_design_space_layers(svg_path=path, cut_state=cut_state)
            if not layer_verification.get("ok") and incompat_error is None:
                incompat_error = "; ".join(
                    layer_verification.get("mismatches") or ["Mat Preview layer verification failed."]
                )
        elif layer_verification is None or (
            bool(layer_verification.get("ok"))
            and (incompat_error is not None or (auto_make and not mat_preview_ready))
        ):
            prev_exp = layer_verification.get("expected") if isinstance(layer_verification, dict) else {}
            prev_obs = layer_verification.get("observed") if isinstance(layer_verification, dict) else {}
            mismatches = list(layer_verification.get("mismatches") or []) if isinstance(layer_verification, dict) else []
            if incompat_error and incompat_error not in mismatches:
                mismatches.append(incompat_error)
            if not mismatches:
                mismatches.append("SVG did not reach verifiable Canvas/Mat Preview state.")
            layer_verification = {
                "ok": False,
                "verified": False,
                "phase": str(cut_state.get("phase") or "unknown"),
                "verification_scope": "send_svg_incomplete",
                "mismatches": mismatches,
                "expected": prev_exp if isinstance(prev_exp, dict) else {},
                "observed": prev_obs if isinstance(prev_obs, dict) else {},
                "cut_state": cut_state,
            }
        if isinstance(layer_verification, dict) and not layer_verification.get("ok"):
            self._cache_layer_verification(layer_verification, svg_path=str(path))

        ok = (
            (incompat_error is None)
            and make_ready
            and (not auto_make or mat_preview_ready)
            and bool(layer_verification.get("ok"))
        )
        return {
            "ok": ok,
            "error": incompat_error,
            "svg_path": str(path),
            "cricut_schema_present": CRICUT_SVG_NS in svg_text,
            "schema_upgraded": schema_upgraded,
            "joy_pen_mapping": pen_mapping,
            "reset_result": reset_result,
            "add_result": add_result,
            "make_ready": make_ready,
            "make_clicked": make_clicked,
            "mat_modal_handled": mat_modal_handled,
            "mat_preview_ready": mat_preview_ready,
            "material_query": material_query,
            "layer_verification": layer_verification,
            "timings": timings,
            "cut_state": cut_state,
        }

    def select_material_and_continue(
        self,
        material_query: str = "Medium Cardstock",
        finish: Optional[str] = None,
        weight_gsm: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Advance Mat Preview -> Continue -> search/select cardstock material (NEVER clicks Go)."""
        target = self._require_canvas_target()
        resolved_query = resolve_cricut_material_query(
            material_query=material_query,
            finish=finish,
            weight_gsm=weight_gsm,
        )
        candidates = expand_cricut_material_search_candidates(
            material_query=material_query,
            finish=finish,
            weight_gsm=weight_gsm,
        )
        search_terms: List[str] = []
        seen_terms: set[str] = set()
        for cand in candidates:
            term = re.sub(r"\s*\([^)]*\)", "", cand).strip(" -–—") or cand
            tlow = term.lower()
            if term and tlow not in seen_terms:
                seen_terms.add(tlow)
                search_terms.append(term)
        if not search_terms:
            search_terms = ["Medium Cardstock"]
        candidates_json = json.dumps(candidates)

        with _CDPClient(target["ws_url"], timeout=25.0) as cdp:
            cont_clicked = cdp.evaluate(
                """(() => {
                    const isVis = (el) => {
                        if (!el) return false;
                        const s = window.getComputedStyle(el);
                        const r = el.getBoundingClientRect();
                        return s.display !== 'none' && s.visibility !== 'hidden' && r.width > 0 && r.height > 0;
                    };
                    const sels = [
                        '[data-test-id="MatFooter-Continue-Button"]',
                        '[data-test-id="MatPreview-Continue-Button"]',
                        '[data-test-id="Continue-Button"]',
                    ];
                    for (const s of sels) {
                        const el = document.querySelector(s);
                        if (isVis(el) && !el.disabled && el.getAttribute('aria-disabled') !== 'true') {
                            el.click();
                            return s;
                        }
                    }
                    return null;
                })()""",
                await_promise=False,
                timeout=8.0,
            )

            material_selected = False
            matched_text = ""
            machine_connection_required = False
            search_submitted = False
            search_term_idx = 0
            last_search_at = 0.0
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                active_search = search_terms[min(search_term_idx, len(search_terms) - 1)]
                active_search_json = json.dumps(active_search)
                res = cdp.evaluate(
                    f"""(() => {{
                        const candidates = {candidates_json};
                        const activeSearch = {active_search_json};
                        const activeLow = activeSearch.toLowerCase();
                        const searchDone = {json.dumps(search_submitted)};
                        const isVis = (el) => {{
                            if (!el) return false;
                            const s = window.getComputedStyle(el);
                            const r = el.getBoundingClientRect();
                            return s.display !== 'none' && s.visibility !== 'hidden' && Number(s.opacity) !== 0 && r.width > 0 && r.height > 0;
                        }};
                        const findVis = (sel, root = document) => Array.from(root.querySelectorAll(sel)).find(isVis) || null;
                        const matchScore = (txt) => {{
                            const low = (txt || '').toLowerCase();
                            if (!low) return null;
                            for (let i = 0; i < candidates.length; i++) {{
                                if (low === candidates[i].toLowerCase()) return {{ exact: 0, idx: i, len: txt.length }};
                            }}
                            for (let i = 0; i < candidates.length; i++) {{
                                if (low.includes(candidates[i].toLowerCase())) return {{ exact: 1, idx: i, len: txt.length }};
                            }}
                            return null;
                        }};
                        const cmpMatch = (a, b) => (a.score.exact - b.score.exact) || (a.score.idx - b.score.idx) || (a.score.len - b.score.len);

                        // 1) Check ONLY the blocking ForceConnectModal (never the top-bar machine dropdown!)
                        const modalClose = findVis('[data-test-id="MachineConnectionModal-Close-Button"]');
                        const forceModal = findVis('.selected-machine-modal');
                        if (modalClose || forceModal) {{
                            const root = (forceModal && forceModal.closest('.selected-machine-modal, .modal-content')) || document;
                            const stEl = findVis('[data-test-id="SelectedMachine-Connection-State"]', root);
                            const st = (stEl?.innerText || '').trim();
                            const stLow = st.toLowerCase();
                            const isTransient = stLow.includes('connecting') || stLow.includes('searching') || stLow === 'connected';
                            const connBtn = findVis('[data-test-id="SelectedMachine-Button"]', root);
                            const connBtnReady = Boolean(connBtn && !connBtn.disabled && connBtn.getAttribute('aria-disabled') !== 'true');
                            if (!isTransient && (st || connBtnReady)) {{
                                return {{ selected: false, machine_connect: true, text: st || 'Machine connection required' }};
                            }}
                            return {{ selected: false, step: 'connecting', text: st }};
                        }}

                        // 2) If Browse All Materials modal is open: search & select matching material-row
                        const browseContainer = findVis('[data-test-id="Browse-Material-Container"]');
                        const searchInput = findVis('[data-test-id="BrowseMaterials-Search-Input"]');
                        if (browseContainer || searchInput) {{
                            if (searchInput && (!searchDone || (searchInput.value || '').trim().toLowerCase() !== activeLow)) {{
                                const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value')?.set;
                                if (setter) setter.call(searchInput, activeSearch);
                                else searchInput.value = activeSearch;
                                searchInput.dispatchEvent(new Event('input', {{ bubbles: true }}));
                                searchInput.dispatchEvent(new Event('change', {{ bubbles: true }}));
                                const searchBtn = findVis('[data-test-id="BrowseMaterials-Search-Button"]');
                                if (searchBtn) searchBtn.click();
                                return {{ selected: false, step: 'submitted_search' }};
                            }}
                            const rows = Array.from(document.querySelectorAll('material-row .material-group__row')).filter(isVis);
                            const matches = rows
                                .map((el) => {{
                                    const nameEl = el.querySelector('.material-group__row__name');
                                    const txt = (nameEl?.innerText || el.innerText || '').trim().replace(/\\s+/g, ' ');
                                    return {{ el, txt, score: matchScore(txt) }};
                                }})
                                .filter((r) => r.txt && r.score !== null)
                                .sort(cmpMatch);
                            if (matches.length) {{
                                matches[0].el.click();
                                return {{ selected: true, needs_done: true, text: matches[0].txt, step: 'browse_row_match' }};
                            }}
                            return {{ selected: false, step: 'waiting_search_results', row_count: rows.length }};
                        }}

                        // 3) Check if Set Base Material panel already has a requested candidate selected
                        const selPanel = findVis('[data-test-id="SelectMaterial-Expansion-Panel"]');
                        const selTxt = (selPanel?.innerText || '').trim().replace(/\\s+/g, ' ');
                        const alreadyMatch = selTxt.match(/Base Material set to:\\s*(.+)$/i);
                        if (alreadyMatch && matchScore(alreadyMatch[1].trim()) !== null) {{
                            return {{ selected: true, needs_done: false, text: alreadyMatch[1].trim(), step: 'already_selected' }};
                        }}

                        // 4) Check Popular / Bookmarked material cards on Set Base Material panel
                        const cards = Array.from(document.querySelectorAll('[data-test-id="SelectMaterial-Card-Div"]')).filter(isVis);
                        const cardMatches = cards
                            .map((el) => {{
                                const titleEl = el.querySelector('[data-test-id="SelectMaterial-Card-Title"]');
                                const txt = (titleEl?.innerText || el.innerText || '').trim().replace(/\\s+/g, ' ');
                                return {{ el, txt, score: matchScore(txt) }};
                            }})
                            .filter((c) => c.txt && c.score !== null)
                            .sort(cmpMatch);
                        if (cardMatches.length) {{
                            cardMatches[0].el.click();
                            return {{ selected: true, needs_done: false, text: cardMatches[0].txt, step: 'card_match' }};
                        }}

                        // 5) Not in popular cards -> open Browse All Materials modal
                        const browseLink = findVis('[data-test-id="BrowseAllMaterials-Link-Div"]');
                        if (browseLink) {{
                            browseLink.click();
                            return {{ selected: false, step: 'opened_browse' }};
                        }}

                        return {{ selected: false, step: 'waiting' }};
                    }})()""",
                    await_promise=False,
                    timeout=8.0,
                )
                if isinstance(res, dict) and res.get("step") == "submitted_search":
                    search_submitted = True
                    last_search_at = time.monotonic()
                elif (
                    isinstance(res, dict)
                    and res.get("step") == "waiting_search_results"
                    and search_submitted
                    and (time.monotonic() - last_search_at) >= 1.5
                    and search_term_idx + 1 < len(search_terms)
                ):
                    search_term_idx += 1
                    search_submitted = False
                if isinstance(res, dict) and res.get("machine_connect"):
                    machine_connection_required = True
                    matched_text = str(res.get("text") or "Machine not connected")
                    break
                if isinstance(res, dict) and res.get("selected"):
                    material_selected = True
                    matched_text = str(res.get("text") or "")
                    if res.get("needs_done"):
                        time.sleep(0.25)
                        cdp.evaluate(
                            """(() => {
                                const isVis = (el) => {
                                    if (!el) return false;
                                    const s = window.getComputedStyle(el);
                                    const r = el.getBoundingClientRect();
                                    return s.display !== 'none' && s.visibility !== 'hidden' && r.width > 0 && r.height > 0;
                                };
                                const doneBtn = Array.from(document.querySelectorAll('[data-test-id="MatFooter-Done-Button"]')).find(isVis);
                                if (doneBtn && !doneBtn.disabled && doneBtn.getAttribute('aria-disabled') !== 'true') {
                                    doneBtn.click();
                                    return true;
                                }
                                return false;
                            })()""",
                            await_promise=False,
                            timeout=5.0,
                        )
                    time.sleep(0.45)
                    break
                time.sleep(0.35)

        cut_state = self.get_cut_state()
        sel_mat = str(cut_state.get("selected_material") or "").strip()
        if sel_mat and not matched_text:
            matched_text = sel_mat
        cand_lows = [c.lower() for c in candidates]
        verify_target = (sel_mat or matched_text).lower()
        material_verified = bool(
            material_selected
            and verify_target
            and any(cl in verify_target or verify_target == cl for cl in cand_lows)
            and cut_state.get("phase") != "browse_materials"
        )
        return {
            "ok": bool(material_selected),
            "continue_clicked": cont_clicked,
            "material_query": resolved_query,
            "search_candidates": candidates,
            "material_selected": material_selected,
            "material_verified": material_verified,
            "machine_connection_required": machine_connection_required,
            "matched_text": matched_text,
            "cut_state": cut_state,
        }

    def trigger_mat_action(
        self,
        action: str,
        *,
        confirmed_by_user: bool = False,
        mat_readiness_confirmed: bool = False,
        readiness_checklist: Optional[Dict[str, bool]] = None,
    ) -> Dict[str, Any]:
        """Execute an explicit user-confirmed per-mat action: go | unload | next_mat | finish."""
        act = str(action or "").strip().lower()
        if act not in ALLOWED_MAT_ACTIONS:
            raise ValueError(
                f"Invalid mat action {action!r}; must be one of {sorted(ALLOWED_MAT_ACTIONS)}."
            )

        if act == "go":
            if confirmed_by_user is not True or mat_readiness_confirmed is not True:
                raise CricutConfirmationRequiredError(
                    "Physical Go requires explicit human confirmation (confirmed_by_user=True and mat_readiness_confirmed=True)."
                )
            if readiness_checklist is not None:
                if not isinstance(readiness_checklist, dict):
                    raise CricutConfirmationRequiredError(
                        "readiness_checklist must be a dict with mat_loaded=True, tool_clamped=True, area_clear=True."
                    )
                missing_flags = [
                    k for k in REQUIRED_READINESS_CHECKLIST_KEYS
                    if readiness_checklist.get(k) is not True
                ]
                if missing_flags:
                    raise CricutConfirmationRequiredError(
                        f"Physical Go blocked: readiness_checklist requires {', '.join(missing_flags)} to be True."
                    )

            cut_state = self.get_cut_state()
            phase = str(cut_state.get("phase") or "unknown")
            modals = cut_state.get("modals") if isinstance(cut_state.get("modals"), dict) else {}
            controls = cut_state.get("controls") if isinstance(cut_state.get("controls"), dict) else {}
            route_hash = str((cut_state.get("route") or {}).get("hash") or "")

            if phase in ("dialog_prompt", "machine_connect", "browse_materials", "mat_type_modal"):
                raise CricutSafetyBlockError(
                    f"Physical Go blocked by active Design Space modal/phase '{phase}'."
                )
            if (
                modals.get("dialog_prompt_title")
                or modals.get("machine_connect_visible")
                or modals.get("browse_materials_visible")
                or modals.get("mat_type_visible")
            ):
                raise CricutSafetyBlockError("Physical Go blocked by an open Design Space modal.")
            if ("/mat/machine" in route_hash or phase == "select_material") and not cut_state.get("selected_material"):
                raise CricutSafetyBlockError(
                    "Physical Go blocked: base material is not selected on /mat/machine."
                )
            if not bool((controls.get("go") or {}).get("enabled")):
                raise CricutSafetyBlockError(
                    "Physical Go blocked: Design Space Go button is disabled or not visible."
                )
            cached_lv = self._get_cached_layer_verification()
            if cached_lv is not None and not cached_lv.get("ok"):
                raise CricutSafetyBlockError(
                    "Physical Go blocked: Design Space layer verification failed."
                )

        selector_map = {
            "go": [
                '[data-test-id="ToolChangeModal-Go-Button"]',
                '[data-test-id="MatFooter-Go-Button"]',
                '[e2e="MatFooter-Go-Button"]',
            ],
            "unload": [
                '[data-test-id="MatFooter-Unload-Button"]',
                '[data-test-id="ExtraPassModal-Unload-Button"]',
            ],
            "next_mat": ['[data-test-id="MatFooter-NextLoad-Button"]'],
            "finish": ['[data-test-id="MatFooter-Finish-Button"]'],
        }
        sels_json = json.dumps(selector_map[act])
        target = self._require_canvas_target()

        with _CDPClient(target["ws_url"], timeout=15.0) as cdp:
            res = cdp.evaluate(
                f"""(() => {{
                    const sels = {sels_json};
                    const isVis = (el) => {{
                        if (!el) return false;
                        const s = window.getComputedStyle(el);
                        const r = el.getBoundingClientRect();
                        return s.display !== 'none' && s.visibility !== 'hidden' && r.width > 0 && r.height > 0;
                    }};
                    for (const sel of sels) {{
                        const els = Array.from(document.querySelectorAll(sel)).filter(isVis);
                        if (!els.length) continue;
                        const el = els[0];
                        const disabled = Boolean(el.disabled) || (el.getAttribute('aria-disabled') || '').toLowerCase() === 'true';
                        if (disabled) {{
                            return {{ clicked: false, reason: 'disabled', selector: sel }};
                        }}
                        el.click();
                        return {{ clicked: true, selector: sel, text: (el.innerText || '').trim().slice(0, 80) }};
                    }}
                    return {{ clicked: false, reason: 'not_visible', selector: null }};
                }})()""",
                await_promise=False,
                timeout=8.0,
            )

        time.sleep(0.25)
        clicked = bool(isinstance(res, dict) and res.get("clicked"))
        return {
            "ok": clicked,
            "action": act,
            "result": res,
            "cut_state": self.get_cut_state(),
        }


# =============================================================================
# Module-Level Public Session API
# =============================================================================


def get_bridge_status(port: int = DEFAULT_CDP_PORT) -> Dict[str, Any]:
    """Probe Design Space running status, CDP port availability, active machine, and CANVAS target."""
    return CricutDesignSpaceBridge(port=port).get_status()


def launch_bridge_mode(
    port: int = DEFAULT_CDP_PORT,
    relaunch_if_running: bool = False,
    wait_timeout_s: float = 30.0,
) -> Dict[str, Any]:
    """Launch (or gracefully relaunch) Cricut Design Space with --remote-debugging-port=<port>."""
    return CricutDesignSpaceBridge(port=port).launch_bridge_mode(
        relaunch_if_running=relaunch_if_running,
        wait_timeout_s=wait_timeout_s,
    )


def send_svg_to_design_space(
    svg_path: Path | str,
    auto_make: bool = True,
    material_query: str = "Medium Cardstock",
    port: int = DEFAULT_CDP_PORT,
    reset_canvas: bool = True,
    normalize_joy_pens: bool = True,
) -> Dict[str, Any]:
    """Reset canvas, inject SVG 1:1 mm via window.ipcBridge.addSvgToCanvas, and optionally click Make It (never Go)."""
    return CricutDesignSpaceBridge(port=port).send_svg(
        svg_path=svg_path,
        auto_make=auto_make,
        material_query=material_query,
        reset_canvas=reset_canvas,
        normalize_joy_pens=normalize_joy_pens,
    )


def get_cut_state(port: int = DEFAULT_CDP_PORT) -> Dict[str, Any]:
    """Return live Design Space route, Mat Preview/Footer controls, active mat, machine connection, and tool prompts."""
    return CricutDesignSpaceBridge(port=port).get_cut_state()


def select_material_and_continue(
    material_query: str = "Medium Cardstock",
    port: int = DEFAULT_CDP_PORT,
    finish: Optional[str] = None,
    weight_gsm: Optional[float] = None,
) -> Dict[str, Any]:
    """Advance Mat Preview -> Continue -> search/select cardstock material (never clicks Go)."""
    return CricutDesignSpaceBridge(port=port).select_material_and_continue(
        material_query=material_query,
        finish=finish,
        weight_gsm=weight_gsm,
    )


def verify_design_space_layers(
    svg_path: Optional[Path | str] = None,
    *,
    expected_layers: Optional[int] = None,
    expected_pen: Optional[int] = None,
    expected_mats: Optional[int] = None,
    expected_w_mm: Optional[float] = None,
    expected_h_mm: Optional[float] = None,
    expected_layer_names: Optional[List[str]] = None,
    port: int = DEFAULT_CDP_PORT,
) -> Dict[str, Any]:
    """Verify Design Space Canvas/Mat-Preview/Mat-Machine layer consistency against SVG expectations."""
    return CricutDesignSpaceBridge(port=port).verify_design_space_layers(
        svg_path=svg_path,
        expected_layers=expected_layers,
        expected_pen=expected_pen,
        expected_mats=expected_mats,
        expected_w_mm=expected_w_mm,
        expected_h_mm=expected_h_mm,
        expected_layer_names=expected_layer_names,
    )


def trigger_mat_action(
    action: str,
    port: int = DEFAULT_CDP_PORT,
    *,
    confirmed_by_user: bool = False,
    mat_readiness_confirmed: bool = False,
    readiness_checklist: Optional[Dict[str, bool]] = None,
) -> Dict[str, Any]:
    """Explicit user-confirmed per-mat action: 'go', 'unload', 'next_mat', or 'finish'."""
    return CricutDesignSpaceBridge(port=port).trigger_mat_action(
        action=action,
        confirmed_by_user=confirmed_by_user,
        mat_readiness_confirmed=mat_readiness_confirmed,
        readiness_checklist=readiness_checklist,
    )
