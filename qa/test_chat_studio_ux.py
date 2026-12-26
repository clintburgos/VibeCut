"""End-to-end tests for the Chat-First Studio Assistant UX, staged checkpoints, and UI invariants.

Run offline deterministic suite:
    .venv/bin/python3 -u qa/test_chat_studio_ux.py
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest.mock
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from server import app as server_app


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_sse(raw_text: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s or s.startswith(":"):
            continue
        if s.startswith("data:"):
            payload = s[len("data:"):].strip()
            if payload:
                events.append(json.loads(payload))
    return events


def _post_stage_sse(client: TestClient, url: str, body: Dict[str, Any], label: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    resp = client.post(url, json=body)
    assert resp.status_code == 200, f"[{label}] Expected HTTP 200 from {url}, got {resp.status_code}: {resp.text[:400]}"
    events = _parse_sse(resp.text)
    assert events, f"[{label}] SSE stream emitted zero events."
    errors = [e for e in events if e.get("type") == "error"]
    assert not errors, f"[{label}] SSE stream emitted error(s): {errors}"
    completes = [e for e in events if e.get("type") == "complete"]
    assert completes, f"[{label}] Missing terminal complete event; saw {[e.get('type') for e in events]}"
    return events, completes[-1]


def _make_sample_png_bytes() -> bytes:
    im = Image.new("RGB", (320, 420), (27, 42, 74))
    draw = ImageDraw.Draw(im)
    draw.ellipse([70, 45, 250, 225], fill=(246, 241, 227))
    draw.polygon([(160, 120), (65, 340), (255, 340)], fill=(27, 67, 44))
    draw.rectangle([140, 340, 180, 400], fill=(78, 43, 24))
    draw.ellipse([135, 220, 185, 270], fill=(200, 35, 44))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_static_and_node_ui_contracts(client: TestClient) -> None:
    """Verify '/' serves chat-first atelier HTML and preserves all smoke_test UI/Node VM invariants."""
    r_home = client.get("/")
    assert r_home.status_code == 200, f"GET / returned {r_home.status_code}"
    html = r_home.text
    for needle in (
        'id="chat-form"',
        'id="chat-input"',
        'id="studio-controls-drawer"',
        'id="preview-3d-iframe"',
        'styles.css?v=20261226a',
        'app.js?v=20261226a',
        'id="style-profile-field"',
        'id="font-style-select"',
        'id="lettering-mode-field"',
        'atelier-main--minimal',
        'atelier-main--no-stage',
        'atelier-main--no-sidebar',
        'id="sidebar-apply-bar"',
        'id="toggle-show-all-controls-btn"',
        'id="stage-hero-objects-bar"',
        'id="stage-build-cut-btn"',
        'id="palette-locked-pill"',
        'data-preview-tab="25d"',
        'data-preview-tab="blueprint"',
        'data-preview-tab="export"',
        'id="lt-view-mode-cluster"',
        'id="t0-paper-diorama"',
        'id="t0-diorama-light-toggle"',
        'id="chat-thread-toggle-btn"',
        'id="lt-warm-toggle-btn"',
        'id="lt-inspect-menu-btn"',
        'id="lt-inspect-menu"',
        'id="assemble-depth-disclosure"',
        'id="assemble-jig-disclosure"',
        'id="cut-stash-disclosure"',
        'id="maker-ergonomics-drawer-mount"',
        'id="maker-heirloom-drawer-mount"',
        "Turn an idea into layered cuttable paper.",
        "Christmas Eve Fireplace",
        "Nutcracker &amp; Pine Tree",
        "Winter Cardinal Wreath",
        "Snowy Cabin Aurora",
    ):
        assert needle in html, f"Home HTML missing expected element/copy: {needle!r}"

    # Verify calm 3-phase structure & integrated Preview 3D + Drawer Maker Mounts
    # Verify smoke_test static regex assertions on web/index.html & web/styles.css & web/app.js
    idx_txt = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    app_txt = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    css_txt = (ROOT / "web" / "styles.css").read_text(encoding="utf-8")

    for removed_clutter in ('id="boot-3d-rig"', 'id="welcome-tactile-tokens"', 'data-preview-tab="3d"', 'data-preview-tab="bom"', "01 Look", "03 Stash", "05 Mat"):
        assert removed_clutter not in idx_txt, f"Rejected cockpit markup still present in index.html: {removed_clutter!r}"
    p25d_m = re.search(r'id="preview-panel-25d"[\s\S]*?id="preview-panel-blueprint"', idx_txt)
    assert p25d_m is not None and 'id="preview-3d-iframe"' in p25d_m.group(0), "Expected #preview-3d-iframe integrated inside #preview-panel-25d"
    drawer_m = re.search(r'id="studio-controls-drawer"[\s\S]*?</aside>', idx_txt)
    assert drawer_m is not None
    assert 'id="maker-ergonomics-drawer-mount"' in drawer_m.group(0)
    assert 'id="maker-heirloom-drawer-mount"' in drawer_m.group(0)

    assert re.search(r'<button[^>]*data-requires-frame="true"[^>]*data-edit-prompt="Add 4-corner mandala lace"', idx_txt)
    assert re.search(r'<button[^>]*data-min-layers="9"[^>]*data-edit-prompt="Simplify to 8 layers"', idx_txt)
    assert ".saved-projects-strip" in css_txt and "position: sticky" in css_txt and "top: var(--topbar-h" in css_txt
    assert ".finish-badge--glitter" in css_txt and ".palette-lock-pill" in css_txt
    assert "function createFinishBadge" in app_txt and "palette_finishes" in app_txt and "palette_locked" in app_txt
    assert "function updateQuickEditPills" in app_txt and "requiresFrame" in app_txt and "pill.dataset.minLayers" in app_txt and "layersOk" in app_txt
    assert "function clearOptimizedPrompt" in app_txt and app_txt.count("clearOptimizedPrompt(") >= 2 and app_txt.count("clearOptimizedPrompt") >= 8

    lp_m = re.search(r"async function loadProjectById\([^)]*\)\s*\{[\s\S]{0,900}", app_txt)
    assert lp_m is not None
    lp_body = lp_m.group(0)
    assert "state.selectedSampleId = null" in lp_body and "renderSamplesGrid()" in lp_body and "clearUploadedFile(false)" in lp_body

    # Verify zero duplicate <img> thumbnails in appendStageMockupCard() & renderArtifactFlipStrip()
    mockup_fn_m = re.search(r"function appendStageMockupCard\([\s\S]*?\n  \}\n", app_txt)
    assert mockup_fn_m is not None, "Missing appendStageMockupCard in web/app.js"
    mockup_fn = mockup_fn_m.group(0)
    for forbidden in ('createElement("img")', "createElement('img')", "<img", "mockup-media-single", "mockup-media-pair"):
        assert forbidden not in mockup_fn, f"Duplicate media markup {forbidden!r} found in appendStageMockupCard()"
    assert "chat-stage-receipt" in mockup_fn

    flip_fn_m = re.search(r"function renderArtifactFlipStrip\([\s\S]*?\n  \}\n", app_txt)
    assert flip_fn_m is not None, "Missing renderArtifactFlipStrip in web/app.js"
    flip_fn = flip_fn_m.group(0)
    for forbidden in ('createElement("img")', "createElement('img')", "<img"):
        assert forbidden not in flip_fn, f"Duplicate thumbnail {forbidden!r} found in renderArtifactFlipStrip()"

    assert client.get("/styles.css").status_code == 200
    assert client.get("/app.js").status_code == 200
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/generate").status_code == 405
    assert client.post("/api/nonexistent").status_code == 404

    # Node VM behavioral smoke check (converter preservation, editPromptInput reset, selectSample reset,
    # stale optimizeSeq invalidation, sticky topbar ResizeObserver, FastAPI 422 array formatting)
    node_script = r"""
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
    closest: () => null,
    querySelectorAll: () => [], querySelector: () => null, focus: () => {}, select: () => {},
    get innerHTML() { return el._innerHTML; },
    set innerHTML(v) { el._innerHTML = v; el.children = []; if (tag === "select") { el.options = []; el.value = ""; } },
  };
  return el;
}
function seedSelect(el, vals) {
  vals.forEach((v) => { const o = makeEl("", "option"); o.value = v; o.textContent = v; el.appendChild(o); });
  el.value = vals[0] || "";
}
const dom = {};
const topbarEl = makeEl("topbar", "header");
topbarEl.offsetHeight = 84;
const docEl = makeEl("html", "html");
let roCb = null;
let resolveHealth, resolveOpt;
["mode-select","size-select","frame-select","filigree-select","pack-select","converter-select"].forEach((id) => {
  dom[id] = makeEl(id, "select");
});
seedSelect(dom["mode-select"], ["shadowbox_framed","photo_shadowbox","led_lightbox","diecut_cake_topper","diecut_ornament"]);
seedSelect(dom["size-select"], ["4in","5x7","6in","8x8"]);
seedSelect(dom["frame-select"], ["arch","scalloped","oval","none"]);
seedSelect(dom["filigree-select"], ["none","botanical","mandala","art_deco"]);
seedSelect(dom["pack-select"], ["Custom_72_Swatch","Coastal_Breeze","Midnight_Gold"]);
seedSelect(dom["converter-select"], ["v8_peel_hardened"]);
dom["layers-slider"] = makeEl("layers-slider", "input");
dom["layers-slider"].value = "10";

const projA = {
  project_id: "proj_aaa1111111", version: 1, layers: 10, mats: 2, pen_layers: 0, svg_kb: 100.0, est_cut_min: 12.0, est_cost_usd: 2.0,
  qa_score: "10/10", qa_overall: "PASS", qa_checks: {}, wasm_pass: true, swatches: [], edit_history: [],
  spec: { prompt: "christmas", mode: "shadowbox_framed", w_mm: 127, h_mm: 177.8, frame_shape: "arch", filigree_style: "none", pack_theme: "Custom_72_Swatch", max_layers: 10, custom_text: null, converter_id: "chroma_focal_lock" },
  files: { preview_25d: "/p.png", blueprint_png: "/b.png", explorer_html: "/e.html", cricut_svg: "/s.svg", bundle_zip: "/z.zip" },
};
const projB = { ...projA, project_id: "proj_bbb2222222", spec: { ...projA.spec, converter_id: "v8_peel_hardened" } };
const samplesResp = [
  { id: "wolf_moon_led", title: "Wolf", prompt: "8x8 wolf", mode: "led_lightbox", size_preset: "8x8", frame_shape: "arch", max_layers: 7 },
];
const ideaFireplace = makeEl("idea-fireplace", "button");
ideaFireplace.dataset = {
  ideaPrompt: "5x7 Christmas card shadow box with an arched frame, cozy glowing stone fireplace",
  ideaPreset: "5x7",
  ideaFrame: "arch",
  ideaPalette: "#1B432C,#C8232C,#F6F1E3,#D4962A,#4E2B18,#1B2A4A",
};
const ideaCardinal = makeEl("idea-cardinal", "button");
ideaCardinal.dataset = {
  ideaPrompt: "6x6 square holiday shadow box with an oval frame featuring a bright crimson cardinal",
  ideaPreset: "6in",
  ideaFrame: "oval",
  ideaPalette: "#1B2A4A,#C8232C,#1B432C,#F6F1E3,#86BEE0,#D4962A",
};
const chatTurnCalls = [];

const controlCards = ["size","mode","style_profile","frame_shape","filigree_style","layer_count","palette","custom_text","font_style","lettering_mode","enable_pen_accents","allow_multipiece_applique","adaptation_fidelity","ergonomics","heirloom"].map((k) => {
  const c = makeEl("ctrl-" + k, "section");
  c.dataset = { controlKey: k };
  c.classList.add("hidden");
  return c;
});
let optMode = "stale";
const sandbox = {
  console, setTimeout, clearTimeout, setInterval, clearInterval, URLSearchParams,
  FormData: class { append() {} },
  AbortController: class { constructor() { this.signal = {}; } abort() {} },
  ResizeObserver: class { constructor(cb) { roCb = cb; } observe() {} },
  navigator: { clipboard: { writeText: async () => {} } },
  window: { location: { hash: "", protocol: "http:" }, parent: null, addEventListener: () => {} },
  document: {
    documentElement: docEl,
    body: makeEl("body", "body"),
    execCommand: () => true,
    getElementById: (id) => (dom[id] ||= makeEl(id, id.endsWith("-select") ? "select" : "div")),
    querySelector: (sel) => (sel === ".topbar" ? topbarEl : null),
    querySelectorAll: (sel) => {
      if (sel === ".idea-card") return [ideaFireplace, ideaCardinal];
      if (sel === ".emergent-control-card[data-control-key]" || sel === "[data-control-key]") return controlCards;
      return [];
    },
    createElement: (tag) => makeEl("", tag),
    addEventListener: () => {},
  },
  fetch: async (url, opts) => {
    if (url === "/api/health") {
      await new Promise((r) => { resolveHealth = r; });
      return { ok: true, json: async () => ({ has_gemini_key: false, converters: [{ id: "v8_peel_hardened" }, { id: "chroma_focal_lock" }] }) };
    }
    if (url === "/api/samples") return { ok: true, json: async () => ({ samples: samplesResp }) };
    if (url === "/api/projects") return { ok: true, json: async () => ({ projects: [projA, projB] }) };
    if (url === "/api/projects/proj_aaa1111111") return { ok: true, json: async () => projA };
    if (url === "/api/projects/proj_bbb2222222") return { ok: true, json: async () => projB };
    if (url === "/api/projects/proj_aaa1111111/readiness" || url === "/api/projects/proj_bbb2222222/readiness") {
      return {
        ok: true,
        json: async () => ({
          ready_to_cut: true,
          qa_score: "10/10",
          qa_overall: "PASS",
          wasm_pass: true,
          layers: 10,
          mats: 2,
          est_cut_min: 12.0,
          cut_only: true,
          virtual_cricut_vm: {
            passed: true,
            trust_score: 98.0,
            error_count: 0,
            warning_count: 0,
            cut_order_ok: true,
            confetti_count: 0,
            est_cut_min: 12.0,
            top_findings: [],
          },
        }),
      };
    }
    if (url === "/api/chat/turn") {
      const body = JSON.parse(opts.body);
      chatTurnCalls.push(body);
      return {
        ok: true,
        json: async () => ({
          assistant_message: "Starter conversation launched.",
          draft_spec: body.draft_spec,
          tool_call: { tool: "none", auto_run: false, args: {} },
          quick_replies: [{ label: "Sketch concept mockup", message: "Sketch concept mockup", run_tool: "generate_concept_mockup" }],
        }),
      };
    }
    if (url === "/api/optimize-prompt") {
      if (optMode === "422") {
        return { ok: false, status: 422, json: async () => ({ detail: [{ loc: ["body", "prompt"], msg: "Field required" }] }) };
      }
      await new Promise((r) => { resolveOpt = r; });
      return { ok: true, json: async () => ({ optimized_prompt: "STALE_OPT" }) };
    }
    return { ok: true, json: async () => ({}) };
  },
};
vm.runInNewContext(code, sandbox);
(async () => {
  await new Promise((r) => setTimeout(r, 25));
  // Verify calm centered t=0 entry (stage & options drawer hidden until active craft)
  assert.ok(dom["atelier-main"].classList.contains("atelier-main--minimal"), "Initial boot should carry minimal entry layout class");
  assert.ok(dom["atelier-main"].classList.contains("atelier-main--no-stage"), "Initial boot should carry no-stage centered layout class");
  assert.ok(dom["studio-controls-drawer"].classList.contains("hidden"), "Options drawer must start hidden on entry");
  assert.ok(dom["stage-pane"].classList.contains("hidden"), "Stage pane must start hidden at t=0 centered entry");
  assert.ok(controlCards.every((c) => c.classList.contains("hidden")), "All control cards must start hidden");
  assert.strictEqual(dom["revealed-controls-count"].textContent, "0");

  assert.strictEqual(docEl._props["--topbar-h"], "84px");
  topbarEl.offsetHeight = 108;
  roCb();
  assert.strictEqual(docEl._props["--topbar-h"], "108px");
  dom["toggle-projects-btn"].dispatch("click");
  assert.strictEqual(dom["toggle-projects-btn"].getAttribute("aria-expanded"), "true");

  dom["saved-projects-list"].children[0].dispatch("click");
  await new Promise((r) => setTimeout(r, 35));
  assert.strictEqual(dom["converter-select"].value, "chroma_focal_lock");
  resolveHealth();
  await new Promise((r) => setTimeout(r, 25));
  assert.strictEqual(dom["converter-select"].value, "chroma_focal_lock");
  // Verify sidebar dirty-edit Apply bar & Reset on loaded project
  dom["frame-select"].value = "oval";
  dom["frame-select"].dispatch("change");
  assert.ok(!dom["sidebar-apply-bar"].classList.contains("hidden"), "Apply bar should appear when frame_shape becomes dirty");
  assert.ok((dom["sidebar-apply-btn"].textContent || "").includes("Resume from layers"), "Cheapest checkpoint for frame_shape must be layers");
  dom["sidebar-reset-btn"].dispatch("click");
  assert.ok(dom["sidebar-apply-bar"].classList.contains("hidden"), "Apply bar should hide after Reset");
  assert.strictEqual(dom["frame-select"].value, "arch");
  // Verify Virtual Cricut VM trust pill populated in both Export Preflight & Cut-Ready Build chat card
  const findByText = (node, needle) => {
    if (!node) return null;
    if ((node.textContent || "").includes(needle)) return node;
    for (const ch of node.children || []) {
      const hit = findByText(ch, needle);
      if (hit) return hit;
    }
    return null;
  };
  const findByTag = (node, tagUpper) => {
    if (!node) return null;
    if (node.tagName === tagUpper) return node;
    for (const ch of node.children || []) {
      const hit = findByTag(ch, tagUpper);
      if (hit) return hit;
    }
    return null;
  };
  assert.ok(
    findByText(dom["preview-panel-export"], "Virtual Cricut: PASS · 98/100") ||
    findByText(dom["export-vm-trust-text"], "Virtual Cricut: PASS · 98/100"),
    "Export preflight missing Virtual Cricut VM trust pill"
  );
  assert.ok(findByText(dom["chat-messages"], "Virtual Cricut: PASS · 98/100"), "Build chat card missing Virtual Cricut VM trust pill");
  assert.strictEqual(findByTag(dom["chat-messages"], "IMG"), null, "appendStageMockupCard must not render duplicate <img> thumbnails");
  assert.strictEqual(findByTag(dom["artifact-flip-strip"], "IMG"), null, "renderArtifactFlipStrip must not render <img> thumbnails");
  assert.ok(!dom["stage-pane"].classList.contains("hidden"), "Stage pane must become visible when a project is loaded");
  assert.ok(!dom["atelier-main"].classList.contains("atelier-main--no-stage"), "no-stage class must clear once project is active");
  assert.strictEqual(dom["chat-thread-toggle-btn"].getAttribute("aria-expanded"), "false", "Thread must start collapsed when stage is active");
  dom["chat-thread-toggle-btn"].dispatch("click");
  assert.strictEqual(dom["chat-thread-toggle-btn"].getAttribute("aria-expanded"), "true", "Thread toggle button must expand thread");
  dom["chat-thread-toggle-btn"].dispatch("click");
  assert.strictEqual(dom["chat-thread-toggle-btn"].getAttribute("aria-expanded"), "false", "Thread toggle button must collapse thread");

  dom["edit-prompt-input"].value = "stale";
  dom["saved-projects-list"].children[1].dispatch("click");
  await new Promise((r) => setTimeout(r, 25));
  assert.strictEqual(dom["edit-prompt-input"].value, "");

  // Verify Holiday Starter Cards seamlessly launch fluid chat conversation
  ideaCardinal.dispatch("click");
  await new Promise((r) => setTimeout(r, 25));
  assert.strictEqual(chatTurnCalls.length, 1);
  assert.strictEqual(chatTurnCalls[0].draft_spec.size_preset, "6in");
  assert.strictEqual(chatTurnCalls[0].draft_spec.frame_shape, "oval");
  assert.strictEqual(chatTurnCalls[0].project_id, null);
  assert.ok(dom["chat-welcome"].classList.contains("hidden"), "Welcome screen did not hide on starter card click");

  dom["banner-text-input"].value = "OLD";
  dom["samples-grid"].children[0].dispatch("click");
  assert.strictEqual(dom["banner-text-input"].value, "");
  assert.strictEqual(dom["layers-slider"].value, "7");

  dom["prompt-input"].value = "first";
  dom["optimize-prompt-btn"].dispatch("click");
  await new Promise((r) => setTimeout(r, 10));
  dom["prompt-input"].value = "second";
  dom["prompt-input"].dispatch("input");
  resolveOpt();
  await new Promise((r) => setTimeout(r, 20));
  assert.strictEqual(dom["optimized-prompt-text"].value, "");

  optMode = "422";
  dom["optimize-prompt-btn"].dispatch("click");
  await new Promise((r) => setTimeout(r, 20));
  assert.ok((dom["toast"].textContent || "").includes("Field required"));
  assert.ok(!(dom["toast"].textContent || "").includes("[object Object]"));
  console.log("UX_NODE_VM_PASS");
})().catch((e) => { console.error(e); process.exit(1); });
"""
    proc = subprocess.run(["node", "-e", node_script, str(ROOT / "web" / "app.js")], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0 and "UX_NODE_VM_PASS" in proc.stdout, (
        f"Node VM check failed: rc={proc.returncode} out={proc.stdout} err={proc.stderr}"
    )


def test_conversational_staged_christmas_flow(client: TestClient) -> None:
    """Verify offline chat/turn + staged source -> adapted -> build + ongoing chat edits + readiness."""
    # Empty message -> 400
    assert client.post("/api/chat/turn", json={"message": "   "}).status_code == 400

    # Turn 1: Describe Christmas card shadow box -> disambiguates cleanly with holiday quick replies
    r1 = client.post(
        "/api/chat/turn",
        json={
            "message": "I want to make a 5x7 Christmas card shadow box with a glowing fireplace and stockings",
        },
    )
    assert r1.status_code == 200, f"chat/turn #1 failed: {r1.status_code} {r1.text}"
    t1 = r1.json()
    assert t1["stage_context"] == "none"
    assert t1["assistant_decision"] == "clarify"
    assert t1["tool_call"]["auto_run"] is False
    assert t1["draft_spec"]["size_preset"] == "5x7"
    assert t1["draft_spec"]["mode"] == "shadowbox_framed"
    assert t1["draft_spec"]["frame_shape"] == "arch"
    assert isinstance(t1.get("revealed_controls"), list) and len(t1["revealed_controls"]) >= 2
    assert isinstance(t1.get("suggested_questions"), list) and len(t1["suggested_questions"]) >= 1
    assert len(t1["quick_replies"]) >= 2
    assert any("Christmas Hearth" in q["label"] for q in t1["quick_replies"]), f"Expected holiday palette reply: {t1['quick_replies']}"

    # Turn 2: Refine palette & request sketch -> triggers generate_concept_mockup
    r2 = client.post(
        "/api/chat/turn",
        json={
            "message": "Use the Christmas Hearth palette and sketch a concept mockup",
            "draft_spec": t1["draft_spec"],
            "revealed_controls": t1["revealed_controls"],
        },
    )
    assert r2.status_code == 200
    t2 = r2.json()
    assert t2["assistant_decision"] == "sketch_mockup"
    assert t2["tool_call"]["tool"] == "generate_concept_mockup"
    assert t2["tool_call"]["auto_run"] is True
    assert "palette" in t2["revealed_controls"]
    assert isinstance(t2.get("hero_objects"), list) and len(t2["hero_objects"]) >= 1
    assert isinstance(t2["draft_spec"].get("custom_palette"), list) and len(t2["draft_spec"]["custom_palette"]) >= 4

    # Stage 1: Execute 'source' (offline studio sketch) -> persists source.png + draft manifest.json
    s1_resp = client.post(
        "/api/projects/stage",
        json={
            "stage": "source",
            "spec": t2["draft_spec"],
        },
    )
    assert s1_resp.status_code == 200, f"stage source failed: {s1_resp.status_code} {s1_resp.text}"
    s1 = s1_resp.json()
    pid = s1["project_id"]
    assert s1["stage"] == "source"
    assert s1["project"]["files"]["source_img"].endswith("/source.png")
    src_bytes_v1 = client.get(f"/api/projects/{pid}/files/source.png").content
    assert len(src_bytes_v1) > 1000
    # Verify GET /api/projects lists the draft project cleanly
    projs = client.get("/api/projects").json()["projects"]
    assert any(p["project_id"] == pid for p in projs)

    # Turn 3: Visual feedback on source -> routes to concept refinement
    r3 = client.post(
        "/api/chat/turn",
        json={
            "message": "Add two pillar candles on the mantel",
            "project_id": pid,
            "draft_spec": s1["project"]["spec"],
        },
    )
    assert r3.status_code == 200
    t3 = r3.json()
    assert t3["stage_context"] == "source"
    assert t3["tool_call"]["tool"] == "generate_concept_mockup"
    assert t3["tool_call"]["auto_run"] is True

    # Re-run stage source with refinement_notes
    s1b = client.post(
        f"/api/projects/{pid}/stage",
        json={
            "stage": "source",
            "spec": t3["draft_spec"],
            "refinement_notes": "Add two pillar candles on the mantel",
        },
    )
    assert s1b.status_code == 200
    assert s1b.json()["project"]["version"] == 2
    src_sha_locked = _sha256(client.get(f"/api/projects/{pid}/files/source.png").content)

    # Stage 2: Execute 'adapted' via SSE stream -> freezes source.png & creates adapted.png + plan
    ad_events, ad_done = _post_stage_sse(
        client,
        f"/api/projects/{pid}/stage/stream",
        {
            "stage": "adapted",
            "spec": t3["draft_spec"],
        },
        label="stage adapted SSE",
    )
    assert any(e.get("type") == "tool_status" for e in ad_events), "Missing tool_status SSE event"
    assert ad_done["stage"] == "adapted"
    assert ad_done["project"]["files"]["adapted_img"].endswith("/adapted.png")
    assert ad_done["project"]["files"]["adaptation_plan"].endswith("/adaptation_plan.json")
    assert len(ad_done["project"]["swatches"]) >= 3
    assert _sha256(client.get(f"/api/projects/{pid}/files/source.png").content) == src_sha_locked, "source.png mutated during adapted stage!"
    assert client.get(f"/api/projects/{pid}/files/adapted.png").status_code == 200

    # Turn 4: Critique flat cardstock plan -> routes to adapt_to_cardstock_plan
    r4 = client.post(
        "/api/chat/turn",
        json={
            "message": "Make the stockings brighter crimson and simplify the garland",
            "project_id": pid,
            "draft_spec": ad_done["project"]["spec"],
        },
    )
    assert r4.status_code == 200
    t4 = r4.json()
    assert t4["stage_context"] == "adapted"
    assert t4["tool_call"]["tool"] == "adapt_to_cardstock_plan"
    assert t4["tool_call"]["auto_run"] is True

    # Stage 3: Execute 'build' via SSE stream -> certifies 10/10 PASS + CriCanvas.wasm + preserves source.png
    build_spec = {**ad_done["project"]["spec"], "swarm_personas": 1, "max_orchestration_rounds": 1}
    build_events, build_done = _post_stage_sse(
        client,
        f"/api/projects/{pid}/stage/stream",
        {
            "stage": "build",
            "spec": build_spec,
        },
        label="stage build SSE",
    )
    assert build_events
    assert build_done["stage"] == "built"
    built = build_done["project"]
    assert built["qa_score"] == "10/10", f"Expected 10/10 QA, got {built.get('qa_score')} ({built.get('qa_checks')})"
    assert built["qa_overall"] == "PASS"
    assert built["wasm_pass"] is True
    assert _sha256(client.get(f"/api/projects/{pid}/files/source.png").content) == src_sha_locked

    # Verify SVG XML and bundle.zip integrity
    svg_bytes = client.get(f"/api/projects/{pid}/files/cricut_joy_xtra.svg").content
    root_el = ET.fromstring(svg_bytes)
    assert root_el.tag.lower().endswith("svg")
    zip_bytes = client.get(f"/api/projects/{pid}/files/bundle.zip").content
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        assert "cricut_joy_xtra.svg" in zf.namelist()
        assert zf.testzip() is None

    # Turn 5: Ongoing chat edit — swap layer 1 color -> routes to swap_layer_color & updates swatch
    r5 = client.post(
        "/api/chat/turn",
        json={
            "message": "Swap layer 1 to Crimson",
            "project_id": pid,
            "draft_spec": built["spec"],
        },
    )
    assert r5.status_code == 200
    t5 = r5.json()
    assert t5["stage_context"] == "built"
    assert t5["tool_call"]["tool"] == "swap_layer_color"
    assert t5["tool_call"]["args"]["layer_color_overrides"]["1"] == "#C8232C"

    swap_res = client.post(
        f"/api/projects/{pid}/stage",
        json={
            "stage": "build",
            "layer_color_overrides": t5["tool_call"]["args"]["layer_color_overrides"],
        },
    )
    assert swap_res.status_code == 200
    swapped = swap_res.json()["project"]
    assert swapped["qa_score"] == "10/10"
    sw_map = {int(s["layer_idx"]): str(s["swatch_hex"]).upper() for s in swapped["swatches"]}
    assert sw_map.get(1) == "#C8232C"

    # Turn 6: Fast frame edit in chat -> routes to fast_edit_layers
    r6 = client.post(
        "/api/chat/turn",
        json={
            "message": "Switch frame to scalloped",
            "project_id": pid,
            "draft_spec": swapped["spec"],
        },
    )
    assert r6.status_code == 200
    t6 = r6.json()
    assert t6["tool_call"]["tool"] == "fast_edit_layers"
    edit_res = client.post(
        f"/api/projects/{pid}/stage",
        json={
            "stage": "build",
            "edit_prompt": "Switch frame to scalloped",
        },
    )
    assert edit_res.status_code == 200
    edited = edit_res.json()["project"]
    assert edited["spec"]["frame_shape"] == "scalloped"
    assert edited["qa_score"] == "10/10"

    # Turn 7: Cut readiness inspection via chat/turn AND /readiness endpoint (never triggers Go!)
    r7 = client.post(
        "/api/chat/turn",
        json={
            "message": "Check if this is ready to cut on my Cricut Joy Xtra",
            "project_id": pid,
            "draft_spec": edited["spec"],
        },
    )
    assert r7.status_code == 200
    t7 = r7.json()
    assert t7["readiness"]["ready_to_cut"] is True
    assert t7["readiness"]["qa_score"] == "10/10"
    assert t7["readiness"]["wasm_pass"] is True
    vm_chat = t7["readiness"].get("virtual_cricut_vm")
    assert isinstance(vm_chat, dict), f"Missing virtual_cricut_vm in chat readiness: {t7['readiness']}"
    assert vm_chat["passed"] is True and float(vm_chat["trust_score"]) >= 80.0, f"Unexpected VM chat summary: {vm_chat}"

    r_rd = client.get(f"/api/projects/{pid}/readiness")
    assert r_rd.status_code == 200
    rd = r_rd.json()
    assert rd["ready_to_cut"] is True
    vm = rd.get("virtual_cricut_vm")
    assert isinstance(vm, dict), f"Missing virtual_cricut_vm in /readiness: {rd}"
    for key in ("passed", "trust_score", "error_count", "warning_count", "cut_order_ok", "confetti_count", "est_cut_min", "top_findings"):
        assert key in vm, f"virtual_cricut_vm missing key {key!r}: {vm}"
    assert vm["passed"] is True, f"Expected virtual_cricut_vm passed=True, got: {vm}"
    assert float(vm["trust_score"]) >= 80.0, f"Expected trust_score >= 80, got: {vm}"
    assert isinstance(vm["top_findings"], list) and len(vm["top_findings"]) <= 3
    audit_cache = server_app.PROJECTS_DIR / pid / "virtual_cricut_audit.json"
    assert audit_cache.is_file(), "Expected virtual_cricut_audit.json to be persisted on first readiness run"
    # Second /readiness call reuses cached virtual_cricut_audit.json consistently
    r_rd2 = client.get(f"/api/projects/{pid}/readiness")
    assert r_rd2.status_code == 200 and r_rd2.json()["virtual_cricut_vm"] == vm

    # Verify all Holiday Starter Cards launch clean conversational turns without prompt duplication
    for starter_prompt, preset, frame, pal in (
        (
            "5x7 Christmas card shadow box with an arched frame, cozy glowing stone fireplace, crimson stockings hanging on the mantel, evergreen pine garland, and warm flickering candles",
            "5x7",
            "arch",
            ["#1B432C", "#C8232C", "#F6F1E3", "#D4962A", "#4E2B18", "#1B2A4A"],
        ),
        (
            "5x7 festive Christmas shadow box with a grand decorated pine tree, golden baubles, crimson poinsettias, wrapped gifts, and a classic wooden nutcracker",
            "5x7",
            "arch",
            ["#6E1E29", "#1B432C", "#D4962A", "#F6F1E3", "#1B2A4A", "#C8232C"],
        ),
        (
            "6x6 square holiday shadow box with an oval frame featuring a bright crimson cardinal perched on snowy pine boughs framed by holly leaves, berries, and a velvet bow",
            "6in",
            "oval",
            ["#1B2A4A", "#C8232C", "#1B432C", "#F6F1E3", "#86BEE0", "#D4962A"],
        ),
    ):
        rs = client.post(
            "/api/chat/turn",
            json={
                "message": starter_prompt,
                "draft_spec": {
                    "prompt": starter_prompt,
                    "size_preset": preset,
                    "frame_shape": frame,
                    "custom_palette": pal,
                },
            },
        )
        assert rs.status_code == 200, f"Starter card chat turn failed: {rs.status_code} {rs.text}"
        ts = rs.json()
        assert ts["draft_spec"]["size_preset"] == preset
        assert ts["draft_spec"]["frame_shape"] == frame
        assert ts["draft_spec"]["custom_palette"] == pal
        assert ts["draft_spec"]["prompt"].count(starter_prompt[:30]) == 1
        assert len(ts["quick_replies"]) >= 2


def test_chat_upload_and_legacy_endpoints(client: TestClient) -> None:
    """Verify direct chat image upload AND 100% backward compatibility of /api/generate & /resume."""
    png_bytes = _make_sample_png_bytes()
    r_up = client.post(
        "/api/chat/upload",
        data={"prompt": "Custom holiday pine shadow box"},
        files={"file": ("holiday_pine.png", png_bytes, "image/png")},
    )
    assert r_up.status_code == 200, f"/api/chat/upload failed: {r_up.status_code} {r_up.text}"
    up_data = r_up.json()
    assert up_data["stage"] == "source"
    up_pid = up_data["project_id"]
    assert client.get(f"/api/projects/{up_pid}/files/source.png").status_code == 200

    # Existing /api/generate & /api/projects/{id}/resume remain 100% intact
    r_gen = client.post(
        "/api/generate",
        data={
            "sample_id": "ramen_shop",
            "prompt": "5x7 shadowbox with arch frame of a cozy ramen shop",
            "mode": "shadowbox_framed",
            "size_preset": "5x7",
            "frame_shape": "arch",
            "max_layers": "10",
            "converter_id": "v8_peel_hardened",
            "swarm_personas": "1",
            "max_orchestration_rounds": "1",
        },
    )
    assert r_gen.status_code == 200, f"/api/generate failed: {r_gen.status_code} {r_gen.text}"
    gen_b = r_gen.json()
    assert gen_b["qa_score"] == "10/10" and gen_b["wasm_pass"] is True

    r_res = client.post(
        f"/api/projects/{gen_b['project_id']}/resume",
        json={"resume_from": "layers", "max_layers": 8},
    )
    assert r_res.status_code == 200, f"/resume failed: {r_res.status_code} {r_res.text}"
    res_b = r_res.json()
    assert res_b["qa_score"] == "10/10" and int(res_b["layers"]) <= 8


def test_progressive_disclosure_and_blocker_guard(client: TestClient) -> None:
    """Verify detailed prompt direct sketch, dirty sidebar control preservation, and 409 severe blocker guard."""
    # Detailed rich prompt -> immediate sketch_mockup + hero_objects + emergent controls
    r_det = client.post(
        "/api/chat/turn",
        json={
            "message": "A storybook fairytale castle with bold twin turrets, arched gateway, fluttering pennants, and starry clouds",
        },
    )
    assert r_det.status_code == 200
    det = r_det.json()
    assert det["assistant_decision"] == "sketch_mockup", f"Expected sketch_mockup for detailed prompt, got: {det}"
    assert det["tool_call"]["tool"] == "generate_concept_mockup" and det["tool_call"]["auto_run"] is True
    assert len(det.get("hero_objects") or []) >= 3, f"Expected >=3 hero_objects, got: {det.get('hero_objects')}"
    for req_ctrl in ("size", "frame_shape", "palette"):
        assert req_ctrl in (det.get("revealed_controls") or []), f"Missing {req_ctrl} in revealed_controls: {det}"

    # Dirty sidebar controls must NOT be clobbered by opening prompt parsing
    r_dirty = client.post(
        "/api/chat/turn",
        json={
            "message": "Snowy forest cabin",
            "draft_spec": {
                "size_preset": "6in",
                "w_mm": 152.4,
                "h_mm": 152.4,
                "frame_shape": "oval",
                "custom_text": "WINTER MAGIC",
            },
            "dirty_controls": ["size", "frame_shape", "custom_text"],
        },
    )
    assert r_dirty.status_code == 200
    d_body = r_dirty.json()
    assert d_body["draft_spec"]["frame_shape"] == "oval"
    assert d_body["draft_spec"]["size_preset"] == "6in"
    assert d_body["draft_spec"]["custom_text"] == "WINTER MAGIC"
    assert "custom_text" in d_body["revealed_controls"]

    # Limited palette & paper finishes via /api/chat/turn ("glitter red, green, and sparkling white")
    r_lim = client.post(
        "/api/chat/turn",
        json={
            "message": "a Christmas tree shadow box using only glitter red, green, and sparkling white",
        },
    )
    assert r_lim.status_code == 200
    lim = r_lim.json()
    assert lim["palette_locked"] is True, f"Expected palette_locked=True, got: {lim}"
    assert lim["draft_spec"]["palette_locked"] is True
    assert len(lim["draft_spec"]["custom_palette"] or []) == 3, f"Expected 3 locked swatches, got: {lim['draft_spec']['custom_palette']}"
    fin_vals = set((lim.get("palette_finishes") or {}).values())
    assert {"glitter", "matte", "shimmer"}.issubset(fin_vals), f"Expected glitter/matte/shimmer finishes, got: {lim.get('palette_finishes')}"
    assert "palette" in (lim.get("revealed_controls") or []), f"Expected 'palette' in revealed_controls: {lim.get('revealed_controls')}"
    low_reply = lim["assistant_message"].lower()
    assert "glitter" in low_reply and "shimmer" in low_reply and "lock" in low_reply, (
        f"Expected explicit color/finish acknowledgment in assistant_message, got: {lim['assistant_message']}"
    )

    # Follow-up non-color turn preserves locked palette + finishes
    r_lim_follow = client.post(
        "/api/chat/turn",
        json={
            "message": "Switch frame to oval",
            "draft_spec": lim["draft_spec"],
            "revealed_controls": lim["revealed_controls"],
        },
    )
    assert r_lim_follow.status_code == 200
    lf_body = r_lim_follow.json()
    assert lf_body["palette_locked"] is True
    assert lf_body["palette_finishes"] == lim["palette_finishes"]
    assert lf_body["draft_spec"]["frame_shape"] == "oval"

    # Severe defect project readiness + 409 Conflict guard on POST /cricut/send
    blk_pid = "proj_blocked01"
    blk_dir = server_app.PROJECTS_DIR / blk_pid
    blk_dir.mkdir(parents=True, exist_ok=True)
    (blk_dir / "cricut_joy_xtra.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="127mm" height="177.8mm" viewBox="0 0 360 504"></svg>',
        encoding="utf-8",
    )
    (blk_dir / "manifest.json").write_text(
        json.dumps({
            "project_id": blk_pid,
            "version": 1,
            "stage": "built",
            "spec": {"prompt": "blocked test", "mode": "shadowbox_framed", "w_mm": 127.0, "h_mm": 177.8, "frame_shape": "arch"},
            "layers": 8,
            "mats": 4,
            "qa_score": "9/10",
            "qa_overall": "FAIL",
            "wasm_pass": True,
            "severe_defects": [
                {
                    "code": "SEVERE_MISSING_GLYPH_COMPONENT",
                    "category": "typography",
                    "target": "HAPPY 7TH!",
                    "message": "Missing exclamation dot aperture on stencil plaque.",
                    "severity": "SEVERE",
                }
            ],
            "files": {"cricut_svg": "cricut_joy_xtra.svg"},
        }),
        encoding="utf-8",
    )
    r_blk_rd = client.get(f"/api/projects/{blk_pid}/readiness")
    assert r_blk_rd.status_code == 200
    blk_rd = r_blk_rd.json()
    assert blk_rd["ready_to_cut"] is False
    assert blk_rd["severe_defect_count"] == 1
    r_blk_send = client.post(f"/api/projects/{blk_pid}/cricut/send", json={})
    assert r_blk_send.status_code == 409, f"Expected 409 Conflict on blocked project, got {r_blk_send.status_code}"

    # §11 & §13 progressive controls via /api/chat/turn (8x8, contour_relief, 16 layers, font_style, gated lettering_mode)
    r_p11 = client.post(
        "/api/chat/turn",
        json={
            "message": "Make an 8x8 contour-relief castle shadow box with 16 layers and classic serif font lettering saying ROYAL KEEP",
        },
    )
    assert r_p11.status_code == 200
    p11 = r_p11.json()
    p11_spec = p11["draft_spec"]
    assert p11_spec["size_preset"] == "8x8", f"Expected 8x8 size_preset, got {p11_spec}"
    assert p11_spec["style_profile"] == "contour_relief", f"Expected contour_relief, got {p11_spec}"
    assert int(p11_spec["max_layers"]) == 16, f"Expected 16 layers, got {p11_spec}"
    assert p11_spec["font_style"] == "classic_serif", f"Expected classic_serif font_style, got {p11_spec}"
    assert p11_spec["lettering_mode"] == "stencil_cutout", f"Expected stencil_cutout when appliqué off, got {p11_spec}"
    assert {"style_profile", "font_style", "size", "layer_count"}.issubset(set(p11["revealed_controls"]))

    r_app_let = client.post(
        "/api/chat/turn",
        json={
            "message": "Use multi-piece appliqué letters",
            "draft_spec": p11_spec,
            "revealed_controls": p11["revealed_controls"],
        },
    )
    assert r_app_let.status_code == 200
    al_spec = r_app_let.json()["draft_spec"]
    assert al_spec["allow_multipiece_applique"] is True
    assert al_spec["lettering_mode"] == "applique_letters"
    assert "lettering_mode" in r_app_let.json()["revealed_controls"]


def test_spatial_region_highlight_and_nano_banana_callouts(client: TestClient) -> None:
    """Verify spatial region highlights persist region_callout.png, route Nano Banana dual-image payloads, and isolate offline edits to bbox_1000."""
    import numpy as np

    # 1. Stage a clean initial source mockup
    s_init = client.post(
        "/api/projects/stage",
        json={
            "stage": "source",
            "spec": {
                "prompt": "5x7 Christmas fireplace shadow box with stockings and pine mantel",
                "size_preset": "5x7",
                "frame_shape": "arch",
            },
        },
    )
    assert s_init.status_code == 200, s_init.text
    pid = s_init.json()["project_id"]
    orig_png = client.get(f"/api/projects/{pid}/files/source.png").content
    orig_arr = np.asarray(Image.open(io.BytesIO(orig_png)).convert("RGB"), dtype=np.uint8)
    h_px, w_px = orig_arr.shape[:2]

    # 2. Save spatial region annotation [ymin, xmin, ymax, xmax] = [160, 280, 420, 720]
    pins_payload = [
        {
            "bbox_1000": [160, 280, 420, 720],
            "comment": "Replace top wreath with a glowing golden crescent moon",
            "target_artifact": "source_img",
        }
    ]
    r_ann = client.post(
        f"/api/projects/{pid}/annotations",
        json={"region_annotations": pins_payload, "target_artifact": "source_img"},
    )
    assert r_ann.status_code == 200, r_ann.text
    ann_body = r_ann.json()
    assert len(ann_body["region_annotations"]) == 1
    assert ann_body["region_annotations"][0]["label"] == "Upper-Center"
    assert str(ann_body["region_callout_url"] or "").endswith("/region_callout.png")

    r_co = client.get(f"/api/projects/{pid}/files/region_callout.png")
    assert r_co.status_code == 200
    co_arr = np.asarray(Image.open(io.BytesIO(r_co.content)).convert("RGB"), dtype=np.uint8)
    assert co_arr.shape == orig_arr.shape
    assert not np.array_equal(co_arr, orig_arr), "region_callout.png must render dimmed context + highlight box"

    # 3. Chat turn with region_annotations routes deterministically to generate_concept_mockup with bbox_1000 preserved
    r_turn = client.post(
        "/api/chat/turn",
        json={
            "message": "Apply my highlighted region comment",
            "project_id": pid,
            "draft_spec": s_init.json()["project"]["spec"],
            "region_annotations": pins_payload,
        },
    )
    assert r_turn.status_code == 200, r_turn.text
    turn_body = r_turn.json()
    assert turn_body["tool_call"]["tool"] == "generate_concept_mockup"
    assert turn_body["tool_call"]["auto_run"] is True
    assert turn_body["tool_call"]["args"]["region_annotations"][0]["bbox_1000"] == [160, 280, 420, 720]
    assert "Upper-Center" in turn_body["assistant_message"]

    # 4. Execute localized stage 'source' edit offline -> strictly mutates inside bbox_1000 while keeping outside 100% untouched
    s_edit = client.post(
        f"/api/projects/{pid}/stage",
        json={
            "stage": "source",
            "spec": turn_body["draft_spec"],
            "refinement_notes": "Replace top wreath with a glowing golden crescent moon",
            "region_annotations": pins_payload,
        },
    )
    assert s_edit.status_code == 200, s_edit.text
    edited_png = client.get(f"/api/projects/{pid}/files/source.png").content
    edited_arr = np.asarray(Image.open(io.BytesIO(edited_png)).convert("RGB"), dtype=np.uint8)
    assert edited_arr.shape == orig_arr.shape

    x0 = int(round(280 * w_px / 1000.0))
    y0 = int(round(160 * h_px / 1000.0))
    x1 = int(round(720 * w_px / 1000.0))
    y1 = int(round(420 * h_px / 1000.0))
    assert (edited_arr[y0:y1, x0:x1] != orig_arr[y0:y1, x0:x1]).any(), "Expected pixels inside highlighted bbox_1000 to update"
    outside_mask = np.ones((h_px, w_px), dtype=bool)
    outside_mask[y0:y1, x0:x1] = False
    assert np.array_equal(edited_arr[outside_mask], orig_arr[outside_mask]), "Pixels outside highlighted bbox_1000 must stay 100% unchanged!"

    # 5. Verify Gemini / Nano Banana REST path sends BOTH clean source image + region_callout visual-prompting image
    captured_payloads: List[Dict[str, Any]] = []

    class _FakeResp:
        status_code = 200

        def json(self) -> Dict[str, Any]:
            import base64
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(edited_png).decode("ascii")}}
                            ]
                        }
                    }
                ]
            }

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *args: Any) -> None:
            pass

        def post(self, url: str, json: Dict[str, Any], headers: Dict[str, str]) -> _FakeResp:
            captured_payloads.append({"url": url, "json": json})
            return _FakeResp()

    with unittest.mock.patch("httpx.Client", _FakeClient):
        spec_obj, _ = server_app._normalize_draft_spec_dict(turn_body["draft_spec"])
        out_rgb = server_app._edit_concept_with_gemini(
            orig_arr,
            spec_obj,
            "Add crescent moon",
            "AIzaSyDummyValidTestKey1234567890",
            region_annotations=pins_payload,
        )
        assert out_rgb.shape == orig_arr.shape
    assert len(captured_payloads) == 1
    assert "gemini-nano-banana-3" in captured_payloads[0]["url"]
    sent_parts = captured_payloads[0]["json"]["contents"][0]["parts"]
    inline_imgs = [p for p in sent_parts if "inlineData" in p]
    text_parts = [p["text"] for p in sent_parts if "text" in p]
    assert len(inline_imgs) == 2, f"Expected 2 inlineData images (clean + region_callout), got {len(inline_imgs)}"
    assert any("[160, 280, 420, 720]" in t and "Image 2" in t for t in text_parts)


def test_seven_maker_capabilities_end_to_end(client: TestClient) -> None:
    """Verify all 7 Maker Suite capabilities compile together, bundle into ZIP, and pass 10/10 CriCanvas.wasm + VirtualCricutVM."""
    turn = client.post(
        "/api/chat/turn",
        json={
            "message": (
                '5x7 arched winter fireplace shadow box with gentle hands arthritis mode, '
                '45 minute time budget, keepsake pocket, dedication "FOR MOM 2026", and sleeping cat inlay'
            ),
            "draft_spec": {},
        },
    )
    assert turn.status_code == 200, turn.text
    tb = turn.json()
    ds = tb["draft_spec"]
    assert ds["ergonomic_preset"] == "gentle_hands"
    assert ds["time_budget_min"] == 45
    assert ds["max_layers"] <= 8
    assert ds["heirloom_keepsake_pocket"] is True
    assert ds["heirloom_dedication"] == "FOR MOM 2026"
    assert ds["personal_inlay_motif"] == "sleeping_cat"
    assert "ergonomics" in tb["revealed_controls"] and "heirloom" in tb["revealed_controls"]

    r_prev = client.post("/api/maker-suite/preview", json={"spec": ds, "include_svgs": True})
    assert r_prev.status_code == 200, r_prev.text
    ms_prev = r_prev.json()["maker_suite"]
    assert "<svg" in ms_prev["test_coupon"]["svg_text"]
    assert "<svg" in ms_prev["registration_jig"]["svg_text"]
    assert ms_prev["trim_guide"]["guillotine_trim_mm"] == 6.35

    _, built = _post_stage_sse(
        client,
        "/api/projects/stage/stream",
        {"stage": "build", "spec": {**ds, "converter_id": "v8_peel_hardened"}},
        "maker_suite_full_build",
    )
    proj = built["project"]
    pid = proj["project_id"]
    assert proj["qa_overall"] == "PASS" and proj["wasm_pass"] is True and proj["ready_to_cut"] is True
    assert proj["pen_layers"] >= 1, f"Expected L00 heirloom dedication Joy Pen layer, got pen_layers={proj['pen_layers']}"
    files = proj["files"]
    for fkey in ("test_cut_coupon", "registration_jig", "tsuri_heatmap"):
        assert fkey in files, f"Missing {fkey} in built project files: {files}"
        rf = client.get(files[fkey])
        assert rf.status_code == 200, f"GET {files[fkey]} returned {rf.status_code}"

    r_svg = client.get(files["cricut_svg"])
    assert r_svg.status_code == 200
    assert 'data-heirloom-colophon="1"' in r_svg.text
    assert 'data-heirloom-keepsake-slots="4"' in r_svg.text

    r_zip = client.get(files["bundle_zip"])
    assert r_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r_zip.content), "r") as zf:
        znames = set(zf.namelist())
        assert {"cricut_joy_xtra.svg", "test_cut_coupon.svg", "registration_jig.svg"}.issubset(znames), znames
        z_svg = zf.read("cricut_joy_xtra.svg").decode("utf-8")
        assert 'data-heirloom-colophon="1"' in z_svg and 'data-heirloom-keepsake-slots="4"' in z_svg

    r_ready = client.get(f"/api/projects/{pid}/readiness")
    assert r_ready.status_code == 200
    rep = r_ready.json()
    assert rep["ready_to_cut"] is True
    assert rep["virtual_cricut_vm"]["passed"] is True, rep["virtual_cricut_vm"]


def main() -> int:
    t0 = time.perf_counter()
    orig_projects_dir = server_app.PROJECTS_DIR
    passed = 0
    tests = [
        ("Static HTML/CSS/JS + Node VM UI Contracts", test_static_and_node_ui_contracts),
        ("Conversational Christmas Flow (source -> adapted -> build + edits + readiness)", test_conversational_staged_christmas_flow),
        ("Chat Image Upload + Legacy /generate & /resume Compatibility", test_chat_upload_and_legacy_endpoints),
        ("Progressive Control Disclosure, Dirty Sync & Severe Blocker 409 Guard", test_progressive_disclosure_and_blocker_guard),
        ("Spatial Region Highlight & Native Nano Banana Dual-Image Callouts", test_spatial_region_highlight_and_nano_banana_callouts),
        ("All 7 Maker Suite Capabilities Compiled & Certified End-to-End", test_seven_maker_capabilities_end_to_end),
    ]

    with tempfile.TemporaryDirectory(prefix="cardstock_chat_ux_") as td:
        server_app.PROJECTS_DIR = Path(td)
        try:
            # Force deterministic offline execution even when GOOGLE_API_KEY / GEMINI_API_KEY is present in env
            with unittest.mock.patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}):
                with TestClient(server_app.app) as client:
                    for name, fn in tests:
                        ts = time.perf_counter()
                        fn(client)
                        passed += 1
                        print(f"[PASS] {name} ({time.perf_counter() - ts:.2f}s)")
        finally:
            server_app.PROJECTS_DIR = orig_projects_dir

    print(f"CHAT STUDIO UX SUITE PASS: {passed}/{len(tests)} journeys passed in {time.perf_counter() - t0:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
