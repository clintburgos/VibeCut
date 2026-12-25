"""Zero-Dependency Single-File HTML/SVG 3D Assembly Explorer (Round 28)."""
import json
import re
import xml.etree.ElementTree as ET


def _derive_physical_z_mm(placements, bondings, n_layers):
    """Derive mount_host_layer-aware physical top-surface Z (mm) matching 2.5D preview & instructions."""
    z_out = []
    for i in range(n_layers):
        p = placements[i] if placements and i < len(placements) else {}
        if "z_mm" in p and p["z_mm"] is not None:
            z_out.append(round(float(p["z_mm"]), 3))
            continue
        bond = str(p.get("mount_type") or p.get("bonding") or (bondings[i] if i < len(bondings) else "FOAM_TAPE")).upper()
        if i == 0 or bond in ("BASE", "BASE_SHEET"):
            z_out.append(0.25)
            continue
        host = p.get("mount_host_layer")
        if host is not None and 0 <= int(host) < len(z_out):
            hz = z_out[int(host)]
        else:
            hz = z_out[-1] if z_out else 0.25
        sp = int(p.get("spacer_layers", 1 if bond == "FOAM_TAPE" else 0) or 0)
        if bond == "FOAM_TAPE":
            z = hz + 0.80 * max(1, sp) + 0.25
        elif bond == "SHAKER_WALL_2X":
            z = hz + 1.60 + 0.25
        elif bond == "ACETATE_GLUE":
            z = hz + 0.15
        else:
            z = hz + 0.25
        z_out.append(round(z, 3))
    return z_out


def _render_interactive_html(item_id, layers_js, vb, vw, vh, mfg_info):
    """Render the self-contained interactive 3D HTML/SVG document from prepared layer payloads."""
    base_h = int(round(520 * float(vh) / max(1e-6, float(vw))))
    est_cut = float(mfg_info.get("est_cut_min", 0) or 0)
    mat_swaps = int(mfg_info.get("mat_swaps", len(layers_js)) or len(layers_js))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{item_id} — 3D Cardstock Assembly Explorer</title>
<style>
  body {{ margin:0; font-family:"Plus Jakarta Sans",system-ui,-apple-system,sans-serif; background:#141210; color:#f3ede2; display:flex; height:100vh; overflow:hidden; user-select:none; }}
  #side {{ width:280px; flex-shrink:0; background:#1c1916; padding:14px; overflow-y:auto; border-right:1px solid #352f28; box-sizing:border-box; }}
  #stage {{ flex:1; display:flex; align-items:center; justify-content:center; perspective:1100px; cursor:grab; position:relative; overflow:hidden; padding:24px; box-sizing:border-box; touch-action:none; background:radial-gradient(ellipse at 50% 38%, rgba(221,176,86,0.08) 0%, transparent 64%), #141210; }}
  #stage.dragging {{ cursor:grabbing; }}
  #stack {{ position:relative; width:520px; height:{base_h}px; transform-style:preserve-3d; transform-origin:center center; }}
  .layer-svg {{ position:absolute; inset:0; width:100%; height:100%; filter:drop-shadow(0 5px 9px rgba(0,0,0,0.52)); pointer-events:none; }}
  .layer-svg.flat-glue {{ filter:drop-shadow(0 1px 2px rgba(0,0,0,0.28)); }}
  .row {{ display:flex; align-items:center; gap:8px; padding:7px 4px; border-bottom:1px solid #2c2721; font-size:12px; }}
  .chip {{ width:16px; height:16px; border-radius:4px; border:1px solid rgba(243,237,226,0.26); flex-shrink:0; }}
  .badge {{ font-size:10px; font-weight:700; padding:2px 6px; border-radius:4px; background:#193429; color:#5ec299; margin-left:auto; }}
  .badge.flat {{ background:#352a16; color:#f0cb7d; }}
  input[type=range] {{ width:100%; accent-color:#48ad85; }}
  h2 {{ margin:0 0 6px; font-family:"Iowan Old Style","Palatino Linotype",Georgia,serif; font-size:16px; color:#f3ede2; }}
  .meta {{ font-size:11.5px; color:#b8ac9a; margin-bottom:12px; }}
  .toolbar {{ position:absolute; top:14px; right:14px; z-index:20; display:flex; align-items:center; gap:4px; padding:5px 8px; border-radius:10px; background:rgba(28,25,22,0.92); border:1px solid #3f382f; box-shadow:0 8px 24px rgba(0,0,0,0.44); backdrop-filter:blur(6px); }}
  .tb-btn {{ appearance:none; border:1px solid #484035; background:#26221e; color:#f3ede2; border-radius:6px; height:28px; min-width:28px; padding:0 8px; font-size:14px; font-weight:700; line-height:1; cursor:pointer; display:inline-flex; align-items:center; justify-content:center; transition:background 0.12s ease, border-color 0.12s ease, opacity 0.12s ease; }}
  .tb-btn:hover:not(:disabled) {{ background:#332d27; border-color:#48ad85; color:#ffffff; }}
  .tb-btn:active:not(:disabled) {{ transform:translateY(1px); }}
  .tb-btn:disabled {{ opacity:0.4; cursor:not-allowed; }}
  .tb-reset {{ font-size:11px; font-weight:600; padding:0 10px; margin-left:4px; }}
  .zoom-readout {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; font-weight:700; color:#5ec299; min-width:44px; text-align:center; padding:0 2px; }}
  .stage-hint {{ position:absolute; left:14px; bottom:12px; z-index:10; font-size:11px; color:#b8ac9a; background:rgba(20,18,16,0.82); padding:4px 10px; border-radius:999px; border:1px solid #352f28; pointer-events:none; }}
</style></head><body>
<div id="side">
  <h2>{item_id}</h2>
  <div class="meta">Layers: {len(layers_js)} | Cut: {est_cut:.1f} min | Mat Swaps: {mat_swaps}</div>
  <label style="font-size:12px;">Z-Explode Spacing: <span id="zval">10</span> px</label>
  <input id="zslider" type="range" min="0" max="24" value="10">
  <div style="font-size:11px;color:#8a96aa;margin:8px 0;">Drag canvas to orbit, scroll/pinch or use +/- to zoom. Toggle sheets below:</div>
  <div id="list"></div>
</div>
<div id="stage">
  <div id="toolbar" class="toolbar" role="toolbar" aria-label="3D view zoom controls">
    <button id="zoom-out-btn" class="tb-btn" type="button" title="Zoom Out (-)" aria-label="Zoom out">&minus;</button>
    <span id="zoom-val" class="zoom-readout" aria-live="polite">100%</span>
    <button id="zoom-in-btn" class="tb-btn" type="button" title="Zoom In (+)" aria-label="Zoom in">+</button>
    <button id="reset-view-btn" class="tb-btn tb-reset" type="button" title="Reset orbit, explode, and zoom (0)">Reset</button>
  </div>
  <div id="stack"></div>
  <div class="stage-hint">Drag to orbit &bull; Scroll / pinch to zoom</div>
</div>
<script>
const LAYERS = {json.dumps(layers_js)};
const BASE_W = 520, BASE_H = {base_h};
const DEFAULT_ROT_X = 12, DEFAULT_ROT_Y = -18, DEFAULT_EXPLODE = 10, DEFAULT_ZOOM = 1.0;
const MIN_ZOOM = 0.4, MAX_ZOOM = 3.5, ZOOM_STEP = 0.25;
const stack = document.getElementById("stack"), list = document.getElementById("list"), stg = document.getElementById("stage");
const toolbar = document.getElementById("toolbar");
const zoomInBtn = document.getElementById("zoom-in-btn");
const zoomOutBtn = document.getElementById("zoom-out-btn");
const zoomValEl = document.getElementById("zoom-val");
const resetViewBtn = document.getElementById("reset-view-btn");
const zSlider = document.getElementById("zslider");
const zValEl = document.getElementById("zval");
let rotX = DEFAULT_ROT_X, rotY = DEFAULT_ROT_Y, explode = DEFAULT_EXPLODE, zoom = DEFAULT_ZOOM;
let drag = false, lx = 0, ly = 0, fitScale = 1.0;
let pinchDist = 0, pinchStartZoom = 1.0;

function clampZoom(val) {{
  return Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, Number.isFinite(val) ? val : DEFAULT_ZOOM));
}}
function updateZoomUi() {{
  if (zoomValEl) zoomValEl.textContent = Math.round(zoom * 100) + "%";
  if (zoomOutBtn) zoomOutBtn.disabled = zoom <= MIN_ZOOM + 0.001;
  if (zoomInBtn) zoomInBtn.disabled = zoom >= MAX_ZOOM - 0.001;
}}
function setZoom(nextZoom) {{
  const clamped = clampZoom(nextZoom);
  if (Math.abs(clamped - zoom) < 1e-4) {{
    updateZoomUi();
    return;
  }}
  zoom = clamped;
  render();
}}
function resetView() {{
  rotX = DEFAULT_ROT_X;
  rotY = DEFAULT_ROT_Y;
  explode = DEFAULT_EXPLODE;
  zoom = DEFAULT_ZOOM;
  if (zSlider) zSlider.value = String(DEFAULT_EXPLODE);
  if (zValEl) zValEl.textContent = String(DEFAULT_EXPLODE);
  render();
}}
function computeFitScale() {{
  const aw = Math.max(120, stg.clientWidth - 72);
  const ah = Math.max(120, stg.clientHeight - 72);
  // Reserve ~22% headroom for 3D perspective projection + Z-explode tilt so corners never clip
  fitScale = Math.min(1.0, aw / BASE_W, ah / BASE_H) * 0.78;
}}
function render() {{
  computeFitScale();
  const effScale = fitScale * zoom;
  stack.style.transform = `scale(${{effScale.toFixed(4)}}) rotateX(${{rotX.toFixed(2)}}deg) rotateY(${{rotY.toFixed(2)}}deg)`;
  const zVals = LAYERS.map(l => l.z_cum);
  const zMin = zVals.length ? Math.min(...zVals) : 0;
  const zMax = zVals.length ? Math.max(...zVals) : 0;
  const zMid = 0.5 * (zMin + zMax);
  LAYERS.forEach((l, i) => {{
    const el = document.getElementById("svg_" + i);
    if (el) {{
      const zPx = explode > 0
        ? (l.z_cum - zMid) * explode + i * 0.01
        : (l.z_cum - zMid) * 0.8 + i * 0.01;
      el.style.transform = `translateZ(${{zPx.toFixed(2)}}px)`;
    }}
  }});
  updateZoomUi();
}}
LAYERS.forEach((l, i) => {{
  const s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  s.setAttribute("viewBox", "{vb}");
  s.setAttribute("class", l.is_flat ? "layer-svg flat-glue" : "layer-svg");
  s.id = "svg_" + i;
  s.innerHTML = l.svg_inner;
  stack.appendChild(s);
  const row = document.createElement("div");
  row.className = "row";
  row.innerHTML = `<input type="checkbox" checked data-i="${{i}}"><span class="chip" style="background:${{l.hex}}"></span><div><div>L${{i}}: ${{l.swatch}}</div><div style="color:#8894a8;font-size:10px">${{l.foam_info}}</div></div><span class="${{l.is_flat ? "badge flat" : "badge"}}">${{l.bond}}</span>`;
  row.querySelector("input").onchange = e => {{ document.getElementById("svg_" + i).style.display = e.target.checked ? "block" : "none"; }};
  list.appendChild(row);
}});
zSlider.oninput = e => {{ explode = +e.target.value; zValEl.textContent = explode; render(); }};
if (toolbar) {{
  toolbar.addEventListener("mousedown", e => e.stopPropagation());
  toolbar.addEventListener("touchstart", e => e.stopPropagation(), {{ passive: true }});
}}
if (zoomInBtn) zoomInBtn.addEventListener("click", () => setZoom(zoom + ZOOM_STEP));
if (zoomOutBtn) zoomOutBtn.addEventListener("click", () => setZoom(zoom - ZOOM_STEP));
if (resetViewBtn) resetViewBtn.addEventListener("click", resetView);

stg.addEventListener("wheel", e => {{
  e.preventDefault();
  const delta = Math.max(-120, Math.min(120, -e.deltaY));
  const factor = Math.exp(delta * 0.0025);
  setZoom(zoom * factor);
}}, {{ passive: false }});

stg.addEventListener("mousedown", e => {{
  if (e.button !== 0) return;
  drag = true;
  lx = e.clientX;
  ly = e.clientY;
  stg.classList.add("dragging");
}});
window.addEventListener("mouseup", () => {{
  if (!drag) return;
  drag = false;
  stg.classList.remove("dragging");
}});
window.addEventListener("mousemove", e => {{
  if (!drag) return;
  rotY += (e.clientX - lx) * 0.4;
  rotX -= (e.clientY - ly) * 0.4;
  lx = e.clientX;
  ly = e.clientY;
  render();
}});

function touchDistance(t0, t1) {{
  const dx = t0.clientX - t1.clientX;
  const dy = t0.clientY - t1.clientY;
  return Math.hypot(dx, dy);
}}
stg.addEventListener("touchstart", e => {{
  if (e.touches.length === 1) {{
    drag = true;
    pinchDist = 0;
    lx = e.touches[0].clientX;
    ly = e.touches[0].clientY;
  }} else if (e.touches.length === 2) {{
    drag = false;
    pinchDist = touchDistance(e.touches[0], e.touches[1]);
    pinchStartZoom = zoom;
  }}
}}, {{ passive: true }});
stg.addEventListener("touchmove", e => {{
  if (e.touches.length === 1 && drag) {{
    e.preventDefault();
    rotY += (e.touches[0].clientX - lx) * 0.4;
    rotX -= (e.touches[0].clientY - ly) * 0.4;
    lx = e.touches[0].clientX;
    ly = e.touches[0].clientY;
    render();
  }} else if (e.touches.length === 2 && pinchDist > 0) {{
    e.preventDefault();
    const curDist = touchDistance(e.touches[0], e.touches[1]);
    setZoom(pinchStartZoom * (curDist / pinchDist));
  }}
}}, {{ passive: false }});
stg.addEventListener("touchend", e => {{
  if (e.touches.length < 2) pinchDist = 0;
  if (e.touches.length === 0) drag = false;
}});
stg.addEventListener("touchcancel", () => {{
  pinchDist = 0;
  drag = false;
}});

window.addEventListener("keydown", e => {{
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
  if (e.key === "+" || e.key === "=") {{
    e.preventDefault();
    setZoom(zoom + ZOOM_STEP);
  }} else if (e.key === "-" || e.key === "_") {{
    e.preventDefault();
    setZoom(zoom - ZOOM_STEP);
  }} else if (e.key === "0") {{
    e.preventDefault();
    resetView();
  }}
}});
window.addEventListener("resize", render);
if (typeof ResizeObserver === "function") {{
  new ResizeObserver(render).observe(stg);
}}
render();
</script></body></html>"""


def export_interactive_html(item_id, svg_path, swatches, bondings, placements, mfg_info, out_html, z_mm_list=None):
    """Export self-contained interactive HTML/SVG 3D assembly explorer with explode slider, zoom, and layer toggles."""
    raw = open(svg_path, encoding="utf-8").read()
    root = ET.fromstring(raw)
    vb = root.attrib.get("viewBox", "0 0 600 600")
    vb_parts = [float(x) for x in vb.split()]
    vw, vh = vb_parts[2], vb_parts[3]

    raw_layers = []
    for g in root:
        gid = g.attrib.get("id", f"L{len(raw_layers):02d}")
        paths = []
        for elem in g.iter():
            if elem.tag.endswith("path"):
                d = elem.attrib.get("d", "")
                fill = elem.attrib.get("fill", "none")
                stroke = elem.attrib.get("stroke", "none")
                sw = elem.attrib.get("stroke-width", "0")
                paths.append(f'<path d="{d}" fill="{fill}" fill-rule="nonzero" stroke="{stroke}" stroke-width="{sw}"/>')
        if paths:
            raw_layers.append((gid, "".join(paths)))

    n_layers = len(raw_layers)
    phys_z = (
        [round(float(z), 3) for z in z_mm_list]
        if (z_mm_list is not None and len(z_mm_list) >= n_layers)
        else _derive_physical_z_mm(placements, bondings, n_layers)
    )

    layers_js = []
    for idx, (gid, svg_inner) in enumerate(raw_layers):
        sw_info = swatches[min(idx, len(swatches) - 1)]
        bond = str(bondings[min(idx, len(bondings) - 1)] or "FOAM_TAPE")
        pl = placements[min(idx, len(placements) - 1)] if placements else {"strips": [], "pads": [], "dots": []}
        mount_type = str(pl.get("mount_type") or pl.get("bonding") or bond).upper()
        is_flat = mount_type in ("FLAT_GLUE", "ACETATE_GLUE")
        z_val = float(phys_z[idx]) if idx < len(phys_z) else 0.25
        st_raw = pl.get("strips", [])
        n_st = sum(1 for st in st_raw if st.get("side") != "Pad")
        n_pd = len(pl.get("pads", [])) + sum(1 for st in st_raw if st.get("side") == "Pad") + len(pl.get("dots", []))
        sp_n = max(1, int(pl.get("spacer_layers", 1) or 1))
        host = pl.get("mount_host_layer")
        host_sfx = f" on L{int(host):02d}" if host is not None else ""
        if idx == 0 or mount_type in ("BASE", "BASE_SHEET"):
            foam_lbl = "Base sheet"
        elif is_flat and n_st == 0 and n_pd == 0:
            foam_lbl = f"Flush glue (0.25mm){host_sfx}"
        else:
            parts = []
            if n_st > 0:
                parts.append(f"{n_st} {'strip' if n_st == 1 else 'strips'}")
            if n_pd > 0:
                parts.append(f"{n_pd} {'pad' if n_pd == 1 else 'pads'}")
            sp_sfx = f" (x{sp_n})" if sp_n > 1 else ""
            foam_lbl = (", ".join(parts) if parts else "0 pads") + sp_sfx + host_sfx
        layers_js.append({
            "id": gid, "idx": idx, "swatch": sw_info["swatch_name"], "hex": sw_info["swatch_hex"],
            "bond": mount_type, "is_flat": bool(is_flat),
            "z_mm": round(z_val, 3), "z_cum": round(z_val, 3),
            "mount_host_layer": int(host) if host is not None else None,
            "foam_info": foam_lbl, "svg_inner": svg_inner,
        })

    html = _render_interactive_html(item_id, layers_js, vb, vw, vh, mfg_info)
    open(out_html, "w", encoding="utf-8").write(html)
    return len(html.encode("utf-8"))
