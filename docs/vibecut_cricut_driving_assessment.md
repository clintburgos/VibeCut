# VibeCut Cricut Driving Feasibility & Architecture Assessment

**Scope & Compliance Boundary:** This assessment evaluates direct hardware driving versus sanctioned local Cricut Design Space orchestration for the **Cricut Joy Xtra**. All findings are grounded strictly in public Cricut hardware/software documentation and observed sanctioned local interfaces (`http://127.0.0.1:9222` Electron CDP, `window.ipcBridge.addSvgToCanvas`, and Design Space DOM `data-test-id` controls). Zero binary disassembly, WASM bytecode decompilation, DRM/cloud-authentication circumvention, or undocumented host/wire-protocol probing was performed or is proposed.

---

## 1. Executive Verdict

| Dimension | Direct Machine Driving (USB / BLE) | Sanctioned `:9222` Design Space Orchestration |
|---|---|---|
| **Feasibility / Sanction Status** | **NOT feasible / NOT sanctioned** | **Feasible & Operational** (local Electron CDP + Design Space) |
| **Transport & Auth** | Undocumented binary USB HID/serial & BLE GATT protocols gated by Cricut Cloud device activation & session keys | Local loopback Electron CDP (`127.0.0.1:9222`) driving user's authenticated Cricut Design Space desktop session |
| **SVG & Toolpath Compilation** | No public Joy Xtra wire dialect (not G-code, GPGL, or HPGL) or public cutting SDK | `window.ipcBridge.addSvgToCanvas` feeds Design Space's native `CriCanvas` 1:1 mm compiler (`Cut`, `Draw`, `AttachedGraphic`) |
| **Material & Pressure Control** | Cut force, multi-pass, and blade-offset kinematics reside in proprietary Design Space / firmware tables | Automates `Set Base Material` / `Browse All Materials` (`CRICUT_FINISH_MATERIAL_MAP` + `JOY_XTRA_CARDSTOCK_MATERIALS`) |
| **Pre-Cut Verification** | No sanctioned way to query machine/mat state without Design Space | Phase-aware DOM inspection (`verify_design_space_layers`) verifies layers, Pen/Cut attachment, mats, and blocking dialogs |
| **Physical Safety Gate** | High risk of unvalidated blade crashes or firmware bricking | Strictly human-gated local **Go** trigger (`confirmed_by_user` + `mat_readiness_confirmed` + 3-point checklist + live modal/material guards) |

---

## 2. Option A: Direct Machine Driving Assessment (USB / BLE / Firmware)

### 2.1 Protocol, Authentication & SDK Barriers
1. **No Public Cutting SDK or Open Motion Dialect:** Unlike hobbyist plotters or CNCs that accept documented plain-text G-code, HPGL, or Silhouette GPGL streams, Cricut Joy Xtra exposes no public developer SDK, documented serial/USB-HID command reference, or open BLE GATT motion specification.
2. **Cloud-Coupled Machine Activation & Session Authentication:** Public Cricut setup and connectivity documentation establishes that Cricut machines require Cricut Design Space and an authenticated Cricut account for machine registration, firmware updates, and cut-session authorization over USB or Bluetooth Low Energy.
3. **Proprietary Machine Kinematics & Material Force Tables:** Cricut Design Space manages Joy Xtra's trailing swivel-blade offset compensation, tool-clamp prompts (`Fine-Point Blade` vs `Joy Fine-Point Pen 0.4 mm`), mat roller margins (`MARSMAT85X11`, `0.125 in` / `3.175 mm` perimeter padding), and per-material cut pressure / multi-pass profiles internally.

### 2.2 Compliance & Maintainability Verdict
Attempting to drive the Cricut Joy Xtra directly over USB or BLE would require reverse-engineering proprietary firmware, encrypted device/cloud handshakes, and compiled application binaries—violating security/compliance boundaries and breaking on every Design Space or Joy Xtra firmware update.

**Verdict:** Direct USB/BLE machine driving is **not feasible and not sanctioned**.

---

## 3. Option B: Sanctioned `:9222` Design Space Orchestration Architecture

### 3.1 Control Plane (`127.0.0.1:9222` Loopback CDP + IPC + DOM)
Cricut Design Space Desktop (Electron) can be launched with `--remote-debugging-port=9222` (`engine/cricut_bridge.py:launch_bridge_mode`), exposing a strictly loopback-restricted Chrome DevTools Protocol (CDP) endpoint (`_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}`).

`CricutDesignSpaceBridge` locates the active `CANVAS` renderer target (`design-space-app/index.html`) exposing `window.ipcBridge` and orchestrates four sanctioned capabilities while leaving firmware auth, BLE/USB transport, and physical motion execution inside Design Space:

```
Cardstock Studio / MCP
  │
  ├─► 1. SVG Ingestion (ensure_cricut_svg_schema + normalize_joy_xtra_pens)
  │       └─► window.ipcBridge.addSvgToCanvas('AddSvgToCanvas', { svg, showSaveToast: false })
  │
  ├─► 2. Phase-Aware Layer Verification (verify_design_space_layers)
  │       ├─► #/design/...       Canvas Layers Panel + TopBar dims + MakeIt readiness
  │       ├─► #/mat/preview      [data-test-id="Mat-Control"] mat/Pen/Cut summary
  │       └─► #/mat/machine      Active machine panel + cached pre-Make-It reconciliation
  │
  ├─► 3. Material Selection (select_material_and_continue)
  │       └─► expand_cricut_material_search_candidates() -> Popular Cards / Browse All Materials
  │
  └─► 4. Human-Gated Cut Trigger (trigger_mat_action)
          └─► Requires confirmed_by_user=True + mat_readiness_confirmed=True + readiness_checklist
              + zero blocking modals + selected_material set + Go button enabled
```

### 3.2 Sanctioned Capability Matrix

#### 1. SVG Ingestion (`window.ipcBridge.addSvgToCanvas`)
- **Pre-Ingestion Normalization (`ensure_cricut_svg_schema`):** Validates against `validate_svg_design_space_import(..., require_cricut_attrs=True)`. If any namespace, `cricut:displayName`, `cricut:layer*`, or `*_PenGroup` child ordering (`*_Cut` before `*_Pen_*`) is incomplete, `normalize_svg_for_design_space` normalizes the XML safely before injection.
- **Pen Normalization (`normalize_joy_xtra_pens`):** Snaps `Draw` paths to official 31-color `JOY_XTRA_FINE_PENS` hexes and exact `1.1338582677165354pt` (`0.40 mm` IEEE-754) stroke width so Design Space does not block on `Pen incompatible`.
- **1:1 Millimeter Scale & Layer Separation:** `window.ipcBridge.addSvgToCanvas` preserves `width="...mm"`, `height="...mm"`, `viewBox`, ascending `L00..LNN` XML order (descending Canvas Layers Panel order), and `AttachedGraphic` Pen+Cut pairing.

#### 2. Material Selection (`contracts.py` + `select_material_and_continue`)
- **Preset & GSM Catalog (`contracts.py`):**
  - `CRICUT_FINISH_MATERIAL_MAP` maps finishes (`matte`, `glitter`, `shimmer`, `metallic_foil`, `vellum`).
  - `JOY_XTRA_CARDSTOCK_MATERIALS` adds GSM/lb cardstock presets: `Light Cardstock (65 lb)` (`176 gsm`), `Medium Cardstock (80 lb)` (`216 gsm`), `Heavy Cardstock (100 lb)` (`270 gsm`), `Glitter Cardstock`, `Shimmer Paper / Glitter Cardstock (Light)`, `Foil Poster Board / Metallic Cardstock`, and `Vellum`.
  - `resolve_cricut_material_query(material_query, finish, weight_gsm)` and `expand_cricut_material_search_candidates(...)` split `/` aliases (`"A / B"` → `["A", "B"]`) and strip parenthetical weights/qualifiers (`"Medium Cardstock (80 lb)"` → `"Medium Cardstock"`) while preserving exact-match priority.
- **Deterministic Selection (`select_material_and_continue`):** Searches `BrowseMaterials-Search-Input` with concise candidates, scores `material-row .material-group__row` and `[data-test-id="SelectMaterial-Card-Div"]` (preferring exact over substring matches in candidate order), handles `BrowseAllMaterials-Link-Div` / `MatFooter-Done-Button`, reports `matched_text` and `material_verified`, and **never** clicks `Go`.

#### 3. Phase-Aware Pre-Cut Layer Verification (`verify_design_space_layers`)
`verify_design_space_layers` compares expected SVG manifest metrics (parsed via `validate_svg_design_space_import` when `svg_path` is provided) against live `:9222` DOM state across every Design Space route:
- **`dialog_prompt`:** Fails immediately (`ok=False, verified=False`) with `[data-test-id="Dialog-Prompt-Title"]`.
- **`canvas` (`#/design/...`):** Inspects Canvas Layers Panel rows (`Lnn_` order `[LNN..L00]` and count) and TopBar dimensions (`TopBar-Width-Input`, `TopBar-Height-Input`, tolerating mm or inch UI units), gracefully recording `canvas_dom_layer_rows_found: 0` (`canvas_dom_partial`) if the panel is virtualized/collapsed without false-crashing.
- **`mat_preview` (`#/mat/preview`):** Inspects `[data-test-id="Mat-Control"]` summaries (`visible_mat_count`, `has_pen`, `has_cut`) and ensures mat/Pen/Cut parity.
- **`select_material` / `cutting` / `tool_change_required` (`#/mat/machine`):** Verifies active machine panels (`SelectMaterial-Expansion-Panel`, `LoadStep-Expansion-Panel`, `SetLoadGo-ComingUpTool-Text`) and reconciles against the cached pre-Make-It / Mat-Preview verification snapshot (`verification_scope: "mat_machine_active"`).
- **`send_svg_to_design_space` Integration:** Automatically verifies Canvas before clicking `Make It` and re-verifies Mat Preview when `auto_make=True`, caching the snapshot and exposing `"layer_verification"`.

#### 4. Strictly Human-Gated Local Go Confirmation (`trigger_mat_action`)
No automated ingestion, verification, or material-selection path can initiate a physical blade pass:
1. **Explicit Human Flags (`CricutConfirmationRequiredError` → HTTP 403):** Calling `trigger_mat_action("go")` without BOTH `confirmed_by_user=True` AND `mat_readiness_confirmed=True` raises `CricutConfirmationRequiredError` **before** opening any CDP socket.
2. **Checklist Integrity (`readiness_checklist is not None`):** When supplied (strictly checked via `is not None`, preventing `{}` truthiness bypasses), `"mat_loaded"`, `"tool_clamped"`, and `"area_clear"` must all be strictly `True`.
3. **Live UI Safety Guards (`CricutSafetyBlockError` → HTTP 409):** Before clicking `MatFooter-Go-Button` / `ToolChangeModal-Go-Button`, the bridge inspects `get_cut_state()` and blocks if any modal (`dialog_prompt`, `machine_connect`, `browse_materials`, `mat_type_modal`) is active, if `selected_material` is unset on `/mat/machine`, if `controls["go"]["enabled"]` is `False`, or if cached layer verification failed.
4. **Per-Mat Re-Confirmation:** Non-destructive mat navigation (`unload`, `next_mat`, `finish`) remains lightweight, while every subsequent mat's `go` pass requires a fresh explicit human readiness confirmation.

---

## 4. Operational Constraints & Risk Mitigations

1. **CDP Launch Flag Required:** Electron's `:9222` debugger is disabled by default; users must start Design Space via VibeCut's `launch_bridge_mode` (or `--remote-debugging-port=9222`).
2. **DOM Selector Evolution:** Future Design Space updates may rename `data-test-id` attributes or virtualize Canvas layer lists. `verify_design_space_layers` isolates selector probes inside `_inspect_canvas_dom` / `_inspect_machine_dom` and degrades gracefully (`canvas_dom_partial`) on virtualized lists rather than silently skipping safety checks.
3. **User-Space Machine Connectivity:** Physical USB/BLE pairing and Joy Xtra machine power remain owned by Design Space (`machine_connect` phase detection cleanly pauses automation and prompts the human).
