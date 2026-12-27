# Cardstock Studio

Local studio that adapts prompts, photos, or samples into certified multi-layer cardstock cut bundles for **Cricut Joy Xtra**.

## Philosophy

Cardstock Studio treats physical paper craft like a **Book-to-Movie adaptation**, not a lossy raster trace:

- **Paper carries whole constructive objects and depth**: underlying layers synthesize whole amodal backing silhouettes (`0.45 mm` anti-peek setback) beneath foreground overlays while cutting open only true lower-Z see-through apertures; physical `1.6 mm` foam spacers cast real shadows.
- **Fine-point pen carries micro-detail** (eyes, whiskers, lettering, mullions) inside solid host sheets.
- **Minimal tech layer**: pure stdlib contracts, isolated concepts, deterministic geometry guards, and a declarative sync bus—no unnecessary frameworks.

## Architecture

8 isolated **WYSIWID Concepts** in [`concepts/`](concepts) share only [`contracts.py`](contracts.py) and communicate strictly through [`STUDIO_BUS`](syncs/studio_syncs.py) (`SyncBus`, 30 declarative rules). [`engine/orchestrator.py`](engine/orchestrator.py) drives post-bus refinement.

| Layer | Module | Role |
| :--- | :--- | :--- |
| Contracts | [`contracts.py`](contracts.py) | Pure-stdlib DTOs, physical Joy Xtra limits, 72 swatches, 31 Joy Fine-Point Pens |
| Sync Bus | [`syncs/engine.py`](syncs/engine.py), [`syncs/studio_syncs.py`](syncs/studio_syncs.py) | Declarative event mediation across all 8 concepts |
| Orchestrator | [`engine/orchestrator.py`](engine/orchestrator.py) | Runs `STUDIO_BUS`, hybrid millimeter CSG upgrade, and physics/LLM refinement rounds |
| Maker Suite | [`engine/maker_suite.py`](engine/maker_suite.py) | `20×20 mm` test coupons, US Letter trim guides, `L00` pen colophons/keepsake pockets/inlays, Gentle-Hands ergonomics & `30/45/60 min` budgets, `Tsuri` heatmaps & `90°` stacking jigs |
| Swarm | [`vendor/py/shadowbox_swarm_personas.py`](vendor/py/shadowbox_swarm_personas.py) | 1–4 sliding-scale personas (`director`, `spirit_critic`, `craft_architect`, `cricut_specialist`) |
| Server / UI / MCP | [`server/app.py`](server/app.py), [`web/`](web), [`mcp_server/vibecut_mcp.py`](mcp_server/vibecut_mcp.py) | FastAPI REST/SSE API (`/api/*`), Spatial Reticle SPA (`http://127.0.0.1:8765`), and stdio MCP App |
| Verification | [`qa/`](qa) | AST/runtime isolation lint, 10-point QA gate, `CriCanvas.wasm` & `VirtualCricutVM` audits, 4 adversarial fuzz suites, UI goldens, and live E2E |

**Gemini 4 Swarm Model Routing**: text/vision reasoning prefers `gemini-4-neon` → `gemini-4-carbon` → `gemini-4-helium` → `gemini-4-hydrogen` (with Gemini 3.x / 2.5 fallbacks); image realization prefers `gemini-nano-banana-3` (with `gemini-3.1-flash-image` / `gemini-3-pro-image` / `gemini-2.5-flash-image` fallbacks). Without a key, deterministic millimeter advisors and offline converters keep the studio functional.

## Quick Start

```bash
./run.sh
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765).

`run.sh` resolves `GEMINI_API_KEY` or `GOOGLE_API_KEY` from your current environment; if neither is set, it reads them safely from an interactive login `zsh` shell without printing key values. You can also supply a key per request in the UI.

## Iterative Workflow Checkpoints

Every project persists stage artifacts (`source.png`, `adapted.png`, `adaptation_plan.json`, `state_masks.npz`, `state_meta.json`, `orchestration_trace.json`, `layer_contact_sheet.png`) so you can iterate without regenerating from scratch:

```text
source  ──▶  adapted  ──▶  layers  ──▶  compile & certify
```

| Action | Endpoint (also `/stream` SSE) | Behavior |
| :--- | :--- | :--- |
| Generate | `POST /api/generate` | Full `source → adapted → layers → bundle` pipeline |
| Staged studio & reticle | `POST /api/projects/stage`, `POST /api/projects/{id}/annotations` | Checkpoint staging (`source`, `adapted`, `build`) with `0..1000` `bbox_1000` spatial reticle pins |
| Resume checkpoint | `POST /api/projects/{id}/resume` | Re-run from `resume_from` in `source`, `adapted`, or `layers` (replaces a separate revert route) |
| Recolor layers | `POST /api/projects/{id}/recolor-layers` (alias `/recolor`) | Override per-layer cardstock hexes (`0`-based index) and resume from `layers` |
| Maker Suite | `GET /api/projects/{id}/maker-suite`, `POST /api/maker-suite/preview` | Materialize or preview `test_cut_coupon.svg`, `registration_jig.svg`, `tsuri_heatmap.json`, `L00` heirloom upgrades, and Gentle-Hands/time-budget telemetry |
| Natural-language edit | `POST /api/projects/{id}/edit` | Apply edit delta (`parse_edit`) and re-certify |
| Re-convert | `POST /api/projects/{id}/reconvert` | Switch converter backend on existing source artwork |

## Cricut Joy Xtra Export & CDP Bridge

- **Native `AttachedGraphic` SVG & Import Validator**: [`vendor/py/svg_design_space_validator.py`](vendor/py/svg_design_space_validator.py) and [`engine/cricut_bridge.py`](engine/cricut_bridge.py) enforce `http://developer.cricut.com/schemas/svg/v1` metadata (`cricut:displayName`, `AttachedGraphic`, `*_Cut` before `*_Pen_*`), sequential `L00..LNN` layer ordering, unlocked cut-hex separation so Design Space never merges distinct Z-layers onto one mat, and exact `1.1338582677165354pt` (`0.40 mm` IEEE-754) Joy Fine-Point Pen strokes.
- **Manual Import**: Upload `cricut_joy_xtra.svg` (or extract from `bundle.zip`) in Cricut Design Space → **Ungroup** → verify `Pen` attachments → **Make** on **Cricut Joy Xtra**.
- **Sanctioned CDP Bridge (`:9222`)**: `/api/cricut/status`, `/api/cricut/launch-bridge`, `/api/projects/{id}/cricut/send`, `/api/cricut/verify-layers`, `/api/cricut/cut-state`, `/api/cricut/select-material`, and `/api/cricut/mat-action` (see [`docs/vibecut_cricut_driving_assessment.md`](docs/vibecut_cricut_driving_assessment.md)). Sending and material selection **never** click physical **Go**—triggering `go` requires explicit human confirmation, 3-point mat readiness (`mat_loaded`, `tool_clamped`, `area_clear`), verified layers/material, and zero active modals.

## Verification

```bash
# 1. Strict AST & runtime isolation + frontend syntax check
.venv/bin/python3 qa/check_architecture.py
node --check web/app.js

# 2. Adversarial geometry, Maker-Suite, sandboxed UI/MCP-App & cross-feature fuzz suites (--quick or --soak --seed <N>)
.venv/bin/python3 -u qa/fuzz_studio_and_geometry.py --quick
.venv/bin/python3 -u qa/fuzz_maker_suite.py --quick
.venv/bin/python3 -u qa/fuzz_ui_and_mcp_app.py --quick
.venv/bin/python3 -u qa/fuzz_cross_feature_interactions.py --quick

# 3. Design Space SVG import, :9222 bridge safety, object-native layering, smoke, UI goldens & E2E
.venv/bin/python3 -u qa/test_cricut_ds_import_validation.py
.venv/bin/python3 -u qa/test_cricut_bridge_automation.py
.venv/bin/python3 -u qa/test_object_native_amodal.py
.venv/bin/python3 -u qa/smoke_test.py
.venv/bin/python3 -u qa/test_custom_colors_and_finishes_e2e.py
.venv/bin/python3 -u qa/test_chat_studio_ux.py
.venv/bin/python3 -u qa/test_ui_e2e_and_goldens.py
.venv/bin/python3 -u qa/test_iterative_flows_e2e.py --live
```

### Optional Local `CriCanvas.wasm` Audit Setup

Proprietary third-party Cricut Design Space runtime artifacts (`qa/wasm/CriCanvas.wasm`, `qa/wasm/cricanvas_test_bundle.mjs`, and `qa/wasm/found_MachineFamilies.json`) are excluded via `.gitignore` and are not redistributed in this repository. Only the repo-authored audit harness (`qa/wasm/audit_joy_xtra.mjs` and `qa/wasm_runner.py`) is tracked.

- **Without those local files**: the pure-Python 10-point QA gate, `VirtualCricutVM` offline physics audit, and architecture checks run normally without `CriCanvas.wasm`.
- **With those local files supplied in `qa/wasm/` (and Node.js installed)**: `qa/wasm_runner.py` and `qa/wasm/audit_joy_xtra.mjs` automatically execute 1:1 Joy Xtra `MARSMAT85X11` mat-packing, layer-parity, pen-nib, and scale-accuracy audits (`node qa/wasm/audit_joy_xtra.mjs --single <svg_path> <expect_pen> <w_mm> <h_mm>`).
