# Cardstock Studio REST API Contract

Base URL: `http://127.0.0.1:8765` (static SPA mounted at `/`)

## Endpoints

### `GET /api/health`
Response `200`:
```json
{
  "status": "ok",
  "has_gemini_key": false,
  "converters": [
    {"id": "v8_peel_hardened", "description": "..."}
  ]
}
```

### `GET /api/samples`
Response `200`:
```json
{
  "samples": [
    {
      "id": "ramen_shop",
      "title": "Cozy Ramen Shop",
      "prompt": "5x7 shadowbox with scalloped frame of a cozy ramen shop at night with RAMEN HOUSE sign",
      "mode": "shadowbox_framed",
      "size_preset": "5x7",
      "frame_shape": "scalloped",
      "thumb_url": "/api/samples/ramen_shop.jpg"
    }
  ]
}
```

### `GET /api/samples/{filename}`
Serves starter sample artwork image (`image/jpeg` or `image/png`).

### `POST /api/optimize-prompt`
Request JSON: `{"prompt": "...", "mode": "shadowbox_framed", "custom_text": null}`
Response `200`:
```json
{
  "optimized_prompt": "...",
  "parsed_spec": {"mode": "...", "w_mm": 127.0, "h_mm": 177.8, "frame_shape": "...", "pack_theme": "..."}
}
```

### `POST /api/generate`
`multipart/form-data`:
- `prompt`: string (required)
- `mode`: string (`shadowbox_framed` | `diecut_cake_topper` | `diecut_ornament` | `led_lightbox` | `photo_shadowbox`)
- `size_preset`: string (`5x7` | `6in` | `8x8` | `4in`)
- `frame_shape`: string (`arch` | `oval` | `scalloped` | `none`)
- `filigree_style`: string (`none` | `botanical` | `mandala` | `art_deco`)
- `pack_theme`: string (`Custom_72_Swatch` | `Autumn_Terracotta` | `Coastal_Breeze` | `Pastel_Nursery` | `Midnight_Gold`)
- `max_layers`: int (`6..14`, default `10`)
- `custom_text`: optional string
- `converter_id`: string (default `v8_peel_hardened`)
- `sample_id`: optional string (e.g. `ramen_shop`)
- `api_key`: optional string (Gemini API key if generating raster from prompt)
- `file`: optional image file upload

Response `200`: `BundleResult` JSON:
```json
{
  "project_id": "proj_...",
  "version": 1,
  "spec": {...},
  "edit_history": [],
  "layers": 10,
  "mats": 10,
  "pen_layers": 1,
  "svg_kb": 119.3,
  "est_cut_min": 14.3,
  "est_cost_usd": 2.54,
  "qa_score": "10/10",
  "qa_overall": "PASS",
  "qa_checks": {"1_wasm_fit": true, "...": true},
  "wasm_pass": true,
  "swatches": [{"layer_idx": 0, "swatch_name": "...", "swatch_hex": "#...", "bonding": "BASE_SHEET"}],
  "files": {
    "preview_25d": "/api/projects/proj_.../files/preview_25d.png",
    "blueprint_png": "/api/projects/proj_.../files/assembly_blueprint.png",
    "explorer_html": "/api/projects/proj_.../files/3d_explorer.html",
    "cricut_svg": "/api/projects/proj_.../files/cricut_joy_xtra.svg",
    "bundle_zip": "/api/projects/proj_.../files/bundle.zip",
    "source_img": "/api/projects/proj_.../files/source.png"
  },
  "compiled_w_mm": 127.0,
  "compiled_h_mm": 177.8
}
```
Note: `spec.w_mm` / `spec.h_mm` record the requested bounding-box dimensions, whereas `compiled_w_mm` / `compiled_h_mm` record the exact compiled 1:1 mm outer dimensions emitted in `cricut_joy_xtra.svg` (which differ on aspect-preserving die-cut crafts).

### `POST /api/generate/stream`
Accepts the same `multipart/form-data` payload as `POST /api/generate` and streams live `text/event-stream` (`data: <json>\n\n`) intermediate progress events:
- `plan`: planned pipeline stages and visual milestone slots (`source`, `decomposed`, `shaped`, `preview_25d`).
- `stage`: per-stage live updates (`status`: `active` | `retrying` | `done`, `message`, `detail`, `progress_pct`, optional `preview` thumbnail data URL, optional `swatches`).
- `complete`: terminal event with the final `bundle` (`BundleResult` JSON).
- `error`: terminal event with `{status_code, detail}` when generation fails after streaming begins.

### `POST /api/projects/{project_id}/edit`
Request JSON: `{"edit_prompt": "Change to arch frame, add botanical filigree, simplify to 10 layers"}`
Response `200`: updated `BundleResult` JSON (`version` incremented).

### `POST /api/projects/{project_id}/edit/stream`
Accepts the same JSON payload as `POST /api/projects/{project_id}/edit` and streams the same `text/event-stream` (`plan`, `stage`, `complete`, `error`) events as `/api/generate/stream`.

### `GET /api/projects`
Response `200`: `{"projects": [<BundleResult>, ...]}`

### `GET /api/projects/{project_id}`
Response `200`: `<BundleResult>`

### `GET /api/projects/{project_id}/files/{filename}`
Serves artifact file (`?download=1` adds `Content-Disposition: attachment`).
