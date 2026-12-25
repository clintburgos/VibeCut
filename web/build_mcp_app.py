"""Single-file MCP App bundler compiling web/index.html, web/styles.css, and web/app.js into ui://vibecut/studio.html."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEB_DIR = ROOT / "web"
MAX_MCP_APP_HTML_BYTES = 10 * 1024 * 1024  # 10 MiB SEP-1865 / Antigravity ceiling

_LINK_CSS_RE = re.compile(
    r'<link\b[^>]*rel=["\']stylesheet["\'][^>]*href=["\']styles\.css(?:\?[^"\']*)?["\'][^>]*/?>',
    re.IGNORECASE,
)
_SCRIPT_JS_RE = re.compile(
    r'<script\b[^>]*src=["\']app\.js(?:\?[^"\']*)?["\'][^>]*>\s*</script>',
    re.IGNORECASE,
)


def _escape_inline_script(js_text: str) -> str:
    """Prevent premature </script> termination inside inline HTML <script> tags."""
    return re.sub(r"</script", r"<\/script", js_text, flags=re.IGNORECASE)


def _escape_inline_style(css_text: str) -> str:
    """Prevent premature </style> termination inside inline HTML <style> tags."""
    return re.sub(r"</style", r"<\/style", css_text, flags=re.IGNORECASE)


def build_mcp_app_html(web_dir: Optional[Path] = None) -> str:
    """Inline styles.css and app.js into index.html for default-src 'none' CSP MCP App rendering."""
    wdir = Path(web_dir or DEFAULT_WEB_DIR).resolve()
    html = (wdir / "index.html").read_text(encoding="utf-8")
    css = (wdir / "styles.css").read_text(encoding="utf-8")
    js = (wdir / "app.js").read_text(encoding="utf-8")

    if not _LINK_CSS_RE.search(html):
        raise ValueError("Could not locate styles.css <link> tag in web/index.html.")
    if not _SCRIPT_JS_RE.search(html):
        raise ValueError("Could not locate app.js <script> tag in web/index.html.")

    inlined_style = f"<style>\n{_escape_inline_style(css)}\n</style>"
    inlined_script = f"<script>\n{_escape_inline_script(js)}\n</script>"

    bundled = _LINK_CSS_RE.sub(lambda _m: inlined_style, html, count=1)
    bundled = _SCRIPT_JS_RE.sub(lambda _m: inlined_script, bundled, count=1)

    encoded = bundled.encode("utf-8")
    if len(encoded) > MAX_MCP_APP_HTML_BYTES:
        raise ValueError(
            f"Bundled MCP App HTML ({len(encoded)} bytes) exceeds 10 MiB limit ({MAX_MCP_APP_HTML_BYTES})."
        )
    return bundled


def main() -> int:
    parser = argparse.ArgumentParser(description="Bundle VibeCut web UI into a single-file MCP App HTML document.")
    parser.add_argument("--web-dir", type=Path, default=DEFAULT_WEB_DIR, help="Source web/ directory")
    parser.add_argument("--out", type=Path, default=None, help="Optional output HTML path (defaults to stdout summary)")
    args = parser.parse_args()

    html = build_mcp_app_html(args.web_dir)
    if args.out is not None:
        out_path = Path(args.out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(html, encoding="utf-8")
        print(f"Wrote {out_path} ({len(html.encode('utf-8'))} bytes)")
    else:
        print(f"Built ui://vibecut/studio.html cleanly ({len(html.encode('utf-8'))} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
