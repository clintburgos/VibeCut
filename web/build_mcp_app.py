"""Single-file MCP App bundler compiling all local CSS and JS modules in web/index.html into ui://vibecut/studio.html."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEB_DIR = ROOT / "web"
MAX_MCP_APP_HTML_BYTES = 10 * 1024 * 1024  # 10 MiB SEP-1865 / Antigravity ceiling

_LINK_CSS_TAG_RE = re.compile(
    r'<link\b[^>]*rel=["\']stylesheet["\'][^>]*href=["\']([^"\'?#]+)(?:\?[^"\']*)?["\'][^>]*/?>',
    re.IGNORECASE,
)
_SCRIPT_SRC_TAG_RE = re.compile(
    r'<script\b[^>]*src=["\']([^"\'?#]+)(?:\?[^"\']*)?["\'][^>]*>\s*</script>',
    re.IGNORECASE,
)


def _escape_inline_script(js_text: str) -> str:
    """Prevent premature </script> termination inside inline HTML <script> tags."""
    return re.sub(r"</script", r"<\/script", js_text, flags=re.IGNORECASE)


def _escape_inline_style(css_text: str) -> str:
    """Prevent premature </style> termination inside inline HTML <style> tags."""
    return re.sub(r"</style", r"<\/style", css_text, flags=re.IGNORECASE)


def _resolve_confined_web_asset(wdir: Path, rel_ref: str) -> Path:
    """Resolve a local asset reference strictly inside web_dir without symlink escape."""
    if not rel_ref or rel_ref.startswith(("http://", "https://", "//", "/")):
        raise ValueError(f"External or absolute asset URI not allowed in default-src 'none' MCP App: {rel_ref!r}")
    raw_cand = wdir / rel_ref
    if raw_cand.is_symlink():
        raise ValueError(f"Symlinked web asset not allowed in MCP App bundle: {rel_ref!r}")
    cand = raw_cand.resolve()
    if not cand.is_relative_to(wdir) or not cand.is_file():
        raise ValueError(f"Missing or unconfined web asset referenced in index.html: {rel_ref!r}")
    return cand


def build_mcp_app_html(web_dir: Optional[Path] = None) -> str:
    """Inline all local stylesheet <link> and <script src> assets into index.html for default-src 'none' CSP."""
    wdir = Path(web_dir or DEFAULT_WEB_DIR).resolve()
    html = (wdir / "index.html").read_text(encoding="utf-8")

    css_count = 0
    js_count = 0

    def _replace_css(match: re.Match[str]) -> str:
        nonlocal css_count
        css_path = _resolve_confined_web_asset(wdir, match.group(1))
        css_count += 1
        css_text = css_path.read_text(encoding="utf-8")
        return f"<style>\n/* {css_path.name} */\n{_escape_inline_style(css_text)}\n</style>"

    def _replace_js(match: re.Match[str]) -> str:
        nonlocal js_count
        js_path = _resolve_confined_web_asset(wdir, match.group(1))
        js_count += 1
        js_text = js_path.read_text(encoding="utf-8")
        return f"<script>\n/* {js_path.name} */\n{_escape_inline_script(js_text)}\n</script>"

    bundled = _LINK_CSS_TAG_RE.sub(_replace_css, html)
    bundled = _SCRIPT_SRC_TAG_RE.sub(_replace_js, bundled)

    if css_count == 0:
        raise ValueError("Could not locate any stylesheet <link> tags in web/index.html.")
    if js_count == 0:
        raise ValueError("Could not locate any <script src=...> tags in web/index.html.")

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
