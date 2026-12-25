#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLUGIN_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

find_repo_root() {
  local dir="$PLUGIN_DIR"
  while [[ "$dir" != "/" ]]; do
    if [[ -f "$dir/mcp_server/vibecut_mcp.py" && -f "$dir/contracts.py" ]]; then
      printf '%s\n' "$dir"
      return 0
    fi
    dir="$(dirname "$dir")"
  done
  if [[ -n "${VIBECUT_REPO_ROOT:-}" && -f "${VIBECUT_REPO_ROOT}/mcp_server/vibecut_mcp.py" ]]; then
    printf '%s\n' "${VIBECUT_REPO_ROOT}"
    return 0
  fi
  return 1
}

REPO_ROOT="$(find_repo_root)"
if [[ -z "$REPO_ROOT" ]]; then
  echo "Error: Could not locate VibeCut repository root (mcp_server/vibecut_mcp.py)." >&2
  exit 1
fi

if [[ -x "$REPO_ROOT/.venv/bin/python3" ]]; then
  PY_BIN="$REPO_ROOT/.venv/bin/python3"
elif command -v python3 >/dev/null 2>&1; then
  PY_BIN="$(command -v python3)"
else
  echo "Error: python3 not found." >&2
  exit 1
fi

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
cd "$REPO_ROOT"
exec "$PY_BIN" -m mcp_server.vibecut_mcp "$@"
