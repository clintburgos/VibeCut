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

resolve_python_bin() {
  if [[ -n "${VIBECUT_PYTHON:-}" && -x "${VIBECUT_PYTHON}" ]]; then
    printf '%s\n' "${VIBECUT_PYTHON}"
    return 0
  fi
  if [[ -x "$REPO_ROOT/.venv/bin/python3" ]]; then
    printf '%s\n' "$REPO_ROOT/.venv/bin/python3"
    return 0
  fi
  if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python3" ]]; then
    printf '%s\n' "${VIRTUAL_ENV}/bin/python3"
    return 0
  fi
  if command -v git >/dev/null 2>&1; then
    local common_dir main_root
    common_dir="$(cd "$REPO_ROOT" && cd "$(git rev-parse --git-common-dir 2>/dev/null)" 2>/dev/null && pwd || true)"
    if [[ -n "$common_dir" ]]; then
      main_root="$(dirname "$common_dir")"
      if [[ -x "$main_root/.venv/bin/python3" ]]; then
        printf '%s\n' "$main_root/.venv/bin/python3"
        return 0
      fi
    fi
  fi
  if command -v python3 >/dev/null 2>&1; then
    command -v python3
    return 0
  fi
  return 1
}

PY_BIN="$(resolve_python_bin || true)"
if [[ -z "$PY_BIN" ]]; then
  echo "Error: python3 not found." >&2
  exit 1
fi

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
cd "$REPO_ROOT"
exec "$PY_BIN" -m mcp_server.vibecut_mcp "$@"
