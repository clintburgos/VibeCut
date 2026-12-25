#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ ! -d ".venv" ]]; then
  echo "Error: .venv not found in $SCRIPT_DIR" >&2
  exit 1
fi

if [[ -z "${GEMINI_API_KEY:-}" && -z "${GOOGLE_API_KEY:-}" ]] && command -v zsh >/dev/null 2>&1; then
  _extract_login_key() {
    local var_name="$1"
    local raw
    raw="$(zsh -lic "printf '__CARDSTOCK_KEY__=%s__END__\n' \"\${${var_name}:-}\"" 2>/dev/null || true)"
    printf '%s' "$raw" | sed -n 's/.*__CARDSTOCK_KEY__=\(.*\)__END__.*/\1/p' | tail -n 1
  }
  _login_google_key="$(_extract_login_key GOOGLE_API_KEY)"
  if [[ -n "$_login_google_key" ]]; then
    export GOOGLE_API_KEY="$_login_google_key"
  fi
  _login_gemini_key="$(_extract_login_key GEMINI_API_KEY)"
  if [[ -n "$_login_gemini_key" ]]; then
    export GEMINI_API_KEY="$_login_gemini_key"
  fi
  unset _login_google_key _login_gemini_key
  unset -f _extract_login_key
fi

# shellcheck disable=SC1091
source ".venv/bin/activate"
exec uvicorn server.app:app --host 127.0.0.1 --port 8765
