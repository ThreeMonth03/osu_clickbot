#!/usr/bin/env bash
# Install every locked package: for Linux in .venv, and for Windows in the
# lab folder when this runs in WSL. Running it again changes nothing.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

echo '== Linux: .venv'
UV_PROJECT_ENVIRONMENT="$PWD/.venv" \
  uv sync --project dependencies --frozen --only-group linux

command -v powershell.exe >/dev/null || exit 0  # Not in WSL.
home=$(powershell.exe -NoProfile -Command '$env:USERPROFILE' | tr -d '\r')
lab=$(wslpath "$home")/osu-ai-lab
uv=$lab/tools/uv.exe
[[ -x "$uv" ]] || uv=$(command -v uv.exe) || {
  echo 'Install uv on Windows first: https://docs.astral.sh/uv/' >&2
  exit 1
}
echo '== Windows: osu-ai-lab\.venv'
UV_PROJECT_ENVIRONMENT="$home\\osu-ai-lab\\.venv" \
  WSLENV="UV_PROJECT_ENVIRONMENT:${WSLENV:-}" \
  "$uv" sync --project "$(wslpath -w dependencies)" --frozen \
  --only-group windows
