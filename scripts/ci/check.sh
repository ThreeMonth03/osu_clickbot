#!/usr/bin/env bash
# Run every check, or only the lanes named as arguments. Lanes run in parallel.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONDONTWRITEBYTECODE=1

ALL=(lint types layers unused complexity secrets packages tests)
code=(src scripts tests)

tool() { uv run --project dependencies/lint --frozen --quiet "$@"; }

lane_lint() {
  tool ruff check --no-cache "${code[@]}"
  tool ruff format --no-cache --check "${code[@]}"
}

lane_types() { tool basedpyright --pythonpath .venv/bin/python; }

lane_layers() { PYTHONPATH=src tool lint-imports --no-cache; }

lane_unused() { tool vulture "${code[@]}" --min-confidence 100; }

lane_complexity() {
  tool complexipy "${code[@]}" --max-complexity-allowed 15 --failed
  local long
  long=$(find "${code[@]}" -name '*.py' -exec awk \
    'ENDFILE { if (FNR > 1000) print FILENAME ": " FNR " lines" }' {} +)
  if [[ -n "$long" ]]; then
    echo "$long"
    return 1
  fi
}

# Everything Git would publish: tracked files and new ones it does not ignore.
published() { git ls-files -z --cached --others --exclude-standard; }

lane_secrets() {
  local found
  # Both lists hold a checksum in every entry, and nothing secret.
  local checksums='^(dependencies/lint/uv.lock|src/osu_vision/datasets/library.json)$'
  found=$(published | grep -zvE "$checksums" |
    xargs -0 uv run --project dependencies/lint --frozen --quiet \
      detect-secrets-hook) || {
    echo "$found"
    return 1
  }
  # Home folders name a person.
  if published | xargs -0 grep -nIiE \
    '(^|[^[:alnum:]_.])(/home/|/users/|[a-z]:[\\/]+users[\\/]+)[[:alnum:]]'; then
    echo 'Personal path found: use $HOME, $env:USERPROFILE or Path.home().'
    return 1
  fi
}

# Known vulnerabilities in the runtime locks and in the check tools.
lane_packages() {
  local status=0
  for lock in dependencies/wsl.lock dependencies/windows.txt; do
    echo "== $lock"
    # The +cu126 build tag is not on PyPI; the advisory data has no tag.
    sed 's/+cu[0-9]*//' "$lock" |
      tool pip-audit --disable-pip --no-deps --progress-spinner off \
        --requirement /dev/stdin || status=1
  done
  return "$status"
}

lane_tests() { .venv/bin/python -m pytest -q; }

if [[ "${1:-}" == format ]]; then
  tool ruff check --no-cache --fix-only "${code[@]}"
  tool ruff format --no-cache "${code[@]}"
  shift
  (($#)) || exit 0  # Lanes named after it still run.
fi

lanes=("$@")
((${#lanes[@]})) || lanes=("${ALL[@]}")
logs=$(mktemp -d)
trap 'rm -rf "$logs"' EXIT
declare -A running
for lane in "${lanes[@]}"; do
  declare -F "lane_$lane" >/dev/null || {
    echo "Unknown lane: $lane. Use: ${ALL[*]}" >&2
    exit 2
  }
  (set -e; "lane_$lane") >"$logs/$lane" 2>&1 &
  running[$lane]=$!
done
failed=0
for lane in "${lanes[@]}"; do
  if wait "${running[$lane]}"; then
    echo "ok    $lane"
  else
    echo "FAIL  $lane"
    sed 's/^/      /' "$logs/$lane"
    failed=1
  fi
done
exit "$failed"
