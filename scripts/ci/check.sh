#!/usr/bin/env bash
# Run every check, or only the lanes named as arguments. Lanes run in parallel.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONDONTWRITEBYTECODE=1

ALL=(lint types layers unused complexity secrets packages tests)
code=(src scripts tests)

tool() {
  uv run --project dependencies --only-group checks --frozen --quiet "$@"
}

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
  long=$(find "${code[@]}" -name '*.py' -exec wc -l {} + |
    awk '$1 > 1000 && $2 != "total" { print $2 ": " $1 " lines" }')
  if [[ -n "$long" ]]; then
    echo "$long"
    return 1
  fi
}

# Everything Git would publish: tracked files and new ones it does not ignore.
# The container of `make ci-dev` holds a commit, and nothing else.
published() {
  if [[ -e .git ]]; then
    git ls-files -z --cached --others --exclude-standard
  else
    find . -type f -printf '%P\0'
  fi
}

lane_secrets() {
  local found
  # Both lists hold a checksum in every entry, and nothing secret.
  local checksums='^(dependencies/uv.lock|src/osu_vision/datasets/library.json)$'
  found=$(published | grep -zvE "$checksums" |
    xargs -0 uv run --project dependencies --only-group checks --frozen \
      --quiet detect-secrets-hook) || {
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

# Known vulnerabilities in the packages of every group.
lane_packages() {
  local status=0
  for group in linux windows container checks; do
    echo "== $group"
    # Without markers, or a Linux machine would skip what Windows gets. The
    # build tag of PyTorch is not on PyPI; the advisory data has no tag.
    uv export --project dependencies --frozen --only-group "$group" \
      --no-hashes --no-header --no-annotate --quiet |
      sed 's/ ;.*//; s/+c[a-z0-9]*$//' |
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
