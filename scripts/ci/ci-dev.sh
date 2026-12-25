#!/usr/bin/env bash
# Check the last commit in a container that holds every locked package. The
# machine itself needs only Docker and Git. Arguments name lanes of check.sh.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

[[ -z "$(git status --porcelain)" ]] ||
  echo 'ci-dev: changes without a commit are not checked' >&2

# The packages decide the name, so other commits share the image.
image=osu-vision-checks:$(git rev-parse --short=12 HEAD:dependencies)
docker image inspect "$image" >/dev/null 2>&1 ||
  git archive HEAD:dependencies | docker build --tag "$image" -

git archive HEAD | docker run --rm --interactive "$image" bash -c \
  'tar -x && ln -s /opt/runtime .venv && exec bash scripts/ci/check.sh "$@"' \
  -- "$@"
