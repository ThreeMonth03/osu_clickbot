# Every locked package that the checks need. `make ci-dev` builds this image
# once for each version of this folder, and runs the checks in it.
FROM ghcr.io/astral-sh/uv:0.11.7@sha256:240fb85ab0f263ef12f492d8476aa3a2e4e1e333f7d67fbdd923d00a506a516a AS uv

FROM python:3.12-slim-trixie@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
COPY --from=uv /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock /opt/dependencies/
ENV UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1 UV_LINK_MODE=copy
RUN UV_PROJECT_ENVIRONMENT=/opt/runtime \
      uv sync --project /opt/dependencies --frozen --only-group container \
 && UV_PROJECT_ENVIRONMENT=/opt/checks \
      uv sync --project /opt/dependencies --frozen --only-group checks

# The checks use what is here, and never install anything themselves.
ENV UV_PROJECT_ENVIRONMENT=/opt/checks UV_NO_SYNC=1
RUN useradd --create-home checker && install -d -o checker /work
USER checker
WORKDIR /work
