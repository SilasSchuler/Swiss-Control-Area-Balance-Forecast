# Pipeline image: ingestion, transform, rebuild and restore check (editorial MS2 E1).
# Dependencies come from uv.lock only (uv sync --locked), so the image runs the
# same versions as CI and the developer machine.
#
#   docker build -t swissgrid-pipeline .
#   docker compose --profile pipeline run --rm pipeline src.ingestion.energy_balance all
#   docker build --target test .        # runs the unit tests inside the image

ARG PYTHON_IMAGE=python:3.13.18-slim-bookworm
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.8
FROM ${UV_IMAGE} AS uv

# --- build
# psycopg2 ships no Linux wheel, so it compiles against libpq here and the
# compiler stays out of the runtime image.
FROM ${PYTHON_IMAGE} AS build
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc libc6-dev libpq-dev \
 && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
# --no-install-project: the code runs from /app as `python -m src...`, so the
# venv only needs the dependencies and this layer survives code changes.
RUN uv sync --locked --no-dev --no-install-project

# --- test
# Same venv plus the dev group. CI builds this target to prove the runtime
# dependencies and the code work together inside the container.
FROM build AS test
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*
RUN uv sync --locked --no-install-project
COPY src ./src
COPY tests ./tests
ENV PATH="/app/.venv/bin:$PATH"
RUN python -m pytest tests -q

# --- runtime
# Last stage on purpose: a plain `docker build .` produces this image. BuildKit
# skips the test stage then, because runtime copies nothing from it.
FROM ${PYTHON_IMAGE} AS runtime
# libgomp1: LightGBM's OpenMP runtime, missing from the slim image.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libpq5 libgomp1 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 1000 pipeline
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY src ./src
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER pipeline
ENTRYPOINT ["python", "-m"]
CMD ["src.ingestion.energy_balance", "all"]
