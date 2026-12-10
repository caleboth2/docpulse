# ============================================================================
# Stage 1 : Builder (installation déterministe avec uv + compilation bytecode)
# ============================================================================
FROM python:3.13-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_NO_PROGRESS=1

WORKDIR /app

# 1. Couche dédiée aux dépendances (mise en cache optimale lors des rebuilds)
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

# 2. Installation du package docpulse en mode non-editable dans .venv
COPY src ./src
COPY sql ./sql
RUN uv sync --locked --no-dev --no-editable


# ============================================================================
# Stage 2 : Runtime (image minimale sans outils de build ni utilisateur root)
# ============================================================================
FROM python:3.13-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

RUN groupadd --system --gid 1000 docpulse \
    && useradd --system --uid 1000 --gid docpulse --create-home docpulse

COPY --from=builder --chown=docpulse:docpulse /app/.venv /app/.venv
COPY --from=builder --chown=docpulse:docpulse /app/sql /app/sql

RUN mkdir -p /data/input && chown -R docpulse:docpulse /data

USER docpulse

ENTRYPOINT ["docpulse"]
CMD ["sync"]