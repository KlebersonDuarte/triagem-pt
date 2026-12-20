FROM python:3.11.18-slim@sha256:d53230baf257e695b3d3096b8bfe47bb24ebde171eb74b9d3c5164cf017849cf
COPY --from=ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --only-group api --no-cache
COPY src/triage/__init__.py src/triage/api.py src/triage/labels.py src/triage/monitoring.py ./triage/
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
USER 10001:10001
EXPOSE 8000
CMD [".venv/bin/uvicorn", "triage.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
