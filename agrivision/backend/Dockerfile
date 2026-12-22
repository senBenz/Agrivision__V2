FROM ghcr.io/astral-sh/uv:0.13-python3.13-trixie-slim
WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 PYTHONUNBUFFERED=1 CONFIG_DIR=/app/config
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-default-groups --no-install-project
COPY src ./src
COPY config ./config
RUN uv sync --frozen --no-default-groups && useradd --uid 10001 --no-create-home app
USER 10001
ENV PATH=/app/.venv/bin:$PATH
EXPOSE 8000
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
