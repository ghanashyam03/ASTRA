FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir uv

# Install locked dependencies first for better layer caching
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src/ src/
RUN uv sync --frozen --no-dev

# Copy SPICE kernels (run `python scripts/download_kernels.py` before docker build)
COPY data/spice_kernels/ data/spice_kernels/

ENV PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uv", "run", "--no-sync", "uvicorn", "astra.api.app:app", \
     "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
