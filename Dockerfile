# Containerize the v12 engine for 24/7 cloud deploy.
#
# Usage (local test):
#   docker build -t v12-engine .
#   docker run --env-file .env -v $(pwd)/data:/app/data v12-engine
#
# Usage (compose, recommended):
#   docker compose up -d
#   docker compose logs -f
#
# The default command runs the engine in paper mode.

FROM python:3.12-slim

# Install build deps for any C-extension wheels (lightgbm, pyarrow). Slim
# images don't include these by default, and pip-installing some deps will
# fail without them.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        git \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies separately first so docker layer caching helps
# on subsequent builds when only source changes. The ml and storage extras
# are needed for lightgbm and pyarrow at runtime.
COPY pyproject.toml ./
RUN pip install --no-cache-dir -e ".[ml,storage]"

# Copy the rest of the project. The model file is not in the repository:
# scripts/save_v12_production_model.py writes it.
COPY src/ src/
COPY scripts/ scripts/
COPY data/v12_model.pkl data/v12_model.pkl

# Mount point for persistent runtime data: paper_trade.sqlite, the bar buffer
# preload cache, the candle parquets, etc. Compose mounts the host's ./data
# here so state survives container restarts.
VOLUME ["/app/data"]

# Default command runs the paper-trade engine. Override at runtime if needed:
#   docker run v12-engine python -m scripts.eval_paper_trade
CMD ["python", "-m", "scripts.run_paper_trade", \
     "--strategy", "v12_model", \
     "--no-shadow", \
     "--bankroll-usd", "100"]
