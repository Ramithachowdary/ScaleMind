# Build from the repository root so the RL package and its artifacts are included:
#   docker build -f backend/Dockerfile -t scalemind-api .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SCALEMIND_ARTIFACTS_DIR=/app/model/artifacts

WORKDIR /app

# Install dependencies first (cacheable layer), then the code.
COPY model/pyproject.toml model/pyproject.toml
COPY backend/pyproject.toml backend/pyproject.toml
COPY model/scalemind model/scalemind
COPY backend/app backend/app
RUN pip install --no-cache-dir ./model ./backend

# Trained Q-table and saved evaluation results.
COPY model/artifacts/q_table.npz model/artifacts/q_table.npz
COPY model/artifacts/results/demo_results.json model/artifacts/results/demo_results.json

EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
