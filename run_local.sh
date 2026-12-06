#!/usr/bin/env bash
# Local / Vocareum launcher: checks, then starts the app on PORT (default 8501).
set -euo pipefail
cd "$(dirname "$0")"
PORT="${PORT:-8501}"
[ -f .env ] || { echo "No .env found: copying .env.example (DRY RUN until you add keys)"; cp .env.example .env; }
python healthcheck.py || { echo "Health check failed: fix the [FAIL] lines above."; exit 1; }
exec streamlit run app.py --server.port "$PORT" --server.address 0.0.0.0
