#!/bin/sh
# Container start-up for v1.3.0 (local Docker and Cloud Run).
# 1. Create the state folders. On Cloud Run /data is a Cloud Storage volume mounted at start, which hides anything
#    the image put there at build time, so seeding happens here, not in the Dockerfile.
# 2. Seed the approved Phase 7 adaptations once (never overwrite the live registry).
# 3. Readiness checks: offline always; with an API key also one OpenAI + Pinecone call, so a wrong key, base URL or
#    model stops the container and Cloud Run keeps serving the previous revision.
# 4. Start Streamlit on $PORT (Cloud Run sets it; 8501 locally).
set -e
for d in "$LOG_DIR" "$MEMORY_DIR" "$(dirname "$FEEDBACK_PATH")" "$(dirname "$REGISTRY_PATH")"; do
  mkdir -p "$d"
done
if [ ! -f "$REGISTRY_PATH" ] && [ -f adaptations/registry.json ]; then
  cp adaptations/registry.json "$REGISTRY_PATH"
fi
if [ -n "$OPENAI_API_KEY" ]; then
  python healthcheck.py --online
else
  python healthcheck.py
fi
exec streamlit run app.py --server.port="${PORT:-8501}" --server.address=0.0.0.0 --server.headless=true
