#!/usr/bin/env bash
# Deploy the PayLedger Support Resolution Agent (v1.3.0) to Google Cloud Run, from source.
# Run from the Code/ folder:  PROJECT_ID=my-project bash deploy/cloud_run_deploy.sh
# Needs: gcloud CLI logged in (gcloud auth login), billing enabled, and a filled-in .env.
# Safe to re-run: every create step is skipped when the resource exists; each run deploys a new revision.
set -euo pipefail

PROJECT_ID="${PROJECT_ID:?set PROJECT_ID, e.g. PROJECT_ID=my-project bash deploy/cloud_run_deploy.sh}"
REGION="${REGION:-asia-south2}"                     # your Phase 10 service ran here
SERVICE="${SERVICE:-payledgersupport}"
BUCKET="${BUCKET:-${PROJECT_ID}-payledger-data}"    # durable state: memory, feedback, adaptation registry
SA_NAME="${SA_NAME:-payledger-run}"
MIN_INSTANCES="${MIN_INSTANCES:-1}"                 # 1 avoids the ~30 s cold start seen in Phase 10 (costs more); 0 to save
SA="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
PY="${PY:-python}"

echo "== 1/7 project and APIs"
gcloud config set project "$PROJECT_ID" >/dev/null
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
  secretmanager.googleapis.com storage.googleapis.com logging.googleapis.com

echo "== 2/7 offline checks before anything is uploaded"
DRY_RUN=true "$PY" -m pytest -q tests
"$PY" healthcheck.py --online    # the same check the container runs at start, now on your machine

echo "== 3/7 service account (the identity the container runs as)"
gcloud iam service-accounts describe "$SA" >/dev/null 2>&1 || \
  gcloud iam service-accounts create "$SA_NAME" --display-name "PayLedger support agent (Cloud Run)"

echo "== 4/7 secrets: API keys go to Secret Manager, pinned to the version just added"
SECRETS=""
for KEY in $("$PY" deploy/cloudrun_env.py secrets); do
  NAME="payledger-$(echo "$KEY" | tr 'A-Z_' 'a-z-')"
  gcloud secrets describe "$NAME" >/dev/null 2>&1 || gcloud secrets create "$NAME" --replication-policy=automatic
  VERSION=$("$PY" deploy/cloudrun_env.py value "$KEY" | gcloud secrets versions add "$NAME" --data-file=- --format='value(name)')
  gcloud secrets add-iam-policy-binding "$NAME" --member="serviceAccount:${SA}" \
    --role=roles/secretmanager.secretAccessor >/dev/null
  SECRETS="${SECRETS:+${SECRETS},}${KEY}=${NAME}:${VERSION##*/}"
done
echo "   secrets: ${SECRETS:-none (the service will run in DRY RUN mode)}"

echo "== 5/7 bucket for durable state, writable by the service account only"
gcloud storage buckets describe "gs://${BUCKET}" >/dev/null 2>&1 || \
  gcloud storage buckets create "gs://${BUCKET}" --location="$REGION" --uniform-bucket-level-access
gcloud storage buckets add-iam-policy-binding "gs://${BUCKET}" --member="serviceAccount:${SA}" \
  --role=roles/storage.objectUser >/dev/null

echo "== 6/7 build (Cloud Build, using the Dockerfile) and deploy a new revision"
"$PY" deploy/cloudrun_env.py env
# Why these flags:
#   --max-instances 1      state is files on a bucket mount, which has no file locking ("last write wins")
#   --session-affinity     Streamlit keeps each chat on a WebSocket; reconnects should reach the same instance
#   --timeout 3600         a WebSocket lives at most this long; Streamlit reconnects after it
#   --cpu-boost            faster start-up (index build + readiness check)
#   --port 8501            the port the entrypoint starts Streamlit on
gcloud run deploy "$SERVICE" --source . --region "$REGION" \
  --service-account "$SA" --allow-unauthenticated \
  --port 8501 --memory 2Gi --cpu 1 --cpu-boost \
  --min-instances "$MIN_INSTANCES" --max-instances 1 --concurrency 20 \
  --timeout 3600 --session-affinity --execution-environment gen2 \
  --env-vars-file deploy/env.cloudrun.yaml \
  ${SECRETS:+--set-secrets "$SECRETS"} \
  --add-volume name=data,type=cloud-storage,bucket="${BUCKET}",mount-options="uid=10001;gid=10001" \
  --add-volume-mount volume=data,mount-path=/data

echo "== 7/7 verify"
URL=$(gcloud run services describe "$SERVICE" --region "$REGION" --format='value(status.url)')
echo "   URL: $URL"
curl -fsS "$URL/_stcore/health" && echo "   (liveness ok)"
echo "   Readiness, alerts and safety metrics: open the app's Operations tab, or run the Phase 10 notebook against $URL"
echo "   Recent request outcomes:"
gcloud logging read "resource.type=\"cloud_run_revision\" AND resource.labels.service_name=\"${SERVICE}\" AND jsonPayload.event=\"request_end\"" \
  --limit 5 --format='value(jsonPayload.outcome,jsonPayload.route,jsonPayload.latency_ms)' || true
