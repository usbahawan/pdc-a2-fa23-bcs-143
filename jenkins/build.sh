#!/usr/bin/env bash
# =====================================================================================
#  Jenkins Freestyle job "fa23-bcs-143-pipeline"  -  Build step: Execute shell
#  push -> new data batch -> Kaggle retrain (T4 x2) -> gate -> docker build/push -> redeploy
#  Credentials (Jenkins Credentials, injected by the Credentials Binding plugin):
#     KAGGLE_USERNAME / KAGGLE_KEY      <- credential id "kaggle-api"
#     DOCKERHUB_USER  / DOCKERHUB_TOKEN <- credential id "dockerhub-token"
# =====================================================================================
set -euo pipefail

ROLL="fa23-bcs-143"
BATCH_DS="${KAGGLE_USERNAME}/${ROLL}-batch"          # private dataset: latest data batch
CKPT_DS="${KAGGLE_USERNAME}/${ROLL}-ckpt"            # private dataset: deployed model.pt + metrics.json
KERNEL="${KAGGLE_USERNAME}/${ROLL}-food101-train"    # private Kaggle script kernel (kaggle/train.py)
IMAGE="${DOCKERHUB_USER}/${ROLL}-food101"
CONTAINER="${ROLL}-app"
APP_PORT=8000
APP_URL="${APP_URL:-http://localhost:${APP_PORT}}"
MODEL_VERSION="build-${BUILD_NUMBER}"
KAGGLE_MAX_WAIT=$((12 * 3600))      # Kaggle GPU runs can sit in a queue: wait up to 12 h, fail only on error
export PATH="/usr/local/bin:$PATH"
case "${KAGGLE_KEY}" in KGAT_*) export KAGGLE_API_TOKEN="${KAGGLE_KEY}" ;; esac
WORK="$(mktemp -d)"
trap 'git checkout -- kaggle/ >/dev/null 2>&1 || true; rm -rf "$WORK"' EXIT
step() { echo; echo "==================== $* ($(date -u +%H:%M:%S) UTC)"; }
json_get() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"; }

dataset_version() {   # prints "<status> <current_version_number>"
  kaggle datasets status "$1" --format 'json(status,current_version_number)' 2>/dev/null |
    python3 -c 'import json,sys; d=json.load(sys.stdin); print(str(d.get("status","")).lower(), d.get("current_version_number") or d.get("currentVersionNumber") or 0)' 2>/dev/null ||
    echo "unknown 0"
}
wait_dataset_ready() {  # $1 dataset, $2 version number that must be exceeded
  local t0; t0=$(date +%s)
  while true; do
    read -r st ver <<<"$(dataset_version "$1")"
    echo "  dataset $1: status=$st version=$ver"
    if [[ "$st" == *ready* && "$ver" -gt "$2" ]]; then return 0; fi
    if [[ "$st" == *error* ]]; then echo "ERROR: Kaggle dataset $1 failed to process"; exit 1; fi
    if (( $(date +%s) - t0 > 3600 )); then echo "ERROR: dataset $1 not ready after 60 min"; exit 1; fi
    sleep 20
  done
}
upload_dataset_version() {  # $1 folder (with dataset-metadata.json), $2 dataset, $3 message
  local before; read -r _ before <<<"$(dataset_version "$2")"
  kaggle datasets version -p "$1" -m "$3"
  wait_dataset_ready "$2" "$before"
}

# ---------------------------------------------------------------- (1) find the new batch
step "[1] batch file added/changed by the latest commit"
git log -1 --format='commit %h by %an: %s'
BATCH_FILE="$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep -E '\.csv$' | tail -n 1 || true)"
if [[ -z "$BATCH_FILE" && -n "${GIT_PREVIOUS_SUCCESSFUL_COMMIT:-}" && "${GIT_PREVIOUS_SUCCESSFUL_COMMIT}" != "${GIT_COMMIT:-}" ]]; then
  # the push contained several commits: also look at everything since the last successful build
  BATCH_FILE="$(git diff --name-only --diff-filter=AM "$GIT_PREVIOUS_SUCCESSFUL_COMMIT" HEAD -- data/ 2>/dev/null | grep -E '\.csv$' | tail -n 1 || true)"
fi
if [[ -z "$BATCH_FILE" ]]; then
  echo "No new batch under data/ in the latest commit - nothing to retrain. Stopping here."
  exit 0
fi
BATCH_NAME="$(basename "$BATCH_FILE" .csv)"
ROWS=$(( $(wc -l < "$BATCH_FILE") - 1 ))
echo "batch file: $BATCH_FILE  (name=$BATCH_NAME, rows=$ROWS)"
head -n 1 "$BATCH_FILE" | grep -q 'image_id' || { echo "ERROR: $BATCH_FILE has no image_id,label header"; exit 1; }

step "[1] upload $BATCH_FILE as a new version of Kaggle dataset $BATCH_DS"
mkdir -p "$WORK/batch"
cp "$BATCH_FILE" "$WORK/batch/batch.csv"
echo "$BATCH_NAME" > "$WORK/batch/batch_name.txt"
printf '{"title": "%s-batch", "id": "%s", "licenses": [{"name": "CC0-1.0"}]}\n' "$ROLL" "$BATCH_DS" > "$WORK/batch/dataset-metadata.json"
upload_dataset_version "$WORK/batch" "$BATCH_DS" "$BATCH_NAME (Jenkins build #$BUILD_NUMBER)"
echo "batch dataset is ready"

# ---------------------------------------------------------------- (2) start retraining on Kaggle
step "[2] kaggle kernels push -p kaggle/  (GPU T4 x2, model_version=$MODEL_VERSION)"
sed -i -e "s/^MODEL_VERSION = .*/MODEL_VERSION = \"$MODEL_VERSION\"/" \
       -e "s/^EXPECTED_BATCH = .*/EXPECTED_BATCH = \"$BATCH_NAME\"/" kaggle/train.py
grep -E '^(MODEL_VERSION|EXPECTED_BATCH) =' kaggle/train.py
PUSH_OUT="$(kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4 2>&1 || true)"; echo "$PUSH_OUT"
grep -qi 'successfully pushed' <<<"$PUSH_OUT" || { echo "ERROR: kernel push failed"; exit 1; }

# ---------------------------------------------------------------- (3) poll until the run finishes
step "[3] waiting for $KERNEL (queued/running is fine, fail only on a Kaggle error)"
OUT="$WORK/out"; T_START=$(date +%s); sleep 30
while true; do
  RAW="$(kaggle kernels status "$KERNEL" 2>&1 || true)"
  ST="$(echo "$RAW" | sed -n 's/.*has status "\(.*\)".*/\1/p' | tr 'A-Z' 'a-z' | sed 's/.*\.//')"
  ELAPSED=$(( ($(date +%s) - T_START) / 60 ))
  echo "  [$(date -u +%H:%M:%S)] ${ELAPSED} min  status=${ST:-?}"
  case "$ST" in
    complete)
      rm -rf "$OUT"; mkdir -p "$OUT"
      kaggle kernels output "$KERNEL" -p "$OUT" --force >/dev/null 2>&1 || true
      if [[ -f "$OUT/metrics.json" && "$(json_get "$OUT/metrics.json" model_version)" == "$MODEL_VERSION" ]]; then
        break
      fi
      echo "  (output still belongs to the previous version - waiting)";;
    error|cancelrequested|cancelacknowledged)
      echo "$RAW"; echo "ERROR: Kaggle run ended with status '$ST'"
      kaggle kernels output "$KERNEL" -p "$WORK/log" --force >/dev/null 2>&1 || true
      tail -n 60 "$WORK"/log/*.log 2>/dev/null || true
      exit 1;;
    "") echo "  (could not read status: $(echo "$RAW" | tail -n 1))";;
  esac
  if (( $(date +%s) - T_START > KAGGLE_MAX_WAIT )); then echo "ERROR: Kaggle run not finished after 12 h"; exit 1; fi
  sleep 60
done
echo "Kaggle run finished in $(( ($(date +%s) - T_START) / 60 )) min (queue + run)"

# ---------------------------------------------------------------- (4) download model.pt + metrics.json
step "[4] kaggle kernels output -> model.pt, metrics.json"
ls -la "$OUT"
test -s "$OUT/model.pt" || { echo "ERROR: model.pt missing in kernel output"; exit 1; }
cat "$OUT/metrics.json"; echo
grep -E 'GPU count|TEST ACCURACY' "$OUT"/*.log 2>/dev/null | tail -n 3 || true

# ---------------------------------------------------------------- gate
step "[gate] compare new accuracy with the running app ($APP_URL/accuracy)"
NEW_ACC="$(json_get "$OUT/metrics.json" accuracy)"
CUR_ACC="$(curl -fsS --max-time 15 "$APP_URL/accuracy" 2>/dev/null | python3 -c 'import json,sys; print(float(json.load(sys.stdin)["accuracy"]))' 2>/dev/null || echo 0)"
echo "new model accuracy     : $NEW_ACC"
echo "running app accuracy   : $CUR_ACC   (0 = app down)"

if python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)' "$NEW_ACC" "$CUR_ACC"; then
  step "[deploy] new model is better -> docker build/push + redeploy"
  rm -rf model && mkdir -p model && cp "$OUT/model.pt" "$OUT/metrics.json" model/
  docker build -t "$IMAGE:latest" -t "$IMAGE:$MODEL_VERSION" .
  echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
  docker push "$IMAGE:$MODEL_VERSION"
  docker push "$IMAGE:latest"
  docker logout >/dev/null 2>&1 || true
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  docker run -d --restart always --name "$CONTAINER" -p "$APP_PORT:8000" "$IMAGE:$MODEL_VERSION"
  for i in $(seq 1 60); do
    V="$(curl -fsS --max-time 5 "$APP_URL/accuracy" 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin)["model_version"])' 2>/dev/null || true)"
    [[ "$V" == "$MODEL_VERSION" ]] && break; sleep 5
  done
  curl -fsS "$APP_URL/accuracy"; echo

  step "[deploy] upload model.pt as a new version of checkpoint dataset $CKPT_DS"
  mkdir -p "$WORK/ckpt"
  cp "$OUT/model.pt" "$OUT/metrics.json" "$WORK/ckpt/"
  echo "deployed $MODEL_VERSION ($BATCH_NAME) acc=$NEW_ACC" > "$WORK/ckpt/ckpt.txt"
  printf '{"title": "%s-ckpt", "id": "%s", "licenses": [{"name": "CC0-1.0"}]}\n' "$ROLL" "$CKPT_DS" > "$WORK/ckpt/dataset-metadata.json"
  upload_dataset_version "$WORK/ckpt" "$CKPT_DS" "$MODEL_VERSION ($BATCH_NAME) acc=$NEW_ACC"
  docker image prune -f >/dev/null 2>&1 || true
  echo "model deployed"
else
  echo "new accuracy $NEW_ACC is not better than $CUR_ACC - keeping the running model and image"
  echo "model rejected"
fi
