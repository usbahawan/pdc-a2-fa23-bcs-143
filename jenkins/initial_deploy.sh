#!/usr/bin/env bash
# One-time Jenkins job "fa23-bcs-143-initial-deploy" (Part-I): takes the FIRST Kaggle training run
# (model_version build-0, trained_on_batch none), stores it in the checkpoint dataset, builds the
# Docker image, pushes :latest and :build-0 to Docker Hub and starts the web app container.
set -euo pipefail
ROLL="fa23-bcs-143"
CKPT_DS="${KAGGLE_USERNAME}/${ROLL}-ckpt"
KERNEL="${KAGGLE_USERNAME}/${ROLL}-food101-train"
IMAGE="${DOCKERHUB_USER}/${ROLL}-food101"
CONTAINER="${ROLL}-app"
case "${KAGGLE_KEY}" in KGAT_*) export KAGGLE_API_TOKEN="${KAGGLE_KEY}" ;; esac
WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT

kaggle kernels status "$KERNEL"
kaggle kernels output "$KERNEL" -p "$WORK/out" --force
cat "$WORK/out/metrics.json"; echo
VERSION="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_version"])' "$WORK/out/metrics.json")"

rm -rf model && mkdir -p model && cp "$WORK/out/model.pt" "$WORK/out/metrics.json" model/
docker build -t "$IMAGE:latest" -t "$IMAGE:$VERSION" .
echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
docker push "$IMAGE:$VERSION"
docker push "$IMAGE:latest"
docker logout >/dev/null 2>&1 || true
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
docker run -d --restart always --name "$CONTAINER" -p 8000:8000 "$IMAGE:$VERSION"
for i in $(seq 1 60); do curl -fsS --max-time 5 http://localhost:8000/accuracy && break; sleep 5; done; echo

mkdir -p "$WORK/ckpt"; cp "$WORK/out/model.pt" "$WORK/out/metrics.json" "$WORK/ckpt/"
echo "deployed $VERSION (first run)" > "$WORK/ckpt/ckpt.txt"
printf '{"title": "%s-ckpt", "id": "%s", "licenses": [{"name": "CC0-1.0"}]}\n' "$ROLL" "$CKPT_DS" > "$WORK/ckpt/dataset-metadata.json"
kaggle datasets version -p "$WORK/ckpt" -m "$VERSION first run"
for i in $(seq 1 90); do S="$(kaggle datasets status "$CKPT_DS")"; echo "$S"; [[ "$S" == *ready* ]] && break; sleep 20; done
echo "model deployed"
