#!/usr/bin/env bash
# Start the policy server and wait until it is ready. Builds the image first when there is none.
#
#   ./run.sh           # serves on http://localhost:8000
#   ./run.sh stop      # stops and removes the container
#
# Settings (environment): IMAGE=roboperst-r6  PORT=8000  GPU=0
set -euo pipefail
cd "$(dirname "$0")"
image="${IMAGE:-roboperst-r6}"; port="${PORT:-8000}"; gpu="${GPU:-0}"; name=roboperst

if [ "${1:-}" = stop ]; then docker rm -f "$name" >/dev/null 2>&1 || true; echo "Stopped."; exit 0; fi

docker image inspect "$image" >/dev/null 2>&1 || ./build.sh "$image"
if docker container inspect "$name" >/dev/null 2>&1; then
  echo "A container named '$name' exists already. Stop it with:  ./run.sh stop" >&2; exit 1
fi

docker run -d --name "$name" --gpus "device=$gpu" -p "127.0.0.1:$port:8000" "$image" >/dev/null
echo "Loading and warming up two models. This takes about 12 minutes on an NVIDIA L4."
start=$SECONDS
while true; do
  if [ "$(docker inspect -f '{{.State.Running}}' "$name")" != true ]; then
    echo; echo "The server stopped. The end of its log:" >&2; docker logs --tail 40 "$name" >&2; exit 1
  fi
  if answer=$(curl -fsS -m 5 -X POST "http://127.0.0.1:$port/api/v1/keepalive" 2>/dev/null); then break; fi
  if (( SECONDS - start > 1800 )); then
    echo; echo "Not ready after 30 minutes, the competition's own limit. See:  docker logs $name" >&2; exit 1
  fi
  printf '\r  %4d s' $((SECONDS - start)); sleep 5
done
printf '\nReady after %d s: %s\n' $((SECONDS - start)) "$answer"
echo "The policy answers on http://localhost:$port  (logs: docker logs -f $name, stop: ./run.sh stop)"
