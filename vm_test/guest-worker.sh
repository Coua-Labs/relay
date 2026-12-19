#!/bin/bash
set -euo pipefail
root="$HOME/project5"
image="sha256:06e731c0ec754ba6deab5da1d5496278d0f2f109214d7907ff4db168c59cea8d"
mode="$1"
job="$2"
shift 2
mkdir -p "$root/logs"
cache="$root/cache"
cache_mounts=()
if [[ "$job" == vm-delay-* ]]; then
    cache="$root/caches/$job"
    mkdir -p "$cache/model"
    cp "$root/cache/source.json" "$cache/source.json"
    cache_mounts+=(--mount "type=bind,source=$root/cache/model,target=/cache/model,readonly")
fi
command=(python -u worker.py)
extra=()
if [[ "$mode" == probe ]]; then
    command=(python -u /lab/guest-cuda-probe.py)
    extra+=(-e "PILOT_MIN_PASSES=${1:-1}" -e "PILOT_MIN_SECONDS=${2:-0}" -e "PILOT_BARRIER=${3:-}")
else
    command=(bash -c 'exec python -u worker.py --url "$PILOT_URL" --cache /cache --role "$PILOT_ROLE" --log "/logs/$1.jsonl"' _ "$job")
    if [[ "$mode" == interrupt ]]; then
        extra+=(-e PILOT_DELAY_PER_TARGET=0.000001 -e PILOT_SLOW_BEGIN=2 -e PILOT_SLOW_END=3 -e PILOT_SLOW_MULTIPLIER=200000)
    elif [[ "$mode" == adaptive-delay ]]; then
        extra+=(-e PILOT_DELAY_PER_TARGET=0.000001 -e PILOT_SLOW_BEGIN=4 -e PILOT_SLOW_END=11 -e PILOT_SLOW_MULTIPLIER=10000)
    fi
fi
exec docker run --rm --name "p5-${job}" --hostname "$(hostname)" --network host \
    --device /dev/dxg --env-file "$root/worker.env" -e CUDA_VISIBLE_DEVICES=0 \
    -e PYTHONPATH=/app -e LD_LIBRARY_PATH=/usr/lib/wsl/lib:/opt/appsandbox/wsl-deps -e SSL_CERT_FILE=/lab/vm-test.crt \
    --mount type=bind,source=/usr/lib/wsl,target=/usr/lib/wsl,readonly \
    --mount type=bind,source=/opt/appsandbox/wsl-deps,target=/opt/appsandbox/wsl-deps,readonly \
    --mount "type=bind,source=$root,target=/lab,readonly" \
    --mount "type=bind,source=$cache,target=/cache" "${cache_mounts[@]}" \
    --mount "type=bind,source=$root/logs,target=/logs" \
    "${extra[@]}" "$image" "${command[@]}"