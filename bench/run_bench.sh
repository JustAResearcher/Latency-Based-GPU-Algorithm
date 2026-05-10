#!/usr/bin/env bash
# GPUx v0.1 — Linux benchmark harness for community testers.
#
# Usage:
#   ./bench/run_bench.sh                # default 60 s, all GPUs
#   ./bench/run_bench.sh -t 30          # custom duration
#   ./bench/run_bench.sh -d 0           # specific GPU index
#
# Output: bench/results/<gpu-name>-<timestamp>.json

set -e
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
ROOT_DIR="$( dirname "$SCRIPT_DIR" )"

SECONDS_RUN=60
DEVICE=""
SKIP_BUILD=0

while getopts "t:d:s" opt; do
    case "$opt" in
        t) SECONDS_RUN="$OPTARG" ;;
        d) DEVICE="$OPTARG" ;;
        s) SKIP_BUILD=1 ;;
        *) echo "Usage: $0 [-t seconds] [-d device_idx] [-s]"; exit 1 ;;
    esac
done

CUDA_DIR="$ROOT_DIR/cuda"
RESULT_DIR="$ROOT_DIR/bench/results"
EXE="$CUDA_DIR/gpux_miner"

mkdir -p "$RESULT_DIR"

if [ "$SKIP_BUILD" = "0" ] && [ ! -x "$EXE" ]; then
    echo "[run_bench] building gpux_miner..."
    (cd "$CUDA_DIR" && make)
fi

if [ ! -x "$EXE" ]; then
    echo "ERROR: gpux_miner not found at $EXE; run make in cuda/" >&2
    exit 1
fi

if [ -n "$DEVICE" ]; then
    export CUDA_VISIBLE_DEVICES="$DEVICE"
fi

echo "[run_bench] verify..."
if ! "$EXE" verify; then
    echo "ERROR: verify FAILED -- do not submit results" >&2
    exit 1
fi

echo "[run_bench] bench ${SECONDS_RUN}s..."
TMP_JSON="$(mktemp)"
TMP_LOG="$(mktemp)"
trap "rm -f '$TMP_JSON' '$TMP_LOG'" EXIT

"$EXE" bench "$SECONDS_RUN" >"$TMP_JSON" 2>"$TMP_LOG"
tail -n 3 "$TMP_LOG"

if [ ! -s "$TMP_JSON" ]; then
    echo "ERROR: bench produced no JSON; see $TMP_LOG" >&2
    exit 1
fi

# Build augmented JSON
GPU_NAME=$(grep -oP '"device":\s*"\K[^"]+' "$TMP_JSON" | head -1 | tr -c 'A-Za-z0-9' '-' | sed 's/-*$//')
HASHRATE=$(grep -oP '"hashrate_hps":\s*\K[0-9.]+' "$TMP_JSON" | head -1)
TS=$(date -u +%Y%m%d-%H%M%S)
OUT="$RESULT_DIR/${GPU_NAME}-${TS}.json"

DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | xargs || echo "unknown")
CPU=$(grep -m1 "model name" /proc/cpuinfo | sed 's/.*: //' || echo "unknown")
OS_NAME=$( (lsb_release -d 2>/dev/null | cut -f2) || cat /etc/os-release 2>/dev/null | grep PRETTY_NAME | cut -d'"' -f2 || uname -o)

cat > "$OUT" <<JSON
{
  "gpux_version": "v0.1",
  "timestamp_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "os": "$OS_NAME",
  "cpu": "$CPU",
  "driver_version": "$DRIVER",
  "measurement": $(cat "$TMP_JSON")
}
JSON

echo
echo "[run_bench] result -> $OUT"
echo "[run_bench] hashrate: ${HASHRATE} H/s"
echo
echo "Submit by attaching $OUT to:"
echo "  GitHub: https://github.com/tari-project/gpux-testing/issues  (placeholder)"
echo "  or: paste contents in #gpux-testing on Tari Discord"
