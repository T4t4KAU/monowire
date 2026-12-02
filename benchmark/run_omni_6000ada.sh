#!/usr/bin/env bash
# Pass --model, --workload, --output and optional run controls such as --limit.
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$repo:$repo/src:$repo/third_party/vllm-omni${PYTHONPATH:+:$PYTHONPATH}"

# One run per invocation. Default to B1 and accept an explicit B1-B4 cap.
batch=1
args=()
while (( $# )); do
  case "$1" in
    --omni-batch) shift; batch=${1:-} ;;
    --omni-batch=*) batch=${1#*=} ;;
    *) args+=("$1"); shift; continue ;;
  esac
  if [[ ! $batch =~ ^[1-4]$ ]]; then
    echo '--omni-batch must be 1, 2, 3 or 4.' >&2
    exit 2
  fi
  shift
done
set -- "${args[@]}"

fixed=(
  --backend omni --world-size 8 --omni-batch "$batch"
  --tp 4 --sp 2 --text-encoder-tp 8
  --vae-patch-parallel 8 --vae-use-tiling
  --omni-cpu-offload --omni-offload-policy text-encoder
)

# Reject overrides, including --option=value and negated boolean flags.
for arg in "$@"; do
  key=${arg%%=*}
  [[ $key == --* ]] || continue
  for opt in "${fixed[@]}" --no-vae-use-tiling --no-omni-cpu-offload; do
    if [[ $opt == "$key"* ]]; then
      printf 'Option %s is fixed by this benchmark.\n' "$key" >&2
      exit 2
    fi
  done
done

exec "${PYTHON:-python3}" -m benchmark.video_production.run run "$@" "${fixed[@]}"
