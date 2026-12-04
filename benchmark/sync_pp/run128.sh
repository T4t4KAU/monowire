#!/usr/bin/env bash
# Run from the repository checkout on one eight-GPU allocation.
set -euo pipefail
model=$(realpath "${1:?supply the FL2VA directory}")
inputs=$(realpath "${2:?supply the prepared requests.json}")
out=$(realpath -m "${3:?supply a new output directory}")
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src:$PWD/third_party/vllm-omni${PYTHONPATH:+:$PYTHONPATH}"
command -v nsys >/dev/null
python - "$inputs" <<'PY'
import json, sys
from benchmark.video_production.workload import build_workload, validate_workload
job = json.load(open(sys.argv[1]))
validate_workload(job)
expected = build_workload(seed=42, steps=8)
expected["requests"] = expected["requests"][:128]
if job != expected:
    sys.exit("Expected the frozen 128-request mixed workload")
PY
mkdir "$out"
args=(-m benchmark.sync_pp.run --model "$model" --workload "$inputs"
      --batch-size "${4:-1}" --layers 6 7 6 7 6 6 6 6)
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv > "$out/devices.csv"
nsys --version > "$out/nsys-version.txt"
if [[ ${PROFILE_ONLY:-0} != 1 ]]; then
    python "${args[@]}" --output "$out/clean.json" > "$out/clean.log" 2>&1
fi
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --capture-range=cudaProfilerApi --capture-range-end=stop --output="$out/timeline" \
    python "${args[@]}" --profile --output "$out/profiled.json" > "$out/nsys.log" 2>&1
nsys export --type=sqlite --output="$out/timeline.sqlite" "$out/timeline.nsys-rep"
python -m benchmark.sync_pp.wave_stats "$out"
