#!/bin/sh
set -eu
if [ "${1:-}" != "--image-env-ready" ] && [ "${1:-}" != "--preflight-done" ]; then
  exec python3 "$(dirname "$0")/image_env.py" sh "$0" --image-env-ready
fi
started=${HALO_SMOKE_STARTED:-$(date +%s)}
mkdir -p runpod-output/merge-probe
if [ "${1:-}" != "--preflight-done" ]; then
  HALO_SOURCE_ROOT=$(python train/halo/halo_source.py)
  PYTHONPATH="$HALO_SOURCE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
  export HALO_SOURCE_ROOT PYTHONPATH
  if ! python -c 'import importlib.metadata as m; m.version("fla-core"); m.version("flash-linear-attention")'; then
    python -m pip install --no-deps 'fla-core==0.6.0' 'flash-linear-attention==0.6.0'
  fi
  HALO_SMOKE_STARTED=$started
  export HALO_SMOKE_STARTED
  exec python train/halo/preflight.py -- sh "$0" --preflight-done
fi
nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv -l 1 >runpod-output/gpu-memory.csv &
sampler=$!
cleanup() { kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true; }
trap cleanup EXIT HUP INT TERM
sh train/halo/launch.sh --train-sha256 5c4d1e4ad5a4052d67ca14bf2b80522db1d01b682d4a7f5e1e0470e1c19222ac
python train/halo/publish_adapter.py runpod-output/checkpoints/checkpoint-10 runpod-output/adapter
remaining=$((2940 - ($(date +%s) - started)))
if [ "$remaining" -gt 180 ]; then remaining=180; fi
python train/halo/bounded_probe.py --max-seconds "$remaining" -- \
  python train/halo/smoke_export.py --output runpod-output/merge-probe/tiny-export || \
  echo 'Tiny merge proof failed or timed out; training result is unaffected' >&2
remaining=$((2940 - ($(date +%s) - started)))
if [ "$remaining" -gt 420 ]; then remaining=420; fi
python train/halo/bounded_probe.py --max-seconds "$remaining" -- \
  python train/halo/expert_merge_probe.py --max-seconds "$remaining" || \
  echo 'Gemma merge proof failed or timed out; training result is unaffected' >&2
