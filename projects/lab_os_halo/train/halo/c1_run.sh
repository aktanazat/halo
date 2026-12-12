#!/bin/sh
# Full admitted C1. The runner may stage inputs before this script starts.
df -h . || exit 1
set -eu
python3 -c 'import shutil; import sys; free = shutil.disk_usage(".").free; print("C1 free bytes:", free, flush=True); sys.exit(0 if free >= 150 * 1024**3 else "C1 requires at least 150 GiB free")'
export HF_HUB_DISABLE_XET=1
export HF_HOME=/tmp/c1-hf
if [ "${1:-}" != "--image-env-ready" ] && [ "${1:-}" != "--preflight-done" ]; then
  exec python3 "$(dirname "$0")/image_env.py" sh "$0" --image-env-ready
fi
: "${HALO_TRAIN_SECONDS:?missing training timeout}"
: "${HALO_WORLD_SIZE:?missing world size}"
mkdir -p runpod-output
if [ "${1:-}" != "--preflight-done" ]; then
  HALO_SOURCE_ROOT=$(python train/halo/halo_source.py)
  PYTHONPATH="$HALO_SOURCE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
  export HALO_SOURCE_ROOT PYTHONPATH
  if ! python -c 'import importlib.metadata as m; m.version("fla-core"); m.version("flash-linear-attention")'; then
    python -m pip install --no-deps 'fla-core==0.6.0' 'flash-linear-attention==0.6.0'
  fi
  exec python train/halo/preflight.py -- sh "$0" --preflight-done
fi
python train/halo/c1_configure.py --archive runpod-input/c1-data.tar.gz \
  --sha256 7a82a00ec97e498bf430e75c7767a26fdd40147573530f72cb747111d5b72301 \
  --world-size "$HALO_WORLD_SIZE"
python train/halo/c1_guard.py prepare
canary_rc=0
timeout -k 30 1800 python -m torch.distributed.run --nproc_per_node="$HALO_WORLD_SIZE" \
  train/halo/c1_guard.py entry runpod-input/c1-canary.yaml || canary_rc=$?
if [ "$canary_rc" -eq 0 ]; then
  python train/halo/c1_guard.py check-canary || canary_rc=$?
fi
if [ "$canary_rc" -ne 0 ]; then
  python train/halo/c1_guard.py finish || true
  exit "$canary_rc"
fi
train_rc=0
python train/halo/c1_guard.py recover --max-seconds "$HALO_TRAIN_SECONDS" -- \
  python -m torch.distributed.run --nproc_per_node="$HALO_WORLD_SIZE" \
    train/halo/c1_guard.py entry runpod-input/c1-full.yaml || train_rc=$?
finish_rc=0
if [ "$train_rc" -eq 0 ]; then
  python train/halo/c1_guard.py finish --completed || finish_rc=$?
else
  python train/halo/c1_guard.py finish || finish_rc=$?
fi
if [ "$train_rc" -ne 0 ]; then
  exit "$train_rc"
fi
exit "$finish_rc"
