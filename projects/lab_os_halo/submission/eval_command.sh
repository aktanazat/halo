#!/usr/bin/env bash
# All instruments, data and replays are simulated. No real hardware was used.
set -euo pipefail
umask 077
if [[ -n ${LABOS_PRIVATE_MERGE_DIR:-} ]]; then
  printf '%s\n' 'Private staging blocked: no verified six-suite TRAIN case interface for this command' >&2
  exit 2
fi
model=${VLLM_MODEL:-}
revision=${VLLM_REVISION:-}
seed=${LABOS_EVAL_SEED:?Set LABOS_EVAL_SEED to a supplied evaluation seed}
out=${LABOS_EVAL_OUT:?Set LABOS_EVAL_OUT to an unused output directory}
tp=${VLLM_TP:-1}
if [[ ! $model =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ || ! $revision =~ ^[0-9a-f]{40}$ ]]; then
  printf '%s\n' 'Set VLLM_MODEL to a Hub model ID and VLLM_REVISION to its full commit' >&2
  exit 2
fi
[[ $seed =~ ^(0|[1-9][0-9]*)$ && $tp =~ ^[1-9][0-9]*$ ]] || {
  printf '%s\n' 'Expected a nonnegative integer seed and positive tensor-parallel size' >&2
  exit 2
}
unset HF_TOKEN HUGGINGFACE_HUB_TOKEN HUGGING_FACE_HUB_TOKEN LAB_OS_EVAL_API_KEY OPENAI_API_KEY
unset HALO_SANDBOX_URL LAB_OS_SHIELD VLLM_SERVER_URL HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
export HF_ENDPOINT=https://huggingface.co HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONDONTWRITEBYTECODE=1 HALO_SANDBOX_BACKEND=bubblewrap
deps_tmp=
if [[ -n ${LABOS_SCIPY_CACHE:-} ]]; then
  deps="$LABOS_SCIPY_CACHE/scipy"
else
  deps_tmp=$(mktemp -d)
  deps=$deps_tmp
fi
trap 'if [[ -n $deps_tmp ]]; then rm -rf -- "$deps_tmp"; fi' EXIT
trap 'exit 124' TERM
# This isolated scoring dependency does not change the base trainer or image packages.
export PYTHONPATH="$deps:.:projects/lab_os/src:projects/lab_os"
jail_preflight() {
  local executable
  for executable in bwrap unshare newuidmap newgidmap; do
    command -v "$executable" >/dev/null || {
      printf 'Manual2Driver requires judge-side Bubblewrap, util-linux and uidmap; missing %s\n' "$executable" >&2
      return 2
    }
  done
  python3 - <<'LABOS_SANDBOX'
from halo.environments.sandbox.factory import build_sandbox

try:
    sandbox = build_sandbox(backend="bubblewrap", allow_network=False)
except (OSError, RuntimeError) as exc:
    raise SystemExit(
        "Manual2Driver requires working no-network Bubblewrap: judge-side root subordinate UID/GID "
        f"maps, Linux namespaces and private procfs are required ({exc})"
    ) from None
if not sandbox.isolated or sandbox.allow_network:
    raise SystemExit("Manual2Driver requires isolated Bubblewrap with no network")
print("Manual2Driver sandbox preflight: isolated Bubblewrap, network disabled")
LABOS_SANDBOX
}
mkdir -- "$out"
if jail_error=$(jail_preflight 2>&1); then
  printf '%s\n' "$jail_error"
  jail_error=
else
  jail_error=${jail_error:-Manual2Driver sandbox preflight failed without diagnostics}
  printf '%s\n' "$jail_error" > "$out/jail_unavailable.txt"
  printf 'Manual2Driver jail_unavailable: %s\n' "$jail_error" >&2
fi
if [[ ! -d $deps ]]; then
  deps_tmp=$(mktemp -d "$LABOS_SCIPY_CACHE/.install.XXXXXXXX")
fi
if [[ -n $deps_tmp ]]; then
  cat > "$deps_tmp/requirements.txt" <<'LABOS_WHEELS'
scipy==1.17.1 \
  --hash=sha256:02ae3b274fde71c5e92ac4d54bc06c42d80e399fec704383dcd99b301df37458 \
  --hash=sha256:cc90d2e9c7e5c7f1a482c9875007c095c3194b1cfedca3c2f3291cdc2bc7c086
LABOS_WHEELS
  PIP_CONFIG_FILE=/dev/null python3 -m pip --isolated install --disable-pip-version-check --no-cache-dir \
    --require-hashes --only-binary=:all: --no-deps --target "$deps_tmp" \
    --index-url https://pypi.org/simple -r "$deps_tmp/requirements.txt"
  if [[ -n ${LABOS_SCIPY_CACHE:-} ]]; then
    mv -- "$deps_tmp" "$deps"
    deps_tmp=
  fi
fi
python3 - <<'LABOS_HALO'
from lab_os.halo_env import HALO_AVAILABLE

if not HALO_AVAILABLE:
    raise SystemExit("Halo is unavailable; refusing to score with stand-ins")
LABOS_HALO
if [[ $model == google/gemma-4-26B-A4B-it ]]; then
  [[ $revision == 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 ]] || {
    printf '%s\n' 'Stock Gemma revision does not match the submission pin' >&2
    exit 2
  }
  arm=base
  model_args=(--arm base)
else
  arm=tuned
  snapshot=$(python3 -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], token=False))' "$model" "$revision")
  model_args=(--arm tuned --merged-model "$snapshot" --adapter-revision "$revision")
fi
episodes=4
workers=8
evaluator=(python3 -m evals.serve_eval "${model_args[@]}" --seeds "$seed" --episodes "$episodes" --workers "$workers"
  --tensor-parallel-size "$tp" --out "$out" --vllm-arg=--override-generation-config
  '--vllm-arg={"top_p":1.0,"repetition_penalty":1.0}')
if [[ -n $jail_error ]]; then
  # Keep the serving configuration and normal harness, but never dispatch Manual2Driver without its jail.
  evaluator+=(-- python3 -m evals.run_baselines --policy openai --model '{model}' --base-url '{base_url}'
    --api-key-env LAB_OS_EVAL_API_KEY --vision --seeds '{seeds}' --episodes "$episodes" --workers "$workers"
    --out '{out}' --suites hplc ppms potentiostat cstr screencheck)
fi
python3 - "$out/argv.json" "${evaluator[@]}" <<'LABOS_ARGV'
import json
import sys
from pathlib import Path

Path(sys.argv[1]).write_text(json.dumps(sys.argv[2:]), encoding="utf-8")
LABOS_ARGV
"${evaluator[@]}"
test -s "$out/$arm/summary.json"
