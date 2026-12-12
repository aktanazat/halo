#!/bin/sh
# Run from the matching Halo source tree inside the official Halo image.
set -eu
if [ "${1:-}" != "--image-env-ready" ]; then
  exec python3 "$(dirname "$0")/image_env.py" sh "$0" --image-env-ready "$@"
fi
shift
if [ "$#" -ne 2 ] || [ "$1" != "--train-sha256" ]; then
  echo 'Require --train-sha256 HASH; Halo CLI overrides are forbidden' >&2
  exit 2
fi
HALO_DATA_SHA256=$2
export HALO_DATA_SHA256
: "${HALO_CONFIG:?path to the audited YAML}"
: "${HALO_CONFIG_SHA256:?sha256 of audited YAML}"
: "${HALO_WORLD_SIZE:?number of local GPUs}"
: "${HALO_RUN_KIND:?smoke or full}"
case "$HALO_RUN_KIND" in
  smoke) ;;
  full) ;;
  *) echo 'HALO_RUN_KIND must be smoke or full' >&2; exit 2 ;;
esac
PYTHON="${PYTHON:-python}"
verified=$("$PYTHON" - <<'PY'
import hashlib
import json
import os
from pathlib import Path

import yaml

config_path = Path(os.environ["HALO_CONFIG"])
config_bytes = config_path.read_bytes()
if hashlib.sha256(config_bytes).hexdigest() != os.environ["HALO_CONFIG_SHA256"]:
    raise SystemExit("Config digest mismatch")
config = yaml.safe_load(config_bytes)
expected_model = "google/gemma-4-26B-A4B-it"
expected_revision = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
dataset = "runpod-input/train.jsonl"
if config.get("dataset") != [dataset]:
    raise SystemExit("Effective dataset does not match staged input")
if config.get("model_name_or_path") != expected_model or config.get("model_revision") != expected_revision:
    raise SystemExit("Effective model or revision mismatch")
if config.get("expert_parallel_size") != int(os.environ["HALO_WORLD_SIZE"]):
    raise SystemExit("Expert parallel size does not match GPU count")
data_hash = hashlib.sha256(Path(dataset).read_bytes()).hexdigest()
if data_hash != os.environ["HALO_DATA_SHA256"]:
    raise SystemExit("Effective dataset digest mismatch")
metadata = {"model": expected_model, "revision": expected_revision, "dataset": dataset,
            "data_sha256": data_hash, "config_sha256": os.environ["HALO_CONFIG_SHA256"],
            "world_size": int(os.environ["HALO_WORLD_SIZE"]), "kind": os.environ["HALO_RUN_KIND"]}
output = Path("runpod-output")
output.mkdir(parents=True, exist_ok=True)
(output / "run-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
print(f"{data_hash}:{os.environ['HALO_CONFIG_SHA256']}:{expected_model}:{expected_revision}")
PY
)
expected="$HALO_DATA_SHA256:$HALO_CONFIG_SHA256:google/gemma-4-26B-A4B-it:4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
if [ "$verified" != "$expected" ]; then
  echo 'Halo verifier did not confirm the effective inputs' >&2
  exit 1
fi
echo "Verified effective inputs: $verified"
trainer="${HALO_SOURCE_ROOT:?missing verified Halo source root}/scripts/training/sft.py"
if [ "${HALO_LIVE_LOSS:-}" = 1 ]; then
  # Same pinned script, run as __main__ with the live loss callback (train/halo/live_loss.py).
  trainer="$(dirname "$0")/live_loss.py"
fi
exec "$PYTHON" -m torch.distributed.run --nproc_per_node="$HALO_WORLD_SIZE" "$trainer" "$HALO_CONFIG"
