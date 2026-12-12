#!/bin/sh
# One invocation scores one model with one sampling seed.
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python "$SCRIPT_DIR/eval_command.py" "$@"
