#!/bin/sh
# Run from a public checkout with the pinned test requirements installed.
set -eu
cd "$(dirname "$0")/.."
python -m pytest -q evals/halo/test_eval_command.py submission/test_check_public.py
python -c 'import hashlib; from pathlib import Path; p = Path("research/holdout/final_holdout.json"); assert hashlib.sha256(p.read_bytes()).hexdigest() == "0c5af3d863ff4402cc0bd63ea793345bdee822b2241f4d1a32fab1910bdc5d6d", "holdout digest mismatch"; print("holdout digest OK")'
