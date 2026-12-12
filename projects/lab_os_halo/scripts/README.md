# scripts

Repository checks and operator tools. `check.sh` is the CPU gate (pytest, ruff, submission audit, public allowlist), `check_public_tests.sh` its minimal public-checkout subset. `devscore.py` and `eval_trained.py` rank and evaluate adapters on a pod, and `hf_publish.py` guards Hugging Face bundles before upload. `hf/` builds local, review-only bundles and never uploads.

All instruments, data and replays are simulated. No real hardware was used.
