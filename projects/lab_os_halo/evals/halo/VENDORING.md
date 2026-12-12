# Halo evaluation source plan

This is a local planning inventory, not permission to copy, publish or submit. Lab OS is Aktan's project. Obtain both Davis's and Aktan's approval before vendoring or publishing any part of it. No checkpoint, evaluation data or results are supplied by this plan.

## Exact source inventory

Source: Lab OS commit `d5855c499ed4e601e1377a991d942e25f4689545`. Paths below are relative to its root; sizes are bytes of tracked file content at that checkout. The selected 34 files total 291,560 bytes, with a largest file of 37,749 bytes. This is below 10 MB per file and 100 MB total. The source tree must retain these relative paths; all files below are required by the recorded full-tree pin, even where a subset may be sufficient for one episode.

| Path | Bytes |
| --- | ---: |
| evals/__init__.py | 0 |
| evals/policies.py | 15185 |
| evals/run_baselines.py | 18334 |
| manuals/balance_mt_xs204.md | 2327 |
| manuals/driver_interface.md | 2404 |
| manuals/hplc_pump_qp400.md | 2595 |
| manuals/magnet_psu_cmp90.md | 2922 |
| manuals/smu_psm2450.md | 2166 |
| manuals/temp_controller_tc336.md | 1970 |
| src/lab_os/__init__.py | 123 |
| src/lab_os/drivers/__init__.py | 80 |
| src/lab_os/drivers/chaos_fuzzer.py | 19095 |
| src/lab_os/drivers/env.py | 12985 |
| src/lab_os/drivers/reference/__init__.py | 368 |
| src/lab_os/drivers/reference/balance.py | 3446 |
| src/lab_os/drivers/reference/hplc_pump.py | 3374 |
| src/lab_os/drivers/reference/magnet_psu.py | 3295 |
| src/lab_os/drivers/reference/smu.py | 3056 |
| src/lab_os/drivers/reference/temp_controller.py | 2217 |
| src/lab_os/drivers/sim_devices.py | 25097 |
| src/lab_os/envs/__init__.py | 84 |
| src/lab_os/envs/cstr.py | 12472 |
| src/lab_os/envs/hplc.py | 15422 |
| src/lab_os/envs/potentiostat.py | 13091 |
| src/lab_os/envs/ppms.py | 14028 |
| src/lab_os/envs/registry.py | 14397 |
| src/lab_os/halo_env.py | 37749 |
| src/lab_os/protocol.py | 4457 |
| src/lab_os/safety/__init__.py | 80 |
| src/lab_os/safety/whitecircle_policies.json | 5093 |
| src/lab_os/screencheck/__init__.py | 75 |
| src/lab_os/screencheck/dataset.py | 12951 |
| src/lab_os/screencheck/env.py | 19656 |
| src/lab_os/screencheck/gui_renderer.py | 20966 |

Verify the tree from the root of the proposed source copy with the following command. It hashes sorted relative POSIX paths and bytes, each prefixed with its unsigned 8-byte big-endian length. It excludes Python bytecode and `__pycache__`; do not include other extra files or symlinks in the selected directories.

```sh
python - <<'PY'
import hashlib
from pathlib import Path
root = Path('.').resolve()
files = [root / p for p in ('evals/__init__.py', 'evals/policies.py', 'evals/run_baselines.py')]
for directory in ('src/lab_os', 'manuals'):
    files.extend(p for p in (root / directory).rglob('*')
                 if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
h = hashlib.sha256()
for path in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
    if path.is_symlink() or not path.is_file():
        raise SystemExit('invalid file: ' + str(path))
    name, data = path.relative_to(root).as_posix().encode(), path.read_bytes()
    for value in (name, data):
        h.update(len(value).to_bytes(8, 'big'))
        h.update(value)
print(h.hexdigest())
PY
```

Expected SHA-256: `32b834a60f7e6ed604b87fa6126e3f429e46f70614164fc861feeedcdf235ba3`. Use byte-preserving copies, not platform line-ending conversion.

## Stock image and single-model runner

The organizer's competition repository, available to judges in their own Halo checkout, contains the training Dockerfile (`Dockerfile:109-114,292-297`) and `uv.lock`. It pins PyTorch 2.11.0+cu130, Transformers 5.24.1, Accelerate 1.11.0, Hugging Face Hub 1.33.0, NumPy 2.4.6, SciPy 1.17.1, Pydantic 2.12.3 and Pillow 13.0.0. It has no vLLM package; the separately documented vLLM rollout image is not the stock training image (organizer repository, `agent-docs/infrastructure/rollout-servers.md:1-7`). No package installation is performed by this runner.

`sh evals/halo/eval_command.sh --model MODEL --revision REVISION --seed SEED --out OUTSIDE_REPO` loads one public merged BF16 safetensors model in-process with Transformers and scores one seed. `--revision` is optional. Remote models accept `org/name`, `hf://org/name`, `hf://org/name@REVISION`, `https://huggingface.co/org/name` and `https://huggingface.co/org/name/tree/REVISION`. An embedded revision and `--revision` must agree. Full 40-hex commits are normalized to lowercase; other revisions are anonymously resolved to a full commit before download, with missing or empty revisions defaulting to `main`. Local directories may specify `--revision` as a provenance label; it does not select or verify local files. The manifest defaults to the pinned sealed v2 file and the simulator to `vendor/lab-os`, neither currently released there. Authorized local use can override `--manifest`, `--manifest-sha256` and `--lab-os-src`. The judge would invoke the command separately for each model and seed. Generation is sequential and greedy, not batched; the seed is recorded but does not introduce sampling. Per-episode reports use zero-based manifest-order indexes, not sealed IDs or episode seeds, with scores and violation flags. The source tree and manifest pins are checked before model loading.

Before simulator imports, the scorer copies only the pinned inventory into an isolated temporary staging tree and verifies the staged bytes. Only that tree is added to the import path; source and working-directory paths are removed. Transformers and PyTorch must resolve from site-packages. The staging tree is discarded after scoring.

Calculate the checkpoint pin once over the exact snapshot to be evaluated:

```sh
PYTHONPATH=evals/halo python -c 'from pathlib import Path; import sys; from hf_client import checkpoint_tree_sha256; print(checkpoint_tree_sha256(Path(sys.argv[1])))' "$MODEL"
```

This hashes checkpoint files, excluding Hugging Face's `.cache` bookkeeping, in sorted relative POSIX path order, with each path and file content preceded by an unsigned 8-byte big-endian length. It reads the full checkpoint before model loading. `--model-tree-sha256` is optional; when provided, the hash must match. The snapshot must not change while it is being evaluated. A remote snapshot is downloaded anonymously at its resolved commit into a temporary directory. The report records the tree hash, requested revision, resolved revision and revision source (`pinned`, `resolved`, `default_main` or `not_applicable_local`). All safetensors index shard references must name files inside the checkpoint directory.

By default, Manual2Driver is excluded by suite name, not by outcome, because the upstream model-code subprocess is not a security sandbox. The default judged subset remains 88 of 92 cases; its aggregate is not the full sealed primary. Optional `--manual2driver` additionally writes a separate `manual2driver.json`, without changing `summary.json` or its pooled score. This option requires a local Linux Halo Bubblewrap backend with networking disabled and a successful startup probe; it fails closed if unavailable. The local executor's read-only system mounts must contain no secrets or sealed material, and the evaluator rejects known private input and output paths under those mounts. No remote sandbox is used. The preregistered sealed v2 primary remains separate. Keep manifests and model artifacts private until separately approved.

### Output and exit codes

The scorer writes one `OUT/summary.json` (schema `labos.single_model_eval.v2`). It flushes and syncs a temporary file, then publishes it with a hard link, which refuses to overwrite an existing summary. Where the filesystem has no hard links, it prints a note to stderr, re-checks that no summary exists and uses an atomic replace; that fallback leaves a narrow overwrite race. Episode artifacts and the staged source are temporary.

`mean_task_score` is the arithmetic mean of the upstream `task_score` over graded episodes, or `null` when none were graded. The summary also records the model identity (repository, revision, config and checkpoint tree digests), the manifest and simulator source digests, the excluded Manual2Driver count and ID digest, `episodes`, `graded`, `errors`, `complete` and one record per episode. A failed record carries only its ID, suite and `error: true`.

| Exit | Meaning |
|---:|---|
| 0 | Complete: `complete` is true, every episode was graded and `errors` is 0 |
| 3 | Partial: at least one episode failed and no integrity failure occurred; `complete` is false and the mean covers only graded episodes |
| 4 | Input or integrity failure, including an explicit ScreenCheck case mismatch even if the episode also failed; no new summary is written |
| 2 | Invalid usage, `OUT` inside the checkout, or `OUT/summary.json` already exists |

Use a fresh `OUT` for every model and seed. Summaries include local resolved paths and case-derived identifiers, so share a reviewed redacted export, not the raw file.

This is not established as judge-ready: source rights, accessible pinned evaluation data, public model access, stock-image execution and GPU runtime remain unresolved. In particular, no GPU timing, real-model tool round-trip or judge rerun has been established. The training `run.command` is separate: the organizer repository's `competition/submission.yaml:47-53` requires a clean public Halo image, no tokens or installation, and a command available on both base and submitted commits. Lines 112-113 require an `eval_command` that scores one model, separately rerun for base and tuned across three seeds. The YAML specifies no separate eval image selector; do not assume the distinct vLLM image is allowed.
