# Union-I simulator data generation

All instruments, data and replays are simulated. No real hardware was used.

This reproduces the selection of 207 Potentiostat and 138 PPMS simulator rows for `labos-halo/lab-os-train@e7150ff672e5524162f986b6e2c86b0b5232818f`. It does not rebuild the 257 inherited replay rows, the released dataset packaging, the training schedule, or the adapter. Use the pinned dataset and the Union-I training recipe for retraining.

- `solver-chunk-h.py` drives the public `LabTask` simulator using observations in the briefing and tool replies. It checks the score after submission and records all attempts and admitted rows. The shipped SHA-256, `6a0b829474803e07bf8fcf1dc1dc88cd2270986272fd94a824566ea6fe469f8f`, matches the solver source digest in all 46 retained run pins.
- `derive-chunk-h.py` reconstructs admitted rows from attempts. `merge-chunks.py` checks these against the guest rows, checks seed bounds and uniqueness, and concatenates in run order. The other `derive-chunk*.py` files are historical versions imported by the exact merger, but the v13 bands select only the `-h` variant. The helpers match the sealed inventory.
- `select_ratio_i.py` excludes matching earlier-pack seeds across both suites, then ranks each remaining row by SHA-256 of `unionI:` plus its row hash and keeps the requested share. Its bytes match the selection record: SHA-256 `b9d4b5774ab8db6da9fdf00ffbb7eadbf5c62b1b14c7b61e979e114d6e2dd38d`. `reproduce.py` supplies the recorded run order and reconstructs the selector invocation; the original shell command was not retained.

### Run on CPU

From the repository root in Bash on x86-64 Linux (the recorded runs used Ubuntu 24.04 and Python 3.12), use a fresh environment without Halo installed. The package from `projects/lab_os/src` is used directly. `chunks-v13.json` lists `[run name, suite, inclusive seed lower bound, exclusive seed upper bound, admitted count]` in merge order: 46 chunks, standard difficulty, train split, no injected faults, 120-second simulated stabilization. The seed bands are Potentiostat `[7391100, 7392000)` and `[8457000, 8457100)`, and PPMS `[8455996, 8456400)`.

```bash
D="$PWD/projects/lab_os_halo/train/halo/union_i/datagen"
T=$(mktemp -d)
W="$T/run"
(cd "$D" && sha256sum -c SHA256SUMS)
python3.12 -m venv "$T/venv"
source "$T/venv/bin/activate"
python -m pip install numpy==2.2.6 scipy==1.15.3 pydantic==2.11.7 pillow==11.2.1 pyyaml==6.0.2
python -X utf8 -B "$D/reproduce.py" generate "$W" --dry-run
python -X utf8 -B "$D/reproduce.py" generate "$W"
python -X utf8 -B "$D/reproduce.py" select "$W"
```

The merge preserves the recorded row and provenance order and writes the manifest with its recorded CRLF terminator; the JSONL files use LF.

The dry run prints all solver commands and the merge command without creating the working directory. To run only a small recorded chunk, use `generate "$T/canary" --chunk ppmspot-chunk-pot-x57096` instead of the full `generate` command. The 46 historical job receipts span about 43 minutes with parallel dispatch; individual receipts span about 4 to 8 minutes, including setup. This script runs chunks serially; the corresponding receipt durations sum to about 3.5 hours. Local time varies. Numerical libraries and platform can affect row bytes; the runner checks the recorded hashes and stops on mismatch.

The dry run was checked on the public tree. Local Linux CPU checks of `ppmspot-chunk-pot-x57096` and `ppmspot-chunk-ppms-x56380` admitted the recorded 4 and 14 rows with the same observations. The fitted submission values differed slightly from the recorded runs, so the raw row and provenance hashes did not match. Full byte-exact regeneration on a different CPU is not established. Use the pinned dataset for exact retraining inputs, or a hash-matched solver pool to reproduce selection.

### Replay selection from an existing pool

If you already have the hash-matched v13 `rows.src.jsonl` and `provenance.jsonl` in `$POOL`, use the same selection command with `--pool "$POOL"` and a new working directory. The runner recreates the ten original pack path labels with seed-only records. `prior-training-seeds.json` is the per-pack intersection of seeds from non-replay training provenance with the admitted v13 candidate seeds, using integer seed equality regardless of suite, as in the selector. Its SHA-256 is `364fa6000f3c67102057955ea29b863f33edc41958c0b25eea8660ee72c70185`. It contains 414 distinct training-band seeds and no trajectories or evaluation cases. The canonical relative input paths are kept because the receipt records them.

```bash
python -X utf8 -B "$D/reproduce.py" select "$T/reselection" --pool "$POOL"
```

| Output path under the working directory | SHA-256 |
| --- | --- |
| `selI/drop13/rows.src.jsonl` (1,274 rows) | `2a7f9526d95da6ed59b9441c06219ec5954a66fcb43af3f100498705be9688f9` |
| `selI/drop13/provenance.jsonl` | `3ef6521a3615e6e9b8a257917f6f71b2dc6db77d5cbb43120bbe7354938a2157` |
| `selI/drop13/seed-band-manifest.json` | `58c503e637979f06ae3ed8d1cc0a7b571bf08cbbd6f627cc6cdd3ef2aeb14ede` |
| `selected/exclude-seeds.json` | `ba539a0be464ae25cbab33e33a66b05e97f45447e99d1f6afc89bc8670e6551e` |
| `selected/select-ratio-receipt.json` | `638d8c1dcfef476b06181586a335da5bba7db4b1ee6bec4a6f665e63631f4e77` |
| `selected/rows.src.jsonl` (345 raw rows in merge order) | `aa80e25c2a7cf5208a68ecf8a539008e0e11e6651d103f5040d27542fe56cbed` |
| `selected/provenance.jsonl` | `33df826dc3413dc905071749f8cab7dd889257d87c439dd35221bcc4085aec50` |

The receipt and exclusions are historical byte pins. The last two checksums pin the extraction of the retained raw rows and their provenance in merge order, before adding training row IDs.
