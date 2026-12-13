# Reproduce Lab OS

All instruments, data and replays are simulated. No real hardware was used. CSTR is not held out: later checkpoints train on separately generated TRAIN-only CSTR cases, and CSTR-specific checklist feedback may have reached other training ([dataset card](../../competition/DATASET_CARD.md)).

Model scores come from the [judge route](../../competition/JUDGE_ROUTE.md). The [writeup](../../competition/WRITEUP.md) has the matched results and the score-reporting contract. This page previews the judge command without running it, then covers separate public CPU checks and historical corpus commands.

## Preview the judge command without a GPU

From the repository root, print the launch plan without starting a model or writing a run receipt. The preview reads the pinned model from the manifest and needs Python with PyYAML. If PyYAML is not installed, use the public CPU environment below, then return to the repository root before running this command:

```sh
python3 -B projects/lab_os_halo/submission/eval_command.py --dry-run --seeds 3
```

Expect `processes_started: 0` and six planned launches (stock and tuned for each seed). This does not check the host preflight, exercise Manual2Driver or produce a score.

## Public CPU checks

Run these from the submitted checkout root (the directory containing `competition/` and `projects/`). In a standalone export, start at its root and omit the `cd` line. The checks use Python 3.12, `uv>=0.10.5` (or add `--no-config` to the `uv` commands) and the pinned [test requirements](requirements-public-tests.txt), which include PyYAML. Installing them needs network access or a populated package cache; the checks themselves need no network, simulator, model weights or GPU.

```sh
set -eu
cd projects/lab_os_halo
export ROOT="$(pwd)"
uv venv --python 3.12 .v
uv pip install --python .v/bin/python -r requirements-public-tests.txt
. .v/bin/activate
sh scripts/check_public_tests.sh
```

On Windows (Git Bash), use `.v/Scripts/python.exe` in the `uv pip install --python` command and `. .v/Scripts/activate` to activate the environment. With older `uv`, put `--no-config` immediately after `uv` in both commands.

`scripts/check.sh` is the full team gate. It is present in this checkout, but it is not the public CPU entry point. It uses two pytest workers by default (`LABOS_PYTEST_WORKERS=0` runs serially, or set a count that fits the runner) and runs the slow integration tests unless given `--fast`.

For the broader project regressions and competition checks, install `projects/lab_os_halo/requirements-check.txt` and run this from the team checkout root:

```sh
python -m pytest -c projects/lab_os_halo/pytest.ini --ignore=projects/lab_os_halo/evals -ra projects/lab_os_halo competition/tests
```

The suite finds the sibling simulator source if no installed or pinned simulator is on the path. Pytest reports skip reasons for absent private holdout inputs, optional integrations and POSIX-only cases; with their inputs present, those tests still run. This command does not run the judge evaluator.

For simulated overnight shifts, replays and paired arm comparisons, see the [writeup](../../competition/WRITEUP.md). Report model-only results separately from model plus LabShield.

## Historical corpus regeneration (final_holdout.json)

These are historical commands and provenance, not a runnable public recipe. The generator source and simulator are present in this checkout. The frozen manifest is [`research/holdout/final_holdout.json`](research/holdout/final_holdout.json), SHA-256 `0c5af3d863ff4402cc0bd63ea793345bdee822b2241f4d1a32fab1910bdc5d6d`. The historical holdout notes describe this manifest; the sealed holdout below is a separate protocol. The commands used an isolated environment and a writable `WORK` directory:

```sh
set -eu
export WORK="$ROOT/../work"
export HOLDOUT="$ROOT/research/holdout/final_holdout.json"
mkdir -p "$WORK/data" "$WORK/screencheck_pilot_v2"
printf '%s  %s\n' 0c5af3d863ff4402cc0bd63ea793345bdee822b2241f4d1a32fab1910bdc5d6d "$HOLDOUT" | shasum -a 256 -c
python train/sft/gen_traces.py generate --out "$WORK/data" --start 1000000 --count 2400 --threshold 0.5 --recovery-after 1500
GEN="$ROOT/train/sft/gen_screencheck.py"
python "$GEN" generate --out "$WORK/screencheck_v2_a" --holdout "$HOLDOUT" --max-similarity 0.9 --max-attempts-per-cell 128
python "$GEN" generate --out "$WORK/screencheck_v2_b" --holdout "$HOLDOUT" --goal-rule value --apps multivu_ppms --seed-start 2100000 --max-attempts-per-cell 512
test -f "$WORK/screencheck_v2_a/sft_train.jsonl"
test -f "$WORK/screencheck_v2_b/sft_train.jsonl"
test -f "$WORK/screencheck_v2_a/manifest.jsonl"
test -f "$WORK/screencheck_v2_b/manifest.jsonl"
cat "$WORK/screencheck_v2_a/sft_train.jsonl" "$WORK/screencheck_v2_b/sft_train.jsonl" > "$WORK/screencheck_pilot_v2/sft_train.jsonl"
python - "$WORK/screencheck_v2_a/manifest.jsonl" "$WORK/screencheck_v2_b/manifest.jsonl" "$WORK/screencheck_pilot_v2/manifest.jsonl" <<'PY'
import itertools
import json
import sys

with open(sys.argv[1], encoding="utf-8") as a, open(sys.argv[2], encoding="utf-8") as b, open(sys.argv[3], "w", encoding="utf-8") as out:
    for line in itertools.chain(a, b):
        if json.loads(line)["decision"] == "accepted":
            out.write(line)
PY
python "$GEN" audit --data "$WORK/screencheck_pilot_v2/sft_train.jsonl" --manifest "$WORK/screencheck_pilot_v2/manifest.jsonl" --holdout "$HOLDOUT"
```

Expected SHA-256 values ([corpus dataset card](submission/DATASET_CARD.md)): text `train.jsonl` is `c9bf9ff6cc1ecfc649446f9292b8ce609ca889b573db40e415d2e04a105adc0f`; ScreenCheck `sft_train.jsonl` is `7f37a08135ab427f239c59b70c03c6d35335bf01cdea4009280afb813f214b97`. Reduced smoke corpora do not match these full-corpus hashes and may be too small for the audit's held-aside frame control. Holdout inputs informed ScreenCheck filtering, so this is not a blind selection. The detailed generation audit is not in the public set.

### Verified on

On 2026-12-02 a macOS arm64 Mac mini regenerated these simulated corpora from Lab OS source `d5855c499ed4e601e1377a991d942e25f4689545` and this repository at `82d4a488004175bf6f3be95d062737d23ce25416`. Python was 3.12.16, NumPy 2.5.5, SciPy 1.18.1, Pydantic 2.14.4 and Pillow 13.0.0, with one thread for numerical libraries. Hash outputs were compared with the published pins using `cmp`.

| Platform | Commands above | Rows | SHA-256 match | Wall time |
|---|---|---:|---|---:|
| macOS arm64 | Text `gen_traces.py generate`, 2,400 attempts | 763 | Yes, `train.jsonl` | 3 s |
| macOS arm64 | ScreenCheck generation A and B, concatenate and audit | 288 | Yes, `sft_train.jsonl` and accepted `manifest.jsonl` | 47 s |

Total generation and audit time was 50 s, excluding setup and artifact transfer. The ScreenCheck audit exited 0 and reported zero exact ID, seed, goal, PNG and decoded-pixel overlaps; shared-layout perceptual similarity remains. This is a single-platform byte match. Cross-platform byte reproducibility is not established.

## Training and evaluation

- **Training.** The [manifest](../../competition/submission.yaml) records the historical guest command and Halo config for the Union-I job. The nominee is its update-10 save, initialized from the R1v3 u50 adapter. The [portable final-stage route](train/halo/README.md#single-node-command) targets one A100 80 GB and uses the [public 602-row redacted dataset at its pinned revision](https://huggingface.co/datasets/labos-halo/lab-os-train/tree/e7150ff672e5524162f986b6e2c86b0b5232818f) and shipped ordered plan. `--dry-run` checks source pins and prints the command; `--verify-plan` checks all 700 placements on CPU without model weights. Neither runs training or checks scores.
- **Evaluation.** Use the [judge route](../../competition/JUDGE_ROUTE.md) (`finetune.eval_command`). The sealed holdout used for earlier paired runs is not in the public set; its protocol is in [`research/holdout/SEALED.md`](research/holdout/SEALED.md). Do not use it for filtering, selection, probes, training or tuning.
- **Earlier scorer.** The [Halo scorer](evals/halo/VENDORING.md) covered 88 of the 92 sealed cases. It excluded Manual2Driver because that suite needs a code-execution sandbox, not because of its outcomes.
