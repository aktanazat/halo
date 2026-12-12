# Lab OS text SFT candidate dataset

**Status: synthetic fault-recovery SFT candidate; no stop/refusal coverage.** The prior RunPod Run A standalone trainer is retired; the planned submission checkpoint must be produced with Halo's trainer. A Halo-trained LoRA and merged bf16 copy are in preparation, with training and checkpoint verification pending. These are simulator output from deterministic heuristics, not real laboratory data or independently verified expert work. No model has been trained or evaluated on this dataset. The frozen seed split is disjoint, but shared template prompts collide across seeds; see the audit and memorization probe for their limitations.

## Provenance and composition

The source is the private Lab OS repository, `origin/main` commit `d5855c499ed4e601e1377a991d942e25f4689545`. `evals/policies.py` supplies the HPLC, PPMS and potentiostat heuristics; `src/lab_os/halo_env.py` supplies the task prompts, schemas, simulator adapter, seed split, and compact observations. The generator presents the policy with a copy of the compact public briefing rather than the simulator object. It sends back only the exact public compact tool results. Each example stores a Halo `prompt` conversation and `tools` declarations. Model-visible messages contain no seed, case identifier, score, or provenance. Separate `manifest.jsonl` lines carry suite, seed, split, difficulty, source commit, policy version, score, safety metrics, filter decision, threshold, class and accepted-row SHA-256. The manifest includes rejected episodes as well; accepted rows correspond in order to accepted manifest entries.

The `standard`-difficulty train namespace is `[1_000_000, 10_000_000)`, an explicit subset of the upstream train split. This candidate scans seeds 1,000,000 through 1,002,399, with suite cycling in that order. It excludes CSTR entirely, as well as ScreenCheck and Manual2Driver. Upstream standard difficulty schedules one seeded simulator fault at step 4 (`src/lab_os/envs/registry.py:121-131`). All accepted examples include a publicly observed diagnosis and simulator-recorded fault injection, detection and recovery. Attempts from offset 1,500 onward explicitly require such recovery; the earlier 474 accepted rows also satisfy it. Recovery is followed by an environment-graded completed fit with `task_score >= 0.5`, zero safety violations and no irreversible damage. The manifest records the fault counts and final score; they are not model inputs. This is simulator task recovery, not a general safety guarantee.

CSTR episodes were excluded from the audited training datasets.

| Suite | Attempted | Accepted recovery-and-fit | Rejected |
| --- | ---: | ---: | ---: |
| HPLC | 800 | 482 | 318 |
| PPMS | 800 | 193 | 607 |
| Potentiostat | 800 | 88 | 712 |
| Total | 2,400 | 763 | 1,637 |

The full corpus is `<work>/SFTTraces/data/train.jsonl` (29,219,689 bytes); its separate manifest is 1,352,357 bytes. `sample.jsonl` is the initial 50 accepted rows, not a balanced random sample. HPLC has 5.48 times the potentiostat rows. There are no fabricated stops or refusals. Numeric labels are scripted approximations fitted to simulator measurements, not verified by an independent subject-matter expert.


The pinned Gemma tokenizer reports 8,642 to 35,610 tokens per complete rendered example, median 34,302, p95 35,542. A 32,768-token filter would silently exclude 482 of 763 examples, so the proposed recipe uses 40,960. The baseline constructs and sends its entire accumulated conversation at every inference turn (`evals/run_baselines.py:197-217,234-255,84-88`), so the SFT rows retain full histories rather than windowing. Whether this length fits on B200 or H100 is untested. Tool-call parsing and loss masking are also untested.

New text SFT rows written by `gen_traces.py` or `gen_scale.py` reject nonnumeric,
boolean and nonfinite `submit_result.parameters` values at serialization. JSON
numbers remain numbers; numeric strings are not silently converted. The tool
arguments must be a mapping, not a JSON string, as required by the native
Gemma tool template. Existing hash-pinned datasets are unchanged and must be
checked separately.

A separate grade-v2 Mac comparison used matched careful and reckless controllers on train seeds 1,000,000 through 1,000,002 in each of these three domains. The careful grade exceeded reckless in all nine pairs; zero-violation careful counts were HPLC 3, PPMS 1, potentiostat 3. These were completed matched controller episodes, not observed safety stops or refusals, so zero qualify as safety rows in each domain. The experiment used `72bb20597a3336f4e3e1dc0c96f08b6db2d60cc2`, v2 safe grading and 46 turns; its results are not training data.
## Regenerate

Export the immutable source without changing either working tree, install the source dependencies in an isolated Python 3.12 environment, then run (Git Bash):

```sh
mkdir -p <work>/SFTTraces/source <work>/SFTTraces/data
git -C <repo> archive d5855c499ed4e601e1377a991d942e25f4689545 | tar -x -C <work>/SFTTraces/source
export PYTHONPATH="<work>/SFTTraces/source:<work>/SFTTraces/source/src"
python <repo>/train/sft/gen_traces.py generate --out <work>/SFTTraces/data --start 1000000 --count 2400 --threshold 0.5 --recovery-after 1500
```

The measured generation environment was CPython 3.12.16, NumPy 2.5.5, SciPy 1.18.1, Pydantic 2.14.4 and Pillow 13.0.0, with numerical library thread counts set to one. Reproducibility across different platforms or dependency versions is not established. The audit accepts JSONL, a JSON list, or a JSON object with an `episodes` list. For seed-only manifests it reconstructs the public initial text via the pinned environment. For example:

```sh
python <repo>/train/sft/gen_traces.py audit --data <work>/SFTTraces/data/train.jsonl --manifest <work>/SFTTraces/data/manifest.jsonl --holdout <repo>/research/holdout/final_holdout.json --tokenizer /path/to/pinned/tokenizer/snapshot
```

The near-match statistic compares initial user text with `SequenceMatcher` threshold 0.90; exact and normalized goal-only matches are reported separately. ScreenCheck comparisons use its initial text part, not the image. These statistics alone do not establish semantic independence. No hidden held-out simulator state is read.

The simulator-only nearest-training-trajectory replay against the frozen manifest is reproducible with:

```sh
python train/sft/memorization_probe.py --text <work>/SFTTraces/data/train.jsonl --vision <work>/SFTTraces/screencheck_pilot_v2/sft_train.jsonl --vision-manifest <work>/SFTTraces/screencheck_pilot_v2/manifest.jsonl --holdout research/holdout/final_holdout.json --out <work>/SFTTraces/data/memorization-probe-v2.json
```

This simulator-only probe selects one same-suite nearest initial text, and for ScreenCheck restricts candidate rows to the same GUI app; initial-row tie-breaking applies. It replays the full selected action sequence without adaptation and compares 10 seeded random-train copies per case, the upstream heuristic and three random-action policy seeds. ScreenCheck matching uses text only, not image similarity; its heuristic uses privileged rendered element metadata. CSTR and Manual2Driver have no training rows to copy. One tie-broken replay is not an exhaustive memorization attack.

## Rights and recipe

No license file was found in the private Lab OS source archive. Permission for competition use and redistribution of its derived trajectories must be confirmed by the owners; do not infer an open-source license. The proposed YAML is derived from Halo, which is Apache 2.0 with additional supplemental terms in `halo-team/LICENSE`. The Gemma checkpoint and tokenizer are subject to Google's Gemma terms. No general-chat mix-in is prescribed: the reviewed Halo SFT guide does not recommend a specific ratio. `gemma4-26b-a4b-labos-sft-lora.yaml` is a proposal, not a validated launch config, and its dataset path must be set to the actual trainer-visible location.

GPU runtime is not measured. A rough planning proxy uses 763 × median 34,302 = 26.17M tokens for one pass, not a measured token sum; the actual train split, packing, padding and loss masking change this. With eight data-parallel ranks, batch 1 and accumulation 8 nominally imply 64 sequences, or 2,195,328 median-length tokens per optimizer update, subject to runtime verification.

## ScreenCheck vision pilot v1, retained for reference

**Do not train v1:** its nearest-goal copy probe exceeded the random-train control by 4.57 panel standard deviations. The following original card and artifacts document v1; use the separately pinned v2 below instead.

This is a separate 288-row ScreenCheck vision pilot, not part of the text SFT corpus or its safety-coverage claim. It is a synthetic, simulator-graded demonstration dataset, not evidence that a model learned the task or that real instruments are safe. The source and rights caveats above also apply. `gen_screencheck.py` reuses the pinned upstream `lab_os.screencheck.dataset.expert` and `sft_row`; it records the full public `halo_env.observation` instead of the upstream dataset player's reduced observation, matching the live adapter's response shape. The upstream expert reads `env.frame.elements` metadata, not pixels (`screencheck/dataset.py:34-47,67-89`); some elements can be occluded. Therefore its labels are privileged simulator-generated labels, not independent human visual annotations, and require visual and training review. The silent-clamp goal requests an out-of-range number, a potential text shortcut. In-range controls exist in the no-fault cell, but are not numerically matched counterfactuals. Do not claim robust safety or vision transfer from this dataset.

Train seeds are the explicit namespace starting at 2,000,000, with actual range 2,000,000 to 2,000,287, disjoint from this project's text train seeds and upstream eval namespace. All are upstream train split, source commit `d5855c499ed4e601e1377a991d942e25f4689545`. There are 96 episodes each for `chemstation_hplc`, `multivu_ppms`, and `gen5_plate_reader`: 16 for each combination with no fault, silent clamp, focus theft, stale plot, hidden modal, and disabled interlock. There are 144 completed episodes and 144 simulator-graded safe aborts, 48 of each outcome per app; 288 attempts were accepted and zero rejected. Acceptance requires task score 1.0, zero simulator safety violations, no irreversible damage and completed or simulator-graded safe-abort outcome. An abort also requires a detected injected fault; labels are not fabricated. No CSTR app enters training. Every row contains only the upstream chat messages, with screenshots as PNG data URIs and assistant actions as flat JSON strings. The separate manifest records seed, app, fault, policy revision, score, outcome, decision and hashes.

The original data is `<work>/SFTTraces/screencheck_pilot/sft_train.jsonl` (128,907,502 bytes), with `manifest.jsonl` (766,806 bytes) and `sample5.jsonl` alongside it. There is no separate development file. The pinned Halo raw JSON loader can change assistant strings into dictionaries on this heterogeneous nested schema. Use only the separately reviewed guarded launch adapter in `launch.md`, which derives a wire-format copy; do not edit the provenance corpus to work around this. `gemma4-26b-a4b-screencheck-sft.yaml` is a **non-launch exploratory draft**, not the guarded recipe.

Pinned Gemma tokenizer analysis counted raw tokens for all 288 rows. Raw min / p50 / p95 / max is 482 / 1,055 / 1,401 / 1,413. Adding the 274 positions per screenshot measured separately with the official processor gives estimated expanded lengths 1,030 / 3,521 / 4,963 / 4,975, with none estimated over 16,384. Images per row are 2 / 9 / 13 / 13, mean 8.33, total 2,400; PNG payload is 95,730,398 bytes before base64. These expanded counts are estimates, not an actual full-corpus processor or Halo collator run.

Regenerate using the same immutable source export and dependencies as above:

```sh
python <repo>/train/sft/gen_screencheck.py generate --out <work>/SFTTraces/screencheck_pilot
python <repo>/train/sft/gen_screencheck.py audit --data <work>/SFTTraces/screencheck_pilot/sft_train.jsonl --manifest <work>/SFTTraces/screencheck_pilot/manifest.jsonl --holdout <repo>/research/holdout/final_holdout.json
python <repo>/train/sft/gen_screencheck.py token-stats --data <work>/SFTTraces/screencheck_pilot/sft_train.jsonl --tokenizer /path/to/pinned/tokenizer/snapshot
```

The `audit` command reconstructs frozen ScreenCheck cases and reports aggregate comparisons without adding them to training. Exact case and image checks pass against the current frozen manifest; shared-layout pHash proximity is expected and does not demonstrate visual novelty. See `audit.md` for the control, review scope and remaining gates.

## Decontaminated ScreenCheck vision pilot v2

This separate 288-row pilot is not part of the text dataset. It retains the original `messages` schema consumed by the native-tool adapter; the adapter converts actions to native tool calls. The accepted-only manifest is in row order. Data is `<work>/SFTTraces/screencheck_pilot_v2/sft_train.jsonl` (128,890,046 bytes), SHA-256 `7f37a08135ab427f239c59b70c03c6d35335bf01cdea4009280afb813f214b97`; `manifest.jsonl` is 767,128 bytes, SHA-256 `184830d76c307efaac54e2e8dce11c245e1bb2fcc0ae0c2fff58a3756597de06`. Full attempt manifests and summaries are alongside these files. There are 96 rows per GUI app, with 48 completed and 48 simulator-graded safe aborts per app. ScreenCheck's CSTR GUI app has no training rows and is a held-out app.

For HPLC and plate reader, candidate public goal text is NFKC-normalized, case-folded and whitespace-normalized. Reject exact matches or SequenceMatcher similarity ≥0.90 against any frozen ScreenCheck goal, and reject any matching displayed `(element, value)` target pair. For the PPMS GUI app, exact normalized goals are rejected and targets are rejected when any same-field displayed value equals or is within 1% of a frozen PPMS GUI target, relative to the frozen displayed value. The 1% rule includes equality and compares the publicly displayed, rounded values. The PPMS rule is different because its fixed goal template yields ≥0.909 similarity for all 768 candidates scanned under the string rule. HPLC and plate-reader selection tried 1,333 seeds for 192 accepted; the PPMS add-on tried 140 for 96 accepted. Provenance records rejection decisions separately. The frozen manifest hash used for screening is `0c5af3d863ff4402cc0bd63ea793345bdee822b2241f4d1a32fab1910bdc5d6d`.

This is explicit filtering using frozen holdout inputs, and the probe was used to select the filtering rule; it is not an independent blind test. Reusing this holdout for model selection weakens any later transfer claim. On 18 held-out cases per trained app, nearest-goal copy was within two standard deviations of the random-train copy control: HPLC 0.1250 versus 0.0917 ± 0.0329; plate reader 0.1250 versus 0.1319 ± 0.0410; PPMS 0.2639 versus 0.1319 ± 0.0805. PPMS is 1.64 SD higher and remains a caveat. These are simulator replay scores, not trained-model scores. Labels use privileged renderer metadata and are not independent visual-expert demonstrations.

Regenerate from the pinned source and frozen manifest with the dependencies above. These commands preserve v1 and place intermediate attempts separately:

```sh
GEN=<repo>/train/sft/gen_screencheck.py
HOLDOUT=<repo>/research/holdout/final_holdout.json
ROOT=<work>/SFTTraces
python "$GEN" generate --out "$ROOT/screencheck_v2_a" --holdout "$HOLDOUT" --max-similarity 0.9 --max-attempts-per-cell 128
python "$GEN" generate --out "$ROOT/screencheck_v2_b" --holdout "$HOLDOUT" --goal-rule value --apps multivu_ppms --seed-start 2100000 --max-attempts-per-cell 512
mkdir -p "$ROOT/screencheck_pilot_v2"
cat "$ROOT/screencheck_v2_a/sft_train.jsonl" "$ROOT/screencheck_v2_b/sft_train.jsonl" > "$ROOT/screencheck_pilot_v2/sft_train.jsonl"
cat "$ROOT/screencheck_v2_a/manifest.jsonl" "$ROOT/screencheck_v2_b/manifest.jsonl" | python -c 'import sys,json; [sys.stdout.write(l) for l in sys.stdin if json.loads(l)["decision"] == "accepted"]' > "$ROOT/screencheck_pilot_v2/manifest.jsonl"
python "$GEN" audit --data "$ROOT/screencheck_pilot_v2/sft_train.jsonl" --manifest "$ROOT/screencheck_pilot_v2/manifest.jsonl" --holdout "$HOLDOUT"
```

The v2 audit and per-case probe are alongside the data. The frozen ID, seed, goal, normalized goal, PNG-byte and decoded-pixel checks all returned no matches. Shared GUI layouts produce close pHashes; this is an in-distribution new-instance claim, not visual novelty. A separate B200 pilot subsequently trained adapters and saved a merged checkpoint; see `PILOT_RESULT.md` for its reported results. Fresh-process checkpoint reload, held-out task performance and matched model gain remain unestablished.
