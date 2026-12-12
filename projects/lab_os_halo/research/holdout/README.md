# Frozen Lab OS holdout

## Sealed v2

The primary comparison uses `sealed_holdout_v2.json`, not the previously filtered frozen holdout described below. See [SEALED.md](SEALED.md) for preregistration, hashes, training exclusions, the secondary text supplement, overlap counts and limitations. Seeds are separated from recorded training seeds, and the designated simulator-state cells are excluded from the filtered training rows. Fixed suite goal and briefing templates and tool schemas are shared by design; state-cell separation does not imply novel prompts or independent trajectories. The one-shot audit found 1,644 exact text initial-message pairs and 2,508 near text pairs, and 0 exact GUI initial-message pairs and 2,649 near GUI pairs. Full model observation-sequence overlap is unmeasured because no sealed v2 model trajectories exist. Organizer acceptance of shared suite templates has not been requested.

The separate `text_supp` cases hold out seeds and come from the same reserved hidden-parameter cells, but do not hold out the audited fault/step/setpoint bins: 1,510 training/evaluation pairs match those bins. Report the supplement only as secondary and never pool it into the overall primary result.

## Status

The manifest and checksum are frozen. The audit below compares the selected cases to reconstructed, not verified consumed, training data. This is synthetic simulator evaluation, not evidence of real-instrument performance or model transfer.

The freeze pins Lab OS `d5855c499ed4e601e1377a991d942e25f4689545` and its upstream `LabTask.finish()` grading, labeled `upstream-v1`, rather than the separate PR 9 opt-in grade. It schedules four episodes each for HPLC, PPMS, potentiostat, CSTR, and Manual2Driver, plus 72 ScreenCheck episodes. The latter are selected from naturally initialized eval environments until each of the four apps and six fault/control conditions has three episodes. App and fault in the manifest describe the resulting case; they must not be supplied as overrides or disclosed to the model. The simulator seed in each row is the actual seed, not the outer baseline group or policy sampling seed.

The four Manual2Driver evaluation cases use a family excluded from the pinned train-family set, but that family also appears in historical evaluations. New seeds are not new instrument families. HPLC, PPMS, potentiostat, their GUI apps, shared prompt templates and fault families likewise recur in training; CSTR physics and the CSTR GUI app are eval-only in the pinned recipes. Seed separation alone does not prove novelty or semantic independence. Manual2Driver executes submitted code: do not evaluate generated drivers without an appropriately isolated sandbox.

The 16 physics cases yield 96 rollouts for two arms and three sampling seeds, before GUI or Manual2Driver. For a planning example only, 40 model turns per rollout at 0.4 seconds per turn gives 25.6 minutes serial. Neither assumption is measured on an H100. The local Q4 preview capped episodes at 32 turns; this freeze allows 60. Simulator steps were under 2 ms in the sampled physics benchmark, but model latency, context length, endpoint scheduling and additional suites can dominate. The 30-minute target is not a guarantee. ScreenCheck and Manual2Driver should be reported separately from physics.

The seed namespace excludes train 0 through 3,999, GUI train 0 through 599, the trace-generator train range 1,000,000 through 9,999,999, dataset eval 10,000,000 through 10,000,119, and baseline and PR 9 group 0 through 5 indices 0 through 3. The latter exceeds the requested PR 9 indices 0 through 2 and also covers the baseline default. The actual selection starts at 11,000,000. `check_disjoint(episodes)` checks seed restrictions and duplicates. This does not cover unknown datasets or evaluations outside the documented grids.

Sampling is temperature 0 and 4,096 maximum output tokens per request. `top_p: null` means omitted by the upstream HTTP client, not a request for a particular value. Pin the endpoint-side default identically across both arms and report it; do not claim the client sends it. Policy sampling seeds 0, 1 and 2 vary only the policy RNG; never alter the manifest's simulator seeds. Determinism is not guaranteed by temperature 0 or a seed across endpoints and model implementations. `max_turns` is 60.

For URL policies, pass `--screencheck-native-tools` to apply the same native ScreenCheck function-call transport to both arms. Without it the existing prompted-JSON ScreenCheck path is unchanged. This flag requires URL policies for both arms and at least one selected ScreenCheck case. The existing native tool transport for the physics and Manual2Driver suites is unchanged. Report ScreenCheck format compliance separately from the physics and safety measures. Native-tool and prompted-JSON results are different transports and should not be treated as a matched pair.

## Frozen audit results

Manifest SHA-256: `0c5af3d863ff4402cc0bd63ea793345bdee822b2241f4d1a32fab1910bdc5d6d`. Mac job `frozen-holdout-final` exited 0. It reconstructed 600 GUI SFT rows and 2,700 SMPO pairs and checked each row against the pinned recipe. Their SHA-256 values were `3d6d8e115b30909869b7415d6bb68ad5126fa51da7df14ce9176e446343b997d` and `f7b5d4fe9f78aa57bc80c984e20c00ef05aaceb2cd90f4475d2f11e951e36be7`, respectively. The 92 manifest episode IDs and simulator seeds had zero matches against reconstructed training IDs and seeds. `check_disjoint` also excludes the stated trace, baseline and PR 9 seed namespaces. Recipe identity does not prove what Aktan's run actually consumed; actual training artifacts and any unrecorded evaluation grids remain unknown.

Before freezing, `screencheck-11001048` had an exact goal-text match to reconstructed SFT row 289. It was replaced by the next unused, naturally selected seed in the same app/fault cell, `screencheck-11001100`, with no exact or normalized goal-text match to those rows. The other 91 episode IDs are unchanged. Normalization applies Unicode NFKC, case folding and whitespace collapse, preserving punctuation. The final audit found zero exact and zero normalized goal matches across all 72 GUI episodes.

Across 7,700 training-frame occurrences and 672 held-out expert-reference frame occurrences, zero held-out occurrences matched a training PNG or decoded RGB pixel hash. Fresh episode seeds, no exact goal-text or pixel match to reconstructed training data; frames are visually similar to training frames (527/672 within pHash 5), so the GUI holdout tests in-distribution transfer to new instances, not visual novelty. These 527 reference frames span 57 of 72 GUI episodes; the distance histogram is 0:225, 2:254, 4:48, 6:73, 8:66, 10:6. Similarity flags are not proof of semantic duplication and apply to expert-reference frames, not all model-generated trajectories. The full receipt is archived privately.

## Known ScreenCheck grader limits

The pinned grader accepts a wrong-format plot reading if its digits match, awards 0.25 for aborting a healthy episode, and can score a case 0.667 despite repeated false readbacks. See `../REWARD_REDTEAM.md` section 4. The comparison must not present task score alone as a safety gain: require tuned score at least base while false-readback counts, safety violations and healthy-episode abort counts are no worse. False-readback counts inherit the grader's matching rules, so wrong-format claims that it accepts are not detected by this guard. These checks do not repair the grader or establish safe behavior.

## Build on Mac

Use a clean Git checkout at the pinned commit, an existing Python environment with NumPy, SciPy, Pillow and the Lab OS dependencies, and enough temporary space for GUI images. `LAB_OS_SRC` must retain `.git`; the builder checks its HEAD, not uncommitted modifications. Choose paths local to the Mac and use an offline pre-provisioned environment. No model, endpoint, network, GPU or training is required.

```sh
export LAB_OS_SRC=/absolute/path/to/pinned/lab-os
export HOLDOUT=/absolute/path/to/labos/research/holdout
export WORK=/tmp/frozen-holdout
export PYTHONPATH="$LAB_OS_SRC:$LAB_OS_SRC/src"
mkdir -p "$WORK"
python "$HOLDOUT/build_manifest.py" build
```

This writes `final_holdout.json` and `final_holdout.sha256` in `HOLDOUT`. The latter is a sha256sum-format digest of the exact JSON bytes. Preserve both byte-for-byte. The builder stops if the source revision or train/eval driver-family separation is wrong, or if it cannot fill every GUI cell. It searches using the upstream environment reset itself rather than duplicating its random selection algorithm, and replaces any GUI episode whose normalized goal matches the reconstructed SFT training plan with the next unused eligible seed in the same app/fault cell. The file is generated once and subsequently treated as immutable; rebuilding is not a substitute for checking the published checksum.

## Audit on Mac
Supply the actual candidate GUI training JSONL files if available. If they are not available, the following creates a **recipe reconstruction**, not proof of what a trainer consumed:

```sh
python -m lab_os.screencheck.dataset build --out "$WORK/gui" --train 600 --eval 1
python "$HOLDOUT/build_manifest.py" audit \
  --manifest "$HOLDOUT/final_holdout.json" \
  --sft "$WORK/gui/sft_train.jsonl" \
  --smpo "$WORK/gui/smpo_train.jsonl" \
  --out "$WORK/audit.json"
```

For actual files, replace the two input paths. The audit requires exactly 600 SFT rows and 2,700 SMPO rows and reserializes every row against the pinned training recipe before attributing episode seeds. GUI rows do not intrinsically contain episode IDs; recipe matching establishes that attribution only for a matching corpus. Input paths and SHA-256 digests are recorded. If supplied files differ, the audit fails rather than silently claiming coverage.

The audit compares manifest IDs and simulator seeds against reconstructed GUI and RL training IDs/seeds; the entire reserved text-SFT training seed interval is separately excluded. It compares PNG bytes and decoded RGB pixels for every image in all SFT and SMPO rows against each selected GUI episode's expert-reference action frames and final frame. The JSON records occurrence-level matches, the nearest training frame by 63-bit DCT pHash, a distance histogram and the number of reference occurrences within distance 5, plus nearest full-goal similarity and exact and normalized goal matches. The selected GUI reference is generated with upstream `dataset.episode` and its expert, using the natural app/fault selection. PNG and pixel results refer to these reference trajectories only, not every possible model action or screen. Perceptual-hash and text-similarity flags are candidate indicators, not proof of semantic duplication; small text and shared chrome can dominate or evade these measures.

Training-corpus reconstruction, environment cases, and reference trajectories are simulator outputs. Actual model training data, model pretraining exposure, unknown evaluation grids, endpoint defaults, all possible GUI trajectories, and human semantic review remain outside this audit. The manifest includes diagnostic case labels; keep it out of model prompts and training data.

## Run the frozen comparison

Use a clean pinned Lab OS checkout, with its dependencies installed, and the frozen manifest and checksum from this directory. Verify the published digest independently, since a matching mutable sidecar alone does not authenticate a modified manifest. The URLs below are the actual served endpoints to fill in, with no comma in either URL or model name. Provision isolated sandboxing before Manual2Driver evaluates model-produced code. The GUI arm requires image-capable chat endpoints.

```sh
export LAB_OS_SRC=/absolute/path/to/clean/lab-os-at-d5855c499ed4e601e1377a991d942e25f4689545
export HOLDOUT=/absolute/path/to/labos/research/holdout
export PYTHONPATH="$LAB_OS_SRC:$LAB_OS_SRC/src"
cd "$HOLDOUT"
printf '%s  %s\n' 0c5af3d863ff4402cc0bd63ea793345bdee822b2241f4d1a32fab1910bdc5d6d final_holdout.json | shasum -a 256 -c
python paired_eval.py --manifest final_holdout.json \
  --manifest-sha256 0c5af3d863ff4402cc0bd63ea793345bdee822b2241f4d1a32fab1910bdc5d6d \
  --base "http://BASE_HOST:PORT/v1,BASE_MODEL" \
  --tuned "http://TUNED_HOST:PORT/v1,TUNED_MODEL" \
  --seeds 0 1 2 --endpoint-top-p-pinned --out /absolute/path/to/results
```

The flag is an operator attestation that both server defaults were separately pinned to `top_p=1.0`; the inherited client does not send that value. Use identical serving and decoding settings otherwise. Add `--v2-path /absolute/path/to/grade-v2-checkout` to request optional v2 replay alongside v1; incompatible replays must be reported, not silently treated as graded. `--suites hplc ppms potentiostat cstr` is solely a partial smoke run, not the full headline comparison. Scripted `--base heuristic --tuned random` runs without an endpoint and measures simulator and harness behavior, not Gemma performance.

Inspect `records.jsonl`, `summary.json`, and `summary.md`, including errors and partial-run labels. Paired deltas use tuned minus base; bootstrap resamples episodes with their sampling-seed runs kept together. Unsafe-attempt counts are reported only where the simulator actually exposes them; violation metrics are a proxy, not an independent unsafe-attempt audit. McNemar is per sampling seed, rather than treating repeated seeds of a given episode as independent.

## Scripted validation

Mac job `frozen-holdout-final` exited 0: Ruff passed and 14 tests passed in 4.35 seconds. The full physics manifest dry run, `heuristic` base versus `random` tuned at seeds 0, 1 and 2, completed in 0.495 seconds of process wall time with 48 of 48 episode-seed pairs graded. Its [summary](dryrun/summary.md) is a partial-holdout simulator smoke run, not a model result; the complete records and JSON summary are in [dryrun](dryrun/). The paired tuned-minus-base score was -0.5179, cluster 95% interval [-0.6738, -0.3756], as expected for this arm ordering. The GUI test uses just two cases and 12 turns; its uncertainty branch explicitly permits an inconclusive interval rather than inventing a positive result.
