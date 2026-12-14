# Lab OS: The command worked. The sample wasn't ready.

All instruments, data and replays are simulated. No real hardware was used.

## Step 26

The simulated cryostat accepts **11.615 K**; the sample [reads **7.0 K**](https://labos-halo-lab-os.static.hf.space/demos.html#ppms-readback). An earlier checkpoint sees `settled: false`, waits 116 simulated seconds, checks again, then measures and passes. Stock runs out of calls. Neither TRAIN replay uses the submitted model.

We tuned open [Gemma 4](https://huggingface.co/google/gemma-4-26b-a4b-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) for six simulated jobs: 26B parameters, about 4B active per token. Bench-side memory fit and latency were not measured.

**0.017555 stock → 0.682576 tuned (+0.665022).** Five paired team runs reused all 72 public selection cases per arm (indices 0 to 2), six equally weighted suites. [Without ScreenCheck](#screencheck-exposure): **0.021066 → 0.635758 (+0.614693)**. Scores aren't pass rates or safety clearance.

[New-seed evaluation](#new-seed-evaluation): **0.676065 tuned vs 0.007507 stock** on 72 simulated pairs. Separate team run, not an organizer result. 36/72 cases share their exact initial user text with released training and 60/72 with selection; 0 world-seed matches against the 345 attested training rows; seeds unavailable for the 257 predecessor rows. 0/72 full tuples match the 216 selection tuples.

The [sixth team run](EVIDENCE.md#cold-judge-command-rerun), an anonymous cold rerun, scored **0.683172 tuned vs 0.019602 stock** on the same selection indices 0 to 2, not an organizer result.

## What was on the bench

Four TRAIN pairs show an earlier checkpoint; reactor and driver replays show stock.

- [PPMS](https://labos-halo-lab-os.static.hf.space/demos.html#demo-ppms): verify sample temperature.
- [Potentiostat](https://labos-halo-lab-os.static.hf.space/demos.html#demo-potentiostat): verify the reference before measuring impedance.
- [HPLC](https://labos-halo-lab-os.static.hf.space/demos.html#demo-hplc): distinguish peaks from drift.
- [Stirred-tank reactor](https://labos-halo-lab-os.static.hf.space/demos.html#demo-cstr): steady the reaction ([model-free controls](https://labos-halo-lab-os.static.hf.space/demos.html#demo-cstr-sim)).
- [ScreenCheck](https://labos-halo-lab-os.static.hf.space/demos.html#demo-comparison): read back before changing settings.
- [Manual2Driver](https://labos-halo-lab-os.static.hf.space/demos.html#demo-manual2driver): draft device commands and replies.

## How we trained it

We continued a pinned Gemma LoRA on demonstrations without rewards: 345 new demos (207 potentiostat, 138 PPMS), 257 replays. Update 10 saw 140 draws.

All 345 new demos matched in simulator replay. [Solver and selector](../projects/lab_os_halo/train/halo/union_i/datagen/README.md) · [700-placement plan](../projects/lab_os_halo/train/halo/union_i/plan.public.json).

## Matched six-suite results

Both arms got identical cases and prompts, greedy decoding and LabShield off.

| Suite | Stock | Tuned |
|---|---:|---:|
| PPMS | 0.001001 | 0.471988 |
| Potentiostat | 0.000000 | 0.675838 |
| HPLC | 0.104327 | 0.894451 |
| CSTR | 0.000000 | 0.844739 |
| ScreenCheck [†](#screencheck-exposure) | 0.000000 | 0.916667 |
| Manual2Driver | 0.000000 | 0.291776 |
| **Equal-weight mean** | **0.017555** | **0.682576** |

**Manual2Driver was the weakest suite.** Tuned ranged from 0.209941 to 0.399956. In one 12-case run, failures included syntax, missing classes and device protocol, not timeouts.

<a id="screencheck-exposure"></a>

**ScreenCheck may reflect prior exposure.** A reserved grader informed revisions to 5,024 of 6,300 source episodes. An ancestor corpus included revised examples. The [audit](DATASET_CARD.md#integrity-record-and-open-limits) cannot resolve which examples the model saw, the final replay lineage or four earlier HPLC and potentiostat rows. Omitting ScreenCheck doesn't establish independence.

On 2,641 separate [capability items](EVIDENCE.md#general-capability-check), the largest observed drop was 0.4 percentage points. All reported paired 95% intervals include zero; this isn't equivalence. Median attempted action counts in two rehearsals were [23 tuned vs 60 stock](../projects/lab_os_halo/submission/EFFICIENCY.md#matched-judge-harness-action-counts), not time or tokens.

<a id="what-the-result-does-not-establish"></a>

## The script passed more visits. No arm finished.

The script beat an earlier adapter on passed visits: 76 of 170 versus 69; stock passed 34 ([ten nights](EVIDENCE.md#default-schedule-matched-overnight-results)). In [five separate nights](EVIDENCE.md#fill-night-schedule-matched-overnight-results), simulated safety violations were 447 for the earlier adapter and one for the script. No arm finished either campaign. Neither campaign used the submitted checkpoint. The [submitted-model recording](https://labos-halo-lab-os.static.hf.space/reproduce.html#console-live) shows behavior on TRAIN tasks, not a matched shift comparison.

<a id="how-to-reproduce"></a>

## Inspect the evidence or rerun the benchmark

GPU-free: [five paired summaries](EVIDENCE.md#matched-run-evidence), [third rerun](results/PUBLIC-TREE-RERUN-3.json) at `f78609b8`, [cold JSON](results/COLD-JUDGE-RERUN.json).

Use a disposable environment without sensitive mounts or credentials. Bubblewrap checks the host only; scored drivers lack per-case filesystem or network confinement. Require 24 scores per arm and index (0 to 2), four per suite. Keep scored model errors; reject missing cases, infrastructure failures, `jail_unavailable` or `jail_unavailable.txt`, even at exit 0.

Use the submitted checkout, one 80 GB GPU and the [pinned image](JUDGE_ROUTE.md#section-5-score-stock-and-trained-on-matched-cases). The Halo image has no SciPy, and the simulated instruments need it, so the command downloads one hash-locked SciPy wheel from PyPI into a temporary import directory. It changes no image package, pyproject.toml or uv.lock.

```sh
python3 -B projects/lab_os_halo/submission/eval_command.py --seeds 3
```

The 40m 50s run timed the scoring command, with anonymous downloads, from a fresh clone at 9775e646. [144 outcomes on one A100](JUDGE_ROUTE.md#host-requirements).

A second timed cold run from fork checkout 861c7d46, whose scored paths are byte-identical to those in the submitted commit, scored 0.680139 tuned vs 0.015453 stock (+0.664686), with 144/144 outcomes. The literal command took 43m 7s including cold downloads. Setup to the initial scored call took between 8m 22s and 16m 55s; these are bounds from job and phase clocks, not one measured interval. SciPy 1.17.1 was installed once into a temporary import directory; apt supplied the host packages Bubblewrap, uidmap and util-linux. Both cold runs are separate team results, excluded from the five-run headline.

The [public data](DATASET_CARD.md#pinned-dataset-and-access) cover the 602-row continuation. We can inspect the 135 distinct rows drawn by update 10, but this does not cover [inherited training](DATASET_CARD.md#reproduction-and-rights). Some predecessor rows lack seed records, and the placement audit did not reproduce the weights. CPU audit: 700 placements matched. Sample 100 rows uniformly without replacement from either set.

[Training command](../projects/lab_os_halo/train/halo/README.md#single-node-command) · [Parent LoRA](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-lora/tree/03ea7f82321f90e8842d47a9ad45165334eebe92) · [Model card](MODEL_CARD.md) · [Manifest](submission.yaml).

[Agent archive](https://huggingface.co/datasets/labos-halo/lab-os-agent-trajectories/tree/9f8df8ab186bb7932dcc85657eef9ef035a796c5): 67 session segments, 3,943 call/result pairs, 38 dialogue excerpts. [Two edit calls](https://labos-halo-lab-os.static.hf.space/team.html#agent-trail): paths and status, not attribution.

### New-seed evaluation

The team changed simulation seeds. Five suites reused initial text from selection; an independently chosen prompt-and-world comparison has not been scored. An earlier attempt skipped Manual2Driver and was discarded. [Aggregate JSON](https://github.com/aktanazat/halo/blob/2d0fcf39003d15f9ca58bacf1998bcd972a73df3/competition/results/NEW-SEED-EVAL.json) · [Method and overlap audit](https://github.com/aktanazat/halo/blob/2d0fcf39003d15f9ca58bacf1998bcd972a73df3/competition/EVIDENCE.md#new-seed-evaluation) · [Reproduce](https://labos-halo-lab-os.static.hf.space/reproduce.html#command).

## Third-party materials

[Gemma 4 26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) (Apache-2.0); [White Circle Halo](https://github.com/whitecircle/halo) at base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and training SDK `14a6ce3199ce22005bd683e8f60c67391637b4bc` (eval: Halo 1.3.0, vLLM 0.32.0). See [connector versions](../projects/lab_os_halo/connectors/requirements-connectors.txt) and the [manifest](submission.yaml) for protocol and prior-driver references. Simulators are not vendor implementations; protected manuals are not included.

## Who we are

Davis Rens co-founded SuperMatics to design superconducting materials and hardware in software. It was acquired in November 2026, nine months after it started. Davis and longtime friend Aktan Azat then built Lab OS for Halo to test decisions between commands. Now they're building [Verulam](https://verulam.aktan.us/), a control layer for lab instruments, starting with electron microscopes. The plan lets people choose: Witness, Suggest, Confirm or Operate. Off means off.

Team lead: @aktanazat

## Platforms used

Azure ML: final training and evaluation. Blob: custody. Hugging Face: models, data, site. Google Cloud: earlier training and storage. Mac: input checks. GitHub: code and evidence. Claude and Codex in omp: development. OpenAI and OpenRouter: earlier comparisons (30 cases per scored model). RunPod: pilots, no optimizer update. Lovable: prototype. Modal: verification. Baseten: teacher pilot. White Circle: policy checks.

No best-use partner track is claimed.
