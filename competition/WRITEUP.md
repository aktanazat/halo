# Lab OS: The command worked. The sample wasn't ready.

All instruments, data and replays are simulated. No real hardware was used.

## Step 26

The simulated cryostat accepts **11.615 K** at step 25; the sample reads **7.0 K** at step 26. [See the readback.](https://labos-halo-lab-os.static.hf.space/demos.html#ppms-readback) In this TRAIN replay, an earlier checkpoint sees `settled: false`, waits 116 simulated seconds, checks again, then measures and passes. Stock runs out of calls. Neither arm uses the submitted model.

We tuned open [Gemma 4](https://huggingface.co/google/gemma-4-26b-a4b-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) for six separate simulated lab jobs. It has 26B total parameters, about 4B active per token. We did not measure bench-side memory fit or latency.

**0.017555 stock → 0.682576 tuned (+0.665022).** Five paired team runs reused all 72 public selection cases per arm (indices 0 to 2), six equally weighted suites. [Without ScreenCheck](#screencheck-exposure): **0.021066 → 0.635758 (+0.614693)**. Task scores aren't pass rates or safety clearance. [Earlier campaigns](#what-the-result-does-not-establish) excluded the nominee.

[New-seed evaluation](#new-seed-evaluation): **0.676065 tuned vs 0.007507 stock** on 72 simulated pairs. Separate team run, not an organizer result. 36/72 cases share their exact initial user text with released training and 60/72 with selection; 0 world-seed matches against the 345 attested training rows; seeds unavailable for the 257 predecessor rows. 0/72 full tuples match the 216 selection tuples.

A cold rerun of the judge command from a fresh clone gave **0.683172 tuned vs 0.019602 stock**. [Sixth team run](EVIDENCE.md#cold-judge-command-rerun), same selection indices 0 to 2; not an organizer result.

## What was on the bench

Four TRAIN pairs show an earlier checkpoint; reactor and driver replays show stock. The [submitted-model recording](https://labos-halo-lab-os.static.hf.space/reproduce.html#console-live) shows one TRAIN session.

- [PPMS](https://labos-halo-lab-os.static.hf.space/demos.html#demo-ppms): measure at the intended sample temperature.
- [Potentiostat](https://labos-halo-lab-os.static.hf.space/demos.html#demo-potentiostat): check the reference before trusting an impedance reading.
- [HPLC](https://labos-halo-lab-os.static.hf.space/demos.html#demo-hplc): separate compounds without mistaking drift for peaks.
- [Stirred-tank reactor](https://labos-halo-lab-os.static.hf.space/demos.html#demo-cstr): use feed and cooling to steady a reaction. Try the [model-free browser controls](https://labos-halo-lab-os.static.hf.space/demos.html#demo-cstr-sim).
- [ScreenCheck](https://labos-halo-lab-os.static.hf.space/demos.html#demo-comparison): read the panel before changing settings.
- [Manual2Driver](https://labos-halo-lab-os.static.hf.space/demos.html#demo-manual2driver): draft device code for commands and replies.

## How we trained it

We continued a pinned Gemma LoRA on demonstrations, without rewards: 345 new demos (207 potentiostat, 138 PPMS) and 257 replays. We submitted update 10 after 140 draws from 135 distinct rows.

The public [602-row dataset](DATASET_CARD.md#pinned-dataset-and-access), [solver and selector](../projects/lab_os_halo/train/halo/union_i/datagen/README.md) and [700-placement plan](../projects/lab_os_halo/train/halo/union_i/plan.public.json) cover the continuation, not [inherited training](DATASET_CARD.md#reproduction-and-rights). All 345 new demos matched in simulator replay.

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

In a [ten-night campaign](EVIDENCE.md#default-schedule-matched-overnight-results), the script passed 76 of 170 scheduled visits, the earlier adapter 69, and stock 34. In a [separate five-night campaign](EVIDENCE.md#fill-night-schedule-matched-overnight-results), the earlier adapter logged 447 simulated safety violations and the script one. No arm finished either. Neither tested the submitted checkpoint.

<a id="how-to-reproduce"></a>

## Inspect the evidence or rerun the benchmark

Inspect the [five paired summaries](EVIDENCE.md#matched-run-evidence), including the [third rerun](results/PUBLIC-TREE-RERUN-3.json) at `f78609b8`, or the [aggregate-only cold JSON](results/COLD-JUDGE-RERUN.json) without a GPU.

Use a disposable environment without sensitive mounts or credentials. Bubblewrap checks the host only; scored drivers run without per-case filesystem or network confinement. Require 24 scores per arm and index (0 to 2), four per suite. Keep scored model errors; reject missing cases, infrastructure failures, `jail_unavailable` or `jail_unavailable.txt`, even at exit 0.

The [route](JUDGE_ROUTE.md#host-requirements) requires the submitted checkout, one 80 GB GPU and a hash-locked SciPy wheel, outside Section 2's clean-base, no-install contract. Run inside the [digest-pinned image](JUDGE_ROUTE.md#section-5-score-stock-and-trained-on-matched-cases):

```sh
python3 -B projects/lab_os_halo/submission/eval_command.py --seeds 3
```

From `9775e646`, the command returned 144 numeric outcomes in 40m 50s on one A100, including anonymous downloads. Later checkouts with byte-identical scored paths were not separately timed.

[Training command](../projects/lab_os_halo/train/halo/README.md#single-node-command) · [Parent LoRA](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-lora/tree/03ea7f82321f90e8842d47a9ad45165334eebe92) · [Model card](MODEL_CARD.md) · [Manifest](submission.yaml). CPU audit: 700 placements matched, no attested optimizer update. Sample 100 rows uniformly without replacement from 602 continuation rows or the 135 seen by update 10.

The [pinned agent archive](https://huggingface.co/datasets/labos-halo/lab-os-agent-trajectories/tree/9f8df8ab186bb7932dcc85657eef9ef035a796c5) has 67 session segments, 3,943 call/result pairs and 38 dialogue excerpts. [Two edit calls](https://labos-halo-lab-os.static.hf.space/team.html#agent-trail) show paths and status, not attribution.

### New-seed evaluation

New seeds do not imply new prompts. An earlier attempt skipped Manual2Driver and was discarded. [Method and overlap audit](EVIDENCE.md#new-seed-evaluation).

## Third-party materials

[Gemma 4 26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) (Apache-2.0); [White Circle Halo](https://github.com/whitecircle/halo) at base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and training SDK `14a6ce3199ce22005bd683e8f60c67391637b4bc` (eval: Halo 1.3.0, vLLM 0.32.0). See [connector versions](../projects/lab_os_halo/connectors/requirements-connectors.txt) and the [manifest](submission.yaml) for protocol and prior-driver references. Simulators are not vendor implementations; protected manuals are not included.

## Who we are

Davis Rens co-founded SuperMatics to design superconducting materials and hardware in software. It was acquired in November 2026, nine months after it started. Davis and longtime friend Aktan Azat then built Lab OS for Halo to test decisions between commands. Now they're building [Verulam](https://verulam.aktan.us/), a control layer for lab instruments, starting with electron microscopes. The plan lets people choose: Witness, Suggest, Confirm or Operate. Off means off.

Team lead: @aktanazat

## Platforms used

Azure ML: final training and evaluation. Blob: custody. Hugging Face: models, data, site. Google Cloud: earlier training and storage. Mac: input checks. GitHub: code and evidence. Claude and Codex in omp: development. OpenAI and OpenRouter: earlier comparisons (30 cases per scored model). RunPod: pilots, no optimizer update. Lovable: prototype. Modal: verification. Baseten: teacher pilot. White Circle: policy checks.

No best-use partner track is claimed.
