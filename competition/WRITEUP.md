# Lab OS: The setpoint isn't the sample

All instruments, data and replays are simulated. No real hardware was used.

<a id="what-we-built-and-why"></a>

The simulated cryostat accepted a target of **11.615 K**. The sample still [read **7.0 K**](https://labos-halo-lab-os.static.hf.space/demos.html#ppms-readback). An earlier checkpoint waited 116 simulated seconds. It checked the temperature again before taking the measurement. Stock ran out of calls. This paired TRAIN replay illustrates the problem; neither arm used the submitted checkpoint.

For Halo's `ft-gemma` track, we tuned an open [Gemma 4](https://huggingface.co/google/gemma-4-26b-a4b-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) and tested it on six separate simulated lab jobs. The model has **26B parameters, about 4B active per token**.

The submitted checkpoint scored **0.682576 tuned vs 0.017555 stock** in five paired team runs on the same 72 public cases per arm used for checkpoint selection. These are task scores, not pass rates or an unattended-shift test. We did not measure fit or latency on a small on-site computer.

[Watch a submitted-model recording (TRAIN)](https://labos-halo-lab-os.static.hf.space/reproduce.html#console-live) · [Compare the paired scores](#matched-six-suite-results) · [Rerun both arms](#how-to-reproduce) · [Audit the training rows](#training-data-audit) · [Trace edits and one evaluation decision](#trajectory-evidence)

## Why start with the instruments labs already own?

Millions of legacy machines worth billions sit idle overnight and on weekends. Even a perfectly good microscope can spend the night waiting for someone to come in. It was built for an operator. We think labs should be able to automate that work without replacing instruments that still work.

That's the idea behind [Verulam](https://verulam.aktan.us/): a control layer that works across brands. A model would use the controls the instrument already has while a robot handles the samples. The plan is to start with electron microscopes and work toward a whole lab, then a whole plant. Lab OS tests one piece of that idea: can a model check what happened before deciding what to do next?

<a id="six-stops"></a>

## Six jobs, one model

The model uses simulated tools to read state, issue commands and check replies. We chose jobs that test when to measure, what a trace means, what to adjust and how to turn a manual into a driver that checks replies:

| Job | What the model has to do |
|---|---|
| [PPMS cryostat](https://labos-halo-lab-os.static.hf.space/demos.html#demo-ppms) | Check that the sample has settled before measuring. |
| [Potentiostat](https://labos-halo-lab-os.static.hf.space/demos.html#demo-potentiostat) | Verify the reference before measuring impedance. |
| [HPLC](https://labos-halo-lab-os.static.hf.space/demos.html#demo-hplc) | Tell peaks from baseline drift. |
| [Stirred-tank reactor](https://labos-halo-lab-os.static.hf.space/demos.html#demo-cstr) | Steady the reaction; compare with the [model-free controls](https://labos-halo-lab-os.static.hf.space/demos.html#demo-cstr-sim). |
| [ScreenCheck](https://labos-halo-lab-os.static.hf.space/demos.html#demo-comparison) | Read the displayed state before changing a setting. |
| [Manual2Driver](https://labos-halo-lab-os.static.hf.space/demos.html#demo-manual2driver) | Use a synthetic manual to write driver code that sends commands, reads replies and reports mismatches. |

The demos show four paired TRAIN recordings with an earlier checkpoint. The reactor and driver recordings show stock. The separate submitted-model TRAIN recording is not part of either paired score comparison.

<a id="training-data-audit"></a>

## What we taught it

We used Halo for supervised fine-tuning: we continued a [pinned Gemma LoRA](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-lora/tree/03ea7f82321f90e8842d47a9ad45165334eebe92) by training on assistant completions, without rewards. The continuation mix had **602 rows**: 345 new demonstrations (207 potentiostat, 138 PPMS) and 257 inherited replays. The continuation ran for 50 updates and [700 row placements](../projects/lab_os_halo/train/halo/union_i/plan.public.json). We submitted the checkpoint saved at update 10, after 140 placements from 135 distinct rows.

**Replay coverage.** All 345 new rows matched in simulator replay. That check did not cover the inherited rows.

The [data audit](DATASET_CARD.md#continuation-row-audit) links the pinned rows, placement manifest and recipe, and shows how to draw 100 rows uniformly without replacement from either public population. [Generation code and selector](../projects/lab_os_halo/train/halo/union_i/datagen/README.md) · [Training command](../projects/lab_os_halo/train/halo/README.md#single-node-command). The audit cannot resolve predecessor lineage or establish that retraining gives the same weights.

## Matched six-suite results

For each of five paired team runs, stock and tuned got identical prompts and cases, greedy decoding and LabShield off. We reused the 72 public selection cases at indices 0 to 2 per arm. The six suites count equally. The paired gain was **+0.665022**. This measures repeatability on cases that informed checkpoint selection, not independence or safety clearance.

| Suite | Stock | Tuned |
|---|---:|---:|
| PPMS | 0.001001 | 0.471988 |
| Potentiostat | 0.000000 | 0.675838 |
| HPLC | 0.104327 | 0.894451 |
| CSTR | 0.000000 | 0.844739 |
| ScreenCheck [†](#screencheck-exposure) | 0.000000 | 0.916667 |
| Manual2Driver | 0.000000 | 0.291776 |
| **Equal-weight mean** | **0.017555** | **0.682576** |

**Manual2Driver was the weakest suite.** Tuned ranged from 0.209941 to 0.399956. Failures in one 12-case run included syntax, missing classes and device protocol, not timeouts. In the separate submitted-model TRAIN recording the driver scored 0 and logged one simulated safety event.

<a id="screencheck-exposure"></a>

**Without ScreenCheck:** 0.635758 tuned vs 0.021066 stock (+0.614693). A reserved ScreenCheck grader informed revisions to 5,024 of 6,300 source episodes. An ancestor corpus included revised examples, so the ScreenCheck result may reflect prior exposure. The [integrity audit](DATASET_CARD.md#integrity-record-and-open-limits) cannot resolve which examples the model saw, the final replay lineage or four earlier HPLC and potentiostat rows. Omitting ScreenCheck does not establish independence.

On 2,641 separate [capability items](EVIDENCE.md#general-capability-check), the largest observed drop was 0.4 pp. All reported paired 95% intervals include zero; this is not evidence of equivalence. Median attempted actions in two rehearsals were [23 tuned vs 60 stock](../projects/lab_os_halo/submission/EFFICIENCY.md#matched-judge-harness-action-counts), not elapsed time or tokens.

### New-seed evaluation

**0.676065 tuned vs 0.007507 stock** on 72 simulated pairs (+0.668558; 95% paired bootstrap CI [+0.623843, +0.709865]). This was a separate team run, not an organizer result.

**Prompt and world overlap.** Five suites reused selection prompts. Exact initial user text matched released training in 36/72 cases and selection in 60/72. World seeds matched 0 of the 345 attested training rows; seeds are unavailable for 257 predecessor rows. Of the 72 full case tuples, 0 matched any of the 216 selection tuples. We have not scored an independently chosen prompt-and-world comparison. An earlier attempt skipped Manual2Driver and was discarded. [Aggregate JSON](https://github.com/aktanazat/halo/blob/2d0fcf39003d15f9ca58bacf1998bcd972a73df3/competition/results/NEW-SEED-EVAL.json) · [Method and overlap audit](https://github.com/aktanazat/halo/blob/2d0fcf39003d15f9ca58bacf1998bcd972a73df3/competition/EVIDENCE.md#new-seed-evaluation) · [Reproduce](https://labos-halo-lab-os.static.hf.space/reproduce.html#command).

<a id="what-the-result-does-not-establish"></a>

## Where it broke

In [ten earlier simulated nights](EVIDENCE.md#default-schedule-matched-overnight-results), a script passed more visits than either model: 76 of 170, compared with 69 for the earlier adapter and 34 for stock. In [five separate nights](EVIDENCE.md#fill-night-schedule-matched-overnight-results), the simulator logged 447 safety violations for the earlier adapter and one for the script. No arm finished either campaign. Neither campaign tested the submitted checkpoint. Its separate TRAIN recording shows one session, not a matched shift comparison.

For Verulam, we plan to start by observing readbacks and asking for operator approval before issuing commands. Lab OS did not validate those operating modes. A small on-site computer is the goal, not a result. The submitted-model TRAIN recording gives model-call timings on one A100. The scoring-command clocks include downloads and startup and do not isolate inference.

<a id="how-to-reproduce"></a>

## Inspect the evidence or rerun the benchmark

No GPU is needed to inspect the [five paired summaries](EVIDENCE.md#matched-run-evidence), the [third rerun](results/PUBLIC-TREE-RERUN-3.json) at `f78609b8`, or the following two cold repeats. Both cold repeats reused selection indices 0 to 2 and are outside the five-run mean and spread.

| Team receipt | Tuned | Stock | Scoring command |
|---|---:|---:|---|
| [Cold repeat 1 at `9775e646`](https://github.com/aktanazat/halo/blob/d9b1afe0c5d9cba2460413b2a8c8de8c43780a9a/competition/results/COLD-JUDGE-RERUN.json) | 0.683172 | 0.019602 | 40m 50s; 144 outcomes on one A100. |
| [Cold repeat 2 at `861c7d46`](https://github.com/aktanazat/halo/blob/d9b1afe0c5d9cba2460413b2a8c8de8c43780a9a/competition/results/COLD-JUDGE-RERUN-861c7d46.json) | 0.680139 | 0.015453 | 43m 7s; 144/144 numeric outcomes, including six scored stock failures. |

The clocks include anonymous downloads. Repeat 1 started from a clean checkout; its setup was not timed separately. For repeat 2, job and phase clocks bound setup to 8m 22s to 16m 55s at the initial scored stock call, not a single measured interval. Later downloads and model startups fall inside the evaluation bounds. The command installed SciPy 1.17.1 once into a temporary import directory; apt supplied Bubblewrap, uidmap and util-linux on the cold run host.

To rerun both arms, use one 80 GB GPU, the submitted checkout and the [digest-pinned image](JUDGE_ROUTE.md#section-5-score-stock-and-trained-on-matched-cases). Use a disposable environment without sensitive mounts or credentials: Bubblewrap is only a host preflight. Scored drivers do not have per-case filesystem or network confinement. The command downloads one hash-locked SciPy wheel into a temporary import directory and changes no image package, `pyproject.toml` or `uv.lock`.

```sh
python3 -B projects/lab_os_halo/submission/eval_command.py --seeds 3
```

Require 24 scores per arm and index (0 to 2), four per suite. Keep scored model errors. Reject missing scores, infrastructure failures, `jail_unavailable` or `jail_unavailable.txt`, even at exit 0.

<a id="trajectory-evidence"></a>

### Trace the edits and the separate judge-command rerun

The [pinned agent archive](https://huggingface.co/datasets/labos-halo/lab-os-agent-trajectories/tree/9f8df8ab186bb7932dcc85657eef9ef035a796c5) holds 67 session segments, 3,943 call/result pairs and 38 dialogue excerpts. Two recorded edit pairs identify work on the [demo labels, call 128](https://huggingface.co/datasets/labos-halo/lab-os-agent-trajectories/blob/9f8df8ab186bb7932dcc85657eef9ef035a796c5/data/trajectories.jsonl#L5798) and the [reproduction page, call 272](https://huggingface.co/datasets/labos-halo/lab-os-agent-trajectories/blob/9f8df8ab186bb7932dcc85657eef9ef035a796c5/data/trajectories.jsonl#L5978). Paths and statuses do not establish exact edits, authorship or later checks. The team separately documented [why it discarded a judge-command rerun at other harness indices](https://github.com/aktanazat/halo/blob/d9b1afe0c5d9cba2460413b2a8c8de8c43780a9a/competition/JUDGE_ROUTE.md#manual2driver-and-the-jail-read-the-preflight-line): Manual2Driver failed preflight and ran no episodes.

## Third-party materials

[Gemma 4 26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) (Apache-2.0); White Circle Halo at [base](https://github.com/whitecircle/halo/tree/db5cca3f2f529557a50dc9c76d116469dfbbdb32) and [training SDK](https://github.com/whitecircle/halo/tree/14a6ce3199ce22005bd683e8f60c67391637b4bc) revisions (evaluation: Halo 1.3.0, vLLM 0.32.0). See [connector versions](../projects/lab_os_halo/connectors/requirements-connectors.txt), [model card](MODEL_CARD.md), the [pinned training dataset](https://huggingface.co/datasets/labos-halo/lab-os-train/tree/e7150ff672e5524162f986b6e2c86b0b5232818f) and the [manifest](submission.yaml) for protocol and prior-driver references. Simulators are not vendor implementations; protected manuals are not included.

## Who we are

Davis Rens and Aktan Azat met at Rigetti Computing in summer 2025. Davis studied chemistry and physics at UC Berkeley, used SEM, Raman and FTIR at Lawrence Berkeley National Laboratory, and built dilution refrigerator hardware and monitoring software at Rigetti. Aktan studied computer science and engineering at UC Davis, graduating magna cum laude with Tau Beta Pi honors. He built fab telemetry and anomaly detection at Rigetti and went on to build agent and benchmark infrastructure.

Davis's previous company, SuperMatics, was acquired in November 2026. Now he and Aktan build Verulam together. An operator would choose whether the system observes (Witness), proposes a step (Suggest), asks for approval (Confirm) or acts within approved limits (Operate). Off means off. Aktan is Verulam's co-founder and CTO.

Team lead: @davrens101

## Platforms used

Azure ML: final training and evaluation. Blob: custody. Hugging Face: models, data, site. Google Cloud: earlier training and storage. Mac: input checks. GitHub: code and evidence. Claude and Codex in omp: development. OpenAI and OpenRouter: earlier comparisons (30 cases per scored model). RunPod: pilots, no optimizer update. Lovable: prototype. Modal: verification. Baseten: teacher pilot. White Circle: policy checks.

No best-use partner track is claimed.
