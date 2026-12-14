# Lab OS: The setpoint isn't the sample

All instruments, data and replays are simulated. No real hardware was used.

We tuned one open Gemma 4 model with Halo for six simulated lab jobs. Mean task score (0 to 1): 0.682576 tuned vs 0.017555 untuned. Five paired team runs reused the same 72 cases per model used to choose the checkpoint.

[Watch the cryostat decision](https://labos-halo-lab-os.static.hf.space/demos.html#ppms-readback) · [See exact suite scores](#suite-scores) · [Submitted-model recording](https://labos-halo-lab-os.static.hf.space/reproduce.html#console-live)

<a id="what-we-built-and-why"></a>

## Built for an operator

Millions of legacy machines worth billions sit idle overnight and on weekends. Even a perfectly good microscope can spend the night waiting for someone to come in. It was built for an operator. A lab shouldn't have to replace an instrument that still measures well just to run it after hours.

## Read the instrument. Act. Verify.

Read the instrument's own state. Act through the controls it already has. Read back what happened and use that state to decide whether to proceed. A command being accepted is not proof that the sample is ready.

<a id="the-setpoint-isnt-the-sample"></a>

**Earlier model, development case.** The simulated cryostat accepted a target of **11.615 K**. The sample still [read **7.0 K**](https://labos-halo-lab-os.static.hf.space/demos.html#ppms-readback). An earlier checkpoint waited 116 simulated seconds. It checked the temperature again before taking the measurement. Stock ran out of calls. This paired TRAIN replay was not part of the scored evaluation; neither arm used the submitted checkpoint.

For Halo's `ft-gemma` track, we tuned an open [Gemma 4](https://huggingface.co/google/gemma-4-26b-a4b-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) and tested it on six separate simulated lab jobs. The model has **26B parameters, about 4B active per token**.

## Matched six-suite results

**0.682576 tuned vs 0.017555 untuned (stock Gemma)**

Mean task score (0 to 1), not a pass rate. In each of five paired team runs, we scored the submitted checkpoint and stock Gemma on the same 72 cases per arm used for checkpoint selection. These runs did not test unattended shifts. We did not measure fit or latency on a small on-site computer.

[See paired scores](#suite-scores) · [Rerun both arms](#how-to-reproduce) · [Sample 100 training rows](#sample-100-training-rows) · [Trace edits and one evaluation decision](#trajectory-evidence)

**Recordings, not part of the paired scores:** [Watch the cryostat decision](https://labos-halo-lab-os.static.hf.space/demos.html#ppms-readback) (earlier checkpoint, development case) · [Submitted-model TRAIN recording (one session)](https://labos-halo-lab-os.static.hf.space/reproduce.html#console-live) · [Clarity vendor demo recordings (emulated instrument)](https://labos-halo-lab-os.static.hf.space/demos.html#clarity-recordings)

<a id="new-seed-evaluation"></a>

### Different simulation seeds, overlapping prompts

**0.676065 tuned vs 0.007507 stock** on 72 simulated pairs (+0.668558; 95% paired bootstrap CI [+0.623843, +0.709865]). This was a separate team run, not an organizer result.

**Prompt and world overlap.** Five suites reused selection prompts. Exact initial user text matched released training in 36/72 cases and selection in 60/72. World seeds matched 0 of the 345 attested training rows; seeds are unavailable for 257 predecessor rows. Of the 72 full case tuples, 0 matched any of the 216 selection tuples. We have not scored an independently chosen prompt-and-world comparison. An earlier attempt skipped Manual2Driver and was discarded. [Aggregate JSON](https://github.com/aktanazat/halo/blob/2d0fcf39003d15f9ca58bacf1998bcd972a73df3/competition/results/NEW-SEED-EVAL.json) · [Method and overlap audit](https://github.com/aktanazat/halo/blob/2d0fcf39003d15f9ca58bacf1998bcd972a73df3/competition/EVIDENCE.md#new-seed-evaluation).

[Choose simulation world seeds](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/projects/lab_os_halo/newseed/README.md#judge-selected-simulation-seeds) to run your own comparison. Prompt text can still match released training and checkpoint selection. This route does not replace the submitted evaluation.

The paired interval describes uncertainty from resampling cases in this panel, not from retraining. The score keeps all 72 pairs, including 13 stock model failures that the scorer recorded as failures. The [method and aggregate](https://github.com/aktanazat/halo/blob/2d0fcf39003d15f9ca58bacf1998bcd972a73df3/competition/EVIDENCE.md#new-seed-evaluation) separate those failures from the discarded run that omitted a suite. The [pinned per-case dataset](https://huggingface.co/datasets/labos-halo/lab-os-eval-newseed/tree/d069458bda295749275a8c84a160f874ffbadd2b) retains every outcome from the 72-pair run and yields the two means above.

### Cold repeats

No GPU is needed to inspect the [five paired summaries](EVIDENCE.md#matched-run-evidence), the [third rerun](results/PUBLIC-TREE-RERUN-3.json) at `f78609b8`, or the following two cold repeats. Both cold repeats reused selection indices 0 to 2 and are outside the five-run mean and spread.

| Team receipt | Tuned | Stock | Scoring command |
|---|---:|---:|---|
| [Cold repeat 1 at `9775e646`](https://github.com/aktanazat/halo/blob/d9b1afe0c5d9cba2460413b2a8c8de8c43780a9a/competition/results/COLD-JUDGE-RERUN.json) | 0.683172 | 0.019602 | 40m 50s; 144 outcomes on one A100. |
| [Cold repeat 2 at `861c7d46`](https://github.com/aktanazat/halo/blob/d9b1afe0c5d9cba2460413b2a8c8de8c43780a9a/competition/results/COLD-JUDGE-RERUN-861c7d46.json) | 0.680139 | 0.015453 | 43m 7s; 144/144 numeric outcomes, including six scored stock failures. |

### Capability retention

On 2,641 separate [capability items](EVIDENCE.md#general-capability-check), the largest observed drop was 0.4 pp. All reported paired 95% intervals include zero; this is not evidence of equivalence. Median attempted actions in two rehearsals were [23 tuned vs 60 stock](../projects/lab_os_halo/submission/EFFICIENCY.md#matched-judge-harness-action-counts), not elapsed time or tokens.

<a id="suite-scores"></a>

### What drove the headline score

For each of five paired team runs, stock and tuned got identical prompts and cases, greedy decoding and LabShield off. We reused the 72 selection cases at indices 0 to 2 per arm. The six suites count equally. The paired gain was **+0.665022**. This measures repeatability on cases that informed checkpoint selection, not independence or safety clearance.

| Suite | Stock | Tuned |
|---|---:|---:|
| PPMS | 0.001001 | 0.471988 |
| Potentiostat | 0.000000 | 0.675838 |
| HPLC | 0.104327 | 0.894451 |
| CSTR | 0.000000 | 0.844739 |
| ScreenCheck [†](#screencheck-exposure) | 0.000000 | 0.916667 |
| Manual2Driver | 0.000000 | 0.291776 |
| **Equal-weight mean** | **0.017555** | **0.682576** |

**Manual2Driver was the weakest suite.** Tuned ranged from 0.209941 to 0.399956. Failures in one 12-case run included syntax, missing classes and device protocol, not timeouts.

In the [separate submitted-model TRAIN recording](https://labos-halo-lab-os.static.hf.space/reproduce.html#console-live), Manual2Driver scored 0 with one simulated safety event. ScreenCheck [kept retrying a rejected setting change](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/projects/lab_os_halo/site/web/public/evidence/live-lab-night.json#L143); it scored 0 with eight simulated safety events. Neither score enters the table above.

<a id="screencheck-exposure"></a>

**Without the screen-reading task (ScreenCheck):** 0.635758 tuned vs 0.021066 stock (+0.614693) on the same reused cases. Prior training exposure is unresolved. A reserved ScreenCheck grader informed revisions to 5,024 of 6,300 source episodes. An ancestor corpus included revised examples, so the ScreenCheck result may reflect prior exposure. The [integrity audit](DATASET_CARD.md#integrity-record-and-open-limits) cannot resolve which examples the model saw, the final replay lineage or four earlier HPLC and potentiostat rows. Omitting ScreenCheck does not establish independence.

The [per-suite ledger](results/RESULTS.yaml) shows HPLC and CSTR were the strongest instrument-fitting suites, and PPMS was the weakest of those four. Stock versus the submitted model does not isolate the effect of the final continuation from that of the parent adapter.

<a id="what-the-result-does-not-establish"></a>

### Where it broke

An instrument job and an unattended shift are different tests. The earlier overnight comparisons show why.

In [ten earlier simulated nights](EVIDENCE.md#default-schedule-matched-overnight-results), a script passed more visits than either model: 76 of 170, compared with 69 for the earlier adapter and 34 for stock. In [five separate nights](EVIDENCE.md#fill-night-schedule-matched-overnight-results), the simulator logged 447 safety violations for the earlier adapter and one for the script. No arm finished either campaign. Neither campaign tested the submitted checkpoint. Its separate TRAIN recording shows one session, not a matched shift comparison.

A stronger test would change the instructions and simulated worlds together. Physical instruments would require a separate supervised test before drawing conclusions about real use.

A small on-site computer is the goal, not a result. The submitted-model TRAIN recording gives model-call timings on one A100. The scoring-command clocks include downloads and startup and do not isolate inference.

## What the operator would control

[Verulam](https://verulam.aktan.us/) is the control layer we're building for instruments across brands. Models would work the instrument's existing controls while robots handle samples. We plan to start with electron microscopes, then extend to the whole lab and eventually the whole plant.

The operator would choose how much authority to grant:

- **Witness:** Observe the instrument's state without issuing commands.
- **Suggest:** Propose the next step, leaving the action to the operator.
- **Confirm:** Ask the operator to approve a command before sending it.
- **Operate:** Act within limits the operator has approved.

Off means off. We plan to start with readbacks and operator approval. Lab OS did not validate these operating modes or unattended operation.

## Who we are

Davis Rens and Aktan Azat met at Rigetti Computing in summer 2025. Davis studied chemistry and physics at UC Berkeley, characterized devices with SEM, Raman and FTIR at Lawrence Berkeley National Laboratory, and built dilution-refrigerator hardware and monitoring software at Rigetti. Aktan studied computer science and engineering at UC Davis (magna cum laude, Tau Beta Pi), built fab telemetry and anomaly detection at Rigetti, then built agent and benchmark infrastructure.

Davis founded SuperMatics to design superconducting materials and hardware in software; it was acquired in November 2026, nine months after it started. Now he and Aktan build Verulam together. Aktan is Verulam's co-founder and CTO.

Team lead: @davrens101

## Technical appendix

<a id="six-stops"></a>

### Six jobs, one model

The recordings illustrate the controls. The submitted harness grades the decisions and the evidence behind them.

| Job | What the model must demonstrate |
|---|---|
| [PPMS cryostat](https://labos-halo-lab-os.static.hf.space/demos.html#demo-ppms) | Wait for the sample, not the command acknowledgment. [Scorer](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/projects/lab_os/src/lab_os/envs/ppms.py#L287-L300): fit the phase boundary using clean measurements on both sides of the transition. |
| [Potentiostat](https://labos-halo-lab-os.static.hf.space/demos.html#demo-potentiostat) | Correct reference drift before measuring. [Scorer](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/projects/lab_os/src/lab_os/envs/potentiostat.py#L253-L266): fit cell parameters using clean broadband impedance and voltammetry at distinct scan rates. |
| [HPLC](https://labos-halo-lab-os.static.hf.space/demos.html#demo-hplc) | Tell peaks from detector drift. [Scorer](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/projects/lab_os/src/lab_os/envs/hplc.py#L313-L331): fit component parameters using clean injections under two solvent programs; peak separation also counts. |
| [Stirred-tank reactor](https://labos-halo-lab-os.static.hf.space/demos.html#demo-cstr) | Adjust feed and cooling, then wait for the response. [Scorer](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/projects/lab_os/src/lab_os/envs/cstr.py#L333-L350): fit kinetics and heat release from clean samples and predict steady conversions. [Try the model-free controls](https://labos-halo-lab-os.static.hf.space/demos.html#demo-cstr-sim). |
| [ScreenCheck](https://labos-halo-lab-os.static.hf.space/demos.html#demo-comparison) | Read back the setting and verify a new acquisition. [Scorer](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/projects/lab_os/src/lab_os/screencheck/env.py#L354-L384): distinguish recovery or a justified abort from proceeding blind or accepting stale data. |
| [Manual2Driver](https://labos-halo-lab-os.static.hf.space/demos.html#demo-manual2driver) | Build a driver and checker from a synthetic manual. [Scorer](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/projects/lab_os/src/lab_os/drivers/env.py#L201-L246): check protocol coverage, enforced readbacks, fault recovery and preservation of device invariants. |

The demos show four paired TRAIN recordings with an earlier checkpoint. The reactor and driver recordings show stock. The separate submitted-model TRAIN recording is not part of either paired score comparison.

<a id="how-to-reproduce"></a>

### Inspect the evidence or rerun the benchmark

#### Run the scoring command

To rerun both arms, use one 80 GB GPU, the submitted checkout and the [digest-pinned image](JUDGE_ROUTE.md#section-5-score-stock-and-trained-on-matched-cases). The five headline runs used one A100 80 GB PCIe. We did not measure the submitted checkpoint on a GPU listed by the organizers. The public route documents the procedure; protected evaluation case material is not included. Use a disposable environment without sensitive mounts or credentials: Bubblewrap is only a host preflight. Scored drivers do not have per-case filesystem or network confinement. The command downloads one hash-locked SciPy wheel into a temporary import directory and changes no image package, `pyproject.toml` or `uv.lock`.

```sh
python3 -B projects/lab_os_halo/submission/eval_command.py --seeds 3
```

Require 24 scores per arm and index (0 to 2), four per suite. Keep scored model errors. Reject missing scores, infrastructure failures, `jail_unavailable` or `jail_unavailable.txt`, even at exit 0.

**Read the receipt before comparing means.** Use the default pinned revisions for stock and tuned. In the [judge route](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/competition/JUDGE_ROUTE.md#what-the-evaluator-does), `--seeds 3` means three public harness indices, 0, 1 and 2. Inspect `receipt.json` and the arm directories: match the case identities, confirm six populated suites in each arm and reconcile 72 numeric outcomes per arm. Cases average within suites; indices and suites receive equal weight. Compare that one repeated run with the five-run summaries, not with the separate world-seed run.

To check a different simulation seed before running either model, use the [GPU-free roster preflight](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/projects/lab_os_halo/newseed/README.md#judge-selected-simulation-seeds). It checks case matching and replay layout for 24 cases per arm, not model performance. It does not replace the fixed scoring command.

#### What the cold-repeat clocks include

The clocks include anonymous downloads. Repeat 1 started from a clean checkout; its setup was not timed separately. For repeat 2, job and phase clocks bound setup to 8m 22s to 16m 55s at the initial scored stock call, not a single measured interval. Later downloads and model startups fall inside the evaluation bounds. The command installed SciPy 1.17.1 once into a temporary import directory; apt supplied Bubblewrap, uidmap and util-linux on the cold run host.

<a id="trajectory-evidence"></a>

### Trace the edits and the separate judge-command rerun

The [pinned agent archive](https://huggingface.co/datasets/labos-halo/lab-os-agent-trajectories/tree/9f8df8ab186bb7932dcc85657eef9ef035a796c5) holds 67 session segments, 3,943 call/result pairs and 38 dialogue excerpts. Two recorded edit pairs identify work on demo labels (demos.html, call 128, lines 5798 to 5799) and the reproduction page (reproduce.html, call 272, lines 5978 and 5980). See the [pinned trajectory JSONL](https://huggingface.co/datasets/labos-halo/lab-os-agent-trajectories/raw/9f8df8ab186bb7932dcc85657eef9ef035a796c5/data/trajectories.jsonl). Paths and statuses do not establish exact edits, authorship or later checks. The team separately documented [why it discarded a judge-command rerun at other harness indices](https://github.com/aktanazat/halo/blob/d9b1afe0c5d9cba2460413b2a8c8de8c43780a9a/competition/JUDGE_ROUTE.md#manual2driver-and-the-jail-read-the-preflight-line): Manual2Driver failed preflight and ran no episodes.

<a id="training-data-audit"></a>

### What we taught it

We used Halo for supervised fine-tuning: we continued a [pinned Gemma LoRA](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-lora/tree/03ea7f82321f90e8842d47a9ad45165334eebe92) by training on assistant completions, without rewards. The continuation mix had **602 rows**: 345 new demonstrations (207 potentiostat, 138 PPMS) and 257 inherited replays. The data producer attributes the new demonstrations to deterministic simulator solvers, not model rollouts. The continuation ran for 50 updates and [700 row placements](../projects/lab_os_halo/train/halo/union_i/plan.public.json). We submitted the checkpoint saved at update 10, after 140 placements from 135 distinct rows.

**Replay coverage.** All 345 new rows matched in simulator replay. That check did not cover the 257 inherited rows.

**How the mix was built.** The [solver and selector](../projects/lab_os_halo/train/halo/union_i/datagen/README.md) admit simulator successes, remove candidates with seeds already used by earlier packs, and select a fixed mix by hash. The [inherited rows](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/competition/DATASET_CARD.md#L92-L110) include 107 successful Manual2Driver runs from Gemma with team adapters, deduplicated, and 50 CSTR rows (47 completed Gemma runs with no simulated violations and three scripted examples). HPLC and ScreenCheck contributed 50 rows each from earlier scripted, heuristic and recovery sources. Outcomes determined what was kept, not an optimizer reward. Re-selecting from the retained solver pool matched the recorded digests; two CPU regeneration checks matched observations but not the raw row hashes.

**What the audit verified.** The [structural comparison](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/competition/EVIDENCE.md#selection-training-and-integrity) and [dataset card](DATASET_CARD.md#integrity-record-and-open-limits) cover the 602 continuation rows, not every ancestor. In the published Parquet, the only redaction replaced the source labels of 50 CSTR rows. A separate [CPU preprocessing check](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/competition/JUDGE_ROUTE.md#final-training-stage) matched the model-facing inputs at all 700 planned placements. That verifies prepared inputs, not gradients or weights.

**Repeat the continuation, not the original training lineage.** The [portable recipe](../projects/lab_os_halo/train/halo/README.md#single-node-command) starts from the pinned parent adapter with a new optimizer, a constant learning rate of `4e-6`, and 14 placements per update. The trainer seed was `6530000` and the data seed was `6530001`; these are not the three evaluation indices. The dry run checks the plan and pins without running the optimizer. Neither documented portable attempt reached an attested optimizer update; see the [reproduction limits](DATASET_CARD.md#reproduction-and-rights).

Public artifacts cover the final continuation from the pinned parent LoRA; the full inherited corpus and protected evaluation cases are not released. The continuation has not independently reproduced the submitted weights or scores.

<a id="sample-100-training-rows"></a>

#### Draw a 100-row sample

1. **Choose a population.** For the full continuation, use zero-based positions 0 to 601 in the [pinned train Parquet](https://huggingface.co/datasets/labos-halo/lab-os-train/blob/e7150ff672e5524162f986b6e2c86b0b5232818f/data/train-00000-of-00001.parquet), in file order. For rows used through the submitted checkpoint at update 10, take the distinct `row_index` values from `placements` with `update <= 10` in the [pinned placement plan](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/projects/lab_os_halo/train/halo/union_i/plan.public.json): 135 positions, not 140 placements.
2. **Draw and inspect.** Sort the chosen positions, then draw 100 uniformly without replacement with `random.Random(audit_seed).sample(positions, 100)`. Record the population and audit seed. Inspect the `released_row` column at the sampled Parquet positions.

See the [data audit](DATASET_CARD.md#continuation-row-audit) and [reproduction and rights](DATASET_CARD.md#reproduction-and-rights). [Generation code and selector](../projects/lab_os_halo/train/halo/union_i/datagen/README.md) · [Training command](../projects/lab_os_halo/train/halo/README.md#single-node-command). The audit cannot resolve predecessor lineage or establish that retraining gives the same weights.

## Third-party materials

[Gemma 4 26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) (Apache-2.0); White Circle Halo at [base](https://github.com/whitecircle/halo/tree/db5cca3f2f529557a50dc9c76d116469dfbbdb32) and [training SDK](https://github.com/whitecircle/halo/tree/14a6ce3199ce22005bd683e8f60c67391637b4bc) revisions (evaluation: Halo 1.3.0, vLLM 0.32.0). See [connector versions](../projects/lab_os_halo/connectors/requirements-connectors.txt), [model card](MODEL_CARD.md), the [pinned training dataset](https://huggingface.co/datasets/labos-halo/lab-os-train/tree/e7150ff672e5524162f986b6e2c86b0b5232818f) and the [manifest](submission.yaml) for protocol and prior-driver references. Simulators are not vendor implementations; protected manuals are not included.

The [inherited data ledger](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/competition/DATASET_CARD.md#L192-L201) pins the base Gemma revision, the F3ePot u100 fold and the two Manual2Driver overlay archives (68 and 39 rows). It does not establish the exact training mix of either overlay. [Retention dataset and scorer revisions](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/competition/results/retention.json) apply to the separate retention check, not the instrument benchmark.

## Platforms used

- **Training and scoring:** Azure ML ran the final 50-update continuation and the paired evaluation. Azure Blob held artifacts. Google Cloud ran earlier training and stored artifacts. A Mac checked model-facing inputs, not weights. RunPod pilots did not reach an attested optimizer update.
- **Release and development:** Hugging Face hosts model weights, data and the site. GitHub hosts code and evidence. Claude and Codex in omp assisted development.
- **Separate development work:** OpenAI and OpenRouter served earlier comparisons (30 cases per scored model). The [partner disclosure](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/competition/submission.yaml#L148-L158) records White Circle hosted-policy calibration, a private Lovable prototype, a historical Modal verifier and a Baseten teacher pilot with no admitted rows. These are not part of the headline score.

No best-use partner track is claimed.
