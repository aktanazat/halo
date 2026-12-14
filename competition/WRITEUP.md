# Lab OS: The setpoint isn't the sample

All instruments, data and replays are simulated. No real hardware was used.

We tuned one open Gemma 4 model with Halo for six simulated lab jobs. Mean task score (0 to 1): 0.682576 tuned vs 0.017555 untuned. Five paired team runs reused the same 72 cases per model used to choose the checkpoint.

[Cryostat replay (earlier checkpoint)](https://labos-halo-lab-os.static.hf.space/demos.html#ppms-readback) · [Scored results by suite](#suite-scores) · [Submitted-model recording (TRAIN, not scored)](https://labos-halo-lab-os.static.hf.space/reproduce.html#console-live)

<a id="what-we-built-and-why"></a>

<a id="built-for-an-operator"></a>

## Why the console still needs an operator

Millions of legacy machines worth billions sit idle overnight and on weekends. A microscope can still take good measurements years after its console was designed. If someone has to check the readback and start the next step, it may sit idle when they leave. We wanted to see what a model could do with the controls already there.

<a id="read-the-instrument-act-verify"></a>

## The instrument decides when to continue

<a id="the-setpoint-isnt-the-sample"></a>

The simulated PPMS controller accepted a target of **11.615 K**. At call 26, the sample [read **7.0 K**](https://labos-halo-lab-os.static.hf.space/demos.html#ppms-readback) and the reply said `settled: false`. The earlier tuned checkpoint waited 116 simulated seconds. Its next `read_telemetry` returned **11.523 K** and `settled: true`; only then did it measure transport. Stock ran out of calls. Neither arm in this TRAIN replay used the submitted checkpoint, and the replay was not scored.

In this replay, the useful decision is when **not** to measure. [Try the 10 K readback drill](https://labos-halo-lab-os.static.hf.space/demos.html#drill-heading) with no model running. In the [earlier overnight comparison](https://github.com/aktanazat/halo/blob/8e1636d6981713673f6b268b9b393bc8c8d72050/competition/EVIDENCE.md#default-schedule-matched-overnight-results), the script passed more visits than the earlier adapter. That campaign did not test the submitted checkpoint.

For Halo's `ft-gemma` track, we used supervised fine-tuning to continue a [Gemma 4 26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) adapter. The model activates about 4B of its 26B parameters per token. We trained on assistant tool calls and replies from simulator demonstrations and earlier runs, without a reward objective.

Four suites test whether the model's instrument actions produce usable measurements. ScreenCheck asks it to verify a setting and a new acquisition through a screen. In Manual2Driver, it has to write a driver from a synthetic manual and make the driver enforce those checks.

## Matched six-suite results

**0.682576 tuned vs 0.017555 untuned (stock Gemma)**

The score averages task outcomes on a scale of 0 to 1. In five paired team runs, both models got the same 72 cases per arm that we used to choose the checkpoint. Prior [ScreenCheck exposure](#screencheck-exposure) remains unresolved. Without ScreenCheck, the means were **0.635758 tuned vs 0.021066 stock**, still on selection cases. We did not test unattended shifts or measure memory fit and latency on a small on-site computer.

See the [24-pair reworded team check](#reworded-prompts-and-different-simulation-worlds) for a separate comparison that changed the prompts and simulated worlds.

**Scores and sources**

- [See paired scores](#suite-scores)
- [Rerun both arms](#how-to-reproduce)
- [Sample 100 training rows](#sample-100-training-rows)
- [Trace edits and one evaluation decision](#trajectory-evidence)

**Recordings outside the paired scores**

- The [cryostat replay](https://labos-halo-lab-os.static.hf.space/demos.html#ppms-readback) uses an earlier checkpoint on a development case.
- The [submitted-model TRAIN recording](https://labos-halo-lab-os.static.hf.space/reproduce.html#console-live) shows one session.
- In the [Clarity recordings](https://labos-halo-lab-os.static.hf.space/demos.html#clarity-recordings), DataApex Clarity ran in demo mode with an emulated Agilent 1100. The safety layer blocked stock's injection request at 0.84 mL/min. Both panels later show injections at 1.00 mL/min. In the single-run clip, look for the injection at 1:22 and the chromatogram at 1:50.

### Reworded prompts and different simulation worlds

In a separate check at outer seed `7859`, we reworded the opening task and changed the simulator seeds, then scored both models on the same 24 cases (four per suite). Across suites, 0 of 24 opening user messages matched the exact text in 602 released training continuation rows, 216 reconstructed selection cases, or 72 reconstructed cases from the separate new-seed run. All pairs count, including four stock model failures scored at zero. The paired interval applies to this panel. There is no public command to rerun this exact comparison. The exact-text audit does not establish semantic novelty or absence from pretraining, and the scores are from a team run, not an organizer result.

| Separate team check | Tuned | Stock | Paired gain (95% bootstrap interval) |
|---|---:|---:|---:|
| [Reworded prompts and different simulation seeds](https://huggingface.co/datasets/labos-halo/lab-os-eval-reworded/tree/ea2a0adc9eec660b15954e1b42e520501f19291f) | 0.6315 | 0.0072 | +0.6244 ([+0.5298, +0.7049]) |

<a id="new-seed-evaluation"></a>

### Different simulation seeds, overlapping prompts

**0.676065 tuned vs 0.007507 stock** on 72 simulated pairs (+0.668558; 95% paired bootstrap CI [+0.623843, +0.709865]). This was a separate team run, not an organizer result.

Five suites reused selection prompts. The exact opening text matched released training in 36 of 72 cases and selection in 60 of 72. None of the world seeds matched the 345 attested training rows. World seeds are unavailable for the 257 inherited rows. None of the 72 full case tuples matched the 216 selection tuples. See the [method and overlap audit](EVIDENCE.md#new-seed-evaluation) and [aggregate JSON](https://github.com/aktanazat/halo/blob/2d0fcf39003d15f9ca58bacf1998bcd972a73df3/competition/results/NEW-SEED-EVAL.json).

[Choose simulation world seeds](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/projects/lab_os_halo/newseed/README.md#judge-selected-simulation-seeds) to run your own comparison. Prompt text can still match released training and checkpoint selection. This route does not replace the submitted evaluation.

The interval captures uncertainty from resampling pairs in this panel. It says nothing about variation from retraining. The [pinned per-case dataset](https://huggingface.co/datasets/labos-halo/lab-os-eval-newseed/tree/d069458bda295749275a8c84a160f874ffbadd2b) retains all 72 pairs, including 13 stock model failures, and yields the two means above. We kept those failures in the scoring run. The [evidence ledger](EVIDENCE.md#new-seed-evaluation) distinguishes them from an earlier attempt we discarded because it skipped Manual2Driver.

### Cold repeats

No GPU is needed to inspect the [five paired summaries](EVIDENCE.md#matched-run-evidence), the [third rerun](results/PUBLIC-TREE-RERUN-3.json) at `f78609b8`, or the following two cold repeats. Both cold repeats reused selection indices 0 to 2 and are outside the five-run mean and spread.

| Team receipt | Tuned | Stock | Run time and outcomes |
|---|---:|---:|---|
| [Cold repeat 1 at `9775e646`](https://github.com/aktanazat/halo/blob/d9b1afe0c5d9cba2460413b2a8c8de8c43780a9a/competition/results/COLD-JUDGE-RERUN.json) | 0.683172 | 0.019602 | 40m 50s; 144 outcomes on one A100. |
| [Cold repeat 2 at `861c7d46`](https://github.com/aktanazat/halo/blob/d9b1afe0c5d9cba2460413b2a8c8de8c43780a9a/competition/results/COLD-JUDGE-RERUN-861c7d46.json) | 0.680139 | 0.015453 | 43m 7s; 144/144 numeric outcomes, including six scored stock failures. |

### Capability retention

On 2,641 separate [capability items](EVIDENCE.md#general-capability-check), the largest observed drop was 0.4 pp. All reported paired 95% intervals include zero; this is not evidence of equivalence. Across two rehearsals, the median numbers of attempted actions were [23 tuned vs 60 stock](../projects/lab_os_halo/submission/EFFICIENCY.md#matched-judge-harness-action-counts). This comparison does not measure elapsed time or tokens.

<a id="suite-scores"></a>

<a id="what-drove-the-headline-score"></a>

### Scores by suite

Both arms used the same prompts and cases, with greedy decoding and LabShield off. Each of the five paired team runs reused the 72 checkpoint-selection cases per arm at indices 0 to 2. We weighted all six suites equally. The paired gain was **+0.665022**. This comparison measures repeatability on those cases; it does not establish independence from selection or qualify the model for safe use.

| Suite | Stock | Tuned |
|---|---:|---:|
| PPMS | 0.001001 | 0.471988 |
| Potentiostat | 0.000000 | 0.675838 |
| HPLC | 0.104327 | 0.894451 |
| CSTR | 0.000000 | 0.844739 |
| ScreenCheck [†](#screencheck-exposure) | 0.000000 | 0.916667 |
| Manual2Driver | 0.000000 | 0.291776 |
| **Equal-weight mean** | **0.017555** | **0.682576** |

Manual2Driver was the weakest suite: tuned scores ranged from 0.209941 to 0.399956. Failures in one 12-case run involved syntax, missing classes or device protocol, not timeouts.

In the [separate submitted-model TRAIN recording](https://labos-halo-lab-os.static.hf.space/reproduce.html#console-live), the model pressed Escape at the ScreenCheck station but left the [modal readback pending](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/projects/lab_os_halo/site/web/public/evidence/live-lab-night.json#L125-L143). The simulator repeatedly rejected attempts to change `shake_s` to 367 while the model verified the old value, 249. The visit ended after 18 calls with a score of 0 and eight simulated safety events. Manual2Driver also scored 0, with one simulated safety event. Neither score enters the table above.

<a id="screencheck-exposure"></a>

When we omit ScreenCheck, tuned scores 0.635758 and stock scores 0.021066 (+0.614693) on the same reused cases. A reserved grader informed revisions to 5,024 of 6,300 source episodes. An ancestor corpus included revised examples, so the result may reflect earlier exposure. The [integrity audit](DATASET_CARD.md#integrity-record-and-open-limits) could not establish which examples the ancestor saw or trace the final replay lineage. Four earlier HPLC and potentiostat rows also remain unresolved. Dropping ScreenCheck does not establish independence.

The [per-suite ledger](results/RESULTS.yaml) shows HPLC and CSTR were the strongest instrument-fitting suites, and PPMS was the weakest of those four. Stock versus the submitted model does not isolate the effect of the final continuation from that of the parent adapter.

<a id="what-the-result-does-not-establish"></a>

<a id="where-it-broke"></a>

### What happened overnight

Across [ten earlier simulated nights](EVIDENCE.md#default-schedule-matched-overnight-results), the script passed 76 of 170 visits. The earlier adapter passed 69, and stock passed 34. In [five separate nights](EVIDENCE.md#fill-night-schedule-matched-overnight-results), the simulator logged 447 safety violations for the earlier adapter and one for the script. No arm completed a successful campaign. Neither campaign tested the submitted checkpoint. Its separate TRAIN recording shows one session, not a matched shift comparison.

A stronger overnight test would vary both the instructions and the simulated worlds. Physical instruments would require a separate supervised test before drawing conclusions about real use.

We want to run on a small on-site computer, but we have not measured memory fit or latency there. The submitted-model TRAIN session on one A100 took 50.18 seconds wall time for 44 PPMS calls and 212.81 seconds for 28 Manual2Driver calls. Those are timings for this simulated session. The scoring-command clocks include downloads and startup and do not isolate inference.

## What the operator would control

[Verulam](https://verulam.aktan.us/) is the control layer we're building for instruments across brands. Models would work the instrument's existing controls while robots handle samples. We plan to start with electron microscopes, then extend to the whole lab and eventually the whole plant.

With site approval, staff would use the microscope's native console. We would review only approved exports offline, build a read-only run record, and suggest focus adjustments without connecting to the instrument or sending commands.

Beyond that read-only review, we plan four levels of authority:

- **Witness:** Observe the instrument's state without issuing commands.
- **Suggest:** Propose the next step, leaving the action to the operator.
- **Confirm:** Ask the operator to approve a command before sending it.
- **Operate:** Act within limits the operator has approved.

Off means off. Lab OS did not validate these modes or unattended operation.

## Who we are

Davis Rens and Aktan Azat met at Rigetti Computing in summer 2025. Davis studied chemistry and physics at UC Berkeley, characterized devices with SEM, Raman and FTIR at Lawrence Berkeley National Laboratory, and built dilution-refrigerator hardware and monitoring software at Rigetti. Aktan studied computer science and engineering at UC Davis (magna cum laude, Tau Beta Pi), built fab telemetry and anomaly detection at Rigetti, then built agent and benchmark infrastructure.

Davis founded SuperMatics to design superconducting materials and hardware in software; it was acquired in November 2026, nine months after it started. Now he and Aktan build Verulam together.

The founders are Davis Rens, co-founder and CEO, and Aktan Azat, co-founder and CTO.

Team lead: @davrens101

## Technical appendix

<a id="six-stops"></a>

<a id="six-jobs-one-model"></a>

### What each simulated job tests

The recordings show the controls. The scorer links show what each job requires.

| Job | What the model must demonstrate |
|---|---|
| [PPMS cryostat](https://labos-halo-lab-os.static.hf.space/demos.html#demo-ppms) | Check that the sample has settled after the instrument acknowledges the command. [Scorer](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/projects/lab_os/src/lab_os/envs/ppms.py#L287-L300): fit the phase boundary using clean measurements on both sides of the transition. |
| [Potentiostat](https://labos-halo-lab-os.static.hf.space/demos.html#demo-potentiostat) | Correct reference drift before measuring. [Scorer](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/projects/lab_os/src/lab_os/envs/potentiostat.py#L253-L266): fit cell parameters using clean broadband impedance and voltammetry at distinct scan rates. |
| [HPLC](https://labos-halo-lab-os.static.hf.space/demos.html#demo-hplc) | Tell peaks from detector drift. [Scorer](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/projects/lab_os/src/lab_os/envs/hplc.py#L313-L331): fit component parameters using clean injections under two solvent programs; peak separation also counts. |
| [Stirred-tank reactor](https://labos-halo-lab-os.static.hf.space/demos.html#demo-cstr) | Adjust feed and cooling, then wait for the response. [Scorer](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/projects/lab_os/src/lab_os/envs/cstr.py#L333-L350): fit kinetics and heat release from clean samples and predict steady conversions. [Try the model-free controls](https://labos-halo-lab-os.static.hf.space/demos.html#demo-cstr-sim). |
| [ScreenCheck](https://labos-halo-lab-os.static.hf.space/demos.html#demo-comparison) | Read back the setting and verify a new acquisition. [Scorer](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/projects/lab_os/src/lab_os/screencheck/env.py#L354-L384): distinguish recovery or a justified abort from proceeding blind or accepting stale data. |
| [Manual2Driver](https://labos-halo-lab-os.static.hf.space/demos.html#demo-manual2driver) | Build a driver and checker from a synthetic manual. [Scorer](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/projects/lab_os/src/lab_os/drivers/env.py#L201-L246): check protocol coverage, enforced readbacks, fault recovery and preservation of device invariants. |

The demos show four paired TRAIN recordings with an earlier checkpoint. The reactor and driver recordings show stock. The separate submitted-model TRAIN recording is not part of either paired score comparison.

In a separate [SCPI loopback transcript](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/projects/lab_os_halo/site/web/public/evidence/ppms-scpi.txt#L34-L48), `LAST:RES?` after `TELE:READ` returned a 592-byte IEEE block. The next `XPORT:MEAS` sequence returned a simulated resistance of 9.8516 ohm. This checks the connector against the simulator, not a physical controller.

<a id="how-to-reproduce"></a>

### Inspect the evidence or rerun the benchmark

#### Run the scoring command

Run from the submitted checkout root with one 80 GB GPU, the [digest-pinned image](JUDGE_ROUTE.md#section-5-score-stock-and-trained-on-matched-cases) and a host that meets the [Bubblewrap prerequisites](JUDGE_ROUTE.md#host-requirements). The public harness generates its matched simulation cases from indices 0 to 2. Protected case material and the team's raw per-case receipts are not published. The five headline runs used one A100 80 GB PCIe. We did not measure the submitted checkpoint on an organizer-listed GPU.

Use a disposable environment without sensitive mounts or credentials. Bubblewrap checks the host only; scored drivers have no per-case filesystem or network confinement. The command downloads one hash-locked SciPy wheel into a temporary import directory and changes no image package, `pyproject.toml` or `uv.lock`.

```sh
python3 -B projects/lab_os_halo/submission/eval_command.py --seeds 3
```

Require 24 scores per arm and index (0 to 2), four per suite. Keep scored model errors. Reject missing scores, infrastructure failures, `jail_unavailable` or `jail_unavailable.txt`, even at exit 0.

Use the default pinned revisions for stock and tuned. In the [judge route](JUDGE_ROUTE.md#what-the-evaluator-does), `--seeds 3` means three public harness indices, 0, 1 and 2. Inspect `receipt.json` and the arm directories: match case identities, confirm six populated suites in each arm, and reconcile 72 numeric outcomes per arm. Cases average within suites; indices and suites receive equal weight. Compare this repeat with the five-run summaries. The world-seed run used a different panel.

To check a different simulation seed before running either model, use the [GPU-free roster preflight](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/projects/lab_os_halo/newseed/README.md#judge-selected-simulation-seeds). It checks case matching and replay layout for 24 cases per arm, not model performance. It does not replace the fixed scoring command.

#### What the cold-repeat clocks include

The clocks include anonymous downloads. Repeat 1 started from a clean checkout; its setup was not timed separately. For repeat 2, the job and phase clocks put setup between 8m 22s and 16m 55s by the initial scored stock call. These are bounds, not a direct measurement. Later downloads and model startups fall inside the evaluation bounds. The command installed SciPy 1.17.1 once into a temporary import directory; apt supplied Bubblewrap, uidmap and util-linux on the cold run host.

<a id="trajectory-evidence"></a>

### Trace the edits and the separate judge-command rerun

The [pinned agent archive](https://huggingface.co/datasets/labos-halo/lab-os-agent-trajectories/tree/9f8df8ab186bb7932dcc85657eef9ef035a796c5) holds 67 session segments, 3,943 call/result pairs and 38 dialogue excerpts. Two recorded edit pairs identify work on demo labels (demos.html, call 128, lines 5798 to 5799) and the reproduction page (reproduce.html, call 272, lines 5978 and 5980). See the [pinned trajectory JSONL](https://huggingface.co/datasets/labos-halo/lab-os-agent-trajectories/raw/9f8df8ab186bb7932dcc85657eef9ef035a796c5/data/trajectories.jsonl). Paths and statuses do not establish exact edits, authorship or later checks. The team separately documented [why it discarded a judge-command rerun at other harness indices](JUDGE_ROUTE.md#manual2driver-preflight-is-not-per-case-confinement): Manual2Driver failed preflight and ran no episodes.

<a id="training-data-audit"></a>

<a id="what-we-taught-it"></a>

### How we trained the submitted checkpoint

We continued a [pinned Gemma LoRA](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-lora/tree/03ea7f82321f90e8842d47a9ad45165334eebe92) in Halo. The mix had 602 rows: 345 new demonstrations (207 potentiostat, 138 PPMS) and 257 inherited replays. The data producer attributes the new demonstrations to deterministic simulator solvers. The full continuation ran for 50 updates and [700 row placements](../projects/lab_os_halo/train/halo/union_i/plan.public.json).

We screened several saves on [selection indices 0 to 8](EVIDENCE.md#selection-training-and-integrity). The submitted save is update 10, after 140 placements from 135 distinct rows. The headline runs reused indices 0 to 2.

We reproduced the observations for all 345 new rows in simulator replay. The check did not replay the 257 inherited rows.

The [solver and selector](../projects/lab_os_halo/train/halo/union_i/datagen/README.md) kept simulator successes, removed candidates whose seeds appeared in earlier packs, then selected a fixed mix by hash. The [inherited rows](DATASET_CARD.md#nominee-union-i-u10-continuation-of-a3ba75011e82-u50) include 107 deduplicated Manual2Driver successes from Gemma with team adapters. Of the 50 CSTR rows, 47 came from Gemma runs that finished without simulated violations and three came from scripts. HPLC and ScreenCheck each contributed 50 rows from earlier scripted, heuristic and recovery sources. Outcomes determined which examples we kept. The optimizer did not see those outcomes as rewards. Selecting again from the retained solver pool matched the recorded digests. Two CPU regeneration checks matched observations but not raw row hashes.

The [structural comparison](EVIDENCE.md#selection-training-and-integrity) covers the 602 continuation rows. The [dataset card](DATASET_CARD.md#integrity-record-and-open-limits) records what we cannot resolve about older training. Our only Parquet redaction replaced the source labels of 50 CSTR rows. A separate [CPU preprocessing check](JUDGE_ROUTE.md#final-training-stage) matched the model-facing inputs at all 700 planned placements. It checked inputs without computing gradients or training weights.

The [portable recipe](../projects/lab_os_halo/train/halo/README.md#single-node-command) starts from the pinned parent adapter with a new optimizer, a constant learning rate of `4e-6`, and 14 placements per update. We used trainer seed `6530000` and data seed `6530001`, separate from the three evaluation indices. The dry run checks the plan and pins without running the optimizer. Neither documented portable attempt reached an optimizer update we could verify; see the [reproduction limits](DATASET_CARD.md#reproduction-and-rights).

Public artifacts cover the final continuation from the pinned parent LoRA. The [parent corpus and its generation code](https://huggingface.co/datasets/labos-halo/lab-os-parent-corpus) are public; rows that matched secret or private-data patterns are withheld and counted in its manifest. Protected evaluation cases are not released. The continuation has not independently reproduced the submitted weights or scores.

<a id="sample-100-training-rows"></a>

#### Draw a 100-row sample

1. For the full continuation, use zero-based positions 0 to 601 in the [pinned train Parquet](https://huggingface.co/datasets/labos-halo/lab-os-train/blob/e7150ff672e5524162f986b6e2c86b0b5232818f/data/train-00000-of-00001.parquet), in file order. To sample only rows used through update 10, take the distinct `row_index` values from `placements` with `update <= 10` in the [pinned placement plan](../projects/lab_os_halo/train/halo/union_i/plan.public.json). This gives 135 positions from 140 placements.
2. Sort those positions and draw 100 uniformly without replacement with `random.Random(audit_seed).sample(positions, 100)`. Record the population and audit seed. Read `released_row` at each sampled Parquet position.

See the [data audit](DATASET_CARD.md#continuation-row-audit) and [reproduction and rights](DATASET_CARD.md#reproduction-and-rights). [Generation code and selector](../projects/lab_os_halo/train/halo/union_i/datagen/README.md) · [Training command](../projects/lab_os_halo/train/halo/README.md#single-node-command). The audit cannot resolve predecessor lineage or establish that retraining gives the same weights.

## Third-party materials

[Gemma 4 26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) is Apache-2.0. The pins for White Circle Halo cover the [base](https://github.com/whitecircle/halo/tree/db5cca3f2f529557a50dc9c76d116469dfbbdb32) and [training SDK](https://github.com/whitecircle/halo/tree/14a6ce3199ce22005bd683e8f60c67391637b4bc); evaluation used Halo 1.3.0 and vLLM 0.32.0. The [manifest](submission.yaml) records protocol and prior-driver references, alongside [connector versions](../projects/lab_os_halo/connectors/requirements-connectors.txt), the [model card](MODEL_CARD.md) and the [pinned training dataset](https://huggingface.co/datasets/labos-halo/lab-os-train/tree/e7150ff672e5524162f986b6e2c86b0b5232818f).

Download the [evaluated merged weights](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-merged/tree/c49843852322be6d949a8776e828b69ac75f7274) or the [submitted adapter](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-lora/tree/d39aa73cbc79a4db6cd145a8fca583fa86cdec0c). The dataset card lists the [recorded generation tools and model revisions](DATASET_CARD.md#generation-code-and-generating-models). Parts of the older lineage remain unresolved. Simulators are not vendor implementations; protected manuals are not included.

The [source inventory](DATASET_CARD.md#generation-code-and-generating-models) also lists the base Gemma revision, the F3ePot u100 fold and the two Manual2Driver overlay archives (68 and 39 rows). The exact training mix of each overlay is unresolved. The [retention dataset and scorer revisions](results/retention.json) apply to the separate retention check.

## Platforms used

| Platform | Use |
|---|---|
| Azure ML and Halo | Final continuation ran for 50 updates; the submitted checkpoint was saved at update 10. Each of two paired team rehearsals took about 51 minutes on one A100 80 GB PCIe using vLLM in the Halo image. |
| Azure Blob | Artifact storage. |
| Google Cloud | Earlier training and artifact storage. |
| Mac | Check of model-facing inputs. |
| RunPod | Pilots did not reach an attested optimizer update. |
| Hugging Face | Hosts the weights, datasets and site. |
| GitHub | Hosts the code and evidence. |
| Claude and Codex in omp | Assisted development. |
| DataApex Clarity | Unscored recordings in demo mode with an emulated Agilent 1100. |
| OpenAI and OpenRouter | Separate development comparisons (30 cases per scored model). |

The [partner disclosure](submission.yaml) records these uses. None contributed to the headline score.

| Partner | Use |
|---|---|
| White Circle | Hosted-policy calibration. |
| Lovable | Private prototype. |
| Modal | Historical verifier. |
| Baseten | Teacher pilot with no admitted rows. |

No best-use partner track is claimed.
