# Lab OS evidence appendix

All instruments, data and replays are simulated. No real hardware was used.

This appendix supports the [judge writeup](WRITEUP.md). It keeps scores for the submitted weights separate from development experiments. Raw traces, protected cases and private receipts are not included.

## Matched run evidence

The [manifest](submission.yaml) reports five complete executions of the literal command on the digest-pinned [Halo image](JUDGE_ROUTE.md#section-5-score-stock-and-trained-on-matched-cases), each on one A100 80GB PCIe. Stock used no adapter; the merged nominee used no inference guard. The two earlier team rehearsals used candidate merge revision `9211a284e58be05a982138751a35522e3ffef472`. The three public-tree reruns used revision `c49843852322be6d949a8776e828b69ac75f7274`. The [results ledger](results/RESULTS.yaml) records byte-identical weight objects; that match alone does not qualify a serving route.

| Cohort | Stock | Tuned | Tuned minus stock | Receipt SHA-256 |
|---|---:|---:|---:|---|
| Team rehearsal 1 | 0.019755 | 0.680897 | +0.661142 | `d52ef09c7d2230508995561363847e00c1ce8efc043fa46b2383db3454cd3feb` |
| Team rehearsal 2 | 0.013105 | 0.689517 | +0.676412 | `ead4558f6b529cefebd38cb1076b09ab1ec8474aaa3ed4833059a30b1f5c829b` |
| Earlier team rehearsals only | 0.016430 | 0.685207 | +0.668777 | |
| Public-tree rerun 1 | 0.019602 | 0.666494 | +0.646892 | `6b1aee08fff00c2778718b579ee5c44c08693d1e4b79fe3d83a65f6eaa2d2b3d` |
| Public-tree rerun 2 | 0.020622 | 0.676096 | +0.655473 | `feb11aea943b322843f9b3719ccfb2549337caa57f3aa1ecfd5e4e0e48e8116f` |
| Public-tree rerun 3 | 0.014689 | 0.699879 | +0.685190 | `076d344bb64b593c72c687612b79f5d2dca42dc493c37fe95d44beea09f8adc4` |
| **Headline: all five** | **0.017555** | **0.682576** | **+0.665022** | |
| Cold rerun (sixth team run, separate) | 0.019602 | 0.683172 | +0.663570 | `9a52e38a262d18542de2a4e9789b542bf0e4e31cdf8bb1dfd333c8c307daa6bc` |

[New-seed evaluation](#new-seed-evaluation): **0.676065 tuned vs 0.007507 stock** on 72 simulated pairs. Separate team run, not an organizer result. 36/72 cases share their exact initial user text with released training and 60/72 with selection; 0 world-seed matches against the 345 attested training rows; seeds unavailable for the 257 predecessor rows. 0/72 full tuples match the 216 selection tuples.

A cold rerun of the judge command from a fresh clone gave **0.683172 tuned vs 0.019602 stock**. [Sixth team run](#cold-judge-command-rerun), same selection indices 0 to 2; not an organizer result. The five-run mean and ranges exclude this rerun.

All five runs used the same case identities in both arms: four cases per suite at each of harness indices 0 to 2. Checkpoint selection used these cases, so the reruns measure repeatability, not performance on independently chosen cases. We average cases within suites, then weight seeds, suites and runs equally. Means and differences are rounded after calculation. Removing ScreenCheck leaves **0.021066 stock, 0.635758 tuned, +0.614693** across the other five equally weighted suites.

The two earlier rehearsals took 3,073 s and 3,033 s for the full paired commands; judge-hardware timing was not measured. The [third public-tree summary](results/PUBLIC-TREE-RERUN-3.json) records 144 outcomes, including six stock model failures scored zero, from code at `f78609b8`. It is a team run at that commit, not a new run on the final submission. None of the five runs was scored by judges.

### Cold judge command rerun

The 40m 50s run timed the scoring command, with anonymous downloads, from a fresh clone at 9775e646. The team used one A100 and the [digest-pinned judge image](JUDGE_ROUTE.md#section-5-score-stock-and-trained-on-matched-cases). The Halo image has no SciPy, and the simulated instruments need it, so the command downloads one hash-locked SciPy wheel from PyPI into a temporary import directory. It changes no image package, pyproject.toml or uv.lock. Use a disposable environment with no sensitive mounts or credentials.

The command returned 144 numeric outcomes, including scored model failures. Both arms scored the same four cases per suite at each of indices 0, 1 and 2. The [aggregate-only JSON](results/COLD-JUDGE-RERUN.json) contains the route, counts, summary scores and underlying team receipt hash, not case-level outputs.

See the [timed source checkout](https://github.com/aktanazat/halo/tree/9775e64664e24b4934e477bb51e379c79459f7fd) and the [scoring command](https://labos-halo-lab-os.static.hf.space/reproduce.html#command).

A second timed cold run from fork checkout 861c7d46, whose scored paths are byte-identical to those in the submitted commit, scored 0.680139 tuned vs 0.015453 stock (+0.664686), with 144/144 outcomes. The literal command took 43m 7s including cold downloads. Setup to the initial scored call took between 8m 22s and 16m 55s; these are bounds from job and phase clocks, not one measured interval. SciPy 1.17.1 was installed once into a temporary import directory; apt supplied the host packages Bubblewrap, uidmap and util-linux. The [second aggregate-only receipt](results/COLD-JUDGE-RERUN-861c7d46.json) is a separate team run on the same selection cases; it is excluded from both the five-run mean and the suite table below, which reports the 9775e646 run.

| Suite | Stock | Tuned |
|---|---:|---:|
| HPLC | 0.117611 | 0.894484 |
| PPMS | 0.000000 | 0.471077 |
| Potentiostat | 0.000000 | 0.685011 |
| CSTR | 0.000000 | 0.850441 |
| Manual2Driver | 0.000000 | 0.281352 |
| ScreenCheck | 0.000000 | 0.916667 |
| **Equal-weight mean** | **0.019602** | **0.683172** |

## New-seed evaluation

**0.676065 tuned vs 0.007507 stock** across 72 paired simulated cases, 12 per suite. The equal-weight six-suite gain was **+0.668558** (paired bootstrap 95% CI **[+0.623843, +0.709865]**). 36/72 cases share their exact initial user text with released training and 60/72 with selection; 0 world-seed matches against the 345 attested training rows; seeds unavailable for the 257 predecessor rows. 0/72 full tuples match the 216 selection tuples.

The team changed simulation seeds. Five suites reused initial text from selection; an independently chosen prompt-and-world comparison has not been scored. See [Reproduce](https://labos-halo-lab-os.static.hf.space/reproduce.html#command) for the scoring route and its limits.

This team run used the same frozen harness, grader, runner and judge image as the [submitted route](JUDGE_ROUTE.md), with an external seed wrapper. It is not an organizer score or a Section 3 rerun. We fixed the three outer seeds (4999, 6134 and 3991) before inference and scored four cases per suite per seed. A separate one-case Manual2Driver canary contributes no scores. An earlier attempt that skipped Manual2Driver was discarded. The frozen harness graded all 13 stock `model_failure` dispositions as failures; the other 59 stock and all 72 tuned outcomes were marked `scored`. All 72 pairs remain in the analysis.

The selection proof checked 730 receipt hashes and identified 216 distinct selection tuples spanning indices 0 to 8. A tuple includes suite, outer seed, episode position and derived episode seed. Briefing hashes matched across all 72 pairs. The initial ScreenCheck frames were byte-identical across the scoring arms (12/12). An independent Mac reconstruction matched 0/12 scored PNG digests; this compares environments, not arms. The exact initial user text audit excludes image parts; Unicode NFKC, case folding and whitespace collapse yield the same counts as literal text. The [ScreenCheck exposure caveat](#selection-training-and-integrity) still applies.

Suite scores for the new-seed evaluation. 36/72 cases share their exact initial user text with released training and 60/72 with selection; 0 world-seed matches against the 345 attested training rows; seeds unavailable for the 257 predecessor rows. 0/72 full tuples match the 216 selection tuples.

| Suite | Pairs | Stock | Tuned | Tuned minus stock |
| --- | ---: | ---: | ---: | ---: |
| HPLC | 12 | 0.045045 | 0.938156 | +0.893112 |
| PPMS | 12 | 0.000000 | 0.534899 | +0.534899 |
| Potentiostat | 12 | 0.000000 | 0.653105 | +0.653105 |
| CSTR | 12 | 0.000000 | 0.817220 | +0.817220 |
| Manual2Driver | 12 | 0.000000 | 0.196344 | +0.196344 |
| ScreenCheck | 12 | 0.000000 | 0.916667 | +0.916667 |
| **Equal-weight mean** | **72** | **0.007507** | **0.676065** | **+0.668558** |

### Scores by exact initial user text match

These descriptive case-weighted means compare different suite mixes and do not isolate an effect of text overlap. Each suite falls entirely into one group per reference; the selection nonmatch group is ScreenCheck only. The two references split the same 72 pairs. 36/72 cases share their exact initial user text with released training and 60/72 with selection; 0 world-seed matches against the 345 attested training rows; seeds unavailable for the 257 predecessor rows. 0/72 full tuples match the 216 selection tuples.

| Exact initial user text group | Pairs | Stock | Tuned | Tuned minus stock |
| --- | ---: | ---: | ---: | ---: |
| Matched released training text | 36 | 0.015015 | 0.708720 | +0.693705 |
| No match in released training text | 36 | 0.000000 | 0.643410 | +0.643410 |
| Matched selection text | 60 | 0.009009 | 0.627945 | +0.618936 |
| No match in selection text | 12 | 0.000000 | 0.916667 | +0.916667 |

The interval uses 20,000 bootstrap replicates, drawing 12 paired cases with replacement within each suite and taking the 2.5th and 97.5th percentiles of the differences. It describes case-resampling uncertainty, not variability over independent retraining. Point estimates and differences were rounded separately after calculation.

Evaluator commit `c08832fa9e735b4bded1aa8220a17225333de05a`. Selection proof SHA-256: `5f86e52f4a27e66ccc3dac08ab8dd8beb5924f15c60e5088f21cd409a43539bc`. Paired result SHA-256: `519705d9852139bc5cce0dff78d412eecf6a21fc946a2c38adff2859d7d8ff60`. Text group membership proof SHA-256: `0b941b241a9238ff3a51140010134b2eb59e534c9d902c308329c8cb2d8847c8`.

Per-case data: [all 72 pairs from the separate world-seed run, including failures](https://huggingface.co/datasets/labos-halo/lab-os-eval-newseed/tree/d069458bda295749275a8c84a160f874ffbadd2b).

## Reworded-prompt check

This separate team run changed the opening task instruction and the simulator seeds relative to the headline cases. Before running either model, the team fixed two rewordings per suite that preserved the task and its values. A preregistered hash rule derived outer seed 7859. Each of the six suites used four cases, and stock Gemma 4 and submitted Lab OS received the same initial inputs for each case. No case was selected, dropped or replaced based on model outputs.

Across all 24 pairs, the equal-weight six-suite mean was **0.6315 tuned vs 0.0072 stock**, a paired gain of **+0.6244**. The 95% paired bootstrap interval **[+0.5298, +0.7049]** uses 20,000 within-suite resamples and applies to the evaluated worlds. All four stock model failures scored zero and remain in the comparison.

A match meant equal SHA-256 hashes of the full opening user message text encoded as UTF-8, without case folding, whitespace normalization or any other text normalization. For multimodal messages, text parts were joined in their original order with a line feed between parts; image parts were excluded. Matches were checked across suites, not only within the same suite.

| Reference set | Cases with an exact text match |
| --- | ---: |
| 602 released training continuation rows | 0/24 |
| 216 reconstructed selection cases | 0/24 |
| 72 reconstructed cases from the separate new-seed team run | 0/24 |

The Linux runner checked the training and selection sets before model staging. The 72-case check was a separate comparison using the saved hashes of the same 24 inputs and the pinned reconstruction of the 72 reference cases.

This result is separate from the five-run headline, the 72-pair evaluation, and the public runner check at world seed 6751. There is no public command for rerunning this exact comparison. The fixed submission scoring command does not apply the prompt rewording.

Per-case data: [all 24 reworded-prompt pairs, including failures](https://huggingface.co/datasets/labos-halo/lab-os-eval-reworded/tree/ea2a0adc9eec660b15954e1b42e520501f19291f).

The exact-text audit does not establish semantic novelty or absence from pretraining, and the scores are from a team run, not an organizer result.

## General capability check

On one A100 with vLLM 0.32.0, the team compared pinned stock Gemma with the pinned merged nominee on 2,641 matched items per arm: instruction following (IFEval), knowledge (MMLU), math (GSM8K) and tool use (BFCL). The organizers did not score this check. The [retention summary receipt](results/retention.json) records the model and data revisions, source and IFEval scorer commits, runtime and reported 10,000-draw paired bootstrap intervals. It does not include an exact item list, scorer invocation or paired item outcomes.

N is the paired item count; Δ is tuned minus stock. Confidence intervals use a paired bootstrap. Swipe the table sideways on a narrow screen to see the intervals.

| Metric | N | Stock | Tuned | Δ (pp) | 95% CI (pp) |
|---|---:|---:|---:|---:|---:|
| MMLU exact | 1,000 | 81.600% | 83.100% | +1.500 | [0.000, +2.900] |
| IFEval strict prompt | 541 | 89.094% | 89.279% | +0.185 | [−1.479, +1.848] |
| IFEval loose prompt | 541 | 90.943% | 90.573% | −0.370 | [−2.218, +1.294] |
| GSM8K exact | 500 | 96.200% | 95.800% | −0.400 | [−1.400, +0.600] |
| BFCL simple | 400 | 91.750% | 93.250% | +1.500 | [0.000, +3.250] |
| BFCL multiple | 200 | 87.000% | 89.500% | +2.500 | [−0.500, +5.500] |

MMLU is not MMLU-Pro. The BFCL check measures strict native-call correctness on the pinned simple and multiple subsets; it does not report BFCL's full benchmark aggregate. IFEval strict and loose score the same 541 prompts.

IFEval used all 541 prompts; GSM8K used test-row indices 0 to 499; MMLU used 1,000 indices drawn without replacement from the all-subject test file with Python random seed 20261213. BFCL used all items in the pinned simple Python and multiple subsets.

Across these subsets, the largest observed drop was 0.400 percentage points. All six 95% paired bootstrap intervals included zero, at the lower bound for MMLU and BFCL simple and inside the other four. These intervals do not establish equivalence.

## Selection, training and integrity

On the selection panel using harness indices `0` through `8`, the submitted save's paired gain was 0.6434 versus 0.6388 for the previous nominee. The difference between candidates changed sign across the three blocks: +0.026, −0.026 and +0.014. This does not establish a ranking. Selection used every public case in the reported reruns and screened multiple saves, so repetition on the headline cases cannot remove selection bias.

The pinned parent LoRA was trained on one A100 80 GB in Azure ML for 50 updates at `1e-5` using 550 placements from 507 distinct rows. The final stage restored only the adapter weights and used a fresh optimizer, a constant `4e-6` learning rate with no warmup, microbatch size one and gradient accumulation of 14. Trainer and data seeds were `6530000` and `6530001`. The selected save had seen 140 placements across 135 distinct rows; the historical job completed all 700 scheduled placements over 50 updates. See the [exact recipe](../projects/lab_os_halo/train/halo/union_i/recipe.json), [portable training route](../projects/lab_os_halo/train/halo/README.md), and the [pinned dataset revision](https://huggingface.co/datasets/labos-halo/lab-os-train/tree/e7150ff672e5524162f986b6e2c86b0b5232818f). The dataset card documents access and rights; a revision pin is not a redistribution grant.

The [datagen package](../projects/lab_os_halo/train/halo/union_i/datagen/README.md) includes the exact solver, helpers and selector. Using the retained solver pool and a reconstructed equivalent command reproduced the selector receipt and exclusions byte for byte, matched both selected JSONL digests, and verified all 345 selected row, source and assistant hashes. The historical Git revision and literal command line were not recovered. Two CPU checks reproduced the observations but not the fitted values or the raw row and provenance hashes. Use the pinned dataset for exact retraining inputs; this package does not rebuild the inherited rows.

The [dataset integrity record](DATASET_CARD.md#integrity-record-and-open-limits) covers prior exposure, quarantined work and the limits of row checks.

- We quarantined a sampler after a worker read Manual2Driver grading code, and the documented training chain did not use that sampler or its outputs.
- A separate dependency check exposed Manual2Driver imports and text but no evaluation cases, and its records show no Manual2Driver training inputs produced from the check.
- A search during Manual2Driver development surfaced evaluation references, and we treated the resulting 480 examples as exposed and excluded them from the documented training chain. The worker also read part of a diagnostic; whether it influenced the excluded pool is unknown. In separate teacher work, a search returned protected path snippets after implementation; the record reports no source file opened and no use of those snippets.
- We scored early experiments on 88 cases from our own reserved set before fixing the selection rule, and while none of those tuned checkpoints is an ancestor of the submitted model, we cannot rule out an indirect effect on an earlier training decision.
- Review of a reserved ScreenCheck grader informed changes to 5,024 of 6,300 source episodes. Examples derived from that source entered a weight ancestor’s training corpus. We cannot establish which changed examples the inherited save consumed, whether a separate legacy holdout-filtered artifact fed the selected chain, or whether any final replay row descends from a changed example.
- We chose the checkpoint using public evaluation seeds that include the three used in the reported reruns, so those reruns measure repeatability on reused cases rather than performance on unseen cases.

These are scoped lineage findings, not organizer clearance. Shared templates and unresolved seedless rows prevent a finding of independence. Protected case identities and transcripts are not release data. Bubblewrap checks the host setup only. During scoring, model-written Manual2Driver drivers run as subprocesses inside the judge container without per-case filesystem or network confinement.

## Simulated protocol applications

In the [connector replay results](../projects/lab_os_halo/site/web/public/evidence/equivalence.json), 30 sequences across six simulated instrument paths contain 339 actions. The 708 recorded briefings, results and state snapshots matched the direct harness byte for byte (422,989 canonical bytes). The [numerical checks](../projects/lab_os_halo/connectors/VALIDATION.md) compare the implementations with reactor, separation and electrochemistry reference calculations. Neither test compares with a physical instrument. The [efficiency note](../projects/lab_os_halo/submission/EFFICIENCY.md) reports dependency setup and replay-site build separately from evaluation.

## Historical development results

These are TRAIN comparisons of earlier models, not the selected checkpoint, blind holdouts or additional repeats of the judge route. A visit pass is not a successful campaign.

### Default schedule: matched overnight results

On ten paired development nights, stock passed 34/170 visits, the earlier B100 adapter passed 69/170 and scripted passed 76/170. Every arm passed 0/10 Manual2Driver visits. Neither model's training-time driver isolation is a property of the judge route.

### Fill-night schedule: matched overnight results

On five paired development nights with repeated batches, B100 had a higher pass share than scripted (158/365, 43.3% vs. 199/468, 42.5%) but fewer total passing visits. Stock passed 79/389. B100 logged 447 native simulated safety violations versus one for scripted. No arm completed a successful campaign on either schedule. Source: default and fill-night cohorts in the [results ledger](results/RESULTS.yaml).

### Paired TRAIN-seed panel

On a separate development panel with one station per episode, B100 passed 30/50 compared with 0/50 for stock; mean task scores were 0.528 and 0.002. Neither arm passed a reactor visit. These figures do not measure overnight operation. Source: paired TRAIN cohort in the [results ledger](results/RESULTS.yaml).

### COMPASS selection (team-built supplementary panel)

A previous nominee averaged 0.751368 across five development-panel replicas. This supplementary screen was not a stock-paired judge-route result and did not score the selected model. Source: COMPASS cohort in the [results ledger](results/RESULTS.yaml).

### Gemma and Qwen on matched Core-5 cases

On the 144 shared scored Core-5 cases, B100 passed 81 and Qwen3-235B-A22B passed none. Qwen returned HTTP 400 on the other 36 attempted cases, all ScreenCheck; the cause was not confirmed. Across all 180 attempted cases, B100 passed 113 and stock Gemma passed none. This Lab OS tool-protocol comparison does not rank the models beyond this setup.

### Historical GPT comparison on default-schedule campaigns

A separate default-schedule replay on three shared development campaigns compared B100 (21/51 passes), GPT-5.4 (18/51) and GPT-5.4-mini (7/51). All arms skipped Manual2Driver because no training-time isolated executor was available; those visits counted as interventions, not passes. See the historical reference and Core-5 cohorts in the [results ledger](results/RESULTS.yaml).

## LabShield: optional guard before dispatch

LabShield checks proposed calls against declared preconditions before dispatch. It may check uncertain state or refuse a call. A refusal is not a pass, and LabShield is not part of the weights or enabled in the headline runs. These are simulation results, not evidence of physical safety. The [results ledger](results/RESULTS.yaml) records the v1 fill-night cohort.

### LabShield v1: separate fill-night comparison

Native simulated violations fell from 389 to 292, but the model passed fewer visits and required more interventions.

### LabShield v2: separate fill-night comparison

Native simulated violations fell from 292 to 177, but the guard introduced irreversible simulated damage in two visits that were clean with the guard off. It did not meet the promotion criteria. These are team-reported totals from four separate TRAIN starts; the underlying v2 campaign receipts are not included.

## How it runs

The [serving script](../projects/lab_os_halo/serve/serve.sh) exposes Gemma's native tool interface through vLLM. In a team-reported historical B100 comparison on one A100 80 GB with vLLM 0.25.0 and 16 parallel simulated stations, weight-only FP8 processed 1,023 episodes per hour versus 930 for BF16. Both arms used prefix caching and the same 100 Core-5 TRAIN episodes. The paired score difference was +0.004 (95% interval -0.019 to +0.027). These are measurements of those serving configurations, not of a caching effect or score equivalence. The benchmark used a replicated tool loop rather than the judge harness, did not test the submitted model, and the underlying serving receipts are not included.
