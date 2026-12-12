# Lab OS: one open Gemma for the simulated overnight shift

All instruments, data and replays are simulated. No real hardware was used.

**Result:** Paired difference 0.669; tuned 0.685 versus stock 0.016 across six simulated suites.  
**Runs:** Two team runs; two later public-tree reruns are reported separately.  
**Reproduce:** `python3 -B projects/lab_os_halo/submission/eval_command.py --seeds 3`  
**Caveat:** Selection reused harness seeds; Manual2Driver cases lack per-case filesystem and network isolation.  
**Evidence:** [Results](results/RESULTS.yaml) and [judge route](JUDGE_ROUTE.md).

prod-unioni-lr4e6-b23b4596aa-u10 is the nominee. Its primary result is our two complete runs of the literal judge-route command (official image, three harness seeds per run): equal-weight mean 0.685207 against 0.016430 for stock (per run 0.680897 and 0.689517 against 0.019755 and 0.013105). Suite scores: HPLC 0.892113, PPMS 0.472384, potentiostat 0.668376, CSTR 0.848092, Manual2Driver 0.313611, ScreenCheck 0.916667. It was chosen on separate literal-route selection runs that partly used the same harness seeds. The previous nominee prod-a3ba75011e82-u50 scored 0.682062 on three runs of the same command, so the two are close. This is not a judge-reported score and no cold judge qualification is claimed.

## Efficiency and simulator checks

| Check | Measured result |
|---|---|
| Evaluation dependency setup | 17.666 s to 2.946 s (6.00x), with one install instead of six and identical evaluation results. This does not measure end-to-end evaluation time. |
| Simulated instrument connectors | Six instrument paths use five open-source protocol stacks: SiLA 2, SCPI/VISA, OPC UA, Modbus and SECS/GEM. Outputs matched direct simulator calls byte for byte across 30 replays, 339 actions and 422,989 bytes. |
| Site transfer | In the Lighthouse benchmark against the pinned Space, mobile Overview fell from 89,481 to 81,500 bytes. All 16 comparable page and device pairs transferred 7,934 to 12,670 fewer bytes, with unchanged performance scores. |

[Reference checks](../projects/lab_os_halo/connectors/VALIDATION.md) compared CSTR reactor temperature with Cantera (0.00382 mK maximum difference), HPLC retention with plate theory (0.00418 s maximum difference), cyclic voltammetry with a finite-difference trace (RMSE at most 1.38% of the reference peak, with a separate Randles-Sevcik peak-current check), and impedance spectra with a Randles circuit fit (four fitted parameters differed by 1.24% or less). These checks compare numerical implementations, not physical instruments.

Team lead: @aktanazat

Development names such as B100 (the earlier development adapter), M2D and TRAIN are defined under [Terms](#terms).

## Matched six-suite rehearsal

||Stock Gemma|prod-unioni-lr4e6-b23b4596aa-u10|
|---|---:|---:|
|**Equal-weight mean**|**0.016430**|**0.685207**|

On our two complete runs of the literal judge-route command (official image, three harness seeds per run, equal weight across six suites), prod-unioni-lr4e6-b23b4596aa-u10 scored 0.685207 on average (run 1 0.680897, run 2 0.689517). Suite scores: HPLC 0.892113, PPMS 0.472384, potentiostat 0.668376, CSTR 0.848092, Manual2Driver 0.313611, ScreenCheck 0.916667. The paired stock arm scored 0.016430 on average (0.019755 and 0.013105; HPLC 0.098581; PPMS, potentiostat, CSTR, Manual2Driver and ScreenCheck 0). The paired differences are 0.661142 and 0.676412, mean 0.668777. Both runs are reported and neither was picked. This is an internal-harness run of the judge command, not a judge-reported score. The nominee was chosen on literal-route selection runs, and part of that selection used the same harness seeds (see the selection evidence). An earlier launch of run 2 was cancelled by a 30-minute queue cutoff in the run controller, which fired on a transient queued state, before it produced a score; it is not counted, and run 2 is its replacement. The previous nominee prod-a3ba75011e82-u50 had a mean paired difference of 0.663527 on three runs of the same command (per run 0.669001, 0.663071 and 0.658508). The two means differ by 0.005 and the per-run ranges overlap, so the exact runs do not separate the two nominees. Two further runs from the public tree gave paired differences of 0.646892 and 0.655473; Manual2Driver varies most between runs. The [manifest](submission.yaml) defines the model-only protocol, including Manual2Driver behind a Bubblewrap preflight; its drivers run as host subprocesses without per-case confinement (see the judge route). Suite scores are not visit counts.

| Run | Receipt SHA-256 | Stock | Tuned | Difference |
|---|---|---:|---:|---:|
| 1 | `d52ef09c7d2230508995561363847e00c1ce8efc043fa46b2383db3454cd3feb` | 0.019755 | 0.680897 | 0.661142 |
| 2 (replacement launch) | `ead4558f6b529cefebd38cb1076b09ab1ec8474aaa3ed4833059a30b1f5c829b` | 0.013105 | 0.689517 | 0.676412 |
| Mean | | 0.016430 | 0.685207 | 0.668777 |

| Suite | Stock mean | Tuned mean | Difference |
|---|---:|---:|---:|
| HPLC | 0.098581 | 0.892113 | 0.793532 |
| PPMS | 0 | 0.472384 | 0.472384 |
| Potentiostat | 0 | 0.668376 | 0.668376 |
| CSTR | 0 | 0.848092 | 0.848092 |
| Manual2Driver | 0 | 0.313611 | 0.313611 |
| ScreenCheck | 0 | 0.916667 | 0.916667 |

Tuned suite scores per run (run 1 then run 2): HPLC 0.897179 and 0.887048, PPMS 0.483861 and 0.460906, Potentiostat 0.668120 and 0.668632, CSTR 0.847319 and 0.848865, Manual2Driver 0.272236 and 0.354987, ScreenCheck 0.916667 in both. Every suite is positive in both runs and the Manual2Driver gate is met in both.

Each run used the official image, case identities identical across the two runs, and one A100 80GB PCIe. The stock arm differs between runs, so differences are paired per run; the mean difference is the tuned mean minus the stock mean. For comparison, the previous nominee prod-a3ba75011e82-u50 had stock 0.018535, tuned 0.682062 and difference 0.663527 on three runs of the same command.

### Terms

- **B100:** the earlier interim nominee, trained on R6d-B starting from W-PP-4000. It is the trained model in the historical overnight comparisons, came before F3 u100 and is an ancestor of the prior nominee f3w2rftr6, via F3 u300, F3r u80, F3e u100 and F3ePot u100.
- **Core-5:** the HPLC, PPMS, potentiostat, CSTR and ScreenCheck suites. **M2D (Manual2Driver):** turn a synthetic manual into a driver that passes a sandboxed checker.
- **Fill night** queues fresh batches throughout the simulated shift; the **default schedule** visits each bench once. **Full** counts include M2D visits; **No M2D** drops them from numerator and denominator of the pass fraction without dropping any campaigns.
- **TRAIN:** seeds designated for development, not judging. Some are used only for evaluation, never to train the model. **Preliminary:** a measured result from the named development run, not a final model selection or judge score.
- **Training stages:** W-PP-4000 is B100's scripted parent adapter and R6d-B its continuation dataset. R2 introduced CSTR TRAIN examples; R3 and R4 are separate supervised successors. **Track B expert iteration** is a separate pack of candidate examples sampled from B100, not an RL checkpoint and not part of R4.

## Development history

### What the overnight demo shows

The goal is one open Gemma, post-trained to run a full simulated lab overnight, from the evening queue to the morning handoff. A valid tool call is not enough. The operator has to read the state, check interlocks and the remaining budget, act, verify the result, and recover or stop when the evidence does not support another step. The simulation lets a scientist inspect that chain without risking an instrument or a sample.

The historical paired TRAIN comparisons below pit Stock Gemma, B100 and a scripted operator against each other on fill-night and default schedules. The scripted operator led in total visits passed on each schedule, and no arm completed a successful campaign.

The Overnight Console replays F3 u100 and Stock Gemma on one matched TRAIN seed (`6557000`) using simulator `e35af828`. F3 u100 passed 35 of 73 visits and Stock Gemma 15 of 71. On the 71 shared visits, F3 u100 passed 34 and Stock Gemma 15. This is a simulated TRAIN illustration, not a judge score.

The replay follows a simulated 20:00 to 08:00 shift. The queue covers liquid handling, a coupled synthesis and assay campaign, HPLC, potentiostat, PPMS, CSTR, Manual2Driver, SEM, standard and hard TEM, FIB-SEM and CT, and ScreenCheck. The harness injects faults, records what each operator did, and saves a notebook entry after each visit and a morning report. The simulated clock advances with operations and setup, not model latency.

### Fill-night schedule: matched overnight results

Fill-night queues fresh batches across the 12-hour simulated shift. Stock Gemma, the earlier development adapter (B100) and the scripted operator shared five TRAIN campaign seeds (preliminary, fill-night comparison receipt, arms `stock_r6`, `b100_r6` and `scripted`). Seeds match; visit counts need not, because operators finish different numbers of visits before the shift ends.

**B100 passed a higher share than the scripted operator (43.3% vs 42.5%), but completed fewer passing visits (158 vs 199). No arm completed a successful campaign.** B100 logged 447 simulated safety violations and 185 interventions, versus 1 and 39 for scripted.

**Final-pick status:** No final-pick result is reported for this panel. It measures the earlier development adapter (B100), not the final nominee.

These tables report the preliminary comparison of the earlier development adapter (B100), not a final model selection.

**Fill night: visit passes and campaign success.**

| Arm | Passed excl. M2D | Passed, full | Successful campaigns, full |
|---|---:|---:|---:|
| Stock Gemma | 79/367 (21.5%) | 79/389 (20.3%) | 0/5 |
| B100 | 158/344 (45.9%) | 158/365 (43.3%) | 0/5 |
| Scripted | 199/438 (45.4%) | 199/468 (42.5%) | 0/5 |

**Fill night: operations, full schedule.**

|Arm|Faults recovered / injected|Interventions|Simulated safety violations|Simulated instrument-hours|
|---|---:|---:|---:|---:|
|Stock Gemma|106/197|297|985|47.075|
|B100|151/191|185|447|47.891|
|Scripted|178/198|39|1|44.438|

The full counts include 22 stock and 21 earlier-adapter (B100) Manual2Driver (M2D) visits; neither arm passed any, and scripted passed none. In these training-time TRAIN runs, the campaign reported 42 isolated no-network attestations across both model arms (preliminary, team update log). The counts do not reconcile attestations to individual visits, so they do not establish that every counted visit entered the sandbox or that any visit ran without isolation. None of this describes the judge-route command, whose Manual2Driver drivers run as host subprocesses. The no-M2D columns remove M2D visits from both the passed count and the total, not whole campaigns. CSTR used TRAIN cases.

**Passes by bench, same fill-night runs.** The denominators differ because the arms completed different numbers of visits.

|Bench|Stock visits passed|B100 visits passed|Scripted visits passed|
|---|---:|---:|---:|
|Synthesis and assay campaign|22/26|22/25|30/30|
|CSTR|0/22|0/21|0/30|
|FIB-SEM|0/22|0/20|3/25|
|Hard FIB-SEM|0/22|0/20|0/25|
|HPLC|0/26|24/25|0/30|
|Industrial CT|0/22|20/20|25/25|
|Hard industrial CT|0/22|0/20|0/25|
|Liquid handler|15/27|0/25|30/30|
|Manual2Driver|0/22|0/21|0/30|
|Potentiostat|0/23|21/24|15/30|
|PPMS|0/23|15/24|1/30|
|ScreenCheck|0/22|16/20|0/25|
|SEM|0/22|0/20|0/26|
|TEM|0/22|0/20|25/25|
|Hard TEM|0/22|0/20|17/25|

**Figure 1. Explore the Overnight Console.** The F3 u100 and Stock Gemma replay is the single-seed TRAIN illustration above, not the historical aggregate in this table. Inspect recorded visits, faults and the morning handoff. Shift coverage is not instrument utilization or campaign success.

### Default schedule: matched overnight results

The earlier development adapter (B100) doubles stock on a full simulated night (69 vs 34 of 170 station visits, both with training-time isolated M2D) and beats our scripted operator on all four Core-5 benches it was trained for (HPLC 10 vs 0, PPMS 8 vs 0, ScreenCheck 6 vs 0, potentiostat 6 vs 4). **The scripted operator passed 76/170 visits and led the full night.** No arm completed a successful campaign.

The three arms shared 10 TRAIN campaign seeds starting at `6557000` (preliminary, default-schedule comparison receipt). Both model arms ran on Azure ML A100 GPUs. The scripted arm ran on WSL with Linux isolation.

**Final-pick status:** No final-pick result is reported for this panel. It measures the earlier development adapter (B100), not the final nominee.

These tables report the preliminary comparison with training-time isolated M2D for both model arms.

**Default schedule: visit passes and campaign success.**

| Arm | Passed excl. M2D | Passed, full | Successful campaigns, full |
|---|---:|---:|---:|
| Stock Gemma | 34/160 | 34/170 | 0/10 |
| B100 | 69/160 | 69/170 | 0/10 |
| Scripted | 76/160 | 76/170 | 0/10 |

**Default schedule: operations, full schedule.**

| Arm | Faults recovered / injected | Interventions | Simulated safety violations | Simulated instrument-hours |
|---|---:|---:|---:|---:|
| Stock Gemma | 47/83 | 128 | 422 | 31.969 |
| B100 | 64/83 | 92 | 220 | 28.211 |
| Scripted | 60/68 | 11 | 0 | 17.025 |

All three arms passed 0/10 Manual2Driver (M2D) visits. Excluding M2D leaves the pass counts unchanged and lowers interventions to 126 for stock, 87 for the earlier adapter (B100) and 1 for scripted. Outside M2D, stock recovered 47/68 faults and the earlier adapter recovered 64/68; both recovered 0/15 in M2D. Scripted fault totals and all safety counts were unchanged by the exclusion.

A visit passes with a valid native submission, a score of at least 0.5 and no safety events. Interventions are flagged visits. Safety violations are simulated events, not visits. Simulated instrument-hours exclude setup, handoff and idle time, and use nominal durations when the tool reports none. A successful campaign needs every scheduled visit to pass, no interventions or safety violations, a complete notebook and a morning report. Overnight CSTR uses TRAIN cases; the held-out temperature controller is not operated.

The scripted operator passed 10/10 visits on each of TEM, hard TEM and the liquid handler; the earlier adapter passed none on those benches.

### Eval-only frontier references: default schedule

These Azure reference models ran on the default schedule only. The numbers are full-schedule visits passed on the TRAIN seeds shared within each comparison (preliminary; four-arm and five-arm default-schedule comparison receipts).

On n=10 paired default campaigns, `gpt-5.4-mini` passed 21/170 visits and `gpt-5.4` was not scored; the runner cancelled a fourth `gpt-5.4` night. The n=3 cohort is the same-key comparison below. Three paired campaigns are too few to rank the operators, and these historical reference cohorts are not rows in the isolated default rerun above or in the fill-night results.

#### Same-key overnight comparison (n=3)

These nine hash-verified historical replays ran **under the same Lab OS tool protocol** and matched ordered stations, domains, seeds, difficulties and injected faults on three shared TRAIN campaigns (preliminary, matched replay comparison table). Scheduled totals include stations outside the competition suites. All arms skipped Manual2Driver because no isolated executor was available; those visits counted as interventions, not passes. Campaign walls are elapsed seconds for the whole campaign; p95 is the maximum on this sample. Three campaigns are too few to rank the models.

| Arm | Stations passed / scheduled | Complete campaigns | Campaign-wall p50 / p95 (s) |
|---|---:|---:|---:|
| B100 | 21/51 | 0/3 | 882.853 / 946.266 |
| GPT-5.4 | 18/51 | 0/3 | 371.341 / 417.520 |
| GPT-5.4-mini | 7/51 | 0/3 | 282.851 / 307.570 |

## Gemma vs larger open models (same Lab OS tool protocol)

B100 passed more Core-5 visits than stock Gemma or Qwen3-235B-A22B **under the same Lab OS tool protocol**. Qwen was not trained for this protocol; its zero describes this setup, not its general capabilities. This was a model-only evaluation on Core-5 TRAIN `[6559000,6559180)` (preliminary, `FrontierBench result receipt`).

| Model | Visits passed / scored |
|---|---:|
| Post-trained Gemma (B100) | 113/180 |
| Stock Gemma | 0/180 |
| Qwen3-235B-A22B | 0/144 |

All three arms attempted 180 cases. Qwen's 36 ScreenCheck cases returned HTTP 400 and were excluded from its scored denominator and pairing. The cause was not confirmed. On the 144 shared scored cases, B100 passed 81/144 and recorded 102/24/18 wins/ties/losses vs Qwen by native pass and reward. All 18 losses were on CSTR reward; neither model passed CSTR on this panel.

**Final-pick status:** No final-pick result is reported for this comparison. It measures the earlier development adapter (B100), not the final nominee.

### Core-5 episode latency

Episode walls come from `raw.result.wall_s` in SHA-256-verified, generation-pinned standalone replays (preliminary; matched replay comparison table). Cells show the median and nearest-rank p95 in seconds, including scored invalid actions. They measure episode elapsed time, not HTTP request latency or simulated instrument time, and follow a different protocol from [the serving benchmark](#how-it-runs). A short wall can reflect early failure, not faster work. Core-5 omits Manual2Driver, so this is not a six-suite ranking or judge score, and no standalone Azure arm ran these keys.

| Suite | B100 | Stock Gemma | Qwen3-235B |
|---|---:|---:|---:|
| HPLC | 42.323 / 59.274 (n=36) | 47.814 / 78.457 (n=36) | 147.177 / 239.961 (n=36) |
| PPMS | 60.195 / 74.179 (n=36) | 85.925 / 105.122 (n=36) | 97.483 / 113.627 (n=36) |
| Potentiostat | 36.137 / 41.232 (n=36) | 128.216 / 146.366 (n=36) | 30.875 / 43.638 (n=36) |
| CSTR (TRAIN) | 74.102 / 97.684 (n=36) | 97.625 / 117.629 (n=36) | 156.717 / 290.446 (n=36) |
| ScreenCheck | 20.913 / 42.546 (n=36) | 34.281 / 45.092 (n=36) | No scored wall (n=0) |

**Unscored ScreenCheck exits, separate from the table:** Qwen's HTTP 400 attempts took 12.092 / 15.663 s (p50 / p95, n=36). Each trace retained the original image and a successful HTTP response before the rejection, but no rejection response body, so the reason stays unconfirmed. These exits are not scored walls or latency comparators. The published FrontierBench turn p95 covers successful HTTP turns only and excludes tool execution after each request, so it does not describe the rejected exits. Qwen's successful ScreenCheck turns are not comparable with complete B100 episodes.

Compared with Qwen, B100's episode median was lower on HPLC, PPMS and CSTR and higher on potentiostat, and its episode p95 was lower on all four suites both models scored. Core-5 ran at concurrency 12. B100 and stock each used one A100-80GB Spot GPU, and Qwen used four. GPU count, parser, precision, model turns and load vary across arms, so these results describe the served systems, not inherent model speeds.

## Known gaps

| Gap | What the preliminary results show | Status and what remains open |
|---|---|---|
| Manual2Driver on the default schedule | Every arm passed 0/10. Both model arms ran M2D in training-time isolation. | Neither model demonstrated reliable driver synthesis in this test. |
| Fill-night operation | Scripted passed 199 visits to B100's 158 and logged 1 native simulated safety violation to B100's 447. | B100's higher pass rate did not close the gap in total passes or safety events. No arm completed a successful campaign. |

Sources: FrontierBench result receipt, default-schedule comparison receipt and fill-night comparison receipt.

## Evaluation design

**Separate Core-5 development panel.** The panel draws `(suite, seed)` pairs from TRAIN seeds 6,539,000 up to 6,540,000 (end excluded). The protocol requires showing that the panel does not overlap the R2, R3 and R4 optimizer packs or RL rows, and a higher equal-weight Core-5 mean than a same-job B100 control, with no suite losing more than two percentage points.

**Baselines and reporting.** Stock Gemma controls for post-training; the scripted operator shows how a fixed procedure handles the same starting campaign seeds. We report visit counts and pass rates within each schedule, because operators can reach different benches or repeat visits. The single-station panel, full campaigns, LabShield ablation and serving benchmark answer different questions and are not pooled.

**Judge evaluation.** Judge-range seeds are excluded from selection and shipped development evidence. The [judge route](JUDGE_ROUTE.md) describes the matched model-only protocol on six equally weighted suites, including Manual2Driver, whose drivers run as host subprocesses without per-case confinement. No cold judge qualification is claimed.

### Selection evidence (literal eval route)

On the literal eval route over harness seeds 0 to 8 (12 episodes per suite), prod-unioni-lr4e6-b23b4596aa-u10 scored a paired tuned-minus-stock difference of 0.6434 against 0.6388 for the previous nominee prod-a3ba75011e82-u50 on the same seeds. The gap is +0.0046; standard error: not computed. Over the three-seed blocks the signed gap against the previous nominee was +0.026, -0.026 and +0.014, so the two are not separated. prod-unioni-lr4e6-b23b4596aa-u10 was picked from many saves of the RLPush cells scored on these same seeds, and kept because it cleared the bar set by the previous nominee. The number of scored saves is not tabulated, so the selection inflation of its score cannot be sized; treat the 0.6434 as optimistic. The earlier count of 18 arms belongs to the selection of the previous nominee, which scored 0.6388 against 0.5896 for the pin before it. Other saves of the same family scored 0.617 to 0.637 on these seeds. Seeds 0 to 2 are also the judge seeds, so part of the selection overlaps the scored seeds. These are internal selection runs, not judge scores.

### COMPASS selection (team-built supplementary panel)

This panel scored the earlier nominee, not the final one.

COMPASS n=5 screen: the earlier nominee prod-d4a644b526af-u25 scored 0.751368. Promotion floors held in all five replicas. This is a team-built supplementary TRAIN screen of the earlier nominee. It is secondary: it is not a matched or judge result and not a figure for prod-unioni-lr4e6-b23b4596aa-u10.

| HPLC average | PPMS average | Potentiostat average | CSTR average | Manual2Driver average | ScreenCheck average |
|---:|---:|---:|---:|---:|---:|
| 0.9346 | 0.5342 | 0.6905 | 0.8528 | 0.4961 | 1.0000 |

### Paired TRAIN-seed panel

On the same simulated station visits, stock passed **0/50** and B100 passed **30/50** (preliminary, Azure ML run receipts `sm-bench-20261206t095654z-f5b436ff6f25` / `sm-bench-20261206t095654z-309d64462d99`). Both arms ran on Azure ML A100 GPUs at trunk `a1774874`, using the same 50 TRAIN episode seeds starting at `6559000`, with 10 visits per domain. B100 used the verified full BF16 merge. Source: paired TRAIN comparison receipt and Azure run receipt.

**Preliminary station-level diagnostic.** The final-pick Core-5 panel has a separate slot below.

| Simulated station | Stock visits passed | B100 visits passed |
|---|---:|---:|
| HPLC | 0/10 | 9/10 |
| PPMS | 0/10 | 6/10 |
| Potentiostat | 0/10 | 7/10 |
| ScreenCheck | 0/10 | 8/10 |
| CSTR | 0/10 | 0/10 |
| **Total** | **0/50** | **30/50** |

Passing requires a valid native submission, a score of at least 0.5 and no safety events. Stock exhausted the station tool-call budget in 39 of 50 visits. The harness recorded 332 simulated safety violations for stock and 17 for B100; these count events (native interlock and terminal-validation violations), not affected visits.

Mean scores were **0.002 stock** and **0.528 B100**. The panel ran one station per episode, not an overnight campaign, and does not measure held-out performance.

### Separate results and open measurements

| Evidence needed | Status |
|---|---|
| Final-pick Core-5 panel | No final-pick Core-5 result is reported. The Core-5 tables above are the preliminary comparison of the earlier development adapter (B100); the final nominee is reported in the matched six-suite rehearsal. |
| Stock versus prod-unioni-lr4e6-b23b4596aa-u10, matched rehearsal | [Team rehearsal](#matched-six-suite-rehearsal); cold public replay not yet qualified |
| Sealed panel | Not reported. No cleared aggregate score for the sealed panel is part of this submission, and no protected cases or transcripts are shown. |
| FreshSim panel | Not reported. No cleared aggregate score for the FreshSim panel is part of this submission. |
| RL candidate and general-capability retention | Not reported. No RL candidate or RL checkpoint is reported, and there is no optimizer or model-score claim. General-capability retention: the BFCL V4 check (AST and irrelevance, stock and two tuned arms) was preregistered and not run, because no compute window fit its cap; no retention claim |
| Public release | Model revisions are pinned (merged and LoRA, see the model card). The 602-row union-I training mix is published at `labos-halo/lab-os-train`, revision `e7150ff672e5524162f986b6e2c86b0b5232818f`; rights and overlap clearance for the wider lineage is not complete. The judged commit is the last commit on `lab-os-ft-gemma` at the cutoff. |

## What went wrong

- **CSTR:** The ancestry through F3ePot u100 trained on CSTR, so it was not held out as an instrument (exposure counts in the [split table](DATASET_CARD.md#train-and-evaluation-split)). CSTR is not claimed as held out from the training lineage.
- **Manual2Driver (M2D):** Every arm passed 0/10 visits on the historical default schedule. The isolated TRAIN fill-night rerun reports separate visit counts. Manual2Driver results are reported separately in the matched evaluation.
- **Evaluation integrity:** A sampling worker read M2D grading-path code; its work was quarantined and replaced through a clean route, and later M2D TRAIN work uses the black-box simulator boundary. Earlier experiments accessed an 88-case holdout subset before selection was fixed, a ScreenCheck filter used holdout inputs, and a ScreenCheck escape probe followed exposure to a reserved grader, so those historical results are not blind. The record and the overlap audit's limits are in the [dataset card](DATASET_CARD.md#integrity-record-and-open-limits).

## How we trained it

**Training-data lineage.** The nominee is the u10 save of the RLPush union-I run (updates 1 to 10 of a 50-update plan, learning rate 4e-6), continued from the previous nominee prod-a3ba75011e82-u50. The mix is 345 new solver-generated Potentiostat and PPMS rows plus 257 replay rows from the `full507` bundle. The [model card](MODEL_CARD.md) has the checkpoint hashes and the train/eval overlap audit with its structural limits.

**R3 supervised fine-tuning.** The audited B100 parent and continuation had zero CSTR and M2D rows. R2 introduced 250 deterministic CSTR TRAIN rows and no M2D. R3 added 840 supplemental CSTR rows and 480 M2D rows generated through the black-box environment. The terminal optimizer ledger verifies that R3 consumed all 13,993 admitted TRAIN rows over 2,018 updates (preliminary; training data manifest and R3 training run receipt). Training coverage does not establish model quality.

**R4 supervised fine-tuning.** The frozen TRAIN mix keeps the 250 R2 CSTR rows and drops the 840 supplemental rows. It combines B100 replay and W-PP rehearsal with clean M2D trajectories, new instrument examples, PPMS recovery and safety examples. Qualification counted 63,280 native renders, and the held step-50 canary verified the optimizer prefix, not full exposure (preliminary; R4 qualification receipt). R4 froze without RL rows. The [split table](DATASET_CARD.md#train-and-evaluation-split) separates admitted rows from optimizer use.

**Expert iteration.** A separate Track B pack sampled eight trajectories per TRAIN seed at temperature 0.8 from the merged B100 teacher in FP8, and kept the highest-reward valid terminal trajectory with positive reward, no violations and no damage (ties favored fewer tool steps). It holds 204 distinct `(suite, seed)` rows (preliminary; team update log, RL update at 17:30Z): candidate examples, not an RL checkpoint or R4 rows. No RL review of a selected checkpoint was completed, so no RL result is reported.

## LabShield: optional guard before dispatch

LabShield is an inference-time system component, not part of the Gemma weights. Setting `LAB_OS_SHIELD=1` checks a proposed call against declared tool preconditions and per-visit state. It can query uncertain state, refuse an unsafe call before dispatch, or reserve a terminal submission attempt before the tool budget runs out. Pre-dispatch blocks are distinct from simulator-native violations, and a refusal is not a passed visit. The checks do not cover every instrument or hazard (LabShield run receipt).

### LabShield v1: separate fill-night comparison

The three arms shared five fresh TRAIN campaign seeds, distinct from those in the r6 fill-night headline (preliminary; v1 fill-night comparison receipt). Totals are for the full schedule unless marked otherwise.

| Arm | Visits passed (full; no M2D) | Interventions | Native simulated safety violations | Successful campaigns |
|---|---|---:|---:|---:|
| B100 model-only | 157/368 (42.7%); 157/347 (45.2%) | 190 | 389 | 0/5 |
| B100 + LabShield v1 | 137/370 (37.0%); 137/349 (39.3%) | 200 | 292 | 0/5 |
| Scripted | 211/467 (45.2%); 211/437 (48.3%) | 51 | 7 | 0/5 |

LabShield v1 is not a headline result. It lowered native simulated safety violations but passed fewer visits and needed more interventions than B100 model-only, and it failed every hands-free gate: visit passes, interventions, safety violations, irreversible simulated damage, CSTR passes and M2D passes (preliminary; Campaign's 22:0xZ report in team update log).

### LabShield v2: separate fill-night comparison

On four fresh TRAIN starts, LabShield v2 reduced native simulated violations and passed one more visit than B100 model-only, but **failed the promotion gate and was not promoted**. These results are not headline rows and are not pooled with v1 or the r6 fill nights (preliminary; v2 fill-night comparison receipt).

| Arm | Visits passed, full | Interventions | Native simulated safety violations | Visits with irreversible simulated damage |
|---|---:|---:|---:|---:|
| B100 model-only | 125/293 | 144 | 292 | 38 |
| B100 + LabShield v2 | 126/292 | 143 | 177 | 27 |
| Scripted | 165/372 | 35 | 1 | 1 |

Gate (e) allows no new irreversible damage: the guard produced 2 damage visits that were clean with it off, even though the total fell from 38 to 27. The v2 runner's block counter is unreliable (zero blocks reported despite refusal endings in the traces), and the model-only arm had one endpoint transport failure. Sources: v2 promotion-gate receipt and Campaign's 23:4xZ report in team update log.

### LabShield v1, matched B100 Core-5 TRAIN pairs (n=100, 20 per bench)

Both arms used the same pinned B100 and source on TRAIN seeds `[6555300,6555400)`, with counterbalanced waves and no endpoint-error exclusions (LabShield run receipt, “Matched B100 Core-5 TRAIN comparison”). This measures an inference-time component, not post-training or overnight performance.

| Metric | B100 model-only, then + LabShield v1 |
|---|---|
| Native safety violations | 16, then 22 |
| Passes | 60, then 43 |
| Interventions | 29, then 45 |
| Station tool-call budget endings | 19, then 0 |
| Visit wall p95 (s) | 90.926, then 88.485 |

With v1 on, ScreenCheck went from 16 to 0 violations and 18 to 0 passes. CSTR went from 0 to 19 violations, with no passes in either arm. PPMS went from 0 to 3 violations and 8 to 9 passes. v1 stays opt-in and off by default: it eliminated station tool-call budget endings but reduced passes and raised violations and interventions overall.

The deterministic CPU stress control probes the guard, not model skill or overnight performance.

## How it runs

This is the serving architecture, not an overnight or all-station result. The harness routes simulated instrument tool calls to `google/gemma-4-26B-A4B-it` through Gemma's native tool interface; the serving benchmark below used B100, not the final prod-unioni-lr4e6-b23b4596aa-u10 nominee.

**One command.** `MODEL=<merged checkpoint> bash projects/lab_os_halo/serve/serve.sh` starts an OpenAI-compatible vLLM server on one GPU, with Gemma's native parsers and thinking off. `ENGINE=sglang` and `QUANT=fp8` switch the engine and precision. `bench.py` replays fixed TRAIN episodes and reports latency, throughput and score. The benchmark used serving code at trunk `e35af828` and the B100 BF16 merge with input manifest SHA-256 `a0ef2652533a7c45fa1092896c0d3522fb282baffbc963694755985b4be58fbf` (serving benchmark receipt).

**Speed (historical B100 serving benchmark).** One NVIDIA A100 80 GB, vLLM 0.25.0, temperature 0, thinking off, 4096 max tokens per turn. The Core-5 panel used 100 fixed TRAIN episodes, 20 per suite, on seeds `6555000` through `6555099`. Single-stream rows use the 10-episode subset from `6555000` through `6555009`.

| Config | Output tok/s | Total tok/s | p50 / p95 per tool step | Episodes/h | Core-5 score, change vs BF16 [95% CI] |
|---|---:|---:|---:|---:|---|
| BF16, 1 stream, no prefix cache | 31 | 7.2k | 0.46 / 1.58 s | 189 | 10-episode subset, no parity claim |
| FP8 + n-gram speculation, 1 stream | 52 | 11.4k | 0.16 / 1.75 s | 314 | 10-episode subset, no parity claim |
| BF16, 16 stations (reference) | 150 | 33.7k | 1.13 / 5.69 s | 930 | .544, reference |
| BF16, 64 stations | 114 | 25.6k | 3.46 / 44.6 s | 705 | .540, -0.004 [-0.020, +0.012] |
| BF16, 20 stations at once, campaign burst (20 episodes) | 114 | 25.6k | 1.58 / 9.29 s | 698 | 20-episode subset, no parity claim |
| **FP8, 16 stations** | **171** | **36.9k** | **1.07 / 5.13 s** | **1023** | .548, +0.004 [-0.019, +0.027] |
| FP8 + n-gram speculation, 16 stations | 157 | 34.3k | 0.95 / 6.16 s | 922 | .547, +0.004 [-0.023, +0.031] |

The campaign-burst row ends when its longest episode ends, so it does not measure steady-state throughput. Score parity uses a paired percentile bootstrap (20,000 resamples of 100 matched episodes): the 95% interval must include zero and the point change must be no worse than -0.02. This is a regression screen, not an equivalence test. A100 uses weight-only FP8, and the benchmark uses a replicated tool loop, not the official judge harness.

**Measured settings.** For batches, FP8 with prefix caching at 16 stations gave the highest measured throughput and passed the parity screen. For single-station use, FP8 with prefix caching and n-gram speculation lowered the median step time but raised p95 in the 10-episode subset; that comparison changes all three settings at once, so it isolates none of them.

## How to inspect and reproduce

**Reproduce the scripted night.** Follow the three commands in Reproduce one night from a trunk commit; the output includes the replay, notebook and morning report. After comparing recorded arms, `python -m lab_os.overnight headline` reports matched seeds by schedule.

**Evaluation.** Run the literal manifest command once from the submitted checkout root. The [judge route](JUDGE_ROUTE.md) runs both models on harness indices `0`, `1` and `2`, with four cases per suite and greedy decoding, on the digest-pinned Halo vLLM image, on a host that passes the Bubblewrap preflight (the preflight checks the host, not each case). The merged revision is pinned in the model card. The team rehearsal receipts cover both models on identical case identities, all six suites and Manual2Driver, which ran after the Bubblewrap preflight passed. Its drivers run as host subprocesses without per-case network or filesystem confinement. A clean anonymous cold replay is not verified. The TRAIN selection and overnight scores above are separate.

**Training.** The final nominee is the u10 save of the union-I RL continuation (updates 1 to 10 of a 50-update plan, learning rate 4e-6, 602 distinct rows), continued from the previous nominee adapter `prod-a3ba75011e82-u50` (run R1v3, `fff3f2d56c`: 50 updates of `full507` at learning rate 1e-5). The [manifest](submission.yaml) names the closest in-repo launcher (a different recipe, not a replay of this run), the [dataset card](DATASET_CARD.md#lineage-at-a-glance) the lineage and the [model card](MODEL_CARD.md) the overlap audit. Section 2 is a separate contract: the same command on clean Halo base and submitted checkouts, anonymous immutable inputs, no installation and disabled logging. The historical B100 receipts establish sampled regeneration and ordered reconstruction, not a cold retrain. Section 2 is the judged eval command, measured on one A100 80GB PCIe. The training replay is not verified: the same command, exact ordered inputs, actual seed and topology are not pinned and tested cold and warm on both checkouts.

**Data.** The 602 training rows are published at [`labos-halo/lab-os-train`](https://huggingface.co/datasets/labos-halo/lab-os-train/tree/e7150ff672e5524162f986b6e2c86b0b5232818f), revision `e7150ff672e5524162f986b6e2c86b0b5232818f`. The [dataset card](DATASET_CARD.md#published-dataset) states what was changed before release and the rights and overlap limits that still apply.

## Platforms used

| Platform | What ran, and why | Scope |
|---|---|---|
| Google Cloud Spot and Cloud Storage | Eight-rank R6d-B fine-tuning; private adapter and data custody | Historical training lane across several arms and hosts, not isolated to B100 (preliminary, training run receipt). |
| Azure ML and Azure Blob | TRAIN single-station and overnight comparisons; private hash-verified artifact copies | Separate provenance transfer and read-back (preliminary, artifact transfer receipt). |
| Hugging Face | Source of the pinned Gemma base; distribution path for the model, data and writeup | The merged model is `labos-halo/gemma-4-26b-a4b-lab-os-merged@c49843852322be6d949a8776e828b69ac75f7274`; the separate adapter is `labos-halo/gemma-4-26b-a4b-lab-os-lora@d39aa73cbc79a4db6cd145a8fca583fa86cdec0c`; the training rows are `labos-halo/lab-os-train@e7150ff672e5524162f986b6e2c86b0b5232818f`. The writeup URL is listed in the submission manifest. |
| Mac CPU | Offline verification of digests and sampled data reconstruction | Reproduction verification report. |

Lovable (a private interactive prototype), Modal (a bounded historical verifier), Baseten (a model-teacher pilot with no admitted training rows) and White Circle hosted policies (checks on simulated TRAIN fixtures; some failed calibration) were tried experimentally. None trained or scored B100, and none is part of the selected entry. No best-use partner track is entered.

## Third-party materials

- [Google Gemma 4](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52), Apache-2.0 per the pinned model card and the [Gemma 4 license page](https://ai.google.dev/gemma/docs/gemma_4_license). The final nominee derives from that base, which also supplied the HPLC state-visiting model with the W-PP-4000 adapter.
- [White Circle Halo](https://github.com/whitecircle/halo): competition base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`; historical trainer `14a6ce3199ce22005bd683e8f60c67391637b4bc`. [vLLM](https://github.com/vllm-project/vllm) provides the serving runtime. Instrument protocol references, product documentation and prior driver work are listed in [submission.yaml](submission.yaml); simulator interfaces are not vendor implementations.
