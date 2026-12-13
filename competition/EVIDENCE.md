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

All five runs matched the same case identities in both arms at harness indices `0`, `1` and `2`, with four cases in each of six suites per arm and index. All five runs reuse the same public cases at harness indices 0 to 2 that we used for checkpoint selection. They measure repeatability on those cases, not performance on fresh judge cases. We average cases within each suite, then give each seed, suite and run equal weight. Means and differences are rounded after calculation. Removing ScreenCheck leaves the same five runs at **0.021066 stock, 0.635758 tuned, +0.614693**, using equal weight across the other five suites.

The two earlier rehearsals took 3,073 s and 3,033 s for the full paired commands; judge-hardware timing was not measured. The [third public-tree summary](results/PUBLIC-TREE-RERUN-3.json) records 144 outcomes, including six stock model failures scored zero. It was recorded on `f78609b8`, not `dc2f322e`, which has identical evaluator entrypoints and runtime bytes. None of the five runs was scored by judges.

## Selection, training and integrity

On the selection panel using harness indices `0` through `8`, the submitted save's paired gain was 0.6434 versus 0.6388 for the previous nominee. The difference between candidates changed sign across the three blocks: +0.026, −0.026 and +0.014. This does not establish a ranking. Selection used every public case in the reported reruns and screened multiple saves, so repetition on the headline cases cannot remove selection bias.

The pinned parent LoRA was trained on one A100 80 GB in Azure ML for 50 updates at `1e-5` using 550 placements from 507 distinct rows. The final stage restored only the adapter weights and used a fresh optimizer, a constant `4e-6` learning rate with no warmup, microbatch size one and gradient accumulation of 14. Trainer and data seeds were `6530000` and `6530001`. The selected save had seen 140 of the 700 scheduled placements; the historical final-stage job completed the whole schedule. See the [exact recipe](../projects/lab_os_halo/train/halo/union_i/recipe.json), [portable training route](../projects/lab_os_halo/train/halo/README.md), and the [pinned dataset revision](https://huggingface.co/datasets/labos-halo/lab-os-train/tree/e7150ff672e5524162f986b6e2c86b0b5232818f). The dataset card documents access and rights; a revision pin is not a redistribution grant.

The [dataset integrity record](DATASET_CARD.md#integrity-record-and-open-limits) covers prior exposure, quarantined work and the limits of row checks.

- We quarantined a sampler after a worker read Manual2Driver grading code, and the documented training chain did not use that sampler or its outputs.
- A separate dependency check exposed Manual2Driver imports and text but no evaluation cases, and its records show no Manual2Driver training inputs produced from the check.
- A search during Manual2Driver development surfaced evaluation references, and we treated the resulting 480 examples as exposed and excluded them from the documented training chain. The worker also read part of a diagnostic; whether it influenced the excluded pool is unknown. In separate teacher work, a search returned protected path snippets after implementation; the record reports no source file opened and no use of those snippets.
- We scored early experiments on 88 cases from our own reserved set before fixing the selection rule, and while none of those tuned checkpoints is an ancestor of the submitted model, we cannot rule out an indirect effect on an earlier training decision.
- An earlier model in the training chain used a dataset containing ScreenCheck examples designed after reviewing a reserved-case grader, but the records do not show which of those examples reached the checkpoint we inherited. An independent historical filter used holdout inputs; whether its outputs entered the selected chain is unknown. No final replay row is bound to a changed example.
- We chose the checkpoint using public evaluation seeds that include the three used in the reported reruns, so those reruns measure repeatability on reused cases rather than performance on unseen cases.

These are scoped lineage findings, not organizer clearance. Shared templates and unresolved seedless rows prevent a finding of independence. Protected case identities and transcripts are not release data. The judge route launches Manual2Driver host subprocesses without per-case filesystem or network confinement.

## Simulated protocol applications

The [connector check](../projects/lab_os_halo/connectors/README.md) replayed 30 input sequences across six simulated instrument paths. The 339 actions produced 422,989 bytes of outputs matching the direct harness byte for byte. The [numerical checks](../projects/lab_os_halo/connectors/VALIDATION.md) compare the implementations with reactor, separation and electrochemistry reference calculations. Neither test compares with a physical instrument. The [efficiency note](../projects/lab_os_halo/submission/EFFICIENCY.md) reports dependency setup and replay-site build separately from evaluation.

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

### Gemma vs larger open models (same Lab OS tool protocol)

On five development suites, B100 passed 113/180 and stock Gemma passed 0/180. Qwen3-235B-A22B passed 0/144 scored cases: 36 ScreenCheck requests returned HTTP 400 and were excluded from its denominator. The model was not trained for this tool protocol. A separate default-schedule replay on three shared development campaigns compared B100 (21/51 passes), GPT-5.4 (18/51) and GPT-5.4-mini (7/51); all arms skipped Manual2Driver. The small, historical cohorts and protocol differences do not support a broad model ranking. Source: historical reference and Core-5 cohorts in the [results ledger](results/RESULTS.yaml).

## LabShield: optional guard before dispatch

LabShield checks proposed calls against declared preconditions before dispatch. It may check uncertain state or refuse a call. A refusal is not a pass, and LabShield is not part of the weights or enabled in the headline runs. These are simulation results, not evidence of physical safety. Source: guard cohorts in the [results ledger](results/RESULTS.yaml).

### LabShield v1: separate fill-night comparison

Native simulated violations fell from 389 to 292, but the model passed fewer visits and required more interventions.

### LabShield v2: separate fill-night comparison

Native simulated violations fell from 292 to 177, but the guard introduced irreversible simulated damage in two visits that were clean with the guard off. It did not meet the promotion criteria.

## How it runs

The [serving script](../projects/lab_os_halo/serve/serve.sh) exposes Gemma's native tool interface through vLLM. In a historical B100 benchmark using one A100 80 GB, vLLM 0.25.0, and 16 parallel simulated stations, FP8 with prefix caching processed 1,023 episodes per hour versus 930 for the BF16 reference. The score difference was +0.004 (paired 95% interval −0.019 to +0.027). This was a replicated tool loop, not the judge harness, and did not measure the selected model. Source: serving cohort in the [results ledger](results/RESULTS.yaml).
