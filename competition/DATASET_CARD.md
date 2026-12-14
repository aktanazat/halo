---
language: en
license: other
task_categories:
  - text-generation
tags:
  - simulation
  - instrument-control
  - tool-use
  - synthetic
---

# Lab OS dataset card: prod-unioni-lr4e6-b23b4596aa-u10 TRAIN

All instruments, data and replays are simulated. No real hardware was used.

**Result:** Paired gain +0.665022; tuned 0.682576 versus stock 0.017555 across six simulated suites.\
**Runs:** Five matched team measurements, all reusing the public cases used for checkpoint selection.\
**Reproduce:** `python3 -B projects/lab_os_halo/submission/eval_command.py --seeds 3`  
**Caveat:** Selection reused harness seeds; Manual2Driver cases lack per-case filesystem and network isolation.  
**Evidence:** [Results](results/RESULTS.yaml) and [judge route](JUDGE_ROUTE.md).

This card documents the training data behind the final ft-gemma nominee, prepared for the White Circle Halo Competition. The 602 distinct rows are pinned at [`labos-halo/lab-os-train`](https://huggingface.co/datasets/labos-halo/lab-os-train/tree/e7150ff672e5524162f986b6e2c86b0b5232818f), revision `e7150ff672e5524162f986b6e2c86b0b5232818f` (see [Pinned dataset](#published-dataset)). The card gives the sealed mixes, their hashes, the audits that cover them and the limits of those audits.

Base model: `google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.

<a id="published-dataset"></a>

## Pinned dataset and access

The 602 distinct rows of the union-I mix are pinned at [`labos-halo/lab-os-train`](https://huggingface.co/datasets/labos-halo/lab-os-train/tree/e7150ff672e5524162f986b6e2c86b0b5232818f), revision `e7150ff672e5524162f986b6e2c86b0b5232818f`. They fill 700 scheduled slots over 50 updates.

The pinned revision is publicly available on Hugging Face.

| Item | SHA-256 |
|---|---|
| Sealed original mix | `8ed8f332f54d7abdc5bd9cc82a873b9277726f0611e4b276bf8b20839e6d5619` |
| Pinned rows, concatenated in order | `f8d67b885770b09d23db42e2fcfff42f9b3bcde5199abced5c27ea2cd83233f7` |

All 602 rows are retained. Only the `source` field of 50 CSTR rows was replaced with `<internal>`. A CPU audit found that all 700 scheduled placements render token-identically under the pinned preprocessing. That checks the model-facing inputs, not training replay, gradients, weights or scores. The dataset's provenance note gives the reconstruction rule and release checks. The rights, overlap and lineage limits below still apply.

### Continuation row audit

1. **Choose a population.** For the full continuation, use zero-based positions 0 to 601 in the [pinned train Parquet](https://huggingface.co/datasets/labos-halo/lab-os-train/blob/e7150ff672e5524162f986b6e2c86b0b5232818f/data/train-00000-of-00001.parquet), in file order. For rows used through the submitted checkpoint at update 10, take the distinct `row_index` values from `placements` with `update <= 10` in the [pinned placement plan](https://github.com/aktanazat/halo/blob/67841b284bc714fbbb0f26030036f9a8172720dc/projects/lab_os_halo/train/halo/union_i/plan.public.json): 135 positions, not 140 placements.
2. **Draw and inspect.** Sort the chosen positions, then draw 100 uniformly without replacement with `random.Random(audit_seed).sample(positions, 100)`. Record the population and audit seed. Inspect the `released_row` column at the sampled Parquet positions.

All 345 new rows matched in simulator replay. That check did not cover the 257 inherited rows. The [writeup's continuation row audit](https://labos-halo-lab-os.static.hf.space/writeup.html#training-data-audit) links the recipe and cautions that review of these public rows cannot verify inherited provenance. See also the [mix and replay checks](#mix) and [inherited data, exclusions and rights](#reproduction-and-rights).

## Lineage at a glance

The nominee is one adapter, not a weight average. It descends through these saves (R6d-B u100 is called B100 below):

```text
W-PP u4000 -> R6d-B u100 (B100) -> F3 u300 -> F3r u80 -> F3e u100 -> F3ePot u100
  -> f3w2rftr6 u50 -> G2 u100 (`f27e2b4f`), 950-row mix
  -> prod-a3ba75011e82-u50                 R1v3 SFT: 50 updates on full507, learning rate 1e-5
                                           (previous nominee)
  -> prod-unioni-lr4e6-b23b4596aa-u10      Union-I SFT: save at update 10 of 50, learning rate 4e-6,
                                           union-I mix of 602 distinct rows (the nominee)
```

`full507` is the 507-row repair bundle: the shared 400-row TRAIN mix plus 107 Manual2Driver EI rows (mix SHA-256 `2fbc9929f29e71908f42e1e517d803d5123b3f795100813795535a55848c53f6`). The m2dsoup-w25 blend was a separate candidate, not a Union-I ancestor. The earlier nominee f3w2rftr6 u50 is in the lineage via G2. The [evidence appendix](EVIDENCE.md#compass-selection-team-built-supplementary-panel) reports the five-replica COMPASS TRAIN screen, which scores models, not dataset quality or matched judge results.

## What the rows teach

Each example pairs a simulated instrument state and task with assistant actions or completions: normal operation, fault handling, evidence collection, visual read-back, and decisions to recover or stop. They are not measurements or human expert demonstrations. The scripted ScreenCheck expert had privileged simulator frame metadata; the learned policy is evaluated on its provided observations, not that metadata.

## Nominee: union-I u10 (continuation of a3ba75011e82-u50)

The nominee is the u10 save of Union-I completion-only LoRA supervised fine-tuning (learning rate 4e-6, Azure ML compute). The run was submitted 2026-12-11T13:16:25Z and the u10 save was custodied at 14:03:45Z. At that save, 140 of 700 scheduled placements had run. The job went on to complete all 50 updates; later saves are not the nominee. Its parent, and the predecessor on record, is the `prod-a3ba75011e82-u50` adapter (SHA-256 `f237161cedf6c58b4aa3703479ce7306c0af0f343d3c054914f04c2aa97fc572`, 974,663,680 bytes). Provenance here comes from the Union-I seal and training receipts, not from the a3ba records.

| Artifact | SHA-256 |
|---|---|
| Adapter archive | `56e8ad151405e3ddf56fe5b98a8cbb523ecd25e0b8ec25c0eb15075904e221a9` |
| Applied update ledger (`exposures.jsonl`), the exact rows exposed through u10 | `887807044062cbfa6087982d4899fa94ad4109f83c5d7a31af2a744ce96eb07b` |
| Custody receipt (`custody.json`) | `9182cd26c0591e56206a6c1614322a6ee300d75e1bbcde77e00fdaebefeafd60` |
| Job launch record (union-I run) | `14715c20a8fd9e04f1080f0da520718a98032f1fa02d4424660f1b6fd173fe55` |
| Signed union-I seal | `59875e88a5cad7fef97c8147691787399a8cae91b70f9baac196fa5590ed3d4b` |
| Union-I mix | `8ed8f332f54d7abdc5bd9cc82a873b9277726f0611e4b276bf8b20839e6d5619` |
| Exposure plan | `306cd66b629f86dfe358b3be73f2d87e380d88c4e41347c134e5026000938e05` |
| Provenance | `79f2ff348c1e6f347d201b1162cedb59c6e5aad5355a7cc599cfbe60e84e917a` |
| Rendering proof | `b77e303fcac71dc7cc3d32e8c5f54aebac32dd96475f939390a7aa50bb32fd8c` |
| Row audit | `ad75fabdaca5cb23151432b6902d9d1923da47ef5a1d0897038ab929dfd1f4cb` |
| Independent audit | `d881387682aff2084afb2799231be4b604d592cd9eb8012971644d78ff444b26` |
| Runtime kit | `640bbcb7e04e461b47ef94dd3abfacd79472d0fa7de4d9e937c04b31518f7c5b` |
| SDK | `599994818438d6a84590a616b9e50661ef9de52b54273972ac63b4ed8f094fb4` |
| Base manifest | `e3899ded637f9207fe1c4625777ecd2efac2d179cbca2c94859a2eb4c30bce20` |
| Solver source pins for selecting the 345 new simulator rows | `8d91b8bd78718ccb5a1e9a5554d0fc243f152065c14c1bc56150115374bc76a4` |

Byte sizes and storage versions for these artifacts are in the [custody record](CUSTODY.md#nominee-union-i-u10).

### Mix

50 updates of 14 rows give 700 slots over 602 distinct rows. 98 replay rows are exposed twice, none twice within one update window. The replay fraction is 0.507.

| Component | Rows | Scheduled slots | Source |
|---|---:|---:|---|
| New Potentiostat | 207 | 207 | v13 deterministic-solver chunks |
| New PPMS | 138 | 138 | v13 deterministic-solver chunks |
| Replay Manual2Driver | 107 | 148 | `full507` bundle |
| Replay CSTR | 50 | 69 | `full507` bundle |
| Replay HPLC | 50 | 69 | `full507` bundle |
| Replay ScreenCheck | 50 | 69 | `full507` bundle |
| Total | 602 | 700 | |

The 345 new rows have seeds `7391105` to `8457098`. None is at or above 10,000,000 and none is in the held range 6,539,000 up to 6,540,000 (end excluded). Before selection, 414 v13 Potentiostat rows whose seed matched a new-row seed of the earlier packs A to H were dropped. The selected rows share no seed, item id or row hash with the ten earlier packs that were checked. No PPMS or Potentiostat replay rows are in the mix; the 257 replay rows are the `full507` rows described below.

**Authorship.** The producer attributes the 345 new rows to the deterministic solver in the v13 chunks, not to model rollouts. The row audit replayed every new row on the pinned simulator and every replay matched, but this does not establish authorship. The training runtime was a fork of the R6 V4 runtime with its own seal. The team reports that the historical rendering proof passed on the 602 rows, 98 extra repeats and saves 10 to 50. The row audit did not rerun that proof. A [separate CPU check](JUDGE_ROUTE.md#final-training-stage) compared the sealed and redacted inputs after preprocessing; it did not run training.

**Replay generation and selection.** Of the 257 inherited rows, 107 Manual2Driver rows came from Gemma rollouts with team LoRA overlays. The pool kept exact simulator successes, then removed near-duplicates. Of the 50 CSTR rows, 47 came from repeated greedy Gemma rollouts, retaining one completed, violation-free submit per qualifying seed; three came from scripted balance demonstrations. The 50 HPLC and 50 ScreenCheck rows came from the earlier heuristic, scripted and recovery sources listed below. These trajectories were fixed before the Union-I job. Simulator outcomes were used to verify or select examples, not as optimizer rewards.

**Structural checks on the 602 final-stage rows.**

- The 345 new rows are a byte-identical subset (plus a row id) of v13 chunk rows whose full drop passed its own audit (48,178 light and 10,196 heavy checks). 2,767 heavy checks passed on the proposal.
- All 602 rows were compared against 648 regenerated public eval items for harness seeds 0 to 8: 0 masked 13-gram hits on the full row and on user text, 0 seed matches, 0 hidden-parameter matches. 13,316 exact briefing-template matches and 60,456 unmasked 13-gram matches are informational, not gating: they are template text shared across prompts.
- A collision-by-replay check of the 507 `full507` rows and the 257 replay rows against the 345 new-row worlds found no match. One `full507` row is indeterminate because it carries no world-specific observation. The check calibrated on 30 own worlds and recovered 30.

**Limits.** The overlap check is structural. The 257 replay rows were not replayed in this audit; the earlier `full507` audit covers them. Potentiostat seeds in the `7391xxx` band are also used by unselected earlier-drop rows under different item ids. Seedless replay and teacher rows in the inherited lineage remain unresolved (counts in the lineage audit below).

## Training lineage

The R1v3 u50 adapter continued from G2 u100 (`f27e2b4f`). G2 continued from f3w2rftr6 u50, which descends from F3ePot u100, F3e, F3r, F3, R6d-B (B100) and W-PP. The pinned R1v3 checkpoint covers 50 updates in the executed run. Inherited stage counts describe packages, not unique episodes or optimizer exposures. The u10 nominee continued from R1v3 u50; its own mix is in the section above. Hub revisions for unpublished ancestors are pending.

| Stage | Packaged data | Archive SHA-256 |
|---|---|---|
| W-PP, parent stage | 134,774 TRAIN windows and 14,853 internal-test windows not used for training. Includes scripted C1 and ScreenCheck, clean and fault replays, and scripted experts. | `692d180d9e33f5d2924d58857ffd9f046aacd88787ba29422b0dc1dae3b95d78` |
| R6d-B, continuation | 8,882 rows including 5,453 reused W-PP anchors, 632 HPLC DAgger rows, 1,500 full HPLC episodes with clean-evidence submits and 1,297 post-warning HPLC prefixes. | `37404e683e32525377228f0b859a8c13176ecaeb5edde7323a87341b29830203` |

| R6d-B instrument | Packaged rows | Source breakdown |
|---|---:|---|
| HPLC | 4,464 | 1,035 W-PP anchors, 632 DAgger, 1,500 full episodes, 1,297 prefixes |
| PPMS | 1,440 | W-PP anchors; no PPMSBlitz rows |
| Potentiostat | 1,478 | W-PP anchors |
| ScreenCheck | 1,500 | W-PP anchors |
| CSTR and M2D | 0 | Neither appears in the audited B100 parent or continuation data |

R6d-B admission manifest SHA-256: `85bd9e497ab421f9ff7b65b8cc071a08e81ebbbcf8852b299ac4144a9afd21d2`. DAgger source manifest SHA-256: `2bff33f506feba8e13af55491638201bd24293e696ac602b1ac3340cdc8b435f`. For DAgger, the pinned Gemma with W-PP-4000 visited states, and the exporter kept matching model actions or supplied scripted corrections. Other identified B100 labels were scripted. No receipt binds another model teacher to B100.

### F3ePot u100

F3ePot u100 continued from F3e u100 (adapter SHA-256 `e720bf1db03a254531f8d16d23b4f01bf08776a590e9568e77169445dea149e0`) for 100 updates at learning rate `5e-6`, with a fresh optimizer and scheduler, on the scripted-Potentiostat TRAIN mix `0869751e`. No public Hub revision is pinned for it. The verified step-100 prefix receipt and applied ledger bind the checkpoint to the mix and exposure plan. Each object below is generation-pinned in private storage, with the URI withheld.

| Artifact | SHA-256 |
|---|---|
| Source-selection manifest | `55b399e585c83347f341644c8b6d4f8a31e1908f03a338ae4f0f428b6e6c163b` |
| Ordered TRAIN mix | `0869751e9e1107890797db08fd9046ccd3ffe326d8065d24be4518c3cf53cf99` |
| Ordered exposure plan | `6ffbdfbf0c10782fac87434c6df3ffeefe98add27aff70bdb3d69b081e46ba5f` |
| Recipe | `0bcd9ecceeecf9567637cf77a1d74fc7bcb39fcba12bf43ea129c5fbb00eb9ab` |
| Generator manifest | `e8b23255228de2ca4bf236828e27403e0c9dfe228f2db95f7ca3a047d77b2cf3` |
| Applied update ledger | `561eeeb682d1823fb28aeaa659feb488d52eacfcc901143c457f1c4d35fefcd2` |
| Verified u100 prefix | `e17c6181bef5899b8b63293524c105cc5840fb362cfee073455b035099613779` |

| Source and instrument | Rows in F3ePot mix | Applied exposures through u100 |
|---|---:|---:|
| Fresh Potentiostat teacher | 83 | 111 |
| Replay: CSTR (Teach3n) | 100 | 100 |
| Replay: HPLC | 100 | 100 |
| Replay: PPMS | 200 | 200 |
| Replay: potentiostat | 189 | 189 |
| Replay: ScreenCheck | 100 | 100 |
| **Total** | **772** | **800** |

The replay portion contributes 689 rows. The fresh scripted Potentiostat pack contributes 83 unique rows (111 applied slots, including 28 repeated target slots). These mix and exposure counts are not new episodes and must not be added to the W-PP and R6d-B package counts.

**Row audit: hard CLEAN, duplicate CLEAN, provenance WARN.** The audit (SHA-256 `b2cc9a68b39257c92b972ed3eab95c3229165111cef63b629e2d6508ddd92b4a`) records zero drops and zero shingle-13 duplicates (`status: CLEAN`, `duplicate_status: CLEAN`). It sets `provenance_status: WARN` for 589 inherited replay rows lacking per-row numeric seeds ("per-row numeric overlap unproved; bytes already in shipped B100/F3 ancestry").

**TRAIN seed evidence.** The 83 fresh Potentiostat rows carry TRAIN seeds inside `[8440000,8460000]` (sparse inclusive bounds `8451100` to `8451224`). The 100 replayed Teach3n CSTR rows map to distinct TRAIN seeds (`7505461` to `7508405`). The other 589 inherited replay rows are bound by graph and byte lineage to R6d-B/F3r TRAIN archives, without per-row numeric seed IDs.

### a3ba75011e82-u50 (previous nominee): u100 plus the `full507` repair bundle

The applied ledger records 550 row draws in 50 updates: 11 rows per update, all 50 applied. Every one of the 507 rows was drawn at least once. 43 of the 400 shared rows were drawn twice. Each of the 107 Manual2Driver rows was drawn once, a 19.5% Manual2Driver share (the plan records `m2d_share_milli` 195). The learning rate is 1e-5 and the saves are u25 and u50.

| Suite | Rows in the 507 | Applied draws in 50 updates | Source labels (rows) |
|---|---:|---:|---|
| Potentiostat | 150 | 166 | `clean-v1b` 119, `fault-delta` 20, `potentiostat-observation-fit-v1` 11 |
| PPMS | 100 | 110 | `ppms-deterministic-observation-20261208` 66, `clean-v1b` 32, `fault-delta` 2 |
| Manual2Driver (EI) | 107 | 107 | `lab_os_halo/manual2driver/m2dei_gemma4_overlay_sweep` 107 |
| CSTR | 50 | 56 | `cstr-w2rft-arm-G-temperature-0-request-seed-0` 47, `cstr-balance-teacher` 3 |
| HPLC | 50 | 55 | `heuristic-distill` 35, `clean-v1b` 7, `dagger-ga14` 5, `heur-full` 2, `fault-delta` 1 |
| ScreenCheck | 50 | 56 | `heur-full` 24, `clean-v1b` 21, `screencheck-recovery` 5 |
| **Total** | **507** | **550** | |

Suites are read from each row's tool set. Rows 0 to 399 are the shared 400-row TRAIN mix (`9e13c77b`); the receipt checks that this prefix is byte-identical. Rows 400 to 506 are the 107 Manual2Driver rows. A ledger row index is the row's line index in the mix.

| Rows | Seed information (earlier row-level audit of this mix and the row-audit receipt below) |
|---|---|
| 77 rows: 66 PPMS and 11 Potentiostat | Recorded seeds, band `8440000`: PPMS `8442001` to `8442095`, Potentiostat `8451122` to `8451220` |
| 173 rows: 139 Potentiostat and 34 PPMS | No recorded seed |
| 47 CSTR rows | Recorded seeds in `[8430000,8440000)`, not on the authorized band list (reported as unlisted, not forbidden) |
| 3 CSTR rows | Recorded seeds in `[7500000,7510000)`, unlisted in the same way |
| 50 HPLC rows | No recorded seed |
| 50 ScreenCheck rows | No recorded seed |
| 107 Manual2Driver rows | Family indices 1132 to 1649; decode seed base `410000000 + 1000 * family + 64 * replicate`; device seed `91000000 + family`. These are Manual2Driver synthesis seeds, judged by family index, not split seeds. Numerically they sit above 10,000,000. |

The Manual2Driver rows come from 10 EI parent receipts; the receipt marks their parent warnings as informational.

**Manual2Driver EI generator.** The assistant text of rows 400 to 506 was sampled from stock `google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, with the complete F3ePot u100 adapter folded in at coefficient 1.0 (fold kit SHA-256 `b10ebfb8e4eba8f5962ff3bfa36a5ce628fb1267a857dfd05be6ef4c8f8c4db0`). vLLM served it with one LabOS LoRA overlay per row: `c921b` for 68 rows or `c921u` for 39 rows. Sampling used temperature 0.8, top_p 0.95 and at most 40 turns; a submit ends the episode. Text and submitted source were preserved, not rewritten. The exact training mix of the two overlays is not proven (unknown).

| Pin | SHA-256 |
|---|---|
| Stock manifest | `e3899ded637f9207fe1c4625777ecd2efac2d179cbca2c94859a2eb4c30bce20` |
| F3ePot u100 adapter | `23278419fe4778c63ba150877838169eb18a540eafe8ae205bda8a0e3d99e101` |
| `c921b` overlay (`adapter-plain_s150.tar`) | `ab84273a1882d8f4a049177824c9f63b11b4e38a452e7d7ab2a292ba3e6dd534` |
| `c921u` overlay (`adapter-unit_scale_s75.tar`) | `9ab71a014a83d9ae669a6d80048e1b6f21bab6aa7711dd8ecec143e3e9c3f1bb` |

G2 u100 (`f27e2b4f`) is the step-100 adapter of the `m40-lr1e-4` supervised fine-tuning run over a 950-row pool (mix `2c981497`). Rows 0 to 506 of that mix are the same 507 rows. Rows 507 to 949 are 443 Manual2Driver randomizer rows in band `7520000`. The repair bundle therefore repeats rows already in the G2 pool. Its u100 exposure ledger records 800 placements of 720 distinct rows; individual G2 draws are not reproduced here. G2 initialized from f3w2rftr6 u50, not directly from F3ePot u100.

| Input or receipt | SHA-256 |
|---|---|
| Parent adapter `f27e2b4f` | `f27e2b4f105fcf40e89a56f01e753ed73ddf98266325fa101a7a116e0c22c55b` |
| Ordered TRAIN mix (`full507`) | `2fbc9929f29e71908f42e1e517d803d5123b3f795100813795535a55848c53f6` |
| Row-audit receipt | `c133ec5de1dc84d39a444c646272022de29d4f46f6d86f376368eb435a79085c` |
| Exposure plan | `7b4ad38573834f00e8c7310c4566a2e97286ae8a4e5b5ced1e2aaa4e15525799` |
| Arm projection (`u100-full507`) | `55426a3f13a49c3df815adc5b0c230c82db88f7a8f13dd9ba440ff6bcfcbad4a` |
| Repair bundle manifest | `0be4c260cb3d5185ce1f101d12ce72ebb4cee9b94e22673b5dca5167ee4aaa35` |
| Signed R1v3 seal | `3b016c62b335b15ec1c02a084862de835f38ff511c068f282268d27d876af021` |
| Applied update ledger (u50) | `32eebfb2007c4bf00b693c35bd84241cbbde4041e8d37d82cbea5db59d310dcf` |
| Checkpoint custody receipt (u50) | `56402cef8a301ab4980d641de89f11007880113abbc9802aebd3e7dc7c7e7586` |
| Adapter archive (u50) | `f237161cedf6c58b4aa3703479ce7306c0af0f343d3c054914f04c2aa97fc572` |
| Job launch record (`aml-full-u100-full507-lr1e-5-fff3f2d56c`) | `3ccff8dc99a487c3d18b00ff1558a788186371c3d4717d2ab2aabbe244394c73` |

Sizes and storage versions are in the [custody record](CUSTODY.md#previous-nominee-a3ba75011e82-u50-and-its-inputs).

**Row audit on the 507 rows: CLEAN, 0 findings, proof VERIFIED.** This is a plan-only delta audit. It checks the plan, parent and pins, and inherits the row-level checks of the earlier audit (receipt SHA-256 `3598bb9d26264d8ebb566efa960c55bbc10e03011a2b1678e8505d01eeb67c3c`). Recorded results:

- 0 duplicate pairs by exact LF text, normalized text and five-shingle Jaccard at 0.90 or above, within the base rows, within the Manual2Driver rows and across them.
- 0 rows with text naming llama, GPT or OpenAI, Gemini, Claude, Grok or Kimi (a text scan, not a model-identity proof), and 0 hidden-data or barred-lineage marker hits.
- A seed scan of the held range 6,539,000 up to 6,540,000 (end excluded) found 0 hits over 507 decoded rows, but only 127 rows carry a known seed and 273 have none.

The receipt did not rerun the row-level checks (duplicate scans, seed and eval isolation scans, replay and asset checks, source and parent receipts), did no fresh storage reads and loaded no adapter weights. A separate row-level audit of the 1,101-row union that contains these 507 rows is in the [model card](MODEL_CARD.md#traineval-overlap-audit); its four unresolved rows all sit in the 507.

### Lineage audit 2 (shared trunk)

The a3ba75011e82-u50 parent is a sibling of the d4a644b526af candidate on the same parent `f27e2b4f`, so the trunk results below apply to it and, through it, to the u10 nominee. The audit ran a masked 13-gram scan against the 72 eval items (mask of 769 grams), forbidden seed bands (10,000,000 and above, and the held range 6,539,000 up to 6,540,000), seed and parameter-tuple matches against hidden eval tuples, and normalized exact text. **`full_lineage_covered` is false** (`lineage-audit.json` SHA-256 `40e0cd69247c16b58217e6022c4410de5c383403adbb6d3e8305eb84a9ac5276`). Seedless rows cannot be tuple-checked or band-checked, and B100 and W-PP have no recoverable exact schedule, so they are audited as whole-mix supersets.

| Stage | Distinct rows | Exact text matches | Unmasked 13-gram rows | Tuple-checked rows / hits | Band violations | Teach3 set-bounded | Seedless, unresolved |
|---|---:|---:|---:|---|---:|---:|---:|
| F3ePot u100 | 772 | 0 | 0 | 183 / 0 | 0 | 0 | 589 |
| F3e u100 | 800 | 0 | 1 | 0 / 0 | 0 | 100 | 700 |
| F3r u80 | 640 | 0 | 0 | 60 / 0 | 0 | 100 | 480 |
| F3 u300 | 2,400 | 0 | 1 | 0 / 0 | 0 | 900 | 1,500 |
| B100 (R6d-B u100), whole signed mix (superset) | 8,882 | 0 | 11 | 0 / 0 | 0 | 0 | 8,882 |
| W-PP u4000, whole admitted mix (superset; archive `692d180d9e33f5d2924d58857ffd9f046aacd88787ba29422b0dc1dae3b95d78`) | 134,774 | 0 | 514 | 0 / 0 | 0 | 0 | 134,774 |

- Rows equal to a shared seed-independent template are not overlap findings: 157, 312, 119, 788, 4,595 and 18,853 rows, in the table's order.
- All 13-gram hits sit in `screencheck-recovery` replay rows and share 34 distinct 13-grams, each present in exactly one eval ScreenCheck item. All 34 recur in at least 2 of 20,000 train-split generator tasks (seeds 7300100 to 7320099) and none contains a number, so none is item-specific. This is a statistical classification, not a seed proof.
- Extra checks with 0 hits: the 3,000 Teach3 row-ID seeds, the B100 generated HPLC range 7622394 to 7627393 and the B100 dagger range 8330000 to 8331685, each tuple-checked over the full range.
- Stage counts overlap (F3, F3r and F3e replay rows sit inside B100, and part of B100 sits inside W-PP). Do not sum them.
- **Not covered:** the exact B100 and W-PP u4000 schedules; the row-level hidden-tuple join for seedless replay and teacher rows; a warning on 6 normalized HPLC duplicate pairs in F3e. The 950-row parent mix, the `full507` rows and the 151-row ppmspot tail are outside it and rely on the audits named above.

### f3w2rftr6 u50 (earlier nominee and parent of G2 u100)

f3w2rftr6 u50 continued from F3ePot u100 for 50 updates on the shared 400-row TRAIN mix (`9e13c77b`). The checkpoint prefix records 124 target exposures and 276 replay exposures. The sealed plan lists 47 CSTR target rows and three CSTR replay rows and no Manual2Driver rows; these are plan counts, separate from the exposure totals. The configuration seal reports no within-mix duplicates under its exact and near-match checks. The inherited F3ePot provenance WARN still applies.

The input and receipt hashes (ordered mix, exposure plan, configuration seal, launch row audit, verified checkpoint prefix, applied update ledger) are in the [prior-nominee pin table](PROVENANCE.md#f3w2rftr6-u50-lineage-and-pins-prior-nominee).

## Generation code and generating models

The inherited W-PP and R6d-B stages record local `google/gemma-4-26B-A4B-it` at `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` plus W-PP-4000 (SHA-256 `b7f4d96d9598a1192ebdaf72050a6348d67282c3696269aba21397b657e1d82f`) for HPLC DAgger state visits, plus scripted policies. Later stages add scripted CSTR Teach3 / Teach3n rows and deterministic scripted Potentiostat rows, with no language-model outputs.

| Stage | Source and generation code | Evidence and scope |
|---|---|---|
| W-PP parent: C1, clean-v1b, fault-delta, heur-full, ScreenCheck probe and screen6 | The C1 scripted text entry point was `train/sft/gen_scale.py` at `605e2c807d61d371d067f1e073df53df5c7b0303`. Historical ScreenCheck generation used `train/sft/screencheck_vlm.py` and `train/sft/screencheck_vlm_dataset.py`. `wpp/build_candidates.py`, `wpp/build_fallback_r3.py` and `wpp/package_candidates.py` are the preserved W-PP admission, window/render and packaging paths in the dataset-code bundle, not files in the checked-in baseline. | Deterministic simulator policies; some ScreenCheck experts used privileged frame metadata. Original simulator `d5855c499ed4e601e1377a991d942e25f4689545`. See the training manifest's W-PP source classification and reproduction receipts. |
| R6d-B: 5,453 W-PP anchors, 632 HPLC DAgger rows, 1,500 scripted submits, 1,297 scripted post-warning prefixes | The [repository generator index](../projects/lab_os/ft_gemma/dataset_code/README.md) maps `projects/lab_os/ft_gemma/dataset_code/dagger/{export,expert}.py` and the earlier replay mix code. The historical release bundle preserves `r6d/generate_clean_evidence.py`, `r6d/build_r6d.py` and `r6d/process_r6d.py` for deterministic HPLC generation, mixing and rendered filtering; the generator SHA-256 is `694e247b71172801aae0b026be0759500f7f7b68adb07149c1ae24430576e19b`. | Reused anchors keep their parent origin. The continuation source census accounts for every packaged row. The DAgger source manifest pins the local Gemma adapter, not an external model service. The repository index alone is not the executed source bundle. |
| a3ba75011e82-u50 `full507` repair: 400 shared rows and 107 Manual2Driver EI rows | Source labels are the `source` field of the sealed mix (table above). Generation code per label is not re-derived here. The 107 Manual2Driver rows carry the label `lab_os_halo/manual2driver/m2dei_gemma4_overlay_sweep`; the receipt names M2DGen as row author. | Manual2Driver text: the generator above. The row-audit text scan found 0 rows naming another model family. |
| prod-unioni-lr4e6-b23b4596aa-u10: 345 new rows (207 Potentiostat, 138 PPMS) | The [Union-I datagen package](../projects/lab_os_halo/train/halo/union_i/datagen/README.md) contains the exact v13 solver, helpers and selector. These are solver rows, not model rollouts. The solver SHA-256 `6a0b829474803e07bf8fcf1dc1dc88cd2270986272fd94a824566ea6fe469f8f` matches all 46 run pins. We did not recover the historical Git revision or literal command line; the package reconstructs an equivalent invocation. | Selection from the retained solver pool reproduced the receipt and exclusions byte for byte and matched both selected JSONL digests and all 345 row hashes. The package includes the prior-pack seed subset, not the retained solver pool. CPU checks matched the simulator observations but produced slightly different fitted values and raw row and provenance hashes. Use the pinned dataset for exact retraining inputs. The package does not rebuild the 257 inherited replay rows. |

**Authorship statement.** Available scripts, source manifests and receipts attribute the documented training targets to Gemma-4-26B-A4B-it samples with team adapters, scripted generators or heuristic expert policies. Those records do not identify OpenAI or another excluded model family as an admitted target producer, and the text scan found no matching model-family names. This is source attribution, not a complete audit of every executed object. The B100 source manifests and continuation census document **no OpenAI or GPT teacher rows**: parent sources are classified as scripted, and the sole recorded model-visited source is the admitted HPLC DAgger pack. The separate OpenAI-teacher overlay is not in C1's documented inputs. OpenAI Codex is recorded as a coding and orchestration assistant, not a data generator, and comparison model outputs are evaluation only. Limits: this was traced from scripts and receipts, not by re-reading every executed cloud object, and the HPLC DAgger replay share inside one inherited draw is estimated, not counted. It is a provenance finding, not an independent rerun of every source episode.

The [provenance note](PROVENANCE.md) traces the historical B100 source classes and the F3 continuation. It establishes archive and source-class provenance, not a complete row-level lineage.

## Train and evaluation split

**Inherited exclusions.** W-PP and R6d-B have no CSTR or Manual2Driver rows, and the R6d-B audit found 0/8,882 exact-row hits on CSTR, `temp_controller` (`TC-336`) and audited aliases. After B100, ledgers record 1,260 CSTR (temperature-controller suite) training exposures across mixes holding 3,440 CSTR rows, and no row carries a TC-336 tag, so CSTR was not held out as an instrument. Absence from a ledger does not prove that all development feedback about a domain was absent.

| Input | CSTR TRAIN | M2D TRAIN | What the receipt establishes |
|---|---|---|---|
| B100 W-PP and R6d-B | 0 in each stage | 0 in each stage | Audited packaged inputs |
| Inherited lineage through F3ePot u100 | 1,260 exposures, 3,440 rows, no TC-336 tags | None in the F3ePot u100 ledger | Applied ledgers and the F3ePot mix audit (WARN) |
| a3ba75011e82-u50 (`full507` repair on u100 `f27e2b4f`) | 50 CSTR rows (47 target, 3 teacher), 56 applied draws; seeds in `[8430000,8440000)` and `[7500000,7510000)`, not on the authorized list | 107 Manual2Driver EI rows, 107 applied draws, each drawn once; the parent mix adds 443 randomizer rows | Ledger of 50 updates and 550 draws; row audit CLEAN; lineage audit 2 does not cover these rows |
| prod-unioni-lr4e6-b23b4596aa-u10 | 50 CSTR replay rows from `full507`, 69 scheduled slots; no new CSTR rows | 107 Manual2Driver EI replay rows, 148 scheduled slots; no new M2D rows | Sealed plan, mix and ledger through u10; row and independent audits of all 602 rows against 648 regenerated eval items |
| f3w2rftr6 u50 (earlier nominee) | CSTR TRAIN rows in the mix | None in the sealed plan | Verified prefix: 124 target and 276 replay exposures across suites |
| R2 direct-B100 mix | 250 deterministic DataForge r12 rows, every seed in `[6524350,6524600)` from the authorized `[6524350,6524990)` block | 0; no M2D pack or seed block | 8,882 R6d-B replay rows plus 950 TRAIN additions, 9,832 total; pinned input, not measured optimizer exposure |
| R4 frozen SFT mix | Original 250 R2 rows retained; 840 supplemental rows excluded | 480 TRAIN rows; the referenced pool was later treated as exposed and excluded from the documented nominee chain | CPU qualification counted 63,280 renders; held step-50 evidence verifies an optimizer prefix only. No RL rows (preliminary, R4 qualification receipt) |

The separately generated R3 M2D families were magnet power supply, HPLC pump, source measurement unit and balance; `temp_controller` was held out. Historical M2D generation and replay used isolated, black-box training-time TRAIN interfaces. These development runs are not ancestors of the nominee, and a seed admission list is not proof of optimizer exposure. Track B expert iteration is a separate pack of 204 distinct `(suite, seed)` TRAIN rows from `[6540000,6549900)`, sampled from the merged B100 teacher and not part of the frozen R4 optimizer input (preliminary, team update log, RL update at 17:30Z, and R4 qualification receipt).

**Evaluation panels that use TRAIN seeds.** These are evaluation evidence, not training inputs and not held-out performance. The [judge route](JUDGE_ROUTE.md) is separate from those TRAIN panels. All five runs reuse the same public cases at harness indices 0 to 2 that we used for checkpoint selection. They measure repeatability on those cases, not performance on fresh judge cases.

- Overnight demo, [fill-night](EVIDENCE.md#fill-night-schedule-matched-overnight-results) (five TRAIN campaign seeds, 22 stock and 21 earlier-adapter (B100) M2D visits; the training-time campaign reported 42 no-network isolation attestations across the model arms, without binding every counted visit to one) and [default schedule](EVIDENCE.md#default-schedule-matched-overnight-results) (ten TRAIN campaign seeds from `6557000`, stock and B100 both running M2D in training-time isolation). Both use TRAIN CSTR cases (preliminary, comparison receipts and team update log).
- LabShield [v1](EVIDENCE.md#labshield-v1-separate-fill-night-comparison) and [v2](EVIDENCE.md#labshield-v2-separate-fill-night-comparison) each ran on a separate TRAIN campaign cohort. Guarded rows are not model-only evaluations.
- [Single-station panel](EVIDENCE.md#paired-train-seed-panel): 50 shared TRAIN episode seeds from `6559000`. The Core-5 development panel uses separate TRAIN seeds, distinct from the 36-case COMPASS selection panel; the [open-model Core-5 evaluation](EVIDENCE.md#gemma-and-qwen-on-matched-core-5-cases) used TRAIN `[6559000,6559180)` and overlaps the earlier 50-case diagnostic's seed range, so it is not an independent replication.
- [Serving benchmark](EVIDENCE.md#how-it-runs): a separate 100-episode Core-5 TRAIN panel, seeds `6555000` through `6555099`, with a 10-episode subset for the single-stream rows (final serving benchmark, serving benchmark report).

### Integrity record and open limits

Public artifacts cover the final continuation from the pinned parent LoRA; the full inherited corpus and protected evaluation cases are not released. The continuation has not independently reproduced the submitted weights or scores.

The public data cover the 602-row continuation. We can inspect the 135 distinct rows drawn by update 10, but this does not cover inherited training. Some predecessor rows lack seed records, and the placement audit did not reproduce the weights. The overlap audit does not resolve all earlier HPLC and potentiostat rows or establish what the model saw from the ScreenCheck corpus shaped by a reserved grader.

- We quarantined a sampler after a worker read Manual2Driver grading code, and the documented training chain did not use that sampler or its outputs.
- A separate dependency check exposed Manual2Driver imports and text but no evaluation cases, and its records show no Manual2Driver training inputs produced from the check.
- A search during Manual2Driver development surfaced evaluation references, and we treated the resulting 480 examples as exposed and excluded them from the documented training chain. The worker also read part of a diagnostic; whether it influenced the excluded pool is unknown. In separate teacher work, a search returned protected path snippets after implementation; the record reports no source file opened and no use of those snippets.
- Sealed and FreshSim evaluation are tracked separately; protected case identities and transcripts are not release data.
- Row-level seed lineage is incomplete: B100 and W-PP are audited as whole-mix supersets and seedless rows stay unresolved ([lineage audit 2](#lineage-audit-2-shared-trunk)). An earlier row-level audit of a 1,101-row union (the `full507` bundle, 720 of the 950 parent-mix rows, rftr6 u50 and the 151-row ppmspot tail) could tuple-check 278 rows and left 4 unresolved ([model card](MODEL_CARD.md#traineval-overlap-audit)). Shared templates led to some exact opening-text matches, and seed separation is not evidence of whole-trajectory independence (dataset audit record).
- We scored early experiments on 88 cases from our own reserved set before fixing the selection rule, and while none of those tuned checkpoints is an ancestor of the submitted model, we cannot rule out an indirect effect on an earlier training decision.
- Review of a reserved ScreenCheck grader informed changes to 5,024 of 6,300 source episodes. A weight ancestor’s training corpus included examples that incorporated those changes. We cannot establish which changed examples the inherited save consumed, whether a separate legacy holdout-filtered artifact fed the selected chain, or whether any final replay row descends from a changed example.
- We chose the checkpoint using public evaluation seeds that include the three used in the reported reruns, so those reruns measure repeatability on reused cases rather than performance on unseen cases.

These are scoped lineage findings, not organizer clearance. Shared templates and unresolved seedless rows prevent a finding of independence. Protected case identities and transcripts are not release data.

## Reproduction and rights

We publish the final-stage solver, selector and placement plan and pin the 602-row continuation dataset. We provide a continuation recipe from the pinned parent LoRA, not a release of the full training corpus and generation code used to train that parent. Judges can attempt the documented continuation from the pinned base model and parent LoRA. Neither portable attempt reached an attested optimizer update, and we have not demonstrated reproduced weights or scores. Organizer acceptance of this narrower release scope has not been confirmed.

Historical B100 receipts support digest checks and sampled regeneration of 220 shared W-PP anchor rows from frozen episodes. All 8,882 ordered R6d-B rows were reconstructed from pinned sources and matched the canonical split and Arrow bytes. That reconstruction used the target row order and did not regenerate every upstream trajectory or DAgger state. The F3 mix, generator rows and audit pins above identify the continuation inputs. They are not a complete independent recreation or a verified public export.

This lineage card does not grant redistribution rights. The base model's Apache-2.0 license does not by itself license the training data. Any additional collaborator-provided material requires its own rights review.

The pinned Hub dataset README lists Apache-2.0 for the 602-row export. It identifies Gemma 4 overlay output in the Manual2Driver predecessor, with incomplete author and checkpoint attribution. Redistribution clearance for the wider lineage is not complete: the selected inputs behind W-PP, R6d-B, F3, F3r, F3e, F3ePot, the u100 parent `f27e2b4f` and the `full507` repair bundle, the simulated screen assets and the teacher outputs. The pinned rows are only the 602-row union-I mix, not a materialized dataset of that lineage.
