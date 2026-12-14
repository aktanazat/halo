---
language: en
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
base_model_revision: 4d7ae4984b7db7de8f8457170b3f1a419ee76d52
base_model_relation: finetune
library_name: peft
datasets:
  - labos-halo/lab-os-train
pipeline_tag: text-generation
tags:
  - simulation
  - instrument-control
  - tool-use
  - lora
---

# Lab OS model card: prod-unioni-lr4e6-b23b4596aa-u10

All instruments, data and replays are simulated. No real hardware was used.

**Result:** Paired gain +0.665022; tuned 0.682576 versus stock 0.017555 across six simulated suites.\
**Runs:** Five matched team measurements, all reusing the public cases used for checkpoint selection.\
**Reproduce:** `python3 -B projects/lab_os_halo/submission/eval_command.py --seeds 3`  
**Caveat:** Selection reused harness seeds; Manual2Driver cases lack per-case filesystem and network isolation.  
**Evidence:** [Results](results/RESULTS.yaml) and [judge route](JUDGE_ROUTE.md).

prod-unioni-lr4e6-b23b4596aa-u10 is the ft-gemma nominee on the pinned Gemma 4 26B-A4B instruction model. It continues the previous nominee, prod-a3ba75011e82-u50, and uses simulated instrument tools to read state, check limits, act and verify readbacks.

Post-trained with Halo (https://github.com/whitecircle/halo) for the White Circle Halo Competition, ft-gemma track. This card covers the LoRA adapter and the separate merged BF16 checkpoint. Neither artifact is a controller for physical instruments.

## Artifact identity

| Item | Value |
|---|---|
| Base | `google/gemma-4-26B-A4B-it` at `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` |
| Adapter lineage | Union-I completion-only LoRA supervised fine-tuning: the u10 save, updates 1 to 10 of a 50-update plan at learning rate 4e-6 on the sealed union-I mix (602 distinct rows in 700 slots), continued from the previous nominee prod-a3ba75011e82-u50 adapter |
| Parent adapter archive SHA-256 | SHA-256 `f237161cedf6c58b4aa3703479ce7306c0af0f343d3c054914f04c2aa97fc572`, 974,663,680 bytes (the previous nominee prod-a3ba75011e82-u50 adapter; its own parent, the u100 adapter, has SHA-256 `f27e2b4f105fcf40e89a56f01e753ed73ddf98266325fa101a7a116e0c22c55b`) |
| prod-unioni-lr4e6-b23b4596aa-u10 adapter archive | `<private-storage-url-withheld>, version 2026-12-11T14:03:43.3328892Z`, 974,643,200 bytes, SHA-256 `56e8ad151405e3ddf56fe5b98a8cbb523ecd25e0b8ec25c0eb15075904e221a9` |
| Public adapter repository and immutable revision | `labos-halo/gemma-4-26b-a4b-lab-os-lora@d39aa73cbc79a4db6cd145a8fca583fa86cdec0c` |
| Merged BF16 model prefix | `https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-merged/tree/c49843852322be6d949a8776e828b69ac75f7274` |
| Merged BF16 manifest | [Hub checksum manifest](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-merged/resolve/c49843852322be6d949a8776e828b69ac75f7274/sha256-manifest.json), which lists the byte count and SHA-256 of every file. Source: Azure ML merge job, output manifest SHA-256 `8e735b35e6e6ecad2564e7e91b19eeac1e13f23ffd4948ceab992bbfe7ce0017`, which binds adapter archive `56e8ad151405e3ddf56fe5b98a8cbb523ecd25e0b8ec25c0eb15075904e221a9`. |
| Merge lineage receipt | Azure ML merge of the pinned base and the u10 adapter at coefficient 1.0, on the same base manifest `e3899ded637f9207fe1c4625777ecd2efac2d179cbca2c94859a2eb4c30bce20` as the previous nominee merge; the merge manifest binds the u10 adapter archive above. The two earlier team rehearsals evaluated the candidate merged revision `9211a284e58be05a982138751a35522e3ffef472` (22 files). The promotion regenerated the cards and manifests. Every LFS object ID in the public merged main equals the one in the candidate revision (anonymous readback receipt SHA-256 `52c7b3bfd21ebbd5f1d6128e6676fbb80d704ea2c9d1d42432b89aeafafa882c`). The three public-tree reruns are included in the five-run headline; matching weight objects are not a measurement of the full serving route. Stale manifest disclosure: candidate adapter revision `4fb244e90c5d2a33b576128f5437a5fb777423d7` carried a `sha256-manifest.json` that still named the previous nominee prod-a3ba75011e82-u50 adapter. Repair commit `c0229de65f6cedd90af324a5c9e6ac7c46ac6cd4` changed only that file; the adapter safetensors file (SHA-256 `c5a6606bb7d151a05eebd7d515aed3dbb8537827cfa96cddcec2a208e6244efc`, 974,615,512 bytes) is unchanged, and the public adapter main carries the regenerated manifest. The merge was built from the u10 archive, which its manifest binds, so the merged repository is unaffected. No separate raw merge receipt or raw tree digest was recorded. |
| Public merged BF16 model and immutable revision | `labos-halo/gemma-4-26b-a4b-lab-os-merged@c49843852322be6d949a8776e828b69ac75f7274` |
| Base licence | Apache-2.0 per the pinned [model card](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) and [Gemma 4 license page](https://ai.google.dev/gemma/docs/gemma_4_license) |

## Training

Union-I completion-only LoRA supervised fine-tuning used a fixed, ordered mix of deterministic simulator-solver demonstrations and replayed trajectories. The optimizer used next-token cross-entropy on assistant completions, with no reward weights or rollouts during training. The adapter is the u10 save of a completed 50-update schedule at learning rate 4e-6, initialized from the previous nominee adapter (prod-a3ba75011e82-u50, archive SHA-256 `f237161cedf6c58b4aa3703479ce7306c0af0f343d3c054914f04c2aa97fc572`). Its version-pinned archive has SHA-256 `56e8ad151405e3ddf56fe5b98a8cbb523ecd25e0b8ec25c0eb15075904e221a9` and 974,643,200 bytes. The sealed union-I mix has 602 distinct rows in 700 slots (50 updates of 14 rows; 98 replay rows appear twice, never twice within a window): 345 new Potentiostat (207) and PPMS (138) rows from the v13 deterministic-solver chunks, and 257 replay rows from the earlier `full507` bundle (Manual2Driver 148 slots, CSTR, HPLC and ScreenCheck 69 slots each). Only updates 1 to 10 (140 of the 700 slots) had run when the u10 save was taken; later saves of this run are not the nominee. The applied update ledger records the exact rows exposed through u10. Solver authorship of the new rows is the producer claim; the audit below replay-verified them. The signed seal has SHA-256 `59875e88a5cad7fef97c8147691787399a8cae91b70f9baac196fa5590ed3d4b`.

Hashes and launch records for the nominee, its parent (the previous nominee `prod-a3ba75011e82-u50`) and the earlier u100 adapter are tabulated in the [dataset card](DATASET_CARD.md#nominee-union-i-u10-continuation-of-a3ba75011e82-u50); sizes and storage versions are in the [custody record](CUSTODY.md). The 602 training rows are pinned at [`labos-halo/lab-os-train`](https://huggingface.co/datasets/labos-halo/lab-os-train/tree/e7150ff672e5524162f986b6e2c86b0b5232818f), revision `e7150ff672e5524162f986b6e2c86b0b5232818f`. The model revisions are pinned above.

The [Union-I datagen package](../projects/lab_os_halo/train/halo/union_i/datagen/README.md) contains the historical solver and selector for the 345 new simulator rows. Selection from the retained solver pool matched all 345 row hashes; CPU regeneration checks did not match the raw row hashes. Use the pinned 602-row dataset for exact retraining inputs. This does not establish reproduction of the weights.

## Train/eval overlap audit

Separation is checked, not proven. The [dataset card](DATASET_CARD.md#train-and-evaluation-split) holds the audit tables and counts; this section says what each audit covered and what it left open.

**Union-I audit (u10 nominee).** All 602 distinct training rows (345 new, 257 `full507` replay) were compared against 648 regenerated public eval items for harness seeds 0 to 8: 0 masked 13-gram hits, 0 seed matches, 0 hidden-parameter matches. The 345 new rows were replayed on the pinned simulator and every observation, metric and reward matched. That row audit neither replayed the 257 inherited rows nor ran the historical rendering proof ([counts and limits](DATASET_CARD.md#mix)). A [separate CPU check](JUDGE_ROUTE.md#final-training-stage) compared the sealed and redacted inputs after preprocessing; it did not run training.

**Shared-trunk lineage audit** (the earlier development adapters F3ePot u100, F3e u100, F3r u80, F3 u300, B100 and W-PP u4000, against the 72 eval items). 0 training rows equal an item-specific eval prompt, and there are 0 seed-tuple matches and 0 band violations wherever seeds are recorded. The few residual 13-gram hits are generator template phrases, a statistical classification and not a seed proof. Seedless replay and teacher rows stay unresolved, and B100 and W-PP are audited as whole-mix supersets, so the audit does not cover the full lineage. Stage counts, the hit counts and the method are in the [dataset card](DATASET_CARD.md#lineage-audit-2-shared-trunk).

**Earlier row-level audit (1,101 rows).** It covered the `full507` repair bundle (507 scheduled rows), the G2 parent mix (720 of 950 rows scheduled), rftr6 u50 (400 rows) and the 151-row ppmspot tail (r2b). These sets overlap, so 1,101 is their union, not a sum. Its zeros carry scope:

- 0 residual 13-gram hits after its 24-seed mask (12,704 raw pairs; that mask missed the template phrases above).
- 0 param-tuple matches among the 278 rows it could tuple-check (823 rows are not tuple-provable, 273 of them seedless).
- 0 forbidden-band violations among banded rows (50 CSTR rows sit in unlisted bands).
- 77 briefing-JSON equality hits, treated as informational.

It used seed and recorded-observation replay and left four unresolved rows (SHA-256 including LF). The w25 and soup-specific mixes are covered only by their own earlier audits.

The four unresolved rows:

- potentiostat: `3627bc0d8c3821cadb802835f9c6410be04f519455c45737c27dcee98e9b91d3`
- hplc: `67b98f1042015108974b2d6f612a6f3f339c4d0af0e3b852bea8b0a8fab014ae`
- potentiostat: `729cffa474b92d032b78d679735350a4b27720c9269fa04e39a13dd486b33a4c`
- hplc: `8cceed812a5f04f7fa5c3cdee67b913a1064b5334dcb8052a7caad23107d8fa7`

All four occur in `nominee-w25-parent`, `nominee-m2dsoup-parent`, `subset450-lr3e-6`, and `full507-both-LRs`; the two hplc rows also occur in `r2b`. Each lacks a paired recorded observation, so the audit cannot separate it from that suite's items. This is not a demonstrated match; overlap is assumed for decisions. Replay-based separations assume recorded trajectories reflect the same deterministic simulator version and initial conditions; this was not independently established for all synthetic rows. Decision: disclosed, not rebuilt.

## Evaluation and limitations

Five paired team runs of the literal judge-route command scored 0.682576 tuned versus 0.017555 stock (+0.665022) across six equally weighted simulated suites. Without ScreenCheck: 0.635758 tuned versus 0.021066 stock (+0.614693). A reserved grader influenced part of an ancestor corpus; the audit cannot resolve per-save exposure. The five team runs reuse public selection cases at indices 0 to 2. The organizers did not score them. See the [evidence appendix](EVIDENCE.md#matched-run-evidence) for the three public-tree reruns included in that mean. The separate [anonymous cold rerun](EVIDENCE.md#cold-judge-command-rerun) reused those cases and is not included. Historical F3ePot u100 scores are not results for this checkpoint.

| | Stock Gemma | prod-unioni-lr4e6-b23b4596aa-u10 |
|---|---:|---:|
| **Equal-weight mean** | **0.017555** | **0.682576** |

Checkpoint selection used public harness indices 0 to 8, including indices 0 to 2 used by the submitted rerun command. The selection score is likely optimistic and does not establish that this save outperforms its predecessor on unseen cases ([selection evidence](EVIDENCE.md#selection-training-and-integrity)). The COMPASS panel is a secondary team-built screen of the earlier nominee, not a matched or judge result and not a figure for this nominee ([COMPASS](EVIDENCE.md#compass-selection-team-built-supplementary-panel)).

### General capability check

In a team-run [general capability check](EVIDENCE.md#general-capability-check) on 2,641 paired items, the largest observed drop was 0.4 percentage points. All six 95% paired bootstrap intervals included zero, but they do not establish equivalence. The organizers did not score this check. It covers IFEval, MMLU (not MMLU-Pro), GSM8K and strict native-call correctness on pinned BFCL subsets, not BFCL's full benchmark aggregate.

### Historical B100 development evidence

The separate [paired TRAIN-seed panel](EVIDENCE.md#paired-train-seed-panel) evaluated the verified full B100 BF16 merge on Azure ML A100. B100 passed **30/50** single-station visits against stock's **0/50**, with mean scores of **0.528** and **0.002**, respectively (preliminary, Azure ML run receipts `sm-bench-20261206t095654z-f5b436ff6f25` / `sm-bench-20261206t095654z-309d64462d99`). These are neither held-out nor overnight outcomes.

The [fill-night test](EVIDENCE.md#fill-night-schedule-matched-overnight-results) ran five paired 12-hour simulated TRAIN campaigns. Stock passed **79/389 (20.3%)**, B100 **158/365 (43.3%)**, and scripted **199/468 (42.5%)** (preliminary, fill-night comparison receipt). B100 passed a higher share but fewer visits in total than scripted, and logged 447 simulated safety violations and 185 interventions, versus 1 and 39 for scripted. The model arms counted 22 stock and 21 B100 M2D visits and passed none, as did scripted. The training-time campaign reported 42 isolated no-network attestations across the arms without a one-to-one visit reconciliation (team update log). No arm completed a successful campaign.

In the [default overnight test](EVIDENCE.md#default-schedule-matched-overnight-results), stock passed 34/170 and B100 69/170; scripted led with 76/170 (preliminary, default-schedule comparison receipt). Stock logged 128 interventions and 422 native simulated safety violations; B100 logged 92 and 220. Every arm passed 0/10 M2D visits, both model arms in training-time isolation. These are not fill-night results or predictions about physical instruments.

In the separate [open-model comparison](EVIDENCE.md#gemma-and-qwen-on-matched-core-5-cases), B100 passed 81/144 shared scored cases and Qwen3-235B-A22B passed 0/144. Qwen returned HTTP 400 on the 36 ScreenCheck cases; the cause was not confirmed.

[LabShield](EVIDENCE.md#labshield-optional-guard-before-dispatch) is an inference-time guard, not part of the weights or the matched model-only protocol. The appendix reports the historical guarded and unguarded cohorts separately.

Use for research on simulated tool use, read-back, verification and recovery. Do not use for physical instrument control, clinical work or unattended operation. A syntactically valid action can be unsafe or inappropriate; a lack of flags is not proof of safety. Results on one simulator suite do not establish competence on an unmeasured instrument.

## Loading and reproduction

Use the adapter only with the exact base revision above. The matched rehearsal requires the merged BF16 checkpoint. The historical [B100 serving benchmark](EVIDENCE.md#how-it-runs) uses a different tool loop and does not measure this nominee's serving performance.

For judging, follow the [judge route](JUDGE_ROUTE.md) and pair both pinned models on the same cases. The adapter archive is distinct from the pinned public adapter revision. The public merged revision is pinned above. The [separate anonymous cold rerun](EVIDENCE.md#cold-judge-command-rerun) completed the pinned command on the same selection cases at `9775e646`; its JSON receipt contains aggregates only.

For the separate team new-seed evaluation, see the [aggregate JSON](results/NEW-SEED-EVAL.json) and the [method and overlap audit](EVIDENCE.md#new-seed-evaluation).
