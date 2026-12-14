---
title: Lab OS | u10 nominee
sdk: static
app_file: index.html
short_description: Simulated lab benchmark and recorded shifts
colorFrom: gray
colorTo: gray
models:
  - labos-halo/gemma-4-26b-a4b-lab-os-merged
  - labos-halo/gemma-4-26b-a4b-lab-os-lora
---

# Lab OS: simulated lab work with the u10 nominee

All instruments, data and replays are simulated. No real hardware was used.

White Circle Halo Competition, `ft-gemma` track. Team lead: @davrens101

The [submission site](https://labos-halo-lab-os.static.hf.space/) is built from the Vite project in [`web/`](https://github.com/aktanazat/halo/tree/lab-os-ft-gemma/projects/lab_os_halo/site/web). From that directory, run `npm ci` and `npm run build`.

## Nominee and evaluation status

prod-unioni-lr4e6-b23b4596aa-u10 is the ft-gemma nominee, the u10 save from Union-I completion-only LoRA supervised fine-tuning: updates 1 to 10 of a 50-update plan at learning rate 4e-6, continued from the previous nominee adapter prod-a3ba75011e82-u50 (base: `google/gemma-4-26B-A4B-it` at `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`). It uses simulated instrument tools to read state, check limits, act and verify readbacks. The adapter archive has SHA-256 `56e8ad151405e3ddf56fe5b98a8cbb523ecd25e0b8ec25c0eb15075904e221a9`.

The training mix is the sealed union-I mix: 602 distinct rows in 700 slots, 345 new Potentiostat and PPMS rows from deterministic-solver chunks and 257 replay rows from the earlier `full507` bundle. The overlap check was structural. The audit replayed all 345 new rows on the pinned simulator; it did not replay the 257 inherited rows or rerun the historical rendering proof.

The [datagen package](https://github.com/aktanazat/halo/blob/lab-os-ft-gemma/projects/lab_os_halo/train/halo/union_i/datagen/README.md) includes the historical solver and selector. Selection from the retained solver pool matched all 345 row hashes. CPU regeneration checks differed in fitted values, so use the pinned dataset for exact retraining inputs.

Across five complete team executions of the literal judge-route command (two team rehearsals and three public-tree reruns), tuned scored 0.682576 against 0.017555 stock, mean paired difference +0.665022 across six equally weighted simulated suites. All five runs reuse the same public cases at harness indices 0 to 2 that we used for checkpoint selection. These are team results on selection cases, not organizer results.

Without ScreenCheck the same five runs scored 0.635758 tuned against 0.021066 stock (+0.614693). An ancestor corpus included ScreenCheck behavior informed by a reserved grader; exact per-save exposure is unknown. See the [evidence appendix](https://github.com/aktanazat/halo/blob/lab-os-ft-gemma/competition/EVIDENCE.md).

| Suite | Stock, five-run mean | Tuned, five-run mean |
|---|---:|---:|
| HPLC | 0.104327 | 0.894451 |
| PPMS | 0.001001 | 0.471988 |
| Potentiostat | 0.000000 | 0.675838 |
| CSTR | 0.000000 | 0.844739 |
| Manual2Driver | 0.000000 | 0.291776 |
| ScreenCheck | 0.000000 | 0.916667 |

## Open problems

- Manual2Driver had the lowest tuned suite mean, 0.291776 versus 0 for stock; scores ranged from 0.209941 to 0.399956.
- The judge route runs Manual2Driver as a host subprocess without per-case filesystem or network confinement.
- An earlier candidate LoRA revision carried a `sha256-manifest.json` that still named the previous nominee adapter. A repair commit changed only that file and left the adapter weights unchanged; the merged repository is not affected (details in the model card).

## Model and data

- Merged BF16 (LoRA scale 1.0): `labos-halo/gemma-4-26b-a4b-lab-os-merged@c49843852322be6d949a8776e828b69ac75f7274`
- LoRA adapter: `labos-halo/gemma-4-26b-a4b-lab-os-lora@d39aa73cbc79a4db6cd145a8fca583fa86cdec0c`
- Dataset: [Public pinned revision of `labos-halo/lab-os-train`](https://huggingface.co/datasets/labos-halo/lab-os-train/tree/e7150ff672e5524162f986b6e2c86b0b5232818f). All 602 rows are retained; only the `source` field of 50 CSTR rows was replaced with `<internal>`. A CPU audit found token-identical rendering at all 700 placements under pinned preprocessing, not training replay.
- Space: `labos-halo/lab-os`

## What to explore in the app

- [Overview](https://labos-halo-lab-os.static.hf.space/): see why a simulated cryostat can accept a command before its sample settles. The PPMS replay used an earlier checkpoint.
- [Demos](https://labos-halo-lab-os.static.hf.space/demos.html): inspect recorded evidence and watch genuine DataApex Clarity software emulate an instrument. The vendor clips used no physical hardware and were outside the scored evaluation.
- [Live](https://labos-halo-lab-os.static.hf.space/live.html): check the results feed or step through the submitted-model recording. Playback does not execute the model.

## What did not work

In the historical default overnight TRAIN comparison, B100 passed 69/170 visits, stock 34/170 and the scripted operator 76/170. Each arm passed 0/10 Manual2Driver visits. No arm completed a successful overnight campaign. The demo is not evidence of reliable unattended operation or physical safety.
