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

White Circle Halo Competition, `ft-gemma` track. Team lead: @aktanazat

The [submission site](https://labos-halo-lab-os.static.hf.space/) is built from the Vite project in [`web/`](https://github.com/aktanazat/halo/tree/lab-os-ft-gemma/projects/lab_os_halo/site/web). From that directory, run `npm ci` and `npm run build`. The legacy benchmark page remains at [`index.html`](https://github.com/aktanazat/halo/blob/lab-os-ft-gemma/projects/lab_os_halo/site/index.html).

## Nominee and evaluation status

prod-unioni-lr4e6-b23b4596aa-u10 is the ft-gemma nominee, the u10 save from Union-I completion-only LoRA supervised fine-tuning: updates 1 to 10 of a 50-update plan at learning rate 4e-6, continued from the previous nominee adapter prod-a3ba75011e82-u50 (base: `google/gemma-4-26B-A4B-it` at `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`). It uses simulated instrument tools to read state, check limits, act and verify readbacks. The adapter archive has SHA-256 `56e8ad151405e3ddf56fe5b98a8cbb523ecd25e0b8ec25c0eb15075904e221a9`.

The training mix is the sealed union-I mix: 602 distinct rows in 700 slots, 345 new Potentiostat and PPMS rows from deterministic-solver chunks and 257 replay rows from the earlier `full507` bundle. The row audit is structural; it did not replay the 257 replay rows or execute the rendering proof.

On two complete runs of the literal judge-route command (official image, three harness seeds per run, equal weight across six suites), prod-unioni-lr4e6-b23b4596aa-u10 scored 0.685207 on average (run 1 0.680897, run 2 0.689517). The paired stock arm of the same runs scored 0.016430 on average (0.019755 and 0.013105), so the paired differences are 0.661142 and 0.676412, mean 0.668777. Both runs are reported and neither was picked. The previous nominee prod-a3ba75011e82-u50 scored 0.682062 on three runs of the same command (mean paired difference 0.663527); the per-run ranges overlap, so the runs do not separate the two. These are team-run results, not judge-reported scores. The nominee was chosen on literal-route selection runs that share harness seeds 0 to 2 with the scored runs. On those nine-seed selection runs its paired difference was 0.6434 against 0.6388 for the previous nominee; it was picked from many saves scored on the same seeds, so treat 0.6434 as optimistic. No cold judge qualification is claimed.

Three later public-tree reruns gave paired differences of 0.646892, 0.655473 and 0.685190, separate from the two-run headline.

| Suite | Stock, mean of 2 runs | prod-unioni-lr4e6-b23b4596aa-u10, mean of 2 runs |
|---|---:|---:|
| HPLC | 0.098581 | 0.892113 |
| PPMS | 0 | 0.472384 |
| Potentiostat | 0 | 0.668376 |
| CSTR | 0 | 0.848092 |
| Manual2Driver | 0 | 0.313611 |
| ScreenCheck | 0 | 0.916667 |

## Open problems

- Manual2Driver scored 0.313611 on average on the judge route (run 1 0.272236, run 2 0.354987). It is not solved.
- Graders were read for Manual2Driver diagnosis only.
- An earlier candidate LoRA revision carried a `sha256-manifest.json` that still named the previous nominee adapter. A repair commit changed only that file and left the adapter weights unchanged; the merged repository is not affected (details in the model card).

## Model and data

- Merged BF16 (LoRA scale 1.0): `labos-halo/gemma-4-26b-a4b-lab-os-merged@c49843852322be6d949a8776e828b69ac75f7274`
- LoRA adapter: `labos-halo/gemma-4-26b-a4b-lab-os-lora@d39aa73cbc79a4db6cd145a8fca583fa86cdec0c`
- Dataset: `labos-halo/lab-os-train@e7150ff672e5524162f986b6e2c86b0b5232818f`, private pending release and scheduled public 2026-12-13. All 602 rows are retained; only the `source` field of 50 CSTR rows was replaced with `<internal>`. A CPU audit found token-identical rendering at all 700 placements under pinned preprocessing, not training replay.
- Space: `labos-halo/lab-os`

## What to explore in the app

Open the **App** tab to explore recorded simulated TRAIN replays. B100, the prior interim nominee, and the scripted operator remain in the historical archive. In the operations floor, choose a station and step through recorded actions and readbacks. **Compare** aligns the arms by simulated time, not by completed visits. **Morning** separately shows historical development comparisons; **Boundary** shows the optional LabShield guard separately from the model. The exhibit is a static replay. It does not execute a model or control an instrument.

The Overnight Console shows recorded simulated TRAIN visits (not judge scores). All instruments, data and replays are simulated. No real hardware was used.

## What did not work

In the historical default overnight TRAIN comparison, B100 passed 69/170 visits, stock 34/170 and the scripted operator 76/170. Each arm passed 0/10 Manual2Driver visits. No arm completed a successful overnight campaign. The demo is not evidence of reliable unattended operation or physical safety.
