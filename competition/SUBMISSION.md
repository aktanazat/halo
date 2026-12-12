# Submission

All instruments, data and replays are simulated. No real hardware was used.

**Result:** Paired difference 0.669; tuned 0.685 versus stock 0.016 across six simulated suites.  
**Runs:** Two headline team runs; three later public-tree reruns are reported separately.  
**Reproduce:** `python3 -B projects/lab_os_halo/submission/eval_command.py --seeds 3`  
**Caveat:** Selection reused harness seeds; Manual2Driver cases lack per-case filesystem and network isolation.  
**Evidence:** [Results](results/RESULTS.yaml) and [judge route](JUDGE_ROUTE.md).

## Track

- Track: `ft-gemma`
- Best-use tracks: none claimed
- Team lead: @aktanazat
- Public fork branch: `aktanazat/halo` (`lab-os-ft-gemma`); the judged commit is the last commit on that branch at the cutoff.

## What changed and why

Lab OS tests whether one post-trained Gemma 4 26B-A4B can read simulated instrument state, check limits, act and verify the result. prod-unioni-lr4e6-b23b4596aa-u10 is the u10 save of Union-I completion-only LoRA supervised fine-tuning on Gemma 4 26B-A4B-it, merged for serving. The job completed 50 updates over 602 distinct rows (345 new solver rows and 257 replay rows), starting from the R1v3 u50 adapter. The merged model is `labos-halo/gemma-4-26b-a4b-lab-os-merged@c49843852322be6d949a8776e828b69ac75f7274`; the separate adapter is `labos-halo/gemma-4-26b-a4b-lab-os-lora@d39aa73cbc79a4db6cd145a8fca583fa86cdec0c`. Artifact pins are in the [model card](MODEL_CARD.md), the [dataset card](DATASET_CARD.md) and the [manifest](submission.yaml). The site is https://labos-halo-lab-os.static.hf.space/.

## Result

prod-unioni-lr4e6-b23b4596aa-u10 scores 0.685207 on the equal-weight mean of six simulated lab suites; stock Gemma scores 0.016430. Two full runs of the literal judge command on the judge image, three harness seeds each, give a paired difference of 0.668777.

Per suite, tuned versus stock: HPLC 0.892113, PPMS 0.472384, potentiostat 0.668376, CSTR 0.848092, Manual2Driver 0.313611, ScreenCheck 0.916667 (tuned); HPLC 0.098581; PPMS, potentiostat, CSTR, Manual2Driver and ScreenCheck 0 (stock). These are the team's own runs, not judge-reported scores. Three later public-tree reruns gave paired differences of 0.646892, 0.655473 and 0.685190, separate from the two-run headline. See the [third rerun summary](results/PUBLIC-TREE-RERUN-3.json).

**Why this nominee.** The literal-route comparison with the previous nominee `prod-a3ba75011e82-u50` is in the [writeup](WRITEUP.md#selection-evidence-literal-eval-route). The two are not separated. The nominee was picked from many saves scored on the same harness seeds, and seeds 0 to 2 are also the judge seeds, so treat its selection score as optimistic. These are internal selection runs, not judge scores. The COMPASS panel is a secondary team-built screen of the earlier nominee, not a matched or judge result ([writeup](WRITEUP.md#compass-selection-team-built-supplementary-panel)).

## How to reproduce

One paired run uses one A100 80GB PCIe and took about 51 minutes in our rehearsals on Azure ML.

- **Judge scores.** On the digest-pinned Halo image, on a host that passes the Bubblewrap preflight (the preflight checks the host; the Manual2Driver drivers still run as host subprocesses without per-case network or filesystem confinement), run the literal `finetune.eval_command` from the checkout root: `python3 -B projects/lab_os_halo/submission/eval_command.py --seeds 3`. No extra arguments or environment variables are needed with the documented prerequisites. The command uses the pinned merged model, runs both models on the same cases and decoding, and writes to a fresh output directory. The [judge route](JUDGE_ROUTE.md#section-5-score-stock-and-trained-on-matched-cases) lists the prerequisites and optional environment overrides. A failed preflight can leave Manual2Driver ungraded while the command still exits 0.
- **Static replay.** Browse the [submission site](https://labos-halo-lab-os.static.hf.space/) for recorded evidence; it makes no live model call. For the legacy benchmark page, run `python -m http.server 8847 --bind 127.0.0.1` from `projects/lab_os_halo/site` and open `http://127.0.0.1:8847/`.
- **If the GPU vanishes mid-run** (`Failed to initialize NVML: Unknown Error`, or vLLM exiting with `Failed to infer device type`): under Docker's `systemd` cgroup driver, a host `systemctl daemon-reload` can drop GPU access from a running `--gpus all` container. Set `native.cgroupdriver=cgroupfs` before starting, then recreate the container and rerun. Two cold replays of earlier nominees on a cgroupfs host exited 0, one with a host reload during the run. These runs tested GPU access; they do not establish anonymous cold qualification for the submitted nominee.

## What it builds on

- Base: `google/gemma-4-26B-A4B-it` at `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, on the Halo base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.
- Parent: the previous nominee `prod-a3ba75011e82-u50`; its lineage is in the [dataset card](DATASET_CARD.md).

## Limits

**Measured, not judged.** *Matched team rehearsal.* Run 1 scored 0.680897 against 0.019755 for stock and run 2 scored 0.689517 against 0.013105, so the paired differences are 0.661142 and 0.676412. Both runs are reported and neither was picked. They are internal-harness runs of the judge command, not judge-reported scores, and the nominee was chosen on literal-route selection runs that partly used the same harness seeds. An earlier launch of run 2 was cancelled by a 30-minute queue cutoff in the run controller, which fired on a transient queued state, before it produced a score; it is not counted, and run 2 is its replacement. The previous nominee prod-a3ba75011e82-u50 had a mean paired difference of 0.663527 on three runs of the same command (per run 0.669001, 0.663071 and 0.658508). The two means differ by 0.005 and the per-run ranges overlap, so the exact runs do not separate the two nominees. See [the manifest](submission.yaml) for the matched protocol and [the judge route](JUDGE_ROUTE.md) for separate cold qualification.

*Preliminary development evidence on the earlier development adapter (B100).* It passed about twice as many visits as stock on a full simulated night (69 vs 34 of 170 station visits, both with training-time isolated M2D) and passed more visits than our scripted operator on all four Core-5 benches it was trained for (HPLC 10 vs 0, PPMS 8 vs 0, ScreenCheck 6 vs 0, potentiostat 6 vs 4). The scripted operator passed 76/170 visits and led the full night.

Manual2Driver reads differently in the two places. In the default-schedule development test every arm (stock, the earlier adapter, scripted) passed 0/10 visits and none completed a successful campaign. On the judge route the final nominee's Manual2Driver suite mean is 0.313611 against 0 for stock. These are different measurements, and the [writeup](WRITEUP.md) keeps default, fill-night, single-station TRAIN, LabShield and judge-route results apart. No development result is a judge score or a safety claim.

**Final training stage.** The [manifest](submission.yaml) gives the original Halo config, training seed and executed Azure ML command. The [training route](JUDGE_ROUTE.md#final-training-stage) describes single-node continuation from the pinned predecessor LoRA and lists the exact input requirements. This is not a stock-to-nominee training recipe. Section 2 records the judged eval command (see `run.*` in the manifest). The two headline runs took about 51 minutes per paired run on one A100 80GB PCIe on the judge image. The evaluator is not present in the Halo base checkout. The separate final-stage training route uses the pinned redacted dataset and shipped placement plan. Training replay has not been run.

**Data.** See the [dataset card](DATASET_CARD.md#pinned-dataset-and-access) for the pinned 602-row training mix, access status and rights. The manifest lists the writeup URL. The X post URL field stays blank until posted, then must be filled before cutoff.

## Acknowledgment

Davis Rens acknowledges and approves agent-authored changes to this repository for the ft-gemma submission.

- Rules read and accepted by: @aktanazat, 2026-12-01
