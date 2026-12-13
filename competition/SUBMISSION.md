# Lab OS submission

All instruments, data and replays are simulated. No real hardware was used.

A tool call is not the job. Lab OS fine-tunes one open Gemma model to read simulated instrument state, check limits, act, and use the reply to decide what to do next.

**0.017555 stock → 0.682576 tuned (+0.665022).** Five team runs on six equally weighted suites used the same public cases used for checkpoint selection. This is repeatability, not fresh-case or official judge scoring. Without ScreenCheck the mean was **0.021066 → 0.635758 (+0.614693)** across the other five suites. A weight ancestor’s training corpus included ScreenCheck examples changed after we reviewed how a reserved fault was scored. We do not know which changed examples the inherited save consumed. This cut does not establish independence.

## What we submitted

- Track: `ft-gemma`. Team lead: @aktanazat. No best-use partner track is claimed.
- Public fork branch: [aktanazat/halo, lab-os-ft-gemma](https://github.com/aktanazat/halo/tree/lab-os-ft-gemma). The judged revision is the last commit on that branch at cutoff.
- Base: `google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.
- Merged nominee: `labos-halo/gemma-4-26b-a4b-lab-os-merged@c49843852322be6d949a8776e828b69ac75f7274`.
- Adapter: `labos-halo/gemma-4-26b-a4b-lab-os-lora@d39aa73cbc79a4db6cd145a8fca583fa86cdec0c`.
- Final-stage training mix: `labos-halo/lab-os-train@e7150ff672e5524162f986b6e2c86b0b5232818f` (602 rows). Use this pin for exact retraining inputs. The [datagen package](../projects/lab_os_halo/train/halo/union_i/datagen/README.md) contains the solver and selector for the 345 new rows; it does not rebuild the inherited replay data. See the [dataset card](DATASET_CARD.md#pinned-dataset-and-access) for access and its [reproduction and rights notes](DATASET_CARD.md#reproduction-and-rights) for inherited limits.

The final stage continued a pinned LoRA on simulator solver demonstrations and fixed replay trajectories. We used the save at update 10 of a completed 50-update schedule. Start with the [writeup](WRITEUP.md) for the readback example and suite scores, then check the [paired summaries and lineage notes](EVIDENCE.md).

## Reproduce

From the submitted checkout root, inside the digest-pinned [Halo image](JUDGE_ROUTE.md#section-5-score-stock-and-trained-on-matched-cases), run:

```sh
python3 -B projects/lab_os_halo/submission/eval_command.py --seeds 3
```

The two earlier team rehearsals took about 51 minutes each on one A100 80GB PCIe. Timing on judge hardware was not measured. Require all six suites for both arms at harness indices 0, 1 and 2. A failed Bubblewrap preflight can omit Manual2Driver despite exit 0, and passing preflight does not give drivers per-case filesystem or network confinement. If any arm or index reports `jail_unavailable` or writes `jail_unavailable.txt`, do not compare that run with the six-suite result. This route requires the submitted checkout and a hash-locked SciPy wheel installation; it does not satisfy Section 2's clean Halo-base, no-install contract.

For the training command, recipe and placement plan, see [the final-stage route](JUDGE_ROUTE.md#final-training-stage), the [model card](MODEL_CARD.md) and the [manifest](submission.yaml). The replay starts from the pinned parent adapter, not stock, and matching preprocessing does not establish training reproduction. The [recorded TRAIN exhibit](https://labos-halo-lab-os.static.hf.space/demos.html#recorded) compares stock with an earlier checkpoint on development cases; it does not run the submitted model. The X post URL field stays blank until posted, then must be filled before cutoff.

## Acknowledgment

Davis Rens acknowledges and approves agent-authored changes to this repository for the ft-gemma submission.

Coding-agent session trajectories are not attached to this submission; a redacted export is under owner review.

- Rules read and accepted by: @aktanazat, 2026-12-01
