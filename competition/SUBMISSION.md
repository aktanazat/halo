# Lab OS submission

All instruments, data and replays are simulated. No real hardware was used.

**Result: 0.017555 stock → 0.682576 tuned (+0.665022).** Five complete team executions of the judge-route command, each reusing the same three public harness seeds used in checkpoint selection, give this equal-weight mean across six simulated suites. This is not an official judge score. Without ScreenCheck the same runs give 0.021066 stock → 0.635758 tuned (+0.614693) across the other five suites. An ancestor corpus included ScreenCheck behavior informed by a reserved grader; exact per-save exposure is unknown. All five runs reuse the same public cases at harness indices 0 to 2 that we used for checkpoint selection. They measure repeatability on those cases, not performance on fresh judge cases.

## What we submitted

- Track: `ft-gemma`. Team lead: @aktanazat. No best-use partner track is claimed.
- Public fork branch: [aktanazat/halo, lab-os-ft-gemma](https://github.com/aktanazat/halo/tree/lab-os-ft-gemma). The judged revision is the last commit on that branch at cutoff.
- Base: `google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.
- Merged nominee: `labos-halo/gemma-4-26b-a4b-lab-os-merged@c49843852322be6d949a8776e828b69ac75f7274`.
- Adapter: `labos-halo/gemma-4-26b-a4b-lab-os-lora@d39aa73cbc79a4db6cd145a8fca583fa86cdec0c`.
- Training data: `labos-halo/lab-os-train@e7150ff672e5524162f986b6e2c86b0b5232818f`. See the [dataset card](DATASET_CARD.md#pinned-dataset-and-access) for access and rights.

Lab OS teaches one model to check simulated instrument state and limits, act through tools and verify the readback. The final training stage continued a pinned LoRA with solver demonstrations and replayed trajectories. We merged the save at update 10, out of 50 completed updates. See the [writeup](WRITEUP.md) for per-suite scores and the [evidence appendix](EVIDENCE.md) for individual runs, hashes and earlier development results.

## Reproduce

From the submitted checkout root, inside the digest-pinned [Halo image](JUDGE_ROUTE.md#section-5-score-stock-and-trained-on-matched-cases), run:

```sh
python3 -B projects/lab_os_halo/submission/eval_command.py --seeds 3
```

Use one 80 GB GPU. The two earlier team rehearsals took about 51 minutes each on an A100 80GB PCIe; judge-hardware timing was not measured. Require all six suites for both arms at harness indices 0, 1 and 2. A failed Bubblewrap preflight can omit Manual2Driver despite exit 0, and passing preflight does not give drivers per-case filesystem or network confinement. This route requires the submitted checkout and a hash-locked SciPy wheel installation; it does not satisfy Section 2's clean Halo-base, no-install contract.

For the training command, recipe and placement plan, see [the final-stage route](JUDGE_ROUTE.md#final-training-stage), the [model card](MODEL_CARD.md) and the [manifest](submission.yaml). The replay starts from the pinned parent adapter, not stock, and matching preprocessing does not establish training reproduction. The [recorded exhibit](https://labos-halo-lab-os.static.hf.space/) is not a live model call. The X post URL field stays blank until posted, then must be filled before cutoff.

## Acknowledgment

Davis Rens acknowledges and approves agent-authored changes to this repository for the ft-gemma submission.

- Rules read and accepted by: @aktanazat, 2026-12-01
