# Lab OS: the call is not the job

All instruments, data and replays are simulated. No real hardware was used.

## What we built and why

Has the sample settled? A temperature command can succeed before the sample is ready for a reading. On a [recorded PPMS task](https://labos-halo-lab-os.static.hf.space/demos.html#demo-ppms), an earlier Lab OS checkpoint saw that the sample hadn’t settled. It requested stabilization, checked that the simulator reported a settled sample, and then took a reading. It passed; stock Gemma ran out of calls without a valid submission. This is a TRAIN replay, not a run of the submitted model. We fine-tuned one open Gemma to plan from instrument state, check limits, act, and use the reply to decide what to do next.

**0.017555 stock → 0.682576 tuned (+0.665022).** The five paired team runs weight six simulated suites equally. Every run reused the same 72 public selection cases per arm at harness indices 0 to 2. That is 144 outcomes per run and 720 across the five, not 720 distinct cases. The scores show repeatability on those cases, not fresh-case performance or official judging.

**Start here:** [Watch the PPMS readback (tuned replay, steps 26 to 29)](https://labos-halo-lab-os.static.hf.space/demos.html#demo-ppms), [compare the five paired summaries](EVIDENCE.md#matched-run-evidence), or [open the three-seed judge command and preflight](JUDGE_ROUTE.md#section-5-score-stock-and-trained-on-matched-cases).

## How we trained it

A tool manual tells you how to ask for a reading. An example can show why you shouldn't take it yet. We wanted the model to learn when to go ahead, when to fix a problem, and when to stop. For the final stage we continued a pinned Gemma 4 26B-A4B-it LoRA. We trained on assistant completions only, with next-token cross-entropy. There was no reward weighting or rollout during training. Simulator outcomes helped select some replay examples offline.

| Final-stage examples | Distinct rows | Why included |
|---|---:|---|
| Simulated potentiostat solver demonstrations | 207 | Read the cell and choose a suitable measurement, then check the output. |
| Simulated PPMS solver demonstrations | 138 | Set temperature and field in the right order and check that they stabilize. |
| Fixed replay examples from other tasks | 257 | Revisit driver writing, reactor control, chromatography and screen checks. |
| **Full final-stage schedule** | **602** | 700 placements over 50 updates, including 98 repeats. |

We started with a fresh optimizer at `4e-6`. We ran 50 updates at 14 example placements per update. We didn't submit the last save. We used the save from update 10, after 140 placements across 135 distinct rows in this stage, and merged it into the pinned base. See the [recipe](../projects/lab_os_halo/train/halo/union_i/recipe.json) and [dataset card](DATASET_CARD.md).

The update-10 save gained more over stock than the previous nominee in some selection blocks and less in others. The comparison with stock measures the full checkpoint, not the effect of the new rows or the learning rate alone.

The [row audit](DATASET_CARD.md#nominee-union-i-u10-continuation-of-a3ba75011e82-u50) replayed all 345 new demonstrations on the pinned simulator, not the 257 inherited replay rows. The [datagen package](../projects/lab_os_halo/train/halo/union_i/datagen/README.md) contains the historical solver and selector. From the retained solver pool, an equivalent command reproduced the receipt and exclusions byte for byte and matched all 345 row hashes. We did not recover the historical Git revision or literal command line. CPU regeneration checks produced slightly different fit values, so use the [pinned dataset](DATASET_CARD.md#pinned-dataset-and-access) for exact retraining inputs.

We publish the final-stage solver, selector and placement plan and pin the 602-row continuation dataset. We provide a continuation recipe from the pinned parent LoRA, not a release of the [full training corpus and generation code](DATASET_CARD.md#reproduction-and-rights) used to train that parent. The rows are pending public release; once available, judges can attempt the documented continuation from the pinned base model and parent LoRA. Neither portable attempt reached an attested optimizer update, and we have not demonstrated reproduced weights or scores. Organizer acceptance of this narrower release scope has not been confirmed.

The organizer asks for a random sample of 100 training rows. For a review limited to the final stage, draw 100 distinct rows uniformly without replacement from the 602-row [pinned Parquet shard](https://huggingface.co/datasets/labos-halo/lab-os-train/blob/e7150ff672e5524162f986b6e2c86b0b5232818f/data/train-00000-of-00001.parquet) once it is public. To review what the submitted save saw at this stage, draw from the 135 distinct indices at updates 1 to 10 in the [placement plan](../projects/lab_os_halo/train/halo/union_i/plan.public.json) instead. In Python 3.11, `import random`; set `indices = range(602)` for the full shard, or `indices = {p["row_index"] for p in placements if p["update"] <= 10}` with `placements` from the plan’s JSON array of that name. Use `random.Random(42).sample(sorted(indices), 100)` for a reproducible example. Join the selected indices to the shard on `row_index`. For an independent review, choose and record your own seed. Neither sample covers inherited lineage.

## Matched six-suite results

We gave stock and tuned the same cases and opening prompts. We used greedy decoding and left LabShield off. From there, each model's own replies and the simulator's readbacks shaped its next turn. Each seed has four cases per suite; all six suites count equally. These are 0-to-1 task scores, not fractions of visits passed.

| Suite | Why it is in the benchmark | Stock | Tuned |
|---|---|---:|---:|
| HPLC (liquid chromatography) | Prepare and run a separation, then inspect its output. | 0.104327 | 0.894451 |
| PPMS (physical property measurement system) | Sequence temperature, field and measurements within limits. | 0.001001 | 0.471988 |
| Potentiostat | Set up an electrochemistry measurement and read it back. | 0.000000 | 0.675838 |
| CSTR (stirred-tank reactor) | Respond to changes in reactor state while respecting limits. | 0.000000 | 0.844739 |
| Manual2Driver | Turn a protocol description into a driver that passes executable checks. | 0.000000 | 0.291776 |
| ScreenCheck | Read the visible state and take the correct next action. | 0.000000 | 0.916667 |
| **Equal-weight mean** | | **0.017555** | **0.682576** |

The [five paired summaries](EVIDENCE.md#matched-run-evidence) cover two earlier rehearsals and three public-tree reruns with matching weight objects. All five pairs favored the tuned model. The gain ranged from **+0.646892 to +0.685190**. The public evidence is a summary, not the raw receipts. The third public-tree rerun did not use the final submission checkout.

**Without ScreenCheck:** **0.021066 stock → 0.635758 tuned (+0.614693)** on the other five suites from the same runs. We show this cut because a reserved ScreenCheck grader informed changes to training sources in the weight lineage. The gain does not depend on ScreenCheck alone; omitting it does not clear the other suites of prior exposure.

**General capability check.** On [2,641 matched items](EVIDENCE.md#general-capability-check) for instruction following, knowledge, math and tool use, the observed changes ranged from −0.4 to +2.5 percentage points. Every reported paired 95% interval includes zero. This team check is separate from the lab score and official judging, and does not establish equivalent general capability.

**The script passed the most visits on ten simulated development nights.** On ten simulated development nights, stock passed 34 of 170 visits. On the same schedule, the earlier B100 adapter passed 69 and the script passed 76. We also tried a separate five-night test with repeated batches. B100 logged 447 simulated safety violations. The script logged one. No arm completed a successful campaign on either schedule. Neither test used the submitted model. We used the [connector check](EVIDENCE.md#simulated-protocol-applications) to ask whether instrument replies matched across interfaces. Across 30 sequences, outputs from 339 actions matched direct simulator calls byte for byte. That tests integration, not model behavior or physical fidelity.

## How to reproduce

**Run stock and the submitted model on the same cases.** From the submitted checkout root, run this command inside the [pinned Halo image](JUDGE_ROUTE.md#section-5-score-stock-and-trained-on-matched-cases):

```sh
python3 -B projects/lab_os_halo/submission/eval_command.py --seeds 3
```

Use the matched pairs at harness indices `0`, `1` and `2`. Require four scored cases per suite in each arm at each index. Keep scored model failures; reject missing cases and infrastructure failures. Exit 0 is not enough: a failed Bubblewrap preflight can omit Manual2Driver. Reject `jail_unavailable` or `jail_unavailable.txt` in any arm or index. Even if preflight passes, the driver runs as a host subprocess without per-case filesystem or network confinement.

The organizer’s 30-minute setup limit excludes evaluation and retraining. The two earlier rehearsals timed the full paired command at about 51 minutes each on one A100 80GB PCIe, not judge hardware. Anonymous cold setup within the limit was not verified. The route needs the submitted checkout, pinned weights and a hash-locked SciPy wheel; it does not meet Section 2’s clean Halo-base, no-install contract. See the [host requirements](JUDGE_ROUTE.md#host-requirements).

**Replay the final training stage.** Stage the [pinned data](DATASET_CARD.md#pinned-dataset-and-access), [base model](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) and [parent LoRA](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-lora/tree/03ea7f82321f90e8842d47a9ad45165334eebe92), then follow the [single-node training command](../projects/lab_os_halo/train/halo/README.md#single-node-command). The dataset card records release status; anonymous access to the data pin was not verified in the rehearsal. On one A100 80 GB, the historical final-stage job archived the selected save about 36 minutes after job start and finished the schedule after about 2 hours 44 minutes, excluding queue and initialization before job start. The portable recipe continues from the parent; it does not start from stock. A CPU audit matched all 700 model-facing placements. Two Azure ML replay attempts did not reach an attested optimizer update. A rerun that reproduces the trained weights or scores has not been demonstrated.

**Inspect the artifacts.** [Merged weights](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-merged/tree/c49843852322be6d949a8776e828b69ac75f7274), [selected LoRA](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-lora/tree/d39aa73cbc79a4db6cd145a8fca583fa86cdec0c), [model card](MODEL_CARD.md), [manifest](submission.yaml) and [recorded TRAIN demos from an earlier checkpoint](https://labos-halo-lab-os.static.hf.space/demos.html#recorded) (stock versus the earlier checkpoint, not the submitted model or live calls).

## What the result does not establish

- **Fresh cases.** We report no score on independently chosen cases. Selection used harness indices 0 through 8, including the three rerun indices. The [suite runner](../projects/lab_os/evals/run_baselines.py) derives seeds for the [simulator](../projects/lab_os/src/lab_os/halo_env.py); the submitted command takes a count starting at 0, not a list of fresh IDs. For a fresh-item check, select cases separately, check for exact and near duplicates against training, then run both models on the same cases with matched decoding. A different ID alone does not establish independence, especially for CSTR and Manual2Driver. [Connector examples](../projects/lab_os_halo/connectors/sequences/) are illustrations, not protected judge cases.
- **ScreenCheck and inherited exposure.** Review of a reserved ScreenCheck grader informed changes to 5,024 of 6,300 source episodes. A weight ancestor’s training corpus included examples that incorporated those changes. Which changed examples the inherited save consumed, whether a legacy filtered artifact fed the chain, and whether final replay rows descend from changed examples are unresolved. The [integrity record](EVIDENCE.md#selection-training-and-integrity) also details quarantined Manual2Driver work and the possible indirect influence of early reserved-set work. These are scoped findings, not organizer clearance.
- **Efficiency.** Across two team rehearsals on the reused selection cases, the tuned arm recorded a median of 23 tool or GUI-action attempts per case, versus 60 for stock. These [matched counts](../projects/lab_os_halo/submission/EFFICIENCY.md#matched-judge-harness-action-counts) do not measure token use or model latency.
- **Hands-free or safe operation.** Even in simulation, failures and interventions remained and the scripted operator won on total overnight passes. We tried checking calls before dispatch. In a separate TRAIN fill-night comparison, the team reported fewer native simulated violations with [LabShield v2](EVIDENCE.md#labshield-v2-separate-fill-night-comparison) than with v1, but also reported irreversible simulated damage in two visits that were clean with the guard off. We didn't promote it. The underlying v2 campaign receipts are not included. No physical deployment or real-world safety claim follows from these results.

## Third-party materials

- [Google Gemma 4 26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52), Apache-2.0 per the pinned model card and [license](https://ai.google.dev/gemma/docs/gemma_4_license).
- [White Circle Halo](https://github.com/whitecircle/halo): competition base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`; training SDK `14a6ce3199ce22005bd683e8f60c67391637b4bc`. Evaluation image: vLLM `0.32.0`, Halo `1.3.0`.
- Versioned [connector libraries](../projects/lab_os_halo/connectors/requirements-connectors.txt), plus the protocol, documentation and prior-driver references in the [manifest](submission.yaml). The simulators are not vendor implementations; protected manuals are not included.

## Team

Team lead: @aktanazat

## Platforms used

| Platform | What we used it for |
|---|---|
| Azure ML and Azure Blob | Historical final-stage training, team evaluations and versioned artifact custody. |
| Hugging Face | Distribution of the model, adapter, pinned dataset and writeup. See the dataset card for access. |
| Google Cloud Spot and Cloud Storage | Earlier training experiments and artifact custody, not the headline measurement. |
| Mac CPU | Offline digest and input reconstruction checks. |
| Lovable, Modal, Baseten and White Circle hosted policies | Prototype, historical verification, teacher pilot and simulated checks, respectively. These were experiments, not selected training or scoring routes. |

No best-use partner track is claimed.
