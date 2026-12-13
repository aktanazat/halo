# Lab OS: an operator for simulated instruments

All instruments, data and replays are simulated. No real hardware was used.

## What we built and why

Lab OS turns a lab instruction into instrument tool calls: read the state, check limits, take an action and verify the readback. The same Gemma model operates across different simulated instruments. Coding a script for every procedure is useful when the sequence is known; a tool-using model can also try to recover when a sensor, instrument or screen does not match the expected state.

**0.017555 stock → 0.682576 tuned (+0.665022).** Five runs each scored 144 outcomes on the same 72 public cases per arm, with six suites weighted equally. Those cases were used for checkpoint selection. The 720 outcomes show repeatability, not fresh-case performance or official judge scores.

## How we trained it

We continued a pinned Gemma 4 26B-A4B-it LoRA adapter with supervised fine-tuning. Each example shows what the assistant should say or call after it sees the current state. The loss was next-token cross-entropy on assistant completions only; no reward weighting or in-training rollouts were used. Simulator scores helped select some replay examples offline.

| Final-stage examples | Distinct rows | Why included |
|---|---:|---|
| Simulated potentiostat solver demonstrations | 207 | Read the cell and choose a suitable measurement, then check the output. |
| Simulated PPMS solver demonstrations | 138 | Set temperature and field in the right order and check that they stabilize. |
| Fixed replay examples from other tasks | 257 | Revisit driver writing, reactor control, chromatography and screen checks. |
| **Full final-stage schedule** | **602** | 700 placements over 50 updates, including 98 repeats. |

The job used a fresh optimizer at `4e-6` and 14 example placements per update. It completed 50 updates. We submitted the save from update 10, after 140 placements across 135 distinct rows in this stage, merged into the pinned base. See the [recipe](../projects/lab_os_halo/train/halo/union_i/recipe.json) and [dataset card](DATASET_CARD.md).

The [row audit](DATASET_CARD.md#nominee-union-i-u10-continuation-of-a3ba75011e82-u50) replayed all 345 new demonstrations on the pinned simulator. The [datagen package](../projects/lab_os_halo/train/halo/union_i/datagen/README.md) contains the historical solver and selector. From the retained solver pool, an equivalent command reproduced the receipt and exclusions byte for byte and matched all 345 row hashes. We did not recover the historical Git revision or literal command line. CPU regeneration checks produced slightly different fit values, so use the [pinned dataset](DATASET_CARD.md#pinned-dataset-and-access) for exact retraining inputs.

Inherited replay covers other tasks, including chromatography and reactor control. The benchmark measures the checkpoint as a whole, not each source’s contribution. For the organizer’s random review of the final-stage corpus, sample 100 of the 602 rows uniformly without replacement from the [pinned Parquet shard](https://huggingface.co/datasets/labos-halo/lab-os-train/blob/e7150ff672e5524162f986b6e2c86b0b5232818f/data/train-00000-of-00001.parquet) once it is public. To review exposures to the submitted save instead, sample 100 rows uniformly without replacement from the 135 distinct `row_index` values for updates 1 to 10 in the [public placement plan](../projects/lab_os_halo/train/halo/union_i/plan.public.json). Neither sample covers inherited lineage.

## Matched six-suite results

Stock and tuned used the same cases, prompts and greedy decoding, without LabShield. We average four cases per suite within each seed and give each suite equal weight. These are 0-to-1 simulator task scores, not visit pass rates. A plausible tool call can still leave the instrument in the wrong state.

| Suite | Why it is in the benchmark | Stock | Tuned |
|---|---|---:|---:|
| HPLC (liquid chromatography) | Prepare and run a separation, then inspect its output. | 0.104327 | 0.894451 |
| PPMS (physical property measurement system) | Sequence temperature, field and measurements within limits. | 0.001001 | 0.471988 |
| Potentiostat | Set up an electrochemistry measurement and read it back. | 0.000000 | 0.675838 |
| CSTR (stirred-tank reactor) | Respond to changes in reactor state while respecting limits. | 0.000000 | 0.844739 |
| Manual2Driver | Turn a protocol description into a driver that passes executable checks. | 0.000000 | 0.291776 |
| ScreenCheck | Read the visible state and take the correct next action. | 0.000000 | 0.916667 |
| **Equal-weight mean** | | **0.017555** | **0.682576** |

The five paired gains were **+0.661142**, **+0.676412**, **+0.646892**, **+0.655473** and **+0.685190**. The [run-by-run evidence](EVIDENCE.md#matched-run-evidence) distinguishes the earlier team checkout from the later public-tree runs.

**Without ScreenCheck**, the same five runs average **0.021066 stock → 0.635758 tuned** across the other five suites, a gain of **0.614693**. This shows that the measured gain does not depend on ScreenCheck alone; it does not clear the remaining suites of prior exposure.

**What we tried in practice.** In ten simulated development nights, the earlier B100 adapter passed 69 of 170 visits, stock passed 34 and the scripted operator passed 76. On a separate repeated-batch schedule, B100 logged 447 simulated safety violations versus one for scripted. No arm completed a successful campaign on either schedule. Across 30 connector sequences, outputs from 339 actions matched direct simulator calls byte for byte. These results do not measure the submitted checkpoint or a physical deployment. See the [evidence appendix](EVIDENCE.md).

## How to reproduce

**Score the submitted weights.** From the submitted checkout root, in the [pinned Halo image](JUDGE_ROUTE.md#section-5-score-stock-and-trained-on-matched-cases), run:

```sh
python3 -B projects/lab_os_halo/submission/eval_command.py --seeds 3
```

This runs stock and tuned on harness indices `0`, `1` and `2`. The two earlier team rehearsals took about 51 minutes each on one A100 80GB PCIe. Timing on judge hardware was not measured. Check that all six suites scored in both arms. An exit code of zero is not enough: if the Bubblewrap host preflight fails, the wrapper can skip Manual2Driver. If any arm or index reports `jail_unavailable` or writes `jail_unavailable.txt`, do not compare that run with the six-suite result. If the preflight passes, the driver still runs as a host subprocess without per-case filesystem or network confinement.

The organizer’s 30-minute setup limit excludes evaluation and retraining. The 51-minute rehearsals timed the full paired command, not setup. We did not verify anonymous cold setup within the limit. The route needs the submitted checkout, pinned weights and a hash-locked SciPy wheel; it does not meet Section 2’s clean Halo-base, no-install contract. See the [host requirements](JUDGE_ROUTE.md#host-requirements).

**Replay the final training stage.** Stage the [pinned data](DATASET_CARD.md#pinned-dataset-and-access), [base model](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) and [parent LoRA](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-lora/tree/03ea7f82321f90e8842d47a9ad45165334eebe92), then follow the [single-node training command](../projects/lab_os_halo/train/halo/README.md#single-node-command). The dataset card records release status; anonymous access to the data pin was not verified in the rehearsal. On one A100 80 GB, the historical final-stage job archived the selected save about 36 minutes after job start and finished the schedule after about 2 hours 44 minutes, excluding queue and initialization before job start. The portable recipe continues from the parent; it does not start from stock. A CPU audit matched all 700 model-facing placements. Two Azure ML replay attempts did not reach an attested optimizer update. A rerun that reproduces the trained weights or scores has not been demonstrated.

**Inspect the artifacts.** [Merged weights](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-merged/tree/c49843852322be6d949a8776e828b69ac75f7274), [selected LoRA](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-lora/tree/d39aa73cbc79a4db6cd145a8fca583fa86cdec0c), [model card](MODEL_CARD.md), [manifest](submission.yaml) and [recorded TRAIN demos from an earlier checkpoint](https://labos-halo-lab-os.static.hf.space/demos.html#recorded) (stock versus the earlier checkpoint, not the submitted model or live calls).

## What the result does not establish

- **Fresh cases.** We report no score on independently chosen cases. Selection used harness indices 0 through 8, including the three rerun indices. The [suite runner](../projects/lab_os/evals/run_baselines.py) derives seeds for the [simulator](../projects/lab_os/src/lab_os/halo_env.py); the submitted command takes a count starting at 0, not a list of fresh IDs. For a fresh-item check, select cases separately, check for exact and near duplicates against training, then run both models on the same cases with matched decoding. A different ID alone does not establish independence, especially for CSTR and Manual2Driver. [Connector examples](../projects/lab_os_halo/connectors/sequences/) are illustrations, not protected judge cases.
- **ScreenCheck exposure.** Review of a reserved ScreenCheck grader informed changes to 5,024 of 6,300 source episodes. Examples derived from that source entered a weight ancestor’s training corpus. The [integrity record](EVIDENCE.md#selection-training-and-integrity) explains why exposure at the inherited save and the effect of earlier reserved-set work remain unresolved.
- **Other model capabilities.** The reported benchmark does not test whether instruction following, knowledge, math or general tool use were retained after tuning.
- **Efficiency.** We report no matched improvement in token count, tool calls or latency for the submitted model. The [setup measurements](../projects/lab_os_halo/submission/EFFICIENCY.md) cover dependency installation, not model speed.
- **Hands-free or safe operation.** Even in simulation, failures and interventions remained and the scripted operator won on total overnight passes. No physical deployment or real-world safety claim follows from these results.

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
