# Lab OS: an operator for simulated instruments

All instruments, data and replays are simulated. No real hardware was used.

## What we built and why

Lab OS turns a lab instruction into instrument tool calls: read the state, check limits, take an action and verify the readback. The same Gemma model operates across different simulated instruments. Coding a script for every procedure is useful when the sequence is known; a tool-using model can also try to recover when a sensor, instrument or screen does not match the expected state.

**Headline: 0.017555 stock → 0.682576 tuned, a gain of 0.665022 on a 0-to-1 scale.** This is the equal-weight mean over six simulated suites in five complete runs of the judge-route command by our team, not an official judge score. Each run reuses the same three public harness seeds used in checkpoint selection; the seeds are not extra repeats.

## How we trained it

We continued a pinned Gemma 4 26B-A4B-it LoRA adapter with supervised fine-tuning. Each example shows what the assistant should say or call after it sees the current state. The loss was next-token cross-entropy on assistant completions only; no reward weighting or in-training rollouts were used. Simulator scores helped select some replay examples offline.

| Final-stage examples | Distinct rows | Why included |
|---|---:|---|
| Simulated potentiostat solver demonstrations | 207 | Read the cell and choose a suitable measurement, then check the output. |
| Simulated PPMS solver demonstrations | 138 | Set temperature and field in the right order and check that they stabilize. |
| Fixed replay examples from other tasks | 257 | Revisit driver writing, reactor control, chromatography and screen checks. |
| **Total** | **602** | The fixed schedule uses 700 placements, including 98 repeats. |

The job used a fresh optimizer at `4e-6` and 14 placements per update. It completed 50 updates; the submitted model uses the save at update 10, merged into the pinned base. The [recipe](../projects/lab_os_halo/train/halo/union_i/recipe.json) records exact settings; the [dataset card](DATASET_CARD.md) traces the rows and previous training stages.

## Matched six-suite rehearsal

Stock and tuned used the same case identities, prompts and greedy decoding, with no optional guard. Each suite contributes equally; four cases per suite are averaged within each seed. The suites test whether an action actually worked, not just whether a tool call looked right.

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

**What we tried in practice.** We ran simulated bench tasks, overnight schedules and protocol-connector replays. On the overnight schedules an earlier tuned model passed more visits than stock, but the scripted operator led on total passes and no arm completed a successful campaign. Connector replays checked that the simulated protocol path returned the same results as a direct harness call. These are simulated applications, not instrument deployments; the [appendix](EVIDENCE.md) separates them from the submitted model's scores.

## How to reproduce

**Score the submitted weights.** From the submitted checkout root, in the [pinned Halo image](JUDGE_ROUTE.md#section-5-score-stock-and-trained-on-matched-cases), run:

```sh
python3 -B projects/lab_os_halo/submission/eval_command.py --seeds 3
```

This runs stock and tuned on harness indices `0`, `1` and `2`. One 80 GB GPU is needed; the two earlier team rehearsals took about 51 minutes each on an A100 80GB PCIe. Timing on judge hardware was not measured. Check that all six suites scored in both arms. An exit code of zero is not enough: if the Bubblewrap host preflight fails, the wrapper can skip Manual2Driver. If the preflight passes, the driver still runs as a host subprocess without per-case filesystem or network confinement.

The command needs this checkout, the model files and a hash-locked SciPy wheel. It is not a base-checkout, no-install Section 2 run. The [public case generator](../projects/lab_os/evals/run_baselines.py) and [engine](../projects/lab_os/src/lab_os/halo_env.py) define seeded cases; [connector examples](../projects/lab_os_halo/connectors/sequences/) illustrate synthetic inputs, not the protected judge cases.

**Replay the final training stage.** Stage the [pinned data](DATASET_CARD.md#pinned-dataset-and-access), [base model](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) and [parent LoRA](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-lora/tree/03ea7f82321f90e8842d47a9ad45165334eebe92), then follow the [single-node training command](../projects/lab_os_halo/train/halo/README.md#single-node-command). The historical final-stage job on one A100 80 GB archived the selected save after about 36 minutes and finished after about 2 hours 44 minutes. The portable recipe continues from the parent; it does not start from stock. A CPU audit matched all 700 model-facing placements. Two Azure ML replay attempts did not reach an attested optimizer update. A rerun that reproduces the trained weights or scores has not been demonstrated.

**Inspect the artifacts.** [Merged weights](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-merged/tree/c49843852322be6d949a8776e828b69ac75f7274), [selected LoRA](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-lora/tree/d39aa73cbc79a4db6cd145a8fca583fa86cdec0c), [model card](MODEL_CARD.md), [manifest](submission.yaml) and [recorded exhibit](https://labos-halo-lab-os.static.hf.space/).

## What the result does not establish

- **Fresh cases.** All five runs reuse the same public cases at harness indices 0 to 2 that we used for checkpoint selection. They measure repeatability on those cases, not performance on fresh judge cases. Different case IDs alone do not rule out shared structures or prior exposure, especially for CSTR and Manual2Driver.
- **ScreenCheck exposure.** An ancestor corpus included ScreenCheck examples changed after review of a reserved grader. We cannot establish which changed examples reached the inherited checkpoint, whether legacy holdout filtering fed this lineage, or whether early scoring on our own reserved set influenced the training route.
- **Other model capabilities.** The reported benchmark does not test whether instruction following, knowledge, math or general tool use were retained after tuning.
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
