# Halo training: Union-I final stage

All instruments, data and replays are simulated. No real hardware was used.

The nominee is the save at optimizer update 10 of Union-I completion-only LoRA supervised fine-tuning, which completed 50 updates after initialization from the R1v3 u50 adapter. It is not the output of `sft_labos.yaml` or the stock Halo CLI. The historical Azure ML command was `python -B rl_guest.py launch.json ${{outputs.native}}`. The literal command in `finetune.command` records what ran, not a command to run on a clean checkout. The Azure envelope is private. [`union_i/kit/r1.yaml`](union_i/kit/r1.yaml) is the byte-identical Halo config, [`union_i/recipe.json`](union_i/recipe.json) binds the overrides and inputs, and [`union_i/source-pins.json`](union_i/source-pins.json) records historical and portable source hashes.

The run used a fixed, ordered mix of deterministic simulator-solver demonstrations and replayed trajectories. The custom Halo `DistributedSFTTrainer` used next-token cross-entropy on assistant completions, normalized by the number of supervised tokens in each update. Any rollout sampling and outcome filtering happened before training. The optimizer did not use rewards or sample new rollouts. The run used one A100 80 GB, expert parallel size 1 with grouped GEMM, microbatch 1, accumulation 14, a fresh optimizer, a constant learning rate of `4e-6` with zero warmup, trainer seed `6530000` and data seed `6530001`. The 602 distinct rows fill 700 scheduled placements. The trainer saves at updates 10, 20, 30, 40 and 50. The CLI value `--save_steps=25` is an inherited setting checked by the trainer; a callback supplies the actual save cadence. Do not replace the 50-update schedule with a 10-update run.

## Inputs

The container does not download inputs. Stage the following in a host directory named by `ASSETS`:

| Path | Source and scope |
| --- | --- |
| `base/` | Files named in `recipe.json` from `google/gemma-4-26B-A4B-it` revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. Provide regular file paths accessible inside the mount, not Hub cache links pointing outside it. About 52 GB. Observe the model license. |
| `parent/` | `adapter_config.json` and `adapter_model.safetensors` from the [public R1v3 u50 LoRA revision](https://huggingface.co/labos-halo/gemma-4-26b-a4b-lab-os-lora/tree/03ea7f82321f90e8842d47a9ad45165334eebe92). Use the two hashes in `recipe.json`, not the inherited Hub checksum manifest at that revision. The native parent tar is a lineage pin; the restore uses only these two members and does not resume trainer state. |
| `halo-sdk.tar` | Use `git archive --format=tar 14a6ce3199ce22005bd683e8f60c67391637b4bc > "$ASSETS/halo-sdk.tar"` from a clean clone containing the [historical Halo commit](https://github.com/whitecircle/halo/commit/14a6ce3199ce22005bd683e8f60c67391637b4bc). The hash in `recipe.json` is for the uncompressed tar. The launcher stages only `halo/` and `scripts/training/sft.py`, as the historical guest did. |
| `data/train-00000-of-00001.parquet` | The pinned [redacted training dataset](https://huggingface.co/datasets/labos-halo/lab-os-train/tree/e7150ff672e5524162f986b6e2c86b0b5232818f), scheduled to become public at `2026-12-13 at 12:00 UTC`. The launcher checks both the shard hash and the reconstructed LF JSONL hash. It uses [`union_i/plan.public.json`](union_i/plan.public.json) for update and slot order, not the original mix or exposure files. |

After the dataset becomes public, download the pinned shard without credentials:

```sh
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 hf download labos-halo/lab-os-train \
  data/train-00000-of-00001.parquet --repo-type dataset \
  --revision e7150ff672e5524162f986b6e2c86b0b5232818f --local-dir "$ASSETS"
```

The release removes internal source labels from 50 CSTR rows. The shipped plan contains one record per placement with one-based update and slot, the zero-based released row index, and a digest covering input IDs, attention mask, labels, multimodal token types, completion mask and shifted supervised-token count. The launcher derives the trainer's staging contract from the release without changing the historical pins in `recipe.json`. The local checks establish input identity and preprocessing, not rights to use an asset.

## Single-node command

Run from the submitted checkout root on a Linux A100 80 GB host with Docker, the NVIDIA container runtime and host RAM for the 192 GiB container limit. Set `ASSETS` to the absolute input directory and `OUT` to an empty writable absolute directory with at least 10 GB free for retained archives, transient checkpoint writes and the text dataset cache. The container must be able to create the historical mount aliases `/job`, `/inputs`, `/models` and `/work/sdk`.

```sh
docker run --rm --gpus 1 --network none --memory 192g --entrypoint python \
  -v "${PWD}:/repo:ro" -v "$ASSETS:/assets:ro" -v "$OUT:/out" \
  public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5 \
  -B /repo/projects/lab_os_halo/train/halo/union_i/replay_union_i.py
```

No install is needed inside the image. The launcher retains the validated local archives; the selected adapter is `step-10-adapter.tar`. The submitted merged model was made from the historical update-10 adapter and the pinned base at coefficient 1.0. The [judge command](../../../../competition/JUDGE_ROUTE.md#section-5-score-stock-and-trained-on-matched-cases) scores the published merged revision, not the R1v3 initializer or a replayed adapter. This route does not provide a verified merge and matched evaluation of the replayed adapter.

To inspect the command and pins without CUDA, credentials, assets or Docker:

```sh
python -B projects/lab_os_halo/train/halo/union_i/replay_union_i.py --dry-run
```

To verify all 700 placements on CPU without model weights or the parent adapter, stage the shard, SDK tar and only `config.json`, `generation_config.json`, `processor_config.json`, `chat_template.jinja`, `tokenizer_config.json` and `tokenizer.json` under `base/`. Run from the checkout root:

```sh
docker run --rm --network none --memory 6g --entrypoint python \
  -v "${PWD}:/repo:ro" -v "$ASSETS:/assets:ro" \
  public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5 \
  -B /repo/projects/lab_os_halo/train/halo/union_i/replay_union_i.py --verify-plan
```

The training launcher runs the same preprocessing check before starting the optimizer. The CPU check does not compare gradients, trained weights or scores.

The historical worker took about 36 minutes from job start to the selected save's custody and 2 hours 44 minutes to complete the full schedule, not including queue and initialization time before job start. Those are historical observations, not a portable replay benchmark. No within-noise replay has been measured. Earlier stages explain how the initializer was made, but this recipe does not start from stock and does not qualify the Section 2 clean-checkout command.

The launcher checks `portable` source hashes before importing recipe helpers. `deployed` hashes are historical receipts, not verification of the private job bundle.