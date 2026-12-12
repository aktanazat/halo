# Friday ScreenCheck vision and native-text SFT launch kit

**Decision: ScreenCheck beforehand; no provider submission is approved by this kit.** Lab OS and all episodes here are simulated. Start with a one-update, save-and-reload smoke on the same provider and image as the pilot. HF Jobs H200x8 is the conditional pilot route. Nebius B200x8 is blocked at both requested ceilings. These are launch and evaluation instructions, not a trained-model result.

## Copyable offline previews

From `labos/train/sft` with Python 3.12+, no provider CLI, account, data, secrets, or network needed:

```sh
python launch.py --provider modal --phase smoke --dry-run
python launch.py --provider nebius --phase pilot --dry-run
python launch.py --provider hf --phase pilot --dry-run
```

Exit 0 means the local preview was printed, not that the payload or a provider was admitted. For HF smoke change `--phase pilot` to `--phase smoke`. The same switch for Modal pilot shows why it cannot run. The Nebius adapter gives the provider's minimum serverless duration and the VM stop command, not a submit command. The example `friday-preview` ID is rejected during preparation.

## Recipe, data and checkpoint selection

- Lab OS: `d5855c499ed4e601e1377a991d942e25f4689545`. Use Aktan's `evals/halo_configs/gemma4_screencheck_sft.yaml`. Halo release: `v1.3.0`, `14a6ce3199ce22005bd683e8f60c67391637b4bc`. Gemma: `google/gemma-4-26B-A4B-it` at `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.
- Use the balanced 288-trajectory ScreenCheck `sft_train.jsonl` as the source. It contains PNG data URLs in user turns and JSON action strings in assistant turns. Pass only the encoded wire derivative to `launch.py --data`; Datasets can otherwise reinterpret nested JSON-looking assistant content as a dict that Halo rejects. The encoding serializes the `messages` column as a single JSON string per row, which Halo's row map intentionally decodes. Do not stage episode audits, dev or holdout cases, manifests, or any whole-repository archive. Require the generator and leak audit evidence, and pin the wire file and original recipe separately.
- Preserve SDPA, no packing, 16,384-token limit, frozen vision tower, full language tuning (no PEFT), EP8, FP32 expert math, per-rank batch 1, gradient accumulation 4, seed 0, cosine LR and peak LR `5e-6`. Retain the shipped deterministic 2% internal split; this is not the frozen comparison. Explicitly set BF16, `train_on_completions_only: true`, `report_to: none`, `push_to_hub: false`, `save_only_model: true`, and disable in-job eval. `sft.yaml` is emitted as JSON, which is valid YAML and avoids coercing `none` into a null or unquoted value.
- Smoke: one optimizer update, warmup 0, save `checkpoint-1`. Inspect ranks/topology, actual pixel and token throughput, peak RAM/VRAM, finite nonzero loss, time to initial batch, one update duration, save time, shard completeness and successful reload from private storage. Pilot: predeclare 18 updates and `checkpoint-18`, warmup 2, one final weights-only checkpoint. Halo v1.3.0 EP is orthogonal to DP; for eight ranks and no other active axes, the nominal effective batch is 32 trajectories. Internal splitting, partial last batches and sampler behavior mean 18 steps is roughly two passes, not an observed example count. Confirm logs. Start only if the matching smoke gives enough margin for cold startup, 18 updates and final save/readback. Timeouts or partial saves do not change the selected checkpoint. Do not use frozen outcomes to choose a checkpoint.
- The `gemma4-26b-a4b-labos-sft-lora.yaml` course is **native-text task competence only**. It uses the `prompt` and `tools` fields, not `messages`; 40,960 tokens, packed EP8, rank-64 LoRA and different target modules and runtime. It has no safety-refusal coverage and does not stand in for vision. Text preparation requires the successful full-corpus mask-audit receipt described below; a separate data review and shape-specific smoke are still required before live use. Do not interpret the vision's runtime or performance as a text estimate.

Encode the generator file locally with the standard library. The target must be a fresh file:

```sh
python check_cpu.py --encode-vision "$SCREEN_CHECK_RAW" "$SCREEN_CHECK_WIRE"
shasum -a 256 "$SCREEN_CHECK_RAW" "$SCREEN_CHECK_WIRE"
```

## Cost and admission

Treat these as ceilings, not authorizations. Dollar figures below are public reference estimates, not receipts or verified live quotas. One concurrent job, no automatic retry, no reservations, no public artifact, and a bounded retention/egress budget are prerequisites. Charge side resources and expected stop/billing lag even if compute credits are available. Refuse if any all-in component cannot be bounded. Do not purchase a subscription to satisfy these gates.

| Provider | Provider-side wall limit | Compute reference | Decision |
| --- | --- | --- | --- |

References: [Modal pricing](https://modal.com/pricing), [Modal budgets](https://modal.com/docs/guide/budgets), [Modal timeouts](https://modal.com/docs/guide/timeouts), [HF Jobs pricing](https://huggingface.co/docs/hub/jobs-pricing), [HF resource-group limits](https://huggingface.co/docs/hub/security-resource-groups#spend-limits), [Nebius serverless management](https://docs.nebius.com/serverless/jobs/manage), [Nebius serverless rates](https://docs.nebius.com/serverless/pricing-quotas), [Nebius budgets](https://docs.nebius.com/signup-billing/budgets), [Nebius stop CLI](https://docs.nebius.com/cli/reference/compute/instance/stop).

## Prepare the reviewed private bundle

Proceed only with a documented owner decision, verified quota, exact GPU/image compatibility, matching smoke for a pilot, a live provider-enforced compute bound and a numeric worst-case bound for all other charges. Modal workspace usage limit is the hard pre-credit outer cap; an Environment compute limit alone does not cover storage or egress. Do not commit approvals or credentials. `--prepare` validates the local receipt but cannot independently query or set live controls. A receipt is not authorization to bypass independent verification.

In a local JSON receipt, record `provider`, `phase`, `run_id`, `course` (`vision`), `wall_seconds`, `namespace` (Modal environment or HF org), `resource_group` (HF group ID or JSON `null` for Modal), `storage`, `image`, `data_sha256`, `recipe_sha256`, `owner_approval_reference`, `provider_limit_reference`, `data_review_reference`, `private_storage: true`, `bounded_side_resources: true`, `provider_limit_usd` (verified remaining job compute allowance in the isolated scope), `side_bound_usd` (worst-case additional charges), and `matching_smoke_reference` for a pilot. The latter must prove this exact recipe family, dataset, image and shape can write and reload a checkpoint. Resolve the actual immutable `public.ecr.aws/whitecircle/halo@sha256:...` digest for the `blackwell-1.3.0` Modal image or `hopper-1.3.0` HF image before preparation. A mutable tag is never accepted for preparation. Cache/model transfer and storage limits must be agreed before any staging.

Example for a future authorized HF pilot, executed from `train/sft` on the operator's host with PyYAML installed:

```sh
python launch.py --provider hf --course vision --phase pilot \
  --run-id "$RUN_ID" --lab-os-src "$LAB_OS_SRC" --data "$SCREEN_CHECK_WIRE" \
  --namespace "$HF_ORG" --resource-group "$HF_GROUP" --storage "$HF_BUCKET" \
  --image "$HALO_DIGEST_IMAGE" --admission "$LOCAL_APPROVAL_JSON" --prepare "$STAGING/$RUN_ID"
```

For native text, audit the entire pinned `<work>/SFTTraces/data/train.jsonl` using the local pinned Halo sources and Gemma assets, not the sample. Its SHA-256 is `ee731a56471e331b1882ec6f47ff6571bb0fe07dcb3be9bc24b2628a0995c0f9` (474 rows). On the authorized CPU host, after installing the audit dependencies:

```sh
python check_cpu.py --halo "$HALO" --assets "$ASSETS" --text-mask "$TEXT_TRAIN" --receipt "$TEXT_MASK_RECEIPT"
```

TRL 1.14.2 uses generation spans for `assistant_only_loss` (`trl/trainer/sft_trainer.py:1265-1275,1601-1609`), but the pinned Gemma 4 `chat_template.jinja:227-234,245-264,269-320,369-373` has no generation tags. Halo `halo/data/collators/factory.py:64-78,105-107` selects the packed completion collator; `halo/data/collators/packing.py:238-275` applies completion spans from `halo/data/completion_spans.py:180-221,303-314`, including the stop token. The Gemma tool-response opener is a stop token, so it was supervised. The staged text mask removes non-assistant supervision from Halo's labels rather than enabling previously masked tokens; its full-corpus receipt is required before preparation.

The Mac `maskfix-final` full-corpus audit exited 0 with the pinned tokenizer and template. Across all 474 text rows, before/after supervised counts were assistant payload and tool calls 301,955/301,955, assistant headers 1,422/0, tool replies 13,786/0, and system, user and other tokens 0/0. All 13,786 assistant targets were complete. Across all 288 vision rows, assistant payload was 61,334/61,334, assistant closers 2,400/2,400, assistant headers 7,200/0, and system, user, image and other tokens 0/0. All 2,400 vision targets were complete. Vision's after counts are an analysis of the corrected mask only: the existing vision trainer remains unchanged and still supervises its headers. The receipt is `<local-path>`.

The command must complete successfully and write a fresh receipt. Preparation checks its `labos.sft.mask-audit.v1` schema, pinned base model and revision, the exact corpus digest and row count, `passed: true`, zero `nonassistant_supervised`, positive and equal assistant/complete target counts, and digests of the current `check_cpu.py` and `masking.py`. The receipt is evidence of the audit, not owner approval. Create a separate admission receipt as above with `course: "text"` and the SHA-256 of `gemma4-26b-a4b-labos-sft-lora.yaml` as `recipe_sha256`. The same provider, isolation, budget, image and matching-smoke gates apply:

```sh
python launch.py --provider hf --course text --phase smoke \
  --run-id "$RUN_ID" --lab-os-src "$LAB_OS_SRC" --data "$TEXT_TRAIN" \
  --mask-audit "$TEXT_MASK_RECEIPT" --namespace "$HF_ORG" --resource-group "$HF_GROUP" \
  --storage "$HF_BUCKET" --image "$HALO_DIGEST_IMAGE" \
  --admission "$LOCAL_APPROVAL_JSON" --prepare "$STAGING/$RUN_ID"
```

The text smoke is one update; the predeclared text pilot is eight updates after a successful matching smoke. The CPU mask audit does not establish text GPU fit, runtime, persistence or reload. Combined vision+text training is not supported: the courses have incompatible row schemas, collators, packing and model-tuning recipes, and a safe mixed trainer and its masking have not been reviewed.

For Modal smoke use `--provider modal --phase smoke --namespace "$MODAL_ENV" --storage "$MODAL_VOLUME"`, omit `--resource-group`, and use the approved B200 image digest. Vision preparation creates `train.jsonl`, `sft.yaml`, `run_sft.py`, `plan.json`; text also stages `masking.py` and `mask_audit.json`. Stage only these bundle files to a new `$RUN_ID/` on the approved private volume/bucket, never to a public Hub repository. Check digests after staging. Modal mounts `/mnt/halo`, launches the one remote smoke input and commits the volume on success; HF mounts the private bucket read/write at `/outputs`. Inspect the output command and use it only after a separate go decision. The execution script validates staged digests and runs eight-rank `torchrun`; text starts the pinned Halo trainer through the staged audited masking entrypoint, while vision invokes Halo directly. Provider wall time also includes initialization and persistence overhead outside the inner trainer deadline. In HF, the trainer deadline is 720s / 2520s from the entrypoint; it includes the trainer's checkpoint write, not just optimization. The remaining time is for provider overhead and finished-archive handling, not a guarantee of a flush. A timeout, missing or unreadable shard, shape mismatch, or failure to reload is a failed phase. Download the completed `ready.json` and all checkpoint objects from a separate authorized process after the job stops, verify the safetensors/shard index and saved processor/template, then reload. Do not claim success from a `ready.json` alone. Cancel any incomplete job, check provider terminal state and final bill, and delete only the preapproved temporary resources after private readback.

## Frozen post-train comparison

Use secure, isolated endpoints with the same serving version, compute/precision, chat template/parser, limits and decoding. Serve the exact untuned revision above and the predeclared, independently reloaded vision checkpoint. Both endpoints must handle actual images and native tools. Pin server defaults to `top_p=1.0` (the client does not send it). Sandbox Manual2Driver before allowing execution of model-produced code, with no access to secrets or other workloads. The endpoint host, credential use and evaluation spend need separate approval.

```sh
python compare.py --lab-os-src "$LAB_OS_SRC" --ready "$PILOT_READY_JSON" \
  --serving-attest "$SERVING_ATTEST_JSON" --base "$BASE_URL,$BASE_MODEL_ALIAS" \
  --tuned "$TUNED_URL,$TUNED_MODEL_ALIAS" --out "$PRIVATE_NEW_RESULTS_DIR"
```

The local serving attestation must match `base` and `tuned` argument strings, `base_model`, `base_revision`, `ready_sha256`, numeric `top_p: 1.0`, and booleans `same_serving_and_decoding`, `both_accept_vision_and_native_tools`, `manual2driver_sandboxed`, `durable_checkpoint_readback_and_reload_verified` set to true. The wrapper verifies digest `0c5af3d863ff4402cc0bd63ea793345bdee822b2241f4d1a32fab1910bdc5d6d` and uses `research/holdout/paired_eval.py` with `[0, 1, 2]`, temperature 0 from the manifest, both arms, all 92 episodes (including 72 ScreenCheck), and no `--suites` filter. A clean pinned git checkout is required. Review all per-suite paired deltas, counts, uncertainty intervals and the ScreenCheck guard. An exit-0 evaluator that produces a partial report becomes a failing wrapper run. Scripted policy contrasts, endpoint smoke subsets and a missing tuned result are not model comparisons.

## Observed Mac CPU verification

No model weights or GPU were used. These checks ran on Mac CPU with the pinned Lab OS and Halo sources, local assets from the pinned Gemma revision (including its published generation config), Transformers 5.24.1, Datasets 5.2.0, TRL 1.14.2, PEFT 0.22.0 and Torch 2.15.0. The final audit used ordinary Halo imports and the real VLM row processor and collator, not a replacement labeler. The Gemma chat template SHA-256 is `ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4`; the upstream recipe SHA-256 is `0938c8d4fb7acdaff5d9e9727e374cd8c4510e439a6e1b9858c636d46c88aa6a`.

| Reviewed data | Bytes | SHA-256 |
| --- | ---: | --- |
| Generator `sft_train.jsonl` | 128,907,502 | `18381d78853ea105d66defe98e3c6757c692f8aa47bbcb353c6f0847dd0ffe71` |
| Trainer wire `screencheck-wire.jsonl` | 129,103,246 | `5b4518e4542c32995b425cccb5a90e27f6f59c585ccba4cf9cf18df4cc9b45c1` |

The original generator file was `<work>/SFTTraces/screencheck_pilot/sft_train.jsonl`, copied to the Mac under the name `screencheck-raw.jsonl`.

The exact wire file is staged on the Mac at `~/sm/data/friday-launch-kit/screencheck-wire.jsonl`, not in any provider storage. The launcher, runner and comparison require that digest. `check_cpu.py --encode-vision screencheck-raw.jsonl screencheck-wire.jsonl` completed before the Mac hash/size audit. `check_cpu.py --halo "$HALO" --assets "$ASSETS" --parse screencheck-raw.jsonl screencheck-wire.jsonl --vision-mask screencheck-wire.jsonl` exited **0** in `friday-final-probes`. On each representation the real `_json_action` parser matched all **2,400 targets across 288 rows**, with zero mismatches. Target counts were 1,296 `assert_visual_readback`, 528 `type_value`, 192 each `select_tab` and `start_run`, 144 `abort_with_reason`, and 48 `dismiss_modal`. Non-streaming Datasets JSON loading exposed all 288 wire rows. The earlier raw-schema diagnostic exited 1 when Halo rejected a dict in an assistant turn; the trainer wire preserves the original string.

| Zero-based wire row | Real / padded length | Exact JSON actions supervised | Assistant payload / header / closer tokens supervised | Image / padding tokens supervised |
| --- | ---: | ---: | ---: | ---: |
| 0 | 3,517 / 3,517 | 9 of 9 | 216 / 27 / 9 | 0 of 2,475 / no padding |
| 16 | 2,135 / 3,517 | 5 of 5 | 157 / 15 / 5 | 0 of 1,375 / 0 of 1,382 |

Both rows masked all system, user and inter-turn tokens. The labels trained the configured `<|turn>model\n` header, verbatim assistant JSON payload and `<turn|>` closer. This used a two-row batch to demonstrate actual padding, not the provider training batch size. It is a two-row exact label check, not a guarantee for all 288 lengths or a model behavior result. `friday-config-parse` exited **0** for the emitted Modal smoke and HF pilot configuration using the four pinned SFT config dataclasses and the Halo YAML parser. The code checked that the unmodified file had BF16 enabled, then disabled it and set `use_cpu` solely for CPU argument instantiation. Halo v1.3.0 `halo/trainers/loop/checkpointing.py:191-231,261-270` publishes trainer state after writing checkpoint sidecars even for this save-only-model path; actual save and reload have not run.

**Historical native-text no-go:** the earlier `check_cpu.py --parse sample.jsonl train.jsonl manifest.jsonl` subcommand exited 0: all 13,786 native calls in 474 train rows dispatched the original arguments as dictionaries; the 50-row sample accounted for 1,493 calls and the separate 1,500-row manifest is metadata only. The earlier `check_cpu.py --halo "$HALO" --assets "$ASSETS" --text-mask sample.jsonl` exited **1**. Its two real documents of 8,647 and 8,648 tokens restarted positions at offsets 0 and 8,647 and supervised all 58 complete tool calls in each, but one `<|tool_response>` opening delimiter per reply was also supervised (58 per document); reply payloads were masked. The published Gemma generation config treats this delimiter as a stop token. The subsequent full-corpus corrected-mask result is recorded above. No safety-refusal coverage is claimed.

`friday-final-gates` exited **0**: `launch.py --dry-run` exited 0 for both Modal phases, Nebius pilot and both HF phases; Modal pilot and Nebius were correctly marked blocked. `compare.py --help` and Ruff 0.9.10 on the five launch-kit Python files exited 0. `launch.py --prepare` rejected an absent receipt (exit 2 in `friday-final-probes`), then rejected offline-only negative fixtures with a missing or insufficient compute bound (exit 2 each), without creating a bundle. The aggregate `friday-final-probes` job exited 1 because the native-text mask gate failed; the vision subprocess independently exited 0.

Skipped: live credentials and quotas, image digests and container execution, real receipt-backed staging, distributed/GPU fit and runtime, GPU checkpoint creation or provider persistence/readback/reload, frozen endpoint comparison, actual billing and spend. No provider request, cloud job, upload or publication was made. CPU evidence supports the vision data and selected mask, not launch authorization or a trained-model claim.
