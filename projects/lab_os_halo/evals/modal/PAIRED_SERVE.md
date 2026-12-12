# Gemma 4 paired serving

This concerns simulated evaluation, not real-hardware validation. The 0.21.0 serving smoke failed at engine startup; the 0.25.0 smoke completed with matching zero-adapter outputs on two prompts, as recorded below. A zero adapter cannot establish correctness of nonzero expert deltas.

## What vLLM 0.21.0 supports

- The [pinned checkpoint configuration](https://huggingface.co/google/gemma-4-26B-A4B-it/raw/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/config.json) identifies `Gemma4ForConditionalGeneration`, a BF16 MoE model with 128 experts and top-8 routing. The [v0.21.0 Gemma 4 implementation](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/model_executor/models/gemma4_mm.py) declares `SupportsLoRA` and maps the language model, vision tower and vision connector. The [vLLM LoRA documentation](https://docs.vllm.ai/en/v0.21.0/features/lora/) describes loading an adapter at startup with `--enable-lora --lora-modules name=path` and selecting its name in the request's `model` field. This is architecture-level support, not proof that a particular checkpoint, adapter target set, rank, or MoE expert adapter loads or produces correct outputs.
- Image input with a language-backbone LoRA is distinct from applying LoRA to the vision tower or connector. v0.21.0 loads the Gemma 4 towers through Hugging Face `AutoModel`; its source does not implement the tower/connector LoRA token-count helpers. Upstream's [Gemma 4 LoRA PR discussion](https://github.com/vllm-project/vllm/pull/39291) explicitly says to support the language model only until tower modules have a vLLM implementation. The [LoRA documentation](https://docs.vllm.ai/en/v0.21.0/features/lora/#lora-support-for-tower-and-connector-of-multi-modal-model) calls tower/connector support experimental and requires model-specific helpers. Do not assume tower or connector weights are applied merely because an adapter loads. Audit its actual target modules and verify application with an isolated vision and native-tool smoke before a comparison.
- The pinned 26B configuration has no audio tower. The [vLLM implementation](https://docs.vllm.ai/en/v0.21.0/api/vllm/model_executor/models/gemma4_mm/) supports video by sampling timestamped images, up to 32 frames, not via a native video tower. The current baseline explicitly disables video and audio. The same source rejects `image_embeds`; image pixels are the relevant input path.
- Size `--max-lora-rank` for the actual adapter rank, not a guessed value; oversized limits consume memory. The [LoRA guide](https://docs.vllm.ai/en/v0.21.0/features/lora/) documents one LoRA per prompt for default multimodal LoRAs and warns against runtime adapter updating outside an isolated trusted environment. Prefer explicit startup registration and explicit model names. A successful `/v1/models` listing alone is not evidence of weight application or behavioral correctness.
- In our actual 0.21.0 A100 smoke, even an attention-only zero adapter failed at engine initialization with `AttributeError: To support LoRA for MoE model, 'get_expert_mapping' must be implemented`. This matches [upstream issue 53470](https://github.com/vllm-project/vllm/issues/53470), which identifies the recursive expert-mapping fix as present from v0.25.0. A separate [upstream issue](https://github.com/vllm-project/vllm/issues/64436) reports failures involving fused 3D expert adapters. Use a faithfully merged checkpoint by default when expert-LoRA correctness has not been established against a trusted reference; successful loading or zero-delta parity does not prove nonzero expert weights are applied.

## Matched evaluation contract

`research/holdout/paired_eval.py` accepts each arm as `URL,model`, where the URL includes `/v1`; both may address the same OpenAI-compatible server, with the base checkpoint name for one and a registered adapter alias for the other. It pairs each frozen manifest episode and sampling seed, evaluates both arms, and retains failures rather than silently dropping pairs. The manifest pins Lab OS commit `d5855c499ed4e601e1377a991d942e25f4689545`, standard difficulty, 60 turns, temperature 0 and 4096 output tokens. The imported harness and simulator must come from the same checkout at that commit, with no tracked changes under `evals` or `src/lab_os`; the manifest and its adjacent checksum must match. The harness omits `top_p`. `--endpoint-top-p-pinned` is an operator attestation that both endpoints independently default to 1.0, not a check performed by the evaluator. Match all other serving and decoding settings, vision processing and native tool handling as well.

The launcher `evals/modal/modal_paired_serve.py` uses vLLM 0.25.0 after the observed 0.21.0 expert-mapping failure, with Transformers 5.8.1, the above base revision, BF16, 65,536 context, six maximum sequences, eager mode, Gemma 4 tool and reasoning parsers, vLLM generation defaults and up to 60 images. It registers the base as `base` and the adapter as `tuned` in the same server. `--generation-config vllm` pins the vLLM sampling defaults, including top-p 1.0, for both arms. The previous base-only baseline used vLLM 0.21.0, so rerun the base within the new paired engine rather than comparing to that older run. The Sandbox blocks egress after checkpoint loading, attaches no secrets and exposes no public endpoint. Manual2Driver can execute generated Python, so do not move the evaluator outside this isolation.

For a real, compatible text-backbone adapter and an independently authorized Sandbox lifetime and budget, from the Lab OS repository root run:

```sh
modal run --timestamps evals/modal/modal_paired_serve.py \
  --adapter /absolute/path/to/real-adapter --mode paired \
  --timeout-seconds 10800 --out /absolute/path/to/new-results
```

The lifetime shown is an example, not a cost authorization or an estimate of sufficient runtime. The command runs the complete manifest with seeds 0, 1 and 2 and the evaluator receives `--base http://127.0.0.1:8000/v1,base` and `--tuned http://127.0.0.1:8000/v1,tuned`. It mounts the pinned `<repo>` checkout and frozen manifest and checksum. Inspect both arms and all errors before drawing conclusions. The maximum adapter rank is 64; adjust it only after confirming the actual adapter configuration and resource implications. Evaluate adapter compatibility and target coverage before launching.

For the serving control, `<work>/LoraServe/make_zero_adapter.py` writes a rank-16 text `q_proj` PEFT-format safetensors adapter with all-zero A and B matrices. PEFT and PyTorch were unavailable in the local Python environment, so the generator writes the format directly rather than instantiating PEFT from the model configuration. The control has zero mathematical delta and is not a trained adapter. The smoke sends two simulated ScreenCheck train-split image prompts to each model at temperature 0, top-p 1, and compares returned messages and finish reasons; it does not evaluate a holdout episode.

```sh
python <work>/LoraServe/make_zero_adapter.py --output <work>/LoraServe/zero-adapter
modal run --timestamps evals/modal/modal_paired_serve.py --adapter <work>/LoraServe/zero-adapter --mode smoke
```

The second smoke has a Modal-enforced 1,800-second Sandbox timeout. The timeout is not a workspace-wide dollar cap and does not bound image-build or transfer charges; reserve budget for those and earlier attempts. Do not retry without reconciling all metered charges against the same authorization. Verify the exact app is stopped and has zero tasks.

## Recorded 0.21.0 smoke

The initial attempt on vLLM 0.21.0 failed before the server was ready or either prompt could be submitted. The Sandbox reported the expert-mapping exception above after loading the base weights. The local Modal command exited 1 after 137.49 seconds; this is failed-run wall time, not successful startup time. Tokens per second and base-versus-tuned output equality are unavailable for this attempt. No conclusion about adapter loading or output parity follows.

## Recorded 0.25.0 smoke

On an A100 80 GB, Sandbox creation to server readiness took 324.917 seconds, including image build and provisioning; total local command wall time was 355.86 seconds. The smoke command exited 0. Two ScreenCheck train-split image prompts produced exactly matching assistant messages and finish reasons for `base` and the all-zero `tuned` adapter under greedy sampling. Completion tokens divided by end-to-end request latency, including input processing and initial-use compilation, were:

| Prompt | Base tokens/s | Tuned tokens/s |
| --- | ---: | ---: |
| 1 | 5.14 | 2.96 |
| 2 | 14.25 | 8.85 |

Each response had 36 completion tokens. These are single-request observations, not steady-state decoding throughput. The responses use nested `arguments`, which the ScreenCheck environment rejects; equality is serving-path evidence, not format compliance or task success. The server logged that vision-tower modules lack a matching Punica wrapper and will be ignored. The zero adapter targets text attention only; do not interpret that warning as support for vision-tower adapter weights.

Charges can update. A nonzero attention adapter versus independently merged weights was not measured within this smoke authorization. In particular the zero result does not show that nonzero LoRA weights, especially MoE expert weights, are applied correctly.

## Fallback

If the adapter cannot be loaded faithfully, its intended vision or connector weights are unsupported, or an image/tool smoke fails, stop rather than compare a silently reduced adapter. Merge the adapter into a full checkpoint using a stack that supports every trained target, then serve the base and merged checkpoints on one GPU if they fit, or sequentially on the same GPU with identical vLLM, template, image processing, server and sampling flags. A merged-checkpoint comparison is not a shared-engine comparison; record that difference, checkpoint provenance and readback. Separately establish image-input and native-tool support. If these conditions cannot be established, report the comparison as blocked rather than substituting the base model or claiming a LoRA result.

## Resumable merged-checkpoint comparison

`evals/modal/modal_paired_holdout.py` plans a separate comparison using two vLLM 0.25.0 servers with matching flags and a fresh base arm. The pinned manifest and three seeds remain unchanged. Native ScreenCheck function calls are applied identically to both arms; physics suites use the original tool transport. Each arm runs up to 16 concurrent episodes by default, with per-episode resume records, request usage and finish-reason coverage. The output cap remains 4096: historical trajectories did not preserve completion-token usage, so their p99.9 cannot be calculated.

The following checks command wiring without spending or using a GPU. Set the four rate and budget variables to authorized values before running it:

```sh
python evals/modal/modal_paired_holdout.py --mode dry-run \
  --volume screencheck-lora-smoke --checkpoint RUN_ID/merged-bf16 \
  --server-timeout-seconds 3300 --startup-timeout-seconds 600 \
  --eval-timeout-seconds 2700 --request-timeout-seconds 120 \
  --server-hourly-usd "${SERVER_HOURLY_USD:?set approved server rate}" --eval-hourly-usd "${EVAL_HOURLY_USD:?set approved evaluator rate}" \
  --ancillary-budget-usd "${ANCILLARY_BUDGET_USD:?set approved ancillary allowance}" --max-spend-usd "${MAX_SPEND_USD:?set approved ceiling}"
```

This is conditional on actual rates, sidecar resource use, provider-enforced lifetimes and allowance adequacy; it is not a provider billing cap and does not guarantee completion. The timeouts can leave partial results.

The live command requires a real merged checkpoint, its independently calculated canonical tree digest, prebuilt server, evaluator and proxy image IDs, and a separate results volume and dedicated run path. The launcher's `--help` describes its digest convention. Use the dry-run flags above with `--mode live`, add `--checkpoint-sha256 DIGEST --results-volume RESULTS_VOLUME --results-path RUN_PATH --server-image-id SERVER_IMAGE --eval-image-id EVAL_IMAGE --proxy-image-id PROXY_IMAGE --authorize-live --accept-unverified-transport`, and replace `RUN_ID` and each named value. The live Python environment must have the Modal SDK. This is a command template, not an executable command until those actual values exist. Do not launch without separate authorization.

The base model uses a persistent HF cache in the named Modal volume at `huggingface`; the tuned checkpoint is mounted read-only. The evaluator has blocked outbound traffic. Fixed-destination sidecars hold authentication tokens for public HTTPS Sandbox Connect endpoints; this beta transport has not been security-reviewed or live-tested. Per-arm files are written atomically, but Modal volume commits may lag, so abrupt termination can lose recent records. Never use concurrent writers for one results path.
