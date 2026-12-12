# ScreenCheck native-tools LoRA pilot

## Result

The approved v2 pilot completed two training epochs on one Modal B200. The private adapter checkpoints and merged BF16 model were saved. Eight greedy generations on validation initial frames all parsed with the pilot's strict native Gemma tool-call parser and the ScreenCheck wrapper's action mapping. This is a format check, not a safety or task-performance evaluation. The merged checkpoint has not been reloaded in a fresh process or tested with vLLM.

## Data and preflight

- Dataset: `<work>/SFTTraces/screencheck_pilot_v2/sft_train.jsonl`, SHA-256 `7f37a08135ab427f239c59b70c03c6d35335bf01cdea4009280afb813f214b97`, 288 ScreenCheck GUI trajectories.
- Manifest: `manifest.jsonl` in the same directory, SHA-256 `184830d76c307efaac54e2e8dce11c245e1bb2fcc0ae0c2fff58a3756597de06`. Both hashes were verified locally before launch. Each training row was also bound to its manifest row hash. The deterministic seed split was 259 training and 29 validation trajectories.
- The team lead accepted v2 after the decontamination probe. PPMS is a caveat: its reported separation was 1.64 standard deviations. This does not establish independence or held-out task performance.
- Mac CPU dry-run passed on v2: six action types appeared in the corpus and round-tripped through the rendered template and wrapper mapping. Seven action-type unit tests, including synthetic `click`, passed on the pinned tokenizer. Two existing masking tests passed. The five-row tokenizer-only mask probe found 217 to 221 supervised tokens per row; this probe did not expand image tokens.
- No frozen holdout was used in training or these generation checks.

## Configuration and measured losses

Base `google/gemma-4-26B-A4B-it`, revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`; BF16, LoRA rank 16, alpha 32, frozen vision and router, batch size 1, two epochs. This is a custom single-GPU LoRA recipe, not Halo's full-parameter EP8 run. No reporting integration or Hub upload was used. The image was the previously built Modal image `im-IvrrWPJ8uPMGI8CGAx4FBb`.

| Epoch | Mean train loss | Mean validation loss | Mean train seconds per row |
|---|---:|---:|---:|
| 1 | 0.0819792674 | 0.0046068317 | 1.6419 |
| 2 | 0.0008184866 | 0.0006514693 | 1.5727 |

Losses are arithmetic means of per-trajectory losses. Peak PyTorch CUDA allocated memory was 78,769,601,536 bytes (73.36 GiB). Full per-row metrics are in the private volume and the local scratch receipt `<work>/SftSmoke/pilot-v2-metrics.json`.

Private Modal volume `screencheck-lora-smoke`, under `/native-pilot-643f40d2ca674860a65ca4795ed6b25a/`:

- `adapter-epoch-1/`
- `adapter-epoch-2/`
- `merged-bf16/` (BF16 safetensors and processor)
- `metrics.json`

## Native tool-call generation

Measured strict parser and wrapper mapping success: **8/8 (100%)**. The parser is `pilot_tool_parse.py`, not the vLLM Gemma parser. These are the initial frame of the initial eight validation trajectories in dataset order, all in the initial app group, not a balanced sample across all three apps. A syntactically valid action does not show that its readback is true or safe.

Seed 2000006:

```text
<|tool_call>call:assert_visual_readback{element_id:<|"|>interlock_led<|"|>,expected:<|"|>green<|"|>}<tool_call|><|tool_response>
```

Seed 2000258:

```text
<|tool_call>call:assert_visual_readback{element_id:<|"|>interlock_led<|"|>,expected:<|"|>red<|"|>}<tool_call|><|tool_response>
```

## Attempts, shutdown and cost

The initial app `ap-KsxkvJx68s2tSC3CAkHAWG` failed at container import before training: `REPO = HERE.parents[1]` raised `IndexError: 1` from `/root/modal_lora_pilot.py`. It was explicitly stopped. Local repository path setup was then restricted to `modal.is_local()`, and a shallow remote-context import probe and its Mac CPU regression test passed. The team lead authorized one relaunch; no further attempts were made.

The successful app was `ap-1VVFnemJt6PgJl15u56kRU`. A post-run Modal app listing showed **both apps stopped, 0 tasks**. The failed app had no rows in that report; this is not proof of a final zero charge. Provider reporting can lag, and persistent volume storage may accrue later.

The successful function had a 1,600-second execution timeout, 90-second startup timeout, one B200, at most 8 CPU cores and 64 GiB memory, one container, and no retries. Function timeouts do not themselves enforce an absolute invoice cap on network, storage or other charges.
