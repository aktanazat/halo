# Lab OS Gemma serving and benchmark

All instruments, data and replays are simulated. No real hardware was used.

## Serve

On a Linux GPU host with vLLM 0.25.0 (the default engine), run:

```sh
MODEL=/path/to/merged-bf16 bash projects/lab_os_halo/serve/serve.sh
```

For SGLang, use the 0.5.22 version pinned in trunk's `Dockerfile.sglang`:

```sh
ENGINE=sglang MODEL=/path/to/merged-bf16 bash projects/lab_os_halo/serve/serve.sh
```

Use a full snapshot with the pinned Gemma 4 tokenizer and native chat template. The default Hub model is `google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. The script prints the exact shell-escaped command and binds on `127.0.0.1`. Add `--dry-run` to inspect it without loading weights.

| Variable | Default | Effect |
| --- | --- | --- |
| `ENGINE` | `vllm` | Selects `vllm` or `sglang`. |
| `MODEL`, `REVISION` | Pinned Hub model, above | Model directory or Hub ID, and optional model/tokenizer revision |
| `ADAPTER` | Unset | vLLM only: serves the adapter as `labos` and the base as `base`. Without it both vLLM names point to the full checkpoint. SGLang serves only `labos`. The B100 adapter includes MoE expert factors; runtime loading of those factors is unverified, so serve B100 from a verified merged snapshot. |
| `QUANT` | `none` | `fp8` requests FP8 quantization; `none` adds no quantization flag. |
| `PREFIX_CACHE` | `1` | `0` disables prefix caching (RadixAttention on SGLang). |
| `SPEC` | `none` | vLLM only: `ngram` requests four-token n-gram speculation with lookup length up to four. |
| `MAX_LEN`, `MAX_NUM_SEQS` | `65536`, `8` | Context limit and scheduler batch limit |
| `GPU_UTIL`, `TP`, `PORT` | `0.90`, `1`, `8000` | vLLM memory utilization or SGLang static memory fraction (weights and KV pool), tensor parallelism and listen port |

`serve.sh` does not merge weights or guarantee that the target GPU and engine support a given flag combination. Check each arm's serve logs and confirm its checkpoint and configuration before comparing results.

Both engines use native Gemma 4 tool and reasoning parsers and default the chat-template thinking flags to false. SGLang accepts one [served model name](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/arg_groups/fields/serving.py) and reports cached tokens in OpenAI usage. Its [LoRA loader](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/lora/lora.py#L67) requires `peft_type=LORA`; the Lab OS B100 adapter has `LORA_WITH_EP_EXPERT_LORA`. For SGLang, leave `ADAPTER` unset and use a verified merged snapshot as `MODEL` to serve the post-trained model.

## Benchmark

From the repository root, with Python 3.12+ and the `projects/lab_os` package installed (`python -m pip install ./projects/lab_os`):

```sh
python projects/lab_os_halo/serve/bench.py \
  --base-url http://127.0.0.1:8000/v1 --model labos \
  --panel projects/lab_os_halo/serve/panel.json \
  --concurrency 8 --out /path/to/new-output-dir --gpu-usd-per-hour 2.00
```

The example GPU rate is an input, not a price quote. Omit it if unknown. `--limit K` uses the leading K panel rows, with no score-based selection. The output files are created exclusively to avoid accidentally overwriting a prior run.

For a mixed-instrument campaign against one endpoint, use `--campaign K` instead of `--concurrency` and omit `--limit`. For example, `--campaign 2` takes two panel cases from each suite, in panel order, and starts all 10 episode workers concurrently. The command rejects a panel with fewer than K cases in any Core-5 suite. Set `MAX_NUM_SEQS` on the server for the batch capacity you want to measure; extra concurrent client requests may queue there.

This is a **replicated loop, not matched harness**. The frozen AML operator route does not expose a verified way to reset arbitrary TRAIN environment seeds. Here the driver uses public `LabTask` resets, native function schemas, and public simulator grades on 100 standard TRAIN episodes, 20 each for HPLC, PPMS, potentiostat, ScreenCheck and CSTR. The audited historical SFT excluded CSTR; this diagnostic includes it. Manual2Driver (M2D) is not covered and needs a separate sandbox-sidecar run. No frozen evaluation cases are used.

Requests use non-streaming OpenAI Chat Completions with native tool calls, documented greedy sampling and a 4096-token output cap, up to 60 turns. The endpoint must honor the Gemma request extensions recorded in `summary.json` (stop-token IDs, repetition penalty and chat-template flags). ScreenCheck adapts the public GUI prompt to require a native tool call and retains the screenshot history: a correlated tool result, then a fresh PNG. The prompts and history are not claimed to be byte-identical to the AML judge. The driver does not repair model arguments or retry invalid responses.

| File | Contents |
| --- | --- |
| `episodes.jsonl` | Suite/seed, score, executed tools, wall time, termination and any error |
| `steps.jsonl` | Request bytes, model-call latency, token/cache usage and simulator action time per call. TTFT is `null` because responses are non-streaming. |
| `summary.json` | Selected panel digest, concurrency and campaign size, sampling/stops, expected template revision, per-suite tool schema hashes, latency percentiles, token and episode throughput, scores, coverage and optional cost |

Token throughput uses run wall time, including simulator and client overhead, not a sum of overlapping call times. Token rates are `null` if required usage is incomplete. Model-call latency measures HTTP round-trip to receipt of the full body; simulator step time measures `LabTask.call` separately. GPU cost is hourly rate × run wall time. Cost per simulated lab-hour requires a complete positive simulated-time denominator. HPLC and CSTR expose compatible episode clocks; the mixed Core-5 result is `null`, not a conversion from action budgets.

For parity, run BF16 and each changed serving arm on the same full panel and concurrency. Verify the panel and request metadata match and that every episode is scored before comparing the same `(suite, seed)` rows. A failed episode exits nonzero and is not silently scored as zero. Incomplete scores are diagnostic only. These runs do not establish competition judge scores.

## CPU check

```sh
python -m pytest -q projects/lab_os_halo/serve/test_bench.py
```

The tests drive the real CLI against a scripted loopback HTTP endpoint, including native ScreenCheck image round trips. They check transport and instrumentation and require concurrent opening requests across all five suites in campaign mode. They do not check model quality, GPU throughput or parity.
