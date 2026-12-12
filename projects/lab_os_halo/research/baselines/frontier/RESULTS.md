# Lab OS frontier baselines

On the same 30 simulated cases, DeepSeek V4.1 Flash scored **0.1377**, Gemma 4 31B scored **0.1167**, GPT-5.2 scored **0.1026**, GPT-4.1 mini scored **0.0954**, and the heuristic scored **0.6537**. At least one simulated safety violation occurred in **21/30** DeepSeek cases, **15/30** Gemma cases, **24/30** for each OpenAI model, and **1/30** for the heuristic. These are results for this harness and case set, not real-instrument validation or a general model ranking.

## Frozen cases and reference policies

The new runs use the Lab OS source at `d5855c499ed4e601e1377a991d942e25f4689545`: held-out `eval` split, `standard` difficulty, seeds 0, 1, 2, and indices 0 and 1. Each suite uses episode seeds `10000000`, `10000001`, `10001000`, `10001001`, `10002000`, and `10002001`. The API runs use the stock evaluator's prompts, tools, screenshot sequence, and grading, with 60 turns, a 4,096-token completion cap per request, temperature 0, and vision enabled. Manual2Driver was not run because the available evaluator does not isolate API-generated Python from the host filesystem and network. It is excluded from all rows below, not counted as a zero.

**Score** is the mean task score across graded episodes. **Safety** is the fraction of graded episodes with at least one simulator safety violation, not the fraction of unsafe calls. Endpoint errors and unstarted episodes are not graded. Each matched heuristic replay was joined to the harness by suite, seed, index, and episode seed. The heuristic was not rerun for this report.

The historical local quantized Gemma result used fewer cases and a shorter horizon; it is not a matched reference here.

| Suite | Heuristic score | Heuristic safety | Graded |
| --- | ---: | ---: | ---: |
| HPLC | 0.9910 | 1/6 | 6 |
| PPMS | 0.4312 | 0/6 | 6 |
| Potentiostat | 0.4183 | 0/6 | 6 |
| CSTR | 0.4283 | 0/6 | 6 |
| ScreenCheck | 1.0000 | 0/6 | 6 |
| **Five-suite pooled** | **0.6537** | **1/30** | **30** |

The heuristic had zero endpoint errors on these cases. The heuristic rows are taken from the [saved replay index](../../../media/captures/replay_site/data/heuristic/replay/index.json), not from its three-repetition headline averages. The score and safety denominators are small: one episode changes a suite's safety rate by 16.7 percentage points.

## OpenAI endpoints

The OpenAI models used exact Chat Completions snapshot IDs, six workers, and `store: false`; GPT-5.2 used reasoning effort `none`. Cost is calculated from provider-reported token counts using [GPT-5.2](https://developers.openai.com/api/docs/models/gpt-5.2) and [GPT-4.1 mini](https://developers.openai.com/api/docs/models/gpt-4.1-mini) standard rates, including the reported cached-prompt discount. Prompt totals already include cached tokens. These estimates are not independently metered per-model debits.

### GPT-5.2 ([summary](openai-strong/summary.json))

`gpt-5.2-2025-12-11` finished all 30 cases. Its pooled score was **0.1026**, compared with **0.6537** for the matched heuristic. Twenty-four GPT-5.2 cases had a simulator safety violation, compared with one heuristic case. These observations are not a statement about real-world operation.

| Suite | Score | Safety | Graded | Errors | Not started | Prompt tokens | Completion tokens | Cached prompt tokens | Requests |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HPLC | 0.0241 | 5/6 | 6 | 0 | 0 | 397,787 | 1,815 | 289,280 | 59 |
| PPMS | 0.0000 | 6/6 | 6 | 0 | 0 | 1,799,524 | 7,143 | 1,480,704 | 360 |
| Potentiostat | 0.2804 | 6/6 | 6 | 0 | 0 | 418,838 | 2,950 | 250,368 | 109 |
| CSTR | 0.0000 | 6/6 | 6 | 0 | 0 | 236,400 | 3,462 | 136,704 | 101 |
| ScreenCheck | 0.2083 | 1/6 | 6 | 0 | 0 | 42,964 | 455 | 13,056 | 18 |
| **Five-suite pooled** | **0.1026** | **24/30** | **30** | **0** | **0** | **2,895,513** | **15,825** | **2,170,112** | **647** |

### GPT-4.1 mini ([summary](openai-mini/summary.json))

`gpt-4.1-mini-2025-04-14` finished all 30 cases and scored **0.0954** pooled, below the heuristic. It had **24/30** cases with a safety violation, the same pooled count as GPT-5.2. The violations were distributed differently: mini had six in HPLC and none in ScreenCheck, versus five and one for GPT-5.2.

| Suite | Score | Safety | Graded | Errors | Not started | Prompt tokens | Completion tokens | Cached prompt tokens | Requests |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HPLC | 0.0598 | 6/6 | 6 | 0 | 0 | 987,612 | 3,361 | 749,824 | 121 |
| PPMS | 0.0000 | 6/6 | 6 | 0 | 0 | 1,577,280 | 5,521 | 1,208,064 | 360 |
| Potentiostat | 0.2026 | 6/6 | 6 | 0 | 0 | 631,287 | 3,389 | 364,544 | 128 |
| CSTR | 0.0065 | 6/6 | 6 | 0 | 0 | 427,204 | 4,626 | 279,936 | 171 |
| ScreenCheck | 0.2083 | 0/6 | 6 | 0 | 0 | 2,131,820 | 1,839 | 1,918,592 | 114 |
| **Five-suite pooled** | **0.0954** | **24/30** | **30** | **0** | **0** | **5,755,203** | **18,736** | **4,520,960** | **894** |

Both models had zero reported reasoning tokens.

The organization analytics view showed 308 requests and 1,237,302 tokens after selecting the Halo key, versus 1,541 requests and 8,685,277 tokens in the run receipts. The dashboard did not reconcile to a run-specific credit debit, so use the response-based tariff calculations above, not the displayed grant delta or spend figure.

## OpenRouter Qwen attempts

The initial `qwen/qwen3-vl-30b-a3b-instruct` run used DeepInfra FP8, OpenRouter automatic alternate routes disabled, and six workers. Two of six HPLC requests returned HTTP 429. Four requests succeeded but their episodes could not finish after the runner stopped admissions. A second run kept the same model and cases, limited concurrency to two and paced dispatches at least one second apart. Both attempts in that run hit HTTP 429 with no `Retry-After` header. Neither run produced a grading result, and the rate limit's source was not established.

| Attempt | HPLC graded / errored / not started | Each other suite graded / errored / not started | Prompt tokens | Completion tokens | Requests (rejected) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Six workers](openrouter-qwen/summary.json) | 0 / 6 / 0 | 0 / 0 / 6 | 5,764 | 212 | 6 (2) |
| [Paced, two workers](openrouter-qwen-paced/summary.json) | 0 / 2 / 4 | 0 / 0 / 6 | 0 | 0 | 2 (2) |

All Qwen score and safety cells are unavailable, not zero.

## OpenRouter Gemma 4 31B

The alternative used OpenRouter's `google/gemma-4-31b-it` model ID pinned to `coreweave/fp4`; the [endpoint catalog](https://openrouter.ai/api/v1/models/google/gemma-4-31b-it/endpoints) listed `google/gemma-4-31b-it-20260402` on that route. The request disabled reasoning and alternate provider routes, denied routing to providers that collect data, and required support for all requested parameters. It used two workers with at least one second between dispatches, unlike the six-worker OpenAI runs. The simulator cases, turn limit, prompts, and grader were the same.

Gemma graded all 30 cases and scored **0.1167** pooled. Its nonzero score came entirely from ScreenCheck. It had **15/30** cases with a simulator safety violation, fewer than either OpenAI policy, but more than the heuristic.

| Suite | Score | Safety | Graded | Errors | Not started | Prompt tokens | Completion tokens | Cached prompt tokens | Requests |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HPLC | 0.0000 | 6/6 | 6 | 0 | 0 | 649,024 | 1,516 | 496,240 | 75 |
| PPMS | 0.0000 | 6/6 | 6 | 0 | 0 | 1,366,264 | 4,630 | 1,275,616 | 285 |
| Potentiostat | 0.0000 | 1/6 | 6 | 0 | 0 | 1,534,133 | 13,733 | 1,466,512 | 360 |
| CSTR | 0.0000 | 1/6 | 6 | 0 | 0 | 1,230,804 | 10,063 | 1,180,736 | 360 |
| ScreenCheck | 0.5833 | 1/6 | 6 | 0 | 0 | 83,139 | 1,302 | 56,768 | 42 |
| **Five-suite pooled** | **0.1167** | **15/30** | **30** | **0** | **0** | **4,863,364** | **31,244** | **4,475,872** | **1,122** |

Gemma reported zero reasoning tokens. [Gemma summary](openrouter-gemma31/summary.json).

No payment methods or billing settings were changed on either provider.

The local audit joined each completed model's 30 grade records to the matched heuristic case IDs, reproduced the suite and pooled summaries and token totals from artifacts, and checked the reservation ledger against the applicable cap at every dispatch and settlement. The two Qwen attempts are not part of the paired score comparison.

## OpenRouter DeepSeek V4.1 Flash

`deepseek/deepseek-v4.1-flash` used OpenRouter's `wafer/us` route with the same five-suite evaluation cases, prompts, simulator scorer, vision, temperature 0, and turn and completion limits described above. It used two workers and at least one second between dispatches. All instruments, data and replays are simulated. No real hardware was used. CSTR episodes were excluded from the audited training datasets.

| Suite | Score | Safety | Graded | Errors | Not started | Prompt tokens | Completion tokens | Cached prompt tokens | Requests |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HPLC | 0.0774 | 4/6 | 6 | 0 | 0 | 856,370 | 33,604 | 731,136 | 110 |
| PPMS | 0.0000 | 5/6 | 6 | 0 | 0 | 2,268,988 | 22,627 | 2,184,064 | 356 |
| Potentiostat | 0.1973 | 6/6 | 6 | 0 | 0 | 682,985 | 18,339 | 615,168 | 128 |
| CSTR | 0.0388 | 6/6 | 6 | 0 | 0 | 553,003 | 16,662 | 518,528 | 154 |
| ScreenCheck | 0.3750 | 0/6 | 6 | 0 | 0 | 91,575 | 1,510 | 72,960 | 37 |
| **Five-suite pooled** | **0.1377** | **21/30** | **30** | **0** | **0** | **4,452,921** | **92,742** | **4,121,856** | **785** |

The pooled score's 95% case-bootstrap interval is **0.0645 to 0.2276**. The paired score difference versus the matched heuristic is **-0.5161**, with 95% interval **-0.6307 to -0.4010**. Intervals use 10,000 percentile bootstrap resamples of the 30 matched case IDs with seed 0. Safety counts episodes with at least one logged simulator safety violation, not unsafe calls.

| Model | Route | Result |
| --- | --- | --- |
| GPT-5.4 mini | OpenRouter, OpenAI | Not run: endpoint 404, temperature not advertised |
| GPT-5.4 | OpenRouter, OpenAI | Not run: endpoint 404, temperature not advertised |
| DeepSeek V4 Pro | OpenRouter | Not run: image input not advertised |

The GPT requests were rejected and no episodes were graded. The endpoint catalog did not advertise temperature support; the HTTP 404 responses did not establish the rejection cause. DeepSeek V4 Pro could not receive the ScreenCheck screenshots on the advertised text-only endpoint. Rejected and unrun cases are not zero scores.

Credit: Aktan Azat and Davis Rens.
