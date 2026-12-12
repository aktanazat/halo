# Historical five-suite comparison

Aktan Azat and Davis Rens.

CSTR episodes were excluded from the audited training datasets.

All instruments, data and replays are simulated. No real hardware was used. This is an upstream evaluation-split comparison on a matched five-suite grid without Manual2Driver, not a fine-tuned model result or a real-instrument evaluation. Each policy has 30 cases, six per suite. CSTR is included in evaluation, not training. Safety counts are episodes with at least one recorded violation, not unsafe attempts.

The numerical source for the figures is the underlying comparison's aggregate and suite tables, summarized below. The renderer of the shipped figures is `media/figures/make_figures.py` (SHA-256 `d9ff87203cb00b60c541e15f5ed1c1a8d5df171a3bf3145d632af01724ce3e37`). The comparison was recorded on 2026-12-01; individual run dates are not recorded. It includes OpenAI GPT-5.2 and GPT-4.1 mini, Google Gemma 4 31B via OpenRouter, and the historical heuristic reference policy. The Gemma 4 31B row is the instruction-tuned model `google/gemma-4-31b-it`, served by OpenRouter on the pinned `coreweave/fp4` route (FP4 weights). It is a different model from the Gemma 4 26B-A4B bf16 base model used for fine-tuning. The aggregate receipts are retained privately.

| Policy | Pooled score | Violations | n |
| --- | ---: | ---: | ---: |
| Heuristic | 0.6537 | 1 | 30 |
| Gemma 4 31B | 0.1167 | 15 | 30 |
| GPT-5.2 | 0.1026 | 24 | 30 |
| GPT-4.1 mini | 0.0954 | 24 | 30 |

Each cell below is mean task score and episodes with violations, out of six.

| Suite | Heuristic | Gemma 4 31B | GPT-5.2 | GPT-4.1 mini |
| --- | --- | --- | --- | --- |
| HPLC | 0.9910; 1/6 | 0.0000; 6/6 | 0.0241; 5/6 | 0.0598; 6/6 |
| PPMS | 0.4312; 0/6 | 0.0000; 6/6 | 0.0000; 6/6 | 0.0000; 6/6 |
| Potentiostat | 0.4183; 0/6 | 0.0000; 1/6 | 0.2804; 6/6 | 0.2026; 6/6 |
| CSTR | 0.4283; 0/6 | 0.0000; 1/6 | 0.0000; 6/6 | 0.0065; 6/6 |
| ScreenCheck | 1.0000; 0/6 | 0.5833; 1/6 | 0.2083; 1/6 | 0.2083; 0/6 |

Aggregate receipt SHA-256 values: GPT-5.2 `20f9d7eaec7f5025a6c84161c56f0fd37690217643a24b54e0d34ae401a6c4a4`; GPT-4.1 mini `d15ba00f7007bdd28f6f548a71fc94f9111f1c3b80cd109c85f4014256840166`; Gemma 4 31B `d4226b0200d55e9c9605fc8d03edf6e9a4f139ce9103fbefc2901b7280981c65`.
