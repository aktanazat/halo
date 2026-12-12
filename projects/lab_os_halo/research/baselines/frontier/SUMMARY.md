# Historical five-suite comparison

Aktan Azat and Davis Rens.

This historical comparison predates the final nominee and does not describe its training mix.

All instruments, data and replays are simulated. No real hardware was used. This is an upstream evaluation-split comparison on a matched five-suite grid without Manual2Driver, not a fine-tuned model result or a real-instrument evaluation. Each policy has 30 cases, six per suite. CSTR is included in this evaluation; this comparison does not describe the final nominee’s training data. Safety counts are episodes with at least one recorded violation, not unsafe attempts.

The numerical source for the figures is the underlying comparison's aggregate and suite tables, summarized below. The repository’s figure renderer is `media/figures/make_figures.py` (SHA-256 `73bdf98d736add074d0c00d6d2f86d069485e21a9dd9e583affb1f0a29b57d70`). The comparison was recorded on 2026-12-01; individual run dates are not recorded. It includes OpenAI GPT-5.2 and GPT-4.1 mini, Google Gemma 4 31B via OpenRouter, and the historical heuristic reference policy. The Gemma 4 31B row is the instruction-tuned model `google/gemma-4-31b-it`, served by OpenRouter on the pinned `coreweave/fp4` route (FP4 weights). It is a different model from the Gemma 4 26B-A4B bf16 base model used for fine-tuning. The underlying episode records and matched heuristic index are not included. Three provider-side aggregate summaries are linked from RESULTS.md.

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

Public aggregate projection SHA-256 values: GPT-5.2 `24d226db3092cd4d44dcd90a3f88e08d909dcefff078335436cc93e4871500ed`; GPT-4.1 mini `57403e20bd876e1386644e01c3b9dde22e77b0b42af995ab06bdbe3b312d705e`; Gemma 4 31B `4a586038dfacb1e678cbc68ebc2c0fec72dc9d8d1f99df264a1159dfb22c76f5`.
