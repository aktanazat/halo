# General-capability pilot

This is a public-data approximation, not the judges' undisclosed regression check, and uses the ScreenCheck smoke adapter rather than Run A. Public benchmark contamination is possible.

**Validity warning:** the old pilot result cannot be used as a gate. Google's [model card](https://huggingface.co/google/gemma-4-26B-A4B-it) reports 82.6% MMLU-Pro for this model, but its evaluation protocol and full benchmark are not directly comparable to this no-reasoning single-letter check.

**Declared revision before any further full run:** a tie or over-length prompt counts incorrect only for the affected arm; retain the other arm's valid result. Report per-arm invalid counts, and fail the local gate if either arm's combined invalid rate exceeds 2% (more than four of 200). The former paired-zero rule could falsely pass an entirely invalid tuned model. The earlier result below used the former rule and is not eligible for gating.

The alignment audit found no scoring-rate improvement from maximizing over the available single-token letter variants, so the next full run retains the prior bare-letter rule. It is a regression check under a no-reasoning single-letter protocol; scores are not comparable to published benchmark accuracy.

## Revised 200-item smoke comparison

The existing result and logs did not retain per-item correctness or per-option scores, so they could not be rescored. A new full paired run under the declared revision produced a base scoring rate of 36.0% and a smoke-adapter rate of 43.5%, a tuned-minus-base difference of +7.5 percentage points with paired bootstrap 95% interval [+3.0, +12.0] percentage points. The local gate **passed**: its lower bound exceeds -5 points and invalid coverage was at most 2% in each arm. Base had one tie and tuned had two ties, with no over-length prompts in either arm. This is a smoke-adapter result, not a Run A result or the undisclosed judge check.

The rerun took 226.41 seconds including checkpoint hashing, with 51.56 seconds for base load and score and 43.39 seconds for tuned load and score. Its structured result is `screencheck-lora-smoke:/regression-screencheck-pilot-20261202/result-revised.json`, and per-item token counts and margins were logged in app `ap-iZFQR7mcsII5hdK0dcWAnx`. Both apps stopped. The official regression check follows Run A on its merged model.

## Answer-token and template audit

The initial 50 items from `TIGER-Lab/MMLU-Pro`, `test[:200]`, revision `b189ec765aa7ed75c8acfea42df31fdae71f97be`, have up to ten labeled options. On that slice the old bare-letter scoring rates were 44% base and 48% tuned. Maximizing over the available one-token bare and space-prefixed variants gave the same rates; for all 50 winning choices in each arm, bare had the higher logit. A newline plus letter encodes as two tokens, so it was not a single-token candidate. There were no paired ties in the slice. This is a format diagnostic on a small subset, not evidence that the procedure reproduces published benchmark performance.

With `add_generation_prompt=True`, the rendered dummy prompt ends in `<turn|>\n<|turn>model\n<|channel>thought\n<channel|>` for both the default and `enable_thinking=False` settings; `enable_thinking=True` ends in `<turn|>\n<|turn>model\n`. These are observed template bytes, not generated reasoning. The default and explicit false settings also gave identical rates on the slice.

The original run used these now-superseded rules: each model scores one item per batch without truncation. If either model has a finite tie for its highest choice logit or an over-length prompt, that item counts incorrect for both models. Non-finite logits and other errors fail the run; do not splice incomplete attempts. Record each model's item token count and top-two choice-logit margin, without recording prompt or answer content.

## Observed result

On 200 paired public test items, the old scorer's base rate was 35.0% and its smoke-adapter rate was 43.5%, a difference of +8.5 percentage points. The paired 95% bootstrap interval was [+4.0, +13.0] percentage points. The former local five-point non-inferiority rule returned **pass**, but that result is not eligible for gating. These are unvalidated scoring rates, not established model accuracies.

The complete run observed two base ties and one tuned tie across three distinct pairs; all three pairs were scored incorrect for both. There were zero over-length prompts. Each item was run individually, so there was no padding across examples. An earlier incomplete base attempt stopped on a non-finite-or-tied score; isolated diagnostics on items 71-80 did not reproduce it. All 200 items were then rerun from scratch for both models under the rules above. Output BF16 logits were cast to FP32 for comparison; this cannot restore BF16 precision.

The base load and score took 48.71 seconds (33.49 load, 15.22 score), and the tuned load and score took 41.96 seconds (29.16 load, 12.73 score). Total function time including checkpoint hashing was 201.44 seconds. Per-item token counts and margins were logged in Modal app `ap-PgSBQ9Fh9p53FAXdtgPQoj`; the complete structured result, including checkpoint hashes, is at `screencheck-lora-smoke:/regression-screencheck-pilot-20261202/result.json`.

This is attributed resource usage, not a final invoice, and excludes any unallocated storage charges. All six apps were stopped. One H100 was used; the 2,700-second function timeout and active projection checks were operational bounds, not a provider-enforced dollar cap.

Dataset revision `b189ec765aa7ed75c8acfea42df31fdae71f97be`; initial-200 export SHA-256 `76dd0706b9a66178cbfc6aa3f3049dc51ffe56a077286e54ebd3ee9a189eb5a8`. Inference used Modal image `im-IvrrWPJ8uPMGI8CGAx4FBb`. The scored input was hashed and parsed from the same bytes; the checkpoints were hashed before loading but were not independently locked against changes between hashing and loading.
