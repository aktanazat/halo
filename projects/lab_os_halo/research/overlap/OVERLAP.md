# Training and evaluation overlap audit

This is a diagnostic, not a filtering or selection rule. Sealed holdouts must not be used for training, filtering, selection, probes, tuning, or model selection; see [sealed holdout policy](../holdout/SEALED.md). These counts describe synthetic simulator inputs, not independent physical measurements.

## Scope and provenance

Mac arm64 run `reportmerge-halo-filtered`, with pinned Lab OS `d5855c499ed4e601e1377a991d942e25f4689545`. Text is the 763-row `train.jsonl` (SHA-256 `c9bf9ff6cc1ecfc649446f9292b8ce609ca889b573db40e415d2e04a105adc0f`); GUI is the 288-row ScreenCheck v2 `sft_train.jsonl` (SHA-256 `7f37a08135ab427f239c59b70c03c6d35335bf01cdea4009280afb813f214b97`). The filtered Halo text is 627 rows, SHA-256 `5c4d1e4ad5a4052d67ca14bf2b80522db1d01b682d4a7f5e1e0470e1c19222ac`. Every row was checked against its accepted manifest entry.

Frozen manifest SHA-256 is `0c5af3d863ff4402cc0bd63ea793345bdee822b2241f4d1a32fab1910bdc5d6d`. The upstream split means the pinned `evals.run_baselines` defaults: six suites, policy seeds 0, 1, 2, four episodes per seed, 72 suite-specific rows. This is a bounded default grid, not the entire eval seed namespace. The upstream grid reuses a numerical episode seed across suites. No simulator truth values or case content are printed here.

## Text and instance flags

Each entry is a **train row by eval row pair** within the same suite; exact/normalized and near counts overlap and must not be added. Normalization is Unicode NFKC, case folding and whitespace collapse, preserving punctuation. The near test uses sets of word 5-grams with direct Jaccard at least 0.8; short texts with no 5-grams are not marked near. Goal similarity uses normalized `SequenceMatcher` with `autojunk=False` and threshold 0.90, across all apps within ScreenCheck. Both exact and normalized prompt counts happened to agree in these runs.

| Training | Eval | Rows train / eval | Exact normalized prompt pairs | 5-gram near pairs | Goal similarity ≥0.90 pairs | Same-suite identity pairs | Seed / ID intersection |
|---|---|---:|---:|---:|---:|---:|---:|
| Text | Frozen | 763 / 92 | 2,038 | 3,052 | 3,052 | 0 | 0 / 0 |
| Text | Upstream default | 763 / 72 | 6,264 | 9,156 | 9,156 | 0 | 0 / 0 |
| ScreenCheck | Frozen | 288 / 92 | 0 | 7 | 2,260 | 0 | 0 / 0 |
| ScreenCheck | Upstream default | 288 / 72 | 0 | 0 | 327 | 0 | 0 / 0 |
| Halo filtered | Frozen | 627 / 92 | 1,749 | 2,508 | 2,508 | 0 | 0 / 0 |
| Halo filtered | Upstream default | 627 / 72 | 5,142 | 7,524 | 7,524 | 0 | 0 / 0 |

All exact normalized text-prompt matches are between distinct seeds and are reported as **template collisions**, not proven duplicate episodes. An identity flag requires the same suite and same seed or episode ID; the separately reported seed intersection is across all suites. Zero identity flags do not establish independence of hidden parameters, trajectories, or answers. Shared prompts and fault-recovery templates are a known limitation, not evidence of novel tasks; see the [existing audit](../../train/sft/audit.md). The ScreenCheck goal counts here compare all apps and use the stated method; they are not the same statistic as the prior audit's same-app comparisons.

## State and visual proximity

The diagnostic reconstructs the simulator's initial fault schedule, including type and onset step, and selected initial public telemetry bins for physics. For GUI it uses app plus fault and coarse bins of displayed goal targets, keyed by element ID; GUI has no comparable fault-onset step. These are shared coarse cells, **not exact complete state or trajectory matches**. The initial physics setpoints are often fixed, so a matching bin adds little evidence of independent states. Manual2Driver has no state feature here. GUI bins use `floor(value / 10)` in each displayed field's own units; physics widths are declared in `BIN_WIDTHS` in the script. Missing features are not silently treated as matches.

| Training | Eval | Shared fault-cell pairs | Shared fault and initial-bin pairs | Eval initial frames within pHash distance 5 |
|---|---|---:|---:|---:|
| Text | Frozen | 659 | 659 | Not applicable |
| Text | Upstream default | 2,470 | 2,470 | Not applicable |
| Halo filtered | Frozen | 608 | 608 | Not applicable |
| Halo filtered | Upstream default | 2,020 | 2,020 | Not applicable |
| ScreenCheck | Frozen | 864 | 1 | 54 / 72 |
| ScreenCheck | Upstream default | 128 | 0 | 7 / 12 |

For images, each reconstructed eval **initial** screenshot is compared to all 2,400 training trajectory-frame hashes using the existing 63-bit DCT pHash and nearest Hamming distance ≤5. This is not an all-evaluation-frame audit or an exact pixel test. Shared GUI layout can make pHashes close even when instances and pixels differ; the earlier full-frame frozen-only control is documented in [the SFT audit](../../train/sft/audit.md).

## Reproduce

With the pinned Lab OS root and `src` on `PYTHONPATH`, and paths pointing to the exact data and manifests above:

```sh
python research/overlap/check_overlap.py \
  --text "$TEXT" --text-manifest "$TEXT_MANIFEST" \
  --vision "$VISION" --vision-manifest "$VISION_MANIFEST" \
  --halo "$HALO" --halo-manifest "$HALO_MANIFEST" \
  --holdout research/holdout/final_holdout.json \
  --upstream --out "$WORK/overlap.json"
```

The JSON reports input digests, pair counts and five nearest ID pairs per corpus pair. No random sampling is used. `reportmerge-halo-filtered` exited 0. The independent `reportmerge-finalcheck` Mac job exited 0: pytest 3 passed, ruff check passed and ruff format reported both files already formatted.
