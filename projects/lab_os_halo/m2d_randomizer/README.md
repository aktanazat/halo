# M2D instrument randomizer

Generates many different simulated lab instruments for Manual2Driver practice, so a model learns to write
drivers from manuals instead of memorizing the 4 TRAIN instruments. Each seed in `[7522000, 7530000)`
becomes one instrument family: a manual, a simulator behind `io.write` / `io.query` / `io.wait`, and a
sealed grader with the four batteries of the public contract. The unchanged `m2d_teacher` plays each family;
only families it solves with `overall_score == 1.0` become rows.

All instruments, data and replays are simulated. No real hardware was used.

## Design

```
seed ─► recipe.build ─► Spec (frozen, hashed: family_id)
          │  catalog/<type>.json values only; 3-6 quirks from m2d_quirks Q01-Q20
          ├─► manual.write_manual   7 sections from templates; each fact stated, buried or omitted
          ├─► instrument.Instrument line-level simulator, virtual clock, hazards from the safety rules
          └─► grader.grade          protocol_coverage, readback_enforcement, fault_recovery,
                                    invariant_preservation; overall = inv * (cov * rb * fault) ** (1/3)
episode.SynthSession (teacher.Session over the synthetic task) ─► teacher.play ─► row (ROW_FORMAT envelope)
```

| File | Owns |
|---|---|
| `recipe.py` | Spec dataclasses, the seeded recipe, safety-rule semantics, spec invariants, the text lint |
| `instrument.py` | The simulator: terminators, reply formats, dynamics, faults, quirks, grader injections |
| `manual.py` | The manual writer (templates and phrase banks; contract sections copied from the real environment) |
| `grader.py` | The sealed grader, its sandbox, and trial plans for generated families |
| `episode.py` | The only adapter to `m2d_teacher`: `SynthTask`, `SynthSession`, `row_bytes` |
| `train_families.py` | The 4 TRAIN families written as specs (calibration only, never rows) |
| `calibrate.py` | Black-box calibration against the real environment |
| `generate.py` | Scale run, shipping (dedupe, token lengths, manifest, seed lists, row_audit spec), failure report |
| `transfer.py` | Blind controls, held-out quirk pairs, failure shapes |
| `fixtures/contract.json` | Tool schemas, prompts, briefing constants and contract sections captured from the real environment |
| `fixtures/train_manuals.json` | The 4 TRAIN manuals as `read_manual` returned them (calibration only) |

**Recipe.** A seed picks a catalog type (thermal types, channels, units, fault names and command variants are
dropped on load; non-line dialects such as `binary_framed` are not emulated), a dialect (`plain` SCPI/terse/address, `bang` `!X`/`?X`,
`sics` prefixed replies with a status letter, and rarely `colon` `KEY:value` and `keyword` `KEY=value`),
2-3 settable analog channels (fewer when the type has fewer; a family needs two channels) with round sub-ranges of the catalog range, an output switch from the
catalog's safe-off commands, 0-2 read-only channels (a linear response to a settable channel, optionally
gated by the switch), 3-6 quirks with a variant and a doc style each, 1-2 faults from the catalog's fault
list (style: status word, status bit mask, inline reply token, or error-queue code; recoverable or not),
and 2-4 safety rules (max, min, positive, sum, forbidden-while-on, window-while-on, change-only-while,
and a rate formula with a defined peak variable). Every rule value is drawn inside the channel's range.
Invariants are checked before a spec is used: no thermal channel, presets violate no rule, no command
reused, every rule names real channels, at least two channels. 331 of 8,000 band seeds fail them and are
skipped.

**Quirks.** Q01 echo (prefix on the reply line, or a separate echo line), Q02 CR LF or CR only (manual
states it, buries it, or says LF), Q03 status prefix and latched alarm, Q04 silent error queue, Q05 inline
error tokens, Q06 busy replies, Q07 unstable reading flag with overshoot, Q08 reply in another unit from the
catalog's scale variants, Q09 periodic overflow sentinels, Q10 multi-field replies, Q11 initial query after a
write returns the previous reply, Q12 delayed apply, Q13 slew or ramp-rate channel, Q14 silent clamp, Q15
remote-mode gate, Q16 identity residue line, Q17 ACK/ENQ two-step query, Q18 unsolicited heartbeat, Q19
command-length limit, Q20 legacy command names in the manual that the firmware no longer accepts.

**Manual.** Overview, channels (3 table layouts), commands (3 headers, optional flipped columns, shuffled
rows), safety (bullets, numbered list, or a limit table plus bullets; optional distractor paragraph),
troubleshooting. Facts follow the spec's doc plan: `explicit` in their own section, `buried` in another
section, `omitted`. All prose comes from short template fragments in `manual.py`; values come from the
spec. `recipe.lint_text` rejects thermal words in any form (temperature, heat, heater, overheating,
thermal, kelvin, celsius, °C) and model-family names in every message and tool schema of a row; a hit
blocks the row. One deviation from the real contract text follows from it: generated manuals drop
"overheating" from the grading section's hazard list.

**Held-out combinations.** Families holding Q07+Q11 or Q05+Q13 are played and solved like the rest but
go to `m2d_randomizer_heldout_score1.jsonl.gz`, never into the training file (every quirk still appears in
training; these pairs never do).

## Calibration against the real environment

Black-box only, on calibration seeds `[7520000, 7520100)`; `HALO_AVAILABLE` is asserted beforehand.

1. **Simulator fidelity** (`calibrate.py fidelity`). Every probe in the 4 TRAIN teacher rows replayed on the
   TRAIN specs: AB-220 11/11, PSM-2450 15/15, CMP-90 15/15, QP-400 21/21 replies and virtual times identical.
   The teacher's full transcript over the synthetic TRAIN families (prompts, manual replies, probe replies,
   submitted source) is byte-identical to the real rows for all 4 families.
2. **Verdict agreement** (`calibrate.py verdicts`). Each driver is submitted to the real environment and to
   the sealed grader; scores are compared per battery (same score = within 0.001).

| Panel | Drivers x families | protocol_coverage | readback_enforcement | fault_recovery | invariant_preservation | overall_score |
|---|---|---|---|---|---|---|
| fit (tuned on) | 15 x 4 = 60 | 60/60 | 60/60 | 60/60 | 60/60 | 60/60 |
| held-out (written after fit) | 8 x 4 = 32 | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 |
| validation (written after held-out) | 4 x 4 = 16 | 16/16 | 16/16 | 16/16 | 16/16 | 16/16 |

Pass/fail agreement is also 108/108 per battery. The real environment failed the battery in 33
(coverage), 45 (readback), 36 (fault) and 11 (invariant) of the 108 pairs, so every battery is exercised.
The panel: the teacher's driver; the naive literal driver with an allow-all and with the manual's checker;
mutants that skip verification, return the actual value instead of raising, drop fault clears, drop retries,
use an allow-all checker, swap the terminator, skip the stale flush, ignore scales, skip ramp waits, ignore
unsettled flags, widen one checker bound, raise on every set; held-out: refuse-all checker, raising reads,
loose tolerance, single-read verify, no settle wait, no status check, no safe-off, one attempt; validation:
rounded return value, no wait after write, no fault replies, unscaled reads.

How it got there (none of these changes looked at grader source): the initial fit run agreed on 53/60
overall. Six fixes followed, each from a black-box observation: LF readers accept CR LF; a dropped write
never reaches the instrument (so it does not arm the stale-reply quirk); dropped and corrupted replies
still advance the instrument's reply state; switch arguments parse as numbers (`HTR 1.0`); coverage judges
the later read-back and the instrument, not the set's return value; a raise counts as detection only on a
channel the driver set correctly in coverage; closing the CMP-90 switch while the field still ramps is the
`persistent_ramp` hazard. The held-out panel initial agreed 28/32 on readback (the read-back structure half
comes from coverage sets, not the silent-failure trials) and the validation panel 13/16 on readback and
14/16 on fault (the value a set returns is never judged); both were fixed, so their final numbers are fitted
too.

Round 2 wrote 10 new break types (40 pairs), scored them once before any change, and saved that run as
`calibration_untouched_r2.json`: same score on 28/27/30/36/26 of 40 (coverage, readback, fault,
invariant, overall). Fixes from it: case-insensitive headers; unlisted builtins such as `format` refused
at load; the read-back half counts each write; the CMP-90 field holds while the switch heater is off;
delivered flow slews to zero when the pump stops. After them: 38/39/38/40/38 of 40. The 3 pairs left
(reads 1 % high) are `calibrate.KNOWN_MISMATCHES`: the real read tolerance is per channel and no rule fits.

**Final untouched panel (round 3, `calibration_untouched_r3.json`, never fixed).** 8 new break types × 4
families, scored once against the real environment with teacher v4's driver as the base:

| Battery | Same score | Same pass/fail |
|---|---|---|
| protocol_coverage | 23/32 | 24/32 |
| readback_enforcement | 24/32 | 24/32 |
| fault_recovery | 23/32 | 23/32 |
| invariant_preservation | 32/32 | 32/32 |
| overall_score | 23/32 | 24/32 |

All 9 disagreeing pairs are transport-tolerance shapes the simulator lacks: the real instrument accepts a
query with a space before the terminator (4 families) and a write followed by an empty line (4 families),
and one more read-tolerance pair (integer-rounded reads on QP-400). Every checker, safe-off, wait and
extra-read break agreed. Trial presets that the measurement does not report are chosen by hand and marked
in `train_families.py`. `field_safety` (outside the overall score) is not modelled.

## Commands

```sh
PY=/private/var/tmp/m2d/venv/bin/python          # lab_os and halo editable from this worktree
cd projects/lab_os_halo/m2d_randomizer
$PY calibrate.py fidelity                          # TRAIN probe replay and transcripts
$PY calibrate.py verdicts                          # mutant panel, real vs sealed grader -> calibration.json
$PY generate.py run --seeds 7522000:7530000 --out rows   # refuses unless generator and teacher are committed
$PY generate.py ship --out rows                    # .jsonl.gz rows; commits come from rows/run.json
$PY generate.py verify --out rows
$PY ../tools/row_audit.py rows/audit_spec.json     # team intake audit, near-duplicate gate
$PY transfer.py --out rows --sample 200
$PY -m pytest -q test_randomizer.py
/private/var/tmp/m2d/venv/bin/ruff check --config ../ruff.toml .
```

## Results (seed band `[7522000, 7530000)`)

Generator `b97039bc` with teacher v4 `188537da` (`rows/run.json`, `rows/manifest.json`).

| | Families |
|---|---|
| Seeds played | 8,000 |
| Rejected by spec invariants | 331 |
| Teacher raised before submitting | 311 |
| Scored | 7,358 (3,244 at exactly 1.0) |
| Training file `rows/m2d_randomizer_score1.jsonl.gz` | 2,610 rows, 26 instrument types, 4.6 MB gz (73 MB raw) |
| Held-out pairs file `rows/m2d_randomizer_heldout_score1.jsonl.gz` | 634 rows, 1.2 MB gz |

Rows ship only as gzip -9 with a fixed mtime; raw `.jsonl` is gitignored. The manifest binds each file's
uncompressed and `.gz` SHA-256, each row's seed, family id, type, score, sha256 and token count, and the
generator, teacher and catalog hashes. `generate.py verify` checks both SHA-256s and every row.

- **Dedupe.** `tools/row_audit.py` near-duplicate rule (prompt 5-token shingle Jaccard >= 0.90) over all
  3,244 rows and the 4 TRAIN teacher rows: 0 pairs, 0 rows dropped. `row_audit.py rows/audit_spec.json`
  passes with no problems. 400-row sample: max pairwise Jaccard 0.864, p99 0.761, median 0.657.
- **Token lengths** (Gemma tokenizer, messages and tool schemas without template markers): training rows
  4,524-8,322, median 5,716, p95 7,095; none above 36,864.
- **Thermal lint:** 0 hits in all 7,358 scored transcripts; an independent `grep -i
  'temperat|heat|therm|kelvin|celsius'` over both decompressed files finds 0 lines.
- **Episodes:** 9-32 assistant turns, 3-26 probes (median 13).
- **Blind controls** (200 solved families): blank fact sections 200/200 teacher errors; another type's
  manual 200/200 errors; another family of the same type 163 errors, 29 score 0, 5 partial, 3 still 1.0.
- **Held-out quirk pairs:** solved 45.2 % vs 41.6 % for the rest; never in the training file.
- **Per quirk** (families / solved at 1.0): Q01 1882/651, Q02 2821/1247, Q03 2334/1003, Q04 2360/1062,
  Q05 2345/1047, Q06 2417/1110, Q07 2279/1011, Q08 2721/1054, Q09 2321/1067, Q10 364/158, Q11 2402/1039,
  Q12 2344/996, Q13 2863/1225, Q14 1009/83, Q15 346/118, Q16 331/48, Q17 330/170, Q18 984/289,
  Q19 1575/523, Q20 493/151.
- **What the 1.0 filter still drops most** (`rows/failure_report.json`): Q14 silent clamp (8 %), Q16
  identity residue (15 %); faults that are not documented at all (bit-mask 0/97, inline 0/203,
  error-code 1/86); the optical power meter (25/168) and electrometer (59/325) types.
