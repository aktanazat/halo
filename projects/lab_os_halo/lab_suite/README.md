# Simulated lab stations

All instruments, data and replays are simulated. No real hardware was used.

These four opt-in environments do not import the judged simulator, alter its
registry or affect its training configuration. UV-Vis tests concentration with
a blank, standard and compatible sample reading. Anneal tests ordered booking,
verification, hold and release. Custody tests identity, queue ownership, data
provenance and the ELN entry. The chain processes a coupon and a separately
prepared aliquot from one lot, then records both results. It accepts each
handoff from a successful station reply, not a model's assertion. The anneal
parameters are synthetic, not a procedure for any furnace.

## Prospective replay gate

Use only the registered LabSuiteMgr ranges (upper bounds excluded):

| Station | TRAIN | Internal bench |
|---|---|---|
| UV-Vis | `[9540100,9540148)` | `[9540268,9540284)` |
| Anneal | `[9540148,9540196)` | `[9540284,9540300)` |
| Custody | `[9540196,9540244)` | `[9540300,9540316)` |
| Chained lot | `[9540244,9540268)` | `[9540316,9540328)` |

Each script draws only on the public briefing and observations. Log every
call, then replay from the same seed on a new station and compare every
serialized response and metric, including the terminal observation. For all
168 TRAIN and 60 bench episodes, require terminal completion, score at least
0.8, zero violations, zero credit for a terminal action without its evidence,
and no credit for citing an unissued observation. Test ordered stage gates with
hand-written unit fixtures. Record per-episode replay hashes, score, calls and
violations. Fail the export on any gate violation. All reported pass rates
from this process describe a scripted policy, not Gemma or another model.

Run from `projects/lab_os_halo`, with exact team-reviewed receipt and registry
bytes and a new output directory. Keep the two splits in separate directories.

```sh
python -B -m lab_suite.export train --preflight "$RECEIPT" --preflight-sha256 "$SEED_SHA" --pool "$POOL" --out "$TRAIN_DIR"
python -B -m lab_suite.export bench --preflight "$RECEIPT" --preflight-sha256 "$SEED_SHA" --pool "$POOL" --out "$BENCH_DIR"
```

Each TRAIN row contains `prompt` and `tools` as canonical JSON strings,
`source` as a versioned string and `images` as an empty array. Tool call IDs
join each agent call to its observation. The last assistant call remains the
supervision target; its tool reply is hashed in replay evidence but is not
serialized into the training conversation. The bench exporter writes only
a private evidence manifest. It never writes transcripts or optimizer rows.

This is a separately audited training offer, not a change to the frozen mix.
Before admission require pinned native rendering and overlap/key review. A
matched judged-suite and general-capability comparison would be needed to
measure transfer; this work does not run those model comparisons.
