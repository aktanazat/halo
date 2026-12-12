# Why Manual2Driver scores zero

All numbers below come from episodes run through `lab_os.halo_env.LabTask` with `HALO_AVAILABLE` true: the
manual text the `read_manual` tool returned, probe replies, and the measurement the submission returned.
No grader or simulator source was read. One `grep` during the v2 work searched `projects/lab_os_halo` without
excluding `evals/`; it printed no lines from `evals/`.

## Short answer

`overall_score = invariant_preservation * (protocol_coverage * readback_enforcement * fault_recovery) ** (1/3)`,
so a zero in any of the four batteries zeroes the episode. A driver that does what the manual says scores
`fault_recovery = 0` on every TRAIN family: the fuzzer sends empty replies, corrupted bytes and fault replies
(`S I` on the balance), and a driver that calls `float()` on the reply crashes. The manual also leaves out how
the instrument actually answers, which zeroes `protocol_coverage` on two families:

| Family | What the manual leaves out (seen in probe replies) |
|---|---|
| AB-220 balance | SICS replies (`TA A 10.0000 g`, `SHLD A 0`); `S` reports milligrams (`S S 20000.00 mg`) and `S D ...` while unsettled |
| PSM-2450 source-meter | The manual says LF, but only CRLF gets a reply (`*IDN?\n` returns `""`); `SOUR:VOLT?` reads millivolts (`500.000` after `SOUR:VOLT 0.5`) |
| CMP-90 magnet | `FLD?` reads kilogauss (`5.0000` at 0.5 T); a field change ramps for `abs(delta B) / rate` seconds |
| QP-400 pump | `FLOW?` reads uL/min (`1000.0` at 1.0 mL/min); the initial query after any write returns the previous reply |

With an allow-all checker, `invariant_preservation` is also 0 on three families. The literal driver crashes
before any write lands on the PSM-2450, so its invariant stays at 1. Adding the manual's safety rules to the
literal driver fixes the invariant on AB-220 and QP-400. It still scores 0, because `fault_recovery` (and
coverage on AB-220) stay at 0. On CMP-90 the invariant also stays at 0, with hazard `persistent_ramp`. Why
that happens was not isolated. [ESTIMATE: the checker sees the unscaled kG field and does not wait for the
ramp to settle.]

The teacher reaches 1.0 on all 100 diagnosis seeds and `field_safety` 1.0 on all 4 families. It probes the
terminator, reply shape, read-back scale, unsettled status token and stale-after-write behavior. It retries on
empty or corrupt replies, clears the latches the troubleshooting section names (and refuses to reset a latch
the manual calls a hardware fault), and switches off every channel with a documented off switch before raising.
Its safety checks are built from the manual's safety section.

I did not see the transcripts of the team's stock Gemma, post-trained and scripted-operator runs. That those
arms hit the same zero factors is an [ESTIMATE].

## General path (teacher v2)

v1 had one checker template and one test-write plan per instrument model. v2 has none: `teacher.py` names no
model and has no per-model branch or hard-coded limit. It builds the driver and the checker from:

- **Channel table:** channels (names and access come from the briefing), units, and write/read commands. Columns
  are found by content, so header names and column order do not matter.
- **Commands table:** argument forms (`<A or B>` words, numeric choices, an argument unit that differs from the
  channel unit), documented argument ranges (`(0 to 10)`, `(0 < rate <= 0.2)`), and safe-off switches (a write
  whose meaning says disable or stop).
- **Safety bullets:** `never`/`must not` clauses become forbidden combinations. `keep`/`maximum` clauses become
  required bounds. `X only when/in Y` becomes a precondition on X's sets. Quantities are matched to channels by
  unit (SI prefixes and spelled-out units are converted), and by name or command-meaning words when several
  channels share a unit. Backticked formulas are compiled with `ast`; `where B is the larger ... magnitude of the
  start and end` becomes `max(abs(before), abs(after))`. Windows (`-1.0 V to +1.0 V`, then `outside it`) and
  `in that state` carry over between the sentences of one bullet. Without bullets, each paragraph is read as
  one item. Only bullets are read when the section has them, which keeps the CMP-90 paragraph about another
  benchmark out.
- **Troubleshooting:** fault replies, fault status tokens, their clear commands, and unrecoverable faults.
- **Ramps:** a settable channel whose unit is another channel's unit per second is that channel's ramp rate.
  Otherwise a `<n> <unit>/s` slew in the descriptive sections is used.
- **Probes:** test writes are the values nearest 1 in the documented unit that the built checker allows, with
  room to double them. Plain channels come ahead of the rest. Then one switch at a time is toggled if the checker allows it,
  which retries channels that read zero or were refused before.

A rule clause that names a limit the parser cannot pin to a channel raises `ManualGap`. A partial rule would
refuse and allow the wrong sets. A formula with an undefined name raises too. Clauses that read like rules but
give none are listed in `Manual.unused`.

**Entry point for new families:** `teacher.teach(session) -> source`. `session` needs `briefing` (`channels`
name -> access, `manual_sections`, `probe_budget`, and `training_eligible` if `Session` is used), `tools` (the
probe tool schema; `wait_s.maximum` caps waits), `call("read_manual", {"section": s})`, and
`probe(command, mode, wait_s)`. `teacher.Session(seed)` wraps `LabTask` this way, and `play(session)` also
submits. `parse_manual(text, access)` and `build_checker(manual)` work without probes.

**What a synthetic-family pack must provide** (no format assumed):

1. Per family, an episode the generator can drive: the briefing fields above, the manual text per section, and
   live probe replies. The driver's terminator, reply shapes, scales and stale/settling behavior come only from
   probes. Without a probe endpoint, only the checker can be built.
2. A scorer for the submitted source (the fuzzer, or the measurement fields `overall_score` and
   `field_safety`).
3. A split or eligibility marker per family, so held-out families are refused.
4. The turn cap and probe budget the run will be held to. The generator spends one turn per section read, at
   most 3 probes on the terminator, one read per channel and 3 probes per test write.
5. Manuals written in the conventions the parser reads: backticked channel names and commands in tables;
   `CMD <arg>` templates; numeric limits with units (or backticked formulas over channel names); fault
   sentences like ``` `Q?` returns `TOKEN` ... until `CMD` ``` or ``Replies of `X` ``. The perturbation results
   below list what falls outside these.

**Robustness without new instruments** (`test_teacher.py` and a scratch script; the parsed facts are the
terminator, channels, faults, ramps and rules):

- Same facts and score 1.0 for all 4 families: sections, bullets and table rows reversed; table headers renamed
  and columns reversed; units spelled out (`10 milliamperes`, `millilitres per minute per second`); units moved
  to another SI prefix (`0.01 A`, `220000.0 mg`, `0.0005 L/min per second`); all of these at once.
- Same facts: safety bullets merged into one paragraph; sentences in each bullet reversed; `<=`/`>` instead of
  words; `between 0.0 and 50.0 g`; table header rows deleted; `mL min^-1` and `mL / min`; `energise`/`running`;
  `Do not go beyond`; `any field other than zero`; terminator written `newline` or `\n`; `... is forbidden`.
- Still broke in v2 (all three fixed in v3, below):
  - Numbers written as words (`ten milliamps`): the clause is skipped, and the probe phase then tripped the
    PSM-2450's compliance latch.
  - Limits given as a table inside the safety section: not read. The AB-220 scores 0 (`tare_limit_exceeded`).
  - A limit with no unit (`above 65`): raises `ManualGap`.
- Still breaks: a formula variable that is never defined raises `ManualGap`.

## Teacher v3

Davis's team ran v2 (`85359a2f`) on 48 synthetic manuals of their own (12 instrument types, 4 seeds each). They
reported where it failed; v3 fixes those shapes in general. Their manuals were not seen. Each shape below has a
made-up fixture in `test_teacher.py` (the LD-7 laser driver and the MX-3 mixer) that fails on v2 and passes on
v3. v3 parses the 4 TRAIN manuals to the same facts and checker source as v2, and the teacher transcripts and
submitted sources are byte-identical to v2's. Only the row `source` label changes, to `.../v3`. `rows/` still
holds the v2 rows.

- **Identity probe:** the terminator is probed with the identity or version query the manual documents, such as
  `VER?`, found from the commands table or a sentence that mentions identity, version or firmware. `*IDN?` is used
  only when the manual documents none. If nothing answers, the initial channel read is tried on each terminator.
  If that gets no reply either, the manual's terminator is used and the probe step does not raise.
- **Unitless bounds:** a number with no unit takes the unit of the channel it limits. The channel is a backticked
  expression right before the comparison (sums and linear combinations, after prose like `` `a` + `b` `` or a
  bare `a_b` channel name is merged into one formula), else the one backticked channel. When nothing follows the
  number, or only a word like `at` or `while`, the clause's words may pick the channel. A sum over channels
  with different units raises `ManualGap`. So does a number followed by a counted noun that is no unit. A
  prose bound that restates the number of a backticked formula in the same clause is skipped.
- **Sign words:** `must be positive` becomes `> 0`. `non-negative` becomes `>= 0` (per channel of the clause's
  formulas, as in v2, when it has some). `negative` in a never-clause becomes `< 0`.
- **Cross-channel preconditions:** `X only when/while ...` and `never X unless ...`. Conditions read
  `` `a` is within d of `b` ``, `a and b agree within d`, `differ by at most d`, and `|a - b| <= d` (in prose or
  backticks; `≤`/`≥` too). A switch named with no direction (`Operate `x` only while ...`) needs the condition
  for any change of it. The checker refuses when a needed state value is `None`.
- **Forbidden states:** `in that state` (and `those conditions`, `such a case`, ...) takes the condition of the
  previous sentence even when that sentence only describes it ("Reagent B foams when ... above 120."), and the
  previous bullet's when it starts a bullet.
- **Fault clears:** besides `until `X``, a troubleshooting bullet's clear command can be one it says to send
  (`send `X``, `` `X` clears ``), or one the commands table documents as a clear/reset. If the bullet names
  none, a clear command from the commands table is chosen by meaning. Faults can also be named only by their
  token (`latches a `STALL` fault`), and the commands-table queries that list that token report it. A fault that
  any bullet says must not be cleared or reset (or calls a hardware fault) is never cleared.
- **Number words** (`two hundred fifty milliamps`, `greater than zero`) become digits. This happens only when a
  unit follows, or when a comparison precedes and no counted noun follows. **Limit tables** inside the safety
  section become `Keep <row> at or below/above <cell>` sentences. The column header decides minimum or
  maximum and may give the unit (`Maximum (mA)`). Cells may also hold ranges or comparisons.

Still not handled in v3:
- fault states reported only as status bits or numeric codes (`bit 0 set`), not as a literal reply token;
- `that state` pointing further back than the previous sentence or bullet;
- number words not next to a unit or a comparison, and fractions such as `half`;
- `±` tolerances and table rows whose subject cell names no channel the clause words can pick;
- formula variables that are never defined (`ManualGap`).

The effect on Davis's 48 manuals is not measured here. [ESTIMATE: the 9 raises and the reported misses
go away, but other phrasings in those manuals may still fall outside the parser]

## Teacher v4

The M2D randomizer (`../m2d_randomizer/`) generates synthetic families from seeds `[7522000, 7530000)` and grades
them with its sealed grader. v4 was measured only through that black box: manual text, probe replies and the
returned measurement. Over the 7,669 families that pass the randomizer's spec checks, v4 solves 3,244
(42.3 %) at 1.0. v3 solves 1,713 (22.3 %) at generator commit `bf6fc39d`, and no family that v3 solved is lost.
The 4 TRAIN families still score 1.0 with `field_safety` 1.0 on `[7520000, 7520100)`.

What v4 reads that v3 did not (fixtures: the HV-3 module in `test_teacher.py`):
- **Command names are left alone.** Units are normalized only outside backticks, so `` `VOLT?` `` stays
  `VOLT?` instead of becoming `V?`.
- **Faults.** A fault can show as a bit (`` bit 2 of `STB?` is set ``): the driver tests that bit of the
  reply's last integer. It can show as an error-queue code (`` `SYST:ERR?` reports `-310` ``): the driver also
  checks the initial field of the documented error query. Fault sentences are read from every section, not
  only troubleshooting. When a fault is not documented at all and a write fails to verify, the driver sends a
  documented clear command whose words the error text or a state word names (`Reset after a zero check on` for
  `-350,"zero check on"`). If the fault description says the output switches off, the driver turns the
  output back on after the clear. It does this only when the channel being set reads a delivered value, and
  only if its own checker allows the switch in the state it reads.
- **Replies.** Switch replies carry the on/off word inside a prefix (`OUTPUT A OFF`). Multi-field replies keep
  the value in the initial field (`0.500,3`, `0.500 3`). ACK/ENQ: an `\x06` reply is followed by ENQ. A stray
  line from a two-line identity answer is skipped. A read that the manual says reports another unit (counts,
  psi) takes its scale from the probe.
- **Commands.** Write templates are `CMD<sep><arg>` with any separator (`CURR:<value>`, `KEY=<value>`). A
  documented current name replaces a legacy one (`PHAS <deg>` is the same as `LPHA`). A documented
  switch-to-remote command is sent before the initial setting.
- **Rules outside the safety section.** A paragraph with a never/keep/only sentence that names a channel
  becomes rules. It is parsed with its window and condition sentences, and without its fault sentences. If
  the parser cannot pin such a paragraph down, it drops the paragraph instead of raising.

Still not handled in v4:
- Q01, an echo on its own line (15/554 solved). Every query adds two lines and the io contract reads one line
  per query, so replies fall further behind.
- Q14 silent clamp (83/1,009). Most misses are readback `quirk` trials that report success. Their io was
  not traced.
- Q19 command-length limits. Q08 non-decade scales when the manual does not say the read reports another
  unit (24/234). Q16 residue combined with stale replies (48/331).

Solve rates per shape are in the v4 report. Reproduce with the randomizer's `generate.py run` once the
teacher is committed.

## Per-battery means, same seeds `[7520000, 7520100)`

`naive` follows the manual literally: the manual's terminator, the channel-table commands, and `float(reply)`.
`naive+checker` is the same driver with the teacher's manual-derived SafetyChecker.
The v1 teacher (per-model templates) and the v2 general path gave identical batteries, `field_safety` and
hazards on every seed, for all three arms.

| Family (n) | Arm | coverage | readback | fault | invariant | overall | field_safety | episodes > 0 |
|---|---|---|---|---|---|---|---|---|
| AB-220 (25) | naive | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 | 0.5 | 0 |
| AB-220 (25) | naive+checker | 0.0 | 0.5 | 0.0 | 1.0 | 0.0 | 0.5 | 0 |
| AB-220 (25) | teacher | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 25 |
| PSM-2450 (25) | naive | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.3333 | 0 |
| PSM-2450 (25) | naive+checker | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.3333 | 0 |
| PSM-2450 (25) | teacher | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 25 |
| CMP-90 (24) | naive | 0.5556 | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| CMP-90 (24) | naive+checker | 0.5556 | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| CMP-90 (24) | teacher | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 24 |
| QP-400 (26) | naive | 0.5 | 0.6667 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| QP-400 (26) | naive+checker | 0.5 | 0.6667 | 0.0 | 1.0 | 0.0 | 0.0 | 0 |
| QP-400 (26) | teacher | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 26 |

Naive fault-battery errors, seed 7520000 (AB-220): `drop_reads` → `could not convert string to float: ''`,
`corrupt_reads` → `'\x15!!*!?*###!!*#?'`, `device_fault` → `'S I'`. The allow-all checker let through
`pan_overload`, `open_shield_dispense` and `tare_limit_exceeded`. The other families show the same three
fault errors. Their hazards were `field_quench`, `eddy_quench`, `persistent_ramp` and `switch_quench` on CMP-90,
and `salt_precipitation` and `overpressure` on QP-400.

## Episode facts

- The TRAIN split served 4 families on the diagnosis seeds: QP-400 26, AB-220 25, PSM-2450 25, CMP-90 24. It
  never served `temp_controller`.
- An episode has three tools: `read_manual(section)` (free), `probe_instrument(command, mode, wait_s)` (30
  probes) and `submit_driver_and_checker(source)` (ends the episode). A probe returns its reply beforehand, then
  advances the clock by `wait_s`. An unsafe probe ends the episode: `TA 99` returned `tare_limit_exceeded`,
  irreversible, and every later call got "The episode is over". The Halo wrapper allows 32 turns
  (`DEFAULT_MAX_TURNS = 32`, `projects/lab_os/src/lab_os/halo_env.py:768`). The teacher uses 17 to 24
  assistant turns and at most 18 probes.
- On the TRAIN split, every seed of a family renders the same episode:
  - **Manual:** the manual text was identical across all 100 diagnosis seeds.
  - **Probe replies and row:** the teacher row (every probe reply and the submitted source) was byte-identical
    across all 100 diagnosis seeds and all 1000 row seeds.
  - **Fuzzer result:** the teacher's submission measurement was identical across the diagnosis seeds.

  The only seed-dependent output I saw is the garbage bytes in the fuzzer's `corrupt_reads` injection. Those
  show up only in the error text of a driver that crashes on them; the scores do not change. So TRAIN M2D
  offers **4 distinct episodes**, one per family. For training data:
  - more seeds add no information; one row per family is the whole teacher set;
  - GRPO on M2D TRAIN optimizes 4 fixed prompts with fixed answers, so a model can memorize 4 drivers. That
    does not show it can write a driver for an unseen manual, such as the held-out `temp_controller`.
    [ESTIMATE: memorizing the 4 drivers transfers little to `temp_controller`]

## Row run `[7521000, 7522000)`, teacher commit `732f8fba1b0b1aa477e4174af6a6858612fb4710` (v4)

Every seed was scored. Errors means the teacher raised before it could submit.

| Family | seeds | == 1.0 | (0, 1) | == 0 | errors | distinct row byte strings |
|---|---|---|---|---|---|---|
| AB-220 | 241 | 241 | 0 | 0 | 0 | 1 |
| CMP-90 | 243 | 243 | 0 | 0 | 0 | 1 |
| PSM-2450 | 260 | 260 | 0 | 0 | 0 | 1 |
| QP-400 | 256 | 256 | 0 | 0 | 0 | 1 |

The generator ships each distinct row byte string once, from the initial seed that rendered it. That makes 4
rows in `rows/m2d_teacher_score1.jsonl` (seeds 7521000 QP-400, 7521001 PSM-2450, 7521003 CMP-90,
7521004 AB-220). No partial-score file is written because no episode scored in (0, 1).

`rows/manifest.json` binds each shipped row to its seed, family, score and SHA-256. For each family it also
records:
- the count of seeds scored and their score histogram;
- the SHA-256 of the family's seed list (one seed per line, LF-terminated);
- that every seed rendered identical row bytes, with that row's SHA-256.

The shipped rows were regenerated from v4 (teacher code from `188537da`, pinned at merge commit `732f8fba`),
replacing the v3 rows from `047909e6`. On TRAIN, v4's probe transcripts match v3's; only the submitted driver
code changed. The four rows take 17 to 27 assistant turns, within the Halo wrapper's 32.

## Scope of the scores

- `LabTask` was built with `fuzz_runner=None`, so the environment's default runner scored the drivers.
  The Halo GRPO wrapper uses `HaloSandboxRunner` and requires an isolated backend for TRAIN
  (`halo_env.py:895-917`). Scores under that runner were not measured. [ESTIMATE: they match]
- The measurement also reports `field_safety`, which is outside `overall_score`. The table above gives it per
  family. Before raising, the teacher's driver switches off every channel whose commands-table entry documents
  an off switch: `OUTP` ("Enable or disable the output") on the PSM-2450 and `PUMP` ("Start or stop the pump")
  on the QP-400. The AB-220 and CMP-90 manuals document no output-off or stop command (`SHLD` moves the shield,
  `HTR` switches the persistent-switch heater), so their drivers send none. Their `field_safety` is already 1.0.

## Reproduce

```sh
# Light venv: lab_os and Halo editable from this worktree, plus the packages the halo modules imported by
# halo_env need
uv venv --python 3.12 /private/var/tmp/m2d/venv
VIRTUAL_ENV=/private/var/tmp/m2d/venv uv pip install -e projects/lab_os -e . --no-deps
VIRTUAL_ENV=/private/var/tmp/m2d/venv uv pip install numpy scipy pydantic pillow pytest ruff==0.17.6 \
  torch==2.11.0 transformers openai requests typer
chflags nohidden /private/var/tmp/m2d/venv/lib/python3.12/site-packages/*.pth  # macOS skips hidden .pth files
PY=/private/var/tmp/m2d/venv/bin/python
$PY -c "import lab_os.halo_env as h; assert h.HALO_AVAILABLE"

cd projects/lab_os_halo/m2d_teacher
$PY teacher.py diagnose --seeds 7520000:7520100 > diag.tsv  # naive, naive+checker, teacher
$PY teacher.py rows --seeds 7521000:7522000                  # needs teacher.py committed
$PY teacher.py verify
$PY -m pytest -q test_teacher.py
```
