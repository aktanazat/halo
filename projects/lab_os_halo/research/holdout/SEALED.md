# Sealed simulator holdout

Aktan Azat and Davis Rens.

All instruments, data and replays are simulated. No real hardware was used.
CSTR episodes were excluded from the audited training datasets.

The ft-gemma track fine-tunes Gemma. ScreenCheck asks models
to read simulated instrument screens and respond to display
faults. HPLC estimates mixture parameters using liquid
chromatography; PPMS fits a phase boundary with a physical
property measurement system. The potentiostat suite infers
parameters from an instrument that controls electrical
potential; CSTR estimates reactions in a continuous
stirred-tank reactor.
LoRA is a low-rank model adaptation method. Native tool calls use
the model's structured tool-call interface. pHash is a perceptual
image hash; Jaccard measures set overlap.

## Superseded v1

V1 is retained for provenance, not primary evaluation. The v1 audit found near matches to training. V1 was replaced before tuned evaluation.

V1 must not be used for primary claims, training, filtering, selection, probes or tuning.

Lab OS commit: `d5855c499ed4e601e1377a991d942e25f4689545`. SHA-256: `e3d567fa6efc05f66308154ef4bc4637eb36d07c702c6ebcf6424fabc653e369`.

Sealed v1 was superseded before any tuned evaluation; after release verify its committed manifest with `python research/holdout/build_sealed_v1.py --verify`, or reproduce it at a fresh path with `python research/holdout/build_sealed_v1.py --out /tmp/sealed-v1.json`. No goal- or score-based selection was used.

Zero seed or ID overlaps were found with the recorded earlier holdout, training and calibration sources. Mixed calibration seeds are unrecorded, so their separation cannot be verified; dynamically constructed seeds may also be missed by literal searches.

Text audit, 763 training rows against 92 cases: exact/normalized goal pairs 3,052/3,052; exact/normalized/near (0.90) prompt pairs 2,088/2,088/3,052. GUI audit, 288 v2 goals against 72 cases: exact/normalized/near cases 0/0/40; near pairs 2,746 (normalized goal similarity 0.90).

## Sealed holdout v2 preregistration, 2026-12-02T09:13:43Z

Before generating v2 or inspecting its items, reserve standard-difficulty HPLC `pump_air_bubble` with four analytes, PPMS `stuck_switch_heater` with hidden `T_c_K >= 12`, and potentiostat `ir_overload` with hidden `E0_V >= 0.075`; filter matching text training rows. These source-prior regions distinguish simulator state, not fixed suite goal templates. Hidden parameters are partition labels, never model inputs. CSTR and Manual2Driver remain eval-only.

Draw four cases per text suite from consecutive eligible seeds, selecting initial matches in suite order without reuse. Draw 36 ScreenCheck cases in the three training apps, 12 per app, all naturally initialized `hidden_modal`; remove that app/fault combination from the filtered GUI candidate. Draw 36 cases in the CSTR app, which is outside the audited GUI training corpus, six per natural fault/control condition. Never force app or fault. Take the initial eligible unused seeds for each stratum. Pooled results across all 92 cases are primary; report the two GUI strata separately as secondary. This design predates tuned results and uses no v1 item-level matches.

## Supplement preregistration, 2026-12-02 01:37:50 PT

The primary 92-case draw remains unchanged. To improve secondary text precision (assumed paired SD 0.20; 80% power; n=20 MDE 0.132), select 40 additional cases in the same text reserved cells, 14 HPLC, 13 PPMS and 13 potentiostat, using the initial unused eligible seeds in suite order within the preregistered range. No evaluation outcomes were seen. Store separately as `text_supp`; report text alone and text plus supplement side by side, never pool the supplement into the primary metric.

The canonical private seed-list SHA-256 is `93582fc4093606807d598373b0528196e4cf07917b83ec37a687b443d1e71a16`. The exact ranges were committed privately on 2026-12-02, before any tuned evaluation. Release is planned before December 9, after the checkpoint hash and paired results are committed; the seed list must match the SHA-256 above.

The sealed seeds are disjoint from all recorded training and earlier evaluation seed ranges. `research/holdout/build_manifest.py` checks recorded seed namespaces; `research/holdout/tests/test_sealed_v2.py` checks v2 and supplement uniqueness and their separation from earlier manifests. The recorded local and Mac manifest-test runs each passed two tests with exit 0. Unrecorded mixed-batch calibration seeds remain a limitation.

### Release

The plan is to add the held-back files in `submission/SEALED_RELEASE.txt` to the public release after the Run A checkpoint SHA-256 and paired results are committed, and before December 9. At release, verify that the published canonical seed-list SHA-256 equals the commitment above and that its sorted seed lists equal the seeds in the published manifests. The sealed material stays private until that point.

## Sealed holdout v2 protocol and overlap audit

V2 SHA-256 `1ce3eb9728e289eefeddddab1be66dde0e6233bcb5fad51c92a29333ac39581b`; supplement SHA-256 `4f50315a6ac93f9ab37c0b9140172d3a42e0ec4bfcf35ce38fe62e825b01e6da`. Pinned simulator commit is above. V2 is the primary evaluation; never use it or the supplement for filtering, selection, probes, training or tuning. Evaluate once per final checkpoint. Supplement is secondary. No tuned evaluation outcomes informed either draw.

The approved rule removed 136 of 763 text rows and 48 of 288 GUI rows. The historical GUI pilot used the original 288 rows; Run A plans text only. Retained text SHA-256 `5c4d1e4ad5a4052d67ca14bf2b80522db1d01b682d4a7f5e1e0470e1c19222ac`; filtered GUI candidate SHA-256 `bd1a5b046968ec6d39264adc071c572b3475df28e4a711041e7c88a8969c3b13`. Their manifest hashes are `bc1ae273637c4b91dbf1b1b24fe29273d06d44c03f403b64adfd7cc0adb626de` and `063eb384c9d16b42bee1d58bdf21721ca25a6d9e6fc5075044e7a3582947f6e6`, respectively.

Recorded training and calibration seeds are disjoint from the v2 and supplement seeds; mixed-batch calibration seeds were not recorded, so their separation cannot be verified. Auditing retained rows found zero seed and case-ID intersections. The reserved state cells are excluded from the corresponding training rows, but fixed suite goal and briefing templates and tool schemas are shared by design. The simulator state partition does not establish novel prompts or trajectory independence. Organizer acceptance of shared templates has not been requested.

The one-shot `research/overlap/check_overlap.py` audit found, among same-suite pairs, v2 text exact/normalized initial-message matches 1,644/1,644, exact/normalized goals 2,508/2,508, and near initial-message matches 2,508 (normalized SequenceMatcher >= 0.90). GUI exact/normalized initial-message matches were 0/0 and near matches 2,649; exact/normalized goals 0/0 and near goals 1,407. Text fault-type, step and initial-setpoint-bin combinations matched in 440 pairs; the reserved hidden parameter is not included in those bins. GUI app/fault plus initial goal bins matched in 0 pairs; 31 of 72 initial images were within pHash distance 5 of a training trajectory frame. The secondary `text_supp` holds out seeds, not the audited fault/step/setpoint-bin cells: it has 1,510 such matches. Its exact/normalized initial-message pairs were 5,524/5,524 and near pairs 8,548. Its selected hidden-parameter region remains excluded from the filtered text rows. Never pool it into overall. Full model trajectory or observation-sequence overlap is unmeasured: no v2 model trajectories exist. These pair counts are not independent episodes and are not evidence of semantic novelty.

With assumed paired SD 0.20, independent episodes and 80% power, planning MDEs are 0.059 pooled (n=92), 0.096 per GUI stratum (n=36) and 0.132 text (n=20). This is a planning assumption, not measured variance; per-suite power is weaker.

### Judged-command scope

The preregistered primary remains 92 cases via `paired_eval.py` with a driver sandbox. The judged Halo command uses a predeclared 88-case subset: text 16, ScreenCheck A 36, ScreenCheck B 36. It excludes the four Manual2Driver cases by suite name only, fixed before results, because grading executes model-generated code and requires a sandbox. Case IDs are in the pinned manifest. The manifest and its hash remain unchanged.

Selecting Manual2Driver requires the sandbox; any subset without those cases is non-primary.

### Scripted trajectory diagnostic

After sealing, scripted-heuristic diagnostics were run on all 92 primary and 40 supplementary cases to characterize overlap; they informed only the predeclared sensitivity reporting, and no model was trained, tuned or selected on them.

As a proxy, not a model result, a scripted heuristic regenerated rollouts at 867 filtered training seeds; the GUI training rows themselves used a different expert. Exact 5-gram-set Jaccard compared their normalized tool-call and observation sequences with 84 v2 cases; eight CSTR and Manual2Driver cases have no corresponding training suite. All 72,828 Cartesian pairs comprise 19,788 same-suite and 53,040 cross-suite pairs. Bins `<0.5`, `[0.5,0.7)`, `[0.7,0.8)`, `[0.8,0.9)`, `[0.9,1.0)`, and `1.0` contain 71,599, 497, 444, 0, 0, and 288 pairs. Maximum similarity at least 0.9 occurred for text 0/12, ScreenCheck A 0/36 and ScreenCheck B 6/36; screenshots are excluded.

The primary GUI overlap comparison uses stored GUI training actions against scripted v2 GUI actions, with images, prompts and all observations excluded. Across 240 training rows by 72 cases, six Jaccard bins (below 0.5, 0.5 to 0.7, 0.7 to 0.8, 0.8 to 0.9, 0.9 to below 1.0, and 1.0) contain 16,992, 0, 0, 0, 0 and 288 pairs; maximum similarity at least 0.9 is A 0/36 and B 6/36. Including intermediate observations, while excluding the final observation absent from the stored rows, gives the same histogram and case counts. A 1.0 shingle-set score does not by itself establish identical ordered trajectories.

For text, the primary overlap comparison uses stored actions from the 627-row Run A text set against scripted-heuristic actions, not a model. Exact Jaccard uses normalized 5-gram sets, excludes prompts and observations, and compares every training row to every case. In the six bins above, the 12,540 primary pairs contain 11,888, 0, 0, 652, 0 and 0; the 25,080 supplementary pairs contain 22,961, 0, 0, 2,117, 2 and 0. Per-case maxima in those bins are 16, 0, 0, 4, 0 and 0 for primary text, and 27, 0, 0, 11, 2 and 0 for supplement. Thus 0/20 primary and 2/40 supplementary cases reach 0.9; both supplementary cases are PPMS stuck-switch-heater faults. The eight CSTR and Manual2Driver cases have no corresponding training suite.

Including intermediate observations, with the final observation excluded from each trajectory and terminal driver submission not executed, the pair bins are 11,888, 208, 444, 0, 0 and 0 for primary text and 22,961, 676, 1,443, 0, 0 and 0 for supplement. Per-case maxima are 16, 0, 4, 0, 0 and 0 and 27, 0, 13, 0, 0 and 0 respectively; no case reaches 0.9. These are shingle-set similarities, not proof of identical ordered trajectories.

Before any tuned evaluation, report primary text and text plus supplement both with and without cases whose actions-only maximum Jaccard against the Run A text rows is at least 0.9: none of the 20 primary cases and two of the 40 supplementary cases. This sensitivity does not alter the preregistered pooled primary.

In the proxy comparison, the 288 pairs are six B cases times 48 retained GUI training-seed rollouts, all disabled-interlock cases: their ordered two-action heuristic sequences are identical. For each of the six, its initial rendered screen's pHash lies within distance five of a frame from those training rows; that is not proof of pixel identity. The planned Run A uses text only. These GUI rows are not part of its training data. This diagnostic does not establish trajectory independence. No GUI-trained Halo run is approved; any such run would report GUI B without these six cases as its primary result.

As a secondary observation-only comparison, same-suite serialized sequences had exact/near pairs 0/482 for text and 288/690 for GUI; near means SequenceMatcher at least 0.9 with autojunk enabled and includes exact pairs. This diagnostic is not a model result and does not establish trajectory independence.

Before any tuned evaluation, the secondary ScreenCheck B report additionally specifies a sensitivity analysis with and without the six cases whose scripted-trajectory maximum Jaccard similarity is at least 0.9. The preregistered pooled primary remains unchanged. For any GUI-trained run, B excluding those six is the primary GUI B result.

Target: at most 90 minutes per model and policy seed on one H100-class GPU, not a guarantee. An illustrative throughput projection uses 1,424 turns: four cases at each historical suite mean of 39, 43, 60, 60 and 10 turns, plus 72 GUI cases at eight turns. The historical calibration measured 630 turns in 187.245 seconds across a concurrent batch, giving 0.297 seconds per completed request of aggregate throughput, hence about 7.1 minutes for 1,424 turns, excluding startup. This is not measured individual-request latency, nor a serial forecast; concurrency, image costs, batching and workload differ. Estimate, unmeasured on the stock image; replace with measured wall time.
