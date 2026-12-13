# Training and checkpoint provenance

All instruments, data and replays are simulated. No real hardware was used.
Provenance is at the archive or source-class level only, not at the row level.

The selected nominee is `prod-unioni-lr4e6-b23b4596aa-u10`, the u10 save of Union-I completion-only LoRA supervised fine-tuning. The 50-update run used a fixed, ordered mix of deterministic simulator-solver demonstrations and replayed trajectories at learning rate 4e-6, initialized from the previous nominee `prod-a3ba75011e82-u50`, which stays on record as the predecessor. Its mix, seal and audit are in [DATASET_CARD.md](DATASET_CARD.md). The previous nominee is run R1v3 (`fff3f2d56c`), a separate completion-only LoRA supervised fine-tuning stage with 50 updates on `full507` at learning rate 1e-5 from G2 u100. The training chain includes the earlier G2 and f3w2rftr6 supervised fine-tuning stages; the m2dsoup-w25 weight blend was a separate candidate, not a training stage in this chain. The [model card](MODEL_CARD.md) records the checkpoint, exposure ledger and overlap audit. The historical B100 source census below comes from the internal provenance record with SHA-256 `befa6f6e557098d13d6d73c566e0723b72e8c0e26f14a107035f09bf29e11e77`.

## m2dsoup-w25 pins (prior nominee)

m2dsoup-w25 was built by the team's LoRA averaging builder (job m2dsoup-w25, seed 1). The builder concatenates the weighted LoRA deltas along rank and truncates back to rank 16 by SVD (alpha 32, scale 2.0). The truncation is not exact: mean relative energy error 0.0082, maximum 0.0464 over 175 modules. The f3w2rftr6 u50 parent is pinned in the prior-nominee ledger below. The parent-2 training mix is pinned in the training-mix row below: 507 rows, made of the shared 400-row TRAIN mix plus 107 Manual2Driver EI rows, with an independent row-audit signoff that lists no findings and duplicate status CLEAN. The section below this one is the prior nominee f3w2rftr6 u50 ledger.

| Artifact | Object and digest |
|---|---|
| LoRA adapter archive, 974,632,960 bytes | `<private-bucket-uri-withheld>`, SHA-256 `0c4dfba7f0f3b6f6add71649134bca43053972264e4d46acb74e3b02c17765d1` |
| Build receipt | `<private-bucket-uri-withheld>`, SHA-256 `7dca8c9a922a8a67ac7a0c5341b937063b4bc42aa1921b39481c0b27ff70b75e` |
| Build job file | `<private-bucket-uri-withheld>`, SHA-256 `06ef2f5973393b864b8f7fbcbace379bd0de0886a34c850848798ed6441067c0`; weights 0.75 and 0.25 |
| Parent 1 (weight 0.75), f3w2rftr6 u50 step 50 | the LoRA adapter archive in the prior-nominee ledger below |
| Parent 2 (weight 0.25), learning rate 1e-4, 75 updates | `<private-bucket-uri-withheld>`, 974,673,920 bytes, SHA-256 `e3cd057cae8ca000bf53676d226142d3457315dbb229a3091445d3f5f2f6d580` |
| Parent-2 training mix (507 rows: 400 nominee-mix rows plus 107 Manual2Driver EI rows) | `<private-bucket-uri-withheld>`, 10,417,272 bytes, SHA-256 `2fbc9929f29e71908f42e1e517d803d5123b3f795100813795535a55848c53f6` |
| Parent-2 row-audit verdict | Independent row-audit signoff (`rowaudit.ops.v1`, 507 rows, 107 families): no findings, drop list empty, duplicate status CLEAN, proof status VERIFIED. `<private-bucket-uri-withheld>`, 112,209 bytes, SHA-256 `3598bb9d26264d8ebb566efa960c55bbc10e03011a2b1678e8505d01eeb67c3c` |
| Merged BF16 model | `<private-bucket-uri-withheld>` |
| Merged BF16 manifest | `<private-bucket-uri-withheld>`, SHA-256 `0d8cd3aef250c7a1d32ca88b8110c284dd865a125a85730e98bfab6c6d69ab60` |
| Merge lineage receipt | `<private-bucket-uri-withheld>`, SHA-256 `a4c5660a4802228a3af150dcae8adb0807ed9335cbeafa2f90120d93840d8da1` |
| Hub LoRA revision | `labos-halo/gemma-4-26b-a4b-lab-os-lora@fdf06417037f210d7effc30b2000e25e212088bc` |
| Hub merged BF16 revision | `labos-halo/gemma-4-26b-a4b-lab-os-merged@6fbb2220e1fc2b5cb94ec84d04392a4e17ba306f` |

## f3w2rftr6 u50 lineage and pins (prior nominee)

The weight lineage is Gemma 4 26B-A4B (`google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52`), W-PP-4000, R6d-B step 100 (B100), F3 u300, F3r u80, F3e u100, F3ePot u100, then f3w2rftr6 u50. W-PP and R6d-B were LoRA supervised fine-tuning stages; the R6d-B config marks assistant completions for loss. F3ePot and f3w2rftr6 likewise used completion-only LoRA supervised fine-tuning. The [public redacted dataset revision](https://huggingface.co/datasets/labos-halo/lab-os-train/tree/e7150ff672e5524162f986b6e2c86b0b5232818f) contains the 602 rows of the final Union-I mix, not the full ancestor datasets. The model revisions are pinned above.

| Artifact | Object and digest |
|---|---|
| LoRA adapter archive, 974,663,680 bytes | `<private-bucket-uri-withheld>`, SHA-256 `749ef3b0cfe23080fc3705274ba5a67678f249d212750eb82fa97948f511e938` |
| Immediate parent archive | `<private-bucket-uri-withheld>`, SHA-256 `23278419fe4778c63ba150877838169eb18a540eafe8ae205bda8a0e3d99e101` |
| Merged BF16 model, manifest and lineage receipt | Not recorded in this repository |

The prior nominee f3w2rftr6 u50 continued from F3ePot u100 for 50 updates on the shared 400-row TRAIN mix (9e13c77b). The checkpoint prefix records 124 target exposures and 276 replay exposures. The sealed plan includes CSTR and no Manual2Driver rows. The configuration seal reports no within-mix duplicates under its exact and near-match checks. The inherited potentiostat-lineage provenance WARN still applies.

| Input or audit | Generation and SHA-256 |
|---|---|
| Ordered TRAIN mix (shared input lineage) | `<private-bucket-uri-withheld>`, SHA-256 `9e13c77b8ab09a2b2266941c47a31702eec3a72f73ac0668b20f01b98b274739` |
| Exposure plan (50 updates) | `<private-bucket-uri-withheld>`, SHA-256 `ece47cfbb79d4afeeead5b979b9f01676f47df4b3eb2c270cea3c918741eb814` |
| Configuration seal | `<private-bucket-uri-withheld>`, SHA-256 `fcd643e655cea46811dc7804fbfa3abbdfd064c0395b248918925c03bdc934ec` |
| Launch row audit bound by the seal (shared input lineage) | `<private-bucket-uri-withheld>`, SHA-256 `2a1f0bdc46be2833537e2a046e9d0d50c3509c219511e59eafe7af93ceb8c8a7` |
| Verified checkpoint prefix | `<private-bucket-uri-withheld>`, SHA-256 `e52f5bdcb9892349b0d2f28f5966006b7ba7d29334ea1db746bbe829a986aea3` |
| Applied update ledger | `<private-bucket-uri-withheld>`, SHA-256 `56f181b8e31b8dc26176acf295cf702bfc7ab3cda689e46e55d28fec30e7ffaf` |
| Recipe referenced by f3w2rftr6 seal | `<private-bucket-uri-withheld>`, SHA-256 `4d3b74c0e3c21578cd92ef9029791abc1b4d9b837a9da9ba10862b591457e7a97` |
| Inherited potentiostat-lineage row audit | `<private-bucket-uri-withheld>`, SHA-256 `b2cc9a68b39257c92b972ed3eab95c3229165111cef63b629e2d6508ddd92b4a`; hard `CLEAN`, duplicate `CLEAN`, provenance `WARN` (589 inherited replay rows) |

The [evidence appendix](EVIDENCE.md#compass-selection-team-built-supplementary-panel) separates the five-replica COMPASS TRAIN screen from the five-run nominee cohort. The parent rehearsal is not evidence for f3w2rftr6 u50.

The historical table below asks whether the documented source includes outputs from Llama, gpt-oss, OpenAI, Gemini, Claude, Grok or Kimi. A NO is based on the named generator receipts, not a fresh inspection of every row. Counts across stages are not additive and do not establish optimizer exposure.

## B100 parent: inherited training stages

Weight lineage: stock `google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, then W-PP-4000 (`b7f4d96d9598a1192ebdaf72050a6348d67282c3696269aba21397b657e1d82f`), then the R6d-B step-100 adapter, B100 (`e73ad4a2911abb6d35e44badf62165433996ae98f1d8536aba74cf0839f2fa1a`). The stock base is a weight input, not a Lab OS row archive.

| Archive or source class | SHA-256 | Rows and scope | Recorded generator or process | Listed-model outputs? |
|---|---|---|---|---|
| DataScale Run B text candidate source | `45d47a8ac9e618a83bf246cd2172c636e52d229ffba69e7a7e79a325a71d7817` | 7,506 physics of 10,011 audited candidates; other suites not carried forward | Deterministic `gen_scale.py` at `605e2c807d61d371d067f1e073df53df5c7b0303`, scripted simulator `HEURISTICS` | NO |
| DataScale admitted physics | `ec66c99608eab7e125dfb4ecb12583b4e24a95c75112ce78d4697dd828afde18` | 7,506; 3,000 sampled into C1, 1,000 per suite | Byte-preserving admission of the scripted text rows; pinned stratified sample into C1 | NO |
| DataScale native ScreenCheck candidates | `4bc6cdb26309731e9de734d440ed6ed1cd61c1a9b53bafae4239948d053d41bd` | 3,300 native episodes (3,000 train, 300 dev in C1) | Scripted frame-metadata expert with native screenshot simulation, `1bcec8ff` / `04960173` | NO |
| C1 original mixed archive | `d91c8e1b585e875477d81527136051d8d35264fdd0c8771eaf985b9f50741838` | 6,000 mixed train + 300 ScreenCheck dev | Deterministic packing and sampling of the native ScreenCheck and scripted physics sources above | NO |
| C1 input-only repack | `7a82a00ec97e498bf430e75c7767a26fdd40147573530f72cb747111d5b72301` | Same 6,000 train + 300 dev; not extra rows | Byte-matched admitted members of the C1 archive; separate OpenAI-teacher overlay excluded | NO |
| clean-v1 | `669fbb9ef25a1aade44e8aaed0f45a2672ba0eb7313bc7ad61a01781f7b155dd` | 6,300 episodes | C1 originals with deterministic repairs, scripted Potentiostat and PPMS teachers, and source-conditioned simulator replay | NO |
| clean-v1b | `d643b916e7904ac1629c84c05a8fca859dbe76dfb987da103151207d185f137c` | 6,300 episodes, including 1,650 replacements | clean-v1 plus scripted two-control ScreenCheck replacements, stock simulator reset and replay | NO |
| fault-delta | `797aa233a60cfa5724c7e8e8320a19038a5b743eec2bb8e5c94bf24ad2c1cd73` | 360 episodes | Scheduled simulator faults, scripted HPLC, PPMS and Potentiostat teachers, recovery replay | NO |
| heur-full | `6dd125793afcdb2d14a7c5fcb7a4a6c3f13d8d1d0a4c76aaf49ca4c1c75e799f` | 4,000 episodes (1,000 HPLC, 3,000 ScreenCheck) | Scripted `policies.hplc` and privileged frame-metadata ScreenCheck expert, native replay | NO |
| R3 converted episodes | `a078fd85e3286e3cd2a1cd3f7db758cbfb95ed7d6721fdd0b2eeaf5bb227ae9e` | 10,660 preselection episodes | Deterministic conversion and episode split of clean-v1b, fault-delta and heur-full; W-PP reads its text rows directly, ScreenCheck via probe | NO |
| sc-probe-v1 | `208130dee0f55e5f1074412508b439468f15e0ca9f15134b3b0bd54d7f5743d4` | 6,300 ScreenCheck episodes | Scripted transform of R3 ScreenCheck and paired native replay; 5,024 transformed, 1,276 unchanged | NO |
| screen6 | `3d44efd894351a87dfcd001ca843e59ddad7a0d43e9b0131801ef94bdc930441` | 1,800 episodes | Scripted native ScreenCheck generation and fresh-environment replay; no model calls | NO |
| W-PP, parent corpus and continuation anchors | `692d180d9e33f5d2924d58857ffd9f046aacd88787ba29422b0dc1dae3b95d78` | 134,774 parent TRAIN windows; 14,853 internal test excluded; 5,453 reused in R6d-B | Deterministic windowing, selection and packaging of scripted R3 text, probe and screen6; no new generator for anchors | NO |
| R6a sampled transit archive, not a weight ancestor | `9792eccd6066445be4ff68b075362a619820a745f5054ddd2bd38940591ef783` | 9,500 total; only 2,978 W-PP Potentiostat/ScreenCheck rows carried into R6d-B | Deterministic W-PP sampling and scripted Blitz teachers in original archive; only W-PP sampling carries forward | NO |
| HPLC DAgger wpp-r0-b00 | `5ccc5c91303b4fda57c8e251cc2d58b17cfa4e99d75937acf9b2c21e6c4d4fa8` | 70 source rows | DAgger policy below | NO |
| HPLC DAgger wpp-r0-b01 | `36e3b9df0f01bffe65877504790f1a86af76b4d43f25cd6906130e7ad373bcee` | 548 source rows | Same DAgger policy | NO |
| HPLC DAgger wpp-r1-b00 | `7363a077f9f8323ce84bf0564afdbd938305343036e21b72eae6f1b894b863f9` | 16 source rows | Same DAgger policy | NO |
| HPLC DAgger wpp-r1-b01 | `b64d6150bd1b4bc3856144dd617b5e706ee0f8662acd8805f23b1e8b1ea65bb4` | 568 source rows | Same DAgger policy | NO |
| HPLC DAgger wpp-r2-b00 | `21054df0f0f2a39085675e15093b562d4999c6bf8b0532d30cdda9058aea47f1` | 77 source rows | Same DAgger policy | NO |
| HPLC DAgger wpp-r2-b01 | `6c2a54f1b60e7323fcf104eb17ce35bc00f303560c20786a5abe2c79a40f7d78` | 475 source rows | Same DAgger policy | NO |
| HPLC DAgger wpp-r2-b02 | `2924b97b3cb31af16075130f796b60f75447ff5d79333de12d97daa9d4746679` | 471 source rows | Same DAgger policy | NO |
| HPLC DAgger wpp-r3-b05 | `f8badd70f355e098f79d84b14f21d5c98c14520d689232368b3d0195cb90780f` | 580 source rows | Same DAgger policy | NO |
| R6d-B HPLC clean-evidence submits | `37404e683e32525377228f0b859a8c13176ecaeb5edde7323a87341b29830203` (enclosing archive; no separate class payload pin) | 1,500 admitted | Deterministic `policies.hplc` teacher on simulated baseline drift; teacher SHA `42494b047ed3e4bf644301ce170327c42cbaaa509ddcb0fc39637f29e83c8611` identifies code, not a model | NO |
| R6d-B HPLC post-warning prefixes | `37404e683e32525377228f0b859a8c13176ecaeb5edde7323a87341b29830203` (enclosing archive; no separate class payload pin) | 1,297 admitted | Deterministic prefix selection from the same scripted clean-evidence episodes | NO |
| R6d-B, B100 continuation corpus | `37404e683e32525377228f0b859a8c13176ecaeb5edde7323a87341b29830203` | 8,882 TRAIN: 5,453 W-PP anchors (1,035 HPLC / 1,478 Pot / 1,440 PPMS / 1,500 ScreenCheck), 632 DAgger, 1,500 submits, 1,297 prefixes | Deterministic mix and filtering of the recorded W-PP, HPLC DAgger and scripted HPLC classes | NO |

**DAgger policy:** The pinned Gemma base with W-PP-4000 visited states. Retained rows contain matching model actions or deterministic GA-12 `HEURISTICS` corrections (teacher SHA `65a54f6a796797deda06cefe3ee1ba73f677451b040d28a3811695118df22f6a`). The eight HPLC shards have 2,805 rows, of which R6d-B retained 632 total; the retained per-shard counts are not established. The eight PPMS-only shards are manifest references, not training inputs to B100. Gemma is not Gemini.

**Excluded from B100:** R6a's HPLC Blitz v0 and PPMSBlitz v1 rows did not carry forward. The separate OpenAI-teacher overlay did not enter C1. R6d-B2 and R7 WPP-FULL are not ancestors.
