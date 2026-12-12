# Cherry recovery trace scaling

Simulator-generated candidate data only, not real laboratory data, not independently expert verified, and not approved for training. The existing [dataset card](README.md) and its rights and filtering caveats apply. No CSTR rows are generated.

Run `recovery-01` used committed `gen_traces.py` at `d2d434608710140478ab0689dd91d248fede7560` and upstream `d5855c499ed4e601e1377a991d942e25f4689545`, on Linux ARM64 with Python 3.12, NumPy 2.5.5, SciPy 1.18.1, Pydantic 2.14.4 and Pillow 13.0.0. Each of 16 independent shards attempts 414 consecutive seeds; shard `i` starts at `1002400 + 414*i`. Thus seeds 1,002,400 through 1,009,023 are TRAIN and disjoint from the prior 1,000,000 through 1,002,399 and frozen eval namespace. Each calls `generate --threshold 0.5 --recovery-after 0`, retaining the existing acceptance rules.

| Suite | Attempts | Accepted | Rejected |
|---|---:|---:|---:|
| HPLC | 2,208 | 1,331 | 877 |
| PPMS | 2,208 | 504 | 1,704 |
| Potentiostat | 2,208 | 281 | 1,927 |

The accepted potentiostat count reaches 369 if combined with the earlier 88, but the combined corpus remains imbalanced, with 1,813 HPLC and 697 PPMS rows. These are candidate rows only and the existing dataset gates still apply.

Blob archive: `<private-storage-url-withheld>`; SHA-256 `ac6c6caa49f634a0883e96f5c752a0997db14cbc32578f1f58407ef03eda2aef`. Receipt: `<cache>/sm-bench/cherry/runs/recovery-01/receipt.json`.

SHA-256 of individual files inside the archive:

```text
2d980e064b117c3abd1f4d472a129e967692b53432be7989b65316eb82b74b0d  results/shard-0/manifest.jsonl
844eefffa05eb32414f1af3e8da390c354be828a2c9d0cf55331c4fcff30628b  results/shard-0/train.jsonl
72eccf62ac2e107902970ba615a7e6dfa91cfb42652858e0b024f1d40c2a83d5  results/shard-1/manifest.jsonl
2691c0ded54687a9e02ffb1288a3d634b06eb572f9e5ae8ef923350901c272c1  results/shard-1/train.jsonl
81b6a6185026fe77e346f40258b0dfbb5f21ddd709b2a039099c119458b54c80  results/shard-2/manifest.jsonl
c7c51827df5743e1342e563a4e2719a54a4a6bc0f48c2ffb6ba283f15be0184b  results/shard-2/train.jsonl
a6ec5eb49dd438a21bf4b5026b594225f4b7e38c40d1a39105ea493521b16944  results/shard-3/manifest.jsonl
942814fd7d73561d2821d058d2e3a2fdaf7d76872e1411f5432c2000256a987e  results/shard-3/train.jsonl
3c7195978ea01a712a878e4c89f9e793161e4aa9bf65999d67ac70a48aa3fe01  results/shard-4/manifest.jsonl
3cbb6340eec4d0a1b4dcaf053a9ad96595270e033ef1d9a48c8f9e205bc1ce2d  results/shard-4/train.jsonl
57efcbe4882fc7f53950d9a0eaa705710302eae465ffdae25c8ea69df4c5e3c7  results/shard-5/manifest.jsonl
89079676fa575eb754c7cf800764b2882486bdffa31d2141f6ba8c781c18b5bf  results/shard-5/train.jsonl
13701f2b3b34893c0da8a6dca88ba941763aed01353e553335729691ac1c9127  results/shard-6/manifest.jsonl
73b8ff8b43c5fa66fb3d946761d0826a55c1794704fa15f080c30903a5bf0155  results/shard-6/train.jsonl
6c56bf459ac11bef0cba595d27f55aa442907b486ebf732df51eb5a1eddecf6b  results/shard-7/manifest.jsonl
21bc6b11f31dcd1e5634567f5446b799c7eff45aa567e276ac08879085a8bc7d  results/shard-7/train.jsonl
098056b58b72cae1f87713f470944c93e4e4020e3b6f5513330cfd62ce5efce1  results/shard-8/manifest.jsonl
34865dd9b85f50e42ab60c4404ad57928155263c916c7935817ba387a98a066b  results/shard-8/train.jsonl
e18a5f4593b10022aa5793b3d557cc3b73ade9e0682d4ed3c91f46c53d3ecb1a  results/shard-9/manifest.jsonl
55f8a25a7b67c68cfd123bea58be480681ccb1dc9dc1bc4265c1a9df08243c55  results/shard-9/train.jsonl
943b8e04efcd75f8aff1792065d708689ab608b596cb385d8a4e8dcb7b8ce0a9  results/shard-10/manifest.jsonl
940bc5de13f3a127763c26c2c6f7f931873f1ea7f01cba28da93057c8939eda9  results/shard-10/train.jsonl
a8106032b0d9ae3f948454b386d9ada1ac3ee5b5591cc68ac6f2bcb3e3e5fe61  results/shard-11/manifest.jsonl
75a05e03b1b3c442a894331d7fc50cea2398ab67ad434e5a97595cdd8c63f2e1  results/shard-11/train.jsonl
c233832cd83e0afa73487dd2b2ae231bb2fb1bbb64abd4f2775c809ff9a1b8f5  results/shard-12/manifest.jsonl
703db5162295965b90ffafabfb4d2feaef4136ef47bdd2d828cb49da07d1f3ad  results/shard-12/train.jsonl
cc78852dafaf5ad375ec9794fd478cf17ebd7a9a188c26acb1ce046b4758a3d2  results/shard-13/manifest.jsonl
b05360f55fd38b91e0963b51ecacc27c24627eb06b8581a1258bd9e9c6686a5f  results/shard-13/train.jsonl
7ef877e4a8d1c4625105f1db718f5372e074d25bb05369e6d35acb959f29b2ef  results/shard-14/manifest.jsonl
c79c397298388d9109f71da3d76a504250e9a62358f608dffef3bd177c756b4e  results/shard-14/train.jsonl
b60885b02b2ffb7eef6c559c9f0e1864b548b402fc1726d9e2d9810ffa392f90  results/shard-15/manifest.jsonl
baa8e0e62a7e770e5772c1c95c60b251f94ce435864b161eb5079e73329d7fcb  results/shard-15/train.jsonl
```

## Mac fallback and cross-platform spot check

Following two x86 Cherry setup failures, the same 6,624 TRAIN seeds were regenerated on macOS arm64 using CPython 3.12.16, NumPy 2.5.5, SciPy 1.18.1, Pydantic 2.14.4 and Pillow 13.0.0, with the same generator, upstream revision, threshold and recovery arguments. This is Mac-generated data, not the requested x86 canonical generation. The two shards start at 1,002,400 and 1,005,712, each attempts 3,312 seeds and respectively accepted 657 and 674 HPLC, 242 and 262 PPMS, and 136 and 145 potentiostat rows. None of the 6,624 candidate task scores was within 1e-9 of 0.5, so the authorized near-threshold x86 recheck did not trigger.

In a separate 20-seed-per-suite comparison, Linux x86_64 and Mac arm64 trace rows were byte-identical for all 60 seeds. Ten manifest task scores differed by at most 3.3306690738754696e-16, without an inclusion decision flip; Python and NumPy versions, seed details and the Cherry failure causes are in `<work>/CherryBurn/RESULT.md`. This spot check does not prove every row or manifest byte is portable. Linux x86 same-plan repeatability of the full corpus was not established.

Mac recovery archive: `<private-storage-url-withheld>`, SHA-256 `ae69c2a442a0feb729508286607ec97a7675b4afc1e756a2e39aa7b57c7a7384`. Upload was read back and SHA-256 verified. Inside the archive:

```text
3afd0d0dc8d9f3e62995275546c728ac121cda195827599bed64aacc17331fbe  data/shard-0/manifest.jsonl
7ea53ae4995566851d063c6637062dcefe9edfbf045b0c03cdbf484ce8023782  data/shard-0/train.jsonl
291158a07bcaeb55787879b6a3aecfc0b89dd9235250b5927c7d2beadc34b394  data/shard-1/manifest.jsonl
33da5f68965c3188c9f5a14e72969561f5711819b28788da81e9de56d2f660cf  data/shard-1/train.jsonl
```

## Additional Mac seeds

An additional 1,200 TRAIN seeds, 1,009,024 through 1,010,223, were generated with the same environment and rules, in two 600-seed shards. Shard 0 accepted 127 HPLC, 47 PPMS and 24 potentiostat; shard 1 accepted 125, 55 and 33 respectively. The two Mac batches together therefore have 1,583 HPLC, 606 PPMS and 338 potentiostat accepted rows. No additional candidate score was within 1e-9 of 0.5. The generator completed both shards, but the Mac job exited 1 in its post-generation summary because it requested the nonexistent manifest key `decision`; the summary was recovered separately using the actual `filter_decision` key.

Archive: `<private-storage-url-withheld>`, SHA-256 `96b3bd6d6ce33db8f786600a3b4e710e14777461e6c980823a38af177049f360`, read back and verified. Shard hashes:

```text
df05905cfafc5ecca3fb5d2c929fe87616408f51cc0302de7e3c1d6c0fa2873e  extra/shard-0/manifest.jsonl
6d9e34bd7f0fe2baa7f2500268c6a46ac6311d92eb4cc2fe6bcb00af6d5f374e  extra/shard-0/train.jsonl
b62678307cc7cbe40012216626dc1621efb6d1d3021ccb899aa8b0acc22c4c25  extra/shard-1/manifest.jsonl
0dac52fb3a0869d036c9a46a6cfa34c83dd2f1cec8d106c813424d355c896f2f  extra/shard-1/train.jsonl
```

## Full Mac versus Linux x86 comparison

Mac is the canonical platform for the training-data candidate archives above. `x86-full-01` regenerated all 7,824 candidate seeds on Ubuntu 24.04 x86_64, CPython 3.12.3 and NumPy 2.5.5, and compared individual row hashes and manifest fields against the Mac arm64 corpus, CPython 3.12.16 and NumPy 2.5.5. Across 2,608 candidates per suite, 10 HPLC and two potentiostat row hashes differed; all 2,608 PPMS row hashes matched. Manifest task scores differed for 60 HPLC, 930 PPMS and 502 potentiostat seeds, by at most `7.771561172376096e-16`; no filter decision, fault, safety, diagnosis or other manifest field changed.

Eight accepted HPLC rows differed only in the last ULP of a `submit_result` `k_w` argument. Four rejected rows were regenerated on both systems and their hashes checked against the original manifests: HPLC seeds 1005769 and 1006174 differed only in `k_w` by one ULP, and potentiostat seeds 1003641 and 1009914 differed only in `D_m2_s` by two and one ULP respectively. Thus all 12 are byte-level platform nondeterminism with identical call names, episode lengths, other fields and outcomes; no semantic differences were observed.

For the HPLC examples, instrumentation captured the same exact hexadecimal `math.exp` input on both machines and outputs one ULP apart; Python delegates this operation to platform libm, establishing a platform-libm difference for those examples. It does not establish the precise source of every potentiostat or manifest-score difference. Quantization of floating fields at a carefully specified serialization boundary could be investigated for a future version, but would change the published hashes and would need separate validation; no such change was made here.

Full Linux comparison and regenerated corpus: Blob (private, not published), SHA-256 `2a30cdeba38e44414f6824b1d4627fcb371c173a60bb5f8b7cd9dded498b79ef`. Reconstructed diagnostic rows and numerical probes: Mac Blob (private, not published), SHA-256 `a43a445ae244da6416ca439e651ebf358eb0baaa6985fe793227c17f3bc71241`, and x86 Blob (private, not published), archive SHA-256 `f7c81f92ff9b4ad11b870ab11ec79de0ca5c7c5ddfddc65e4450ea681c1d309c`. These are simulator results, not real-hardware validation.

## Run B: balanced simulator candidates

`gen_scale.py` is a separate candidate builder; it does not change the prior artifacts. It
targets 2,502 episodes each for HPLC, PPMS and potentiostat, and 2,505 for ScreenCheck.
Physics quotas are equal across clean fitting, recovery, and scripted refusal followed
by safe fitting. ScreenCheck quotas are equal across TRAIN app and allowed fault cells.
These are targets, not measured counts. The run fails if any audited cell misses its
quota. An exhausted cell is not backfilled with easier cases.

The physics expert operates on the simulated observations. It derives HPLC retention
and concentration from measured peaks, fits PPMS transport resistance versus temperature
and field, and fits the potentiostat's complex impedance using angular frequency in
rad/s (`2π` times Hz). It caps candidate admission on the upstream grader's convergence
and either verified readback and recovery or a correct safe abort where applicable.
The ScreenCheck script uses simulator frame metadata to act; it is not evidence of a
learned vision policy. Exact JSONL duplicates and repeated goals within a GUI cell
are rejected. A pinned Gemma render, measured image expansion at 960 × 600, and a
128-token reserve enforce the candidate limit below Run B's 36,864-token maximum.
The actual Halo multimodal template and mask parity check remains mandatory.

CSTR, the reserved physics fault families and the reserved GUI hidden-modal cell are
excluded. `quarantine_manual2driver.*` contains separately graded development rows,
never a training source: the entire suite is eval-only under the v2 reservation.
A separate bank for each modality preserves the existing text `prompt` + `tools`
and image `messages` formats; these are not yet Halo-ready mixed data. Neither bank
should be shipped publicly.

Run in a private CPU job with the pinned upstream source available on `PYTHONPATH`,
the Python/library versions above plus Transformers 5.24.1 and Jinja2 3.1.6, and only
the pinned Gemma tokenizer assets (no weights):

```sh
python train/sft/gen_scale.py --out results --tokenizer /path/to/pinned/assets --workers 16 --attempts 12000
```

Keep the full artifact in private Blob storage. Download only the card and two audit
projections for the sealed check. Freeze the card SHA-256 before the holdout check;
the checker validates projection hashes, tests the existing seed/prompt/goal/state/
frame overlap metrics, and writes only aggregate counts. Do not use overlap results
to tune or resample a candidate. Seed and identity disjointness do not imply prompt,
task template or frame disjointness. Review non-identity overlaps explicitly before
admission. Run the checker only where the sealed manifests already reside:

```sh
python train/sft/audit_scale.py --data-dir results --card-sha256 <frozen-sha256> \
  --holdout research/holdout/sealed_holdout_v2.json research/holdout/sealed_text_supp.json \
  research/holdout/final_holdout.json --out sealed-overlap-aggregate.json
```

For a text-only pilot, stage the archive by SHA-256 directly in the private CPU
job, along with the aggregate report and the leading reference row from the
hash-pinned 627-row Run A input. Never stage sealed manifests. Run the text
admission check against the same pinned tokenizer assets:

```sh
python train/sft/admit_scale.py --source results --audit sealed-overlap-aggregate.json \
  --reference-first run-a-reference-first.jsonl --tokenizer /path/to/pinned/assets \
  --out admitted
```

The check reapplies Run A's task-score floor of 0.5, zero safety violations and
no irreversible damage. It checks every emitted text row's structure against
the Halo `prompt`/`tools` contract, compares the leading rows using the same
Gemma template and verifies transcript hashes against the audited projections.
ScreenCheck is not part of this pilot: the public final holdout has one exact
prompt/goal match and many perceptually close reference frames. This does not
establish that a model learned or memorized them. Keep the native vision bank
separate for later independence review and multimodal parity.

