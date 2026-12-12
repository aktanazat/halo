# Submission package manifest

This manifest inventories helper scripts and package text for compatibility checks. See [competition/submission.yaml](../../../competition/submission.yaml) for the submission and [competition/WRITEUP.md](../../../competition/WRITEUP.md) for the two-run headline, separate public-tree reruns and evaluation limitations. The X post URL field stays blank until posted, then must be filled before cutoff.

All instruments, data and replays are simulated. No real hardware was used.

Hashes are SHA-256 of the file bytes, relative to this directory.

| File | SHA-256 |
|---|---|
| `audit.py` | `4770e6e4fc88226fff0556fd09ed553cc89213ad4a4a93aabb4057954509caec` |
| `test_audit.py` | `e27ff06b79c11bd597ef007df2db6f766350136c65d668b19789f185a207b5a2` |
| `title.txt` | `8a7aed32051ce99e5aa369123208ae3524606c13234d9039eec234a69a853135` |
| `short_description.txt` | `c4fdea38cfd0a1c714d040b0b9ea1c336e659762e6a94f15a7de318f3a2174b0` |
| `long_description.txt` | `e539539af0ac070deb985c947773f049b8e6f5ec4b1ea41e1c8edadc971c78cb` |
| `team.txt` | `6153c4d3838434f886c44955f835db428d006eda646eaa2c02cc9443195a1373` |
| `links.txt` | `0bb63bf57425bf007816a2a2461d1c5ed6246cc860d3c41636a1e14e9752cbf2` |
| `MODEL_CARD.md` | `85063811d887f676f858d36be5e8ef36488953f7081615d8873de1750a0fd872` |
| `DATASET_CARD.md` | `f13e5a782364012c1e35f05c67a21fbea65462fa533d27706421b136da586a97` |
| `check_public.py` | `0a75265b9e8fe87a2ea7b4a0d1a5428086e8dfe8265cfc1b96c0a600b1aaf0f0` |
| `test_check_public.py` | `bee0b7357d0b5959f75b01362016be2cf07ed56317a55b4411dbe981cb04f574` |
| `PUBLIC_ALLOWLIST.txt` | `af19e39587291bd84c4b8e439e2047e9c1273501a033681a271eab870d6d3fbd` |
| `EFFICIENCY.md` | `141abc1972cc975954969c9f06d33d4ccb7b135c299070f2b05007d11d0d61cb` |
| `candidate/SUBMISSION.md` | `ec0acedd2268cc085c7a17a7b02cdbeea5d9673b160606df4d6d5defc9bed94e` |
| `candidate/submission.yaml` | `88bede7e3332ecd81630c077cef5a6184d917e173ba38b329c6fcfffdcbcf2cd` |
| `test_candidate.py` | `386d02a39648549d26c556e9143c1b0abccb5b95399f7d4a5ea946f4d59076df` |
| `check_claims.py` | `40ea84b76a42aa902bbd378a5aee9e1e6e9c0a6ed49bbe99e8b5a7e8547bdfd4` |
| `test_check_claims.py` | `4101b8b2905fd8c9c3a86078dfb7d6a3dce001c299d79819852b4eb4fff4c349` |
| `eval_command.py` | `e8b92c6ba38d66fdd8c0e32cdc335a9224dec903048ad4ab91b58b1fa988d780` |
| `eval_command.sh` | `1635102aa42bce7468318ad8ec4bc5e2f614348a18f30bf45c7568f98671a1d5` |
| `fixtures/eval_command.json` | `8a340fdc74079134bb4e8da4dba7b1e5577ad710175a381d45d13dd914294c87` |
| `render_results.py` | `636113e554d50de855513d76ac5c9380b79a1e61a04738a054ab506f73f6dca1` |
| `test_submission_eval_command.py` | `33c2016023f0fda1c672665606aa83b9c4cd09acd75bf113dda2b9b9a2122982` |
| `test_eval_perf.py` | `071b810891e8edd686967e269827420cbfbaf135c5ac6b79ddb66d2772b848a8` |

`MANIFEST.md` is the manifest itself and is not self-hashed; a file cannot contain its own ordinary SHA-256 digest. Recalculate this manifest when any listed file changes.
