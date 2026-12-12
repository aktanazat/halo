# ft-gemma dataset code and custody

Simulator target: lab-os `26e6ea50f1180062b6d84446bcf8020f6622d259`. These files document generation, conversion and admission, not training data or model weights. Manifests are preserved byte-for-byte; hashes below refer to the included receipts, not a claim that every script was executed for every batch.

| Scripts | Associated source manifest SHA-256 | Scope |
|---|---|---|
| `hplc/generate_hplc.py`, `hplc/package_v0.py`, `hplc/prepare_c1.py`, `hplc/c1gate.py` | `2a200521bb1548e668b46ceea485c9b86ece16a0d94754b074c5b81f83275e2e` (`receipts/hplc-v0-manifest.json`) | R6a HPLC v0 |
| `hplc/generate_hplc.py`, `hplc/generate_hplc_faults.py`, `hplc/package_v1.py`, `hplc/fault_observable.py` | `19e861d2c2e9856ce7144b9b600d119cba83011d845b3442ea70db220f0185dc` (`receipts/hplc-v1-manifest.json`) | HPLC v1; fault_observable takes the episode path as argv[1] instead of a personal path |
| `hplc/generate_pot.py`, `hplc/package_pot.py`, `hplc/prepare_c1.py`, `hplc/c1gate.py` | `5315d3089b0ab6a2587f14cf63d759bc439f83dc6c55c0ee13280c049f14aed1` (`receipts/pot-v1-manifest.json`) | Potentiostat v1 |
| `ppms/generate.py`, `ppms/teacher.py`, `ppms/package.py`, `ppms/dedup.py`, `ppms/c1gate.py`, `ppms/c1length.py` | `dfd3f7e693a2f2dbb03ca92d6fae28e0db13d337613662720ed33e63a23b6997` (`receipts/ppms-v1-manifest.json`) | R6a PPMS v1; isolation receipt `2b28082498ec1b07475c24fce94d7f091c0793c2a3ec3bc8eb3c3a2d9f34137e` |
| `mix/mix.py` | `6cb7dc8967158ea27664b71992c6fa0b90d937c342163367705a871df2176027` (`receipts/r6-partial-v1.json`) | Partial audit receipt, explicitly not launchable. Signed R6a mix archive SHA-256 `9792eccd6066445be4ff68b075362a619820a745f5054ddd2bd38940591ef783`; full admission receipt not in this checkout. |
| `dagger/export.py`, `dagger/expert.py` | Not yet linked to a batch manifest here | DAgger exporter and expert; not a representation that these files alone establish admission. |
| `mix/build_r6b.py`, `mix/build_r6c.py`, `mix/audit_dirty.py`, `mix/audit_hplc.py` | Not yet linked to a batch manifest here | Subsequent candidate assembly and audits; consult signed batch receipts before use. |
| `mix/filter_sim26.py` | Not yet linked to a batch manifest here | GA-13 static PPMS call-contract filter, not replay validation. |

The R6a signed mix does not contain DAgger rows. The two v1 HPLC/PPMS sources are cumulative over v0, not additional independent datasets. Source dependencies and local input layout remain as in the original lane scripts; these are not self-contained release packages. No protected split identities, trajectories, credentials or datasets are included.

All instruments, data and replays are simulated. No real hardware was used.
CSTR episodes were excluded from the audited training datasets.
