# Artifact custody record

All instruments, data and replays are simulated. No real hardware was used.

Byte sizes and storage versions for the artifacts whose SHA-256 digests the [dataset card](DATASET_CARD.md) lists. A storage version is the timestamp the private store assigned when the object was written. Storage locations are withheld. Where the card gives no version, none is recorded here. These hashes identify the stored artifacts; they do not substitute for team evaluation run receipts, which are not included in the public checkout.

## Nominee: union-I u10

| Artifact | Bytes | Storage version |
|---|---:|---|
| Adapter archive | 974,643,200 | `2026-12-11T14:03:43.3328892Z`; content-addressed copy (`vault/cas/56/`) at `2026-12-11T14:10:03.5320435Z` |
| Applied update ledger (`exposures.jsonl`) | 1,921 | `2026-12-11T14:03:45.2659098Z` |
| Custody receipt (`custody.json`) | 1,674 | `2026-12-11T14:03:45.3869336Z` |
| Signed union-I seal | 8,860 | `2026-12-11T13:15:49.0778498Z` (content-addressed) |
| Union-I mix | 12,990,825 | `2026-12-11T13:05:13.0426008Z` |
| Exposure plan | 52,910 | `2026-12-11T13:05:15.2877659Z` |
| Provenance | 442,055 | `2026-12-11T13:05:14.2612919Z` |
| Rendering proof | 44,186 | `2026-12-11T13:05:16.4580104Z` |
| Row audit | 1,121 | none recorded |
| Independent audit | 17,886 | none recorded |

## Previous nominee: a3ba75011e82-u50 and its inputs

| Artifact | Bytes | Storage version |
|---|---:|---|
| Parent adapter `f27e2b4f` | 974,694,400 | `2026-12-10T08:11:23.3139311Z` |
| Ordered TRAIN mix (`full507`) | 10,417,272 | `2026-12-10T08:22:50.7358083Z`; a copy is held in a private bucket |
| Row-audit receipt | 109,774 | none recorded |
| Exposure plan | 55,996 | none recorded |
| Repair bundle manifest | 3,876 | `2026-12-10T09:03:45.5873825Z` |
| Signed R1v3 seal | 10,360 | `2026-12-10T10:50:56.8244355Z` |
| Applied update ledger (u50) | 4,918 | `2026-12-10T13:38:53.9107327Z` |
| Checkpoint custody receipt (u50) | 1,670 | `2026-12-10T13:38:54.0147551Z` |
| Adapter archive (u50) | 974,663,680 | `2026-12-10T13:38:51.8621636Z` |
