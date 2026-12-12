"""Exercise the exact registration gate without instantiating any allocated seed."""

import json
from hashlib import sha256

import pytest

from lab_suite.export import _check_preflight


def test_exact_registration_separates_train_and_internal_bench(tmp_path):
    start, pivot, stop = 9540100, 9540268, 9540328
    receipt = tmp_path / "audit.json"
    raw = json.dumps(
        {
            "schema": "labos.seedalloc.preflight.v1",
            "split": "train",
            "candidate_bounds": [start, stop],
            "candidate_count": stop - start,
            "eligible_count": stop - start,
            "native_resets": 0,
            "excluded": {},
            "collision_sources": {},
            "eligible_seeds": list(range(start, stop)),
        }
    ).encode("ascii")
    receipt.write_bytes(raw)
    digest = sha256(raw).hexdigest()
    pool = tmp_path / "pool.md"
    train = f"| LabSuiteMgr | TRAIN | `[{start}, {pivot})` | SHA-256 `{digest}` |\n"
    bench = f"| LabSuiteMgr bench | TRAIN scoring | `[{pivot}, {stop})` | `{digest}`; never optimizer data |\n"
    pool.write_bytes((train + bench).encode("ascii"))
    preflight, registration = _check_preflight(receipt, digest, pool)
    assert preflight == {"sha256": digest, "bytes": len(raw)}
    assert registration["sha256"] == sha256(pool.read_bytes()).hexdigest()

    with pytest.raises(ValueError, match="receipt checksum mismatch"):
        _check_preflight(receipt, "0" * 64, pool)
    pool.write_bytes((train + bench.replace("never optimizer data", "private")).encode("ascii"))
    with pytest.raises(ValueError, match="does not authorize LabSuiteMgr bench"):
        _check_preflight(receipt, digest, pool)
    pool.write_bytes((train.replace(str(pivot), str(stop)) + bench).encode("ascii"))
    with pytest.raises(ValueError, match=r"does not authorize LabSuiteMgr \["):
        _check_preflight(receipt, digest, pool)
