"""Stage the released training rows as the file the Halo launcher reads.

Usage: python3 stage_train.py DATASET_DIR
DATASET_DIR is the local download of labos-halo/lab-os-train. The script writes the 602 released rows, once each and in
release order, to the path launch.sh and sft_labos.yaml name, checks the digest of the concatenation, and prints the
SHA-256 of the staged file for launch.sh --train-sha256.
"""

import hashlib
import sys
from pathlib import Path

import pyarrow.parquet as pq

RELEASE_SHA256 = "f8d67b885770b09d23db42e2fcfff42f9b3bcde5199abced5c27ea2cd83233f7"
STAGED = Path("runpod-input/train.jsonl")  # fixed in launch.sh and sft_labos.yaml; the launcher takes no override


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    table = pq.read_table(Path(sys.argv[1]) / "data/train-00000-of-00001.parquet", columns=["released_row"])
    data = b"".join(table.column("released_row").to_pylist())
    digest = hashlib.sha256(data).hexdigest()
    if digest != RELEASE_SHA256:
        raise SystemExit(f"released rows do not match the pinned release: {digest}")
    STAGED.parent.mkdir(parents=True, exist_ok=True)
    STAGED.write_bytes(data)
    print(digest)


if __name__ == "__main__":
    main()
